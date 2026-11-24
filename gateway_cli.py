import os
os.environ["OMP_NUM_THREADS"] = "1"          # đo 1 luồng, giống các phép đo trước
import sys, json, time, queue, threading
import numpy as np, pandas as pd, joblib, shap, psutil
sys.stdout.reconfigure(encoding="utf-8")

D = os.environ.get("XAIIDS_DIR", r"D:\doan\processed")
RATE = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0   # dòng/giây
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1000        # số dòng phát lại
EXTRA_MS = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0   # độ trễ GIẢ LẬP thêm cho worker, chỉ để thử tải
QMAX, SEED, TOPK = 50, 42, 5
INPUT = os.environ.get("GW_INPUT")       # tùy chọn: tệp CSV/Parquet do người dùng tải lên, phát lại đúng thứ tự trong tệp
TAG = (f"_x{int(EXTRA_MS)}" if EXTRA_MS else "") + os.environ.get("GW_TAG", "")
if INPUT:   # nhật ký ghi ra thư mục riêng, tên không khớp gateway_log_rate*.jsonl nên không lẫn vào các phiên đo
    OUT = os.environ.get("GW_OUT_DIR", os.path.dirname(os.path.abspath(INPUT)))
    LOG = os.path.join(OUT, f"gateway_log_file_rate{int(RATE)}.jsonl")
    SUMMARY = os.path.join(OUT, f"gateway_summary_file_rate{int(RATE)}.json")
else:
    LOG = os.path.join(D, f"gateway_log_rate{int(RATE)}{TAG}.jsonl")
    SUMMARY = os.path.join(D, f"gateway_summary_rate{int(RATE)}{TAG}.json")

FEATS = json.load(open(os.path.join(D, "selected_features.json"), encoding="utf-8"))["selected"]
try:   # mô hình chính ghi trong test_results.json (bản v1: HGB_B; bản v2: chọn lại trên validation)
    MAIN = json.load(open(os.path.join(D, "test_results.json"), encoding="utf-8")).get("main_model", "HGB_B")
except Exception:
    MAIN = "HGB_B"
MODEL_PATH = os.path.join(D, f"model_{MAIN}.joblib")
m = joblib.load(MODEL_PATH)
CL = [str(c) for c in m.classes_]; BEN = CL.index("Benign")
model_mb = os.path.getsize(MODEL_PATH) / 2**20

HAS_LABEL = True
if INPUT:
    raw = pd.read_parquet(INPUT) if INPUT.lower().endswith(".parquet") else pd.read_csv(INPUT)
    thieu = [c for c in FEATS if c not in raw.columns]
    if thieu:
        print("DỪNG: tệp thiếu các cột: " + ", ".join(thieu)); sys.exit(2)
    Xall = raw[FEATS].apply(pd.to_numeric, errors="coerce")
    ok = np.isfinite(Xall.to_numpy(dtype="float64")).all(axis=1)
    raw = raw[ok].reset_index(drop=True)
    if len(raw) == 0:
        print("DỪNG: tệp không có dòng hợp lệ"); sys.exit(2)
    stream = raw.iloc[:N].reset_index(drop=True)           # đúng thứ tự trong tệp
    Xs = stream[FEATS].apply(pd.to_numeric, errors="coerce").astype("float32")
    HAS_LABEL = "category" in stream.columns
    ys = stream["category"].astype(str).to_numpy() if HAS_LABEL else np.array(["?"] * len(stream))
    print(f"Nguồn: tệp tải lên {os.path.basename(INPUT)} ({len(raw):,} dòng hợp lệ, phát {len(Xs):,}); "
          + ("có nhãn category" if HAS_LABEL else "không có nhãn"))
else:
    te = pd.read_parquet(os.path.join(D, "test.parquet"), columns=FEATS + ["category"])
    rng = np.random.default_rng(SEED)
    sel = np.sort(rng.choice(len(te), size=min(N, len(te)), replace=False))
    stream = te.iloc[sel].reset_index(drop=True)
    Xs = stream[FEATS].astype("float32"); ys = stream["category"].astype(str).to_numpy()

expl = shap.TreeExplainer(m)
q = queue.Queue(maxsize=QMAX)
lock = threading.Lock(); loglock = threading.Lock()
cnt = {"pending": 0, "explained": 0, "dropped": 0}
explain_ms, explain_delay_ms = [], []
fout = open(LOG, "w", encoding="utf-8")
def log(ev):
    with loglock:
        fout.write(json.dumps(ev, ensure_ascii=False) + "\n"); fout.flush()

def worker():
    while True:
        it = q.get()
        if it is None:
            q.task_done(); break
        eid, row, k, t_enq = it
        t0 = time.perf_counter()
        if EXTRA_MS: time.sleep(EXTRA_MS / 1000)
        sv = expl.shap_values(row)
        sv = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)
        v = sv[0, :, k]; o = np.argsort(-np.abs(v))[:TOPK]
        ms = (time.perf_counter() - t0) * 1000
        delay = (time.perf_counter() - t_enq) * 1000
        r0 = row.iloc[0].to_numpy()
        with lock:
            cnt["explained"] += 1; cnt["pending"] -= 1
            explain_ms.append(ms); explain_delay_ms.append(delay)
        log({"type": "explain", "id": eid, "explain_ms": round(ms, 1), "delay_ms": round(delay, 1),
             "top": [{"feature": FEATS[i], "shap": float(v[i]), "value": float(r0[i])} for i in o]})
        q.task_done()

th = threading.Thread(target=worker, daemon=True); th.start()

proc = psutil.Process()
print(f"Phát lại {len(Xs)} dòng, tốc độ {RATE}/s, hàng đợi tối đa {QMAX}, log: {LOG}")
if EXTRA_MS:
    print(f"*** THỬ TẢI GIẢ LẬP: thêm {EXTRA_MS:.0f} ms vào mỗi lần giải thích (không phải số đo thật) ***")
detect_ms, handle_ms, ev = [], [], []
start = time.perf_counter()
for i in range(len(Xs)):
    wait = start + i / RATE - time.perf_counter()
    if wait > 0: time.sleep(wait)
    t_in = time.perf_counter()
    row = Xs.iloc[[i]]
    P = m.predict_proba(row)[0]; k = int(np.argmax(P))
    d_ms = (time.perf_counter() - t_in) * 1000
    alert = k != BEN
    status = "none"
    if alert:
        with lock:
            full = q.full()
            if not full:
                cnt["pending"] += 1
        if full:
            with lock: cnt["dropped"] += 1
            status = "dropped"
        else:
            q.put_nowait((i, row, k, time.perf_counter())); status = "queued"
    h_ms = (time.perf_counter() - t_in) * 1000
    detect_ms.append(d_ms); handle_ms.append(h_ms)
    ev.append((ys[i], CL[k], alert))
    log({"type": "detect", "id": i, "pred": CL[k], "p": round(float(P[k]), 4), "alert": bool(alert),
         "explain": status, "detect_ms": round(d_ms, 2), "handle_ms": round(h_ms, 2)})
    if (i + 1) % 200 == 0:
        with lock: c = dict(cnt)
        print(f"  {i + 1}/{len(Xs)}  {c}", flush=True)

t_stream = time.perf_counter() - start
q.join(); q.put(None); th.join()
mi = proc.memory_info()
ram_mb = getattr(mi, "peak_wset", mi.rss) / 2**20

tr_ = np.array([e[0] for e in ev]); al = np.array([e[2] for e in ev])
isb = tr_ == "Benign"
far = float(al[isb].mean()) if isb.any() else float("nan")
det = float((~np.array([e[1] == "Benign" for e in ev])[~isb]).mean()) if (~isb).any() else float("nan")
if not HAS_LABEL:                       # tệp không có nhãn thì không tính FAR và tỷ lệ phát hiện
    far = det = float("nan")
nan_none = lambda v: None if v != v else v
pc = lambda a, p: float(np.percentile(a, p))
res = {"rate_per_s": RATE, "rows": len(Xs), "queue_max": QMAX, "model_mb": round(model_mb, 1),
       "ram_peak_mb": round(ram_mb, 0), "stream_seconds": round(t_stream, 1),
       "alerts": int(al.sum()), "counters": dict(cnt),
       "detect_ms": {"p50": pc(detect_ms, 50), "p95": pc(detect_ms, 95), "p99": pc(detect_ms, 99)},
       "handle_ms": {"p50": pc(handle_ms, 50), "p95": pc(handle_ms, 95), "p99": pc(handle_ms, 99)},
       "explain_ms": {"p50": pc(explain_ms, 50), "p95": pc(explain_ms, 95)} if explain_ms else None,
       "explain_delay_ms": {"p50": pc(explain_delay_ms, 50), "p95": pc(explain_delay_ms, 95)} if explain_delay_ms else None,
       "stream_far": nan_none(far), "stream_detection": nan_none(det), "extra_explain_delay_ms": EXTRA_MS}
if INPUT:
    res["nguon"] = "file tải lên"; res["ten_file"] = os.path.basename(INPUT); res["co_nhan"] = bool(HAS_LABEL)
json.dump(res, open(SUMMARY, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n=== TÓM TẮT ===")
print(f"Tốc độ đặt {RATE}/s (thực tế {len(Xs) / t_stream:.1f}/s) | {len(Xs)} dòng | cảnh báo {int(al.sum())} | đếm: {cnt}")
print(f"Dự đoán   p50/p95/p99 = {res['detect_ms']['p50']:.1f} / {res['detect_ms']['p95']:.1f} / {res['detect_ms']['p99']:.1f} ms")
print(f"Xử lý (gồm ghi log) p50/p95/p99 = {res['handle_ms']['p50']:.1f} / {res['handle_ms']['p95']:.1f} / {res['handle_ms']['p99']:.1f} ms")
if explain_ms:
    print(f"Giải thích {res['explain_ms']['p50']:.0f} ms (p50) | trễ từ cảnh báo đến có giải thích p50/p95 = {res['explain_delay_ms']['p50']:.0f} / {res['explain_delay_ms']['p95']:.0f} ms")
if far == far and det == det:
    print(f"Mô hình {model_mb:.1f} MB | RAM đỉnh {ram_mb:.0f} MB | FAR luồng {far*100:.2f}% | Detection luồng {det*100:.2f}%")
else:
    print(f"Mô hình {model_mb:.1f} MB | RAM đỉnh {ram_mb:.0f} MB | không có nhãn đầy đủ nên không tính FAR và Detection")
if EXTRA_MS:
    print(f"(THỬ TẢI GIẢ LẬP: +{EXTRA_MS:.0f} ms cho mỗi lần giải thích)")
print("Đã lưu", SUMMARY)
