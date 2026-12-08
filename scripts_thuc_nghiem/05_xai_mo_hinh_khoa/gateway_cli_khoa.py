# -*- coding: utf-8 -*-
r"""Gateway cho thực nghiệm bổ sung T4 trên HGB_B đã khóa: BẢN SAO RIÊNG của demo_web\gateway_cli.py (mục 6.2).

Không chạy tệp này trực tiếp: 04_gateway_evaluation.py đặt đủ biến và chạy 18 phiên.
Giữ nguyên kiến trúc của gateway_cli.py: phát lại theo tốc độ đặt → HGB_B → kết quả phân loại; cảnh báo tấn công vào
hàng đợi 50 phần tử → một worker SHAP; hàng đợi đầy thì chỉ bỏ tác vụ giải thích, không bỏ phát hiện.
Khác bản gốc (không sửa bản gốc, bản gốc vẫn phục vụ trang Gateway trực tiếp):
 1. Bắt buộc có XAIIDS_DIR, GW_INPUT, GW_OUT_DIR, GW_RUN_ID, GW_MODEL_SHA256; không có mặc định D:\doan\processed,
    nên không thể chạy nhầm mô hình sơ bộ hay ghi đè nhật ký cũ; so đủ SHA-256 mô hình trước khi nạp.
 2. GW_NO_XAI=1 (GW06, tương đương EXPLAIN_ENABLED = False): vẫn đếm cảnh báo, không vào hàng đợi, không tạo luồng SHAP.
    Tham số thứ ba = trễ giả lập thêm cho mỗi lần giải thích (GW05: 300, tương đương EXPLAIN_EXTRA_DELAY_MS).
 3. Worker bắt lỗi: lỗi giải thích được đếm N_error, worker không chết, hàng đợi không treo.
 4. Tóm tắt ghi thêm: SHA-256 mô hình và tệp mẫu, N_in, N_det, N_alert, N_exp, N_drop, N_error, tồn đọng, T_det,
    thông lượng Q, thời gian xử lý hết hàng đợi, độ trễ suy luận, thời gian chờ hàng đợi, độ trễ giải thích đầu cuối,
    và kiểm tra cân bằng N_alert = N_exp + N_drop + N_error + tồn đọng.
 5. Đọc tệp phát lại đúng kiểu số như lúc rút mẫu (GW_DTYPES), nên dự đoán trùng bước 1.
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def bat_buoc(ten):
    v = os.environ.get(ten)
    if not v:
        print(f"DỪNG: thiếu biến {ten}. Không chạy tệp này trực tiếp; hãy chạy 04_gateway_evaluation.py.")
        sys.exit(2)
    return v


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


D, INPUT, OUT = bat_buoc("XAIIDS_DIR"), bat_buoc("GW_INPUT"), bat_buoc("GW_OUT_DIR")
RUN, SHA_KV = bat_buoc("GW_RUN_ID"), bat_buoc("GW_MODEL_SHA256").lower()
for _p in (D, INPUT, OUT):
    if any(x in os.path.abspath(_p).replace("\\", "/").lower() for x in ("test_theo_file", "test_moi", "phong_thi")):
        print(f"DỪNG: đường dẫn {_p} thuộc vùng không được mở.")
        sys.exit(2)
NO_XAI = os.environ.get("GW_NO_XAI", "0") == "1"
DTYPES = json.loads(os.environ.get("GW_DTYPES", "{}"))
RATE = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
EXTRA_MS = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
QMAX, TOPK = 50, 5
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, f"gateway_log_{RUN}.jsonl")
SUMMARY = os.path.join(OUT, f"gateway_summary_{RUN}.json")
bat_dau = datetime.datetime.now().astimezone().isoformat(timespec="seconds")

FEATS = json.load(open(os.path.join(D, "selected_features.json"), encoding="utf-8"))["selected"]
MODEL_PATH = os.path.join(D, "model_HGB_B.joblib")
sha_mo_hinh = sha256(MODEL_PATH)
if sha_mo_hinh != SHA_KV:
    print(f"DỪNG: SHA-256 mô hình {sha_mo_hinh} khác bản khóa {SHA_KV}.")
    sys.exit(2)
m = joblib.load(MODEL_PATH)
CL = [str(c) for c in m.classes_]
BEN = CL.index("Benign")
model_mb = os.path.getsize(MODEL_PATH) / 2**20

raw = pd.read_csv(INPUT, encoding="utf-8-sig")
thieu = [c for c in FEATS + ["category"] if c not in raw.columns]
if thieu:
    print("DỪNG: tệp phát lại thiếu cột: " + ", ".join(thieu))
    sys.exit(2)
stream = raw.iloc[:N].reset_index(drop=True)
Xs = stream[FEATS].astype({f: DTYPES.get(f, "float32") for f in FEATS})
ys = stream["category"].astype(str).to_numpy()

expl = None
if not NO_XAI:
    import shap
    expl = shap.TreeExplainer(m, feature_perturbation="tree_path_dependent", model_output="raw")
q = queue.Queue(maxsize=QMAX)
lock, loglock = threading.Lock(), threading.Lock()
cnt = {"pending": 0, "explained": 0, "dropped": 0, "error": 0}
explain_ms, wait_ms, e2e_ms = [], [], []
fout = open(LOG, "w", encoding="utf-8")


def log(ev):
    with loglock:
        fout.write(json.dumps(ev, ensure_ascii=False) + "\n")
        fout.flush()


def worker():
    while True:
        it = q.get()
        if it is None:
            q.task_done()
            break
        eid, row, k, t_enq = it
        t0 = time.perf_counter()
        try:
            if EXTRA_MS:
                time.sleep(EXTRA_MS / 1000)
            sv = expl.shap_values(row)
            sv = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)
            v = sv[0, :, k]
            o = np.argsort(-np.abs(v))[:TOPK]
            t1 = time.perf_counter()
            r0 = row.iloc[0].to_numpy()
            with lock:
                cnt["explained"] += 1
                cnt["pending"] -= 1
                explain_ms.append((t1 - t0) * 1000)
                wait_ms.append((t0 - t_enq) * 1000)
                e2e_ms.append((t1 - t_enq) * 1000)
            log({"type": "explain", "id": eid, "explain_ms": round((t1 - t0) * 1000, 2),
                 "wait_ms": round((t0 - t_enq) * 1000, 2), "delay_ms": round((t1 - t_enq) * 1000, 2),
                 "top": [{"feature": FEATS[i], "shap": float(v[i]), "value": float(r0[i])} for i in o]})
        except Exception as e:
            with lock:
                cnt["error"] += 1
                cnt["pending"] -= 1
            log({"type": "explain_error", "id": eid, "error": f"{type(e).__name__}: {e}"[:300]})
        finally:
            q.task_done()


th = None
if not NO_XAI:
    th = threading.Thread(target=worker, daemon=True)
    th.start()

proc = psutil.Process()
che_do = "chỉ phát hiện (không XAI)" if NO_XAI else (f"SHAP bất đồng bộ, trễ thêm {EXTRA_MS:.0f} ms" if EXTRA_MS else "SHAP bất đồng bộ")
print(f"Phiên {RUN}: phát lại {len(Xs)} dòng, tốc độ đặt {RATE:g}/s, {che_do}, hàng đợi tối đa {QMAX}")
detect_ms, handle_ms, ev = [], [], []
t_det_cuoi = None
start = time.perf_counter()
for i in range(len(Xs)):
    wait = start + i / RATE - time.perf_counter()
    if wait > 0:
        time.sleep(wait)
    t_in = time.perf_counter()
    row = Xs.iloc[[i]]
    P = m.predict_proba(row)[0]
    k = int(np.argmax(P))
    t_det = time.perf_counter()
    d_ms = (t_det - t_in) * 1000
    alert = k != BEN
    status = "none"
    if alert:
        if NO_XAI:
            status = "off"
        else:
            with lock:
                full = q.full()
                if not full:
                    cnt["pending"] += 1
            if full:
                with lock:
                    cnt["dropped"] += 1
                status = "dropped"
            else:
                q.put_nowait((i, row, k, time.perf_counter()))
                status = "queued"
    h_ms = (time.perf_counter() - t_in) * 1000
    detect_ms.append(d_ms)
    handle_ms.append(h_ms)
    ev.append((ys[i], CL[k], alert))
    t_det_cuoi = t_det
    log({"type": "detect", "id": i, "pred": CL[k], "true": ys[i], "p": round(float(P[k]), 4), "alert": bool(alert),
         "explain": status, "detect_ms": round(d_ms, 3), "handle_ms": round(h_ms, 3)})
    if (i + 1) % 200 == 0:
        with lock:
            c = dict(cnt)
        print(f"  {i + 1}/{len(Xs)}  {c}", flush=True)

t_phat_xong = time.perf_counter()
T_det = (t_det_cuoi - start) if t_det_cuoi is not None else float("nan")
han = time.perf_counter() + 600          # chờ hàng đợi tối đa 10 phút, quá thì ghi tồn đọng, không treo
if not NO_XAI:
    while q.unfinished_tasks and time.perf_counter() < han:
        time.sleep(0.01)
t_het_hang_doi = time.perf_counter()
ton = int(cnt["pending"]) if not NO_XAI else 0
if not NO_XAI and not q.unfinished_tasks:
    q.put(None)
    th.join(timeout=5)
fout.close()
mi = proc.memory_info()
ram_mib = getattr(mi, "peak_wset", mi.rss) / 2**20


def tk(a):
    if not a:
        return None
    a = np.asarray(a, dtype=float)
    return {"tb": float(a.mean()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "lon_nhat": float(a.max()), "n": int(a.size)}


tr_ = np.array([e[0] for e in ev])
al = np.array([e[2] for e in ev])
isb = tr_ == "Benign"
far = float(al[isb].mean()) if isb.any() else None
det = float((np.array([e[1] != "Benign" for e in ev])[~isb]).mean()) if (~isb).any() else None
N_in, N_det, N_alert = int(len(Xs)), int(len(ev)), int(al.sum())
N_exp, N_drop, N_err = int(cnt["explained"]), int(cnt["dropped"]), int(cnt["error"])
can_bang = None if NO_XAI else (N_alert == N_exp + N_drop + N_err + ton)
res = {
    "ma_phien": RUN, "kich_ban": RUN.split("_")[0], "hoan_tat": True,
    "bat_dau": bat_dau, "ket_thuc": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "mo_hinh": "HGB_B đã khóa", "model_sha256": sha_mo_hinh, "model_mb": round(model_mb, 2),
    "tep_mau": os.path.basename(INPUT), "tep_mau_sha256": sha256(INPUT),
    "toc_do_dat": RATE, "xai_bat": not NO_XAI, "che_do": che_do, "tre_them_ms": EXTRA_MS, "hang_doi_toi_da": QMAX,
    "N_in": N_in, "N_det": N_det, "N_alert": N_alert, "N_exp": (None if NO_XAI else N_exp),
    "N_drop": (None if NO_XAI else N_drop), "N_error": (None if NO_XAI else N_err), "ton_dong": (None if NO_XAI else ton),
    "can_bang_N_alert": can_bang,
    "T_det_s": T_det, "Q_mau_moi_s": (N_det / T_det if T_det and T_det == T_det and T_det > 0 else None),
    "thoi_gian_phat_lai_s": t_phat_xong - start,
    "thoi_gian_xu_ly_het_hang_doi_sau_phat_s": (None if NO_XAI else t_het_hang_doi - t_phat_xong),
    "thoi_gian_hoan_tat_giai_thich_s": (None if NO_XAI else t_het_hang_doi - start),
    "R_det_phan_tram": 100.0 * N_det / N_in if N_in else None,
    "R_exp_phan_tram": (None if NO_XAI or not N_alert else 100.0 * N_exp / N_alert),
    "R_drop_phan_tram": (None if NO_XAI or not N_alert else 100.0 * N_drop / N_alert),
    "detect_ms": tk(detect_ms), "handle_ms": tk(handle_ms),
    "explain_ms": tk(explain_ms), "queue_wait_ms": tk(wait_ms), "explain_e2e_ms": tk(e2e_ms),
    "ram_dinh_mib": round(ram_mib, 1),
    "luong_FAR": far, "luong_ty_le_phat_hien": det,
    "ghi_chu": ("Độ trễ suy luận = detect_ms (predict_proba một dòng); thời gian chờ hàng đợi = queue_wait_ms; "
                "độ trễ giải thích đầu cuối = explain_e2e_ms (từ lúc vào hàng đợi đến khi giải thích xong, gồm trễ giả lập). "
                "FAR và tỷ lệ phát hiện của luồng đo trên mẫu tập kiểm định (cùng tệp với train): không phải số đánh giá."),
    "python": platform.python_version(),
}
json.dump(res, open(SUMMARY, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"KẾT QUẢ {RUN}: N_in {N_in}, N_det {N_det}, cảnh báo {N_alert}, giải thích {res['N_exp']}, bỏ {res['N_drop']}, "
      f"lỗi {res['N_error']}, tồn {res['ton_dong']}, cân bằng {can_bang}, Q {(res['Q_mau_moi_s'] or 0):.2f}/s, RAM đỉnh {ram_mib:.0f} MiB")
print("Đã lưu", SUMMARY)
