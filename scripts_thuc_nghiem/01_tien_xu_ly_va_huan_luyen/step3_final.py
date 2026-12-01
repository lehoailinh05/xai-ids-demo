import sys, os, json, time, platform
import numpy as np, pandas as pd, joblib, sklearn
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score, confusion_matrix

sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED = 42
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]
RESULT = D + r"\test_results.json"
MAIN = "HGB_B"          # mô hình chính, chọn TRƯỚC khi mở test (quy tắc 0,005 trên val)
REPRO_TOL = 0.002       # sai lệch cho phép giữa Macro-F1 val đã ghi và Macro-F1 val tính lại

# ---- Khóa an toàn: test chỉ mở một lần cho mỗi lần chạy chính thức ----
if os.path.exists(RESULT):
    sys.exit("DỪNG: test_results.json đã tồn tại, nghĩa là test đã được mở.\n"
             "Muốn chạy lại phải chuyển kết quả cũ sang thư mục sao lưu và ghi chú số lần dùng test trong báo cáo.")

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    a = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - a) / d), float((c + a) / d)

tr = pd.read_parquet(D + r"\train.parquet", columns=FEATS + ["category"])
va = pd.read_parquet(D + r"\val.parquet", columns=FEATS + ["category"])
Xtr, ytr = tr[FEATS].astype("float32"), tr["category"]
Xva, yva = va[FEATS].astype("float32"), va["category"]

# ---- 1) Chuẩn bị 4 ứng viên (huấn luyện chỉ trên TRAIN, đúng như đã kiểm tra trên val) ----
ES = dict(early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
HGB_PARAMS = {
    "HGB_B": dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, **ES),
    "HGB_C": dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, **ES),
}
models, paths = {}, {}
paths["DecisionTree"] = D + r"\model_DecisionTree.joblib"
paths["RandomForest"] = D + r"\model_RandomForest.joblib"
models["DecisionTree"] = joblib.load(paths["DecisionTree"])
models["RandomForest"] = joblib.load(paths["RandomForest"])
for name, kw in HGB_PARAMS.items():
    t0 = time.time()
    m = HistGradientBoostingClassifier(random_state=SEED, **kw).fit(Xtr, ytr)
    paths[name] = D + rf"\model_{name}.joblib"
    joblib.dump(m, paths[name]); models[name] = m
    print(f"Đã huấn luyện {name} trên train: {m.n_iter_} vòng ({time.time() - t0:.0f}s)", flush=True)

# ---- 2) Kiểm tra tái lập trên VAL (chưa đụng test) ----
vr = json.load(open(D + r"\val_results.json", encoding="utf-8"))["val_results"]
h2 = {r["config"][0]: r["macro_f1"] for r in json.load(open(D + r"\hgb_tuning2_results.json", encoding="utf-8"))["rows"]}
ref = {"DecisionTree": vr["DecisionTree"]["macro_f1"], "RandomForest": vr["RandomForest"]["macro_f1"],
       "HGB_B": h2["B"], "HGB_C": h2["C"]}
print("\n=== KIỂM TRA TÁI LẬP TRÊN VAL ===")
bad = False
for name, m in models.items():
    got = f1_score(yva, m.predict(Xva), average="macro")
    ok = abs(got - ref[name]) <= REPRO_TOL
    bad = bad or not ok
    print(f"{name:<14} đã ghi {ref[name]:.4f} | tính lại {got:.4f} | {'OK' if ok else 'LỆCH'}")
if bad:
    sys.exit("DỪNG: có mô hình không khớp kết quả đã kiểm tra trên val. Chưa mở test.")

# ---- 3) MỞ TEST (một lần duy nhất) ----
te = pd.read_parquet(D + r"\test.parquet", columns=FEATS + ["category"])
Xte, yte = te[FEATS].astype("float32"), te["category"]
print("\nTest:", f"{len(Xte):,}", "dòng")
b = CATS.index("Benign"); att = [i for i in range(len(CATS)) if i != b]
out = {}
for name, m in models.items():
    pred = m.predict(Xte)
    p, r, f, s = precision_recall_fscore_support(yte, pred, labels=CATS, zero_division=0)
    macro = f1_score(yte, pred, average="macro"); acc = accuracy_score(yte, pred)
    cm = confusion_matrix(yte, pred, labels=CATS)
    fa_k, fa_n = int(cm[b, att].sum()), int(cm[b].sum())
    miss, att_n = int(cm[att, b].sum()), int(cm[att].sum())
    far, det = fa_k / fa_n, 1 - miss / att_n
    rec_ci = {c: wilson(int(cm[i, i]), int(cm[i].sum())) for i, c in enumerate(CATS)}
    pairs = sorted([(CATS[i], CATS[j], int(cm[i, j]), float(cm[i, j] / cm[i].sum() * 100))
                    for i in range(len(CATS)) for j in range(len(CATS)) if i != j and cm[i, j] > 0], key=lambda t: -t[2])
    # độ trễ: 1 luồng, bỏ 50 lần chạy đầu, 1000 lần gọi từng dòng
    if hasattr(m, "n_jobs"):
        m.set_params(n_jobs=1)
    with threadpool_limits(limits=1):
        for i in range(50):
            m.predict(Xte.iloc[[i]])
        one = []
        for i in range(50, 1050):
            row = Xte.iloc[[i]]
            t0 = time.perf_counter(); m.predict(row); one.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); m.predict(Xte.iloc[:20000]); batch_ms = (time.perf_counter() - t0) / 20000 * 1000
    out[name] = {
        "type": type(m).__name__, "file_mb": round(os.path.getsize(paths[name]) / 2**20, 1),
        "n_iter": int(getattr(m, "n_iter_", 0)) if hasattr(m, "n_iter_") and not hasattr(m, "estimators_") else None,
        "macro_f1": macro, "accuracy": acc, "false_alarm_rate": far, "false_alarm_ci95": wilson(fa_k, fa_n),
        "detection_rate": det, "detection_ci95": wilson(att_n - miss, att_n),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i]), "recall_ci95": rec_ci[c]} for i, c in enumerate(CATS)},
        "confusion_matrix": cm.tolist(), "top_confusions": pairs[:8],
        "latency": {"single_row_p50_ms": float(np.percentile(one, 50)), "single_row_p95_ms": float(np.percentile(one, 95)),
                    "single_row_p99_ms": float(np.percentile(one, 99)), "batch_ms_per_row": batch_ms,
                    "threads": 1, "warmup_calls": 50, "calls": len(one)}}
    if name == MAIN:
        pr = m.predict_proba(Xte)
        pd.DataFrame({"true": yte.to_numpy(), "pred": pred, "max_proba": pr.max(axis=1)}).to_parquet(D + r"\test_predictions_main.parquet")
    print(f"đã đánh giá {name}", flush=True)

print("\n=== KẾT QUẢ CUỐI TRÊN TEST ===")
print(f"{'mô hình':<14}{'Macro-F1':>9}{'Acc':>8}{'FAR%':>7}{'Det%':>7}{'MB':>9}{'p50 ms':>8}{'p95':>7}{'p99':>7}")
for n, o in out.items():
    l = o["latency"]
    print(f"{n:<14}{o['macro_f1']:>9.4f}{o['accuracy']:>8.4f}{o['false_alarm_rate'] * 100:>7.2f}{o['detection_rate'] * 100:>7.2f}{o['file_mb']:>9,.1f}{l['single_row_p50_ms']:>8.2f}{l['single_row_p95_ms']:>7.2f}{l['single_row_p99_ms']:>7.2f}")
M = out[MAIN]
print(f"\n--- Chi tiết mô hình chính ({MAIN}) ---")
print(f"Báo động giả {M['false_alarm_rate'] * 100:.2f}% [95% CI {M['false_alarm_ci95'][0] * 100:.2f}-{M['false_alarm_ci95'][1] * 100:.2f}] | "
      f"Phát hiện {M['detection_rate'] * 100:.2f}% [95% CI {M['detection_ci95'][0] * 100:.2f}-{M['detection_ci95'][1] * 100:.2f}]")
print(f"{'lớp':<12}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}   recall 95% CI")
for c in CATS:
    d = M["per_class"][c]
    print(f"{c:<12}{d['precision']:>10.4f}{d['recall']:>9.4f}{d['f1']:>8.4f}{d['support']:>9,}   [{d['recall_ci95'][0]:.3f}, {d['recall_ci95'][1]:.3f}]")
cmM = np.array(M["confusion_matrix"]); pct = cmM / cmM.sum(axis=1, keepdims=True) * 100
print("\nMa trận nhầm lẫn (% của lớp thật; hàng = thật, cột = đoán)")
print(f"{'':<12}" + "".join(f"{c[:7]:>8}" for c in CATS))
for i, c in enumerate(CATS):
    print(f"{c:<12}" + "".join(f"{pct[i, j]:>8.1f}" for j in range(len(CATS))))
n_err = int(cmM.sum() - np.trace(cmM))
print("\n8 cặp nhầm nhiều nhất (thật -> đoán, số dòng, % lớp thật, % tổng lỗi):")
for t, q, n, pc in M["top_confusions"]:
    print(f"  {t:<11} -> {q:<11} {n:>8,}  {pc:>5.1f}%  {n / n_err * 100:>5.1f}%")
print("Lớp Benign: lỗi đi về đâu:", {CATS[j]: int(cmM[b, j]) for j in range(len(CATS)) if j != b and cmM[b, j] > 0})

json.dump({"features": FEATS, "classes": CATS, "main_model": MAIN, "test_rows": int(len(Xte)),
           "trained_on": "train only (đúng mô hình đã kiểm tra trên val)",
           "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                           "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform()},
           "models": out}, open(RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nĐã lưu test_results.json, test_predictions_main.parquet và các file model_HGB_*.joblib")