import sys, os, json, time, gc
import numpy as np, pandas as pd, joblib
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED = 42
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]

tr = pd.read_parquet(D + r"\train.parquet", columns=FEATS + ["category"])
va = pd.read_parquet(D + r"\val.parquet", columns=FEATS + ["category"])
Xtr, ytr = tr[FEATS].astype("float32"), tr["category"]
Xva, yva = va[FEATS].astype("float32"), va["category"]

# Vòng trước: lr=0,05 tốt hơn lr=0,1; nhiều vòng + nhiều lá làm kết quả xấu đi (quá khớp).
# Vòng này thử lr nhỏ, dừng sớm (dùng 10% của TRAIN để dừng, không đụng val), chính quy hóa.
ES = dict(early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
configs = {
    "A: lr=0.05, 63 lá, dừng sớm":                  dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, **ES),
    "B: lr=0.05, 63 lá, l2=1.0, dừng sớm":          dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, **ES),
    "C: lr=0.05, 31 lá, dừng sớm":                  dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, **ES),
    "D: lr=0.03, 63 lá, dừng sớm":                  dict(max_iter=800, learning_rate=0.03, max_leaf_nodes=63, **ES),
    "E: lr=0.05, 63 lá, min_samples_leaf=100":      dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100, **ES),
}

tmp = D + r"\_tmp_size.joblib"
b = CATS.index("Benign"); att = [i for i in range(len(CATS)) if i != b]
rows = []
print(f"{'cấu hình':<44}{'Macro-F1':>9}{'FAR%':>7}{'Det%':>7}{'MB':>7} {'vòng':>5}  Web   Brute  DoS   1dòng(ms,1luồng)  giây", flush=True)
for name, kw in configs.items():
    t0 = time.time()
    m = HistGradientBoostingClassifier(random_state=SEED, **kw)
    m.fit(Xtr, ytr)
    pred = m.predict(Xva)
    macro = f1_score(yva, pred, average="macro")
    _, _, f, _ = precision_recall_fscore_support(yva, pred, labels=CATS, zero_division=0)
    fd = dict(zip(CATS, f))
    cm = confusion_matrix(yva, pred, labels=CATS)
    far = cm[b, att].sum() / cm[b].sum()
    det = 1 - cm[att, b].sum() / cm[att].sum()
    one = []
    with threadpool_limits(limits=1):            # đo 1 luồng, cùng điều kiện với Random Forest
        for i in range(10):
            m.predict(Xva.iloc[[i]])             # chạy khởi động
        for i in range(10, 210):
            row = Xva.iloc[[i]]
            t1 = time.perf_counter(); m.predict(row); one.append((time.perf_counter() - t1) * 1000)
    joblib.dump(m, tmp); size = os.path.getsize(tmp) / 2**20; os.remove(tmp)
    rows.append(dict(config=name, macro_f1=float(macro), false_alarm_rate=float(far), detection_rate=float(det),
                     size_mb=round(size, 2), n_iter=int(m.n_iter_), web_f1=float(fd["Web"]), brute_f1=float(fd["BruteForce"]),
                     dos_f1=float(fd["DoS"]), single_row_ms_median_1thread=float(np.median(one)), fit_seconds=round(time.time() - t0)))
    print(f"{name:<44}{macro:>9.4f}{far * 100:>7.2f}{det * 100:>7.2f}{size:>7,.1f} {m.n_iter_:>5}  {fd['Web']:.3f} {fd['BruteForce']:.3f} {fd['DoS']:.3f} {np.median(one):>12.2f} {time.time() - t0:>9.0f}", flush=True)
    del m; gc.collect()

best = max(rows, key=lambda r: r["macro_f1"])
print("\nMacro-F1 cao nhất vòng này:", best["config"], f"(Macro-F1={best['macro_f1']:.4f}, {best['size_mb']:,.1f} MB)")
print("Để so sánh: HGB vòng trước (500 vòng, lr=0.05, 63 lá) Macro-F1=0.6852, 27.5 MB | Random Forest (leaf=2) 0.7009, 1821.5 MB")
json.dump({"rows": rows, "best_macro_f1_config": best["config"]},
          open(D + r"\hgb_tuning2_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nĐã lưu hgb_tuning2_results.json")