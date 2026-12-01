import sys, os, json, time, gc
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED = 42
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]

tr = pd.read_parquet(D + r"\train.parquet", columns=FEATS + ["category"])
va = pd.read_parquet(D + r"\val.parquet", columns=FEATS + ["category"])
Xtr, ytr = tr[FEATS].astype("float32"), tr["category"]
Xva, yva = va[FEATS].astype("float32"), va["category"]

sw_bal = compute_sample_weight("balanced", ytr)
sw_sqrt = np.sqrt(sw_bal)          # trọng số vừa phải: căn bậc hai của trọng số "balanced"

# (tham số, trọng số mẫu). early_stopping=False để số vòng đúng như đã đặt.
configs = {
    "base (150 vòng, 31 lá, dừng sớm tự động)":  (dict(max_iter=150, learning_rate=0.1), None),
    "300 vòng, 31 lá":                           (dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False), None),
    "300 vòng, 127 lá":                          (dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=20, early_stopping=False), None),
    "500 vòng, lr=0.05, 63 lá":                  (dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=63, early_stopping=False), None),
    "300 vòng, 63 lá, trọng số căn bậc hai":     (dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, early_stopping=False), sw_sqrt),
    "300 vòng, 127 lá, trọng số căn bậc hai":    (dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=20, early_stopping=False), sw_sqrt),
}

tmp = D + r"\_tmp_size.joblib"
b = CATS.index("Benign"); att = [i for i in range(len(CATS)) if i != b]
rows = []
print(f"{'cấu hình':<42}{'Macro-F1':>9}{'FAR%':>7}{'Det%':>7}{'MB':>7} {'vòng':>5}  Web   Brute  DoS   1dòng(ms)  giây", flush=True)
for name, (kw, w) in configs.items():
    t0 = time.time()
    m = HistGradientBoostingClassifier(random_state=SEED, **kw)
    m.fit(Xtr, ytr, sample_weight=w)
    pred = m.predict(Xva)
    macro = f1_score(yva, pred, average="macro")
    _, _, f, _ = precision_recall_fscore_support(yva, pred, labels=CATS, zero_division=0)
    fd = dict(zip(CATS, f))
    cm = confusion_matrix(yva, pred, labels=CATS)
    far = cm[b, att].sum() / cm[b].sum()
    det = 1 - cm[att, b].sum() / cm[att].sum()
    one = []
    for i in range(200):
        row = Xva.iloc[[i]]
        t1 = time.perf_counter(); m.predict(row); one.append((time.perf_counter() - t1) * 1000)
    joblib.dump(m, tmp); size = os.path.getsize(tmp) / 2**20; os.remove(tmp)
    rows.append(dict(config=name, macro_f1=float(macro), false_alarm_rate=float(far), detection_rate=float(det),
                     size_mb=round(size, 2), n_iter=int(m.n_iter_), web_f1=float(fd["Web"]), brute_f1=float(fd["BruteForce"]),
                     dos_f1=float(fd["DoS"]), single_row_ms_median=float(np.median(one)), fit_seconds=round(time.time() - t0)))
    print(f"{name:<42}{macro:>9.4f}{far * 100:>7.2f}{det * 100:>7.2f}{size:>7,.1f} {m.n_iter_:>5}  {fd['Web']:.3f} {fd['BruteForce']:.3f} {fd['DoS']:.3f} {np.median(one):>8.2f} {time.time() - t0:>5.0f}", flush=True)
    del m; gc.collect()

best = max(rows, key=lambda r: r["macro_f1"])
print("\nMacro-F1 cao nhất trong nhóm HGB:", best["config"], f"(Macro-F1={best['macro_f1']:.4f}, {best['size_mb']:,.1f} MB)")
print("Để so sánh: Random Forest (leaf=2) Macro-F1=0.7009, 1821.5 MB")
json.dump({"rows": rows, "best_macro_f1_config": best["config"]},
          open(D + r"\hgb_tuning_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nĐã lưu hgb_tuning_results.json")