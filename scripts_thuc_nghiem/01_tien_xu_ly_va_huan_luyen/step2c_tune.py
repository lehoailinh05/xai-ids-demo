import sys, os, json, time, gc
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED = 42
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]
TOL = 0.005   # quy tắc đề cương: nhẹ nhất trong phạm vi 0,005 Macro-F1 so với cấu hình tốt nhất

tr = pd.read_parquet(D + r"\train.parquet", columns=FEATS + ["category"])
va = pd.read_parquet(D + r"\val.parquet", columns=FEATS + ["category"])
Xtr, ytr = tr[FEATS].astype("float32"), tr["category"]
Xva, yva = va[FEATS].astype("float32"), va["category"]

bs = "balanced_subsample"
configs = {
    "base (leaf=2)":             dict(n_estimators=100, min_samples_leaf=2,  max_features="sqrt", class_weight=bs),
    "leaf=5":                    dict(n_estimators=100, min_samples_leaf=5,  max_features="sqrt", class_weight=bs),
    "leaf=10":                   dict(n_estimators=100, min_samples_leaf=10, max_features="sqrt", class_weight=bs),
    "leaf=20":                   dict(n_estimators=100, min_samples_leaf=20, max_features="sqrt", class_weight=bs),
    "leaf=50":                   dict(n_estimators=100, min_samples_leaf=50, max_features="sqrt", class_weight=bs),
    "max_features=0.5 (leaf=2)": dict(n_estimators=100, min_samples_leaf=2,  max_features=0.5,    class_weight=bs),
    "50 cây, leaf=5":            dict(n_estimators=50,  min_samples_leaf=5,  max_features="sqrt", class_weight=bs),
}

tmp = D + r"\_tmp_size.joblib"
b = CATS.index("Benign"); att = [i for i in range(len(CATS)) if i != b]
rows = []
print(f"{'cấu hình':<28}{'Macro-F1':>9}{'FAR%':>7}{'Det%':>7}{'MB':>9}  Web   Brute  DoS   giây", flush=True)
for name, kw in configs.items():
    t0 = time.time()
    m = RandomForestClassifier(n_jobs=-1, random_state=SEED, **kw)
    m.fit(Xtr, ytr)
    pred = m.predict(Xva)
    macro = f1_score(yva, pred, average="macro")
    _, _, f, _ = precision_recall_fscore_support(yva, pred, labels=CATS, zero_division=0)
    fd = dict(zip(CATS, f))
    cm = confusion_matrix(yva, pred, labels=CATS)
    far = cm[b, att].sum() / cm[b].sum()
    det = 1 - cm[att, b].sum() / cm[att].sum()
    joblib.dump(m, tmp); size = os.path.getsize(tmp) / 2**20; os.remove(tmp)
    rows.append(dict(config=name, macro_f1=float(macro), false_alarm_rate=float(far), detection_rate=float(det),
                     size_mb=round(size, 1), web_f1=float(fd["Web"]), brute_f1=float(fd["BruteForce"]),
                     dos_f1=float(fd["DoS"]), fit_seconds=round(time.time() - t0)))
    print(f"{name:<28}{macro:>9.4f}{far * 100:>7.2f}{det * 100:>7.2f}{size:>9,.1f}  {fd['Web']:.3f} {fd['BruteForce']:.3f} {fd['DoS']:.3f} {time.time() - t0:>4.0f}", flush=True)
    del m; gc.collect()

best = max(rows, key=lambda r: r["macro_f1"])
eligible = [r for r in rows if r["macro_f1"] >= best["macro_f1"] - TOL]
light = min(eligible, key=lambda r: r["size_mb"])
print("\nMacro-F1 cao nhất trên val:", best["config"], f"(Macro-F1={best['macro_f1']:.4f}, {best['size_mb']:,.1f} MB)")
print(f"Theo quy tắc 'nhẹ nhất trong phạm vi {TOL} Macro-F1':", light["config"],
      f"(Macro-F1={light['macro_f1']:.4f}, {light['size_mb']:,.1f} MB)")
json.dump({"rule": f"nhẹ nhất trong phạm vi {TOL} Macro-F1 so với cấu hình tốt nhất, chọn trên val",
           "best_macro_f1_config": best["config"], "chosen_by_rule": light["config"], "rows": rows},
          open(D + r"\tuning_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nĐã lưu tuning_results.json")