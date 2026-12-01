import sys, os, json, time
import numpy as np, pandas as pd, joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight

sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED = 42
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]
print("Số đặc trưng:", len(FEATS))

tr = pd.read_parquet(D + r"\train.parquet", columns=FEATS + ["category"])
va = pd.read_parquet(D + r"\val.parquet", columns=FEATS + ["category"])
Xtr, ytr = tr[FEATS].astype("float32"), tr["category"]
Xva, yva = va[FEATS].astype("float32"), va["category"]
print("Train:", f"{len(Xtr):,}", "| Val:", f"{len(Xva):,}")

sw = compute_sample_weight("balanced", ytr)

models = {
    "DecisionTree": DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=SEED),
    "RandomForest": RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1,
                                           class_weight="balanced_subsample", random_state=SEED),
    "ExtraTrees": ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1,
                                       class_weight="balanced_subsample", random_state=SEED),
    # HGB có trọng số cân bằng (như lần chạy trước) và HGB không trọng số để so sánh công bằng
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1,
                                                           random_state=SEED),
    "HistGradientBoosting_noW": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1,
                                                               random_state=SEED),
}

results = {}
for name, m in models.items():
    print("\n=====", name, "=====")
    t0 = time.time()
    if name == "HistGradientBoosting":
        m.fit(Xtr, ytr, sample_weight=sw)
    else:
        m.fit(Xtr, ytr)
    t_fit = time.time() - t0

    t0 = time.time()
    pred = m.predict(Xva)
    t_pred = time.time() - t0

    # độ trễ 1 dòng (đo trung vị trên 200 dòng)
    if hasattr(m, "n_jobs"):
        m.set_params(n_jobs=1)
    one = []
    for i in range(200):
        row = Xva.iloc[[i]]
        t0 = time.perf_counter()
        m.predict(row)
        one.append((time.perf_counter() - t0) * 1000)
    if hasattr(m, "n_jobs"):
        m.set_params(n_jobs=-1)

    p, r, f, s = precision_recall_fscore_support(yva, pred, labels=CATS, zero_division=0)
    macro = f1_score(yva, pred, average="macro")
    cm = confusion_matrix(yva, pred, labels=CATS)
    b = CATS.index("Benign")
    att = [i for i in range(len(CATS)) if i != b]
    far = cm[b, att].sum() / cm[b].sum()            # báo động giả: Benign bị báo là tấn công
    det = 1 - cm[att, b].sum() / cm[att].sum()      # tỷ lệ phát hiện: tấn công không bị đoán là Benign
    res = {
        "macro_f1": macro,
        "false_alarm_rate": float(far),
        "detection_rate": float(det),
        "weighted_f1": f1_score(yva, pred, average="weighted"),
        "accuracy": accuracy_score(yva, pred),
        "train_seconds": round(t_fit, 1),
        "batch_ms_per_row": round(t_pred / len(Xva) * 1000, 5),
        "single_row_ms_median": round(float(np.median(one)), 3),
        "per_class": {c: {"precision": round(p[i], 4), "recall": round(r[i], 4),
                          "f1": round(f[i], 4), "support": int(s[i])} for i, c in enumerate(CATS)},
        "confusion_matrix": cm.tolist(),
    }
    print(f"Macro-F1={macro:.4f} | Weighted-F1={res['weighted_f1']:.4f} | Acc={res['accuracy']:.4f}")
    print(f"Báo động giả={far * 100:.2f}% | Tỷ lệ phát hiện={det * 100:.2f}%")
    print(f"Huấn luyện {t_fit:.0f}s | suy luận lô {res['batch_ms_per_row']:.5f} ms/dòng | 1 dòng {res['single_row_ms_median']:.3f} ms")
    print(f"{'lớp':<12}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    for c in CATS:
        d = res["per_class"][c]
        print(f"{c:<12}{d['precision']:>10.4f}{d['recall']:>9.4f}{d['f1']:>8.4f}{d['support']:>9,}")
    path = D + rf"\model_{name}.joblib"
    joblib.dump(m, path)
    res["model_mb"] = round(os.path.getsize(path) / 2**20, 1)
    results[name] = res
    print(f"Dung lượng mô hình: {res['model_mb']:,.1f} MB")

with open(D + r"\val_results.json", "w", encoding="utf-8") as fh:
    json.dump({"features": FEATS, "classes": CATS, "val_results": results}, fh, ensure_ascii=False, indent=2)

print("\n=== TÓM TẮT TRÊN VAL ===")
print(f"{'mô hình':<26}{'Macro-F1':>9}{'Acc':>8}{'FAR%':>7}{'Det%':>7}{'MB':>9}{'ms/dòng(lô)':>13}")
for n, r in results.items():
    print(f"{n:<26}{r['macro_f1']:>9.4f}{r['accuracy']:>8.4f}{r['false_alarm_rate'] * 100:>7.2f}{r['detection_rate'] * 100:>7.2f}{r['model_mb']:>9,.1f}{r['batch_ms_per_row']:>13.5f}")
print("\nĐã lưu val_results.json và các file model_*.joblib")