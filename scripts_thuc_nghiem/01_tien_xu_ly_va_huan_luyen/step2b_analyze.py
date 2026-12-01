import sys, json, time
import numpy as np, pandas as pd, joblib
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix

sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED = 42
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
META = ["label", "category", "binary_label", "source_file", "rate_was_infinite"]
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]

va = pd.read_parquet(D + r"\val.parquet")
yva = va["category"]

# ---- 1) ma trận nhầm lẫn của Random Forest (18 đặc trưng) ----
m = joblib.load(D + r"\model_RandomForest.joblib")
pred = m.predict(va[FEATS].astype("float32"))
cm = confusion_matrix(yva, pred, labels=CATS)
pct = cm / cm.sum(axis=1, keepdims=True) * 100

print("=== MA TRẬN NHẦM LẪN (% của lớp thật; hàng = thật, cột = đoán) ===")
print(f"{'':<12}" + "".join(f"{c[:7]:>8}" for c in CATS))
for i, c in enumerate(CATS):
    print(f"{c:<12}" + "".join(f"{pct[i, j]:>8.1f}" for j in range(len(CATS))))

pairs = [(CATS[i], CATS[j], int(cm[i, j]), pct[i, j])
         for i in range(len(CATS)) for j in range(len(CATS)) if i != j and cm[i, j] > 0]
pairs.sort(key=lambda t: -t[2])
print("\n=== 8 CẶP NHẦM NHIỀU NHẤT (thật -> đoán, số dòng, % lớp thật) ===")
for t, p, n, pc in pairs[:8]:
    print(f"{t:<11} -> {p:<11} {n:>8,}  {pc:>5.1f}%")

# ---- 2) so sánh 18 đặc trưng với toàn bộ 38 đặc trưng ----
ALL = [c for c in pq.ParquetFile(D + r"\train.parquet").schema_arrow.names if c not in META]
tr = pd.read_parquet(D + r"\train.parquet", columns=ALL + ["category"])
print("\nHuấn luyện Random Forest trên", len(ALL), "đặc trưng ...")
t0 = time.time()
rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1,
                            class_weight="balanced_subsample", random_state=SEED)
rf.fit(tr[ALL].astype("float32"), tr["category"])
pred_all = rf.predict(va[ALL].astype("float32"))
f_all = f1_score(yva, pred_all, average="macro")
f_18 = f1_score(yva, pred, average="macro")
print(f"({time.time() - t0:.0f}s)")
print("\n=== SO SÁNH TRÊN VAL (Random Forest) ===")
print(f"18 đặc trưng : Macro-F1 = {f_18:.4f}")
print(f"{len(ALL)} đặc trưng : Macro-F1 = {f_all:.4f}")
print(f"Chênh lệch   : {f_all - f_18:+.4f}")