# huan_luyen_hgb_b_file.py
# Huấn luyện HGB_B trên train MỚI (đã bỏ các file giữ lại), dùng ĐÚNG cấu hình HGB_B của step3_final.py.
# Chỉ đọc train và val. KHÔNG đọc test, KHÔNG chấm test. Không chỉnh tham số trên dữ liệu mới.
import hashlib, json, os, platform, sys, time
import numpy as np, pandas as pd, joblib, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\tach_file"
SEED = 42
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]
# Chép NGUYÊN từ step3_final.py (HGB_PARAMS["HGB_B"]):
ES = dict(early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
HGB_B = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, l2_regularization=1.0, **ES)
MODEL = D + r"\model_HGB_B.joblib"
RESULT = D + r"\val_metrics_HGB_B.json"

if os.path.exists(MODEL) and "--ghi-de" not in sys.argv:
    sys.exit("DỪNG: đã có " + MODEL + " (mô hình này đã huấn luyện xong; không cần chạy lại).")

tr = pd.read_parquet(D + r"\train.parquet", columns=FEATS + ["category"])
va = pd.read_parquet(D + r"\val.parquet", columns=FEATS + ["category"])
Xtr, ytr = tr[FEATS].astype("float32"), tr["category"]
Xva, yva = va[FEATS].astype("float32"), va["category"]
print("Train:", f"{len(Xtr):,}", "dòng | Val:", f"{len(Xva):,}", "dòng | số đặc trưng:", len(FEATS))
print("Đặc trưng:", FEATS)
print("Bắt đầu huấn luyện HGB_B (có thể mất vài phút đến hơn chục phút)...", flush=True)

t0 = time.time()
m = HistGradientBoostingClassifier(random_state=SEED, **HGB_B).fit(Xtr, ytr)
fit_s = time.time() - t0
print(f"Đã huấn luyện HGB_B: {m.n_iter_} vòng ({fit_s:.0f}s)", flush=True)
joblib.dump(m, MODEL)
size_mb = os.path.getsize(MODEL) / 2**20

pred = m.predict(Xva)
p, r, f, s = precision_recall_fscore_support(yva, pred, labels=CATS, zero_division=0)
macro = f1_score(yva, pred, average="macro")
acc = accuracy_score(yva, pred)
cm = confusion_matrix(yva, pred, labels=CATS)
b = CATS.index("Benign")
att = [i for i in range(len(CATS)) if i != b]
far = cm[b, att].sum() / cm[b].sum()
det = 1 - cm[att, b].sum() / cm[att].sum()

print("\n=== KẾT QUẢ TRÊN VAL MỚI (chưa đụng test) ===")
print(f"Macro-F1 {macro:.4f} | Accuracy {acc:.4f} | FAR {far * 100:.2f}% | Detection {det * 100:.2f}% | {size_mb:.1f} MB")
print(f"{'lớp':<12}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
for i, c in enumerate(CATS):
    print(f"{c:<12}{p[i]:>10.4f}{r[i]:>9.4f}{f[i]:>8.4f}{int(s[i]):>9,}")
pairs = sorted([(CATS[i], CATS[j], int(cm[i, j]), float(cm[i, j] / cm[i].sum() * 100))
                for i in range(len(CATS)) for j in range(len(CATS)) if i != j and cm[i, j] > 0], key=lambda t: -t[2])
print("\n5 cặp nhầm nhiều nhất (thật -> đoán, số dòng, % lớp thật):")
for t, q, n, pc in pairs[:5]:
    print(f"  {t:<11} -> {q:<11} {n:>8,}  {pc:>5.1f}%")

sha = hashlib.sha256(open(MODEL, "rb").read()).hexdigest()
json.dump({"model": "HGB_B", "params": {k: v for k, v in HGB_B.items()}, "seed": SEED, "features": FEATS,
           "train_rows": int(len(Xtr)), "val_rows": int(len(Xva)), "n_iter": int(m.n_iter_), "fit_seconds": round(fit_s),
           "model_file_mb": round(size_mb, 2), "model_sha256": sha,
           "val": {"macro_f1": float(macro), "accuracy": float(acc), "far": float(far), "detection": float(det),
                   "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                                 for i, c in enumerate(CATS)}, "confusion_matrix": cm.tolist()},
           "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                           "numpy": np.__version__, "pandas": pd.__version__},
           "note": "Chỉ đọc train/val mới (tách theo file). KHÔNG đọc test. Số val mang tính thăm dò."},
          open(RESULT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nĐã lưu", MODEL, "và", RESULT)
print("CHƯA đọc test, CHƯA chấm test.")