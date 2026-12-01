import sys, json, time
import numpy as np, pandas as pd, joblib, shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED = 42
PER_CLASS = 5
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]

m = joblib.load(D + r"\final_model.joblib")
classes = list(m.classes_)
te = pd.read_parquet(D + r"\test.parquet", columns=FEATS + ["category"])
sample = pd.concat([g.sample(min(len(g), PER_CLASS), random_state=SEED)
                    for _, g in te.groupby("category")]).reset_index(drop=True)
X = sample[FEATS].astype("float32")
y = sample["category"].to_numpy()
print("Mẫu SHAP:", f"{len(X):,}", "dòng |", dict(pd.Series(y).value_counts()))

expl = shap.TreeExplainer(m)
t0 = time.time()
expl.shap_values(X.iloc[:2], check_additivity=False)
print(f"2 dòng mất {time.time() - t0:.1f}s", flush=True)
t0 = time.time()
sv = expl.shap_values(X, check_additivity=False)
t_all = time.time() - t0
arr = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)   # (dòng, đặc trưng, lớp)
assert arr.shape == (len(X), len(FEATS), len(classes)), arr.shape
print(f"Tính SHAP xong ({t_all:.0f}s)")

# thời gian giải thích 1 dòng (đo thật)
one = []
for i in range(20):
    t0 = time.perf_counter()
    expl.shap_values(X.iloc[[i]], check_additivity=False)
    one.append(time.perf_counter() - t0)
t_one = float(np.median(one))
print(f"Giải thích 1 dòng: trung vị {t_one:.3f} s")

# độ quan trọng toàn cục: trung bình |SHAP| của lớp đúng, trên các dòng thuộc lớp đó
top_by_class, overall = {}, np.zeros(len(FEATS))
print("\n=== 5 ĐẶC TRƯNG ẢNH HƯỞNG NHẤT CHO TỪNG LỚP (mean |SHAP|, trên dòng thuộc lớp đó) ===")
for k, c in enumerate(classes):
    rows = y == c
    v = np.abs(arr[rows, :, k]).mean(axis=0)
    overall += v / len(classes)
    order = np.argsort(-v)[:5]
    top_by_class[c] = [(FEATS[j], round(float(v[j]), 4)) for j in order]
    print(f"{c:<11}" + " | ".join(f"{FEATS[j]} {v[j]:.3f}" for j in order))

order = np.argsort(-overall)
print("\n=== TOÀN CỤC (trung bình qua 8 lớp) ===")
for j in order:
    print(f"{FEATS[j]:<22}{overall[j]:.4f}")

plt.figure(figsize=(8, 6))
plt.barh([FEATS[j] for j in order][::-1], overall[order][::-1])
plt.xlabel("mean |SHAP| (trung bình qua 8 lớp)")
plt.title("Độ quan trọng đặc trưng (SHAP, mô hình cuối)")
plt.tight_layout()
plt.savefig(D + r"\shap_global.png", dpi=150)

json.dump({"features": FEATS, "classes": classes, "sample_per_class": PER_CLASS,
           "overall_mean_abs_shap": {FEATS[j]: float(overall[j]) for j in order},
           "top5_by_class": top_by_class,
           "shap_seconds_total": t_all, "shap_seconds_per_row_median": t_one},
          open(D + r"\shap_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nĐã lưu shap_global.png và shap_results.json")