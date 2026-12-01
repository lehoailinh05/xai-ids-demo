import sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = r"D:\doan\processed"
META = ["label", "category", "binary_label", "source_file", "rate_was_infinite"]
K = 18
CORR_MAX = 0.95
PER_CLASS = 30000
SEED = 42

train = pd.read_parquet(OUT_DIR + r"\train.parquet")
FEATURES = [c for c in train.columns if c not in META]
print("Train:", f"{len(train):,}", "dòng | số cột đặc trưng:", len(FEATURES))

# 0) bỏ đặc trưng nghi rò rỉ nhãn (theo đề cương)
LEAK = ["packet_count", "total_sum", "ack_count", "syn_count", "fin_count", "rst_count"]
leak = [f for f in LEAK if f in FEATURES]
print("Bỏ", len(leak), "đặc trưng nghi rò rỉ nhãn:", leak)
FEATURES = [f for f in FEATURES if f not in leak]

# 1) bỏ đặc trưng hằng số hoặc gần hằng số (một giá trị chiếm >= 99,6% số dòng)
NEAR_CONST = 0.996
const = [f for f in FEATURES if train[f].value_counts(normalize=True).iloc[0] >= NEAR_CONST]
feats = [f for f in FEATURES if f not in const]
print("Bỏ", len(const), "đặc trưng hằng số/gần hằng số:", const)

# 2) xếp hạng bằng Random Forest trên mẫu cân bằng theo lớp
sample = pd.concat([g.sample(min(len(g), PER_CLASS), random_state=SEED)
                    for _, g in train.groupby("category")])
print("Mẫu xếp hạng:", f"{len(sample):,}", "dòng")
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                            class_weight="balanced_subsample", random_state=SEED)
rf.fit(sample[feats], sample["category"])
imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)

# 3) chọn tham lam, bỏ đặc trưng tương quan cao với đặc trưng đã chọn
corr = sample[feats].corr(method="spearman").abs()
selected, dropped = [], []
for f in imp.index:
    hit = [s for s in selected if corr.loc[f, s] >= CORR_MAX]
    if hit:
        dropped.append((f, hit[0], round(float(corr.loc[f, hit[0]]), 3)))
        continue
    selected.append(f)
    if len(selected) == K:
        break

print("\n=== ĐẶC TRƯNG ĐÃ CHỌN ===")
for i, f in enumerate(selected, 1):
    print(f"{i:2d}. {f:<25s} importance={imp[f]:.4f}")
print("\nBị loại vì tương quan >=", CORR_MAX, "(đặc trưng, trùng với, r):")
for d in dropped:
    print("  ", d)
if len(selected) < K:
    print("\nCHÚ Ý: chỉ chọn được", len(selected), "đặc trưng.")

with open(OUT_DIR + r"\selected_features.json", "w", encoding="utf-8") as fh:
    json.dump({"k": len(selected), "selected": selected,
               "leak_removed": leak,
               "constant_removed": const,
               "near_constant_threshold": NEAR_CONST,
               "correlation_threshold": CORR_MAX,
               "ranking": "RandomForest importance, train only, <=30000 rows/class",
               "dropped_for_correlation": dropped}, fh, ensure_ascii=False, indent=2)
print("\nĐã lưu selected_features.json")