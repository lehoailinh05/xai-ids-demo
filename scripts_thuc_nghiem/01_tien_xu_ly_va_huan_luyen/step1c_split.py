import json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

OUT_DIR = r"D:\doan\processed"
SEED = 42
META = ["label", "category"]

df = pd.read_parquet(OUT_DIR + r"\clean_sample.parquet")
FEATURES = [c for c in df.columns if c not in META]
print("Số dòng:", f"{len(df):,}", "| số đặc trưng:", len(FEATURES))

# ---- Loại lại dòng trùng/mâu thuẫn xuất hiện sau khi ép float32 ----
n0 = len(df)
h = pd.util.hash_pandas_object(df[FEATURES], index=False)
df = df.assign(_h=h.to_numpy())
conflict = df.groupby("_h")["category"].transform("nunique") > 1
n_conf = int(conflict.sum())
df = df[~conflict].drop_duplicates(subset="_h").drop(columns="_h").reset_index(drop=True)
n_dup = n0 - n_conf - len(df)
print("Sau khi ép float32: bỏ", f"{n_conf:,}", "dòng mâu thuẫn và", f"{n_dup:,}", "dòng trùng; còn", f"{len(df):,}")

# ---- Chia 70/15/15 theo tầng (stratify) theo nhóm nhãn ----
train, temp = train_test_split(df, test_size=0.30, stratify=df["category"], random_state=SEED)
val, test = train_test_split(temp, test_size=0.50, stratify=temp["category"], random_state=SEED)
sets = {"train": train, "val": val, "test": test}
for name, d in sets.items():
    d.reset_index(drop=True).to_parquet(OUT_DIR + "\\" + name + ".parquet", index=False)

# ---- Bảng số mẫu theo lớp ----
cats = sorted(df["category"].unique())
print(f"\n{'nhóm':11s} {'train':>10s} {'val':>9s} {'test':>9s}   (% trong từng tập)")
counts = {n: d["category"].value_counts() for n, d in sets.items()}
for c in cats:
    print(f"{c:11s} {counts['train'][c]:>10,} {counts['val'][c]:>9,} {counts['test'][c]:>9,}   "
          f"{counts['train'][c] / len(train) * 100:5.2f}% {counts['val'][c] / len(val) * 100:5.2f}% {counts['test'][c] / len(test) * 100:5.2f}%")
print(f"{'TỔNG':11s} {len(train):>10,} {len(val):>9,} {len(test):>9,}")

# ---- Kiểm tra trùng 38 đặc trưng giữa các tập (kỳ vọng = 0) ----
H = {n: pd.util.hash_pandas_object(d[FEATURES], index=False).to_numpy() for n, d in sets.items()}
overlap = {"train_val": int(np.intersect1d(H["train"], H["val"]).size),
           "train_test": int(np.intersect1d(H["train"], H["test"]).size),
           "val_test": int(np.intersect1d(H["val"], H["test"]).size)}
dup_in = {n: int(len(h) - np.unique(h).size) for n, h in H.items()}
print("\nVector đặc trưng trùng giữa các tập:", overlap)
print("Dòng trùng trong từng tập         :", dup_in)

report = {
    "extra_cleaning_after_float32": {"rows_before": n0, "conflict_rows_removed": n_conf, "duplicates_removed": n_dup},
    "source": "CICIoT2023 (bản parquet Kaggle), 46,776,697 dòng, 34 nhãn gộp thành 8 nhóm",
    "cleaning": {   # SỐ NÀY CHÉP TỪ KẾT QUẢ PHẦN 1
        "rows_raw": 46776697, "duplicates_removed": 12374104,
        "conflict_vectors": 461372, "conflict_rows_removed": 13807721,
        "rows_after_cleaning": 20594872},
    "sampling": {"fraction_each_class": 0.10, "seed": SEED, "rows_sampled": int(len(df))},
    "split": {"train": 0.70, "val": 0.15, "test": 0.15, "stratify_by": "category", "seed": SEED},
    "class_counts": {n: {k: int(v) for k, v in c.items()} for n, c in counts.items()},
    "overlap_exact_feature_vectors": overlap,
    "duplicates_within_set": dup_in,
    "feature_columns": FEATURES,
    "label_columns_not_used_as_features": META,
}
json.dump(report, open(OUT_DIR + r"\data_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nĐã lưu train.parquet, val.parquet, test.parquet và data_report.json")