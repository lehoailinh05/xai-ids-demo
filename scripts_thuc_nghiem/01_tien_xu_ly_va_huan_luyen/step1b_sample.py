import json, numpy as np, pandas as pd, pyarrow.parquet as pq

PQ_PATH = r"D:\xai-iot-ids\data\raw\kaggle\ciciot2023.parquet"
OUT_DIR = r"D:\doan\processed"
DROP = ["binary_label", "source_file", "rate_was_infinite"]   # không dùng làm đặc trưng
FRAC = 0.10        # CÙNG một tỷ lệ cho mọi lớp
SEED = 42

keep = np.load(OUT_DIR + r"\keep_mask.npy")
pf = pq.ParquetFile(PQ_PATH)
N = pf.metadata.num_rows
assert len(keep) == N, "keep_mask.npy không khớp với file parquet"
cols = [c for c in pf.schema_arrow.names if c not in DROP]

parts, pos = [], 0
for i, batch in enumerate(pf.iter_batches(batch_size=500_000, columns=cols)):
    df = batch.to_pandas()
    n = len(df)
    df = df[keep[pos:pos + n]]                     # 1) chỉ giữ dòng đã làm sạch
    pos += n
    df = df.groupby("category", group_keys=False).sample(frac=FRAC, random_state=SEED + i)   # 2) lấy mẫu mỗi lớp cùng tỷ lệ
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    parts.append(df)
    print("đã xử lý", f"{pos:,}", "dòng | mẫu hiện có", f"{sum(len(p) for p in parts):,}")

sample = pd.concat(parts, ignore_index=True)
sample.to_parquet(OUT_DIR + r"\clean_sample.parquet", index=False)

cnt = sample["category"].value_counts()
print("\n=== MẪU SAU LÀM SẠCH ===")
print("Tổng số dòng:", f"{len(sample):,}")
for k, v in cnt.items():
    print(f"  {k:11s} {v:>10,}  {v / len(sample) * 100:6.2f}%")
json.dump({"frac": FRAC, "seed": SEED, "rows": int(len(sample)),
           "class_counts": {k: int(v) for k, v in cnt.items()}},
          open(OUT_DIR + r"\sample_info.json", "w", encoding="utf-8"), indent=1)
print("\nĐã lưu clean_sample.parquet và sample_info.json")