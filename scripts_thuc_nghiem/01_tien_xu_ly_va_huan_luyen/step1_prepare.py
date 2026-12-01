import numpy as np, pandas as pd, pyarrow.parquet as pq

PQ_PATH = r"D:\xai-iot-ids\data\raw\kaggle\ciciot2023.parquet"
OUT_DIR = r"D:\doan\processed"
META = ["label", "category", "binary_label", "source_file", "rate_was_infinite"]
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
cat_code = {c: i for i, c in enumerate(CATS)}

pf = pq.ParquetFile(PQ_PATH)
N = pf.metadata.num_rows
FEATURES = [c for c in pf.schema_arrow.names if c not in META]
print("Tổng số dòng:", f"{N:,}", "| số đặc trưng:", len(FEATURES))

# ---- Lượt 1: băm 38 đặc trưng của từng dòng thành 1 con số 64-bit ----
hashes = np.empty(N, dtype=np.uint64)
cats = np.empty(N, dtype=np.int8)
pos = 0
for batch in pf.iter_batches(batch_size=500_000, columns=FEATURES + ["category"]):
    df = batch.to_pandas()
    n = len(df)
    hashes[pos:pos + n] = pd.util.hash_pandas_object(df[FEATURES], index=False).to_numpy()
    cats[pos:pos + n] = df["category"].map(cat_code).to_numpy()
    pos += n
    print("đã băm", f"{pos:,}", "dòng")
assert pos == N

# ---- Tìm nhóm dòng có cùng giá trị đặc trưng ----
order = np.argsort(hashes, kind="stable")
hs, cs = hashes[order], cats[order]
is_start = np.empty(N, dtype=bool)
is_start[0] = True
is_start[1:] = hs[1:] != hs[:-1]
starts = np.flatnonzero(is_start)
gsize = np.diff(np.append(starts, N))
conflict = np.minimum.reduceat(cs, starts) != np.maximum.reduceat(cs, starts)

keep_sorted = np.zeros(N, dtype=bool)
keep_sorted[starts[~conflict]] = True       # giữ 1 dòng đại diện cho mỗi vector không mâu thuẫn
keep = np.zeros(N, dtype=bool)
keep[order[keep_sorted]] = True

print("\n=== KẾT QUẢ LÀM SẠCH ===")
print("Dòng ban đầu            :", f"{N:,}")
print("Dòng trùng bị bỏ        :", f"{int((gsize[~conflict] - 1).sum()):,}")
print("Vector mâu thuẫn nhãn   :", f"{int(conflict.sum()):,}", "(", f"{int(gsize[conflict].sum()):,}", "dòng bị bỏ )")
print("Dòng còn lại            :", f"{int(keep.sum()):,}")
before = np.bincount(cats, minlength=8)
after = np.bincount(cats[keep], minlength=8)
print(f"\n{'nhóm':11s} {'trước':>12s} {'%':>7s} {'sau':>12s} {'%':>7s}")
for i, c in enumerate(CATS):
    print(f"{c:11s} {before[i]:>12,} {before[i]/N*100:6.2f}% {after[i]:>12,} {after[i]/after.sum()*100:6.2f}%")

np.save(OUT_DIR + r"\keep_mask.npy", keep)
print("\nĐã lưu keep_mask.npy")