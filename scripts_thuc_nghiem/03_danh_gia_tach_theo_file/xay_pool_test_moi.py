# xay_pool_test_moi.py
# Xây "tập ứng viên" để trích tập test mới: các dòng của dữ liệu gốc đã qua làm sạch
# nhưng KHÔNG nằm trong mẫu 10% (train/val/test cũ đều lấy từ mẫu này).
# Chỉ đếm theo nhóm lớp. KHÔNG trích tập test, KHÔNG huấn luyện, KHÔNG chấm điểm.
import json, os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq

RAW_CANDIDATES = [r"D:\xai-iot-ids\data\raw\kaggle\ciciot2023.parquet",
                  r"D:\xai-iot-ids\archive\ciciot2023.parquet"]
PROC = r"D:\doan\processed"
OUT = r"D:\doan\test_moi"
DROP = ["binary_label", "source_file", "rate_was_infinite"]   # y như step1b
META = ["label", "category"]                                   # y như step1c
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
CODE = {c: i for i, c in enumerate(CATS)}
FRAC, SEED, BATCH = 0.10, 42, 500_000                          # y như step1b
EXPECT_KEPT = 20_594_872


def dung(msg):
    print("\nDỪNG:", msg)
    sys.exit(1)


raw = next((p for p in RAW_CANDIDATES if os.path.exists(p)), None)
if raw is None:
    dung("không thấy file dữ liệu gốc ở: " + " | ".join(RAW_CANDIDATES))
kmp = PROC + r"\keep_mask.npy"
if not os.path.exists(kmp):
    dung("không thấy " + kmp + " (cần chạy lại step1_prepare.py)")
cs_path = PROC + r"\clean_sample.parquet"
if not os.path.exists(cs_path):
    dung("không thấy " + cs_path)
os.makedirs(OUT, exist_ok=True)

keep = np.load(kmp)
pf = pq.ParquetFile(raw)
N = pf.metadata.num_rows
print("File gốc:", raw, "|", f"{N:,}", "dòng")
if len(keep) != N:
    dung("keep_mask.npy có %d phần tử, file gốc có %d dòng" % (len(keep), N))
if int(keep.sum()) != EXPECT_KEPT:
    dung("keep_mask giữ %s dòng, kỳ vọng %s" % (f"{int(keep.sum()):,}", f"{EXPECT_KEPT:,}"))

cols = [c for c in pf.schema_arrow.names if c not in DROP]
FEATURES = [c for c in cols if c not in META]
print("Số đặc trưng:", len(FEATURES))

# ---- Một lượt qua dữ liệu gốc: lặp lại ĐÚNG phép lấy mẫu của step1b ----
samp_h, pool_h, pool_pos, pool_cat = [], [], [], []
cleaned = np.zeros(8, dtype=np.int64)
sampled = np.zeros(8, dtype=np.int64)
pos, t0 = 0, time.time()
for i, batch in enumerate(pf.iter_batches(batch_size=BATCH, columns=cols)):
    df = batch.to_pandas()
    n = len(df)
    start = pos
    pos += n
    d = df[keep[start:pos]]                                       # 1) dòng đã làm sạch
    if len(d) == 0:
        continue
    s = d.groupby("category", group_keys=False).sample(frac=FRAC, random_state=SEED + i)  # 2) mẫu 10%
    p = d.drop(index=s.index)                                     # phần còn lại = ứng viên
    gpos = start + p.index.to_numpy(dtype=np.int64)               # vị trí dòng trong file gốc
    for part in (s, p):
        for c in FEATURES:
            if part[c].dtype == "float64":
                part[c] = part[c].astype("float32")
    samp_h.append(pd.util.hash_pandas_object(s[FEATURES], index=False).to_numpy())
    pool_h.append(pd.util.hash_pandas_object(p[FEATURES], index=False).to_numpy())
    pool_pos.append(gpos)
    pc = p["category"].map(CODE)
    if pc.isna().any():
        dung("có nhóm lớp lạ trong dữ liệu: " + str(p.loc[pc.isna(), "category"].unique()[:5]))
    pool_cat.append(pc.to_numpy(dtype=np.int8))
    cleaned += np.bincount(d["category"].map(CODE).to_numpy(dtype=np.int64), minlength=8)
    sampled += np.bincount(s["category"].map(CODE).to_numpy(dtype=np.int64), minlength=8)
    print(f"  đã xử lý {pos:,} dòng | {time.time() - t0:,.0f}s", flush=True)
if pos != N:
    dung("đọc được %d dòng, kỳ vọng %d" % (pos, N))

samp_h = np.concatenate(samp_h)
pool_h = np.concatenate(pool_h)
pool_pos = np.concatenate(pool_pos)
pool_cat = np.concatenate(pool_cat)

# ---- Kiểm chứng: mẫu lặp lại phải KHỚP TỪNG DÒNG với clean_sample.parquet ----
cs = pd.read_parquet(cs_path, columns=FEATURES)
cs_h = pd.util.hash_pandas_object(cs[FEATURES], index=False).to_numpy()
del cs
if len(cs_h) != len(samp_h):
    dung("mẫu lặp lại có %s dòng, clean_sample.parquet có %s dòng -> KHÔNG khớp, không dùng được tập ứng viên"
         % (f"{len(samp_h):,}", f"{len(cs_h):,}"))
bad = np.flatnonzero(cs_h != samp_h)
if bad.size:
    dung("mẫu lặp lại lệch ở %s dòng (dòng đầu tiên: %d) -> KHÔNG khớp, không dùng được tập ứng viên"
         % (f"{bad.size:,}", int(bad[0])))
print(f"\nKIỂM CHỨNG ĐẠT: mẫu lặp lại khớp {len(cs_h):,}/{len(cs_h):,} dòng với clean_sample.parquet")

# ---- Loại ứng viên trùng vector 38 đặc trưng với mẫu (sau khi ép float32) ----
in_sample = np.isin(pool_h, np.unique(cs_h))
# ---- Loại mâu thuẫn nhãn / trùng NỘI BỘ ứng viên (như step1c), chỉ xét dòng còn lại ----
idx = np.flatnonzero(~in_sample)
h, c = pool_h[idx], pool_cat[idx]
order = np.argsort(h, kind="stable")
hs, cc = h[order], c[order]
is_start = np.ones(len(hs), dtype=bool)
is_start[1:] = hs[1:] != hs[:-1]
starts = np.flatnonzero(is_start)
conflict = np.minimum.reduceat(cc, starts) != np.maximum.reduceat(cc, starts)
keep_sorted = np.zeros(len(hs), dtype=bool)
keep_sorted[starts[~conflict]] = True                  # giữ 1 đại diện của vector không mâu thuẫn
final_local = np.zeros(len(hs), dtype=bool)
final_local[order[keep_sorted]] = True
final = np.zeros(len(pool_h), dtype=bool)
final[idx[final_local]] = True
cd_removed = ~in_sample & ~final                       # mâu thuẫn hoặc trùng nội bộ

pool_before = np.bincount(pool_cat, minlength=8)
ov = np.bincount(pool_cat[in_sample], minlength=8)
cdr = np.bincount(pool_cat[cd_removed], minlength=8)
fin = np.bincount(pool_cat[final], minlength=8)

np.save(OUT + r"\pool_positions.npy", pool_pos[final])
np.save(OUT + r"\pool_category.npy", pool_cat[final])
np.save(OUT + r"\pool_hash38.npy", pool_h[final])

old = {}
tp = PROC + r"\test.parquet"
if os.path.exists(tp):
    vc = pd.read_parquet(tp, columns=["category"])["category"].value_counts()
    old = {k: int(v) for k, v in vc.items()}

print(f"\n{'nhóm':11s} {'đã sạch':>11s} {'mẫu 10%':>10s} {'còn lại':>11s} {'trùng mẫu':>10s} {'mâu thuẫn/trùng':>16s} {'ỨNG VIÊN':>11s} {'test cũ':>9s}")
for k, name in enumerate(CATS):
    print(f"{name:11s} {cleaned[k]:>11,} {sampled[k]:>10,} {pool_before[k]:>11,} {ov[k]:>10,} {cdr[k]:>16,} {fin[k]:>11,} {old.get(name, 0):>9,}")
print(f"{'TỔNG':11s} {cleaned.sum():>11,} {sampled.sum():>10,} {pool_before.sum():>11,} {ov.sum():>10,} {cdr.sum():>16,} {fin.sum():>11,} {sum(old.values()):>9,}")

info = {"raw_file": raw, "raw_rows": int(N), "frac": FRAC, "seed": SEED, "batch": BATCH,
        "pandas": pd.__version__, "numpy": np.__version__,
        "replay_matches_clean_sample_rows": int(len(cs_h)),
        "per_class": {n: {"cleaned": int(cleaned[k]), "sampled": int(sampled[k]), "pool_before": int(pool_before[k]),
                          "same_vector_as_sample": int(ov[k]), "conflict_or_duplicate_in_pool": int(cdr[k]),
                          "candidates": int(fin[k]), "old_test": int(old.get(n, 0))} for k, n in enumerate(CATS)},
        "candidates_total": int(fin.sum())}
json.dump(info, open(OUT + r"\pool_info.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nĐã lưu pool_positions.npy, pool_category.npy, pool_hash38.npy, pool_info.json vào", OUT)
print("CHƯA trích tập test, CHƯA chấm điểm gì.")