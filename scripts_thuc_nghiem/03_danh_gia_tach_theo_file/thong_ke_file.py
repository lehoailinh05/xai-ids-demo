# thong_ke_file.py
# Thống kê từng file nguồn: thuộc lớp nào, bao nhiêu dòng sạch, bao nhiêu dòng đã vào train/val, bao nhiêu ứng viên.
# Chỉ ĐẾM. Không rút tập test, không huấn luyện, không chấm điểm.
import json, os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq

RAW_CANDIDATES = [r"D:\xai-iot-ids\data\raw\kaggle\ciciot2023.parquet",
                  r"D:\xai-iot-ids\archive\ciciot2023.parquet"]
PROC = r"D:\doan\processed"
OUT = r"D:\doan\test_moi"
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
CODE = {c: i for i, c in enumerate(CATS)}
BATCH = 500_000


def dung(msg):
    print("\nDỪNG:", msg)
    sys.exit(1)


raw = next((p for p in RAW_CANDIDATES if os.path.exists(p)), None)
if raw is None:
    dung("không thấy file dữ liệu gốc")
need = [PROC + r"\keep_mask.npy", OUT + r"\pool_file_code.npy", OUT + r"\pool_files_info.json",
        PROC + r"\train_with_source.parquet", PROC + r"\val_with_source.parquet"]
for f in need:
    if not os.path.exists(f):
        dung("không thấy " + f)

keep = np.load(PROC + r"\keep_mask.npy")
tr = pd.read_parquet(PROC + r"\train_with_source.parquet", columns=["src_row"])["src_row"].to_numpy(dtype=np.int64)
va = pd.read_parquet(PROC + r"\val_with_source.parquet", columns=["src_row"])["src_row"].to_numpy(dtype=np.int64)
saved = json.load(open(OUT + r"\pool_files_info.json", encoding="utf-8"))["file_names_by_code"]
pfc = np.load(OUT + r"\pool_file_code.npy").astype(np.int64)
pf = pq.ParquetFile(raw)
N = pf.metadata.num_rows
if len(keep) != N:
    dung("keep_mask.npy không khớp số dòng file gốc")

cat_all = np.empty(N, dtype=np.int8)
file_all = np.empty(N, dtype=np.int16)
names = {}
pos, t0 = 0, time.time()
for batch in pf.iter_batches(batch_size=BATCH, columns=["source_file", "category"]):
    df = batch.to_pandas()
    n = len(df)
    c = df["category"].map(CODE)
    if c.isna().any():
        dung("có nhóm lớp lạ trong dữ liệu gốc")
    cat_all[pos:pos + n] = c.to_numpy(dtype=np.int8)
    codes, uniq = pd.factorize(df["source_file"])
    if (codes < 0).any():
        dung("có dòng thiếu source_file")
    ids = np.array([names.setdefault(u, len(names)) for u in uniq], dtype=np.int64)
    if len(names) > 32000:
        dung("quá nhiều file nguồn so với dự kiến")
    file_all[pos:pos + n] = ids[codes]
    pos += n
    print(f"  đã đọc {pos:,} dòng | {time.time() - t0:,.0f}s", flush=True)
if pos != N:
    dung("đọc được %d dòng, kỳ vọng %d" % (pos, N))

order = sorted(names, key=names.get)
if order != saved:
    dung("mã file khác với lần chạy trước (pool_files_info.json) -> không dùng kết quả này")
nf = len(order)

key = file_all.astype(np.int32) * 8 + cat_all
cnt_all = np.bincount(key, minlength=nf * 8).reshape(nf, 8)
cnt_keep = np.bincount(key[keep], minlength=nf * 8).reshape(nf, 8)
del key
multi = int(((cnt_all > 0).sum(axis=1) > 1).sum())
print(f"\nSố file nguồn: {nf} | số file chứa NHIỀU HƠN 1 lớp: {multi}")

fclass = cnt_all.argmax(axis=1)
tab = pd.DataFrame({
    "file": order,
    "lop": [CATS[k] for k in fclass],
    "dong_goc": cnt_all.sum(axis=1),
    "dong_sach": cnt_keep.sum(axis=1),
    "train": np.bincount(file_all[tr].astype(np.int64), minlength=nf),
    "val": np.bincount(file_all[va].astype(np.int64), minlength=nf),
    "ung_vien": np.bincount(pfc, minlength=nf),
})
tab = tab.sort_values(["lop", "dong_sach"], ascending=[True, False]).reset_index(drop=True)
tab.to_csv(OUT + r"\file_stats.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 200)
print(f"\n{'lớp':11s} {'số file':>8s} {'dòng sạch':>12s} {'file nhỏ nhất':>14s} {'trung vị':>10s} {'file lớn nhất':>14s}")
for name in CATS:
    t = tab[tab["lop"] == name]
    if len(t) == 0:
        continue
    print(f"{name:11s} {len(t):>8,} {t['dong_sach'].sum():>12,} {t['dong_sach'].min():>14,} "
          f"{int(t['dong_sach'].median()):>10,} {t['dong_sach'].max():>14,}")

for name in CATS:
    t = tab[tab["lop"] == name]
    if 0 < len(t) <= 10:
        tot = t["dong_sach"].sum()
        print(f"\n--- {name}: {len(t)} file ---")
        for _, r in t.iterrows():
            print(f"  {r['file'][:42]:42s} sạch {r['dong_sach']:>10,} ({r['dong_sach'] / tot * 100:5.1f}%)"
                  f" | train {r['train']:>9,} | val {r['val']:>8,} | ứng viên {r['ung_vien']:>9,}")

print("\nĐã lưu", OUT + r"\file_stats.csv", "(đủ", nf, "file, mở được bằng Excel)")
print("CHƯA tách file nào, CHƯA huấn luyện, CHƯA chấm điểm gì.")