# dung_train_val_moi.py
# Dựng train/val MỚI bằng cách bỏ mọi dòng thuộc các file nguồn đã giữ lại (test + dự phòng).
# Ghi vào thư mục riêng D:\doan\tach_file, KHÔNG đụng vào D:\doan\processed. KHÔNG huấn luyện, KHÔNG chấm điểm.
import datetime, json, os, sys
import numpy as np, pandas as pd

PROC = r"D:\doan\processed"
TEST_DIR = r"D:\doan\test_moi"
NEW = r"D:\doan\tach_file"
STEP1D_CANDIDATES = [r"D:\doan\demo\step1d_select.py", r"D:\doan\step1d_select.py"]
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]


def dung(msg):
    print("\nDỪNG:", msg)
    sys.exit(1)


for f in [TEST_DIR + r"\held_out_files.json", TEST_DIR + r"\file_stats.csv"] + \
         [PROC + "\\" + s + e for s in ("train", "val") for e in (".parquet", "_with_source.parquet")]:
    if not os.path.exists(f):
        dung("không thấy " + f)

held = json.load(open(TEST_DIR + r"\held_out_files.json", encoding="utf-8"))
out_files = {f for d in (held["test_files"], held["reserve_files"]) for v in d.values() for f in v}
all_files = set(pd.read_csv(TEST_DIR + r"\file_stats.csv", encoding="utf-8-sig")["file"])
print("Seed chọn file:", held["seed"], "| tạo lúc:", held["created"])
print("Số file bị loại khỏi train/val (test + dự phòng):", len(out_files))
if not out_files <= all_files:
    dung("có tên file trong held_out_files.json không có trong file_stats.csv")
os.makedirs(NEW, exist_ok=True)

info = {}
for split in ("train", "val"):
    a = pd.read_parquet(PROC + "\\" + split + ".parquet")
    b = pd.read_parquet(PROC + "\\" + split + "_with_source.parquet")
    if len(a) != len(b):
        dung(f"{split}.parquet có {len(a):,} dòng, {split}_with_source.parquet có {len(b):,} dòng")
    miss = [c for c in a.columns if c not in b.columns] + (["source_file"] if "source_file" not in b.columns else [])
    if miss:
        dung(f"{split}_with_source.parquet thiếu cột: {miss}. Cột hiện có: {list(b.columns)}")
    feat = [c for c in a.columns if c not in ("label", "category")]
    same = np.array_equal(a[feat].to_numpy(dtype=np.float64), b[feat].to_numpy(dtype=np.float64), equal_nan=True) \
        and bool((a["category"].astype(str).to_numpy() == b["category"].astype(str).to_numpy()).all())
    if not same:
        dung(f"{split}.parquet và {split}_with_source.parquet KHÔNG cùng thứ tự dòng/giá trị -> không lọc an toàn được")
    unknown = set(b["source_file"].unique()) - all_files
    if unknown:
        dung(f"{split}_with_source có {len(unknown)} tên file lạ, ví dụ: {sorted(unknown)[:2]}")
    drop = b["source_file"].isin(out_files).to_numpy()
    kept = a[~drop].reset_index(drop=True)
    kept.to_parquet(NEW + "\\" + split + ".parquet", index=False)

    before = a["category"].value_counts()
    after = kept["category"].value_counts()
    print(f"\n=== {split.upper()}: {len(a):,} -> {len(kept):,} dòng (bỏ {int(drop.sum()):,}) ===")
    print(f"{'lớp':11s} {'trước':>10s} {'sau':>10s} {'bỏ %':>7s} {'khớp danh sách':>16s}")
    key = split + "_after"
    for c in CATS:
        n0, n1 = int(before.get(c, 0)), int(after.get(c, 0))
        exp = held["counts"][c][key]
        ok = "khớp" if exp == n1 else f"LỆCH (kỳ vọng {exp:,})"
        print(f"{c:11s} {n0:>10,} {n1:>10,} {(1 - n1 / n0) * 100 if n0 else 0:>6.1f}% {ok:>16s}")
        if exp != n1:
            dung(f"số dòng {c} còn lại của {split} không khớp held_out_files.json")
    info[split] = {"before": len(a), "after": len(kept), "removed": int(drop.sum()),
                   "per_class_after": {c: int(after.get(c, 0)) for c in CATS}}
    # chắc chắn không còn dòng nào của file giữ lại
    if b.loc[~drop, "source_file"].isin(out_files).any():
        dung("vẫn còn dòng của file giữ lại trong " + split)
print("\nKIỂM CHỨNG ĐẠT: không còn dòng nào của file giữ lại; số dòng từng lớp khớp held_out_files.json")

json.dump({"created": datetime.datetime.now().isoformat(timespec="seconds"), "held_out_seed": held["seed"],
           "files_removed": len(out_files), **info},
          open(NEW + r"\build_info.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ---- Bản step1d_select cho thư mục mới (chỉ đổi OUT_DIR, bản gốc giữ nguyên) ----
old_line = 'OUT_DIR = r"D:\\doan\\processed"'
src_path = next((p for p in STEP1D_CANDIDATES if os.path.exists(p)), None)
if src_path is None:
    print("\nKhông tìm thấy step1d_select.py ở:", " | ".join(STEP1D_CANDIDATES))
    print("Hãy nhắn tôi đường dẫn file đó.")
else:
    code = open(src_path, encoding="utf-8").read()
    if old_line not in code:
        print("\nstep1d_select.py không có đúng dòng", old_line, "-> hãy nhắn tôi.")
    else:
        open(NEW + r"\step1d_select_file.py", "w", encoding="utf-8").write(
            code.replace(old_line, 'OUT_DIR = r"D:\\doan\\tach_file"'))
        print("\nĐã tạo", NEW + r"\step1d_select_file.py", "(từ", src_path + ", chỉ đổi OUT_DIR)")
print("Đã lưu train.parquet, val.parquet, build_info.json vào", NEW)
print("CHƯA huấn luyện, CHƯA chấm điểm gì.")