# rut_test_theo_file.py
# RÚT tập test tách theo file, theo kế hoạch ĐÃ KHÓA trong D:\doan\tach_file\config_lock.json.
# Chỉ chọn dòng và lưu lại. KHÔNG nạp mô hình, KHÔNG dự đoán, KHÔNG chấm điểm. Chạy MỘT lần; từ chối chạy lại.
import datetime, hashlib, json, os, platform, sys, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")

RAW_CANDIDATES = [r"D:\xai-iot-ids\data\raw\kaggle\ciciot2023.parquet",
                  r"D:\xai-iot-ids\archive\ciciot2023.parquet"]
PROC = r"D:\doan\processed"
TEST_DIR = r"D:\doan\test_moi"
TACH = r"D:\doan\tach_file"
BATCH = 500_000                                                # như các script trước
DROP = ["binary_label", "source_file", "rate_was_infinite"]    # như step1b
META = ["label", "category"]                                   # như step1c
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
CODE = {c: i for i, c in enumerate(CATS)}


def J(d, n):
    return os.path.join(d, n)


LOCK, LOCK_SHA = J(TACH, "config_lock.json"), J(TACH, "config_lock.sha256.txt")
OUT_PQ, OUT_INFO = J(TEST_DIR, "test_theo_file.parquet"), J(TEST_DIR, "test_theo_file_info.json")
RESULTS = J(TEST_DIR, "test_results_theo_file.json")


def dung(msg):
    print("\nDỪNG:", msg)
    sys.exit(1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def to32(df):
    """Ép float64 -> float32 từng cột, ĐÚNG như step1b và xay_pool_test_moi.py (băm phụ thuộc kiểu dữ liệu)."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    return df


# ---- 0. Chỉ chạy khi đã khóa và test chưa được rút ----
for f in (OUT_PQ, OUT_INFO, RESULTS):
    if os.path.exists(f):
        dung("đã có " + f + " — tập test đã được rút. Không rút lại. "
             "Nếu lần rút trước báo lỗi giữa chừng, chụp màn hình gửi tôi, đừng tự xóa file.")
for f in (LOCK, LOCK_SHA):
    if not os.path.exists(f):
        dung("chưa khóa cấu hình: không thấy " + f + " (hãy chạy khoa_cau_hinh.py trước)")
lock_sha = sha(LOCK)
if lock_sha != open(LOCK_SHA, encoding="utf-8").read().split()[0]:
    dung("config_lock.json đã bị sửa sau khi khóa (mã băm không khớp config_lock.sha256.txt)")
lock = json.load(open(LOCK, encoding="utf-8"))
SEED, CAP = int(lock["test_plan"]["seed_rut_test"]), int(lock["test_plan"]["cap_per_class"])
FEATS18 = lock["features"]

locked_inputs = {"train.parquet": J(TACH, "train.parquet"), "val.parquet": J(TACH, "val.parquet"),
                 "selected_features.json": J(TACH, "selected_features.json"),
                 "held_out_files.json": J(TEST_DIR, "held_out_files.json"), "pool_info.json": J(TEST_DIR, "pool_info.json")}
pool_files = {n: J(TEST_DIR, n) for n in ("pool_positions.npy", "pool_category.npy", "pool_hash38.npy",
                                          "pool_file_code.npy", "pool_files_info.json")}
models = {m: lock["models"][m] for m in ("HGB_B", "cw_sqrt")}
for p in list(locked_inputs.values()) + list(pool_files.values()) + [v["file"] for v in models.values()] + \
         [J(PROC, "keep_mask.npy"), J(PROC, "train_with_source.parquet"), J(PROC, "val_with_source.parquet")]:
    if not os.path.exists(p):
        dung("không thấy " + p)
for k, p in locked_inputs.items():
    if sha(p) != lock["inputs_sha256"][k]:
        dung(k + " đã thay đổi sau khi khóa cấu hình")
for m, v in models.items():
    if sha(v["file"]) != v["sha256"]:
        dung("mô hình " + m + " đã thay đổi sau khi khóa cấu hình")

t0 = time.time()
print("=== RÚT TẬP TEST TÁCH THEO FILE (theo kế hoạch đã khóa) ===")
print("Khóa cấu hình lúc:", lock["created"], "| SHA-256 config_lock.json:", lock_sha)
print("Seed rút test:", SEED, "| tối đa", f"{CAP:,}", "dòng/lớp | số đặc trưng của mô hình:", len(FEATS18))
print("Mã băm mô hình, train, val, danh sách file giữ lại: KHỚP với lúc khóa")

# ---- 1. Tập ứng viên và danh sách file giữ lại ----
pp = np.load(pool_files["pool_positions.npy"])
pc = np.load(pool_files["pool_category.npy"])
ph = np.load(pool_files["pool_hash38.npy"])
pfc = np.load(pool_files["pool_file_code.npy"])
pinfo = json.load(open(locked_inputs["pool_info.json"], encoding="utf-8"))
fnames = json.load(open(pool_files["pool_files_info.json"], encoding="utf-8"))["file_names_by_code"]
held = json.load(open(locked_inputs["held_out_files.json"], encoding="utf-8"))
if not (len(pp) == len(pc) == len(ph) == len(pfc)):
    dung("các mảng pool_*.npy không cùng độ dài")
cnt = np.bincount(pc, minlength=8)
for k, c in enumerate(CATS):
    want = int(pinfo["per_class"][c]["candidates"])
    if int(cnt[k]) != want:
        dung(f"số ứng viên lớp {c} trong pool_*.npy ({int(cnt[k]):,}) khác pool_info.json ({want:,})")
tf, rf = held["test_files"], held["reserve_files"]
name2code = {n: i for i, n in enumerate(fnames)}
lost = [f for d in (tf, rf) for v in d.values() for f in v if f not in name2code]
if lost:
    dung(f"{len(lost)} tên file trong held_out_files.json không có trong pool_files_info.json, ví dụ: {lost[:2]}")
level = {c: ("file" if tf.get(c) else "row") for c in CATS}
if sorted(held["row_level_classes"]) != sorted(c for c in CATS if level[c] == "row"):
    dung("danh sách lớp tách theo dòng trong held_out_files.json không khớp với danh sách file giữ lại")
if any(rf.get(c) for c in CATS if level[c] == "row"):
    dung("có lớp tách theo dòng nhưng lại có file dự phòng")
test_codes = {c: [name2code[f] for f in tf[c]] for c in CATS if level[c] == "file"}
reserve_codes = [name2code[f] for v in rf.values() for f in v]
for c, codes in test_codes.items():           # mỗi file giữ lại chỉ chứa đúng một lớp
    m = np.isin(pfc, codes)
    if not m.any():
        dung(f"không có ứng viên nào trong các file giữ lại của lớp {c}")
    if (pc[m] != CODE[c]).any():
        dung(f"file giữ lại của lớp {c} lại chứa ứng viên của lớp khác")

# ---- 2. Dữ liệu gốc: số dòng, mặt nạ làm sạch, tên cột ----
raw = next((p for p in RAW_CANDIDATES if os.path.exists(p)), None)
if raw is None:
    dung("không thấy file dữ liệu gốc ở: " + " | ".join(RAW_CANDIDATES))
pf = pq.ParquetFile(raw)
N = pf.metadata.num_rows
if N != int(pinfo["raw_rows"]):
    dung(f"file gốc có {N:,} dòng, pool_info.json ghi {int(pinfo['raw_rows']):,}")
keep = np.load(J(PROC, "keep_mask.npy"))
if len(keep) != N or not bool(keep[pp].all()):
    dung("keep_mask.npy không khớp file gốc hoặc có ứng viên không thuộc dòng đã làm sạch")
del keep
cols = [c for c in pf.schema_arrow.names if c not in DROP]
FEATURES = [c for c in cols if c not in META]
miss = [c for c in FEATS18 if c not in FEATURES]
if miss:
    dung("đặc trưng của mô hình không có trong dữ liệu gốc: " + str(miss))
EXTRA = ["src_row", "source_file", "split_level", "class_weight", "seen18_train", "seen18_val"]   # cột bổ sung của file test
clash = [c for c in EXTRA if c in FEATURES or c in META]
if clash:
    dung("tên cột bổ sung trùng tên cột của dữ liệu gốc: " + str(clash))
print(f"Dữ liệu gốc: {N:,} dòng | {len(FEATURES)} đặc trưng | ứng viên: {len(pp):,}")


def h38(df):
    return pd.util.hash_pandas_object(to32(df[FEATURES]), index=False).to_numpy()


def h18(df):
    return pd.util.hash_pandas_object(df[FEATS18].astype("float32"), index=False).to_numpy()


# ---- 3. Băm train/val MỚI (để loại trùng vector 38 đặc trưng và gắn cờ trùng 18 đặc trưng) ----
tr = pd.read_parquet(J(TACH, "train.parquet"), columns=FEATURES)
va = pd.read_parquet(J(TACH, "val.parquet"), columns=FEATURES)
trv38 = np.unique(np.concatenate([h38(tr), h38(va)]))
h18_tr, h18_va = np.unique(h18(tr)), np.unique(h18(va))
print(f"Train mới {len(tr):,} dòng | val mới {len(va):,} dòng")
del tr, va

# ---- 4. Chọn dòng (mỗi lớp một seed riêng = seed + chỉ số lớp) ----
chosen, st = [], {}
for k, c in enumerate(CATS):
    m = pc == k
    if level[c] == "file":
        m &= np.isin(pfc, test_codes[c])
    idx = np.flatnonzero(m)
    same = np.isin(ph[idx], trv38)                 # trùng vector 38 đặc trưng với train/val mới
    idx = idx[~same]
    take = min(CAP, len(idx))
    if take == 0:
        dung(f"lớp {c} không còn dòng nào đủ điều kiện")
    if take < len(idx):
        idx = np.sort(np.random.RandomState(SEED + k).choice(idx, size=take, replace=False))
    st[c] = {"level": level[c], "scope_rows": int(m.sum()), "excluded_same_vector_as_new_train_val": int(same.sum()),
             "eligible": int(m.sum() - same.sum()), "drawn": int(take)}
    chosen.append(idx)
sel = np.concatenate(chosen)
sel = sel[np.argsort(pp[sel], kind="stable")]
sel_pos = pp[sel]
if np.unique(sel_pos).size != sel_pos.size:
    dung("có vị trí dòng bị chọn hai lần")
if np.isin(pfc[sel], reserve_codes).any():
    dung("có dòng thuộc file dự phòng")
old_rows = np.concatenate([pd.read_parquet(J(PROC, s + "_with_source.parquet"), columns=["src_row"])["src_row"]
                           .to_numpy(dtype=np.int64) for s in ("train", "val")])
if np.isin(sel_pos, old_rows).any():
    dung("có dòng đã nằm trong train/val cũ")
del old_rows
print(f"Đã chọn {len(sel):,} dòng. Bắt đầu đọc lại các dòng này từ dữ liệu gốc...", flush=True)

# ---- 5. Một lượt qua dữ liệu gốc: lấy đúng các dòng đã chọn ----
fetch_cols = cols + ["source_file"]
pieces, pos, got, t1 = [], 0, 0, time.time()
for i, batch in enumerate(pf.iter_batches(batch_size=BATCH, columns=fetch_cols)):
    df = batch.to_pandas()
    n = len(df)
    lo, hi = np.searchsorted(sel_pos, pos, "left"), np.searchsorted(sel_pos, pos + n, "left")
    if hi > lo:
        pieces.append(df.iloc[sel_pos[lo:hi] - pos].reset_index(drop=True))
        got += hi - lo
    pos += n
    if i % 10 == 0:
        print(f"  đã đọc {pos:,} dòng | lấy được {got:,}/{len(sel_pos):,} | {time.time() - t1:,.0f}s", flush=True)
    if got == len(sel_pos):
        break
if got != len(sel_pos):
    dung(f"chỉ lấy được {got:,}/{len(sel_pos):,} dòng")
F = pd.concat(pieces, ignore_index=True)
del pieces

# ---- 6. Kiểm chứng: dòng đọc lại phải KHỚP TỪNG DÒNG với tập ứng viên ----
code = F["category"].map(CODE)
if code.isna().any() or not (code.to_numpy(dtype=np.int8) == pc[sel]).all():
    dung("lớp của dòng đọc lại không khớp pool_category.npy")
F38 = to32(F[FEATURES])
if not (pd.util.hash_pandas_object(F38, index=False).to_numpy() == ph[sel]).all():
    dung("mã băm 38 đặc trưng của dòng đọc lại không khớp pool_hash38.npy")
src_names = F["source_file"].astype(str).to_numpy()
if not (src_names == np.array(fnames, dtype=object)[pfc[sel]].astype(str)).all():
    dung("tên file nguồn của dòng đọc lại không khớp pool_file_code.npy")
print(f"KIỂM CHỨNG ĐẠT: {len(F):,} dòng khớp lớp, mã băm 38 đặc trưng và file nguồn với tập ứng viên")

# ---- 7. Cờ trùng 18 đặc trưng với train/val mới, trọng số lớp ----
t18 = h18(F38)
seen_tr, seen_va = np.isin(t18, h18_tr), np.isin(t18, h18_va)
cleaned = {c: int(pinfo["per_class"][c]["cleaned"]) for c in CATS}
weight = {c: cleaned[c] / st[c]["drawn"] for c in CATS}
cls = pc[sel]
out = F38.copy()
out["label"] = F["label"].to_numpy()
out["category"] = F["category"].to_numpy()
out["src_row"] = sel_pos
out["source_file"] = src_names
out["split_level"] = np.array([level[c] for c in CATS])[cls]
out["class_weight"] = np.array([weight[c] for c in CATS])[cls]
out["seen18_train"] = seen_tr
out["seen18_val"] = seen_va

tmp = OUT_PQ + ".tmp"
out.to_parquet(tmp, index=False)
os.replace(tmp, OUT_PQ)
pq_sha = sha(OUT_PQ)

files_per_class = {}
print(f"\n{'lớp':11s}{'mức':>5s}{'đủ đk':>11s}{'rút':>9s}{'số file':>8s}{'file lớn nhất':>14s}{'trọng số':>10s}{'thấy18-train':>13s}{'thấy18-tr/va':>13s}")
for k, c in enumerate(CATS):
    m = cls == k
    vc = pd.Series(src_names[m]).value_counts()
    files_per_class[c] = {str(a): int(b) for a, b in vc.items()}
    s_tr, s_any = float(seen_tr[m].mean() * 100), float((seen_tr[m] | seen_va[m]).mean() * 100)
    st[c].update({"files_drawn": int(len(vc)), "largest_file_share_pct": round(float(vc.iloc[0] / m.sum() * 100), 2),
                  "cleaned_total": cleaned[c], "class_weight": weight[c],
                  "seen18_train_pct": round(s_tr, 2), "seen18_train_or_val_pct": round(s_any, 2)})
    print(f"{c:11s}{st[c]['level']:>5s}{st[c]['eligible']:>11,}{st[c]['drawn']:>9,}{len(vc):>8,}"
          f"{st[c]['largest_file_share_pct']:>13.1f}%{weight[c]:>10.2f}{s_tr:>12.1f}%{s_any:>12.1f}%")
excl = sum(v["excluded_same_vector_as_new_train_val"] for v in st.values())
print(f"{'TỔNG':11s}{'':>5s}{sum(v['eligible'] for v in st.values()):>11,}{len(out):>9,}")
print(f"\nDòng bị loại vì trùng vector 38 đặc trưng với train/val mới: {excl:,} (kỳ vọng 0 vì ứng viên đã loại trùng với mẫu 10%)")
print("Cột 'thấy18-train' = % dòng test có vector 18 đặc trưng trùng một dòng của train mới (chưa loại, chỉ báo cáo riêng).")

json.dump({
    "created": datetime.datetime.now().isoformat(timespec="seconds"), "lock_created": lock["created"], "lock_sha256": lock_sha,
    "seed": SEED, "seed_rule": "mỗi lớp dùng RandomState(seed + chỉ số lớp trong CATS)", "cap_per_class": CAP,
    "raw_file": raw, "raw_rows": int(N), "n_features_38": len(FEATURES), "features_18": FEATS18,
    "rows_total": int(len(out)), "test_parquet_sha256": pq_sha, "positions_sha256": sha_arr(sel_pos.astype("<i8")),
    "pool_files_sha256": {n: sha(p) for n, p in pool_files.items()},
    "per_class": st, "files_per_class": files_per_class,
    "checks": {"category_equals_pool": True, "hash38_equals_pool": True, "source_file_equals_pool": True,
               "no_reserve_file_rows": True, "no_row_in_old_train_val": True,
               "excluded_same_vector_as_new_train_val_total": int(excl)},
    "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                    "pyarrow": getattr(pa, "__version__", "?"), "platform": platform.platform()},
    "note": "Chỉ chọn và lưu dòng. Không nạp mô hình, không dự đoán, không chấm điểm."},
    open(OUT_INFO, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nĐã lưu", OUT_PQ)
print("Đã lưu", OUT_INFO)
print("SHA-256 của test_theo_file.parquet:", pq_sha)
print(f"Tổng thời gian: {time.time() - t0:,.0f}s")
print("CHƯA nạp mô hình, CHƯA dự đoán, CHƯA chấm điểm gì.")