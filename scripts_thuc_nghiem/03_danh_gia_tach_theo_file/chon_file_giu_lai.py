# chon_file_giu_lai.py
# Chốt danh sách file nguồn GIỮ LẠI (không dùng để huấn luyện) để làm tập test tách theo file.
# Chỉ chọn và đếm. KHÔNG huấn luyện, KHÔNG chấm điểm. Chạy MỘT lần; sẽ không chọn lại nếu đã có kết quả.
import datetime, json, os, sys
import numpy as np, pandas as pd

OUT = r"D:\doan\test_moi"
SEED_FILE = 20261108                      # ghi vào báo cáo; không đổi sau khi đã chạy
FRAC_TEST, FRAC_RESERVE = 0.20, 0.10      # tỉ lệ số file: làm test / để dự phòng
BY_FRACTION = ["DDoS", "Mirai", "DoS"]    # lớp có nhiều file: tách theo tỉ lệ
ONE_FILE = {"Benign": 1}                  # lớp ít file nhưng tách được 1 file (không có dự phòng)
CAP = 50_000                              # số dòng test tối đa mỗi lớp (dự kiến)
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]

out_json = OUT + r"\held_out_files.json"
stats_csv = OUT + r"\file_stats.csv"
if os.path.exists(out_json) and "--ghi-de" not in sys.argv:
    print("ĐÃ CÓ", out_json)
    print("Danh sách file giữ lại đã được chốt từ trước nên KHÔNG chọn lại (tránh chọn đi chọn lại).")
    print("Chỉ chọn lại khi có lý do và phải ghi lý do vào báo cáo (chạy kèm --ghi-de).")
    sys.exit(0)
if not os.path.exists(stats_csv):
    print("DỪNG: không thấy", stats_csv, "(cần chạy thong_ke_file.py trước)")
    sys.exit(1)

tab = pd.read_csv(stats_csv, encoding="utf-8-sig")
for c in ["file", "lop", "dong_sach", "train", "val", "ung_vien"]:
    if c not in tab.columns:
        print("DỪNG: file_stats.csv thiếu cột", c)
        sys.exit(1)
if tab["file"].duplicated().any():
    print("DỪNG: tên file bị trùng trong file_stats.csv")
    sys.exit(1)

rng = np.random.RandomState(SEED_FILE)
test_files, reserve_files, counts = {}, {}, {}
print(f"Seed chọn file: {SEED_FILE} | tỉ lệ test {FRAC_TEST:.0%}, dự phòng {FRAC_RESERVE:.0%}\n")
print(f"{'lớp':11s} {'số file':>8s} {'test':>5s} {'dự phòng':>9s} {'dòng test (đủ đk)':>18s} {'train còn/trước':>22s} {'val còn/trước':>19s}")
for name in CATS:
    t = tab[tab["lop"] == name].sort_values("file").reset_index(drop=True)   # sắp theo tên để không phụ thuộc thứ tự CSV
    nf = len(t)
    perm = rng.permutation(nf)                                               # luôn rút, để dòng số ngẫu nhiên cố định
    if name in BY_FRACTION:
        n_t, n_r = int(round(nf * FRAC_TEST)), int(round(nf * FRAC_RESERVE))
    elif name in ONE_FILE:
        n_t, n_r = ONE_FILE[name], 0
    else:
        n_t, n_r = 0, 0
    if n_t + n_r >= nf and nf > 0:
        print("DỪNG: lớp", name, "sẽ không còn file nào trong train")
        sys.exit(1)
    tf = t.iloc[perm[:n_t]]
    rf = t.iloc[perm[n_t:n_t + n_r]]
    test_files[name] = sorted(tf["file"].tolist())
    reserve_files[name] = sorted(rf["file"].tolist())
    out_rows = int(tf["train"].sum() + rf["train"].sum())
    out_val = int(tf["val"].sum() + rf["val"].sum())
    tr0, va0 = int(t["train"].sum()), int(t["val"].sum())
    counts[name] = {"files": nf, "test_files": n_t, "reserve_files": n_r,
                    "test_rows_eligible": int(tf["dong_sach"].sum()), "reserve_rows": int(rf["dong_sach"].sum()),
                    "train_before": tr0, "train_after": tr0 - out_rows, "val_before": va0, "val_after": va0 - out_val,
                    "row_level_candidates": int(t["ung_vien"].sum()) if n_t == 0 else None}
    c = counts[name]
    tr_txt = f"{c['train_after']:,}/{tr0:,}"
    va_txt = f"{c['val_after']:,}/{va0:,}"
    te_txt = f"{c['test_rows_eligible']:,}" if n_t else "—"
    print(f"{name:11s} {nf:>8,} {n_t:>5} {n_r:>9} {te_txt:>18s} {tr_txt:>22s} {va_txt:>19s}")

if test_files["Benign"]:
    print("\nFile Benign giữ lại làm test:", test_files["Benign"][0])
low = [n for n in CATS if counts[n]["test_files"] and counts[n]["test_rows_eligible"] < CAP]
if low:
    print("Lớp có ít dòng hơn", f"{CAP:,}", "ở file giữ lại:", ", ".join(low))
rowlvl = [n for n in CATS if counts[n]["test_files"] == 0]
print("\nLớp KHÔNG giữ file (test lấy từ ứng viên tách theo dòng, cùng file với train):", ", ".join(rowlvl))
for n in rowlvl:
    print(f"   {n:11s} ứng viên {counts[n]['row_level_candidates']:,}")

json.dump({"created": datetime.datetime.now().isoformat(timespec="seconds"),
           "seed": SEED_FILE, "frac_test": FRAC_TEST, "frac_reserve": FRAC_RESERVE,
           "by_fraction": BY_FRACTION, "one_file": ONE_FILE,
           "test_files": test_files, "reserve_files": reserve_files,
           "row_level_classes": rowlvl, "counts": counts},
          open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nĐã lưu", out_json)
print("CHƯA huấn luyện, CHƯA chấm điểm gì. Danh sách này đã chốt, đừng chạy lại để chọn khác.")