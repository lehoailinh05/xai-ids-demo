# khoa_cau_hinh.py
# KHÓA cấu hình (README thầy, điều kiện 4) TRƯỚC khi rút và chấm tập test tách theo file.
# Ghi D:\doan\tach_file\config_lock.json + mã băm. KHÔNG đọc test, KHÔNG rút test, KHÔNG chấm điểm.
import datetime, hashlib, json, os, platform, sys
import numpy as np, pandas as pd, joblib, sklearn

sys.stdout.reconfigure(encoding="utf-8")

TACH = r"D:\doan\tach_file"
TEST_DIR = r"D:\doan\test_moi"
FIXED = r"D:\doan\thay_fixed\fixed_code"
DOAN = r"D:\doan"
LOCK = TACH + r"\config_lock.json"
LOCK_SHA = TACH + r"\config_lock.sha256.txt"
TEST_SEED = 20261109          # seed rút test, ghi trước khi rút
CAP = 50_000                  # số dòng test tối đa mỗi lớp (kế hoạch)
BOOT, BOOT_SEED = 5000, 42
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
FUTURE_TEST_FILES = [TEST_DIR + r"\test_theo_file.parquet", TEST_DIR + r"\test_results_theo_file.json"]


def dung(msg):
    print("\nDỪNG:", msg)
    sys.exit(1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if os.path.exists(LOCK) and "--ghi-de" not in sys.argv:
    dung("đã có " + LOCK + " — cấu hình đã khóa, không khóa lại. (Chỉ ghi đè khi test CHƯA rút và phải ghi lý do vào báo cáo: --ghi-de)")
for f in FUTURE_TEST_FILES:
    if os.path.exists(f):
        dung("đã có " + f + " — test đã được rút/chấm TRƯỚC khi khóa; không khóa được nữa.")

need = {"train": TACH + r"\train.parquet", "val": TACH + r"\val.parquet", "features": TACH + r"\selected_features.json",
        "hgb_b": TACH + r"\model_HGB_B.joblib", "cw_sqrt": TACH + r"\fixed_evaluation\model_cw_sqrt.joblib",
        "val_metrics": TACH + r"\val_metrics_HGB_B.json", "manifest": TACH + r"\fixed_evaluation\run_manifest.json",
        "held_out": TEST_DIR + r"\held_out_files.json", "pool_info": TEST_DIR + r"\pool_info.json",
        "validate_fixed": FIXED + r"\validate_fixed.py"}
for k, p in need.items():
    if not os.path.exists(p):
        dung("không thấy " + p)
h = {k: sha(p) for k, p in need.items()}

# ---- Kiểm tra toàn vẹn: mọi thứ đúng là cái đã dùng khi kiểm tra trên val ----
vm = json.load(open(need["val_metrics"], encoding="utf-8"))
mf = json.load(open(need["manifest"], encoding="utf-8"))
FEATS = json.load(open(need["features"], encoding="utf-8"))["selected"]
checks = [
    ("model_HGB_B.joblib khớp val_metrics_HGB_B.json", h["hgb_b"] == vm["model_sha256"]),
    ("model_HGB_B.joblib khớp run_manifest.json", h["hgb_b"] == mf["model_sha256"]),
    ("train.parquet khớp run_manifest.json", h["train"] == mf["train_sha256"]),
    ("val.parquet khớp run_manifest.json", h["val"] == mf["val_sha256"]),
    ("selected_features.json khớp run_manifest.json", h["features"] == mf["feature_config_sha256"]),
    ("đặc trưng trong val_metrics = selected_features.json", vm["features"] == FEATS),
]
m1, m2 = joblib.load(need["hgb_b"]), joblib.load(need["cw_sqrt"])
for name, m in (("HGB_B", m1), ("cw_sqrt", m2)):
    checks.append((f"{name}: thứ tự đặc trưng khớp selected_features.json", list(m.feature_names_in_) == FEATS))
    checks.append((f"{name}: danh sách lớp = {CATS}", list(m.classes_) == CATS))
bad = False
print("=== KIỂM TRA TOÀN VẸN ===")
for name, ok in checks:
    print(("OK    " if ok else "LỖI  "), name)
    bad = bad or not ok
if bad:
    dung("có mục không khớp, chưa khóa. Chụp màn hình này gửi tôi.")

pool = json.load(open(need["pool_info"], encoding="utf-8"))
cleaned = {c: pool["per_class"][c]["cleaned"] for c in CATS}
held = json.load(open(need["held_out"], encoding="utf-8"))
scripts = {}
for p in [DOAN + r"\xay_pool_test_moi.py", DOAN + r"\xem_file_nguon.py", DOAN + r"\thong_ke_file.py",
          DOAN + r"\chon_file_giu_lai.py", DOAN + r"\dung_train_val_moi.py", DOAN + r"\huan_luyen_hgb_b_file.py",
          DOAN + r"\xem_ket_qua_val.py", TACH + r"\step1d_select_file.py", need["validate_fixed"]]:
    scripts[os.path.basename(p)] = sha(p) if os.path.exists(p) else "(không thấy file)"

lock = {
    "created": datetime.datetime.now().isoformat(timespec="seconds"),
    "purpose": "Khóa cấu hình trước khi rút và chấm tập test tách theo file (README thầy 03/11, điều kiện 4).",
    "models": {
        "HGB_B": {"role": "mô hình chính; thầy khóa HGB_B cho BruteForce (03/11)", "file": need["hgb_b"], "sha256": h["hgb_b"],
                  "params": vm["params"], "seed": vm["seed"], "trained_on": "train.parquet mới (tách theo file), chỉ train",
                  "n_iter": vm["n_iter"]},
        "cw_sqrt": {"role": "ứng viên duy nhất cho Web (thầy giữ lại 03/11)", "file": need["cw_sqrt"], "sha256": h["cw_sqrt"],
                    "definition": "cùng siêu tham số HGB_B; sample_weight lớp c = sqrt(N_train / (8 * n_c)) tính trên train (validate_fixed.py)",
                    "trained_on": "train.parquet mới, chỉ train"}},
    "features": FEATS,
    "feature_selection": "step1d_select_file.py (bản step1d chỉ đổi OUT_DIR): bỏ đặc trưng nghi rò rỉ, hằng số, "
                         "xếp hạng Random Forest, lọc Spearman >= 0,95; chỉ dùng train mới.",
    "decision_rule": "dự đoán = argmax predict_proba. Không dùng ngưỡng hoặc hệ số nhân (DoS x1,5 không dùng). Không tuning thêm.",
    "selection_rule": "Không chọn lại mô hình sau khi thấy test. Cả hai mô hình được chấm một lần trên cùng test và báo cáo cùng nhau; "
                      "vai trò (chính/ứng viên Web) đã nêu ở trên trước khi rút test.",
    "inputs_sha256": {"train.parquet": h["train"], "val.parquet": h["val"], "selected_features.json": h["features"],
                      "held_out_files.json": h["held_out"], "pool_info.json": h["pool_info"]},
    "scripts_sha256": scripts,
    "test_plan": {
        "status": "kế hoạch; chưa rút test tại thời điểm khóa. Nếu thầy yêu cầu cỡ/tỉ lệ khác thì sửa TRƯỚC khi rút và ghi lại lý do.",
        "seed_rut_test": TEST_SEED, "cap_per_class": CAP,
        "file_level_classes": {"DDoS": "chỉ các file trong test_files của held_out_files.json", "Mirai": "như trên",
                               "DoS": "như trên", "Benign": "BenignTraffic.pcap.csv"},
        "row_level_classes": {c: "ứng viên trong pool_*.npy (cùng file với train)" for c in ["BruteForce", "Recon", "Spoofing", "Web"]},
        "reserve_files": "chỉ dùng nếu lần chấm đầu hỏng vì LỖI KỸ THUẬT (không phải vì kết quả); phải ghi vào báo cáo",
        "exclusion": "loại dòng test có vector 38 đặc trưng (float32) trùng với train hoặc val mới; KHÔNG loại dòng trùng 18 đặc trưng, "
                     "báo cáo riêng nhóm đã thấy / chưa thấy",
        "weights": "w_lớp = số dòng sạch của lớp / số dòng test của lớp; số dòng sạch: " + json.dumps(cleaned),
        "held_out_seed_file_selection": held["seed"]},
    "metrics": {"per_class": "recall (khoảng tin cậy Wilson 95%), precision, F1", "macro_f1": "không trọng số và có trọng số",
                "also": "FAR, tỉ lệ phát hiện, DoS->DDoS, ma trận nhầm lẫn, nhóm đã thấy/chưa thấy, nhóm tách theo file/tách theo dòng",
                "bootstrap": f"phân tầng theo lớp, {BOOT} lần, seed {BOOT_SEED}; theo cụm file chỉ cho DDoS/Mirai/DoS (độ nhạy)"},
    "evaluation_protocol": "Chấm đúng một lần; script từ chối chạy lại nếu đã có file kết quả. Ghi phiên bản thư viện.",
    "history": ["Tập test cũ (test.parquet, tách theo dòng) đã được chấm hai lần (28/10 và 31/10), chỉ thăm dò; mục đích lần 28/10 không được ghi lại.",
                "Val (cũ và mới) còn trùng 18 đặc trưng với train; kết quả val chỉ là thăm dò, không phải xác nhận độc lập.",
                "Lần chấm test cũ 28/10 diễn ra trước giai đoạn chỉnh siêu tham số (30-31/10) nên không loại trừ được ảnh hưởng của nó tới các quyết định sau; "
                "theo chú thích trong step3_final.py, mô hình chính được chọn trên val trước lần chấm 31/10."],
    "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                    "pandas": pd.__version__, "platform": platform.platform()},
}
json.dump(lock, open(LOCK, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
lock_sha = sha(LOCK)
open(LOCK_SHA, "w", encoding="utf-8").write(lock_sha + "  config_lock.json\n" + "created " + lock["created"] + "\n")

print("\n=== ĐÃ KHÓA ===")
print("Ngày giờ:", lock["created"])
print("Mô hình: HGB_B (chính) + cw_sqrt (ứng viên Web) | 18 đặc trưng | quy tắc: argmax, không ngưỡng")
print("Kế hoạch test: tối đa", f"{CAP:,}", "dòng/llớp, seed", TEST_SEED)
print("SHA-256 của config_lock.json:", lock_sha)
print("Đã lưu", LOCK, "và", LOCK_SHA)
print("CHƯA rút test, CHƯA chấm điểm gì.")