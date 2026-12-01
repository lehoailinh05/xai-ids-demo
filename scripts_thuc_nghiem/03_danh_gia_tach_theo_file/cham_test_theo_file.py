# cham_test_theo_file.py
# CHẤM tập test tách theo file ĐÚNG MỘT LẦN, theo cấu hình ĐÃ KHÓA (D:\doan\tach_file\config_lock.json).
# Bước 1: dự đoán bằng hai mô hình đã khóa, LƯU dự đoán (chỉ làm một lần).
# Bước 2: tính số liệu từ dự đoán đã lưu và ghi kết quả. Không chỉnh mô hình, ngưỡng hay lựa chọn nào.
# Nếu bước 2 báo lỗi, chạy lại đúng lệnh cũ: dự đoán đã lưu được dùng lại, mô hình KHÔNG bị chấm lần hai.
# Cách dùng:
#   python cham_test_theo_file.py --kiem-tra    kiểm tra khô: làm mọi kiểm tra, KHÔNG dự đoán, KHÔNG ghi file nào
#   python cham_test_theo_file.py               chấm thật, đúng một lần
import datetime, hashlib, json, os, platform, sys, time
import numpy as np, pandas as pd, joblib, sklearn

sys.stdout.reconfigure(encoding="utf-8")

TEST_DIR = r"D:\doan\test_moi"
TACH = r"D:\doan\tach_file"
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
CODE = {c: i for i, c in enumerate(CATS)}
MODELS = ("HGB_B", "cw_sqrt")
BOOT, BOOT_SEED, Z = 5000, 42, 1.959964           # đúng như config_lock.json
CLUSTER_CLS = ("DDoS", "Mirai", "DoS")            # lớp nhiều file: bootstrap theo file (độ nhạy)
MIN_GROUP = 100                                   # nhóm nhỏ hơn thì không báo recall
B_, DOS_, DDOS_ = CODE["Benign"], CODE["DoS"], CODE["DDoS"]
ATT = [i for i in range(8) if i != B_]


def J(d, n):
    return os.path.join(d, n)


HERE = os.path.dirname(os.path.abspath(sys.argv[0]))


LOCK, LOCK_SHA = J(TACH, "config_lock.json"), J(TACH, "config_lock.sha256.txt")
TEST_PQ, TEST_INFO = J(TEST_DIR, "test_theo_file.parquet"), J(TEST_DIR, "test_theo_file_info.json")
PRED_PQ, PRED_META = J(TEST_DIR, "test_predictions_theo_file.parquet"), J(TEST_DIR, "test_predictions_theo_file_meta.json")
RESULTS, REPORT = J(TEST_DIR, "test_results_theo_file.json"), J(TEST_DIR, "test_results_theo_file.txt")
PERFILE, USAGE = J(TEST_DIR, "test_per_file_theo_file.csv"), J(TEST_DIR, "test_usage_log.txt")


DRY = "--kiem-tra" in sys.argv[1:]          # kiểm tra khô: làm mọi kiểm tra, KHÔNG dự đoán, KHÔNG ghi file nào


def fingerprint():
    """SHA-256 của chính script sau khi chuẩn hóa xuống dòng và khoảng trắng cuối dòng: để so với bản đã thử."""
    txt = open(os.path.abspath(sys.argv[0]), "rb").read().decode("utf-8-sig").replace("\r\n", "\n")
    lines = [l.rstrip() for l in txt.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


def log_usage(msg):
    if DRY:
        return
    try:
        with open(USAGE, "a", encoding="utf-8") as f:
            f.write(datetime.datetime.now().isoformat(timespec="seconds") + " | cham_test_theo_file.py | " + msg + "\n")
    except OSError:
        pass


def dung(msg):
    print("\nDỪNG:", msg)
    log_usage("DỪNG: " + msg[:150])
    sys.exit(1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def py(x):
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [py(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def wilson(k, n):
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    p, z2 = k / n, Z * Z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def metrics(C, w):
    """C: (..., 8, 8) số đếm, hàng = lớp thật, cột = lớp đoán. w: (8,) trọng số theo lớp thật."""
    C = np.asarray(C, dtype=float)
    out = {}
    for tag, M in (("", C), ("_w", C * w[:, None])):
        tp = np.diagonal(M, axis1=-2, axis2=-1)
        col, row = M.sum(-2), M.sum(-1)
        prec = np.divide(tp, col, out=np.zeros(tp.shape), where=col > 0)
        rec = np.divide(tp, row, out=np.zeros(tp.shape), where=row > 0)
        den = prec + rec
        f1 = np.divide(2 * prec * rec, den, out=np.zeros(tp.shape), where=den > 0)
        out["prec" + tag], out["rec" + tag], out["f1" + tag] = prec, rec, f1
        out["macro_f1" + tag] = f1.mean(-1)
        out["acc" + tag] = tp.sum(-1) / M.sum(axis=(-1, -2))
        out["det" + tag] = 1 - M[..., ATT, B_].sum(-1) / row[..., ATT].sum(-1)
    n = C.sum(-1)
    out["far"] = 1 - C[..., B_, B_] / n[..., B_]
    out["macro_recall"] = out["rec"].mean(-1)
    out["dos_ddos"] = C[..., DOS_, DDOS_] / n[..., DOS_]
    out["ddos_dos"] = C[..., DDOS_, DOS_] / n[..., DDOS_]
    out["macro_recall_file"] = out["rec"][..., FILE_IDX].mean(-1)
    out["macro_recall_row"] = out["rec"][..., ROW_IDX].mean(-1)
    out["macro_f1_file"] = out["f1"][..., FILE_IDX].mean(-1)
    out["macro_f1_row"] = out["f1"][..., ROW_IDX].mean(-1)
    return out


def boot_confusions(ph, pc, y, B, seed):
    """Lấy lại mẫu có hoàn lại, phân tầng theo lớp thật, hai mô hình dùng CÙNG một mẫu (ghép cặp).
    Với mỗi lớp, số đếm theo cặp (dự đoán HGB_B, dự đoán cw_sqrt) của mẫu lấy lại có phân phối đa thức với xác suất
    bằng tần suất thực nghiệm, tức tương đương lấy lại từng dòng nhưng nhanh hơn nhiều."""
    rng = np.random.RandomState(seed)
    Ch, Cc = np.zeros((B, 8, 8)), np.zeros((B, 8, 8))
    for k in range(8):
        m = y == k
        n = int(m.sum())
        d = rng.multinomial(n, np.bincount(ph[m] * 8 + pc[m], minlength=64) / n, size=B).reshape(B, 8, 8)
        Ch[:, k, :], Cc[:, k, :] = d.sum(2), d.sum(1)
    return Ch, Cc


def cluster_boot(src, y, ph, pc, k, B, seed):
    """Lấy lại mẫu có hoàn lại THEO FILE trong lớp k (độ nhạy cho lớp nhiều file)."""
    m = y == k
    codes, uniq = pd.factorize(src[m])
    F = len(uniq)
    n_f = np.bincount(codes, minlength=F).astype(float)
    idx = np.random.RandomState(seed).randint(0, F, size=(B, F))
    den = n_f[idx].sum(1)
    res = {"files": F}
    for tag, pr in (("h", ph), ("c", pc)):
        res["rec_" + tag] = np.bincount(codes, weights=(pr[m] == k), minlength=F)[idx].sum(1) / den
        res["to_ddos_" + tag] = np.bincount(codes, weights=(pr[m] == DDOS_), minlength=F)[idx].sum(1) / den
    return res


t0 = time.time()
FP = fingerprint()
print("Mã nhận dạng của script (chuẩn hóa xuống dòng):", FP)
print("Chế độ: KIỂM TRA KHÔ (không dự đoán, không ghi file)" if DRY else "Chế độ: CHẤM THẬT (một lần)")
# ---- 0. Chốt chặn: chỉ chấm khi chưa có kết quả, khóa còn nguyên, test còn nguyên ----
if os.path.exists(RESULTS):
    dung("đã có " + RESULTS + " — test đã được chấm một lần. Không chấm lại.")
for f in (LOCK, LOCK_SHA, TEST_PQ, TEST_INFO):
    if not os.path.exists(f):
        dung("không thấy " + f)
lock_sha = sha(LOCK)
if lock_sha != open(LOCK_SHA, encoding="utf-8").read().split()[0]:
    dung("config_lock.json đã bị sửa sau khi khóa (mã băm không khớp config_lock.sha256.txt)")
lock = json.load(open(LOCK, encoding="utf-8"))
info = json.load(open(TEST_INFO, encoding="utf-8"))
if info["lock_sha256"] != lock_sha:
    dung("test được rút theo một bản khóa khác bản khóa hiện tại")
test_sha = sha(TEST_PQ)
if test_sha != info["test_parquet_sha256"]:
    dung("test_theo_file.parquet đã thay đổi sau khi rút")
if f"{BOOT} lần, seed {BOOT_SEED}" not in lock["metrics"]["bootstrap"]:
    dung("cấu hình bootstrap trong mã khác với bản khóa")
if info["seed"] != lock["test_plan"]["seed_rut_test"] or info["cap_per_class"] != lock["test_plan"]["cap_per_class"]:
    dung("seed hoặc số dòng tối đa mỗi lớp của test khác kế hoạch đã khóa")
FEATS = lock["features"]
inputs = {"train.parquet": J(TACH, "train.parquet"), "val.parquet": J(TACH, "val.parquet"),
          "selected_features.json": J(TACH, "selected_features.json"),
          "held_out_files.json": J(TEST_DIR, "held_out_files.json"), "pool_info.json": J(TEST_DIR, "pool_info.json")}
for k, p in inputs.items():
    if not os.path.exists(p):
        dung("không thấy " + p)
    if sha(p) != lock["inputs_sha256"][k]:
        dung(k + " đã thay đổi sau khi khóa cấu hình")
mods = {m: lock["models"][m] for m in MODELS}
for m, v in mods.items():
    if not os.path.exists(v["file"]):
        dung("không thấy " + v["file"])
    if sha(v["file"]) != v["sha256"]:
        dung("mô hình " + m + " đã thay đổi sau khi khóa cấu hình")

log_usage(f"khởi chạy; kiểm tra toàn vẹn khóa/mô hình/dữ liệu đạt; test rút lúc {info['created']}, SHA-256 {test_sha[:16]}...")

# ---- 1. Đọc test và kiểm tra khớp với bản đã rút ----
T = pd.read_parquet(TEST_PQ)
miss = [c for c in FEATS + ["category", "source_file", "split_level", "class_weight", "seen18_train", "src_row"] if c not in T.columns]
if miss:
    dung("test thiếu cột: " + str(miss))
if len(T) != int(info["rows_total"]):
    dung("số dòng test khác test_theo_file_info.json")
code = T["category"].map(CODE)
if code.isna().any():
    dung("test có lớp lạ")
y = code.to_numpy(dtype=np.int64)
n_true = np.bincount(y, minlength=8)
for k, c in enumerate(CATS):
    if int(n_true[k]) != int(info["per_class"][c]["drawn"]):
        dung(f"số dòng lớp {c} khác test_theo_file_info.json")
w = np.array([info["per_class"][c]["class_weight"] for c in CATS], dtype=float)
if not np.allclose(T["class_weight"].to_numpy(dtype=float), w[y]):
    dung("cột class_weight không khớp test_theo_file_info.json")
lvl = {}
for c in CATS:
    v = set(T.loc[T["category"] == c, "split_level"])
    if len(v) != 1:
        dung(f"lớp {c} có hơn một mức tách trong file test")
    lvl[c] = v.pop()
FILE_IDX = [CODE[c] for c in CATS if lvl[c] == "file"]
ROW_IDX = [CODE[c] for c in CATS if lvl[c] == "row"]
src = T["source_file"].astype(str).to_numpy()
seen = T["seen18_train"].to_numpy(dtype=bool)
X = T[FEATS].astype("float32")
if np.isinf(X.to_numpy()).any():
    dung("đặc trưng của test có giá trị vô hạn; mô hình không nhận được (chưa dự đoán gì)")
nfiles = {c: len(set(src[y == CODE[c]])) for c in CATS}

# ---- 2. Dự đoán (chỉ một lần) và lưu ----
if os.path.exists(PRED_PQ) != os.path.exists(PRED_META):
    dung("chỉ có một trong hai file dự đoán/meta. Chụp màn hình gửi tôi, đừng xóa file nào.")
if DRY:
    if os.path.exists(PRED_PQ):
        print("\nĐã có dự đoán lưu từ lần chạy trước. Chạy thật sẽ chỉ tính lại số liệu từ đó (mô hình không chấm lại).")
        sys.exit(0)
    for name in MODELS:
        m = joblib.load(mods[name]["file"])
        if list(m.classes_) != CATS or list(m.feature_names_in_) != FEATS:
            dung("mô hình " + name + " có danh sách lớp hoặc thứ tự đặc trưng khác bản khóa")
        del m
    print(f"\nKIỂM TRA KHÔ ĐẠT: khóa còn nguyên, mã băm mô hình/dữ liệu khớp, test {len(T):,} dòng, {sum(nfiles.values())} file, 8 lớp:")
    print("  " + ", ".join(f"{c} {n_true[k]:,} dòng/{nfiles[c]} file" for k, c in enumerate(CATS)))
    print("Hai mô hình nạp được, đúng thứ tự lớp và đặc trưng. CHƯA dự đoán, CHƯA chấm điểm, CHƯA ghi file nào.")
    print("Khi sẵn sàng chấm thật (chỉ một lần): python cham_test_theo_file.py")
    sys.exit(0)
if os.path.exists(PRED_PQ):
    meta = json.load(open(PRED_META, encoding="utf-8"))
    pred_sha = sha(PRED_PQ)
    if (meta["test_parquet_sha256"] != test_sha or meta["lock_sha256"] != lock_sha or pred_sha != meta["predictions_sha256"]
            or meta["models_sha256"] != {m: mods[m]["sha256"] for m in MODELS}):
        dung("dự đoán đã lưu không khớp test/khóa/mô hình hiện tại")
    P = pd.read_parquet(PRED_PQ)
    if not (np.array_equal(P["src_row"].to_numpy(), T["src_row"].to_numpy())
            and (P["category"].to_numpy() == T["category"].to_numpy()).all()):
        dung("dự đoán đã lưu không cùng thứ tự dòng với test")
    mode = "dùng lại dự đoán đã lưu lúc " + meta["created"] + " (mô hình không chấm lại)"
    log_usage("dùng lại dự đoán đã lưu, tính lại số liệu")
else:
    log_usage("BẮT ĐẦU dự đoán trên test (lần duy nhất)")
    print("Đang dự đoán trên test (một lần duy nhất), vui lòng đợi...")
    P = pd.DataFrame({"src_row": T["src_row"].to_numpy(), "category": T["category"].to_numpy()})
    for name in MODELS:
        m = joblib.load(mods[name]["file"])
        if list(m.classes_) != CATS or list(m.feature_names_in_) != FEATS:
            dung("mô hình " + name + " có danh sách lớp hoặc thứ tự đặc trưng khác bản khóa")
        t1 = time.time()
        proba = m.predict_proba(X)
        print(f"  {name}: xong sau {time.time() - t1:,.0f}s")
        P["pred_" + name] = np.array(CATS, dtype=object)[proba.argmax(axis=1)]
        for j, c in enumerate(CATS):
            P[f"p_{name}_{c}"] = proba[:, j].astype("float32")
        del m
    tmp = PRED_PQ + ".tmp"
    P.to_parquet(tmp, index=False)
    os.replace(tmp, PRED_PQ)
    pred_sha = sha(PRED_PQ)
    created = datetime.datetime.now().isoformat(timespec="seconds")
    json.dump({"created": created, "lock_sha256": lock_sha, "test_parquet_sha256": test_sha, "predictions_sha256": pred_sha,
              "models_sha256": {m: mods[m]["sha256"] for m in MODELS}, "decision_rule": lock["decision_rule"]},
              open(PRED_META, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    mode = "dự đoán mới lúc " + created
    log_usage("ĐÃ dự đoán xong và lưu " + PRED_PQ)

ph = P["pred_HGB_B"].map(CODE).to_numpy(dtype=np.int64)
pc = P["pred_cw_sqrt"].map(CODE).to_numpy(dtype=np.int64)
PRD = {"HGB_B": ph, "cw_sqrt": pc}

print(f"Đang tính số liệu và bootstrap {BOOT:,} lần...")
# ---- 3. Số liệu điểm và bootstrap ----
Cpt = {n: np.bincount(y * 8 + PRD[n], minlength=64).reshape(8, 8) for n in MODELS}
pt = {n: metrics(Cpt[n], w) for n in MODELS}
Ch, Cc = boot_confusions(ph, pc, y, BOOT, BOOT_SEED)
mb = {"HGB_B": metrics(Ch, w), "cw_sqrt": metrics(Cc, w)}


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5], axis=0)
    return lo, hi


def fci(v, lo, hi):
    return f"{v:.4f} [{lo:.4f}; {hi:.4f}]"


L = []


def out(s=""):
    print(s)
    L.append(s)


out("=== CHẤM TẬP TEST TÁCH THEO FILE (đúng một lần) ===")
out(f"Khóa cấu hình lúc {lock['created']} | SHA-256 {lock_sha}")
out(f"Mã nhận dạng script: {FP}")
out(f"Test: {len(T):,} dòng, {sum(nfiles.values())} file | SHA-256 {test_sha}")
out("Mô hình: HGB_B (chính) và cw_sqrt (ứng viên cho Web) | quy tắc: argmax predict_proba, không ngưỡng")
out("Dự đoán: " + mode)
out("Có trọng số = quy về tỉ lệ lớp của dữ liệu đã làm sạch (w = số dòng sạch của lớp / số dòng test của lớp).")

out("\n[1] TỪNG LỚP: recall kèm khoảng Wilson 95% (theo dòng). P, F1 tính trên test như đã rút; Pw, F1w có trọng số")
for name in MODELS:
    M = pt[name]
    out(f"\n{name}" + ("  (mô hình chính)" if name == "HGB_B" else "  (ứng viên cho Web)"))
    out(f"{'lớp':11s}{'n':>8s}{'P':>8s}{'R':>8s}  {'Wilson 95%':<18s}{'F1':>8s}{'Pw':>8s}{'F1w':>8s}")
    for k, c in enumerate(CATS):
        lo, hi = wilson(Cpt[name][k, k], n_true[k])
        out(f"{c:11s}{n_true[k]:>8,}{M['prec'][k]:>8.4f}{M['rec'][k]:>8.4f}  {'[%.4f; %.4f]' % (lo, hi):<18s}"
            f"{M['f1'][k]:>8.4f}{M['prec_w'][k]:>8.4f}{M['f1_w'][k]:>8.4f}")

OVERALL = [("macro_f1", "Macro-F1 (không trọng số)"), ("macro_f1_w", "Macro-F1 (có trọng số)"),
           ("macro_recall", "Macro-recall"), ("acc", "Accuracy (không trọng số)"), ("acc_w", "Accuracy (có trọng số)"),
           ("far", "FAR: Benign bị báo là tấn công"), ("det", "Phát hiện tấn công (không TS)"),
           ("det_w", "Phát hiện tấn công (có TS)"), ("dos_ddos", "DoS bị nhầm thành DDoS"),
           ("ddos_dos", "DDoS bị nhầm thành DoS"),
           ("macro_f1_file", "Macro-F1: 4 lớp tách theo file"), ("macro_f1_row", "Macro-F1: 4 lớp tách theo dòng"),
           ("macro_recall_file", "Macro-recall: 4 lớp tách theo file"), ("macro_recall_row", "Macro-recall: 4 lớp tách theo dòng")]
out(f"\n[2] CHỈ SỐ TỔNG (tỉ lệ 0-1; khoảng 95% bằng bootstrap {BOOT:,} lần, phân tầng theo lớp, seed {BOOT_SEED})")
out(f"{'chỉ số':<36s}{'HGB_B':<28s}{'cw_sqrt'}")
overall = {n: {} for n in MODELS}
for key, label in OVERALL:
    cells = []
    for name in MODELS:
        lo, hi = ci(mb[name][key])
        overall[name][key] = {"value": float(pt[name][key]), "lo": float(lo), "hi": float(hi)}
        cells.append(fci(pt[name][key], lo, hi))
    out(f"{label:<36s}{cells[0]:<28s}{cells[1]}")
out(f"(TS = có trọng số. FAR đo trên {nfiles['Benign']} file Benign: khoảng tin cậy chỉ phản ánh sai số lấy mẫu dòng,"
    " không phản ánh khác biệt giữa các lần ghi lưu lượng Benign khác.)")

paired = {}
out("\n[3] CHÊNH LỆCH cw_sqrt trừ HGB_B (bootstrap ghép cặp, cùng mẫu lấy lại; * = khoảng 95% không chứa 0)")
out(f"{'chỉ số':<36s}{'chênh':>9s}  {'khoảng 95%'}")
for key, label in OVERALL:
    d = float(pt["cw_sqrt"][key] - pt["HGB_B"][key])
    lo, hi = ci(mb["cw_sqrt"][key] - mb["HGB_B"][key])
    paired[key] = {"diff": d, "lo": float(lo), "hi": float(hi)}
    out(f"{label:<36s}{d:>+9.4f}  [{lo:+.4f}; {hi:+.4f}]{' *' if lo > 0 or hi < 0 else ''}")
for key, lab in (("rec", "Recall"), ("f1", "F1")):
    out(f"-- {lab} từng lớp")
    paired[key] = {}
    for k, c in enumerate(CATS):
        d = float(pt["cw_sqrt"][key][k] - pt["HGB_B"][key][k])
        lo, hi = ci(mb["cw_sqrt"][key][:, k] - mb["HGB_B"][key][:, k])
        paired[key][c] = {"diff": d, "lo": float(lo), "hi": float(hi)}
        out(f"{lab + ' ' + c:<36s}{d:>+9.4f}  [{lo:+.4f}; {hi:+.4f}]{' *' if lo > 0 or hi < 0 else ''}")

out(f"\n[4] ĐÃ THẤY / CHƯA THẤY: dòng test có / không có bản trùng 18 đặc trưng trong train mới (recall; nhóm dưới {MIN_GROUP} dòng bỏ qua)")
out(f"{'lớp':11s}{'đã thấy n':>11s}{'HGB_B':>9s}{'cw_sqrt':>9s}   {'chưa thấy n':>12s}{'HGB_B':>9s}{'cw_sqrt':>9s}")
seen_tab = {n: {} for n in MODELS}
for k, c in enumerate(CATS):
    cells = []
    for flag in (True, False):
        m = (y == k) & (seen == flag)
        nn = int(m.sum())
        vals = {n: float((PRD[n][m] == k).mean()) if nn >= MIN_GROUP else None for n in MODELS}
        for n in MODELS:
            seen_tab[n].setdefault(c, {})["seen" if flag else "unseen"] = {"n": nn, "recall": vals[n]}
        cells.append((nn, vals))
    f_ = lambda v: f"{v:>9.4f}" if v is not None else f"{'-':>9s}"
    out(f"{c:11s}{cells[0][0]:>11,}{f_(cells[0][1]['HGB_B'])}{f_(cells[0][1]['cw_sqrt'])}   "
        f"{cells[1][0]:>12,}{f_(cells[1][1]['HGB_B'])}{f_(cells[1][1]['cw_sqrt'])}")

out(f"\n[5] BOOTSTRAP THEO CỤM FILE (độ nhạy, {BOOT:,} lần, seed {BOOT_SEED}): recall của lớp nhiều file")
out(f"{'lớp':<14s}{'số file':>8s}  {'HGB_B':<26s}{'cw_sqrt':<26s}{'chênh cw_sqrt - HGB_B'}")
cluster = {}
for c in CLUSTER_CLS:
    k = CODE[c]
    r = cluster_boot(src, y, ph, pc, k, BOOT, BOOT_SEED)
    lh, hh = ci(r["rec_h"]); lc, hc = ci(r["rec_c"]); ld, hd = ci(r["rec_c"] - r["rec_h"])
    cluster[c] = {"files": r["files"], "recall_HGB_B": {"value": float(pt["HGB_B"]["rec"][k]), "lo": float(lh), "hi": float(hh)},
                  "recall_cw_sqrt": {"value": float(pt["cw_sqrt"]["rec"][k]), "lo": float(lc), "hi": float(hc)},
                  "diff": {"value": float(pt["cw_sqrt"]["rec"][k] - pt["HGB_B"]["rec"][k]), "lo": float(ld), "hi": float(hd)}}
    out(f"{c:<14s}{r['files']:>8d}  {fci(pt['HGB_B']['rec'][k], lh, hh):<26s}{fci(pt['cw_sqrt']['rec'][k], lc, hc):<26s}"
        f"{pt['cw_sqrt']['rec'][k] - pt['HGB_B']['rec'][k]:+.4f} [{ld:+.4f}; {hd:+.4f}]")
    if c == "DoS":
        l1, h1 = ci(r["to_ddos_h"]); l2, h2 = ci(r["to_ddos_c"]); l3, h3 = ci(r["to_ddos_c"] - r["to_ddos_h"])
        cluster[c]["dos_to_ddos"] = {"HGB_B": {"value": float(pt["HGB_B"]["dos_ddos"]), "lo": float(l1), "hi": float(h1)},
                                      "cw_sqrt": {"value": float(pt["cw_sqrt"]["dos_ddos"]), "lo": float(l2), "hi": float(h2)},
                                      "diff": {"value": float(pt["cw_sqrt"]["dos_ddos"] - pt["HGB_B"]["dos_ddos"]), "lo": float(l3), "hi": float(h3)}}
        out(f"{'DoS->DDoS':<14s}{r['files']:>8d}  {fci(pt['HGB_B']['dos_ddos'], l1, h1):<26s}{fci(pt['cw_sqrt']['dos_ddos'], l2, h2):<26s}"
            f"{pt['cw_sqrt']['dos_ddos'] - pt['HGB_B']['dos_ddos']:+.4f} [{l3:+.4f}; {h3:+.4f}]")
out("Không bootstrap theo file cho: " + ", ".join(f"{c} ({nfiles[c]} file)" for c in CATS if c not in CLUSTER_CLS)
    + " (ít file hoặc tách theo dòng).")

out("\n[6] MA TRẬN NHẦM LẪN (hàng = lớp thật, cột = lớp dự đoán)")
for name in MODELS:
    C_ = Cpt[name]
    head = f"{'':11s}" + "".join(f"{c[:8]:>9s}" for c in CATS)
    out(f"\n{name}: số dòng")
    out(head)
    for k, c in enumerate(CATS):
        out(f"{c:11s}" + "".join(f"{C_[k, j]:>9,}" for j in range(8)))
    out(f"{name}: % theo hàng (mỗi hàng cộng 100%)")
    out(head)
    for k, c in enumerate(CATS):
        out(f"{c:11s}" + "".join(f"{100 * C_[k, j] / n_true[k]:>8.2f}%" for j in range(8)))

# ---- 4. Theo từng file (mô tả bổ sung, không nằm trong danh sách số liệu đã khóa) ----
codes, uniq = pd.factorize(src)
rows = []
for fi, fname in enumerate(uniq):
    m = codes == fi
    ks = set(y[m])
    if len(ks) != 1:
        dung("file " + fname + " chứa hơn một lớp")
    k = int(y[m][0])
    r = {"file": fname, "class": CATS[k], "split_level": lvl[CATS[k]], "n": int(m.sum())}
    for name in MODELS:
        pm = PRD[name][m]
        r["recall_" + name] = float((pm == k).mean())
        wrong = np.bincount(pm[pm != k], minlength=8)
        j = int(wrong.argmax())
        r["top_wrong_" + name] = CATS[j] if wrong.sum() else ""
        r["top_wrong_share_" + name] = float(wrong[j] / m.sum()) if wrong.sum() else 0.0
    rows.append(r)
pf_df = pd.DataFrame(rows)
pf_df["_o"] = pf_df["class"].map(CODE)
pf_df = pf_df.sort_values(["_o", "file"]).drop(columns="_o").reset_index(drop=True)
FW = max(len(f) for f in pf_df["file"]) + 2
out("\n[7] THEO TỪNG FILE (mô tả bổ sung, không thuộc danh sách số liệu đã khóa): recall và lớp bị nhầm nhiều nhất")
for c in CATS:
    sub = pf_df[pf_df["class"] == c]
    if len(sub) <= 8:
        for _, r in sub.iterrows():
            out(f"  {c:<10s}{r['file']:<{FW}s}{r['n']:>8,}  HGB_B {r['recall_HGB_B']:.4f} (nhầm: {r['top_wrong_HGB_B'] or '-'} {r['top_wrong_share_HGB_B']:.1%})"
                f"  cw_sqrt {r['recall_cw_sqrt']:.4f} (nhầm: {r['top_wrong_cw_sqrt'] or '-'} {r['top_wrong_share_cw_sqrt']:.1%})")
    else:
        q = {n: np.percentile(sub["recall_" + n], [0, 25, 50, 75, 100]) for n in MODELS}
        out(f"  {c:<10s}{len(sub)} file; recall nhỏ nhất / Q1 / trung vị / Q3 / lớn nhất:")
        for n in MODELS:
            out(f"      {n:<8s}" + " / ".join(f"{v:.4f}" for v in q[n]))

out("\nGHI CHÚ KHI ĐỌC KẾT QUẢ")
out("- Test chỉ được chấm một lần. Khoảng tin cậy theo dòng coi các dòng độc lập; dòng cùng file không độc lập,"
    " nên với lớp ít file khoảng đó hẹp hơn thực tế.")
out("- Lớp tách theo file: " + ", ".join(f"{c} ({nfiles[c]} file)" for c in CATS if lvl[c] == "file")
    + ". Các lớp này lấy từ file KHÔNG dùng để huấn luyện.")
out("- Lớp tách theo dòng: " + ", ".join(f"{c} ({nfiles[c]} file)" for c in CATS if lvl[c] == "row")
    + ". Các lớp này lấy từ CÙNG file với train (khác dòng), nên không chứng tỏ khái quát sang file mới.")
out("- Số có trọng số phụ thuộc cách lấy mẫu test; số không trọng số phản ánh test gần cân bằng giữa các lớp.")
out("- Mô hình và cấu hình từng được phát triển khi đã thấy val và hai lần chấm test cũ (thăm dò).")

# ---- 5. Ghi kết quả (file JSON ghi CUỐI CÙNG: có nó thì mã này từ chối chạy lại) ----
res = {
    "created": datetime.datetime.now().isoformat(timespec="seconds"), "script": "cham_test_theo_file.py", "mode": mode,
    "lock_sha256": lock_sha, "lock_created": lock["created"], "test_parquet_sha256": test_sha, "predictions_sha256": pred_sha,
    "test_rows": int(len(T)), "rows_per_class": {c: int(n_true[k]) for k, c in enumerate(CATS)},
    "files_per_class": nfiles, "split_level": lvl, "class_weight": {c: float(w[k]) for k, c in enumerate(CATS)},
    "decision_rule": lock["decision_rule"],
    "bootstrap": {"B": BOOT, "seed": BOOT_SEED, "stratified_by_class": True, "paired_between_models": True,
                  "method": "đa thức theo số đếm (dự đoán HGB_B, dự đoán cw_sqrt) trong từng lớp, tương đương lấy lại từng dòng có hoàn lại"},
    "models": {n: {"sha256": mods[n]["sha256"], "confusion_matrix": Cpt[n],
                   "per_class": {c: {"n": int(n_true[k]), "precision": pt[n]["prec"][k], "recall": pt[n]["rec"][k],
                                     "recall_wilson_lo": float(wilson(Cpt[n][k, k], n_true[k])[0]),
                                     "recall_wilson_hi": float(wilson(Cpt[n][k, k], n_true[k])[1]),
                                     "recall_boot_lo": float(ci(mb[n]["rec"][:, k])[0]), "recall_boot_hi": float(ci(mb[n]["rec"][:, k])[1]),
                                     "f1": pt[n]["f1"][k], "precision_w": pt[n]["prec_w"][k], "f1_w": pt[n]["f1_w"][k]}
                                 for k, c in enumerate(CATS)},
                   "overall": overall[n], "seen18_train": seen_tab[n],
                   "accuracy_unweighted": pt[n]["acc"], "detection_unweighted": pt[n]["det"]} for n in MODELS},
    "paired_cw_sqrt_minus_HGB_B": paired, "cluster_bootstrap": cluster,
    "script_fingerprint": FP, "per_file_csv": PERFILE, "report_txt": REPORT,
    "scripts_sha256": {n: (sha(os.path.join(HERE, n)) if os.path.exists(os.path.join(HERE, n)) else "(không thấy file)")
                       for n in ("khoa_cau_hinh.py", "rut_test_theo_file.py", "cham_test_theo_file.py")},
    "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                    "pandas": pd.__version__, "platform": platform.platform()},
}
open(REPORT, "w", encoding="utf-8").write("\n".join(L) + "\n")
pf_df.to_csv(PERFILE, index=False, encoding="utf-8-sig")
json.dump(py(res), open(RESULTS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
log_usage("XONG: đã ghi " + RESULTS)
print("\nĐã lưu", RESULTS)
print("Đã lưu", REPORT)
print("Đã lưu", PERFILE)
print("Đã lưu", PRED_PQ)
print(f"Tổng thời gian: {time.time() - t0:,.0f}s")
print("ĐÃ CHẤM XONG, ĐÚNG MỘT LẦN. Đừng chạy lại để thử cấu hình khác.")