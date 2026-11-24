# kiem_tra_giai_doan_0.py
# PHÒNG THI KÍN - GIAI ĐOẠN 0: kiểm tra mô hình đã khóa và kho đề dự phòng TRƯỚC khi làm gì khác.
#
# CHỈ ĐỌC. Script này:
#   - KHÔNG đọc dữ liệu gốc (chỉ đọc tên cột của nó), KHÔNG dự đoán, KHÔNG chấm điểm;
#   - KHÔNG in nội dung bất kỳ dòng dữ liệu nào: chỉ in số đếm, mã băm và tên tệp nguồn;
#   - KHÔNG sửa, xóa, di chuyển file nào. Chỉ ghi đúng MỘT file mới:
#       D:\doan\phong_thi\giai_doan_0_ket_qua_<ngày giờ>.txt  (bản sao những gì in ra màn hình).
# Chạy:  cd /d D:\doan\phong_thi   rồi   python kiem_tra_giai_doan_0.py
import datetime, hashlib, json, os, platform, re, shutil, sys, time

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

D = os.environ.get("DOAN_DIR", r"D:\doan")
RAW_CANDIDATES = [os.environ.get("RAW_PARQUET", ""), r"D:\xai-iot-ids\data\raw\kaggle\ciciot2023.parquet",
                  r"D:\xai-iot-ids\archive\ciciot2023.parquet"]
J = os.path.join
TACH, TEST_DIR, PROC, OUT_DIR = J(D, "tach_file"), J(D, "test_moi"), J(D, "processed"), J(D, "phong_thi")
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
CODE = {c: i for i, c in enumerate(CATS)}
DROP = ["binary_label", "source_file", "rate_was_infinite"]      # như step1b / rut_test_theo_file.py
META = ["label", "category"]
EXPECT_RESERVE = {"DDoS": 18, "DoS": 4, "Mirai": 8}              # theo kế hoạch 09/11
DONG_MOI_LOP_MOI_DE = 5000                                       # đề xuất: 5.000 dòng mỗi lớp mỗi đề
SKIP_DIRS = {"venv_thu", "venv", ".venv", "__pycache__", ".git", "node_modules", "site-packages"}

lines, ket, S = [], [], {}


def out(s=""):
    print(s, flush=True)
    lines.append(s)


def dat(msg):
    ket.append(("ĐẠT", msg))
    out("  [ĐẠT] " + msg)


def truot(msg):
    ket.append(("CHƯA ĐẠT", msg))
    out("  [CHƯA ĐẠT] " + msg)


def luu_y(msg):
    ket.append(("LƯU Ý", msg))
    out("  [LƯU Ý] " + msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ten_cot_parquet(path):
    import pyarrow.parquet as pq
    return list(pq.read_schema(path).names)


def to32(df):
    """Ép float64 -> float32 từng cột, ĐÚNG như rut_test_theo_file.py (mã băm phụ thuộc kiểu dữ liệu)."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    return df


def h38(df, feats):
    return pd.util.hash_pandas_object(to32(df[feats]), index=False).to_numpy()


def can(*keys):
    """Có đủ kết quả của các bước trước thì mới chạy bước sau."""
    miss = [k for k in keys if k not in S]
    if miss:
        truot("bỏ qua vì bước trước chưa xong (" + ", ".join(miss) + ")")
        return False
    return True


def buoc(so, ten, fn):
    out("")
    out(f"=== BƯỚC {so}. {ten} ===")
    t = time.time()
    try:
        fn()
    except Exception as e:
        truot(f"lỗi khi chạy bước này: {type(e).__name__}: {e}")
    out(f"  ({time.time() - t:,.1f} giây)")


# ---------------------------------------------------------------- các bước
def b_khoa():
    lock_p, lock_sha_p = J(TACH, "config_lock.json"), J(TACH, "config_lock.sha256.txt")
    for p in (lock_p, lock_sha_p):
        if not os.path.exists(p):
            truot("không thấy " + p)
            return
    h = sha(lock_p)
    with open(lock_sha_p, encoding="utf-8") as f:
        ghi = f.read().split()[0].lower()
    if h == ghi:
        dat(f"config_lock.json chưa bị sửa từ lúc khóa (SHA-256 {h[:16]}…)")
    else:
        truot("config_lock.json KHÁC mã đã ghi trong config_lock.sha256.txt: file khóa đã bị sửa")
    S["lock"] = doc_json(lock_p)
    out(f"  Khóa lúc: {S['lock'].get('created', '?')}")


def b_moi_truong():
    import joblib, sklearn
    try:
        import pyarrow
        pav = pyarrow.__version__
    except Exception:
        pav = "KHÔNG CÓ"
    now = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "sklearn": sklearn.__version__}
    out(f"  Máy này: Python {now['python']} | numpy {now['numpy']} | pandas {now['pandas']} | pyarrow {pav} | "
        f"scikit-learn {now['sklearn']} | joblib {joblib.__version__} | {platform.platform()}")
    if pav == "KHÔNG CÓ":
        truot("thiếu thư viện pyarrow (cần để đọc file .parquet)")
    if not can("lock"):
        return
    env = S["lock"].get("environment", {})
    lech = [f"{k}: lúc khóa {env[k]}, bây giờ {now[k]}" for k in now if k in env and str(env[k]) != str(now[k])]
    if lech:
        luu_y("phiên bản khác lúc khóa (" + "; ".join(lech) + "). Phải kiểm tra dự đoán còn khớp ở giai đoạn 2")
    else:
        dat("Python, numpy, pandas, scikit-learn cùng phiên bản với lúc khóa cấu hình")


def b_mo_hinh():
    if not can("lock"):
        return
    import joblib
    mi = S["lock"]["models"]["HGB_B"]
    p = mi["file"] if os.path.exists(mi["file"]) else J(TACH, os.path.basename(mi["file"].replace("\\", "/")))
    if not os.path.exists(p):
        truot("không thấy mô hình HGB_B: " + mi["file"])
        return
    h = sha(p)
    out(f"  Mô hình: {p}")
    out(f"  SHA-256: {h}")
    if h == mi["sha256"]:
        dat("mô hình HGB_B trùng mã băm đã khóa ngày 08/11")
    else:
        truot("mô hình HGB_B KHÁC mã băm đã khóa: không được dùng cho phòng thi")
    meta_p = J(TEST_DIR, "test_predictions_theo_file_meta.json")
    if os.path.exists(meta_p):
        if doc_json(meta_p).get("models_sha256", {}).get("HGB_B") == h:
            dat("đây đúng là mô hình đã chấm test cuối ngày 10/11")
        else:
            truot("mã băm khác mô hình đã chấm test cuối ngày 10/11")
    else:
        luu_y("không thấy " + meta_p + " để đối chiếu với lần chấm 10/11")
    m = joblib.load(p)
    feats = list(S["lock"]["features"])
    cls = [str(c) for c in m.classes_]
    out(f"  Số đặc trưng mô hình nhận: {getattr(m, 'n_features_in_', '?')} | các lớp: {', '.join(cls)}")
    if getattr(m, "n_features_in_", None) == len(feats):
        dat(f"mô hình nhận đúng {len(feats)} đặc trưng như file khóa")
    else:
        truot(f"mô hình nhận {getattr(m, 'n_features_in_', '?')} đặc trưng, file khóa có {len(feats)}")
    names = getattr(m, "feature_names_in_", None)
    if names is None:
        luu_y("mô hình không lưu tên đặc trưng: khi chấm phải đưa cột theo đúng thứ tự trong config_lock.json")
    elif [str(x) for x in names] == feats:
        dat("tên và thứ tự đặc trưng của mô hình khớp file khóa")
    else:
        truot("tên hoặc thứ tự đặc trưng của mô hình KHÁC file khóa")
    if sorted(cls) == sorted(CATS):
        dat("mô hình có đủ 8 lớp")
    else:
        truot("các lớp của mô hình khác 8 lớp của đề tài")
    S["model_sha"] = h


def b_danh_sach():
    p = J(TEST_DIR, "held_out_files.json")
    if not os.path.exists(p):
        truot("không thấy " + p)
        return
    h = sha(p)
    if "lock" in S:
        if h == S["lock"]["inputs_sha256"].get("held_out_files.json"):
            dat("danh sách tệp giữ lại (held_out_files.json) chưa đổi từ lúc khóa")
        else:
            truot("held_out_files.json KHÁC lúc khóa: danh sách tệp giữ lại đã bị sửa")
    held = doc_json(p)
    S["held"] = held
    rf = held["reserve_files"]
    for c in CATS:
        n = len(rf.get(c, []))
        if n or c in EXPECT_RESERVE:
            ghi = held.get("counts", {}).get(c, {}).get("reserve_rows")
            out(f"  {c:9s}: {n} tệp dự phòng" + (f" | {ghi:,} dòng ứng viên (ghi lúc chọn tệp)" if ghi is not None else ""))
    if {c: len(v) for c, v in rf.items() if v} == EXPECT_RESERVE:
        dat("có đúng 30 tệp dự phòng: DDoS 18, DoS 4, Mirai 8")
    else:
        truot("số tệp dự phòng khác kế hoạch (DDoS 18, DoS 4, Mirai 8)")
    if "lock" in S:
        luu_y("file khóa ghi về tệp dự phòng: \"" + str(S["lock"].get("test_plan", {}).get("reserve_files", "?")) +
              "\". Dùng chúng cho phòng thi là THỰC NGHIỆM MỚI: cần thầy đồng ý rõ và ghi vào báo cáo")
    S["reserve"] = {c: list(v) for c, v in rf.items() if v}
    S["reserve_all"] = sorted(f for v in S["reserve"].values() for f in v)


def b_khong_trung_test():
    if not can("held", "reserve_all"):
        return
    res = set(S["reserve_all"])
    tf = {f for v in S["held"]["test_files"].values() for f in v}
    if res & tf:
        truot(f"{len(res & tf)} tệp vừa là tệp test vừa là tệp dự phòng")
    else:
        dat("không tệp dự phòng nào nằm trong danh sách tệp test")
    info_p = J(TEST_DIR, "test_theo_file_info.json")
    if not os.path.exists(info_p):
        truot("không thấy " + info_p)
        return
    info = doc_json(info_p)
    S["test_info"] = info
    used = {f for v in info.get("files_per_class", {}).values() for f in v}
    if res & used:
        truot(f"{len(res & used)} tệp dự phòng có dòng nằm trong test cuối (test_theo_file.parquet)")
    else:
        dat(f"không dòng nào của test cuối ({info.get('rows_total', 0):,} dòng, {len(used)} tệp) thuộc tệp dự phòng")


def b_khong_trong_train():
    if not can("held", "reserve_all"):
        return
    held, res = S["held"], set(S["reserve_all"])
    fs_p, bi_p = J(TEST_DIR, "file_stats.csv"), J(TACH, "build_info.json")
    if os.path.exists(fs_p):
        fs = pd.read_csv(fs_p, encoding="utf-8-sig")
        all_held = res | {f for v in held["test_files"].values() for f in v}
        sai = []
        for c in CATS:
            cnt = held["counts"][c]
            sub = fs[(fs["lop"] == c) & fs["file"].isin(all_held)]
            for tap in ("train", "val"):
                bo = int(cnt[f"{tap}_before"]) - int(cnt[f"{tap}_after"])
                if int(sub[tap].sum()) != bo:
                    sai.append(f"{c} {tap}: bỏ {bo:,}, tệp giữ lại có {int(sub[tap].sum()):,}")
        if os.path.exists(bi_p):
            bi = doc_json(bi_p)
            sub = fs[fs["file"].isin(all_held)]
            for tap in ("train", "val"):
                if int(sub[tap].sum()) != int(bi[tap]["removed"]):
                    sai.append(f"tổng {tap}: build_info bỏ {int(bi[tap]['removed']):,}, tệp giữ lại có {int(sub[tap].sum()):,}")
            out(f"  Train mới {int(bi['train']['after']):,} dòng (đã bỏ {int(bi['train']['removed']):,}); "
                f"val mới {int(bi['val']['after']):,} dòng (đã bỏ {int(bi['val']['removed']):,})")
        res_tr = int(fs[fs["file"].isin(res)]["train"].sum())
        res_va = int(fs[fs["file"].isin(res)]["val"].sum())
        out(f"  Tệp dự phòng từng có {res_tr:,} dòng trong train cũ và {res_va:,} dòng trong val cũ (đã bỏ khi dựng train/val mới)")
        if sai:
            truot("số đếm không khớp: " + "; ".join(sai))
        else:
            dat("số dòng bỏ khỏi train/val mới khớp đúng số dòng của 89 tệp giữ lại (theo số đếm)")
    else:
        luu_y("không thấy " + fs_p + ": bỏ qua kiểm tra bằng số đếm")
    for tap in ("train", "val"):
        p = J(TACH, tap + ".parquet")
        if not os.path.exists(p):
            truot("không thấy " + p)
            continue
        cols = ten_cot_parquet(p)
        S["cols_" + tap] = cols
        if "source_file" in cols:
            src = pd.read_parquet(p, columns=["source_file"])["source_file"].astype(str)
            n = int(src.isin(res).sum())
            if n:
                truot(f"{tap}.parquet mới có {n:,} dòng thuộc tệp dự phòng")
            else:
                dat(f"{tap}.parquet mới không có dòng nào thuộc tệp dự phòng (kiểm trực tiếp theo tên tệp)")
        else:
            luu_y(f"{tap}.parquet mới không có cột tên tệp nguồn: chỉ kiểm được bằng số đếm ở trên và mã băm ở bước 8")


def b_dau_vet():
    if not can("reserve_all"):
        return
    me = os.path.abspath(__file__) if "__file__" in globals() else ""
    nhac = []
    for thu_muc in (D, TACH, TEST_DIR, OUT_DIR):
        if os.path.isdir(thu_muc):
            for f in sorted(os.listdir(thu_muc)):
                p = J(thu_muc, f)
                if f.endswith(".py") and os.path.isfile(p) and os.path.abspath(p) != me:
                    try:
                        with open(p, encoding="utf-8", errors="ignore") as fh:
                            if "reserve" in fh.read():
                                nhac.append(os.path.relpath(p, D))
                    except OSError:
                        pass
    out("  Script có nhắc tới tệp dự phòng (thường là để LOẠI chúng ra): " + (", ".join(nhac) if nhac else "không có"))
    stems = sorted({os.path.basename(f).split(".")[0] for f in S["reserve_all"]}, key=len, reverse=True)
    pat = re.compile("(" + "|".join(re.escape(s) for s in stems) + r")(?!\d)")
    gap, dem = [], 0
    for root, dirs, files in os.walk(D):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            dem += 1
            if pat.search(f):
                gap.append(os.path.relpath(J(root, f), D))
        if dem > 300_000:
            luu_y("dừng dò tên file sau 300.000 file")
            break
    if gap:
        luu_y(f"{len(gap)} file trong {D} có tên trùng tên tệp dự phòng (cần biết ai tạo và để làm gì): " +
              ", ".join(gap[:15]) + (" …" if len(gap) > 15 else ""))
    else:
        dat(f"không có file nào trong {D} mang tên tệp dự phòng (đã dò {dem:,} file)")


def b_dem_dong():
    if not can("lock", "held", "reserve", "test_info"):
        return
    pool = {n: J(TEST_DIR, n) for n in ("pool_positions.npy", "pool_category.npy", "pool_hash38.npy",
                                        "pool_file_code.npy", "pool_files_info.json")}
    thieu = [p for p in pool.values() if not os.path.exists(p)]
    if thieu:
        truot("không thấy: " + ", ".join(thieu))
        return
    ghi = S["test_info"].get("pool_files_sha256", {})
    lech = [n for n, p in pool.items() if sha(p) != ghi.get(n)]
    if lech:
        truot("kho ứng viên đã đổi kể từ lúc rút test: " + ", ".join(lech))
    else:
        dat("kho ứng viên (pool_*.npy) không đổi kể từ lúc rút test cuối")
    pp, pc = np.load(pool["pool_positions.npy"]), np.load(pool["pool_category.npy"])
    ph, pfc = np.load(pool["pool_hash38.npy"]), np.load(pool["pool_file_code.npy"])
    fnames = doc_json(pool["pool_files_info.json"])["file_names_by_code"]
    if not (len(pp) == len(pc) == len(ph) == len(pfc)):
        truot("các mảng pool_*.npy không cùng độ dài")
        return
    name2code = {n: i for i, n in enumerate(fnames)}
    lost = [f for f in S["reserve_all"] if f not in name2code]
    if lost:
        truot(f"{len(lost)} tệp dự phòng không có trong pool_files_info.json")
        return
    out(f"  Kho ứng viên: {len(pp):,} dòng từ {len(fnames)} tệp nguồn")

    # đặc trưng 38 cột đúng thứ tự như lúc dựng kho (lấy từ tên cột của dữ liệu gốc, KHÔNG đọc dữ liệu)
    raw = next((p for p in RAW_CANDIDATES if p and os.path.exists(p)), None)
    if raw:
        feats38 = [c for c in ten_cot_parquet(raw) if c not in DROP and c not in META]
        out(f"  Lấy {len(feats38)} tên cột từ {raw} (chỉ đọc tên cột)")
    else:
        feats38 = [c for c in S.get("cols_train", []) if c not in DROP and c not in META]
        luu_y("không thấy file dữ liệu gốc, lấy tên cột từ train.parquet mới")
    if len(feats38) != int(S["test_info"].get("n_features_38", len(feats38))):
        truot(f"có {len(feats38)} cột, lúc rút test là {S['test_info'].get('n_features_38')}")
        return
    tr = pd.read_parquet(J(TACH, "train.parquet"), columns=feats38)
    va = pd.read_parquet(J(TACH, "val.parquet"), columns=feats38)
    trv = np.unique(np.concatenate([h38(tr, feats38), h38(va, feats38)]))
    out(f"  Đã băm train mới {len(tr):,} dòng và val mới {len(va):,} dòng (vector 38 đặc trưng)")
    del tr, va

    res_codes = np.array(sorted(name2code[f] for f in S["reserve_all"]))
    is_res = np.isin(pfc, res_codes)
    idx_res = np.flatnonzero(is_res)
    trung_tv = np.isin(ph[idx_res], trv)
    trung_khac = np.isin(ph[idx_res], ph[~is_res])            # cùng vector với ứng viên ở tệp khác (vd: tệp test)
    u, cnt = np.unique(ph[idx_res], return_counts=True)
    lap_trong = np.isin(ph[idx_res], u[cnt > 1])              # trùng vector giữa chính các tệp dự phòng
    bo = trung_tv | trung_khac | lap_trong
    S["pool"] = (pp, pc, ph, pfc, fnames, trv)

    per = np.bincount(pfc[idx_res], minlength=len(fnames))
    per_tv = np.bincount(pfc[idx_res][trung_tv], minlength=len(fnames))
    per_kh = np.bincount(pfc[idx_res][trung_khac | lap_trong], minlength=len(fnames))
    per_ok = np.bincount(pfc[idx_res][~bo], minlength=len(fnames))
    out("")
    out(f"  {'tệp dự phòng':58s}{'lớp':>7s}{'ứng viên':>11s}{'trùng tr/va':>12s}{'trùng khác':>11s}{'dùng được':>11s}")
    tong = {}
    lop_sai = 0
    for c, files in S["reserve"].items():
        for f in sorted(files):
            k = name2code[f]
            if (pc[pfc == k] != CODE[c]).any():
                lop_sai += 1
            out(f"  {f[:57]:58s}{c:>7s}{per[k]:>11,}{per_tv[k]:>12,}{per_kh[k]:>11,}{per_ok[k]:>11,}")
            t = tong.setdefault(c, [0, 0, 0, 0, 0])
            t[0] += int(per[k]); t[1] += int(per_tv[k]); t[2] += int(per_kh[k]); t[3] += int(per_ok[k])
            t[4] = max(t[4], int(per_ok[k]))
    out("")
    out(f"  {'TỔNG theo lớp':58s}{'':>7s}{'ứng viên':>11s}{'trùng tr/va':>12s}{'trùng khác':>11s}{'dùng được':>11s}")
    for c, t in tong.items():
        out(f"  {c:58s}{'':>7s}{t[0]:>11,}{t[1]:>12,}{t[2]:>11,}{t[3]:>11,}")
    if lop_sai:
        truot(f"{lop_sai} tệp dự phòng có ứng viên mang lớp khác lớp của tệp")
    else:
        dat("mỗi tệp dự phòng chỉ chứa đúng một lớp")
    n_tv = int(trung_tv.sum())
    if n_tv:
        luu_y(f"{n_tv:,} dòng dự phòng có vector 38 đặc trưng trùng train/val mới: sẽ bị loại khỏi kho đề")
    else:
        dat("không dòng dự phòng nào trùng vector 38 đặc trưng với train/val mới")
    out("")
    for c, t in tong.items():
        out(f"  {c:9s}: dùng được {t[3]:,} dòng | tệp lớn nhất chiếm {t[4] / max(t[3], 1) * 100:.1f}% | "
            f"đủ cho tối đa {t[3] // DONG_MOI_LOP_MOI_DE:,} đề loại {DONG_MOI_LOP_MOI_DE:,} dòng/lớp")
    S["tong"] = tong


def b_benign():
    if not can("pool", "held", "test_info"):
        return
    pp, pc, ph, pfc, fnames, trv = S["pool"]
    files = S["held"]["test_files"].get("Benign", [])
    if len(files) != 1:
        luu_y(f"lớp Benign có {len(files)} tệp test, mong đợi 1")
        return
    f = files[0]
    k = fnames.index(f)
    idx = np.flatnonzero((pfc == k) & (pc == CODE["Benign"]))
    test_p = J(TEST_DIR, "test_theo_file.parquet")
    if not os.path.exists(test_p):
        truot("không thấy " + test_p)
        return
    src = pd.read_parquet(test_p, columns=["src_row"])["src_row"].to_numpy(dtype=np.int64)   # chỉ đọc VỊ TRÍ dòng
    da_rut = np.isin(pp[idx], src)
    ghi = int(S["test_info"]["per_class"]["Benign"]["drawn"])
    if int(da_rut.sum()) == ghi:
        dat(f"tìm lại đúng {ghi:,} dòng Benign đã dùng trong test cuối")
    else:
        truot(f"tìm thấy {int(da_rut.sum()):,} dòng Benign của test cuối, file thông tin ghi {ghi:,}")
    con = idx[~da_rut]
    tv = np.isin(ph[con], trv)
    khac = np.isin(ph[con], ph[pfc != k])
    ok = int((~(tv | khac)).sum())
    out(f"  Tệp {f}: {len(idx):,} ứng viên, {int(da_rut.sum()):,} đã dùng cho test cuối, còn {len(con):,}; "
        f"loại {int(tv.sum()):,} trùng train/val và {int(khac.sum()):,} trùng tệp khác; dùng được {ok:,}")
    luu_y(f"Benign không có tệp dự phòng. Nếu dùng {ok:,} dòng còn lại của tệp test Benign thì đề KÉM SẠCH hơn "
          "(cùng tệp với test cuối): cần thầy quyết")
    S["benign_ok"] = ok


def b_o_dia():
    tu_do = shutil.disk_usage(D).free / 2 ** 30
    out(f"  Ổ chứa {D} còn trống {tu_do:,.1f} GB")
    if tu_do >= 5:
        dat("đủ chỗ cho kho đề (dự kiến dưới 1 GB)")
    else:
        luu_y("ổ đĩa còn ít chỗ trống")


# ---------------------------------------------------------------- chạy
def main():
    t0 = time.time()
    out("PHÒNG THI KÍN - GIAI ĐOẠN 0: KIỂM TRA MÔ HÌNH VÀ KHO ĐỀ (CHỈ ĐỌC)")
    out(f"Thời điểm: {datetime.datetime.now().isoformat(timespec='seconds')} | thư mục đồ án: {D}")
    if not os.path.isdir(D):
        out("DỪNG: không thấy thư mục " + D)
        sys.exit(1)
    buoc(1, "File khóa cấu hình", b_khoa)
    buoc(2, "Môi trường Python", b_moi_truong)
    buoc(3, "Mô hình HGB_B đã khóa", b_mo_hinh)
    buoc(4, "Danh sách tệp dự phòng", b_danh_sach)
    buoc(5, "Tệp dự phòng không trùng test cuối", b_khong_trung_test)
    buoc(6, "Tệp dự phòng không có trong train/val mới", b_khong_trong_train)
    buoc(7, "Dấu vết đã từng mở tệp dự phòng", b_dau_vet)
    buoc(8, "Đếm dòng dùng được để ra đề", b_dem_dong)
    buoc(9, "Benign (không có tệp dự phòng)", b_benign)
    buoc(10, "Dung lượng ổ đĩa", b_o_dia)

    n = {k: sum(1 for s, _ in ket if s == k) for k in ("ĐẠT", "CHƯA ĐẠT", "LƯU Ý")}
    out("")
    out("=== KẾT LUẬN ===")
    out(f"  {n['ĐẠT']} mục ĐẠT | {n['CHƯA ĐẠT']} mục CHƯA ĐẠT | {n['LƯU Ý']} mục LƯU Ý")
    for s, m in ket:
        if s != "ĐẠT":
            out(f"  - [{s}] {m}")
    out("  GIAI ĐOẠN 0 ĐẠT về kỹ thuật." if n["CHƯA ĐẠT"] == 0 else
        "  GIAI ĐOẠN 0 CHƯA ĐẠT: dừng lại, gửi file kết quả này cho nhóm, KHÔNG sửa hay xóa file nào.")
    out(f"  Tổng thời gian: {time.time() - t0:,.0f} giây. Không có file dữ liệu nào bị sửa.")

    os.makedirs(OUT_DIR, exist_ok=True)
    p = J(OUT_DIR, "giai_doan_0_ket_qua_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\nĐã ghi kết quả vào:", p)


if __name__ == "__main__":
    main()
