# phong_thi_loi.py - LÕI PHÒNG THI KÍN (thư viện dùng chung, không chạy trực tiếp).
# Lệnh để chạy nằm trong phong_thi.py. Script kiểm tra cho thầy (kiem_tra_phong_thi.py) viết lại logic băm và bốc đề
# một cách độc lập, không dùng file này.
#
# Quy ước chung (kiem_tra_phong_thi.py làm y hệt):
#   - JSON chuẩn hóa = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")) mã hóa UTF-8.
#   - Mã của một đối tượng = SHA-256 của JSON chuẩn hóa.
#   - Nhật ký: mỗi dòng {"i","luc","loai","noi_dung","truoc","ma"}; ma = mã của dòng bỏ khóa "ma"; truoc = ma dòng trước.
#   - Hạt giống bốc đề = mã của {"bang_ke","lan","niem_phong","r","t"}; đề = sorted(đề chưa dùng)[int(hạt giống, 16) % số đề chưa dùng].
import datetime, hashlib, json, os, platform, secrets, sys

import numpy as np
import pandas as pd

D = os.environ.get("DOAN_DIR", r"D:\doan")
J = os.path.join
HERE = os.path.dirname(os.path.abspath(__file__))
TACH, TEST_DIR, GOC = J(D, "tach_file"), J(D, "test_moi"), J(D, "phong_thi")
CATS = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
LOP_DE = ["Benign", "DDoS", "DoS", "Mirai"]           # các lớp có trong đề (lớp tách được theo tệp)
KHO_HOP_LE = ("dien_tap", "that")
MA_NGUON = ("phong_thi_loi.py", "phong_thi.py")      # mã nguồn bị niêm phong
MT_SO_SANH = ("python", "numpy", "pandas", "sklearn", "pyarrow", "joblib")
KHONG = "0" * 64
QUY_TAC = "dự đoán = argmax predict_proba của HGB_B, không ngưỡng, không hệ số nhân"


class Dung(Exception):
    """Dừng có chủ đích: in lý do rồi thoát, không ghi thêm gì."""


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_ma_nguon(path):
    """Mã của file mã nguồn, chuẩn hóa xuống dòng để Windows/Linux cho cùng kết quả."""
    with open(path, "rb") as f:
        txt = f.read().decode("utf-8-sig").replace("\r\n", "\n")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def chuan(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha_obj(obj):
    return hashlib.sha256(chuan(obj)).hexdigest()


def bay_gio():
    return datetime.datetime.now().isoformat(timespec="seconds")


def ghi_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, path)


def doc_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def moi_truong():
    import joblib, sklearn
    try:
        import pyarrow
        pav = pyarrow.__version__
    except Exception:
        pav = None
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "pyarrow": pav, "joblib": joblib.__version__,
            "python_exe": sys.executable, "platform": platform.platform()}


def doc_khoa():
    """Đọc file khóa cấu hình ngày 08/11, kiểm tra chưa bị sửa, lấy mô hình và 18 đặc trưng."""
    lock_p, lock_sha_p = J(TACH, "config_lock.json"), J(TACH, "config_lock.sha256.txt")
    for p in (lock_p, lock_sha_p):
        if not os.path.exists(p):
            raise Dung("không thấy " + p)
    h = sha_file(lock_p)
    with open(lock_sha_p, encoding="utf-8") as f:
        if h != f.read().split()[0].lower():
            raise Dung("config_lock.json đã bị sửa sau khi khóa (mã băm không khớp config_lock.sha256.txt)")
    lock = doc_json(lock_p)
    mi = lock["models"]["HGB_B"]
    p = mi["file"] if os.path.exists(mi["file"]) else J(TACH, os.path.basename(mi["file"].replace("\\", "/")))
    if not os.path.exists(p):
        raise Dung("không thấy mô hình HGB_B: " + mi["file"])
    return {"lock_sha": h, "model_path": p, "model_sha": mi["sha256"], "features": list(lock["features"])}


def nap_mo_hinh(khoa, feats):
    import joblib
    if sha_file(khoa["model_path"]) != khoa["model_sha"]:
        raise Dung("mô hình HGB_B khác mã băm đã khóa: không được dùng")
    m = joblib.load(khoa["model_path"])
    if [str(c) for c in m.classes_] != CATS:
        raise Dung("thứ tự lớp của mô hình khác danh sách 8 lớp")
    if [str(x) for x in getattr(m, "feature_names_in_", [])] != list(feats):
        raise Dung("tên hoặc thứ tự đặc trưng của mô hình khác bản niêm phong")
    return m


def tinh_chi_so(y, p):
    """Chỉ số trên một đề. y, p: mảng nhãn thật / nhãn dự đoán (chuỗi)."""
    y, p = np.asarray(y, dtype=object), np.asarray(p, dtype=object)
    lops = [c for c in LOP_DE if (y == c).any()]
    theo_lop, f1s = {}, []
    for c in lops:
        tp = int(((y == c) & (p == c)).sum())
        n_that, n_doan = int((y == c).sum()), int((p == c).sum())
        rec = tp / n_that
        pre = tp / n_doan if n_doan else 0.0
        f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
        f1s.append(f1)
        theo_lop[c] = {"n": n_that, "recall": round(rec, 6), "precision": round(pre, 6), "f1": round(f1, 6)}
    nham = {c: {k: int(v) for k, v in pd.Series(p[y == c]).value_counts().sort_index().items()} for c in lops}
    out = {"so_dong": int(len(y)), "lop": lops, "macro_f1": round(float(np.mean(f1s)), 6),
           "accuracy": round(float((y == p).mean()), 6), "theo_lop": theo_lop, "ma_tran_nham": nham,
           "doan_ra_lop_ngoai_de": round(float((~np.isin(p, lops)).mean()), 6)}
    if (y == "Benign").any():
        out["bao_dong_gia"] = round(float((p[y == "Benign"] != "Benign").mean()), 6)
    if (y != "Benign").any():
        out["ty_le_phat_hien"] = round(float((p[y != "Benign"] != "Benign").mean()), 6)
    if (y == "DoS").any():
        out["dos_thanh_ddos"] = round(float((p[y == "DoS"] == "DDoS").mean()), 6)
    return out


class Kho:
    """Một kho đề: phong_thi/<ten>/ gồm de/, bang_ke.json, niem_phong.json, nhat_ky.jsonl, ket_qua/, bi_mat/."""

    def __init__(self, ten):
        if ten not in KHO_HOP_LE:
            raise Dung(f"tên kho phải là một trong {KHO_HOP_LE}")
        self.ten, self.dir = ten, J(GOC, ten)
        self.de_dir, self.kq_dir, self.bm_dir = J(self.dir, "de"), J(self.dir, "ket_qua"), J(self.dir, "bi_mat")
        self.bang_ke_p, self.niem_phong_p = J(self.dir, "bang_ke.json"), J(self.dir, "niem_phong.json")
        self.nhat_ky_p = J(self.dir, "nhat_ky.jsonl")

    # ---------------- nhật ký móc xích
    def doc_nhat_ky(self):
        if not os.path.exists(self.nhat_ky_p):
            return []
        out, truoc = [], KHONG
        with open(self.nhat_ky_p, encoding="utf-8") as f:
            for so, dong in enumerate(f, 1):
                if not dong.strip():
                    continue
                try:
                    e = json.loads(dong)
                except ValueError:
                    raise Dung(f"nhật ký hỏng ở dòng {so}: không đọc được")
                if e.get("i") != len(out) + 1 or e.get("truoc") != truoc or \
                        sha_obj({k: v for k, v in e.items() if k != "ma"}) != e.get("ma"):
                    raise Dung(f"nhật ký bị sửa hoặc bị xóa dòng ở dòng {so}: mã móc xích không khớp")
                out.append(e)
                truoc = e["ma"]
        return out

    def ghi(self, loai, noi_dung):
        cu = self.doc_nhat_ky()
        e = {"i": len(cu) + 1, "luc": bay_gio(), "loai": loai, "noi_dung": noi_dung,
             "truoc": cu[-1]["ma"] if cu else KHONG}
        e["ma"] = sha_obj(e)
        with open(self.nhat_ky_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return e

    # ---------------- trạng thái
    def bang_ke(self):
        if not os.path.exists(self.bang_ke_p):
            raise Dung(f"chưa có kho đề '{self.ten}' (không thấy {self.bang_ke_p})")
        return doc_json(self.bang_ke_p)

    @staticmethod
    def theo_lan(entries):
        """{lan: {loai: entry}} cho các bước của mỗi lần thi."""
        out = {}
        for e in entries:
            lan = e["noi_dung"].get("lan") if isinstance(e["noi_dung"], dict) else None
            if lan is not None:
                out.setdefault(lan, {})[e["loai"]] = e
        return out

    @staticmethod
    def de_da_dung(entries):
        return [e["noi_dung"]["de"] for e in entries if e["loai"] == "boc_de"]


def kiem_tra_truoc_thi(kho, khoa):
    """Mọi thứ phải đúng như lúc niêm phong, nếu không thì không cho thi."""
    entries = kho.doc_nhat_ky()
    seals = [e for e in entries if e["loai"] == "niem_phong"]
    if not seals:
        raise Dung(f"kho '{kho.ten}' chưa niêm phong (chạy: python phong_thi.py niem-phong --kho {kho.ten})")
    seal, ma = seals[-1]["noi_dung"]["niem_phong"], seals[-1]["noi_dung"]["ma_niem_phong"]
    if not os.path.exists(kho.niem_phong_p) or sha_obj(doc_json(kho.niem_phong_p)) != ma:
        raise Dung("niem_phong.json khác bản niêm phong ghi trong nhật ký")
    if sha_file(kho.bang_ke_p) != seal["bang_ke_sha256"]:
        raise Dung("bảng kê kho đề đã bị sửa sau khi niêm phong")
    if khoa["lock_sha"] != seal["khoa_cau_hinh_sha256"]:
        raise Dung("file khóa cấu hình khác lúc niêm phong")
    if sha_file(khoa["model_path"]) != seal["mo_hinh"]["sha256"]:
        raise Dung("mô hình khác lúc niêm phong")
    for n in MA_NGUON:
        if sha_ma_nguon(J(HERE, n)) != seal["ma_nguon"].get(n):
            raise Dung(f"mã nguồn {n} đã bị sửa sau khi niêm phong")
    cur = moi_truong()
    lech = [f"{k}: niêm phong {seal['moi_truong'].get(k)}, bây giờ {cur[k]}" for k in MT_SO_SANH
            if str(cur[k]) != str(seal["moi_truong"].get(k))]
    if lech:
        raise Dung("môi trường Python khác lúc niêm phong (" + "; ".join(lech) + ")")
    return entries, seal, ma


def tao_niem_phong(kho, khoa, ly_do=None):
    entries = kho.doc_nhat_ky()
    bk_sha = sha_file(kho.bang_ke_p) if os.path.exists(kho.bang_ke_p) else None
    if bk_sha is None:
        raise Dung(f"chưa có kho đề '{kho.ten}'")
    if not entries:
        kho.ghi("khoi_tao", {"kho": kho.ten, "bang_ke_sha256": bk_sha})
    elif entries[0]["noi_dung"].get("bang_ke_sha256") != bk_sha:
        raise Dung("bảng kê kho đề khác lúc khởi tạo nhật ký")
    cu = [e for e in entries if e["loai"] == "niem_phong"]
    if cu and not ly_do:
        raise Dung("kho này đã niêm phong. Muốn niêm phong lại phải ghi lý do: --ly-do \"...\"")
    if sha_file(khoa["model_path"]) != khoa["model_sha"]:
        raise Dung("mô hình HGB_B khác mã băm đã khóa")
    seal = {"kho": kho.ten, "bang_ke_sha256": bk_sha, "khoa_cau_hinh_sha256": khoa["lock_sha"],
            "mo_hinh": {"ten": "HGB_B", "tep": khoa["model_path"], "sha256": khoa["model_sha"]},
            "dac_trung": khoa["features"], "lop_de": LOP_DE, "quy_tac": QUY_TAC,
            "ma_nguon": {n: sha_ma_nguon(J(HERE, n)) for n in MA_NGUON},
            "moi_truong": moi_truong(), "luc": bay_gio(), "ly_do": ly_do, "lan_niem_phong": len(cu) + 1}
    ma = sha_obj(seal)
    ghi_json(kho.niem_phong_p, seal)
    if sha_obj(doc_json(kho.niem_phong_p)) != ma:
        raise Dung("ghi niem_phong.json không ổn định (mã đọc lại khác)")
    kho.ghi("niem_phong", {"ma_niem_phong": ma, "niem_phong": seal})
    return ma, seal


def hat_giong(bk_sha, lan, ma_np, r, t):
    return sha_obj({"bang_ke": bk_sha, "lan": lan, "niem_phong": ma_np, "r": r, "t": t})


def doc_bi_mat(kho, lan, c):
    p = J(kho.bm_dir, f"lan_{lan}.txt")
    if not os.path.exists(p):
        raise Dung(f"mất số bí mật của lần thi {lan} ({p})")
    with open(p, encoding="utf-8") as f:
        r = f.read().strip()
    if hashlib.sha256(r.encode("utf-8")).hexdigest() != c:
        raise Dung(f"số bí mật của lần thi {lan} không khớp mã cam kết")
    return r
