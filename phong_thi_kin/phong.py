# -*- coding: utf-8 -*-
"""DỊCH VỤ PHÒNG THI: giữ trạng thái một phòng thi đã niêm phong và làm hai kiểu thi.

  1. NỘP ĐỀ (thi bằng dữ liệu của mình): ai nạp một tệp có nhãn lên là ra một bài thi cho mô hình đã niêm phong.
  2. BỐC ĐỀ trong kho: module công bố mã cam kết c = SHA-256(r) TRƯỚC; người bốc gõ một chuỗi t; module mở r,
     hạt giống = SHA-256 của {"bang_ke","lan","niem_phong","r","t"} chọn một đề chưa bốc; chấm; mỗi đề bốc một lần.

Thư mục phòng (tạo bằng quan_tri_phong_thi.py trên máy nhóm, rồi niêm phong, sau đó không sửa):
    phong.json  niem_phong.json  mo_hinh/<tên>.joblib.gz  [kho/bang_ke.json, kho/de/*.csv.gz]  [doi_chieu/train_bam.npy]
Trạng thái chạy (mỗi niêm phong một thư mục con <12 ký tự đầu mã niêm phong>/):
    nhat_ky.jsonl (SỔ CÔNG KHAI)  du_doan/<mã thi>__<mô hình>.csv.gz  de_nop/<mã thi>.<đuôi>
Số bí mật r = HMAC-SHA256(khóa máy chủ, "<mã niêm phong>|<lần>|<nonce>"): không cần lưu r ra đĩa, khởi động lại vẫn
mở được cam kết, miễn khóa máy chủ (PHONG_THI_KHOA) giữ nguyên.
"""
import collections
import datetime
import hashlib
import hmac
import os
import platform
import secrets
import threading
import time

from . import PHIEN_BAN
from . import mo_hinh as MH
from .cham import tinh_chi_so, tom_tat
from .chung import (LoiPhong, bay_gio, chon_de, doc_gio, ghi_nguyen_tu, hat_giong, kiem_chuoi, nen, sha_bytes,
                    sha_ma_nguon, van_ban_ngan)
from .du_lieu import DauTrain, chuan_hoa_bang, dinh_dang, doc_bang
from .so import LoiSo, SoNhatKy, kiem_tra_so

J = os.path.join
GOC_MA = os.path.dirname(os.path.abspath(__file__))
GIO_VN = datetime.timezone(datetime.timedelta(hours=7))
MA_NGUON_LOI = ("__init__.py", "chung.py", "so.py", "cham.py", "mo_hinh.py", "du_lieu.py", "phong.py")
GIOI_HAN_MAC_DINH = {"dung_luong_mb": 20, "so_dong_toi_da": 300000, "phut_het_han": 30, "cam_ket_mo_toi_da": 20}
DUOI = {"csv": "csv", "csv.gz": "csv.gz", "parquet": "parquet"}


def ma_nguon_hien_tai():
    return {n: sha_ma_nguon(J(GOC_MA, n)) for n in MA_NGUON_LOI}


def moi_truong():
    out = {"python": platform.python_version(), "he_dieu_hanh": platform.system()}
    for ten, mod in (("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "sklearn"), ("joblib", "joblib"),
                     ("pyarrow", "pyarrow")):
        try:
            out[ten] = __import__(mod).__version__
        except Exception:
            out[ten] = None
    return out


def _doc(path):
    with open(path, "rb") as f:
        return f.read()


class PhongThi:
    def __init__(self, goc, trang_thai=None, khoa_bi_mat=None, guong=None, ma_vao=None):
        self.goc = os.path.abspath(goc)
        self.khoa = threading.RLock()
        self.canh_bao, self.chi_doc = [], None
        p_np = J(self.goc, "niem_phong.json")
        if not os.path.exists(p_np):
            raise LoiPhong(f"Phòng thi chưa niêm phong (không thấy {p_np}). Chạy quan_tri_phong_thi.py niem-phong.", 503)
        self.niem_phong_bytes = _doc(p_np)
        self.ma_np = sha_bytes(self.niem_phong_bytes)
        self.ma12 = self.ma_np[:12]
        import json
        self.niem_phong = json.loads(self.niem_phong_bytes.decode("utf-8"))
        self.phong_bytes = _doc(J(self.goc, "phong.json"))
        if sha_bytes(self.phong_bytes) != self.niem_phong["phong_sha256"]:
            self._khoa_ghi("phong.json khác bản đã niêm phong")
        self.ch = json.loads(self.phong_bytes.decode("utf-8"))
        self.dac_trung, self.lop = list(self.ch["dac_trung"]), list(self.ch["lop"])
        self.cot_nhan, self.lop_lanh = self.ch.get("cot_nhan", "category"), self.ch.get("lop_lanh", "Benign")
        self.cap_nham = [tuple(x) for x in self.ch.get("cap_nham", [])]
        self.gioi_han = dict(GIOI_HAN_MAC_DINH, **(self.ch.get("gioi_han") or {}))
        # mô hình
        self.mo_hinh = {}
        sha_np = {m["ten"]: m["sha256"] for m in self.niem_phong["mo_hinh"]}
        for muc in self.ch["mo_hinh"]:
            if sha_np.get(muc["ten"]) != muc["sha256"]:
                self._khoa_ghi(f"mô hình {muc['ten']}: mã trong phong.json khác niêm phong")
                continue
            try:
                self.mo_hinh[muc["ten"]] = MH.nap(muc, J(self.goc, *muc["tep"].split("/")), self.dac_trung, self.lop)
            except LoiPhong as e:
                self._khoa_ghi(e.thong_bao)
            except Exception as e:
                self._khoa_ghi(f"không nạp được mô hình {muc['ten']} ({type(e).__name__}: {e})")
        # kho đề
        self.bang_ke, self.bang_ke_bytes, self.bk_sha, self.de = None, None, None, {}
        if self.niem_phong.get("bang_ke_sha256"):
            self.bang_ke_bytes = _doc(J(self.goc, "kho", "bang_ke.json"))
            self.bk_sha = sha_bytes(self.bang_ke_bytes)
            if self.bk_sha != self.niem_phong["bang_ke_sha256"]:
                self._khoa_ghi("bảng kê kho đề khác bản đã niêm phong")
            self.bang_ke = json.loads(self.bang_ke_bytes.decode("utf-8"))
            self.de = {d["ten"]: d for d in self.bang_ke["de"]}
        # đối chiếu train
        self.dau_train = None
        dc = self.ch.get("doi_chieu_train")
        if dc:
            p = J(self.goc, *dc["tep"].split("/"))
            if not os.path.exists(p) or sha_bytes(_doc(p)) != self.niem_phong.get("doi_chieu_train_sha256"):
                self._khoa_ghi("tệp đối chiếu train thiếu hoặc khác bản đã niêm phong")
            else:
                self.dau_train = DauTrain(p)
        # mã nguồn lõi và môi trường
        hien = ma_nguon_hien_tai()
        lech = [n for n in MA_NGUON_LOI if hien.get(n) != self.niem_phong["ma_nguon"].get(n)]
        if lech:
            self._khoa_ghi("mã nguồn lõi khác lúc niêm phong: " + ", ".join(lech))
        self.mt = moi_truong()
        mt_np = self.niem_phong.get("moi_truong", {})
        for k in ("sklearn", "numpy", "joblib", "pandas"):
            if str(self.mt.get(k)) != str(mt_np.get(k)):
                self.canh_bao.append(f"LƯU Ý: {k} trên máy này là {self.mt.get(k)}, lúc niêm phong là {mt_np.get(k)}")
        # thư mục trạng thái, khóa bí mật
        goc_tt = trang_thai or os.environ.get("PHONG_THI_TRANG_THAI") or J(self.goc, "trang_thai")
        self.tt = J(goc_tt, self.ma12)
        os.makedirs(self.tt, exist_ok=True)
        k = khoa_bi_mat or os.environ.get("PHONG_THI_KHOA")
        if not k:
            p_k = J(goc_tt, "khoa_bi_mat.txt")
            if not os.path.exists(p_k):
                ghi_nguyen_tu(p_k, secrets.token_hex(32).encode("ascii"))
                self.canh_bao.append("LƯU Ý: chưa đặt PHONG_THI_KHOA nên máy tự tạo khóa trong thư mục trạng thái; "
                                     "trên web miễn phí, khởi động lại có thể mất khóa này")
            k = _doc(p_k).decode("ascii").strip()
        self._k = k.encode("utf-8")
        self.kiem_khoa = hashlib.sha256(b"kiem-khoa|" + self._k).hexdigest()[:16]
        self.ma_vao = ma_vao or os.environ.get("PHONG_THI_MA_VAO") or None
        # sổ (khôi phục từ GitHub nếu có)
        self.guong = guong
        self.dong_bo = None
        self._cho_guong, self._luc_thu = None, 0.0
        self.p_so = J(self.tt, "nhat_ky.jsonl")
        if guong is not None:
            self._khoi_phuc(self.p_so, so_lan=3)
        self._mo_so()

    def _mo_so(self):
        """Đọc sổ trên đĩa, dựng chỉ mục; sổ rỗng thì ghi dòng khởi tạo (trừ khi đang chờ tải sổ từ GitHub)."""
        try:
            self.so = SoNhatKy(self.p_so)
        except LoiSo as e:
            raise LoiPhong(f"Sổ công khai bị hỏng: {e}. Không mở phòng thi.", 503)
        self.thi, self.da_boc, self.so_boc, self.so_nop = {}, [], 0, 0
        for e, m in zip(self.so.dong, self.so.ma):
            self._chi_muc(e, m)
        if self._cho_guong:
            return
        if self.so.so_dong == 0:
            if self.chi_doc:
                raise LoiPhong("Không mở được phòng thi: " + self.chi_doc, 503)
            self._ghi("khoi_tao", {"phien_ban": PHIEN_BAN, "ma_niem_phong": self.ma_np,
                                   "phong_sha256": self.niem_phong["phong_sha256"], "bang_ke_sha256": self.bk_sha,
                                   "mo_hinh": self.niem_phong["mo_hinh"],
                                   "doi_chieu_train_sha256": self.niem_phong.get("doi_chieu_train_sha256"),
                                   "kiem_khoa": self.kiem_khoa})
        else:
            g = self.so.dong[0]
            if g["loai"] != "khoi_tao" or g["noi_dung"].get("ma_niem_phong") != self.ma_np:
                raise LoiPhong("Sổ trong thư mục trạng thái thuộc một niêm phong khác.", 503)
            if g["noi_dung"].get("kiem_khoa") != self.kiem_khoa:
                self.canh_bao.append("LƯU Ý: khóa bí mật máy chủ khác lúc mở sổ; lượt bốc đang chờ chuỗi sẽ không mở "
                                     "được cam kết và sẽ bị hủy (ghi rõ trong sổ)")
        if self.guong is not None and self.dong_bo is None:
            from .guong_github import DongBoNen
            self.dong_bo = DongBoNen(self.guong, khi_re_nhanh=lambda: self._khoa_ghi(
                "sổ trên GitHub bị đổi ở nơi khác (rẽ nhánh); ngừng thi để không ghi đè"))
            self.dong_bo.bat_dau()
            for ten, b in (("niem_phong.json", self.niem_phong_bytes), ("phong.json", self.phong_bytes),
                           ("bang_ke.json", self.bang_ke_bytes), ("README.md", self._readme_guong().encode("utf-8"))):
                if b is not None:
                    self.dong_bo.them(f"{self.ma12}/{ten}", (lambda x=b: x), f"phòng {self.ma12}: {ten}")
            self._day_so(ngay=False)
        if not self.chi_doc:
            self.hoan_tat_do_dang()

    def _thu_lai_guong(self):
        """Lúc khởi động chưa tải được sổ từ GitHub (mạng lỗi) thì thử lại, tối đa mỗi 15 giây một lần."""
        if not self._cho_guong or time.monotonic() - self._luc_thu < 15:
            return
        self._luc_thu = time.monotonic()
        if self._khoi_phuc(self.p_so, so_lan=1):
            self.canh_bao = [x for x in self.canh_bao if "chưa tải được sổ" not in x]
            self._mo_so()

    # ------------------------------------------------------------ nội bộ
    def _khoa_ghi(self, ly_do):
        self.canh_bao.append("KHÓA THI: " + ly_do)
        self.chi_doc = (self.chi_doc + "; " if self.chi_doc else "") + ly_do

    def _kiem_ghi(self):
        if self._cho_guong:
            with self.khoa:
                self._thu_lai_guong()
            if self._cho_guong:
                raise LoiPhong("Chưa tải được sổ công khai từ GitHub nên tạm chưa cho thi (để không ghi đè sổ cũ). "
                               "Thử lại sau ít phút.", 503)
        if self.chi_doc:
            raise LoiPhong("Phòng thi đang tạm khóa, chỉ xem được: " + self.chi_doc, 503)
        if not self.mo_hinh:
            raise LoiPhong("Phòng thi chưa nạp được mô hình nào.", 503)

    def _khoi_phuc(self, p_so, so_lan=1):
        """Lấy sổ từ GitHub về. Trả về True nếu đã so xong (kể cả khi phát hiện hỏng/rẽ nhánh và khóa thi),
        False nếu chưa liên lạc được GitHub (khi đó tạm chưa cho thi, để không tạo sổ mới đè lên sổ cũ)."""
        ten = f"{self.ma12}/nhat_ky.jsonl"
        for lan in range(so_lan):
            try:
                xa = self.guong.tai(ten)
                break
            except Exception as e:
                loi = e
                if lan + 1 < so_lan:
                    time.sleep(1.5)
        else:
            self._cho_guong = f"chưa tải được sổ từ GitHub ({loi})"
            if not any("chưa tải được sổ" in x for x in self.canh_bao):
                self.canh_bao.append(f"LƯU Ý: {self._cho_guong}; tạm chưa cho thi, sẽ tự thử lại")
            return False
        self._cho_guong = None
        gan = _doc(p_so) if os.path.exists(p_so) else None
        if xa is not None:
            self.guong._sha[self.guong._duong(ten)] = self.guong.sha_blob(xa)
        if xa is None or xa == gan:
            return True
        try:
            kiem_tra_so(xa)
        except LoiSo as e:
            self._khoa_ghi(f"sổ trên GitHub bị hỏng ({e})")
            return True
        if gan is None or xa.startswith(gan):
            ghi_nguyen_tu(p_so, xa)
        elif not gan.startswith(xa):
            self._khoa_ghi("sổ trên máy này và sổ trên GitHub rẽ nhánh (khác nhau ở giữa)")
        return True

    def _ghi(self, loai, nd):
        e, m = self.so.ghi(loai, nd)
        self._chi_muc(e, m)
        return e, m

    def _chi_muc(self, e, m):
        loai, nd = e["loai"], e["noi_dung"]
        if loai == "khoi_tao":
            return
        mt = nd.get("ma_thi")
        if loai == "cam_ket":
            self.so_boc = max(self.so_boc, nd["lan"])
            self.thi[mt] = {"loai": "boc", "buoc": {}}
        elif loai == "nop_de":
            self.so_nop += 1
            self.thi[mt] = {"loai": "nop", "buoc": {}}
        elif loai == "boc_de":
            self.da_boc.append(nd["de"])
        if mt in self.thi:
            self.thi[mt]["buoc"][loai] = (e, m)

    @staticmethod
    def _tt(m):
        """xong | huy | cho_chuoi | dang_cham | loi. Lượt bốc gặp lỗi tệp đề vẫn là dang_cham: khôi phục đúng tệp
        rồi khởi động lại thì chấm tiếp đúng đề đã bốc. Lượt nộp gặp lỗi thì dừng hẳn (loi)."""
        b = m["buoc"]
        if "ket_qua" in b:
            return "xong"
        if "huy" in b:
            return "huy"
        if m["loai"] == "boc":
            return "cho_chuoi" if set(b) == {"cam_ket"} else "dang_cham"
        return "loi" if "loi" in b else "dang_cham"

    def _lay(self, ma_thi, loai=None):
        m = self.thi.get(str(ma_thi or "").strip().upper())
        if m is None or (loai and m["loai"] != loai):
            raise LoiPhong(f"Không có lần thi '{ma_thi}'.", 404)
        return m

    def _r(self, lan, nonce):
        return hmac.new(self._k, f"{self.ma_np}|{lan}|{nonce}".encode("utf-8"), hashlib.sha256).hexdigest()

    def _de_con_lai(self):
        return sorted(set(self.de) - set(self.da_boc))

    def _day_so(self, ngay):
        if self.dong_bo is None:
            return None
        ten, td = f"{self.ma12}/nhat_ky.jsonl", f"sổ {self.ma12}: {self.so.so_dong} dòng"
        if ngay:
            return self.dong_bo.day_ngay(ten, self.so.van_ban, td)
        self.dong_bo.them(ten, self.so.van_ban, td)
        return None

    def _day_tep(self, ten, path):
        if self.dong_bo is not None and os.path.exists(path):
            self.dong_bo.them(f"{self.ma12}/{ten}", (lambda p=path: _doc(p)), f"phòng {self.ma12}: {ten}")

    def _readme_guong(self):
        return (f"# Sổ công khai của phòng thi {self.ma12}\n\n"
                f"Mã niêm phong (SHA-256 của niem_phong.json): `{self.ma_np}`\n\n"
                "Tệp `nhat_ky.jsonl` do module phòng thi tự đẩy lên sau mỗi bước. Mỗi dòng có `truoc` là SHA-256 "
                "của các byte dòng trước, nên sửa, chèn hay xóa một dòng là đứt móc xích. Lịch sử commit của GitHub "
                "ghi lúc từng mã cam kết được đẩy lên, trước khi người bốc gõ chuỗi.\n\n"
                "Kiểm tra: `python kiem_tra_phong_thi_web.py <thư mục này>`.\n")

    # ------------------------------------------------------------ chấm
    def _cham(self, ma_thi, X, y):
        da_thay = self.dau_train.da_thay(X) if self.dau_train is not None else None
        theo = {}
        for ten, mh in self.mo_hinh.items():
            t0 = time.perf_counter()
            pred = mh.du_doan(X)
            giay = time.perf_counter() - t0
            cs = tinh_chi_so(y, pred, self.lop, self.lop_lanh, self.cap_nham)
            csv = ("dong,du_doan\n" + "".join(f"{i},{p}\n" for i, p in enumerate(pred))).encode("utf-8")
            p_dd = J(self.tt, "du_doan", f"{ma_thi}__{ten}.csv.gz")
            ghi_nguyen_tu(p_dd, nen(csv))
            muc = {"sha256": mh.sha256, "quy_tac": mh.quy_tac, "du_doan_sha256": sha_bytes(csv), "chi_so": cs,
                   "giay_du_doan": round(giay, 3)}
            if da_thay is not None and da_thay.any() and (~da_thay).any():
                muc["chi_so_chua_thay"] = tinh_chi_so(y[~da_thay], pred[~da_thay], self.lop, self.lop_lanh, self.cap_nham)
            theo[ten] = muc
        out = {"ma_thi": ma_thi, "theo_mo_hinh": theo,
               "moi_truong": {k: self.mt.get(k) for k in ("python", "numpy", "pandas", "sklearn", "joblib")}}
        if da_thay is not None:
            out["doi_chieu_train"] = {"so_dong": int(len(y)), "so_dong_da_thay": int(da_thay.sum()),
                                      "ti_le_da_thay": round(float(da_thay.mean()), 6)}
        return out

    def _doc_de(self, de):
        d = self.de[de]
        p = J(self.goc, *d["tep"].split("/"))
        if not os.path.exists(p):
            return None, p
        b = _doc(p)
        return (b if sha_bytes(b) == d["sha256"] else False), p

    def _boc_va_cham(self, ma_thi):
        m = self.thi[ma_thi]
        ck = m["buoc"]["cam_ket"][0]["noi_dung"]
        if "boc_de" not in m["buoc"]:
            t = m["buoc"]["nhan_so"][0]["noi_dung"]["t"]
            r = self._r(ck["lan"], ck["nonce"])
            if sha_bytes(r.encode("utf-8")) != ck["c"]:
                self._ghi("huy", {"ma_thi": ma_thi, "lan": ck["lan"], "r": None,
                                  "ly_do": "khóa bí mật của máy chủ đã đổi nên không mở được cam kết; lượt này không bốc"})
                raise LoiPhong("Máy chủ không mở được cam kết của lượt này (khóa bí mật đã đổi). Lượt bị hủy, "
                               "đã ghi vào sổ. Hãy bốc lượt mới.", 500)
            con = self._de_con_lai()
            if not con:
                self._ghi("huy", {"ma_thi": ma_thi, "lan": ck["lan"], "r": r, "ly_do": "kho đã hết đề trước khi bốc"})
                raise LoiPhong("Kho vừa hết đề chưa bốc. Lượt bị hủy.", 409)
            hg = hat_giong(self.bk_sha, ck["lan"], self.ma_np, r, t)
            idx, de = chon_de(hg, con)
            self._ghi("boc_de", {"ma_thi": ma_thi, "lan": ck["lan"], "r": r, "hat_giong": hg, "de_con_lai": len(con),
                                 "chi_so": idx, "de": de, "de_sha256": self.de[de]["sha256"]})
        bd = m["buoc"]["boc_de"][0]["noi_dung"]
        b, p = self._doc_de(bd["de"])
        if not b:
            ly_do = "thiếu tệp đề" if b is None else "tệp đề khác mã băm trong bảng kê"
            if "loi" not in m["buoc"]:
                self._ghi("loi", {"ma_thi": ma_thi, "loi": ly_do + "; lượt này treo ở đúng đề đã bốc, không bốc đề khác"})
            raise LoiPhong(f"Không chấm được đề {bd['de']}: {ly_do}.", 500)
        X, y, _ = chuan_hoa_bang(doc_bang(b), self.dac_trung, self.cot_nhan, self.lop, 10 ** 9)
        nd = self._cham(ma_thi, X, y)
        nd.update({"de": bd["de"], "de_sha256": self.de[bd["de"]]["sha256"]})
        self._ghi("ket_qua", nd)
        self._day_tep(f"de_da_boc/{os.path.basename(p)}", p)
        for ten in self.mo_hinh:
            self._day_tep(f"du_doan/{ma_thi}__{ten}.csv.gz", J(self.tt, "du_doan", f"{ma_thi}__{ten}.csv.gz"))

    def _huy(self, ma_thi, ly_do):
        ck = self.thi[ma_thi]["buoc"]["cam_ket"][0]["noi_dung"]
        r = self._r(ck["lan"], ck["nonce"])
        if sha_bytes(r.encode("utf-8")) != ck["c"]:
            r, ly_do = None, ly_do + "; khóa bí mật máy chủ đã đổi nên không công bố được số bí mật"
        self._ghi("huy", {"ma_thi": ma_thi, "lan": ck["lan"], "r": r, "ly_do": ly_do})

    # ------------------------------------------------------------ thao tác công khai
    def huy_het_han(self):
        with self.khoa:
            now = datetime.datetime.now(datetime.timezone.utc)
            n = 0
            for mt, m in list(self.thi.items()):
                if m["loai"] == "boc" and self._tt(m) == "cho_chuoi":
                    if doc_gio(m["buoc"]["cam_ket"][0]["noi_dung"]["het_han"]) < now:
                        self._huy(mt, "hết hạn mà người bốc chưa gửi chuỗi; công bố số bí mật, không bốc đề")
                        n += 1
            if n:
                self._day_so(ngay=False)
            return n

    def hoan_tat_do_dang(self):
        """Lúc khởi động: lượt đã nhận chuỗi thì bốc/chấm tiếp đúng như sổ ghi (không bao giờ bốc lại)."""
        with self.khoa:
            for mt, m in list(self.thi.items()):
                if self._tt(m) != "dang_cham":
                    continue
                try:
                    if m["loai"] == "boc":
                        self._boc_va_cham(mt)
                    else:
                        nd = m["buoc"]["nop_de"][0]["noi_dung"]
                        p = J(self.tt, "de_nop", f"{mt}.{DUOI[nd['dinh_dang']]}")
                        if not os.path.exists(p) or sha_bytes(_doc(p)) != nd["du_lieu_sha256"]:
                            self._ghi("loi", {"ma_thi": mt, "loi": "máy chủ khởi động lại trước khi chấm xong và "
                                                                  "không còn tệp đã nộp; không có kết quả"})
                            continue
                        X, y, _ = chuan_hoa_bang(doc_bang(_doc(p)), self.dac_trung, self.cot_nhan, self.lop, 10 ** 9)
                        self._ghi("ket_qua", self._cham(mt, X, y))
                except LoiPhong as e:
                    self.canh_bao.append(f"LƯU Ý: lần thi {mt} chưa làm tiếp được: {e.thong_bao}")
            self.huy_het_han()
            self._day_so(ngay=False)

    def bat_dau_boc(self, ma_vao=None, nguoi_boc=""):
        self._kiem_ghi()
        if not self.de:
            raise LoiPhong("Phòng này không có kho đề để bốc.", 404)
        if self.ma_vao and not hmac.compare_digest(str(ma_vao or "").encode("utf-8"), self.ma_vao.encode("utf-8")):
            raise LoiPhong("Mã vào kho không đúng.", 403)
        with self.khoa:
            self.huy_het_han()
            con = self._de_con_lai()
            if not con:
                raise LoiPhong("Kho đã hết đề chưa bốc.", 409)
            mo = sum(1 for m in self.thi.values() if m["loai"] == "boc" and self._tt(m) == "cho_chuoi")
            if mo >= self.gioi_han["cam_ket_mo_toi_da"]:
                raise LoiPhong("Đang có quá nhiều lượt bốc chờ chuỗi. Thử lại sau ít phút.", 429)
            lan = self.so_boc + 1
            mt = f"B{lan:04d}"
            nonce = secrets.token_hex(16)
            c = sha_bytes(self._r(lan, nonce).encode("utf-8"))
            het = bay_gio(self.gioi_han["phut_het_han"])
            e, ma = self._ghi("cam_ket", {"ma_thi": mt, "lan": lan, "c": c, "nonce": nonce, "de_con_lai": len(con),
                                          "het_han": het, "nguoi_boc": van_ban_ngan(nguoi_boc, 60)})
        neo = self._day_so(ngay=True)
        return {"ma_thi": mt, "lan": lan, "c": c, "luc": e["luc"], "het_han": het, "de_con_lai": len(con),
                "dong": e["i"], "ma_dong": ma, "da_neo_github": neo, "ma_niem_phong": self.ma_np,
                "bang_ke_sha256": self.bk_sha}

    def nhan_chuoi(self, ma_thi, t):
        t = kiem_chuoi(t)
        self._kiem_ghi()
        with self.khoa:
            m = self._lay(ma_thi, "boc")
            mt = str(ma_thi).strip().upper()
            st = self._tt(m)
            if st == "huy":
                raise LoiPhong("Lượt bốc này đã bị hủy (hết hạn hoặc người bốc hủy). Hãy bốc lượt mới.", 409)
            if st != "cho_chuoi":
                raise LoiPhong("Lượt bốc này đã nhận chuỗi rồi; xem giấy chứng nhận của lượt.", 409)
            ck = m["buoc"]["cam_ket"][0]["noi_dung"]
            if doc_gio(ck["het_han"]) < datetime.datetime.now(datetime.timezone.utc):
                self._huy(mt, "hết hạn mà người bốc chưa gửi chuỗi; công bố số bí mật, không bốc đề")
                self._day_so(ngay=False)
                raise LoiPhong("Lượt bốc đã quá hạn nên bị hủy. Hãy bốc lượt mới.", 409)
            self._ghi("nhan_so", {"ma_thi": mt, "lan": ck["lan"], "t": t})
            try:
                self._boc_va_cham(mt)
            finally:
                self._day_so(ngay=False)
        return self.giay(mt)

    def huy_luot(self, ma_thi):
        with self.khoa:
            m = self._lay(ma_thi, "boc")
            if self._tt(m) != "cho_chuoi":
                raise LoiPhong("Chỉ hủy được lượt đang chờ chuỗi.", 409)
            mt = str(ma_thi).strip().upper()
            self._huy(mt, "người bốc hủy trước khi gửi chuỗi; công bố số bí mật, không bốc đề")
            self._day_so(ngay=False)
        return self.giay(mt)

    def nop_de(self, data, ten_tep="", ghi_chu="", nguoi_nop="", cong_khai=False):
        self._kiem_ghi()
        gh = self.gioi_han
        if len(data) > gh["dung_luong_mb"] * 1024 * 1024:
            raise LoiPhong(f"Tệp lớn hơn {gh['dung_luong_mb']} MB.", 413)
        dd = dinh_dang(data)
        X, y, gc = chuan_hoa_bang(doc_bang(data), self.dac_trung, self.cot_nhan, self.lop, gh["so_dong_toi_da"])
        theo_lop = {c: int((y == c).sum()) for c in self.lop if (y == c).any()}
        with self.khoa:
            self._kiem_ghi()
            mt = f"N{self.so_nop + 1:04d}"
            p = J(self.tt, "de_nop", f"{mt}.{DUOI[dd]}")
            ghi_nguyen_tu(p, data)
            self._ghi("nop_de", {"ma_thi": mt, "du_lieu_sha256": sha_bytes(data), "dinh_dang": dd,
                                 "ten_tep": van_ban_ngan(os.path.basename(str(ten_tep or "")), 80),
                                 "so_dong": int(len(y)), "theo_lop": theo_lop, "ghi_chu": van_ban_ngan(ghi_chu, 300),
                                 "nguoi_nop": van_ban_ngan(nguoi_nop, 60), "cong_khai": bool(cong_khai),
                                 "ghi_chu_du_lieu": gc})
            try:
                nd = self._cham(mt, X, y)
            except Exception as ex:
                self._ghi("loi", {"ma_thi": mt, "loi": f"lỗi khi chấm ({type(ex).__name__})"})
                self._day_so(ngay=False)
                raise LoiPhong(f"Lỗi khi chấm ({type(ex).__name__}). Đã ghi vào sổ.", 500)
            self._ghi("ket_qua", nd)
            for ten in self.mo_hinh:
                self._day_tep(f"du_doan/{mt}__{ten}.csv.gz", J(self.tt, "du_doan", f"{mt}__{ten}.csv.gz"))
            if cong_khai:
                self._day_tep(f"de_nop/{os.path.basename(p)}", p)
            self._day_so(ngay=False)
        return self.giay(mt)

    # ------------------------------------------------------------ đọc
    def thong_tin(self):
        with self.khoa:
            return self._thong_tin()

    def _thong_tin(self):
        con = self._de_con_lai() if self.de else []
        out = {"phien_ban": PHIEN_BAN, "ten_phong": self.ch.get("ten_phong"), "mo_ta": self.ch.get("mo_ta"),
               "ma_niem_phong": self.ma_np, "niem_phong_luc": self.niem_phong.get("luc"),
               "mo_hinh": [{"ten": m["ten"], "sha256": m["sha256"], "quy_tac": m.get("quy_tac"),
                            "mo_ta": m.get("mo_ta"), "da_nap": m["ten"] in self.mo_hinh,
                            "cho_tai": bool(m.get("cho_tai", True))} for m in self.ch["mo_hinh"]],
               "dac_trung": self.dac_trung, "cot_nhan": self.cot_nhan, "lop": self.lop, "lop_lanh": self.lop_lanh,
               "kho": None, "so": {"so_dong": self.so.so_dong, "dau_so": self.so.dau_so},
               "gioi_han": self.gioi_han, "chi_doc": self.chi_doc, "canh_bao": list(self.canh_bao),
               "doi_chieu_train": bool(self.dau_train is not None), "can_ma_vao": bool(self.ma_vao),
               "so_lan": {"boc": self.so_boc, "nop": self.so_nop}}
        if self.bang_ke:
            out["kho"] = {"ten_kho": self.bang_ke.get("ten_kho"), "mo_ta": self.bang_ke.get("mo_ta"),
                          "so_de": len(self.de), "con_lai": len(con), "lop": self.bang_ke.get("lop"),
                          "bang_ke_sha256": self.bk_sha}
        if self.dong_bo is not None:
            out["github"] = {"repo": self.guong.repo, "xem": self.guong.url_xem(self.ma12), "loi": self.dong_bo.loi,
                             "luc_day_cuoi": self.dong_bo.luc_ok, "con_cho_day": self.dong_bo.con_cho()}
        return out

    def danh_sach(self):
        with self.khoa:
            return self._danh_sach()

    def _danh_sach(self):
        out = []
        for mt, m in reversed(list(self.thi.items())):
            b = m["buoc"]
            dau = b["cam_ket" if m["loai"] == "boc" else "nop_de"][0]
            r = {"ma_thi": mt, "loai": "Bốc đề" if m["loai"] == "boc" else "Nộp dữ liệu", "trang_thai": self._tt(m),
                 "luc": dau["luc"], "dong": dau["i"]}
            if m["loai"] == "boc":
                r["nguoi"] = dau["noi_dung"].get("nguoi_boc", "")
                if "boc_de" in b:
                    r["de"] = b["boc_de"][0]["noi_dung"]["de"]
            else:
                nd = dau["noi_dung"]
                r.update({"nguoi": nd.get("nguoi_nop", ""), "de": nd.get("ten_tep", ""), "so_dong": nd["so_dong"]})
            if "ket_qua" in b:
                kq = b["ket_qua"][0]["noi_dung"]
                r["tom_tat"] = {ten: tom_tat(v["chi_so"]) for ten, v in kq["theo_mo_hinh"].items()}
                r["so_dong"] = next(iter(kq["theo_mo_hinh"].values()))["chi_so"]["so_dong"]
                if kq.get("doi_chieu_train"):
                    r["ti_le_da_thay"] = kq["doi_chieu_train"]["ti_le_da_thay"]
            out.append(r)
        return out

    def giay(self, ma_thi):
        """Giấy chứng nhận của một lần thi: gom đúng các dòng sổ của lần đó, kèm mã từng dòng."""
        with self.khoa:
            m = self._lay(ma_thi)
            mt = str(ma_thi).strip().upper()
            b = m["buoc"]
            g = {"phien_ban": PHIEN_BAN, "ma_thi": mt, "loai": "boc_de" if m["loai"] == "boc" else "nop_de",
                 "trang_thai": self._tt(m), "ten_phong": self.ch.get("ten_phong"), "ma_niem_phong": self.ma_np,
                 "mo_hinh_niem_phong": self.niem_phong["mo_hinh"],
                 "cac_dong": {k: {"dong": e["i"], "ma": ma, "luc": e["luc"]} for k, (e, ma) in b.items()},
                 "dau_so_luc_cap": {"dong": self.so.so_dong, "ma": self.so.dau_so, "luc": bay_gio()}}
            for k, (e, ma) in b.items():
                g[k] = e["noi_dung"]
            if m["loai"] == "boc":
                g["bang_ke_sha256"] = self.bk_sha
                g["cach_kiem_tra"] = [
                    "1. SHA-256 của số bí mật r (boc_de.r) phải bằng mã cam kết c (cam_ket.c), và c có trong sổ TRƯỚC dòng nhận chuỗi.",
                    '2. Hạt giống = SHA-256 của chuỗi JSON {"bang_ke":...,"lan":...,"niem_phong":...,"r":...,"t":...} '
                    "(khóa xếp a-z, không dấu cách) phải bằng boc_de.hat_giong.",
                    "3. Chỉ số = hạt giống (đọc như số hệ 16) chia lấy dư cho số đề chưa bốc; đề = đề thứ (chỉ số + 1) "
                    "trong danh sách đề chưa bốc xếp theo tên.",
                    "4. Mã mô hình trong kết quả phải bằng mã trong niêm phong; mã dòng phải có trong sổ công khai.",
                    "Máy làm giúp: trang Phòng thi > Kiểm tra sổ, hoặc python kiem_tra_phong_thi_web.py."]
            else:
                g["cach_kiem_tra"] = [
                    "1. SHA-256 tệp bạn đã nộp phải bằng nop_de.du_lieu_sha256.",
                    "2. Mã mô hình trong kết quả phải bằng mã trong niêm phong (công bố trước khi bạn nộp).",
                    "3. Dòng nộp đề và dòng kết quả phải có trong sổ công khai với đúng mã dòng ghi ở đây.",
                    "4. Muốn chắc cả phần dự đoán: tải mô hình về, chạy lại trên tệp của bạn rồi so với tệp dự đoán."]
            return g

    def giay_txt(self, ma_thi):
        g = self.giay(ma_thi)

        def gvn(x):
            try:
                return doc_gio(x).astimezone(GIO_VN).strftime("%d/%m/%Y %H:%M:%S") + " giờ VN"
            except Exception:
                return str(x)
        L = [f"GIẤY CHỨNG NHẬN LẦN THI {g['ma_thi']} - {g['ten_phong']}",
             f"Kiểu thi: {'bốc đề trong kho' if g['loai'] == 'boc_de' else 'nộp dữ liệu'} | trạng thái: {g['trang_thai']}",
             f"Mã niêm phong phòng thi: {g['ma_niem_phong']}"]
        for m in g["mo_hinh_niem_phong"]:
            L.append(f"Mô hình {m['ten']}: {m['sha256']}")
        L.append("")
        if g["loai"] == "boc_de":
            ck = g["cam_ket"]
            L += [f"Mã cam kết c (công bố trước khi người bốc gõ chuỗi): {ck['c']}",
                  f"  ghi ở dòng {g['cac_dong']['cam_ket']['dong']} lúc {gvn(g['cac_dong']['cam_ket']['luc'])}"
                  + (f", người bốc: {ck['nguoi_boc']}" if ck.get("nguoi_boc") else "")]
            if "nhan_so" in g:
                L.append(f"Chuỗi người bốc gõ t: {g['nhan_so']['t']}")
            if "boc_de" in g:
                bd = g["boc_de"]
                L += [f"Số bí mật r (mở sau): {bd['r']}", f"Hạt giống: {bd['hat_giong']}",
                      f"Đề bốc được: {bd['de']} (thứ {bd['chi_so'] + 1} trong {bd['de_con_lai']} đề chưa bốc), "
                      f"SHA-256 {bd['de_sha256']}", f"Bảng kê kho: {g['bang_ke_sha256']}"]
            if "huy" in g:
                L.append(f"ĐÃ HỦY: {g['huy']['ly_do']}; số bí mật công bố: {g['huy'].get('r')}")
        else:
            nd = g["nop_de"]
            L += [f"Tệp nộp: {nd['ten_tep'] or '(không tên)'} | {nd['so_dong']:,} dòng | SHA-256 {nd['du_lieu_sha256']}",
                  "Số dòng theo lớp: " + ", ".join(f"{k} {v:,}" for k, v in nd["theo_lop"].items())]
            if nd.get("nguoi_nop"):
                L.append(f"Người nộp: {nd['nguoi_nop']}")
            if nd.get("ghi_chu"):
                L.append(f"Ghi chú: {nd['ghi_chu']}")
            for x in nd.get("ghi_chu_du_lieu") or []:
                L.append(f"Lưu ý dữ liệu: {x}")
        if "ket_qua" in g:
            kq = g["ket_qua"]
            L.append("")
            if kq.get("doi_chieu_train"):
                dc = kq["doi_chieu_train"]
                L.append(f"Đối chiếu train: {dc['so_dong_da_thay']:,}/{dc['so_dong']:,} dòng đã thấy trong train "
                         f"({dc['ti_le_da_thay']:.1%})")
            for ten, v in kq["theo_mo_hinh"].items():
                cs = v["chi_so"]
                L.append(f"Kết quả {ten} trên {cs['so_dong']:,} dòng, {len(cs['lop'])} lớp ({', '.join(cs['lop'])}):")
                L.append(f"  Macro-F1 {cs['macro_f1']:.4f} | accuracy {cs['accuracy']:.4f}"
                         + (f" | báo động giả {cs['bao_dong_gia']:.4f}" if "bao_dong_gia" in cs else "")
                         + (f" | phát hiện tấn công {cs['ty_le_phat_hien']:.4f}" if "ty_le_phat_hien" in cs else "")
                         + "".join(f" | {k} {x:.4f}" for k, x in (cs.get("nham_cap") or {}).items()))
                for c, x in cs["theo_lop"].items():
                    L.append(f"  {c:10s}: recall {x['recall']:.4f} | precision {x['precision']:.4f} | F1 {x['f1']:.4f} | {x['n']:,} dòng")
                if v.get("chi_so_chua_thay"):
                    L.append(f"  Riêng dòng chưa thấy trong train: Macro-F1 {v['chi_so_chua_thay']['macro_f1']:.4f}")
                L.append(f"  SHA-256 tệp dự đoán: {v['du_doan_sha256']}")
        if "loi" in g:
            L.append(("Trước khi chấm xong từng gặp lỗi (đã ghi sổ): " if "ket_qua" in g else "LỖI: ") + g["loi"]["loi"])
        L += ["", "Các dòng sổ của lần thi này:"]
        for k, x in g["cac_dong"].items():
            L.append(f"  {k:8s} dòng {x['dong']:>5} lúc {gvn(x['luc'])}  mã {x['ma']}")
        L += [f"Đầu sổ lúc cấp giấy: dòng {g['dau_so_luc_cap']['dong']}, mã {g['dau_so_luc_cap']['ma']}",
              "Giữ mã đầu sổ này: sau này nếu sổ bị cắt bớt đuôi thì mã này sẽ không còn trong sổ.", "",
              "Cách kiểm tra:"] + g["cach_kiem_tra"]
        return "\n".join(L) + "\n"

    def tep_du_doan(self, ma_thi, ten_mo_hinh):
        p = J(self.tt, "du_doan", f"{str(ma_thi).upper()}__{ten_mo_hinh}.csv.gz")
        if not os.path.exists(p) and self.guong is not None:
            try:
                b = self.guong.tai(f"{self.ma12}/du_doan/{os.path.basename(p)}")
                if b:
                    ghi_nguyen_tu(p, b)
            except Exception:
                pass
        return _doc(p) if os.path.exists(p) else None

    def tep_de_da_boc(self, de):
        if de not in self.de or de not in self.da_boc:
            return None
        b, _ = self._doc_de(de)
        return b or None

    def tep_nop_cong_khai(self, ma_thi):
        m = self._lay(ma_thi, "nop")
        nd = m["buoc"]["nop_de"][0]["noi_dung"]
        if not nd.get("cong_khai"):
            return None
        p = J(self.tt, "de_nop", f"{str(ma_thi).upper()}.{DUOI[nd['dinh_dang']]}")
        if not os.path.exists(p) and self.guong is not None:
            try:
                b = self.guong.tai(f"{self.ma12}/de_nop/{os.path.basename(p)}")
                if b:
                    ghi_nguyen_tu(p, b)
            except Exception:
                pass
        return _doc(p) if os.path.exists(p) else None

    def tep_mo_hinh(self, ten):
        """Byte của tệp joblib gốc (đã giải nén), để SHA-256 tệp tải về đúng bằng mã đã niêm phong."""
        for m in self.ch["mo_hinh"]:
            if m["ten"] == ten and m.get("cho_tai", True):
                return MH.doc_byte_mo_hinh(J(self.goc, *m["tep"].split("/")))
        return None


class HanMuc:
    """Giới hạn số lần mỗi người (theo địa chỉ IP) trong một khoảng thời gian, để một người không chiếm hết máy."""

    def __init__(self, so_lan, giay):
        self.so_lan, self.giay = so_lan, giay
        self.vet = collections.defaultdict(collections.deque)
        self.khoa = threading.Lock()

    def dung(self, ai):
        now = time.monotonic()
        with self.khoa:
            q = self.vet[ai or "?"]
            while q and now - q[0] > self.giay:
                q.popleft()
            if len(q) >= self.so_lan:
                raise LoiPhong(f"Bạn đã thi {self.so_lan} lần trong {self.giay // 60} phút gần đây. Thử lại sau ít phút.", 429)
            q.append(now)


HAN_NOP, HAN_BOC = HanMuc(20, 3600), HanMuc(10, 3600)


# ---------------------------------------------------------------- một phòng dùng chung trong một tiến trình
_PHONG, _KHOA_TAO = {}, threading.Lock()


def _bi_mat(ten):
    v = os.environ.get(ten)
    if v:
        return v
    try:
        import streamlit as st
        v = st.secrets.get(ten)
        return str(v) if v else None
    except Exception:
        return None


def lay_phong(goc=None):
    """Mở (một lần) phòng thi dùng chung cho cả trang Streamlit lẫn API /exam/... trong cùng tiến trình."""
    goc = os.path.abspath(goc or _bi_mat("PHONG_THI_WEB")
                          or J(os.path.dirname(GOC_MA), "phong_thi_web"))
    with _KHOA_TAO:
        if goc not in _PHONG:
            guong = None
            repo, token = _bi_mat("PHONG_THI_GITHUB_REPO"), _bi_mat("PHONG_THI_GITHUB_TOKEN")
            if repo and token:
                from .guong_github import GuongGitHub
                guong = GuongGitHub(repo, token, _bi_mat("PHONG_THI_GITHUB_NHANH") or "main",
                                    _bi_mat("PHONG_THI_GITHUB_THU_MUC") or "so",
                                    _bi_mat("PHONG_THI_GITHUB_API") or "https://api.github.com")
            _PHONG[goc] = PhongThi(goc, trang_thai=_bi_mat("PHONG_THI_TRANG_THAI"), khoa_bi_mat=_bi_mat("PHONG_THI_KHOA"),
                                   guong=guong, ma_vao=_bi_mat("PHONG_THI_MA_VAO"))
            _bat_dong_ho(_PHONG[goc])
        return _PHONG[goc]


def _bat_dong_ho(p):
    """Luồng nền: mỗi 30 giây hủy các lượt bốc quá hạn (công bố r) để không có cam kết treo mãi."""
    def chay():
        while True:
            time.sleep(30)
            try:
                p.huy_het_han()
            except Exception:
                pass
    threading.Thread(target=chay, name="huy-het-han", daemon=True).start()
