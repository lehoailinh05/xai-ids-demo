# -*- coding: utf-8 -*-
"""SỔ CÔNG KHAI móc xích (nhat_ky.jsonl).

Mỗi dòng là một JSON {"i","luc","loai","noi_dung","truoc"}; mã của dòng = SHA-256 của chính các byte dòng đó
(UTF-8, không tính ký tự xuống dòng). "truoc" của dòng k là mã dòng k-1 (dòng 1 dùng 64 số 0).
Vì băm đúng byte đã ghi nên ai cũng kiểm tra được bằng bất kỳ ngôn ngữ nào, không cần chuẩn hóa JSON.
Sửa, chèn hay xóa một dòng ở giữa đều làm đứt móc xích; cắt bớt đuôi sổ thì chỉ lộ ra khi có người giữ
mã đầu sổ (mã dòng cuối) từ trước, hoặc khi sổ có bản sao ở nơi khác (GitHub).
"""
import json
import os
import threading

from .chung import KHONG, bay_gio, ghi_nguyen_tu, sha_bytes


class LoiSo(Exception):
    pass


def kiem_tra_so(du_lieu):
    """Kiểm tra móc xích của toàn bộ nội dung sổ (bytes). Trả về (các dòng dạng dict, mã từng dòng)."""
    if du_lieu.startswith(b"\xef\xbb\xbf"):
        raise LoiSo("sổ có BOM ở đầu tệp (đã bị lưu lại bằng trình soạn thảo?)")
    if du_lieu and not du_lieu.endswith(b"\n"):
        raise LoiSo("dòng cuối của sổ chưa ghi xong (thiếu ký tự xuống dòng)")
    dong, ma, truoc = [], [], KHONG
    for so, b in enumerate(du_lieu.split(b"\n")[:-1] if du_lieu else [], 1):
        b = b.rstrip(b"\r")
        try:
            e = json.loads(b.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise LoiSo(f"dòng {so}: không đọc được JSON")
        if not isinstance(e, dict) or e.get("i") != so:
            raise LoiSo(f"dòng {so}: số thứ tự 'i' sai")
        if e.get("truoc") != truoc:
            raise LoiSo(f"dòng {so}: mã dòng trước không khớp (sổ bị sửa, chèn hoặc xóa dòng)")
        m = sha_bytes(b)
        dong.append(e)
        ma.append(m)
        truoc = m
    return dong, ma


class SoNhatKy:
    def __init__(self, path):
        self.path = path
        self.khoa = threading.RLock()
        self.dong, self.ma = [], []
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.dong, self.ma = kiem_tra_so(f.read())

    @property
    def so_dong(self):
        return len(self.dong)

    @property
    def dau_so(self):
        return self.ma[-1] if self.ma else KHONG

    def ghi(self, loai, noi_dung):
        """Thêm một dòng vào cuối sổ (ghi xuống đĩa và fsync trước khi trả về). Trả về (dòng, mã dòng)."""
        with self.khoa:
            e = {"i": len(self.dong) + 1, "luc": bay_gio(), "loai": loai, "noi_dung": noi_dung, "truoc": self.dau_so}
            b = json.dumps(e, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "ab") as f:
                f.write(b + b"\n")
                f.flush()
                os.fsync(f.fileno())
            m = sha_bytes(b)
            self.dong.append(e)
            self.ma.append(m)
            return e, m

    def van_ban(self):
        with self.khoa:
            if not os.path.exists(self.path):
                return b""
            with open(self.path, "rb") as f:
                return f.read()

    def thay_bang(self, du_lieu):
        """Dùng khi khôi phục sổ từ bản sao (GitHub): kiểm tra móc xích rồi mới ghi đè bản trên đĩa."""
        with self.khoa:
            dong, ma = kiem_tra_so(du_lieu)
            ghi_nguyen_tu(self.path, du_lieu)
            self.dong, self.ma = dong, ma
