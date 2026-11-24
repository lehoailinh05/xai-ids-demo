# -*- coding: utf-8 -*-
"""Các hàm dùng chung: băm, JSON chuẩn hóa, ghi tệp an toàn, thời gian, công thức bốc đề.

Quy ước (script kiểm tra và trang Kiểm tra trên trình duyệt làm y hệt):
  - JSON chuẩn hóa = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")), mã hóa UTF-8.
  - Mã cam kết c = SHA-256(r), r là 64 ký tự hex.
  - Hạt giống = SHA-256 của JSON chuẩn hóa {"bang_ke","lan","niem_phong","r","t"} (giống phòng thi kín 19/11).
  - Đề = sorted(đề chưa bốc)[int(hạt giống, 16) mod số đề chưa bốc].
"""
import datetime
import gzip
import hashlib
import json
import os
import tempfile

from . import PHIEN_BAN  # noqa: F401  (xuất lại cho các module khác)

KHONG = "0" * 64


class LoiPhong(Exception):
    """Lỗi người dùng đọc hiểu được; web trả về mã HTTP ma_http kèm thông báo tiếng Việt."""

    def __init__(self, thong_bao, ma_http=400):
        super().__init__(thong_bao)
        self.thong_bao = thong_bao
        self.ma_http = ma_http


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for k in iter(lambda: f.read(1 << 20), b""):
            h.update(k)
    return h.hexdigest()


def sha_ma_nguon(path):
    """Mã của tệp mã nguồn, bỏ BOM và đổi CRLF thành LF để Windows và Linux cho cùng kết quả."""
    with open(path, "rb") as f:
        txt = f.read().decode("utf-8-sig").replace("\r\n", "\n")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def chuan(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha_obj(obj):
    return sha_bytes(chuan(obj))


def bay_gio(them_phut=0):
    t = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    return (t + datetime.timedelta(minutes=them_phut)).isoformat()


def doc_gio(s):
    return datetime.datetime.fromisoformat(s)


def doc_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def json_dep(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def ghi_nguyen_tu(path, data):
    """Ghi cả tệp một lần: ghi tệp tạm cùng thư mục rồi đổi tên, không bao giờ để lại tệp ghi dở."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tam_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def ghi_json(path, obj):
    ghi_nguyen_tu(path, json_dep(obj).encode("utf-8"))


def nen(data):
    """gzip với mtime=0 để cùng nội dung luôn ra cùng byte (mã băm ổn định)."""
    return gzip.compress(data, compresslevel=6, mtime=0)


def giai_nen_neu_can(data):
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def hat_giong(bang_ke_sha256, lan, ma_niem_phong, r, t):
    return sha_obj({"bang_ke": bang_ke_sha256, "lan": lan, "niem_phong": ma_niem_phong, "r": r, "t": t})


def chon_de(hg, con_lai):
    """con_lai phải đã sắp xếp tăng dần. Trả về (chỉ số, tên đề)."""
    idx = int(hg, 16) % len(con_lai)
    return idx, con_lai[idx]


def kiem_chuoi(t, toi_thieu=4, toi_da=200):
    """Chuỗi bốc đề người dùng gõ: 4-200 ký tự, không ký tự điều khiển. Trả về chuỗi đã bỏ khoảng trắng hai đầu."""
    if not isinstance(t, str):
        raise LoiPhong("Chuỗi bốc đề phải là văn bản.")
    t = t.strip()
    if not toi_thieu <= len(t) <= toi_da:
        raise LoiPhong(f"Chuỗi bốc đề phải dài từ {toi_thieu} đến {toi_da} ký tự (hiện có {len(t)}).")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in t):
        raise LoiPhong("Chuỗi bốc đề không được chứa ký tự điều khiển (xuống dòng, tab...).")
    try:
        t.encode("utf-8")
    except UnicodeEncodeError:
        raise LoiPhong("Chuỗi bốc đề có ký tự không hợp lệ.")
    return t


def van_ban_ngan(s, toi_da):
    """Làm sạch chữ người dùng nhập (tên, ghi chú): một dòng, bỏ ký tự điều khiển, cắt độ dài."""
    if s is None:
        return ""
    s = str(s)
    s = "".join(" " if ch in "\r\n\t" else ch for ch in s)
    s = "".join(ch for ch in s if ord(ch) >= 32 and ord(ch) != 127 and not 0xD800 <= ord(ch) <= 0xDFFF)
    return " ".join(s.split())[:toi_da]
