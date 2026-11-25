# -*- coding: utf-8 -*-
r"""GOM DEMO ĐỂ ĐƯA LÊN WEB (Streamlit Community Cloud qua GitHub).

Cách chạy (cmd, bật venv của demo):   python gom_demo_len_web.py
    mặc định: demo ở D:\doan\demo_giao_dien, dữ liệu ở D:\doan, thư mục ra D:\doan\demo_web
    tùy chọn: --demo <thư mục demo> --doan <thư mục doan> --ra <thư mục ra>

Script CHỈ ĐỌC và CHÉP, không sửa tệp nào trong D:\doan. Nó tạo một thư mục mới gồm:
  - mã demo (bỏ venv, __pycache__, tệp và thư mục sao lưu, trạng thái phòng thi, secrets);
  - du_lieu\processed, du_lieu\test_moi, du_lieu\tach_file: đúng các tệp các trang demo đọc;
    train.parquet thay bằng đúng 5.000 dòng mà LIME lấy làm nền (cùng cách lấy mẫu), vì bản đầy đủ quá lớn;
  - du_lieu\phong_thi: kết quả thi thật 19/11 để trang Phòng thi kín hiện được. Chỉ chép 12 đề ĐÃ THI (có trong
    nhật ký); 8 đề còn niêm phong KHÔNG đọc, KHÔNG chép; thư mục bi_mat không chép;
  - requirements.txt gọn cho máy Linux của Streamlit (bản của demo có gói chỉ chạy trên Windows);
  - .gitattributes để Git giữ nguyên từng byte (không đổi CRLF/LF), mã băm trên web khớp máy nhóm;
  - vá nhỏ để chạy trên Linux (đường dẫn kiểu Windows trong gateway_cli.py, đường dẫn mô hình ở trang Kết quả cuối),
    và app_dashboard.py tự trỏ biến XAIIDS_* vào du_lieu\ khi chưa đặt, đặt giờ Việt Nam trên máy chủ Linux,
    trả lại giờ sửa gốc của tệp dữ liệu (Git không giữ) để "ghi lúc" của các phiên đúng như trên máy;
  - bản web không ghi chữ "Nhóm 01", ghi "Chuyên đề tốt nghiệp" thay cho "Đồ án tốt nghiệp"; demo trên máy giữ nguyên;
  - các câu "trên máy này" ghi rõ số đo ở máy nhóm hay máy chủ web (trang 2, 3, 6, 7);
  - trang Phòng thi: tự thi có tùy chọn mã vào (bí mật PHONG_THI_MA_VAO) cho nộp dữ liệu và bốc đề;
  - không nhắc thầy, tên kênh nhắn tin (Zalo) hay "người ngoài nhóm" (trang Kết quả cuối; trang Phòng thi kín, ghi chú
    buổi thi 19/11, kết quả thử phá, câu giới hạn của script kiểm tra); sự việc giữ nguyên, viết lại cho chuyên nghiệp.
    Trang Phòng thi kín thay cả trang bằng bản web (chỉ khi trang trên máy đúng bản cài 23/11). Giấy chứng nhận giữ
    nguyên văn vì script kiểm tra đối chiếu từng dòng. Tệp trên máy nhóm giữ nguyên;
  - máy chủ web dùng chung: mỗi lúc chỉ cho chạy một gateway, mỗi người xem có thư mục tải file riêng (gw_live.py, trang 0, 4);
  - GOM_LEN_WEB.json: danh sách tệp đã chép (SHA-256), tệp bỏ qua và lý do.
Mọi lần đọc kho đề đều ghi vào D:\doan\phong_thi\phan_tich\nhat_ky_doc_kho.txt.
"""
import argparse
import datetime
import fnmatch
import getpass
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
import time

J = os.path.join
GIOI_HAN_GITHUB = 95 * 1024 * 1024      # GitHub từ chối tệp trên 100 MB
GIOI_HAN_TRINH_DUYET = 25 * 1024 * 1024  # tải lên bằng trình duyệt chỉ được tệp dưới 25 MB
DANH_DAU = "GOM_LEN_WEB.json"

BO_DEMO = ["venv", "venv_*", ".venv", "__pycache__", ".git", "*.pyc", "*.bak*", "*.v1.py", "*.v2_*.py",
           "trang_thai", "secrets.toml", "gateway_live_stdout.txt", "*.tmp", ".tam_*",
           "sao_luu*"]   # sao_luu*: bản sao lưu cũ của demo (10/11), app không dùng
PROCESSED_DUOI = ("*.json", "*.jsonl", "*.png", "*.csv", "*.txt", "*.md")
TEST_MOI = ["test_results_theo_file.json", "test_results_theo_file.txt", "test_per_file_theo_file.csv", "held_out_files.json",
            "test_usage_log.txt", "test_theo_file_info.json", "test_predictions_theo_file_meta.json", "pool_info.json",
            "pool_files_info.json", "file_stats.csv", "test_theo_file.parquet"]
TACH_FILE = ["config_lock.json", "config_lock.sha256.txt", "selected_features.json", "build_info.json",
             "val_metrics_HGB_B.json"]
GOI_WEB = ["streamlit", "starlette", "uvicorn", "protobuf", "pandas", "numpy", "scipy", "scikit-learn", "joblib",
           "pyarrow", "shap", "lime", "altair", "psutil", "matplotlib", "threadpoolctl"]
DU_PHONG = {"streamlit": "1.66.1", "starlette": "1.10.0", "uvicorn": "0.54.0", "protobuf": "7.36.2", "pandas": "3.1.0",
            "numpy": "2.5.4", "scipy": "1.18.1", "scikit-learn": "1.9.1", "joblib": "1.6.0", "pyarrow": "26.0.0",
            "shap": "0.54.1", "lime": "0.2.0.1", "altair": "6.3.0", "psutil": "7.2.2", "matplotlib": "3.11.2",
            "threadpoolctl": "3.7.0"}


def yeu_cau():
    """requirements.txt cho máy Linux của Streamlit: đúng phiên bản đang cài trong venv chạy demo trên máy nhóm
    (bản requirements.txt của demo có gói chỉ chạy trên Windows). Gói nào không đọc được thì dùng bản dự phòng."""
    from importlib import metadata
    dong, du_phong = [], []
    for g in GOI_WEB:
        try:
            v = metadata.version(g)
        except metadata.PackageNotFoundError:
            v = DU_PHONG[g]
            du_phong.append(g)
        dong.append(f"{g}=={v}")
    dau = ("# Gói cho máy Linux của Streamlit Community Cloud, lấy đúng phiên bản trong venv chạy demo trên máy nhóm\n"
           f"# ({sys.executable}). Bản requirements.txt gốc của demo đổi tên thành requirements_may_windows.txt.\n")
    return dau + "\n".join(dong) + "\n", du_phong


GITIGNORE = """__pycache__/
*.pyc
.streamlit/secrets.toml
phong_thi_web/trang_thai/
du_lieu/processed/gateway_live_stdout.txt
du_lieu/processed/gateway_log_*_live.jsonl
du_lieu/processed/gateway_summary_*_live.json
du_lieu/processed/.gateway_web_dang_chay.json
"""
GITATTRIBUTES = """# (gom_demo_len_web) Git giu nguyen tung byte moi tep: khong doi xuong dong CRLF/LF khi commit.
# Nho vay ma bam cua phong thi (niem phong, bang ke, so 19/11, ket qua) tren web khop dung ban tren may nhom.
* -text
"""
KHOI_ENV = '''import os as _os  # (gom_demo_len_web) trỏ dữ liệu vào thư mục du_lieu của bản web khi chưa đặt biến môi trường
_G = _os.path.dirname(_os.path.abspath(__file__))
_os.environ.setdefault("XAIIDS_WEB", "1")   # (gom_demo_len_web) bản web: máy chủ dùng chung cho mọi người xem
for _k, _v in (("XAIIDS_DIR", "processed"), ("XAIIDS_TEST", "test_moi"), ("XAIIDS_LOCK", "tach_file"),
               ("XAIIDS_PHONG_THI", "phong_thi")):
    _os.environ.setdefault(_k, _os.path.join(_G, "du_lieu", _v))
if _os.name != "nt":  # (gom_demo_len_web) máy chủ web chạy giờ UTC: đặt giờ Việt Nam cho đồng hồ và nhật ký của demo
    import time as _time
    if _time.localtime().tm_gmtoff != 7 * 3600:
        _os.environ["TZ"] = ("Asia/Ho_Chi_Minh" if _os.path.exists("/usr/share/zoneinfo/Asia/Ho_Chi_Minh")
                             else "ICT-7")
        _time.tzset()
    _os.environ.setdefault("COMPUTERNAME", "Streamlit Cloud")  # thẻ "Máy chạy demo": ghi rõ chạy trên máy chủ web
if _os.name != "nt" and not _os.environ.get("_XAIIDS_GIO_TEP"):
    # (gom_demo_len_web) Git không giữ giờ sửa tệp, nên trên web mọi tệp mang giờ máy chủ tải mã về. Trả lại giờ gốc trên
    # máy nhóm (ghi trong GOM_LEN_WEB.json) cho tệp trong du_lieu/ còn đúng kích thước lúc gom, một lần mỗi tiến trình,
    # để "ghi lúc" và thứ tự các phiên gateway giống bản trên máy.
    _os.environ["_XAIIDS_GIO_TEP"] = "1"
    try:
        import json as _json
        with open(_os.path.join(_G, "GOM_LEN_WEB.json"), encoding="utf-8") as _f:
            _ds = _json.load(_f).get("da_chep", [])
    except Exception:
        _ds = []
    for _x in _ds:
        _t, _m = str(_x.get("tep", "")), _x.get("mtime")
        _q = _os.path.join(_G, *_t.split("/"))
        try:
            if _m is not None and _t.startswith("du_lieu/") and _os.path.getsize(_q) == _x.get("byte"):
                _os.utime(_q, (_m, _m))
        except OSError:
            pass
'''
GW_KHOA = '''

# ---- (gom_demo_len_web) Bản web: mỗi lúc chỉ một gateway trên máy chủ dùng chung. Trên máy nhóm các hàm này không làm gì.
import time as _time_gw


def _web():
    return os.environ.get("XAIIDS_WEB") == "1"


def _tep_khoa(data_dir):
    return os.path.join(data_dir, ".gateway_web_dang_chay.json")


def _ghi_khoa(data_dir, pid, rate, n):
    if not _web():
        return
    du_kien = float(n) / max(float(rate), 1.0) * 1.6 + 30.0      # máy chủ web chạy chậm hơn tốc độ đặt
    try:
        with open(_tep_khoa(data_dir), "w", encoding="utf-8") as f:
            json.dump({"pid": int(pid), "t0": _time_gw.time(), "du_kien_giay": du_kien}, f)
    except OSError:
        pass


def ban_khac(data_dir):
    """Bản web: trả lời nhắn nếu một gateway khác còn đang chạy trên máy chủ; ngược lại trả None."""
    if not _web():
        return None
    try:
        with open(_tep_khoa(data_dir), encoding="utf-8") as f:
            k = json.load(f)
        pid, t0, du_kien = int(k["pid"]), float(k["t0"]), float(k.get("du_kien_giay", 600))
    except Exception:
        return None
    da_chay = _time_gw.time() - t0
    if da_chay > max(1800.0, 3 * du_kien):          # khóa quá cũ: coi như đã hết
        return None
    try:
        import psutil
        pr = psutil.Process(pid)
        if pr.status() == psutil.STATUS_ZOMBIE or not any("gateway_cli" in str(a) for a in pr.cmdline()):
            return None
    except Exception:
        return None
    con = max(0.0, du_kien - da_chay)
    return ("Máy chủ web đang chạy một gateway khác (có người xem khác vừa bấm chạy). Bản web chỉ cho chạy một gateway "
            "mỗi lúc để các phiên không ghi đè nhật ký của nhau và máy chủ miễn phí không quá tải. "
            + (f"Thử lại sau khoảng {int(con // 60) + 1} phút." if con > 0 else "Thử lại sau ít phút."))
'''
HAM_TIM = '''

def _tim_tep(p):
    """(gom_demo_len_web) tệp khóa ghi đường dẫn ổ D của máy nhóm; trên web tìm cùng tệp trong LOCK_DIR."""
    if not p or os.path.exists(p):
        return p
    duoi = p.replace("\\\\", "/").split("/tach_file/")[-1]
    q = os.path.join(LOCK_DIR, *duoi.split("/"))
    return q if os.path.exists(q) else p
'''


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for k in iter(lambda: f.read(1 << 20), b""):
            h.update(k)
    return h.hexdigest()


def _cho_ghi(p):
    """Bỏ thuộc tính chỉ đọc (read-only) của bản sao: Windows không xóa được tệp chỉ đọc, lần gom sau sẽ lỗi WinError 5.
    Tệp gốc trong demo giữ nguyên thuộc tính của nó."""
    try:
        if not os.access(p, os.W_OK):
            os.chmod(p, os.stat(p).st_mode | stat.S_IWRITE)
    except OSError:
        pass


def _xoa(p):
    """Xóa một mục của bản gom cũ. Tệp chỉ đọc thì bỏ thuộc tính chỉ đọc rồi xóa lại (cách tài liệu Python hướng dẫn cho
    shutil.rmtree trên Windows); tệp đang bị chương trình khác giữ thì thử lại vài lần rồi báo lỗi."""
    def thu_lai(ham, duong_dan, loi):
        if not isinstance(loi, PermissionError):
            raise loi
        for lan in range(3):
            try:
                os.chmod(duong_dan, stat.S_IWRITE | stat.S_IREAD)
                ham(duong_dan)
                return
            except FileNotFoundError:
                return
            except PermissionError as e:
                loi = e
                time.sleep(1 + lan)
        raise loi
    if os.path.isdir(p) and not os.path.islink(p):
        if sys.version_info >= (3, 12):
            shutil.rmtree(p, onexc=thu_lai)
        else:
            shutil.rmtree(p, onerror=lambda h, q, ei: thu_lai(h, q, ei[1]))
    else:
        try:
            os.remove(p)
        except PermissionError as e:
            thu_lai(os.remove, p, e)


class Gom:
    def __init__(self, ra):
        self.ra, self.chep, self.bo, self.va = ra, [], [], []

    def tep(self, nguon, dich_tuong_doi, ly_do=""):
        if not os.path.exists(nguon):
            self.bo.append({"tep": nguon, "ly_do": "không có trên máy"})
            return False
        n = os.path.getsize(nguon)
        if n > GIOI_HAN_GITHUB:
            self.bo.append({"tep": nguon, "ly_do": f"{n / 2**20:.0f} MB, quá giới hạn 100 MB của GitHub"})
            return False
        d = J(self.ra, *dich_tuong_doi.split("/"))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(nguon, d)
        _cho_ghi(d)
        self.chep.append({"tep": dich_tuong_doi, "byte": n, "sha256": sha(d), "ghi_chu": ly_do,
                          "mtime": round(os.path.getmtime(nguon), 3)})
        return True

    def bo_qua(self, nguon, ly_do):
        self.bo.append({"tep": nguon, "ly_do": ly_do})


def khop(ten, mau):
    return any(fnmatch.fnmatch(ten, m) for m in mau)


def chep_demo(g, demo):
    for goc, thu_muc, tep in os.walk(demo):
        thu_muc[:] = [d for d in thu_muc if not khop(d, BO_DEMO)]
        for t in tep:
            if khop(t, BO_DEMO):
                continue
            p = J(goc, t)
            g.tep(p, os.path.relpath(p, demo).replace(os.sep, "/"))


def va_tep(g, duong, cu, moi, mo_ta):
    p = J(g.ra, *duong.split("/"))
    if not os.path.exists(p):
        g.va.append({"tep": duong, "ket_qua": "không có tệp, bỏ qua", "mo_ta": mo_ta})
        return
    with open(p, encoding="utf-8", newline="") as f:
        goc = f.read()
    crlf = "\r\n" in goc
    s = goc.replace("\r\n", "\n")
    if moi in s:
        g.va.append({"tep": duong, "ket_qua": "đã vá từ trước", "mo_ta": mo_ta})
        return
    if cu not in s:
        g.va.append({"tep": duong, "ket_qua": "KHÔNG thấy đoạn cần vá, giữ nguyên", "mo_ta": mo_ta})
        return
    s = s.replace(cu, moi, 1)
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(s.replace("\n", "\r\n") if crlf else s)
    g.va.append({"tep": duong, "ket_qua": "đã vá", "mo_ta": mo_ta})


# 25/11: bản web không nhắc tên kênh nhắn tin (Zalo), thầy hay "người ngoài nhóm"; sự việc giữ nguyên, viết lại cho chuyên nghiệp.
GHI_CHU_DUNG = {  # giá trị đúng nguyên văn trong ghi_chu_thi_that.json (bản 20/11) -> câu trên web
    "* Zalo chỉ hiện giờ ở tin cuối của mỗi cụm tin, nên ảnh chụp chỉ đọc được giờ gửi của lần 1, 4, 5 và 12; các lần còn "
    "lại (trừ 6 và 9) nhóm xác nhận đã gửi trước phút NIST. Mã cam kết trong cả 12 tin trùng từng ký tự với nhật ký.":
        "* Ứng dụng nhắn tin chỉ hiện giờ ở tin cuối của mỗi cụm tin, nên ảnh chụp chỉ đọc được giờ gửi của lần 1, 4, 5 và "
        "12; các lần còn lại (trừ lần 6 và 9) nhóm xác nhận đã gửi trước phút NIST. Mã cam kết trong cả 12 tin báo trước "
        "trùng từng ký tự với nhật ký.",
    "một người ngoài nhóm, qua Zalo (kế hoạch là gửi thầy)": "",
    "tin cam kết gửi muộn, sau cả tin lần 7": "tin báo trước gửi sau phút NIST, sau cả tin của lần 7",
    "tin cam kết gửi muộn": "tin báo trước gửi sau phút NIST",
    "Tin cam kết từng lần gửi qua Zalo cho một người ngoài nhóm, không phải cho thầy như kế hoạch.":
        "Tin báo trước mã cam kết được gửi cho người nhận khác với kế hoạch ban đầu.",
    "Lần 6 và lần 9: tin cam kết gửi muộn, sau phút NIST đã báo. Hai lần này vẫn giữ trong nhật ký và báo đủ kết quả nhưng "
    "không tính; nhóm thi bù lần 11 và 12.":
        "Lần 6 và lần 9: tin báo trước gửi sau phút NIST đã định. Hai lần này vẫn được giữ trong nhật ký và báo cáo đủ kết "
        "quả nhưng không tính vào trung bình; nhóm thi bù bằng lần 11 và 12.",
    "Mã bảng kê, mã niêm phong và mã dòng cuối nhật ký chưa gửi thầy trước buổi thi; ba mã gửi kèm báo cáo.":
        "Mã bảng kê và mã niêm phong chưa được lưu giữ độc lập trước buổi thi, mã dòng cuối nhật ký chưa được lưu giữ độc "
        "lập sau buổi thi; cả ba mã được nộp kèm báo cáo.",
    "Thầy không tự nhập chuỗi bốc đề như kế hoạch ban đầu; nhóm dùng số NIST Randomness Beacon thay thế.":
        "Chuỗi bốc đề lấy từ NIST Randomness Beacon thay cho chuỗi nhập tay như kế hoạch ban đầu.",
}
GHI_CHU_CUM = [("đối chiếu từ ảnh chụp tin Zalo", "đối chiếu từ ảnh chụp tin báo trước")]
# Kết quả thử phá 19/11 chép cả dòng kết quả của script kiểm tra bản 1 ("mã thầy đã nhận…"). Thứ tự: cụm dài trước.
THU_PHA_CUM = [("mã niêm phong thầy đã nhận", "mã niêm phong đối chiếu"), ("mã dòng cuối thầy đã nhận", "mã dòng cuối đối chiếu"),
               ("mã thầy đã nhận", "mã đối chiếu"), ("mã thầy giữ", "mã lưu giữ độc lập"),
               ("thầy hoặc người ngoài nhóm", "người kiểm tra"),
               # chốt chặn cuối, nếu tệp có cách viết khác
               ("người ngoài nhóm", "người kiểm tra"), ("Thầy", "Người kiểm tra"), ("thầy", "người kiểm tra")]
TU_TRANH = ("thầy", "Thầy", "Zalo", "zalo", "ngoài nhóm")


def _con_tu(x, ra):
    if isinstance(x, str):
        if any(t in x for t in TU_TRANH):
            ra.append(x[:60])
    elif isinstance(x, list):
        for v in x:
            _con_tu(v, ra)
    elif isinstance(x, dict):
        for v in x.values():
            _con_tu(v, ra)
    return ra


def va_ghi_chu(g):
    """Bản web: ghi chú buổi thi 19/11 (trang Phòng thi kín đọc để hiện) không nhắc Zalo, thầy hay "người ngoài nhóm".
    Tệp này nằm ngoài kho thi, không thuộc nhật ký móc xích, không có trong niêm phong; tệp trên máy nhóm giữ nguyên."""
    duong = "du_lieu/phong_thi/ghi_chu_thi_that.json"
    p = J(g.ra, *duong.split("/"))
    mo_ta = "ghi chú buổi thi 19/11: giữ nguyên sự việc, viết lại không nhắc kênh nhắn tin hay người nhận"
    if not os.path.exists(p):
        g.va.append({"tep": duong, "ket_qua": "không có tệp, bỏ qua", "mo_ta": mo_ta})
        return
    try:
        with open(p, encoding="utf-8-sig") as f:
            d = json.load(f)
    except Exception as e:
        g.va.append({"tep": duong, "ket_qua": f"KHÔNG đọc được ({type(e).__name__}), giữ nguyên", "mo_ta": mo_ta})
        return
    dem = [0]

    def doi(x):
        if isinstance(x, str):
            if x in GHI_CHU_DUNG:
                dem[0] += 1
                return GHI_CHU_DUNG[x]
            for cu, moi in GHI_CHU_CUM:
                if cu in x:
                    dem[0] += 1
                    x = x.replace(cu, moi)
            return x
        if isinstance(x, list):
            return [doi(v) for v in x]
        if isinstance(x, dict):
            return {k: doi(v) for k, v in x.items()}
        return x

    d = doi(d)
    con = _con_tu(d, [])
    if dem[0]:
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
            f.write("\n")
    kq = (f"đã vá {dem[0]} câu" if dem[0] else "không có câu cần vá") + (
        f"; CÒN {len(con)} câu chưa đổi: {con[0]}…" if con else "")
    g.va.append({"tep": duong, "ket_qua": kq, "mo_ta": mo_ta})


def va_thu_pha(g):
    """Bản web: tệp kết quả thử phá (hiện ở thẻ Cách thi và giới hạn) ghi "mã thầy giữ" khi nói về mã lưu giữ độc lập."""
    mo_ta = "kết quả thử phá: \"mã thầy giữ/mã thầy đã nhận\" ghi là \"mã lưu giữ độc lập/mã đối chiếu\""
    ds = sorted(glob.glob(J(g.ra, "du_lieu", "phong_thi", "thu_pha", "ket_qua_thu_pha_*.txt")))
    if not ds:
        g.va.append({"tep": "du_lieu/phong_thi/thu_pha/", "ket_qua": "không có tệp, bỏ qua", "mo_ta": mo_ta})
        return
    for p in ds:
        ten = "du_lieu/phong_thi/thu_pha/" + os.path.basename(p)
        b = open(p, "rb").read()
        try:
            t = b.decode("utf-8")
        except UnicodeDecodeError:
            g.va.append({"tep": ten, "ket_qua": "KHÔNG đọc được (không phải UTF-8), giữ nguyên", "mo_ta": mo_ta})
            continue
        n, t2 = 0, t
        for cu, moi in THU_PHA_CUM:
            n += t2.count(cu)
            t2 = t2.replace(cu, moi)
        con = [ln.strip()[:60] for ln in t2.splitlines() if any(x in ln for x in TU_TRANH)]
        if n:
            with open(p, "wb") as f:
                f.write(t2.encode("utf-8"))
        kq = (f"đã vá {n} chỗ" if n else "không có chỗ cần vá") + (f"; CÒN {len(con)} dòng: {con[0]}…" if con else "")
        g.va.append({"tep": ten, "ket_qua": kq, "mo_ta": mo_ta})


# Bản web của trang 7 (Phòng thi kín), sinh từ bản cài 23/11 trên máy nhóm bằng lam_trang7_web.py. Chỉ thay khi trang 7
# trên máy đúng là bản đó (so SHA-256 sau khi đổi CRLF thành LF); khác thì giữ các chỗ vá từng câu ở trên và báo KHÔNG thay.
TRANG7_GOC = "3be5deaa9c2fdc9298a0d29d29d9f35f7a4819e00bf487159e02a75f886babc0"
TRANG7_WEB = """
IiIiUGjDsm5nIHRoaSBrw61uOiBtw7QgaMOsbmggSEdCX0IgxJHDoyBraMOzYSDEkWkgdGhpIHRyw6puIGtobyAyMCDEkeG7gSBu
acOqbSBwaG9uZyBs4bqleSB04burIGPDoWMgdOG7h3AgY2jGsGEgdOG7q25nIGTDuW5nICgxOS8xMS8yMDI2KS4KVHJhbmcgY2jh
u4kgxJDhu4xDIG5o4bqtdCBrw70sIGvhur90IHF14bqjIHbDoCBz4buRIE5JU1QgxJHDoyBsxrB1IGRvIHBob25nX3RoaS5weSB2
w6AgbGF5X3NvX25pc3QucHkgZ2hpIHJhOyBraMO0bmcgZ2hpIGfDrCB2w6BvIGtobyB0aGkuCk7DunQga2nhu4NtIHRyYSBn4buN
aSBzY3JpcHQga2nhu4NtIHRyYSDEkeG7mWMgbOG6rXAga2llbV90cmFfcGhvbmdfdGhpLnB5IChjaOG7iSBkw7luZyB0aMawIHZp
4buHbiBjaHXhuqluKTsgcGjhuqduIHRo4butIHPhu61hIGNo4buJIGzDoG0gdHLDqm4gYuG6o24gc2FvIHThuqFtLgpHaGkgY2jD
uiBj4bunYSBuaMOzbSAobOG6p24ga2jDtG5nIHTDrW5oLCBnaeG7nSBiw6FvIHRyxrDhu5tjLCBtw6MgxJHDoyBnaGkpIMSR4buN
YyB04burIGdoaV9jaHVfdGhpX3RoYXQuanNvbiwgbuG6sW0gbmdvw6BpIGtobyB0aGkuCkLhuqNuIHdlYiAoZ29tX2RlbW9fbGVu
X3dlYi5weSwgMjUvMTEpOiBraMO0bmcgbmjhuq9jIHTDqm4ga8Oqbmggbmjhuq9uIHRpbiBoYXkgbmfGsOG7nWkgbmjhuq1uOyB0
aOG6uyBDw6FjaCB0aGkgdsOgIGdp4bubaSBo4bqhbiB2aeG6v3QgbOG6oWkuIiIiCmltcG9ydCBkYXRldGltZQppbXBvcnQgZ2xv
YgppbXBvcnQgaGFzaGxpYgppbXBvcnQganNvbgppbXBvcnQgb3MKaW1wb3J0IHJlCmltcG9ydCBzaHV0aWwKaW1wb3J0IHN1YnBy
b2Nlc3MKaW1wb3J0IHN5cwppbXBvcnQgdGVtcGZpbGUKCmltcG9ydCBwYW5kYXMgYXMgcGQKaW1wb3J0IHN0cmVhbWxpdCBhcyBz
dAoKaW1wb3J0IHVpX2NvbW1vbiBhcyB1aQoKUFQgPSBvcy5lbnZpcm9uLmdldCgiWEFJSURTX1BIT05HX1RISSIsIHIiRDpcZG9h
blxwaG9uZ190aGkiKQpLSE8gPSBvcy5wYXRoLmpvaW4oUFQsICJ0aGF0IikKTkhBVF9LWSA9IG9zLnBhdGguam9pbihLSE8sICJu
aGF0X2t5Lmpzb25sIikKTklTVF9ESVIgPSBvcy5wYXRoLmpvaW4oUFQsICJuaXN0IikKS0lFTV9UUkEgPSBvcy5wYXRoLmpvaW4o
UFQsICJraWVtX3RyYV9waG9uZ190aGkucHkiKQpHSElfQ0hVID0gb3MucGF0aC5qb2luKFBULCAiZ2hpX2NodV90aGlfdGhhdC5q
c29uIikKTUFVX05JU1QgPSByZS5jb21waWxlKHIiXm5pc3QtKFxkKyktKFxkKyk6KFswLTlBLUZhLWZdezEyOH0pJCIpCkxPUDQg
PSBbIkJlbmlnbiIsICJERG9TIiwgIkRvUyIsICJNaXJhaSJdCkNISV9TTyA9IFsoIk1hY3JvLUYxIGLhu5FuIGzhu5twIiwgIm1h
Y3JvX2YxIiksICgiQWNjdXJhY3kiLCAiYWNjdXJhY3kiKSwgKCJCw6FvIMSR4buZbmcgZ2nhuqMiLCAiYmFvX2RvbmdfZ2lhIiks
CiAgICAgICAgICAoIlBow6F0IGhp4buHbiB04bqlbiBjw7RuZyIsICJ0eV9sZV9waGF0X2hpZW4iKSwgKCJSZWNhbGwgQmVuaWdu
IiwgInJlY2FsbF9CZW5pZ24iKSwgKCJSZWNhbGwgRERvUyIsICJyZWNhbGxfRERvUyIpLAogICAgICAgICAgKCJSZWNhbGwgRG9T
IiwgInJlY2FsbF9Eb1MiKSwgKCJEb1MgYuG7iyDEkW/DoW4gdGjDoG5oIEREb1MiLCAiZG9zX3RoYW5oX2Rkb3MiKSwgKCJSZWNh
bGwgTWlyYWkiLCAicmVjYWxsX01pcmFpIildClRFTl9DT1QgPSB7ImxhbiI6ICJM4bqnbiIsICJkZSI6ICLEkOG7gSIsICJtYWNy
b19mMSI6ICJNYWNyby1GMSIsICJhY2N1cmFjeSI6ICJBY2N1cmFjeSIsICJiYW9fZG9uZ19naWEiOiAiQsOhbyDEkeG7mW5nIGdp
4bqjIiwKICAgICAgICAgICAidHlfbGVfcGhhdF9oaWVuIjogIlBow6F0IGhp4buHbiIsICJkb3NfdGhhbmhfZGRvcyI6ICJEb1Pi
hpJERG9TIiwgInJlY2FsbF9CZW5pZ24iOiAiUmVjYWxsIEJlbmlnbiIsCiAgICAgICAgICAgInJlY2FsbF9ERG9TIjogIlJlY2Fs
bCBERG9TIiwgInJlY2FsbF9Eb1MiOiAiUmVjYWxsIERvUyIsICJyZWNhbGxfTWlyYWkiOiAiUmVjYWxsIE1pcmFpIn0KCgpkZWYg
ZG9jX2pzb24ocGF0aCk6CiAgICB0cnk6CiAgICAgICAgd2l0aCBvcGVuKHBhdGgsIGVuY29kaW5nPSJ1dGYtOC1zaWciKSBhcyBm
OgogICAgICAgICAgICByZXR1cm4ganNvbi5sb2FkKGYpCiAgICBleGNlcHQgRXhjZXB0aW9uOgogICAgICAgIHJldHVybiBOb25l
CgoKQHN0LmNhY2hlX2RhdGEoc2hvd19zcGlubmVyPUZhbHNlKQpkZWYgZG9jX25oYXRfa3kocGF0aCwgbXRpbWUpOgogICAgd2l0
aCBvcGVuKHBhdGgsIGVuY29kaW5nPSJ1dGYtOCIpIGFzIGY6CiAgICAgICAgcmV0dXJuIFtqc29uLmxvYWRzKGQpIGZvciBkIGlu
IGYgaWYgZC5zdHJpcCgpXQoKCmRlZiBzaGEyNTZfdGVwKHBhdGgpOgogICAgaCA9IGhhc2hsaWIuc2hhMjU2KCkKICAgIHdpdGgg
b3BlbihwYXRoLCAicmIiKSBhcyBmOgogICAgICAgIGZvciBraCBpbiBpdGVyKGxhbWJkYTogZi5yZWFkKDEgPDwgMjApLCBiIiIp
OgogICAgICAgICAgICBoLnVwZGF0ZShraCkKICAgIHJldHVybiBoLmhleGRpZ2VzdCgpCgoKZGVmIHZuKHgsIGs9NCk6CiAgICBy
ZXR1cm4gIuKAkyIgaWYgeCBpcyBOb25lIG9yIHBkLmlzbmEoeCkgZWxzZSBmInt4Oi57a31mfSIucmVwbGFjZSgiLiIsICIsIikK
CgpkZWYgbmdoaW4obik6CiAgICByZXR1cm4gZiJ7aW50KG4pOix9Ii5yZXBsYWNlKCIsIiwgIi4iKQoKClRaX05LID0gZGF0ZXRp
bWUudGltZXpvbmUoZGF0ZXRpbWUudGltZWRlbHRhKGhvdXJzPTcpKSAgICMgbmjhuq10IGvDvSBnaGkgdGhlbyDEkeG7k25nIGjh
u5MgbcOheSBuaMOzbSDhu58gVmnhu4d0IE5hbSwga2jDtG5nIGvDqG0gbcO6aSBnaeG7nQoKCmRlZiBnaW9fbmsobHVjKToKICAg
ICIiIkdp4budIHRyb25nIG5o4bqtdCBrw70gKGtow7RuZyBrw6htIG3DumkgZ2nhu50pIGhp4buDdSBsw6AgZ2nhu50gbcOheSBu
aMOzbSArMDc6MDAsIMSR4buDIHRyYW5nIGNo4bqheSDhu58gbcOheSBtw7ppIGdp4budIGtow6FjIHbhuqtuIMSRw7puZy4iIiIK
ICAgIHQgPSBkYXRldGltZS5kYXRldGltZS5mcm9taXNvZm9ybWF0KGx1YykKICAgIHJldHVybiB0LnJlcGxhY2UodHppbmZvPVRa
X05LKSBpZiB0LnR6aW5mbyBpcyBOb25lIGVsc2UgdC5hc3RpbWV6b25lKFRaX05LKQoKCmRlZiBjYW9fYmFuZyhuKToKICAgICIi
IkNoaeG7gXUgY2FvIChweCkgxJHhu4MgYuG6o25nIGhp4buHbiDEkeG7pyBuIGTDsm5nLCBraMO0bmcgcGjhuqNpIGN14buZbiB0
cm9uZyBi4bqjbmcgKG3hu5dpIGTDsm5nIDM1IHB4LCBj4buZbmcgZMOybmcgdGnDqnUgxJHhu4EpLiIiIgogICAgcmV0dXJuIDM1
ICogKG4gKyAxKSArIDMKCgpkZWYgZ2lvKGx1Yyk6CiAgICB0cnk6CiAgICAgICAgcmV0dXJuIGRhdGV0aW1lLmRhdGV0aW1lLmZy
b21pc29mb3JtYXQobHVjKS5zdHJmdGltZSgiJUg6JU06JVMiKQogICAgZXhjZXB0IEV4Y2VwdGlvbjoKICAgICAgICByZXR1cm4g
IuKAkyIKCgpkZWYgY2hheV9raWVtX3RyYSh0aHVfbXVjLCB0aGVtKToKICAgICIiIkfhu41pIHNjcmlwdCBraeG7g20gdHJhIMSR
4buZYyBs4bqtcCBi4bqxbmcgY2jDrW5oIFB5dGhvbiDEkWFuZyBjaOG6oXkgZGVtbzsgdHLhuqMgduG7gSAobcOjIHRob8OhdCwg
dG/DoG4gYuG7mSBjaOG7ryBzY3JpcHQgaW4gcmEpLiIiIgogICAgZW52ID0gZGljdChvcy5lbnZpcm9uLCBQWVRIT05JT0VOQ09E
SU5HPSJ1dGYtOCIpCiAgICB0cnk6CiAgICAgICAgciA9IHN1YnByb2Nlc3MucnVuKFtzeXMuZXhlY3V0YWJsZSwgS0lFTV9UUkEs
IHRodV9tdWNdICsgdGhlbSwgY2FwdHVyZV9vdXRwdXQ9VHJ1ZSwgdGV4dD1UcnVlLCBlbmNvZGluZz0idXRmLTgiLAogICAgICAg
ICAgICAgICAgICAgICAgICAgICBlcnJvcnM9InJlcGxhY2UiLCBlbnY9ZW52LCB0aW1lb3V0PTYwMCkKICAgIGV4Y2VwdCBFeGNl
cHRpb24gYXMgZXg6CiAgICAgICAgcmV0dXJuIC0xLCBmIktow7RuZyBjaOG6oXkgxJHGsOG7o2Mgc2NyaXB0IGtp4buDbSB0cmE6
IHt0eXBlKGV4KS5fX25hbWVfX306IHtleH0iCiAgICByZXR1cm4gci5yZXR1cm5jb2RlLCAoci5zdGRvdXQgb3IgIiIpICsgKHIu
c3RkZXJyIG9yICIiKQoKCmRlZiBrZXRfbHVhbihvdXQpOgogICAgbSA9IHJlLnNlYXJjaChyIkvhur5UIExV4bqsTjogKFxkKykg
xJDhuqBUIFx8IChcZCspIFNBSSBcfCAoXGQrKSBMxq9VIMOdIiwgb3V0IG9yICIiKQogICAgcmV0dXJuIHR1cGxlKGludCh4KSBm
b3IgeCBpbiBtLmdyb3VwcygpKSBpZiBtIGVsc2UgTm9uZQoKCmRlZiBzdWFfbW90X2NodV9zbyhkb25nKToKICAgICIiIlTEg25n
IMSRw7puZyBt4buZdCBjaOG7ryBz4buRIHRyb25nIGTDsm5nIG5o4bqtdCBrw706IGNo4buvIHPhu5EgxJHhuqd1IHNhdSBk4bql
dSBwaOG6qXkgY+G7p2EgTWFjcm8tRjEgbuG6v3UgbMOgIGTDsm5nIGvhur90IHF14bqjLCBu4bq/dSBraMO0bmcgdGjDrAogICAg
Y2jhu68gc+G7kSDEkeG6p3UgdGnDqm4gdHJvbmcgcGjhuqduIG7hu5lpIGR1bmcuIFRy4bqjIHbhu4EgKGTDsm5nIG3hu5tpLCB2
4buLIHRyw60gxJHDoyBz4butYSkgaG/hurdjIChOb25lLCBOb25lKS4iIiIKICAgIG0gPSByZS5zZWFyY2gocicibWFjcm9fZjEi
OiBcZFwuKFxkKScsIGRvbmcpCiAgICBpZiBtOgogICAgICAgIHZ0ID0gbS5zdGFydCgxKQogICAgZWxzZToKICAgICAgICBuZCA9
IGRvbmcuZmluZCgnIm5vaV9kdW5nIicpCiAgICAgICAgbTIgPSByZS5zZWFyY2gociJcZCIsIGRvbmdbbmQ6XSkgaWYgbmQgPj0g
MCBlbHNlIE5vbmUKICAgICAgICBpZiBub3QgbTI6CiAgICAgICAgICAgIHJldHVybiBOb25lLCBOb25lCiAgICAgICAgdnQgPSBu
ZCArIG0yLnN0YXJ0KCkKICAgIHJldHVybiBkb25nWzp2dF0gKyBzdHIoKGludChkb25nW3Z0XSkgKyAxKSAlIDEwKSArIGRvbmdb
dnQgKyAxOl0sIHZ0CgoKdWkuaW5qZWN0X2NzcygpCkUgPSBkb2NfbmhhdF9reShOSEFUX0tZLCBvcy5wYXRoLmdldG10aW1lKE5I
QVRfS1kpKSBpZiBvcy5wYXRoLmV4aXN0cyhOSEFUX0tZKSBlbHNlIFtdClRIID0gZG9jX2pzb24ob3MucGF0aC5qb2luKEtITywg
InRvbmdfaG9wLmpzb24iKSkKQksgPSBkb2NfanNvbihvcy5wYXRoLmpvaW4oS0hPLCAiYmFuZ19rZS5qc29uIikpIG9yIHt9CkdD
ID0gZG9jX2pzb24oR0hJX0NIVSkgb3Ige30KS1QgPSB7aW50KGspOiB2IGZvciBrLCB2IGluIChHQy5nZXQoImxhbl9raG9uZ190
aW5oIikgb3Ige30pLml0ZW1zKCl9ClpBTE8gPSB7aW50KGspOiB2IGZvciBrLCB2IGluIChHQy5nZXQoImdpb19ndWlfemFsbyIp
IG9yIHt9KS5pdGVtcygpfQoKYnVvYyA9IHt9CmZvciBlIGluIEU6CiAgICBuZCA9IGUuZ2V0KCJub2lfZHVuZyIpCiAgICBpZiBp
c2luc3RhbmNlKG5kLCBkaWN0KSBhbmQgImxhbiIgaW4gbmQ6CiAgICAgICAgYnVvYy5zZXRkZWZhdWx0KG5kWyJsYW4iXSwge30p
W2VbImxvYWkiXV0gPSBlCm5nYXkgPSBuZXh0KChlWyJsdWMiXVs6MTBdIGZvciBlIGluIEUgaWYgZS5nZXQoImxvYWkiKSA9PSAi
Y2FtX2tldCIpLCAiIikKZGYgPSBwZC5EYXRhRnJhbWUoKFRIIG9yIHt9KS5nZXQoImNhY19sYW4iKSBvciBbXSkKbl9sYW4gPSBs
ZW4oZGYpCnRpbmggPSB+ZGZbImxhbiJdLmlzaW4obGlzdChLVCkpIGlmIG5fbGFuIGVsc2UgcGQuU2VyaWVzKGR0eXBlPWJvb2wp
CmQxMCA9IGRmW3RpbmhdIGlmIG5fbGFuIGVsc2UgZGYKCnVpLmhlYWRlcigiUGjDsm5nIHRoaSBrw61uOiB0aGkgdGjhuq10IHRy
w6puIHThu4dwIG3hu5tpIiwKICAgICAgICAgICJNw7QgaMOsbmggSEdCX0IgxJHDoyBraMOzYSDEkWkgdGhpIHRyw6puIGtobyDE
keG7gSBuacOqbSBwaG9uZyBs4bqleSB04burIGPDoWMgdOG7h3AgY2jGsGEgdOG7q25nIGTDuW5nLiDEkOG7gSBj4bunYSBt4buX
aSBs4bqnbiBkbyBz4buRIG5n4bqrdSBuaGnDqm4gIgogICAgICAgICAgImPDtG5nIGtoYWkgY+G7p2EgTklTVCBxdXnhur90IMSR
4buLbmggdsOgIGNo4buJIGTDuW5nIG3hu5l0IGzhuqduLiBUcmFuZyBjaOG7iSDEkeG7jWMgbmjhuq10IGvDvSB2w6Aga+G6v3Qg
cXXhuqMgY+G7p2EgcGhvbmdfdGhpLnB5LiIsCiAgICAgICAgICBbKCJCdeG7lWkgdGhpIiwgIi8iLmpvaW4ocmV2ZXJzZWQobmdh
eS5zcGxpdCgiLSIpKSkgaWYgbmdheSBlbHNlICLigJMiKSwKICAgICAgICAgICAoIlPhu5EgbOG6p24gdGhpIiwgZiJ7bl9sYW59
IMK3IHtsZW4oZDEwKX0gxJHDum5nIHF1eSB0csOsbmgiIGlmIG5fbGFuIGVsc2UgIuKAkyIpLAogICAgICAgICAgICgiS2hvIMSR
4buBIiwgZiJ7bGVuKEJLLmdldCgnZGUnLCBbXSkpfSDEkeG7gSDCtyB7bmdoaW4oNCAqIEJLLmdldCgnZG9uZ19tb2lfbG9wJywg
MCkpfSBkw7JuZy/EkeG7gSIgaWYgQksgZWxzZSAi4oCTIildKQppZiBub3QgRSBvciBUSCBpcyBOb25lIG9yIG5vdCBuX2xhbjoK
ICAgIHVpLm5vdGUoZiJDaMawYSB0aOG6pXkgbmjhuq10IGvDvSBob+G6t2MgdG9uZ19ob3AuanNvbiB0cm9uZyB7S0hPfS4gQ2jh
uqF5ICdweXRob24gcGhvbmdfdGhpLnB5IHRvbmctaG9wIC0ta2hvIHRoYXQnLCBob+G6t2MgxJHhurd0IGJp4bq/biAiCiAgICAg
ICAgICAgICJtw7RpIHRyxrDhu51uZyBYQUlJRFNfUEhPTkdfVEhJIHRy4buPIHThu5tpIHRoxrAgbeG7pWMgcGhvbmdfdGhpICht
4bq3YyDEkeG7i25oIEQ6XFxkb2FuXFxwaG9uZ190aGkpIHLhu5NpIG3hu58gbOG6oWkgdHJhbmcuIiwgIndhcm4iKQogICAgc3Qu
c3RvcCgpCgp5ZXVfbmhhdCA9IG1pbigoYyBmb3IgYyBpbiBMT1A0IGlmIGYicmVjYWxsX3tjfSIgaW4gZDEwLmNvbHVtbnMpLCBr
ZXk9bGFtYmRhIGM6IGQxMFtmInJlY2FsbF97Y30iXS5tZWFuKCksIGRlZmF1bHQ9IiIpCnVpLnN0cmlwKFsKICAgICgiTWFjcm8t
RjEgYuG7kW4gbOG7m3AiLCB2bihkMTBbIm1hY3JvX2YxIl0ubWVhbigpKSwgZiLCsSB7dm4oZDEwWydtYWNyb19mMSddLnN0ZChk
ZG9mPTEpKX0gwrcge2xlbihkMTApfSBs4bqnbiIsICJpbmZvIiksCiAgICAoIlBow6F0IGhp4buHbiB04bqlbiBjw7RuZyIsIHZu
KGQxMFsidHlfbGVfcGhhdF9oaWVuIl0ubWVhbigpKSwgIkREb1MsIERvUywgTWlyYWkgZ+G7mXAgbOG6oWkiLCAib2siKSwKICAg
ICgiQsOhbyDEkeG7mW5nIGdp4bqjIiwgdm4oZDEwWyJiYW9fZG9uZ19naWEiXS5tZWFuKCkpLCAiQmVuaWduIGPDuW5nIHThu4dw
IHbhu5tpIHRlc3QgY3Xhu5FpIiwgImFsZXJ0IiksCiAgICAoIlJlY2FsbCBEb1MiLCB2bihkMTBbInJlY2FsbF9Eb1MiXS5tZWFu
KCkpLCAibOG7m3AgeeG6v3UgbmjhuqV0IiBpZiB5ZXVfbmhhdCA9PSAiRG9TIiBlbHNlICIiLCAid2FybiIpLAogICAgKCJEb1Mg
YuG7iyDEkW/DoW4gdGjDoG5oIEREb1MiLCB2bihkMTBbImRvc190aGFuaF9kZG9zIl0ubWVhbigpKSwgIiIsICJhbGVydCIpLAog
ICAgKCJSZWNhbGwgRERvUyDCtyBNaXJhaSIsIGYie3ZuKGQxMFsncmVjYWxsX0REb1MnXS5tZWFuKCksIDMpfSDCtyB7dm4oZDEw
WydyZWNhbGxfTWlyYWknXS5tZWFuKCksIDMpfSIsICIiLCAib2siKSwKXSkKdWkubm90ZSgiS+G6v3QgcXXhuqMgY2jDrW5oIHRo
4bupYyBj4bunYSBjaHV5w6puIMSR4buBIHbhuqtuIGzDoCB0ZXN0IGN14buRaSBuZ8OgeSAxMC8xMSAodHJhbmcgS+G6v3QgcXXh
uqMgY3Xhu5FpKTsgcGjDsm5nIHRoaSBsw6AgdGjhu7FjIG5naGnhu4dtIGLhu5Ugc3VuZyB0csOqbiB04buHcCAiCiAgICAgICAg
ImThu7EgcGjDsm5nLiDEkOG7gSBjaOG7iSBjw7MgYuG7kW4gbOG7m3AgdMOhY2ggdGhlbyB04buHcCBuw6puIE1hY3JvLUYxIGLh
u5FuIGzhu5twIGtow7RuZyBzbyB0cuG7sWMgdGnhur9wIMSRxrDhu6NjIHbhu5tpIE1hY3JvLUYxIHTDoW0gbOG7m3AgY+G7p2Eg
dGVzdCBjdeG7kWk7ICIKICAgICAgICAic28gY8O5bmcgY8OhY2ggY2jhuqVtIOG7nyB0aOG6uyBTbyB24bubaSBkaeG7hW4gdOG6
rXAuIgogICAgICAgICsgKGYiIEzhuqduIHsnLCAnLmpvaW4oc3RyKHgpIGZvciB4IGluIHNvcnRlZChLVCkpfSBraMO0bmcgdMOt
bmggdsOgbyB0cnVuZyBiw6xuaCAobMO9IGRvIOG7nyBi4bqjbmcgdOG7q25nIGzhuqduKS4iIGlmIEtUIGVsc2UgIiIpKQoKVEVO
ID0gWyJL4bq/dCBxdeG6oyB04burbmcgbOG6p24iLCAiU28gduG7m2kgZGnhu4VuIHThuq1wIiwgIlRyw6xuaCB04buxIHbDoCBz
4buRIE5JU1QiLCAiS2nhu4NtIHRyYSDEkeG7mWMgbOG6rXAiLCAiVGjhu60gc+G7rWEgbmjhuq10IGvDvSIsICJDw6FjaCB0aGkg
dsOgIGdp4bubaSBo4bqhbiJdCnRhYnMgPSBkaWN0KHppcChURU4sIHN0LnRhYnMoVEVOKSkpCgojIC0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLSBr4bq/dCBxdeG6oyB04burbmcgbOG6p24K
d2l0aCB0YWJzWyJL4bq/dCBxdeG6oyB04burbmcgbOG6p24iXToKICAgIHVpLnNlY3Rpb24oIkvhur90IHF14bqjIHThu6tuZyBs
4bqnbiB0aGkiLCAiTeG7l2kgbOG6p24gbeG7mXQgxJHhu4Ega2jDoWMgbmhhdS4gTOG6p24ga2jDtG5nIHTDrW5oIHbhuqtuIGhp
4buHbiDEkeG7pyBr4bq/dCBxdeG6oy4iKQogICAgdiA9IGRmLnJlbmFtZShjb2x1bW5zPVRFTl9DT1QpCiAgICB2Lmluc2VydCgy
LCAiVMOtbmgiLCBbImPDsyIgaWYgdCBlbHNlICJraMO0bmcqIiBmb3IgdCBpbiB0aW5oXSkKICAgIHNvID0gW2MgZm9yIGMgaW4g
VEVOX0NPVC52YWx1ZXMoKSBpZiBjIG5vdCBpbiAoIkzhuqduIiwgIsSQ4buBIikgYW5kIGMgaW4gdi5jb2x1bW5zXQogICAgZGVm
IF92bl9vKHgpOgogICAgICAgIHRyeToKICAgICAgICAgICAgcmV0dXJuIHZuKE5vbmUgaWYgeCBpcyBOb25lIGVsc2UgZmxvYXQo
eCkpCiAgICAgICAgZXhjZXB0IChUeXBlRXJyb3IsIFZhbHVlRXJyb3IpOgogICAgICAgICAgICByZXR1cm4geAogICAgc3QuZGF0
YWZyYW1lKHZbWyJM4bqnbiIsICLEkOG7gSIsICJUw61uaCJdICsgc29dLnN0eWxlLmZvcm1hdCh7YzogX3ZuX28gZm9yIGMgaW4g
c299KSwKICAgICAgICAgICAgICAgICBoaWRlX2luZGV4PVRydWUsIHdpZHRoPSJzdHJldGNoIiwgaGVpZ2h0PWNhb19iYW5nKGxl
bih2KSkpCiAgICBpZiBLVDoKICAgICAgICBzdC5jYXB0aW9uKCIqIEtow7RuZyB0w61uaCB2w6BvIHRydW5nIGLDrG5oOiAiICsg
IjsgIi5qb2luKGYibOG6p24ge2x9ICh7S1RbbF19KSIgZm9yIGwgaW4gc29ydGVkKEtUKSkgKyAiLiIpCiAgICBnY24gPSBzb3J0
ZWQoZ2xvYi5nbG9iKG9zLnBhdGguam9pbihLSE8sICJrZXRfcXVhIiwgImdpYXlfY2h1bmdfbmhhbl9sYW5fKi50eHQiKSkpCiAg
ICBpZiBnY246CiAgICAgICAgd2l0aCBzdC5leHBhbmRlcihmIlhlbSBnaeG6pXkgY2jhu6luZyBuaOG6rW4gdOG7q25nIGzhuqdu
ICh7bGVuKGdjbil9IGdp4bqleSkiKToKICAgICAgICAgICAgY2hvbiA9IHN0LnNlbGVjdGJveCgiTOG6p24gdGhpIiwgZ2NuLCBr
ZXk9InB0X2djbiIsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgZm9ybWF0X2Z1bmM9bGFtYmRhIHE6ICJM4bqnbiAi
ICsgc3RyKGludChvcy5wYXRoLmJhc2VuYW1lKHEpWzIwOjIzXSkpKQogICAgICAgICAgICB3aXRoIG9wZW4oY2hvbiwgZW5jb2Rp
bmc9InV0Zi04IiwgZXJyb3JzPSJyZXBsYWNlIikgYXMgZjoKICAgICAgICAgICAgICAgIGdjbl90eHQgPSBmLnJlYWQoKQogICAg
ICAgICAgICBzdC5jb2RlKGdjbl90eHQucmVwbGFjZSgiR+G7rWkgbcOjIGTDsm5nIGN14buRaSBuw6B5IGNobyB0aOG6p3kuIFRo
4bqneSBraeG7g20gdHJhIGLhurFuZzoiLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAiTcOjIGTDsm5nIGN1
4buRaSBkw7luZyDEkeG7gyDEkeG7kWkgY2hp4bq/dS4gS2nhu4NtIHRyYSBi4bqxbmc6IiksIGxhbmd1YWdlPSJ0ZXh0IikKICAg
ICAgICAgICAgc3QuY2FwdGlvbigiR2nhuqV5IGNo4bupbmcgbmjhuq1uIGRvIGNoxrDGoW5nIHRyw6xuaCB0aGkgaW4gc2F1IG3h
u5dpIGzhuqduIHRoaS4gQuG6o24gaGnhu4NuIHRo4buLIGdp4buvIG5ndXnDqm4gbeG7jWkgc+G7kSBsaeG7h3UgdsOgIG3Doywg
IgogICAgICAgICAgICAgICAgICAgICAgICJjaOG7iSB2aeG6v3QgZ+G7jW4gY8OidSBoxrDhu5tuZyBk4bqrbiDhu58gY3Xhu5Fp
IGdp4bqleTsgc2NyaXB0IGtp4buDbSB0cmEgxJHhu5FpIGNoaeG6v3UgdOG7q25nIGTDsm5nIGPhu6dhIHThu4dwIGdp4bqleSBn
4buRYyAiCiAgICAgICAgICAgICAgICAgICAgICAgInbhu5tpIG5o4bqtdCBrw70gdsOgIHThu4dwIGvhur90IHF14bqjLiIpCiAg
ICB1aS5zZWN0aW9uKCJU4buVbmcgaOG7o3AiLCBmIlRydW5nIGLDrG5oIMKxIMSR4buZIGzhu4djaCBjaHXhuqluOiB7bGVuKGQx
MCl9IGzhuqduIMSRw7puZyBxdXkgdHLDrG5oIHbDoCBj4bqjIHtuX2xhbn0gbOG6p24uIikKICAgIGhhbmcgPSBbXQogICAgZm9y
IG5oYW4sIGMgaW4gQ0hJX1NPOgogICAgICAgIGlmIGMgaW4gZGYuY29sdW1uczoKICAgICAgICAgICAgaGFuZy5hcHBlbmQoeyJD
aOG7iSBz4buRIjogbmhhbiwKICAgICAgICAgICAgICAgICAgICAgICAgIGYie2xlbihkMTApfSBs4bqnbiDEkcO6bmcgcXV5IHRy
w6xuaCI6IGYie3ZuKGQxMFtjXS5tZWFuKCkpfSDCsSB7dm4oZDEwW2NdLnN0ZChkZG9mPTEpKX0iLAogICAgICAgICAgICAgICAg
ICAgICAgICAgIlRo4bqlcCBuaOG6pXQg4oCTIGNhbyBuaOG6pXQiOiBmInt2bihkMTBbY10ubWluKCkpfSDigJMge3ZuKGQxMFtj
XS5tYXgoKSl9IiwKICAgICAgICAgICAgICAgICAgICAgICAgIGYiQ+G6oyB7bl9sYW59IGzhuqduIjogZiJ7dm4oZGZbY10ubWVh
bigpKX0gwrEge3ZuKGRmW2NdLnN0ZChkZG9mPTEpKX0ifSkKICAgIHN0LmRhdGFmcmFtZShwZC5EYXRhRnJhbWUoaGFuZyksIGhp
ZGVfaW5kZXg9VHJ1ZSwgd2lkdGg9InN0cmV0Y2giKQogICAgaW1wb3J0IGFsdGFpciBhcyBhbHQKICAgIGNvdF9yID0gW2YicmVj
YWxsX3tjfSIgZm9yIGMgaW4gTE9QNCBpZiBmInJlY2FsbF97Y30iIGluIGRmLmNvbHVtbnNdCiAgICBkbCA9IGRmLm1lbHQoaWRf
dmFycz1bImxhbiJdLCB2YWx1ZV92YXJzPWNvdF9yLCB2YXJfbmFtZT0iTOG7m3AiLCB2YWx1ZV9uYW1lPSJSZWNhbGwiKQogICAg
ZGxbIkzhu5twIl0gPSBkbFsiTOG7m3AiXS5zdHIucmVwbGFjZSgicmVjYWxsXyIsICIiLCByZWdleD1GYWxzZSkKICAgIHN0LmFs
dGFpcl9jaGFydCgKICAgICAgICBhbHQuQ2hhcnQoZGwpLm1hcmtfbGluZShwb2ludD1UcnVlKS5lbmNvZGUoCiAgICAgICAgICAg
IHg9YWx0LlgoImxhbjpPIiwgdGl0bGU9IkzhuqduIHRoaSIsIGF4aXM9YWx0LkF4aXMobGFiZWxBbmdsZT0wKSksCiAgICAgICAg
ICAgIHk9YWx0LlkoIlJlY2FsbDpRIiwgc2NhbGU9YWx0LlNjYWxlKGRvbWFpbj1bMCwgMV0pKSwKICAgICAgICAgICAgY29sb3I9
YWx0LkNvbG9yKCJM4bubcDpOIiwgc2NhbGU9YWx0LlNjYWxlKGRvbWFpbj1MT1A0LCByYW5nZT1bIiM5QUE3QjQiLCB1aS5URUFM
LCB1aS5BTEVSVCwgdWkuT0tdKSksCiAgICAgICAgICAgIHRvb2x0aXA9W2FsdC5Ub29sdGlwKCJsYW46TyIsIHRpdGxlPSJM4bqn
biIpLCAiTOG7m3AiLCBhbHQuVG9vbHRpcCgiUmVjYWxsOlEiLCBmb3JtYXQ9Ii40ZiIpXSkucHJvcGVydGllcyhoZWlnaHQ9MzAw
KSwKICAgICAgICB3aWR0aD0ic3RyZXRjaCIpCiAgICB1aS5ub3RlKCJDw6FjIGzhuqduIHLhuqV0IHPDoXQgbmhhdSB2w6wgMjAg
xJHhu4EgxJHhu4F1IHRy4buZbiB04burIGPDuW5nIDMxIHThu4dwIG5ndeG7k24uIMSQ4buZIGzhu4djaCBuaOG7jyBjaOG7iSBw
aOG6o24gw6FuaCB2aeG7h2MgcsO6dCBkw7JuZywga2jDtG5nIHBo4bqjbiDDoW5oICIKICAgICAgICAgICAgImtow6FjIGJp4buH
dCBnaeG7r2EgY8OhYyB04buHcCwgbsOqbiBjw6FjIGzhuqduIHRoaSBraMO0bmcgcGjhuqNpIGPDoWMgdOG6rXAgdGVzdCDEkeG7
mWMgbOG6rXAuIikKCiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tIHNvIHbhu5tpIGRp4buFbiB04bqtcAp3aXRoIHRhYnNbIlNvIHbhu5tpIGRp4buFbiB04bqtcCJdOgogICAgRFRIID0g
ZG9jX2pzb24ob3MucGF0aC5qb2luKFBULCAiZGllbl90YXAiLCAidG9uZ19ob3AuanNvbiIpKQogICAgdWkuc2VjdGlvbigiU28g
duG7m2kgZGnhu4VuIHThuq1wIHRyw6puIMSR4buBIGzhuqV5IHThu6sgdGVzdCBjdeG7kWkiLAogICAgICAgICAgICAgICAiQ8O5
bmcgbcO0IGjDrG5oLCBjw7luZyBzY3JpcHQgY2jhuqVtLCBjw7luZyBj4buhIMSR4buBICg1LjAwMCBkw7JuZyBt4buXaSBs4bub
cCkuIERp4buFbiB04bqtcCBkw7luZyDEkeG7gSBjaGlhIHThu6sgY8OhYyB04buHcCBj4bunYSB0ZXN0IGN14buRaSAiCiAgICAg
ICAgICAgICAgICJuZ8OgeSAxMC8xMTsgdGhpIHRo4bqtdCBkw7luZyB04buHcCBk4buxIHBow7JuZyBjaMawYSB04burbmcgZMO5
bmcuIikKICAgIGlmIG5vdCBEVEg6CiAgICAgICAgdWkubm90ZSgiQ2jGsGEgdGjhuqV5IHRvbmdfaG9wLmpzb24gY+G7p2Ega2hv
IGRp4buFbiB04bqtcC4gQ2jhuqF5ICdweXRob24gcGhvbmdfdGhpLnB5IHRvbmctaG9wIC0ta2hvIGRpZW5fdGFwJyBy4buTaSBt
4bufIGzhuqFpIHRyYW5nLiIsICJ3YXJuIikKICAgIGVsc2U6CiAgICAgICAgdGsgPSBEVEguZ2V0KCJ0aG9uZ19rZSIpIG9yIHt9
CiAgICAgICAgbl9kdCA9IERUSC5nZXQoInNvX2xhbiIsIDApCiAgICAgICAgaGFuZyA9IFtdCiAgICAgICAgZm9yIG5oYW4sIGMg
aW4gQ0hJX1NPOgogICAgICAgICAgICBpZiBjIGluIHRrIGFuZCBjIGluIGRmLmNvbHVtbnMgYW5kIGMgbm90IGluICgiYWNjdXJh
Y3kiLCAidHlfbGVfcGhhdF9oaWVuIik6CiAgICAgICAgICAgICAgICBhLCBiID0gdGtbY11bInRydW5nX2JpbmgiXSwgZDEwW2Nd
Lm1lYW4oKQogICAgICAgICAgICAgICAgaGFuZy5hcHBlbmQoeyJDaOG7iSBz4buRIjogbmhhbiwgZiJEaeG7hW4gdOG6rXAgKHtu
X2R0fSDEkeG7gSwgdOG7h3AgdGVzdCBjdeG7kWkpIjogdm4oYSksCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgZiJUaGkg
dGjhuq10ICh7bGVuKGQxMCl9IGzhuqduLCB04buHcCBt4bubaSkiOiB2bihiKSwgIkNow6puaCI6IGYie2IgLSBhOisuNGZ9Ii5y
ZXBsYWNlKCIuIiwgIiwiKX0pCiAgICAgICAgc3QuZGF0YWZyYW1lKHBkLkRhdGFGcmFtZShoYW5nKSwgaGlkZV9pbmRleD1UcnVl
LCB3aWR0aD0ic3RyZXRjaCIpCiAgICAgICAgaW1wb3J0IGFsdGFpciBhcyBhbHQKICAgICAgICBOR1VPTiA9IFsiRGnhu4VuIHTh
uq1wOiB04buHcCB0ZXN0IGN14buRaSIsICJUaGkgdGjhuq10OiB04buHcCBt4bubaSJdCiAgICAgICAgYmQgPSBwZC5EYXRhRnJh
bWUoW3siTOG7m3AiOiBjLCAiTmd14buTbiDEkeG7gSI6IG5nLCAiUmVjYWxsIjogdmFsfQogICAgICAgICAgICAgICAgICAgICAg
ICAgICBmb3IgYyBpbiBMT1A0IGlmIGYicmVjYWxsX3tjfSIgaW4gdGsgYW5kIGYicmVjYWxsX3tjfSIgaW4gZGYuY29sdW1ucwog
ICAgICAgICAgICAgICAgICAgICAgICAgICBmb3IgbmcsIHZhbCBpbiAoKE5HVU9OWzBdLCB0a1tmInJlY2FsbF97Y30iXVsidHJ1
bmdfYmluaCJdKSwgKE5HVU9OWzFdLCBkMTBbZiJyZWNhbGxfe2N9Il0ubWVhbigpKSldKQogICAgICAgIHN0LmFsdGFpcl9jaGFy
dCgKICAgICAgICAgICAgYWx0LkNoYXJ0KGJkKS5tYXJrX2Jhcihjb3JuZXJSYWRpdXNUb3BMZWZ0PTMsIGNvcm5lclJhZGl1c1Rv
cFJpZ2h0PTMpLmVuY29kZSgKICAgICAgICAgICAgICAgIHg9YWx0LlgoIkzhu5twOk4iLCBzb3J0PUxPUDQsIHRpdGxlPU5vbmUs
IGF4aXM9YWx0LkF4aXMobGFiZWxBbmdsZT0wKSksCiAgICAgICAgICAgICAgICB4T2Zmc2V0PWFsdC5YT2Zmc2V0KCJOZ3Xhu5Nu
IMSR4buBOk4iLCBzb3J0PU5HVU9OKSwKICAgICAgICAgICAgICAgIHk9YWx0LlkoIlJlY2FsbDpRIiwgc2NhbGU9YWx0LlNjYWxl
KGRvbWFpbj1bMCwgMV0pKSwKICAgICAgICAgICAgICAgIGNvbG9yPWFsdC5Db2xvcigiTmd14buTbiDEkeG7gTpOIiwgc2NhbGU9
YWx0LlNjYWxlKGRvbWFpbj1OR1VPTiwgcmFuZ2U9WyIjOUFBN0I0IiwgdWkuVEVBTF0pKSwKICAgICAgICAgICAgICAgIHRvb2x0
aXA9WyJM4bubcCIsICJOZ3Xhu5NuIMSR4buBIiwgYWx0LlRvb2x0aXAoIlJlY2FsbDpRIiwgZm9ybWF0PSIuNGYiKV0pLnByb3Bl
cnRpZXMoaGVpZ2h0PTMyMCksCiAgICAgICAgICAgIHdpZHRoPSJzdHJldGNoIikKICAgICAgICBjaGVuaCA9IHtjOiBkMTBbZiJy
ZWNhbGxfe2N9Il0ubWVhbigpIC0gdGtbZiJyZWNhbGxfe2N9Il1bInRydW5nX2JpbmgiXQogICAgICAgICAgICAgICAgIGZvciBj
IGluIExPUDQgaWYgZiJyZWNhbGxfe2N9IiBpbiB0ayBhbmQgZiJyZWNhbGxfe2N9IiBpbiBkZi5jb2x1bW5zfQogICAgICAgIGlm
IGNoZW5oOgogICAgICAgICAgICBsb24gPSBtYXgoY2hlbmgsIGtleT1sYW1iZGEgYzogYWJzKGNoZW5oW2NdKSkKICAgICAgICAg
ICAgdWkubm90ZShmIkNow6puaCByZWNhbGwgbOG7m24gbmjhuqV0IOG7nyB7bG9ufSAoIiArIGYie2NoZW5oW2xvbl06Ky40Zn0i
LnJlcGxhY2UoIi4iLCAiLCIpICsgIikuICIKICAgICAgICAgICAgICAgICAgICArICJNw7QgaMOsbmgga2jDtG5nIMSR4buVaSBn
aeG7r2EgaGFpIGLDqm4sIG7Dqm4gY2jDqm5oIGzhu4djaCDEkeG6v24gdOG7qyB2aeG7h2Mga2jDoWMgdOG7h3AsIGtow7RuZyBw
aOG6o2kgbcO0IGjDrG5oIHThu5F0IGzDqm4gaGF5IGvDqW0gxJFpIgogICAgICAgICAgICAgICAgICAgICsgKCI6IOG7nyB0ZXN0
IGN14buRaSwgcmVjYWxsIERvUyBj4bunYSB04burbmcgdOG7h3AgZGFvIMSR4buZbmcgdOG7qyAwLDA5IMSR4bq/biAwLDc3IChV
RFAgZmxvb2QgYuG7iyBuaOG6p20gdGjDoG5oIEREb1Mgbmhp4buBdSBuaOG6pXQpLCAiCiAgICAgICAgICAgICAgICAgICAgICAg
ImPDsm4ga2hvIHRo4bqtdCBjaOG7iSBjw7MgNCB04buHcCBEb1MuIiBpZiBsb24gPT0gIkRvUyIgZWxzZSAiLiIpCiAgICAgICAg
ICAgICAgICAgICAgKyAiIEJlbmlnbiBs4bqleSB04burIGPDuW5nIG3hu5l0IHThu4dwIHbhu5tpIHRlc3QgY3Xhu5FpIG7Dqm4g
YsOhbyDEkeG7mW5nIGdp4bqjIGfhuqduIG5oxrAgZ2nhu68gbmd1ecOqbi4iLCAid2FybiIpCgojIC0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLSB0csOsbmggdOG7sSB2w6Agc+G7kSBOSVNU
CndpdGggdGFic1siVHLDrG5oIHThu7EgdsOgIHPhu5EgTklTVCJdOgogICAgdWkuc2VjdGlvbigiVHLDrG5oIHThu7EgdOG7q25n
IGzhuqduOiBjYW0ga+G6v3QsIGLDoW8gdHLGsOG7m2MsIHPhu5EgTklTVCwgYuG7kWMgxJHhu4EiLAogICAgICAgICAgICAgICAi
R2nhu50gY8O0bmcgYuG7kSBtw6MgY2FtIGvhur90IGzhuqV5IHThu6sgbmjhuq10IGvDvSAoxJHhu5NuZyBo4buTIG3DoXkgbmjD
s20pLiBDaHXhu5dpIGLhu5FjIMSR4buBIHNvIHbhu5tpIGLhuqNuIGfhu5FjIHPhu5EgTklTVCDEkcOjIGzGsHUgdHJvbmcgdGjG
sCBt4bulYyAiCiAgICAgICAgICAgICAgICJuaXN0OyBhaSBjxaluZyB0cmEgbOG6oWkgxJHGsOG7o2Mg4bufIGJlYWNvbi5uaXN0
LmdvdiB0aGVvIHPhu5EgcHVsc2UuIikKICAgIGhhbmcgPSBbXQogICAgZm9yIGxhbiBpbiBzb3J0ZWQoYnVvYyk6CiAgICAgICAg
YiA9IGJ1b2NbbGFuXQogICAgICAgIGlmICJjYW1fa2V0IiBub3QgaW4gYjoKICAgICAgICAgICAgY29udGludWUKICAgICAgICBj
ayA9IGJbImNhbV9rZXQiXQogICAgICAgIGQgPSB7IkzhuqduIjogbGFuLCAiQ8O0bmcgYuG7kSBtw6MgY2FtIGvhur90IjogZ2lv
KGNrWyJsdWMiXSksCiAgICAgICAgICAgICAiQsOhbyB0csaw4bubYyI6IFpBTE8uZ2V0KGxhbikgb3IgKCJn4butaSBtdeG7mW4i
IGlmIGxhbiBpbiBLVCBlbHNlICJ0csaw4bubYyBwaMO6dCBOSVNUKiIpLAogICAgICAgICAgICAgIlBow7p0IE5JU1QiOiAi4oCT
IiwgIlB1bHNlIjogTm9uZSwgIkto4bubcCBz4buRIE5JU1QiOiAi4oCTIiwgIlBow6F0IHNhdSBjYW0ga+G6v3QiOiAi4oCTIiwK
ICAgICAgICAgICAgICLEkOG7gSI6IChiLmdldCgiYm9jX2RlIikgb3Ige30pLmdldCgibm9pX2R1bmciLCB7fSkuZ2V0KCJkZSIs
ICLigJMiKSwgIlRyYSBs4bqhaSI6IE5vbmV9CiAgICAgICAgaWYgImh1eSIgaW4gYjoKICAgICAgICAgICAgZFsiQsOhbyB0csaw
4bubYyJdID0gIsSRw6MgaOG7p3ksIGtow7RuZyB0w61uaCIKICAgICAgICB0ID0gKChiLmdldCgibmhhbl9zbyIpIG9yIHt9KS5n
ZXQoIm5vaV9kdW5nIikgb3Ige30pLmdldCgidCIsICIiKQogICAgICAgIG0gPSBNQVVfTklTVC5tYXRjaCh0LnN0cmlwKCkpIGlm
IHQgZWxzZSBOb25lCiAgICAgICAgaWYgbToKICAgICAgICAgICAgY2gsIHB1LCB2YWwgPSBpbnQobS5ncm91cCgxKSksIGludCht
Lmdyb3VwKDIpKSwgbS5ncm91cCgzKS51cHBlcigpCiAgICAgICAgICAgIGRbIlB1bHNlIl0sIGRbIlRyYSBs4bqhaSJdID0gcHUs
IGYiaHR0cHM6Ly9iZWFjb24ubmlzdC5nb3YvYmVhY29uLzIuMC9jaGFpbi97Y2h9L3B1bHNlL3twdX0iCiAgICAgICAgICAgIHRl
cCA9IChzb3J0ZWQoZ2xvYi5nbG9iKG9zLnBhdGguam9pbihOSVNUX0RJUiwgZiJ0aGF0X2xhbl97bGFuOjAzZH1fbmlzdF97Y2h9
X3twdX0uanNvbiIpKSkKICAgICAgICAgICAgICAgICAgIG9yIHNvcnRlZChnbG9iLmdsb2Iob3MucGF0aC5qb2luKE5JU1RfRElS
LCBmIipfbmlzdF97Y2h9X3twdX0uanNvbiIpKSkpCiAgICAgICAgICAgIHAgPSAoZG9jX2pzb24odGVwWzBdKSBvciB7fSkuZ2V0
KCJwdWxzZSIpIGlmIHRlcCBlbHNlIE5vbmUKICAgICAgICAgICAgaWYgcDoKICAgICAgICAgICAgICAgIHBoYXQgPSBkYXRldGlt
ZS5kYXRldGltZS5mcm9taXNvZm9ybWF0KHN0cihwWyJ0aW1lU3RhbXAiXSkucmVwbGFjZSgiWiIsICIrMDA6MDAiKSkuYXN0aW1l
em9uZShUWl9OSykKICAgICAgICAgICAgICAgIGRbIlBow7p0IE5JU1QiXSA9IHBoYXQuc3RyZnRpbWUoIiVIOiVNIikKICAgICAg
ICAgICAgICAgIGRbIkto4bubcCBz4buRIE5JU1QiXSA9ICJjw7MiIGlmIChzdHIocC5nZXQoIm91dHB1dFZhbHVlIiwgIiIpKS51
cHBlcigpID09IHZhbAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGFuZCBpbnQocC5nZXQoInB1
bHNlSW5kZXgiLCAtMSkpID09IHB1KSBlbHNlICJLSMOUTkciCiAgICAgICAgICAgICAgICBkWyJQaMOhdCBzYXUgY2FtIGvhur90
Il0gPSAiY8OzIiBpZiBnaW9fbmsoY2tbImx1YyJdKSA8IHBoYXQgZWxzZSAiS0jDlE5HIgogICAgICAgICAgICBlbHNlOgogICAg
ICAgICAgICAgICAgZFsiS2jhu5twIHPhu5EgTklTVCJdID0gImNoxrBhIGPDsyBi4bqjbiBsxrB1IgogICAgICAgIGVsaWYgdDoK
ICAgICAgICAgICAgZFsiS2jhu5twIHPhu5EgTklTVCJdID0gImNodeG7l2kga2jDtG5nIHBo4bqjaSBz4buRIE5JU1QiCiAgICAg
ICAgaGFuZy5hcHBlbmQoZCkKICAgIHN0LmRhdGFmcmFtZShwZC5EYXRhRnJhbWUoaGFuZyksIGhpZGVfaW5kZXg9VHJ1ZSwgd2lk
dGg9InN0cmV0Y2giLCBoZWlnaHQ9Y2FvX2JhbmcobGVuKGhhbmcpKSwgY29sdW1uX2NvbmZpZz17CiAgICAgICAgIlB1bHNlIjog
c3QuY29sdW1uX2NvbmZpZy5OdW1iZXJDb2x1bW4oZm9ybWF0PSIlZCIpLAogICAgICAgICJUcmEgbOG6oWkiOiBzdC5jb2x1bW5f
Y29uZmlnLkxpbmtDb2x1bW4oZGlzcGxheV90ZXh0PSJiZWFjb24ubmlzdC5nb3YiKX0pCiAgICBjb19zbyA9IHN1bSgxIGZvciBo
IGluIGhhbmcgaWYgaFsiUHVsc2UiXSBpcyBub3QgTm9uZSkKICAgIGRhdCA9IHN1bSgxIGZvciBoIGluIGhhbmcgaWYgaFsiS2jh
u5twIHPhu5EgTklTVCJdID09ICJjw7MiIGFuZCBoWyJQaMOhdCBzYXUgY2FtIGvhur90Il0gPT0gImPDsyIpCiAgICB1aS5ub3Rl
KGYie2RhdH0ve2NvX3NvfSBs4bqnbiBjw7MgY2h14buXaSBi4buRYyDEkeG7gSDEkcO6bmcgbMOgIHPhu5EgTklTVCDEkcOjIGzG
sHUsIHbDoCBz4buRIMSRw7MgcGjDoXQgc2F1IGzDumMgY8O0bmcgYuG7kSBtw6MgY2FtIGvhur90LiAiCiAgICAgICAgICAgICsg
KEdDLmdldCgiZ2hpX2NodV96YWxvIikgb3IgIiIpLAogICAgICAgICAgICAib2siIGlmIGNvX3NvIGFuZCBkYXQgPT0gY29fc28g
ZWxzZSAid2FybiIpCgojIC0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLSBraeG7g20gdHJhIMSR4buZYyBs4bqtcAp3aXRoIHRhYnNbIktp4buDbSB0cmEgxJHhu5ljIGzhuq1wIl06CiAgICBz
ZWFsID0gbmV4dCgoZVsibm9pX2R1bmciXSBmb3IgZSBpbiByZXZlcnNlZChFKSBpZiBlLmdldCgibG9haSIpID09ICJuaWVtX3Bo
b25nIiksIHt9KQogICAgbWFfbnAsIG1hX2N1b2kgPSBzZWFsLmdldCgibWFfbmllbV9waG9uZyIsICIiKSwgRVstMV0uZ2V0KCJt
YSIsICIiKQogICAgbWFfYmsgPSAoRVswXS5nZXQoIm5vaV9kdW5nIikgb3Ige30pLmdldCgiYmFuZ19rZV9zaGEyNTYiLCAiIikK
ICAgIE1HID0gR0MuZ2V0KCJtYV9ndWlfdGhheSIpIG9yIHt9CgogICAgZGVmIHNvX21hKGtob2EsIGdpYV90cmkpOgogICAgICAg
IHJldHVybiAoImto4bubcCIgaWYgTUdba2hvYV0gPT0gZ2lhX3RyaSBlbHNlICJLSMOBQyIpIGlmIE1HLmdldChraG9hKSBlbHNl
ICLigJMiCgogICAgdWkuc2VjdGlvbigiQ8OhYyBtw6MgxJHhu5FpIGNoaeG6v3UiLAogICAgICAgICAgICAgICAiVMOtbmggdOG7
qyBi4bqjbiBzYW8gbmjhuq10IGvDvSB0aGkgdGjhuq10IMSRw6MgxJHGsGEgbMOqbiBtw6F5IGNo4bunIHdlYi4gQ+G7mXQgY3Xh
u5FpIHNvIHbhu5tpIG3DoyBuaMOzbSDEkcOjIGdoaSBs4bqhaSBzYXUgYnXhu5VpIHRoaS4gIgogICAgICAgICAgICAgICArIChm
IkPDoWMgbcOjIMSRw6MgxJHGsOG7o2MgbMawdSBnaeG7ryDEkeG7mWMgbOG6rXAgdOG7qyB7R0NbJ25nYXlfZ3VpX21hJ119LiIg
aWYgR0MuZ2V0KCJuZ2F5X2d1aV9tYSIpIGVsc2UKICAgICAgICAgICAgICAgICAgIkPDoWMgbcOjIG7DoHkgY2jGsGEgxJHGsOG7
o2MgbMawdSBnaeG7ryDEkeG7mWMgbOG6rXAsIG7Dqm4gaGnhu4duIGNo4buJIGTDuW5nIMSR4buDIGtp4buDbSB0cmEgY8OhYyB0
4buHcCBjw7Mga2jhu5twIG5oYXUgaGF5IGtow7RuZzsga2hpICIKICAgICAgICAgICAgICAgICAgIsSRw6MgxJHGsOG7o2MgbMaw
dSBnaeG7ryDEkeG7mWMgbOG6rXAgdOG7qyB0csaw4bubYywgY2jDum5nIHBow6F0IGhp4buHbiDEkcaw4bujYyBj4bqjIHRyxrDh
u51uZyBo4bujcCBuaOG6rXQga8O9IGLhu4sgdmnhur90IGzhuqFpIHRvw6BuIGLhu5kuIikpCiAgICBzdC5kYXRhZnJhbWUocGQu
RGF0YUZyYW1lKFsKICAgICAgICB7Ik3DoyI6ICJC4bqjbmcga8OqIGtobyDEkeG7gSIsICJHacOhIHRy4buLIjogbWFfYmssICJT
byB24bubaSBtw6MgxJHDoyBnaGkiOiBzb19tYSgiYmFuZ19rZSIsIG1hX2JrKX0sCiAgICAgICAgeyJNw6MiOiAiTmnDqm0gcGhv
bmciLCAiR2nDoSB0cuG7iyI6IG1hX25wLCAiU28gduG7m2kgbcOjIMSRw6MgZ2hpIjogc29fbWEoIm5pZW1fcGhvbmciLCBtYV9u
cCl9LAogICAgICAgIHsiTcOjIjogZiJEw7JuZyBjdeG7kWkgbmjhuq10IGvDvSAoZMOybmcge0VbLTFdLmdldCgnaScpfSkiLCAi
R2nDoSB0cuG7iyI6IG1hX2N1b2ksICJTbyB24bubaSBtw6MgxJHDoyBnaGkiOiBzb19tYSgiZG9uZ19jdW9pIiwgbWFfY3VvaSl9
LAogICAgXSksIGhpZGVfaW5kZXg9VHJ1ZSwgd2lkdGg9InN0cmV0Y2giKQogICAgdWkuc2VjdGlvbigiQ2jhuqF5IHNjcmlwdCBr
aeG7g20gdHJhIMSR4buZYyBs4bqtcCIsCiAgICAgICAgICAgICAgICJraWVtX3RyYV9waG9uZ190aGkucHkgbMOgIHNjcmlwdCBy
acOqbmcgZG8gbmjDs20gdmnhur90LCBjaOG7iSBkw7luZyB0aMawIHZp4buHbiBjaHXhuqluIGPhu6dhIFB5dGhvbiwga2jDtG5n
IGfhu41pIG3DoyB0aGkuICIKICAgICAgICAgICAgICAgIkhhaSDDtCBkxrDhu5tpIGzDoCBtw6MgxJHhu5FpIGNoaeG6v3U6IMSR
4buDIG3hurdjIMSR4buLbmggdGjDrCBkw7luZyBtw6MgbmjDs20gdOG7sSBnaGksIG7Dqm4gY2jhu4kga2nhu4NtIMSRxrDhu6Nj
IGPDoWMgdOG7h3AgY8OzIGto4bubcCBuaGF1ICIKICAgICAgICAgICAgICAgImhheSBraMO0bmc7IGtoaSBraeG7g20gdHJhIHRo
4bqtdCwgZMOhbiBtw6MgxJHDoyDEkcaw4bujYyBsxrB1IGdp4buvIMSR4buZYyBs4bqtcCB04burIHRyxrDhu5tjLiIpCiAgICBh
LCBiID0gc3QuY29sdW1ucygyKQogICAgd2l0aCBhOgogICAgICAgIG5wX25oYXAgPSBzdC50ZXh0X2lucHV0KCJNw6MgbmnDqm0g
cGhvbmcgxJHhu5FpIGNoaeG6v3UiLCB2YWx1ZT1NRy5nZXQoIm5pZW1fcGhvbmciKSBvciBtYV9ucCwga2V5PSJwdF9ucCIpCiAg
ICB3aXRoIGI6CiAgICAgICAgY3VvaV9uaGFwID0gc3QudGV4dF9pbnB1dCgiTcOjIGTDsm5nIGN14buRaSDEkeG7kWkgY2hp4bq/
dSIsIHZhbHVlPU1HLmdldCgiZG9uZ19jdW9pIikgb3IgbWFfY3VvaSwga2V5PSJwdF9jdW9pIikKICAgIGtpZW1fdGVwID0gc3Qu
Y2hlY2tib3goIlTDrW5oIGzhuqFpIG3DoyBixINtIGPDoWMgdOG7h3AgxJHhu4EsIGvhur90IHF14bqjLCBk4buxIMSRb8OhbiB2
w6AgbcO0IGjDrG5oICgtLWtpZW0tdGVwKSIsIHZhbHVlPVRydWUsIGtleT0icHRfdGVwIikKICAgIHRoZW0gPSAoKFsiLS1raWVt
LXRlcCJdIGlmIGtpZW1fdGVwIGVsc2UgW10pICsgKFsiLS1tYS1uaWVtLXBob25nIiwgbnBfbmhhcC5zdHJpcCgpXSBpZiBucF9u
aGFwLnN0cmlwKCkgZWxzZSBbXSkKICAgICAgICAgICAgKyAoWyItLW1hLWN1b2kiLCBjdW9pX25oYXAuc3RyaXAoKV0gaWYgY3Vv
aV9uaGFwLnN0cmlwKCkgZWxzZSBbXSkpCiAgICBzdC5jb2RlKCJweXRob24gIiArICIgIi5qb2luKFtLSUVNX1RSQSwgS0hPXSAr
IHRoZW0pLCBsYW5ndWFnZT0idGV4dCIpCiAgICBpZiBub3Qgb3MucGF0aC5leGlzdHMoS0lFTV9UUkEpOgogICAgICAgIHVpLm5v
dGUoZiJLaMO0bmcgdGjhuqV5IHtLSUVNX1RSQX0uIiwgIndhcm4iKQogICAgZWxpZiBzdC5idXR0b24oIkNo4bqheSBraeG7g20g
dHJhIiwgdHlwZT0icHJpbWFyeSIsIGtleT0icHRfY2hheSIpOgogICAgICAgIHdpdGggc3Quc3Bpbm5lcigixJBhbmcga2nhu4Nt
IHRyYS4uLiIpOgogICAgICAgICAgICBzdC5zZXNzaW9uX3N0YXRlWyJwdF9rcSJdID0gY2hheV9raWVtX3RyYShLSE8sIHRoZW0p
CiAgICBpZiBzdC5zZXNzaW9uX3N0YXRlLmdldCgicHRfa3EiKToKICAgICAgICBfLCBvdXQgPSBzdC5zZXNzaW9uX3N0YXRlWyJw
dF9rcSJdCiAgICAgICAgayA9IGtldF9sdWFuKG91dCkKICAgICAgICBpZiBrIGFuZCBrWzFdID09IDA6CiAgICAgICAgICAgIHVp
LnN0cmlwKFsoIsSQ4bqgVCIsIHN0cihrWzBdKSwgIm3hu6VjIGtp4buDbSB0cmEiLCAib2siKSwgKCJTQUkiLCAiMCIsICIiLCAi
b2siKSwKICAgICAgICAgICAgICAgICAgICAgICgiTMavVSDDnSIsIHN0cihrWzJdKSwgIiIsICJ3YXJuIiBpZiBrWzJdIGVsc2Ug
Im9rIiksICgiS+G6v3QgbHXhuq1uIiwgIktI4buaUCBUT8OATiBC4buYIiwgIiIsICJvayIpXSkKICAgICAgICBlbHNlOgogICAg
ICAgICAgICB1aS5hbGVydF9iYXIoIkPDkyBTQUkgTOG7hkNIOiB4ZW0gY8OhYyBkw7JuZyBbU0FJXSB0cm9uZyBr4bq/dCBxdeG6
oyBiw6puIGTGsOG7m2kiLCBibGluaz1GYWxzZSkKICAgICAgICBzdC5jb2RlKG91dCwgbGFuZ3VhZ2U9InRleHQiKQoKIyAtLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0gdGjhu60gc+G7rWEg
bmjhuq10IGvDvQp3aXRoIHRhYnNbIlRo4butIHPhu61hIG5o4bqtdCBrw70iXToKICAgIHVpLnNlY3Rpb24oIlRo4butIHPhu61h
IG3hu5l0IGNo4buvIHPhu5EgdHJvbmcgbmjhuq10IGvDvSwgdHLDqm4gYuG6o24gc2FvIiwKICAgICAgICAgICAgICAgIlRyYW5n
IGNow6lwIG5o4bqtdCBrw70sIGLhuqNuZyBrw6osIG5pw6ptIHBob25nIHbDoCBnaeG6pXkgY2jhu6luZyBuaOG6rW4gc2FuZyBt
4buZdCB0aMawIG3hu6VjIHThuqFtLCBz4butYSDEkcO6bmcgbeG7mXQgY2jhu68gc+G7kSB0cm9uZyBkw7JuZyDEkcaw4bujYyAi
CiAgICAgICAgICAgICAgICJjaOG7jW4sIHLhu5NpIGNo4bqheSBzY3JpcHQga2nhu4NtIHRyYSB0csOqbiBi4bqjbiBzYW8uIEto
byB0aOG6rXQga2jDtG5nIGLhu4sgZ2hpIGhheSBz4butYTogbcOjIFNIQS0yNTYgY+G7p2Egbmjhuq10IGvDvSBn4buRYyDEkcaw
4bujYyBzbyAiCiAgICAgICAgICAgICAgICJ0csaw4bubYyB2w6Agc2F1LiIpCiAgICBuaGFuID0gW2YiRMOybmcge2UuZ2V0KCdp
Jyl9OiB7ZS5nZXQoJ2xvYWknKX0iCiAgICAgICAgICAgICsgKGYiIGzhuqduIHtlWydub2lfZHVuZyddWydsYW4nXX0iIGlmIGlz
aW5zdGFuY2UoZS5nZXQoIm5vaV9kdW5nIiksIGRpY3QpIGFuZCAibGFuIiBpbiBlWyJub2lfZHVuZyJdIGVsc2UgIiIpIGZvciBl
IGluIEVdCiAgICBtYWNfZGluaCA9IG5leHQoKGsgZm9yIGssIGUgaW4gZW51bWVyYXRlKEUpIGlmIGUuZ2V0KCJsb2FpIikgPT0g
ImtldF9xdWEiKSwgMCkKICAgIGNob24gPSBzdC5zZWxlY3Rib3goIkTDsm5nIHPhur0gc+G7rWEgKGTDsm5nIGvhur90IHF14bqj
IHRow6wgdMSDbmcgxJFp4buDbSBNYWNyby1GMSwgZMOybmcga2jDoWMgdGjDrCDEkeG7lWkgbeG7mXQgY2jhu68gc+G7kSkiLCBs
aXN0KHJhbmdlKGxlbihFKSkpLCBpbmRleD1tYWNfZGluaCwKICAgICAgICAgICAgICAgICAgICAgICAgZm9ybWF0X2Z1bmM9bGFt
YmRhIGs6IG5oYW5ba10sIGtleT0icHRfZG9uZyIpCiAgICBpZiBzdC5idXR0b24oIlPhu61hIGLhuqNuIHNhbyB2w6Aga2nhu4Nt
IHRyYSIsIGtleT0icHRfcGhhIik6CiAgICAgICAgd2l0aCBvcGVuKE5IQVRfS1ksIGVuY29kaW5nPSJ1dGYtOCIpIGFzIGY6CiAg
ICAgICAgICAgIGRvbmcgPSBbZCBmb3IgZCBpbiBmIGlmIGQuc3RyaXAoKV0KICAgICAgICBtb2ksIHZ0ID0gc3VhX21vdF9jaHVf
c28oZG9uZ1tjaG9uXSkKICAgICAgICBpZiBtb2kgaXMgTm9uZToKICAgICAgICAgICAgc3Quc2Vzc2lvbl9zdGF0ZVsicHRfcGhh
X2txIl0gPSBOb25lCiAgICAgICAgICAgIHVpLm5vdGUoIkTDsm5nIG7DoHkga2jDtG5nIGPDsyBjaOG7ryBz4buRIG7DoG8gxJHh
u4Mgc+G7rWE7IGNo4buNbiBkw7JuZyBraMOhYy4iLCAid2FybiIpCiAgICAgICAgZWxzZToKICAgICAgICAgICAgZ29jX3RydW9j
ID0gc2hhMjU2X3RlcChOSEFUX0tZKQogICAgICAgICAgICB3aXRoIHRlbXBmaWxlLlRlbXBvcmFyeURpcmVjdG9yeShwcmVmaXg9
InRodV9zdWFfbmhhdF9reV8iKSBhcyB0bXA6CiAgICAgICAgICAgICAgICBrMiA9IG9zLnBhdGguam9pbih0bXAsICJ0aGF0IikK
ICAgICAgICAgICAgICAgIG9zLm1ha2VkaXJzKG9zLnBhdGguam9pbihrMiwgImtldF9xdWEiKSkKICAgICAgICAgICAgICAgIGZv
ciB0ZW5fdGVwIGluICgiYmFuZ19rZS5qc29uIiwgIm5pZW1fcGhvbmcuanNvbiIpOgogICAgICAgICAgICAgICAgICAgIGlmIG9z
LnBhdGguZXhpc3RzKG9zLnBhdGguam9pbihLSE8sIHRlbl90ZXApKToKICAgICAgICAgICAgICAgICAgICAgICAgc2h1dGlsLmNv
cHkyKG9zLnBhdGguam9pbihLSE8sIHRlbl90ZXApLCBrMikKICAgICAgICAgICAgICAgIGZvciBnIGluIGdsb2IuZ2xvYihvcy5w
YXRoLmpvaW4oS0hPLCAia2V0X3F1YSIsICJnaWF5X2NodW5nX25oYW5fbGFuXyouanNvbiIpKToKICAgICAgICAgICAgICAgICAg
ICBzaHV0aWwuY29weTIoZywgb3MucGF0aC5qb2luKGsyLCAia2V0X3F1YSIpKQogICAgICAgICAgICAgICAgYmFuX3NhbyA9IGxp
c3QoZG9uZykKICAgICAgICAgICAgICAgIGJhbl9zYW9bY2hvbl0gPSBtb2kKICAgICAgICAgICAgICAgIHdpdGggb3Blbihvcy5w
YXRoLmpvaW4oazIsICJuaGF0X2t5Lmpzb25sIiksICJ3IiwgZW5jb2Rpbmc9InV0Zi04IiwgbmV3bGluZT0iIikgYXMgZjoKICAg
ICAgICAgICAgICAgICAgICBmLndyaXRlbGluZXMoeCBpZiB4LmVuZHN3aXRoKCJcbiIpIGVsc2UgeCArICJcbiIgZm9yIHggaW4g
YmFuX3NhbykKICAgICAgICAgICAgICAgIF8sIG91dCA9IGNoYXlfa2llbV90cmEoazIsIFsiLS1tYS1jdW9pIiwgRVstMV0uZ2V0
KCJtYSIsICIiKV0pCiAgICAgICAgICAgIGdvY19zYXUgPSBzaGEyNTZfdGVwKE5IQVRfS1kpCiAgICAgICAgICAgIHN0LnNlc3Np
b25fc3RhdGVbInB0X3BoYV9rcSJdID0geyJkb25nIjogbmhhbltjaG9uXSwgInRydW9jIjogZG9uZ1tjaG9uXVttYXgoMCwgdnQg
LSA0MCk6IHZ0ICsgMTJdLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICJzYXUiOiBtb2lbbWF4
KDAsIHZ0IC0gNDApOiB2dCArIDEyXSwgIm91dCI6IG91dCwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg
ICAgICAiZ29jX3RydW9jIjogZ29jX3RydW9jLCAiZ29jX3NhdSI6IGdvY19zYXV9CiAgICByID0gc3Quc2Vzc2lvbl9zdGF0ZS5n
ZXQoInB0X3BoYV9rcSIpCiAgICBpZiByOgogICAgICAgIHN0Lm1hcmtkb3duKGYnPGRpdiBjbGFzcz0ia3Ytbm90ZSI+xJDDoyBz
4butYSB0cm9uZyBi4bqjbiBzYW8sIHt1aS5lc2MoclsiZG9uZyJdKX06PGJyPnRyxrDhu5tjOiA8Y29kZT57dWkuZXNjKHJbInRy
dW9jIl0pfTwvY29kZT4nCiAgICAgICAgICAgICAgICAgICAgZic8YnI+c2F1OiA8Y29kZT57dWkuZXNjKHJbInNhdSJdKX08L2Nv
ZGU+PC9kaXY+JywgdW5zYWZlX2FsbG93X2h0bWw9VHJ1ZSkKICAgICAgICBzYWkgPSBbeC5zdHJpcCgpIGZvciB4IGluIHJbIm91
dCJdLnNwbGl0bGluZXMoKSBpZiAiW1NBSV0iIGluIHhdCiAgICAgICAgaWYgc2FpOgogICAgICAgICAgICB1aS5hbGVydF9iYXIo
IlNjcmlwdCBwaMOhdCBoaeG7h246ICIgKyBzYWlbMF0ucmVwbGFjZSgiW1NBSV0iLCAiIikuc3RyaXAoKSwgYmxpbms9RmFsc2Up
CiAgICAgICAgZWxzZToKICAgICAgICAgICAgdWkubm90ZSgiU2NyaXB0IGtow7RuZyBiw6FvIFNBSSB0csOqbiBi4bqjbiBzYW8g
xJHDoyBz4butYS4gQ2jhu6VwIG3DoG4gaMOsbmggZ+G7rWkgbOG6oWkgxJHhu4Mga2nhu4NtIHRyYS4iLCAiYWxlcnQiKQogICAg
ICAgIGdpb25nID0gclsiZ29jX3RydW9jIl0gPT0gclsiZ29jX3NhdSJdCiAgICAgICAgdWkubm90ZShmIk5o4bqtdCBrw70gZ+G7
kWM6IFNIQS0yNTYgdHLGsOG7m2Mge3JbJ2dvY190cnVvYyddWzoxNl194oCmLCBzYXUge3JbJ2dvY19zYXUnXVs6MTZdfeKApiwg
IgogICAgICAgICAgICAgICAgKyAoImtow7RuZyDEkeG7lWkuIiBpZiBnaW9uZyBlbHNlICLEkMODIMSQ4buUSSwgZOG7q25nIGzh
uqFpIHbDoCBraeG7g20gdHJhIG5nYXkuIiksICJvayIgaWYgZ2lvbmcgZWxzZSAiYWxlcnQiKQogICAgICAgIHdpdGggc3QuZXhw
YW5kZXIoIlRvw6BuIGLhu5kga+G6v3QgcXXhuqMgY+G7p2Egc2NyaXB0IHRyw6puIGLhuqNuIHNhbyIpOgogICAgICAgICAgICBz
dC5jb2RlKHJbIm91dCJdLCBsYW5ndWFnZT0idGV4dCIpCiAgICB1aS5ub3RlKCJQaMOpcCB0aOG7rSBuw6B5IGNo4buJIHPhu61h
IG3hu5l0IGTDsm5nIG7Dqm4gbcOzYyB4w61jaCBi4buLIMSR4bupdCB2w6Agc2NyaXB0IHBow6F0IGhp4buHbiBuZ2F5LiBO4bq/
dSB0b8OgbiBi4buZIG5o4bqtdCBrw70gdsOgIGdp4bqleSBjaOG7qW5nICIKICAgICAgICAgICAgIm5o4bqtbiBi4buLIHZp4bq/
dCBs4bqhaSBjaG8ga2jhu5twIG5oYXUsIGNo4buJIMSR4buRaSBjaGnhur91IHbhu5tpIG3DoyBkw7JuZyBjdeG7kWkgxJHDoyDE
kcaw4bujYyBsxrB1IGdp4buvIMSR4buZYyBs4bqtcCB04burIHRyxrDhu5tjIG3hu5tpIHBow6F0IGhp4buHbiAiCiAgICAgICAg
ICAgICLEkcaw4bujYzsgdMOsbmggaHXhu5FuZyBuw6B5IMSRw6MgxJHGsOG7o2MgdGjhu60g4bufIGLGsOG7m2MgdGjhu60gcGjD
oSAodGjhursgQ8OhY2ggdGhpIHbDoCBnaeG7m2kgaOG6oW4pLiIpCgojIC0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLSBjw6FjaCB0aGkgdsOgIGdp4bubaSBo4bqhbgp3aXRoIHRhYnNbIkPD
oWNoIHRoaSB2w6AgZ2nhu5tpIGjhuqFuIl06CiAgICB1aS5zZWN0aW9uKCJRdXkgdHLDrG5oIG3hu5l0IGzhuqduIHRoaSIsICJO
xINtIGLGsOG7m2MsIGzhurdwIGzhuqFpIGNobyB04burbmcgbOG6p24gdGhpOyBt4buNaSBixrDhu5tjIMSR4buBdSDEkcaw4buj
YyBnaGkgdsOgbyBuaOG6rXQga8O9IG3Ds2MgeMOtY2guIikKICAgIHN0Lm1hcmtkb3duKAogICAgICAgICIxLiAqKkNhbSBr4bq/
dC4qKiBNb2R1bGUgc2luaCBz4buRIGLDrSBt4bqtdCByIHbDoCBjw7RuZyBi4buRIG3DoyBjYW0ga+G6v3QgYyA9IFNIQS0yNTYo
cikgdHLGsOG7m2Mga2hpIGPDsyBjaHXhu5dpIGLhu5FjIMSR4buBLlxuIgogICAgICAgICIyLiAqKkLDoW8gdHLGsOG7m2MuKiog
U+G7kSB0aOG7qSB04buxIGzhuqduIHRoaSwgbcOjIGNhbSBr4bq/dCB2w6AgcGjDunQgTklTVCBz4bq9IGTDuW5nIMSRxrDhu6Nj
IGfhu61pIMSRaSBi4bqxbmcgdGluIG5o4bqvbiBjw7MgZ2hpIGdp4budLCB0csaw4bubYyAiCiAgICAgICAgInBow7p0IE5JU1Qg
a2hv4bqjbmcgM+KAkzUgcGjDunQuXG4iCiAgICAgICAgIjMuICoqU+G7kSBuZ+G6q3Ugbmhpw6puIGPDtG5nIGtoYWkuKiogxJDD
um5nIHBow7p0IMSRw6MgYsOhbywgTklTVCBSYW5kb21uZXNzIEJlYWNvbiBwaMOhdCBt4buZdCBz4buRIG5n4bqrdSBuaGnDqm4g
NTEyIGJpdDsgc+G7kSBuw6B5IGzDoCAiCiAgICAgICAgImNodeG7l2kgYuG7kWMgxJHhu4EuXG4iCiAgICAgICAgIjQuICoqQuG7
kWMgxJHhu4EuKiogSOG6oXQgZ2nhu5FuZyA9IFNIQS0yNTYobcOjIGLhuqNuZyBrw6osIHPhu5EgbOG6p24gdGhpLCBtw6MgbmnD
qm0gcGhvbmcsIHIsIGNodeG7l2kgTklTVCkuIMSQ4buBIMSRxrDhu6NjIGLhu5FjIGzDoCDEkeG7gSB0aOG7qSAiCiAgICAgICAg
Iiho4bqhdCBnaeG7kW5nIG1vZCBuKSArIDEgdHJvbmcgbiDEkeG7gSBjaMawYSBkw7luZyB44bq/cCB0aGVvIHTDqm4sIMSRw7pu
ZyBz4buRIHRo4bupIHThu7EgaW4gdHLDqm4gZ2nhuqV5IGNo4bupbmcgbmjhuq1uICh2w60gZOG7pSB0aOG7qSAxNC8yMCk7ICIK
ICAgICAgICAixJHhu4EgxJHDoyBi4buRYyBraMO0bmcgZMO5bmcgbOG6oWkuXG4iCiAgICAgICAgIjUuICoqQ2jhuqVtIHbDoCBn
aGkgbmjhuq1uLioqIE1vZHVsZSBjaOG6pW0sIGzGsHUgZOG7sSDEkW/DoW4sIGdoaSBuaOG6rXQga8O9IG3Ds2MgeMOtY2ggdsOg
IGluIGdp4bqleSBjaOG7qW5nIG5o4bqtbi4iKQogICAgdWkuc2VjdGlvbigiQ8ahIGNo4bq/IGLhuqNvIMSR4bqjbSIpCiAgICBz
dC5tYXJrZG93bigKICAgICAgICAiLSBNw6MgY2FtIGvhur90IMSRxrDhu6NjIGPDtG5nIGLhu5EgdHLGsOG7m2Mga2hpIGPDsyBz
4buRIE5JU1QsIG7Dqm4gbW9kdWxlIGtow7RuZyDEkeG7lWkgxJHGsOG7o2Mgc+G7kSBiw60gbeG6rXQgciBzYXUga2hpIGJp4bq/
dCBjaHXhu5dpIGLhu5FjIMSR4buBLlxuIgogICAgICAgICItIENodeG7l2kgYuG7kWMgxJHhu4EgZG8gTklTVCBwaMOhdCBjw7Ru
ZyBraGFpIHbDoG8gcGjDunQgxJHDoyBiw6FvIHRyxrDhu5tjLCBuw6puIGtow7RuZyBiw6puIG7DoG8gY2jhu41uIMSRxrDhu6Nj
IGNodeG7l2kgbsOgeS5cbiIKICAgICAgICAiLSBN4buXaSBkw7JuZyBuaOG6rXQga8O9IGNo4bupYSBtw6MgYsSDbSBj4bunYSBk
w7JuZyB0csaw4bubYzsgc+G7rWEgcmnDqm5nIG3hu5l0IGTDsm5nIHPhur0gbMOgbSDEkeG7qXQgbcOzYyB4w61jaCB2w6AgYuG7
iyBzY3JpcHQga2nhu4NtIHRyYSBwaMOhdCAiCiAgICAgICAgImhp4buHbiAodGjhursgVGjhu60gc+G7rWEgbmjhuq10IGvDvSku
IikKICAgIGlmIEdDLmdldCgic2FpX2xlY2giKToKICAgICAgICB1aS5zZWN0aW9uKCJTYWkgbOG7h2NoIHNvIHbhu5tpIGvhur8g
aG/huqFjaCIpCiAgICAgICAgc3QubWFya2Rvd24oIlxuIi5qb2luKCItICIgKyBzdHIoeCkgZm9yIHggaW4gR0NbInNhaV9sZWNo
Il0pKQogICAgdWkuc2VjdGlvbigiR2nhu5tpIGjhuqFuIikKICAgIHN0Lm1hcmtkb3duKAogICAgICAgICItIEPDoWMgbOG6p24g
dGhpIGtow7RuZyBwaOG6o2kgY8OhYyB04bqtcCB0ZXN0IMSR4buZYyBs4bqtcDogMjAgxJHhu4EgxJHhu4F1IHRy4buZbiB04bur
IGPDuW5nIDMxIHThu4dwIG5ndeG7k24uXG4iCiAgICAgICAgIi0gRG9TIGNo4buJIGPDsyA0IHThu4dwIG3hu5tpLCB0cm9uZyDE
kcOzIG3hu5l0IHThu4dwIGNoaeG6v20gMzklIHPhu5EgZMOybmcsIG7Dqm4gcmVjYWxsIERvUyBjaMawYSDEkeG7pyDEkeG7gyBr
4bq/dCBsdeG6rW4gY2hvIGzGsHUgbMaw4bujbmcgRG9TICIKICAgICAgICAibsOzaSBjaHVuZy5cbiIKICAgICAgICAiLSBCZW5p
Z24gbOG6pXkgdOG7qyBjw7luZyB04buHcCB24bubaSB0ZXN0IGN14buRaSwgbsOqbiB04buJIGzhu4cgYsOhbyDEkeG7mW5nIGdp
4bqjIGNoxrBhIMSRxrDhu6NjIMSRbyB0csOqbiB04buHcCBt4bubaS5cbiIKICAgICAgICAiLSBNw6MgYuG6o25nIGvDqiB2w6Ag
bcOjIG5pw6ptIHBob25nIGNoxrBhIMSRxrDhu6NjIGzGsHUgZ2nhu68gxJHhu5ljIGzhuq1wIHRyxrDhu5tjIGzhuqduIHRoaSDE
keG6p3UsIG7Dqm4gduG7gSBuZ3V5w6puIHThuq9jIHbhuqtuIGPDsyB0aOG7gyB0aOG7rSBuaGnhu4F1ICIKICAgICAgICAiYuG6
o24gbmnDqm0gcGhvbmcgxJHhu4MgY2jhu41uIGTDo3kgxJHhu4EuIFBow6lwIHRo4butIHRyw6puIGThu68gbGnhu4d1IGdp4bqj
IChjw7luZyBtw6MgY2FtIGvhur90LCBjw7luZyBz4buRIE5JU1QsIDQgYuG6o24gbmnDqm0gcGhvbmcgY2hvIDQgIgogICAgICAg
ICJkw6N5IMSR4buBIGtow6FjIG5oYXUsIMSR4buBdSDEkcaw4bujYyBzY3JpcHQgYsOhbyBraOG7m3ApIGNobyB0aOG6pXkgdmnh
u4djIG7DoHkgbMOgbSDEkcaw4bujYzsgbOG7o2kgdOG7kWkgxJFhIMaw4bubYyBraG/huqNuZyArMCwwMDIgTWFjcm8tRjEgdsOs
ICIKICAgICAgICAiMjAgxJHhu4EgZ+G6p24gbmjGsCBnaeG7kW5nIG5oYXUuXG4iCiAgICAgICAgIi0gTcOjIGTDsm5nIGN14buR
aSBuaOG6rXQga8O9IGNoxrBhIMSRxrDhu6NjIGzGsHUgZ2nhu68gxJHhu5ljIGzhuq1wLCBuw6puIHbhu4Egbmd1ecOqbiB04bqv
YyB0b8OgbiBi4buZIG5o4bqtdCBrw70gduG6q24gY8OzIHRo4buDIGLhu4sgdmnhur90IGzhuqFpIGNobyAiCiAgICAgICAgIm5o
4bqldCBxdcOhbiBtw6Agc2NyaXB0IGtow7RuZyBwaMOhdCBoaeG7h247IGPDoWMgbcOjIOG7nyB0aOG6uyBLaeG7g20gdHJhIMSR
4buZYyBs4bqtcCBjaOG6t24gxJHGsOG7o2Mgdmnhu4djIG7DoHkga2hpIMSRw6MgxJHGsOG7o2MgbMawdSBnaeG7ryDEkeG7mWMg
bOG6rXAuXG4iCiAgICAgICAgIi0gQ8OhYyBs4bqnbiB0aGkgdGjhuq10IGNo4bqheSBi4bqxbmcgZMOybmcgbOG7h25oIHRyw6pu
IG3DoXkgY+G7p2EgbmjDs207IHRyYW5nIG7DoHkgY2jhu4kgaGnhu4NuIHRo4buLIHbDoCBraeG7g20gdHJhIGvhur90IHF14bqj
LiBUaGkgdGjhu60gIgogICAgICAgICJ0csOqbiB3ZWIg4bufIHRyYW5nIFBow7JuZyB0aGk6IHThu7EgdGhpIChraG8gxJHhu4Eg
ZGnhu4VuIHThuq1wLCBraMO0bmcgdMOtbmggdsOgbyBr4bq/dCBxdeG6oyB0aGkgdGjhuq10KS4iKQogICAgdHAgPSBzb3J0ZWQo
Z2xvYi5nbG9iKG9zLnBhdGguam9pbihQVCwgInRodV9waGEiLCAia2V0X3F1YV90aHVfcGhhXyoudHh0IikpKQogICAgaWYgdHA6
CiAgICAgICAgd2l0aCBzdC5leHBhbmRlcihmIkvhur90IHF14bqjIHRo4butIHBow6EgdHLDqm4gYuG6o24gc2FvIGtobyBkaeG7
hW4gdOG6rXAgKHtvcy5wYXRoLmJhc2VuYW1lKHRwWy0xXSl9KSIpOgogICAgICAgICAgICAjIFThu4dwIGRvIHRodV9waGFfZGll
bl90YXAucHkgZ2hpIHRyw6puIFdpbmRvd3MgY8OzIGPhuqMgXHJcclxuICh0aMOgbmggbeG7mXQgZMOybmcgdHLhu5FuZyBzYXUg
beG7l2kgZMOybmcpOiBn4buZcCB24buBIFxuIHRyxrDhu5tjIGtoaSBoaeG7h24uCiAgICAgICAgICAgIHdpdGggb3Blbih0cFst
MV0sIGVuY29kaW5nPSJ1dGYtOCIsIGVycm9ycz0icmVwbGFjZSIsIG5ld2xpbmU9IiIpIGFzIGY6CiAgICAgICAgICAgICAgICBz
dC5jb2RlKHJlLnN1YihyIlxyK1xuPyIsICJcbiIsIGYucmVhZCgpKSwgbGFuZ3VhZ2U9InRleHQiKQo=
"""


def thay_trang7_web(g, demo):
    duong = "trang/7_Phong_thi_kin.py"
    mo_ta = ("thay cả trang bằng bản web 25/11: không nhắc kênh nhắn tin, thầy hay người ngoài nhóm; "
             "thẻ Cách thi và giới hạn viết lại; giấy chứng nhận hiển thị viết gọn câu hướng dẫn gửi mã, tệp gốc không đổi")
    nguon, dich = J(demo, "trang", "7_Phong_thi_kin.py"), J(g.ra, "trang", "7_Phong_thi_kin.py")
    if not (os.path.exists(nguon) and os.path.exists(dich)):
        g.va.append({"tep": duong, "ket_qua": "không có tệp, bỏ qua", "mo_ta": mo_ta})
        return
    b = open(nguon, "rb").read()
    if b.startswith(b"\xef\xbb\xbf"):
        b = b[3:]
    if hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest() != TRANG7_GOC:
        g.va.append({"tep": duong, "ket_qua": "KHÔNG thay: trang 7 trên máy khác bản cài 23/11 (chỉ vá từng câu như trên)",
                     "mo_ta": mo_ta})
        return
    import base64
    moi = base64.b64decode("".join(TRANG7_WEB.split()))
    if b"\r\n" in open(dich, "rb").read():
        moi = moi.replace(b"\n", b"\r\n")
    with open(dich, "wb") as f:
        f.write(moi)
    g.va.append({"tep": duong, "ket_qua": "đã vá", "mo_ta": mo_ta})


def va_gateway(g):
    p = J(g.ra, "gateway_cli.py")
    if not os.path.exists(p):
        return
    with open(p, encoding="utf-8") as f:
        s = f.read()
    moi = re.sub(r'D \+ (r|rf|fr)"\\([^"]+)"', lambda m: f'os.path.join(D, {"f" if "f" in m.group(1) else ""}"{m.group(2)}")', s)
    n = s.count('D + r') - moi.count('D + r')
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(moi)
    g.va.append({"tep": "gateway_cli.py", "ket_qua": f"đã vá {n} đường dẫn", "mo_ta": "đường dẫn kiểu Windows (D + r\"\\...\") "
                 "đổi thành os.path.join để chạy được trên Linux"})


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Gom demo để đưa lên web")
    ap.add_argument("--demo", default=r"D:\doan\demo_giao_dien")
    ap.add_argument("--doan", default=r"D:\doan")
    ap.add_argument("--ra", default=r"D:\doan\demo_web")
    a = ap.parse_args()
    demo, doan, ra = (os.path.abspath(x) for x in (a.demo, a.doan, a.ra))
    if not os.path.exists(J(demo, "app_dashboard.py")):
        sys.exit(f"DỪNG: {demo} không có app_dashboard.py")
    print("Python đang dùng:", sys.executable)
    if "venv" not in sys.executable.lower():
        print("  LƯU Ý: không thấy chữ venv trong đường dẫn: nên chạy trong terminal có (venv_thu) để requirements.txt "
              "lấy đúng phiên bản gói của demo.")
    co_git = os.path.isdir(J(ra, ".git"))
    khac = [t for t in os.listdir(ra) if t != ".git"] if os.path.isdir(ra) else []
    if khac:
        ban_gom_do_dang = co_git and ("du_lieu" in khac or "requirements_may_windows.txt" in khac)
        if DANH_DAU not in khac and not ban_gom_do_dang:
            sys.exit(f"DỪNG: {ra} đã có tệp khác (không phải bản gom). Chọn thư mục ra khác (--ra) hoặc xóa thư mục đó.")
        khac.sort(key=lambda t: t == DANH_DAU)   # xóa dấu bản gom sau cùng: hỏng giữa chừng thì chạy lại vẫn nhận ra
        try:
            for t in khac:                    # gom lại: xóa bản cũ nhưng giữ .git (kho GitHub Desktop)
                _xoa(J(ra, t))
        except OSError as e:
            sys.exit(f"DỪNG: không xóa được {getattr(e, 'filename', None) or e} ({e.strerror or e}).\n"
                     "  Tệp đang bị một chương trình khác giữ: demo hoặc Gateway còn chạy, GitHub Desktop đang mở tệp,\n"
                     "  hoặc cửa sổ xem tệp. Tắt chương trình đó rồi chạy lại đúng lệnh này; phần còn lại của bản cũ sẽ được xóa tiếp.")
        print(f"Gom lại vào {ra} (xóa bản gom cũ, giữ nguyên {'.git' if co_git else 'không có .git'}).")
    elif co_git:
        print(f"Gom vào kho Git trống {ra} (đã clone bằng GitHub Desktop).")
    os.makedirs(ra, exist_ok=True)
    g = Gom(ra)
    print("1) Mã demo")
    chep_demo(g, demo)
    print("2) processed")
    P = J(doan, "processed")
    try:
        with open(J(P, "test_results.json"), encoding="utf-8") as f:
            main_mh = json.load(f).get("main_model", "HGB_B")
    except Exception:
        main_mh = "HGB_B"
    if os.path.isdir(P):
        for t in sorted(os.listdir(P)):
            p = J(P, t)
            if os.path.isdir(p):
                g.bo_qua(p, "thư mục con, các trang không đọc")
            elif khop(t, ("gateway_log_*_live.jsonl", "gateway_summary_*_live.json")):
                g.bo_qua(p, "phiên 'chạy từ ứng dụng' ghi trên máy nhóm: không đưa lên, để trên web nhãn này chỉ là "
                            "phiên chạy trên máy chủ web")
            elif khop(t, PROCESSED_DUOI) and not khop(t, BO_DEMO):
                g.tep(p, f"du_lieu/processed/{t}")
            elif t in ("test.parquet", f"model_{main_mh}.joblib"):
                g.tep(p, f"du_lieu/processed/{t}")
            elif t == "train.parquet":
                pass
            else:
                g.bo_qua(p, "các trang demo không đọc tệp này")
        tr = J(P, "train.parquet")
        if os.path.exists(tr):
            try:
                import pandas as pd
                with open(J(P, "selected_features.json"), encoding="utf-8") as f:
                    feats = json.load(f)["selected"]
                df = pd.read_parquet(tr, columns=feats)
                bg = df.sample(n=min(5000, len(df)), random_state=42)
                d = J(ra, "du_lieu", "processed", "train.parquet")
                bg.to_parquet(d, index=False)
                g.chep.append({"tep": "du_lieu/processed/train.parquet", "byte": os.path.getsize(d), "sha256": sha(d),
                               "ghi_chu": f"RÚT GỌN: đúng {len(bg)} dòng nền LIME (df.sample(n=5000, random_state=42) "
                                          f"trên train {len(df):,} dòng); tập điểm giống bản đầy đủ"})
            except Exception as e:
                g.bo_qua(tr, f"không rút gọn được ({type(e).__name__}): LIME trên web sẽ báo thiếu train.parquet")
    else:
        g.bo_qua(P, "không có thư mục processed")
    print("3) test_moi, tach_file")
    for t in TEST_MOI:
        g.tep(J(doan, "test_moi", t), f"du_lieu/test_moi/{t}")
    for t in TACH_FILE:
        g.tep(J(doan, "tach_file", t), f"du_lieu/tach_file/{t}")
    try:
        with open(J(doan, "tach_file", "config_lock.json"), encoding="utf-8") as f:
            lock = json.load(f)
        for ten, m in lock.get("models", {}).items():
            duoi = m["file"].replace("\\", "/").split("/tach_file/")[-1]
            g.tep(J(doan, "tach_file", *duoi.split("/")), f"du_lieu/tach_file/{duoi}", f"mô hình {ten} đã khóa (để trang Kết quả cuối tính lại mã)")
    except Exception as e:
        g.bo_qua(J(doan, "tach_file", "config_lock.json"), f"không đọc được ({type(e).__name__})")
    print("4) phong_thi (kết quả thi thật 19/11)")
    PT = J(doan, "phong_thi")
    if os.path.isdir(PT):
        for t in sorted(os.listdir(PT)):
            p = J(PT, t)
            if os.path.isfile(p) and khop(t, ("*.py", "*.json", "*.md", "*.txt")) and not khop(t, BO_DEMO):
                g.tep(p, f"du_lieu/phong_thi/{t}")
        for sub in ("nist", "thu_pha", "phan_tich"):
            for goc, _, tep in os.walk(J(PT, sub)):
                for t in tep:
                    if not khop(t, BO_DEMO):
                        p = J(goc, t)
                        g.tep(p, "du_lieu/phong_thi/" + os.path.relpath(p, PT).replace(os.sep, "/"))
        for kho in ("that", "dien_tap"):
            K = J(PT, kho)
            if not os.path.isdir(K):
                continue
            for t in sorted(os.listdir(K)):
                p = J(K, t)
                if os.path.isfile(p) and not khop(t, BO_DEMO):
                    g.tep(p, f"du_lieu/phong_thi/{kho}/{t}")
            for goc, _, tep in os.walk(J(K, "ket_qua")):
                for t in tep:
                    p = J(goc, t)
                    g.tep(p, f"du_lieu/phong_thi/{kho}/" + os.path.relpath(p, K).replace(os.sep, "/"))
            g.bo_qua(J(K, "bi_mat"), "không chép số bí mật (đã công bố trong nhật ký, nhưng không cần cho web)")
            if kho == "that":
                da_boc = []
                with open(J(K, "nhat_ky.jsonl"), encoding="utf-8") as f:
                    for dong in f:
                        if dong.strip():
                            e = json.loads(dong)
                            if e.get("loai") == "boc_de":
                                da_boc.append(e["noi_dung"]["de"])
                with open(J(K, "bang_ke.json"), encoding="utf-8") as f:
                    bk = json.load(f)
                chep_de = []
                for d in bk["de"]:
                    if d["ten"] in da_boc:
                        if g.tep(J(K, *d["tep"].split("/")), f"du_lieu/phong_thi/that/{d['tep']}", "đề ĐÃ THI ngày 19/11"):
                            chep_de.append(d["ten"])
                con = sorted(d["ten"] for d in bk["de"] if d["ten"] not in da_boc)
                g.bo_qua(J(K, "de"), f"{len(con)} đề còn niêm phong ({', '.join(con)}): KHÔNG đọc, KHÔNG chép")
                os.makedirs(J(PT, "phan_tich"), exist_ok=True)
                with open(J(PT, "phan_tich", "nhat_ky_doc_kho.txt"), "a", encoding="utf-8") as f:
                    f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | máy {platform.node()} | người dùng "
                            f"{getpass.getuser()} | gom_demo_len_web.py | chép (không mở nội dung) {len(chep_de)} đề đã thi: "
                            f"{', '.join(chep_de)} | mục đích: đưa lên web để trang Phòng thi kín tính lại mã băm; "
                            f"{len(con)} đề còn niêm phong không đọc\n")
            else:
                g.bo_qua(J(K, "de"), "đề diễn tập không cần cho trang web")
    else:
        g.bo_qua(PT, "không có thư mục phong_thi")
    print("5) Vá để chạy trên Linux, requirements, .gitignore, .gitattributes")
    va_tep(g, "app_dashboard.py", "import streamlit as st\n", "import streamlit as st\n" + KHOI_ENV, "trỏ XAIIDS_* vào du_lieu/")
    va_gateway(g)
    # Bản web không ghi "Nhóm 01" và ghi "Chuyên đề tốt nghiệp" thay cho "Đồ án tốt nghiệp" (Linh chọn 24/11);
    # demo trên máy giữ nguyên. phong.json đã niêm phong thì không sửa.
    va_tep(g, "ui_common.py", 'content:"XAI-IDS IoT · Nhóm 01"', 'content:"XAI-IDS IoT"',
           "bỏ chữ Nhóm 01 ở đầu thanh trái")
    va_tep(g, "ui_common.py",
           '<span class="av">N01</span><span><div class="t">Nhóm 01</div><div class="s">Đồ án tốt nghiệp</div></span>',
           '<span><div class="t">Chuyên đề tốt nghiệp</div></span>',
           "góc phải trên: bỏ ô N01 và chữ Nhóm 01, ghi Chuyên đề tốt nghiệp")
    va_tep(g, "ui_common.py", '"Đồ án tốt nghiệp, nhóm 01. Dữ liệu CICIoT2023.', '"Chuyên đề tốt nghiệp. Dữ liệu CICIoT2023.',
           "chú thích cuối thanh trái: bỏ nhóm 01, ghi Chuyên đề tốt nghiệp")
    va_tep(g, "ui_common.py", 'Mọi số đo lấy trên máy cá nhân, "',
           'Số đo có sẵn (phiên đã ghi, bảng kết quả) lấy trên máy cá nhân; chạy trực tiếp trên web thì đo trên máy '
           'chủ web dùng chung, "', "chú thích cuối thanh trái: số đo khi chạy trên web là của máy chủ web")
    # 25/11 tối: thanh đầu trang trong suốt của Streamlit đè lên chuông thông báo (bấm lúc được lúc không).
    va_tep(g, "ui_common.py", '[data-testid="stHeader"]{background:transparent}',
           '[data-testid="stHeader"]{background:transparent;pointer-events:none}\n[data-testid="stHeader"] button,[data-testid="stHeader"] a,[data-testid="stHeader"] [role="button"]{pointer-events:auto}',
           "chuột đi xuyên thanh đầu trang trong suốt, chuông thông báo bấm được")
    va_tep(g, "ui_common.py", '<span class="bp">p = {p:.2f}</span>', '<span class="bp">p = {p:.3f}</span>',
           "chuông cảnh báo: p ghi 3 chữ số (0,595 thay vì 0,60) cho khớp ngưỡng dưới 0,6")
    va_tep(g, "trang/0_Tong_quan_SOC.py", 'Độ trễ là thời gian suy luận trên PC, "',
           'Độ trễ là thời gian suy luận trên máy chạy gateway (phiên ghi sẵn: PC của nhóm; chạy trên web: máy chủ web '
           'dùng chung), "', "giới thiệu trang: độ trễ đo trên máy nào")
    va_tep(g, "trang/1_Giam_sat_gateway.py",
           '    ui.note("Số đo lấy trên máy cá nhân, giới hạn 1 luồng CPU. Không suy ra cho thiết bị biên hay yêu cầu '
           'thời gian thực.")',
           '    ui.note(("Phiên này chạy trên máy chủ web dùng chung (Streamlit Cloud), số đo là của máy chủ đó"\n'
           '             if "_live" in name else "Số đo lấy trên máy cá nhân của nhóm")\n'
           '            + ", giới hạn 1 luồng CPU. Không suy ra cho thiết bị biên hay yêu cầu thời gian thực.")',
           "ghi chú dưới Tài nguyên: nói đúng phiên đo trên máy nào")
    va_tep(g, "trang/1_Giam_sat_gateway.py", 'f"xác suất {row.p:.0%}"', 'f"xác suất {row.p:.1%}"',
           "thẻ cảnh báo: xác suất 1 chữ số thập phân (64.5% thay vì 64%) cho khớp bảng và trang Tổng quan")
    va_tep(g, "trang/1_Giam_sat_gateway.py", '"như khả năng chịu tải ở tốc độ đặt.", "warn")',
           '"như khả năng chịu tải ở tốc độ đặt. Trên bản web, phiên \'chạy từ ứng dụng\' đo trên máy chủ web dùng "\n'
           '                "chung, các phiên còn lại đo trên máy cá nhân của nhóm: không so trực tiếp hai loại với nhau.", "warn")',
           "bảng so sánh phiên: phiên chạy trên web đo trên máy khác")
    # Xác suất của cùng một cảnh báo (vd #999, p = 0,645) đang hiện 64%, 64.5% và 65 ở các chỗ khác nhau do làm tròn khác
    # nhau; bản web ghi thống nhất 1 chữ số thập phân (64.5%).
    va_tep(g, "trang/0_Tong_quan_SOC.py", "{last['pred']} ({last['p']:.0%})", "{last['pred']} ({last['p']:.1%})",
           "ô Phân loại: xác suất 1 chữ số thập phân")
    va_tep(g, "trang/1_Giam_sat_gateway.py",
           'ProgressColumn("Xác suất (%)", min_value=0, max_value=100, format="%.0f")',
           'ProgressColumn("Xác suất (%)", min_value=0, max_value=100, format="%.1f")',
           "bảng cảnh báo: xác suất 1 chữ số thập phân")
    va_tep(g, "trang/4_Gateway_truc_tiep.py", "(xác suất {la['p'] * 100:.0f}%)", "(xác suất {la['p'] * 100:.1f}%)",
           "dòng báo tấn công: xác suất 1 chữ số thập phân")
    # Máy chủ web dùng chung: mỗi lúc chỉ cho chạy một gateway (các phiên không ghi đè nhật ký của nhau, máy chủ miễn phí
    # không hết bộ nhớ: mỗi gateway khoảng 0,5 GB), và mỗi người xem có thư mục tải file riêng. Trên máy nhóm không đổi.
    va_tep(g, "gw_live.py", "QMAX = 50   # phải bằng QMAX trong gateway_cli.py\n",
           "QMAX = 50   # phải bằng QMAX trong gateway_cli.py\n" + GW_KHOA, "bản web: khóa một gateway mỗi lúc")
    va_tep(g, "gw_live.py",
           "def start(cli_path, data_dir, rate, n, extra_ms, input_path=None, out_dir=None):\n    env = dict(os.environ)\n",
           "def start(cli_path, data_dir, rate, n, extra_ms, input_path=None, out_dir=None):\n"
           "    _ban = ban_khac(data_dir)\n    if _ban:\n        raise RuntimeError(_ban)\n    env = dict(os.environ)\n",
           "bản web: không khởi động khi gateway khác đang chạy")
    va_tep(g, "gw_live.py",
           "cwd=os.path.dirname(cli_path), env=env, stdout=out, stderr=subprocess.STDOUT)\n    return p, out, out_path\n",
           "cwd=os.path.dirname(cli_path), env=env, stdout=out, stderr=subprocess.STDOUT)\n"
           "    _ghi_khoa(data_dir, p.pid, rate, n)\n    return p, out, out_path\n",
           "bản web: ghi khóa khi gateway bắt đầu")
    va_tep(g, "trang/4_Gateway_truc_tiep.py", "if go and not running and mode_file:\n",
           'if go and not running and hasattr(gw, "ban_khac"):   # (gom_demo_len_web) bản web: gateway khác đang chạy\n'
           "    _ban = gw.ban_khac(ui.DATA_DIR)\n    if _ban:\n        ui.note(_ban, \"warn\")\n        go = False\n"
           "if go and not running and mode_file:\n", "kiểm tra gateway khác trước khi xóa nhật ký cũ")
    va_tep(g, "trang/4_Gateway_truc_tiep.py",
           'UP_DIR = os.path.join(tempfile.gettempdir(), "xaiids_gateway_file")   # nhật ký của phiên file ghi ở đây, không vào thư mục dữ liệu\n',
           'UP_DIR = os.path.join(tempfile.gettempdir(), "xaiids_gateway_file")   # nhật ký của phiên file ghi ở đây, không vào thư mục dữ liệu\n'
           'if os.environ.get("XAIIDS_WEB") == "1":   # (gom_demo_len_web) bản web: mỗi người xem một thư mục riêng\n'
           '    UP_DIR = os.path.join(UP_DIR, st.session_state.setdefault("_ma_phien_gw", os.urandom(6).hex()))\n',
           "thư mục file tải lên riêng cho từng người xem")
    va_tep(g, "trang/0_Tong_quan_SOC.py",
           '    rate, n = int(st.session_state.get("lv_rate", 10)), int(st.session_state.get("lv_n", 1000))\n'
           '    lg, sm = gw.log_names(rate, 0)\n',
           '    rate, n = int(st.session_state.get("lv_rate", 10)), int(st.session_state.get("lv_n", 1000))\n'
           '    _ban = gw.ban_khac(ui.DATA_DIR) if hasattr(gw, "ban_khac") else None   # (gom_demo_len_web) bản web\n'
           '    if _ban:\n        st.session_state["lv_loi"] = _ban\n        return\n'
           '    lg, sm = gw.log_names(rate, 0)\n', "kiểm tra gateway khác trước khi xóa nhật ký cũ")
    va_tep(g, "trang/7_Phong_thi_kin.py", "Kết quả chính thức của đồ án vẫn là", "Kết quả chính thức của chuyên đề vẫn là",
           "ghi chuyên đề thay cho đồ án")
    va_tep(g, "trang/6_Ket_qua_cuoi.py", 'LOCK_DIR = os.environ.get("XAIIDS_LOCK", r"D:\\doan\\tach_file")\n',
           'LOCK_DIR = os.environ.get("XAIIDS_LOCK", r"D:\\doan\\tach_file")\n' + HAM_TIM,
           "thêm hàm tìm tệp mô hình trong LOCK_DIR")
    va_tep(g, "trang/6_Ket_qua_cuoi.py", '(LOCK.get("models", {}).get("HGB_B", {}) or {}).get("file", "")',
           '_tim_tep((LOCK.get("models", {}).get("HGB_B", {}) or {}).get("file", ""))', "đường dẫn mô hình HGB_B")
    va_tep(g, "trang/6_Ket_qua_cuoi.py", '(LOCK.get("models", {}).get("cw_sqrt", {}) or {}).get("file", "")',
           '_tim_tep((LOCK.get("models", {}).get("cw_sqrt", {}) or {}).get("file", ""))', "đường dẫn mô hình cw_sqrt")
    # 25/11 (soát các trang trên web): "máy này" với người xem web là máy của họ, nên ghi rõ số đo ở đâu.
    va_tep(g, "trang/2_Ket_qua_mo_hinh.py", '"Độ trễ đo 1 luồng trên máy này, không suy ra cho thiết bị khác. "',
           '"Độ trễ đo 1 luồng trên máy cá nhân của nhóm (không phải máy chủ web), không suy ra cho thiết bị khác. "',
           "độ trễ trong bảng đo trên máy nhóm")
    va_tep(g, "trang/2_Ket_qua_mo_hinh.py", "st.dataframe(pcd.style.format(precision=4))",
           'st.dataframe(pcd.rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1", "support": "Số dòng", '
           '"recall_ci95": "Recall (CI 95%)"}).style.format(precision=4))',
           "tên cột bảng từng lớp viết hoa, tiếng Việt")
    va_tep(g, "trang/2_Ket_qua_mo_hinh.py",
           "st.dataframe(pd.DataFrame(tc, columns=cols) if cols else pd.DataFrame(tc), hide_index=True)",
           "st.dataframe(pd.DataFrame(tc, columns=cols) if cols else pd.DataFrame(tc), hide_index=True,\n"
           "                     column_config={c: st.column_config.NumberColumn(format=\"%.2f\") "
           "for c in (\"% lớp thật\", \"% tổng lỗi\") if cols and c in cols})",
           "cột phần trăm ở bảng cặp nhầm ghi 2 chữ số thập phân")
    # 25/11 tối: các trang 1-4 ghi số kiểu 0.7026 / 307,781 (bảng, biểu đồ đều vậy), nên câu chữ trên các trang này
    # theo cùng một kiểu; trước có câu lẫn hai kiểu ("dưới 0,5: BruteForce (0.226)"). Trang 6-8 vẫn ghi kiểu Việt Nam.
    va_tep(g, "trang/2_Ket_qua_mo_hinh.py", 'ui.note("Lớp có recall dưới 0,5: "', 'ui.note("Lớp có recall dưới 0.5: "',
           "câu lớp có recall thấp ghi số cùng một kiểu")
    va_tep(g, "trang/2_Ket_qua_mo_hinh.py",
           'ui.note("Cột Dung lượng ở bảng trên tính 1 MB = 1.000.000 byte, còn các tab khác tính 1 MB = 1.048.576 byte, "',
           'ui.note("Cột Dung lượng ở bảng trên tính 1 MB = 1,000,000 byte, còn các tab khác tính 1 MB = 1,048,576 byte, "',
           "câu đơn vị MB ghi số cùng một kiểu")
    va_tep(g, "trang/2_Ket_qua_mo_hinh.py", 'f"Đo trên 1.000 dòng validation, bỏ 50 lần đầu.',
           'f"Đo trên 1,000 dòng validation, bỏ 50 lần đầu.', "câu đo độ trễ 1 luồng ghi số cùng một kiểu")
    va_tep(g, "trang/2_Ket_qua_mo_hinh.py", "ui.note(f\"Huấn luyện trên: {R['trained_on']}. ",
           "ui.note(f\"Huấn luyện trên: {str(R['trained_on']).replace('train only', 'chỉ tập train')"
           ".replace('trên val)', 'trên validation)')}. ",
           "dòng đầu trang viết tiếng Việt (chỉ tập train, validation)")
    va_tep(g, "trang/1_Giam_sat_gateway.py", "Luồng 1.000 dòng có rất ít dòng Benign", "Luồng 1,000 dòng có rất ít dòng Benign",
           "câu luồng 1,000 dòng ghi số cùng một kiểu")
    # Trang 6 (Kết quả cuối) ghi số kiểu Việt Nam ở ô chỉ số và bảng tổng hợp; hai bảng dưới trước ghi 0.2978 trong khi bảng
    # khác cùng trang ghi 0,2978. Chỉ đổi cách hiển thị (Styler), số liệu và thứ tự sắp xếp giữ nguyên.
    va_tep(g, "trang/6_Ket_qua_cuoi.py",
           '        dv[k] = ["–" if pd.isna(x) else f"{x:.4f}" for x in df[k]]\n'
           '    st.dataframe(dv, hide_index=True, width="stretch", column_config={\n'
           '        k: st.column_config.NumberColumn(format="%.4f") for k in ["Precision", "Recall", "Wilson thấp", "Wilson cao", "F1",\n'
           '                                                                  "Recall cw_sqrt", "F1 cw_sqrt"]})\n',
           '        dv[k] = ["–" if pd.isna(x) else vn(float(x)) for x in df[k]]\n'
           '    def _o(k=4):\n'
           '        def f(x):\n'
           '            try:\n'
           '                return "–" if x is None or pd.isna(x) else (nghin(x) if k == 0 else vn(float(x), k))\n'
           '            except (TypeError, ValueError):\n'
           '                return x\n'
           '        return f\n'
           '    _dd = {k: _o() for k in ["Precision", "Recall", "Wilson thấp", "Wilson cao", "F1", "Recall cw_sqrt", "F1 cw_sqrt"]}\n'
           '    _dd["Dòng"] = _o(0)\n'
           '    st.dataframe(dv.style.format(_dd), hide_index=True, width="stretch")\n',
           "bảng theo lớp ghi số kiểu Việt Nam như các bảng khác cùng trang")
    va_tep(g, "trang/6_Ket_qua_cuoi.py",
           '        st.dataframe(v[cot].sort_values(["Lớp", "Recall HGB_B"]), hide_index=True, width="stretch", height=520, column_config={\n'
           '            "Recall HGB_B": st.column_config.NumberColumn(format="%.4f"), "Recall cw_sqrt": st.column_config.NumberColumn(format="%.4f"),\n'
           '            "Tỷ lệ nhầm": st.column_config.NumberColumn(format="%.3f")})\n',
           '        def _o(k=4):\n'
           '            def f(x):\n'
           '                try:\n'
           '                    return "–" if x is None or pd.isna(x) else (nghin(x) if k == 0 else vn(float(x), k))\n'
           '                except (TypeError, ValueError):\n'
           '                    return x\n'
           '            return f\n'
           '        st.dataframe(v[cot].sort_values(["Lớp", "Recall HGB_B"]).style.format(\n'
           '            {"Recall HGB_B": _o(4), "Recall cw_sqrt": _o(4), "Tỷ lệ nhầm": _o(3), "Dòng": _o(0)}),\n'
           '            hide_index=True, width="stretch", height=min(520, 35 * (len(v) + 1) + 3))\n',
           "bảng từng tệp ghi số kiểu Việt Nam; lọc ít tệp thì bảng ngắn lại, không để khoảng trống")
    va_tep(g, "trang/3_Phan_tich_va_dieu_tra.py", '"Đo trên máy này tại thời điểm hiện tại. ',
           '"Đo trên máy chủ web (dùng chung cho mọi người xem) tại thời điểm hiện tại. ',
           "thẻ tài nguyên đo trên máy chủ web")
    va_tep(g, "trang/6_Ket_qua_cuoi.py", '"Tính lại SHA-256 của các tệp ngay trên máy này và so với mã ghi',
           '"Tính lại SHA-256 của các tệp ngay trên máy chủ web (bản sao đã đưa lên) và so với mã ghi',
           "kiểm tra toàn vẹn chạy trên bản sao ở máy chủ web")
    va_tep(g, "trang/7_Phong_thi_kin.py", '"Tính từ nhật ký trên máy này. ',
           '"Tính từ nhật ký thi thật (bản sao đã đưa lên máy chủ web). ',
           "mã tính từ bản sao nhật ký")
    va_tep(g, "trang/7_Phong_thi_kin.py",
           '"- Lệnh thi chạy bằng dòng lệnh trên máy nhóm; trang này chỉ đọc kết quả, không có nút thi.")',
           '"- Các lần thi thật chạy bằng dòng lệnh trên máy nhóm; trang này chỉ đọc kết quả, không có nút thi. "\n'
           '        "Thi thử trên web ở trang Phòng thi: tự thi (kho đề diễn tập, không tính vào kết quả thi thật).")',
           "chỉ chỗ thi thử trên web")
    # 25/11 (theo yêu cầu của Linh): bỏ câu nhắc ý kiến của thầy ở Giới hạn; thông tin cỡ test đã có ở ghi chú đầu trang.
    va_tep(g, "trang/6_Ket_qua_cuoi.py",
           '(tập chia theo dòng).\\n"\n'
           '        "- Cỡ test (tối đa 50.000 dòng mỗi lớp) do nhóm đề xuất; chưa có ý kiến khác của thầy trước khi chấm.")',
           '(tập chia theo dòng).")', "bỏ câu cỡ test và ý kiến của thầy ở mục Giới hạn")
    va_tep(g, "trang/6_Ket_qua_cuoi.py",
           'for n, k, ph in MUC]), hide_index=True, width="stretch")',
           'for n, k, ph in MUC]), hide_index=True, width="stretch", height=35 * (len(MUC) + 1) + 3)',
           "bảng Chỉ số tổng hợp hiện đủ 11 dòng, không phải cuộn trong bảng")
    va_ghi_chu(g)
    va_thu_pha(g)
    va_tep(g, "du_lieu/phong_thi/kiem_tra_phong_thi.py",
           '"Giới hạn: giờ công bố cam kết và phút NIST phải đối chiếu với tin nhắn người nhận giữ và beacon.nist.gov "',
           '"Giới hạn: giờ công bố cam kết và phút NIST cần đối chiếu với tin báo trước và beacon.nist.gov "',
           "câu giới hạn ở cuối kết quả kiểm tra (không đổi cách kiểm tra)")
    va_tep(g, "du_lieu/phong_thi/kiem_tra_phong_thi.py",
           '"(kiem_tra_nist.py). Không có mã do người ngoài nhóm giữ từ trước thì không phát hiện được nhật ký bị viết lại trọn vẹn.")',
           '"(kiem_tra_nist.py). Nếu không có mã dòng cuối được lưu giữ độc lập từ trước thì không phát hiện được trường hợp "\n'
           '          "nhật ký bị viết lại toàn bộ.")',
           "câu giới hạn ở cuối kết quả kiểm tra, phần 2")
    va_tep(g, "du_lieu/phong_thi/kiem_tra_phong_thi.py", 'nên phải đối chiếu với tin nhắn người nhận giữ"',
           'nên phải đối chiếu với tin báo trước"', "câu về lượt hủy trong kết quả kiểm tra")
    # 25/11 tối: trên web "máy này" là máy chủ chạy script, người xem dễ hiểu nhầm là máy của mình.
    va_tep(g, "du_lieu/phong_thi/kiem_tra_phong_thi.py", 'f" (bản sao trên máy này; niêm phong ghi {mh.get(\'tep\', \'\')})"',
           'f" (bản sao trên máy chạy kiểm tra; niêm phong ghi {mh.get(\'tep\', \'\')})"',
           "dòng kiểm tra mô hình nói rõ bản sao nằm trên máy chạy kiểm tra")
    thay_trang7_web(g, demo)
    if os.path.exists(J(ra, "requirements.txt")):
        shutil.move(J(ra, "requirements.txt"), J(ra, "requirements_may_windows.txt"))
    yc, du_phong = yeu_cau()
    with open(J(ra, "requirements.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(yc)
    with open(J(ra, ".gitignore"), "w", encoding="utf-8", newline="\n") as f:
        f.write(GITIGNORE)
    with open(J(ra, ".gitattributes"), "w", encoding="utf-8", newline="\n") as f:
        f.write(GITATTRIBUTES)
    tong = sum(x["byte"] for x in g.chep)
    lon = [x for x in g.chep if x["byte"] > GIOI_HAN_TRINH_DUYET]
    with open(J(ra, DANH_DAU), "w", encoding="utf-8") as f:
        json.dump({"luc": datetime.datetime.now().isoformat(timespec="seconds"), "may": platform.node(),
                   "tong_byte": tong, "da_chep": g.chep, "bo_qua": g.bo, "va": g.va}, f, ensure_ascii=False, indent=1)
    print(f"\nXONG: chép {len(g.chep)} tệp, tổng {tong / 2**20:.1f} MB vào {ra}")
    for x in g.va:
        print(f"  vá {x['tep']}: {x['ket_qua']} ({x['mo_ta']})")
    print(f"  bỏ qua {len(g.bo)} mục (xem {DANH_DAU}), trong đó:")
    for x in g.bo:
        if "niêm phong" in x["ly_do"] or "100 MB" in x["ly_do"] or "rút gọn" in x["ly_do"]:
            print(f"    - {x['tep']}: {x['ly_do']}")
    if lon:
        print(f"  {len(lon)} tệp trên 25 MB (phải đẩy bằng GitHub Desktop, không tải lên bằng trình duyệt được):")
        for x in lon:
            print(f"    - {x['tep']} ({x['byte'] / 2**20:.1f} MB)")
    print("  requirements.txt cho web:", ", ".join(x for x in yc.splitlines() if x and not x.startswith("#")))
    if du_phong:
        print("  LƯU Ý: không đọc được phiên bản trên máy, dùng bản dự phòng cho:", ", ".join(du_phong))
    print("Bước tiếp: thử bản web trên máy, gõ hai lệnh:  cd " + ra + "   rồi   streamlit run app_dashboard.py")


if __name__ == "__main__":
    main()
