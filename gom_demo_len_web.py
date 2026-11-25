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
VEVOX0NPVC52YWx1ZXMoKSBpZiBjIG5vdCBpbiAoIkzhuqduIiwgIsSQ4buBIikgYW5kIGMgaW4gdi5jb2x1bW5zXQogICAgc3Qu
ZGF0YWZyYW1lKHZbWyJM4bqnbiIsICLEkOG7gSIsICJUw61uaCJdICsgc29dLCBoaWRlX2luZGV4PVRydWUsIHdpZHRoPSJzdHJl
dGNoIiwgaGVpZ2h0PWNhb19iYW5nKGxlbih2KSksCiAgICAgICAgICAgICAgICAgY29sdW1uX2NvbmZpZz17Yzogc3QuY29sdW1u
X2NvbmZpZy5OdW1iZXJDb2x1bW4oZm9ybWF0PSIlLjRmIikgZm9yIGMgaW4gc299KQogICAgaWYgS1Q6CiAgICAgICAgc3QuY2Fw
dGlvbigiKiBLaMO0bmcgdMOtbmggdsOgbyB0cnVuZyBiw6xuaDogIiArICI7ICIuam9pbihmImzhuqduIHtsfSAoe0tUW2xdfSki
IGZvciBsIGluIHNvcnRlZChLVCkpICsgIi4iKQogICAgZ2NuID0gc29ydGVkKGdsb2IuZ2xvYihvcy5wYXRoLmpvaW4oS0hPLCAi
a2V0X3F1YSIsICJnaWF5X2NodW5nX25oYW5fbGFuXyoudHh0IikpKQogICAgaWYgZ2NuOgogICAgICAgIHdpdGggc3QuZXhwYW5k
ZXIoZiJYZW0gZ2nhuqV5IGNo4bupbmcgbmjhuq1uIHThu6tuZyBs4bqnbiAoe2xlbihnY24pfSBnaeG6pXkpIik6CiAgICAgICAg
ICAgIGNob24gPSBzdC5zZWxlY3Rib3goIkzhuqduIHRoaSIsIGdjbiwga2V5PSJwdF9nY24iLAogICAgICAgICAgICAgICAgICAg
ICAgICAgICAgICAgIGZvcm1hdF9mdW5jPWxhbWJkYSBxOiAiTOG6p24gIiArIHN0cihpbnQob3MucGF0aC5iYXNlbmFtZShxKVsy
MDoyM10pKSkKICAgICAgICAgICAgd2l0aCBvcGVuKGNob24sIGVuY29kaW5nPSJ1dGYtOCIsIGVycm9ycz0icmVwbGFjZSIpIGFz
IGY6CiAgICAgICAgICAgICAgICBzdC5jb2RlKGYucmVhZCgpLCBsYW5ndWFnZT0idGV4dCIpCiAgICAgICAgICAgIHN0LmNhcHRp
b24oIkdp4bqleSBjaOG7qW5nIG5o4bqtbiBoaeG7g24gdGjhu4sgbmd1ecOqbiB2xINuIG5oxrAgbMO6YyBpbiBzYXUgbeG7l2kg
bOG6p24gdGhpOyBzY3JpcHQga2nhu4NtIHRyYSDEkeG7kWkgY2hp4bq/dSB04burbmcgZMOybmcgIgogICAgICAgICAgICAgICAg
ICAgICAgICJj4bunYSBnaeG6pXkgduG7m2kgbmjhuq10IGvDvSB2w6AgdOG7h3Aga+G6v3QgcXXhuqMuIikKICAgIHVpLnNlY3Rp
b24oIlThu5VuZyBo4bujcCIsIGYiVHJ1bmcgYsOsbmggwrEgxJHhu5kgbOG7h2NoIGNodeG6qW46IHtsZW4oZDEwKX0gbOG6p24g
xJHDum5nIHF1eSB0csOsbmggdsOgIGPhuqMge25fbGFufSBs4bqnbi4iKQogICAgaGFuZyA9IFtdCiAgICBmb3IgbmhhbiwgYyBp
biBDSElfU086CiAgICAgICAgaWYgYyBpbiBkZi5jb2x1bW5zOgogICAgICAgICAgICBoYW5nLmFwcGVuZCh7IkNo4buJIHPhu5Ei
OiBuaGFuLAogICAgICAgICAgICAgICAgICAgICAgICAgZiJ7bGVuKGQxMCl9IGzhuqduIMSRw7puZyBxdXkgdHLDrG5oIjogZiJ7
dm4oZDEwW2NdLm1lYW4oKSl9IMKxIHt2bihkMTBbY10uc3RkKGRkb2Y9MSkpfSIsCiAgICAgICAgICAgICAgICAgICAgICAgICAi
VGjhuqVwIG5o4bqldCDigJMgY2FvIG5o4bqldCI6IGYie3ZuKGQxMFtjXS5taW4oKSl9IOKAkyB7dm4oZDEwW2NdLm1heCgpKX0i
LAogICAgICAgICAgICAgICAgICAgICAgICAgZiJD4bqjIHtuX2xhbn0gbOG6p24iOiBmInt2bihkZltjXS5tZWFuKCkpfSDCsSB7
dm4oZGZbY10uc3RkKGRkb2Y9MSkpfSJ9KQogICAgc3QuZGF0YWZyYW1lKHBkLkRhdGFGcmFtZShoYW5nKSwgaGlkZV9pbmRleD1U
cnVlLCB3aWR0aD0ic3RyZXRjaCIpCiAgICBpbXBvcnQgYWx0YWlyIGFzIGFsdAogICAgY290X3IgPSBbZiJyZWNhbGxfe2N9IiBm
b3IgYyBpbiBMT1A0IGlmIGYicmVjYWxsX3tjfSIgaW4gZGYuY29sdW1uc10KICAgIGRsID0gZGYubWVsdChpZF92YXJzPVsibGFu
Il0sIHZhbHVlX3ZhcnM9Y290X3IsIHZhcl9uYW1lPSJM4bubcCIsIHZhbHVlX25hbWU9IlJlY2FsbCIpCiAgICBkbFsiTOG7m3Ai
XSA9IGRsWyJM4bubcCJdLnN0ci5yZXBsYWNlKCJyZWNhbGxfIiwgIiIsIHJlZ2V4PUZhbHNlKQogICAgc3QuYWx0YWlyX2NoYXJ0
KAogICAgICAgIGFsdC5DaGFydChkbCkubWFya19saW5lKHBvaW50PVRydWUpLmVuY29kZSgKICAgICAgICAgICAgeD1hbHQuWCgi
bGFuOk8iLCB0aXRsZT0iTOG6p24gdGhpIiwgYXhpcz1hbHQuQXhpcyhsYWJlbEFuZ2xlPTApKSwKICAgICAgICAgICAgeT1hbHQu
WSgiUmVjYWxsOlEiLCBzY2FsZT1hbHQuU2NhbGUoZG9tYWluPVswLCAxXSkpLAogICAgICAgICAgICBjb2xvcj1hbHQuQ29sb3Io
Ikzhu5twOk4iLCBzY2FsZT1hbHQuU2NhbGUoZG9tYWluPUxPUDQsIHJhbmdlPVsiIzlBQTdCNCIsIHVpLlRFQUwsIHVpLkFMRVJU
LCB1aS5PS10pKSwKICAgICAgICAgICAgdG9vbHRpcD1bYWx0LlRvb2x0aXAoImxhbjpPIiwgdGl0bGU9IkzhuqduIiksICJM4bub
cCIsIGFsdC5Ub29sdGlwKCJSZWNhbGw6USIsIGZvcm1hdD0iLjRmIildKS5wcm9wZXJ0aWVzKGhlaWdodD0zMDApLAogICAgICAg
IHdpZHRoPSJzdHJldGNoIikKICAgIHVpLm5vdGUoIkPDoWMgbOG6p24gcuG6pXQgc8OhdCBuaGF1IHbDrCAyMCDEkeG7gSDEkeG7
gXUgdHLhu5luIHThu6sgY8O5bmcgMzEgdOG7h3Agbmd14buTbi4gxJDhu5kgbOG7h2NoIG5o4buPIGNo4buJIHBo4bqjbiDDoW5o
IHZp4buHYyByw7p0IGTDsm5nLCBraMO0bmcgcGjhuqNuIMOhbmggIgogICAgICAgICAgICAia2jDoWMgYmnhu4d0IGdp4buvYSBj
w6FjIHThu4dwLCBuw6puIGPDoWMgbOG6p24gdGhpIGtow7RuZyBwaOG6o2kgY8OhYyB04bqtcCB0ZXN0IMSR4buZYyBs4bqtcC4i
KQoKIyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0gc28g
duG7m2kgZGnhu4VuIHThuq1wCndpdGggdGFic1siU28gduG7m2kgZGnhu4VuIHThuq1wIl06CiAgICBEVEggPSBkb2NfanNvbihv
cy5wYXRoLmpvaW4oUFQsICJkaWVuX3RhcCIsICJ0b25nX2hvcC5qc29uIikpCiAgICB1aS5zZWN0aW9uKCJTbyB24bubaSBkaeG7
hW4gdOG6rXAgdHLDqm4gxJHhu4EgbOG6pXkgdOG7qyB0ZXN0IGN14buRaSIsCiAgICAgICAgICAgICAgICJDw7luZyBtw7QgaMOs
bmgsIGPDuW5nIHNjcmlwdCBjaOG6pW0sIGPDuW5nIGPhu6EgxJHhu4EgKDUuMDAwIGTDsm5nIG3hu5dpIGzhu5twKS4gRGnhu4Vu
IHThuq1wIGTDuW5nIMSR4buBIGNoaWEgdOG7qyBjw6FjIHThu4dwIGPhu6dhIHRlc3QgY3Xhu5FpICIKICAgICAgICAgICAgICAg
Im5nw6B5IDEwLzExOyB0aGkgdGjhuq10IGTDuW5nIHThu4dwIGThu7EgcGjDsm5nIGNoxrBhIHThu6tuZyBkw7luZy4iKQogICAg
aWYgbm90IERUSDoKICAgICAgICB1aS5ub3RlKCJDaMawYSB0aOG6pXkgdG9uZ19ob3AuanNvbiBj4bunYSBraG8gZGnhu4VuIHTh
uq1wLiBDaOG6oXkgJ3B5dGhvbiBwaG9uZ190aGkucHkgdG9uZy1ob3AgLS1raG8gZGllbl90YXAnIHLhu5NpIG3hu58gbOG6oWkg
dHJhbmcuIiwgIndhcm4iKQogICAgZWxzZToKICAgICAgICB0ayA9IERUSC5nZXQoInRob25nX2tlIikgb3Ige30KICAgICAgICBu
X2R0ID0gRFRILmdldCgic29fbGFuIiwgMCkKICAgICAgICBoYW5nID0gW10KICAgICAgICBmb3IgbmhhbiwgYyBpbiBDSElfU086
CiAgICAgICAgICAgIGlmIGMgaW4gdGsgYW5kIGMgaW4gZGYuY29sdW1ucyBhbmQgYyBub3QgaW4gKCJhY2N1cmFjeSIsICJ0eV9s
ZV9waGF0X2hpZW4iKToKICAgICAgICAgICAgICAgIGEsIGIgPSB0a1tjXVsidHJ1bmdfYmluaCJdLCBkMTBbY10ubWVhbigpCiAg
ICAgICAgICAgICAgICBoYW5nLmFwcGVuZCh7IkNo4buJIHPhu5EiOiBuaGFuLCBmIkRp4buFbiB04bqtcCAoe25fZHR9IMSR4buB
LCB04buHcCB0ZXN0IGN14buRaSkiOiB2bihhKSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICBmIlRoaSB0aOG6rXQgKHts
ZW4oZDEwKX0gbOG6p24sIHThu4dwIG3hu5tpKSI6IHZuKGIpLCAiQ2jDqm5oIjogZiJ7YiAtIGE6Ky40Zn0iLnJlcGxhY2UoIi4i
LCAiLCIpfSkKICAgICAgICBzdC5kYXRhZnJhbWUocGQuRGF0YUZyYW1lKGhhbmcpLCBoaWRlX2luZGV4PVRydWUsIHdpZHRoPSJz
dHJldGNoIikKICAgICAgICBpbXBvcnQgYWx0YWlyIGFzIGFsdAogICAgICAgIE5HVU9OID0gWyJEaeG7hW4gdOG6rXA6IHThu4dw
IHRlc3QgY3Xhu5FpIiwgIlRoaSB0aOG6rXQ6IHThu4dwIG3hu5tpIl0KICAgICAgICBiZCA9IHBkLkRhdGFGcmFtZShbeyJM4bub
cCI6IGMsICJOZ3Xhu5NuIMSR4buBIjogbmcsICJSZWNhbGwiOiB2YWx9CiAgICAgICAgICAgICAgICAgICAgICAgICAgIGZvciBj
IGluIExPUDQgaWYgZiJyZWNhbGxfe2N9IiBpbiB0ayBhbmQgZiJyZWNhbGxfe2N9IiBpbiBkZi5jb2x1bW5zCiAgICAgICAgICAg
ICAgICAgICAgICAgICAgIGZvciBuZywgdmFsIGluICgoTkdVT05bMF0sIHRrW2YicmVjYWxsX3tjfSJdWyJ0cnVuZ19iaW5oIl0p
LCAoTkdVT05bMV0sIGQxMFtmInJlY2FsbF97Y30iXS5tZWFuKCkpKV0pCiAgICAgICAgc3QuYWx0YWlyX2NoYXJ0KAogICAgICAg
ICAgICBhbHQuQ2hhcnQoYmQpLm1hcmtfYmFyKGNvcm5lclJhZGl1c1RvcExlZnQ9MywgY29ybmVyUmFkaXVzVG9wUmlnaHQ9Myku
ZW5jb2RlKAogICAgICAgICAgICAgICAgeD1hbHQuWCgiTOG7m3A6TiIsIHNvcnQ9TE9QNCwgdGl0bGU9Tm9uZSwgYXhpcz1hbHQu
QXhpcyhsYWJlbEFuZ2xlPTApKSwKICAgICAgICAgICAgICAgIHhPZmZzZXQ9YWx0LlhPZmZzZXQoIk5ndeG7k24gxJHhu4E6TiIs
IHNvcnQ9TkdVT04pLAogICAgICAgICAgICAgICAgeT1hbHQuWSgiUmVjYWxsOlEiLCBzY2FsZT1hbHQuU2NhbGUoZG9tYWluPVsw
LCAxXSkpLAogICAgICAgICAgICAgICAgY29sb3I9YWx0LkNvbG9yKCJOZ3Xhu5NuIMSR4buBOk4iLCBzY2FsZT1hbHQuU2NhbGUo
ZG9tYWluPU5HVU9OLCByYW5nZT1bIiM5QUE3QjQiLCB1aS5URUFMXSkpLAogICAgICAgICAgICAgICAgdG9vbHRpcD1bIkzhu5tw
IiwgIk5ndeG7k24gxJHhu4EiLCBhbHQuVG9vbHRpcCgiUmVjYWxsOlEiLCBmb3JtYXQ9Ii40ZiIpXSkucHJvcGVydGllcyhoZWln
aHQ9MzIwKSwKICAgICAgICAgICAgd2lkdGg9InN0cmV0Y2giKQogICAgICAgIGNoZW5oID0ge2M6IGQxMFtmInJlY2FsbF97Y30i
XS5tZWFuKCkgLSB0a1tmInJlY2FsbF97Y30iXVsidHJ1bmdfYmluaCJdCiAgICAgICAgICAgICAgICAgZm9yIGMgaW4gTE9QNCBp
ZiBmInJlY2FsbF97Y30iIGluIHRrIGFuZCBmInJlY2FsbF97Y30iIGluIGRmLmNvbHVtbnN9CiAgICAgICAgaWYgY2hlbmg6CiAg
ICAgICAgICAgIGxvbiA9IG1heChjaGVuaCwga2V5PWxhbWJkYSBjOiBhYnMoY2hlbmhbY10pKQogICAgICAgICAgICB1aS5ub3Rl
KGYiQ2jDqm5oIHJlY2FsbCBs4bubbiBuaOG6pXQg4bufIHtsb259ICgiICsgZiJ7Y2hlbmhbbG9uXTorLjRmfSIucmVwbGFjZSgi
LiIsICIsIikgKyAiKS4gIgogICAgICAgICAgICAgICAgICAgICsgIk3DtCBow6xuaCBraMO0bmcgxJHhu5VpIGdp4buvYSBoYWkg
YsOqbiwgbsOqbiBjaMOqbmggbOG7h2NoIMSR4bq/biB04burIHZp4buHYyBraMOhYyB04buHcCwga2jDtG5nIHBo4bqjaSBtw7Qg
aMOsbmggdOG7kXQgbMOqbiBoYXkga8OpbSDEkWkiCiAgICAgICAgICAgICAgICAgICAgKyAoIjog4bufIHRlc3QgY3Xhu5FpLCBy
ZWNhbGwgRG9TIGPhu6dhIHThu6tuZyB04buHcCBkYW8gxJHhu5luZyB04burIDAsMDkgxJHhur9uIDAsNzcgKFVEUCBmbG9vZCBi
4buLIG5o4bqnbSB0aMOgbmggRERvUyBuaGnhu4F1IG5o4bqldCksICIKICAgICAgICAgICAgICAgICAgICAgICAiY8OybiBraG8g
dGjhuq10IGNo4buJIGPDsyA0IHThu4dwIERvUy4iIGlmIGxvbiA9PSAiRG9TIiBlbHNlICIuIikKICAgICAgICAgICAgICAgICAg
ICArICIgQmVuaWduIGzhuqV5IHThu6sgY8O5bmcgbeG7mXQgdOG7h3AgduG7m2kgdGVzdCBjdeG7kWkgbsOqbiBiw6FvIMSR4buZ
bmcgZ2nhuqMgZ+G6p24gbmjGsCBnaeG7ryBuZ3V5w6puLiIsICJ3YXJuIikKCiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tIHRyw6xuaCB04buxIHbDoCBz4buRIE5JU1QKd2l0aCB0YWJz
WyJUcsOsbmggdOG7sSB2w6Agc+G7kSBOSVNUIl06CiAgICB1aS5zZWN0aW9uKCJUcsOsbmggdOG7sSB04burbmcgbOG6p246IGNh
bSBr4bq/dCwgYsOhbyB0csaw4bubYywgc+G7kSBOSVNULCBi4buRYyDEkeG7gSIsCiAgICAgICAgICAgICAgICJHaeG7nSBjw7Ru
ZyBi4buRIG3DoyBjYW0ga+G6v3QgbOG6pXkgdOG7qyBuaOG6rXQga8O9ICjEkeG7k25nIGjhu5MgbcOheSBuaMOzbSkuIENodeG7
l2kgYuG7kWMgxJHhu4Egc28gduG7m2kgYuG6o24gZ+G7kWMgc+G7kSBOSVNUIMSRw6MgbMawdSB0cm9uZyB0aMawIG3hu6VjICIK
ICAgICAgICAgICAgICAgIm5pc3Q7IGFpIGPFqW5nIHRyYSBs4bqhaSDEkcaw4bujYyDhu58gYmVhY29uLm5pc3QuZ292IHRoZW8g
c+G7kSBwdWxzZS4iKQogICAgaGFuZyA9IFtdCiAgICBmb3IgbGFuIGluIHNvcnRlZChidW9jKToKICAgICAgICBiID0gYnVvY1ts
YW5dCiAgICAgICAgaWYgImNhbV9rZXQiIG5vdCBpbiBiOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIGNrID0gYlsiY2Ft
X2tldCJdCiAgICAgICAgZCA9IHsiTOG6p24iOiBsYW4sICJDw7RuZyBi4buRIG3DoyBjYW0ga+G6v3QiOiBnaW8oY2tbImx1YyJd
KSwKICAgICAgICAgICAgICJCw6FvIHRyxrDhu5tjIjogWkFMTy5nZXQobGFuKSBvciAoImfhu61pIG114buZbiIgaWYgbGFuIGlu
IEtUIGVsc2UgInRyxrDhu5tjIHBow7p0IE5JU1QqIiksCiAgICAgICAgICAgICAiUGjDunQgTklTVCI6ICLigJMiLCAiUHVsc2Ui
OiBOb25lLCAiS2jhu5twIHPhu5EgTklTVCI6ICLigJMiLCAiUGjDoXQgc2F1IGNhbSBr4bq/dCI6ICLigJMiLAogICAgICAgICAg
ICAgIsSQ4buBIjogKGIuZ2V0KCJib2NfZGUiKSBvciB7fSkuZ2V0KCJub2lfZHVuZyIsIHt9KS5nZXQoImRlIiwgIuKAkyIpLCAi
VHJhIGzhuqFpIjogTm9uZX0KICAgICAgICBpZiAiaHV5IiBpbiBiOgogICAgICAgICAgICBkWyJCw6FvIHRyxrDhu5tjIl0gPSAi
xJHDoyBo4buneSwga2jDtG5nIHTDrW5oIgogICAgICAgIHQgPSAoKGIuZ2V0KCJuaGFuX3NvIikgb3Ige30pLmdldCgibm9pX2R1
bmciKSBvciB7fSkuZ2V0KCJ0IiwgIiIpCiAgICAgICAgbSA9IE1BVV9OSVNULm1hdGNoKHQuc3RyaXAoKSkgaWYgdCBlbHNlIE5v
bmUKICAgICAgICBpZiBtOgogICAgICAgICAgICBjaCwgcHUsIHZhbCA9IGludChtLmdyb3VwKDEpKSwgaW50KG0uZ3JvdXAoMikp
LCBtLmdyb3VwKDMpLnVwcGVyKCkKICAgICAgICAgICAgZFsiUHVsc2UiXSwgZFsiVHJhIGzhuqFpIl0gPSBwdSwgZiJodHRwczov
L2JlYWNvbi5uaXN0Lmdvdi9iZWFjb24vMi4wL2NoYWluL3tjaH0vcHVsc2Uve3B1fSIKICAgICAgICAgICAgdGVwID0gKHNvcnRl
ZChnbG9iLmdsb2Iob3MucGF0aC5qb2luKE5JU1RfRElSLCBmInRoYXRfbGFuX3tsYW46MDNkfV9uaXN0X3tjaH1fe3B1fS5qc29u
IikpKQogICAgICAgICAgICAgICAgICAgb3Igc29ydGVkKGdsb2IuZ2xvYihvcy5wYXRoLmpvaW4oTklTVF9ESVIsIGYiKl9uaXN0
X3tjaH1fe3B1fS5qc29uIikpKSkKICAgICAgICAgICAgcCA9IChkb2NfanNvbih0ZXBbMF0pIG9yIHt9KS5nZXQoInB1bHNlIikg
aWYgdGVwIGVsc2UgTm9uZQogICAgICAgICAgICBpZiBwOgogICAgICAgICAgICAgICAgcGhhdCA9IGRhdGV0aW1lLmRhdGV0aW1l
LmZyb21pc29mb3JtYXQoc3RyKHBbInRpbWVTdGFtcCJdKS5yZXBsYWNlKCJaIiwgIiswMDowMCIpKS5hc3RpbWV6b25lKFRaX05L
KQogICAgICAgICAgICAgICAgZFsiUGjDunQgTklTVCJdID0gcGhhdC5zdHJmdGltZSgiJUg6JU0iKQogICAgICAgICAgICAgICAg
ZFsiS2jhu5twIHPhu5EgTklTVCJdID0gImPDsyIgaWYgKHN0cihwLmdldCgib3V0cHV0VmFsdWUiLCAiIikpLnVwcGVyKCkgPT0g
dmFsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgYW5kIGludChwLmdldCgicHVsc2VJbmRleCIs
IC0xKSkgPT0gcHUpIGVsc2UgIktIw5RORyIKICAgICAgICAgICAgICAgIGRbIlBow6F0IHNhdSBjYW0ga+G6v3QiXSA9ICJjw7Mi
IGlmIGdpb19uayhja1sibHVjIl0pIDwgcGhhdCBlbHNlICJLSMOUTkciCiAgICAgICAgICAgIGVsc2U6CiAgICAgICAgICAgICAg
ICBkWyJLaOG7m3Agc+G7kSBOSVNUIl0gPSAiY2jGsGEgY8OzIGLhuqNuIGzGsHUiCiAgICAgICAgZWxpZiB0OgogICAgICAgICAg
ICBkWyJLaOG7m3Agc+G7kSBOSVNUIl0gPSAiY2h14buXaSBraMO0bmcgcGjhuqNpIHPhu5EgTklTVCIKICAgICAgICBoYW5nLmFw
cGVuZChkKQogICAgc3QuZGF0YWZyYW1lKHBkLkRhdGFGcmFtZShoYW5nKSwgaGlkZV9pbmRleD1UcnVlLCB3aWR0aD0ic3RyZXRj
aCIsIGhlaWdodD1jYW9fYmFuZyhsZW4oaGFuZykpLCBjb2x1bW5fY29uZmlnPXsKICAgICAgICAiUHVsc2UiOiBzdC5jb2x1bW5f
Y29uZmlnLk51bWJlckNvbHVtbihmb3JtYXQ9IiVkIiksCiAgICAgICAgIlRyYSBs4bqhaSI6IHN0LmNvbHVtbl9jb25maWcuTGlu
a0NvbHVtbihkaXNwbGF5X3RleHQ9ImJlYWNvbi5uaXN0LmdvdiIpfSkKICAgIGNvX3NvID0gc3VtKDEgZm9yIGggaW4gaGFuZyBp
ZiBoWyJQdWxzZSJdIGlzIG5vdCBOb25lKQogICAgZGF0ID0gc3VtKDEgZm9yIGggaW4gaGFuZyBpZiBoWyJLaOG7m3Agc+G7kSBO
SVNUIl0gPT0gImPDsyIgYW5kIGhbIlBow6F0IHNhdSBjYW0ga+G6v3QiXSA9PSAiY8OzIikKICAgIHVpLm5vdGUoZiJ7ZGF0fS97
Y29fc299IGzhuqduIGPDsyBjaHXhu5dpIGLhu5FjIMSR4buBIMSRw7puZyBsw6Agc+G7kSBOSVNUIMSRw6MgbMawdSwgdsOgIHPh
u5EgxJHDsyBwaMOhdCBzYXUgbMO6YyBjw7RuZyBi4buRIG3DoyBjYW0ga+G6v3QuICIKICAgICAgICAgICAgKyAoR0MuZ2V0KCJn
aGlfY2h1X3phbG8iKSBvciAiIiksCiAgICAgICAgICAgICJvayIgaWYgY29fc28gYW5kIGRhdCA9PSBjb19zbyBlbHNlICJ3YXJu
IikKCiMgLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tIGtp
4buDbSB0cmEgxJHhu5ljIGzhuq1wCndpdGggdGFic1siS2nhu4NtIHRyYSDEkeG7mWMgbOG6rXAiXToKICAgIHNlYWwgPSBuZXh0
KChlWyJub2lfZHVuZyJdIGZvciBlIGluIHJldmVyc2VkKEUpIGlmIGUuZ2V0KCJsb2FpIikgPT0gIm5pZW1fcGhvbmciKSwge30p
CiAgICBtYV9ucCwgbWFfY3VvaSA9IHNlYWwuZ2V0KCJtYV9uaWVtX3Bob25nIiwgIiIpLCBFWy0xXS5nZXQoIm1hIiwgIiIpCiAg
ICBtYV9iayA9IChFWzBdLmdldCgibm9pX2R1bmciKSBvciB7fSkuZ2V0KCJiYW5nX2tlX3NoYTI1NiIsICIiKQogICAgTUcgPSBH
Qy5nZXQoIm1hX2d1aV90aGF5Iikgb3Ige30KCiAgICBkZWYgc29fbWEoa2hvYSwgZ2lhX3RyaSk6CiAgICAgICAgcmV0dXJuICgi
a2jhu5twIiBpZiBNR1traG9hXSA9PSBnaWFfdHJpIGVsc2UgIktIw4FDIikgaWYgTUcuZ2V0KGtob2EpIGVsc2UgIuKAkyIKCiAg
ICB1aS5zZWN0aW9uKCJDw6FjIG3DoyDEkeG7kWkgY2hp4bq/dSIsCiAgICAgICAgICAgICAgICJUw61uaCB04burIGLhuqNuIHNh
byBuaOG6rXQga8O9IHRoaSB0aOG6rXQgxJHDoyDEkcawYSBsw6puIG3DoXkgY2jhu6cgd2ViLiBD4buZdCBjdeG7kWkgc28gduG7
m2kgbcOjIG5ow7NtIMSRw6MgZ2hpIGzhuqFpIHNhdSBideG7lWkgdGhpLiAiCiAgICAgICAgICAgICAgICsgKGYiQ8OhYyBtw6Mg
xJHDoyDEkcaw4bujYyBsxrB1IGdp4buvIMSR4buZYyBs4bqtcCB04burIHtHQ1snbmdheV9ndWlfbWEnXX0uIiBpZiBHQy5nZXQo
Im5nYXlfZ3VpX21hIikgZWxzZQogICAgICAgICAgICAgICAgICAiQ8OhYyBtw6MgbsOgeSBjaMawYSDEkcaw4bujYyBsxrB1IGdp
4buvIMSR4buZYyBs4bqtcCwgbsOqbiBoaeG7h24gY2jhu4kgZMO5bmcgxJHhu4Mga2nhu4NtIHRyYSBjw6FjIHThu4dwIGPDsyBr
aOG7m3AgbmhhdSBoYXkga2jDtG5nOyBraGkgIgogICAgICAgICAgICAgICAgICAixJHDoyDEkcaw4bujYyBsxrB1IGdp4buvIMSR
4buZYyBs4bqtcCB04burIHRyxrDhu5tjLCBjaMO6bmcgcGjDoXQgaGnhu4duIMSRxrDhu6NjIGPhuqMgdHLGsOG7nW5nIGjhu6Nw
IG5o4bqtdCBrw70gYuG7iyB2aeG6v3QgbOG6oWkgdG/DoG4gYuG7mS4iKSkKICAgIHN0LmRhdGFmcmFtZShwZC5EYXRhRnJhbWUo
WwogICAgICAgIHsiTcOjIjogIkLhuqNuZyBrw6oga2hvIMSR4buBIiwgIkdpw6EgdHLhu4siOiBtYV9iaywgIlNvIHbhu5tpIG3D
oyDEkcOjIGdoaSI6IHNvX21hKCJiYW5nX2tlIiwgbWFfYmspfSwKICAgICAgICB7Ik3DoyI6ICJOacOqbSBwaG9uZyIsICJHacOh
IHRy4buLIjogbWFfbnAsICJTbyB24bubaSBtw6MgxJHDoyBnaGkiOiBzb19tYSgibmllbV9waG9uZyIsIG1hX25wKX0sCiAgICAg
ICAgeyJNw6MiOiBmIkTDsm5nIGN14buRaSBuaOG6rXQga8O9IChkw7JuZyB7RVstMV0uZ2V0KCdpJyl9KSIsICJHacOhIHRy4buL
IjogbWFfY3VvaSwgIlNvIHbhu5tpIG3DoyDEkcOjIGdoaSI6IHNvX21hKCJkb25nX2N1b2kiLCBtYV9jdW9pKX0sCiAgICBdKSwg
aGlkZV9pbmRleD1UcnVlLCB3aWR0aD0ic3RyZXRjaCIpCiAgICB1aS5zZWN0aW9uKCJDaOG6oXkgc2NyaXB0IGtp4buDbSB0cmEg
xJHhu5ljIGzhuq1wIiwKICAgICAgICAgICAgICAgImtpZW1fdHJhX3Bob25nX3RoaS5weSBsw6Agc2NyaXB0IHJpw6puZyBkbyBu
aMOzbSB2aeG6v3QsIGNo4buJIGTDuW5nIHRoxrAgdmnhu4duIGNodeG6qW4gY+G7p2EgUHl0aG9uLCBraMO0bmcgZ+G7jWkgbcOj
IHRoaS4gIgogICAgICAgICAgICAgICAiSGFpIMO0IGTGsOG7m2kgbMOgIG3DoyDEkeG7kWkgY2hp4bq/dTogxJHhu4MgbeG6t2Mg
xJHhu4tuaCB0aMOsIGTDuW5nIG3DoyBuaMOzbSB04buxIGdoaSwgbsOqbiBjaOG7iSBraeG7g20gxJHGsOG7o2MgY8OhYyB04buH
cCBjw7Mga2jhu5twIG5oYXUgIgogICAgICAgICAgICAgICAiaGF5IGtow7RuZzsga2hpIGtp4buDbSB0cmEgdGjhuq10LCBkw6Fu
IG3DoyDEkcOjIMSRxrDhu6NjIGzGsHUgZ2nhu68gxJHhu5ljIGzhuq1wIHThu6sgdHLGsOG7m2MuIikKICAgIGEsIGIgPSBzdC5j
b2x1bW5zKDIpCiAgICB3aXRoIGE6CiAgICAgICAgbnBfbmhhcCA9IHN0LnRleHRfaW5wdXQoIk3DoyBuacOqbSBwaG9uZyDEkeG7
kWkgY2hp4bq/dSIsIHZhbHVlPU1HLmdldCgibmllbV9waG9uZyIpIG9yIG1hX25wLCBrZXk9InB0X25wIikKICAgIHdpdGggYjoK
ICAgICAgICBjdW9pX25oYXAgPSBzdC50ZXh0X2lucHV0KCJNw6MgZMOybmcgY3Xhu5FpIMSR4buRaSBjaGnhur91IiwgdmFsdWU9
TUcuZ2V0KCJkb25nX2N1b2kiKSBvciBtYV9jdW9pLCBrZXk9InB0X2N1b2kiKQogICAga2llbV90ZXAgPSBzdC5jaGVja2JveCgi
VMOtbmggbOG6oWkgbcOjIGLEg20gY8OhYyB04buHcCDEkeG7gSwga+G6v3QgcXXhuqMsIGThu7EgxJFvw6FuIHbDoCBtw7QgaMOs
bmggKC0ta2llbS10ZXApIiwgdmFsdWU9VHJ1ZSwga2V5PSJwdF90ZXAiKQogICAgdGhlbSA9ICgoWyItLWtpZW0tdGVwIl0gaWYg
a2llbV90ZXAgZWxzZSBbXSkgKyAoWyItLW1hLW5pZW0tcGhvbmciLCBucF9uaGFwLnN0cmlwKCldIGlmIG5wX25oYXAuc3RyaXAo
KSBlbHNlIFtdKQogICAgICAgICAgICArIChbIi0tbWEtY3VvaSIsIGN1b2lfbmhhcC5zdHJpcCgpXSBpZiBjdW9pX25oYXAuc3Ry
aXAoKSBlbHNlIFtdKSkKICAgIHN0LmNvZGUoInB5dGhvbiAiICsgIiAiLmpvaW4oW0tJRU1fVFJBLCBLSE9dICsgdGhlbSksIGxh
bmd1YWdlPSJ0ZXh0IikKICAgIGlmIG5vdCBvcy5wYXRoLmV4aXN0cyhLSUVNX1RSQSk6CiAgICAgICAgdWkubm90ZShmIktow7Ru
ZyB0aOG6pXkge0tJRU1fVFJBfS4iLCAid2FybiIpCiAgICBlbGlmIHN0LmJ1dHRvbigiQ2jhuqF5IGtp4buDbSB0cmEiLCB0eXBl
PSJwcmltYXJ5Iiwga2V5PSJwdF9jaGF5Iik6CiAgICAgICAgd2l0aCBzdC5zcGlubmVyKCLEkGFuZyBraeG7g20gdHJhLi4uIik6
CiAgICAgICAgICAgIHN0LnNlc3Npb25fc3RhdGVbInB0X2txIl0gPSBjaGF5X2tpZW1fdHJhKEtITywgdGhlbSkKICAgIGlmIHN0
LnNlc3Npb25fc3RhdGUuZ2V0KCJwdF9rcSIpOgogICAgICAgIF8sIG91dCA9IHN0LnNlc3Npb25fc3RhdGVbInB0X2txIl0KICAg
ICAgICBrID0ga2V0X2x1YW4ob3V0KQogICAgICAgIGlmIGsgYW5kIGtbMV0gPT0gMDoKICAgICAgICAgICAgdWkuc3RyaXAoWygi
xJDhuqBUIiwgc3RyKGtbMF0pLCAibeG7pWMga2nhu4NtIHRyYSIsICJvayIpLCAoIlNBSSIsICIwIiwgIiIsICJvayIpLAogICAg
ICAgICAgICAgICAgICAgICAgKCJMxq9VIMOdIiwgc3RyKGtbMl0pLCAiIiwgIndhcm4iIGlmIGtbMl0gZWxzZSAib2siKSwgKCJL
4bq/dCBsdeG6rW4iLCAiS0jhu5pQIFRPw4BOIELhu5giLCAiIiwgIm9rIildKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIHVp
LmFsZXJ0X2JhcigiQ8OTIFNBSSBM4buGQ0g6IHhlbSBjw6FjIGTDsm5nIFtTQUldIHRyb25nIGvhur90IHF14bqjIGLDqm4gZMaw
4bubaSIsIGJsaW5rPUZhbHNlKQogICAgICAgIHN0LmNvZGUob3V0LCBsYW5ndWFnZT0idGV4dCIpCgojIC0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLSB0aOG7rSBz4butYSBuaOG6rXQga8O9
CndpdGggdGFic1siVGjhu60gc+G7rWEgbmjhuq10IGvDvSJdOgogICAgdWkuc2VjdGlvbigiVGjhu60gc+G7rWEgbeG7mXQgY2jh
u68gc+G7kSB0cm9uZyBuaOG6rXQga8O9LCB0csOqbiBi4bqjbiBzYW8iLAogICAgICAgICAgICAgICAiVHJhbmcgY2jDqXAgbmjh
uq10IGvDvSwgYuG6o25nIGvDqiwgbmnDqm0gcGhvbmcgdsOgIGdp4bqleSBjaOG7qW5nIG5o4bqtbiBzYW5nIG3hu5l0IHRoxrAg
beG7pWMgdOG6oW0sIHPhu61hIMSRw7puZyBt4buZdCBjaOG7ryBz4buRIHRyb25nIGTDsm5nIMSRxrDhu6NjICIKICAgICAgICAg
ICAgICAgImNo4buNbiwgcuG7k2kgY2jhuqF5IHNjcmlwdCBraeG7g20gdHJhIHRyw6puIGLhuqNuIHNhby4gS2hvIHRo4bqtdCBr
aMO0bmcgYuG7iyBnaGkgaGF5IHPhu61hOiBtw6MgU0hBLTI1NiBj4bunYSBuaOG6rXQga8O9IGfhu5FjIMSRxrDhu6NjIHNvICIK
ICAgICAgICAgICAgICAgInRyxrDhu5tjIHbDoCBzYXUuIikKICAgIG5oYW4gPSBbZiJEw7JuZyB7ZS5nZXQoJ2knKX06IHtlLmdl
dCgnbG9haScpfSIKICAgICAgICAgICAgKyAoZiIgbOG6p24ge2VbJ25vaV9kdW5nJ11bJ2xhbiddfSIgaWYgaXNpbnN0YW5jZShl
LmdldCgibm9pX2R1bmciKSwgZGljdCkgYW5kICJsYW4iIGluIGVbIm5vaV9kdW5nIl0gZWxzZSAiIikgZm9yIGUgaW4gRV0KICAg
IG1hY19kaW5oID0gbmV4dCgoayBmb3IgaywgZSBpbiBlbnVtZXJhdGUoRSkgaWYgZS5nZXQoImxvYWkiKSA9PSAia2V0X3F1YSIp
LCAwKQogICAgY2hvbiA9IHN0LnNlbGVjdGJveCgiRMOybmcgc+G6vSBz4butYSAoZMOybmcga+G6v3QgcXXhuqM6IHTEg25nIMSR
aeG7g20gTWFjcm8tRjEpIiwgbGlzdChyYW5nZShsZW4oRSkpKSwgaW5kZXg9bWFjX2RpbmgsCiAgICAgICAgICAgICAgICAgICAg
ICAgIGZvcm1hdF9mdW5jPWxhbWJkYSBrOiBuaGFuW2tdLCBrZXk9InB0X2RvbmciKQogICAgaWYgc3QuYnV0dG9uKCJT4butYSBi
4bqjbiBzYW8gdsOgIGtp4buDbSB0cmEiLCBrZXk9InB0X3BoYSIpOgogICAgICAgIHdpdGggb3BlbihOSEFUX0tZLCBlbmNvZGlu
Zz0idXRmLTgiKSBhcyBmOgogICAgICAgICAgICBkb25nID0gW2QgZm9yIGQgaW4gZiBpZiBkLnN0cmlwKCldCiAgICAgICAgbW9p
LCB2dCA9IHN1YV9tb3RfY2h1X3NvKGRvbmdbY2hvbl0pCiAgICAgICAgaWYgbW9pIGlzIE5vbmU6CiAgICAgICAgICAgIHN0LnNl
c3Npb25fc3RhdGVbInB0X3BoYV9rcSJdID0gTm9uZQogICAgICAgICAgICB1aS5ub3RlKCJEw7JuZyBuw6B5IGtow7RuZyBjw7Mg
Y2jhu68gc+G7kSBuw6BvIMSR4buDIHPhu61hOyBjaOG7jW4gZMOybmcga2jDoWMuIiwgIndhcm4iKQogICAgICAgIGVsc2U6CiAg
ICAgICAgICAgIGdvY190cnVvYyA9IHNoYTI1Nl90ZXAoTkhBVF9LWSkKICAgICAgICAgICAgd2l0aCB0ZW1wZmlsZS5UZW1wb3Jh
cnlEaXJlY3RvcnkocHJlZml4PSJ0aHVfc3VhX25oYXRfa3lfIikgYXMgdG1wOgogICAgICAgICAgICAgICAgazIgPSBvcy5wYXRo
LmpvaW4odG1wLCAidGhhdCIpCiAgICAgICAgICAgICAgICBvcy5tYWtlZGlycyhvcy5wYXRoLmpvaW4oazIsICJrZXRfcXVhIikp
CiAgICAgICAgICAgICAgICBmb3IgdGVuX3RlcCBpbiAoImJhbmdfa2UuanNvbiIsICJuaWVtX3Bob25nLmpzb24iKToKICAgICAg
ICAgICAgICAgICAgICBpZiBvcy5wYXRoLmV4aXN0cyhvcy5wYXRoLmpvaW4oS0hPLCB0ZW5fdGVwKSk6CiAgICAgICAgICAgICAg
ICAgICAgICAgIHNodXRpbC5jb3B5Mihvcy5wYXRoLmpvaW4oS0hPLCB0ZW5fdGVwKSwgazIpCiAgICAgICAgICAgICAgICBmb3Ig
ZyBpbiBnbG9iLmdsb2Iob3MucGF0aC5qb2luKEtITywgImtldF9xdWEiLCAiZ2lheV9jaHVuZ19uaGFuX2xhbl8qLmpzb24iKSk6
CiAgICAgICAgICAgICAgICAgICAgc2h1dGlsLmNvcHkyKGcsIG9zLnBhdGguam9pbihrMiwgImtldF9xdWEiKSkKICAgICAgICAg
ICAgICAgIGJhbl9zYW8gPSBsaXN0KGRvbmcpCiAgICAgICAgICAgICAgICBiYW5fc2FvW2Nob25dID0gbW9pCiAgICAgICAgICAg
ICAgICB3aXRoIG9wZW4ob3MucGF0aC5qb2luKGsyLCAibmhhdF9reS5qc29ubCIpLCAidyIsIGVuY29kaW5nPSJ1dGYtOCIsIG5l
d2xpbmU9IiIpIGFzIGY6CiAgICAgICAgICAgICAgICAgICAgZi53cml0ZWxpbmVzKHggaWYgeC5lbmRzd2l0aCgiXG4iKSBlbHNl
IHggKyAiXG4iIGZvciB4IGluIGJhbl9zYW8pCiAgICAgICAgICAgICAgICBfLCBvdXQgPSBjaGF5X2tpZW1fdHJhKGsyLCBbIi0t
bWEtY3VvaSIsIEVbLTFdLmdldCgibWEiLCAiIildKQogICAgICAgICAgICBnb2Nfc2F1ID0gc2hhMjU2X3RlcChOSEFUX0tZKQog
ICAgICAgICAgICBzdC5zZXNzaW9uX3N0YXRlWyJwdF9waGFfa3EiXSA9IHsiZG9uZyI6IG5oYW5bY2hvbl0sICJ0cnVvYyI6IGRv
bmdbY2hvbl1bbWF4KDAsIHZ0IC0gNDApOiB2dCArIDEyXSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg
ICAgICAic2F1IjogbW9pW21heCgwLCB2dCAtIDQwKTogdnQgKyAxMl0sICJvdXQiOiBvdXQsCiAgICAgICAgICAgICAgICAgICAg
ICAgICAgICAgICAgICAgICAgICAgICAgImdvY190cnVvYyI6IGdvY190cnVvYywgImdvY19zYXUiOiBnb2Nfc2F1fQogICAgciA9
IHN0LnNlc3Npb25fc3RhdGUuZ2V0KCJwdF9waGFfa3EiKQogICAgaWYgcjoKICAgICAgICBzdC5tYXJrZG93bihmJzxkaXYgY2xh
c3M9Imt2LW5vdGUiPsSQw6Mgc+G7rWEgdHJvbmcgYuG6o24gc2FvLCB7dWkuZXNjKHJbImRvbmciXSl9Ojxicj50csaw4bubYzog
PGNvZGU+e3VpLmVzYyhyWyJ0cnVvYyJdKX08L2NvZGU+JwogICAgICAgICAgICAgICAgICAgIGYnPGJyPnNhdTogPGNvZGU+e3Vp
LmVzYyhyWyJzYXUiXSl9PC9jb2RlPjwvZGl2PicsIHVuc2FmZV9hbGxvd19odG1sPVRydWUpCiAgICAgICAgc2FpID0gW3guc3Ry
aXAoKSBmb3IgeCBpbiByWyJvdXQiXS5zcGxpdGxpbmVzKCkgaWYgIltTQUldIiBpbiB4XQogICAgICAgIGlmIHNhaToKICAgICAg
ICAgICAgdWkuYWxlcnRfYmFyKCJTY3JpcHQgcGjDoXQgaGnhu4duOiAiICsgc2FpWzBdLnJlcGxhY2UoIltTQUldIiwgIiIpLnN0
cmlwKCksIGJsaW5rPUZhbHNlKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIHVpLm5vdGUoIlNjcmlwdCBraMO0bmcgYsOhbyBT
QUkgdHLDqm4gYuG6o24gc2FvIMSRw6Mgc+G7rWEuIENo4bulcCBtw6BuIGjDrG5oIGfhu61pIGzhuqFpIMSR4buDIGtp4buDbSB0
cmEuIiwgImFsZXJ0IikKICAgICAgICBnaW9uZyA9IHJbImdvY190cnVvYyJdID09IHJbImdvY19zYXUiXQogICAgICAgIHVpLm5v
dGUoZiJOaOG6rXQga8O9IGfhu5FjOiBTSEEtMjU2IHRyxrDhu5tjIHtyWydnb2NfdHJ1b2MnXVs6MTZdfeKApiwgc2F1IHtyWydn
b2Nfc2F1J11bOjE2XX3igKYsICIKICAgICAgICAgICAgICAgICsgKCJraMO0bmcgxJHhu5VpLiIgaWYgZ2lvbmcgZWxzZSAixJDD
gyDEkOG7lEksIGThu6tuZyBs4bqhaSB2w6Aga2nhu4NtIHRyYSBuZ2F5LiIpLCAib2siIGlmIGdpb25nIGVsc2UgImFsZXJ0IikK
ICAgICAgICB3aXRoIHN0LmV4cGFuZGVyKCJUb8OgbiBi4buZIGvhur90IHF14bqjIGPhu6dhIHNjcmlwdCB0csOqbiBi4bqjbiBz
YW8iKToKICAgICAgICAgICAgc3QuY29kZShyWyJvdXQiXSwgbGFuZ3VhZ2U9InRleHQiKQogICAgdWkubm90ZSgiUGjDqXAgdGjh
u60gbsOgeSBjaOG7iSBz4butYSBt4buZdCBkw7JuZyBuw6puIG3Ds2MgeMOtY2ggYuG7iyDEkeG7qXQgdsOgIHNjcmlwdCBwaMOh
dCBoaeG7h24gbmdheS4gTuG6v3UgdG/DoG4gYuG7mSBuaOG6rXQga8O9IHbDoCBnaeG6pXkgY2jhu6luZyAiCiAgICAgICAgICAg
ICJuaOG6rW4gYuG7iyB2aeG6v3QgbOG6oWkgY2hvIGto4bubcCBuaGF1LCBjaOG7iSDEkeG7kWkgY2hp4bq/dSB24bubaSBtw6Mg
ZMOybmcgY3Xhu5FpIMSRw6MgxJHGsOG7o2MgbMawdSBnaeG7ryDEkeG7mWMgbOG6rXAgdOG7qyB0csaw4bubYyBt4bubaSBwaMOh
dCBoaeG7h24gIgogICAgICAgICAgICAixJHGsOG7o2M7IHTDrG5oIGh14buRbmcgbsOgeSDEkcOjIMSRxrDhu6NjIHRo4butIOG7
nyBixrDhu5tjIHRo4butIHBow6EgKHRo4bq7IEPDoWNoIHRoaSB2w6AgZ2nhu5tpIGjhuqFuKS4iKQoKIyAtLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0gY8OhY2ggdGhpIHbDoCBnaeG7m2kg
aOG6oW4Kd2l0aCB0YWJzWyJDw6FjaCB0aGkgdsOgIGdp4bubaSBo4bqhbiJdOgogICAgdWkuc2VjdGlvbigiUXV5IHRyw6xuaCBt
4buZdCBs4bqnbiB0aGkiLCAiTsSDbSBixrDhu5tjLCBs4bq3cCBs4bqhaSBjaG8gdOG7q25nIGzhuqduIHRoaTsgbeG7jWkgYsaw
4bubYyDEkeG7gXUgxJHGsOG7o2MgZ2hpIHbDoG8gbmjhuq10IGvDvSBtw7NjIHjDrWNoLiIpCiAgICBzdC5tYXJrZG93bigKICAg
ICAgICAiMS4gKipDYW0ga+G6v3QuKiogTW9kdWxlIHNpbmggc+G7kSBiw60gbeG6rXQgciB2w6AgY8O0bmcgYuG7kSBtw6MgY2Ft
IGvhur90IGMgPSBTSEEtMjU2KHIpIHRyxrDhu5tjIGtoaSBjw7MgY2h14buXaSBi4buRYyDEkeG7gS5cbiIKICAgICAgICAiMi4g
KipCw6FvIHRyxrDhu5tjLioqIFPhu5EgdGjhu6kgdOG7sSBs4bqnbiB0aGksIG3DoyBjYW0ga+G6v3QgdsOgIHBow7p0IE5JU1Qg
c+G6vSBkw7luZyDEkcaw4bujYyBn4butaSDEkWkgYuG6sW5nIHRpbiBuaOG6r24gY8OzIGdoaSBnaeG7nSwgdHLGsOG7m2MgIgog
ICAgICAgICJwaMO6dCBOSVNUIGtob+G6o25nIDPigJM1IHBow7p0LlxuIgogICAgICAgICIzLiAqKlPhu5Egbmfhuqt1IG5oacOq
biBjw7RuZyBraGFpLioqIMSQw7puZyBwaMO6dCDEkcOjIGLDoW8sIE5JU1QgUmFuZG9tbmVzcyBCZWFjb24gcGjDoXQgbeG7mXQg
c+G7kSBuZ+G6q3Ugbmhpw6puIDUxMiBiaXQ7IHPhu5EgbsOgeSBsw6AgIgogICAgICAgICJjaHXhu5dpIGLhu5FjIMSR4buBLlxu
IgogICAgICAgICI0LiAqKkLhu5FjIMSR4buBLioqIEjhuqF0IGdp4buRbmcgPSBTSEEtMjU2KG3DoyBi4bqjbmcga8OqLCBz4buR
IGzhuqduIHRoaSwgbcOjIG5pw6ptIHBob25nLCByLCBjaHXhu5dpIE5JU1QpLiDEkOG7gSDEkcaw4bujYyBi4buRYyBsw6AgxJHh
u4EgdGjhu6kgIgogICAgICAgICIoaOG6oXQgZ2nhu5FuZyBtb2QgbikgdHJvbmcgbiDEkeG7gSBjaMawYSBkw7luZywgeOG6v3Ag
dGhlbyB0w6puOyDEkeG7gSDEkcOjIGLhu5FjIGtow7RuZyBkw7luZyBs4bqhaS5cbiIKICAgICAgICAiNS4gKipDaOG6pW0gdsOg
IGdoaSBuaOG6rW4uKiogTW9kdWxlIGNo4bqlbSwgbMawdSBk4buxIMSRb8OhbiwgZ2hpIG5o4bqtdCBrw70gbcOzYyB4w61jaCB2
w6AgaW4gZ2nhuqV5IGNo4bupbmcgbmjhuq1uLiIpCiAgICB1aS5zZWN0aW9uKCJDxqEgY2jhur8gYuG6o28gxJHhuqNtIikKICAg
IHN0Lm1hcmtkb3duKAogICAgICAgICItIE3DoyBjYW0ga+G6v3QgxJHGsOG7o2MgY8O0bmcgYuG7kSB0csaw4bubYyBraGkgY8Oz
IHPhu5EgTklTVCwgbsOqbiBtb2R1bGUga2jDtG5nIMSR4buVaSDEkcaw4bujYyBz4buRIGLDrSBt4bqtdCByIHNhdSBraGkgYmnh
ur90IGNodeG7l2kgYuG7kWMgxJHhu4EuXG4iCiAgICAgICAgIi0gQ2h14buXaSBi4buRYyDEkeG7gSBkbyBOSVNUIHBow6F0IGPD
tG5nIGtoYWkgdsOgbyBwaMO6dCDEkcOjIGLDoW8gdHLGsOG7m2MsIG7Dqm4ga2jDtG5nIGLDqm4gbsOgbyBjaOG7jW4gxJHGsOG7
o2MgY2h14buXaSBuw6B5LlxuIgogICAgICAgICItIE3hu5dpIGTDsm5nIG5o4bqtdCBrw70gY2jhu6lhIG3DoyBixINtIGPhu6dh
IGTDsm5nIHRyxrDhu5tjOyBz4butYSByacOqbmcgbeG7mXQgZMOybmcgc+G6vSBsw6BtIMSR4bupdCBtw7NjIHjDrWNoIHbDoCBi
4buLIHNjcmlwdCBraeG7g20gdHJhIHBow6F0ICIKICAgICAgICAiaGnhu4duICh0aOG6uyBUaOG7rSBz4butYSBuaOG6rXQga8O9
KS4iKQogICAgaWYgR0MuZ2V0KCJzYWlfbGVjaCIpOgogICAgICAgIHVpLnNlY3Rpb24oIlNhaSBs4buHY2ggc28gduG7m2kga+G6
vyBob+G6oWNoIikKICAgICAgICBzdC5tYXJrZG93bigiXG4iLmpvaW4oIi0gIiArIHN0cih4KSBmb3IgeCBpbiBHQ1sic2FpX2xl
Y2giXSkpCiAgICB1aS5zZWN0aW9uKCJHaeG7m2kgaOG6oW4iKQogICAgc3QubWFya2Rvd24oCiAgICAgICAgIi0gQ8OhYyBs4bqn
biB0aGkga2jDtG5nIHBo4bqjaSBjw6FjIHThuq1wIHRlc3QgxJHhu5ljIGzhuq1wOiAyMCDEkeG7gSDEkeG7gXUgdHLhu5luIHTh
u6sgY8O5bmcgMzEgdOG7h3Agbmd14buTbi5cbiIKICAgICAgICAiLSBEb1MgY2jhu4kgY8OzIDQgdOG7h3AgbeG7m2ksIHRyb25n
IMSRw7MgbeG7mXQgdOG7h3AgY2hp4bq/bSAzOSUgc+G7kSBkw7JuZywgbsOqbiByZWNhbGwgRG9TIGNoxrBhIMSR4bunIMSR4buD
IGvhur90IGx14bqtbiBjaG8gbMawdSBsxrDhu6NuZyBEb1MgIgogICAgICAgICJuw7NpIGNodW5nLlxuIgogICAgICAgICItIEJl
bmlnbiBs4bqleSB04burIGPDuW5nIHThu4dwIHbhu5tpIHRlc3QgY3Xhu5FpLCBuw6puIHThu4kgbOG7hyBiw6FvIMSR4buZbmcg
Z2nhuqMgY2jGsGEgxJHGsOG7o2MgxJFvIHRyw6puIHThu4dwIG3hu5tpLlxuIgogICAgICAgICItIE3DoyBi4bqjbmcga8OqIHbD
oCBtw6MgbmnDqm0gcGhvbmcgY2jGsGEgxJHGsOG7o2MgbMawdSBnaeG7ryDEkeG7mWMgbOG6rXAgdHLGsOG7m2MgbOG6p24gdGhp
IMSR4bqndSwgbsOqbiB24buBIG5ndXnDqm4gdOG6r2MgduG6q24gY8OzIHRo4buDIHRo4butIG5oaeG7gXUgIgogICAgICAgICJi
4bqjbiBuacOqbSBwaG9uZyDEkeG7gyBjaOG7jW4gZMOjeSDEkeG7gS4gUGjDqXAgdGjhu60gdHLDqm4gZOG7ryBsaeG7h3UgZ2nh
uqMgKGPDuW5nIG3DoyBjYW0ga+G6v3QsIGPDuW5nIHPhu5EgTklTVCwgNCBi4bqjbiBuacOqbSBwaG9uZyBjaG8gNCAiCiAgICAg
ICAgImTDo3kgxJHhu4Ega2jDoWMgbmhhdSwgxJHhu4F1IMSRxrDhu6NjIHNjcmlwdCBiw6FvIGto4bubcCkgY2hvIHRo4bqleSB2
aeG7h2MgbsOgeSBsw6BtIMSRxrDhu6NjOyBs4bujaSB04buRaSDEkWEgxrDhu5tjIGtob+G6o25nICswLDAwMiBNYWNyby1GMSB2
w6wgIgogICAgICAgICIyMCDEkeG7gSBn4bqnbiBuaMawIGdp4buRbmcgbmhhdS5cbiIKICAgICAgICAiLSBNw6MgZMOybmcgY3Xh
u5FpIG5o4bqtdCBrw70gY2jGsGEgxJHGsOG7o2MgbMawdSBnaeG7ryDEkeG7mWMgbOG6rXAsIG7Dqm4gduG7gSBuZ3V5w6puIHTh
uq9jIHRvw6BuIGLhu5kgbmjhuq10IGvDvSB24bqrbiBjw7MgdGjhu4MgYuG7iyB2aeG6v3QgbOG6oWkgY2hvICIKICAgICAgICAi
bmjhuqV0IHF1w6FuIG3DoCBzY3JpcHQga2jDtG5nIHBow6F0IGhp4buHbjsgY8OhYyBtw6Mg4bufIHRo4bq7IEtp4buDbSB0cmEg
xJHhu5ljIGzhuq1wIGNo4bq3biDEkcaw4bujYyB2aeG7h2MgbsOgeSBraGkgxJHDoyDEkcaw4bujYyBsxrB1IGdp4buvIMSR4buZ
YyBs4bqtcC5cbiIKICAgICAgICAiLSBDw6FjIGzhuqduIHRoaSB0aOG6rXQgY2jhuqF5IGLhurFuZyBkw7JuZyBs4buHbmggdHLD
qm4gbcOheSBj4bunYSBuaMOzbTsgdHJhbmcgbsOgeSBjaOG7iSBoaeG7g24gdGjhu4sgdsOgIGtp4buDbSB0cmEga+G6v3QgcXXh
uqMuIFRoaSB0aOG7rSAiCiAgICAgICAgInRyw6puIHdlYiDhu58gdHJhbmcgUGjDsm5nIHRoaTogdOG7sSB0aGkgKGtobyDEkeG7
gSBkaeG7hW4gdOG6rXAsIGtow7RuZyB0w61uaCB2w6BvIGvhur90IHF14bqjIHRoaSB0aOG6rXQpLiIpCiAgICB0cCA9IHNvcnRl
ZChnbG9iLmdsb2Iob3MucGF0aC5qb2luKFBULCAidGh1X3BoYSIsICJrZXRfcXVhX3RodV9waGFfKi50eHQiKSkpCiAgICBpZiB0
cDoKICAgICAgICB3aXRoIHN0LmV4cGFuZGVyKGYiS+G6v3QgcXXhuqMgdGjhu60gcGjDoSB0csOqbiBi4bqjbiBzYW8ga2hvIGRp
4buFbiB04bqtcCAoe29zLnBhdGguYmFzZW5hbWUodHBbLTFdKX0pIik6CiAgICAgICAgICAgICMgVOG7h3AgZG8gdGh1X3BoYV9k
aWVuX3RhcC5weSBnaGkgdHLDqm4gV2luZG93cyBjw7MgY+G6oyBcclxyXG4gKHRow6BuaCBt4buZdCBkw7JuZyB0cuG7kW5nIHNh
dSBt4buXaSBkw7JuZyk6IGfhu5lwIHbhu4EgXG4gdHLGsOG7m2Mga2hpIGhp4buHbi4KICAgICAgICAgICAgd2l0aCBvcGVuKHRw
Wy0xXSwgZW5jb2Rpbmc9InV0Zi04IiwgZXJyb3JzPSJyZXBsYWNlIiwgbmV3bGluZT0iIikgYXMgZjoKICAgICAgICAgICAgICAg
IHN0LmNvZGUocmUuc3ViKHIiXHIrXG4/IiwgIlxuIiwgZi5yZWFkKCkpLCBsYW5ndWFnZT0idGV4dCIpCg==
"""


def thay_trang7_web(g, demo):
    duong = "trang/7_Phong_thi_kin.py"
    mo_ta = ("thay cả trang bằng bản web 25/11: không nhắc kênh nhắn tin, thầy hay người ngoài nhóm; "
             "thẻ Cách thi và giới hạn viết lại")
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
