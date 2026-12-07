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
  - (28–29/11, lần 9–11) bản web sửa giao diện theo góp ý: số kiểu Việt Nam ở mọi trang và biểu đồ, thanh trạng thái
    riêng cho nhóm Kiểm chứng, nút Tổng quan SOC 2 hàng, thẻ số và sơ đồ luồng co theo khung, bảng rộng và
    làm tròn, biểu đồ SHAP nền tối theo lớp, đường dẫn ngắn ở Buồng kiểm chứng và trong nhật ký gốc, ô tải tệp 20 MB;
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
# 28/11: bộ cài đổi tên trên máy (tiêu đề Buồng kiểm chứng độc lập) cho mã này; cả hai bản đều được thay bằng bản web.
TRANG7_GOC_DS = (TRANG7_GOC, "2adf7532cf80be079d50668c12d728ba81ad9dddfe4910e56ec6eb6c49e166d8")
TRANG7_WEB = """
IiIiQnXhu5NuZyBraeG7g20gY2jhu6luZyDEkeG7mWMgbOG6rXAgKHRyxrDhu5tjIGfhu41pIGzDoCBQaMOybmcgdGhpIGvDrW4p
OiBtw7QgaMOsbmggSEdCX0IgxJHDoyBraMOzYSDEkWkgdGhpIHRyw6puIGtobyAyMCDEkeG7gSBuacOqbSBwaG9uZyBs4bqleSB0
4burIGPDoWMgdOG7h3AgY2jGsGEgdOG7q25nIGTDuW5nICgxOS8xMS8yMDI2KS4KVHJhbmcgY2jhu4kgxJDhu4xDIG5o4bqtdCBr
w70sIGvhur90IHF14bqjIHbDoCBz4buRIE5JU1QgxJHDoyBsxrB1IGRvIHBob25nX3RoaS5weSB2w6AgbGF5X3NvX25pc3QucHkg
Z2hpIHJhOyBraMO0bmcgZ2hpIGfDrCB2w6BvIGtobyB0aGkuCk7DunQga2nhu4NtIHRyYSBn4buNaSBzY3JpcHQga2nhu4NtIHRy
YSDEkeG7mWMgbOG6rXAga2llbV90cmFfcGhvbmdfdGhpLnB5IChjaOG7iSBkw7luZyB0aMawIHZp4buHbiBjaHXhuqluKTsgcGjh
uqduIHRo4butIHPhu61hIGNo4buJIGzDoG0gdHLDqm4gYuG6o24gc2FvIHThuqFtLgpHaGkgY2jDuiBj4bunYSBuaMOzbSAobOG6
p24ga2jDtG5nIHTDrW5oLCBnaeG7nSBiw6FvIHRyxrDhu5tjLCBtw6MgxJHDoyBnaGkpIMSR4buNYyB04burIGdoaV9jaHVfdGhp
X3RoYXQuanNvbiwgbuG6sW0gbmdvw6BpIGtobyB0aGkuCkLhuqNuIHdlYiAoZ29tX2RlbW9fbGVuX3dlYi5weSwgMjUvMTEpOiBr
aMO0bmcgbmjhuq9jIHTDqm4ga8Oqbmggbmjhuq9uIHRpbiBoYXkgbmfGsOG7nWkgbmjhuq1uOyB0aOG6uyBDw6FjaCB0aGkgdsOg
IGdp4bubaSBo4bqhbiB2aeG6v3QgbOG6oWkuIiIiCmltcG9ydCBkYXRldGltZQppbXBvcnQgZ2xvYgppbXBvcnQgaGFzaGxpYgpp
bXBvcnQganNvbgppbXBvcnQgb3MKaW1wb3J0IHJlCmltcG9ydCBzaHV0aWwKaW1wb3J0IHN1YnByb2Nlc3MKaW1wb3J0IHN5cwpp
bXBvcnQgdGVtcGZpbGUKCmltcG9ydCBwYW5kYXMgYXMgcGQKaW1wb3J0IHN0cmVhbWxpdCBhcyBzdAoKaW1wb3J0IHVpX2NvbW1v
biBhcyB1aQoKUFQgPSBvcy5lbnZpcm9uLmdldCgiWEFJSURTX1BIT05HX1RISSIsIHIiRDpcZG9hblxwaG9uZ190aGkiKQpLSE8g
PSBvcy5wYXRoLmpvaW4oUFQsICJ0aGF0IikKTkhBVF9LWSA9IG9zLnBhdGguam9pbihLSE8sICJuaGF0X2t5Lmpzb25sIikKTklT
VF9ESVIgPSBvcy5wYXRoLmpvaW4oUFQsICJuaXN0IikKS0lFTV9UUkEgPSBvcy5wYXRoLmpvaW4oUFQsICJraWVtX3RyYV9waG9u
Z190aGkucHkiKQpHSElfQ0hVID0gb3MucGF0aC5qb2luKFBULCAiZ2hpX2NodV90aGlfdGhhdC5qc29uIikKTUFVX05JU1QgPSBy
ZS5jb21waWxlKHIiXm5pc3QtKFxkKyktKFxkKyk6KFswLTlBLUZhLWZdezEyOH0pJCIpCkxPUDQgPSBbIkJlbmlnbiIsICJERG9T
IiwgIkRvUyIsICJNaXJhaSJdCkNISV9TTyA9IFsoIk1hY3JvLUYxIGLhu5FuIGzhu5twIiwgIm1hY3JvX2YxIiksICgiQWNjdXJh
Y3kiLCAiYWNjdXJhY3kiKSwgKCJCw6FvIMSR4buZbmcgZ2nhuqMiLCAiYmFvX2RvbmdfZ2lhIiksCiAgICAgICAgICAoIlBow6F0
IGhp4buHbiB04bqlbiBjw7RuZyIsICJ0eV9sZV9waGF0X2hpZW4iKSwgKCJSZWNhbGwgQmVuaWduIiwgInJlY2FsbF9CZW5pZ24i
KSwgKCJSZWNhbGwgRERvUyIsICJyZWNhbGxfRERvUyIpLAogICAgICAgICAgKCJSZWNhbGwgRG9TIiwgInJlY2FsbF9Eb1MiKSwg
KCJEb1MgYuG7iyDEkW/DoW4gdGjDoG5oIEREb1MiLCAiZG9zX3RoYW5oX2Rkb3MiKSwgKCJSZWNhbGwgTWlyYWkiLCAicmVjYWxs
X01pcmFpIildClRFTl9DT1QgPSB7ImxhbiI6ICJM4bqnbiIsICJkZSI6ICLEkOG7gSIsICJtYWNyb19mMSI6ICJNYWNyby1GMSIs
ICJhY2N1cmFjeSI6ICJBY2N1cmFjeSIsICJiYW9fZG9uZ19naWEiOiAiQsOhbyDEkeG7mW5nIGdp4bqjIiwKICAgICAgICAgICAi
dHlfbGVfcGhhdF9oaWVuIjogIlBow6F0IGhp4buHbiIsICJkb3NfdGhhbmhfZGRvcyI6ICJEb1PihpJERG9TIiwgInJlY2FsbF9C
ZW5pZ24iOiAiUmVjYWxsIEJlbmlnbiIsCiAgICAgICAgICAgInJlY2FsbF9ERG9TIjogIlJlY2FsbCBERG9TIiwgInJlY2FsbF9E
b1MiOiAiUmVjYWxsIERvUyIsICJyZWNhbGxfTWlyYWkiOiAiUmVjYWxsIE1pcmFpIn0KCgpkZWYgZG9jX2pzb24ocGF0aCk6CiAg
ICB0cnk6CiAgICAgICAgd2l0aCBvcGVuKHBhdGgsIGVuY29kaW5nPSJ1dGYtOC1zaWciKSBhcyBmOgogICAgICAgICAgICByZXR1
cm4ganNvbi5sb2FkKGYpCiAgICBleGNlcHQgRXhjZXB0aW9uOgogICAgICAgIHJldHVybiBOb25lCgoKQHN0LmNhY2hlX2RhdGEo
c2hvd19zcGlubmVyPUZhbHNlKQpkZWYgZG9jX25oYXRfa3kocGF0aCwgbXRpbWUpOgogICAgd2l0aCBvcGVuKHBhdGgsIGVuY29k
aW5nPSJ1dGYtOCIpIGFzIGY6CiAgICAgICAgcmV0dXJuIFtqc29uLmxvYWRzKGQpIGZvciBkIGluIGYgaWYgZC5zdHJpcCgpXQoK
CmRlZiBzaGEyNTZfdGVwKHBhdGgpOgogICAgaCA9IGhhc2hsaWIuc2hhMjU2KCkKICAgIHdpdGggb3BlbihwYXRoLCAicmIiKSBh
cyBmOgogICAgICAgIGZvciBraCBpbiBpdGVyKGxhbWJkYTogZi5yZWFkKDEgPDwgMjApLCBiIiIpOgogICAgICAgICAgICBoLnVw
ZGF0ZShraCkKICAgIHJldHVybiBoLmhleGRpZ2VzdCgpCgoKZGVmIHZuKHgsIGs9NCk6CiAgICByZXR1cm4gIuKAkyIgaWYgeCBp
cyBOb25lIG9yIHBkLmlzbmEoeCkgZWxzZSBmInt4Oi57a31mfSIucmVwbGFjZSgiLiIsICIsIikKCgpkZWYgbmdoaW4obik6CiAg
ICByZXR1cm4gZiJ7aW50KG4pOix9Ii5yZXBsYWNlKCIsIiwgIi4iKQoKClRaX05LID0gZGF0ZXRpbWUudGltZXpvbmUoZGF0ZXRp
bWUudGltZWRlbHRhKGhvdXJzPTcpKSAgICMgbmjhuq10IGvDvSBnaGkgdGhlbyDEkeG7k25nIGjhu5MgbcOheSBuaMOzbSDhu58g
Vmnhu4d0IE5hbSwga2jDtG5nIGvDqG0gbcO6aSBnaeG7nQoKCmRlZiBnaW9fbmsobHVjKToKICAgICIiIkdp4budIHRyb25nIG5o
4bqtdCBrw70gKGtow7RuZyBrw6htIG3DumkgZ2nhu50pIGhp4buDdSBsw6AgZ2nhu50gbcOheSBuaMOzbSArMDc6MDAsIMSR4buD
IHRyYW5nIGNo4bqheSDhu58gbcOheSBtw7ppIGdp4budIGtow6FjIHbhuqtuIMSRw7puZy4iIiIKICAgIHQgPSBkYXRldGltZS5k
YXRldGltZS5mcm9taXNvZm9ybWF0KGx1YykKICAgIHJldHVybiB0LnJlcGxhY2UodHppbmZvPVRaX05LKSBpZiB0LnR6aW5mbyBp
cyBOb25lIGVsc2UgdC5hc3RpbWV6b25lKFRaX05LKQoKCmRlZiBjYW9fYmFuZyhuKToKICAgICIiIkNoaeG7gXUgY2FvIChweCkg
xJHhu4MgYuG6o25nIGhp4buHbiDEkeG7pyBuIGTDsm5nLCBraMO0bmcgcGjhuqNpIGN14buZbiB0cm9uZyBi4bqjbmcgKG3hu5dp
IGTDsm5nIDM1IHB4LCBj4buZbmcgZMOybmcgdGnDqnUgxJHhu4EpLiIiIgogICAgcmV0dXJuIDM1ICogKG4gKyAxKSArIDMKCgpk
ZWYgZ2lvKGx1Yyk6CiAgICB0cnk6CiAgICAgICAgcmV0dXJuIGRhdGV0aW1lLmRhdGV0aW1lLmZyb21pc29mb3JtYXQobHVjKS5z
dHJmdGltZSgiJUg6JU06JVMiKQogICAgZXhjZXB0IEV4Y2VwdGlvbjoKICAgICAgICByZXR1cm4gIuKAkyIKCgpkZWYgY2hheV9r
aWVtX3RyYSh0aHVfbXVjLCB0aGVtKToKICAgICIiIkfhu41pIHNjcmlwdCBraeG7g20gdHJhIMSR4buZYyBs4bqtcCBi4bqxbmcg
Y2jDrW5oIFB5dGhvbiDEkWFuZyBjaOG6oXkgZGVtbzsgdHLhuqMgduG7gSAobcOjIHRob8OhdCwgdG/DoG4gYuG7mSBjaOG7ryBz
Y3JpcHQgaW4gcmEpLiIiIgogICAgZW52ID0gZGljdChvcy5lbnZpcm9uLCBQWVRIT05JT0VOQ09ESU5HPSJ1dGYtOCIpCiAgICB0
cnk6CiAgICAgICAgciA9IHN1YnByb2Nlc3MucnVuKFtzeXMuZXhlY3V0YWJsZSwgS0lFTV9UUkEsIHRodV9tdWNdICsgdGhlbSwg
Y2FwdHVyZV9vdXRwdXQ9VHJ1ZSwgdGV4dD1UcnVlLCBlbmNvZGluZz0idXRmLTgiLAogICAgICAgICAgICAgICAgICAgICAgICAg
ICBlcnJvcnM9InJlcGxhY2UiLCBlbnY9ZW52LCB0aW1lb3V0PTYwMCkKICAgIGV4Y2VwdCBFeGNlcHRpb24gYXMgZXg6CiAgICAg
ICAgcmV0dXJuIC0xLCBmIktow7RuZyBjaOG6oXkgxJHGsOG7o2Mgc2NyaXB0IGtp4buDbSB0cmE6IHt0eXBlKGV4KS5fX25hbWVf
X306IHtleH0iCiAgICByZXR1cm4gci5yZXR1cm5jb2RlLCAoci5zdGRvdXQgb3IgIiIpICsgKHIuc3RkZXJyIG9yICIiKQoKCmRl
ZiBrZXRfbHVhbihvdXQpOgogICAgbSA9IHJlLnNlYXJjaChyIkvhur5UIExV4bqsTjogKFxkKykgxJDhuqBUIFx8IChcZCspIFNB
SSBcfCAoXGQrKSBMxq9VIMOdIiwgb3V0IG9yICIiKQogICAgcmV0dXJuIHR1cGxlKGludCh4KSBmb3IgeCBpbiBtLmdyb3Vwcygp
KSBpZiBtIGVsc2UgTm9uZQoKCmRlZiBzdWFfbW90X2NodV9zbyhkb25nKToKICAgICIiIlTEg25nIMSRw7puZyBt4buZdCBjaOG7
ryBz4buRIHRyb25nIGTDsm5nIG5o4bqtdCBrw706IGNo4buvIHPhu5EgxJHhuqd1IHNhdSBk4bqldSBwaOG6qXkgY+G7p2EgTWFj
cm8tRjEgbuG6v3UgbMOgIGTDsm5nIGvhur90IHF14bqjLCBu4bq/dSBraMO0bmcgdGjDrAogICAgY2jhu68gc+G7kSDEkeG6p3Ug
dGnDqm4gdHJvbmcgcGjhuqduIG7hu5lpIGR1bmcuIFRy4bqjIHbhu4EgKGTDsm5nIG3hu5tpLCB24buLIHRyw60gxJHDoyBz4but
YSkgaG/hurdjIChOb25lLCBOb25lKS4iIiIKICAgIG0gPSByZS5zZWFyY2gocicibWFjcm9fZjEiOiBcZFwuKFxkKScsIGRvbmcp
CiAgICBpZiBtOgogICAgICAgIHZ0ID0gbS5zdGFydCgxKQogICAgZWxzZToKICAgICAgICBuZCA9IGRvbmcuZmluZCgnIm5vaV9k
dW5nIicpCiAgICAgICAgbTIgPSByZS5zZWFyY2gociJcZCIsIGRvbmdbbmQ6XSkgaWYgbmQgPj0gMCBlbHNlIE5vbmUKICAgICAg
ICBpZiBub3QgbTI6CiAgICAgICAgICAgIHJldHVybiBOb25lLCBOb25lCiAgICAgICAgdnQgPSBuZCArIG0yLnN0YXJ0KCkKICAg
IHJldHVybiBkb25nWzp2dF0gKyBzdHIoKGludChkb25nW3Z0XSkgKyAxKSAlIDEwKSArIGRvbmdbdnQgKyAxOl0sIHZ0CgoKdWku
aW5qZWN0X2NzcygpCkUgPSBkb2NfbmhhdF9reShOSEFUX0tZLCBvcy5wYXRoLmdldG10aW1lKE5IQVRfS1kpKSBpZiBvcy5wYXRo
LmV4aXN0cyhOSEFUX0tZKSBlbHNlIFtdClRIID0gZG9jX2pzb24ob3MucGF0aC5qb2luKEtITywgInRvbmdfaG9wLmpzb24iKSkK
QksgPSBkb2NfanNvbihvcy5wYXRoLmpvaW4oS0hPLCAiYmFuZ19rZS5qc29uIikpIG9yIHt9CkdDID0gZG9jX2pzb24oR0hJX0NI
VSkgb3Ige30KS1QgPSB7aW50KGspOiB2IGZvciBrLCB2IGluIChHQy5nZXQoImxhbl9raG9uZ190aW5oIikgb3Ige30pLml0ZW1z
KCl9ClpBTE8gPSB7aW50KGspOiB2IGZvciBrLCB2IGluIChHQy5nZXQoImdpb19ndWlfemFsbyIpIG9yIHt9KS5pdGVtcygpfQoK
YnVvYyA9IHt9CmZvciBlIGluIEU6CiAgICBuZCA9IGUuZ2V0KCJub2lfZHVuZyIpCiAgICBpZiBpc2luc3RhbmNlKG5kLCBkaWN0
KSBhbmQgImxhbiIgaW4gbmQ6CiAgICAgICAgYnVvYy5zZXRkZWZhdWx0KG5kWyJsYW4iXSwge30pW2VbImxvYWkiXV0gPSBlCm5n
YXkgPSBuZXh0KChlWyJsdWMiXVs6MTBdIGZvciBlIGluIEUgaWYgZS5nZXQoImxvYWkiKSA9PSAiY2FtX2tldCIpLCAiIikKZGYg
PSBwZC5EYXRhRnJhbWUoKFRIIG9yIHt9KS5nZXQoImNhY19sYW4iKSBvciBbXSkKbl9sYW4gPSBsZW4oZGYpCnRpbmggPSB+ZGZb
ImxhbiJdLmlzaW4obGlzdChLVCkpIGlmIG5fbGFuIGVsc2UgcGQuU2VyaWVzKGR0eXBlPWJvb2wpCmQxMCA9IGRmW3RpbmhdIGlm
IG5fbGFuIGVsc2UgZGYKCnVpLmhlYWRlcigiQnXhu5NuZyBraeG7g20gY2jhu6luZyDEkeG7mWMgbOG6rXA6IHRoaSB0aOG6rXQg
dHLDqm4gdOG7h3AgbeG7m2kiLAogICAgICAgICAgIk3DtCBow6xuaCBIR0JfQiDEkcOjIGtow7NhIMSRaSB0aGkgdHLDqm4ga2hv
IMSR4buBIG5pw6ptIHBob25nIGzhuqV5IHThu6sgY8OhYyB04buHcCBjaMawYSB04burbmcgZMO5bmcuIMSQ4buBIGPhu6dhIG3h
u5dpIGzhuqduIGRvIHPhu5Egbmfhuqt1IG5oacOqbiAiCiAgICAgICAgICAiY8O0bmcga2hhaSBj4bunYSBOSVNUIHF1eeG6v3Qg
xJHhu4tuaCB2w6AgY2jhu4kgZMO5bmcgbeG7mXQgbOG6p24sIG7Dqm4gbmjDs20ga2jDtG5nIGNo4buNbiDEkcaw4bujYyDEkeG7
gTsgc2NyaXB0IGtp4buDbSB0cmEgcmnDqm5nIHTDrW5oIGzhuqFpIMSRxrDhu6NjICIKICAgICAgICAgICJ04burbmcgYsaw4bub
Yy4gVHJhbmcgY2jhu4kgxJHhu41jIG5o4bqtdCBrw70gdsOgIGvhur90IHF14bqjIGPhu6dhIHBob25nX3RoaS5weS4iLAogICAg
ICAgICAgWygiQnXhu5VpIHRoaSIsICIvIi5qb2luKHJldmVyc2VkKG5nYXkuc3BsaXQoIi0iKSkpIGlmIG5nYXkgZWxzZSAi4oCT
IiksCiAgICAgICAgICAgKCJT4buRIGzhuqduIHRoaSIsIGYie25fbGFufSDCtyB7bGVuKGQxMCl9IMSRw7puZyBxdXkgdHLDrG5o
IiBpZiBuX2xhbiBlbHNlICLigJMiKSwKICAgICAgICAgICAoIktobyDEkeG7gSIsIGYie2xlbihCSy5nZXQoJ2RlJywgW10pKX0g
xJHhu4Egwrcge25naGluKDQgKiBCSy5nZXQoJ2RvbmdfbW9pX2xvcCcsIDApKX0gZMOybmcvxJHhu4EiIGlmIEJLIGVsc2UgIuKA
kyIpXSkKaWYgbm90IEUgb3IgVEggaXMgTm9uZSBvciBub3Qgbl9sYW46CiAgICB1aS5ub3RlKGYiQ2jGsGEgdGjhuqV5IG5o4bqt
dCBrw70gaG/hurdjIHRvbmdfaG9wLmpzb24gdHJvbmcge0tIT30uIENo4bqheSAncHl0aG9uIHBob25nX3RoaS5weSB0b25nLWhv
cCAtLWtobyB0aGF0JywgaG/hurdjIMSR4bq3dCBiaeG6v24gIgogICAgICAgICAgICAibcO0aSB0csaw4budbmcgWEFJSURTX1BI
T05HX1RISSB0cuG7jyB04bubaSB0aMawIG3hu6VjIHBob25nX3RoaSAobeG6t2MgxJHhu4tuaCBEOlxcZG9hblxccGhvbmdfdGhp
KSBy4buTaSBt4bufIGzhuqFpIHRyYW5nLiIsICJ3YXJuIikKICAgIHN0LnN0b3AoKQoKeWV1X25oYXQgPSBtaW4oKGMgZm9yIGMg
aW4gTE9QNCBpZiBmInJlY2FsbF97Y30iIGluIGQxMC5jb2x1bW5zKSwga2V5PWxhbWJkYSBjOiBkMTBbZiJyZWNhbGxfe2N9Il0u
bWVhbigpLCBkZWZhdWx0PSIiKQp1aS5zdHJpcChbCiAgICAoIk1hY3JvLUYxIGLhu5FuIGzhu5twIiwgdm4oZDEwWyJtYWNyb19m
MSJdLm1lYW4oKSksIGYiwrEge3ZuKGQxMFsnbWFjcm9fZjEnXS5zdGQoZGRvZj0xKSl9IMK3IHtsZW4oZDEwKX0gbOG6p24iLCAi
aW5mbyIpLAogICAgKCJQaMOhdCBoaeG7h24gdOG6pW4gY8O0bmciLCB2bihkMTBbInR5X2xlX3BoYXRfaGllbiJdLm1lYW4oKSks
ICJERG9TLCBEb1MsIE1pcmFpIGfhu5lwIGzhuqFpIiwgIm9rIiksCiAgICAoIkLDoW8gxJHhu5luZyBnaeG6oyIsIHZuKGQxMFsi
YmFvX2RvbmdfZ2lhIl0ubWVhbigpKSwgIkJlbmlnbiBjw7luZyB04buHcCB24bubaSB0ZXN0IGN14buRaSIsICJhbGVydCIpLAog
ICAgKCJSZWNhbGwgRG9TIiwgdm4oZDEwWyJyZWNhbGxfRG9TIl0ubWVhbigpKSwgImzhu5twIHnhur91IG5o4bqldCIgaWYgeWV1
X25oYXQgPT0gIkRvUyIgZWxzZSAiIiwgIndhcm4iKSwKICAgICgiRG9TIGLhu4sgxJFvw6FuIHRow6BuaCBERG9TIiwgdm4oZDEw
WyJkb3NfdGhhbmhfZGRvcyJdLm1lYW4oKSksICIiLCAiYWxlcnQiKSwKICAgICgiUmVjYWxsIEREb1MgwrcgTWlyYWkiLCBmInt2
bihkMTBbJ3JlY2FsbF9ERG9TJ10ubWVhbigpLCAzKX0gwrcge3ZuKGQxMFsncmVjYWxsX01pcmFpJ10ubWVhbigpLCAzKX0iLCAi
IiwgIm9rIiksCl0pCnVpLm5vdGUoIkvhur90IHF14bqjIGNow61uaCB0aOG7qWMgY+G7p2EgY2h1ecOqbiDEkeG7gSB24bqrbiBs
w6AgdGVzdCBjdeG7kWkgbmfDoHkgMTAvMTEgKHRyYW5nIEvhur90IHF14bqjIGN14buRaSk7IMSR4bujdCB0aGkgMTkvMTEg4buf
IHRyYW5nIG7DoHkgbMOgIHRo4buxYyBuZ2hp4buHbSBi4buVIHN1bmcgdHLDqm4gdOG7h3AgIgogICAgICAgICJk4buxIHBow7Ju
Zy4gxJDhu4EgY2jhu4kgY8OzIGLhu5FuIGzhu5twIHTDoWNoIHRoZW8gdOG7h3AgbsOqbiBNYWNyby1GMSBi4buRbiBs4bubcCBr
aMO0bmcgc28gdHLhu7FjIHRp4bq/cCDEkcaw4bujYyB24bubaSBNYWNyby1GMSB0w6FtIGzhu5twIGPhu6dhIHRlc3QgY3Xhu5Fp
OyAiCiAgICAgICAgInNvIGPDuW5nIGPDoWNoIGNo4bqlbSDhu58gdGjhursgU28gduG7m2kgZGnhu4VuIHThuq1wLiIKICAgICAg
ICArIChmIiBM4bqnbiB7JywgJy5qb2luKHN0cih4KSBmb3IgeCBpbiBzb3J0ZWQoS1QpKX0ga2jDtG5nIHTDrW5oIHbDoG8gdHJ1
bmcgYsOsbmggKGzDvSBkbyDhu58gYuG6o25nIHThu6tuZyBs4bqnbikuIiBpZiBLVCBlbHNlICIiKSkKClRFTiA9IFsiS+G6v3Qg
cXXhuqMgdOG7q25nIGzhuqduIiwgIlNvIHbhu5tpIGRp4buFbiB04bqtcCIsICJUcsOsbmggdOG7sSB2w6Agc+G7kSBOSVNUIiwg
Iktp4buDbSB0cmEgxJHhu5ljIGzhuq1wIiwgIlRo4butIHPhu61hIG5o4bqtdCBrw70iLCAiQ8OhY2ggdGhpIHbDoCBnaeG7m2kg
aOG6oW4iXQp0YWJzID0gZGljdCh6aXAoVEVOLCBzdC50YWJzKFRFTikpKQoKIyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0ga+G6v3QgcXXhuqMgdOG7q25nIGzhuqduCndpdGggdGFic1si
S+G6v3QgcXXhuqMgdOG7q25nIGzhuqduIl06CiAgICB1aS5zZWN0aW9uKCJL4bq/dCBxdeG6oyB04burbmcgbOG6p24gdGhpIiwg
Ik3hu5dpIGzhuqduIG3hu5l0IMSR4buBIGtow6FjIG5oYXUuIEzhuqduIGtow7RuZyB0w61uaCB24bqrbiBoaeG7h24gxJHhu6cg
a+G6v3QgcXXhuqMuIikKICAgIHYgPSBkZi5yZW5hbWUoY29sdW1ucz1URU5fQ09UKQogICAgdi5pbnNlcnQoMiwgIlTDrW5oIiwg
WyJjw7MiIGlmIHQgZWxzZSAia2jDtG5nKiIgZm9yIHQgaW4gdGluaF0pCiAgICBzbyA9IFtjIGZvciBjIGluIFRFTl9DT1QudmFs
dWVzKCkgaWYgYyBub3QgaW4gKCJM4bqnbiIsICLEkOG7gSIpIGFuZCBjIGluIHYuY29sdW1uc10KICAgIGRlZiBfdm5fbyh4KToK
ICAgICAgICB0cnk6CiAgICAgICAgICAgIHJldHVybiB2bihOb25lIGlmIHggaXMgTm9uZSBlbHNlIGZsb2F0KHgpKQogICAgICAg
IGV4Y2VwdCAoVHlwZUVycm9yLCBWYWx1ZUVycm9yKToKICAgICAgICAgICAgcmV0dXJuIHgKICAgIHN0LmRhdGFmcmFtZSh2W1si
TOG6p24iLCAixJDhu4EiLCAiVMOtbmgiXSArIHNvXS5zdHlsZS5mb3JtYXQoe2M6IF92bl9vIGZvciBjIGluIHNvfSksCiAgICAg
ICAgICAgICAgICAgaGlkZV9pbmRleD1UcnVlLCB3aWR0aD0ic3RyZXRjaCIsIGhlaWdodD1jYW9fYmFuZyhsZW4odikpKQogICAg
aWYgS1Q6CiAgICAgICAgc3QuY2FwdGlvbigiKiBLaMO0bmcgdMOtbmggdsOgbyB0cnVuZyBiw6xuaDogIiArICI7ICIuam9pbihm
ImzhuqduIHtsfSAoe0tUW2xdfSkiIGZvciBsIGluIHNvcnRlZChLVCkpICsgIi4iKQogICAgZ2NuID0gc29ydGVkKGdsb2IuZ2xv
Yihvcy5wYXRoLmpvaW4oS0hPLCAia2V0X3F1YSIsICJnaWF5X2NodW5nX25oYW5fbGFuXyoudHh0IikpKQogICAgaWYgZ2NuOgog
ICAgICAgIHdpdGggc3QuZXhwYW5kZXIoZiJYZW0gZ2nhuqV5IGNo4bupbmcgbmjhuq1uIHThu6tuZyBs4bqnbiAoe2xlbihnY24p
fSBnaeG6pXkpIik6CiAgICAgICAgICAgIGNob24gPSBzdC5zZWxlY3Rib3goIkzhuqduIHRoaSIsIGdjbiwga2V5PSJwdF9nY24i
LAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGZvcm1hdF9mdW5jPWxhbWJkYSBxOiAiTOG6p24gIiArIHN0cihpbnQo
b3MucGF0aC5iYXNlbmFtZShxKVsyMDoyM10pKSkKICAgICAgICAgICAgd2l0aCBvcGVuKGNob24sIGVuY29kaW5nPSJ1dGYtOCIs
IGVycm9ycz0icmVwbGFjZSIpIGFzIGY6CiAgICAgICAgICAgICAgICBnY25fdHh0ID0gZi5yZWFkKCkKICAgICAgICAgICAgc3Qu
Y29kZShnY25fdHh0LnJlcGxhY2UoIkfhu61pIG3DoyBkw7JuZyBjdeG7kWkgbsOgeSBjaG8gdGjhuqd5LiBUaOG6p3kga2nhu4Nt
IHRyYSBi4bqxbmc6IiwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIk3DoyBkw7JuZyBjdeG7kWkgZMO5bmcg
xJHhu4MgxJHhu5FpIGNoaeG6v3UuIEtp4buDbSB0cmEgYuG6sW5nOiIpLCBsYW5ndWFnZT0idGV4dCIpCiAgICAgICAgICAgIHN0
LmNhcHRpb24oIkdp4bqleSBjaOG7qW5nIG5o4bqtbiBkbyBjaMawxqFuZyB0csOsbmggdGhpIGluIHNhdSBt4buXaSBs4bqnbiB0
aGkuIELhuqNuIGhp4buDbiB0aOG7iyBnaeG7ryBuZ3V5w6puIG3hu41pIHPhu5EgbGnhu4d1IHbDoCBtw6MsICIKICAgICAgICAg
ICAgICAgICAgICAgICAiY2jhu4kgdmnhur90IGfhu41uIGPDonUgaMaw4bubbmcgZOG6q24g4bufIGN14buRaSBnaeG6pXk7IHNj
cmlwdCBraeG7g20gdHJhIMSR4buRaSBjaGnhur91IHThu6tuZyBkw7JuZyBj4bunYSB04buHcCBnaeG6pXkgZ+G7kWMgIgogICAg
ICAgICAgICAgICAgICAgICAgICJ24bubaSBuaOG6rXQga8O9IHbDoCB04buHcCBr4bq/dCBxdeG6oy4iKQogICAgdWkuc2VjdGlv
bigiVOG7lW5nIGjhu6NwIiwgZiJUcnVuZyBiw6xuaCDCsSDEkeG7mSBs4buHY2ggY2h14bqpbjoge2xlbihkMTApfSBs4bqnbiDE
kcO6bmcgcXV5IHRyw6xuaCB2w6AgY+G6oyB7bl9sYW59IGzhuqduLiIpCiAgICBoYW5nID0gW10KICAgIGZvciBuaGFuLCBjIGlu
IENISV9TTzoKICAgICAgICBpZiBjIGluIGRmLmNvbHVtbnM6CiAgICAgICAgICAgIGhhbmcuYXBwZW5kKHsiQ2jhu4kgc+G7kSI6
IG5oYW4sCiAgICAgICAgICAgICAgICAgICAgICAgICBmIntsZW4oZDEwKX0gbOG6p24gxJHDum5nIHF1eSB0csOsbmgiOiBmInt2
bihkMTBbY10ubWVhbigpKX0gwrEge3ZuKGQxMFtjXS5zdGQoZGRvZj0xKSl9IiwKICAgICAgICAgICAgICAgICAgICAgICAgICJU
aOG6pXAgbmjhuqV0IOKAkyBjYW8gbmjhuqV0IjogZiJ7dm4oZDEwW2NdLm1pbigpKX0g4oCTIHt2bihkMTBbY10ubWF4KCkpfSIs
CiAgICAgICAgICAgICAgICAgICAgICAgICBmIkPhuqMge25fbGFufSBs4bqnbiI6IGYie3ZuKGRmW2NdLm1lYW4oKSl9IMKxIHt2
bihkZltjXS5zdGQoZGRvZj0xKSl9In0pCiAgICBzdC5kYXRhZnJhbWUocGQuRGF0YUZyYW1lKGhhbmcpLCBoaWRlX2luZGV4PVRy
dWUsIHdpZHRoPSJzdHJldGNoIikKICAgIGltcG9ydCBhbHRhaXIgYXMgYWx0CiAgICBjb3RfciA9IFtmInJlY2FsbF97Y30iIGZv
ciBjIGluIExPUDQgaWYgZiJyZWNhbGxfe2N9IiBpbiBkZi5jb2x1bW5zXQogICAgZGwgPSBkZi5tZWx0KGlkX3ZhcnM9WyJsYW4i
XSwgdmFsdWVfdmFycz1jb3RfciwgdmFyX25hbWU9Ikzhu5twIiwgdmFsdWVfbmFtZT0iUmVjYWxsIikKICAgIGRsWyJM4bubcCJd
ID0gZGxbIkzhu5twIl0uc3RyLnJlcGxhY2UoInJlY2FsbF8iLCAiIiwgcmVnZXg9RmFsc2UpCiAgICBzdC5hbHRhaXJfY2hhcnQo
CiAgICAgICAgYWx0LkNoYXJ0KGRsKS5tYXJrX2xpbmUocG9pbnQ9VHJ1ZSkuZW5jb2RlKAogICAgICAgICAgICB4PWFsdC5YKCJs
YW46TyIsIHRpdGxlPSJM4bqnbiB0aGkiLCBheGlzPWFsdC5BeGlzKGxhYmVsQW5nbGU9MCkpLAogICAgICAgICAgICB5PWFsdC5Z
KCJSZWNhbGw6USIsIHNjYWxlPWFsdC5TY2FsZShkb21haW49WzAsIDFdKSksCiAgICAgICAgICAgIGNvbG9yPWFsdC5Db2xvcigi
TOG7m3A6TiIsIHNjYWxlPWFsdC5TY2FsZShkb21haW49TE9QNCwgcmFuZ2U9WyIjOUFBN0I0IiwgdWkuVEVBTCwgdWkuQUxFUlQs
IHVpLk9LXSkpLAogICAgICAgICAgICB0b29sdGlwPVthbHQuVG9vbHRpcCgibGFuOk8iLCB0aXRsZT0iTOG6p24iKSwgIkzhu5tw
IiwgYWx0LlRvb2x0aXAoIlJlY2FsbDpRIiwgZm9ybWF0PSIuNGYiKV0pLnByb3BlcnRpZXMoaGVpZ2h0PTMwMCksCiAgICAgICAg
d2lkdGg9InN0cmV0Y2giKQogICAgdWkubm90ZSgiQ8OhYyBs4bqnbiBy4bqldCBzw6F0IG5oYXUgdsOsIDIwIMSR4buBIMSR4buB
dSB0cuG7mW4gdOG7qyBjw7luZyAzMSB04buHcCBuZ3Xhu5NuLiDEkOG7mSBs4buHY2ggbmjhu48gY2jhu4kgcGjhuqNuIMOhbmgg
dmnhu4djIHLDunQgZMOybmcsIGtow7RuZyBwaOG6o24gw6FuaCAiCiAgICAgICAgICAgICJraMOhYyBiaeG7h3QgZ2nhu69hIGPD
oWMgdOG7h3AsIG7Dqm4gY8OhYyBs4bqnbiB0aGkga2jDtG5nIHBo4bqjaSBjw6FjIHThuq1wIHRlc3QgxJHhu5ljIGzhuq1wLiIp
CgojIC0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLSBzbyB2
4bubaSBkaeG7hW4gdOG6rXAKd2l0aCB0YWJzWyJTbyB24bubaSBkaeG7hW4gdOG6rXAiXToKICAgIERUSCA9IGRvY19qc29uKG9z
LnBhdGguam9pbihQVCwgImRpZW5fdGFwIiwgInRvbmdfaG9wLmpzb24iKSkKICAgIHVpLnNlY3Rpb24oIlNvIHbhu5tpIGRp4buF
biB04bqtcCB0csOqbiDEkeG7gSBs4bqleSB04burIHRlc3QgY3Xhu5FpIiwKICAgICAgICAgICAgICAgIkPDuW5nIG3DtCBow6xu
aCwgY8O5bmcgc2NyaXB0IGNo4bqlbSwgY8O5bmcgY+G7oSDEkeG7gSAoNS4wMDAgZMOybmcgbeG7l2kgbOG7m3ApLiBEaeG7hW4g
dOG6rXAgZMO5bmcgxJHhu4EgY2hpYSB04burIGPDoWMgdOG7h3AgY+G7p2EgdGVzdCBjdeG7kWkgIgogICAgICAgICAgICAgICAi
bmfDoHkgMTAvMTE7IHRoaSB0aOG6rXQgZMO5bmcgdOG7h3AgZOG7sSBwaMOybmcgY2jGsGEgdOG7q25nIGTDuW5nLiIpCiAgICBp
ZiBub3QgRFRIOgogICAgICAgIHVpLm5vdGUoIkNoxrBhIHRo4bqleSB0b25nX2hvcC5qc29uIGPhu6dhIGtobyBkaeG7hW4gdOG6
rXAuIENo4bqheSAncHl0aG9uIHBob25nX3RoaS5weSB0b25nLWhvcCAtLWtobyBkaWVuX3RhcCcgcuG7k2kgbeG7nyBs4bqhaSB0
cmFuZy4iLCAid2FybiIpCiAgICBlbHNlOgogICAgICAgIHRrID0gRFRILmdldCgidGhvbmdfa2UiKSBvciB7fQogICAgICAgIG5f
ZHQgPSBEVEguZ2V0KCJzb19sYW4iLCAwKQogICAgICAgIGhhbmcgPSBbXQogICAgICAgIGZvciBuaGFuLCBjIGluIENISV9TTzoK
ICAgICAgICAgICAgaWYgYyBpbiB0ayBhbmQgYyBpbiBkZi5jb2x1bW5zIGFuZCBjIG5vdCBpbiAoImFjY3VyYWN5IiwgInR5X2xl
X3BoYXRfaGllbiIpOgogICAgICAgICAgICAgICAgYSwgYiA9IHRrW2NdWyJ0cnVuZ19iaW5oIl0sIGQxMFtjXS5tZWFuKCkKICAg
ICAgICAgICAgICAgIGhhbmcuYXBwZW5kKHsiQ2jhu4kgc+G7kSI6IG5oYW4sIGYiRGnhu4VuIHThuq1wICh7bl9kdH0gxJHhu4Es
IHThu4dwIHRlc3QgY3Xhu5FpKSI6IHZuKGEpLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgIGYiVGhpIHRo4bqtdCAoe2xl
bihkMTApfSBs4bqnbiwgdOG7h3AgbeG7m2kpIjogdm4oYiksICJDaMOqbmgiOiBmIntiIC0gYTorLjRmfSIucmVwbGFjZSgiLiIs
ICIsIil9KQogICAgICAgIHN0LmRhdGFmcmFtZShwZC5EYXRhRnJhbWUoaGFuZyksIGhpZGVfaW5kZXg9VHJ1ZSwgd2lkdGg9InN0
cmV0Y2giKQogICAgICAgIGltcG9ydCBhbHRhaXIgYXMgYWx0CiAgICAgICAgTkdVT04gPSBbIkRp4buFbiB04bqtcDogdOG7h3Ag
dGVzdCBjdeG7kWkiLCAiVGhpIHRo4bqtdDogdOG7h3AgbeG7m2kiXQogICAgICAgIGJkID0gcGQuRGF0YUZyYW1lKFt7Ikzhu5tw
IjogYywgIk5ndeG7k24gxJHhu4EiOiBuZywgIlJlY2FsbCI6IHZhbH0KICAgICAgICAgICAgICAgICAgICAgICAgICAgZm9yIGMg
aW4gTE9QNCBpZiBmInJlY2FsbF97Y30iIGluIHRrIGFuZCBmInJlY2FsbF97Y30iIGluIGRmLmNvbHVtbnMKICAgICAgICAgICAg
ICAgICAgICAgICAgICAgZm9yIG5nLCB2YWwgaW4gKChOR1VPTlswXSwgdGtbZiJyZWNhbGxfe2N9Il1bInRydW5nX2JpbmgiXSks
IChOR1VPTlsxXSwgZDEwW2YicmVjYWxsX3tjfSJdLm1lYW4oKSkpXSkKICAgICAgICBzdC5hbHRhaXJfY2hhcnQoCiAgICAgICAg
ICAgIGFsdC5DaGFydChiZCkubWFya19iYXIoY29ybmVyUmFkaXVzVG9wTGVmdD0zLCBjb3JuZXJSYWRpdXNUb3BSaWdodD0zKS5l
bmNvZGUoCiAgICAgICAgICAgICAgICB4PWFsdC5YKCJM4bubcDpOIiwgc29ydD1MT1A0LCB0aXRsZT1Ob25lLCBheGlzPWFsdC5B
eGlzKGxhYmVsQW5nbGU9MCkpLAogICAgICAgICAgICAgICAgeE9mZnNldD1hbHQuWE9mZnNldCgiTmd14buTbiDEkeG7gTpOIiwg
c29ydD1OR1VPTiksCiAgICAgICAgICAgICAgICB5PWFsdC5ZKCJSZWNhbGw6USIsIHNjYWxlPWFsdC5TY2FsZShkb21haW49WzAs
IDFdKSksCiAgICAgICAgICAgICAgICBjb2xvcj1hbHQuQ29sb3IoIk5ndeG7k24gxJHhu4E6TiIsIHNjYWxlPWFsdC5TY2FsZShk
b21haW49TkdVT04sIHJhbmdlPVsiIzlBQTdCNCIsIHVpLlRFQUxdKSksCiAgICAgICAgICAgICAgICB0b29sdGlwPVsiTOG7m3Ai
LCAiTmd14buTbiDEkeG7gSIsIGFsdC5Ub29sdGlwKCJSZWNhbGw6USIsIGZvcm1hdD0iLjRmIildKS5wcm9wZXJ0aWVzKGhlaWdo
dD0zMjApLAogICAgICAgICAgICB3aWR0aD0ic3RyZXRjaCIpCiAgICAgICAgY2hlbmggPSB7YzogZDEwW2YicmVjYWxsX3tjfSJd
Lm1lYW4oKSAtIHRrW2YicmVjYWxsX3tjfSJdWyJ0cnVuZ19iaW5oIl0KICAgICAgICAgICAgICAgICBmb3IgYyBpbiBMT1A0IGlm
IGYicmVjYWxsX3tjfSIgaW4gdGsgYW5kIGYicmVjYWxsX3tjfSIgaW4gZGYuY29sdW1uc30KICAgICAgICBpZiBjaGVuaDoKICAg
ICAgICAgICAgbG9uID0gbWF4KGNoZW5oLCBrZXk9bGFtYmRhIGM6IGFicyhjaGVuaFtjXSkpCiAgICAgICAgICAgIHVpLm5vdGUo
ZiJDaMOqbmggcmVjYWxsIGzhu5tuIG5o4bqldCDhu58ge2xvbn0gKCIgKyBmIntjaGVuaFtsb25dOisuNGZ9Ii5yZXBsYWNlKCIu
IiwgIiwiKSArICIpLiAiCiAgICAgICAgICAgICAgICAgICAgKyAiTcO0IGjDrG5oIGtow7RuZyDEkeG7lWkgZ2nhu69hIGhhaSBi
w6puLCBuw6puIGNow6puaCBs4buHY2ggxJHhur9uIHThu6sgdmnhu4djIGtow6FjIHThu4dwLCBraMO0bmcgcGjhuqNpIG3DtCBo
w6xuaCB04buRdCBsw6puIGhheSBrw6ltIMSRaSIKICAgICAgICAgICAgICAgICAgICArICgiOiDhu58gdGVzdCBjdeG7kWksIHJl
Y2FsbCBEb1MgY+G7p2EgdOG7q25nIHThu4dwIGRhbyDEkeG7mW5nIHThu6sgMCwwOSDEkeG6v24gMCw3NyAoVURQIGZsb29kIGLh
u4sgbmjhuqdtIHRow6BuaCBERG9TIG5oaeG7gXUgbmjhuqV0KSwgIgogICAgICAgICAgICAgICAgICAgICAgICJjw7JuIGtobyB0
aOG6rXQgY2jhu4kgY8OzIDQgdOG7h3AgRG9TLiIgaWYgbG9uID09ICJEb1MiIGVsc2UgIi4iKQogICAgICAgICAgICAgICAgICAg
ICsgIiBCZW5pZ24gbOG6pXkgdOG7qyBjw7luZyBt4buZdCB04buHcCB24bubaSB0ZXN0IGN14buRaSBuw6puIGLDoW8gxJHhu5lu
ZyBnaeG6oyBn4bqnbiBuaMawIGdp4buvIG5ndXnDqm4uIiwgIndhcm4iKQoKIyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0gdHLDrG5oIHThu7EgdsOgIHPhu5EgTklTVAp3aXRoIHRhYnNb
IlRyw6xuaCB04buxIHbDoCBz4buRIE5JU1QiXToKICAgIHVpLnNlY3Rpb24oIlRyw6xuaCB04buxIHThu6tuZyBs4bqnbjogY2Ft
IGvhur90LCBiw6FvIHRyxrDhu5tjLCBz4buRIE5JU1QsIGLhu5FjIMSR4buBIiwKICAgICAgICAgICAgICAgIkdp4budIGPDtG5n
IGLhu5EgbcOjIGNhbSBr4bq/dCBs4bqleSB04burIG5o4bqtdCBrw70gKMSR4buTbmcgaOG7kyBtw6F5IG5ow7NtKS4gQ2h14buX
aSBi4buRYyDEkeG7gSBzbyB24bubaSBi4bqjbiBn4buRYyBz4buRIE5JU1QgxJHDoyBsxrB1IHRyb25nIHRoxrAgbeG7pWMgIgog
ICAgICAgICAgICAgICAibmlzdDsgYWkgY8WpbmcgdHJhIGzhuqFpIMSRxrDhu6NjIOG7nyBiZWFjb24ubmlzdC5nb3YgdGhlbyBz
4buRIHB1bHNlLiIpCiAgICBoYW5nID0gW10KICAgIGZvciBsYW4gaW4gc29ydGVkKGJ1b2MpOgogICAgICAgIGIgPSBidW9jW2xh
bl0KICAgICAgICBpZiAiY2FtX2tldCIgbm90IGluIGI6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgY2sgPSBiWyJjYW1f
a2V0Il0KICAgICAgICBkID0geyJM4bqnbiI6IGxhbiwgIkPDtG5nIGLhu5EgbcOjIGNhbSBr4bq/dCI6IGdpbyhja1sibHVjIl0p
LAogICAgICAgICAgICAgIkLDoW8gdHLGsOG7m2MiOiBaQUxPLmdldChsYW4pIG9yICgiZ+G7rWkgbXXhu5luIiBpZiBsYW4gaW4g
S1QgZWxzZSAidHLGsOG7m2MgcGjDunQgTklTVCoiKSwKICAgICAgICAgICAgICJQaMO6dCBOSVNUIjogIuKAkyIsICJQdWxzZSI6
IE5vbmUsICJLaOG7m3Agc+G7kSBOSVNUIjogIuKAkyIsICJQaMOhdCBzYXUgY2FtIGvhur90IjogIuKAkyIsCiAgICAgICAgICAg
ICAixJDhu4EiOiAoYi5nZXQoImJvY19kZSIpIG9yIHt9KS5nZXQoIm5vaV9kdW5nIiwge30pLmdldCgiZGUiLCAi4oCTIiksICJU
cmEgbOG6oWkiOiBOb25lfQogICAgICAgIGlmICJodXkiIGluIGI6CiAgICAgICAgICAgIGRbIkLDoW8gdHLGsOG7m2MiXSA9ICLE
kcOjIGjhu6d5LCBraMO0bmcgdMOtbmgiCiAgICAgICAgdCA9ICgoYi5nZXQoIm5oYW5fc28iKSBvciB7fSkuZ2V0KCJub2lfZHVu
ZyIpIG9yIHt9KS5nZXQoInQiLCAiIikKICAgICAgICBtID0gTUFVX05JU1QubWF0Y2godC5zdHJpcCgpKSBpZiB0IGVsc2UgTm9u
ZQogICAgICAgIGlmIG06CiAgICAgICAgICAgIGNoLCBwdSwgdmFsID0gaW50KG0uZ3JvdXAoMSkpLCBpbnQobS5ncm91cCgyKSks
IG0uZ3JvdXAoMykudXBwZXIoKQogICAgICAgICAgICBkWyJQdWxzZSJdLCBkWyJUcmEgbOG6oWkiXSA9IHB1LCBmImh0dHBzOi8v
YmVhY29uLm5pc3QuZ292L2JlYWNvbi8yLjAvY2hhaW4ve2NofS9wdWxzZS97cHV9IgogICAgICAgICAgICB0ZXAgPSAoc29ydGVk
KGdsb2IuZ2xvYihvcy5wYXRoLmpvaW4oTklTVF9ESVIsIGYidGhhdF9sYW5fe2xhbjowM2R9X25pc3Rfe2NofV97cHV9Lmpzb24i
KSkpCiAgICAgICAgICAgICAgICAgICBvciBzb3J0ZWQoZ2xvYi5nbG9iKG9zLnBhdGguam9pbihOSVNUX0RJUiwgZiIqX25pc3Rf
e2NofV97cHV9Lmpzb24iKSkpKQogICAgICAgICAgICBwID0gKGRvY19qc29uKHRlcFswXSkgb3Ige30pLmdldCgicHVsc2UiKSBp
ZiB0ZXAgZWxzZSBOb25lCiAgICAgICAgICAgIGlmIHA6CiAgICAgICAgICAgICAgICBwaGF0ID0gZGF0ZXRpbWUuZGF0ZXRpbWUu
ZnJvbWlzb2Zvcm1hdChzdHIocFsidGltZVN0YW1wIl0pLnJlcGxhY2UoIloiLCAiKzAwOjAwIikpLmFzdGltZXpvbmUoVFpfTksp
CiAgICAgICAgICAgICAgICBkWyJQaMO6dCBOSVNUIl0gPSBwaGF0LnN0cmZ0aW1lKCIlSDolTSIpCiAgICAgICAgICAgICAgICBk
WyJLaOG7m3Agc+G7kSBOSVNUIl0gPSAiY8OzIiBpZiAoc3RyKHAuZ2V0KCJvdXRwdXRWYWx1ZSIsICIiKSkudXBwZXIoKSA9PSB2
YWwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBhbmQgaW50KHAuZ2V0KCJwdWxzZUluZGV4Iiwg
LTEpKSA9PSBwdSkgZWxzZSAiS0jDlE5HIgogICAgICAgICAgICAgICAgZFsiUGjDoXQgc2F1IGNhbSBr4bq/dCJdID0gImPDsyIg
aWYgZ2lvX25rKGNrWyJsdWMiXSkgPCBwaGF0IGVsc2UgIktIw5RORyIKICAgICAgICAgICAgZWxzZToKICAgICAgICAgICAgICAg
IGRbIkto4bubcCBz4buRIE5JU1QiXSA9ICJjaMawYSBjw7MgYuG6o24gbMawdSIKICAgICAgICBlbGlmIHQ6CiAgICAgICAgICAg
IGRbIkto4bubcCBz4buRIE5JU1QiXSA9ICJjaHXhu5dpIGtow7RuZyBwaOG6o2kgc+G7kSBOSVNUIgogICAgICAgIGhhbmcuYXBw
ZW5kKGQpCiAgICBzdC5kYXRhZnJhbWUocGQuRGF0YUZyYW1lKGhhbmcpLCBoaWRlX2luZGV4PVRydWUsIHdpZHRoPSJzdHJldGNo
IiwgaGVpZ2h0PWNhb19iYW5nKGxlbihoYW5nKSksIGNvbHVtbl9jb25maWc9ewogICAgICAgICJQdWxzZSI6IHN0LmNvbHVtbl9j
b25maWcuTnVtYmVyQ29sdW1uKGZvcm1hdD0iJWQiKSwKICAgICAgICAiVHJhIGzhuqFpIjogc3QuY29sdW1uX2NvbmZpZy5MaW5r
Q29sdW1uKGRpc3BsYXlfdGV4dD0iYmVhY29uLm5pc3QuZ292Iil9KQogICAgY29fc28gPSBzdW0oMSBmb3IgaCBpbiBoYW5nIGlm
IGhbIlB1bHNlIl0gaXMgbm90IE5vbmUpCiAgICBkYXQgPSBzdW0oMSBmb3IgaCBpbiBoYW5nIGlmIGhbIkto4bubcCBz4buRIE5J
U1QiXSA9PSAiY8OzIiBhbmQgaFsiUGjDoXQgc2F1IGNhbSBr4bq/dCJdID09ICJjw7MiKQogICAgdWkubm90ZShmIntkYXR9L3tj
b19zb30gbOG6p24gY8OzIGNodeG7l2kgYuG7kWMgxJHhu4EgxJHDum5nIGzDoCBz4buRIE5JU1QgxJHDoyBsxrB1LCB2w6Agc+G7
kSDEkcOzIHBow6F0IHNhdSBsw7pjIGPDtG5nIGLhu5EgbcOjIGNhbSBr4bq/dC4gIgogICAgICAgICAgICArIChHQy5nZXQoImdo
aV9jaHVfemFsbyIpIG9yICIiKSwKICAgICAgICAgICAgIm9rIiBpZiBjb19zbyBhbmQgZGF0ID09IGNvX3NvIGVsc2UgIndhcm4i
KQoKIyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0ga2nh
u4NtIHRyYSDEkeG7mWMgbOG6rXAKd2l0aCB0YWJzWyJLaeG7g20gdHJhIMSR4buZYyBs4bqtcCJdOgogICAgc2VhbCA9IG5leHQo
KGVbIm5vaV9kdW5nIl0gZm9yIGUgaW4gcmV2ZXJzZWQoRSkgaWYgZS5nZXQoImxvYWkiKSA9PSAibmllbV9waG9uZyIpLCB7fSkK
ICAgIG1hX25wLCBtYV9jdW9pID0gc2VhbC5nZXQoIm1hX25pZW1fcGhvbmciLCAiIiksIEVbLTFdLmdldCgibWEiLCAiIikKICAg
IG1hX2JrID0gKEVbMF0uZ2V0KCJub2lfZHVuZyIpIG9yIHt9KS5nZXQoImJhbmdfa2Vfc2hhMjU2IiwgIiIpCiAgICBNRyA9IEdD
LmdldCgibWFfZ3VpX3RoYXkiKSBvciB7fQoKICAgIGRlZiBzb19tYShraG9hLCBnaWFfdHJpKToKICAgICAgICByZXR1cm4gKCJr
aOG7m3AiIGlmIE1HW2tob2FdID09IGdpYV90cmkgZWxzZSAiS0jDgUMiKSBpZiBNRy5nZXQoa2hvYSkgZWxzZSAi4oCTIgoKICAg
IHVpLnNlY3Rpb24oIkPDoWMgbcOjIMSR4buRaSBjaGnhur91IiwKICAgICAgICAgICAgICAgIlTDrW5oIHThu6sgYuG6o24gc2Fv
IG5o4bqtdCBrw70gdGhpIHRo4bqtdCDEkcOjIMSRxrBhIGzDqm4gbcOheSBjaOG7pyB3ZWIuIEPhu5l0IGN14buRaSBzbyB24bub
aSBtw6MgbmjDs20gxJHDoyBnaGkgbOG6oWkgc2F1IGJ14buVaSB0aGkuICIKICAgICAgICAgICAgICAgKyAoZiJDw6FjIG3DoyDE
kcOjIMSRxrDhu6NjIGzGsHUgZ2nhu68gxJHhu5ljIGzhuq1wIHThu6sge0dDWyduZ2F5X2d1aV9tYSddfS4iIGlmIEdDLmdldCgi
bmdheV9ndWlfbWEiKSBlbHNlCiAgICAgICAgICAgICAgICAgICJDw6FjIG3DoyBuw6B5IGNoxrBhIMSRxrDhu6NjIGzGsHUgZ2nh
u68gxJHhu5ljIGzhuq1wLCBuw6puIGhp4buHbiBjaOG7iSBkw7luZyDEkeG7gyBraeG7g20gdHJhIGPDoWMgdOG7h3AgY8OzIGto
4bubcCBuaGF1IGhheSBraMO0bmc7IGtoaSAiCiAgICAgICAgICAgICAgICAgICLEkcOjIMSRxrDhu6NjIGzGsHUgZ2nhu68gxJHh
u5ljIGzhuq1wIHThu6sgdHLGsOG7m2MsIGNow7puZyBwaMOhdCBoaeG7h24gxJHGsOG7o2MgY+G6oyB0csaw4budbmcgaOG7o3Ag
bmjhuq10IGvDvSBi4buLIHZp4bq/dCBs4bqhaSB0b8OgbiBi4buZLiIpKQogICAgc3QuZGF0YWZyYW1lKHBkLkRhdGFGcmFtZShb
CiAgICAgICAgeyJNw6MiOiAiQuG6o25nIGvDqiBraG8gxJHhu4EiLCAiR2nDoSB0cuG7iyI6IG1hX2JrLCAiU28gduG7m2kgbcOj
IMSRw6MgZ2hpIjogc29fbWEoImJhbmdfa2UiLCBtYV9iayl9LAogICAgICAgIHsiTcOjIjogIk5pw6ptIHBob25nIiwgIkdpw6Eg
dHLhu4siOiBtYV9ucCwgIlNvIHbhu5tpIG3DoyDEkcOjIGdoaSI6IHNvX21hKCJuaWVtX3Bob25nIiwgbWFfbnApfSwKICAgICAg
ICB7Ik3DoyI6IGYiRMOybmcgY3Xhu5FpIG5o4bqtdCBrw70gKGTDsm5nIHtFWy0xXS5nZXQoJ2knKX0pIiwgIkdpw6EgdHLhu4si
OiBtYV9jdW9pLCAiU28gduG7m2kgbcOjIMSRw6MgZ2hpIjogc29fbWEoImRvbmdfY3VvaSIsIG1hX2N1b2kpfSwKICAgIF0pLCBo
aWRlX2luZGV4PVRydWUsIHdpZHRoPSJzdHJldGNoIikKICAgIHVpLnNlY3Rpb24oIkNo4bqheSBzY3JpcHQga2nhu4NtIHRyYSDE
keG7mWMgbOG6rXAiLAogICAgICAgICAgICAgICAia2llbV90cmFfcGhvbmdfdGhpLnB5IGzDoCBzY3JpcHQgcmnDqm5nIGRvIG5o
w7NtIHZp4bq/dCwgY2jhu4kgZMO5bmcgdGjGsCB2aeG7h24gY2h14bqpbiBj4bunYSBQeXRob24sIGtow7RuZyBn4buNaSBtw6Mg
dGhpLiAiCiAgICAgICAgICAgICAgICJIYWkgw7QgZMaw4bubaSBsw6AgbcOjIMSR4buRaSBjaGnhur91OiDEkeG7gyBt4bq3YyDE
keG7i25oIHRow6wgZMO5bmcgbcOjIG5ow7NtIHThu7EgZ2hpLCBuw6puIGNo4buJIGtp4buDbSDEkcaw4bujYyBjw6FjIHThu4dw
IGPDsyBraOG7m3AgbmhhdSAiCiAgICAgICAgICAgICAgICJoYXkga2jDtG5nOyBraGkga2nhu4NtIHRyYSB0aOG6rXQsIGTDoW4g
bcOjIMSRw6MgxJHGsOG7o2MgbMawdSBnaeG7ryDEkeG7mWMgbOG6rXAgdOG7qyB0csaw4bubYy4iKQogICAgYSwgYiA9IHN0LmNv
bHVtbnMoMikKICAgIHdpdGggYToKICAgICAgICBucF9uaGFwID0gc3QudGV4dF9pbnB1dCgiTcOjIG5pw6ptIHBob25nIMSR4buR
aSBjaGnhur91IiwgdmFsdWU9TUcuZ2V0KCJuaWVtX3Bob25nIikgb3IgbWFfbnAsIGtleT0icHRfbnAiKQogICAgd2l0aCBiOgog
ICAgICAgIGN1b2lfbmhhcCA9IHN0LnRleHRfaW5wdXQoIk3DoyBkw7JuZyBjdeG7kWkgxJHhu5FpIGNoaeG6v3UiLCB2YWx1ZT1N
Ry5nZXQoImRvbmdfY3VvaSIpIG9yIG1hX2N1b2ksIGtleT0icHRfY3VvaSIpCiAgICBraWVtX3RlcCA9IHN0LmNoZWNrYm94KCJU
w61uaCBs4bqhaSBtw6MgYsSDbSBjw6FjIHThu4dwIMSR4buBLCBr4bq/dCBxdeG6oywgZOG7sSDEkW/DoW4gdsOgIG3DtCBow6xu
aCAoLS1raWVtLXRlcCkiLCB2YWx1ZT1UcnVlLCBrZXk9InB0X3RlcCIpCiAgICB0aGVtID0gKChbIi0ta2llbS10ZXAiXSBpZiBr
aWVtX3RlcCBlbHNlIFtdKSArIChbIi0tbWEtbmllbS1waG9uZyIsIG5wX25oYXAuc3RyaXAoKV0gaWYgbnBfbmhhcC5zdHJpcCgp
IGVsc2UgW10pCiAgICAgICAgICAgICsgKFsiLS1tYS1jdW9pIiwgY3VvaV9uaGFwLnN0cmlwKCldIGlmIGN1b2lfbmhhcC5zdHJp
cCgpIGVsc2UgW10pKQogICAgc3QuY29kZSgicHl0aG9uICIgKyAiICIuam9pbihbS0lFTV9UUkEsIEtIT10gKyB0aGVtKSwgbGFu
Z3VhZ2U9InRleHQiKQogICAgaWYgbm90IG9zLnBhdGguZXhpc3RzKEtJRU1fVFJBKToKICAgICAgICB1aS5ub3RlKGYiS2jDtG5n
IHRo4bqleSB7S0lFTV9UUkF9LiIsICJ3YXJuIikKICAgIGVsaWYgc3QuYnV0dG9uKCJDaOG6oXkga2nhu4NtIHRyYSIsIHR5cGU9
InByaW1hcnkiLCBrZXk9InB0X2NoYXkiKToKICAgICAgICB3aXRoIHN0LnNwaW5uZXIoIsSQYW5nIGtp4buDbSB0cmEuLi4iKToK
ICAgICAgICAgICAgc3Quc2Vzc2lvbl9zdGF0ZVsicHRfa3EiXSA9IGNoYXlfa2llbV90cmEoS0hPLCB0aGVtKQogICAgaWYgc3Qu
c2Vzc2lvbl9zdGF0ZS5nZXQoInB0X2txIik6CiAgICAgICAgXywgb3V0ID0gc3Quc2Vzc2lvbl9zdGF0ZVsicHRfa3EiXQogICAg
ICAgIGsgPSBrZXRfbHVhbihvdXQpCiAgICAgICAgaWYgayBhbmQga1sxXSA9PSAwOgogICAgICAgICAgICB1aS5zdHJpcChbKCLE
kOG6oFQiLCBzdHIoa1swXSksICJt4bulYyBraeG7g20gdHJhIiwgIm9rIiksICgiU0FJIiwgIjAiLCAiIiwgIm9rIiksCiAgICAg
ICAgICAgICAgICAgICAgICAoIkzGr1Ugw50iLCBzdHIoa1syXSksICIiLCAid2FybiIgaWYga1syXSBlbHNlICJvayIpLCAoIkvh
ur90IGx14bqtbiIsICJLSOG7mlAgVE/DgE4gQuG7mCIsICIiLCAib2siKV0pCiAgICAgICAgZWxzZToKICAgICAgICAgICAgdWku
YWxlcnRfYmFyKCJDw5MgU0FJIEzhu4ZDSDogeGVtIGPDoWMgZMOybmcgW1NBSV0gdHJvbmcga+G6v3QgcXXhuqMgYsOqbiBkxrDh
u5tpIiwgYmxpbms9RmFsc2UpCiAgICAgICAgc3QuY29kZShvdXQsIGxhbmd1YWdlPSJ0ZXh0IikKCiMgLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tIHRo4butIHPhu61hIG5o4bqtdCBrw70K
d2l0aCB0YWJzWyJUaOG7rSBz4butYSBuaOG6rXQga8O9Il06CiAgICB1aS5zZWN0aW9uKCJUaOG7rSBz4butYSBt4buZdCBjaOG7
ryBz4buRIHRyb25nIG5o4bqtdCBrw70sIHRyw6puIGLhuqNuIHNhbyIsCiAgICAgICAgICAgICAgICJUcmFuZyBjaMOpcCBuaOG6
rXQga8O9LCBi4bqjbmcga8OqLCBuacOqbSBwaG9uZyB2w6AgZ2nhuqV5IGNo4bupbmcgbmjhuq1uIHNhbmcgbeG7mXQgdGjGsCBt
4bulYyB04bqhbSwgc+G7rWEgxJHDum5nIG3hu5l0IGNo4buvIHPhu5EgdHJvbmcgZMOybmcgxJHGsOG7o2MgIgogICAgICAgICAg
ICAgICAiY2jhu41uLCBy4buTaSBjaOG6oXkgc2NyaXB0IGtp4buDbSB0cmEgdHLDqm4gYuG6o24gc2FvLiBLaG8gdGjhuq10IGto
w7RuZyBi4buLIGdoaSBoYXkgc+G7rWE6IG3DoyBTSEEtMjU2IGPhu6dhIG5o4bqtdCBrw70gZ+G7kWMgxJHGsOG7o2Mgc28gIgog
ICAgICAgICAgICAgICAidHLGsOG7m2MgdsOgIHNhdS4iKQogICAgbmhhbiA9IFtmIkTDsm5nIHtlLmdldCgnaScpfToge2UuZ2V0
KCdsb2FpJyl9IgogICAgICAgICAgICArIChmIiBs4bqnbiB7ZVsnbm9pX2R1bmcnXVsnbGFuJ119IiBpZiBpc2luc3RhbmNlKGUu
Z2V0KCJub2lfZHVuZyIpLCBkaWN0KSBhbmQgImxhbiIgaW4gZVsibm9pX2R1bmciXSBlbHNlICIiKSBmb3IgZSBpbiBFXQogICAg
bWFjX2RpbmggPSBuZXh0KChrIGZvciBrLCBlIGluIGVudW1lcmF0ZShFKSBpZiBlLmdldCgibG9haSIpID09ICJrZXRfcXVhIiks
IDApCiAgICBjaG9uID0gc3Quc2VsZWN0Ym94KCJEw7JuZyBz4bq9IHPhu61hIChkw7JuZyBr4bq/dCBxdeG6oyB0aMOsIHTEg25n
IMSRaeG7g20gTWFjcm8tRjEsIGTDsm5nIGtow6FjIHRow6wgxJHhu5VpIG3hu5l0IGNo4buvIHPhu5EpIiwgbGlzdChyYW5nZShs
ZW4oRSkpKSwgaW5kZXg9bWFjX2RpbmgsCiAgICAgICAgICAgICAgICAgICAgICAgIGZvcm1hdF9mdW5jPWxhbWJkYSBrOiBuaGFu
W2tdLCBrZXk9InB0X2RvbmciKQogICAgaWYgc3QuYnV0dG9uKCJT4butYSBi4bqjbiBzYW8gdsOgIGtp4buDbSB0cmEiLCBrZXk9
InB0X3BoYSIpOgogICAgICAgIHdpdGggb3BlbihOSEFUX0tZLCBlbmNvZGluZz0idXRmLTgiKSBhcyBmOgogICAgICAgICAgICBk
b25nID0gW2QgZm9yIGQgaW4gZiBpZiBkLnN0cmlwKCldCiAgICAgICAgbW9pLCB2dCA9IHN1YV9tb3RfY2h1X3NvKGRvbmdbY2hv
bl0pCiAgICAgICAgaWYgbW9pIGlzIE5vbmU6CiAgICAgICAgICAgIHN0LnNlc3Npb25fc3RhdGVbInB0X3BoYV9rcSJdID0gTm9u
ZQogICAgICAgICAgICB1aS5ub3RlKCJEw7JuZyBuw6B5IGtow7RuZyBjw7MgY2jhu68gc+G7kSBuw6BvIMSR4buDIHPhu61hOyBj
aOG7jW4gZMOybmcga2jDoWMuIiwgIndhcm4iKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIGdvY190cnVvYyA9IHNoYTI1Nl90
ZXAoTkhBVF9LWSkKICAgICAgICAgICAgd2l0aCB0ZW1wZmlsZS5UZW1wb3JhcnlEaXJlY3RvcnkocHJlZml4PSJ0aHVfc3VhX25o
YXRfa3lfIikgYXMgdG1wOgogICAgICAgICAgICAgICAgazIgPSBvcy5wYXRoLmpvaW4odG1wLCAidGhhdCIpCiAgICAgICAgICAg
ICAgICBvcy5tYWtlZGlycyhvcy5wYXRoLmpvaW4oazIsICJrZXRfcXVhIikpCiAgICAgICAgICAgICAgICBmb3IgdGVuX3RlcCBp
biAoImJhbmdfa2UuanNvbiIsICJuaWVtX3Bob25nLmpzb24iKToKICAgICAgICAgICAgICAgICAgICBpZiBvcy5wYXRoLmV4aXN0
cyhvcy5wYXRoLmpvaW4oS0hPLCB0ZW5fdGVwKSk6CiAgICAgICAgICAgICAgICAgICAgICAgIHNodXRpbC5jb3B5Mihvcy5wYXRo
LmpvaW4oS0hPLCB0ZW5fdGVwKSwgazIpCiAgICAgICAgICAgICAgICBmb3IgZyBpbiBnbG9iLmdsb2Iob3MucGF0aC5qb2luKEtI
TywgImtldF9xdWEiLCAiZ2lheV9jaHVuZ19uaGFuX2xhbl8qLmpzb24iKSk6CiAgICAgICAgICAgICAgICAgICAgc2h1dGlsLmNv
cHkyKGcsIG9zLnBhdGguam9pbihrMiwgImtldF9xdWEiKSkKICAgICAgICAgICAgICAgIGJhbl9zYW8gPSBsaXN0KGRvbmcpCiAg
ICAgICAgICAgICAgICBiYW5fc2FvW2Nob25dID0gbW9pCiAgICAgICAgICAgICAgICB3aXRoIG9wZW4ob3MucGF0aC5qb2luKGsy
LCAibmhhdF9reS5qc29ubCIpLCAidyIsIGVuY29kaW5nPSJ1dGYtOCIsIG5ld2xpbmU9IiIpIGFzIGY6CiAgICAgICAgICAgICAg
ICAgICAgZi53cml0ZWxpbmVzKHggaWYgeC5lbmRzd2l0aCgiXG4iKSBlbHNlIHggKyAiXG4iIGZvciB4IGluIGJhbl9zYW8pCiAg
ICAgICAgICAgICAgICBfLCBvdXQgPSBjaGF5X2tpZW1fdHJhKGsyLCBbIi0tbWEtY3VvaSIsIEVbLTFdLmdldCgibWEiLCAiIild
KQogICAgICAgICAgICBnb2Nfc2F1ID0gc2hhMjU2X3RlcChOSEFUX0tZKQogICAgICAgICAgICBzdC5zZXNzaW9uX3N0YXRlWyJw
dF9waGFfa3EiXSA9IHsiZG9uZyI6IG5oYW5bY2hvbl0sICJ0cnVvYyI6IGRvbmdbY2hvbl1bbWF4KDAsIHZ0IC0gNDApOiB2dCAr
IDEyXSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAic2F1IjogbW9pW21heCgwLCB2dCAtIDQw
KTogdnQgKyAxMl0sICJvdXQiOiBvdXQsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgImdvY190
cnVvYyI6IGdvY190cnVvYywgImdvY19zYXUiOiBnb2Nfc2F1fQogICAgciA9IHN0LnNlc3Npb25fc3RhdGUuZ2V0KCJwdF9waGFf
a3EiKQogICAgaWYgcjoKICAgICAgICBzdC5tYXJrZG93bihmJzxkaXYgY2xhc3M9Imt2LW5vdGUiPsSQw6Mgc+G7rWEgdHJvbmcg
YuG6o24gc2FvLCB7dWkuZXNjKHJbImRvbmciXSl9Ojxicj50csaw4bubYzogPGNvZGU+e3VpLmVzYyhyWyJ0cnVvYyJdKX08L2Nv
ZGU+JwogICAgICAgICAgICAgICAgICAgIGYnPGJyPnNhdTogPGNvZGU+e3VpLmVzYyhyWyJzYXUiXSl9PC9jb2RlPjwvZGl2Pics
IHVuc2FmZV9hbGxvd19odG1sPVRydWUpCiAgICAgICAgc2FpID0gW3guc3RyaXAoKSBmb3IgeCBpbiByWyJvdXQiXS5zcGxpdGxp
bmVzKCkgaWYgIltTQUldIiBpbiB4XQogICAgICAgIGlmIHNhaToKICAgICAgICAgICAgdWkuYWxlcnRfYmFyKCJTY3JpcHQgcGjD
oXQgaGnhu4duOiAiICsgc2FpWzBdLnJlcGxhY2UoIltTQUldIiwgIiIpLnN0cmlwKCksIGJsaW5rPUZhbHNlKQogICAgICAgIGVs
c2U6CiAgICAgICAgICAgIHVpLm5vdGUoIlNjcmlwdCBraMO0bmcgYsOhbyBTQUkgdHLDqm4gYuG6o24gc2FvIMSRw6Mgc+G7rWEu
IENo4bulcCBtw6BuIGjDrG5oIGfhu61pIGzhuqFpIMSR4buDIGtp4buDbSB0cmEuIiwgImFsZXJ0IikKICAgICAgICBnaW9uZyA9
IHJbImdvY190cnVvYyJdID09IHJbImdvY19zYXUiXQogICAgICAgIHVpLm5vdGUoZiJOaOG6rXQga8O9IGfhu5FjOiBTSEEtMjU2
IHRyxrDhu5tjIHtyWydnb2NfdHJ1b2MnXVs6MTZdfeKApiwgc2F1IHtyWydnb2Nfc2F1J11bOjE2XX3igKYsICIKICAgICAgICAg
ICAgICAgICsgKCJraMO0bmcgxJHhu5VpLiIgaWYgZ2lvbmcgZWxzZSAixJDDgyDEkOG7lEksIGThu6tuZyBs4bqhaSB2w6Aga2nh
u4NtIHRyYSBuZ2F5LiIpLCAib2siIGlmIGdpb25nIGVsc2UgImFsZXJ0IikKICAgICAgICB3aXRoIHN0LmV4cGFuZGVyKCJUb8Og
biBi4buZIGvhur90IHF14bqjIGPhu6dhIHNjcmlwdCB0csOqbiBi4bqjbiBzYW8iKToKICAgICAgICAgICAgc3QuY29kZShyWyJv
dXQiXSwgbGFuZ3VhZ2U9InRleHQiKQogICAgdWkubm90ZSgiUGjDqXAgdGjhu60gbsOgeSBjaOG7iSBz4butYSBt4buZdCBkw7Ju
ZyBuw6puIG3Ds2MgeMOtY2ggYuG7iyDEkeG7qXQgdsOgIHNjcmlwdCBwaMOhdCBoaeG7h24gbmdheS4gTuG6v3UgdG/DoG4gYuG7
mSBuaOG6rXQga8O9IHbDoCBnaeG6pXkgY2jhu6luZyAiCiAgICAgICAgICAgICJuaOG6rW4gYuG7iyB2aeG6v3QgbOG6oWkgY2hv
IGto4bubcCBuaGF1LCBjaOG7iSDEkeG7kWkgY2hp4bq/dSB24bubaSBtw6MgZMOybmcgY3Xhu5FpIMSRw6MgxJHGsOG7o2MgbMaw
dSBnaeG7ryDEkeG7mWMgbOG6rXAgdOG7qyB0csaw4bubYyBt4bubaSBwaMOhdCBoaeG7h24gIgogICAgICAgICAgICAixJHGsOG7
o2M7IHTDrG5oIGh14buRbmcgbsOgeSDEkcOjIMSRxrDhu6NjIHRo4butIOG7nyBixrDhu5tjIHRo4butIHBow6EgKHRo4bq7IEPD
oWNoIHRoaSB2w6AgZ2nhu5tpIGjhuqFuKS4iKQoKIyAtLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0t
LS0tLS0tLS0tLS0tLS0tLS0tLS0tLS0gY8OhY2ggdGhpIHbDoCBnaeG7m2kgaOG6oW4Kd2l0aCB0YWJzWyJDw6FjaCB0aGkgdsOg
IGdp4bubaSBo4bqhbiJdOgogICAgdWkuc2VjdGlvbigiUXV5IHRyw6xuaCBt4buZdCBs4bqnbiB0aGkiLCAiTsSDbSBixrDhu5tj
LCBs4bq3cCBs4bqhaSBjaG8gdOG7q25nIGzhuqduIHRoaTsgbeG7jWkgYsaw4bubYyDEkeG7gXUgxJHGsOG7o2MgZ2hpIHbDoG8g
bmjhuq10IGvDvSBtw7NjIHjDrWNoLiIpCiAgICBzdC5tYXJrZG93bigKICAgICAgICAiMS4gKipDYW0ga+G6v3QuKiogTW9kdWxl
IHNpbmggc+G7kSBiw60gbeG6rXQgciB2w6AgY8O0bmcgYuG7kSBtw6MgY2FtIGvhur90IGMgPSBTSEEtMjU2KHIpIHRyxrDhu5tj
IGtoaSBjw7MgY2h14buXaSBi4buRYyDEkeG7gS5cbiIKICAgICAgICAiMi4gKipCw6FvIHRyxrDhu5tjLioqIFPhu5EgdGjhu6kg
dOG7sSBs4bqnbiB0aGksIG3DoyBjYW0ga+G6v3QgdsOgIHBow7p0IE5JU1Qgc+G6vSBkw7luZyDEkcaw4bujYyBn4butaSDEkWkg
YuG6sW5nIHRpbiBuaOG6r24gY8OzIGdoaSBnaeG7nSwgdHLGsOG7m2MgIgogICAgICAgICJwaMO6dCBOSVNUIGtob+G6o25nIDPi
gJM1IHBow7p0LlxuIgogICAgICAgICIzLiAqKlPhu5Egbmfhuqt1IG5oacOqbiBjw7RuZyBraGFpLioqIMSQw7puZyBwaMO6dCDE
kcOjIGLDoW8sIE5JU1QgUmFuZG9tbmVzcyBCZWFjb24gcGjDoXQgbeG7mXQgc+G7kSBuZ+G6q3Ugbmhpw6puIDUxMiBiaXQ7IHPh
u5EgbsOgeSBsw6AgIgogICAgICAgICJjaHXhu5dpIGLhu5FjIMSR4buBLlxuIgogICAgICAgICI0LiAqKkLhu5FjIMSR4buBLioq
IEjhuqF0IGdp4buRbmcgPSBTSEEtMjU2KG3DoyBi4bqjbmcga8OqLCBz4buRIGzhuqduIHRoaSwgbcOjIG5pw6ptIHBob25nLCBy
LCBjaHXhu5dpIE5JU1QpLiDEkOG7gSDEkcaw4bujYyBi4buRYyBsw6AgxJHhu4EgdGjhu6kgIgogICAgICAgICIoaOG6oXQgZ2nh
u5FuZyBtb2QgbikgKyAxIHRyb25nIG4gxJHhu4EgY2jGsGEgZMO5bmcgeOG6v3AgdGhlbyB0w6puLCDEkcO6bmcgc+G7kSB0aOG7
qSB04buxIGluIHRyw6puIGdp4bqleSBjaOG7qW5nIG5o4bqtbiAodsOtIGThu6UgdGjhu6kgMTQvMjApOyAiCiAgICAgICAgIsSR
4buBIMSRw6MgYuG7kWMga2jDtG5nIGTDuW5nIGzhuqFpLlxuIgogICAgICAgICI1LiAqKkNo4bqlbSB2w6AgZ2hpIG5o4bqtbi4q
KiBNb2R1bGUgY2jhuqVtLCBsxrB1IGThu7EgxJFvw6FuLCBnaGkgbmjhuq10IGvDvSBtw7NjIHjDrWNoIHbDoCBpbiBnaeG6pXkg
Y2jhu6luZyBuaOG6rW4uIikKICAgIHVpLnNlY3Rpb24oIkPGoSBjaOG6vyBi4bqjbyDEkeG6o20iKQogICAgc3QubWFya2Rvd24o
CiAgICAgICAgIi0gTcOjIGNhbSBr4bq/dCDEkcaw4bujYyBjw7RuZyBi4buRIHRyxrDhu5tjIGtoaSBjw7Mgc+G7kSBOSVNULCBu
w6puIG1vZHVsZSBraMO0bmcgxJHhu5VpIMSRxrDhu6NjIHPhu5EgYsOtIG3huq10IHIgc2F1IGtoaSBiaeG6v3QgY2h14buXaSBi
4buRYyDEkeG7gS5cbiIKICAgICAgICAiLSBDaHXhu5dpIGLhu5FjIMSR4buBIGRvIE5JU1QgcGjDoXQgY8O0bmcga2hhaSB2w6Bv
IHBow7p0IMSRw6MgYsOhbyB0csaw4bubYywgbsOqbiBraMO0bmcgYsOqbiBuw6BvIGNo4buNbiDEkcaw4bujYyBjaHXhu5dpIG7D
oHkuXG4iCiAgICAgICAgIi0gTeG7l2kgZMOybmcgbmjhuq10IGvDvSBjaOG7qWEgbcOjIGLEg20gY+G7p2EgZMOybmcgdHLGsOG7
m2M7IHPhu61hIHJpw6puZyBt4buZdCBkw7JuZyBz4bq9IGzDoG0gxJHhu6l0IG3Ds2MgeMOtY2ggdsOgIGLhu4sgc2NyaXB0IGtp
4buDbSB0cmEgcGjDoXQgIgogICAgICAgICJoaeG7h24gKHRo4bq7IFRo4butIHPhu61hIG5o4bqtdCBrw70pLiIpCiAgICBpZiBH
Qy5nZXQoInNhaV9sZWNoIik6CiAgICAgICAgdWkuc2VjdGlvbigiU2FpIGzhu4djaCBzbyB24bubaSBr4bq/IGhv4bqhY2giKQog
ICAgICAgIHN0Lm1hcmtkb3duKCJcbiIuam9pbigiLSAiICsgc3RyKHgpIGZvciB4IGluIEdDWyJzYWlfbGVjaCJdKSkKICAgIHVp
LnNlY3Rpb24oIkdp4bubaSBo4bqhbiIpCiAgICBzdC5tYXJrZG93bigKICAgICAgICAiLSBDw6FjIGzhuqduIHRoaSBraMO0bmcg
cGjhuqNpIGPDoWMgdOG6rXAgdGVzdCDEkeG7mWMgbOG6rXA6IDIwIMSR4buBIMSR4buBdSB0cuG7mW4gdOG7qyBjw7luZyAzMSB0
4buHcCBuZ3Xhu5NuLlxuIgogICAgICAgICItIERvUyBjaOG7iSBjw7MgNCB04buHcCBt4bubaSwgdHJvbmcgxJHDsyBt4buZdCB0
4buHcCBjaGnhur9tIDM5JSBz4buRIGTDsm5nLCBuw6puIHJlY2FsbCBEb1MgY2jGsGEgxJHhu6cgxJHhu4Mga+G6v3QgbHXhuq1u
IGNobyBsxrB1IGzGsOG7o25nIERvUyAiCiAgICAgICAgIm7Ds2kgY2h1bmcuXG4iCiAgICAgICAgIi0gQmVuaWduIGzhuqV5IHTh
u6sgY8O5bmcgdOG7h3AgduG7m2kgdGVzdCBjdeG7kWksIG7Dqm4gdOG7iSBs4buHIGLDoW8gxJHhu5luZyBnaeG6oyBjaMawYSDE
kcaw4bujYyDEkW8gdHLDqm4gdOG7h3AgbeG7m2kuXG4iCiAgICAgICAgIi0gTcOjIGLhuqNuZyBrw6ogdsOgIG3DoyBuacOqbSBw
aG9uZyBjaMawYSDEkcaw4bujYyBsxrB1IGdp4buvIMSR4buZYyBs4bqtcCB0csaw4bubYyBs4bqnbiB0aGkgxJHhuqd1LCBuw6pu
IHbhu4Egbmd1ecOqbiB04bqvYyB24bqrbiBjw7MgdGjhu4MgdGjhu60gbmhp4buBdSAiCiAgICAgICAgImLhuqNuIG5pw6ptIHBo
b25nIMSR4buDIGNo4buNbiBkw6N5IMSR4buBLiBQaMOpcCB0aOG7rSB0csOqbiBk4buvIGxp4buHdSBnaeG6oyAoY8O5bmcgbcOj
IGNhbSBr4bq/dCwgY8O5bmcgc+G7kSBOSVNULCA0IGLhuqNuIG5pw6ptIHBob25nIGNobyA0ICIKICAgICAgICAiZMOjeSDEkeG7
gSBraMOhYyBuaGF1LCDEkeG7gXUgxJHGsOG7o2Mgc2NyaXB0IGLDoW8ga2jhu5twKSBjaG8gdGjhuqV5IHZp4buHYyBuw6B5IGzD
oG0gxJHGsOG7o2M7IGzhu6NpIHThu5FpIMSRYSDGsOG7m2Mga2hv4bqjbmcgKzAsMDAyIE1hY3JvLUYxIHbDrCAiCiAgICAgICAg
IjIwIMSR4buBIGfhuqduIG5oxrAgZ2nhu5FuZyBuaGF1LlxuIgogICAgICAgICItIE3DoyBkw7JuZyBjdeG7kWkgbmjhuq10IGvD
vSBjaMawYSDEkcaw4bujYyBsxrB1IGdp4buvIMSR4buZYyBs4bqtcCwgbsOqbiB24buBIG5ndXnDqm4gdOG6r2MgdG/DoG4gYuG7
mSBuaOG6rXQga8O9IHbhuqtuIGPDsyB0aOG7gyBi4buLIHZp4bq/dCBs4bqhaSBjaG8gIgogICAgICAgICJuaOG6pXQgcXXDoW4g
bcOgIHNjcmlwdCBraMO0bmcgcGjDoXQgaGnhu4duOyBjw6FjIG3DoyDhu58gdGjhursgS2nhu4NtIHRyYSDEkeG7mWMgbOG6rXAg
Y2jhurduIMSRxrDhu6NjIHZp4buHYyBuw6B5IGtoaSDEkcOjIMSRxrDhu6NjIGzGsHUgZ2nhu68gxJHhu5ljIGzhuq1wLlxuIgog
ICAgICAgICItIEPDoWMgbOG6p24gdGhpIHRo4bqtdCBjaOG6oXkgYuG6sW5nIGTDsm5nIGzhu4duaCB0csOqbiBtw6F5IGPhu6dh
IG5ow7NtOyB0cmFuZyBuw6B5IGNo4buJIGhp4buDbiB0aOG7iyB2w6Aga2nhu4NtIHRyYSBr4bq/dCBxdeG6oy4gVGhpIHRo4but
ICIKICAgICAgICAidHLDqm4gd2ViIOG7nyB0cmFuZyBI4buZcCDEkWVuIGPDtG5nIGtoYWkgKGtobyDEkeG7gSBkaeG7hW4gdOG6
rXAsIGtow7RuZyB0w61uaCB2w6BvIGvhur90IHF14bqjIHRoaSB0aOG6rXQpLiIpCiAgICB0cCA9IHNvcnRlZChnbG9iLmdsb2Io
b3MucGF0aC5qb2luKFBULCAidGh1X3BoYSIsICJrZXRfcXVhX3RodV9waGFfKi50eHQiKSkpCiAgICBpZiB0cDoKICAgICAgICB3
aXRoIHN0LmV4cGFuZGVyKGYiS+G6v3QgcXXhuqMgdGjhu60gcGjDoSB0csOqbiBi4bqjbiBzYW8ga2hvIGRp4buFbiB04bqtcCAo
e29zLnBhdGguYmFzZW5hbWUodHBbLTFdKX0pIik6CiAgICAgICAgICAgICMgVOG7h3AgZG8gdGh1X3BoYV9kaWVuX3RhcC5weSBn
aGkgdHLDqm4gV2luZG93cyBjw7MgY+G6oyBcclxyXG4gKHRow6BuaCBt4buZdCBkw7JuZyB0cuG7kW5nIHNhdSBt4buXaSBkw7Ju
Zyk6IGfhu5lwIHbhu4EgXG4gdHLGsOG7m2Mga2hpIGhp4buHbi4KICAgICAgICAgICAgd2l0aCBvcGVuKHRwWy0xXSwgZW5jb2Rp
bmc9InV0Zi04IiwgZXJyb3JzPSJyZXBsYWNlIiwgbmV3bGluZT0iIikgYXMgZjoKICAgICAgICAgICAgICAgIHN0LmNvZGUocmUu
c3ViKHIiXHIrXG4/IiwgIlxuIiwgZi5yZWFkKCkpLCBsYW5ndWFnZT0idGV4dCIpCg==
"""


def thay_trang7_web(g, demo):
    duong = "trang/7_Phong_thi_kin.py"
    mo_ta = ("thay cả trang bằng bản web 25/11: không nhắc kênh nhắn tin, thầy hay người ngoài nhóm; "
             "thẻ Cách thi và giới hạn viết lại; giấy chứng nhận hiển thị viết gọn câu hướng dẫn gửi mã, tệp gốc không đổi; "
             "tên trang mới: Buồng kiểm chứng độc lập")
    nguon, dich = J(demo, "trang", "7_Phong_thi_kin.py"), J(g.ra, "trang", "7_Phong_thi_kin.py")
    if not (os.path.exists(nguon) and os.path.exists(dich)):
        g.va.append({"tep": duong, "ket_qua": "không có tệp, bỏ qua", "mo_ta": mo_ta})
        return
    b = open(nguon, "rb").read()
    if b.startswith(b"\xef\xbb\xbf"):
        b = b[3:]
    if hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest() not in TRANG7_GOC_DS:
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


# ------------------------------------------------------------------ lần 9–11 (28–29/11/2026): sửa giao diện bản web
# Theo danh sách góp ý (soát trên web 28/11): số ghi kiểu Việt Nam (0,7026; 307.781) ở mọi trang, kể cả biểu đồ; thanh
# trạng thái riêng cho nhóm Kiểm chứng; Tổng quan SOC 2 hàng nút; thẻ số chia đều, sơ đồ luồng co theo khung; bảng rộng
# và làm tròn; Hiệu năng mô hình đổi tiêu đề, biểu đồ SHAP nền tối theo lớp; Điều tra cảnh báo báo "xong 4/4 bước";
# Buồng kiểm chứng hiện đường dẫn ngắn; ô tải tệp ghi đúng 20 MB. Lần 10 (29/11): nhật ký gốc, giấy chứng nhận và tệp thử phá
# hiện đường dẫn rút gọn (nhật ký và tệp thử phá tải được bản gốc), bảng So sánh các phiên tên cột ngắn, bộ lọc Điều tra dạng nút, bảng LIME rộng, biểu đồ SHAP theo lớp hiện
# đủ tên, 7.557 ms. Lần 11 (29/11 tối): nút lọc loại tấn công tự xuống dòng (wrap=True), bảng LIME 3 cột vừa khung,
# So sánh các phiên chia hai bảng vừa khung. Chỉ đổi bản web; tệp trên máy nhóm giữ nguyên.
# Mỗi tệp là các cặp (đoạn cũ, đoạn mới) áp lên bản web vừa gom; đoạn cũ phải có đúng một lần, thiếu một đoạn thì giữ
# nguyên cả tệp và báo. ui_common.py phải thay được trước (các trang dùng hàm mới trong đó).
WEB9 = """
eNrsvXtzHNeRJ/pVaqirRRfVaHY33k2BHpKiHiOSokVK1l4At7e6uhooo1/qrgYBtzExXsfu7MSEY+zxOBy+Hq8te3U1Go/C4ytv
TIwYExNxoes/9ztIn2R/mXlO1Tn1aAAkSJEUaIsEqk6dZ548eTJ/mTm9EO1MmtHkQsPZuDAJm/6g1xv0K8ODC2XnQjTy+tuXqs17
g/528/2J12/efeu69a7WfC30es2xFzW3vSi47x1Yr+vNN4OIvmz2Bs2dsL9jvV1o3tlBnVHo7zT3vGY7DNCTkWeVWWy+JvXizcRH
2WBovV+OW/Ang9B6tYLqqePRTtjcDXlMW/QyGGKwU3uw9KBHdeCnC53OUr1TX1pdXVpbra61lrxqvb7U8fy1jl9rryz6q8tedcVf
XlzqrAQ13/dXVlbqK9WVanUhWGkttzvUhR4NOaTa1la8am2lvlxfbAera0vLnr+8tlCreWud1SWvHdRWVheXasvVur9Qry90WouL
q0EQLC93/KVOsOYtelSb71GfNzYuhL3hYBQ5O1Gvu9lXv3x7POjHvwzG8Y9R2As28YYqOPa7/qTXCkbjvHpGQbZKTOTGhVtX37jt
rDvNnhf2Mdp20C25m/1bb71y42bz1Tdu3sC7zuYFftGcUuHDyrcHrW7Y2rxAlbzgzMd/nGtffPab/rbTO/rVxHgsnT/Ldq4ffeDv
ONs7oTP+4sGPnN3wiwffnzjv4p+/jJzbXs8ptagnzv2g5dRXL9VqbsOplleq9WXn//sXZ6G6UllZrfGPq+WFF62uNl95643mK1ff
QXfG0ajS83YDIsRxabp5obyJ9du8UMFP8g/9hoeHGMi7NDiUaQd+2PO68TsqGe0MJmOv3x7H3x86jvOC4+8MnJZM2RCvvbFzNzro
BqOG0+5UxvRjpTMY9byoVKlUys7Fi5Ow8u5tl6Zjs+93vfHYad4dNDb7qA310v+uffHgB77T++LBzyKZm89/hLlxOvMYTIh2aM4y
09WgmZ+OB6V9t1FZ7BxuXnDmr6gJu6zf9d1GWb1RE1iRhl8Ljz5wotEXD/7a2d05+gMNZgeDUmtT8ncmXzz4aVh2bg/6getso9Xf
Of3tycHRP/ad/s4f/znpXITfvnjwi/52RQYj9Teb4+4gGjebmODS5oU9zClPAb1rBx28D/th1GyWxkG3U3b2XDUh9IceVfbw4Z79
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
"""


def thay_web9(g):
    import base64 as _b64
    import zlib as _zlib
    d9 = json.loads(_zlib.decompress(_b64.b64decode("".join(WEB9.split()))).decode("utf-8"))
    ui_ok = False
    for duong in d9["thu_tu"]:
        m = d9["tep"][duong]
        p = J(g.ra, *duong.split("/"))
        if duong != "ui_common.py" and not ui_ok:
            g.va.append({"tep": duong, "ket_qua": "KHÔNG thay vì ui_common.py chưa thay được, giữ nguyên", "mo_ta": m["mo_ta"]})
            continue
        if not os.path.exists(p):
            g.va.append({"tep": duong, "ket_qua": "không có tệp, bỏ qua", "mo_ta": m["mo_ta"]})
            continue
        with open(p, "rb") as f:
            raw = f.read()
        bom = raw.startswith(b"\xef\xbb\xbf")
        s = (raw[3:] if bom else raw).decode("utf-8")
        crlf = "\r\n" in s
        s = s.replace("\r\n", "\n")
        ma_s = hashlib.sha256(s.encode("utf-8")).hexdigest()
        if ma_s == m["ma_moi"]:
            g.va.append({"tep": duong, "ket_qua": "đã là bản lần 11", "mo_ta": m["mo_ta"]})
            ui_ok = ui_ok or duong == "ui_common.py"
            continue
        t = s
        for cu, moi in m["cap"]:
            if t.count(cu) != 1:
                t = None
                break
            t = t.replace(cu, moi)
        if t is None:
            g.va.append({"tep": duong, "ket_qua": "KHÔNG thay: tệp khác bản em có, giữ nguyên", "mo_ta": m["mo_ta"]})
            continue
        try:
            compile(t, duong, "exec")
        except SyntaxError as e:
            g.va.append({"tep": duong, "ket_qua": f"KHÔNG thay: lỗi cú pháp sau khi vá ({e}), giữ nguyên", "mo_ta": m["mo_ta"]})
            continue
        with open(p, "wb") as f:
            f.write((b"\xef\xbb\xbf" if bom else b"") + (t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
        dung = ma_s == m["ma_cu"]
        g.va.append({"tep": duong, "ket_qua": "đã thay (lần 11)" if dung else
                     "đã vá từng đoạn (lần 11; tệp trên máy khác bản em thử ở chỗ khác)", "mo_ta": m["mo_ta"]})
        ui_ok = ui_ok or duong == "ui_common.py"
    if ui_ok:
        for cu, moi, mo_ta in d9["app"]:
            va_tep(g, "app_dashboard.py", cu, moi, mo_ta)
    else:
        g.va.append({"tep": "app_dashboard.py", "ket_qua": "KHÔNG vá vì ui_common.py chưa thay được",
                     "mo_ta": "thanh trạng thái riêng cho nhóm Kiểm chứng"})
    # Ô tải tệp của Streamlit mặc định ghi "200MB"; Hộp đen công khai nhận tối đa 20 MB nên bản web đặt đúng 20 MB.
    p = J(g.ra, ".streamlit", "config.toml")
    mo_ta = "ô tải tệp ghi đúng giới hạn 20 MB (maxUploadSize)"
    if not os.path.exists(p):
        g.va.append({"tep": ".streamlit/config.toml", "ket_qua": "không có tệp, bỏ qua", "mo_ta": mo_ta})
        return
    with open(p, encoding="utf-8", newline="") as f:
        s = f.read()
    nl = "\r\n" if "\r\n" in s else "\n"
    if re.search(r"^\s*maxUploadSize\s*=", s, re.M):
        kq = "đã có maxUploadSize, giữ nguyên"
    else:
        dong = "maxUploadSize = 20   # (gom_demo_len_web) MB; Hộp đen công khai nhận tối đa 20 MB" + nl
        if re.search(r"^\[server\][ \t]*\r?$", s, re.M):
            s = re.sub(r"^(\[server\][ \t]*\r?\n)", lambda x: x.group(1) + dong, s, count=1, flags=re.M)
        else:
            s = s.rstrip("\r\n") + nl + nl + "[server]" + nl + dong
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(s)
        kq = "đã vá"
    g.va.append({"tep": ".streamlit/config.toml", "ket_qua": kq, "mo_ta": mo_ta})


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
    if "KHONG_GOM_LAI.txt" in khac:   # 07/12 (lần 12): bản web có sửa làm thẳng trong thư mục này, gom lại sẽ xóa mất
        sys.exit(f"DỪNG: {ra} có tệp KHONG_GOM_LAI.txt. Thư mục này có các sửa làm thẳng trên bản web (30/11 – 07/12: "
                 "chuyên môn nhóm 1, mã nguồn thực nghiệm, đổi chữ, lần 12) mà công cụ gom chưa có; gom lại sẽ xóa các sửa đó. "
                 "Không gom; hỏi lại trước.")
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
    # 28/11: đổi tên trang theo ý thầy (Phòng thi kín -> Buồng kiểm chứng độc lập; Phòng thi: tự thi -> Hộp đen công khai).
    va_tep(g, "app_dashboard.py", 'st.Page("trang/7_Phong_thi_kin.py", title="Phòng thi kín", icon=":material/verified_user:")',
           'st.Page("trang/7_Phong_thi_kin.py", title="Buồng kiểm chứng độc lập", icon=":material/verified_user:", url_path="Buong_kiem_chung_doc_lap")',
           "menu: trang 7 tên mới Buồng kiểm chứng độc lập")
    va_tep(g, "app_dashboard.py", 'st.Page("trang/8_Phong_thi.py", title="Phòng thi: tự thi", icon=":material/quiz:")',
           'st.Page("trang/8_Phong_thi.py", title="Hộp đen công khai", icon=":material/quiz:", url_path="Hop_den_cong_khai")',
           "menu: trang 8 tên mới Hộp đen công khai")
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
    thay_web9(g)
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
