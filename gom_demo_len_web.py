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
  - (28/11, lần 9) bản web sửa giao diện theo góp ý: số kiểu Việt Nam ở mọi trang và biểu đồ, thanh trạng thái
    riêng cho nhóm Kiểm chứng, nút Tổng quan SOC 2 hàng, thẻ số và sơ đồ luồng co theo khung, bảng rộng và
    làm tròn, biểu đồ SHAP nền tối theo lớp, đường dẫn ngắn ở Buồng kiểm chứng, ô tải tệp 20 MB;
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


# ------------------------------------------------------------------ lần 9 (28/11/2026): sửa giao diện bản web
# Theo danh sách góp ý (soát trên web 28/11): số ghi kiểu Việt Nam (0,7026; 307.781) ở mọi trang, kể cả biểu đồ; thanh
# trạng thái riêng cho nhóm Kiểm chứng; Tổng quan SOC 2 hàng nút; thẻ số chia đều, sơ đồ luồng co theo khung; bảng rộng
# và làm tròn; Hiệu năng mô hình đổi tiêu đề, biểu đồ SHAP nền tối theo lớp; Điều tra cảnh báo báo "xong 4/4 bước";
# Buồng kiểm chứng hiện đường dẫn ngắn; ô tải tệp ghi đúng 20 MB. Chỉ đổi bản web; tệp trên máy nhóm giữ nguyên.
# Mỗi tệp là các cặp (đoạn cũ, đoạn mới) áp lên bản web vừa gom; đoạn cũ phải có đúng một lần, thiếu một đoạn thì giữ
# nguyên cả tệp và báo. ui_common.py phải thay được trước (các trang dùng hàm mới trong đó).
WEB9 = """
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
ZibQoONOPTGwM9fihZ+Lo8sHqk68WHGq3/lZT5rm/a/4Hhd06elOP93pL8ZO16wQxn634w3/9Hf8iUJ8UAyc/610iTlSyMST3ZrW
GGbu8yeA7xNGg0wkS1p7S+fJN/9nFuKkWnqiuaj9HoECcJuOjTh97skQmFNxAE1lgclyitT1Xbv8515b7UItnFbvjbvxMvQQr5b3
eNo6pftKY4QBRW+BOYniBjNLIAlQXcYpoItpOUKkgV+HCsnLEulJYmGcLu0JlzZXrv4K1hhqMOsMYHihi2k685aoZAYM2Y2Rgoi1
CHDuVALKlykO3cPvyV8/ksB4KqIehwWXLPQqmDfhfXel+PtUdWjdcvt0yTjDiUfOrzi3yQM7DJClfs91cBxMyb0aqVPQmxnSRTne
lPrVam+sturu+uq631qprrt1t7PZabdbqyur1XV/vVFfa3c6a43V+mZtbWW149bXvU23Wm/5Kw2v2litEimjMqw21VZbrdc2N/Gt
u7a+urrW9ny/U1v11tZqm43N1nprY63mt6t1b3V1061vuJ01b7XWavudjZa3WvX9VaoNAdVJ6yjMD9Gmo8vQAAICgiSXWsMx4gfq
SReYu6Jk0wA30dnXHt6n9Tx37osf0AruU4inHoCllIDRSKvYUmjyc+coRc1HmOERx+njlQ7K+PLBf42Y9MT2+DGeMTKbEf6feRLH
0OD5vZr03O+PwgM9hG1L3e9wWu0gx82khDSZOKQQCRenR71i3dZaVot+9FuJxvgzI5TO405OSMTQ9gu6p96+yvNnRlxcnVPdasW6
nummXlfcW3cS5vS3V0vmsUMTWYMZnyaI7eu7wtewL2ni9ocEQiB0MaJrzEjyvh8bzlVeOTxtQ8ZJ7OmckVslV+U4LOq5xFUjuTFR
+fZWzDVdqVgfZJaFOpKMLhWO78WcqSgbOebLzkxY9JKmzS6YNy36x1OfPoPU2qTmfv2i5Oto72uTgrRHPQc4SXpL0nppNKqIpbfE
KetrtvV7OMCuQUbnFPXGdkgWhBtACni1Kp15+2FGhTHk8xrdlInCpCf0TLK+RTAZAwphxqqbIM9TSrgNg75fmfR8fwQyqdVTEcBe
rJkQAqBPbJ6QDEGUE0KS3tnPYHpiUqFGLJkbZueqMm9A+2aLJ6W319vid9sUWnrXiSZDRVAnCYudE0srEYhEJ9/OXPplEqDx6cgl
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
            g.va.append({"tep": duong, "ket_qua": "đã là bản lần 9", "mo_ta": m["mo_ta"]})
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
        g.va.append({"tep": duong, "ket_qua": "đã thay (lần 9)" if dung else
                     "đã vá từng đoạn (lần 9; tệp trên máy khác bản em thử ở chỗ khác)", "mo_ta": m["mo_ta"]})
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
