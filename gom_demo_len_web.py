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
  - (28–29/11, lần 9 và 10) bản web sửa giao diện theo góp ý: số kiểu Việt Nam ở mọi trang và biểu đồ, thanh trạng thái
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


# ------------------------------------------------------------------ lần 9 và 10 (28–29/11/2026): sửa giao diện bản web
# Theo danh sách góp ý (soát trên web 28/11): số ghi kiểu Việt Nam (0,7026; 307.781) ở mọi trang, kể cả biểu đồ; thanh
# trạng thái riêng cho nhóm Kiểm chứng; Tổng quan SOC 2 hàng nút; thẻ số chia đều, sơ đồ luồng co theo khung; bảng rộng
# và làm tròn; Hiệu năng mô hình đổi tiêu đề, biểu đồ SHAP nền tối theo lớp; Điều tra cảnh báo báo "xong 4/4 bước";
# Buồng kiểm chứng hiện đường dẫn ngắn; ô tải tệp ghi đúng 20 MB. Lần 10 (29/11): nhật ký gốc, giấy chứng nhận và tệp thử phá
# hiện đường dẫn rút gọn (nhật ký và tệp thử phá tải được bản gốc), bảng So sánh các phiên tên cột ngắn, bộ lọc Điều tra dạng nút, bảng LIME rộng, biểu đồ SHAP theo lớp hiện
# đủ tên, 7.557 ms. Chỉ đổi bản web; tệp trên máy nhóm giữ nguyên.
# Mỗi tệp là các cặp (đoạn cũ, đoạn mới) áp lên bản web vừa gom; đoạn cũ phải có đúng một lần, thiếu một đoạn thì giữ
# nguyên cả tệp và báo. ui_common.py phải thay được trước (các trang dùng hàm mới trong đó).
WEB9 = """
eNrsvXtzHNd1L/pVOtTVwbQ0GM4M3kNBDklRj4ikZJGWdS6AO6enpwdoYV6a6QEBj5GKjysnJ5VyxY7jcvkmPrHso+sojsrxlU+l
IlYqVRe6/vN+B+mT3N9aa+/uvfsxA5AgRVJQYgLo3r2fa6+99lq/tdb0UrQ3aUaTSw1n69IkbPqDXm/QrwyPLpWdS9HI6+9erjbv
Dvq7zQ8mXr95563r1rta87XQ6zXHXtTc9aLgnndkva433wwi+rLZGzT3wv6e9Xap+fYe6oxCf6954DXbYYCejDyrzHLzNakXbyY+
ygZD6/1q3II/GYTWqzVUTx2P9sLmfshj2qGXwRCDndqDpQc9qgO/Xep0Vuqd+sr6+srGenWjteJV6/WVjudvdPxae23ZX1/1qmv+
6vJKZy2o+b6/trZWX6uuVatLwVprtd2hLvRoyCHVtrHmVWtr9dX6cjtY31hZ9fzVjaVazdvorK947aC2tr68Ulut1v2len2p01pe
Xg+CYHW14690gg1v2aPafI/6vLV1KewNB6PI2Yt63e2++uP98aAf/zEYx79GYS/YxhuqYO53/UmvFYzGefWMgmyVmMitS7euvnHb
2XSaPS/sY7TtoFtyt/u33nrlxs3mq2/cvIF3ne1L/KI5pcLHlfcHrW7Y2r5ElTznLMb/Ode++OxX/V2nd/KLifFYOn+e7Vw/+dDf
c3b3Qmf8xf0fOfvhF/e/P3HexY+/iJzbXs8ptagnzr2g5dTXL9dqbsOplteq9VXn//lXZ6m6Vllbr/Gv6+Wl562uNl95643mK1e/
he6Mo1Gl5+0HRIjj0nT7Unkb67d9qYLf5Af9hYfHGMi7NDiUaQd+2PO68TsqGe0NJmOv3x7H3x87jvOc4+8NnJZM2RCvvbFzJzrq
BqOG0+5UxvRrpTMY9byoVKlUys4LL0zCyru3XZqO7b7f9cZjp3ln0NjuozbUS/937Yv7P/Cd3hf3fxbJ3Hz+I8yN01nEYEK0Q3OW
ma4Gzfx0PCgduo3Kcud4+5Kz+LKasCv6Xd9tlNUbNYEVafi18ORDJxp9cf+vnP29k9/TYPYwKLU2JX9v8sX9n4Zl5/agH7jOLlr9
rdPfnRyd/FPf6e/94V+SzkX464v7P+/vVmQwUn+zOe4OonGziQkubV86wJzyFNC7dtDB+7AfRs1maRx0O2XnwFUTQv/Ro8oBPjyw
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
            g.va.append({"tep": duong, "ket_qua": "đã là bản lần 10", "mo_ta": m["mo_ta"]})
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
        g.va.append({"tep": duong, "ket_qua": "đã thay (lần 10)" if dung else
                     "đã vá từng đoạn (lần 10; tệp trên máy khác bản em thử ở chỗ khác)", "mo_ta": m["mo_ta"]})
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
