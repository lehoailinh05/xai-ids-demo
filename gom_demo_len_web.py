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
    và app_dashboard.py tự trỏ biến XAIIDS_* vào du_lieu\ khi chưa đặt, đặt giờ Việt Nam trên máy chủ Linux;
  - bản web không ghi chữ "Nhóm 01", ghi "Chuyên đề tốt nghiệp" thay cho "Đồ án tốt nghiệp"; demo trên máy giữ nguyên;
  - GOM_LEN_WEB.json: danh sách tệp đã chép (SHA-256), tệp bỏ qua và lý do.
Mọi lần đọc kho đề đều ghi vào D:\doan\phong_thi\phan_tich\nhat_ky_doc_kho.txt.
"""
import argparse
import datetime
import fnmatch
import getpass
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
"""
GITATTRIBUTES = """# (gom_demo_len_web) Git giu nguyen tung byte moi tep: khong doi xuong dong CRLF/LF khi commit.
# Nho vay ma bam cua phong thi (niem phong, bang ke, so 19/11, ket qua) tren web khop dung ban tren may nhom.
* -text
"""
KHOI_ENV = '''import os as _os  # (gom_demo_len_web) trỏ dữ liệu vào thư mục du_lieu của bản web khi chưa đặt biến môi trường
_G = _os.path.dirname(_os.path.abspath(__file__))
for _k, _v in (("XAIIDS_DIR", "processed"), ("XAIIDS_TEST", "test_moi"), ("XAIIDS_LOCK", "tach_file"),
               ("XAIIDS_PHONG_THI", "phong_thi")):
    _os.environ.setdefault(_k, _os.path.join(_G, "du_lieu", _v))
if _os.name != "nt":  # (gom_demo_len_web) máy chủ web chạy giờ UTC: đặt giờ Việt Nam cho đồng hồ và nhật ký của demo
    import time as _time
    if _time.localtime().tm_gmtoff != 7 * 3600:
        _os.environ["TZ"] = ("Asia/Ho_Chi_Minh" if _os.path.exists("/usr/share/zoneinfo/Asia/Ho_Chi_Minh")
                             else "ICT-7")
        _time.tzset()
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
        self.chep.append({"tep": dich_tuong_doi, "byte": n, "sha256": sha(d), "ghi_chu": ly_do})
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
    va_tep(g, "trang/7_Phong_thi_kin.py", "Kết quả chính thức của đồ án vẫn là", "Kết quả chính thức của chuyên đề vẫn là",
           "ghi chuyên đề thay cho đồ án")
    va_tep(g, "trang/6_Ket_qua_cuoi.py", 'LOCK_DIR = os.environ.get("XAIIDS_LOCK", r"D:\\doan\\tach_file")\n',
           'LOCK_DIR = os.environ.get("XAIIDS_LOCK", r"D:\\doan\\tach_file")\n' + HAM_TIM,
           "thêm hàm tìm tệp mô hình trong LOCK_DIR")
    va_tep(g, "trang/6_Ket_qua_cuoi.py", '(LOCK.get("models", {}).get("HGB_B", {}) or {}).get("file", "")',
           '_tim_tep((LOCK.get("models", {}).get("HGB_B", {}) or {}).get("file", ""))', "đường dẫn mô hình HGB_B")
    va_tep(g, "trang/6_Ket_qua_cuoi.py", '(LOCK.get("models", {}).get("cw_sqrt", {}) or {}).get("file", "")',
           '_tim_tep((LOCK.get("models", {}).get("cw_sqrt", {}) or {}).get("file", ""))', "đường dẫn mô hình cw_sqrt")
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
