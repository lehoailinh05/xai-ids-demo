# -*- coding: utf-8 -*-
r"""Phần dùng chung cho các script thực nghiệm bổ sung trên HGB_B đã khóa (07/12/2026).

Theo "Hướng dẫn thực nghiệm bổ sung" của PGS. TS Hoàng Trọng Minh và kế hoạch KE_HOACH_THUC_NGHIEM_BO_SUNG.md.
Mọi script nạp tệp này TRƯỚC numpy, nên số luồng CPU luôn là 1 (mục 3.2 của hướng dẫn).

Nguyên tắc cài sẵn trong mã:
- chỉ dùng HGB_B đã khóa: so ĐỦ 64 ký tự SHA-256 với hồ sơ niêm phong (config_lock.json) trước khi nạp;
- không mở tập kiểm thử cuối, phòng thi: đường dẫn chứa test_theo_file, test_moi, phong_thi, test_predictions bị chặn;
- chỉ ghi vào thư mục D:\doan\khoa_xai, không ghi đè mô hình, dữ liệu hay nhật ký cũ;
- mọi lần chạy (kể cả lần lỗi, lần dừng) được ghi thêm vào khoa_xai\logs\nhat_ky_chay.txt, không xóa dòng cũ.
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from importlib import metadata  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

PHIEN_BAN_MA = "07/12/2026"
GOC_MAC_DINH = r"D:\doan"
SEED = 42
CLASSES = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]
TEN_MO_HINH = "model_HGB_B.joblib"

# Giá trị phải khớp, lấy từ hồ sơ niêm phong (config_lock.json, khóa 08/11/2026) và kế hoạch thực nghiệm bổ sung.
KY_VONG = {
    "model_sha256": "308e1bff5443d10c690ad1146c4cc0a8940e5db3021c53caf7aa82345908c837",
    "train_sha256": "5f86aee1301ed46abf98706e0a6c2f4615ca079e6506b02eb897442e5092b0b7",
    "val_sha256": "e72c4b1c76a8d9e24ff6594ecb91e0c2fadf3b82d0abd373a211f9fcbbf32161",
    "features_sha256": "50c63850dfce94c2ed9f55dbf63fce5d5f405e0beba90890089d1c4e25f400b2",
    "model_bytes": 23472000,
    "n_iter": 407,
    "n_features": 18,
    "random_state": 42,
    "train_rows": 990156,
    "val_rows": 211999,
    "val_lop": {"Benign": 11010, "BruteForce": 196, "DDoS": 123224, "DoS": 34776, "Mirai": 25384,
                "Recon": 10235, "Spoofing": 6805, "Web": 369},
}
# Môi trường đã khóa (config_lock.json) và phiên bản shap, lime trong requirements.txt của bản web.
MOI_TRUONG = {"python": "3.14.8", "scikit-learn": "1.9.1", "numpy": "2.5.4", "pandas": "3.1.0",
              "shap": "0.54.1", "lime": "0.2.0.1"}
BAT_BUOC_KHOP = ("scikit-learn", "numpy", "pandas")

# Cấu hình thực nghiệm (mục 3.4, 5.1, 6.3 của hướng dẫn)
CO_MAU = {"global_moi_lop": 500, "local_dung": 20, "local_sai": 10, "additivity": 300, "stability": 30,
          "contrastive_sai": 20, "contrastive_dung": 10, "replay": 1000, "nen_lime": 20000}
LIME = {"num_samples": 2000, "seed_chinh": 42, "seed_on_dinh": [1, 2, 3], "top_k": 5, "num_features": 18,
        "discretize_continuous": True, "discretizer": "quartile", "lop_giai_thich": "lớp dự đoán"}
DO_THOI_GIAN = {"khoi_dong": 10, "so_luot": 3}
NGUONG_CONG_TINH = 1e-6
# Cột "HGB_B sơ bộ" của bảng 5.5 trong hướng dẫn (số đã báo cáo trước, mô hình 592 vòng, tập kiểm thử cũ chia theo dòng)
SO_BO_5_5 = {"so_mau": "230", "jaccard5": "0,401", "top1": "44,8%", "jaccard_dung": "0,408", "jaccard_sai": "0,385",
             "on_dinh": "0,647", "trung_thanh": "Chưa báo cáo", "shap": "66,4 / 71,2 ms", "lime": "152,9 / 176,1 ms"}
MOC_NGAU_NHIEN_JACCARD = 0.174
# (mã, tốc độ đặt dòng/s, trễ giả lập thêm ms, tắt XAI, chế độ)
KICH_BAN = [("GW01", 5, 0, False, "SHAP bất đồng bộ"),
            ("GW02", 10, 0, False, "SHAP bất đồng bộ"),
            ("GW03", 20, 0, False, "SHAP bất đồng bộ"),
            ("GW04", 50, 0, False, "SHAP bất đồng bộ"),
            ("GW05", 20, 300, False, "Thêm trễ XAI 300 ms"),
            ("GW06", 20, 0, True, "Chỉ phát hiện, không XAI")]
SO_LAN_GATEWAY = 3
SO_DONG_GATEWAY = 1000
HANG_DOI = 50

CAM = ("test_theo_file", "test_moi", "phong_thi", "test_predictions")
TEN_MAU = {
    "global": "xai_global_samples.csv",
    "local": "xai_comparison_samples.csv",
    "additivity": "xai_additivity_samples.csv",
    "stability": "xai_stability_samples.csv",
    "contrastive": "xai_contrastive_samples.csv",
    "replay": "gateway_replay_samples.csv",
    "nen_lime": "lime_background_20k.parquet",
}


# ---------------------------------------------------------------- đường dẫn
class DuongDan:
    def __init__(self, goc):
        self.goc = os.path.abspath(goc)
        self.tach = os.path.join(self.goc, "tach_file")
        self.demo = os.path.join(self.goc, "demo_web")
        self.processed = os.path.join(self.goc, "processed")
        self.ra = os.path.join(self.goc, "khoa_xai")
        self.model = os.path.join(self.ra, "model")
        self.configs = os.path.join(self.ra, "configs")
        self.samples = os.path.join(self.ra, "samples")
        self.results = os.path.join(self.ra, "results")
        self.figures = os.path.join(self.ra, "figures")
        self.logs = os.path.join(self.ra, "logs")
        self.dashboard = os.path.join(self.ra, "dashboard")
        self.res = {k: os.path.join(self.results, k) for k in ("shap", "lime", "gateway")}
        self.fig = {k: os.path.join(self.figures, k) for k in ("shap", "lime", "gateway")}
        self.mo_hinh_goc = os.path.join(self.tach, TEN_MO_HINH)

    def tao_thu_muc(self):
        for p in [self.ra, self.model, self.configs, self.samples, self.logs, self.dashboard,
                  *self.res.values(), *self.fig.values()]:
            kiem_ghi(p, self)
            os.makedirs(p, exist_ok=True)

    def ngan(self, p):
        """Đường dẫn ngắn để in ra màn hình."""
        try:
            return os.path.relpath(p, self.goc)
        except ValueError:
            return p


def kiem_doc(p):
    s = os.path.abspath(p).replace("\\", "/").lower()
    for x in CAM:
        if x in s:
            dung(f"đường dẫn {p} thuộc vùng không được mở ({x}). Thực nghiệm bổ sung không mở tập kiểm thử cuối "
                 "hay phòng thi.")
    return p


def kiem_ghi(p, dd):
    a, r = os.path.abspath(p), os.path.abspath(dd.ra)
    try:
        trong = os.path.commonpath([a, r]) == r
    except ValueError:
        trong = False
    if not trong:
        dung(f"không ghi ra ngoài {dd.ra}: {p}")
    kiem_doc(p)
    return p


# ---------------------------------------------------------------- in, dừng, nhật ký
class DungLai(SystemExit):
    pass


def dung(thong_bao):
    print(f"\nDỪNG: {thong_bao}", flush=True)
    raise DungLai(2)


def tieu_de(chu):
    print("\n" + "=" * 78 + f"\n{chu}\n" + "=" * 78, flush=True)


def muc(chu):
    print(f"\n--- {chu}", flush=True)


def dong(ten, gia_tri, dat=None):
    nhan = "" if dat is None else ("  ĐẠT" if dat else "  KHÔNG ĐẠT")
    print(f"  {ten:<44} {gia_tri}{nhan}", flush=True)


def vn(x, nd=4):
    """Số kiểu Việt Nam: 0,6089 ; 1.000 ; giữ None/NaN là 'N/A'."""
    if x is None:
        return "N/A"
    try:
        if isinstance(x, float) and x != x:
            return "N/A"
        if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
            return f"{int(x):,}".replace(",", ".")
        s = f"{float(x):,.{nd}f}"
        return s.replace(",", "§").replace(".", ",").replace("§", ".")
    except Exception:
        return str(x)


def vn_g(x, so_chu_so=5):
    """Giá trị đặc trưng gọn (5 chữ số có nghĩa), dấu phẩy thập phân: 60,2 ; 3,6502e-05."""
    try:
        return f"{float(x):.{so_chu_so}g}".replace(".", ",")
    except Exception:
        return str(x)


class _Tee:
    def __init__(self, *ss):
        self.ss = ss

    def write(self, x):
        for s in self.ss:
            try:
                s.write(x)
            except Exception:
                pass
        return len(x)

    def flush(self):
        for s in self.ss:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        return False


def bay_gio():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def tao_parser(mo_ta):
    ap = argparse.ArgumentParser(description=mo_ta)
    ap.add_argument("--goc", default=GOC_MAC_DINH, help=r"thư mục gốc đồ án (mặc định D:\doan)")
    return ap


def chay(ten, args, ham):
    """Chạy ham(dd, args): ghi màn hình vào khoa_xai\\logs\\<ten>.txt (nối thêm) và nhật ký chung."""
    dd = DuongDan(args.goc)
    if not os.path.isdir(dd.tach):
        print(f"DỪNG: không thấy thư mục {dd.tach}. Kiểm tra lại ổ D:.")
        sys.exit(2)
    dd.tao_thu_muc()
    f = open(os.path.join(dd.logs, f"{ten}.txt"), "a", encoding="utf-8")
    goc_out, goc_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(goc_out, f), _Tee(goc_err, f)
    t0 = time.time()
    tham_so = " ".join(sys.argv[1:])
    print(f"\n##### {ten} | bắt đầu {bay_gio()} | tham số: {tham_so or '(không)'} | mã thực nghiệm bản {PHIEN_BAN_MA}")
    print(f"Python: {sys.executable}")
    trang_thai, ma = "XONG", 0
    try:
        ham(dd, args)
    except DungLai:
        trang_thai, ma = "DỪNG", 2
    except KeyboardInterrupt:
        print("\nĐÃ NGẮT (Ctrl+C).")
        trang_thai, ma = "NGẮT", 130
    except SystemExit as e:
        trang_thai, ma = ("XONG", 0) if not e.code else ("DỪNG", int(e.code) if isinstance(e.code, int) else 2)
    except Exception:
        traceback.print_exc()
        trang_thai, ma = "LỖI", 1
    giay = time.time() - t0
    print(f"\n##### {ten} | {trang_thai} | {bay_gio()} | {giay / 60:.1f} phút")
    with open(os.path.join(dd.logs, "nhat_ky_chay.txt"), "a", encoding="utf-8") as g:
        g.write(f"{bay_gio()} | {ten} | {trang_thai} | {giay:.0f} s | tham số: {tham_so or '-'}\n")
    sys.stdout, sys.stderr = goc_out, goc_err
    f.close()
    if trang_thai != "XONG":
        print(f"\nChụp màn hình phần cuối (từ chữ DỪNG/LỖI) gửi em. Nhật ký đầy đủ: {dd.ngan(f.name)}")
    sys.exit(ma)


# ---------------------------------------------------------------- tệp
def sha256(p):
    kiem_doc(p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _mac_dinh_json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if v != v else v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _sach_nan(o):
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: _sach_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sach_nan(v) for v in o]
    return o


def ghi_json(p, obj, dd):
    kiem_ghi(p, dd)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_sach_nan(obj), f, ensure_ascii=False, indent=1, default=_mac_dinh_json)


def doc_json(p):
    kiem_doc(p)
    with open(p, encoding="utf-8-sig") as f:
        return json.load(f)


def ghi_csv(df, p, dd):
    kiem_ghi(p, dd)
    df.to_csv(p, index=False, encoding="utf-8-sig")


def cot_parquet(p):
    kiem_doc(p)
    try:
        import pyarrow.parquet as pq
        return list(pq.read_schema(p).names)
    except ImportError:
        return list(pd.read_parquet(p).columns)


def so_dong_parquet(p):
    kiem_doc(p)
    try:
        import pyarrow.parquet as pq
        return int(pq.ParquetFile(p).metadata.num_rows)
    except ImportError:
        return int(len(pd.read_parquet(p)))


def doc_parquet(p, columns=None):
    kiem_doc(p)
    return pd.read_parquet(p, columns=columns)


# ---------------------------------------------------------------- môi trường, máy
def phien_ban(goi):
    try:
        return metadata.version(goi)
    except Exception:
        return None


def kiem_moi_truong(can_xai=False, in_ra=True):
    import sklearn  # noqa: F401
    pb = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
          "scikit-learn": phien_ban("scikit-learn"), "shap": phien_ban("shap"), "lime": phien_ban("lime"),
          "matplotlib": phien_ban("matplotlib"), "pyarrow": phien_ban("pyarrow"), "psutil": phien_ban("psutil"),
          "joblib": phien_ban("joblib"), "scipy": phien_ban("scipy")}
    if in_ra:
        muc("Môi trường Python (không nâng cấp thư viện)")
    loi = []
    for k, v in MOI_TRUONG.items():
        co = pb.get(k)
        if k == "python":
            ok = (co or "").split(".")[:2] == v.split(".")[:2]
            if in_ra:
                dong(f"Python (khóa {v})", co, ok)
            if not ok:
                loi.append(f"Python {co} khác bản khóa {v}")
            elif co != v and in_ra:
                print(f"    (khác số bản vá {v} -> {co}; chấp nhận, ghi vào manifest)")
            continue
        if k in ("shap", "lime") and not can_xai:
            continue
        ok = co == v
        if in_ra:
            dong(f"{k} (khóa {v})", co or "CHƯA CÀI", ok)
        if co is None:
            loi.append(f"thiếu thư viện {k}")
        elif not ok and k in BAT_BUOC_KHOP:
            loi.append(f"{k} {co} khác bản khóa {v}")
    if loi:
        dung("sai môi trường: " + "; ".join(loi) + r". Hãy kích hoạt đúng venv cũ: D:\doan\venv_thu\Scripts\Activate.ps1 "
             "rồi chạy lại (dòng 'Python:' ở đầu phải là ...venv_thu\\Scripts\\python.exe). Không cài, không nâng cấp gói.")
    return pb


def thong_tin_may():
    import psutil
    ten_cpu = platform.processor()
    if os.name == "nt":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            ten_cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    vm = psutil.virtual_memory()
    return {"may": platform.node(), "he_dieu_hanh": platform.platform(), "cpu": ten_cpu,
            "so_nhan_vat_ly": psutil.cpu_count(logical=False), "so_luong_logic": psutil.cpu_count(logical=True),
            "ram_gib": round(vm.total / 2**30, 1), "python": sys.executable,
            "so_luong_tinh_toan": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                                  "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


# ---------------------------------------------------------------- mô hình, cấu hình, mẫu
def nap_mo_hinh(p, sha_kv):
    h = sha256(p)
    if h != sha_kv:
        dung(f"mã SHA-256 của {p} là {h}, khác mô hình đã khóa {sha_kv}. Không nạp.")
    import joblib
    return joblib.load(p), h


def doc_cau_hinh(dd):
    p = os.path.join(dd.configs, "experiment_config.json")
    if not os.path.exists(p):
        dung("chưa có khoa_xai\\configs\\experiment_config.json: hãy chạy bước 1 (01_check_model.py) trước.")
    return doc_json(p)


def doc_mau(dd, khoa, cfg):
    """Đọc một tập mẫu của T1, kiểm mã băm đúng như lúc T1 ghi, trả (bảng, X đúng kiểu số và thứ tự đặc trưng)."""
    ten = TEN_MAU[khoa]
    p = os.path.join(dd.samples, ten)
    if not os.path.exists(p):
        dung(f"thiếu tập mẫu {ten}: chạy lại bước 1.")
    h = sha256(p)
    kv = cfg["mau"][khoa]["sha256"]
    if h != kv:
        dung(f"tập mẫu {ten} đã bị sửa sau bước 1 (mã {h[:12]}… khác {kv[:12]}…). Không chạy tiếp; báo em.")
    feats = cfg["features"]
    if ten.endswith(".parquet"):
        df = doc_parquet(p)
    else:
        df = pd.read_csv(p, encoding="utf-8-sig", dtype={"category": str, "du_doan": str})
    X = df[feats].astype({f: cfg["dtypes"][f] for f in feats})
    return df, X


def shap_3d(sv, n, nf, nc):
    """Đưa kết quả shap_values về mảng (số dòng × số đặc trưng × số lớp)."""
    a = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)
    if a.shape == (n, nf, nc):
        return a.astype(float)
    if a.shape == (nc, n, nf):
        return np.transpose(a, (1, 2, 0)).astype(float)
    if a.shape == (n, nc, nf):
        return np.transpose(a, (0, 2, 1)).astype(float)
    dung(f"mảng SHAP có hình {a.shape}, không đưa được về {n} × {nf} × {nc}: kiểm tra phiên bản shap.")


def thong_ke(a):
    a = np.asarray([x for x in a if x is not None], dtype=float)
    if a.size == 0:
        return {"n": 0, "tb": None, "p50": None, "p95": None, "p99": None, "lon_nhat": None, "nho_nhat": None,
                "do_lech": None}
    return {"n": int(a.size), "tb": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "lon_nhat": float(a.max()),
            "nho_nhat": float(a.min()), "do_lech": float(a.std(ddof=1)) if a.size > 1 else 0.0}


def top_k(v, k=5):
    """Chỉ số k đặc trưng có |giá trị| lớn nhất; bằng nhau thì giữ thứ tự đặc trưng."""
    return [int(i) for i in np.argsort(-np.abs(np.asarray(v, dtype=float)), kind="stable")[:k]]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else float("nan")


# ---------------------------------------------------------------- hình
def plt_cai():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "figure.dpi": 100, "savefig.dpi": 160, "axes.spines.top": False,
                         "axes.spines.right": False})
    dau_phay = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    return plt, dau_phay


def luu_hinh(fig, p, dd):
    kiem_ghi(p, dd)
    fig.savefig(p, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
