# -*- coding: utf-8 -*-
"""CHỖ KẾT NỐI DỮ LIỆU: đọc tệp người dùng nộp (CSV, CSV nén .gz, Parquet), kiểm tra đúng lược đồ cột và nhãn,
và đối chiếu từng dòng với train (dòng "đã thấy" thì điểm trên dòng đó không nói lên khả năng tổng quát).
"""
import gzip
import hashlib
import io
import re

import numpy as np
import pandas as pd

from .chung import LoiPhong

WEB_34 = {"xss", "sqlinjection", "commandinjection", "backdoormalware", "browserhijacking", "uploadingattack", "web"}


def nhom_cua_nhan_34(nhan):
    """Đổi nhãn 34 loại của CICIoT2023 (ví dụ DDoS-ICMP_Flood, DictionaryBruteForce) sang 8 nhóm. Không rõ thì None."""
    k = re.sub(r"[^a-z0-9]", "", str(nhan).lower())
    if k.startswith("ddos"):
        return "DDoS"
    if k.startswith("dos"):
        return "DoS"
    if k.startswith("mirai"):
        return "Mirai"
    if k.startswith("recon") or k == "vulnerabilityscan":
        return "Recon"
    if k.startswith("benign"):
        return "Benign"
    if "spoofing" in k:
        return "Spoofing"
    if "bruteforce" in k:
        return "BruteForce"
    if k in WEB_34:
        return "Web"
    return None


def dinh_dang(data):
    if data[:2] == b"\x1f\x8b":
        return "csv.gz"
    if data[:4] == b"PAR1":
        return "parquet"
    return "csv"


def doc_bang(data):
    """bytes -> DataFrame. Hỗ trợ CSV (UTF-8, dấu phẩy hoặc chấm phẩy), CSV nén gzip, Parquet."""
    if not data:
        raise LoiPhong("Tệp rỗng.")
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except Exception:
            raise LoiPhong("Tệp .gz bị hỏng, không giải nén được.")
    if data[:4] == b"PAR1":
        try:
            return pd.read_parquet(io.BytesIO(data))
        except ImportError:
            raise LoiPhong("Máy chủ chưa cài pyarrow nên chưa đọc được Parquet. Hãy nộp tệp CSV.")
        except Exception as e:
            raise LoiPhong(f"Không đọc được tệp Parquet ({type(e).__name__}).")
    if data[:4] == b"PK\x03\x04":
        raise LoiPhong("Đây là tệp ZIP hoặc Excel. Hãy lưu thành CSV (UTF-8) rồi nộp, có thể nén .gz.")
    try:
        txt = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise LoiPhong("Tệp CSV phải lưu bằng mã UTF-8.")
    if txt.lstrip()[:1] in ("{", "["):
        raise LoiPhong("Đây là tệp JSON. Hãy nộp tệp CSV hoặc Parquet.")
    dau = txt.split("\n", 1)[0]
    sep = ";" if dau.count(";") > dau.count(",") else ","
    try:
        return pd.read_csv(io.StringIO(txt), sep=sep, low_memory=False)
    except pd.errors.ParserError as e:
        raise LoiPhong(f"Không đọc được tệp CSV: các dòng có số cột không đều ({str(e).strip()[-60:]}).")
    except Exception as e:
        raise LoiPhong(f"Không đọc được tệp CSV ({type(e).__name__}): {str(e)[:160]}")


def _tim_cot(df, ten):
    if ten in df.columns:
        return ten
    khop = [c for c in df.columns if str(c).strip().lower() == ten.lower()]
    return khop[0] if len(khop) == 1 else None


def chuan_hoa_bang(df, dac_trung, cot_nhan, lop, toi_da_dong):
    """Kiểm tra lược đồ. Trả về (X: DataFrame float64 đúng thứ tự đặc trưng, y: mảng nhãn chuỗi, ghi chú)."""
    ghi_chu = []
    goc = {f: _tim_cot(df, f) for f in dac_trung}
    thieu = [f for f, c in goc.items() if c is None]
    if thieu:
        raise LoiPhong(f"Tệp thiếu {len(thieu)} cột đặc trưng: {', '.join(thieu)}. Cần đủ {len(dac_trung)} cột "
                       f"({', '.join(dac_trung)}) và cột nhãn '{cot_nhan}'. Tải tệp mẫu để xem đúng định dạng.")
    n = len(df)
    if n == 0:
        raise LoiPhong("Tệp không có dòng dữ liệu nào.")
    if n > toi_da_dong:
        raise LoiPhong(f"Tệp có {n:,} dòng, vượt giới hạn {toi_da_dong:,} dòng mỗi lần nộp.")
    c_nhan = _tim_cot(df, cot_nhan)
    if c_nhan is not None:
        y = df[c_nhan]
    elif _tim_cot(df, "label") is not None and set(lop) >= {"Benign", "DDoS", "DoS", "Mirai"}:
        goc_nhan = df[_tim_cot(df, "label")].astype(str)
        doi = goc_nhan.map(lambda v: v if v in lop else nhom_cua_nhan_34(v))
        if doi.isna().any():
            la = goc_nhan[doi.isna()].value_counts().head(5)
            raise LoiPhong("Cột 'label' có nhãn không đổi được sang 8 nhóm: "
                           + ", ".join(f"'{k}' ({v} dòng)" for k, v in la.items()))
        y = doi
        ghi_chu.append("không có cột '" + cot_nhan + "': đã đổi nhãn ở cột 'label' (34 loại CICIoT2023) sang 8 nhóm")
    else:
        raise LoiPhong(f"Tệp không có cột nhãn '{cot_nhan}'. Phòng thi cần nhãn thật của từng dòng để chấm điểm.")
    y = y.astype(object).where(y.notna(), "").astype(str).str.strip()
    rong = int((y == "").sum())
    if rong:
        raise LoiPhong(f"Có {rong:,} dòng không có nhãn ở cột '{cot_nhan}'.")
    la = y[~y.isin(lop)].value_counts().head(8)
    if len(la):
        raise LoiPhong("Có nhãn không thuộc các lớp của mô hình (" + ", ".join(lop) + "): "
                       + ", ".join(f"'{k[:30]}' ({v:,} dòng)" for k, v in la.items()))
    X = pd.DataFrame(index=df.index)
    loi = []
    for f in dac_trung:
        cot = df[goc[f]]
        so = pd.to_numeric(cot, errors="coerce")
        hong = so.isna() & cot.notna() & (cot.astype(str).str.strip() != "")
        if hong.any():
            vd = str(cot[hong].iloc[0])[:20]
            loi.append(f"{f}: {int(hong.sum()):,} ô không phải số (ví dụ '{vd}')")
        X[f] = so.astype("float64")
    if loi:
        raise LoiPhong("Có ô không phải số. " + "; ".join(loi[:5]) + ". Số thập phân phải dùng dấu chấm.")
    a = X.to_numpy()
    vo_cuc = np.isinf(a).sum(axis=0)
    if vo_cuc.any():
        raise LoiPhong("Có giá trị vô cực ở cột: " + ", ".join(f"{f} ({int(k)})" for f, k in zip(dac_trung, vo_cuc) if k))
    qua_lon = (np.abs(np.nan_to_num(a)) > 3.0e38).sum(axis=0)
    if qua_lon.any():
        raise LoiPhong("Có giá trị quá lớn (vượt float32) ở cột: "
                       + ", ".join(f"{f} ({int(k)})" for f, k in zip(dac_trung, qua_lon) if k))
    so_trong = int(np.isnan(a).sum())
    if so_trong:
        ghi_chu.append(f"có {so_trong:,} ô trống; mô hình HGB tự xử lý ô trống, phòng thi không điền giá trị")
    return X.reset_index(drop=True), y.to_numpy(dtype=str), ghi_chu


# ---------------------------------------------------------------- đối chiếu với train
DINH_NGHIA_TRUNG = ("dòng 'đã thấy' = vector các đặc trưng (ép float32, -0 coi như 0) trùng y hệt một dòng của train; "
                    "so bằng mã BLAKE2b 64 bit của vector")


def bam_dong(X):
    """Mã 64 bit của từng dòng (mảng uint64). X: DataFrame hoặc mảng 2 chiều, đúng thứ tự đặc trưng."""
    a = np.ascontiguousarray(np.asarray(X, dtype=np.float32)) + np.float32(0.0)
    a[np.isnan(a)] = np.float32("nan")
    a = np.ascontiguousarray(a)
    hang = a.view(np.uint8).reshape(len(a), -1)
    out = np.empty(len(a), dtype=np.uint64)
    for i in range(len(a)):
        out[i] = int.from_bytes(hashlib.blake2b(hang[i].tobytes(), digest_size=8).digest(), "little")
    return out


class DauTrain:
    def __init__(self, path):
        self.mang = np.load(path, allow_pickle=False)
        if self.mang.dtype != np.uint64 or (len(self.mang) > 1 and not (self.mang[1:] > self.mang[:-1]).all()):
            raise LoiPhong("tệp đối chiếu train phải là mảng uint64 tăng dần, không trùng", 500)

    def da_thay(self, X):
        h = bam_dong(X)
        if len(self.mang) == 0:
            return np.zeros(len(h), dtype=bool)
        i = np.searchsorted(self.mang, h)
        i = np.minimum(i, len(self.mang) - 1)
        return self.mang[i] == h
