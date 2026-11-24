# -*- coding: utf-8 -*-
"""Chấm điểm một bài thi. Cách tính giống tinh_chi_so của phòng thi kín 19/11, mở rộng cho mọi danh sách lớp.

Mọi chỉ số đều tính lại được từ ma trận nhầm lẫn (số nguyên) ghi trong sổ, nên trang Kiểm tra trên trình duyệt
tính lại và so được mà không cần mô hình.
  - lop: các lớp CÓ MẶT trong nhãn thật, theo thứ tự lớp của mô hình.
  - macro_f1: trung bình F1 của các lớp có mặt (giống f1_score(labels=lop, average="macro", zero_division=0)).
  - bao_dong_gia: tỉ lệ dòng lớp lành (Benign) bị đoán là tấn công; ty_le_phat_hien: tỉ lệ dòng tấn công bị đoán
    là tấn công (bất kể đúng loại); nham_cap: ví dụ "DoS->DDoS" = tỉ lệ dòng DoS bị đoán thành DDoS.
"""
import numpy as np


def tinh_chi_so(y, p, lop_mo_hinh, lop_lanh="Benign", cap_nham=(("DoS", "DDoS"),)):
    y = np.asarray(y).astype(str)
    p = np.asarray(p).astype(str)
    n = int(len(y))
    if n == 0:
        raise ValueError("không có dòng nào để chấm")
    lops = [c for c in lop_mo_hinh if (y == c).any()]
    theo_lop, f1s = {}, []
    for c in lops:
        mt, md = y == c, p == c
        tp, n_that, n_doan = int((mt & md).sum()), int(mt.sum()), int(md.sum())
        rec = tp / n_that
        pre = tp / n_doan if n_doan else 0.0
        f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
        f1s.append(f1)
        theo_lop[c] = {"n": n_that, "recall": round(rec, 6), "precision": round(pre, 6), "f1": round(f1, 6)}
    ma_tran = {}
    for c in lops:
        vals, cnts = np.unique(p[y == c], return_counts=True)
        ma_tran[c] = {str(v): int(k) for v, k in zip(vals, cnts)}
    out = {"so_dong": n, "lop": lops, "macro_f1": round(float(np.mean(f1s)), 6),
           "accuracy": round(float((y == p).mean()), 6), "theo_lop": theo_lop, "ma_tran_nham": ma_tran,
           "doan_ra_lop_ngoai_de": round(float((~np.isin(p, lops)).mean()), 6)}
    if (y == lop_lanh).any():
        out["bao_dong_gia"] = round(float((p[y == lop_lanh] != lop_lanh).mean()), 6)
    if (y != lop_lanh).any():
        out["ty_le_phat_hien"] = round(float((p[y != lop_lanh] != lop_lanh).mean()), 6)
    nc = {}
    for a, b in cap_nham:
        if (y == a).any():
            nc[f"{a}->{b}"] = round(float((p[y == a] == b).mean()), 6)
    if nc:
        out["nham_cap"] = nc
    return out


TEN_CHI_SO = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "bao_dong_gia": "Báo động giả",
              "ty_le_phat_hien": "Phát hiện tấn công"}


def tom_tat(cs):
    """Các số chính để hiện trong bảng sổ công khai."""
    out = {k: cs[k] for k in ("macro_f1", "accuracy", "bao_dong_gia", "ty_le_phat_hien") if k in cs}
    for k, v in (cs.get("nham_cap") or {}).items():
        out[k] = v
    return out
