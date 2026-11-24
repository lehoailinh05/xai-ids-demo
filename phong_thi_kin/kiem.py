# -*- coding: utf-8 -*-
"""Gọi script kiểm tra độc lập (kiem_tra_phong_thi_web.py, đặt cạnh thư mục phong_thi_kin) trên sổ hiện tại.
Script đó viết riêng, không gọi mã của module; ở đây chỉ đưa cho nó đúng các byte người ngoài tải được."""
import os
import sys


def lay_tep_cua(p):
    """Hàm lấy tệp phụ cho script kiểm tra, đọc đúng những tệp mà người ngoài tải được qua /exam/so/..."""
    def lay(ten):
        loai, _, x = ten.partition("/")
        if loai == "du_doan" and x.endswith(".csv.gz") and "__" in x:
            ma, mh = x[:-7].split("__", 1)
            return p.tep_du_doan(ma, mh)
        if loai == "de_da_boc":
            return p.tep_de_da_boc(x.split(".")[0])
        return None
    return lay


def chay_kiem_tra(p, ma_dau_so=None):
    """Chạy script kiểm tra độc lập (kiem_tra_phong_thi_web.py, viết riêng, không gọi mã module) trên sổ hiện tại."""
    import importlib
    goc = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if goc not in sys.path:
        sys.path.insert(0, goc)
    kt = importlib.import_module("kiem_tra_phong_thi_web")
    return kt.kiem_tra(p.so.van_ban(), p.niem_phong_bytes, p.bang_ke_bytes, p.phong_bytes, lay_tep=lay_tep_cua(p),
                       ma_dau_so=ma_dau_so)
