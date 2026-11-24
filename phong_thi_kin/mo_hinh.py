# -*- coding: utf-8 -*-
"""CHỖ KẾT NỐI MÔ HÌNH. Phòng thi không phụ thuộc mô hình cụ thể: mỗi kiểu mô hình là một lớp chuyển đổi có
    .ten, .sha256, .lop (danh sách nhãn), .du_doan(X) -> mảng nhãn (chuỗi)
X là DataFrame có đúng các cột đặc trưng ghi trong phong.json, kiểu float64.

Hiện có kiểu "sklearn_joblib" (mô hình scikit-learn lưu bằng joblib, ví dụ HGB_B). Thêm kiểu mới (ONNX, XGBoost,
một mô hình gọi qua HTTP...) thì viết một lớp như MoHinhSklearn rồi khai báo trong KIEU. Chỉ quản trị viên được
đăng ký mô hình (bằng quan_tri.py trên máy nhóm): trang web không nhận tệp mô hình từ người lạ, vì nạp tệp joblib
(pickle) lạ có thể chạy mã độc.
"""
import gzip
import io

import numpy as np

from .chung import LoiPhong, sha_bytes

QUY_TAC = {
    "argmax_proba_float32": "dự đoán = lớp có xác suất lớn nhất (argmax predict_proba), đầu vào ép float32, "
                            "không ngưỡng, không hệ số nhân",
    "predict": "dự đoán = model.predict(X)",
}


def doc_byte_mo_hinh(path):
    """Tệp mô hình có thể lưu nén gzip (.joblib.gz) để nhẹ khi đưa lên mạng; mã băm luôn tính trên tệp joblib gốc."""
    with open(path, "rb") as f:
        b = f.read()
    return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b


class MoHinhSklearn:
    kieu = "sklearn_joblib"

    def __init__(self, ten, path, sha256, dac_trung, lop, quy_tac="argmax_proba_float32"):
        b = doc_byte_mo_hinh(path)
        if sha_bytes(b) != sha256:
            raise LoiPhong(f"mô hình {ten}: mã SHA-256 của tệp khác mã đã niêm phong", 500)
        if quy_tac not in QUY_TAC:
            raise LoiPhong(f"mô hình {ten}: quy tắc dự đoán lạ '{quy_tac}'", 500)
        import joblib
        self.m = joblib.load(io.BytesIO(b))
        self.ten, self.sha256, self.quy_tac = ten, sha256, quy_tac
        self.dac_trung, self.lop = list(dac_trung), list(lop)
        cls = [str(c) for c in self.m.classes_]
        if cls != self.lop:
            raise LoiPhong(f"mô hình {ten}: danh sách lớp {cls} khác phong.json {self.lop}", 500)
        fn = getattr(self.m, "feature_names_in_", None)
        if fn is not None and [str(x) for x in fn] != self.dac_trung:
            raise LoiPhong(f"mô hình {ten}: tên hoặc thứ tự đặc trưng khác phong.json", 500)
        self._lop_np = np.array(cls, dtype=object)

    def du_doan(self, X):
        Xd = X[self.dac_trung]
        if self.quy_tac == "argmax_proba_float32":
            proba = self.m.predict_proba(Xd.astype("float32"))
            return self._lop_np[proba.argmax(axis=1)].astype(str)
        return np.asarray(self.m.predict(Xd)).astype(str)


KIEU = {"sklearn_joblib": MoHinhSklearn}


def nap(muc, path, dac_trung, lop):
    lop_mh = KIEU.get(muc.get("kieu", "sklearn_joblib"))
    if lop_mh is None:
        raise LoiPhong(f"kiểu mô hình '{muc.get('kieu')}' chưa được hỗ trợ", 500)
    return lop_mh(muc["ten"], path, muc["sha256"], dac_trung, lop, muc.get("quy_tac", "argmax_proba_float32"))
