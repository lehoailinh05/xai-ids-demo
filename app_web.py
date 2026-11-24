# -*- coding: utf-8 -*-
r"""Chạy demo KÈM cổng API của phòng thi (/exam/...), để hệ thống khác gọi vào cùng phòng thi với trang demo.
Cần Streamlit 1.57 trở lên (có st.App).

    python app_web.py                      mở http://localhost:8501 (giao diện demo như cũ, thêm /exam/...)

Chạy demo như cũ, không có API:   streamlit run app_dashboard.py
Mọi chức năng trên giao diện (kể cả trang Phòng thi: tự thi) chạy được ở cả hai cách.
"""
import os
import sys

import streamlit as st

GOC = os.path.dirname(os.path.abspath(__file__))
if GOC not in sys.path:
    sys.path.insert(0, GOC)
from phong_thi_kin.api import ROUTES  # noqa: E402

if not hasattr(st, "App"):
    raise SystemExit("Streamlit trên máy này chưa có st.App (cần bản 1.57 trở lên). "
                     "Chạy demo như cũ: streamlit run app_dashboard.py")

app = st.App(os.path.join(GOC, "app_dashboard.py"), routes=ROUTES)

if __name__ == "__main__":
    app.run()
