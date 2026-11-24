import streamlit as st
import os as _os  # (gom_demo_len_web) trỏ dữ liệu vào thư mục du_lieu của bản web khi chưa đặt biến môi trường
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

import ui_common as ui

ui.page_config()
ui.inject_css()

pages = {
    "Vận hành": [
        st.Page("trang/0_Tong_quan_SOC.py", title="Tổng quan SOC", icon=":material/space_dashboard:", default=True),
        st.Page("trang/1_Giam_sat_gateway.py", title="Giám sát Gateway", icon=":material/monitoring:"),
        st.Page("trang/4_Gateway_truc_tiep.py", title="Gateway trực tiếp", icon=":material/play_circle:"),
    ],
    "An ninh AI": [
        st.Page("trang/3_Phan_tich_va_dieu_tra.py", title="Điều tra cảnh báo", icon=":material/manage_search:"),
        st.Page("trang/2_Ket_qua_mo_hinh.py", title="Hiệu năng mô hình", icon=":material/query_stats:"),
    ],
    "Kiểm chứng": [
        st.Page("trang/6_Ket_qua_cuoi.py", title="Kết quả cuối", icon=":material/fact_check:"),
        st.Page("trang/7_Phong_thi_kin.py", title="Phòng thi kín", icon=":material/verified_user:"),
        st.Page("trang/8_Phong_thi.py", title="Phòng thi: tự thi", icon=":material/quiz:"),
    ],
}
nav = st.navigation(pages)


@st.fragment(run_every=1)
def thanh_trang_thai():
    """Thanh trạng thái tự cập nhật mỗi giây (đồng hồ, mức đe dọa, chế độ gateway) mà không chạy lại cả trang."""
    ui.status_bar()


@st.fragment(run_every=2)
def the_may():
    ui.sidebar_may()


thanh_trang_thai()
with st.sidebar:
    the_may()
nav.run()
