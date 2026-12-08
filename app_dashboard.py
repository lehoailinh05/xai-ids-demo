import streamlit as st
import os as _os  # (gom_demo_len_web) trỏ dữ liệu vào thư mục du_lieu của bản web khi chưa đặt biến môi trường
_G = _os.path.dirname(_os.path.abspath(__file__))
_os.environ.setdefault("XAIIDS_WEB", "1")   # (gom_demo_len_web) bản web: máy chủ dùng chung cho mọi người xem
for _k, _v in (("XAIIDS_DIR", "processed"), ("XAIIDS_TEST", "test_moi"), ("XAIIDS_LOCK", "tach_file"),
               ("XAIIDS_PHONG_THI", "phong_thi"), ("XAIIDS_XAI", "khoa_xai")):   # 07/12: kết quả trên mô hình khóa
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
        st.Page("trang/7_Phong_thi_kin.py", title="Buồng kiểm chứng độc lập", icon=":material/verified_user:", url_path="Buong_kiem_chung_doc_lap"),
        st.Page("trang/8_Phong_thi.py", title="Hộp đen công khai", icon=":material/quiz:", url_path="Hop_den_cong_khai"),
    ],
}
nav = st.navigation(pages)


@st.fragment(run_every=1)
def thanh_trang_thai(nhom=None):
    """Thanh trạng thái tự cập nhật mỗi giây (đồng hồ, mức đe dọa, chế độ gateway) mà không chạy lại cả trang.
    (gom_demo_len_web, 28/11) Nhóm Kiểm chứng có thanh riêng: mô hình đã khóa, không có mức đe dọa và chuông."""
    ui.status_bar(nhom)


@st.fragment(run_every=2)
def the_may():
    ui.sidebar_may()


thanh_trang_thai("kiem_chung" if nav.title in {x.title for x in pages.get("Kiểm chứng", [])} else None)
with st.sidebar:
    the_may()
nav.run()
