"""Tổng quan SOC: trung tâm giám sát, cập nhật mỗi giây.

Gateway phát lại vector đặc trưng ĐÃ TRÍCH SẴN của tập test (chưa có khâu bắt gói và trích đặc trưng); độ trễ là thời gian suy luận
đo trên PC, một luồng CPU. Hai chế độ, đều dùng dữ liệu thật, không có sự kiện minh họa:
- TRỰC TIẾP: nút "Chạy gateway thật" khởi động gateway_cli.py (cùng tiến trình với trang Gateway trực tiếp). Gateway phát
  các dòng của tập test cũ (chia theo dòng) theo tốc độ đặt, mô hình phân loại từng dòng, SHAP giải thích cảnh báo; trang đọc nhật ký đang
  được ghi và cập nhật mỗi giây.
- PHÁT LẠI: chiếu lại một phiên gateway đã ghi theo đúng nhịp thời gian của phiên. Gateway phát dòng i vào giây i/tốc độ;
  giải thích của cảnh báo i hiện ở giây i/tốc độ + độ trễ giải thích đã ghi. Không thêm hay sửa sự kiện nào; ở cuối phiên mọi
  số trùng với nhật ký và tóm tắt phiên (đã kiểm ở kiem_tra_doc_lap.py mục H).
Nhãn thật của từng dòng lấy lại từ test.parquet bằng đúng cách gateway chọn dòng (seed 42), như kiem_tra_doc_lap.py mục H.

07/12 (lần 13): thêm bộ số liệu MÔ HÌNH KHÓA (mặc định, chọn ở thanh bên): HGB_B đã khóa (SHA-256 308e1bff…), 18 phiên gateway
của thực nghiệm bổ sung (GW01–GW06, mỗi kịch bản 3 lần) phát lại 1.000 dòng tập kiểm định của bản khóa; nhãn thật đọc thẳng từ
nhật ký (trường true). Gateway thật và Thử nhanh một luồng chạy trên mô hình khóa sau khi so SHA-256. Bộ "Sơ bộ" giữ nguyên như cũ.
"""
import json
import os
import time

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

import gw_live as gw
import ui_common as ui

ui.inject_css()
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(APP_DIR, "gateway_cli.py")
_L0 = st.session_state.get("gw_live")
_L0_chay = bool(_L0) and _L0["proc"].poll() is None
BO = ui.chon_bo_so_lieu(ep=(_L0.get("bo", "so_bo") if _L0_chay else None))   # gateway đang chạy: giữ bộ của nó
LK = BO == "khoa"                     # 07/12 (lần 13): đang xem bộ số liệu mô hình khóa
TK = ui.thong_tin_khoa()
KQC = ui.ket_qua_cuoi() if LK else None
MH_KHOA = ui.kiem_mo_hinh_khoa()[0] if LK else None      # 'khop' | 'lech' | 'thieu'
MAU_PHAT = ui.px("samples", "gateway_replay_samples.csv")
MAU_THU = ui.px("samples", "xai_global_samples.csv")
TEN_MH = TK["ten"] if LK else ui.MAIN
TR = ui.doc_json("test_results.json") or {}
XN = ui.doc_json("xac_nhan_results.json")
KD = ui.doc_json("KIEM_TRA_DOC_LAP.json")
FEATS = ui.dac_trung_khoa() if LK else (ui.doc_json("selected_features.json") or {}).get("selected", [])
MM = (TR.get("models") or {}).get(ui.MAIN, {})
QD = []
if os.path.exists(ui.p("nhat_ky_quyet_dinh.jsonl")):
    with open(ui.p("nhat_ky_quyet_dinh.jsonl"), encoding="utf-8") as f:
        QD = [json.loads(x) for x in f if x.strip()]
KHOA = any(q.get("ten") == "khoa_cau_hinh" for q in QD)
f4 = lambda x: f"{ui.so(x):.4f}" if isinstance(x, (int, float)) else "–"
KY_NGAN = next((v for k_, v in (("_sqrtw", "trọng số √balanced"), ("_cw", "trọng số balanced"), ("_smote", "SMOTE"))
                if ui.MAIN.endswith(k_)), "trọng số balanced" if ui.MAIN in ("DecisionTree", "RandomForest") else "không")
SO_SU_KIEN = 14          # số dòng trong luồng sự kiện
CUA_SO = 60              # cửa sổ biểu đồ lưu lượng (giây của đồng hồ phiên)

if LK:
    ui.header("Trung tâm giám sát",
              "Gateway phát lại vector đặc trưng đã trích sẵn, phân loại từng dòng bằng HGB_B đã khóa và giải thích cảnh báo bằng SHAP. "
              "Chạy gateway ngay tại đây, hoặc chiếu lại đúng nhịp thời gian một phiên đã ghi của thực nghiệm bổ sung. Độ trễ là thời gian "
              "suy luận trên máy chạy gateway (phiên ghi sẵn: máy cá nhân, i5-1240P; chạy trên web: máy chủ web dùng chung), một luồng CPU; "
              "chưa gồm bắt gói và trích đặc trưng.",
              [("Mô hình", f"HGB_B khóa · {TK['sha8']}…"), ("Dữ liệu phát lại", "tập kiểm định · tách theo tệp"),
               ("Thực nghiệm", TK["ngay"]), ("Macro-F1 kiểm thử cuối", f4(KQC["macro_f1"]) if KQC else "–")])
    ui.note("Trang này chạy trên HGB_B đã khóa, cùng tệp mô hình với trang Kết quả cuối (SHA-256 "
            f"{TK['sha8']}…, {TK['n_iter']} vòng boosting). Luồng phát lại là 1.000 dòng rút từ tập kiểm định của bản khóa (seed 42); "
            "tập này dùng chung tệp nguồn với tập huấn luyện, nên tỷ lệ đúng, FAR và tỷ lệ phát hiện trên luồng chỉ để minh họa, lạc quan hơn "
            "đánh giá cuối (test tách theo tệp, chấm một lần) ở trang Kết quả cuối. Số sơ bộ (test cũ chia theo dòng) xem bằng ô Bộ số liệu ở thanh bên.")
    if MH_KHOA != "khop":
        ui.note("Tệp mô hình khóa " + ("không có trong thư mục tach_file" if MH_KHOA == "thieu" else "có SHA-256 KHÔNG khớp bản khóa")
                + ": trang không chạy gateway thật và Thử nhanh một luồng trên tệp này. Phiên đã ghi vẫn xem được.", "alert")
else:
    ui.header("Trung tâm giám sát",
              "Gateway phát lại vector đặc trưng đã trích sẵn của tập test cũ (chia theo dòng), phân loại từng dòng bằng ML và giải thích cảnh báo bằng SHAP. "
              "Chạy gateway ngay tại đây, hoặc chiếu lại một phiên đã ghi đúng nhịp thời gian. Độ trễ là thời gian suy luận trên máy chạy gateway (phiên ghi sẵn: PC của nhóm; chạy trên web: máy chủ web dùng chung), "
              "một luồng CPU; chưa gồm bắt gói và trích đặc trưng.",
              [("Mô hình", ui.MAIN), ("Dòng test", f"{ui.so(TR.get('test_rows', 0)):,}"), ("Macro-F1 test cũ", f4(MM.get("macro_f1")))])
    ui.note("Bộ số liệu SƠ BỘ: trang này minh họa chuỗi phát hiện và giải thích trên HGB_B thăm dò và tập test cũ (chia theo dòng). "
            "Kết quả chính dùng HGB_B đã khóa (chọn Mô hình khóa ở thanh bên); đánh giá cuối (test tách theo tệp, chấm một lần) nằm ở trang Kết quả cuối.")


# ---------------- Trạng thái phiên: trực tiếp hoặc phát lại ----------------
def tong_tg(det_all, exp_all, dt):
    """Độ dài phiên theo đồng hồ phiên: dòng cuối được phát hoặc giải thích cuối cùng xong, lấy mốc muộn hơn."""
    if det_all.empty:
        return 0.0
    t_det = float(det_all["id"].max()) * dt
    t_exp = max((i * dt + e["delay_ms"] / 1000 for i, e in exp_all.items()), default=0.0)
    return max(t_det, t_exp)


@st.cache_data(show_spinner=False)
def nhan_that(so_dong):
    """Nhãn thật của các dòng gateway đã phát: chọn lại đúng như gateway_cli.py (seed 42, sắp theo chỉ số)."""
    pq = ui.p("test.parquet")
    if not os.path.exists(pq):
        return None
    y = pd.read_parquet(pq, columns=["category"])["category"].astype(str).to_numpy()
    sel = np.sort(np.random.default_rng(42).choice(len(y), size=min(int(so_dong), len(y)), replace=False))
    return y[sel]


def nhan_tu_nhat_ky(det_all):
    """Nhãn thật ghi ngay trong nhật ký (gateway mô hình khóa và gateway lần 13 ghi trường true), xếp theo mã dòng."""
    if det_all is None or det_all.empty or "true" not in det_all.columns:
        return None
    y = np.full(int(det_all["id"].max()) + 1, None, dtype=object)
    y[det_all["id"].to_numpy(dtype=int)] = det_all["true"].astype(str).to_numpy()
    return y


def duong_log(L_):
    """Đường dẫn nhật ký của phiên trực tiếp (bộ khóa ghi ở du_lieu/khoa_xai/live, bộ sơ bộ ở thư mục dữ liệu)."""
    return L_.get("log_path") or ui.p(L_["log"])


logs = ui.ds_phien_bo(BO)
L = st.session_state.get("gw_live")
live_chay = bool(L) and L["proc"].poll() is None
if L and not live_chay and not L.get("da_xem"):          # phiên trực tiếp vừa kết thúc: chuyển sang xem toàn bộ phiên đó
    L["da_xem"] = True
    if duong_log(L) in logs:
        st.session_state["pl"] = {"path": duong_log(L), "t0": 0.0, "toc": st.session_state.get("pl", {}).get("toc", 1)}
        st.session_state["nguon"] = duong_log(L)
pl = st.session_state.get("pl")
if logs and (not pl or pl["path"] not in logs):           # lần đầu mở trang (hoặc vừa đổi bộ số liệu): phát lại phiên mặc định
    pl = st.session_state["pl"] = {"path": ui.phien_mac_dinh_bo(BO), "t0": time.time(),
                                   "toc": (pl or {}).get("toc", 1)}
if pl and st.session_state.get("nguon") not in logs:
    st.session_state["nguon"] = pl["path"]
if pl and "toc_sel" not in st.session_state:
    st.session_state["toc_sel"] = pl["toc"]


def doi_nguon():
    st.session_state["pl"] = {"path": st.session_state["nguon"], "t0": time.time(), "toc": st.session_state["pl"]["toc"]}


def doi_toc():
    p_ = st.session_state["pl"]
    moi = st.session_state.get("toc_sel") or p_["toc"]
    now = time.time()
    t = (now - p_["t0"]) * p_["toc"]                      # giữ nguyên vị trí đang xem, chỉ đổi tốc độ
    p_["t0"], p_["toc"] = now - t / moi, moi


def tu_dau():
    st.session_state["pl"]["t0"] = time.time()


def toi_cuoi():
    st.session_state["pl"]["t0"] = 0.0


def bat_gateway():
    rate, n = int(st.session_state.get("lv_rate", 10)), int(st.session_state.get("lv_n_k" if LK else "lv_n", 1000))
    _ban = gw.ban_khac(ui.DATA_DIR) if hasattr(gw, "ban_khac") else None   # (gom_demo_len_web) bản web
    if _ban:
        st.session_state["lv_loi"] = _ban
        return
    if LK:      # 07/12 (lần 13): HGB_B đã khóa (gateway so SHA-256 trước khi nạp), phát lại tệp mẫu tập kiểm định
        out_dir = ui.px("live")
        lg, sm = gw.log_names_khoa(rate, 0)
        for f in (lg, sm):
            try:
                os.remove(os.path.join(out_dir, f))
            except OSError:
                pass
        try:
            proc, fh, out_path = gw.start_khoa(CLI, ui.LOCK_DIR, MAU_PHAT, out_dir, rate, n, 0, TK["sha"], ui.DATA_DIR,
                                               nguon="mẫu phát lại tập kiểm định (mô hình khóa)")
        except Exception as ex:
            st.session_state["lv_loi"] = str(ex)
            return
        # đường dẫn đầy đủ: trang Gateway trực tiếp đọc cùng phiên bằng ui.p(log), với đường dẫn đầy đủ thì ui.p giữ nguyên
        st.session_state["gw_live"] = {"proc": proc, "fh": fh, "stdout": out_path, "log": os.path.join(out_dir, lg),
                                       "summary": os.path.join(out_dir, sm), "log_path": os.path.join(out_dir, lg),
                                       "n": n, "rate": rate, "extra": 0, "t0": time.time(), "stopped": False, "bo": "khoa"}
        return
    lg, sm = gw.log_names(rate, 0)
    for f in (lg, sm):
        try:
            os.remove(ui.p(f))
        except OSError:
            pass
    try:
        proc, fh, out_path = gw.start(CLI, ui.DATA_DIR, rate, n, 0)
    except Exception as ex:
        st.session_state["lv_loi"] = str(ex)
        return
    st.session_state["gw_live"] = {"proc": proc, "fh": fh, "stdout": out_path, "log": lg, "summary": sm,
                                   "n": n, "rate": rate, "extra": 0, "t0": time.time(), "stopped": False, "bo": "so_bo"}


def dung_gateway():
    L_ = st.session_state.get("gw_live")
    if L_ and L_["proc"].poll() is None:
        L_["proc"].terminate()
        L_["stopped"] = True


if LK:
    thieu = [os.path.basename(f) for f in (MAU_PHAT, ui.mo_hinh_khoa_path(), os.path.join(ui.LOCK_DIR, "selected_features.json"))
             if not os.path.exists(f)]
    if MH_KHOA == "lech":
        thieu.append("mô hình khóa đúng SHA-256")
else:
    thieu = [f for f in ("test.parquet", ui.MODEL_FILE, "selected_features.json") if not os.path.exists(ui.p(f))]
if not os.path.exists(CLI):
    thieu.append("gateway_cli.py")
# 28/11: hai hàng điều khiển (phát lại phiên đã ghi / gateway thật) để nút không bị cắt chữ khi khung hẹp
# (ví dụ màn hình 1440px, zoom 100%, mở thanh bên).
c1, c2, c3, c4 = st.columns([2.2, 1.5, 1, 1], vertical_alignment="bottom")
with c1:
    if logs:
        st.selectbox("Phiên đã ghi để phát lại", logs, key="nguon", on_change=doi_nguon, format_func=ui.ten_phien,
                     disabled=live_chay)
with c2:
    if logs:
        st.segmented_control("Tốc độ phát lại", [1, 2, 5, 10], key="toc_sel", required=True, format_func=lambda x: f"×{x}",
                             on_change=doi_toc, disabled=live_chay,
                             help="×1 là đúng nhịp thời gian lúc ghi. Các tốc độ khác chỉ tua nhanh, không đổi sự kiện.")
c3.button("Từ đầu", icon=":material/replay:", on_click=tu_dau, disabled=live_chay or not logs, width="stretch")
c4.button("Tới cuối", icon=":material/skip_next:", on_click=toi_cuoi, disabled=live_chay or not logs, width="stretch")
d1, d2, d3 = st.columns([1.5, 1.1, 3.1], vertical_alignment="center")
d3.caption(("Gateway thật: HGB_B đã khóa phân loại từng dòng của tệp mẫu ngay lúc này" if LK else
            "Gateway thật: mô hình phân loại từng dòng ngay lúc này")
           + ", SHAP giải thích cảnh báo (khác với phát lại phiên đã ghi).")
if live_chay:
    d1.button("Dừng gateway", icon=":material/stop_circle:", on_click=dung_gateway, width="stretch")
else:
    d1.button("Chạy gateway thật", icon=":material/play_arrow:", type="primary", on_click=bat_gateway,
              disabled=bool(thieu), width="stretch",
              help=("Thiếu: " + ", ".join(thieu)) if thieu else
              ("Khởi động gateway thật trên HGB_B đã khóa (so SHA-256 trước khi nạp): phân loại từng dòng của tệp mẫu tập kiểm "
               "định, SHAP giải thích cảnh báo." if LK else
               "Khởi động gateway thật: mô hình phân loại từng dòng của tập test ngay lúc này, SHAP giải thích cảnh báo."))
with d2.popover("Tham số", icon=":material/tune:", width="stretch", disabled=live_chay):
    st.select_slider("Tốc độ gateway (dòng/giây)", [5, 10, 20], value=10, key="lv_rate")
    if LK:
        st.select_slider("Số dòng phát", [200, 500, 1000], value=1000, key="lv_n_k")
        st.caption("Phát lại theo thứ tự tệp mẫu gateway_replay_samples.csv (1.000 dòng tập kiểm định của bản khóa, cùng tệp với 18 phiên "
                   "thực nghiệm). Nhật ký ghi vào du_lieu/khoa_xai/live với nhãn 'chạy từ ứng dụng'; các phiên của thực nghiệm không bị ghi đè.")
    else:
        st.select_slider("Số dòng phát", [500, 1000, 2000, 5000], value=1000, key="lv_n")
        st.caption("Dòng lấy ngẫu nhiên (seed 42) từ tập test cũ (chia theo dòng). Nhật ký ghi vào thư mục dữ liệu với nhãn "
                   "'chạy từ ứng dụng'; phiên đo cho báo cáo (chạy bằng dòng lệnh) không bị ghi đè.")
loi = st.session_state.pop("lv_loi", None)
if loi:
    ui.note(f"Không khởi động được gateway: {loi}", "alert")


def tg(x):
    """Thời điểm theo đồng hồ phiên: +mm:ss.s"""
    return f"+{int(x // 60):02d}:{ui.so(x % 60):04.1f}"


def luong_su_kien(det, exp, dt, ys, chi_canh_bao, moc):
    """HTML luồng sự kiện: dòng được phân loại và giải thích SHAP xong, mới nhất ở trên. Sự kiện mới hơn `moc` được làm nổi."""
    d = det[det["alert"]] if chi_canh_bao else det
    d = d.tail(SO_SU_KIEN)
    evs = [(r.id * dt, 0, r) for r in d.itertuples(index=False)]
    t_min = float(d["id"].iloc[0]) * dt if len(d) else 0.0
    evs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    evs = evs[:SO_SU_KIEN]
    rows = ['<div class="ev h"><span>Thời điểm</span><span>Dòng</span><span>Nhãn</span><span>P / ms</span>'
            '<span>Sự kiện</span><span>Nhãn thật</span></div>']
    for t_, loai, x in evs:
        moi = " moi" if t_ > moc else ""
        if loai == 0:
            r = x
            if r.explain == "dropped":
                cls, ms = "a d", "CẢNH BÁO"
            elif r.alert:
                cls, ms = "a", "CẢNH BÁO"
            else:
                cls, ms = "b", "cho qua"
            ms += f" · {ui.so(r.detect_ms):.1f} ms"
            y = ys[r.id] if ys is not None and r.id < len(ys) else None
            th = (f'<span class="th {"ok" if y == r.pred else "sai"}">{ui.esc(y)} {"✓" if y == r.pred else "✗"}</span>'
                  if y is not None else '<span class="th">–</span>')
            rows.append(f'<div class="ev {cls}{moi}"><span>{tg(t_)}</span><span>#{r.id}</span><span class="lb">{ui.esc(r.pred)}</span>'
                        f'<span>{ui.so(r.p):.3f}</span><span class="ms">{ui.esc(ms)}</span>{th}</div>')
        else:
            i, e = x
            top = " · ".join(f"{f_['feature']} {ui.so(f_['shap']):+.2f}" for f_ in e.get("top", [])[:2])
            rows.append(f'<div class="ev x{moi}"><span>{tg(t_)}</span><span>#{i}</span><span class="lb">SHAP</span>'
                        f'<span>{ui.so(e["explain_ms"]):,.0f} ms</span><span class="ms">{ui.esc(top)}</span>'
                        f'<span class="th">trễ {ui.so(e["delay_ms"]):,.0f} ms</span></div>')
    return '<div class="feed">' + "".join(rows) + "</div>", (evs[0][0] if evs else moc)


def thuoc_do(k, m):
    r = 100.0 * k / m if m else 0.0
    return (f'<div class="bl" style="margin:14px 0 6px 0">Mức đe dọa · {k}/{m} dòng gần nhất bị báo tấn công</div>'
            f'<div class="gauge"><div class="gz"><i style="width:10%;background:{ui.OK}"></i><i style="width:40%;background:{ui.WARN}"></i>'
            f'<i style="width:50%;background:{ui.ALERT}"></i></div><div class="gm" style="left:{r:.1f}%"></div></div>'
            '<div class="gl"><span style="left:0">0</span><span style="left:10%">10%</span><span style="left:50%">50%</span>'
            '<span style="left:100%">100%</span></div>')


def man_hinh(che_do, dang_chay):
    now = time.time()
    L_ = st.session_state.get("gw_live")
    if che_do == "live":
        if not (L_ and L_["proc"].poll() is None):
            st.rerun()                                     # gateway vừa dừng: chạy lại cả trang để chuyển sang xem toàn phiên
        path = duong_log(L_)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            ui.note(("Đang khởi động gateway: so SHA-256 và nạp mô hình khóa, tệp mẫu và SHAP" if L_.get("bo") == "khoa"
                     else "Đang khởi động gateway: nạp mô hình, tập test và SHAP") + f" ({ui.so(now - L_['t0']):,.0f} giây)…")
            return
        det_all, exp_all, S = ui.doc_phien(path, os.path.getmtime(path))
        if det_all.empty:
            ui.note(f"Đang khởi động gateway ({ui.so(now - L_['t0']):,.0f} giây)…")
            return
        dt, N, rate = 1.0 / L_["rate"], int(L_["n"]), float(L_["rate"])
        det, exp = det_all, exp_all
        t, T = float(det["id"].max()) * dt, (N - 1) * dt
        ys = nhan_tu_nhat_ky(det_all)
        if ys is None:
            ys = nhan_that(N)
        khoa_moi = (path, L_["t0"])
        dang_phat = True
    else:
        pl_ = st.session_state["pl"]
        path = pl_["path"]
        det_all, exp_all, S = ui.doc_phien(path, os.path.getmtime(path))
        if det_all.empty:
            ui.note("Phiên này chưa có dòng nào.", "warn")
            return
        dt = ui.nhip_phien(path, S)
        T = tong_tg(det_all, exp_all, dt)
        t = min((now - pl_["t0"]) * pl_["toc"], T)
        if dang_chay and t >= T:
            st.rerun()                                     # phát lại xong: chạy lại cả trang để tắt tự làm mới
        det = det_all[det_all["id"].to_numpy() * dt <= t + 1e-9]
        exp = {i: e for i, e in exp_all.items() if i * dt + e["delay_ms"] / 1000 <= t + 1e-9}
        N = int(S["rows"]) if S else len(det_all)
        rate = float(S["rate_per_s"]) if S else 1.0 / dt
        ys = nhan_tu_nhat_ky(det_all)
        if ys is None and S and not ui.la_phien_khoa(path):
            ys = nhan_that(N)
        khoa_moi = (path, pl_["t0"])
        dang_phat = dang_chay

    n = len(det)
    al = det["alert"].to_numpy(bool)
    tt = det["id"].to_numpy() * dt
    alerts, n_exp = int(al.sum()), len(exp)
    n_drop = int((det["explain"] == "dropped").sum())
    pend = max(int((det["explain"] == "queued").sum()) - n_exp, 0)
    dang_gt = 1 if pend else 0   # bộ giải thích làm lần lượt: còn cảnh báo chưa xong thì đúng 1 cái đang được giải thích
    cho = pend - dang_gt          # số cảnh báo nằm trong hàng đợi (không vượt QMAX)
    muc, tone, k, m = ui.muc_de_doa(det)
    w5 = min(5.0, t)
    r5 = int((tt > t - w5).sum()) / w5 if w5 > 0 else None
    moi10 = int((al & (tt > t - 10)).sum())
    p50, p95 = float(np.percentile(det["detect_ms"], 50)), float(np.percentile(det["detect_ms"], 95))
    thap = int((al & (det["p"].to_numpy() < 0.6)).sum())
    toc = st.session_state["pl"]["toc"] if che_do != "live" else 1
    nhan_che_do = "Gateway trực tiếp" if che_do == "live" else (f"Phát lại ×{toc}" if dang_phat else "Phiên đã ghi")
    st.session_state["_sb"] = dict(ts=now, muc=muc, tone=tone, k=k, m=m, thap=thap, ds=ui.ds_chuong(det), che_do=nhan_che_do,
                                   che_do_tone="ok" if che_do == "live" else "info", live=dang_phat, bo=BO)

    # ---- dải trạng thái phiên ----
    ghi_luc = ui.gio_ghi(path, S)
    if che_do == "live":
        chip = ui.status_chip("Trực tiếp", "ok", live=True)
        mo_ta = f"<b>Gateway đang chạy</b> · {ui.so(rate):g} dòng/s · {ui.esc(TEN_MH)} phân loại từng dòng ngay lúc này"
    elif dang_phat:
        chip = ui.status_chip(f"Phát lại ×{toc}", "info", live=True)
        mo_ta = (f"<b>Chiếu lại nhật ký</b> {ui.esc(ui.ten_phien(path))} · ghi lúc {ghi_luc} · "
                 f"{'đúng nhịp thời gian lúc ghi' if toc == 1 else f'tua nhanh {toc} lần'}")
    else:
        chip = ui.status_chip("Hết phiên", "info")
        mo_ta = f"<b>Toàn bộ phiên</b> {ui.esc(ui.ten_phien(path))} · ghi lúc {ghi_luc} · bấm Từ đầu để phát lại"
    tien_do = min(n / N, 1.0) if N else 0.0
    st.markdown(
        f'<div class="live"><div class="lr">{chip}<span class="lt">{mo_ta}</span><span class="sp"></span>'
        f'<span class="lc">đồng hồ phiên <b>{ui.dong_ho(t)}</b> / {ui.dong_ho(T)} · <b>{ui.so(n):,}</b>/{ui.so(N):,} dòng</span>'
        f'<span class="clk">{time.strftime("%H:%M:%S")}</span></div>'
        f'<div class="pg"><i style="width:{tien_do * 100:.1f}%;background:{ui.OK if che_do == "live" else ui.BLUE}"></i></div></div>',
        unsafe_allow_html=True)

    ui.strip([
        ("Trạng thái IDS", muc, f"{k}/{m} dòng gần nhất bị báo tấn công", "big " + tone),
        ("Dòng đã xử lý", f"{ui.so(n):,}", f"trên {ui.so(N):,} dòng của phiên", ""),
        ("Tốc độ 5 giây qua", f"{ui.so(r5):.1f} dòng/s" if r5 else "–", f"đặt {ui.so(rate):g} dòng/s, đồng hồ phiên", ""),
        ("Phát hiện p50", f"{ui.so(p50):.1f} ms", f"p95 {ui.so(p95):.1f} ms, 1 luồng CPU", ""),
        ("Cảnh báo", f"{ui.so(alerts):,}", f"+{moi10} trong 10 giây qua", "alert" if alerts else "ok"),
        ("Giải thích SHAP", f"{ui.so(n_exp):,}/{ui.so(alerts):,}", f"chưa xong {pend} · bị bỏ {n_drop}", "warn" if n_drop else "ok"),
    ])

    left, right = st.columns([2.15, 1], gap="medium")
    with left:
        expl = (S or {}).get("explain_ms") or {}
        if not expl and n_exp:
            expl = {"p50": float(np.median([e["explain_ms"] for e in exp.values()]))}
        tong_kd, lech_kd = (KD or {}).get("tong"), (KD or {}).get("lech")
        last = det.iloc[-1]
        if LK:
            nguon_phu = f"tập kiểm định bản khóa, {ui.so(N):,} dòng"
            nguon_goi_y = ("1.000 dòng rút từ tập kiểm định của bản khóa (seed 42), cùng tệp với 18 phiên thực nghiệm. Tập kiểm định "
                           "dùng chung tệp nguồn với tập huấn luyện, nên số trên luồng lạc quan hơn đánh giá cuối")
        else:
            nguon_phu = f"test cũ (chia theo dòng), {ui.so(TR.get('test_rows', 0)):,} dòng"
            nguon_goi_y = "Dòng lấy ngẫu nhiên (seed 42) từ tập test cũ (chia theo dòng), mô hình chưa từng thấy khi huấn luyện"
        nodes = [
            dict(ten="Nguồn phát lại", icon="db", phu=nguon_phu, hang=1, cot=1, noi_phai=True,
                 pct=tien_do, nhan_pct=f"{ui.so(n):,}/{ui.so(N):,}", mau=ui.OK, goi_y=nguon_goi_y),
            dict(ten="Gateway", icon="router", phu=f"đặt {ui.so(rate):g} dòng/s", hang=1, cot=2, noi_phai=True,
                 pct=(r5 / rate) if r5 else None, nhan_pct=f"{ui.so(r5):.1f} dòng/s" if r5 else "",
                 mau=ui.OK if not r5 or r5 >= 0.9 * rate else ui.WARN),
            dict(ten="Phân loại", icon="cpu", phu=f"#{int(last['id'])} → {last['pred']} ({ui.so(last['p']):.1%})", hang=1, cot=3,
                 noi_phai=True, pct=alerts / n, nhan_pct=f"cảnh báo {alerts / n:.0%}", mau=ui.ALERT if alerts else ui.OK,
                 hot=bool(last["alert"]) and dang_phat, goi_y=f"{TEN_MH}, {len(FEATS)} đặc trưng. Thanh: tỷ lệ dòng bị báo tấn công"),
            dict(ten="Hàng đợi", icon="queue", phu=f"tối đa {gw.QMAX}, đang chờ {cho}{' + 1 đang giải thích' if dang_gt else ''}",
                 hang=1, cot=4, noi_phai=True, pct=cho / gw.QMAX, nhan_pct=f"{cho}/{gw.QMAX}",
                 mau=ui.WARN if n_drop or cho >= 0.6 * gw.QMAX else ui.OK,
                 goi_y=f"Cảnh báo chờ tính SHAP, tối đa {gw.QMAX}. Hàng đợi đầy thì cảnh báo mới vẫn được ghi nhưng không được giải thích (bị bỏ)."),
            dict(ten="Nhật ký", icon="log", phu=os.path.basename(path).replace("gateway_log_", ""), hang=1, cot=5, pct=tien_do,
                 nhan_pct=f"{ui.so(n + n_exp):,} sự kiện", mau=ui.OK),
            (dict(ten="Kiểm chứng", icon="check",
                  phu=(f"kiểm thử cuối: Macro-F1 {f4(KQC['macro_f1'])}" if KQC else "kiểm thử cuối: trang Kết quả cuối"),
                  hang=2, cot=3, noi_tren=True, pct=(KQC or {}).get("macro_f1"),
                  nhan_pct=("SHA-256 khớp bản khóa" if MH_KHOA == "khop" else "SHA-256 chưa khớp"),
                  mau=ui.OK if MH_KHOA == "khop" else ui.WARN,
                  goi_y=f"Điểm chấm một lần trên test tách theo tệp (trang Kết quả cuối), cùng tệp mô hình SHA-256 {TK['sha8']}…")
             if LK else
             dict(ten="Kiểm chứng", icon="check", phu=f"Macro-F1 test cũ {f4(MM.get('macro_f1'))}", hang=2, cot=3, noi_tren=True,
                  pct=MM.get("macro_f1"), nhan_pct=f"xác nhận {f4(XN['ket_qua'][ui.MAIN]['macro_f1'])}" if XN else "",
                  mau=ui.OK if tong_kd and lech_kd == 0 else ui.WARN, goi_y="Đánh giá cuối (test tách theo tệp): xem trang Kết quả cuối")),
            dict(ten="Điều tra", icon="log", phu=f"{ui.so(thap):,} cảnh báo p < 0,6 cần người xem", hang=2, cot=5, noi_tren=True,
                 pct=None, mau=ui.WARN if thap else ui.OK, goi_y="Xem ở trang Điều tra cảnh báo"),
        ]
        lg = (f'<div class="lg"><span><i style="background:{ui.OK}"></i>Hoạt động</span><span><i style="background:{ui.BLUE}"></i>Luồng dữ liệu</span>'
              f'<span><i style="background:{ui.WARN}"></i>Cần chú ý</span><span><i style="background:{ui.ALERT}"></i>Tấn công</span></div>')
        st.markdown('<div class="panel">' + ui.panel_head("Luồng xử lý", "Từ dòng lưu lượng tới cảnh báo · "
                                                          + ui.ten_phien(path), lg)
                    + ui.flow(nodes, chay=dang_phat) + "</div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown(ui.panel_head("Lưu lượng theo thời gian",
                                      f"Số dòng mỗi giây trong {CUA_SO} giây gần nhất (0 là hiện tại) và thời gian phát hiện từng dòng"),
                        unsafe_allow_html=True)
            g1, g2 = st.columns([1.35, 1])
            sec = np.floor(tt + 1e-9).astype(int)
            cur = int(np.floor(t + 1e-9))
            mk = sec > cur - CUA_SO
            g = (pd.DataFrame({"giay": sec[mk] - cur, "loai": np.where(al[mk], "Tấn công", "Benign")})
                 .groupby(["giay", "loai"]).size().reset_index(name="so"))
            ymax = max(float(np.ceil(rate * 1.3)), float(g.groupby("giay")["so"].sum().max()) if len(g) else 1.0)
            with g1:
                st.altair_chart(ui.bd(alt.Chart(g).mark_bar(size=6).encode(
                    x=alt.X("giay:Q", scale=alt.Scale(domain=[-CUA_SO, 0.5]), title="giây (đồng hồ phiên)"),
                    y=alt.Y("so:Q", stack=True, scale=alt.Scale(domain=[0, ymax]), title="dòng / giây"),
                    color=alt.Color("loai:N", scale=alt.Scale(domain=["Benign", "Tấn công"], range=[ui.OK, ui.ALERT]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=[alt.Tooltip("giay:Q", title="Giây"), alt.Tooltip("loai:N", title="Loại"),
                             alt.Tooltip("so:Q", title="Số dòng")]).properties(height=200)), width="stretch")
            with g2:
                dl = det.tail(200)[["id", "detect_ms"]]
                base = alt.Chart(dl).mark_line(color=ui.TEAL, strokeWidth=1.4).encode(
                    x=alt.X("id:Q", title="dòng #", scale=alt.Scale(zero=False)),
                    y=alt.Y("detect_ms:Q", title="phát hiện (ms)"),
                    tooltip=[alt.Tooltip("id:Q", title="Dòng"), alt.Tooltip("detect_ms:Q", title="ms", format=".2f")])
                rule = alt.Chart(pd.DataFrame({"p95": [p95]})).mark_rule(color=ui.ALERT, strokeDash=[4, 3]).encode(y="p95:Q")
                st.altair_chart(ui.bd((base + rule).properties(height=200)), width="stretch")

        with st.container(border=True):
            h1, h2 = st.columns([2.5, 1.7], vertical_alignment="center")
            h1.markdown(ui.panel_head("Luồng sự kiện", "Mỗi dòng được phân loại, mới nhất ở trên"),
                        unsafe_allow_html=True)
            chi_cb = h2.toggle("Chỉ cảnh báo", key="feed_cb")
            fm = st.session_state.get("feed_moc")
            moc = fm["t"] if fm and fm["k"] == khoa_moi else -1.0
            html_feed, moc_moi = luong_su_kien(det, exp, dt, ys, chi_cb, moc if dang_phat else float("inf"))
            st.session_state["feed_moc"] = {"k": khoa_moi, "t": max(moc, moc_moi)}
            st.markdown(html_feed, unsafe_allow_html=True)

    with right:
        al_last = det[det["alert"]].iloc[-1] if alerts else None
        mau_last = ui.OK if last["pred"] == "Benign" else ui.ALERT
        chip2 = (ui.status_chip("Đang chạy", "ok", live=True) if che_do == "live"
                 else ui.status_chip("Phát lại", "info", live=True) if dang_phat else ui.status_chip("Phiên đã ghi", "info"))
        box = (f'<div class="box2"><div><div class="bl">Trạng thái hiện tại</div>'
               f'<div class="bv" style="color:{mau_last}"><span class="d"></span>{"BENIGN" if last["pred"] == "Benign" else "TẤN CÔNG"}</div></div>'
               f'<div><div class="bl">Dự đoán gần nhất</div><div class="bv"><span class="tag" style="color:{mau_last}">{ui.esc(last["pred"])}</span>'
               f'<span class="mono">{ui.so(last["p"]):.1%}</span></div></div>'
               + (f'<div class="full"><div class="bl">Tấn công gần nhất</div><div class="bv" style="justify-content:space-between">'
                  f'<span style="color:{ui.ALERT}">{ui.esc(al_last["pred"])}</span><span class="mono" style="color:{ui.MUTED};font-weight:500">'
                  f'#{int(al_last["id"])} · {tg(float(al_last["id"]) * dt)}</span><span class="mono">{ui.so(al_last["p"]):.1%}</span></div></div>'
                  if al_last is not None else "")
               + "</div>")
        if LK:
            kv = [("Mô hình", TK["ten"], ""),
                  ("SHA-256", f"{TK['sha8']}…", "ok" if MH_KHOA == "khop" else "alert"),
                  ("Số vòng boosting", str(TK["n_iter"]), ""),
                  ("Số đặc trưng", str(len(FEATS)), ""),
                  ("Dữ liệu huấn luyện", "tách theo tệp nguồn", ""),
                  ("Thực nghiệm XAI, gateway", TK["ngay"], ""),
                  ("Dự đoán / phút", f"{ui.so(r5 * 60):,.0f}" if r5 else "–", ""),
                  ("Macro-F1 kiểm thử cuối", f4(KQC["macro_f1"]) if KQC else "–", ""),
                  ("Đánh giá cuối", "xem trang Kết quả cuối", "")]
        else:
            kv = [("Mô hình", ui.MAIN, ""),
                  ("Xử lý mất cân bằng", KY_NGAN, ""),
                  ("Số đặc trưng", str(len(FEATS)), ""),
                  ("Cấu hình", "ĐÃ KHÓA" if KHOA else "–", "ok" if KHOA else ""),
                  ("Dự đoán / phút", f"{ui.so(r5 * 60):,.0f}" if r5 else "–", ""),
                  ("Macro-F1 test cũ (chia theo dòng)", f4(MM.get("macro_f1")), ""),
                  ("Đánh giá cuối", "xem trang Kết quả cuối", "")]
            if XN:
                kv.append(("Macro-F1 tập xác nhận", f4(XN["ket_qua"][ui.MAIN]["macro_f1"]), ""))
            if tong_kd:
                kv.append(("Kiểm chứng độc lập", f"{tong_kd - lech_kd}/{tong_kd} khớp", "ok" if lech_kd == 0 else "alert"))
        st.markdown('<div class="panel">' + ui.panel_head("Trạng thái ML-IDS", "Bộ phân loại tại gateway", chip2) + box
                    + thuoc_do(k, m) + ui.kv_rows(kv) + "</div>", unsafe_allow_html=True)

        if ys is not None:
            yt = ys[det["id"].to_numpy()]
            pr = det["pred"].astype(str).to_numpy()
            isb = yt == "Benign"
            dung = float((pr == yt).mean())
            far = float(al[isb].mean()) if isb.any() else None
            dr = float((pr[~isb] != "Benign").mean()) if (~isb).any() else None
            kv2 = [("Dòng đã có nhãn thật", f"{ui.so(n):,}", ""),
                   ("Đúng lớp (8 lớp)", f"{ui.so(dung):.2%}", ""),
                   ("Báo động giả (FAR)", f"{ui.so(far):.2%}" if far is not None else "–", "warn" if far and far > 0.1 else ""),
                   ("Tỷ lệ phát hiện tấn công", f"{ui.so(dr):.2%}" if dr is not None else "–", "ok" if dr and dr > 0.95 else ""),
                   ("Tấn công bị bỏ sót", f"{ui.so(int(((pr == 'Benign') & ~isb).sum())):,}", "")]
            st.markdown('<div class="panel">' + ui.panel_head("Độ chính xác trên luồng", "Cập nhật theo từng dòng đã phát"
                                                              + (" · mẫu tập kiểm định" if ui.la_phien_khoa(path) else ""))
                        + ui.kv_rows(kv2) + "</div>", unsafe_allow_html=True)
            if ui.la_phien_khoa(path):
                st.caption("Nhãn thật ghi ngay trong nhật ký gateway (cột category của tệp mẫu phát lại). Ở cuối phiên, FAR và tỷ lệ "
                           "phát hiện trùng với tóm tắt phiên. Mẫu lấy từ tập kiểm định, dùng chung tệp nguồn với tập huấn luyện, nên "
                           "các số này lạc quan hơn đánh giá cuối và không phải số đánh giá.")
            else:
                st.caption("Nhãn thật lấy lại từ tập test theo đúng cách gateway chọn dòng (seed 42). Ở cuối phiên, FAR và tỷ lệ "
                           "phát hiện trùng với tóm tắt phiên. Chỉ tính được vì luồng phát lại từ tập test có nhãn.")

        vc = det["pred"].value_counts().rename_axis("nhan").reset_index(name="so_dong")
        with st.container(border=True):
            st.markdown(ui.panel_head("Phân bố nhãn dự đoán", f"{ui.so(n):,} dòng đã phát"), unsafe_allow_html=True)
            st.altair_chart(ui.bd(alt.Chart(vc).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("nhan:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)), x=alt.X("so_dong:Q", title=None),
                color=alt.condition(alt.datum.nhan == "Benign", alt.value(ui.OK), alt.value(ui.ALERT)),
                tooltip=[alt.Tooltip("nhan:N", title="Nhãn"), alt.Tooltip("so_dong:Q", title="Số dòng")]
            ).properties(height=max(150, 26 * len(vc)))), width="stretch")


if live_chay:
    che_do, dang_chay = "live", True
elif pl:
    d_, e_, s_ = ui.doc_phien(pl["path"], os.path.getmtime(pl["path"]))
    che_do = "phat_lai"
    dang_chay = (time.time() - pl["t0"]) * pl["toc"] < tong_tg(d_, e_, ui.nhip_phien(pl["path"], s_))
else:
    che_do, dang_chay = None, False

if che_do is None:
    ui.note("Chưa có nhật ký gateway nào. Bấm 'Chạy gateway thật' để chạy phiên đầu tiên.", "warn")
else:
    st.fragment(man_hinh, run_every=1 if dang_chay else None)(che_do, dang_chay)

# ---------------- Thử nhanh một luồng ----------------
@st.cache_resource(show_spinner=False)
def mo_hinh(path):
    m = joblib.load(path)
    return m, shap.TreeExplainer(m)


@st.cache_data(show_spinner=False)
def du_lieu_mau(path, feats):
    """Bảng dòng có nhãn để thử: test.parquet (sơ bộ) hoặc tệp mẫu CSV của thực nghiệm (bộ khóa)."""
    if path.endswith(".parquet"):
        return pd.read_parquet(path, columns=list(feats) + ["category"])
    d_ = pd.read_csv(path, encoding="utf-8-sig")
    return d_[list(feats) + ["category"] + (["ma_dong"] if "ma_dong" in d_.columns else [])]


NGUON_THU = MAU_THU if LK else ui.p("test.parquet")
MH_THU = ui.mo_hinh_khoa_path() if LK else ui.p(ui.MODEL_FILE)
with st.container(border=True):
    st.markdown(ui.panel_head("Thử nhanh một luồng",
                              ("Lấy ngẫu nhiên một dòng của mẫu tập kiểm định (3.565 dòng, tối đa 500 mỗi lớp, nhãn đã biết), phân loại "
                               "bằng HGB_B đã khóa và giải thích bằng SHAP ngay tại đây") if LK else
                              "Lấy ngẫu nhiên một dòng của test cũ (chia theo dòng) (nhãn đã biết), phân loại và giải thích bằng SHAP ngay tại đây"),
                unsafe_allow_html=True)
    if not (FEATS and os.path.exists(NGUON_THU) and os.path.exists(MH_THU)):
        ui.note("Thiếu tệp mẫu xai_global_samples.csv hoặc tệp mô hình khóa." if LK else
                "Thiếu test.parquet hoặc file mô hình trong thư mục dữ liệu.", "warn")
    elif LK and MH_KHOA != "khop":
        ui.note("Tệp mô hình khóa không khớp SHA-256 bản khóa nên không nạp.", "alert")
    else:
        te = du_lieu_mau(NGUON_THU, tuple(FEATS))
        a, b, _ = st.columns([1.6, 1.3, 2.5], vertical_alignment="bottom")
        with a:
            lop = st.selectbox("Lớp thật của dòng", ["Ngẫu nhiên"] + sorted(te["category"].astype(str).unique()))
        with b:
            if st.button("Lấy dòng mới", type="primary", width="stretch"):
                st.session_state["thu_k"] = st.session_state.get("thu_k", 0) + 1
        k = st.session_state.get("thu_k", 0)
        pool = te.index.to_numpy() if lop == "Ngẫu nhiên" else te.index[te["category"].astype(str) == lop].to_numpy()
        i = int(np.random.default_rng(1000 + k).choice(pool))
        X = te.loc[[i], FEATS].astype("float32")
        m, ex = mo_hinh(MH_THU)
        P = m.predict_proba(X)[0]
        cl = [str(c) for c in m.classes_]
        j = int(P.argmax())
        that = str(te.at[i, "category"])
        sv = ex.shap_values(X)
        sv = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)
        v = sv[0, :, j]
        o = np.argsort(-np.abs(v))[:6]
        l1, l2 = st.columns([1, 1.6], gap="large")
        with l1:
            dung = cl[j] == that
            top3 = np.argsort(-P)[:3]
            st.markdown(
                '<div class="box2"><div><div class="bl">Nhãn thật</div>'
                f'<div class="bv"><span class="tag" style="color:{ui.OK if that == "Benign" else ui.ALERT}">{ui.esc(that)}</span></div></div>'
                '<div><div class="bl">Mô hình dự đoán</div>'
                f'<div class="bv"><span class="tag" style="color:{ui.OK if cl[j] == "Benign" else ui.ALERT}">{ui.esc(cl[j])}</span>'
                f'<span class="mono">{ui.so(P[j]):.1%}</span></div></div>'
                f'<div class="full"><div class="bl">Kết quả</div><div class="bv" style="color:{ui.OK if dung else ui.WARN}">'
                f'<span class="d"></span>{"Đúng" if dung else "Sai"} · '
                + (f'dòng #{int(te.at[i, "ma_dong"]) if "ma_dong" in te.columns else i} của tập kiểm định' if LK
                   else f'dòng #{i} của test cũ (chia theo dòng)') + '</div></div></div>'
                + ui.kv_rows([(f"P({cl[t]})", f"{ui.so(P[t]):.3f}", "") for t in top3]), unsafe_allow_html=True)
        with l2:
            sd = pd.DataFrame({"dac_trung": [FEATS[t] for t in o], "shap": v[o], "gia_tri": X.iloc[0].to_numpy()[o]})
            st.altair_chart(ui.bd(alt.Chart(sd).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("dac_trung:N", sort=alt.EncodingSortField("shap", op="max", order="descending"), title=None),
                x=alt.X("shap:Q", title=f"Đóng góp SHAP vào lớp {cl[j]}"),
                color=alt.condition(alt.datum.shap > 0, alt.value(ui.ALERT), alt.value(ui.TEAL)),
                tooltip=[alt.Tooltip("dac_trung:N", title="Đặc trưng"), alt.Tooltip("gia_tri:Q", title="Giá trị", format=".4g"),
                         alt.Tooltip("shap:Q", title="SHAP", format="+.3f")]).properties(height=230)), width="stretch")
            st.caption("Đỏ: đẩy dự đoán về lớp này; xanh: kéo ra khỏi lớp này. SHAP mô tả cách mô hình dùng đặc trưng, "
                       "không phải nguyên nhân thật của tấn công.")
