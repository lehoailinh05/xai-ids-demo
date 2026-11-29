import importlib.util, json, os, re, tempfile, time
import numpy as np, pandas as pd, streamlit as st
import altair as alt
import ui_common as ui
import gw_live as gw

ui.inject_css()

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(APP_DIR, "gateway_cli.py")

ui.header("Gateway trực tiếp",
          "Chạy gateway ngay trong ứng dụng: phát lại luồng, phân loại, đưa cảnh báo vào hàng đợi giải thích và xem bộ đếm cập nhật từng giây.",
          [("Mô hình", ui.MAIN),("Hàng đợi tối đa", str(gw.QMAX)), ("Nguồn phát lại", "tập test hoặc file tải lên")])

problems = []
if not os.path.exists(CLI):
    problems.append(f"Chưa có gateway_cli.py trong thư mục ứng dụng ({APP_DIR}). Hãy chép file này vào đó.")
for fn in ("test.parquet", ui.MODEL_FILE, "selected_features.json"):
    if not os.path.exists(ui.p(fn)):
        problems.append(f"Thiếu {fn} trong {ui.DATA_DIR}.")
for mod in ("shap", "psutil"):
    if importlib.util.find_spec(mod) is None:
        problems.append(f"Chưa cài thư viện {mod} (pip install {mod}).")
if problems:
    for t in problems:
        ui.note(t, "warn")
    st.stop()

S_TEST = st.session_state.get("gw_live")
S_FILE = st.session_state.get("gw_file")
run_test = bool(S_TEST) and S_TEST["proc"].poll() is None
run_file = bool(S_FILE) and S_FILE["proc"].poll() is None
running = run_test or run_file

NG_TEST, NG_FILE = "Mẫu ngẫu nhiên của tập test", "File tải lên"
if run_file:
    st.session_state["gw_nguon"] = NG_FILE
elif run_test:
    st.session_state["gw_nguon"] = NG_TEST
elif "gw_nguon" not in st.session_state:       # mở lại trang: hiện phiên gần nhất
    st.session_state["gw_nguon"] = NG_FILE if (S_FILE and (not S_TEST or S_FILE["t0"] > S_TEST["t0"])) else NG_TEST
nguon = st.radio("Nguồn dòng phát lại", [NG_TEST, NG_FILE], horizontal=True, key="gw_nguon", disabled=running,
                 help="File tải lên được phát lại từng dòng, đúng thứ tự trong file, qua cùng gateway: phân loại, hàng đợi, giải thích SHAP.")
mode_file = nguon == NG_FILE
KEY = "gw_file" if mode_file else "gw_live"
S = S_FILE if mode_file else S_TEST
UP_DIR = os.path.join(tempfile.gettempdir(), "xaiids_gateway_file")   # nhật ký của phiên file ghi ở đây, không vào thư mục dữ liệu
if os.environ.get("XAIIDS_WEB") == "1":   # (gom_demo_len_web) bản web: mỗi người xem một thư mục riêng
    UP_DIR = os.path.join(UP_DIR, st.session_state.setdefault("_ma_phien_gw", os.urandom(6).hex()))

ui.section("Tham số phiên chạy",
           ("Phát lại từng dòng của file đã tải lên, đúng thứ tự trong file. File chỉ để minh họa chuỗi xử lý, không dùng để chọn hay chấm mô hình."
            if mode_file else
            "Mỗi phiên phát lại một mẫu ngẫu nhiên (seed 42) của tập test. Dữ liệu này chỉ dùng để đo hiệu năng, không dùng để chọn mô hình."))
c1, c2, c3 = st.columns(3)
rate = c1.select_slider("Tốc độ phát (dòng/giây)", options=[5, 10, 20, 50], value=10, disabled=running)
stress = c3.checkbox("Giả lập tải nặng (+300 ms)", value=False, disabled=running,
                     help="Thêm 300 ms vào mỗi lần giải thích SHAP để xem hàng đợi đầy và cảnh báo bị bỏ giải thích thế nào. "
                          "Đây là độ trễ nhân tạo, không phải số đo thật.")

up_name, up_path, n = None, None, 0
if not mode_file:
    n = c2.select_slider("Số dòng phát lại", options=[200, 500, 1000], value=500, disabled=running)
else:
    FEATS_UP = json.load(open(ui.p("selected_features.json"), encoding="utf-8"))["selected"]
    up = st.file_uploader("File CSV hoặc Parquet (cần đủ 18 đặc trưng; cột category là nhãn, có hay không đều được)",
                          type=["csv", "parquet"], disabled=running, key="gw_upload")
    n_valid = 0
    if up is None:
        ui.note("Chọn một file để bắt đầu. Có thể dùng file_thu_tai_len.csv hoặc file_tho_khong_nhan.csv.")
    else:
        try:
            up.seek(0)
            raw_up = pd.read_parquet(up) if up.name.lower().endswith(".parquet") else pd.read_csv(up)
        except Exception as ex:
            raw_up = None
            ui.note(f"Không đọc được file: {ex}", "alert")
        if raw_up is not None:
            thieu_c = [c for c in FEATS_UP if c not in raw_up.columns]
            if thieu_c:
                ui.note("File thiếu các cột: " + ", ".join(thieu_c), "alert")
            else:
                ok_up = np.isfinite(raw_up[FEATS_UP].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")).all(axis=1)
                n_valid = int(ok_up.sum())
                co_nhan = "category" in raw_up.columns
                if n_valid == 0:
                    ui.note("Không còn dòng hợp lệ.", "alert")
                else:
                    up_name = up.name
                    up_path = os.path.join(UP_DIR, "upload_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", up.name))
                    if not running:
                        os.makedirs(UP_DIR, exist_ok=True)
                        with open(up_path, "wb") as fh_:
                            fh_.write(up.getvalue())
                    st.caption(f"File có {ui.so(len(raw_up)):,} dòng, {ui.so(n_valid):,} dòng hợp lệ; "
                               + ("có cột nhãn category, cuối phiên có FAR và tỷ lệ phát hiện." if co_nhan else "không có cột nhãn nên không tính FAR và tỷ lệ phát hiện."))
    n_cap = min(n_valid, 5000)
    with c2:
        if n_cap >= 2:
            n = st.slider("Số dòng phát lại (từ đầu file)", 1, n_cap, min(n_cap, 500), disabled=running)
        else:
            n = n_cap
            st.caption("Số dòng phát lại: " + (str(n) if n else "chưa có file hợp lệ"))

b1, b2, _ = st.columns([1, 1, 3])
go = b1.button("Bắt đầu", type="primary", disabled=running or (mode_file and not up_path), width="stretch")
stop = b2.button("Dừng", disabled=not running, width="stretch")
if n:
    st.caption(f"Phát {ui.so(n):,} dòng ở {rate} dòng/giây mất ít nhất {ui.so(n / rate):,.0f} giây, chưa kể thời gian nạp mô hình lúc khởi động.")
if stress:
    ui.note("Thử tải giả lập thêm độ trễ nhân tạo cho bước giải thích để kiểm tra hàng đợi. Không phải số đo thật.", "warn")

if go and not running and hasattr(gw, "ban_khac"):   # (gom_demo_len_web) bản web: gateway khác đang chạy
    _ban = gw.ban_khac(ui.DATA_DIR)
    if _ban:
        ui.note(_ban, "warn")
        go = False
if go and not running and mode_file:
    extra = 300 if stress else 0
    lg, sm = gw.log_names_file(rate)
    for f in (lg, sm):
        try:
            os.remove(os.path.join(UP_DIR, f))
        except OSError:
            pass
    try:
        proc, fh, out_path = gw.start(CLI, ui.DATA_DIR, rate, n, extra, input_path=up_path, out_dir=UP_DIR)
    except Exception as ex:
        ui.note(f"Không khởi động được gateway: {ex}", "alert")
        st.stop()
    st.session_state["gw_file"] = {"proc": proc, "fh": fh, "stdout": out_path, "log": os.path.join(UP_DIR, lg),
                                   "summary": os.path.join(UP_DIR, sm), "n": n, "rate": rate, "extra": extra,
                                   "t0": time.time(), "stopped": False, "nguon": "file", "ten": up_name}
    st.rerun()

if go and not running and not mode_file:
    extra = 300 if stress else 0
    lg, sm = gw.log_names(rate, extra)
    for f in (lg, sm):
        try:
            os.remove(ui.p(f))
        except OSError:
            pass
    try:
        proc, fh, out_path = gw.start(CLI, ui.DATA_DIR, rate, n, extra)
    except Exception as ex:
        ui.note(f"Không khởi động được gateway: {ex}", "alert")
        st.stop()
    st.session_state["gw_live"] = {"proc": proc, "fh": fh, "stdout": out_path, "log": lg, "summary": sm,
                                   "n": n, "rate": rate, "extra": extra, "t0": time.time(), "stopped": False}
    st.rerun()

if stop and running:
    S_ACT = S_FILE if run_file else S_TEST
    S_ACT["proc"].terminate()
    S_ACT["stopped"] = True
    st.rerun()

run_every = 1.0 if running else None


@st.fragment(run_every=run_every)
def live_panel():
    S_ = st.session_state.get(KEY)
    if not S_:
        ui.note("Chưa có phiên chạy nào trong ứng dụng. Chọn tham số rồi bấm Bắt đầu.")
        return
    alive = S_["proc"].poll() is None
    if run_every is not None and not alive:
        st.rerun()
    prog = gw.read_progress(ui.p(S_["log"]))
    elapsed = time.time() - S_["t0"]
    if prog is None:
        if alive:
            ui.note(f"Đang khởi động: nạp mô hình và dữ liệu ({ui.so(elapsed):,.0f} giây).")
        else:
            ui.note("Gateway dừng trước khi ghi được dòng nào. Nội dung báo lỗi:", "alert")
            st.code(gw.tail_text(S_["stdout"]) or "(không có nội dung)")
        return

    n_ = S_["n"]
    if S_.get("nguon") == "file":
        st.caption(f"Nguồn: file tải lên “{S_.get('ten', '')}”, phát {ui.so(n_):,} dòng đúng thứ tự trong file.")
    pend = prog["pending"]
    dang_gt = 1 if pend else 0   # bộ giải thích làm lần lượt: còn cảnh báo chưa xong thì đúng 1 cái đang được giải thích
    cho = pend - dang_gt          # số cảnh báo nằm trong hàng đợi (không vượt QMAX)
    la = prog.get("last_alert")
    if prog["alerts"]:
        msg = f"PHÁT HIỆN TẤN CÔNG: {ui.so(prog['alerts']):,} dòng bị báo là tấn công"
        if la:
            msg += f". Mới nhất: dòng #{la['id']}, nghi là {la['pred']} (xác suất {ui.so(la['p'] * 100):.1f}%)"
        ui.alert_bar(msg, blink=alive)
    ui.strip([
        ("Đã phát", f"{ui.so(prog['processed']):,}/{ui.so(n_):,}", f"{prog['processed'] / n_ * 100:.0f}%", "info"),
        ("Cảnh báo", f"{ui.so(prog['alerts']):,}", "dòng bị báo là tấn công", "alert"),
        ("Chờ giải thích", f"{cho}", f"tối đa {gw.QMAX}" + (", 1 đang giải thích" if dang_gt else ""),
         "warn" if cho >= 0.6 * gw.QMAX else ""),
        ("Đã giải thích", f"{ui.so(prog['explained']):,}", "", "ok"),
        ("Bị bỏ giải thích", f"{ui.so(prog['dropped']):,}", "hàng đợi đầy" if prog["dropped"] else "", "warn" if prog["dropped"] else ""),
    ], title=("Đang chạy" if alive else ("Đã dừng" if S_.get("stopped") else "Đã xong")))

    w = min(cho / gw.QMAX, 1.0) * 100
    color = ui.ALERT if cho >= gw.QMAX else (ui.WARN if cho >= 0.6 * gw.QMAX else ui.TEAL)
    st.markdown(
        f'<div style="margin:2px 0 14px 0"><div style="font-size:.8rem;color:{ui.MUTED};margin-bottom:4px">'
        f'Hàng đợi giải thích: {cho}/{gw.QMAX}{" · 1 cảnh báo đang được giải thích" if dang_gt else ""}</div><div style="height:10px;background:{ui.LINE};border-radius:5px;'
        f'overflow:hidden"><div style="height:10px;width:{w:.0f}%;background:{color}"></div></div></div>',
        unsafe_allow_html=True)

    if prog["detect_ms"]:
        d = np.asarray(prog["detect_ms"])
        ui.strip([("Phát hiện p50", f"{ui.so(np.percentile(d, 50)):.1f} ms", "tính đến lúc này", "info"),
                  ("Phát hiện p95", f"{ui.so(np.percentile(d, 95)):.1f} ms", "", "info")], title="Thời gian phát hiện")

    le = prog["last_explain"]
    if le:
        ui.section(f"Giải thích mới nhất: cảnh báo #{le['id']}",
                   f"Tính trong {ui.so(le['explain_ms']):.1f} ms, trễ {ui.so(le['delay_ms']):,.0f} ms kể từ lúc có cảnh báo.")
        t = pd.DataFrame(le["top"])
        st.altair_chart(
            ui.bd(alt.Chart(t).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("feature:N", sort=alt.EncodingSortField("shap", op="max", order="descending"), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                x=alt.X("shap:Q", title="Đóng góp SHAP"),
                color=alt.condition(alt.datum.shap > 0, alt.value(ui.ALERT), alt.value(ui.TEAL)),
                tooltip=["feature", alt.Tooltip("shap:Q", format="+.4f"), alt.Tooltip("value:Q", format=".4~g")]
            ).properties(height=max(220, 34 * len(t)))),
            width="stretch")

    if not alive:
        sp = ui.p(S_["summary"])
        if os.path.exists(sp):
            s = json.load(open(sp, encoding="utf-8"))
            cells = [("Tốc độ đặt", f"{ui.so(s['rate_per_s']):g} dòng/s", "", "info"),
                     ("Tốc độ thực", f"{ui.so(s['rows'] / s['stream_seconds']):.1f} dòng/s",
                      "thấp hơn tốc độ đặt nghĩa là đã bão hòa", "")]
            if s.get("explain_ms"):
                cells.append(("Giải thích p50", f"{ui.so(s['explain_ms']['p50']):,.0f} ms", "", ""))
            if s.get("explain_delay_ms"):
                cells.append(("Trễ giải thích p95", f"{ui.so(s['explain_delay_ms']['p95']):,.0f} ms", "", ""))
            cells.append(("RAM đỉnh (gateway)", f"{ui.so(s['ram_peak_mb']):,.0f} MB", "", ""))
            if S_.get("nguon") == "file" and s.get("stream_far") is not None and s.get("stream_detection") is not None:
                cells += [("FAR trên luồng", f"{ui.so(s['stream_far'] * 100):.2f}%", "Benign bị báo là tấn công", ""),
                          ("Phát hiện tấn công", f"{ui.so(s['stream_detection'] * 100):.2f}%", "tấn công không bị đoán là Benign", "")]
            ui.strip(cells, title="Tóm tắt phiên")
            if S_.get("nguon") == "file":
                ui.note("Phiên phát lại file tải lên không ghi vào danh sách phiên của trang Giám sát Gateway, để không lẫn với các phiên đo dùng cho báo cáo.")
            else:
                ui.note("Phiên này đã được lưu với nhãn 'chạy từ ứng dụng'. Xem chi tiết ở trang Giám sát Gateway.")
        elif S_.get("stopped"):
            ui.note("Phiên bị dừng giữa chừng nên không có tóm tắt cuối phiên.", "warn")
        else:
            ui.note("Gateway kết thúc nhưng không ghi tóm tắt. Nội dung báo lỗi:", "alert")
            st.code(gw.tail_text(S_["stdout"]) or "(không có nội dung)")


live_panel()
ui.note("Gateway chạy như một tiến trình riêng và dùng chung CPU với giao diện, nên độ trễ có thể cao hơn khi chạy bằng dòng lệnh. "
        "Trang này dùng để minh họa chuỗi xử lý. Số liệu trong báo cáo lấy từ các phiên chạy bằng dòng lệnh.")
