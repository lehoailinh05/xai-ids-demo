import glob, json, os
import numpy as np, pandas as pd, streamlit as st
import altair as alt
import ui_common as ui

ui.inject_css()
BO = ui.chon_bo_so_lieu()
LK = BO == "khoa"          # 07/12 (lần 13): bộ số liệu mô hình khóa (18 phiên GW01–GW06 của thực nghiệm bổ sung)
TK = ui.thong_tin_khoa()

logs = ui.ds_phien_khoa() if LK else sorted(glob.glob(ui.p("gateway_log_rate*.jsonl")))
if not logs:
    ui.note(("Chưa có nhật ký gateway của thực nghiệm mô hình khóa trong du_lieu/khoa_xai/results/gateway." if LK else
             "Chưa có nhật ký Gateway. Hãy chạy gateway_cli.py trước, ví dụ: python gateway_cli.py 10 1000"), "warn")
    st.stop()


def pretty(fname):
    core = fname.replace("gateway_log_rate", "").replace(".jsonl", "")
    rate, _, tag = core.partition("_")
    parts = tag.split("_") if tag else []
    is_x = lambda t: t.startswith("x") and t[1:].isdigit()
    s = f"Tốc độ đặt {rate} dòng/s"
    extra = next((t[1:] for t in parts if is_x(t)), None)
    if extra:
        s += f" (thử tải giả lập +{extra} ms)"
    if "live" in parts:
        s += " · chạy từ ứng dụng"
    other = [t for t in parts if t != "live" and not is_x(t)]
    if other:
        s += f" ({'_'.join(other)})"
    return s


def nhan_ngan(fname):
    """29/11: nhãn ngắn cho bảng So sánh các phiên: '20 dòng/s · tải giả lập +300 ms'."""
    core = fname.replace("gateway_log_rate", "").replace(".jsonl", "")
    rate, _, tag = core.partition("_")
    parts = tag.split("_") if tag else []
    is_x = lambda t: t.startswith("x") and t[1:].isdigit()
    s = f"{rate} dòng/s"
    extra = next((t[1:] for t in parts if is_x(t)), None)
    if extra:
        s += f" · tải giả lập +{extra} ms"
    if "live" in parts:
        s += " · chạy từ ứng dụng"
    other = [t for t in parts if t != "live" and not is_x(t)]
    if other:
        s += f" ({'_'.join(other)})"
    return s


def thu_tu_phien(f):
    """Xếp phiên theo tốc độ đặt (5, 10, 20, 50) thay vì theo tên tệp (10, 20, 5, 50)."""
    core = os.path.basename(f).replace("gateway_summary_rate", "").replace(".json", "")
    rate, _, tag = core.partition("_")
    try:
        return (0, float(rate), tag)
    except ValueError:
        return (1, 0.0, core)


with st.sidebar:
    st.markdown("**Phiên Gateway**")
    if LK:
        _mac_dinh = ui.phien_mac_dinh_bo("khoa")
        path = st.selectbox("Chọn phiên chạy", logs, index=logs.index(_mac_dinh) if _mac_dinh in logs else 0,
                            format_func=ui.ten_phien, key="gs_phien_khoa",
                            help="18 phiên của thực nghiệm bổ sung 07/12: 6 kịch bản (GW01–GW06), mỗi kịch bản chạy 3 lần, cùng "
                                 "1.000 dòng tập kiểm định; thêm các phiên chạy từ ứng dụng nếu có.")
    else:
        path = st.selectbox("Chọn phiên chạy", logs, format_func=lambda f: pretty(os.path.basename(f)), key="gs_phien_so_bo")
name = os.path.basename(path)

# 07/12 (lần 13): đọc nhật ký bằng hàm chung (bỏ qua dòng ghi dở và sự kiện explain_error, tóm tắt hai kiểu được đọc chung)
df, exp, S = ui.doc_phien(path, os.path.getmtime(path))
pc = lambda s, q: float(np.percentile(s, q))

alerts = int(df.alert.sum())
n_expl = len(exp)
n_drop = int((df.explain == "dropped").sum())
tat_xai = bool(S) and S.get("xai_bat") is False
real_rate = ((S.get("Q_mau_moi_s") or (len(df) / S["stream_seconds"] if S.get("stream_seconds") else None)) if S else None)

if LK:
    facts = [("Mô hình", f"HGB_B khóa · {TK['sha8']}…"), ("Phiên", ui.ten_phien(path).split(" · ")[0]),
             ("Ghi lúc", ui.gio_ghi(path, S, "%d/%m/%Y %H:%M")), ("Số dòng phát lại", f"{ui.so(len(df)):,}")]
else:
    facts = [("Mô hình", ui.MAIN), ("Số dòng phát lại", f"{ui.so(len(df)):,}")]
if S:
    facts.append(("Tốc độ đặt", f"{ui.so(S['rate_per_s']):g} dòng/s"))
if real_rate:
    facts.append(("Tốc độ thực", f"{ui.so(real_rate):.2f} dòng/s" if LK else f"{ui.so(real_rate):.1f} dòng/s"))
ui.header("Giám sát Gateway",
          ("Phát lại 1.000 dòng tập kiểm định của bản khóa, phân loại từng dòng bằng HGB_B đã khóa, đưa cảnh báo vào hàng đợi giải "
           "thích SHAP và ghi nhật ký. Thực nghiệm bổ sung " + TK["ngay"] + ": 6 kịch bản, mỗi kịch bản 3 lần." if LK else
           "Phát lại luồng mạng, phân loại từng dòng, đưa cảnh báo vào hàng đợi giải thích và ghi nhật ký."), facts)
if not LK:
    ui.note("Bộ số liệu SƠ BỘ: phiên gateway trên mô hình thăm dò và tập test cũ (chia theo dòng), mỗi tốc độ chạy một lần. "
            "Kết quả chính (Bảng 6.6) dùng HGB_B đã khóa: chọn Mô hình khóa ở thanh bên.")
if tat_xai:
    ui.note("Phiên đối chứng GW06: tắt giải thích (EXPLAIN_ENABLED = False). Gateway vẫn phát hiện đủ mọi dòng và đếm cảnh báo, "
            "nhưng không đưa cảnh báo vào hàng đợi và không tạo luồng SHAP. Dùng để đo chi phí của XAI: RAM và độ trễ phát hiện "
            "khi không có SHAP chạy chung tiến trình.", "info")

if S and S.get("extra_explain_delay_ms"):
    ui.note(f"Đây là phiên thử tải giả lập: thêm {ui.so(S['extra_explain_delay_ms']):,.0f} ms cho mỗi lần giải thích "
            "để kiểm tra hàng đợi. Không phải số đo thật của hệ thống.", "warn")

def _tb_dl(df_, cot, k=2):
    """'TB ± ĐLC' của một chỉ số trong gateway_aggregate.csv (3 lần mỗi kịch bản), số ghi kiểu Việt Nam."""
    tb, dl = df_.get(cot + "_tb"), df_.get(cot + "_do_lech")
    out = []
    for a_, b_ in zip(tb, dl if dl is not None else [None] * len(tb)):
        if a_ is None or a_ != a_:
            out.append("–")
        elif b_ is None or b_ != b_:
            out.append(f"{ui.so(float(a_)):,.{k}f}")
        else:
            out.append(f"{ui.so(float(a_)):,.{k}f} ± {ui.so(float(b_)):,.{k}f}")
    return out


def bang_kich_ban_khoa():
    """07/12 (lần 13): Bảng 6.6 và các hình gateway của thực nghiệm bổ sung, đọc từ results/gateway (18 phiên, 6 kịch bản)."""
    ag = ui.doc_csv_x("results", "gateway", "gateway_aggregate.csv")
    ar = ui.doc_csv_x("results", "gateway", "gateway_all_runs.csv")
    tt = ui.doc_json_x("results", "gateway", "gateway_tom_tat.json", mac_dinh={}) or {}
    if ag is None or ar is None:
        ui.note("Thiếu gateway_aggregate.csv hoặc gateway_all_runs.csv trong du_lieu/khoa_xai/results/gateway.", "warn")
        return
    ag = ag.sort_values("kich_ban").reset_index(drop=True)
    b66 = {r["kich_ban"]: r for r in (tt.get("bang_6_6") or [])}
    ui.section("So sánh 6 kịch bản (Bảng 6.6)",
               f"Mỗi kịch bản chạy 3 lần trên cùng 1.000 dòng tập kiểm định, cùng mô hình SHA-256 {TK['sha8']}…; số là trung bình "
               "± độ lệch chuẩn của 3 lần. Tốc độ thực Q = số dòng đã phát hiện / thời gian phát hiện.")
    ok_ = bool(tt.get("can_bang_moi_phien_bat_xai")) and bool(tt.get("phat_hien_du_1000_moi_phien"))
    ui.strip([
        ("Số phiên", f"{tt.get('so_phien', len(ar))}", "thiếu: " + (", ".join(tt.get("thieu") or []) or "không"), "info"),
        ("Phát hiện đủ 1.000 dòng", "mọi phiên" if tt.get("phat_hien_du_1000_moi_phien") else "KHÔNG", "R_det = 100%", "ok" if ok_ else "alert"),
        ("Cân bằng bộ đếm", "đúng mọi phiên bật XAI" if tt.get("can_bang_moi_phien_bat_xai") else "SAI",
         "N_alert = N_exp + N_drop + N_error + tồn", "ok" if tt.get("can_bang_moi_phien_bat_xai") else "alert"),
        ("Mô hình mọi phiên", ", ".join(s_[:8] + "…" for s_ in (tt.get("model_sha256_moi_phien") or [])) or "–",
         "một SHA-256 duy nhất", "ok" if len(tt.get("model_sha256_moi_phien") or []) == 1 else "warn"),
    ])
    kb = ui.kich_ban_gw()
    bang1 = pd.DataFrame({
        "Kịch bản": ag["kich_ban"], "Chế độ": [ui.mo_ta_kich_ban(k_).split(" · ", 1)[-1] for k_ in ag["kich_ban"]],
        "Đặt (dòng/s)": [f"{kb.get(k_, {}).get('toc_do', '–')}" for k_ in ag["kich_ban"]],
        "Thực Q (dòng/s)": _tb_dl(ag, "Q_toc_do_thuc", 2),
        "Phát hiện p50 (ms)": _tb_dl(ag, "det_p50_ms", 2), "p95 (ms)": _tb_dl(ag, "det_p95_ms", 2),
        "p99 (ms)": _tb_dl(ag, "det_p99_ms", 2)}).set_index("Kịch bản")
    xai_p95 = [b66.get(k_, {}).get("xai_p95_dau_cuoi_ms") for k_ in ag["kich_ban"]]
    bang2 = pd.DataFrame({
        "Kịch bản": ag["kich_ban"],
        "SHAP p50 (ms)": _tb_dl(ag, "giai_thich_p50_ms", 1),
        "XAI đầu cuối p95 (ms)": [("–" if v_ is None else f"{ui.so(float(v_)):,.0f}") for v_ in xai_p95],
        "R_exp (%)": _tb_dl(ag, "R_exp", 1),
        "Bị bỏ (TB)": _tb_dl(ag, "N_drop", 0), "Lỗi (TB)": _tb_dl(ag, "N_error", 0),
        "RAM đỉnh (MiB)": _tb_dl(ag, "ram_dinh_mib", 0),
        "Cân bằng": [("–" if bool(kb.get(k_, {}).get("tat_xai")) else ("đúng" if str(v_) in ("True", "1", "1.0") else "SAI"))
                     for k_, v_ in zip(ag["kich_ban"], ag["can_bang_moi_lan"])]}).set_index("Kịch bản")
    st.markdown("**Tốc độ và thời gian phát hiện**")
    st.dataframe(bang1, width="stretch")
    st.markdown("**Giải thích SHAP và tài nguyên**")
    st.dataframe(bang2, width="stretch")
    st.caption("SHAP p50: thời gian một lần giải thích. XAI đầu cuối: từ lúc cảnh báo vào hàng đợi đến khi có giải thích (gồm thời "
               "gian chờ). Ở GW05 cả hai gồm 300 ms trễ giả lập. "
               "R_exp: tỷ lệ cảnh báo được giải thích. RAM đỉnh: bộ nhớ đỉnh của tiến trình gateway. GW06 tắt XAI nên không có hàng đợi, "
               "không có số giải thích. Số trong bảng đọc từ gateway_aggregate.csv và gateway_tom_tat.json, không tính lại.")

    # Hình: tốc độ thực so với tốc độ đặt; thời gian phát hiện; tỷ lệ giải thích; RAM
    d1 = pd.DataFrame({"Kịch bản": ag["kich_ban"], "Thực Q": ag["Q_toc_do_thuc_tb"],
                       "Đặt": [float(kb.get(k_, {}).get("toc_do") or 0) for k_ in ag["kich_ban"]]})
    d2 = pd.concat([pd.DataFrame({"Kịch bản": ag["kich_ban"], "Phân vị": "p50", "ms": ag["det_p50_ms_tb"]}),
                    pd.DataFrame({"Kịch bản": ag["kich_ban"], "Phân vị": "p95", "ms": ag["det_p95_ms_tb"]})])
    d3 = pd.DataFrame({"Kịch bản": ag["kich_ban"], "R_exp": ag["R_exp_tb"]}).dropna()
    d4 = pd.DataFrame({"Kịch bản": ag["kich_ban"], "RAM": ag["ram_dinh_mib_tb"],
                       "Loại": ["tắt XAI" if kb.get(k_, {}).get("tat_xai") else "bật SHAP" for k_ in ag["kich_ban"]]})
    c1, c2 = st.columns(2)
    with c1:
        ui.section("Tốc độ thực so với tốc độ đặt", "Cột: tốc độ thực trung bình 3 lần. Vạch đỏ: tốc độ đặt.")
        st.altair_chart(ui.bd((alt.Chart(d1).mark_bar(color=ui.TEAL, cornerRadiusEnd=3).encode(
            x=alt.X("Kịch bản:N", title=None), y=alt.Y("Thực Q:Q", title="dòng/giây"),
            tooltip=["Kịch bản", alt.Tooltip("Thực Q:Q", format=".2f"), alt.Tooltip("Đặt:Q", format=".0f")])
            + alt.Chart(d1).mark_tick(color=ui.ALERT, thickness=3, size=34).encode(x="Kịch bản:N", y="Đặt:Q"))
            .properties(height=250)), width="stretch")
        ui.section("Tỷ lệ cảnh báo được giải thích", "GW06 tắt XAI nên không có cột.")
        st.altair_chart(ui.bd(alt.Chart(d3).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Kịch bản:N", title=None), y=alt.Y("R_exp:Q", title="R_exp (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.condition(alt.datum.R_exp < 99.95, alt.value(ui.WARN), alt.value(ui.OK)),
            tooltip=["Kịch bản", alt.Tooltip("R_exp:Q", format=".1f")]).properties(height=230)), width="stretch")
    with c2:
        ui.section("Thời gian phát hiện một dòng", "Trung bình 3 lần của p50 và p95.")
        st.altair_chart(ui.bd(alt.Chart(d2).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Kịch bản:N", title=None), xOffset=alt.XOffset("Phân vị:N"), y=alt.Y("ms:Q", title="ms"),
            color=alt.Color("Phân vị:N", scale=alt.Scale(domain=["p50", "p95"], range=[ui.TEAL, ui.WARN]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Kịch bản", "Phân vị", alt.Tooltip("ms:Q", format=".2f")]).properties(height=250)), width="stretch")
        ui.section("RAM đỉnh của tiến trình gateway", "Xám: GW06 tắt XAI (đối chứng).")
        st.altair_chart(ui.bd(alt.Chart(d4).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Kịch bản:N", title=None), y=alt.Y("RAM:Q", title="MiB"),
            color=alt.Color("Loại:N", scale=alt.Scale(domain=["bật SHAP", "tắt XAI"], range=[ui.BLUE, ui.MUTED]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Kịch bản", "Loại", alt.Tooltip("RAM:Q", format=".1f")]).properties(height=230)), width="stretch")

    # Nhận xét: số lấy từ bảng, không ghi tay
    g = {r_["kich_ban"]: r_ for _, r_ in ag.iterrows()}
    try:
        g3, g4, g5, g6, g2 = g["GW03"], g["GW04"], g["GW05"], g["GW06"], g["GW02"]
        ram_xai = float(ag.loc[ag["kich_ban"] != "GW06", "ram_dinh_mib_tb"].mean())
        ui.note(f"Bão hòa: GW03 và GW04 đặt 20 và 50 dòng/s nhưng chỉ đạt {ui.so(float(g3['Q_toc_do_thuc_tb'])):.2f} và "
                f"{ui.so(float(g4['Q_toc_do_thuc_tb'])):.2f} dòng/s; thời gian phát hiện p50 tăng lên {ui.so(float(g3['det_p50_ms_tb'])):.1f} "
                f"và {ui.so(float(g4['det_p50_ms_tb'])):.1f} ms (GW02: {ui.so(float(g2['det_p50_ms_tb'])):.1f} ms). Gateway chạy một "
                "tiến trình: bộ giải thích SHAP và bước phát hiện dùng chung khóa GIL của Python, nên khi SHAP chạy chồng thì phát hiện "
                f"chậm lại. GW06 (tắt XAI) ở 20 dòng/s vẫn đạt {ui.so(float(g6['Q_toc_do_thuc_tb'])):.2f} dòng/s với phát hiện p50 "
                f"{ui.so(float(g6['det_p50_ms_tb'])):.1f} ms, cho thấy giới hạn đến từ SHAP chạy chung tiến trình, không phải từ mô hình. "
                "Không ghi kết quả của GW03, GW04 như khả năng chịu tải ở tốc độ đặt.", "warn")
        ui.note(f"Quá tải (GW05, thử tải giả lập +300 ms mỗi lần giải thích): chỉ {ui.so(float(g5['R_exp_tb'])):.1f}% cảnh báo được giải "
                f"thích, trung bình {ui.so(float(g5['N_drop_tb'])):,.0f} cảnh báo bị bỏ giải thích mỗi lần vì hàng đợi 50 phần tử đầy; "
                f"phát hiện vẫn đủ {ui.so(float(g5['N_det_tb'])):,.0f}/{ui.so(float(g5['N_in_tb'])):,.0f} dòng: hàng đợi đầy chỉ bỏ "
                "bước giải thích, không bỏ phát hiện. Độ trễ +300 ms là nhân tạo, không phải số đo thật.", "warn")
        ui.note(f"Chi phí bộ nhớ của XAI: RAM đỉnh khoảng {ui.so(ram_xai):,.0f} MiB khi bật SHAP, {ui.so(float(g6['ram_dinh_mib_tb'])):,.0f} "
                "MiB khi tắt (GW06). FAR và tỷ lệ phát hiện trên luồng đo trên mẫu tập kiểm định (cùng tệp nguồn với tập huấn luyện), "
                "không phải số đánh giá; số đánh giá ở trang Kết quả cuối.")
    except (KeyError, TypeError, ValueError):
        pass

    may = tt.get("may") or {}
    if may:
        st.caption(f"Máy đo: {may.get('cpu', '?')}, {may.get('so_luong_logic', '?')} luồng logic, {ui.so(may.get('ram_gib', 0)):.1f} GiB RAM, "
                   f"{may.get('he_dieu_hanh', '?')}; giới hạn 1 luồng tính toán (OMP, MKL, OpenBLAS, NumExpr = 1).")

    with st.expander("18 lần chạy (gateway_all_runs.csv)"):
        cot = {"ma_phien": "Phiên", "toc_do_dat": "Đặt", "Q_toc_do_thuc": "Thực Q", "det_p50_ms": "p50 (ms)", "det_p95_ms": "p95 (ms)",
               "giai_thich_p50_ms": "SHAP p50", "xai_dau_cuoi_p95_ms": "XAI p95", "N_alert": "Cảnh báo", "N_exp": "Giải thích",
               "N_drop": "Bị bỏ", "N_error": "Lỗi", "ram_dinh_mib": "RAM (MiB)", "bat_dau": "Bắt đầu"}
        bang_ = ar[[c_ for c_ in cot if c_ in ar.columns]].rename(columns=cot).set_index("Phiên")
        if "Bắt đầu" in bang_.columns:
            bang_["Bắt đầu"] = bang_["Bắt đầu"].map(lambda t_: ui.gio_ghi("", {"bat_dau": t_}, "%d/%m %H:%M:%S"))
        st.dataframe(bang_.style.format({"Đặt": "{:g}", "Thực Q": "{:.2f}", "p50 (ms)": "{:.2f}", "p95 (ms)": "{:.2f}",
                                         "SHAP p50": "{:.1f}", "XAI p95": "{:,.0f}", "Cảnh báo": "{:,.0f}", "Giải thích": "{:,.0f}",
                                         "Bị bỏ": "{:,.0f}", "Lỗi": "{:,.0f}", "RAM (MiB)": "{:.1f}"}, na_rep="–", **ui.VN),
                     width="stretch")
        st.download_button("Tải bảng 18 lần chạy (CSV)", ar.to_csv(index=False).encode("utf-8-sig"),
                           file_name="gateway_all_runs.csv")
    dc = ui.doc_csv_x("results", "bang_doi_chieu_so_bo_va_khoa.csv")
    if dc is not None:
        with st.expander("Đối chiếu với số sơ bộ (phụ lục)"):
            g_ = dc[dc["nhom"].astype(str).str.startswith("Gateway")]
            st.dataframe(g_[["nhom", "chi_so", "HGB_B so bo", "HGB_B da khoa"]].rename(columns={
                "nhom": "Nhóm", "chi_so": "Chỉ số", "HGB_B so bo": "Sơ bộ", "HGB_B da khoa": "Mô hình khóa"}),
                hide_index=True, width="stretch")
            st.caption("Khác mô hình (592 / 407 vòng) và khác tập mẫu: sơ bộ chạy một lần trên 1.000 dòng test cũ chia theo dòng, "
                       "mô hình khóa chạy 3 lần trên 1.000 dòng tập kiểm định. Không gọi chênh lệch là cải thiện.")
    hinh = [("Tốc độ đặt và thực", "fig_gateway_throughput.png"), ("Độ trễ", "fig_gateway_latency.png"),
            ("Tỷ lệ giải thích", "fig_gateway_coverage.png"), ("Quá tải", "fig_gateway_overload.png")]
    co_hinh = [(t_, ui.px("figures", "gateway", f_)) for t_, f_ in hinh if os.path.exists(ui.px("figures", "gateway", f_))]
    if co_hinh:
        with st.expander("Hình dùng trong báo cáo (figures/gateway)"):
            for i_ in range(0, len(co_hinh), 2):
                cc = st.columns(2)
                for c_, (t_, f_) in zip(cc, co_hinh[i_:i_ + 2]):
                    c_.image(f_, caption=t_)


tab_ov, tab_al, tab_cmp = st.tabs(["Tổng quan phiên", "Cảnh báo và giải thích",
                                   "So sánh 6 kịch bản (Bảng 6.6)" if LK else "So sánh các phiên"])

# ---------------- Tổng quan ----------------
with tab_ov:
    ui.section("Chuỗi xử lý", "Mỗi dòng được phân loại ngay. Chỉ dòng bị báo tấn công mới vào hàng đợi để giải thích.")
    ui.strip([
        ("Dòng đã xử lý", f"{ui.so(len(df)):,}", "", "info"),
        ("Cảnh báo", f"{ui.so(alerts):,}", "dòng bị báo là tấn công", "alert"),
        ("Đã giải thích", f"{ui.so(n_expl):,}", "", "ok"),
        ("Bị bỏ giải thích", f"{ui.so(n_drop):,}", f"{ui.so(n_drop / max(alerts, 1) * 100):.1f}% số cảnh báo",
         "warn" if n_drop else ""),
        (("Lỗi · tồn đọng", f"{(S.get('N_error') or 0)} · {(S.get('ton_dong') or 0)}",
          ("tắt XAI: không có hàng đợi" if tat_xai else
           "cân bằng N_alert: " + ("đúng" if S.get("can_bang_N_alert") else "SAI")),
          "ok" if (tat_xai or S.get("can_bang_N_alert")) else "alert")
         if LK and S else
         ("Đang chờ cuối phiên", str(S["counters"]["pending"]) if S else "-", "", "")),
    ])

    cells = [("Phát hiện p50", f"{ui.so(pc(df.detect_ms, 50)):.1f} ms", "", "info"),
             ("Phát hiện p95", f"{ui.so(pc(df.detect_ms, 95)):.1f} ms", "", "info"),
             ("Phát hiện p99", f"{ui.so(pc(df.detect_ms, 99)):.1f} ms", "", "info")]
    if exp:
        dl = [e["delay_ms"] for e in exp.values()]
        cells += [("Trễ giải thích p50", f"{ui.so(pc(dl, 50)):,.0f} ms", "từ lúc cảnh báo đến lúc có giải thích", ""),
                  ("Trễ giải thích p95", f"{ui.so(pc(dl, 95)):,.0f} ms", "", "")]
    ui.strip(cells, title="Thời gian đáp ứng")

    if S:
        _dv = "MiB" if LK else "MB"
        ui.strip([
            ("Dung lượng mô hình", f"{ui.so(S['model_mb']):.1f} {_dv}", "", ""),
            ("RAM đỉnh của tiến trình", f"{ui.so(S['ram_peak_mb']):,.0f} {_dv}",
             "không có SHAP" if tat_xai else "gồm cả SHAP và dữ liệu đã nạp", ""),
            ("Hàng đợi tối đa", f"{S['queue_max']}", "cảnh báo chờ giải thích", ""),
            ("Thời gian phát", f"{ui.so(S['stream_seconds']):.1f} s", "", ""),
        ], title="Tài nguyên")
    ui.note(("Phiên này chạy từ ứng dụng (trên web: máy chủ web dùng chung, Streamlit Cloud), số đo là của máy chạy ứng dụng"
             if "_live" in name else
             ("Số đo lấy trên máy cá nhân (i5-1240P, Windows 11), chạy bằng dòng lệnh" if LK else
              "Số đo lấy trên máy cá nhân của nhóm"))
            + ", giới hạn 1 luồng CPU. Không suy ra cho thiết bị biên hay yêu cầu thời gian thực.")

    a, b = st.columns(2)
    vc = df.pred.value_counts().rename_axis("label").reset_index(name="n")
    with a:
        ui.section("Phân bố nhãn dự đoán")
        st.altair_chart(
            ui.bd(alt.Chart(vc).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("n:Q", title="Số dòng"),
                color=alt.condition(alt.datum.label == "Benign", alt.value(ui.OK), alt.value(ui.ALERT)),
                tooltip=["label", "n"]).properties(height=max(200, 32 * len(vc)))),
            width="stretch")
    with b:
        ui.section("Thời gian phát hiện theo thứ tự dòng", "Đường đỏ nét đứt là p95.")
        line = alt.Chart(df[["id", "detect_ms"]]).mark_line(color=ui.TEAL, strokeWidth=1.2).encode(
            x=alt.X("id:Q", title="Thứ tự dòng"), y=alt.Y("detect_ms:Q", title="ms"))
        rule = alt.Chart(pd.DataFrame({"y": [pc(df.detect_ms, 95)]})).mark_rule(
            color=ui.ALERT, strokeDash=[4, 3]).encode(y="y:Q")
        st.altair_chart(ui.bd((line + rule).properties(height=max(200, 32 * len(vc)))), width="stretch")

# ---------------- Cảnh báo và giải thích ----------------
with tab_al:
    ui.section("Cảnh báo trong phiên", "Bấm vào một dòng để xem giải thích SHAP của cảnh báo đó.")
    al = df[df.alert].iloc[::-1].head(300).copy()
    status = np.where(al.id.isin(list(exp.keys())), "Đã giải thích",
                      np.where(al.explain == "dropped", "Bị bỏ", np.where(al.explain == "off", "Tắt XAI", "Chưa có")))
    view = pd.DataFrame({
        "Mã": al.id.to_numpy(), "Loại": al.pred.to_numpy(), "Xác suất (%)": (al.p * 100).to_numpy(),
        "Giải thích": status, "Phát hiện (ms)": al.detect_ms.to_numpy()})
    # 28/11: khoảng trống để thanh công cụ của bảng không che dòng mô tả; bảng rộng hết khung; số ghi kiểu Việt Nam
    st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)
    ev = st.dataframe(
        view.style.format({"Xác suất (%)": "{:.1f}", "Phát hiện (ms)": "{:.1f}"}, **ui.VN),
        hide_index=True, height=340, on_select="rerun", selection_mode="single-row", width="stretch",
        column_config={
            "Mã": st.column_config.NumberColumn("Mã", format="%d", width="small"),
            "Xác suất (%)": st.column_config.NumberColumn("Xác suất (%)"),
            "Phát hiện (ms)": st.column_config.NumberColumn("Phát hiện (ms)"),
        })
    st.caption("Hiện tối đa 300 cảnh báo mới nhất. Trạng thái 'Bị bỏ' nghĩa là cảnh báo vẫn được ghi, "
               "nhưng bước giải thích bị bỏ do hàng đợi đầy.")

    rows = ev.selection.rows
    ids_exp = sorted(exp.keys())
    if rows:
        sel = int(view["Mã"].iloc[rows[0]])
    else:
        sel = max(ids_exp) if ids_exp else None

    ui.section("Giải thích SHAP của một cảnh báo")
    if sel is None:
        ui.note("Phiên đối chứng tắt XAI: không có giải thích SHAP nào." if tat_xai else
                "Phiên này chưa có cảnh báo nào được giải thích.", "warn")
    elif sel not in exp:
        ui.note(f"Cảnh báo #{sel} không có giải thích (bị bỏ do hàng đợi đầy hoặc chưa tới lượt). "
                "Hãy chọn một cảnh báo ở trạng thái 'Đã giải thích'.", "warn")
    else:
        e = exp[sel]
        row = df[df.id == sel].iloc[0]
        ui.strip([
            ("Cảnh báo", f"#{sel}", "", "alert"),
            ("Nghi là", str(row.pred), f"xác suất {ui.so(row.p):.1%}", "info"),
            ("Thời gian tính giải thích", f"{ui.so(e['explain_ms']):.1f} ms", "", ""),
            ("Trễ từ lúc cảnh báo", f"{ui.so(e['delay_ms']):,.0f} ms", "gồm cả thời gian chờ trong hàng đợi", ""),
        ])
        t = pd.DataFrame(e["top"])
        c1, c2 = st.columns([3, 2])
        with c1:
            st.altair_chart(
                ui.bd(alt.Chart(t).mark_bar(cornerRadiusEnd=3).encode(
                    y=alt.Y("feature:N", sort=alt.EncodingSortField("shap", op="max", order="descending"), title=None),
                    x=alt.X("shap:Q", title="Đóng góp SHAP"),
                    color=alt.condition(alt.datum.shap > 0, alt.value(ui.ALERT), alt.value(ui.TEAL)),
                    tooltip=["feature", alt.Tooltip("shap:Q", format="+.4f"), alt.Tooltip("value:Q", format=".4~g")]
                ).properties(height=max(180, 36 * len(t)))),
                width="stretch")
            st.caption("Đỏ: đặc trưng đẩy dự đoán về nhãn này. Xanh: kéo ngược khỏi nhãn này.")
        with c2:
            st.dataframe(t.rename(columns={"feature": "Đặc trưng", "shap": "SHAP", "value": "Giá trị"}).set_index("Đặc trưng")
                         .style.format({"SHAP": lambda v: f"{ui.so(v):+.4f}", "Giá trị": ui.so_gon}), width="stretch")
        msg = "SHAP cho biết đặc trưng nào đẩy dự đoán về nhãn này theo mô hình, không phải quan hệ nhân quả."
        _b55 = (ui.doc_json_x("results", "lime", "xai_summary.json", mac_dinh={}) or {}).get("bang_5_5") if LK else None
        lp = ui.p("lime_jaccard_results.json")
        if _b55:
            msg += (f" SHAP và LIME chỉ đồng thuận một phần: trên {_b55['so_mau']} mẫu của thực nghiệm bổ sung, Jaccard@5 trung "
                    f"bình {ui.so(_b55['jaccard5']):.3f}, top-1 trùng {ui.so(_b55['top1_phan_tram']):.1f}% (Bảng 5.5).")
        elif not LK and os.path.exists(lp):
            try:
                j = json.load(open(lp, encoding="utf-8"))["summary"]["j5_mean"]
                msg += f" SHAP và LIME chỉ đồng thuận một phần (Jaccard@5 trung bình {ui.so(j):.2f})."
            except Exception:
                pass
        ui.note(msg)

# ---------------- So sánh các phiên ----------------
with tab_cmp:
    if LK:
        bang_kich_ban_khoa()
    else:
        ui.section("So sánh các phiên đã chạy", "Mỗi dòng là một lần chạy gateway_cli.py với tốc độ phát khác nhau.")
        rows_ = []
        for f in sorted(glob.glob(ui.p("gateway_summary_rate*.json")), key=thu_tu_phien):
            try:
                s = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
            c = s.get("counters", {})
            sec = s.get("stream_seconds") or float("nan")
            ex, ed = s.get("explain_ms") or {}, s.get("explain_delay_ms") or {}
            label = nhan_ngan(os.path.basename(f).replace("gateway_summary_", "gateway_log_").replace(".json", ".jsonl"))
            rows_.append({
                "Phiên": label,
                "Đặt (dòng/s)": s.get("rate_per_s"),
                "Thực (dòng/s)": s.get("rows", float("nan")) / sec,
                "Phát hiện p50": s["detect_ms"]["p50"], "p95": s["detect_ms"]["p95"],
                "p99": s["detect_ms"]["p99"],
                "Tính SHAP p50": ex.get("p50"), "Chờ SHAP p50": ed.get("p50"),
                "Đã giải thích": c.get("explained"), "Bị bỏ": c.get("dropped"),
                "Bỏ (%)": c.get("dropped", 0) / max(s.get("alerts", 1), 1) * 100,
                "RAM (MB)": s.get("ram_peak_mb"),
            })
        if not rows_:
            ui.note("Chưa có file tóm tắt phiên (gateway_summary_rate*.json).", "warn")
        else:
            cmp_df = pd.DataFrame(rows_).set_index("Phiên")
            fmt = {"Đặt (dòng/s)": "{:g}", "Thực (dòng/s)": "{:.1f}", "Phát hiện p50": "{:.1f}",
                   "p95": "{:.1f}", "p99": "{:.1f}", "Tính SHAP p50": "{:,.0f}",
                   "Chờ SHAP p50": "{:,.0f}", "Đã giải thích": "{:,.0f}", "Bị bỏ": "{:,.0f}",
                   "Bỏ (%)": "{:.1f}", "RAM (MB)": "{:,.0f}"}
            # 29/11: tên cột ngắn để bảng 11 cột không bị cắt chữ; nghĩa đầy đủ hiện khi rê chuột lên tên cột
            goi_y = {"Đặt (dòng/s)": "Tốc độ phát đặt cho gateway (dòng/giây)",
                     "Thực (dòng/s)": "Tốc độ phát đo được (dòng/giây)",
                     "Phát hiện p50": "Thời gian phân loại một dòng, trung vị (ms)",
                     "p95": "Thời gian phân loại một dòng, phân vị 95 (ms)",
                     "p99": "Thời gian phân loại một dòng, phân vị 99 (ms)",
                     "Tính SHAP p50": "Thời gian tính một giải thích SHAP, trung vị (ms)",
                     "Chờ SHAP p50": "Từ lúc có cảnh báo đến lúc có giải thích, gồm thời gian đợi trong hàng đợi, trung vị (ms)",
                     "Đã giải thích": "Số cảnh báo đã có giải thích SHAP",
                     "Bị bỏ": "Số cảnh báo bị bỏ giải thích vì hàng đợi đầy",
                     "Bỏ (%)": "Tỷ lệ cảnh báo bị bỏ giải thích",
                     "RAM (MB)": "RAM đỉnh của tiến trình gateway"}
            # 29/11 (lần 11): một bảng 11 cột vẫn rộng hơn khung (cột cuối bị cắt, phải kéo ngang), nên chia hai bảng cùng
            # danh sách phiên; mỗi bảng nằm trọn trong khung. Tệp CSV tải về vẫn đủ 11 cột.
            for tieu_de_, cot_ in (("Tốc độ phát và thời gian phát hiện (ms)",
                                    ["Đặt (dòng/s)", "Thực (dòng/s)", "Phát hiện p50", "p95", "p99"]),
                                   ("Giải thích SHAP và tài nguyên",
                                    ["Tính SHAP p50", "Chờ SHAP p50", "Đã giải thích", "Bị bỏ", "Bỏ (%)", "RAM (MB)"])):
                st.markdown(f"**{tieu_de_}**")
                st.dataframe(cmp_df[cot_].style.format({k_: fmt[k_] for k_ in cot_}, na_rep="-", **ui.VN), width="stretch",
                             column_config={k_: st.column_config.NumberColumn(k_, help=goi_y[k_]) for k_ in cot_})
            st.caption("Thời gian tính bằng ms. Phát hiện: phân loại một dòng. Tính SHAP: tính một giải thích. Chờ SHAP: từ lúc có "
                       "cảnh báo đến lúc có giải thích, gồm thời gian đợi trong hàng đợi. Rê chuột lên tên cột để xem giải thích.")
            st.download_button("Tải bảng so sánh (CSV)", cmp_df.to_csv().encode("utf-8-sig"),
                               file_name="so_sanh_cac_phien_gateway.csv")
            ui.note("Khi tốc độ thực thấp hơn tốc độ đặt, hệ thống đã bão hòa. Không ghi kết quả của phiên đó "
                    "như khả năng chịu tải ở tốc độ đặt. Trên bản web, phiên 'chạy từ ứng dụng' đo trên máy chủ web dùng "
                    "chung, các phiên còn lại đo trên máy cá nhân của nhóm: không so trực tiếp hai loại với nhau.", "warn")
            ui.note("Phiên có ghi 'thử tải giả lập' thêm độ trễ nhân tạo cho bước giải thích để kiểm tra hàng đợi; "
                    "đó không phải số đo thật. Luồng 1.000 dòng có rất ít dòng Benign, nên không dùng tỷ lệ báo động "
                    "giả của luồng để kết luận; dùng số trên toàn bộ tập test.")
