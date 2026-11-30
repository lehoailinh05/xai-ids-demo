import glob, json, os
import numpy as np, pandas as pd, streamlit as st
import altair as alt
import ui_common as ui

ui.inject_css()

logs = sorted(glob.glob(ui.p("gateway_log_rate*.jsonl")))
if not logs:
    ui.note("Chưa có nhật ký Gateway. Hãy chạy gateway_cli.py trước, ví dụ: python gateway_cli.py 10 1000", "warn")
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


names = [os.path.basename(x) for x in logs]
with st.sidebar:
    st.markdown("**Phiên Gateway**")
    name = st.selectbox("Chọn phiên chạy", names, format_func=pretty)
path = ui.p(name)
spath = ui.p(name.replace("gateway_log_", "gateway_summary_").replace(".jsonl", ".json"))


@st.cache_data
def load(pth, mtime):
    det, exp = [], {}
    with open(pth, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["type"] == "detect":
                det.append(e)
            else:
                exp[e["id"]] = e
    return pd.DataFrame(det), exp


df, exp = load(path, os.path.getmtime(path))
S = json.load(open(spath, encoding="utf-8")) if os.path.exists(spath) else None
pc = lambda s, q: float(np.percentile(s, q))

alerts = int(df.alert.sum())
n_expl = len(exp)
n_drop = int((df.explain == "dropped").sum())
real_rate = (len(df) / S["stream_seconds"]) if S and S.get("stream_seconds") else None

facts = [("Mô hình", ui.MAIN),("Số dòng phát lại", f"{ui.so(len(df)):,}")]
if S:
    facts.append(("Tốc độ đặt", f"{ui.so(S['rate_per_s']):g} dòng/s"))
if real_rate:
    facts.append(("Tốc độ thực", f"{ui.so(real_rate):.1f} dòng/s"))
ui.header("Giám sát Gateway",
          "Phát lại luồng mạng, phân loại từng dòng, đưa cảnh báo vào hàng đợi giải thích và ghi nhật ký.", facts)

if S and S.get("extra_explain_delay_ms"):
    ui.note(f"Đây là phiên thử tải giả lập: thêm {ui.so(S['extra_explain_delay_ms']):,.0f} ms cho mỗi lần giải thích "
            "để kiểm tra hàng đợi. Không phải số đo thật của hệ thống.", "warn")

tab_ov, tab_al, tab_cmp = st.tabs(["Tổng quan phiên", "Cảnh báo và giải thích", "So sánh các phiên"])

# ---------------- Tổng quan ----------------
with tab_ov:
    ui.section("Chuỗi xử lý", "Mỗi dòng được phân loại ngay. Chỉ dòng bị báo tấn công mới vào hàng đợi để giải thích.")
    ui.strip([
        ("Dòng đã xử lý", f"{ui.so(len(df)):,}", "", "info"),
        ("Cảnh báo", f"{ui.so(alerts):,}", "dòng bị báo là tấn công", "alert"),
        ("Đã giải thích", f"{ui.so(n_expl):,}", "", "ok"),
        ("Bị bỏ giải thích", f"{ui.so(n_drop):,}", f"{ui.so(n_drop / max(alerts, 1) * 100):.1f}% số cảnh báo",
         "warn" if n_drop else ""),
        ("Đang chờ cuối phiên", str(S["counters"]["pending"]) if S else "-", "", ""),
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
        ui.strip([
            ("Dung lượng mô hình", f"{ui.so(S['model_mb']):.1f} MB", "", ""),
            ("RAM đỉnh của tiến trình", f"{ui.so(S['ram_peak_mb']):,.0f} MB", "gồm cả SHAP và dữ liệu đã nạp", ""),
            ("Hàng đợi tối đa", f"{S['queue_max']}", "cảnh báo chờ giải thích", ""),
            ("Thời gian phát", f"{ui.so(S['stream_seconds']):.1f} s", "", ""),
        ], title="Tài nguyên")
    ui.note(("Phiên này chạy trên máy chủ web dùng chung (Streamlit Cloud), số đo là của máy chủ đó"
             if "_live" in name else "Số đo lấy trên máy cá nhân của nhóm")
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
                      np.where(al.explain == "dropped", "Bị bỏ", "Chưa có"))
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
        ui.note("Phiên này chưa có cảnh báo nào được giải thích.", "warn")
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
        lp = ui.p("lime_jaccard_results.json")
        if os.path.exists(lp):
            try:
                j = json.load(open(lp, encoding="utf-8"))["summary"]["j5_mean"]
                msg += f" SHAP và LIME chỉ đồng thuận một phần (Jaccard@5 trung bình {ui.so(j):.2f})."
            except Exception:
                pass
        ui.note(msg)

# ---------------- So sánh các phiên ----------------
with tab_cmp:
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
