import json, os
import numpy as np, pandas as pd, streamlit as st
import altair as alt
import ui_common as ui

ui.inject_css()
BO = ui.chon_bo_so_lieu()

# ======================= 07/12 (lần 13): bộ số liệu MÔ HÌNH KHÓA =======================
# Kết quả chính dùng thống nhất HGB_B đã khóa (mục 7 hướng dẫn T5: "Hiệu năng mô hình: SHAP toàn cục và cấu hình mới").
# Mọi số đọc từ du_lieu/khoa_xai (kết quả thực nghiệm bổ sung 07/12), không tính lại; điểm kiểm thử cuối đọc nguyên văn từ
# cùng tệp với trang Kết quả cuối. Bộ "Sơ bộ" (phần dưới của trang) giữ nguyên như cũ.
VI_DT = {"mean_packet_size": "kích thước gói trung bình", "max_packet_size": "kích thước gói lớn nhất",
         "min_packet_size": "kích thước gói nhỏ nhất", "std_packet_size": "độ lệch chuẩn kích thước gói",
         "inter_arrival_time": "thời gian giữa hai gói", "time_to_live": "TTL", "header_length": "độ dài tiêu đề",
         "protocol_type": "số hiệu giao thức", "ack_flag_number": "cờ ACK", "psh_flag_number": "cờ PSH",
         "syn_flag_number": "cờ SYN", "rst_flag_number": "cờ RST", "fin_flag_number": "cờ FIN", "tcp": "tỷ lệ TCP",
         "udp": "tỷ lệ UDP", "http": "tỷ lệ HTTP", "https": "tỷ lệ HTTPS", "ssh": "tỷ lệ SSH"}
MAU_NHOM = ["#38BDF8", "#F59E0B", "#A78BFA", "#F472B6", "#8B98A8"]


def _so(x, k=4, dau=False):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "–"
    if x != x:
        return "–"
    return f"{ui.so(x):+.{k}f}" if dau else f"{ui.so(x):,.{k}f}"


def _bang_kv(rows):
    st.dataframe(pd.DataFrame(rows, columns=["Mục", "Giá trị"]), hide_index=True, width="stretch",
                 column_config={"Mục": st.column_config.TextColumn("Mục", width="medium")})


def _trang_mo_hinh_khoa():
    T = ui.thong_tin_khoa()
    cfg = ui.cfg_khoa()
    KQ = ui.ket_qua_cuoi()
    kt, sha_doc = ui.kiem_mo_hinh_khoa()
    SS = ui.doc_json_x("results", "shap", "shap_summary.json", mac_dinh={}) or {}
    AD = ui.doc_json_x("results", "shap", "shap_additivity_summary.json", mac_dinh={}) or {}
    XS = ui.doc_json_x("results", "lime", "xai_summary.json", mac_dinh={}) or {}
    ui.header("Hiệu năng mô hình: HGB_B đã khóa",
              "Kết quả chính của đề tài trên mô hình đã khóa: SHAP toàn cục và theo lớp, đối chiếu hai lớp, so sánh SHAP với LIME, kiểm tra "
              "cộng tính và cấu hình thực nghiệm bổ sung. Điểm kiểm thử cuối chỉ đọc lại từ trang Kết quả cuối, không chấm lại.",
              [("Mô hình", f"HGB_B · {T['sha8']}…"), ("Dữ liệu", "tách theo tệp nguồn"), ("Thực nghiệm", T["ngay"]),
               ("scikit-learn", T["sklearn"]), ("SHAP · LIME", f"{T['shap']} · {T['lime']}")])
    cells = []
    if KQ:
        cells += [("Macro-F1 kiểm thử cuối", _so(KQ["macro_f1"]), "test tách theo tệp, chấm một lần", "info"),
                  ("FAR kiểm thử cuối", f"{_so(KQ['far'] * 100, 2)}%", "đo trên 1 tệp Benign", "warn"),
                  ("Phát hiện tấn công", f"{_so(KQ['det'] * 100, 2)}%", "kiểm thử cuối", "ok")]
    cells += [("Mô hình", f"{_so(T['mib'], 2)} MiB", f"{T['n_iter']} vòng boosting, {T['so_dt']} đặc trưng", ""),
              ("SHA-256", f"{T['sha8']}…", {"khop": "tệp mô hình khớp bản khóa", "lech": "tệp mô hình KHÔNG khớp",
                                            "thieu": "không thấy tệp mô hình"}[kt], "ok" if kt == "khop" else "alert")]
    if AD:
        cells.append(("Cộng tính SHAP", f"{AD.get('sai_so_lon_nhat', 0):.1e}".replace(".", ","),
                      f"sai số lớn nhất, {ui.so(AD.get('so_cap_mau_lop', 0)):,} cặp mẫu × lớp", "ok" if AD.get("dat") else "alert"))
    ui.strip(cells)
    ui.note("Số kiểm thử cuối là số của lần chấm duy nhất trên test tách theo tệp (trang Kết quả cuối), trang này chỉ đọc lại. Mẫu dùng "
            "cho SHAP, LIME và gateway lấy từ tập kiểm định của bản khóa (dùng chung tệp nguồn với tập huấn luyện), nên chỉ dùng để giải "
            "thích, không dùng để đánh giá. Số sơ bộ (so sánh nhiều mô hình trên test cũ chia theo dòng) xem bằng ô Bộ số liệu ở thanh bên.")

    TEN = ["SHAP toàn cục", "SHAP theo lớp", "Đối chiếu hai lớp", "SHAP và LIME", "Cộng tính", "Cấu hình thực nghiệm"]
    tabs = dict(zip(TEN, st.tabs(TEN)))
    g = ui.doc_csv_x("results", "shap", "shap_global.csv")
    nt = ui.doc_csv_x("results", "shap", "shap_nhom_tuong_quan.csv")
    nhom_cua = {}
    if nt is not None:
        nhom_cua = {str(r.dac_trung): f"Nhóm {int(r.nhom)}" for r in nt.itertuples()}

    # ---------------- SHAP toàn cục ----------------
    with tabs["SHAP toàn cục"]:
        tc = SS.get("toan_cuc") or {}
        ui.section("Độ quan trọng đặc trưng toàn cục (SHAP trên mô hình khóa)",
                   f"I_j: trung bình |φ| trên các dòng có nhãn thật là lớp c, rồi lấy trung bình đều 8 lớp; "
                   f"{ui.so(tc.get('so_mau', 0)):,} dòng tập kiểm định (tối đa 500 mỗi lớp). Đơn vị: logit (điểm thô trước softmax).")
        if g is None:
            ui.note("Thiếu results/shap/shap_global.csv.", "warn")
        else:
            g = g.sort_values("hang").reset_index(drop=True)
            g["nhom"] = g["dac_trung"].map(nhom_cua).fillna("Không thuộc nhóm")
            dom = sorted(set(g["nhom"]) - {"Không thuộc nhóm"}) + ["Không thuộc nhóm"]
            st.altair_chart(ui.bd(alt.Chart(g).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("dac_trung:N", sort=list(g["dac_trung"]), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                x=alt.X("I_j_trung_binh_deu_8_lop:Q", title="I_j: trung bình |SHAP|, trung bình đều 8 lớp (logit)"),
                color=alt.Color("nhom:N", title="Nhóm tương quan", scale=alt.Scale(domain=dom, range=MAU_NHOM[:len(dom)]),
                                legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("hang:Q", title="Hạng"), alt.Tooltip("dac_trung:N", title="Đặc trưng"),
                         alt.Tooltip("I_j_trung_binh_deu_8_lop:Q", title="I_j", format=".4f"),
                         alt.Tooltip("ty_le_phan_tram:Q", title="Tỷ lệ (%)", format=".1f"),
                         alt.Tooltip("lop_dong_gop_lon_nhat:N", title="Lớp đóng góp lớn nhất"),
                         alt.Tooltip("hang_so_bo:Q", title="Hạng sơ bộ")]).properties(height=max(300, 24 * len(g)))),
                width="stretch")
            bang = pd.DataFrame({
                "Hạng": g["hang"], "Đặc trưng": g["dac_trung"], "Ý nghĩa": g["dac_trung"].map(VI_DT).fillna(""),
                "I_j": g["I_j_trung_binh_deu_8_lop"], "Tỷ lệ (%)": g["ty_le_phan_tram"],
                "Lớp đóng góp lớn nhất": [f"{a_} ({ui.so(float(b_)):.1f}%)" for a_, b_ in
                                          zip(g["lop_dong_gop_lon_nhat"], g["ty_le_cua_lop_do_phan_tram"])],
                "Hạng sơ bộ": g.get("hang_so_bo")})
            st.dataframe(bang.style.format({"I_j": "{:.4f}", "Tỷ lệ (%)": "{:.1f}", "Hạng sơ bộ": "{:.0f}"}, na_rep="–", **ui.VN),
                         hide_index=True, width="stretch")
            k_trung = 0
            if "hang_so_bo" in g.columns:
                for h_, hs_ in zip(g["hang"], g["hang_so_bo"]):
                    if hs_ == hs_ and int(h_) == int(hs_):
                        k_trung += 1
                    else:
                        break
            st.caption(f"Năm đặc trưng đứng đầu: {', '.join(tc.get('top5') or list(g['dac_trung'][:5]))}. "
                       + (f"{k_trung} hạng đầu trùng hệ thống với kết quả sơ bộ (mô hình thăm dò, cùng cách tổng hợp). " if k_trung else "")
                       + "Lớp đóng góp lớn nhất: lớp có I_jc lớn nhất trong 8 lớp, kèm tỷ lệ của lớp đó trong tổng I_jc.")
        if nt is not None:
            ui.section("Nhóm đặc trưng tương quan mạnh",
                       f"Đo trên 20.000 dòng nền LIME (train của bản khóa), ngưỡng |r| ≥ "
                       f"{ui.so((SS.get('nhom_tuong_quan') or {}).get('nguong', 0.65)):.2f} theo Spearman hoặc Pearson. Các đặc trưng trong "
                       "cùng nhóm mang thông tin chồng lấn nên chia nhau đóng góp SHAP: nên đọc theo nhóm.")
            gn = (nt.groupby("nhom").agg(dac_trung=("dac_trung", lambda s_: ", ".join(s_)), tong=("tong_I_nhom", "first"),
                                         ty_le=("ty_le_nhom_phan_tram", "first")).reset_index())
            st.dataframe(gn.rename(columns={"nhom": "Nhóm", "dac_trung": "Đặc trưng", "tong": "Tổng I_j", "ty_le": "Tỷ lệ (%)"})
                         .style.format({"Tổng I_j": "{:.4f}", "Tỷ lệ (%)": "{:.1f}"}, **ui.VN), hide_index=True, width="stretch")
            cap_ = (SS.get("nhom_tuong_quan") or {}).get("cap") or []
            if cap_:
                with st.expander(f"{len(cap_)} cặp tương quan mạnh"):
                    st.dataframe(pd.DataFrame([{"Đặc trưng 1": c_["dac_trung_1"], "Đặc trưng 2": c_["dac_trung_2"],
                                                "Spearman": c_["spearman"], "Pearson": c_["pearson"]} for c_ in cap_])
                                 .style.format({"Spearman": "{:.3f}", "Pearson": "{:.3f}"}, **ui.VN), hide_index=True, width="stretch")
        ui.note("SHAP toàn cục cho biết mô hình dùng đặc trưng nào nhiều nhất trên mẫu đã tính. Đó không phải nguyên nhân thật của tấn công "
                "và không thay cho giải thích từng cảnh báo.")
        for t_, f_ in (("Hình SHAP toàn cục trong báo cáo", "fig_shap_global.png"),):
            if os.path.exists(ui.px("figures", "shap", f_)):
                with st.expander(t_ + f" ({f_})"):
                    st.image(ui.px("figures", "shap", f_))

    # ---------------- SHAP theo lớp ----------------
    with tabs["SHAP theo lớp"]:
        bc = ui.doc_csv_x("results", "shap", "shap_by_class.csv")
        if bc is None:
            ui.note("Thiếu results/shap/shap_by_class.csv.", "warn")
        else:
            dts = [c_ for c_ in bc.columns if c_ not in ("lop", "so_mau", "top5")]
            thu_tu = [d_ for d_ in (list(g["dac_trung"]) if g is not None else []) if d_ in dts] or dts
            ui.section("Bản đồ nhiệt 8 lớp × 18 đặc trưng",
                       "Ô: trung bình |φ| của đầu ra lớp đó trên các dòng có nhãn thật là lớp đó (I_jc, logit). Cột xếp theo hạng toàn cục. "
                       "Màu theo thang căn bậc hai để các ô nhỏ vẫn phân biệt được (ô Mirai × mean_packet_size lớn hơn hẳn); "
                       "di chuột vào ô để xem số.")
            dai = bc.melt(id_vars=["lop", "so_mau"], value_vars=dts, var_name="dac_trung", value_name="I")
            st.altair_chart(ui.bd(alt.Chart(dai).mark_rect(stroke="#0B0F17", strokeWidth=1).encode(
                x=alt.X("dac_trung:N", sort=thu_tu, title=None, axis=alt.Axis(labelAngle=-40, labelLimit=160, labelOverlap=False)),
                y=alt.Y("lop:N", title=None),
                color=alt.Color("I:Q", title="I_jc", scale=alt.Scale(scheme="blues", type="sqrt")),
                tooltip=[alt.Tooltip("lop:N", title="Lớp"), alt.Tooltip("dac_trung:N", title="Đặc trưng"),
                         alt.Tooltip("I:Q", title="I_jc", format=".4f"), alt.Tooltip("so_mau:Q", title="Số dòng")]
            ).properties(height=330)), width="stretch")
            lop_ = st.selectbox("Xem một lớp", list(bc["lop"]), key="khoa_shap_lop")
            r_ = bc[bc["lop"] == lop_].iloc[0]
            d_ = pd.DataFrame({"dac_trung": dts, "I": [float(r_[c_]) for c_ in dts]}).sort_values("I", ascending=False).head(10)
            a_, b_ = st.columns([3, 2])
            with a_:
                st.altair_chart(ui.bd(alt.Chart(d_).mark_bar(cornerRadiusEnd=3, color=ui.BLUE).encode(
                    y=alt.Y("dac_trung:N", sort=list(d_["dac_trung"]), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                    x=alt.X("I:Q", title=f"I_jc của lớp {lop_} (logit)"),
                    tooltip=["dac_trung", alt.Tooltip("I:Q", format=".4f")]).properties(height=300)), width="stretch")
            with b_:
                st.markdown(f"**{lop_}**: {ui.so(int(r_['so_mau'])):,} dòng tập kiểm định.")
                st.markdown("Năm đặc trưng ảnh hưởng nhiều nhất: " + ", ".join(f"`{x_.strip()}`" for x_ in str(r_["top5"]).split(";")))
            st.dataframe(bc[["lop", "so_mau", "top5"]].rename(columns={"lop": "Lớp", "so_mau": "Số dòng",
                                                                        "top5": "5 đặc trưng ảnh hưởng nhiều nhất"}),
                         hide_index=True, width="stretch")
        if os.path.exists(ui.px("figures", "shap", "fig_shap_by_class.png")):
            with st.expander("Hình SHAP theo lớp trong báo cáo (fig_shap_by_class.png)"):
                st.image(ui.px("figures", "shap", "fig_shap_by_class.png"))

    # ---------------- Đối chiếu hai lớp ----------------
    with tabs["Đối chiếu hai lớp"]:
        nh = ui.doc_csv_x("results", "shap", "shap_contrastive_nhom.csv")
        ct = ui.doc_csv_x("results", "shap", "shap_contrastive.csv")
        ui.section("SHAP đối chiếu hai lớp (contrastive)",
                   "Δφ = φ(lớp 1) − φ(lớp 2) trên điểm thô. Với mỗi dòng: Δφ₀ + ΣΔφ = z₁ − z₂ = ln(p₁/p₂). Dương: mô hình nghiêng về "
                   "lớp 1; âm: nghiêng về lớp 2. Δφ₀ là hiệu giá trị nền (đầu ra trung bình của mô hình trên dữ liệu huấn luyện).")
        if nh is None or ct is None:
            ui.note("Thiếu results/shap/shap_contrastive_nhom.csv hoặc shap_contrastive.csv.", "warn")
        else:
            mo_ta = {}
            for n_, d_ in ct.groupby("nhom"):
                c_, p_ = d_["category"].mode().iloc[0], d_["du_doan"].mode().iloc[0]
                mo_ta[n_] = f"{c_} bị đoán {p_} (sai)" if c_ != p_ else f"{c_} đoán đúng"
            tb = ct.groupby("nhom")[["hieu_phi0", "tong_hieu_phi", "tong"]].mean()
            bang = pd.DataFrame({
                "Nhóm": nh["nhom"], "Trường hợp": nh["nhom"].map(mo_ta), "Lớp 1 – lớp 2": nh["cap"], "Số dòng": nh["so_mau"],
                "Δφ₀": nh["nhom"].map(tb["hieu_phi0"]), "ΣΔφ (TB)": nh["nhom"].map(tb["tong_hieu_phi"]),
                "Tổng = ln(p₁/p₂) (TB)": nh["tong_trung_binh"], "Trung vị tổng": nh["tong_trung_vi"],
                "Nghiêng về lớp 1 (%)": nh["ty_le_ung_ho_lop_1_phan_tram"], "Sai số lớn nhất": nh["sai_so_lon_nhat"]})
            st.dataframe(bang.style.format({"Δφ₀": "{:+.3f}", "ΣΔφ (TB)": "{:+.3f}", "Tổng = ln(p₁/p₂) (TB)": "{:+.3f}",
                                            "Trung vị tổng": "{:+.3f}", "Nghiêng về lớp 1 (%)": "{:.0f}",
                                            "Sai số lớn nhất": "{:.1e}"}, **ui.VN), hide_index=True, width="stretch")
            chon = st.radio("Nhóm", list(nh["nhom"]), horizontal=True, key="khoa_dc_nhom",
                            format_func=lambda n_: f"{n_}: {mo_ta.get(n_, '')}")
            d_ = ct[ct["nhom"] == chon]
            l1, l2 = str(d_["lop_1"].iloc[0]), str(d_["lop_2"].iloc[0])
            cot = [c_ for c_ in d_.columns if c_.startswith("dphi_")]
            mdp = pd.DataFrame({"muc": [c_[5:] for c_ in cot], "delta": [float(d_[c_].mean()) for c_ in cot]})
            mdp = mdp.reindex(mdp["delta"].abs().sort_values(ascending=False).index).head(8)
            d0, ds_, tg_ = float(d_["hieu_phi0"].mean()), float(d_["tong_hieu_phi"].mean()), float(d_["tong"].mean())
            ve = pd.concat([pd.DataFrame({"muc": ["φ₀ (giá trị nền)"], "delta": [d0], "loai": ["giá trị nền"]}),
                            mdp.assign(loai="đặc trưng")], ignore_index=True)
            c1_, c2_ = st.columns([3, 2])
            with c1_:
                st.altair_chart(ui.bd(alt.Chart(ve).mark_bar(cornerRadiusEnd=3).encode(
                    y=alt.Y("muc:N", sort=list(ve["muc"]), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                    x=alt.X("delta:Q", title=f"Δ trung bình (logit): + nghiêng về {l1}, − nghiêng về {l2}"),
                    color=alt.condition(alt.datum.delta > 0, alt.value(ui.ALERT), alt.value(ui.TEAL)),
                    opacity=alt.condition(alt.datum.loai == "giá trị nền", alt.value(0.55), alt.value(1.0)),
                    tooltip=[alt.Tooltip("muc:N", title="Mục"), alt.Tooltip("delta:Q", title="Δ", format="+.4f")]
                ).properties(height=320)), width="stretch")
            with c2_:
                chon_lop = l1 if tg_ > 0 else l2
                st.markdown(f"**Nhóm {chon}: {mo_ta.get(chon, '')}** ({len(d_)} dòng)")
                st.markdown(f"- Hiệu giá trị nền Δφ₀ = φ₀({l1}) − φ₀({l2}) = **{_so(d0, 3, True)}**: "
                            f"{'nghiêng về ' + l1 if d0 > 0 else 'nghiêng về ' + l2}.\n"
                            f"- Tổng hiệu SHAP của 18 đặc trưng ΣΔφ = **{_so(ds_, 3, True)}**: "
                            f"{'nghiêng về ' + l1 if ds_ > 0 else 'nghiêng về ' + l2}.\n"
                            f"- Tổng **{_so(tg_, 3, True)}** = ln(p_{l1}/p_{l2}) trung bình: mô hình chọn **{chon_lop}**.")
                if d0 > 0 > ds_ and tg_ > 0:
                    st.markdown(f"Bằng chứng từ đặc trưng nghiêng về {l2} nhưng không bù được lợi thế giá trị nền của {l1}: lớp {l1} "
                                f"có giá trị nền cao hơn vì chiếm phần lớn dữ liệu huấn luyện.")
                elif d0 > 0 and ds_ < 0 and tg_ < 0:
                    st.markdown(f"Đặc trưng nghiêng mạnh về {l2}, vượt lợi thế giá trị nền của {l1}, nên mô hình chọn đúng {l2}.")
                st.caption("Δ trung bình trên các dòng của nhóm; thanh mờ là giá trị nền. Sai số cộng tính mỗi dòng cỡ 1e-14.")
        st.caption("Nhóm A, B: cảnh báo sai (DoS bị đoán DDoS, Benign bị đoán Recon); C, D: dòng đoán đúng cùng cặp lớp, để so sánh. "
                   "Đối chiếu cho từng cảnh báo xem ở trang Điều tra cảnh báo (mục SHAP đối chiếu hai lớp).")

    # ---------------- SHAP và LIME ----------------
    with tabs["SHAP và LIME"]:
        b = XS.get("bang_5_5") or {}
        sb = XS.get("so_bo_theo_huong_dan") or {}
        tt_ = (XS.get("trung_thanh") or {})
        ui.section("So sánh SHAP và LIME (Bảng 5.5)",
                   f"{b.get('so_mau', '–')} cảnh báo (mỗi lớp 20 đoán đúng + 10 đoán sai), top 5 đặc trưng, LIME 2.000 mẫu nhiễu, nền "
                   "20.000 dòng train của bản khóa, hạt 42; thời gian đo 1 luồng CPU, bỏ 10 lần khởi động, 3 lượt.")
        if not b:
            ui.note("Thiếu results/lime/xai_summary.json.", "warn")
        else:
            hang = [
                ("Số mẫu so sánh", f"{b['so_mau']}", sb.get("so_mau", "–")),
                ("Jaccard@5 trung bình", _so(b["jaccard5"], 3), sb.get("jaccard5", "–")),
                ("Top-1 trùng (%)", _so(b["top1_phan_tram"], 1), sb.get("top1", "–")),
                ("Jaccard@5: dự đoán đúng / sai", f"{_so(b['jaccard5_dung'], 3)} / {_so(b['jaccard5_sai'], 3)}",
                 f"{sb.get('jaccard_dung', '–')} / {sb.get('jaccard_sai', '–')}"),
                ("Ổn định LIME (3 hạt, Jaccard)", _so(b["on_dinh_lime_J_stab"], 3), sb.get("on_dinh", "–")),
                ("R² cục bộ của LIME: trung bình (trung vị)",
                 f"{_so(b['trung_thanh_lime_R2_trung_binh'], 3)} ({_so(tt_.get('R2_trung_vi'), 3)})", sb.get("trung_thanh", "–")),
                ("SHAP p50 / p95 (ms)", f"{_so(b['shap_p50_ms'], 1)} / {_so(b['shap_p95_ms'], 1)}", sb.get("shap", "–")),
                ("LIME p50 / p95 (ms)", f"{_so(b['lime_p50_ms'], 1)} / {_so(b['lime_p95_ms'], 1)}", sb.get("lime", "–"))]
            st.dataframe(pd.DataFrame(hang, columns=["Chỉ số", "Mô hình khóa (07/12)", "Sơ bộ (đối chiếu)"]),
                         hide_index=True, width="stretch")
            st.caption("Cột sơ bộ: mô hình thăm dò (592 vòng) và tập mẫu khác, không gọi chênh lệch là cải thiện. LIME đợt mới chậm hơn số "
                       "sơ bộ chủ yếu do cách đo: đợt mới giới hạn 1 luồng tính toán, bản sơ bộ để mô hình dự đoán nhiều luồng. Mốc ngẫu "
                       f"nhiên của Jaccard@5 khi chọn bừa 5 trong 18 đặc trưng: {_so((XS.get('dong_thuan') or {}).get('moc_ngau_nhien', 0.174), 3)}.")
            blc = ui.doc_csv_x("results", "lime", "shap_lime_by_class.csv")
            c1_, c2_ = st.columns(2)
            with c1_:
                ui.section("Phân bố Jaccard@5", "Số cảnh báo theo giá trị Jaccard@5; vạch đỏ là mốc ngẫu nhiên.")
                pb = (XS.get("dong_thuan") or {}).get("phan_bo_jaccard") or {}
                if pb:
                    dpb = pd.DataFrame({"J": [float(k_) for k_ in pb], "n": list(pb.values())})
                    dpb["nhan"] = [f"{ui.so(x_):.3f}" for x_ in dpb["J"]]
                    st.altair_chart(ui.bd((alt.Chart(dpb).mark_bar(color=ui.TEAL, cornerRadiusEnd=3, size=26).encode(
                        x=alt.X("J:Q", title="Jaccard@5", scale=alt.Scale(domain=[-0.05, 1.05])), y=alt.Y("n:Q", title="Số cảnh báo"),
                        tooltip=[alt.Tooltip("nhan:N", title="Jaccard@5"), alt.Tooltip("n:Q", title="Số cảnh báo")])
                        + alt.Chart(pd.DataFrame({"x": [float((XS.get("dong_thuan") or {}).get("moc_ngau_nhien", 0.174))]}))
                        .mark_rule(color=ui.ALERT, strokeDash=[4, 3]).encode(x="x:Q")).properties(height=240)), width="stretch")
            with c2_:
                ui.section("Thời gian giải thích một cảnh báo", "p50 và p95 trên 720 lần đo (240 mẫu × 3 lượt).")
                gt = ((XS.get("thoi_gian") or {}).get("giai_thich_ms")) or {}
                if gt:
                    dt_ = pd.DataFrame([{"PP": pp_, "Phân vị": q_, "ms": float(gt[pp_][q_])} for pp_ in ("SHAP", "LIME")
                                        for q_ in ("p50", "p95") if pp_ in gt])
                    st.altair_chart(ui.bd(alt.Chart(dt_).mark_bar(cornerRadiusEnd=3).encode(
                        x=alt.X("PP:N", title=None), xOffset=alt.XOffset("Phân vị:N"), y=alt.Y("ms:Q", title="ms"),
                        color=alt.Color("Phân vị:N", scale=alt.Scale(domain=["p50", "p95"], range=[ui.TEAL, ui.WARN]),
                                        legend=alt.Legend(orient="top", title=None)),
                        tooltip=["PP", "Phân vị", alt.Tooltip("ms:Q", format=".1f")]).properties(height=240)), width="stretch")
            if blc is not None:
                ui.section("Theo lớp thật", "Mỗi lớp 30 cảnh báo (20 đúng + 10 sai).")
                st.dataframe(blc.rename(columns={"lop_that": "Lớp thật", "so_mau": "Số mẫu", "so_dung": "Đúng", "so_sai": "Sai",
                                                 "jaccard5_tb": "Jaccard@5", "top1_phan_tram": "Top-1 trùng (%)",
                                                 "jaccard5_dung": "Jaccard@5 (đúng)", "jaccard5_sai": "Jaccard@5 (sai)"})
                             .style.format({"Jaccard@5": "{:.3f}", "Top-1 trùng (%)": "{:.1f}", "Jaccard@5 (đúng)": "{:.3f}",
                                            "Jaccard@5 (sai)": "{:.3f}"}, **ui.VN), hide_index=True, width="stretch")
            od = XS.get("on_dinh") or {}
            td = XS.get("shap_tat_dinh") or {}
            ui.note(f"SHAP tất định: chạy lại cho cùng kết quả (chênh lớn nhất {_so(td.get('chenh_lon_nhat_hai_lan', 0), 1)}). "
                    f"LIME đổi theo hạt: giữa 3 hạt {', '.join(str(x_) for x_ in od.get('hat', [1, 2, 3]))}, Jaccard@5 trung bình "
                    f"{_so(od.get('J_stab_tb'), 3)}. R² cục bộ của LIME thấp (trung bình {_so(tt_.get('R2_tb'), 3)}): mô hình tuyến tính "
                    "thay thế chỉ khớp một phần mô hình cây quanh từng điểm. Độ trùng thấp không cho biết phương pháp nào đúng; SHAP là "
                    "phương pháp chính, LIME để đối chiếu.")
        for t_, f_ in (("Phân bố Jaccard (hình báo cáo)", "fig_jaccard_distribution.png"), ("Thời gian XAI (hình báo cáo)", "fig_xai_latency.png")):
            if os.path.exists(ui.px("figures", "lime", f_)):
                with st.expander(f"{t_}: {f_}"):
                    st.image(ui.px("figures", "lime", f_))

    # ---------------- Cộng tính ----------------
    with tabs["Cộng tính"]:
        ui.section("Kiểm tra cộng tính SHAP",
                   "Với mỗi dòng và mỗi lớp: giá trị nền φ₀ cộng tổng 18 đóng góp φ phải bằng điểm thô z = decision_function của mô hình; "
                   "đưa z của 8 lớp qua softmax ra đúng xác suất predict_proba.")
        if not AD:
            ui.note("Thiếu results/shap/shap_additivity_summary.json.", "warn")
        else:
            ui.strip([("Số dòng", f"{AD.get('so_mau')}", "ngẫu nhiên trên tập kiểm định", "info"),
                      ("Cặp dòng × lớp", f"{ui.so(AD.get('so_cap_mau_lop', 0)):,}", f"{AD.get('so_lop')} lớp", ""),
                      ("Sai số lớn nhất", f"{AD.get('sai_so_lon_nhat', 0):.2e}".replace(".", ","), "logit", "ok"),
                      ("Sai số trung bình", f"{AD.get('sai_so_trung_binh', 0):.2e}".replace(".", ","), "", ""),
                      ("Vượt ngưỡng", f"{AD.get('so_ca_vuot_nguong', 0)}", f"ngưỡng {AD.get('nguong', 1e-6):.0e}".replace(".", ","),
                       "ok" if AD.get("dat") else "alert")])
            p0 = AD.get("phi0_theo_lop") or {}
            tl = AD.get("theo_lop") or {}
            st.dataframe(pd.DataFrame([{"Lớp": c_, "φ₀ (giá trị nền, logit)": float(v_),
                                        "Sai số TB": float((tl.get(c_) or {}).get("trung_binh", float("nan"))),
                                        "Sai số lớn nhất": float((tl.get(c_) or {}).get("lon_nhat", float("nan")))}
                                       for c_, v_ in p0.items()])
                         .style.format({"φ₀ (giá trị nền, logit)": "{:+.4f}", "Sai số TB": "{:.1e}", "Sai số lớn nhất": "{:.1e}"},
                                       **ui.VN), hide_index=True, width="stretch")
            st.caption(f"{AD.get('explainer', '')}; đầu ra: {AD.get('dau_ra', '')}. Kiểu số đầu vào: "
                       f"{', '.join(AD.get('kieu_so_dau_vao') or [])}. φ₀ khác nhau giữa các lớp vì đó là đầu ra trung bình của mô hình "
                       "trên dữ liệu huấn luyện: DDoS chiếm phần lớn dữ liệu nên φ₀ của DDoS cao nhất.")

    # ---------------- Cấu hình thực nghiệm ----------------
    with tabs["Cấu hình thực nghiệm"]:
        mh = cfg.get("mo_hinh") or {}
        ui.section("Mô hình đã khóa", "Nạp lại và so SHA-256 trước mỗi bước của thực nghiệm; trang này so lại trên máy đang chạy.")
        _bang_kv([("Tên", str(mh.get("ten", ""))), ("Tệp", str(mh.get("tep", ""))), ("SHA-256", str(mh.get("sha256", ""))),
                  ("Kiểm trên máy này", {"khop": "khớp", "lech": f"KHÔNG khớp ({sha_doc[:16]}…)", "thieu": "không thấy tệp"}[kt]),
                  ("Dung lượng", f"{ui.so(int(mh.get('byte', 0))):,} byte ({_so(mh.get('mib'), 2)} MiB)"),
                  ("Loại", str(mh.get("loai", ""))), ("Số vòng boosting", str(mh.get("n_iter", ""))),
                  ("Số đặc trưng", str(mh.get("n_features", ""))), ("Các lớp", ", ".join(mh.get("classes") or [])),
                  ("random_state", str(mh.get("random_state", "")))])
        ts = mh.get("tham_so") or {}
        if ts:
            with st.expander("Siêu tham số đầy đủ (get_params)"):
                st.dataframe(pd.DataFrame([{"Tham số": k_, "Giá trị": "None" if v_ is None else str(v_)} for k_, v_ in ts.items()]),
                             hide_index=True, width="stretch")
        dm = ui.doc_json_x("configs", "data_manifest.json", mac_dinh={}) or {}
        if dm:
            ui.section("Dữ liệu", "Mã băm các tệp đầu vào của bản khóa; tập kiểm thử cuối và phòng thi không được mở.")
            hs = dm.get("ho_so_niem_phong") or {}
            rows_ = [("config_lock.json (SHA-256)", str(hs.get("config_lock.json", ""))),
                     ("Khớp config_lock.sha256.txt", "có" if hs.get("khop_config_lock.sha256.txt") else "không")]
            for ten_, v_ in (dm.get("tep") or {}).items():
                rows_.append((ten_, f"{v_.get('sha256', '')[:16]}…" + (f" · {ui.so(int(v_['so_dong'])):,} dòng" if v_.get("so_dong") else "")))
            rows_.append(("Không mở", "; ".join(dm.get("khong_mo") or [])))
            _bang_kv(rows_)
        mau = cfg.get("mau") or {}
        if mau:
            ui.section("Tệp mẫu", "Đều rút từ tập kiểm định của bản khóa (trừ nền LIME: từ tập huấn luyện), hạt 42.")
            st.dataframe(pd.DataFrame([{"Tệp": v_.get("tep"), "Số dòng": v_.get("so_dong"), "Cách rút": v_.get("cach_rut", ""),
                                        "SHA-256": str(v_.get("sha256", ""))[:16] + "…"} for v_ in mau.values()])
                         .style.format({"Số dòng": "{:,.0f}"}, **ui.VN), hide_index=True, width="stretch")
        ui.section("Cấu hình XAI và đo thời gian")
        sh, li, dt = cfg.get("shap") or {}, cfg.get("lime") or {}, cfg.get("do_thoi_gian") or {}
        _bang_kv([("SHAP", f"{sh.get('explainer', '')}, feature_perturbation = {sh.get('feature_perturbation', '')}, "
                           f"model_output = {sh.get('model_output', '')}, đơn vị {sh.get('don_vi', '')}"),
                  ("LIME", f"{li.get('num_samples', '')} mẫu nhiễu, nền {ui.so(int(li.get('nen', 0) or 0)):,} dòng, rời rạc hóa "
                           f"{li.get('discretizer', '')}, top {li.get('top_k', '')}, hạt {li.get('seed_chinh', '')}, ổn định với hạt "
                           f"{', '.join(str(x_) for x_ in li.get('seed_on_dinh') or [])}, giải thích {li.get('lop_giai_thich', '')}"),
                  ("Đo thời gian", f"bỏ {dt.get('khoi_dong', '')} lần khởi động, {dt.get('so_luot', '')} lượt, "
                                   f"{dt.get('so_luong_cpu', '')} luồng CPU"),
                  ("Ngưỡng cộng tính", f"{cfg.get('nguong_cong_tinh', 1e-6):.0e}".replace(".", ",")),
                  ("Hạt ngẫu nhiên", str(cfg.get("seed", "")))])
        gwc = cfg.get("gateway") or {}
        if gwc.get("kich_ban"):
            ui.section("Kịch bản gateway", f"Mỗi kịch bản {gwc.get('so_lan', 3)} lần, {ui.so(int(gwc.get('so_dong', 1000))):,} dòng, "
                                           f"hàng đợi {gwc.get('hang_doi', 50)} phần tử.")
            st.dataframe(pd.DataFrame([{"Mã": k_.get("ma"), "Tốc độ đặt (dòng/s)": k_.get("toc_do"),
                                        "Trễ thêm (ms)": k_.get("tre_them_ms"), "XAI": "tắt" if k_.get("tat_xai") else "bật",
                                        "Chế độ": k_.get("che_do", "")} for k_ in gwc["kich_ban"]]),
                         hide_index=True, width="stretch")
        mt, may = cfg.get("moi_truong") or {}, cfg.get("may") or {}
        ui.section("Môi trường chạy")
        c1_, c2_ = st.columns(2)
        with c1_:
            st.dataframe(pd.DataFrame([{"Thư viện": k_, "Phiên bản": v_} for k_, v_ in mt.items()]), hide_index=True, width="stretch")
        with c2_:
            _bang_kv([("CPU", str(may.get("cpu", ""))), ("Lõi / luồng logic", f"{may.get('so_nhan_vat_ly', '')} / {may.get('so_luong_logic', '')}"),
                      ("RAM", f"{_so(may.get('ram_gib'), 1)} GiB"), ("Hệ điều hành", str(may.get("he_dieu_hanh", ""))),
                      ("Luồng tính toán", ", ".join(f"{k_} = {v_}" for k_, v_ in (may.get("so_luong_tinh_toan") or {}).items())),
                      ("Ngày tạo cấu hình", ui.gio_ghi("", {"bat_dau": cfg.get("ngay_tao")}, "%d/%m/%Y %H:%M"))])
        for gc_ in cfg.get("ghi_chu") or []:
            ui.note(str(gc_))
        vm_p = os.path.join(ui.LOCK_DIR, "val_metrics_HGB_B.json")
        if os.path.exists(vm_p):
            try:
                vm = json.load(open(vm_p, encoding="utf-8-sig"))
                v_ = vm.get("val") or {}
                with st.expander("Số kiểm định lúc khóa cấu hình (val_metrics_HGB_B.json)"):
                    st.caption("Đo trên tập kiểm định tách theo tệp lúc khóa cấu hình (dùng chung tệp nguồn với tập huấn luyện); không phải "
                               "điểm đánh giá cuối.")
                    ui.strip([("Macro-F1", _so(v_.get("macro_f1")), "kiểm định", "info"), ("Accuracy", _so(v_.get("accuracy")), "", ""),
                              ("FAR", f"{_so((v_.get('far') or 0) * 100, 2)}%", "", "warn"),
                              ("Phát hiện", f"{_so((v_.get('detection') or 0) * 100, 2)}%", "", "ok"),
                              ("Dòng huấn luyện / kiểm định", f"{ui.so(int(vm.get('train_rows', 0))):,} / {ui.so(int(vm.get('val_rows', 0))):,}", "", "")])
            except Exception:
                pass
        if os.path.exists(ui.px("configs", "experiment_config.json")):
            with open(ui.px("configs", "experiment_config.json"), "rb") as fh_:
                st.download_button("Tải experiment_config.json", fh_.read(), file_name="experiment_config.json")


if BO == "khoa":
    _trang_mo_hinh_khoa()
    st.stop()

R = json.load(open(ui.p("test_results.json"), encoding="utf-8"))
classes, models, main = R["classes"], R["models"], R["main_model"]
env = R.get("environment", {})
mm = models[main]
names = list(models.keys())

with st.sidebar:
    st.markdown("**Mô hình xem chi tiết**")
    name = st.selectbox("Chọn mô hình", names, index=names.index(main) if main in names else 0)
    st.caption("Ô này chỉ đổi hai tab: Theo từng lớp và Ma trận nhầm lẫn.")

ui.header("Hiệu năng mô hình (thăm dò, test cũ chia theo dòng)",
          "So sánh các mô hình cùng giao thức trên test chia theo dòng, đã chấm hai lần nên chỉ là số thăm dò. "
          "Kết quả cuối (test tách theo tệp, chấm một lần) ở trang Kết quả cuối.",
          [("Mô hình chính", main), ("Dòng test", f"{ui.so(R['test_rows']):,}"),
           ("Python", env.get("python", "?")), ("scikit-learn", env.get("sklearn", "?"))])

ui.note("Bộ số liệu SƠ BỘ: các số dưới đây là số thăm dò trên test cũ chia theo dòng. Kết quả chính dùng HGB_B đã khóa: chọn "
        "Mô hình khóa ở thanh bên.", "warn")
ui.note(f"Huấn luyện trên: {str(R['trained_on']).replace('train only', 'chỉ tập train').replace('trên val)', 'trên validation)')}. Tập test giữ phân bố thật, không cân bằng lại, "
        "mô hình chính được chọn trên validation. "
        + R.get("test_opening_note", "Test cũ (chia theo dòng) đã được chấm hai lần (28/10 và 31/10) nên chỉ là số thăm dò; số chính thức ở trang Kết quả cuối.")
        + " Trang Giám sát Gateway phát lại một mẫu dòng test chỉ để đo hiệu năng.")
_mt = R.get("vector_mau_thuan_trong_test")
if _mt:
    _k = mm.get("khong_tinh_vector_mau_thuan", {})
    ui.note(f"Test có {ui.so(_mt['so_dong']):,} dòng ({ui.so(_mt['ty_le'] * 100):.2f}%) thuộc vector mâu thuẫn (cùng đặc trưng, khác nhãn), "
            f"nên độ chính xác tối đa đạt được là {ui.so(_mt['tran_do_chinh_xac'] * 100):.2f}%. "
            + (f"Nếu bỏ các dòng này, {main} đạt Macro-F1 {ui.so(_k['macro_f1']):.4f} (chỉ để đối chiếu, số chính là số trên toàn bộ test)."
               if _k else ""), "warn")
_xn_path = ui.p("xac_nhan_results.json")
if os.path.exists(_xn_path):
    _xn = json.load(open(_xn_path, encoding="utf-8"))
    _xm = _xn["ket_qua"][_xn["main_model"]]
    ui.note(f"Tập xác nhận độc lập ({ui.so(_xn['so_dong']):,} dòng từ các vector chưa từng dùng, mở một lần sau khi khóa cấu hình): "
            f"{_xn['main_model']} đạt Macro-F1 {ui.so(_xm['macro_f1']):.4f}, FAR {ui.so(_xm['false_alarm_rate'] * 100):.2f}%, "
            f"recall BruteForce {ui.so(_xm['per_class']['BruteForce']['recall'] * 100):.1f}%, recall Web {ui.so(_xm['per_class']['Web']['recall'] * 100):.1f}%.",
            "ok")

lo, hi = mm["false_alarm_ci95"]
L0 = mm["latency"]
ui.strip([
    ("Macro-F1", f"{ui.so(mm['macro_f1']):.4f}", f"mô hình chính {main}", "info"),
    ("Accuracy", f"{ui.so(mm['accuracy']):.4f}", "", ""),
    ("Báo động giả (FAR)", f"{ui.so(mm['false_alarm_rate'] * 100):.2f}%", f"CI95 {ui.so(lo * 100):.2f} đến {ui.so(hi * 100):.2f}%", "warn"),
    ("Tỷ lệ phát hiện", f"{ui.so(mm['detection_rate'] * 100):.2f}%", "tấn công không bị đoán là Benign", "ok"),
    ("Dung lượng", f"{ui.so(mm['file_mb']):,.1f} MB", "", ""),
    ("Trễ 1 dòng p50", f"{ui.so(L0['single_row_p50_ms']):.1f} ms",
     f"p95 {ui.so(L0['single_row_p95_ms']):.1f} và p99 {ui.so(L0['single_row_p99_ms']):.1f} ms", ""),
])

mlp_path = ui.p("mlp_val_results.json")
tab_names = ["So sánh mô hình", "Theo từng lớp", "Ma trận nhầm lẫn"]
if os.path.exists(mlp_path):
    tab_names.append("Đối chứng MLP")
shap_json, shap_png = ui.p("shap_hgb_results.json"), ui.p("shap_global_hgb.png")
has_shap = os.path.exists(shap_json) or os.path.exists(shap_png)
if has_shap:
    tab_names.append("SHAP toàn cục")
b4_path = ui.p("b4_ket_qua_val.json")
if os.path.exists(b4_path):
    tab_names.append("Mất cân bằng lớp")
b15_path, xn2_path, b17_path = ui.p("b15_nguong_van_hanh.json"), ui.p("xac_nhan_2_results.json"), ui.p("b17_duong_cong_hoc.json")
if os.path.exists(b15_path) and os.path.exists(xn2_path):
    tab_names.append("Điểm vận hành")
tab_names.append("Cấu hình thực nghiệm")
tabs = st.tabs(tab_names)

# ---------------- So sánh mô hình ----------------
with tabs[0]:
    ui.section("So sánh các mô hình", "Cùng giao thức, cùng tập test.")
    rows = []
    for nm, m in models.items():
        L = m["latency"]
        a, b = m["false_alarm_ci95"]
        rows.append({"Mô hình": nm + (" (chính)" if nm == main else ""),
                     "Macro-F1": m["macro_f1"], "Accuracy": m["accuracy"],
                     "FAR (%)": m["false_alarm_rate"] * 100, "FAR CI95 (%)": f"{ui.so(a * 100):.2f} – {ui.so(b * 100):.2f}",
                     "Detection (%)": m["detection_rate"] * 100, "Dung lượng (MB)": m["file_mb"],
                     "Trễ 1 dòng p50 (ms)": L["single_row_p50_ms"], "p95 (ms)": L["single_row_p95_ms"],
                     "p99 (ms)": L["single_row_p99_ms"]})
    cmp_df = pd.DataFrame(rows).set_index("Mô hình")
    st.dataframe(cmp_df.style.format({"Macro-F1": "{:.4f}", "Accuracy": "{:.4f}", "FAR (%)": "{:.2f}",
                                      "Detection (%)": "{:.2f}", "Dung lượng (MB)": "{:,.1f}",
                                      "Trễ 1 dòng p50 (ms)": "{:.1f}", "p95 (ms)": "{:.1f}", "p99 (ms)": "{:.1f}"}, **ui.VN))
    st.download_button("Tải bảng so sánh (CSV)", cmp_df.to_csv().encode("utf-8-sig"), file_name="so_sanh_mo_hinh.csv")
    st.caption("FAR = tỷ lệ Benign bị báo là tấn công. Detection = tỷ lệ tấn công không bị đoán là Benign. "
               "Độ trễ đo 1 luồng trên máy cá nhân của nhóm (không phải máy chủ web), không suy ra cho thiết bị khác. "
               "Đuôi p95 và p99 thay đổi theo tải máy giữa các lần đo nên p50 là số tham chiếu chính "
               f"(xem tab 'Đối chứng MLP', nơi {main} được đo lại).")

    cd = pd.DataFrame({"model": names,
                       "macro_f1": [models[n]["macro_f1"] for n in names],
                       "far": [models[n]["false_alarm_rate"] * 100 for n in names]})
    c1, c2 = st.columns(2)
    for col, field, title in ((c1, "macro_f1", "Macro-F1 (cao hơn là tốt hơn)"), (c2, "far", "Báo động giả, FAR % (thấp hơn là tốt hơn)")):
        with col:
            ui.section(title)
            st.altair_chart(
                ui.bd(alt.Chart(cd).mark_bar(cornerRadiusEnd=3).encode(
                    y=alt.Y("model:N", sort=names, title=None),
                    x=alt.X(f"{field}:Q", title=None),
                    color=alt.condition(alt.datum.model == main, alt.value(ui.TEAL), alt.value("#9AA7B4")),
                    tooltip=["model", field]).properties(height=max(150, 40 * len(names)))),
                width="stretch")

# ---------------- Theo từng lớp ----------------
with tabs[1]:
    m = models[name]
    ui.section(f"Precision, recall, F1 từng lớp: {name}")
    pcd = pd.DataFrame(m["per_class"]).T
    for c in pcd.columns:
        pcd[c] = pcd[c].apply(lambda v: f"[{ui.so(v[0]):.3f}; {ui.so(v[1]):.3f}]" if isinstance(v, (list, tuple)) else v)
    st.dataframe(pcd.rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1", "support": "Số dòng", "recall_ci95": "Recall (CI 95%)"}).style.format({"Số dòng": "{:,.0f}"}, precision=4, **ui.VN))
    if "recall" in pcd.columns:
        weak = [c for c in pcd.index if float(pcd.loc[c, "recall"]) < 0.5]
        if weak:
            ui.note("Lớp có recall dưới 0,5: " + ", ".join(f"{c} ({ui.so(float(pcd.loc[c, 'recall'])):.3f})" for c in weak), "warn")
    tc = m.get("top_confusions", [])
    if tc:
        ui.section("Các cặp nhầm nhiều nhất")
        names_by_len = {4: ["Thật", "Đoán", "Số dòng", "% lớp thật"],
                        5: ["Thật", "Đoán", "Số dòng", "% lớp thật", "% tổng lỗi"]}
        cols = names_by_len.get(len(tc[0]))
        st.dataframe((pd.DataFrame(tc, columns=cols) if cols else pd.DataFrame(tc)).style.format(
            {c: "{:.2f}" for c in ("% lớp thật", "% tổng lỗi") if cols and c in cols} | ({"Số dòng": "{:,.0f}"} if cols else {}),
            **ui.VN), hide_index=True, width="stretch")
    L = m["latency"]
    st.caption(f"Độ trễ {name}: p50 {ui.so(L['single_row_p50_ms']):.1f} ms | p95 {ui.so(L['single_row_p95_ms']):.1f} ms | "
               f"p99 {ui.so(L['single_row_p99_ms']):.1f} ms | theo lô {ui.so(L['batch_ms_per_row']):.4f} ms/dòng | "
               f"{L['threads']} luồng, bỏ {L['warmup_calls']} lần chạy đầu | dung lượng {ui.so(m['file_mb']):,.1f} MB")

# ---------------- Ma trận nhầm lẫn ----------------
with tabs[2]:
    m = models[name]
    cm = np.array(m["confusion_matrix"])
    ui.section(f"Ma trận nhầm lẫn: {name}", "Hàng là nhãn thật, cột là nhãn dự đoán.")
    view = st.radio("Hiển thị", ["% theo lớp thật (mỗi hàng = 100%)", "Số dòng"], horizontal=True)
    if view.startswith("%"):
        dfc = pd.DataFrame(cm / cm.sum(axis=1, keepdims=True) * 100, index=classes, columns=classes)
        st.dataframe(dfc.style.format("{:.1f}", **ui.VN).background_gradient(cmap="Blues", axis=None))
    else:
        dfc = pd.DataFrame(cm, index=classes, columns=classes)
        st.dataframe(dfc.style.format("{:,}", **ui.VN).background_gradient(cmap="Blues", axis=None))
    n_err = int(cm.sum() - np.trace(cm))
    if "DoS" in classes and "DDoS" in classes and n_err:
        a_, b_ = classes.index("DoS"), classes.index("DDoS")
        share = (cm[a_, b_] + cm[b_, a_]) / n_err * 100
        ui.note(f"Cặp DoS và DDoS chiếm {ui.so(share):.1f}% tổng số lỗi ({ui.so(n_err):,} dòng sai).", "warn")

# ---------------- Đối chứng MLP ----------------
if os.path.exists(mlp_path):
    with tabs[tab_names.index("Đối chứng MLP")]:
        M = json.load(open(mlp_path, encoding="utf-8"))
        mk = M.get("main_model", "HGB_B")
        ui.section(f"Đối chứng MLP với {mk}", "Đo trên tập validation. MLP chỉ huấn luyện trên train, không đụng tới test.")
        rows = []
        for k in (mk, "MLP"):
            r = M[k]
            rows.append({"Mô hình": k, "Macro-F1": r["macro_f1"], "Accuracy": r["acc"], "FAR (%)": r["far"] * 100,
                         "Detection (%)": r["det"] * 100, "Dung lượng (MB)": r["size_mb"],
                         "Trễ 1 dòng p50 (ms)": r["lat_ms"]["median"], "p95 (ms)": r["lat_ms"]["p95"],
                         "p99 (ms)": r["lat_ms"]["p99"], "Thông lượng cả lô (dòng/s)": r["batch_rows_per_s"]})
        mdf = pd.DataFrame(rows).set_index("Mô hình")
        st.dataframe(mdf.style.format({"Macro-F1": "{:.4f}", "Accuracy": "{:.4f}", "FAR (%)": "{:.2f}",
                                       "Detection (%)": "{:.2f}", "Dung lượng (MB)": "{:,.2f}",
                                       "Trễ 1 dòng p50 (ms)": "{:.3f}", "p95 (ms)": "{:.3f}", "p99 (ms)": "{:.3f}",
                                       "Thông lượng cả lô (dòng/s)": "{:,.0f}"}, **ui.VN))
        ui.note("Cột Dung lượng ở bảng trên tính 1 MB = 1.000.000 byte, còn các tab khác tính 1 MB = 1.048.576 byte, "
                f"nên cùng một tệp mô hình hiện ra hai con số hơi khác nhau ({mk}: {ui.so(M[mk]['size_mb']):,.2f} so với "
                f"{ui.so(models[mk]['file_mb'] if mk in models else mm['file_mb']):,.1f}).")
        ui.section("F1 theo từng lớp (validation)")
        f1df = pd.DataFrame({k: M[k]["per_class_f1"] for k in (mk, "MLP")})
        st.dataframe(f1df.style.format("{:.4f}", **ui.VN))
        ep = M["MLP"].get("epochs", "?")
        ui.note(f"MLP chạy {ep} epoch, một lần chạy với seed 42, không dùng trọng số lớp. "
                "Đây là mô hình đối chứng về độ nhẹ, không nằm trong nhóm so sánh chính.")
        ui.note("Độ trễ ở bảng này đo với số luồng mặc định của thư viện, khác giao thức 1 luồng ở tab 'So sánh mô hình'. "
                "Hãy dùng bảng độ trễ 1 luồng ngay bên dưới để so sánh.", "warn")
        lat1_path = ui.p("mlp_latency_1thread.json")
        if os.path.exists(lat1_path):
            L1 = json.load(open(lat1_path, encoding="utf-8"))
            ui.section("Độ trễ 1 dòng, 1 luồng CPU",
                       f"Đo trên 1.000 dòng validation, bỏ 50 lần đầu. {mk} được đo lại cùng điều kiện để đối chiếu.")
            lk = L1.get("main_model", "HGB_B")
            ldf = pd.DataFrame({k: {"p50 (ms)": L1[k]["p50_ms"], "p95 (ms)": L1[k]["p95_ms"],
                                    "p99 (ms)": L1[k]["p99_ms"]} for k in (lk, "MLP")}).T
            st.dataframe(ldf.style.format("{:.3f}", **ui.VN))
            ui.note(f"Với {main}, p50 trong tab 'So sánh mô hình' (tập test) là {ui.so(L0['single_row_p50_ms']):.1f} ms. "
                    "Đuôi p95 và p99 thay đổi theo tải máy giữa các lần đo nên p50 là số tham chiếu chính. "
                    "Không suy ra cho thiết bị biên.")

# ---------------- SHAP toàn cục ----------------
if has_shap:
    with tabs[tab_names.index("SHAP toàn cục")]:
        ui.section("Độ quan trọng đặc trưng toàn cục (SHAP)",
                   f"Trung bình độ lớn |SHAP| trên mẫu đã tính ngoại tuyến cho mô hình {main}. "
                   "SHAP là phương pháp giải thích chính; LIME chỉ để đối chiếu.")
        SJ = {}
        if os.path.exists(shap_json):
            try:
                SJ = json.load(open(shap_json, encoding="utf-8"))
            except Exception:
                SJ = {}
        _isnum = lambda x: isinstance(x, dict) and len(x) >= 5 and all(isinstance(v, (int, float)) for v in x.values())
        # 28/11: số SHAP toàn cục nằm trong khóa "global" của shap_hgb_results.json (step7b_shap.py): "overall" là trung bình
        # đều các lớp, "per_class" là từng lớp. Trước đây chỉ tìm ở mức ngoài cùng nên không thấy, trang hiện ảnh nền trắng.
        G_ = SJ.get("global") if isinstance(SJ.get("global"), dict) else {}
        cands = [(k_, v_) for k_, v_ in list(SJ.items()) + list(G_.items()) if _isnum(v_)]
        pref = [c_ for c_ in cands if any(w_ in c_[0].lower() for w_ in ("overall", "global", "mean_abs"))]
        pick = (pref or cands or [None])[0]
        if pick:
            imp = pd.DataFrame({"feature": list(pick[1].keys()), "value": [float(v_) for v_ in pick[1].values()]})
            imp = imp.sort_values("value", ascending=False).reset_index(drop=True)
            gl, gr = st.columns([3, 2])
            with gl:
                st.altair_chart(
                    ui.bd(alt.Chart(imp).mark_bar(cornerRadiusEnd=3, color=ui.TEAL).encode(
                        y=alt.Y("feature:N", sort=list(imp.feature), title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                        x=alt.X("value:Q", title="Trung bình |SHAP|, trung bình đều các lớp"),
                        tooltip=["feature", alt.Tooltip("value:Q", format=".4f")]).properties(height=max(220, 26 * len(imp)))),
                    width="stretch")
            with gr:
                st.dataframe(imp.rename(columns={"feature": "Đặc trưng", "value": "Trung bình |SHAP|"})
                             .style.format({"Trung bình |SHAP|": "{:.4f}"}, **ui.VN), hide_index=True, width="stretch")
            if G_.get("n_samples"):
                st.caption(f"Tính trên {ui.so(int(G_['n_samples'])):,} mẫu của test cũ (tối đa {G_.get('per_class_n', 500)} mẫu "
                           f"mỗi lớp, seed {SJ.get('seed', 42)}), mô hình {SJ.get('model', main)} bản thăm dò.")
        PC_ = G_.get("per_class") if isinstance(G_.get("per_class"), dict) else {}
        PC_ = {str(c_): v_ for c_, v_ in PC_.items() if _isnum(v_)}
        if PC_:
            ui.section("Theo từng lớp", "Trung bình |SHAP| của đầu ra lớp đó, tính trên các mẫu có nhãn thật là lớp đó "
                       "(cùng tệp kết quả, không tính lại).")
            # 29/11: biểu đồ hiện đủ tên 10 đặc trưng (không ẩn xen kẽ); bảng bên phải là lớp đang chọn; bảng 8 lớp để rộng hết
            # khung bên dưới cho khỏi cắt chữ.
            lop_ = st.selectbox("Lớp", list(PC_.keys()), key="shap_theo_lop")
            d_ = pd.DataFrame({"feature": list(PC_[lop_].keys()), "value": [float(x_) for x_ in PC_[lop_].values()]})
            d_ = d_.sort_values("value", ascending=False).reset_index(drop=True)
            d10_ = d_.head(10)
            pl, pr_ = st.columns([3, 2])
            with pl:
                st.altair_chart(
                    ui.bd(alt.Chart(d10_).mark_bar(cornerRadiusEnd=3, color=ui.BLUE).encode(
                        y=alt.Y("feature:N", sort=list(d10_.feature), title=None,
                                axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                        x=alt.X("value:Q", title=f"Trung bình |SHAP| cho lớp {lop_}", axis=alt.Axis(tickCount=6)),
                        tooltip=["feature", alt.Tooltip("value:Q", format=".4f")]).properties(height=max(260, 30 * len(d10_)))),
                    width="stretch")
            with pr_:
                st.dataframe(d_.rename(columns={"feature": "Đặc trưng", "value": f"Trung bình |SHAP| ({lop_})"})
                             .style.format({f"Trung bình |SHAP| ({lop_})": "{:.4f}"}, **ui.VN), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame([{"Lớp": c_, "5 đặc trưng ảnh hưởng nhiều nhất (trung bình |SHAP|)": "; ".join(
                f"{f_} ({ui.so(float(v_)):.2f})" for f_, v_ in sorted(PC_[c_].items(), key=lambda z_: -float(z_[1]))[:5])}
                for c_ in PC_]), hide_index=True, width="stretch",
                column_config={"Lớp": st.column_config.TextColumn("Lớp", width="small")})
        byc = next(((k_, v_) for k_, v_ in SJ.items()
                    if isinstance(v_, dict) and v_ and all(isinstance(x_, list) for x_ in v_.values())), None)
        if byc:
            try:
                rows_c = []
                for cls_, lst_ in byc[1].items():
                    txt = "; ".join(f"{a_[0]} ({ui.so(float(a_[1])):.3f})" if isinstance(a_, (list, tuple)) and len(a_) == 2 else str(a_)
                                    for a_ in lst_)
                    rows_c.append({"Lớp": cls_, "Đặc trưng ảnh hưởng nhiều nhất": txt})
                ui.section("Theo từng lớp", "Các đặc trưng ảnh hưởng nhiều nhất tới việc mô hình nhận ra từng lớp.")
                st.dataframe(pd.DataFrame(rows_c), hide_index=True)
            except Exception:
                pass
        if os.path.exists(shap_png) and not pick:   # 28/11: chỉ khi không đọc được số; ảnh cũ nền trắng
            with st.expander("Hình SHAP đã lưu (shap_global_hgb.png)", expanded=True):
                st.image(shap_png)
        ui.note("SHAP toàn cục cho biết mô hình dùng đặc trưng nào nhiều nhất trên mẫu đã tính. Đó không phải nguyên nhân thật "
                "của tấn công và không thay cho giải thích từng cảnh báo.")

# ---------------- Mất cân bằng lớp (góp ý 1) ----------------
if os.path.exists(b4_path):
    with tabs[tab_names.index("Mất cân bằng lớp")]:
        B4 = json.load(open(b4_path, encoding="utf-8"))
        ui.section("Kỹ thuật xử lý mất cân bằng lớp (validation)",
                   "Mọi ứng viên huấn luyện trên train, đánh giá trên validation. Mô hình chính chọn theo quy tắc: "
                   "nhẹ nhất trong phạm vi 0,005 Macro-F1 so với ứng viên tốt nhất. Test không tham gia lựa chọn.")
        rows_b = []
        for r in B4["rows"]:
            rc = r.get("per_class_recall", {})
            rows_b.append({"Ứng viên": r["name"] + (" (chính)" if r["name"] == B4["main_model"] else ""),
                           "Kỹ thuật": r.get("ky_thuat_mat_can_bang", ""), "Macro-F1": r["macro_f1"],
                           "FAR (%)": r["false_alarm_rate"] * 100,
                           "Recall BruteForce (%)": rc.get("BruteForce", float("nan")) * 100,
                           "Recall Web (%)": rc.get("Web", float("nan")) * 100,
                           "DoS→DDoS (%)": r.get("dos_thanh_ddos", float("nan")) * 100, "Dung lượng (MB)": r["size_mb"]})
        bdf = pd.DataFrame(rows_b).set_index("Ứng viên")
        st.dataframe(bdf.style.format({"Macro-F1": "{:.4f}", "FAR (%)": "{:.2f}", "Recall BruteForce (%)": "{:.1f}",
                                       "Recall Web (%)": "{:.1f}", "DoS→DDoS (%)": "{:.1f}", "Dung lượng (MB)": "{:,.1f}"}, **ui.VN))
        ui.note(f"SMOTE chỉ áp dụng trên train: lớp dưới {ui.so(B4.get('smote_muc', 20000)):,} dòng được bổ sung mẫu tổng hợp tới "
                f"{ui.so(B4.get('smote_muc', 20000)):,}; validation và test giữ nguyên. Trọng số lớp và SMOTE thử trên cấu hình "
                f"{B4.get('cau_hinh_co_so_giai_doan_2', '?')} (HGB tốt nhất ở giai đoạn 1).")
        if os.path.exists(mlp_path):
            FL = json.load(open(mlp_path, encoding="utf-8")).get("focal_loss", {})
            if FL:
                ui.section("Focal Loss trên MLP (validation)",
                           "HGB của scikit-learn không đổi được hàm mất mát, nên Focal Loss thử trên MLP cùng cài đặt với cross-entropy.")
                st.dataframe(pd.DataFrame([{"Biến thể": k, "gamma": v["gamma"], "alpha": v["alpha"] or "không",
                                            "Macro-F1": v["macro_f1"], "FAR (%)": v["far"] * 100,
                                            "Recall BruteForce (%)": v["per_class_recall"]["BruteForce"] * 100,
                                            "Recall Web (%)": v["per_class_recall"]["Web"] * 100,
                                            "DoS→DDoS (%)": v["dos_thanh_ddos"] * 100} for k, v in FL.items()]).set_index("Biến thể")
                             .style.format({"Macro-F1": "{:.4f}", "FAR (%)": "{:.2f}", "Recall BruteForce (%)": "{:.1f}",
                                            "Recall Web (%)": "{:.1f}", "DoS→DDoS (%)": "{:.1f}"}, **ui.VN))
        ui.note("DoS và DDoS khác nhau ở số máy tấn công, thông tin không có trong đặc trưng của một cửa sổ gói tin; "
                "phần nhầm giữa hai lớp ở các vector mâu thuẫn không kỹ thuật cân bằng nào tách được.", "warn")
        if os.path.exists(b17_path):
            B17 = json.load(open(b17_path, encoding="utf-8"))
            ui.section("Thêm dữ liệu lớp hiếm: đường cong học (validation)",
                       "b2 chỉ lấy mẫu 10% số vector mỗi lớp. Thêm 0%, 25%, 50%, 100% kho vector BruteForce/Web chưa dùng "
                       f"({', '.join(f'{c} {ui.so(n):,}' for c, n in B17['kho_lop_hiem'].items())} vector, không trùng mọi tập đã dùng) vào train, "
                       "huấn luyện lại đúng công thức mô hình chính, đánh giá trên validation. Quy tắc kết luận ghi trước khi chạy.")
            dc = pd.DataFrame([{"Thêm kho (%)": r["phan_kho"] * 100, "Train BruteForce": r["so_dong_train_lop_hiem"]["BruteForce"],
                                "Train Web": r["so_dong_train_lop_hiem"]["Web"],
                                "Recall BruteForce (%)": r["per_class"]["BruteForce"]["recall"] * 100,
                                "Recall Web (%)": r["per_class"]["Web"]["recall"] * 100, "F1 BruteForce": r["per_class"]["BruteForce"]["f1"],
                                "F1 Web": r["per_class"]["Web"]["f1"], "Macro-F1": r["macro_f1"], "FAR (%)": r["false_alarm_rate"] * 100}
                               for r in B17["duong_cong_hoc"]]).set_index("Thêm kho (%)")
            c1, c2 = st.columns([2.4, 1])
            with c1:
                st.dataframe(dc.style.format({"Train BruteForce": "{:,}", "Train Web": "{:,}", "Recall BruteForce (%)": "{:.1f}",
                                              "Recall Web (%)": "{:.1f}", "F1 BruteForce": "{:.4f}", "F1 Web": "{:.4f}",
                                              "Macro-F1": "{:.4f}", "FAR (%)": "{:.2f}"}, **ui.VN))
            with c2:
                ve = pd.concat([pd.DataFrame({"Số dòng train": dc["Train BruteForce"], "Recall (%)": dc["Recall BruteForce (%)"], "Lớp": "BruteForce"}),
                                pd.DataFrame({"Số dòng train": dc["Train Web"], "Recall (%)": dc["Recall Web (%)"], "Lớp": "Web"})])
                st.altair_chart(ui.bd(alt.Chart(ve).mark_line(point=True).encode(
                    x=alt.X("Số dòng train:Q", scale=alt.Scale(type="log")), y=alt.Y("Recall (%):Q", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("Lớp:N", scale=alt.Scale(range=[ui.WARN, ui.TEAL])),
                    tooltip=["Lớp", alt.Tooltip("Số dòng train:Q", format=","), alt.Tooltip("Recall (%):Q", format=".1f")]
                ).properties(height=230)), width="stretch")
            for c, v in B17["ket_luan_duong_cong"].items():
                bb = v["delta_f1_bootstrap"]
                f1_khong_tang = v["tang"] > 0 and not bb["ci95"][0] > 0
                ui.note(f"{c}: recall validation {ui.so(v['recall_0'] * 100):.1f}% → {ui.so(v['recall_100'] * 100):.1f}% khi thêm toàn bộ kho "
                        f"(CI 95% hai đầu {'không chồng' if v['ci_khong_chong'] else 'chồng'} nhau); F1 {ui.so(v['f1_0']):.4f} → {ui.so(v['f1_100']):.4f} "
                        f"(ΔF1 {ui.so(bb['delta']):+.4f}, CI 95% [{ui.so(bb['ci95'][0]):+.4f}; {ui.so(bb['ci95'][1]):+.4f}]). Theo quy tắc đặt trước: {v['ket_luan']}."
                        + ((" Nhưng F1 " + ("giảm có ý nghĩa" if bb["ci95"][1] < 0 else "không tăng có ý nghĩa")
                            + ": recall tăng đổi lấy precision giảm (trọng số lớp tăng theo số dòng nên mô hình nghiêng về lớp này), "
                              "không phải tách lớp tốt hơn. Giới hạn chính nằm ở đặc trưng.") if f1_khong_tang else ""),
                        "warn" if f1_khong_tang or "thiếu dữ liệu" not in v["ket_luan"] else "ok")
            st.caption("Các mô hình của đường cong học chỉ để chẩn đoán, không thay mô hình chính.")

# ---------------- Thử bỏ đặc trưng (đặt cạnh SHAP toàn cục) ----------------
if has_shap and os.path.exists(b17_path):
    with tabs[tab_names.index("SHAP toàn cục")]:
        B17 = json.load(open(b17_path, encoding="utf-8"))
        ui.section("Thử bỏ đặc trưng phụ thuộc môi trường ghi (validation)",
                   "Nhịp gói (inter_arrival_time) và TTL phụ thuộc cấu hình công cụ, hệ điều hành và tải mạng lúc ghi. Huấn luyện lại "
                   "đúng công thức nhưng bỏ từng đặc trưng; dấu * là thay đổi có ý nghĩa thống kê (CI 95% paired bootstrap không chứa 0).")
        BSB = B17["bootstrap_bo_dac_trung"]
        hang = [{"Biến thể": "Đủ 18 đặc trưng (mô hình chính)", "Macro-F1": f"{ui.so(B17['mo_hinh_day_du_val']['macro_f1']):.4f}",
                 **{f"F1 {c}": f"{ui.so(B17['mo_hinh_day_du_val']['per_class'][c]['f1']):.4f}" for c in classes}}]
        for b in B17["bo_dac_trung"]:
            if "bo_qua" in b:
                continue
            t = b["ten"]

            def sig(k, t=t):
                return "*" if (BSB[t][k]["ci95"][1] < 0 or BSB[t][k]["ci95"][0] > 0) else ""

            hang.append({"Biến thể": f"Bỏ {b['dac_trung_bo']}",
                         "Macro-F1": f"{ui.so(BSB[t]['macro_f1']['gia_tri']):.4f} ({ui.so(BSB[t]['macro_f1']['delta']):+.4f}{sig('macro_f1')})",
                         **{f"F1 {c}": f"{ui.so(BSB[t][f'f1_{c}']['gia_tri']):.4f} ({ui.so(BSB[t][f'f1_{c}']['delta']):+.4f}{sig(f'f1_{c}')})" for c in classes}})
        st.dataframe(pd.DataFrame(hang).set_index("Biến thể"))
        for t, kl in B17["ket_luan_bo_dac_trung"].items():
            ui.note(f"{t.replace('bo_', 'Bỏ ')}: F1 giảm có ý nghĩa ở {', '.join(kl['lop_giam_co_y_nghia']) or 'không lớp nào'}. "
                    "Với lớp chỉ có một lần bắt gói (BruteForce, Web, Recon), dữ liệu hiện có không phân biệt được mô hình học hành vi "
                    "tấn công hay đặc điểm của buổi ghi.", "warn" if kl["lop_giam_co_y_nghia"] else "info")

# ---------------- Điểm vận hành: tỷ lệ nền, ngưỡng, mức sự cố ----------------
if "Điểm vận hành" in tab_names:
    with tabs[tab_names.index("Điểm vận hành")]:
        B15 = json.load(open(b15_path, encoding="utf-8"))
        X2 = json.load(open(xn2_path, encoding="utf-8"))
        DV, K2, N2 = B15["diem_van_hanh"], X2["ket_qua"], X2["ty_le_nen"]

        def p_at(bang, pi=0.01):
            return next(b["precision"] for b in bang if abs(b["ty_le_tan_cong"] - pi) < 1e-12)

        t1 = B15["ty_le_nen"]["test_v2_argmax"]
        ui.note(f"Test cũ có {ui.so(B15['ty_le_tan_cong_test_v2'] * 100):.1f}% dòng tấn công nên phần lớn cảnh báo là đúng. Ở mạng thật tấn công "
                "chiếm phần nhỏ, nên phần cảnh báo đúng (precision) phụ thuộc mạnh vào tỷ lệ nền. Ngưỡng báo động trên điểm 1 − P(Benign) "
                f"được chọn trên validation và đánh giá một lần trên tập xác nhận 2 ({ui.so(X2['so_dong']):,} dòng từ vector chưa từng dùng). "
                "Mô hình không đổi.", "warn")
        o1 = K2.get("far_1")
        ui.strip([("Cảnh báo đúng khi 1% là tấn công", f"{ui.so(p_at(t1['bang']) * 100):.1f}%", "test cũ (chia theo dòng), quy tắc mặc định", "alert")]
                 + ([("Cùng tỷ lệ, ngưỡng FAR ≤ 1%", f"{ui.so(p_at(N2['far_1']['bang']) * 100):.1f}%", "tập xác nhận 2", "ok"),
                     ("FAR của ngưỡng 1%", f"{ui.so(o1['false_alarm_rate'] * 100):.2f}%", "tập xác nhận 2", ""),
                     ("Phát hiện của ngưỡng 1%", f"{ui.so(o1['detection_rate'] * 100):.2f}%", "tập xác nhận 2", "")] if o1 else [])
                 + [("Luồng Benign ở mức ≥ nghi ngờ", f"{B15['su_co_benign']['argmax']['ty_le_thoi_gian_nghi_ngo_tro_len'] * 100:.0f}%",
                     "quy tắc mặc định của demo", "warn")])
        ui.section("Phần cảnh báo đúng theo tỷ lệ tấn công trong lưu lượng",
                   "precision = π·phát hiện / (π·phát hiện + (1 − π)·FAR), áp cho FAR và tỷ lệ phát hiện đã đo.")
        cot = {"Test cũ, mặc định": t1["bang"], "Xác nhận 2, mặc định": N2["argmax"]["bang"]}
        for k in ("far_1", "far_5"):
            if k in N2:
                cot[f"Xác nhận 2, {N2[k]['nhan'][0].lower() + N2[k]['nhan'][1:]}"] = N2[k]["bang"]
        st.dataframe(pd.DataFrame({"Tấn công chiếm (%)": [b["ty_le_tan_cong"] * 100 for b in t1["bang"]],
                                   **{k: [b["precision"] * 100 for b in v] for k, v in cot.items()}}).set_index("Tấn công chiếm (%)")
                     .style.format("{:.1f}", **ui.VN).format_index("{:g}", **ui.VN))
        ui.section("Điểm vận hành", "Ngưỡng chọn trên validation; các cột 'xác nhận 2' là đánh giá một lần trên dữ liệu chưa từng dùng.")
        dv = pd.DataFrame([{"Điểm vận hành": DV[k]["nhan"],
                            "Ngưỡng": "–" if DV[k]["nguong"] is None else f"{ui.so(DV[k]['nguong']):.4f}",
                            "FAR val (%)": DV[k]["false_alarm_rate"] * 100,
                            "Phát hiện val (%)": DV[k]["detection_rate"] * 100, "FAR xác nhận 2 (%)": K2[k]["false_alarm_rate"] * 100,
                            "Phát hiện xác nhận 2 (%)": K2[k]["detection_rate"] * 100, "Macro-F1 xác nhận 2": K2[k]["macro_f1"],
                            "Recall Recon (%)": K2[k]["per_class"]["Recon"]["recall"] * 100,
                            "Recall Web (%)": K2[k]["per_class"]["Web"]["recall"] * 100,
                            "Recall BruteForce (%)": K2[k]["per_class"]["BruteForce"]["recall"] * 100,
                            "Cảnh báo đúng khi 1% tấn công (%)": p_at(N2[k]["bang"]) * 100} for k in DV]).set_index("Điểm vận hành")
        st.dataframe(dv.style.format({"FAR val (%)": "{:.2f}",
                                      "Phát hiện val (%)": "{:.2f}", "FAR xác nhận 2 (%)": "{:.2f}", "Phát hiện xác nhận 2 (%)": "{:.2f}",
                                      "Macro-F1 xác nhận 2": "{:.4f}", "Recall Recon (%)": "{:.1f}", "Recall Web (%)": "{:.1f}",
                                      "Recall BruteForce (%)": "{:.1f}", "Cảnh báo đúng khi 1% tấn công (%)": "{:.1f}"}, na_rep="–", **ui.VN))
        c1, c2 = st.columns([1.2, 1])
        with c1:
            roc = pd.DataFrame({"FAR": B15["roc_val"]["far"], "Phát hiện": B15["roc_val"]["det"]})
            roc = roc[roc["FAR"] >= 1e-3]
            diem = pd.DataFrame([{"FAR": max(DV[k]["false_alarm_rate"], 1e-3), "Phát hiện": DV[k]["detection_rate"], "Điểm": DV[k]["nhan"]}
                                 for k in DV])
            st.altair_chart(ui.bd((alt.Chart(roc).mark_line(color=ui.TEAL).encode(
                x=alt.X("FAR:Q", scale=alt.Scale(type="log", domain=[1e-3, 1]), title="FAR (thang log, validation)"),
                y=alt.Y("Phát hiện:Q", scale=alt.Scale(domain=[0.8, 1]), title="Tỷ lệ phát hiện"))
                + alt.Chart(diem).mark_point(filled=True, size=70, color=ui.WARN).encode(
                    x="FAR:Q", y="Phát hiện:Q", tooltip=["Điểm", alt.Tooltip("FAR:Q", format=".2%"), alt.Tooltip("Phát hiện:Q", format=".2%")])
            ).properties(height=260, title=f"Đường ROC tấn công/Benign trên validation (AUC {ui.so(B15['roc_auc_val']):.4f})")), width="stretch")
        with c2:
            sc = B15["su_co_benign"]
            st.markdown(ui.panel_head("Mức sự cố trên luồng chỉ gồm Benign",
                                      f"Quy tắc demo: {B15['quy_tac_muc_de_doa']['cua_so']} dòng gần nhất; dòng xếp ngẫu nhiên"),
                        unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{"Điểm vận hành": DV[k]["nhan"], "Ở mức ≥ nghi ngờ (%)": sc[k]["ty_le_thoi_gian_nghi_ngo_tro_len"] * 100,
                                        "Ở mức tấn công (%)": sc[k]["ty_le_thoi_gian_tan_cong"] * 100,
                                        "Bật 'tấn công'/giờ (10 dòng/s)": sc[k]["lan_bat_tan_cong_moi_gio_10_dong_s"]} for k in DV])
                         .set_index("Điểm vận hành").style.format("{:.1f}", **ui.VN))
        LT = B15["leo_thang"]
        ui.section("Thời gian leo thang khi một loạt tấn công bắt đầu",
                   f"{LT['dem_truoc']} dòng Benign rồi {LT['dai_loat']} dòng của một lớp tấn công ({LT['so_loat']} loạt mỗi lớp). Ô ghi trung vị "
                   "số dòng tấn công tới khi mức đe dọa lên 'tấn công' (ở 10 dòng/s, 10 dòng là 1 giây) và tỷ lệ loạt đạt mức đó.")
        st.dataframe(pd.DataFrame([{"Lớp": c, **{DV[k]["nhan"]: (f"{LT['theo_diem_van_hanh'][k][c]['trung_vi_so_dong']:.0f}"
                                                               if LT["theo_diem_van_hanh"][k][c]["trung_vi_so_dong"] else "–")
                                                              + f" ({LT['theo_diem_van_hanh'][k][c]['ty_le_dat_tan_cong_trong_loat'] * 100:.0f}%)"
                                                  for k in DV}} for c in classes if c != "Benign"]).set_index("Lớp"))
        st.caption("Chi tiết và các yếu tố đe dọa tính hợp lệ: BAO_CAO_DANH_GIA_BO_SUNG.md (trang Kiểm chứng số liệu, tab Báo cáo).")


# [NHOM1_CAU_HINH_THUC_NGHIEM]
with tabs[tab_names.index("Cấu hình thực nghiệm")]:
    ui.section(
        "Cấu hình thực nghiệm và siêu tham số mô hình",
        "Siêu tham số đọc từ các tệp mô hình (.joblib) trên máy nhóm bằng get_params(); số vòng dừng là thuộc tính "
        "n_iter_ của mô hình. Không chép tay. Tệp RandomForest (1,8 GB) không đưa lên web, chỉ đưa bảng tham số.",
    )
    _cfg_p2 = os.path.join(os.path.dirname(os.path.dirname(__file__)), "du_lieu", "cau_hinh_thuc_nghiem.json")
    if os.path.exists(_cfg_p2):
        _CFG = json.load(open(_cfg_p2, encoding="utf-8"))
        _ds = _CFG["dataset"]
        _te = _CFG["tree_explainer"]
        c1_, c2_ = st.columns(2)
        with c1_:
            # 07/12 (lần 12): ghi nguồn gốc bộ dữ liệu, không chỉ tên
            st.markdown(f"**Nguồn dữ liệu:** `{_ds['name']}`" + (f" ({_ds['nguon']})" if _ds.get("nguon") else ""))
            if _ds.get("mo_ta_goc"):
                st.caption(_ds["mo_ta_goc"])
            st.caption(f"Chuyên đề dùng {_ds['n_features']} đặc trưng gói/luồng đã chọn và {_ds['n_classes']} lớp: "
                       + ", ".join(_ds["classes"]) + ".")
        with c2_:
            st.markdown(f"**Cấu hình giải thích:** `{_te['method']}`")
            st.caption(f"Đầu ra: {_te['model_output']}. Chế độ: {_te['feature_perturbation']}.")

        # 07/12 (lần 12): cột siêu tham số dài làm bảng rộng hơn khung (phải kéo ngang, chữ bị cắt), nên bảng chỉ giữ
        # 4 cột ngắn; siêu tham số ghi thành danh sách tự xuống dòng; toàn bộ get_params() xem trong ô mở rộng.
        st.markdown("**Các mô hình**")
        _mdf = pd.DataFrame(_CFG["models"])
        _cot_ngan = [c_ for c_ in ["Mô hình", "Vai trò", "Thuật toán", "Kích thước (MB)"] if c_ in _mdf.columns]
        st.dataframe(
            _mdf[_cot_ngan].style.format({"Kích thước (MB)": lambda x_: f"{ui.so(x_):.2f}"}),
            hide_index=True, width="stretch",
        )
        _cot_ts = next((c_ for c_ in _mdf.columns if str(c_).startswith("Siêu tham số")), None)
        if _cot_ts is not None:
            st.markdown("**Siêu tham số chính** (đọc từ tệp mô hình)")
            st.markdown("\n".join(f"- **{r_['Mô hình']}:** {r_[_cot_ts]}" for r_ in _CFG["models"]))
        _day_du = _CFG.get("params_day_du") or {}
        if _day_du:
            with st.expander("Xem toàn bộ tham số của từng mô hình (get_params)"):
                _chon = st.selectbox("Mô hình", list(_day_du), key="cfg_mo_hinh")
                st.table(pd.DataFrame(sorted(_day_du[_chon].items()), columns=["Tham số", "Giá trị"]).set_index("Tham số"))

        st.markdown("**Các cặp đặc trưng tương quan mạnh trong 18 đặc trưng đầu vào (|r| ≥ 0,65 theo Spearman hoặc Pearson)**")
        st.caption(_CFG.get("corr_note", ""))
        _cdf2 = pd.DataFrame(_CFG["high_corr_pairs"])
        if not _cdf2.empty:
            st.dataframe(
                _cdf2.style.format({"Spearman": lambda x_: f"{ui.so(x_):+.4f}", "Pearson": lambda x_: f"{ui.so(x_):+.4f}"}),
                hide_index=True, width="stretch",
            )
    else:
        ui.note("Chưa tìm thấy tệp du_lieu/cau_hinh_thuc_nghiem.json.", "warn")
