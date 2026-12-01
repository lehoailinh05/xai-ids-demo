"""Kiểm chứng số liệu: kiểm tra độc lập (tính lại mọi con số), điểm kiểm tiêu chí (i) và góp ý giảng viên, dữ liệu,
dòng thời gian quyết định, báo cáo. Đọc các file do code_pipeline_v2 sinh ra trong thư mục dữ liệu."""
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

import ui_common as ui

ui.inject_css()
KD, KI, KG = ui.doc_json("KIEM_TRA_DOC_LAP.json"), ui.doc_json("kiem_tra_tieu_chi_i.json"), ui.doc_json("kiem_tra_gop_y.json")
B1, B2 = ui.doc_json("b1_nguon_du_lieu.json"), ui.doc_json("b2_bao_cao_du_lieu.json")
TR, XN = ui.doc_json("test_results.json") or {}, ui.doc_json("xac_nhan_results.json")
KB, XN2, B18 = ui.doc_json("kiem_tra_bo_sung.json"), ui.doc_json("xac_nhan_2_results.json"), ui.doc_json("b18_giao_thuc_ngay_tho.json")

ui.header("Kiểm chứng số liệu và dữ liệu",
          "Bằng chứng cho mọi con số trong demo và báo cáo: tính lại độc lập, bảng điểm kiểm, nguồn dữ liệu, "
          "trình tự quyết định. Đọc từ các file kết quả của pipeline v2.",
          [("Dữ liệu gốc", f"SHA-256 {B1['sha256'][:12]}…" if B1 else "–"), ("Mô hình", ui.MAIN)])
if not any([KD, KI, KG, B2]):
    ui.note("Thư mục dữ liệu này chưa có kết quả kiểm chứng. Chạy pipeline v2 (chay_pipeline_v2.bat) và kiem_tra_so_lieu.bat, "
            "rồi mở demo bằng chay_ung_dung_v2.bat.", "warn")
    st.stop()


def dem(d, dat="ĐẠT"):
    if not d:
        return "–", "", ""
    n = len(d.get("checks", []))
    ok = sum(c["ket_qua"] == dat for c in d.get("checks", []))
    return f"{ok}/{n}", "ok" if ok == n else "warn", f"{n - ok} điểm chưa đạt" if ok < n else "tất cả đạt"


ki, kg, kb = dem(KI), dem(KG), dem(KB)
cheo = (KI or {}).get("so_lieu", {}).get("trung_giua_tap_18", {})
ui.strip([
    ("Kiểm tra độc lập", f"{KD['tong'] - KD['lech']}/{KD['tong']}" if KD else "–",
     ("tất cả khớp" if KD and KD["lech"] == 0 else f"{KD['lech']} con số lệch") if KD else "chưa chạy kiem_tra_so_lieu.bat",
     ("big ok" if KD["lech"] == 0 else "big alert") if KD else "big warn"),
    ("Tiêu chí (i)", ki[0], ki[2], ki[1]),
    ("Góp ý giảng viên", kg[0], kg[2], kg[1]),
    ("Đánh giá bổ sung", kb[0], kb[2] or "chưa chạy b15–b19", kb[1]),
    ("Trùng giữa các tập", f"{sum(cheo.values())}" if cheo else "–", "vector 18 đặc trưng", "ok" if cheo and not sum(cheo.values()) else ""),
    ("Test cũ", "đã mở nhiều lần", f"Macro-F1 {TR['models'][ui.MAIN]['macro_f1']:.4f}" if TR.get("models") else "", ""),
    ("Tập xác nhận", f"{XN['ket_qua'][ui.MAIN]['macro_f1']:.4f}" if XN else "–", f"Macro-F1 · {XN['so_dong']:,} dòng" if XN else "", ""),
    ("Tập xác nhận 2", f"{XN2['ket_qua']['argmax']['macro_f1']:.4f}" if XN2 else "–",
     f"Macro-F1 · {XN2['so_dong']:,} dòng" if XN2 else "", ""),
])

TEN_TAB = ["Kiểm tra độc lập", "Tiêu chí (i)", "Góp ý giảng viên", "Đánh giá bổ sung", "Dữ liệu", "Dòng thời gian quyết định", "Báo cáo"]
tabs = dict(zip(TEN_TAB, st.tabs(TEN_TAB)))

with tabs["Kiểm tra độc lập"]:
    if not KD:
        ui.note("Chưa có KIEM_TRA_DOC_LAP.json. Chạy kiem_tra_so_lieu.bat (khoảng 20 phút).", "warn")
    else:
        ui.note("Script code_pipeline_v2/kiem_tra_doc_lap.py không dùng code của pipeline: tính lại bằng sklearn, so trùng bằng chuỗi byte "
                "của từng dòng, viết lại bootstrap với seed khác, dự đoán lại các dòng trong nhật ký gateway và chạy các trang demo để đọc "
                "số đang hiển thị. Mỗi dòng dưới đây là một con số: giá trị báo cáo/hiển thị so với giá trị tính lại.")
        TEN = {"A": "Toàn vẹn dữ liệu", "B": "Test cũ", "C": "Validation và quy tắc chọn", "D": "Tập xác nhận",
               "E": "Bootstrap viết lại", "F": "DoS-vs-DDoS", "G": "SHAP", "H": "Gateway", "I": "Số liệu demo hiển thị", "J": "Báo cáo",
               "K": "Đánh giá bổ sung"}
        df = pd.DataFrame([{"Nhóm": TEN.get(k["nhom"], k["nhom"]), "Con số": k["muc"], "Báo cáo / hiển thị": str(k["bao_cao"]),
                            "Tính lại": str(k["tinh_lai"]), "Kết quả": "KHỚP" if k["khop"] else "LỆCH"} for k in KD["ket_qua"]])
        a, b = st.columns([1.3, 1])
        with a:
            nhom = st.multiselect("Lọc theo nhóm", list(dict.fromkeys(df["Nhóm"])), placeholder="Tất cả các nhóm")
        with b:
            st.write("")
            chi_lech = st.checkbox("Chỉ hiện con số LỆCH")
        v = df[df["Nhóm"].isin(nhom)] if nhom else df
        v = v[v["Kết quả"] == "LỆCH"] if chi_lech else v
        tk = df.groupby("Nhóm", sort=False)["Kết quả"].apply(lambda s: (s == "KHỚP").sum()).reset_index(name="khop")
        tk["tong"] = df.groupby("Nhóm", sort=False).size().to_numpy()
        st.altair_chart(alt.Chart(tk).mark_bar(cornerRadiusEnd=3, color=ui.OK).encode(
            y=alt.Y("Nhóm:N", sort=None, title=None), x=alt.X("khop:Q", title="Số con số khớp"),
            tooltip=["Nhóm", alt.Tooltip("khop:Q", title="Khớp"), alt.Tooltip("tong:Q", title="Tổng")]).properties(height=34 * len(tk)),
            width="stretch")
        st.dataframe(v, hide_index=True, width="stretch", height=420)

for tab, d, ten in ((tabs["Tiêu chí (i)"], KI, "tiêu chí (i)"), (tabs["Góp ý giảng viên"], KG, "góp ý giảng viên"),
                    (tabs["Đánh giá bổ sung"], KB, "đánh giá bổ sung")):
    with tab:
        if not d:
            ui.note(f"Chưa có bảng điểm kiểm {ten}.", "warn")
            continue
        st.dataframe(pd.DataFrame([{"Mã": c["id"], "Điểm kiểm": c["noi_dung"], "Kết quả": c["ket_qua"], "Chi tiết": c["chi_tiet"]}
                                   for c in d["checks"]]), hide_index=True, width="stretch", height=520,
                     column_config={"Điểm kiểm": st.column_config.TextColumn(width="large"),
                                    "Chi tiết": st.column_config.TextColumn(width="large")})

with tabs["Đánh giá bổ sung"]:
    if B18 and XN2:
        ui.section("So sánh giao thức đánh giá trên cùng file gốc",
                   "Giao thức ngây thơ (chia ngẫu nhiên theo dòng, không khử trùng) hay gặp trong tài liệu, so với giao thức của chuyên đề. "
                   "Cùng công thức mô hình chính.")
        bt = B18["bien_the"]
        hang = [{"Giao thức": f"Ngây thơ, {v['so_dac_trung']} đặc trưng", "Accuracy": v["accuracy"], "Macro-F1": v["macro_f1"],
                 "FAR (%)": v["false_alarm_rate"] * 100} for v in bt.values()]
        hang += [{"Giao thức": "Chuyên đề: test cũ (chia theo dòng) (khử trùng, chia theo vector)", "Accuracy": TR["models"][ui.MAIN]["accuracy"],
                  "Macro-F1": TR["models"][ui.MAIN]["macro_f1"], "FAR (%)": TR["models"][ui.MAIN]["false_alarm_rate"] * 100},
                 {"Giao thức": "Chuyên đề: tập xác nhận 2 (vector chưa dùng)", "Accuracy": XN2["ket_qua"]["argmax"]["accuracy"],
                  "Macro-F1": XN2["ket_qua"]["argmax"]["macro_f1"], "FAR (%)": XN2["ket_qua"]["argmax"]["false_alarm_rate"] * 100}]
        st.dataframe(pd.DataFrame(hang).set_index("Giao thức").style.format({"Accuracy": "{:.4f}", "Macro-F1": "{:.4f}", "FAR (%)": "{:.2f}"}))
        LIT = ui.doc_json("tai_lieu_so_sanh.json") or {}
        rf = next((t["ket_qua_8_lop"]["Random Forest"] for t in LIT.get("tai_lieu", []) if t.get("ma") == "neto2023"), None)
        ui.note(f"Trong giao thức ngây thơ, {B18['ty_le_test_trung_train_18'] * 100:.1f}% dòng test có vector 18 đặc trưng trùng train."
                + (f" Bài báo gốc CICIoT2023 (Neto et al. 2023, Bảng 6) báo accuracy 8 lớp {rf['accuracy']:.4f} nhưng F1 {rf['f1']:.4f} "
                   "cho Random Forest (chia 80/20, không nêu khử trùng)." if rf else "")
                + " Xem BAO_CAO_DANH_GIA_BO_SUNG.md ở tab Báo cáo.")

with tabs["Dữ liệu"]:
    if not (B1 and B2):
        ui.note("Chưa có b1_nguon_du_lieu.json / b2_bao_cao_du_lieu.json.", "warn")
    else:
        info = B1.get("thong_tin_nguon", {})
        st.markdown('<div class="panel">' + ui.panel_head("Nguồn dữ liệu", info.get("kaggle_url", "")) + ui.kv_rows([
            ("Bộ dữ liệu", info.get("ten_bo_du_lieu", "–"), ""), ("File", B1["file"], ""),
            ("SHA-256", B1["sha256"], ""), ("Số dòng gốc", f"{B1['so_dong']:,}", ""),
            ("Số đặc trưng", str(B1["so_dac_trung"]), ""), ("Đặc trưng mô hình dùng", str(len(B2["dac_trung_khu_trung"])), ""),
            ("Đơn vị chia", B2["tham_so"]["don_vi_chia"], ""),
            ("Lấy mẫu / chia / seed", f"{B2['tham_so']['ty_le_lay_mau_moi_lop']:.0%} vector mỗi lớp · 70/15/15 · seed {B2['tham_so']['seed_chia']}", ""),
            ("Dòng trùng bị gộp", f"{B2['tong']['dong_trung_bi_gop']:,}", ""),
            ("Vector mâu thuẫn nhãn", f"{B2['mau_thuan']['so_vector']:,}", "")]) + "</div>", unsafe_allow_html=True)
        tl = B2["theo_lop"]
        bang = pd.DataFrame([{"Lớp": c, "Dòng gốc": v["dong_goc"], "Train": v["train"], "Validation": v["val"], "Test": v["test"]}
                             for c, v in tl.items()])
        dl = bang.melt(id_vars="Lớp", value_vars=["Train", "Validation", "Test"], var_name="Tập", value_name="Số dòng")
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.dataframe(bang, hide_index=True, width="stretch")
        with c2:
            st.altair_chart(alt.Chart(dl).mark_bar().encode(
                y=alt.Y("Lớp:N", title=None), x=alt.X("Số dòng:Q", scale=alt.Scale(type="symlog"), title="Số dòng (thang symlog)"),
                color=alt.Color("Tập:N", scale=alt.Scale(range=[ui.BLUE, ui.WARN, ui.OK])), yOffset="Tập:N",
                tooltip=["Lớp", "Tập", alt.Tooltip("Số dòng:Q", format=",")]).properties(height=320), width="stretch")

with tabs["Dòng thời gian quyết định"]:
    path = ui.p("nhat_ky_quyet_dinh.jsonl")
    if not os.path.exists(path):
        ui.note("Chưa có nhat_ky_quyet_dinh.jsonl.", "warn")
    else:
        with open(path, encoding="utf-8") as f:
            QD = [json.loads(x) for x in f if x.strip()]
        ui.note("Mọi quyết định chọn mô hình (chọn đặc trưng, chọn mô hình, kỹ thuật mất cân bằng) dựa trên train/validation và có "
                "trước lúc mở test. Sau mốc khóa chỉ có ngưỡng vận hành (b15, chọn trên validation, đánh giá một lần trên tập xác nhận 2) "
                "và quy tắc kết luận chẩn đoán (b17, đặt trước khi chạy); mô hình chính không đổi. Chấm đỏ là sự kiện mở tập đánh giá; "
                "chấm xanh lá là mốc khóa cấu hình.")
        items = []
        for q in QD:
            gv = ", ".join(q["gia_tri"]) if isinstance(q["gia_tri"], list) else (q["gia_tri"] if isinstance(q["gia_tri"], str)
                                                                               else json.dumps(q["gia_tri"], ensure_ascii=False))
            cls = "lock" if q["ten"] == "khoa_cau_hinh" else ("ev" if q["loai"] == "su_kien" else "")
            dua = "" if q["loai"] == "su_kien" else (" · dựa trên " + (", ".join(q["dua_tren"]) or "cấu hình cố định trước"))
            items.append(f'<div class="tli {cls}"><div class="tlt">{ui.esc(q["luc"])} · {ui.esc(q["buoc"])}{ui.esc(dua)}</div>'
                         f'<div class="tlh">{ui.esc(q["ten"])}</div><div class="tld">{ui.esc(gv[:160])}</div>'
                         + (f'<div class="tld">{ui.esc(q["chi_tiet"])}</div>' if q.get("chi_tiet") else "") + "</div>")
        st.markdown('<div class="panel"><div class="tl">' + "".join(items) + "</div></div>", unsafe_allow_html=True)

with tabs["Báo cáo"]:
    bc = [f for f in ("BAO_CAO_GOP_Y_GVHD.md", "BAO_CAO_TIEU_CHI_I.md", "BAO_CAO_DANH_GIA_BO_SUNG.md", "KIEM_TRA_DOC_LAP.md")
          if os.path.exists(ui.p(f))]
    if not bc:
        ui.note("Chưa có báo cáo trong thư mục dữ liệu.", "warn")
    else:
        chon = st.selectbox("Báo cáo", bc, format_func=lambda f: {"BAO_CAO_GOP_Y_GVHD.md": "Phản hồi góp ý giảng viên",
                                                                  "BAO_CAO_TIEU_CHI_I.md": "Dữ liệu và tiêu chí (i)",
                                                                  "BAO_CAO_DANH_GIA_BO_SUNG.md": "Đánh giá bổ sung (tỷ lệ nền, lớp hiếm, tính hợp lệ)",
                                                                  "KIEM_TRA_DOC_LAP.md": "Kiểm tra độc lập số liệu"}[f])
        with open(ui.p(chon), encoding="utf-8") as f:
            nd = f.read()
        st.download_button("Tải báo cáo (.md)", nd.encode("utf-8"), file_name=chon)
        with st.container(border=True, height=640):
            st.markdown(nd)
