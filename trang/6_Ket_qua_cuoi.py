"""Kết quả cuối: đánh giá chấm đúng một lần trên tập kiểm thử tách theo tệp nguồn (10/11/2026).
Đọc trực tiếp các tệp do cham_test_theo_file.py ghi ra; không phụ thuộc pipeline v2."""
import hashlib
import json
import os

import pandas as pd
import streamlit as st

import ui_common as ui

TEST_DIR = os.environ.get("XAIIDS_TEST", r"D:\doan\test_moi")
LOCK_DIR = os.environ.get("XAIIDS_LOCK", r"D:\doan\tach_file")


def _tim_tep(p):
    """(gom_demo_len_web) tệp khóa ghi đường dẫn ổ D của máy nhóm; trên web tìm cùng tệp trong LOCK_DIR."""
    if not p or os.path.exists(p):
        return p
    duoi = p.replace("\\", "/").split("/tach_file/")[-1]
    q = os.path.join(LOCK_DIR, *duoi.split("/"))
    return q if os.path.exists(q) else p
LOP = ["Benign", "BruteForce", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web"]


def doc_json(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return None


def vn(x, k=4):
    return "–" if x is None else f"{x:.{k}f}".replace(".", ",")


def pct(x, k=2):
    return "–" if x is None else f"{100 * x:.{k}f}".replace(".", ",") + "%"


def nghin(n):
    return f"{int(n):,}".replace(",", ".")


@st.cache_data(show_spinner=False)
def sha256_tep(path, mtime):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for kh in iter(lambda: f.read(1 << 20), b""):
            h.update(kh)
    return h.hexdigest()


def kiem_ma_bam(path, mong_doi):
    if not mong_doi:
        return "chưa có mã ghi sẵn", "warn", ""
    if not os.path.exists(path):
        return "không thấy tệp", "warn", ""
    got = sha256_tep(path, os.path.getmtime(path))
    return ("KHỚP" if got == mong_doi else "LỆCH"), ("ok" if got == mong_doi else "alert"), got


ui.inject_css()
R = doc_json(os.path.join(TEST_DIR, "test_results_theo_file.json"))
LOCK = doc_json(os.path.join(LOCK_DIR, "config_lock.json")) or {}
ui.header("Kết quả cuối: test tách theo tệp",
          "Đánh giá cuối chấm đúng một lần sau khi khóa cấu hình. Đọc từ các tệp kết quả của script chấm điểm; "
          "số trên các trang khác (kiểm định, test cũ chia theo dòng) là số thăm dò.",
          [("Chấm lúc", (R or {}).get("created", "–").replace("T", " ")),
           ("Test", f"{nghin((R or {}).get('test_rows', 0))} dòng · {sum(((R or {}).get('files_per_class') or {}).values())} tệp"),
           ("Mô hình chính", "HGB_B")])
if not R:
    ui.note(f"Chưa thấy test_results_theo_file.json trong {TEST_DIR}. Đặt biến môi trường XAIIDS_TEST trỏ tới thư mục test_moi "
            "(mặc định D:\\doan\\test_moi) rồi mở lại trang.", "warn")
    st.stop()

H, C, PA = R["models"]["HGB_B"], R["models"]["cw_sqrt"], R["paired_cw_sqrt_minus_HGB_B"]
oh, oc = H["overall"], C["overall"]
ui.strip([
    ("Macro-F1 (HGB_B)", vn(oh["macro_f1"]["value"]), f"95%: {vn(oh['macro_f1']['lo'])}–{vn(oh['macro_f1']['hi'])}", "warn"),
    ("Macro-F1 có trọng số", vn(oh["macro_f1_w"]["value"]), "quy về tỷ lệ lớp của dữ liệu sạch", ""),
    ("Cảnh báo giả (FAR)", pct(oh["far"]["value"]), "đo trên 1 tệp Benign", "alert"),
    ("Phát hiện tấn công", pct(oh["det"]["value"]), "gộp bảy lớp tấn công", "ok"),
    ("DoS bị nhầm thành DDoS", pct(oh["dos_ddos"]["value"]), "8 tệp DoS", "alert"),
    ("Macro-F1 (cw_sqrt)", vn(oc["macro_f1"]["value"]), f"chênh {PA['macro_f1']['diff']:+.4f}".replace(".", ","), "info"),
])
ui.note("HGB_B là mô hình chính (khóa trước khi rút test). cw_sqrt là ứng viên cho lớp Web, được chấm cùng một lần và báo cáo cùng nhau; "
        "nhóm không đổi mô hình chính sau khi thấy kết quả. Test gần cân bằng (tối đa 50.000 dòng mỗi lớp) nên Macro-F1 không trọng số "
        "không so trực tiếp được với các số trên tập theo tỷ lệ tự nhiên; để so cùng cơ sở dùng số có trọng số.")

TEN = ["Theo lớp", "Ma trận nhầm lẫn", "Từng tệp nguồn", "HGB_B và cw_sqrt", "Kiểm chứng và giới hạn"]
tabs = dict(zip(TEN, st.tabs(TEN)))

# ------------------------------------------------------------------ theo lớp
with tabs["Theo lớp"]:
    ui.section("Kết quả theo lớp", "Recall kèm khoảng Wilson 95% (theo dòng). Dấu * là lớp tách theo dòng, không chứng tỏ khái quát sang tệp mới.")
    rows = []
    for c in LOP:
        h, w = H["per_class"][c], C["per_class"][c]
        sn = H["seen18_train"][c]
        rows.append({"Lớp": c + ("" if R["split_level"][c] == "file" else "*"),
                     "Dòng": R["rows_per_class"][c], "Tệp": R["files_per_class"][c],
                     "Precision": h["precision"], "Recall": h["recall"],
                     "Wilson thấp": h["recall_wilson_lo"], "Wilson cao": h["recall_wilson_hi"], "F1": h["f1"],
                     "Recall cw_sqrt": w["recall"], "F1 cw_sqrt": w["f1"],
                     "Recall đã thấy": sn["seen"]["recall"], "Recall chưa thấy": sn["unseen"]["recall"]})
    df = pd.DataFrame(rows)
    dv = df.copy()
    for k in ("Recall đã thấy", "Recall chưa thấy"):
        dv[k] = ["–" if pd.isna(x) else vn(float(x)) for x in df[k]]
    def _o(k=4):
        def f(x):
            try:
                return "–" if x is None or pd.isna(x) else (nghin(x) if k == 0 else vn(float(x), k))
            except (TypeError, ValueError):
                return x
        return f
    _dd = {k: _o() for k in ["Precision", "Recall", "Wilson thấp", "Wilson cao", "F1", "Recall cw_sqrt", "F1 cw_sqrt"]}
    _dd["Dòng"] = _o(0)
    st.dataframe(dv.style.format(_dd), hide_index=True, width="stretch")
    import altair as alt
    bd = pd.concat([pd.DataFrame({"Lớp": df["Lớp"], "Mô hình": "HGB_B", "Giá trị": df["Recall"]}),
                    pd.DataFrame({"Lớp": df["Lớp"], "Mô hình": "cw_sqrt", "Giá trị": df["Recall cw_sqrt"]})], ignore_index=True)
    st.altair_chart(
        ui.bd(alt.Chart(bd).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Lớp:N", sort=list(df["Lớp"]), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Mô hình:N"),
            y=alt.Y("Giá trị:Q", scale=alt.Scale(domain=[0, 1]), title="Recall"),
            color=alt.Color("Mô hình:N", scale=alt.Scale(domain=["HGB_B", "cw_sqrt"], range=[ui.TEAL, "#9AA7B4"])),
            tooltip=["Lớp", "Mô hình", alt.Tooltip("Giá trị:Q", title="Recall", format=".4f")]).properties(height=320)),
        width="stretch")
    ui.note("Mirai, DDoS, Spoofing và Recon được nhận ra tốt. DoS, BruteForce và Web bị bỏ sót nhiều. Recall của DoS ở nhóm dòng đã thấy "
            "trong tập huấn luyện còn thấp hơn nhóm chưa thấy, nên bản trùng 18 đặc trưng không giải thích được việc DoS bị bỏ sót.")

# ------------------------------------------------------------------ ma trận nhầm lẫn
with tabs["Ma trận nhầm lẫn"]:
    ui.section("Ma trận nhầm lẫn", "Hàng là lớp thật, cột là lớp dự đoán. Màu theo phần trăm của hàng.")
    a, b, _ = st.columns([1.2, 1.2, 3])
    with a:
        mo = st.radio("Mô hình", ["HGB_B", "cw_sqrt"], horizontal=True)
    with b:
        che_do = st.radio("Hiển thị", ["% theo hàng", "Số dòng"], horizontal=True)
    cm = R["models"][mo]["confusion_matrix"]
    th = "".join(f"<th>{ui.esc(c)}</th>" for c in LOP)
    body = ""
    for i, c in enumerate(LOP):
        tong = max(sum(cm[i]), 1)
        cells = ""
        for j in range(len(LOP)):
            ty = cm[i][j] / tong
            alpha = 0 if cm[i][j] == 0 else min(0.95, 0.12 + 0.83 * ty ** 0.7)
            txt = nghin(cm[i][j]) if che_do == "Số dòng" else (f"{100 * ty:.1f}".replace(".", ",") + "%")
            style = f"background:rgba(56,189,248,{alpha:.2f});" + ("font-weight:700;" if i == j else "")
            cells += f'<td style="{style}">{txt}</td>'
        body += f"<tr><th>{ui.esc(c)}</th>{cells}</tr>"
    st.markdown(
        "<style>.cmx{border-collapse:collapse;width:100%;font-size:.8rem}.cmx th,.cmx td{border:1px solid var(--line);padding:6px 8px;"
        "text-align:center;color:var(--ink)}.cmx th{background:var(--panel2);color:var(--muted);font-weight:600}</style>"
        f'<table class="cmx"><tr><th></th>{th}</tr>{body}</table>', unsafe_allow_html=True)
    dd = cm[LOP.index("DoS")][LOP.index("DDoS")]
    om = R["models"][mo]["overall"]  # số của đúng mô hình đang chọn ở nút "Mô hình"
    ui.note(f"{mo}: {nghin(dd)} trên {nghin(R['rows_per_class']['DoS'])} dòng DoS bị gán thành DDoS ({pct(om['dos_ddos']['value'])}); "
            f"chiều ngược lại DDoS thành DoS chỉ {pct(om['ddos_dos']['value'])}. Benign bị gán thành Recon "
            f"{pct(cm[0][LOP.index('Recon')] / sum(cm[0]))}; BruteForce và Web bị gán thành Recon hoặc Benign.", "warn")

# ------------------------------------------------------------------ từng tệp
with tabs["Từng tệp nguồn"]:
    ui.section("Recall theo từng tệp nguồn", "Mô tả bổ sung (không thuộc danh sách số liệu đã khóa). Recall của cả lớp che các khác biệt giữa tệp.")
    try:
        pf = pd.read_csv(os.path.join(TEST_DIR, "test_per_file_theo_file.csv"), encoding="utf-8-sig")
    except Exception:
        pf = None
    if pf is None:
        ui.note("Chưa thấy test_per_file_theo_file.csv.", "warn")
    else:
        lop = st.multiselect("Lọc theo lớp", LOP, placeholder="Tất cả các lớp")
        v = pf[pf["class"].isin(lop)] if lop else pf
        v = v.assign(split_level=v["split_level"].map({"file": "tệp", "row": "dòng"}).fillna(v["split_level"]))
        v = v.rename(columns={"file": "Tệp", "class": "Lớp", "split_level": "Tách theo", "n": "Dòng",
                              "recall_HGB_B": "Recall HGB_B", "top_wrong_HGB_B": "Nhầm nhiều nhất", "top_wrong_share_HGB_B": "Tỷ lệ nhầm",
                              "recall_cw_sqrt": "Recall cw_sqrt"})
        v["Nhầm nhiều nhất"] = v["Nhầm nhiều nhất"].fillna("–")
        cot = ["Tệp", "Lớp", "Tách theo", "Dòng", "Recall HGB_B", "Nhầm nhiều nhất", "Tỷ lệ nhầm", "Recall cw_sqrt"]
        def _o(k=4):
            def f(x):
                try:
                    return "–" if x is None or pd.isna(x) else (nghin(x) if k == 0 else vn(float(x), k))
                except (TypeError, ValueError):
                    return x
            return f
        st.dataframe(v[cot].sort_values(["Lớp", "Recall HGB_B"]).style.format(
            {"Recall HGB_B": _o(4), "Recall cw_sqrt": _o(4), "Tỷ lệ nhầm": _o(3), "Dòng": _o(0)}),
            hide_index=True, width="stretch", height=min(520, 35 * (len(v) + 1) + 3))
        ui.note("UDP flood (DoS) bị nhầm thành DDoS 78–91%; các tệp Web bị nhầm thành Recon 47–81%; tệp Benign duy nhất bị nhầm thành Recon 35%.")

# ------------------------------------------------------------------ so sánh hai mô hình
with tabs["HGB_B và cw_sqrt"]:
    ui.section("Chỉ số tổng hợp", "Khoảng 95% bằng bootstrap 5.000 lần phân tầng theo lớp (hạt 42); cột chênh là bootstrap ghép cặp.")
    MUC = [("Macro-F1, không trọng số", "macro_f1", 0), ("Macro-F1, có trọng số", "macro_f1_w", 0), ("Macro-recall", "macro_recall", 0),
           ("Accuracy, không trọng số", "acc", 0), ("Accuracy, có trọng số", "acc_w", 0), ("FAR (%)", "far", 1),
           ("Phát hiện tấn công, không trọng số (%)", "det", 1), ("DoS bị nhầm thành DDoS (%)", "dos_ddos", 1),
           ("DDoS bị nhầm thành DoS (%)", "ddos_dos", 1), ("Macro-F1, 4 lớp tách theo tệp", "macro_f1_file", 0),
           ("Macro-F1, 4 lớp tách theo dòng", "macro_f1_row", 0)]

    def ct(o, ph):
        f = (lambda x: vn(100 * x, 2)) if ph else (lambda x: vn(x))
        return f"{f(o['value'])} [{f(o['lo'])}; {f(o['hi'])}]"

    def cd(p, ph):
        f = (lambda x: f"{100 * x:+.2f}") if ph else (lambda x: f"{x:+.4f}")
        d0 = p["diff"] if "diff" in p else p["value"]
        return f"{f(d0)} [{f(p['lo'])}; {f(p['hi'])}]".replace(".", ",")
    st.dataframe(pd.DataFrame([{"Chỉ số": n, "HGB_B": ct(oh[k], ph), "cw_sqrt": ct(oc[k], ph), "Chênh cw_sqrt − HGB_B": cd(PA[k], ph)}
                               for n, k, ph in MUC]), hide_index=True, width="stretch", height=35 * (len(MUC) + 1) + 3)
    ui.section("Bootstrap theo cụm tệp (độ nhạy)", "Lấy lại cả tệp thay vì từng dòng; khoảng rộng hơn nhiều so với khoảng Wilson theo dòng.")
    CB = R["cluster_bootstrap"]
    cr = []
    for c in ["DDoS", "Mirai", "DoS"]:
        x = CB[c]
        cr.append({"Lớp": c, "Số tệp": x["files"], "Recall HGB_B": ct(x["recall_HGB_B"], 0), "Recall cw_sqrt": ct(x["recall_cw_sqrt"], 0),
                   "Chênh": cd(x["diff"], 0)})
    x = CB["DoS"]["dos_to_ddos"]
    cr.append({"Lớp": "DoS→DDoS", "Số tệp": CB["DoS"]["files"], "Recall HGB_B": ct(x["HGB_B"], 0), "Recall cw_sqrt": ct(x["cw_sqrt"], 0),
               "Chênh": cd(x["diff"], 0)})
    st.dataframe(pd.DataFrame(cr), hide_index=True, width="stretch")
    ui.note("cw_sqrt tăng recall của DoS, Web và BruteForce nhưng giảm recall của DDoS và không giảm cảnh báo giả. Theo quy tắc đã khóa, "
            "HGB_B vẫn là mô hình chính; chọn cw_sqrt cần một đợt kiểm định mới vì tập test này không còn dùng để chọn.", "warn")

# ------------------------------------------------------------------ kiểm chứng
with tabs["Kiểm chứng và giới hạn"]:
    ui.section("Kiểm tra toàn vẹn", "Tính lại SHA-256 của các tệp ngay trên máy chủ web (bản sao đã đưa lên) và so với mã ghi trong tệp kết quả hoặc tệp khóa cấu hình.")
    li = LOCK.get("inputs_sha256", {})
    ds = [("Khóa cấu hình config_lock.json", os.path.join(LOCK_DIR, "config_lock.json"), R.get("lock_sha256")),
          ("Tập test test_theo_file.parquet", os.path.join(TEST_DIR, "test_theo_file.parquet"), R.get("test_parquet_sha256")),
          ("Danh sách tệp giữ lại held_out_files.json", os.path.join(TEST_DIR, "held_out_files.json"), li.get("held_out_files.json")),
          ("Mô hình HGB_B", _tim_tep((LOCK.get("models", {}).get("HGB_B", {}) or {}).get("file", "")), H.get("sha256")),
          ("Mô hình cw_sqrt", _tim_tep((LOCK.get("models", {}).get("cw_sqrt", {}) or {}).get("file", "")), C.get("sha256"))]
    kq = []
    for ten, path, ky in ds:
        tt, tone, got = kiem_ma_bam(path, ky) if path else ("không thấy tệp", "warn", "")
        kq.append({"Tệp": ten, "Mã ghi sẵn": (ky or "")[:20] + "…" if ky else "–", "Mã tính lại": (got[:20] + "…") if got else "–", "Kết quả": tt})
    st.dataframe(pd.DataFrame(kq), hide_index=True, width="stretch")
    st.markdown(f'<div class="kv-note">Mã nhận dạng script chấm điểm: <code>{ui.esc(R.get("script_fingerprint", "–"))}</code><br>'
                f'SHA-256 dự đoán đã lưu (theo script): <code>{ui.esc(R.get("predictions_sha256", "–"))}</code></div>', unsafe_allow_html=True)
    ui.section("Nhật ký sử dụng tập test", "Script chỉ chạy đúng một lần: có tệp kết quả thì từ chối chạy lại.")
    try:
        with open(os.path.join(TEST_DIR, "test_usage_log.txt"), "rb") as f:
            goc_log = f.read()
        st.code(ui.ngan_may(goc_log.decode("utf-8-sig", errors="replace")), language="text")
        st.caption("Nhật ký gốc do script chấm ghi trên máy của nhóm. Khi hiển thị, đường dẫn thư mục trên máy đó được rút gọn; "
                   "nội dung khác giữ nguyên văn. Bản gốc đầy đủ tải ở nút bên dưới.")
        st.download_button("Tải nhật ký gốc (test_usage_log.txt)", goc_log, file_name="test_usage_log.txt", mime="text/plain")
    except Exception:
        ui.note("Chưa thấy test_usage_log.txt.", "warn")
    ui.section("Giới hạn của đánh giá cuối")
    st.markdown(
        "- Bốn lớp BruteForce, Recon, Spoofing, Web tách theo dòng (cùng tệp với tập huấn luyện), nên không chứng tỏ khái quát sang tệp mới.\n"
        "- Cảnh báo giả chỉ đo trên một tệp Benign; BruteForce cũng chỉ có một tệp; Recon và Spoofing có hơn một nửa số dòng test từ một tệp.\n"
        "- Mô hình và cấu hình được phát triển khi nhóm đã thấy tập kiểm định và hai lần chấm tập test cũ; đây là đánh giá cuối trên dữ liệu "
        "chưa từng dùng nhưng không hoàn toàn độc lập với quá trình phát triển.\n"
        "- Mô hình được chấm là HGB_B huấn luyện lại trên tập tách theo tệp (990.156 dòng, 22,4 MB). Phần giải thích SHAP/LIME và gateway "
        "của demo dùng HGB_B của thực nghiệm thăm dò (tập chia theo dòng).")
