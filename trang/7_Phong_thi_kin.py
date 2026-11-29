"""Buồng kiểm chứng độc lập (trước gọi là Phòng thi kín): mô hình HGB_B đã khóa đi thi trên kho 20 đề niêm phong lấy từ các tệp chưa từng dùng (19/11/2026).
Trang chỉ ĐỌC nhật ký, kết quả và số NIST đã lưu do phong_thi.py và lay_so_nist.py ghi ra; không ghi gì vào kho thi.
Nút kiểm tra gọi script kiểm tra độc lập kiem_tra_phong_thi.py (chỉ dùng thư viện chuẩn); phần thử sửa chỉ làm trên bản sao tạm.
Ghi chú của nhóm (lần không tính, giờ báo trước, mã đã ghi) đọc từ ghi_chu_thi_that.json, nằm ngoài kho thi.
Bản web (gom_demo_len_web.py, 25/11): không nhắc tên kênh nhắn tin hay người nhận; thẻ Cách thi và giới hạn viết lại."""
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd
import streamlit as st

import ui_common as ui

PT = os.environ.get("XAIIDS_PHONG_THI", r"D:\doan\phong_thi")
KHO = os.path.join(PT, "that")
NHAT_KY = os.path.join(KHO, "nhat_ky.jsonl")
NIST_DIR = os.path.join(PT, "nist")
KIEM_TRA = os.path.join(PT, "kiem_tra_phong_thi.py")
_GOC_APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ngan(s):
    """28/11: hiện đường dẫn ngắn: bỏ thư mục chứa ứng dụng trên máy chạy (vd /mount/src/xai-ids-demo/ trên web)."""
    s = str(s)
    for goc, thay in ((_GOC_APP, "."), (tempfile.gettempdir(), "<thư mục tạm>")):
        for sep in {os.sep, "/"}:
            s = s.replace(goc + sep, thay + sep)
    return ui.ngan_may(s)   # 29/11: cả đường dẫn D:\\doan\\..., C:\\Users\\... ghi trong niêm phong và tệp thử phá
GHI_CHU = os.path.join(PT, "ghi_chu_thi_that.json")
MAU_NIST = re.compile(r"^nist-(\d+)-(\d+):([0-9A-Fa-f]{128})$")
LOP4 = ["Benign", "DDoS", "DoS", "Mirai"]
CHI_SO = [("Macro-F1 bốn lớp", "macro_f1"), ("Accuracy", "accuracy"), ("Báo động giả", "bao_dong_gia"),
          ("Phát hiện tấn công", "ty_le_phat_hien"), ("Recall Benign", "recall_Benign"), ("Recall DDoS", "recall_DDoS"),
          ("Recall DoS", "recall_DoS"), ("DoS bị đoán thành DDoS", "dos_thanh_ddos"), ("Recall Mirai", "recall_Mirai")]
TEN_COT = {"lan": "Lần", "de": "Đề", "macro_f1": "Macro-F1", "accuracy": "Accuracy", "bao_dong_gia": "Báo động giả",
           "ty_le_phat_hien": "Phát hiện", "dos_thanh_ddos": "DoS→DDoS", "recall_Benign": "Recall Benign",
           "recall_DDoS": "Recall DDoS", "recall_DoS": "Recall DoS", "recall_Mirai": "Recall Mirai"}


def doc_json(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def doc_nhat_ky(path, mtime):
    with open(path, encoding="utf-8") as f:
        return [json.loads(d) for d in f if d.strip()]


def sha256_tep(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for kh in iter(lambda: f.read(1 << 20), b""):
            h.update(kh)
    return h.hexdigest()


def vn(x, k=4):
    return "–" if x is None or pd.isna(x) else f"{x:.{k}f}".replace(".", ",")


def nghin(n):
    return f"{int(n):,}".replace(",", ".")


TZ_NK = datetime.timezone(datetime.timedelta(hours=7))   # nhật ký ghi theo đồng hồ máy nhóm ở Việt Nam, không kèm múi giờ


def gio_nk(luc):
    """Giờ trong nhật ký (không kèm múi giờ) hiểu là giờ máy nhóm +07:00, để trang chạy ở máy múi giờ khác vẫn đúng."""
    t = datetime.datetime.fromisoformat(luc)
    return t.replace(tzinfo=TZ_NK) if t.tzinfo is None else t.astimezone(TZ_NK)


def cao_bang(n):
    """Chiều cao (px) để bảng hiện đủ n dòng, không phải cuộn trong bảng (mỗi dòng 35 px, cộng dòng tiêu đề)."""
    return 35 * (n + 1) + 3


def gio(luc):
    try:
        return datetime.datetime.fromisoformat(luc).strftime("%H:%M:%S")
    except Exception:
        return "–"


def chay_kiem_tra(thu_muc, them):
    """Gọi script kiểm tra độc lập bằng chính Python đang chạy demo; trả về (mã thoát, toàn bộ chữ script in ra)."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run([sys.executable, KIEM_TRA, thu_muc] + them, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=600)
    except Exception as ex:
        return -1, f"Không chạy được script kiểm tra: {type(ex).__name__}: {ex}"
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def ket_luan(out):
    m = re.search(r"KẾT LUẬN: (\d+) ĐẠT \| (\d+) SAI \| (\d+) LƯU Ý", out or "")
    return tuple(int(x) for x in m.groups()) if m else None


def sua_mot_chu_so(dong):
    """Tăng đúng một chữ số trong dòng nhật ký: chữ số đầu sau dấu phẩy của Macro-F1 nếu là dòng kết quả, nếu không thì
    chữ số đầu tiên trong phần nội dung. Trả về (dòng mới, vị trí đã sửa) hoặc (None, None)."""
    m = re.search(r'"macro_f1": \d\.(\d)', dong)
    if m:
        vt = m.start(1)
    else:
        nd = dong.find('"noi_dung"')
        m2 = re.search(r"\d", dong[nd:]) if nd >= 0 else None
        if not m2:
            return None, None
        vt = nd + m2.start()
    return dong[:vt] + str((int(dong[vt]) + 1) % 10) + dong[vt + 1:], vt


ui.inject_css()
E = doc_nhat_ky(NHAT_KY, os.path.getmtime(NHAT_KY)) if os.path.exists(NHAT_KY) else []
TH = doc_json(os.path.join(KHO, "tong_hop.json"))
BK = doc_json(os.path.join(KHO, "bang_ke.json")) or {}
GC = doc_json(GHI_CHU) or {}
KT = {int(k): v for k, v in (GC.get("lan_khong_tinh") or {}).items()}
ZALO = {int(k): v for k, v in (GC.get("gio_gui_zalo") or {}).items()}

buoc = {}
for e in E:
    nd = e.get("noi_dung")
    if isinstance(nd, dict) and "lan" in nd:
        buoc.setdefault(nd["lan"], {})[e["loai"]] = e
ngay = next((e["luc"][:10] for e in E if e.get("loai") == "cam_ket"), "")
df = pd.DataFrame((TH or {}).get("cac_lan") or [])
n_lan = len(df)
tinh = ~df["lan"].isin(list(KT)) if n_lan else pd.Series(dtype=bool)
d10 = df[tinh] if n_lan else df

ui.header("Buồng kiểm chứng độc lập: thi thật trên tệp mới",
          "Mô hình HGB_B đã khóa đi thi trên kho đề niêm phong lấy từ các tệp chưa từng dùng. Đề của mỗi lần do số ngẫu nhiên "
          "công khai của NIST quyết định và chỉ dùng một lần, nên nhóm không chọn được đề; script kiểm tra riêng tính lại được "
          "từng bước. Trang chỉ đọc nhật ký và kết quả của phong_thi.py.",
          [("Buổi thi", "/".join(reversed(ngay.split("-"))) if ngay else "–"),
           ("Số lần thi", f"{n_lan} · {len(d10)} đúng quy trình" if n_lan else "–"),
           ("Kho đề", f"{len(BK.get('de', []))} đề · {nghin(4 * BK.get('dong_moi_lop', 0))} dòng/đề" if BK else "–")])
if not E or TH is None or not n_lan:
    ui.note(f"Chưa thấy nhật ký hoặc tong_hop.json trong {ngan(KHO)}. Chạy 'python phong_thi.py tong-hop --kho that', hoặc đặt biến "
            "môi trường XAIIDS_PHONG_THI trỏ tới thư mục phong_thi (mặc định D:\\doan\\phong_thi) rồi mở lại trang.", "warn")
    st.stop()

yeu_nhat = min((c for c in LOP4 if f"recall_{c}" in d10.columns), key=lambda c: d10[f"recall_{c}"].mean(), default="")
ui.strip([
    ("Macro-F1 bốn lớp", vn(d10["macro_f1"].mean()), f"± {vn(d10['macro_f1'].std(ddof=1))} · {len(d10)} lần", "info"),
    ("Phát hiện tấn công", vn(d10["ty_le_phat_hien"].mean()), "DDoS, DoS, Mirai gộp lại", "ok"),
    ("Báo động giả", vn(d10["bao_dong_gia"].mean()), "Benign cùng tệp với test cuối", "alert"),
    ("Recall DoS", vn(d10["recall_DoS"].mean()), "lớp yếu nhất" if yeu_nhat == "DoS" else "", "warn"),
    ("DoS bị đoán thành DDoS", vn(d10["dos_thanh_ddos"].mean()), "", "alert"),
    ("Recall DDoS · Mirai", f"{vn(d10['recall_DDoS'].mean(), 3)} · {vn(d10['recall_Mirai'].mean(), 3)}", "", "ok"),
])
ui.note("Kết quả chính thức của chuyên đề vẫn là test cuối ngày 10/11 (trang Kết quả cuối); đợt thi 19/11 ở trang này là thực nghiệm bổ sung trên tệp "
        "dự phòng. Đề chỉ có bốn lớp tách theo tệp nên Macro-F1 bốn lớp không so trực tiếp được với Macro-F1 tám lớp của test cuối; "
        "so cùng cách chấm ở thẻ So với diễn tập."
        + (f" Lần {', '.join(str(x) for x in sorted(KT))} không tính vào trung bình (lý do ở bảng từng lần)." if KT else ""))

TEN = ["Kết quả từng lần", "So với diễn tập", "Trình tự và số NIST", "Kiểm tra độc lập", "Thử sửa nhật ký", "Cách thi và giới hạn"]
tabs = dict(zip(TEN, st.tabs(TEN)))

# ------------------------------------------------------------------ kết quả từng lần
with tabs["Kết quả từng lần"]:
    ui.section("Kết quả từng lần thi", "Mỗi lần một đề khác nhau. Lần không tính vẫn hiện đủ kết quả.")
    v = df.rename(columns=TEN_COT)
    v.insert(2, "Tính", ["có" if t else "không*" for t in tinh])
    so = [c for c in TEN_COT.values() if c not in ("Lần", "Đề") and c in v.columns]
    def _vn_o(x):
        try:
            return vn(None if x is None else float(x))
        except (TypeError, ValueError):
            return x
    st.dataframe(v[["Lần", "Đề", "Tính"] + so].style.format({c: _vn_o for c in so}),
                 hide_index=True, width="stretch", height=cao_bang(len(v)))
    if KT:
        st.caption("* Không tính vào trung bình: " + "; ".join(f"lần {l} ({KT[l]})" for l in sorted(KT)) + ".")
    gcn = sorted(glob.glob(os.path.join(KHO, "ket_qua", "giay_chung_nhan_lan_*.txt")))
    if gcn:
        with st.expander(f"Xem giấy chứng nhận từng lần ({len(gcn)} giấy)"):
            chon = st.selectbox("Lần thi", gcn, key="pt_gcn",
                                format_func=lambda q: "Lần " + str(int(os.path.basename(q)[20:23])))
            with open(chon, encoding="utf-8", errors="replace") as f:
                gcn_txt = f.read()
            # 29/11: dòng lệnh cuối giấy ghi đường dẫn kho trên máy nhóm (D:\\doan\\phong_thi\\that): hiện dạng rút gọn
            st.code(ngan(gcn_txt.replace("Gửi mã dòng cuối này cho thầy. Thầy kiểm tra bằng:",
                                         "Mã dòng cuối dùng để đối chiếu. Kiểm tra bằng:")), language="text")
            st.caption("Giấy chứng nhận do chương trình thi in sau mỗi lần thi. Bản hiển thị giữ nguyên mọi số liệu và mã, "
                       "chỉ viết gọn câu hướng dẫn và đường dẫn thư mục ở cuối giấy; script kiểm tra đối chiếu từng dòng "
                       "của tệp giấy gốc với nhật ký và tệp kết quả.")
    ui.section("Tổng hợp", f"Trung bình ± độ lệch chuẩn: {len(d10)} lần đúng quy trình và cả {n_lan} lần.")
    hang = []
    for nhan, c in CHI_SO:
        if c in df.columns:
            hang.append({"Chỉ số": nhan,
                         f"{len(d10)} lần đúng quy trình": f"{vn(d10[c].mean())} ± {vn(d10[c].std(ddof=1))}",
                         "Thấp nhất – cao nhất": f"{vn(d10[c].min())} – {vn(d10[c].max())}",
                         f"Cả {n_lan} lần": f"{vn(df[c].mean())} ± {vn(df[c].std(ddof=1))}"})
    st.dataframe(pd.DataFrame(hang), hide_index=True, width="stretch")
    import altair as alt
    cot_r = [f"recall_{c}" for c in LOP4 if f"recall_{c}" in df.columns]
    dl = df.melt(id_vars=["lan"], value_vars=cot_r, var_name="Lớp", value_name="Recall")
    dl["Lớp"] = dl["Lớp"].str.replace("recall_", "", regex=False)
    st.altair_chart(
        ui.bd(alt.Chart(dl).mark_line(point=True).encode(
            x=alt.X("lan:O", title="Lần thi", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Recall:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Lớp:N", scale=alt.Scale(domain=LOP4, range=["#9AA7B4", ui.TEAL, ui.ALERT, ui.OK])),
            tooltip=[alt.Tooltip("lan:O", title="Lần"), "Lớp", alt.Tooltip("Recall:Q", format=".4f")]).properties(height=300)),
        width="stretch")
    ui.note("Các lần rất sát nhau vì 20 đề đều trộn từ cùng 31 tệp nguồn. Độ lệch nhỏ chỉ phản ánh việc rút dòng, không phản ánh "
            "khác biệt giữa các tệp, nên các lần thi không phải các tập test độc lập.")

# ------------------------------------------------------------------ so với diễn tập
with tabs["So với diễn tập"]:
    DTH = doc_json(os.path.join(PT, "dien_tap", "tong_hop.json"))
    ui.section("So với diễn tập trên đề lấy từ test cuối",
               "Cùng mô hình, cùng script chấm, cùng cỡ đề (5.000 dòng mỗi lớp). Diễn tập dùng đề chia từ các tệp của test cuối "
               "ngày 10/11; thi thật dùng tệp dự phòng chưa từng dùng.")
    if not DTH:
        ui.note("Chưa thấy tong_hop.json của kho diễn tập. Chạy 'python phong_thi.py tong-hop --kho dien_tap' rồi mở lại trang.", "warn")
    else:
        tk = DTH.get("thong_ke") or {}
        n_dt = DTH.get("so_lan", 0)
        hang = []
        for nhan, c in CHI_SO:
            if c in tk and c in df.columns and c not in ("accuracy", "ty_le_phat_hien"):
                a, b = tk[c]["trung_binh"], d10[c].mean()
                hang.append({"Chỉ số": nhan, f"Diễn tập ({n_dt} đề, tệp test cuối)": vn(a),
                             f"Thi thật ({len(d10)} lần, tệp mới)": vn(b), "Chênh": f"{b - a:+.4f}".replace(".", ",")})
        st.dataframe(pd.DataFrame(hang), hide_index=True, width="stretch")
        import altair as alt
        NGUON = ["Diễn tập: tệp test cuối", "Thi thật: tệp mới"]
        bd = pd.DataFrame([{"Lớp": c, "Nguồn đề": ng, "Recall": val}
                           for c in LOP4 if f"recall_{c}" in tk and f"recall_{c}" in df.columns
                           for ng, val in ((NGUON[0], tk[f"recall_{c}"]["trung_binh"]), (NGUON[1], d10[f"recall_{c}"].mean()))])
        st.altair_chart(
            ui.bd(alt.Chart(bd).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("Lớp:N", sort=LOP4, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("Nguồn đề:N", sort=NGUON),
                y=alt.Y("Recall:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Nguồn đề:N", scale=alt.Scale(domain=NGUON, range=["#9AA7B4", ui.TEAL])),
                tooltip=["Lớp", "Nguồn đề", alt.Tooltip("Recall:Q", format=".4f")]).properties(height=320)),
            width="stretch")
        chenh = {c: d10[f"recall_{c}"].mean() - tk[f"recall_{c}"]["trung_binh"]
                 for c in LOP4 if f"recall_{c}" in tk and f"recall_{c}" in df.columns}
        if chenh:
            lon = max(chenh, key=lambda c: abs(chenh[c]))
            ui.note(f"Chênh recall lớn nhất ở {lon} (" + f"{chenh[lon]:+.4f}".replace(".", ",") + "). "
                    + "Mô hình không đổi giữa hai bên, nên chênh lệch đến từ việc khác tệp, không phải mô hình tốt lên hay kém đi"
                    + (": ở test cuối, recall DoS của từng tệp dao động từ 0,09 đến 0,77 (UDP flood bị nhầm thành DDoS nhiều nhất), "
                       "còn kho thật chỉ có 4 tệp DoS." if lon == "DoS" else ".")
                    + " Benign lấy từ cùng một tệp với test cuối nên báo động giả gần như giữ nguyên.", "warn")

# ------------------------------------------------------------------ trình tự và số NIST
with tabs["Trình tự và số NIST"]:
    ui.section("Trình tự từng lần: cam kết, báo trước, số NIST, bốc đề",
               "Giờ công bố mã cam kết lấy từ nhật ký (đồng hồ máy nhóm). Chuỗi bốc đề so với bản gốc số NIST đã lưu trong thư mục "
               "nist; ai cũng tra lại được ở beacon.nist.gov theo số pulse.")
    hang = []
    for lan in sorted(buoc):
        b = buoc[lan]
        if "cam_ket" not in b:
            continue
        ck = b["cam_ket"]
        d = {"Lần": lan, "Công bố mã cam kết": gio(ck["luc"]),
             "Báo trước": ZALO.get(lan) or ("gửi muộn" if lan in KT else "trước phút NIST*"),
             "Phút NIST": "–", "Pulse": None, "Khớp số NIST": "–", "Phát sau cam kết": "–",
             "Đề": (b.get("boc_de") or {}).get("noi_dung", {}).get("de", "–"), "Tra lại": None}
        if "huy" in b:
            d["Báo trước"] = "đã hủy, không tính"
        t = ((b.get("nhan_so") or {}).get("noi_dung") or {}).get("t", "")
        m = MAU_NIST.match(t.strip()) if t else None
        if m:
            ch, pu, val = int(m.group(1)), int(m.group(2)), m.group(3).upper()
            d["Pulse"], d["Tra lại"] = pu, f"https://beacon.nist.gov/beacon/2.0/chain/{ch}/pulse/{pu}"
            tep = (sorted(glob.glob(os.path.join(NIST_DIR, f"that_lan_{lan:03d}_nist_{ch}_{pu}.json")))
                   or sorted(glob.glob(os.path.join(NIST_DIR, f"*_nist_{ch}_{pu}.json"))))
            p = (doc_json(tep[0]) or {}).get("pulse") if tep else None
            if p:
                phat = datetime.datetime.fromisoformat(str(p["timeStamp"]).replace("Z", "+00:00")).astimezone(TZ_NK)
                d["Phút NIST"] = phat.strftime("%H:%M")
                d["Khớp số NIST"] = "có" if (str(p.get("outputValue", "")).upper() == val
                                            and int(p.get("pulseIndex", -1)) == pu) else "KHÔNG"
                d["Phát sau cam kết"] = "có" if gio_nk(ck["luc"]) < phat else "KHÔNG"
            else:
                d["Khớp số NIST"] = "chưa có bản lưu"
        elif t:
            d["Khớp số NIST"] = "chuỗi không phải số NIST"
        hang.append(d)
    st.dataframe(pd.DataFrame(hang), hide_index=True, width="stretch", height=cao_bang(len(hang)), column_config={
        "Pulse": st.column_config.NumberColumn(format="%d"),
        "Tra lại": st.column_config.LinkColumn(display_text="beacon.nist.gov")})
    co_so = sum(1 for h in hang if h["Pulse"] is not None)
    dat = sum(1 for h in hang if h["Khớp số NIST"] == "có" and h["Phát sau cam kết"] == "có")
    ui.note(f"{dat}/{co_so} lần có chuỗi bốc đề đúng là số NIST đã lưu, và số đó phát sau lúc công bố mã cam kết. "
            + (GC.get("ghi_chu_zalo") or ""),
            "ok" if co_so and dat == co_so else "warn")

# ------------------------------------------------------------------ kiểm tra độc lập
with tabs["Kiểm tra độc lập"]:
    seal = next((e["noi_dung"] for e in reversed(E) if e.get("loai") == "niem_phong"), {})
    ma_np, ma_cuoi = seal.get("ma_niem_phong", ""), E[-1].get("ma", "")
    ma_bk = (E[0].get("noi_dung") or {}).get("bang_ke_sha256", "")
    MG = GC.get("ma_gui_thay") or {}

    def so_ma(khoa, gia_tri):
        return ("khớp" if MG[khoa] == gia_tri else "KHÁC") if MG.get(khoa) else "–"

    ui.section("Các mã đối chiếu",
               "Tính từ bản sao nhật ký thi thật đã đưa lên máy chủ web. Cột cuối so với mã nhóm đã ghi lại sau buổi thi. "
               + (f"Các mã đã được lưu giữ độc lập từ {GC['ngay_gui_ma']}." if GC.get("ngay_gui_ma") else
                  "Các mã này chưa được lưu giữ độc lập, nên hiện chỉ dùng để kiểm tra các tệp có khớp nhau hay không; khi "
                  "đã được lưu giữ độc lập từ trước, chúng phát hiện được cả trường hợp nhật ký bị viết lại toàn bộ."))
    st.dataframe(pd.DataFrame([
        {"Mã": "Bảng kê kho đề", "Giá trị": ma_bk, "So với mã đã ghi": so_ma("bang_ke", ma_bk)},
        {"Mã": "Niêm phong", "Giá trị": ma_np, "So với mã đã ghi": so_ma("niem_phong", ma_np)},
        {"Mã": f"Dòng cuối nhật ký (dòng {E[-1].get('i')})", "Giá trị": ma_cuoi, "So với mã đã ghi": so_ma("dong_cuoi", ma_cuoi)},
    ]), hide_index=True, width="stretch")
    ui.section("Chạy script kiểm tra độc lập",
               "kiem_tra_phong_thi.py là script riêng do nhóm viết, chỉ dùng thư viện chuẩn của Python, không gọi mã thi. "
               "Hai ô dưới là mã đối chiếu: để mặc định thì dùng mã nhóm tự ghi, nên chỉ kiểm được các tệp có khớp nhau "
               "hay không; khi kiểm tra thật, dán mã đã được lưu giữ độc lập từ trước.")
    a, b = st.columns(2)
    with a:
        np_nhap = st.text_input("Mã niêm phong đối chiếu", value=MG.get("niem_phong") or ma_np, key="pt_np")
    with b:
        cuoi_nhap = st.text_input("Mã dòng cuối đối chiếu", value=MG.get("dong_cuoi") or ma_cuoi, key="pt_cuoi")
    kiem_tep = st.checkbox("Tính lại mã băm các tệp đề, kết quả, dự đoán và mô hình (--kiem-tep)", value=True, key="pt_tep")
    them = ((["--kiem-tep"] if kiem_tep else []) + (["--ma-niem-phong", np_nhap.strip()] if np_nhap.strip() else [])
            + (["--ma-cuoi", cuoi_nhap.strip()] if cuoi_nhap.strip() else []))
    st.code(ngan("python " + " ".join([KIEM_TRA, KHO] + them)), language="text")
    if not os.path.exists(KIEM_TRA):
        ui.note(f"Không thấy {ngan(KIEM_TRA)}.", "warn")
    elif st.button("Chạy kiểm tra", type="primary", key="pt_chay"):
        with st.spinner("Đang kiểm tra..."):
            st.session_state["pt_kq"] = chay_kiem_tra(KHO, them)
    if st.session_state.get("pt_kq"):
        _, out = st.session_state["pt_kq"]
        k = ket_luan(out)
        if k and k[1] == 0:
            ui.strip([("ĐẠT", str(k[0]), "mục kiểm tra", "ok"), ("SAI", "0", "", "ok"),
                      ("LƯU Ý", str(k[2]), "", "warn" if k[2] else "ok"), ("Kết luận", "KHỚP TOÀN BỘ", "", "ok")])
        else:
            ui.alert_bar("CÓ SAI LỆCH: xem các dòng [SAI] trong kết quả bên dưới", blink=False)
        st.code(ngan(out), language="text")

# ------------------------------------------------------------------ thử sửa nhật ký
with tabs["Thử sửa nhật ký"]:
    ui.section("Thử sửa một chữ số trong nhật ký, trên bản sao",
               "Trang chép nhật ký, bảng kê, niêm phong và giấy chứng nhận sang một thư mục tạm, sửa đúng một chữ số trong dòng được "
               "chọn, rồi chạy script kiểm tra trên bản sao. Kho thật không bị ghi hay sửa: mã SHA-256 của nhật ký gốc được so "
               "trước và sau.")
    nhan = [f"Dòng {e.get('i')}: {e.get('loai')}"
            + (f" lần {e['noi_dung']['lan']}" if isinstance(e.get("noi_dung"), dict) and "lan" in e["noi_dung"] else "") for e in E]
    mac_dinh = next((k for k, e in enumerate(E) if e.get("loai") == "ket_qua"), 0)
    chon = st.selectbox("Dòng sẽ sửa (dòng kết quả thì tăng điểm Macro-F1, dòng khác thì đổi một chữ số)", list(range(len(E))), index=mac_dinh,
                        format_func=lambda k: nhan[k], key="pt_dong")
    if st.button("Sửa bản sao và kiểm tra", key="pt_pha"):
        with open(NHAT_KY, encoding="utf-8") as f:
            dong = [d for d in f if d.strip()]
        moi, vt = sua_mot_chu_so(dong[chon])
        if moi is None:
            st.session_state["pt_pha_kq"] = None
            ui.note("Dòng này không có chữ số nào để sửa; chọn dòng khác.", "warn")
        else:
            goc_truoc = sha256_tep(NHAT_KY)
            with tempfile.TemporaryDirectory(prefix="thu_sua_nhat_ky_") as tmp:
                k2 = os.path.join(tmp, "that")
                os.makedirs(os.path.join(k2, "ket_qua"))
                for ten_tep in ("bang_ke.json", "niem_phong.json"):
                    if os.path.exists(os.path.join(KHO, ten_tep)):
                        shutil.copy2(os.path.join(KHO, ten_tep), k2)
                for g in glob.glob(os.path.join(KHO, "ket_qua", "giay_chung_nhan_lan_*.json")):
                    shutil.copy2(g, os.path.join(k2, "ket_qua"))
                ban_sao = list(dong)
                ban_sao[chon] = moi
                with open(os.path.join(k2, "nhat_ky.jsonl"), "w", encoding="utf-8", newline="") as f:
                    f.writelines(x if x.endswith("\n") else x + "\n" for x in ban_sao)
                _, out = chay_kiem_tra(k2, ["--ma-cuoi", E[-1].get("ma", "")])
            goc_sau = sha256_tep(NHAT_KY)
            st.session_state["pt_pha_kq"] = {"dong": nhan[chon], "truoc": dong[chon][max(0, vt - 40): vt + 12],
                                            "sau": moi[max(0, vt - 40): vt + 12], "out": out,
                                            "goc_truoc": goc_truoc, "goc_sau": goc_sau}
    r = st.session_state.get("pt_pha_kq")
    if r:
        st.markdown(f'<div class="kv-note">Đã sửa trong bản sao, {ui.esc(r["dong"])}:<br>trước: <code>{ui.esc(r["truoc"])}</code>'
                    f'<br>sau: <code>{ui.esc(r["sau"])}</code></div>', unsafe_allow_html=True)
        sai = [x.strip() for x in r["out"].splitlines() if "[SAI]" in x]
        if sai:
            ui.alert_bar("Script phát hiện: " + sai[0].replace("[SAI]", "").strip(), blink=False)
        else:
            ui.note("Script không báo SAI trên bản sao đã sửa. Chụp màn hình gửi lại để kiểm tra.", "alert")
        giong = r["goc_truoc"] == r["goc_sau"]
        ui.note(f"Nhật ký gốc: SHA-256 trước {r['goc_truoc'][:16]}…, sau {r['goc_sau'][:16]}…, "
                + ("không đổi." if giong else "ĐÃ ĐỔI, dừng lại và kiểm tra ngay."), "ok" if giong else "alert")
        with st.expander("Toàn bộ kết quả của script trên bản sao"):
            st.code(ngan(r["out"]), language="text")
    ui.note("Phép thử này chỉ sửa một dòng nên móc xích bị đứt và script phát hiện ngay. Nếu toàn bộ nhật ký và giấy chứng "
            "nhận bị viết lại cho khớp nhau, chỉ đối chiếu với mã dòng cuối đã được lưu giữ độc lập từ trước mới phát hiện "
            "được; tình huống này đã được thử ở bước thử phá (thẻ Cách thi và giới hạn).")

# ------------------------------------------------------------------ cách thi và giới hạn
with tabs["Cách thi và giới hạn"]:
    ui.section("Quy trình một lần thi", "Năm bước, lặp lại cho từng lần thi; mọi bước đều được ghi vào nhật ký móc xích.")
    st.markdown(
        "1. **Cam kết.** Module sinh số bí mật r và công bố mã cam kết c = SHA-256(r) trước khi có chuỗi bốc đề.\n"
        "2. **Báo trước.** Số thứ tự lần thi, mã cam kết và phút NIST sẽ dùng được gửi đi bằng tin nhắn có ghi giờ, trước "
        "phút NIST khoảng 3–5 phút.\n"
        "3. **Số ngẫu nhiên công khai.** Đúng phút đã báo, NIST Randomness Beacon phát một số ngẫu nhiên 512 bit; số này là "
        "chuỗi bốc đề.\n"
        "4. **Bốc đề.** Hạt giống = SHA-256(mã bảng kê, số lần thi, mã niêm phong, r, chuỗi NIST). Đề được bốc là đề thứ "
        "(hạt giống mod n) + 1 trong n đề chưa dùng xếp theo tên, đúng số thứ tự in trên giấy chứng nhận (ví dụ thứ 14/20); "
        "đề đã bốc không dùng lại.\n"
        "5. **Chấm và ghi nhận.** Module chấm, lưu dự đoán, ghi nhật ký móc xích và in giấy chứng nhận.")
    ui.section("Cơ chế bảo đảm")
    st.markdown(
        "- Mã cam kết được công bố trước khi có số NIST, nên module không đổi được số bí mật r sau khi biết chuỗi bốc đề.\n"
        "- Chuỗi bốc đề do NIST phát công khai vào phút đã báo trước, nên không bên nào chọn được chuỗi này.\n"
        "- Mỗi dòng nhật ký chứa mã băm của dòng trước; sửa riêng một dòng sẽ làm đứt móc xích và bị script kiểm tra phát "
        "hiện (thẻ Thử sửa nhật ký).")
    if GC.get("sai_lech"):
        ui.section("Sai lệch so với kế hoạch")
        st.markdown("\n".join("- " + str(x) for x in GC["sai_lech"]))
    ui.section("Giới hạn")
    st.markdown(
        "- Các lần thi không phải các tập test độc lập: 20 đề đều trộn từ cùng 31 tệp nguồn.\n"
        "- DoS chỉ có 4 tệp mới, trong đó một tệp chiếm 39% số dòng, nên recall DoS chưa đủ để kết luận cho lưu lượng DoS "
        "nói chung.\n"
        "- Benign lấy từ cùng tệp với test cuối, nên tỉ lệ báo động giả chưa được đo trên tệp mới.\n"
        "- Mã bảng kê và mã niêm phong chưa được lưu giữ độc lập trước lần thi đầu, nên về nguyên tắc vẫn có thể thử nhiều "
        "bản niêm phong để chọn dãy đề. Phép thử trên dữ liệu giả (cùng mã cam kết, cùng số NIST, 4 bản niêm phong cho 4 "
        "dãy đề khác nhau, đều được script báo khớp) cho thấy việc này làm được; lợi tối đa ước khoảng +0,002 Macro-F1 vì "
        "20 đề gần như giống nhau.\n"
        "- Mã dòng cuối nhật ký chưa được lưu giữ độc lập, nên về nguyên tắc toàn bộ nhật ký vẫn có thể bị viết lại cho "
        "nhất quán mà script không phát hiện; các mã ở thẻ Kiểm tra độc lập chặn được việc này khi đã được lưu giữ độc lập.\n"
        "- Các lần thi thật chạy bằng dòng lệnh trên máy của nhóm; trang này chỉ hiển thị và kiểm tra kết quả. Thi thử "
        "trên web ở trang Hộp đen công khai (kho đề diễn tập, không tính vào kết quả thi thật).")
    tp = sorted(glob.glob(os.path.join(PT, "thu_pha", "ket_qua_thu_pha_*.txt")))
    if tp:
        with st.expander(f"Kết quả thử phá trên bản sao kho diễn tập ({os.path.basename(tp[-1])})"):
            # Tệp do thu_pha_dien_tap.py ghi trên Windows có cả \r\r\n (thành một dòng trống sau mỗi dòng): gộp về \n trước khi hiện.
            with open(tp[-1], "rb") as f:
                goc_tp = f.read()
            st.code(ngan(re.sub(r"\r+\n?", "\n", goc_tp.decode("utf-8", errors="replace"))), language="text")
            st.caption("Đường dẫn thư mục trên máy của nhóm được rút gọn khi hiển thị; nội dung khác giữ nguyên văn.")
            st.download_button("Tải tệp gốc", goc_tp, file_name=os.path.basename(tp[-1]), mime="text/plain")
