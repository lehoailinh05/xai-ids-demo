"""Phòng thi: tự thi. Module phòng thi kín (thư mục phong_thi_kin) chạy ngay trong demo: ai mở trang cũng nộp được
dữ liệu có nhãn để ra một bài thi cho mô hình đã niêm phong, hoặc tự bốc một đề trong kho bằng chuỗi của mình.
Mọi bước ghi vào sổ công khai móc xích; ai cũng kiểm tra lại được (script kiểm tra viết riêng, không gọi mã module).
Kho thật của đợt thi 19/11 KHÔNG nằm ở đây (xem trang Phòng thi kín)."""
import datetime
import json
import os
import sys

import pandas as pd
import streamlit as st

import ui_common as ui

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if GOC not in sys.path:
    sys.path.insert(0, GOC)
from phong_thi_kin.chung import LoiPhong, chuan, sha_bytes  # noqa: E402
from phong_thi_kin.phong import HAN_BOC, HAN_NOP, lay_phong  # noqa: E402

TZ = datetime.timezone(datetime.timedelta(hours=7))
TRANG_THAI = {"xong": "Đã chấm", "huy": "Đã hủy", "cho_chuoi": "Chờ chuỗi", "dang_cham": "Đang chấm / lỗi tệp",
              "loi": "Lỗi"}
MAU = os.path.join(GOC, "data_sample", "sample_demo_by_class_with_label.csv")


def vn(x, k=4):
    return "-" if x is None else f"{x:.{k}f}".replace(".", ",")


def gio(s):
    try:
        return datetime.datetime.fromisoformat(s).astimezone(TZ).strftime("%d/%m/%Y %H:%M:%S")
    except Exception:
        return str(s)


def ai_dang_dung():
    try:
        h = st.context.headers
        x = (h.get("X-Forwarded-For") or "").split(",")[0].strip()
        return x or getattr(st.context, "ip_address", None) or "?"
    except Exception:
        return "?"


def cao(n):
    return 35 * (min(n, 14) + 1) + 3


def bang_ket_qua(kq):
    """Bảng chỉ số chính, từng lớp và ma trận nhầm lẫn của từng mô hình."""
    dc = kq.get("doi_chieu_train")
    if dc:
        ui.note(f"Đối chiếu với train: {dc['so_dong_da_thay']:,}/{dc['so_dong']:,} dòng ({dc['ti_le_da_thay']:.1%}) có "
                "vector đặc trưng trùng y hệt một dòng train. Điểm trên các dòng này không nói lên khả năng gặp dữ liệu "
                "mới; xem thêm dòng 'chỉ dòng chưa thấy'.", "warn" if dc["ti_le_da_thay"] > 0.05 else "info")
    hang = []
    for ten, v in kq["theo_mo_hinh"].items():
        for nhan, cs in (("tất cả dòng", v["chi_so"]), ("chỉ dòng chưa thấy", v.get("chi_so_chua_thay"))):
            if not cs:
                continue
            r = {"Mô hình": ten, "Trên": nhan, "Số dòng": f"{cs['so_dong']:,}", "Macro-F1": vn(cs["macro_f1"]),
                 "Accuracy": vn(cs["accuracy"]), "Báo động giả": vn(cs.get("bao_dong_gia")),
                 "Phát hiện tấn công": vn(cs.get("ty_le_phat_hien"))}
            for k, x in (cs.get("nham_cap") or {}).items():
                r[k.replace("->", "→")] = vn(x)
            hang.append(r)
    st.dataframe(pd.DataFrame(hang), hide_index=True, width="stretch")
    for ten, v in kq["theo_mo_hinh"].items():
        cs = v["chi_so"]
        a, b = st.columns([1, 1])
        with a:
            st.caption(f"{ten}: từng lớp (Macro-F1 lấy trung bình trên {len(cs['lop'])} lớp có trong đề)")
            st.dataframe(pd.DataFrame([{"Lớp": c, "Số dòng": f"{x['n']:,}", "Recall": vn(x["recall"]),
                                        "Precision": vn(x["precision"]), "F1": vn(x["f1"])}
                                       for c, x in cs["theo_lop"].items()]), hide_index=True, width="stretch")
        with b:
            st.caption(f"{ten}: ma trận nhầm lẫn (hàng: nhãn thật, cột: nhãn mô hình đoán)")
            cot = sorted({k for r in cs["ma_tran_nham"].values() for k in r}, key=lambda c: (c not in cs["lop"], c))
            st.dataframe(pd.DataFrame([{"Nhãn thật": c, **{k: cs["ma_tran_nham"][c].get(k, 0) for k in cot}}
                                       for c in cs["lop"]]), hide_index=True, width="stretch")


def hien_giay(P, g, khoa):
    ma = g["ma_thi"]
    ui.strip([("Lần thi", ma, "bốc đề trong kho" if g["loai"] == "boc_de" else "nộp dữ liệu", "info"),
              ("Trạng thái", TRANG_THAI.get(g["trang_thai"], g["trang_thai"]), "",
               "ok" if g["trang_thai"] == "xong" else "warn"),
              ("Đầu sổ lúc cấp giấy", f"dòng {g['dau_so_luc_cap']['dong']}", g["dau_so_luc_cap"]["ma"][:16] + "…", "")])
    if g["loai"] == "boc_de":
        ck = g["cam_ket"]
        st.markdown(f"**Mã cam kết c** (ghi ở dòng {g['cac_dong']['cam_ket']['dong']}, lúc "
                    f"{gio(g['cac_dong']['cam_ket']['luc'])}, trước khi người bốc gõ chuỗi):")
        st.code(ck["c"], language=None)
        if "nhan_so" in g:
            st.markdown(f"**Chuỗi người bốc gõ t** (dòng {g['cac_dong']['nhan_so']['dong']}):")
            st.code(g["nhan_so"]["t"], language=None)
        if "boc_de" in g:
            bd = g["boc_de"]
            dung_c = sha_bytes(bd["r"].encode("utf-8")) == ck["c"]
            nd_hg = {"bang_ke": g["bang_ke_sha256"], "lan": bd["lan"], "niem_phong": g["ma_niem_phong"], "r": bd["r"],
                     "t": g["nhan_so"]["t"]}
            dung_hg = sha_bytes(chuan(nd_hg)) == bd["hat_giong"]
            st.markdown("**Số bí mật r** (module chỉ mở sau khi nhận chuỗi):")
            st.code(bd["r"], language=None)
            ui.note(("ĐÚNG" if dung_c else "SAI") + ": SHA-256(r) " + ("bằng" if dung_c else "KHÁC")
                    + " mã cam kết c. Tự kiểm bằng bất kỳ công cụ SHA-256 nào: băm chuỗi r ở trên.",
                    "ok" if dung_c else "alert")
            st.markdown("**Hạt giống** = SHA-256 của đúng chuỗi dưới đây (dán vào công cụ SHA-256 bất kỳ để tự tính):")
            st.code(chuan(nd_hg).decode("utf-8"), language=None)
            st.code(bd["hat_giong"], language=None)
            ui.note(f"{'ĐÚNG' if dung_hg else 'SAI'}: hạt giống tính lại {'khớp' if dung_hg else 'KHÁC'} sổ. Chỉ số = "
                    f"hạt giống (đọc như số hệ 16) chia lấy dư cho {bd['de_con_lai']} đề chưa bốc = {bd['chi_so']}; "
                    f"xếp các đề chưa bốc theo tên thì đề thứ {bd['chi_so'] + 1} là {bd['de']}.",
                    "ok" if dung_hg else "alert")
        if "huy" in g:
            ui.note(f"Lượt đã hủy: {g['huy']['ly_do']}. Số bí mật công bố: {g['huy'].get('r') or 'không có'}", "warn")
    else:
        nd = g["nop_de"]
        st.markdown(f"**Tệp nộp:** {nd['ten_tep'] or '(không tên)'}, {nd['so_dong']:,} dòng, lúc "
                    f"{gio(g['cac_dong']['nop_de']['luc'])}" + (f", người nộp: {nd['nguoi_nop']}" if nd.get("nguoi_nop") else ""))
        st.markdown("**SHA-256 của tệp** (tự băm tệp trên máy bạn, phải ra đúng mã này):")
        st.code(nd["du_lieu_sha256"], language=None)
        for x in nd.get("ghi_chu_du_lieu") or []:
            ui.note(x, "info")
    if "ket_qua" in g:
        bang_ket_qua(g["ket_qua"])
    if "loi" in g:
        ui.note("Lỗi: " + g["loi"]["loi"], "alert")
    c = st.columns(3)
    c[0].download_button("Tải giấy chứng nhận (.txt)", P.giay_txt(ma).encode("utf-8"), f"giay_chung_nhan_{ma}.txt",
                         "text/plain", key=f"{khoa}_txt_{ma}")
    c[1].download_button("Tải giấy chứng nhận (.json)", json.dumps(g, ensure_ascii=False, indent=1).encode("utf-8"),
                         f"giay_chung_nhan_{ma}.json", "application/json", key=f"{khoa}_json_{ma}")
    if "ket_qua" in g:
        mh = next(iter(g["ket_qua"]["theo_mo_hinh"]))
        b = P.tep_du_doan(ma, mh)
        if b:
            c[2].download_button(f"Tải dự đoán của {mh} (.csv.gz)", b, f"{ma}__{mh}.csv.gz", "application/gzip",
                                 key=f"{khoa}_dd_{ma}")
    dau = g["dau_so_luc_cap"]
    st.markdown(f"**Mã đầu sổ lúc cấp giấy** (mã dòng {dau['dong']}, dòng cuối của sổ lúc giấy này được in):")
    st.code(dau["ma"], language=None)
    st.caption("Lưu mã này lại. Sau này dán vào thẻ Kiểm tra sổ: nếu sổ bị cắt bớt đuôi hoặc bị thay thì mã sẽ không "
               "còn trong sổ. Mỗi lần mở lại giấy, mã này là dòng cuối của sổ lúc đó; mã cũ vẫn kiểm được.")


# ------------------------------------------------------------------ mở phòng
try:
    P = lay_phong()
except LoiPhong as e:
    ui.header("Phòng thi: tự thi", "Module phòng thi kín gắn trong demo")
    ui.note(f"Chưa mở được phòng thi: {e.thong_bao}", "alert")
    st.caption("Cách dựng phòng: chạy quan_tri_phong_thi.py khoi-tao, tao-kho, niem-phong (xem HUONG_DAN_PHONG_THI_WEB.md).")
    st.stop()

TT = P.thong_tin()
mh0 = TT["mo_hinh"][0]
kho = TT["kho"]
ui.header("Phòng thi: tự thi",
          "Ai cũng thi được cho mô hình đã niêm phong: nộp dữ liệu có nhãn, hoặc tự bốc một đề bằng chuỗi của mình. "
          "Mọi bước ghi vào sổ công khai móc xích.",
          facts=[("Mô hình", f"{mh0['ten']} {mh0['sha256'][:8]}…"), ("Niêm phong", TT["ma_niem_phong"][:12] + "…"),
                 ("Sổ", f"{TT['so']['so_dong']} dòng"),
                 ("Kho", f"còn {kho['con_lai']}/{kho['so_de']} đề" if kho else "không có")])
for x in TT["canh_bao"]:
    ui.note(x, "alert" if x.startswith("KHÓA") else "warn")

TEN = ["Thi bằng dữ liệu của bạn", "Bốc đề trong kho", "Sổ công khai", "Kiểm tra sổ", "Kết nối", "Cách hoạt động"]
tabs = dict(zip(TEN, st.tabs(TEN)))

# ------------------------------------------------------------------ 1. nộp dữ liệu
with tabs["Thi bằng dữ liệu của bạn"]:
    ui.section("Nộp một tệp có nhãn, nhận bài thi của mô hình",
               f"Mô hình đã niêm phong từ {gio(TT['niem_phong_luc'])}, trước khi tệp của bạn tới, nên không ai chỉnh "
               "được mô hình theo dữ liệu của bạn. Bạn giữ tệp gốc nên tự kiểm được mã băm.")
    gh = TT["gioi_han"]
    st.markdown(f"Tệp CSV (UTF-8, có thể nén .gz) hoặc Parquet, tối đa {gh['dung_luong_mb']} MB và "
                f"{gh['so_dong_toi_da']:,} dòng. Cần đủ **{len(TT['dac_trung'])} cột đặc trưng** và cột nhãn "
                f"**{TT['cot_nhan']}** (một trong: {', '.join(TT['lop'])}). Thừa cột thì bỏ qua.")
    with st.expander("Danh sách cột cần có"):
        st.code(", ".join(TT["dac_trung"] + [TT["cot_nhan"]]), language=None)
    if os.path.exists(MAU):
        with open(MAU, "rb") as f:
            st.download_button("Tải tệp mẫu 200 dòng (đủ 8 lớp) để thử", f.read(), "tep_mau_200_dong.csv", "text/csv",
                               key="pt8_mau")
    f = st.file_uploader("Chọn tệp dữ liệu", type=["csv", "gz", "parquet"], key="pt8_tep")
    a, b = st.columns(2)
    ten_nop = a.text_input("Tên hoặc nhóm của bạn (tùy chọn, hiện công khai)", key="pt8_ten_nop", max_chars=60)
    ghi_chu = b.text_input("Ghi chú về dữ liệu (tùy chọn, hiện công khai)", key="pt8_ghi_chu", max_chars=300)
    cong_khai = st.checkbox("Cho mọi người tải tệp này về để tự kiểm tra lại", key="pt8_cong_khai")
    if st.button("Nộp và chấm", key="pt8_nop", type="primary", disabled=f is None):
        try:
            HAN_NOP.dung(ai_dang_dung())
            with st.spinner("Đang kiểm tệp và chấm..."):
                g = P.nop_de(f.getvalue(), f.name, ghi_chu, ten_nop, cong_khai)
            st.session_state["pt8_giay_nop"] = g["ma_thi"]
        except LoiPhong as e:
            ui.note(e.thong_bao, "alert")
    if st.session_state.get("pt8_giay_nop"):
        ui.section(f"Kết quả lần thi {st.session_state['pt8_giay_nop']}")
        hien_giay(P, P.giay(st.session_state["pt8_giay_nop"]), "nop")

# ------------------------------------------------------------------ 2. bốc đề
with tabs["Bốc đề trong kho"]:
    if not kho:
        ui.note("Phòng này không có kho đề.", "info")
    else:
        ui.section("Tự bốc một đề: không ai chọn trước được đề",
                   "Bước 1: module công bố mã cam kết c của một số bí mật r. Bước 2: bạn gõ một chuỗi bất kỳ. Bước 3: "
                   "module mở r; đề được chọn từ cả r lẫn chuỗi của bạn, nên module không chọn được (không biết chuỗi "
                   "trước) và bạn cũng không chọn được (không biết r trước). Mỗi đề chỉ bốc được một lần.")
        ui.note(kho.get("mo_ta") or kho["ten_kho"], "info")
        luot = st.session_state.get("pt8_luot")
        g = None
        if luot:
            try:
                g = P.giay(luot)
            except LoiPhong:
                st.session_state.pop("pt8_luot", None)
        if g is None:
            a, b = st.columns(2)
            ten_boc = a.text_input("Tên của bạn (tùy chọn, hiện công khai)", key="pt8_ten_boc", max_chars=60)
            ma_vao = b.text_input("Mã vào kho (do nhóm đưa)", key="pt8_ma_vao", type="password") if TT["can_ma_vao"] else None
            if st.button("Bước 1: nhận mã cam kết", key="pt8_bat_dau", type="primary", disabled=kho["con_lai"] == 0):
                try:
                    HAN_BOC.dung(ai_dang_dung())
                    r = P.bat_dau_boc(ma_vao, ten_boc)
                    st.session_state["pt8_luot"] = r["ma_thi"]
                    st.rerun()
                except LoiPhong as e:
                    ui.note(e.thong_bao, "alert")
            with st.expander("Mở lại một lượt bốc theo mã (ví dụ B0007)"):
                ma_cu = st.text_input("Mã lượt", key="pt8_ma_cu", max_chars=8)
                if st.button("Mở", key="pt8_mo_cu") and ma_cu:
                    st.session_state["pt8_luot"] = ma_cu.strip().upper()
                    st.rerun()
        elif g["trang_thai"] == "cho_chuoi":
            ck = g["cam_ket"]
            ui.section(f"Lượt {g['ma_thi']}: mã cam kết đã công bố",
                       f"Ghi ở dòng {g['cac_dong']['cam_ket']['dong']} của sổ lúc {gio(g['cac_dong']['cam_ket']['luc'])}. "
                       f"Hết hạn lúc {gio(ck['het_han'])}: quá hạn thì lượt tự hủy và công bố r.")
            st.code(ck["c"], language=None)
            ui.note("Chụp màn hình hoặc chép mã cam kết này TRƯỚC khi gõ chuỗi. Đó là bằng chứng module đã chốt số bí "
                    "mật trước khi biết chuỗi của bạn.", "warn")
            t = st.text_input("Bước 2: gõ một chuỗi bất kỳ của bạn (4-200 ký tự), ví dụ tên bạn và vài số tùy ý",
                              key=f"pt8_t_{g['ma_thi']}", max_chars=200)
            a, b = st.columns([1, 1])
            if a.button("Gửi chuỗi và bốc đề", key="pt8_gui", type="primary"):
                try:
                    with st.spinner("Đang mở cam kết, bốc đề và chấm..."):
                        P.nhan_chuoi(g["ma_thi"], t)
                    st.rerun()
                except LoiPhong as e:
                    ui.note(e.thong_bao, "alert")
            if b.button("Hủy lượt này", key="pt8_huy"):
                try:
                    P.huy_luot(g["ma_thi"])
                    st.rerun()
                except LoiPhong as e:
                    ui.note(e.thong_bao, "alert")
        else:
            ui.section(f"Lượt {g['ma_thi']}")
            hien_giay(P, g, "boc")
            if st.button("Bốc lượt mới", key="pt8_moi"):
                st.session_state.pop("pt8_luot", None)
                st.rerun()

# ------------------------------------------------------------------ 3. sổ công khai
with tabs["Sổ công khai"]:
    ds = P.danh_sach()
    ui.section("Mọi lần thi đã ghi vào sổ",
               f"{len(ds)} lần thi; sổ có {TT['so']['so_dong']} dòng. Lượt hủy và lượt lỗi vẫn hiện đủ.")
    if ds:
        ten_mh = [m["ten"] for m in TT["mo_hinh"]]
        hang = []
        for x in ds:
            r = {"Mã": x["ma_thi"], "Kiểu": x["loai"], "Lúc (giờ VN)": gio(x["luc"]), "Người": x.get("nguoi") or "",
                 "Đề / tệp": x.get("de") or "", "Số dòng": f"{x['so_dong']:,}" if x.get("so_dong") else "",
                 "Trạng thái": TRANG_THAI.get(x["trang_thai"], x["trang_thai"])}
            for m in ten_mh:
                r[f"Macro-F1 {m}"] = vn((x.get("tom_tat") or {}).get(m, {}).get("macro_f1"))
            r["Trùng train"] = f"{x['ti_le_da_thay']:.1%}" if x.get("ti_le_da_thay") is not None else ""
            hang.append(r)
        st.dataframe(pd.DataFrame(hang), hide_index=True, width="stretch", height=cao(len(hang)))
        chon = st.selectbox("Xem giấy chứng nhận của lần thi", [x["ma_thi"] for x in ds], key="pt8_xem")
        if chon:
            hien_giay(P, P.giay(chon), "so")
    ui.section("Tải sổ và các tệp niêm phong", "Đủ để người ngoài tự chạy script kiểm tra trên máy của họ.")
    st.markdown("**Mã đầu sổ hiện tại** (mã dòng cuối; lưu lại để sau này kiểm tra sổ có bị cắt đuôi không):")
    st.code(TT["so"]["dau_so"], language=None)
    c = st.columns(4)
    c[0].download_button("nhat_ky.jsonl (sổ)", P.so.van_ban(), "nhat_ky.jsonl", "application/x-ndjson", key="pt8_t_so")
    c[1].download_button("niem_phong.json", P.niem_phong_bytes, "niem_phong.json", "application/json", key="pt8_t_np")
    if P.bang_ke_bytes:
        c[2].download_button("bang_ke.json", P.bang_ke_bytes, "bang_ke.json", "application/json", key="pt8_t_bk")
    c[3].download_button("phong.json", P.phong_bytes, "phong.json", "application/json", key="pt8_t_ph")
    if TT.get("github"):
        gh = TT["github"]
        st.markdown(f"Bản sao sổ trên GitHub (lịch sử commit ghi lúc từng bước được đẩy lên): {gh['xem']}")
        if gh.get("loi"):
            ui.note(f"Lần đẩy gần nhất lên GitHub bị lỗi ({gh['loi']}); module sẽ tự thử lại.", "warn")

# ------------------------------------------------------------------ 4. kiểm tra
with tabs["Kiểm tra sổ"]:
    ui.section("Chạy script kiểm tra độc lập trên sổ hiện tại",
               "Script kiem_tra_phong_thi_web.py viết riêng, không gọi mã của module. Nó băm lại từng dòng sổ, tính lại "
               "từng hạt giống, từng đề, từng chỉ số từ ma trận nhầm lẫn, và so tệp đề, tệp dự đoán với mã trong sổ.")
    ma_dau = st.text_input("Mã đầu sổ bạn đã lưu trước đây (tùy chọn)", key="pt8_ma_dau", max_chars=80)
    st.caption("Là mã của một dòng sổ, 64 ký tự: lấy ở 'Mã đầu sổ hiện tại' (thẻ Sổ công khai) hoặc 'Mã đầu sổ lúc "
               "cấp giấy' trong giấy chứng nhận. Không phải mã cam kết c hay mã niêm phong. Để trống cũng được.")
    so_cu = st.file_uploader("Hoặc nộp bản sổ (nhat_ky.jsonl) bạn đã tải về trước đây (tùy chọn)", key="pt8_so_cu")
    if st.button("Chạy kiểm tra", key="pt8_kt", type="primary"):
        from phong_thi_kin.kiem import chay_kiem_tra
        with st.spinner("Đang kiểm tra..."):
            kq = chay_kiem_tra(P, ma_dau.strip() or None)
        if so_cu is not None:
            cu, nay = so_cu.getvalue(), P.so.van_ban()
            kq.them("Bản sổ bạn giữ", "ĐẠT" if nay.startswith(cu) else "SAI",
                    "là phần đầu của sổ hiện tại (không dòng cũ nào bị sửa hay xóa)" if nay.startswith(cu)
                    else "KHÔNG phải phần đầu của sổ hiện tại: sổ đã bị viết lại")
        st.dataframe(pd.DataFrame([{"Mục": m, "Kết quả": k, "Chi tiết": c} for m, k, c in kq.dong]),
                     hide_index=True, width="stretch", height=cao(len(kq.dong)))
        n_sai = kq.dem("SAI")
        ui.note(f"Kết luận: {kq.dem('ĐẠT')} ĐẠT, {n_sai} SAI, {kq.dem('LƯU Ý')} LƯU Ý.", "alert" if n_sai else "ok")
    p_kt = os.path.join(GOC, "kiem_tra_phong_thi_web.py")
    if os.path.exists(p_kt):
        with open(p_kt, "rb") as f:
            st.download_button("Tải script kiểm tra về chạy trên máy bạn", f.read(), "kiem_tra_phong_thi_web.py",
                               "text/x-python", key="pt8_t_kt")
    st.caption("Trên máy bạn: tải 4 tệp ở thẻ Sổ công khai vào một thư mục rồi chạy "
               "python kiem_tra_phong_thi_web.py <thư mục>. Script chỉ cần Python, không cần cài thêm gì. Kết quả "
               "trên trang này vẫn do máy chủ của demo chạy; muốn không phải tin máy chủ thì chạy trên máy mình.")

# ------------------------------------------------------------------ 5. kết nối
with tabs["Kết nối"]:
    ui.section("Module độc lập, có chỗ kết nối",
               "Phòng thi là thư mục phong_thi_kin, không phụ thuộc trang demo. Có ba chỗ cắm vào:")
    st.markdown(
        "1. **Mô hình**: mỗi kiểu mô hình là một lớp chuyển đổi trong `phong_thi_kin/mo_hinh.py` "
        "(có hàm `du_doan(X)` trả về nhãn). Hiện có kiểu scikit-learn lưu bằng joblib. Chỉ nhóm đăng ký mô hình, bằng "
        "`quan_tri_phong_thi.py` trên máy nhóm: trang web không nhận tệp mô hình lạ, vì nạp tệp joblib lạ có thể chạy mã độc.\n"
        f"2. **Dữ liệu**: tệp nào có đủ {len(TT['dac_trung'])} cột đặc trưng và cột `{TT['cot_nhan']}` là thành một bài thi.\n"
        "3. **API HTTP** `/exam/...` cho hệ thống khác gọi vào cùng phòng thi này. API chỉ có khi demo chạy bằng "
        "`python app_web.py` (Streamlit 1.57 trở lên):")
    st.code("GET  /exam/thong-tin                    thông tin phòng, mô hình, kho, sổ\n"
            "POST /exam/nop-de?ten_tep=a.csv         thân yêu cầu = tệp CSV -> giấy chứng nhận\n"
            "POST /exam/boc-de                       {} -> mã cam kết c và mã lượt\n"
            "POST /exam/boc-de/<mã>/chuoi            {\"t\": \"chuỗi của bạn\"} -> giấy chứng nhận\n"
            "GET  /exam/thi  |  /exam/thi/<mã>       danh sách lần thi | giấy chứng nhận JSON\n"
            "GET  /exam/so/nhat_ky.jsonl             sổ công khai (và niem_phong.json, bang_ke.json, phong.json)\n"
            "GET  /exam/kiem-tra                     chạy script kiểm tra độc lập\n\n"
            "Ví dụ:  curl -X POST --data-binary @de_cua_toi.csv \"<địa chỉ demo>/exam/nop-de?ten_tep=de_cua_toi.csv\"",
            language=None)
    for m in TT["mo_hinh"]:
        if m["cho_tai"] and m["da_nap"] and st.button(f"Chuẩn bị tệp mô hình {m['ten']} để tải", key=f"pt8_mh_{m['ten']}"):
            b = P.tep_mo_hinh(m["ten"])
            st.download_button(f"Tải model_{m['ten']}.joblib ({len(b) / 1e6:.1f} MB, SHA-256 {m['sha256'][:12]}…)", b,
                               f"model_{m['ten']}.joblib", "application/octet-stream", key=f"pt8_tmh_{m['ten']}")
    st.caption("Tải mô hình về rồi chạy python kiem_tra_phong_thi_web.py <thư mục> --cham-lai --mo-hinh model_HGB_B.joblib "
               "để tự dự đoán lại từng đề đã bốc và so với tệp dự đoán của phòng thi.")

# ------------------------------------------------------------------ 6. cách hoạt động
with tabs["Cách hoạt động"]:
    ui.section("Niêm phong")
    st.markdown(f"Mã niêm phong là SHA-256 của tệp niem_phong.json: `{TT['ma_niem_phong']}`. Tệp này ghi mã của mô "
                "hình, cấu hình, bảng kê kho đề, mã nguồn lõi của module và phiên bản thư viện. Đổi một byte bất kỳ thì "
                "phòng tự khóa thi. Dòng đầu của sổ ghi mã niêm phong, nên sổ nào cũng gắn với đúng một niêm phong.")
    ui.section("Sổ công khai móc xích")
    st.markdown("Mỗi dòng sổ có trường `truoc` là SHA-256 của các byte dòng trước. Sửa, chèn hay xóa một dòng ở giữa là "
                "đứt móc xích. Giấy chứng nhận ghi mã đầu sổ lúc cấp; ai giữ mã đó thì phát hiện được sổ bị cắt đuôi."
                + (" Sổ còn được đẩy lên GitHub sau mỗi bước, nên lịch sử commit là bản sao có giờ do GitHub ghi."
                   if TT.get("github") else ""))
    ui.section("Giới hạn (nói thẳng)")
    st.markdown(
        "- Lượt bốc chỉ kín đối với **chính người gõ chuỗi**: người đó biết mình gõ sau khi thấy mã cam kết. Nhóm vận "
        "hành máy chủ nên biết số bí mật r; nếu nhóm tự giả làm người bốc thì chọn được chuỗi cho ra đề mong muốn. Vì vậy "
        "chỉ lượt do người ngoài nhóm tự bấm mới có giá trị chứng minh, và người thứ ba muốn tin thì tự bốc một lượt.\n"
        "- Kho đề trên web là **kho đề diễn tập** lấy từ test cuối đã chấm ngày 10/11, không tính điểm, nên điểm ở đây không phải kết quả "
        "mới. Kết quả thi thật trên tệp mới là đợt ngày 19/11 (trang Phòng thi kín); 8 đề còn lại của kho thật không đưa "
        "lên web.\n"
        "- Bài thi bằng dữ liệu nộp lên chỉ nói lên mô hình làm thế nào trên **đúng dữ liệu đó**. Nếu dữ liệu trùng train "
        "thì điểm cao giả; phòng thi báo tỉ lệ dòng trùng train khi có tệp đối chiếu.\n"
        "- Mô hình cố định: cùng một tệp nộp lại sẽ ra đúng kết quả cũ. Phòng thi không sửa được overfitting đã có.\n"
        "- Trên gói web miễn phí, máy chủ có thể khởi động lại; sổ khôi phục từ bản sao GitHub (nếu đã cấu hình), "
        "còn tệp dữ liệu nộp không công khai thì không giữ được qua lần khởi động lại.")
