# phong_thi.py - PHÒNG THI KÍN cho mô hình HGB_B đã khóa. Mọi lệnh chạy từ terminal:
#
#   python D:\doan\phong_thi\phong_thi.py tao-kho-dien-tap               dựng kho đề DIỄN TẬP từ test cuối đã chấm 10/11
#   python D:\doan\phong_thi\phong_thi.py niem-phong --kho dien_tap      niêm phong mô hình, mã nguồn, môi trường, kho đề
#   python D:\doan\phong_thi\phong_thi.py thi --kho dien_tap             một lần thi: cam kết -> người chấm gõ chuỗi -> bốc đề -> chấm
#   python D:\doan\phong_thi\phong_thi.py tong-hop --kho dien_tap        bảng tổng hợp các lần thi
#   python D:\doan\phong_thi\phong_thi.py trang-thai --kho dien_tap      xem kho, niêm phong, đề đã dùng, mã cuối nhật ký
#
# Không lệnh nào sửa hay xóa file trong test_moi, tach_file, processed. Mọi thứ ghi vào D:\doan\phong_thi\<kho>\.
import argparse, hashlib, os, secrets, sys, time

import numpy as np
import pandas as pd

from phong_thi_loi import (CATS, GOC, LOP_DE, MA_NGUON, TEST_DIR, Dung, J, Kho, bay_gio, chuan, doc_bi_mat,
                           doc_json, doc_khoa, ghi_json, hat_giong, kiem_tra_truoc_thi, moi_truong, nap_mo_hinh,
                           sha_file, sha_ma_nguon, sha_obj, tao_niem_phong, tinh_chi_so, HERE)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

VACH = "=" * 72


def in_moi_truong():
    mt = moi_truong()
    print(f"Python đang dùng: {mt['python_exe']}")
    print(f"  Python {mt['python']} | numpy {mt['numpy']} | pandas {mt['pandas']} | scikit-learn {mt['sklearn']} | "
          f"pyarrow {mt['pyarrow']} | joblib {mt['joblib']}")


# ------------------------------------------------------------------ tạo kho diễn tập
def lenh_tao_kho_dien_tap(a):
    kho = Kho("dien_tap")
    if os.path.exists(kho.bang_ke_p) or os.path.exists(kho.de_dir):
        raise Dung(f"đã có kho diễn tập ở {kho.dir}. Không tạo đè. Muốn làm lại thì đổi tên thư mục đó trước.")
    khoa = doc_khoa()
    src, info_p = J(TEST_DIR, "test_theo_file.parquet"), J(TEST_DIR, "test_theo_file_info.json")
    for p in (src, info_p):
        if not os.path.exists(p):
            raise Dung("không thấy " + p)
    src_sha = sha_file(src)
    if src_sha != doc_json(info_p)["test_parquet_sha256"]:
        raise Dung("test_theo_file.parquet khác mã băm lúc rút test")
    feats = khoa["features"]
    df = pd.read_parquet(src, columns=feats + ["category", "source_file", "src_row"])
    df = df[df["category"].isin(LOP_DE)].reset_index(drop=True)
    rng = np.random.default_rng(a.hat_giong)
    parts = [[] for _ in range(a.so_de)]
    for c in LOP_DE:
        sub = df[df["category"] == c]
        can = a.so_de * a.dong_moi_lop
        if len(sub) < can:
            raise Dung(f"lớp {c} chỉ có {len(sub):,} dòng, cần {can:,}")
        s = sub.iloc[rng.permutation(len(sub))[:can]].copy()
        s["_k"] = rng.random(len(s))
        s = s.sort_values(["source_file", "_k"], kind="mergesort").drop(columns="_k")   # chia đều theo tệp nguồn
        g = np.arange(len(s)) % a.so_de
        for k in range(a.so_de):
            parts[k].append(s[g == k])
    os.makedirs(kho.de_dir)
    ds = []
    for k in range(a.so_de):
        ten = f"de_{k + 1:03d}"
        p = pd.concat(parts[k]).sort_values("src_row").reset_index(drop=True)
        tep = J(kho.de_dir, ten + ".parquet")
        p.to_parquet(tep, index=False)
        ds.append({"ten": ten, "tep": "de/" + ten + ".parquet", "sha256": sha_file(tep), "so_dong": int(len(p)),
                   "theo_lop": {c: int((p["category"] == c).sum()) for c in LOP_DE},
                   "so_tep_nguon": int(p["source_file"].nunique())})
        print(f"  {ten}: {len(p):,} dòng, {p['source_file'].nunique()} tệp nguồn")
    bk = {"kho": "dien_tap", "loai": "DIỄN TẬP: đề lấy từ test cuối đã chấm ngày 10/11, KHÔNG phải kết quả chính thức",
          "nguon": src, "nguon_sha256": src_sha, "lop": LOP_DE, "so_de": a.so_de, "dong_moi_lop": a.dong_moi_lop,
          "hat_giong_chia": a.hat_giong,
          "cach_chia": "mỗi lớp: hoán vị ngẫu nhiên, xếp theo tệp nguồn rồi chia lần lượt cho các đề (đều theo tệp)",
          "ma_nguon_sha256": {n: sha_ma_nguon(J(HERE, n)) for n in MA_NGUON}, "moi_truong": moi_truong(),
          "luc": bay_gio(), "de": ds}
    ghi_json(kho.bang_ke_p, bk)
    print(f"\nĐã tạo kho diễn tập: {a.so_de} đề x {len(LOP_DE)} lớp x {a.dong_moi_lop:,} dòng")
    print("Mã bảng kê (SHA-256 của bang_ke.json):", sha_file(kho.bang_ke_p))
    print(f"Bước tiếp: python {J(HERE, 'phong_thi.py')} niem-phong --kho dien_tap")


# ------------------------------------------------------------------ niêm phong
def lenh_niem_phong(a):
    kho, khoa = Kho(a.kho), doc_khoa()
    in_moi_truong()
    ma, seal = tao_niem_phong(kho, khoa, a.ly_do)
    print(VACH)
    print(f"ĐÃ NIÊM PHONG KHO '{kho.ten}' (lần {seal['lan_niem_phong']})")
    print(f"  Mô hình HGB_B : {seal['mo_hinh']['sha256']}")
    print(f"  Bảng kê kho đề: {seal['bang_ke_sha256']}")
    for n, h in seal["ma_nguon"].items():
        print(f"  Mã nguồn {n:16s}: {h}")
    print(f"  MÃ NIÊM PHONG : {ma}")
    print(VACH)
    print("Gửi MÃ NIÊM PHONG này cho thầy TRƯỚC buổi thi. Sau khi niêm phong, sửa mô hình, mã nguồn, kho đề")
    print("hay đổi phiên bản thư viện thì lệnh thi sẽ từ chối chạy.")


# ------------------------------------------------------------------ thi
def nhap_chuoi():
    while True:
        try:
            t = input("  Người chấm gõ một chuỗi bất kỳ (4-200 ký tự) rồi nhấn Enter: ").strip()
        except EOFError:
            raise Dung("không nhận được chuỗi của người chấm")
        if 4 <= len(t) <= 200:
            return t
        print("  Chuỗi phải dài từ 4 đến 200 ký tự. Gõ lại.")


def boc_de(kho, bk, seal, ma_np, lan, r, c, t):
    entries = kho.doc_nhat_ky()
    dung = Kho.de_da_dung(entries)
    con = sorted(d["ten"] for d in bk["de"] if d["ten"] not in dung)
    if not con:
        raise Dung("hết đề chưa dùng")
    hg = hat_giong(seal["bang_ke_sha256"], lan, ma_np, r, t)
    idx = int(hg, 16) % len(con)
    nd = {"lan": lan, "r": r, "c": c, "t": t, "hat_giong": hg, "de_con_lai": len(con), "chi_so": idx, "de": con[idx]}
    kho.ghi("boc_de", nd)
    print(f"  Số bí mật của module (mở niêm phong): {r}")
    print(f"  Kiểm tra: SHA-256(số bí mật) = {hashlib.sha256(r.encode('utf-8')).hexdigest()} (phải trùng mã cam kết)")
    print(f"  Hạt giống bốc đề: {hg}")
    print(f"  ĐỀ ĐƯỢC BỐC: {con[idx]} (thứ {idx + 1} trong {len(con)} đề chưa dùng)")
    return nd


def doi_chieu_10_11(dd):
    """Chỉ cho kho diễn tập: dự đoán hôm nay phải trùng dự đoán đã lưu lúc chấm test cuối ngày 10/11."""
    p, mp = J(TEST_DIR, "test_predictions_theo_file.parquet"), J(TEST_DIR, "test_predictions_theo_file_meta.json")
    if not (os.path.exists(p) and os.path.exists(mp)):
        return {"trang_thai": "không có file dự đoán đã lưu"}
    if sha_file(p) != doc_json(mp).get("predictions_sha256"):
        return {"trang_thai": "file dự đoán đã lưu khác mã băm ngày 10/11"}
    luu = pd.read_parquet(p, columns=["src_row", "pred_HGB_B"])
    gop = dd[["src_row", "pred"]].merge(luu, on="src_row", how="left")
    thay = gop["pred_HGB_B"].notna()
    khop = int((gop["pred"][thay] == gop["pred_HGB_B"][thay]).sum())
    return {"trang_thai": "đã đối chiếu", "khop": khop, "tong": int(len(gop)), "khong_tim_thay": int((~thay).sum())}


def cham(kho, khoa, seal, ma_np, bk, nd_boc):
    lan, de = nd_boc["lan"], nd_boc["de"]
    d = next(x for x in bk["de"] if x["ten"] == de)
    tep = J(kho.dir, *d["tep"].split("/"))
    if not os.path.exists(tep) or sha_file(tep) != d["sha256"]:
        raise Dung(f"tệp đề {d['tep']} bị thiếu hoặc bị sửa (mã băm khác bảng kê). Không sửa gì thêm và báo cả nhóm: "
                   f"lần thi {lan} sẽ treo ở đề này cho tới khi khôi phục đúng tệp gốc, không được bốc đề khác thay")
    feats = seal["dac_trung"]
    m = nap_mo_hinh(khoa, feats)
    df = pd.read_parquet(tep, columns=feats + ["category", "src_row", "source_file"])
    print(f"  Đang chấm {de}: {len(df):,} dòng ...", flush=True)
    t0 = time.time()
    proba = m.predict_proba(df[feats].astype("float32"))
    giay = time.time() - t0
    pred = np.array(CATS, dtype=object)[proba.argmax(axis=1)]
    os.makedirs(kho.kq_dir, exist_ok=True)
    dd = pd.DataFrame({"src_row": df["src_row"].to_numpy(), "source_file": df["source_file"].to_numpy(),
                       "category": df["category"].to_numpy(), "pred": pred,
                       "p_max": proba.max(axis=1).astype("float32")})
    dd_p = J(kho.kq_dir, f"lan_{lan:03d}_{de}_du_doan.parquet")
    dd.to_parquet(dd_p, index=False)
    dd_sha = sha_file(dd_p)
    cs = tinh_chi_so(df["category"].to_numpy(), pred)
    dc = doi_chieu_10_11(dd) if kho.ten == "dien_tap" else None
    kq = {"kho": kho.ten, "lan": lan, "de": de, "de_sha256": d["sha256"], "ma_niem_phong": ma_np,
          "du_doan_sha256": dd_sha, "chi_so": cs, "doi_chieu_10_11": dc, "giay_du_doan": round(giay, 2), "luc": bay_gio()}
    kq_p = J(kho.kq_dir, f"lan_{lan:03d}_{de}.json")
    ghi_json(kq_p, kq)
    tom = {k: cs[k] for k in ("macro_f1", "accuracy", "bao_dong_gia", "ty_le_phat_hien", "dos_thanh_ddos") if k in cs}
    e = kho.ghi("ket_qua", {"lan": lan, "de": de, "du_doan_sha256": dd_sha, "ket_qua_sha256": sha_file(kq_p), "tom_tat": tom})
    return kq, e


def giay_chung_nhan(kho, seal, ma_np, lan, entries_lan, kq, e_cuoi):
    ck, ns, bd = (entries_lan[k]["noi_dung"] for k in ("cam_ket", "nhan_so", "boc_de"))
    cs = kq["chi_so"]
    gc = {"kho": kho.ten, "lan": lan, "luc": bay_gio(), "ma_niem_phong": ma_np, "bang_ke_sha256": seal["bang_ke_sha256"],
          "mo_hinh_sha256": seal["mo_hinh"]["sha256"], "c": ck["c"], "t": ns["t"], "nhap": ns["nhap"], "r": bd["r"],
          "hat_giong": bd["hat_giong"], "de_con_lai": bd["de_con_lai"], "chi_so": bd["chi_so"], "de": bd["de"],
          "de_sha256": kq["de_sha256"], "du_doan_sha256": kq["du_doan_sha256"],
          "ket_qua_sha256": e_cuoi["noi_dung"]["ket_qua_sha256"], "tom_tat": e_cuoi["noi_dung"]["tom_tat"],
          "doi_chieu_10_11": kq.get("doi_chieu_10_11"), "ma_cuoi_nhat_ky": e_cuoi["ma"], "dong_cuoi_nhat_ky": e_cuoi["i"]}
    p_json = J(kho.kq_dir, f"giay_chung_nhan_lan_{lan:03d}.json")
    ghi_json(p_json, gc)
    L = [f"GIẤY CHỨNG NHẬN LẦN THI {lan} - kho '{kho.ten}'",
         "(DIỄN TẬP: đề lấy từ test cuối đã chấm, KHÔNG phải kết quả chính thức)" if kho.ten == "dien_tap" else "",
         f"Thời điểm: {gc['luc']}", "",
         f"Mã niêm phong        : {ma_np}", f"Mô hình HGB_B        : {gc['mo_hinh_sha256']}",
         f"Bảng kê kho đề       : {gc['bang_ke_sha256']}", "",
         f"Mã cam kết (công bố TRƯỚC khi người chấm gõ chuỗi): {gc['c']}",
         f"Chuỗi người chấm gõ ({'tự động, chỉ dùng khi diễn tập' if gc['nhap'] == 'tu_dong' else 'gõ tay'}): {gc['t']}",
         f"Số bí mật của module (mở sau)                   : {gc['r']}",
         f"Hạt giống bốc đề                                : {gc['hat_giong']}",
         f"Đề được bốc: {gc['de']} (thứ {gc['chi_so'] + 1} trong {gc['de_con_lai']} đề chưa dùng), SHA-256 {gc['de_sha256']}", "",
         f"Kết quả trên {cs['so_dong']:,} dòng, {len(cs['lop'])} lớp ({', '.join(cs['lop'])}):",
         f"  Macro-F1 {cs['macro_f1']:.4f} | accuracy {cs['accuracy']:.4f}"
         + (f" | báo động giả {cs['bao_dong_gia']:.4f}" if "bao_dong_gia" in cs else "")
         + (f" | phát hiện tấn công {cs['ty_le_phat_hien']:.4f}" if "ty_le_phat_hien" in cs else "")
         + (f" | DoS bị đoán DDoS {cs['dos_thanh_ddos']:.4f}" if "dos_thanh_ddos" in cs else "")]
    for c, v in cs["theo_lop"].items():
        L.append(f"  {c:7s}: recall {v['recall']:.4f} | precision {v['precision']:.4f} | F1 {v['f1']:.4f} | {v['n']:,} dòng")
    dc = gc["doi_chieu_10_11"]
    if dc:
        L.append("")
        if dc.get("trang_thai") == "đã đối chiếu":
            L.append(f"Đối chiếu với dự đoán đã lưu ngày 10/11: trùng {dc['khop']:,}/{dc['tong']:,} dòng"
                     + (f", {dc['khong_tim_thay']:,} dòng không tìm thấy" if dc["khong_tim_thay"] else ""))
        else:
            L.append("Đối chiếu với dự đoán đã lưu ngày 10/11: " + dc.get("trang_thai", "?"))
    L += ["", f"Mã dòng cuối nhật ký (dòng {gc['dong_cuoi_nhat_ky']}): {gc['ma_cuoi_nhat_ky']}",
          "Gửi mã dòng cuối này cho thầy. Thầy kiểm tra bằng:",
          f"  python kiem_tra_phong_thi.py {kho.dir} --ma-cuoi {gc['ma_cuoi_nhat_ky']}"]
    p_txt = J(kho.kq_dir, f"giay_chung_nhan_lan_{lan:03d}.txt")
    with open(p_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(x for x in L) + "\n")
    print("\n" + VACH)
    print("\n".join(L))
    print(VACH)
    print("Đã lưu:", p_txt)
    return gc


def lenh_thi(a):
    kho, khoa = Kho(a.kho), doc_khoa()
    in_moi_truong()
    entries, seal, ma_np = kiem_tra_truoc_thi(kho, khoa)
    print(f"Kiểm tra trước khi thi: ĐẠT (mô hình, mã nguồn, môi trường, kho đề đúng như lúc niêm phong {ma_np[:16]}…)")
    bk = kho.bang_ke()
    tl = Kho.theo_lan(entries)
    # 1. hoàn tất các lần thi dở dang (không bao giờ bốc lại)
    for lan in sorted(tl):
        b = tl[lan]
        if "ket_qua" in b or "huy" in b:
            continue
        if "boc_de" in b:
            print(f"Lần thi {lan} đã bốc {b['boc_de']['noi_dung']['de']} nhưng chưa chấm xong: chấm tiếp đúng đề đó.")
            nd = b["boc_de"]["noi_dung"]
        elif "nhan_so" in b:
            print(f"Lần thi {lan} đã nhận chuỗi của người chấm nhưng chưa bốc: bốc tiếp bằng đúng chuỗi đã ghi.")
            r = doc_bi_mat(kho, lan, b["cam_ket"]["noi_dung"]["c"])
            nd = boc_de(kho, bk, seal, ma_np, lan, r, b["cam_ket"]["noi_dung"]["c"], b["nhan_so"]["noi_dung"]["t"])
        else:
            r = doc_bi_mat(kho, lan, b["cam_ket"]["noi_dung"]["c"])
            kho.ghi("huy", {"lan": lan, "r": r, "ly_do": "người chấm chưa gõ chuỗi; bỏ lần cam kết này, công bố số bí mật"})
            print(f"Lần thi {lan} dừng trước khi người chấm gõ chuỗi: đã hủy và công bố số bí mật trong nhật ký.")
            continue
        kq, e = cham(kho, khoa, seal, ma_np, bk, nd)
        giay_chung_nhan(kho, seal, ma_np, lan, Kho.theo_lan(kho.doc_nhat_ky())[lan], kq, e)
        return
    # 2. lần thi mới
    entries = kho.doc_nhat_ky()
    dung = Kho.de_da_dung(entries)
    con = [d["ten"] for d in bk["de"] if d["ten"] not in dung]
    if not con:
        raise Dung("kho đã hết đề chưa dùng")
    if a.so_tu_dong is not None and kho.ten != "dien_tap":
        raise Dung("chỉ kho diễn tập mới được nhập chuỗi tự động; thi thật thì người chấm phải gõ tay")
    lan = max(Kho.theo_lan(entries).keys(), default=0) + 1
    r = secrets.token_hex(32)
    c = hashlib.sha256(r.encode("utf-8")).hexdigest()
    os.makedirs(kho.bm_dir, exist_ok=True)
    with open(J(kho.bm_dir, f"lan_{lan}.txt"), "w", encoding="utf-8") as f:
        f.write(r)
        f.flush()
        os.fsync(f.fileno())
    kho.ghi("cam_ket", {"lan": lan, "c": c, "ma_niem_phong": ma_np, "de_con_lai": len(con)})
    print("\n" + VACH)
    print(f"LẦN THI {lan} | kho '{kho.ten}' | còn {len(con)} đề chưa dùng")
    print("MÃ CAM KẾT của module (người chấm chụp màn hình mã này TRƯỚC khi gõ chuỗi):")
    print(f"  {c}")
    print(VACH)
    if a.so_tu_dong is not None:
        t, nhap = a.so_tu_dong.strip(), "tu_dong"
        if not 4 <= len(t) <= 200:
            raise Dung("chuỗi tự động phải dài 4-200 ký tự")
        print(f"  (diễn tập) Chuỗi tự động: {t}")
    else:
        t, nhap = nhap_chuoi(), "ban_phim"
    kho.ghi("nhan_so", {"lan": lan, "t": t, "nhap": nhap})
    nd = boc_de(kho, bk, seal, ma_np, lan, r, c, t)
    kq, e = cham(kho, khoa, seal, ma_np, bk, nd)
    giay_chung_nhan(kho, seal, ma_np, lan, Kho.theo_lan(kho.doc_nhat_ky())[lan], kq, e)


# ------------------------------------------------------------------ tổng hợp, trạng thái
def lenh_tong_hop(a):
    kho = Kho(a.kho)
    entries = kho.doc_nhat_ky()
    rows, lech = [], []
    for e in entries:
        if e["loai"] != "ket_qua":
            continue
        nd = e["noi_dung"]
        p = J(kho.kq_dir, f"lan_{nd['lan']:03d}_{nd['de']}.json")
        if not os.path.exists(p) or sha_file(p) != nd["ket_qua_sha256"]:
            raise Dung(f"file kết quả lần {nd['lan']} bị thiếu hoặc bị sửa")
        kq = doc_json(p)
        cs = kq["chi_so"]
        r = {"lan": nd["lan"], "de": nd["de"], "macro_f1": cs["macro_f1"], "accuracy": cs["accuracy"],
             "bao_dong_gia": cs.get("bao_dong_gia"), "ty_le_phat_hien": cs.get("ty_le_phat_hien"),
             "dos_thanh_ddos": cs.get("dos_thanh_ddos")}
        for c, v in cs["theo_lop"].items():
            r["recall_" + c] = v["recall"]
        dc = kq.get("doi_chieu_10_11")
        if dc is not None:                       # chỉ kho diễn tập có đối chiếu với dự đoán ngày 10/11
            if dc.get("trang_thai") == "đã đối chiếu":
                r["trung_10_11"] = f"{dc['khop']}/{dc['tong']}"
                if dc["khop"] != dc["tong"]:
                    lech.append(nd["lan"])
            else:
                r["trung_10_11"] = str(dc.get("trang_thai", "?"))
                lech.append(nd["lan"])
        rows.append(r)
    if not rows:
        raise Dung("chưa có lần thi nào có kết quả")
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("lan", "de", "trung_10_11")]
    tk = {}
    for c in cols:
        v = df[c].dropna().astype(float)
        if len(v):
            tk[c] = {"trung_binh": round(float(v.mean()), 6), "do_lech": round(float(v.std(ddof=1)), 6) if len(v) > 1 else None,
                     "nho_nhat": round(float(v.min()), 6), "lon_nhat": round(float(v.max()), 6), "so_de": int(len(v))}
    print(f"TỔNG HỢP kho '{kho.ten}': {len(df)} lần thi" + (" (DIỄN TẬP, không phải kết quả chính thức)" if kho.ten == "dien_tap" else ""))
    gon = [c for c in ("lan", "de", "macro_f1", "accuracy", "bao_dong_gia", "ty_le_phat_hien", "dos_thanh_ddos",
                       "trung_10_11") if c in df.columns]          # bảng gọn cho vừa terminal; recall từng lớp ở bảng dưới
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df[gon].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nchỉ số                trung bình   độ lệch    nhỏ nhất   lớn nhất")
    for c, s in tk.items():
        dl = f"{s['do_lech']:.4f}" if s["do_lech"] is not None else "   -  "
        print(f"{c:20s}  {s['trung_binh']:10.4f}  {dl:>8s}  {s['nho_nhat']:9.4f}  {s['lon_nhat']:9.4f}")
    if "trung_10_11" in df.columns:
        if lech:
            print(f"\nCẢNH BÁO: lần {', '.join(str(x) for x in lech)} có dự đoán KHÁC dự đoán đã lưu ngày 10/11 "
                  "(hoặc không đối chiếu được). Dừng lại, chụp màn hình gửi lại.")
        else:
            print(f"\nĐối chiếu với dự đoán đã lưu ngày 10/11: cả {len(df)} lần đều trùng 100%. "
                  "Máy hôm nay cho đúng dự đoán như lúc chấm test cuối.")
    df.to_csv(J(kho.dir, "tong_hop.csv"), index=False, encoding="utf-8-sig")
    ghi_json(J(kho.dir, "tong_hop.json"), {"kho": kho.ten, "luc": bay_gio(), "so_lan": int(len(df)), "thong_ke": tk,
                                           "ma_cuoi_nhat_ky": entries[-1]["ma"], "cac_lan": rows})
    print("\nĐã lưu:", J(kho.dir, "tong_hop.csv"), "và tong_hop.json")


def lenh_trang_thai(a):
    kho = Kho(a.kho)
    bk = kho.bang_ke()
    entries = kho.doc_nhat_ky()
    seals = [e for e in entries if e["loai"] == "niem_phong"]
    dung = Kho.de_da_dung(entries)
    print(f"Kho '{kho.ten}': {len(bk['de'])} đề | đã dùng {len(dung)} | còn {len(bk['de']) - len(dung)}")
    print("Mã bảng kê:", sha_file(kho.bang_ke_p))
    print("Mã niêm phong:", seals[-1]["noi_dung"]["ma_niem_phong"] if seals else "CHƯA NIÊM PHONG")
    print(f"Nhật ký: {len(entries)} dòng, móc xích ĐẠT" + (f", mã dòng cuối {entries[-1]['ma']}" if entries else ""))
    for e in entries:
        if e["loai"] in ("ket_qua", "huy"):
            nd = e["noi_dung"]
            print(f"  lần {nd['lan']}: " + (f"{nd['de']} Macro-F1 {nd['tom_tat']['macro_f1']:.4f}" if e["loai"] == "ket_qua" else "HỦY"))


def main():
    ap = argparse.ArgumentParser(description="Phòng thi kín cho mô hình HGB_B đã khóa")
    sub = ap.add_subparsers(dest="lenh", required=True)
    s = sub.add_parser("tao-kho-dien-tap")
    s.add_argument("--so-de", type=int, default=10)
    s.add_argument("--dong-moi-lop", type=int, default=5000)
    s.add_argument("--hat-giong", type=int, default=20261118)
    s = sub.add_parser("niem-phong")
    s.add_argument("--kho", required=True)
    s.add_argument("--ly-do")
    s = sub.add_parser("thi")
    s.add_argument("--kho", required=True)
    s.add_argument("--so-tu-dong", help="chỉ dùng cho kho diễn tập")
    for n in ("tong-hop", "trang-thai"):
        sub.add_parser(n).add_argument("--kho", required=True)
    a = ap.parse_args()
    try:
        {"tao-kho-dien-tap": lenh_tao_kho_dien_tap, "niem-phong": lenh_niem_phong, "thi": lenh_thi,
         "tong-hop": lenh_tong_hop, "trang-thai": lenh_trang_thai}[a.lenh](a)
    except Dung as e:
        print("\nDỪNG:", e)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nĐã dừng giữa chừng. Chạy lại đúng lệnh vừa rồi: lần thi dở dang sẽ được xử lý tiếp, không bốc lại.")
        sys.exit(1)


if __name__ == "__main__":
    main()
