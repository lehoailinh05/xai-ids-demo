# -*- coding: utf-8 -*-
r"""QUẢN TRỊ PHÒNG THI WEB. Chạy trên máy nhóm, TRƯỚC khi đưa demo lên web. Mọi thứ ghi vào thư mục phòng
(mặc định <thư mục demo>\phong_thi_web). Không ghi gì vào test_moi, tach_file, processed, phong_thi.

  python quan_tri_phong_thi.py khoi-tao --mo-hinh HGB_B=D:\doan\tach_file\model_HGB_B.joblib ^
         --sha256 HGB_B=308e1bff5443d10c690ad1146c4cc0a8940e5db3021c53caf7aa82345908c837
  python quan_tri_phong_thi.py tao-kho --tu D:\doan\test_moi\test_theo_file.parquet --so-de 40 --dong-moi-lop 1000
  python quan_tri_phong_thi.py doi-chieu-train --tu D:\doan\tach_file\train.parquet      (tùy chọn)
  python quan_tri_phong_thi.py niem-phong
  python quan_tri_phong_thi.py thu-nhanh          thử một lần nộp và một lần bốc trên bản nháp (không ghi vào sổ thật)
  python quan_tri_phong_thi.py trang-thai
  python quan_tri_phong_thi.py tao-khoa           in một khóa bí mật để dán vào Secrets của web

Sau khi niêm phong thì không sửa phong.json, mô hình, kho đề, tệp đối chiếu, hay mã lõi phong_thi_kin: phòng sẽ tự
khóa thi. Muốn đổi thì mở phòng mới: thêm --mo-phong-moi --ly-do "..." (sổ cũ vẫn giữ nguyên ở thư mục trạng thái cũ).
"""
import argparse
import datetime
import json
import os
import secrets
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from phong_thi_kin import PHIEN_BAN  # noqa: E402
from phong_thi_kin.chung import (LoiPhong, bay_gio, doc_json, ghi_json, ghi_nguyen_tu, json_dep, nen, sha_bytes,  # noqa: E402
                                 sha_file)
from phong_thi_kin.mo_hinh import QUY_TAC, doc_byte_mo_hinh  # noqa: E402

J = os.path.join
VACH = "=" * 72


class Dung(Exception):
    pass


def doc(p):
    with open(p, "rb") as f:
        return f.read()


def kiem_chua_niem_phong(goc, a):
    p = J(goc, "niem_phong.json")
    if not os.path.exists(p):
        return
    if not getattr(a, "mo_phong_moi", False):
        raise Dung("phòng đã niêm phong. Sửa nữa thì phòng tự khóa thi. Muốn đổi thì chạy lại lệnh này kèm "
                   "--mo-phong-moi --ly-do \"...\" (mở phòng mới, sổ cũ vẫn giữ).")
    if not getattr(a, "ly_do", None):
        raise Dung("mở phòng mới phải ghi lý do: --ly-do \"...\"")
    ma = sha_bytes(doc(p))
    os.makedirs(J(goc, "niem_phong_cu"), exist_ok=True)
    shutil.move(p, J(goc, "niem_phong_cu", f"niem_phong_{ma[:12]}.json"))
    print(f"Đã cất niêm phong cũ ({ma[:12]}…) vào niem_phong_cu\\. Lý do: {a.ly_do}")


def ghi_nhat_ky_doc(goc, nguon, muc_dich):
    import getpass
    import platform
    try:
        ai = getpass.getuser()
    except Exception:
        ai = "?"
    with open(J(goc, "nhat_ky_doc_nguon.txt"), "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | máy {platform.node()} | người dùng {ai} | "
                f"đọc {nguon} | {muc_dich}\n")


def doc_bang_tep(path, cot=None):
    import pandas as pd
    if path.lower().endswith(".parquet"):
        return pd.read_parquet(path, columns=cot)
    df = pd.read_csv(path, low_memory=False)
    return df[cot] if cot else df


# ------------------------------------------------------------------ khởi tạo
def lenh_khoi_tao(a, goc):
    kiem_chua_niem_phong(goc, a)
    import joblib
    mong = dict(x.split("=", 1) for x in (a.sha256 or []))
    ds, dac_trung, lop = [], None, None
    for x in a.mo_hinh:
        if "=" not in x:
            raise Dung("--mo-hinh phải có dạng TEN=duong_dan")
        ten, p = x.split("=", 1)
        if not os.path.exists(p):
            raise Dung(f"không thấy tệp mô hình {p}")
        b = doc_byte_mo_hinh(p)
        h = sha_bytes(b)
        if ten in mong and mong[ten].lower() != h:
            raise Dung(f"mô hình {ten}: SHA-256 {h} KHÁC mã mong đợi {mong[ten]}. Dừng, không dùng tệp này.")
        import io
        m = joblib.load(io.BytesIO(b))
        fn = getattr(m, "feature_names_in_", None)
        if fn is None:
            raise Dung(f"mô hình {ten} không lưu tên đặc trưng (feature_names_in_)")
        fn, cl = [str(v) for v in fn], [str(v) for v in m.classes_]
        if dac_trung is None:
            dac_trung, lop = fn, cl
        elif fn != dac_trung or cl != lop:
            raise Dung(f"mô hình {ten} khác đặc trưng hoặc lớp so với mô hình đầu tiên")
        ra = J(goc, "mo_hinh", f"{ten}.joblib.gz")
        ghi_nguyen_tu(ra, nen(b))
        ds.append({"ten": ten, "tep": f"mo_hinh/{ten}.joblib.gz", "sha256": h, "kieu": "sklearn_joblib",
                   "quy_tac": a.quy_tac, "quy_tac_chu": QUY_TAC[a.quy_tac], "cho_tai": not a.khong_cho_tai,
                   "nguon": os.path.abspath(p), "byte": len(b), "mo_ta": ""})
        print(f"  {ten}: {len(b) / 1e6:.1f} MB, SHA-256 {h}" + (" (khớp mã mong đợi)" if ten in mong else ""))
    cap = [x.split(":", 1) for x in (a.cap_nham or "").split(",") if ":" in x]
    ch = {"phien_ban": PHIEN_BAN, "ten_phong": a.ten_phong, "mo_ta": a.mo_ta, "dac_trung": dac_trung,
          "cot_nhan": a.cot_nhan, "lop": lop, "lop_lanh": a.lop_lanh, "cap_nham": cap, "mo_hinh": ds,
          "gioi_han": {"dung_luong_mb": 20, "so_dong_toi_da": 300000, "phut_het_han": 30, "cam_ket_mo_toi_da": 20},
          "doi_chieu_train": None, "luc_tao": bay_gio()}
    cu = J(goc, "phong.json")
    if os.path.exists(cu):
        dc = doc_json(cu).get("doi_chieu_train")
        if dc and os.path.exists(J(goc, *dc["tep"].split("/"))):
            ch["doi_chieu_train"] = dc
    ghi_json(cu, ch)
    print(f"Đã ghi {cu}: {len(dac_trung)} đặc trưng, {len(lop)} lớp ({', '.join(lop)}).")
    print("Bước tiếp: tao-kho (nếu muốn có kho đề để bốc), doi-chieu-train (tùy chọn), rồi niem-phong.")


# ------------------------------------------------------------------ kho đề
def lenh_tao_kho(a, goc):
    kiem_chua_niem_phong(goc, a)
    import numpy as np
    ch = doc_json(J(goc, "phong.json"))
    feats, cot_nhan = ch["dac_trung"], ch["cot_nhan"]
    kd = J(goc, "kho")
    if os.path.exists(J(kd, "bang_ke.json")) and not a.ghi_de:
        raise Dung(f"đã có kho ở {kd}. Muốn làm lại thì thêm --ghi-de (kho cũ bị xóa).")
    if not os.path.exists(a.tu):
        raise Dung(f"không thấy {a.tu}")
    sha_nguon = sha_file(a.tu)
    ghi_nhat_ky_doc(goc, a.tu, f"dựng kho đề diễn tập cho phòng thi web ({a.so_de} đề x {a.dong_moi_lop} dòng mỗi lớp)")
    import pandas as pd
    df = doc_bang_tep(a.tu)
    thieu = [c for c in feats + [cot_nhan] if c not in df.columns]
    if thieu:
        raise Dung("tệp nguồn thiếu cột: " + ", ".join(thieu))
    lop = [x.strip() for x in a.lop.split(",")] if a.lop else [c for c in ch["lop"] if (df[cot_nhan] == c).any()]
    giu = [c for c in (a.giu_cot.split(",") if a.giu_cot else ["src_row", "source_file"]) if c and c in df.columns]
    cot_tep = a.cot_tep if a.cot_tep in df.columns else None
    df = df[df[cot_nhan].isin(lop)][feats + [cot_nhan] + giu].reset_index(drop=True)
    rng = np.random.default_rng(a.hat_giong)
    phan = [[] for _ in range(a.so_de)]
    for c in lop:
        sub = df[df[cot_nhan] == c]
        can = a.so_de * a.dong_moi_lop
        if len(sub) < can:
            raise Dung(f"lớp {c} chỉ có {len(sub):,} dòng, cần {can:,} (giảm --so-de hoặc --dong-moi-lop)")
        s = sub.iloc[rng.permutation(len(sub))[:can]].copy()
        if cot_tep:
            s["_k"] = rng.random(len(s))
            s = s.sort_values([cot_tep, "_k"], kind="mergesort").drop(columns="_k")
        g = np.arange(len(s)) % a.so_de
        for k in range(a.so_de):
            phan[k].append(s[g == k])
    if os.path.exists(kd):
        shutil.rmtree(kd)
    os.makedirs(J(kd, "de"))
    ds = []
    for k in range(a.so_de):
        ten = f"de_{k + 1:03d}"
        p = pd.concat(phan[k])
        p = (p.sort_values("src_row") if "src_row" in p.columns else p).reset_index(drop=True)
        b = nen(p.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        ghi_nguyen_tu(J(kd, "de", ten + ".csv.gz"), b)
        ds.append({"ten": ten, "tep": f"kho/de/{ten}.csv.gz", "sha256": sha_bytes(b), "so_dong": int(len(p)),
                   "theo_lop": {c: int((p[cot_nhan] == c).sum()) for c in lop},
                   "so_tep_nguon": int(p[cot_tep].nunique()) if cot_tep else None})
    bk = {"phien_ban": PHIEN_BAN, "ten_kho": a.ten_kho, "mo_ta": a.mo_ta, "lop": lop, "so_de": a.so_de,
          "dong_moi_lop": a.dong_moi_lop, "hat_giong_chia": a.hat_giong,
          "nguon": {"tep": os.path.basename(a.tu), "sha256": sha_nguon},
          "cach_chia": ("mỗi lớp: hoán vị ngẫu nhiên, " + (f"xếp theo {cot_tep} rồi " if cot_tep else "")
                        + "chia lần lượt cho các đề"),
          "cot_giu_them": giu, "luc": bay_gio(), "de": ds}
    ghi_json(J(kd, "bang_ke.json"), bk)
    print(f"Đã tạo kho: {a.so_de} đề x {len(lop)} lớp x {a.dong_moi_lop:,} dòng; mã bảng kê "
          f"{sha_file(J(kd, 'bang_ke.json'))}")
    print("Bước tiếp: niem-phong.")


def lenh_doi_chieu_train(a, goc):
    kiem_chua_niem_phong(goc, a)
    import numpy as np
    from phong_thi_kin.du_lieu import DINH_NGHIA_TRUNG, bam_dong
    p_ch = J(goc, "phong.json")
    ch = doc_json(p_ch)
    ghi_nhat_ky_doc(goc, a.tu, "tính mã từng dòng train để báo dòng 'đã thấy' trong bài thi (không lưu dữ liệu train)")
    df = doc_bang_tep(a.tu, ch["dac_trung"])
    h = np.unique(bam_dong(df[ch["dac_trung"]]))
    ra = J(goc, "doi_chieu", "train_bam.npy")
    os.makedirs(os.path.dirname(ra), exist_ok=True)
    np.save(ra, h.astype(np.uint64), allow_pickle=False)
    ch["doi_chieu_train"] = {"tep": "doi_chieu/train_bam.npy", "sha256": sha_file(ra), "so_dong_train": int(len(df)),
                             "so_vector_khac_nhau": int(len(h)), "nguon": {"tep": os.path.basename(a.tu),
                                                                          "sha256": sha_file(a.tu)},
                             "dinh_nghia": DINH_NGHIA_TRUNG}
    ghi_json(p_ch, ch)
    print(f"Đã ghi {ra}: {len(df):,} dòng train, {len(h):,} vector khác nhau ({os.path.getsize(ra) / 1e6:.1f} MB).")


# ------------------------------------------------------------------ niêm phong
def lenh_niem_phong(a, goc):
    kiem_chua_niem_phong(goc, a)
    from phong_thi_kin.phong import ma_nguon_hien_tai, moi_truong
    p_ch = J(goc, "phong.json")
    if not os.path.exists(p_ch):
        raise Dung("chưa có phong.json (chạy khoi-tao trước)")
    ch_b = doc(p_ch)
    ch = json.loads(ch_b.decode("utf-8"))
    for m in ch["mo_hinh"]:
        if sha_bytes(doc_byte_mo_hinh(J(goc, *m["tep"].split("/")))) != m["sha256"]:
            raise Dung(f"tệp mô hình {m['ten']} khác mã ghi trong phong.json")
    bk_sha, kho = None, None
    p_bk = J(goc, "kho", "bang_ke.json")
    if os.path.exists(p_bk):
        bk = doc_json(p_bk)
        for d in bk["de"]:
            if sha_file(J(goc, *d["tep"].split("/"))) != d["sha256"]:
                raise Dung(f"tệp đề {d['ten']} khác mã trong bảng kê")
        bk_sha, kho = sha_file(p_bk), {"ten_kho": bk.get("ten_kho"), "so_de": len(bk["de"]), "lop": bk.get("lop")}
    dc_sha = None
    if ch.get("doi_chieu_train"):
        p = J(goc, *ch["doi_chieu_train"]["tep"].split("/"))
        dc_sha = sha_file(p)
        if dc_sha != ch["doi_chieu_train"]["sha256"]:
            raise Dung("tệp đối chiếu train khác mã ghi trong phong.json")
    np_obj = {"phien_ban": PHIEN_BAN, "luc": bay_gio(), "ly_do": a.ly_do, "phong_sha256": sha_bytes(ch_b), "phong": ch,
              "mo_hinh": [{"ten": m["ten"], "sha256": m["sha256"]} for m in ch["mo_hinh"]],
              "bang_ke_sha256": bk_sha, "kho": kho, "doi_chieu_train_sha256": dc_sha,
              "ma_nguon": ma_nguon_hien_tai(), "moi_truong": moi_truong()}
    b = json_dep(np_obj).encode("utf-8")
    ghi_nguyen_tu(J(goc, "niem_phong.json"), b)
    ma = sha_bytes(b)
    print(VACH)
    print("ĐÃ NIÊM PHONG PHÒNG THI WEB")
    for m in np_obj["mo_hinh"]:
        print(f"  Mô hình {m['ten']:10s}: {m['sha256']}")
    if bk_sha:
        print(f"  Bảng kê kho đề    : {bk_sha} ({kho['so_de']} đề)")
    print(f"  MÃ NIÊM PHONG     : {ma}")
    print(VACH)
    print("Ghi mã niêm phong này vào báo cáo và gửi cho người ngoài nhóm giữ TRƯỚC khi đưa lên web.")
    print("Từ giờ không sửa thư mục phòng và các tệp trong phong_thi_kin (__init__, chung, so, cham, mo_hinh, du_lieu, phong).")


# ------------------------------------------------------------------ thử, trạng thái, khóa
def lenh_thu_nhanh(a, goc):
    from phong_thi_kin.phong import PhongThi
    tam = tempfile.mkdtemp(prefix="thu_phong_")
    try:
        p = PhongThi(goc, trang_thai=tam, khoa_bi_mat=secrets.token_hex(32))
        print("Mở phòng (bản nháp):", "ĐẠT" if not p.chi_doc else "KHÓA THI: " + p.chi_doc)
        for x in p.canh_bao:
            print("  " + x)
        mau = a.mau or J(HERE, "data_sample", "sample_demo_by_class_with_label.csv")
        if os.path.exists(mau):
            g = p.nop_de(doc(mau), os.path.basename(mau), "thử nhanh", "quản trị", False)
            for ten, v in g["ket_qua"]["theo_mo_hinh"].items():
                print(f"  Nộp {os.path.basename(mau)}: {ten} Macro-F1 {v['chi_so']['macro_f1']:.4f} "
                      f"trên {v['chi_so']['so_dong']} dòng")
        else:
            print("  (không thấy tệp mẫu để thử nộp:", mau, ")")
        if p.de:
            l = p.bat_dau_boc(nguoi_boc="quản trị")
            g = p.nhan_chuoi(l["ma_thi"], "thu nhanh " + secrets.token_hex(4))
            v = next(iter(g["ket_qua"]["theo_mo_hinh"].values()))
            print(f"  Bốc thử: {g['boc_de']['de']}, Macro-F1 {v['chi_so']['macro_f1']:.4f}")
        sys.path.insert(0, HERE)
        import kiem_tra_phong_thi_web as kt
        from phong_thi_kin.kiem import lay_tep_cua
        kq = kt.kiem_tra(p.so.van_ban(), p.niem_phong_bytes, p.bang_ke_bytes, p.phong_bytes, lay_tep=lay_tep_cua(p))
        print(f"  Script kiểm tra độc lập trên sổ nháp: {kq.dem('ĐẠT')} ĐẠT, {kq.dem('SAI')} SAI, {kq.dem('LƯU Ý')} LƯU Ý")
        if p.dong_bo:
            p.dong_bo.thoi()
    finally:
        shutil.rmtree(tam, ignore_errors=True)
    print("Bản nháp đã xóa; sổ thật chưa có dòng nào từ lệnh này.")


def lenh_trang_thai(a, goc):
    print("Thư mục phòng:", goc)
    for ten in ("phong.json", "niem_phong.json", "kho/bang_ke.json", "doi_chieu/train_bam.npy"):
        p = J(goc, *ten.split("/"))
        print(f"  {ten:24s}: " + (f"có, SHA-256 {sha_file(p)}" if os.path.exists(p) else "chưa có"))
    tt = os.environ.get("PHONG_THI_TRANG_THAI") or J(goc, "trang_thai")
    if os.path.isdir(tt):
        for d in sorted(os.listdir(tt)):
            p = J(tt, d, "nhat_ky.jsonl")
            if os.path.exists(p):
                n = sum(1 for _ in open(p, encoding="utf-8"))
                print(f"  sổ {d}: {n} dòng")


def lenh_tao_khoa(a, goc):
    k = secrets.token_hex(32)
    print("Khóa bí mật mới (giữ kín, KHÔNG đưa lên GitHub):")
    print(f'  PHONG_THI_KHOA = "{k}"')
    print("Dán dòng trên vào Secrets của Streamlit Community Cloud (hoặc .streamlit/secrets.toml trên máy).")
    print("Đặt một lần rồi giữ nguyên: đổi khóa thì các lượt bốc đang chờ chuỗi không mở được cam kết.")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Quản trị phòng thi web")
    ap.add_argument("--phong", default=os.environ.get("PHONG_THI_WEB") or J(HERE, "phong_thi_web"))
    sub = ap.add_subparsers(dest="lenh", required=True)

    def moi_phong(s):
        s.add_argument("--mo-phong-moi", action="store_true")
        s.add_argument("--ly-do")
    s = sub.add_parser("khoi-tao")
    s.add_argument("--mo-hinh", action="append", required=True, help="TEN=duong_dan (lặp lại được)")
    s.add_argument("--sha256", action="append", help="TEN=mã mong đợi")
    s.add_argument("--ten-phong", default="Phòng thi kín cho mô hình phát hiện xâm nhập IoT (CICIoT2023)")
    s.add_argument("--mo-ta", default="Đồ án tốt nghiệp nhóm 01, Đại học Thăng Long. Mô hình HGB_B đã khóa ngày "
                                      "08/11/2026, không huấn luyện lại.")
    s.add_argument("--cot-nhan", default="category")
    s.add_argument("--lop-lanh", default="Benign")
    s.add_argument("--cap-nham", default="DoS:DDoS")
    s.add_argument("--quy-tac", default="argmax_proba_float32", choices=sorted(QUY_TAC))
    s.add_argument("--khong-cho-tai", action="store_true", help="không cho tải tệp mô hình từ web")
    moi_phong(s)
    s = sub.add_parser("tao-kho")
    s.add_argument("--tu", required=True)
    s.add_argument("--so-de", type=int, default=40)
    s.add_argument("--dong-moi-lop", type=int, default=1000)
    s.add_argument("--lop", help="ví dụ Benign,DDoS,DoS,Mirai (mặc định: mọi lớp có trong tệp)")
    s.add_argument("--cot-tep", default="source_file")
    s.add_argument("--giu-cot")
    s.add_argument("--hat-giong", type=int, default=20261123)
    s.add_argument("--ten-kho", default="Kho đề diễn tập (web), lấy từ test cuối đã chấm 10/11/2026, không tính điểm")
    s.add_argument("--mo-ta", default="Đề diễn tập: lấy từ test tách theo tệp đã chấm một lần ngày 10/11/2026, nên KHÔNG "
                                      "phải kết quả mới và không tính điểm; kho này để mọi người tự bốc và kiểm tra cơ chế "
                                      "phòng thi. Kết quả thi thật là đợt 19/11 trên 30 tệp dự phòng.")
    s.add_argument("--ghi-de", action="store_true")
    moi_phong(s)
    s = sub.add_parser("doi-chieu-train")
    s.add_argument("--tu", required=True)
    moi_phong(s)
    s = sub.add_parser("niem-phong")
    moi_phong(s)
    s = sub.add_parser("thu-nhanh")
    s.add_argument("--mau")
    sub.add_parser("trang-thai")
    sub.add_parser("tao-khoa")
    a = ap.parse_args()
    goc = os.path.abspath(a.phong)
    os.makedirs(goc, exist_ok=True)
    try:
        {"khoi-tao": lenh_khoi_tao, "tao-kho": lenh_tao_kho, "doi-chieu-train": lenh_doi_chieu_train,
         "niem-phong": lenh_niem_phong, "thu-nhanh": lenh_thu_nhanh, "trang-thai": lenh_trang_thai,
         "tao-khoa": lenh_tao_khoa}[a.lenh](a, goc)
    except (Dung, LoiPhong) as e:
        print("\nDỪNG:", getattr(e, "thong_bao", None) or e)
        sys.exit(1)


if __name__ == "__main__":
    main()
