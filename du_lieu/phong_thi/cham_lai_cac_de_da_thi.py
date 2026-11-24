# -*- coding: utf-8 -*-
r"""CHẤM LẠI ĐỘC LẬP các đề đã thi trong phòng thi kín (20/11/2026).

Cách chạy (máy nhóm):   python D:\doan\phong_thi\cham_lai_cac_de_da_thi.py
Máy khác (Hoàng, Huy):  python cham_lai_cac_de_da_thi.py --kho <thư mục that> --mo-hinh <đường dẫn model_HGB_B.joblib>

Không gọi mã thi của nhóm (phong_thi.py). Với mỗi lần thi trong nhật ký, script:
  1. kiểm mã SHA-256 của tệp đề (so bảng kê) và của mô hình (so niêm phong);
  2. cho mô hình dự đoán lại toàn bộ đề, so từng dòng với dự đoán đã lưu lúc thi;
  3. tính lại các chỉ số bằng sklearn.metrics (cách tính viết độc lập với module) và so với file kết quả và nhật ký.
CHỈ mở các đề đã bốc trong nhật ký; không mở các đề còn niêm phong. Không ghi gì vào thư mục kho;
kết quả lưu ở <thư mục phong_thi>\phan_tich\cham_lai_<thời điểm>.txt
"""
import argparse, datetime, hashlib, json, os, platform, sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

J = os.path.join
LOP_DE = ["Benign", "DDoS", "DoS", "Mirai"]
DUNG_SAI = 1e-6          # module làm tròn chỉ số đến 6 chữ số


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def doc_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def ghi_nhat_ky_doc(goc, script, cac_de, muc_dich):
    """Kỷ luật dữ liệu: mọi lần đọc kho đề đều ghi lại ai, lúc nào, để làm gì (ngoài thư mục kho)."""
    import getpass, platform
    try:
        ai = getpass.getuser()
    except Exception:
        ai = "?"
    os.makedirs(J(goc, "phan_tich"), exist_ok=True)
    with open(J(goc, "phan_tich", "nhat_ky_doc_kho.txt"), "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | máy {platform.node()} | người dùng {ai} | {script} | "
                f"đọc {len(cac_de)} đề đã thi: {', '.join(sorted(cac_de))} | mục đích: {muc_dich}\n")


def main():
    ap = argparse.ArgumentParser(description="Chấm lại độc lập các đề đã thi")
    ap.add_argument("--kho", default=r"D:\doan\phong_thi\that", help="thư mục kho thi")
    ap.add_argument("--mo-hinh", help="đường dẫn mô hình nếu khác đường dẫn ghi trong niêm phong")
    a = ap.parse_args()
    K = a.kho
    import numpy as np, pandas as pd, sklearn, joblib
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    out = []

    def p(x=""):
        print(x)
        out.append(x)

    p(f"CHẤM LẠI ĐỘC LẬP - kho {os.path.abspath(K)} - {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    p(f"Máy: {platform.node()} | Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} "
      f"| scikit-learn {sklearn.__version__} | joblib {joblib.__version__}")
    E = [json.loads(l) for l in open(J(K, "nhat_ky.jsonl"), encoding="utf-8") if l.strip()]
    seal = doc_json(J(K, "niem_phong.json"))
    bk = doc_json(J(K, "bang_ke.json"))
    sha_de = {d["ten"]: (d["sha256"], d["tep"]) for d in bk["de"]}
    feats = list(seal["dac_trung"])
    mh = seal["mo_hinh"]
    duong_mh = a.mo_hinh or mh["tep"]
    if not os.path.exists(duong_mh):
        sys.exit(f"DỪNG: không thấy mô hình {duong_mh}. Chạy lại kèm --mo-hinh <đường dẫn>.")
    if sha_file(duong_mh) != mh["sha256"]:
        sys.exit("DỪNG: mô hình KHÁC mã băm trong niêm phong: không chấm lại bằng mô hình này.")
    m = joblib.load(duong_mh)
    lop_mh = np.array([str(c) for c in m.classes_], dtype=object)
    p(f"Mô hình khớp niêm phong ({mh['sha256'][:16]}…); {len(feats)} đặc trưng; {len(lop_mh)} lớp.")

    kq_lan = [e["noi_dung"] for e in E if e.get("loai") == "ket_qua"]
    da_boc = {e["noi_dung"]["de"] for e in E if e.get("loai") == "boc_de"}
    ghi_nhat_ky_doc(os.path.dirname(os.path.abspath(K)), "cham_lai_cac_de_da_thi.py", da_boc, "chấm lại độc lập")
    p(f"Nhật ký có {len(kq_lan)} lần thi có kết quả; chỉ mở {len(da_boc)} đề đã bốc, không mở {len(sha_de) - len(da_boc)} đề còn niêm phong.")
    p("")
    p(f"{'lần':>4} {'đề':7} {'dòng':>7} {'mã đề':>6} {'dự đoán trùng':>15} {'chỉ số khớp':>11} {'Macro-F1 tính lại':>18} {'Macro-F1 nhật ký':>17}")
    so_dat = 0
    for nd in kq_lan:
        lan, de = nd["lan"], nd["de"]
        assert de in da_boc, f"đề {de} không có trong các đề đã bốc"     # chặn mở nhầm đề còn niêm phong
        sha, tep = sha_de[de]
        p_de = J(K, *tep.split("/"))
        dung_ma = os.path.exists(p_de) and sha_file(p_de) == sha
        if not dung_ma:
            p(f"{lan:>4} {de:7} {'-':>7} {'KHÁC':>6}  -> tệp đề thiếu hoặc khác bảng kê, bỏ qua")
            continue
        df = pd.read_parquet(p_de, columns=["src_row", "category"] + feats)
        proba = m.predict_proba(df[feats].astype("float32"))
        pred = lop_mh[proba.argmax(axis=1)]
        luu = pd.read_parquet(J(K, "ket_qua", f"lan_{lan:03d}_{de}_du_doan.parquet"), columns=["src_row", "pred"])
        gop = pd.DataFrame({"src_row": df["src_row"].to_numpy(), "moi": pred}).merge(luu, on="src_row", how="left")
        trung = int((gop["moi"] == gop["pred"]).sum())
        y = df["category"].astype(str).to_numpy()
        q = pred.astype(str)
        lop = [c for c in LOP_DE if (y == c).any()]
        tinh = {"macro_f1": f1_score(y, q, labels=lop, average="macro", zero_division=0), "accuracy": accuracy_score(y, q),
                "bao_dong_gia": float((q[y == "Benign"] != "Benign").mean()),
                "ty_le_phat_hien": float((q[y != "Benign"] != "Benign").mean()),
                "dos_thanh_ddos": float((q[y == "DoS"] == "DDoS").mean())}
        for c, r, pr, f in zip(lop, recall_score(y, q, labels=lop, average=None, zero_division=0),
                               precision_score(y, q, labels=lop, average=None, zero_division=0),
                               f1_score(y, q, labels=lop, average=None, zero_division=0)):
            tinh[f"recall_{c}"], tinh[f"precision_{c}"], tinh[f"f1_{c}"] = r, pr, f
        cs = doc_json(J(K, "ket_qua", f"lan_{lan:03d}_{de}.json"))["chi_so"]
        luu_cs = {k: cs[k] for k in ("macro_f1", "accuracy", "bao_dong_gia", "ty_le_phat_hien", "dos_thanh_ddos") if k in cs}
        for c, v in cs["theo_lop"].items():
            luu_cs[f"recall_{c}"], luu_cs[f"precision_{c}"], luu_cs[f"f1_{c}"] = v["recall"], v["precision"], v["f1"]
        lech = [k for k, v in luu_cs.items() if abs(tinh.get(k, -9) - v) > DUNG_SAI]
        lech += [k for k, v in nd["tom_tat"].items() if abs(tinh.get(k, -9) - v) > DUNG_SAI and k not in lech]
        ok = trung == len(df) and not lech
        so_dat += ok
        p(f"{lan:>4} {de:7} {len(df):>7,} {'đúng':>6} {f'{trung:,}/{len(df):,}':>15} {'có' if not lech else 'KHÔNG':>11} "
          f"{tinh['macro_f1']:>18.4f} {nd['tom_tat']['macro_f1']:>17.4f}" + ("" if not lech else "  lệch: " + ", ".join(lech)))
    p("")
    p(f"KẾT LUẬN: {so_dat}/{len(kq_lan)} lần chấm lại ra đúng từng dự đoán đã lưu và đúng các chỉ số đã báo cáo.")
    if so_dat < len(kq_lan):
        p("Có lần không khớp: nếu chỉ khác ở vài dòng, kiểm tra phiên bản scikit-learn/numpy so với máy thi (ghi trong niêm phong).")
    goc = os.path.dirname(os.path.abspath(K))
    os.makedirs(J(goc, "phan_tich"), exist_ok=True)
    tep = J(goc, "phan_tich", f"cham_lai_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(tep, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("Đã lưu:", tep)
    return 0 if so_dat == len(kq_lan) else 2


if __name__ == "__main__":
    sys.exit(main())
