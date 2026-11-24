# -*- coding: utf-8 -*-
r"""PHÂN TÍCH THEO TỆP NGUỒN các đề đã thi trong phòng thi kín (20/11/2026).

Cách chạy:  python D:\doan\phong_thi\phan_tich_cac_de_da_thi.py

Trả lời hai câu mà bảng trung bình 10 lần không trả lời được:
  1. Recall của từng tệp nguồn mới (nhất là 4 tệp DoS) và khoảng tin cậy 95% khi lấy mẫu lại THEO TỆP
     (khoảng theo dòng quá hẹp vì các dòng cùng tệp không độc lập).
  2. Recall của dòng "đã thấy" (vector 18 đặc trưng trùng một dòng trong train) so với dòng "chưa thấy",
     giống phân tích đã làm cho test cuối.
Chỉ dùng các lần thi được tính (bỏ các lần ghi trong ghi_chu_thi_that.json); có thêm dòng "cả 12 lần" để so.
CHỈ mở các đề đã bốc trong nhật ký, kiểm mã băm đề và dự đoán trước khi đọc. Không ghi vào thư mục kho;
kết quả lưu ở <thư mục phong_thi>\phan_tich\phan_tich_cac_de_da_thi_<thời điểm>.txt và .json
"""
import argparse, datetime, hashlib, json, math, os, sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

J = os.path.join
LOP_DE = ["Benign", "DDoS", "DoS", "Mirai"]
B = 5000
HAT_GIONG = 20261120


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


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    t = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    g = (ph + z * z / (2 * n)) / (1 + z * z / n)
    return g - t, g + t


def main():
    ap = argparse.ArgumentParser(description="Phân tích theo tệp nguồn các đề đã thi")
    ap.add_argument("--kho", default=r"D:\doan\phong_thi\that")
    ap.add_argument("--ghi-chu", help="ghi_chu_thi_that.json (mặc định: cạnh thư mục kho)")
    a = ap.parse_args()
    import numpy as np, pandas as pd
    K = a.kho
    goc = os.path.dirname(os.path.abspath(K))
    gc_p = a.ghi_chu or J(goc, "ghi_chu_thi_that.json")
    khong_tinh = {int(k) for k in (doc_json(gc_p).get("lan_khong_tinh") or {})} if os.path.exists(gc_p) else set()
    E = [json.loads(l) for l in open(J(K, "nhat_ky.jsonl"), encoding="utf-8") if l.strip()]
    bk = doc_json(J(K, "bang_ke.json"))
    sha_de = {d["ten"]: (d["sha256"], d["tep"]) for d in bk["de"]}
    da_boc = {e["noi_dung"]["de"] for e in E if e.get("loai") == "boc_de"}
    ghi_nhat_ky_doc(goc, "phan_tich_cac_de_da_thi.py", da_boc, "phân tích theo tệp nguồn và đã thấy/chưa thấy")
    phan = []
    for e in E:
        if e.get("loai") != "ket_qua":
            continue
        nd = e["noi_dung"]
        lan, de = nd["lan"], nd["de"]
        assert de in da_boc, f"đề {de} không có trong các đề đã bốc"
        sha, tep = sha_de[de]
        p_de, p_dd = J(K, *tep.split("/")), J(K, "ket_qua", f"lan_{lan:03d}_{de}_du_doan.parquet")
        if sha_file(p_de) != sha or sha_file(p_dd) != nd["du_doan_sha256"]:
            sys.exit(f"DỪNG: lần {lan}: tệp đề hoặc tệp dự đoán khác mã băm, không phân tích")
        dd = pd.read_parquet(p_dd, columns=["src_row", "source_file", "category", "pred"])
        s18 = pd.read_parquet(p_de, columns=["src_row", "seen18_train"])
        x = dd.merge(s18, on="src_row", how="left", validate="one_to_one")
        x["lan"] = lan
        phan.append(x)
    X = pd.concat(phan, ignore_index=True)
    X["dung"] = X["category"].astype(str) == X["pred"].astype(str)
    X["tinh"] = ~X["lan"].isin(khong_tinh)
    T = X[X["tinh"]]
    rng = np.random.default_rng(HAT_GIONG)
    out, res = [], {"so_lan_tinh": int(T["lan"].nunique()), "lan_khong_tinh": sorted(khong_tinh), "lop": {}, "tep": [], "da_thay": {}}

    def p(s=""):
        print(s)
        out.append(s)

    p(f"PHÂN TÍCH THEO TỆP NGUỒN - kho {os.path.abspath(K)} - {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    p(f"Dùng {res['so_lan_tinh']} lần được tính ({len(T):,} dòng); bỏ lần {', '.join(map(str, sorted(khong_tinh))) or '-'}. "
      f"Chỉ mở {len(da_boc)} đề đã bốc. Bootstrap theo tệp: {B} lần, hạt giống {HAT_GIONG}.")
    p("")
    p("1. Recall theo lớp: khoảng theo dòng (Wilson) và khoảng theo tệp (bootstrap lấy lại tệp)")
    p(f"{'lớp':7} {'số tệp':>6} {'dòng':>8} {'recall':>7} {'95% theo dòng':>17} {'95% theo tệp':>17} {'cả 12 lần':>10}")
    for c in LOP_DE:
        tc = T[T["category"] == c]
        if tc.empty:
            continue
        g = tc.groupby("source_file")["dung"].agg(["sum", "count"])
        k, n = int(g["sum"].sum()), int(g["count"].sum())
        lo, hi = wilson(k, n)
        if len(g) >= 2:
            idx = rng.integers(0, len(g), size=(B, len(g)))
            bs = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)
            blo, bhi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            o_tep = f"[{blo:.4f}; {bhi:.4f}]"
        else:
            blo = bhi = None
            o_tep = "1 tệp, không tính"
        ca12 = X[X["category"] == c]["dung"].mean()
        res["lop"][c] = {"so_tep": int(len(g)), "dong": n, "recall": k / n, "wilson": [lo, hi], "bootstrap_tep": [blo, bhi],
                         "recall_ca_12_lan": float(ca12)}
        p(f"{c:7} {len(g):>6} {n:>8,} {k / n:>7.4f} {f'[{lo:.4f}; {hi:.4f}]':>17} {o_tep:>17} {ca12:>10.4f}")
    dos = T[T["category"] == "DoS"]
    if not dos.empty:
        gd = dos.assign(ddos=dos["pred"].astype(str) == "DDoS").groupby("source_file")["ddos"].agg(["sum", "count"])
        r = gd["sum"].sum() / gd["count"].sum()
        if len(gd) >= 2:
            idx = rng.integers(0, len(gd), size=(B, len(gd)))
            bs = gd["sum"].to_numpy()[idx].sum(1) / gd["count"].to_numpy()[idx].sum(1)
            p(f"DoS bị đoán thành DDoS: {r:.4f}, 95% theo tệp [{np.percentile(bs, 2.5):.4f}; {np.percentile(bs, 97.5):.4f}]")
        res["dos_thanh_ddos"] = float(r)
    p("")
    p("2. Từng tệp nguồn (các lần được tính)")
    p(f"{'lớp':7} {'dòng':>7} {'tỉ trọng':>8} {'recall':>7} {'nhầm nhiều nhất':>16} {'tỉ lệ':>6}  tệp")
    for c in LOP_DE:
        tc = T[T["category"] == c]
        for f, gf in sorted(tc.groupby("source_file"), key=lambda kv: kv[1]["dung"].mean()):
            sai = gf.loc[~gf["dung"], "pred"].astype(str).value_counts()
            nham, tl = (sai.index[0], sai.iloc[0] / len(gf)) if len(sai) else ("-", 0.0)
            res["tep"].append({"lop": c, "tep": f, "dong": int(len(gf)), "ti_trong": len(gf) / len(tc),
                               "recall": float(gf["dung"].mean()), "nham_nhieu_nhat": nham, "ti_le_nham": float(tl)})
            p(f"{c:7} {len(gf):>7,} {len(gf) / len(tc):>8.1%} {gf['dung'].mean():>7.4f} {nham:>16} {tl:>6.1%}  {f}")
    p("")
    p("3. Dòng đã thấy (vector 18 đặc trưng trùng một dòng trong train) và chưa thấy")
    p(f"{'lớp':7} {'đã thấy':>9} {'recall':>7} {'chưa thấy':>10} {'recall':>7}")
    for c in LOP_DE:
        tc = T[T["category"] == c]
        if tc.empty:
            continue
        s, u = tc[tc["seen18_train"] == True], tc[tc["seen18_train"] != True]   # noqa: E712
        rs = float(s["dung"].mean()) if len(s) else float("nan")
        ru = float(u["dung"].mean()) if len(u) else float("nan")
        res["da_thay"][c] = {"da_thay": int(len(s)), "recall_da_thay": rs, "chua_thay": int(len(u)), "recall_chua_thay": ru}
        p(f"{c:7} {len(s):>9,} {(f'{rs:.4f}' if len(s) else '-'):>7} {len(u):>10,} {(f'{ru:.4f}' if len(u) else '-'):>7}")
    p("")
    p("Ghi chú: 20 đề trộn từ cùng các tệp nguồn, nên đơn vị độc lập là TỆP chứ không phải lần thi. Lớp có ít tệp thì "
      "khoảng theo tệp chỉ là ước lượng thô: với 4 tệp DoS, khoảng này chưa đủ để kết luận cho tệp DoS nói chung.")
    os.makedirs(J(goc, "phan_tich"), exist_ok=True)
    ten = J(goc, "phan_tich", f"phan_tich_cac_de_da_thi_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    with open(ten + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    with open(ten + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("Đã lưu:", ten + ".txt", "và .json")


if __name__ == "__main__":
    main()
