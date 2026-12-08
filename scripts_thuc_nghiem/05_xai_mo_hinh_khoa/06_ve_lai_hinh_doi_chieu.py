# -*- coding: utf-8 -*-
r"""Vẽ lại hai hình đối chiếu hai lớp từ kết quả bước 2 đã lưu (mục 4.3 của hướng dẫn thực nghiệm bổ sung).

Cách chạy (sau bước 2, trước 05_export_results.py; chạy lại bao nhiêu lần cũng cho cùng hình):
    python 06_ve_lai_hinh_doi_chieu.py

Không nạp mô hình, không tính lại SHAP. Chỉ đọc:
 - results\shap\shap_contrastive.csv: Δφ từng đặc trưng, giá trị đặc trưng thật, Δφ0, tổng, ln(p1/p2) do bước 2 ghi;
 - results\shap\shap_additivity_summary.json: φ0 của từng lớp.
Trước khi vẽ, kiểm lại trên từng dòng: Δφ0 = φ0(lớp 1) − φ0(lớp 2), Δφ0 + ΣΔφ = tổng, tổng = ln(p1/p2).

Sửa so với hình bước 2 vẽ ngày 07/12:
 - chú thích của ô dưới đặt ngoài vùng vẽ (bản đầu che một phần thanh syn_flag_number, time_to_live);
 - hai nhóm ở ô dưới tô xám đậm / xám nhạt, không trùng màu đỏ / xanh dùng cho chiều ủng hộ ở ô trên;
 - tiêu đề ô trên ghi thêm φ0 của từng lớp.
Giữ nguyên: số liệu, mẫu đại diện ở ô trên (mẫu có tổng gần trung vị của nhóm; hai mẫu cách đều thì lấy mẫu đứng trước
trong tệp, nên vẫn là A #12346, B #9598, C #95657, D #167491 như hình bước 2), 12 đặc trưng ở ô dưới.
Ghi đè figures\shap\fig_contrastive_dos_ddos.png, fig_contrastive_benign_recon.png và ghi
results\shap\ve_lai_hinh_doi_chieu.json (mã băm tệp nguồn và tệp hình).
"""
import _chung as C  # đặt 1 luồng CPU trước khi nạp numpy

import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEN = "06_ve_lai_hinh_doi_chieu"
HINH = (("fig_contrastive_dos_ddos.png", ("DDoS", "DoS"), "A", "C"),
        ("fig_contrastive_benign_recon.png", ("Recon", "Benign"), "B", "D"))
DO, XANH, XAM_DAM, XAM_NHAT = "#c0392b", "#2e86c1", "#4d4d4d", "#b3b3b3"


def kiem_bang(df, feats, phi0):
    """Kiểm tính nhất quán của shap_contrastive.csv; trả sai số lớn nhất của từng phép kiểm."""
    dphi = df[[f"dphi_{f}" for f in feats]].to_numpy(dtype=float)
    p0 = np.array([phi0[a] - phi0[b] for a, b in zip(df["lop_1"], df["lop_2"])], dtype=float)
    return {"Δφ0 = φ0(lớp 1) − φ0(lớp 2)": float(np.max(np.abs(df["hieu_phi0"].to_numpy(float) - p0))),
            "Δφ0 + ΣΔφ = tổng": float(np.max(np.abs(df["hieu_phi0"].to_numpy(float) + dphi.sum(axis=1)
                                                     - df["tong"].to_numpy(float)))),
            "tổng = ln(p1/p2)": float(np.max(np.abs(df["tong"].to_numpy(float) - df["ln_p1_p2"].to_numpy(float))))}


def mau_dai_dien(g):
    """Vị trí mẫu có tổng gần trung vị của nhóm nhất. Nhóm có số mẫu chẵn luôn có hai mẫu cách đều trung vị:
    lấy mẫu đứng trước trong tệp, đúng như mẫu bước 2 đã chọn (A #12346, B #9598, C #95657, D #167491)."""
    d = np.abs(g["tong"].to_numpy(dtype=float) - float(g["tong"].median()))
    return int(np.flatnonzero(d <= d.min() + 1e-9)[0])


def ve(plt, dau_phay, dd, df, feats, phi0, ten_tep, cap, nhom_sai, nhom_dung, sha_nguon, ngay):
    l1, l2 = cap
    fig = plt.figure(figsize=(13, 11.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.5, wspace=0.62, top=0.86, bottom=0.12)
    dphi_cot = [f"dphi_{f}" for f in feats]
    for cot, (ten_nhom, loai) in enumerate(((nhom_sai, "sai"), (nhom_dung, "đúng"))):
        ax = fig.add_subplot(gs[0, cot])
        g = df[df["nhom"] == ten_nhom]
        if g.empty:
            ax.text(0.5, 0.5, f"Nhóm {ten_nhom}: không có mẫu", ha="center", va="center")
            ax.axis("off")
            continue
        r = g.iloc[mau_dai_dien(g)]
        v = r[dphi_cot].to_numpy(dtype=float)
        o = C.top_k(v, 10)[::-1]
        ax.barh(range(len(o)), v[o], color=[DO if v[i] > 0 else XANH for i in o])
        ax.set_yticks(range(len(o)))
        ax.set_yticklabels([f"{feats[i]} = {C.vn_g(r['x_' + feats[i]])}" for i in o], fontsize=8.5)
        ax.axvline(0, color="#555", lw=0.8)
        ax.xaxis.set_major_formatter(dau_phay)
        ax.set_xlabel(f"Δφ = φ({l1}) − φ({l2})  (logit)")
        ax.set_title(f"Nhóm {ten_nhom} ({loai}, n = {len(g)}) – mẫu #{int(r['ma_dong'])}: thật {r['category']}, "
                     f"dự đoán {r['du_doan']}\n"
                     f"φ₀({l1}) = {C.vn(phi0[l1], 3)}; φ₀({l2}) = {C.vn(phi0[l2], 3)}; Δφ₀ = {C.vn(r['hieu_phi0'], 3)}\n"
                     f"ΣΔφ = {C.vn(r['tong_hieu_phi'], 3)}; tổng = {C.vn(r['tong'], 3)} = "
                     f"ln(p_{l1}/p_{l2}) = {C.vn(r['ln_p1_p2'], 3)}", fontsize=9.3)
    ax = fig.add_subplot(gs[1, :])
    ga, gb = df[df["nhom"] == nhom_sai], df[df["nhom"] == nhom_dung]
    ma = ga[dphi_cot].mean().to_numpy(dtype=float) if len(ga) else np.zeros(len(feats))
    mb = gb[dphi_cot].mean().to_numpy(dtype=float) if len(gb) else np.zeros(len(feats))
    o = C.top_k(np.abs(ma) + np.abs(mb), 12)[::-1]
    yy = np.arange(len(o))
    ax.barh(yy + 0.2, ma[o], height=0.4, color=XAM_DAM,
            label=f"Nhóm {nhom_sai} (sai, n = {len(ga)}): tổng trung bình = "
                  f"{C.vn(ga['tong'].mean() if len(ga) else None, 3)}")
    ax.barh(yy - 0.2, mb[o], height=0.4, color=XAM_NHAT,
            label=f"Nhóm {nhom_dung} (đúng, n = {len(gb)}): tổng trung bình = "
                  f"{C.vn(gb['tong'].mean() if len(gb) else None, 3)}")
    ax.set_yticks(yy)
    ax.set_yticklabels([feats[i] for i in o], fontsize=9)
    ax.axvline(0, color="#555", lw=0.8)
    ax.xaxis.set_major_formatter(dau_phay)
    ax.set_xlabel(f"Trung bình Δφ (logit): dương ủng hộ {l1}, âm ủng hộ {l2}")
    ax.set_title("Trung bình theo nhóm (12 đặc trưng có |Δφ| lớn nhất)", fontsize=10)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig.suptitle(f"Đối chiếu hai lớp {l1} – {l2} (SHAP logit, HGB_B đã khóa). Ô trên: đỏ ủng hộ {l1}, xanh ủng hộ {l2}",
                 fontsize=11.5, y=0.975)
    fig.text(0.5, 0.935, f"Ô trên: mẫu có tổng gần trung vị của nhóm. Vẽ lại {ngay} từ results/shap/shap_contrastive.csv "
                         f"(SHA-256 {sha_nguon[:12]}…), không tính lại SHAP.", ha="center", fontsize=8.5, color="#555")
    p = os.path.join(dd.fig["shap"], ten_tep)
    C.luu_hinh(fig, p, dd)
    return p


def main(dd, args):
    C.tieu_de("VẼ LẠI HAI HÌNH ĐỐI CHIẾU HAI LỚP (từ kết quả bước 2, không tính lại SHAP)")
    t_bd = time.time()
    cfg = C.doc_cau_hinh(dd)
    C.kiem_moi_truong(can_xai=False, in_ra=False)
    feats = cfg["features"]
    p_csv = os.path.join(dd.res["shap"], "shap_contrastive.csv")
    p_add = os.path.join(dd.res["shap"], "shap_additivity_summary.json")
    for p in (p_csv, p_add):
        if not os.path.exists(p):
            C.dung(f"thiếu {dd.ngan(p)}: chạy bước 2 trước.")
    sha_csv = C.sha256(p_csv)
    df = pd.read_csv(p_csv, encoding="utf-8-sig", dtype={"category": str, "du_doan": str, "lop_1": str, "lop_2": str})
    phi0 = {k: float(v) for k, v in C.doc_json(p_add)["phi0_theo_lop"].items()}
    thieu = [c for c in ["nhom", "ma_dong", "lop_1", "lop_2", "hieu_phi0", "tong_hieu_phi", "tong", "ln_p1_p2"]
             + [f"dphi_{f}" for f in feats] + [f"x_{f}" for f in feats] if c not in df.columns]
    if thieu:
        C.dung("shap_contrastive.csv thiếu cột: " + ", ".join(thieu[:6]))

    C.muc("1. Kiểm lại tệp nguồn")
    C.dong("shap_contrastive.csv", f"{len(df)} dòng, SHA-256 {sha_csv[:12]}…")
    C.dong("Số dòng theo nhóm", ", ".join(f"{k} {v}" for k, v in df["nhom"].value_counts().sort_index().items()))
    ss = kiem_bang(df, feats, phi0)
    for k, v in ss.items():
        C.dong(k, f"lệch lớn nhất {v:.2e}", v < 1e-6)
    if max(ss.values()) >= 1e-6:
        C.dung("tệp shap_contrastive.csv không còn khớp các đẳng thức của bước 2. Không vẽ; báo em.")

    C.muc("2. Vẽ lại")
    plt, dau_phay = C.plt_cai()
    ngay = time.strftime("%d/%m/%Y")
    ra = {}
    for ten_tep, cap, ns, nd in HINH:
        p = ve(plt, dau_phay, dd, df, feats, phi0, ten_tep, cap, ns, nd, sha_csv, ngay)
        ra[ten_tep] = C.sha256(p)
        print(f"  khoa_xai\\figures\\shap\\{ten_tep}  (SHA-256 {ra[ten_tep][:12]}…)")
    C.ghi_json(os.path.join(dd.res["shap"], "ve_lai_hinh_doi_chieu.json"),
               {"ngay_ve_lai": C.bay_gio(), "script": f"{TEN}.py", "nguon": "results/shap/shap_contrastive.csv",
                "nguon_sha256": sha_csv, "phi0_tu": "results/shap/shap_additivity_summary.json",
                "kiem_tra_lech_lon_nhat": ss, "hinh_sha256": ra,
                "ly_do": "bản 07/12: chú thích ô dưới che thanh; màu nhóm trùng màu chiều ủng hộ; thêm φ0 từng lớp",
                "tinh_lai_shap": False}, dd)
    print("  khoa_xai\\results\\shap\\ve_lai_hinh_doi_chieu.json")
    C.tieu_de(f"XONG VẼ LẠI sau {C.vn(time.time() - t_bd, 0)} s. Chạy tiếp: python 05_export_results.py")


if __name__ == "__main__":
    ap = C.tao_parser("Vẽ lại hai hình đối chiếu hai lớp từ shap_contrastive.csv (không tính lại SHAP)")
    C.chay(TEN, ap.parse_args(), main)
