# -*- coding: utf-8 -*-
r"""T2 – Tính lại SHAP trên HGB_B đã khóa (mục 4 của hướng dẫn thực nghiệm bổ sung).

Cách chạy (sau bước 1):
    python 02_shap_evaluation.py

Làm gì (mọi phần đều dùng TreeExplainer, tree_path_dependent, đầu ra thô = logit trước softmax):
 1. Cộng tính: 300 mẫu × 8 lớp, e = |z_c − φ0_c − Σ_j φ_jc| với z = decision_function (không dùng xác suất).
    Vượt 1e-6 thì dừng để kiểm tra thứ tự đặc trưng, thứ tự lớp, chiều mảng (mục 4.1).
 2. Toàn cục và theo lớp: I_jc = trung bình |φ_jc| trên các mẫu có nhãn thật c; I_j = trung bình đều 8 lớp
    (giống cách tổng hợp của báo cáo cũ, step4_shap.py); so với kết quả sơ bộ nếu còn tệp cũ.
 3. Nhóm đặc trưng tương quan mạnh (|r| ≥ 0,65) trên 20.000 dòng nền (train) và tổng SHAP của từng nhóm.
 4. SHAP cục bộ của XAI-Local (lớp dự đoán).
 5. Đối chiếu hai lớp: A DoS→DDoS, B Benign→Recon, C DoS đúng, D Benign đúng; Δφ = φ(lớp 1) − φ(lớp 2),
    kiểm Δφ0 + ΣΔφ = ln(p1/p2); hình thanh hai chiều cho cặp DDoS–DoS và Recon–Benign.
Kết quả: khoa_xai\results\shap, khoa_xai\figures\shap.
"""
import _chung as C  # đặt 1 luồng CPU trước khi nạp numpy

import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEN = "02_shap_evaluation"
DAC_TRUNG_HOI = {"mean_packet_size": "kích thước gói trung bình", "inter_arrival_time": "khoảng thời gian giữa hai gói"}


def tinh_shap(expl, X, nf, nc, nhan, buoc=250):
    n = len(X)
    out = np.empty((n, nf, nc))
    hinh_goc = None
    t0 = time.perf_counter()
    for a in range(0, n, buoc):
        b = min(n, a + buoc)
        sv = expl.shap_values(X.iloc[a:b], check_additivity=False)
        if hinh_goc is None:
            hinh_goc = [len(sv)] + list(np.asarray(sv[0]).shape) if isinstance(sv, list) else list(np.asarray(sv).shape)
        out[a:b] = C.shap_3d(sv, b - a, nf, nc)
        if n > buoc:
            da = time.perf_counter() - t0
            print(f"    {nhan}: {b:>5}/{n} dòng | {da:6.0f} s | còn khoảng {da / b * (n - b):5.0f} s", flush=True)
    return out, time.perf_counter() - t0, hinh_goc


def nhom_tuong_quan(Xn, feats, nguong=0.65):
    sp = Xn.corr(method="spearman").fillna(0.0).to_numpy()
    pe = Xn.corr(method="pearson").fillna(0.0).to_numpy()
    nf = len(feats)
    cha = list(range(nf))

    def goc(i):
        while cha[i] != i:
            cha[i] = cha[cha[i]]
            i = cha[i]
        return i
    cap = []
    for i in range(nf):
        for j in range(i + 1, nf):
            r = max(abs(sp[i, j]), abs(pe[i, j]))
            if r >= nguong:
                cap.append({"dac_trung_1": feats[i], "dac_trung_2": feats[j], "spearman": float(sp[i, j]),
                            "pearson": float(pe[i, j])})
                cha[goc(i)] = goc(j)
    nhom = {}
    for i in range(nf):
        nhom.setdefault(goc(i), []).append(i)
    return [v for v in nhom.values() if len(v) > 1], cap


def ve_doi_chieu(plt, dd, df, ten_tep, cap, nhom_sai, nhom_dung, feats, tieu_de):
    """Hình thanh hai chiều: một mẫu đại diện nhóm sai, một mẫu đại diện nhóm đúng, và trung bình hai nhóm."""
    l1, l2 = cap
    fig = plt.figure(figsize=(13, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.42, wspace=0.55)
    dphi_cot = [f"dphi_{f}" for f in feats]
    for cot, ten_nhom in enumerate((nhom_sai, nhom_dung)):
        ax = fig.add_subplot(gs[0, cot])
        g = df[df["nhom"] == ten_nhom]
        if g.empty:
            ax.text(0.5, 0.5, f"Nhóm {ten_nhom}: không có mẫu", ha="center", va="center")
            ax.axis("off")
            continue
        r = g.iloc[int(np.argmin(np.abs(g["tong"].to_numpy() - g["tong"].median())))]
        v = r[dphi_cot].to_numpy(dtype=float)
        o = C.top_k(v, 10)[::-1]
        mau = ["#c0392b" if v[i] > 0 else "#2e86c1" for i in o]
        ax.barh(range(len(o)), v[o], color=mau)
        ax.set_yticks(range(len(o)))
        ax.set_yticklabels([f"{feats[i]} = {C.vn_g(r['x_' + feats[i]])}" for i in o], fontsize=8.5)
        ax.axvline(0, color="#555", lw=0.8)
        ax.xaxis.set_major_formatter(DAU_PHAY)
        ax.set_xlabel(f"Δφ = φ({l1}) − φ({l2})  (logit)")
        ax.set_title(f"Nhóm {ten_nhom} – mẫu #{int(r['ma_dong'])}: thật {r['category']}, dự đoán {r['du_doan']} "
                     f"(n nhóm = {len(g)})\nΔφ₀ = {C.vn(r['hieu_phi0'], 3)}; ΣΔφ = {C.vn(r['tong_hieu_phi'], 3)}; "
                     f"tổng = {C.vn(r['tong'], 3)} = ln(p_{l1}/p_{l2}) = {C.vn(r['ln_p1_p2'], 3)}", fontsize=9.5)
    ax = fig.add_subplot(gs[1, :])
    ga, gb = df[df["nhom"] == nhom_sai], df[df["nhom"] == nhom_dung]
    ma = ga[dphi_cot].mean().to_numpy(dtype=float) if len(ga) else np.zeros(len(feats))
    mb = gb[dphi_cot].mean().to_numpy(dtype=float) if len(gb) else np.zeros(len(feats))
    o = C.top_k(np.abs(ma) + np.abs(mb), 12)[::-1]
    yy = np.arange(len(o))
    ax.barh(yy + 0.2, ma[o], height=0.4, color="#c0392b", alpha=0.85,
            label=f"Nhóm {nhom_sai} (sai, n = {len(ga)}): tổng TB = {C.vn(ga['tong'].mean() if len(ga) else None, 3)}")
    ax.barh(yy - 0.2, mb[o], height=0.4, color="#2e86c1", alpha=0.85,
            label=f"Nhóm {nhom_dung} (đúng, n = {len(gb)}): tổng TB = {C.vn(gb['tong'].mean() if len(gb) else None, 3)}")
    ax.set_yticks(yy)
    ax.set_yticklabels([feats[i] for i in o], fontsize=9)
    ax.axvline(0, color="#555", lw=0.8)
    ax.xaxis.set_major_formatter(DAU_PHAY)
    ax.set_xlabel(f"Trung bình Δφ (logit): dương ủng hộ {l1}, âm ủng hộ {l2}")
    ax.set_title("Trung bình theo nhóm (12 đặc trưng có |Δφ| lớn nhất)", fontsize=10)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.suptitle(tieu_de, fontsize=11.5)
    C.luu_hinh(fig, os.path.join(dd.fig["shap"], ten_tep), dd)


def main(dd, args):
    global DAU_PHAY
    C.tieu_de("BƯỚC 2 (T2) – TÍNH LẠI SHAP TRÊN HGB_B ĐÃ KHÓA")
    t_bd = time.time()
    cfg = C.doc_cau_hinh(dd)
    pb = C.kiem_moi_truong(can_xai=True)
    p_xong = os.path.join(dd.res["shap"], "shap_summary.json")
    if os.path.exists(p_xong) and not args.chay_lai:
        C.dung("bước 2 đã chạy xong trước đó (có results\\shap\\shap_summary.json). Không chạy lại để giữ kết quả; "
               "chỉ thêm --chay-lai khi em dặn.")
    m, h = C.nap_mo_hinh(dd.mo_hinh_goc, cfg["mo_hinh"]["sha256"])
    feats, CL = cfg["features"], cfg["mo_hinh"]["classes"]
    nf, nc = len(feats), len(CL)
    import shap
    plt, DAU_PHAY = C.plt_cai()
    t0 = time.perf_counter()
    expl = shap.TreeExplainer(m, feature_perturbation="tree_path_dependent", model_output="raw")
    t_init = time.perf_counter() - t0
    ev = np.asarray(expl.expected_value, dtype=float).ravel()
    if ev.size != nc:
        C.dung(f"giá trị nền φ0 có {ev.size} phần tử, cần {nc} (mỗi lớp một giá trị).")
    print(f"  Mô hình {h[:8]}… | shap {pb['shap']} | tạo TreeExplainer {C.vn(t_init * 1000, 1)} ms")

    # kiểm nhanh trên 2 dòng trước khi chạy dài
    df_a, X_a = C.doc_mau(dd, "additivity", cfg)
    sv2 = C.shap_3d(expl.shap_values(X_a.iloc[:2], check_additivity=False), 2, nf, nc)
    e2 = float(np.abs(np.asarray(m.decision_function(X_a.iloc[:2]), float) - ev - sv2.sum(axis=1)).max())
    print(f"  Kiểm nhanh 2 dòng: mảng {nf} × {nc} mỗi dòng, sai số cộng tính lớn nhất {e2:.2e}")

    # 1. Cộng tính
    C.muc("1. Kiểm tra cộng tính: 300 mẫu × 8 lớp (mục 4.1)")
    z = np.asarray(m.decision_function(X_a), dtype=float)
    sv_a, t_a, hinh = tinh_shap(expl, X_a, nf, nc, "cộng tính")
    tong = sv_a.sum(axis=1)
    e = np.abs(z - ev[None, :] - tong)
    n_a = len(X_a)
    bang_a = pd.DataFrame({
        "ma_dong": np.repeat(df_a["ma_dong"].to_numpy(), nc),
        "category": np.repeat(df_a["category"].to_numpy(), nc),
        "du_doan": np.repeat(df_a["du_doan"].to_numpy(), nc),
        "lop": np.tile(CL, n_a),
        "z_decision_function": z.ravel(), "phi0": np.tile(ev, n_a), "tong_phi": tong.ravel(),
        "phi0_cong_tong_phi": (ev[None, :] + tong).ravel(), "sai_so": e.ravel()})
    C.ghi_csv(bang_a, os.path.join(dd.res["shap"], "shap_additivity.csv"), dd)
    vuot = int((e > C.NGUONG_CONG_TINH).sum())
    tk_a = {"so_mau": n_a, "so_lop": nc, "so_cap_mau_lop": int(e.size), "sai_so_trung_binh": float(e.mean()),
            "sai_so_lon_nhat": float(e.max()), "sai_so_p95": float(np.percentile(e, 95)),
            "so_ca_vuot_nguong": vuot, "nguong": C.NGUONG_CONG_TINH, "dat": vuot == 0,
            "theo_lop": {c: {"trung_binh": float(e[:, i].mean()), "lon_nhat": float(e[:, i].max())}
                         for i, c in enumerate(CL)},
            "dau_ra": "logit (decision_function), không dùng xác suất softmax",
            "explainer": "TreeExplainer(feature_perturbation='tree_path_dependent', model_output='raw')",
            "shap_phien_ban": pb["shap"], "hinh_mang_shap_values_tra_ve": hinh,
            "kieu_so_dau_vao": sorted(set(cfg["dtypes"].values())), "phi0_theo_lop": dict(zip(CL, ev.tolist())),
            "thu_tu_lop": CL, "thu_tu_dac_trung": feats, "giay": round(t_a, 2)}
    C.ghi_json(os.path.join(dd.res["shap"], "shap_additivity_summary.json"), tk_a, dd)
    C.dong("Số cặp (mẫu, lớp)", C.vn(e.size))
    C.dong("Sai số trung bình / p95 / lớn nhất", f"{e.mean():.2e} / {np.percentile(e, 95):.2e} / {e.max():.2e}")
    C.dong("Số ca vượt 1e-6", vuot, vuot == 0)
    if vuot:
        C.dung("sai số cộng tính vượt 1e-6. Theo mục 4.1 phải kiểm tra thứ tự đặc trưng, thứ tự lớp, chiều mảng SHAP "
               "trước khi chạy tiếp. Đã lưu shap_additivity.csv; chụp màn hình gửi em.")

    # 2. Toàn cục và theo lớp
    C.muc("2. SHAP toàn cục và theo lớp (mục 4.2)")
    df_g, X_g = C.doc_mau(dd, "global", cfg)
    sv_g, t_g, _ = tinh_shap(expl, X_g, nf, nc, "toàn cục")
    y_g, du_g = df_g["category"].astype(str).to_numpy(), df_g["du_doan"].astype(str).to_numpy()
    I = np.full((nc, nf), np.nan)
    N_c = {}
    for i, c in enumerate(CL):
        r = y_g == c
        N_c[c] = int(r.sum())
        if r.any():
            I[i] = np.abs(sv_g[r, :, i]).mean(axis=0)
    co = ~np.isnan(I).any(axis=1)
    I_j = I[co].mean(axis=0)
    I_tat_ca = np.abs(sv_g).mean(axis=(0, 2))
    k_du = np.array([CL.index(x) for x in du_g])
    I_du = np.abs(sv_g[np.arange(len(X_g)), :, k_du]).mean(axis=0)
    hang = C.top_k(I_j, nf)
    cu = {}
    p_cu = os.path.join(dd.processed, "shap_hgb_results.json")
    if os.path.exists(p_cu):
        try:
            gcu = C.doc_json(p_cu)["global"]
            ov = gcu["overall"]
            thu_tu_cu = sorted(ov, key=lambda f: -ov[f])
            cu = {f: (ov[f], thu_tu_cu.index(f) + 1) for f in ov}
        except Exception as ex:
            print(f"  (không đọc được kết quả sơ bộ {p_cu}: {ex})")
    tong_I = I[co].sum(axis=0)
    dong_g = []
    for h_, j in enumerate(hang, 1):
        ci = int(np.nanargmax(I[:, j]))
        dong_g.append({"hang": h_, "dac_trung": feats[j], "I_j_trung_binh_deu_8_lop": float(I_j[j]),
                       "ty_le_phan_tram": float(I_j[j] / I_j.sum() * 100),
                       "lop_dong_gop_lon_nhat": CL[ci], "ty_le_cua_lop_do_phan_tram": float(I[ci, j] / tong_I[j] * 100),
                       "ty_le_Mirai_phan_tram": float(I[CL.index("Mirai"), j] / tong_I[j] * 100) if co[CL.index("Mirai")] else None,
                       "I_tat_ca_mau_8_dau_ra": float(I_tat_ca[j]), "I_dau_ra_lop_du_doan": float(I_du[j]),
                       "I_so_bo": cu.get(feats[j], (None, None))[0], "hang_so_bo": cu.get(feats[j], (None, None))[1]})
    bang_g = pd.DataFrame(dong_g)
    C.ghi_csv(bang_g, os.path.join(dd.res["shap"], "shap_global.csv"), dd)
    bang_c = pd.DataFrame(I[:, hang], columns=[feats[j] for j in hang])
    bang_c.insert(0, "so_mau", [N_c[c] for c in CL])
    bang_c.insert(0, "lop", CL)
    bang_c["top5"] = ["; ".join(feats[j] for j in C.top_k(I[i], 5)) if co[i] else "" for i in range(nc)]
    C.ghi_csv(bang_c, os.path.join(dd.res["shap"], "shap_by_class.csv"), dd)
    print(f"  Số mẫu: {C.vn(len(X_g))} (" + ", ".join(f"{c} {N_c[c]}" for c in CL) + f"); {C.vn(t_g, 0)} s")
    if co.sum() < nc:
        print(f"  CHÚ Ý: chỉ {int(co.sum())}/{nc} lớp có mẫu, KHÔNG gọi là trung bình đủ tám lớp.")
    print("  Hạng  Đặc trưng               I_j (logit)   Lớp đóng góp lớn nhất   Hạng sơ bộ")
    for d in dong_g[:10]:
        print(f"  {d['hang']:>4}  {d['dac_trung']:<22} {C.vn(d['I_j_trung_binh_deu_8_lop'], 4):>10}   "
              f"{d['lop_dong_gop_lon_nhat']:<10} {C.vn(d['ty_le_cua_lop_do_phan_tram'], 1):>5}%   "
              f"{d['hang_so_bo'] if d['hang_so_bo'] else '-':>6}")
    hang_cua = {d["dac_trung"]: d["hang"] for d in dong_g}
    tra_loi = {}
    for f, ten_vn in DAC_TRUNG_HOI.items():
        if f in hang_cua:
            tra_loi[f] = {"ten": ten_vn, "hang_moi": hang_cua[f], "hang_so_bo": cu.get(f, (None, None))[1]}
            print(f"  {ten_vn} ({f}): hạng {hang_cua[f]}" + (f" (sơ bộ: hạng {cu[f][1]})" if f in cu else ""))
    con_dau = all(tra_loi.get(f, {}).get("hang_moi", 99) <= 2 for f in DAC_TRUNG_HOI)
    d1 = dong_g[0]
    print(f"  Hai đặc trưng này {'VẪN' if con_dau else 'KHÔNG còn'} đứng hai hạng đầu. Hạng 1: {d1['dac_trung']}, lớp đóng góp "
          f"lớn nhất {d1['lop_dong_gop_lon_nhat']} ({C.vn(d1['ty_le_cua_lop_do_phan_tram'], 1)}% tổng các lớp); "
          f"phần của Mirai {C.vn(d1['ty_le_Mirai_phan_tram'], 1)}%.")

    # 3. Nhóm tương quan
    C.muc("3. Nhóm đặc trưng tương quan mạnh, |r| ≥ 0,65 theo Spearman hoặc Pearson (20.000 dòng nền train)")
    _, X_nen = C.doc_mau(dd, "nen_lime", cfg)
    nhom, cap = nhom_tuong_quan(X_nen.astype(float), feats)
    dong_n = []
    for k, ds in enumerate(sorted(nhom, key=lambda v: -I_j[v].sum()), 1):
        for j in sorted(ds, key=lambda j: -I_j[j]):
            dong_n.append({"nhom": k, "dac_trung": feats[j], "I_j": float(I_j[j]), "hang": hang_cua[feats[j]],
                           "tong_I_nhom": float(I_j[ds].sum()), "ty_le_nhom_phan_tram": float(I_j[ds].sum() / I_j.sum() * 100)})
        print(f"  Nhóm {k}: " + ", ".join(feats[j] for j in sorted(ds, key=lambda j: -I_j[j]))
              + f" | tổng I = {C.vn(float(I_j[ds].sum()), 3)} ({C.vn(float(I_j[ds].sum() / I_j.sum() * 100), 1)}%)")
    if not nhom:
        print("  Không có cặp nào |r| ≥ 0,65.")
    C.ghi_csv(pd.DataFrame(dong_n, columns=["nhom", "dac_trung", "I_j", "hang", "tong_I_nhom", "ty_le_nhom_phan_tram"]),
              os.path.join(dd.res["shap"], "shap_nhom_tuong_quan.csv"), dd)

    # 4. Cục bộ
    C.muc("4. SHAP cục bộ của XAI-Local (lớp dự đoán)")
    df_l, X_l = C.doc_mau(dd, "local", cfg)
    sv_l, t_l, _ = tinh_shap(expl, X_l, nf, nc, "cục bộ")
    k_l = np.array([CL.index(x) for x in df_l["du_doan"].astype(str)])
    phi = sv_l[np.arange(len(X_l)), :, k_l]
    z_l = np.asarray(m.decision_function(X_l), float)[np.arange(len(X_l)), k_l]
    bang_l = pd.DataFrame({"ma_dong": df_l["ma_dong"], "category": df_l["category"], "du_doan": df_l["du_doan"],
                           "dung": df_l["dung"], "xac_suat_du_doan": df_l["xac_suat_du_doan"],
                           "lop_giai_thich": df_l["du_doan"], "phi0": ev[k_l], "tong_phi": phi.sum(axis=1),
                           "z_decision_function": z_l, "sai_so_cong_tinh": np.abs(z_l - ev[k_l] - phi.sum(axis=1)),
                           "top5_shap": ["; ".join(feats[j] for j in C.top_k(v, 5)) for v in phi]})
    for j, f in enumerate(feats):
        bang_l[f"phi_{f}"] = phi[:, j]
    C.ghi_csv(bang_l, os.path.join(dd.res["shap"], "shap_local.csv"), dd)
    print(f"  {len(X_l)} mẫu ({int(df_l['dung'].sum())} đúng, {int((1 - df_l['dung']).sum())} sai), {C.vn(t_l, 1)} s")

    # 5. Đối chiếu hai lớp
    C.muc("5. Đối chiếu hai lớp: DDoS–DoS (nhóm A, C), Recon–Benign (nhóm B, D) (mục 4.3)")
    df_c, X_c = C.doc_mau(dd, "contrastive", cfg)
    sv_c, _, _ = tinh_shap(expl, X_c, nf, nc, "đối chiếu")
    P_c = m.predict_proba(X_c)
    z_c = np.asarray(m.decision_function(X_c), float)
    dong_c = []
    for i in range(len(X_c)):
        r = df_c.iloc[i]
        i1, i2 = CL.index(r["lop_1"]), CL.index(r["lop_2"])
        dphi = sv_c[i, :, i1] - sv_c[i, :, i2]
        d0 = float(ev[i1] - ev[i2])
        tg = d0 + float(dphi.sum())
        ln = float(np.log(max(P_c[i, i1], 1e-300)) - np.log(max(P_c[i, i2], 1e-300)))
        d = {"nhom": r["nhom"], "ma_dong": int(r["ma_dong"]), "category": r["category"], "du_doan": r["du_doan"],
             "lop_1": r["lop_1"], "lop_2": r["lop_2"], "p_lop_1": float(P_c[i, i1]), "p_lop_2": float(P_c[i, i2]),
             "ln_p1_p2": ln, "z1_tru_z2": float(z_c[i, i1] - z_c[i, i2]), "hieu_phi0": d0,
             "tong_hieu_phi": float(dphi.sum()), "tong": tg, "sai_so": abs(tg - ln),
             "top5_hieu_phi": "; ".join(f"{feats[j]} ({'+' if dphi[j] > 0 else '−'})" for j in C.top_k(dphi, 5))}
        d.update({f"dphi_{f}": float(dphi[j]) for j, f in enumerate(feats)})
        d.update({f"x_{f}": float(X_c.iloc[i, j]) for j, f in enumerate(feats)})
        dong_c.append(d)
    bang_cc = pd.DataFrame(dong_c)
    C.ghi_csv(bang_cc, os.path.join(dd.res["shap"], "shap_contrastive.csv"), dd)
    tk_c = {}
    for g_, gg in bang_cc.groupby("nhom"):
        md = gg[[f"dphi_{f}" for f in feats]].mean().to_numpy(dtype=float)
        tk_c[g_] = {"so_mau": int(len(gg)), "cap": f"{gg['lop_1'].iloc[0]} – {gg['lop_2'].iloc[0]}",
                    "tong_trung_binh": float(gg["tong"].mean()), "tong_trung_vi": float(gg["tong"].median()),
                    "ty_le_ung_ho_lop_1_phan_tram": float((gg["tong"] > 0).mean() * 100),
                    "sai_so_lon_nhat": float(gg["sai_so"].max()),
                    "top5_trung_binh": [{"dac_trung": feats[j], "dphi_tb": float(md[j])} for j in C.top_k(md, 5)]}
        print(f"  Nhóm {g_} ({tk_c[g_]['cap']}): {len(gg)} mẫu | tổng Δ trung bình {C.vn(tk_c[g_]['tong_trung_binh'], 3)} logit | "
              f"ủng hộ lớp 1: {C.vn(tk_c[g_]['ty_le_ung_ho_lop_1_phan_tram'], 0)}% | "
              "top: " + ", ".join(f"{x['dac_trung']} ({C.vn(x['dphi_tb'], 2)})" for x in tk_c[g_]["top5_trung_binh"][:3]))
    sai_ln = float(bang_cc["sai_so"].max()) if len(bang_cc) else None
    print(f"  |Δφ0 + ΣΔφ − ln(p1/p2)| lớn nhất: {sai_ln:.2e}" if sai_ln is not None else "  (không có mẫu)")
    C.ghi_csv(pd.DataFrame([{"nhom": k, **{x: v for x, v in t.items() if x != "top5_trung_binh"},
                             "top5_trung_binh": "; ".join(f"{a['dac_trung']} {a['dphi_tb']:+.3f}" for a in t["top5_trung_binh"])}
                            for k, t in tk_c.items()]),
              os.path.join(dd.res["shap"], "shap_contrastive_nhom.csv"), dd)

    # 6. Hình
    C.muc("6. Vẽ hình")
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    o = hang[::-1]
    ax.barh([feats[j] for j in o], I_j[o], color="#2e86c1")
    for y_, j in enumerate(o):
        ax.text(I_j[j], y_, " " + C.vn(float(I_j[j]), 3), va="center", fontsize=8)
    ax.xaxis.set_major_formatter(DAU_PHAY)
    ax.set_xlabel("I_j = trung bình đều 8 lớp của trung bình |SHAP| lớp thật (logit)")
    ax.set_title(f"SHAP toàn cục – HGB_B đã khóa ({h[:8]}), {C.vn(len(X_g))} mẫu kiểm định\n"
                 f"(tối đa {C.CO_MAU['global_moi_lop']} mẫu mỗi lớp thật; TreeExplainer, tree_path_dependent)")
    C.luu_hinh(fig, os.path.join(dd.fig["shap"], "fig_shap_global.png"), dd)

    fig, ax = plt.subplots(figsize=(15, 5.6))
    M = I[:, hang]
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(nf))
    ax.set_xticklabels([feats[j] for j in hang], rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(nc))
    ax.set_yticklabels([f"{c} ({N_c[c]})" for c in CL])
    nguong_mau = np.nanmax(M) * 0.6 if np.isfinite(M).any() else 1
    for i in range(nc):
        for j in range(nf):
            if np.isfinite(M[i, j]):
                ax.text(j, i, C.vn(float(M[i, j]), 2), ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > nguong_mau else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("trung bình |SHAP| (logit)")
    ax.set_title("SHAP theo lớp (8 × 18): trung bình |φ_jc| trên các mẫu có nhãn thật c, đầu ra lớp c; "
                 "cột xếp theo hạng toàn cục; số trong ngoặc là số mẫu")
    C.luu_hinh(fig, os.path.join(dd.fig["shap"], "fig_shap_by_class.png"), dd)

    ve_doi_chieu(plt, dd, bang_cc, "fig_contrastive_dos_ddos.png", ("DDoS", "DoS"), "A", "C", feats,
                 "Đối chiếu hai lớp DDoS – DoS (SHAP logit, HGB_B đã khóa). Đỏ: ủng hộ DDoS; xanh: ủng hộ DoS")
    ve_doi_chieu(plt, dd, bang_cc, "fig_contrastive_benign_recon.png", ("Recon", "Benign"), "B", "D", feats,
                 "Đối chiếu hai lớp Recon – Benign (SHAP logit, HGB_B đã khóa). Đỏ: ủng hộ Recon; xanh: ủng hộ Benign")
    for t_ in ("fig_shap_global.png", "fig_shap_by_class.png", "fig_contrastive_dos_ddos.png", "fig_contrastive_benign_recon.png"):
        print(f"  khoa_xai\\figures\\shap\\{t_}")

    tom = {"ngay_chay": C.bay_gio(), "mo_hinh_sha256": h, "shap_phien_ban": pb["shap"],
           "explainer": {"feature_perturbation": "tree_path_dependent", "model_output": "raw", "tao_ms": t_init * 1000},
           "cong_tinh": {k: tk_a[k] for k in ("so_mau", "so_lop", "sai_so_trung_binh", "sai_so_lon_nhat", "sai_so_p95",
                                                "so_ca_vuot_nguong", "nguong", "dat")},
           "toan_cuc": {"so_mau": int(len(X_g)), "theo_lop": N_c, "so_lop_co_mau": int(co.sum()),
                        "cach_tong_hop": "I_jc = TB |φ_jc| trên mẫu nhãn thật c; I_j = TB đều các lớp (giống báo cáo cũ)",
                        "top5": [d["dac_trung"] for d in dong_g[:5]], "hang_1": d1,
                        "hai_dac_trung_goi_va_thoi_gian_van_dung_dau": con_dau, "tra_loi": tra_loi,
                        "co_ket_qua_so_bo": bool(cu)},
           "nhom_tuong_quan": {"nguong": 0.65, "du_lieu": "20.000 dòng nền LIME (train bản khóa)",
                               "nhom": [[feats[j] for j in ds] for ds in nhom], "cap": cap},
           "cuc_bo": {"so_mau": int(len(X_l)), "dung": int(df_l["dung"].sum())},
           "doi_chieu": {"theo_nhom": tk_c, "sai_so_ln_lon_nhat": sai_ln},
           "giay": {"cong_tinh": t_a, "toan_cuc": t_g, "cuc_bo": t_l, "tong": time.time() - t_bd},
           "mau_da_dung": {k: cfg["mau"][k]["sha256"] for k in ("additivity", "global", "local", "contrastive", "nen_lime")}}
    C.ghi_json(p_xong, tom, dd)
    C.tieu_de(f"XONG BƯỚC 2 sau {C.vn((time.time() - t_bd) / 60, 1)} phút. Cộng tính: {'ĐẠT' if tk_a['dat'] else 'KHÔNG ĐẠT'} "
              f"(sai số lớn nhất {tk_a['sai_so_lon_nhat']:.1e}).\n"
              f"Top 3 toàn cục: {', '.join(d['dac_trung'] for d in dong_g[:3])}.\n"
              "Bước tiếp (tắt bớt ứng dụng, cắm sạc vì có đo thời gian): python 03_lime_comparison.py")


DAU_PHAY = None

if __name__ == "__main__":
    ap = C.tao_parser("T2 – tính lại SHAP trên HGB_B đã khóa")
    ap.add_argument("--chay-lai", action="store_true", help="chạy lại dù đã có kết quả (chỉ khi em dặn)")
    C.chay(TEN, ap.parse_args(), main)
