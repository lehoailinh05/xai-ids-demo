# -*- coding: utf-8 -*-
r"""T3 – Đối chiếu SHAP và LIME trên cùng tập mẫu, cùng lớp dự đoán, cùng mô hình (mục 5 của hướng dẫn).

Cách chạy (sau bước 1; nên tắt trình duyệt, ứng dụng nặng và cắm sạc vì có đo thời gian):
    python 03_lime_comparison.py

Cấu hình (mục 5.1): LimeTabularExplainer, nền 20.000 dòng train bản khóa, discretize_continuous=True, 2.000 mẫu nhiễu,
hạt 42 (mỗi mẫu đặt lại hạt 42 nên kết quả không phụ thuộc thứ tự), giải thích lớp dự đoán, lấy hệ số đủ 18 đặc trưng,
so theo chỉ số đặc trưng gốc (exp.as_map()), không theo chuỗi khoảng giá trị.
 1. Đồng thuận trên XAI-Local: Jaccard@5, Top-1; toàn bộ, mẫu đúng, mẫu sai, từng lớp (mục 5.2).
 2. Ổn định: 30 mẫu, LIME hạt 1, 2, 3, J_stab = (J12 + J13 + J23)/3; SHAP chạy hai lần kiểm tất định;
    exp.score (R² có trọng số của mô hình thay thế cục bộ) = độ trung thành cục bộ, không phải độ chính xác IDS (5.3).
 3. Thời gian (5.4): cùng danh sách mẫu XAI-Local cho SHAP và LIME, 1 luồng CPU, khởi động 10 lần không tính,
    đo riêng thời gian tạo explainer, 3 lượt, xuất trung bình, p50, p95, p99.
Kết quả: khoa_xai\results\lime, khoa_xai\figures\lime.
"""
import _chung as C  # đặt 1 luồng CPU trước khi nạp numpy

import os  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEN = "03_lime_comparison"
SO_BO = C.SO_BO_5_5


def dat_hat(expl, s):
    """Đặt lại hạt cho LIME (cả bộ rời rạc hóa) để mỗi lần giải thích không phụ thuộc lần trước."""
    rs = np.random.RandomState(s)
    expl.random_state = rs
    for phan in ("discretizer", "base"):          # bộ rời rạc hóa và LimeBase dùng chung một bộ sinh số
        d = getattr(expl, phan, None)
        if d is not None and hasattr(d, "random_state"):
            d.random_state = rs


def doc_lime(exp, k):
    mp = exp.as_map()
    if k not in mp:
        C.dung(f"LIME không trả hệ số cho lớp {k}: kiểm tra phiên bản lime.")
    ds = sorted(mp[k], key=lambda t: -abs(t[1]))
    sc = exp.score
    sc = sc.get(k) if isinstance(sc, dict) else sc
    lp = getattr(exp, "local_pred", None)
    lp = lp.get(k) if isinstance(lp, dict) else lp
    lp = float(np.ravel(lp)[0]) if lp is not None else None
    return [int(i) for i, _ in ds], {int(i): float(w) for i, w in ds}, (float(sc) if sc is not None else None), lp


def main(dd, args):
    C.tieu_de("BƯỚC 3 (T3) – ĐỐI CHIẾU SHAP VÀ LIME")
    t_bd = time.time()
    cfg = C.doc_cau_hinh(dd)
    pb = C.kiem_moi_truong(can_xai=True)
    p_xong = os.path.join(dd.res["lime"], "xai_summary.json")
    if os.path.exists(p_xong) and not args.chay_lai:
        C.dung("bước 3 đã chạy xong trước đó (có results\\lime\\xai_summary.json). Không chạy lại để giữ kết quả; "
               "chỉ thêm --chay-lai khi em dặn.")
    m, h = C.nap_mo_hinh(dd.mo_hinh_goc, cfg["mo_hinh"]["sha256"])
    feats, CL = cfg["features"], cfg["mo_hinh"]["classes"]
    nf, nc = len(feats), len(CL)
    L = cfg["lime"]
    NS, K, SEED = int(L["num_samples"]), int(L["top_k"]), int(L["seed_chinh"])
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    plt, dau_phay = C.plt_cai()
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    df_l, X_l = C.doc_mau(dd, "local", cfg)
    df_s, X_s = C.doc_mau(dd, "stability", cfg)
    _, X_n = C.doc_mau(dd, "nen_lime", cfg)
    nen = X_n.to_numpy(dtype=float)
    n = len(X_l)
    k_l = [CL.index(x) for x in df_l["du_doan"].astype(str)]
    print(f"  Mẫu so sánh {n} (đúng {int(df_l['dung'].sum())}, sai {n - int(df_l['dung'].sum())}); ổn định {len(X_s)}; "
          f"nền LIME {C.vn(len(nen))} dòng train; {NS} mẫu nhiễu; top {K}")

    def tao_shap():
        return shap.TreeExplainer(m, feature_perturbation="tree_path_dependent", model_output="raw")

    def tao_lime():
        return LimeTabularExplainer(nen, mode="classification", feature_names=list(feats), class_names=list(CL),
                                    discretize_continuous=True, discretizer="quartile", random_state=SEED)

    def du_doan(A):
        # Mẫu nhiễu của LIME là số thực; đưa thẳng vào mô hình dạng float64 (HGB vốn tính trên float64), KHÔNG ép về kiểu
        # của dữ liệu: 18 đặc trưng có cột uint8, uint32, ép số thực về số nguyên sẽ làm tròn xuống, sai mẫu nhiễu.
        return m.predict_proba(pd.DataFrame(np.asarray(A, dtype=np.float64), columns=feats))

    def shap_mot(expl, i, X):
        return C.shap_3d(expl.shap_values(X.iloc[[i]], check_additivity=False), 1, nf, nc)[0]

    def lime_mot(expl, x, k, hat):
        dat_hat(expl, hat)
        return expl.explain_instance(x, du_doan, labels=(k,), num_features=nf, num_samples=NS)

    expl_s, expl_l = tao_shap(), tao_lime()
    # kiểm nhanh 1 mẫu
    e0 = lime_mot(expl_l, X_l.iloc[0].to_numpy(dtype=float), k_l[0], SEED)
    tt0, _, sc0, _ = doc_lime(e0, k_l[0])
    print(f"  Kiểm nhanh: LIME trả {len(tt0)} hệ số (cần {nf}), score {sc0}; SHAP mảng {shap_mot(expl_s, 0, X_l).shape}")
    if len(tt0) != nf:
        C.dung("LIME không trả đủ 18 hệ số.")

    # 1. Đồng thuận
    C.muc(f"1. Đồng thuận SHAP–LIME trên {n} mẫu (mục 5.2)")
    dong, t0 = [], time.perf_counter()
    for i in range(n):
        k = k_l[i]
        phi = shap_mot(expl_s, i, X_l)[:, k]
        ts = C.top_k(phi, K)
        exp = lime_mot(expl_l, X_l.iloc[i].to_numpy(dtype=float), k, SEED)
        thu_tu, w, sc, lp = doc_lime(exp, k)
        tl = thu_tu[:K]
        p_k = float(df_l["xac_suat_du_doan"].iloc[i])
        dong.append({"ma_dong": int(df_l["ma_dong"].iloc[i]), "category": df_l["category"].iloc[i],
                     "du_doan": df_l["du_doan"].iloc[i], "dung": int(df_l["dung"].iloc[i]), "lop_giai_thich": CL[k],
                     "xac_suat_du_doan": p_k,
                     "top5_shap": "; ".join(feats[j] for j in ts), "top5_lime": "; ".join(feats[j] for j in tl),
                     "top1_shap": feats[ts[0]], "top1_lime": feats[tl[0]],
                     "so_trung": len(set(ts) & set(tl)), "jaccard5": C.jaccard(ts, tl), "top1_trung": int(ts[0] == tl[0]),
                     "lime_score_R2": sc, "lime_du_doan_cuc_bo": lp,
                     "chenh_du_doan_cuc_bo": (abs(lp - p_k) if lp is not None else None),
                     **{f"shap_{f}": float(phi[j]) for j, f in enumerate(feats)},
                     **{f"lime_{f}": float(w.get(j, 0.0)) for j, f in enumerate(feats)}})
        if (i + 1) % 20 == 0 or i + 1 == n:
            da = time.perf_counter() - t0
            print(f"    {i + 1:>3}/{n} | {da:5.0f} s | còn khoảng {da / (i + 1) * (n - i - 1):4.0f} s", flush=True)
    bang = pd.DataFrame(dong)
    C.ghi_csv(bang, os.path.join(dd.res["lime"], "shap_lime_comparison.csv"), dd)

    def tom_nhom(g):
        dg, sg = g[g["dung"] == 1], g[g["dung"] == 0]
        return {"so_mau": int(len(g)), "so_dung": int(len(dg)), "so_sai": int(len(sg)),
                "jaccard5_tb": float(g["jaccard5"].mean()) if len(g) else None,
                "top1_phan_tram": float(g["top1_trung"].mean() * 100) if len(g) else None,
                "jaccard5_dung": float(dg["jaccard5"].mean()) if len(dg) else None,
                "jaccard5_sai": float(sg["jaccard5"].mean()) if len(sg) else None}
    theo_lop = [{"lop_that": "Tất cả", **tom_nhom(bang)}] + [
        {"lop_that": c, **tom_nhom(bang[bang["category"] == c])} for c in CL]
    C.ghi_csv(pd.DataFrame(theo_lop), os.path.join(dd.res["lime"], "shap_lime_by_class.csv"), dd)
    tat_ca = theo_lop[0]
    phan_bo = {f"{v:.3f}": int(np.isclose(bang["jaccard5"], v).sum()) for v in (0, 1 / 9, 2 / 8, 3 / 7, 4 / 6, 1)}
    print(f"  Jaccard@5 = {C.vn(tat_ca['jaccard5_tb'], 3)} (mốc ngẫu nhiên 0,174) | Top-1 = {C.vn(tat_ca['top1_phan_tram'], 1)}% "
          f"| đúng {C.vn(tat_ca['jaccard5_dung'], 3)} (n = {tat_ca['so_dung']}) | sai {C.vn(tat_ca['jaccard5_sai'], 3)} "
          f"(n = {tat_ca['so_sai']})")
    for d in theo_lop[1:]:
        print(f"    {d['lop_that']:<11} n = {d['so_mau']:>2} | Jaccard {C.vn(d['jaccard5_tb'], 3)} | Top-1 {C.vn(d['top1_phan_tram'], 0)}%")

    # 2. Ổn định, tất định SHAP, trung thành
    C.muc(f"2. Ổn định LIME ({len(X_s)} mẫu, hạt {L['seed_on_dinh']}), tất định SHAP, trung thành cục bộ (mục 5.3)")
    dong_s = []
    for i in range(len(X_s)):
        k = CL.index(str(df_s["du_doan"].iloc[i]))
        x = X_s.iloc[i].to_numpy(dtype=float)
        tops = [doc_lime(lime_mot(expl_l, x, k, s), k)[0][:K] for s in L["seed_on_dinh"]]
        j12, j13, j23 = C.jaccard(tops[0], tops[1]), C.jaccard(tops[0], tops[2]), C.jaccard(tops[1], tops[2])
        dong_s.append({"ma_dong": int(df_s["ma_dong"].iloc[i]), "category": df_s["category"].iloc[i],
                       "du_doan": df_s["du_doan"].iloc[i], "dung": int(df_s["dung"].iloc[i]),
                       **{f"top5_hat_{s}": "; ".join(feats[j] for j in t) for s, t in zip(L["seed_on_dinh"], tops)},
                       "J12": j12, "J13": j13, "J23": j23, "J_stab": (j12 + j13 + j23) / 3})
    bang_s = pd.DataFrame(dong_s)
    C.ghi_csv(bang_s, os.path.join(dd.res["lime"], "lime_stability.csv"), dd)
    sv1 = C.shap_3d(expl_s.shap_values(X_l, check_additivity=False), n, nf, nc)
    sv2 = C.shap_3d(tao_shap().shap_values(X_l, check_additivity=False), n, nf, nc)
    chenh_shap = float(np.abs(sv1 - sv2).max())
    trung = bang[["ma_dong", "category", "du_doan", "dung", "lop_giai_thich", "lime_score_R2", "lime_du_doan_cuc_bo",
                  "xac_suat_du_doan", "chenh_du_doan_cuc_bo"]]
    C.ghi_csv(trung, os.path.join(dd.res["lime"], "lime_local_fidelity.csv"), dd)
    print(f"  J_stab trung bình = {C.vn(float(bang_s['J_stab'].mean()), 3)} | SHAP hai lần chênh lớn nhất {chenh_shap:.1e} "
          f"({'tất định' if chenh_shap == 0 else 'KHÔNG tất định'}) | R² LIME trung bình "
          f"{C.vn(float(bang['lime_score_R2'].mean()), 3)} (trung vị {C.vn(float(bang['lime_score_R2'].median()), 3)})")

    # 3. Thời gian
    C.muc(f"3. Thời gian giải thích: {n} mẫu × {C.DO_THOI_GIAN['so_luot']} lượt, khởi động {C.DO_THOI_GIAN['khoi_dong']} lần (mục 5.4)")
    print("  Đừng dùng máy trong lúc đo.")
    dong_t, khoi_tao = [], {"SHAP": [], "LIME": []}
    for _ in range(C.DO_THOI_GIAN["so_luot"]):
        t0 = time.perf_counter()
        tao_shap()
        khoi_tao["SHAP"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        tao_lime()
        khoi_tao["LIME"].append((time.perf_counter() - t0) * 1000)
    for luot, ms in enumerate(khoi_tao["SHAP"], 1):
        dong_t.append({"phuong_phap": "SHAP", "loai": "khoi_tao_explainer", "luot": luot, "ma_dong": None, "ms": ms})
    for luot, ms in enumerate(khoi_tao["LIME"], 1):
        dong_t.append({"phuong_phap": "LIME", "loai": "khoi_tao_explainer", "luot": luot, "ma_dong": None, "ms": ms})
    for i in range(min(C.DO_THOI_GIAN["khoi_dong"], n)):
        shap_mot(expl_s, i, X_l)
        lime_mot(expl_l, X_l.iloc[i].to_numpy(dtype=float), k_l[i], SEED)
    t_all = time.perf_counter()
    for luot in range(1, C.DO_THOI_GIAN["so_luot"] + 1):
        for i in range(n):
            row = X_l.iloc[[i]]
            t0 = time.perf_counter()
            expl_s.shap_values(row, check_additivity=False)
            dong_t.append({"phuong_phap": "SHAP", "loai": "giai_thich", "luot": luot,
                           "ma_dong": int(df_l["ma_dong"].iloc[i]), "ms": (time.perf_counter() - t0) * 1000})
        for i in range(n):
            x = X_l.iloc[i].to_numpy(dtype=float)
            dat_hat(expl_l, SEED)
            t0 = time.perf_counter()
            expl_l.explain_instance(x, du_doan, labels=(k_l[i],), num_features=nf, num_samples=NS)
            dong_t.append({"phuong_phap": "LIME", "loai": "giai_thich", "luot": luot,
                           "ma_dong": int(df_l["ma_dong"].iloc[i]), "ms": (time.perf_counter() - t0) * 1000})
        print(f"    lượt {luot}/{C.DO_THOI_GIAN['so_luot']} xong ({time.perf_counter() - t_all:5.0f} s)", flush=True)
    bang_t = pd.DataFrame(dong_t)
    C.ghi_csv(bang_t, os.path.join(dd.res["lime"], "xai_latency.csv"), dd)
    gt = bang_t[bang_t["loai"] == "giai_thich"]
    tg = {pp: C.thong_ke(gt[gt["phuong_phap"] == pp]["ms"]) for pp in ("SHAP", "LIME")}
    tg_luot = {pp: {str(l): C.thong_ke(gt[(gt["phuong_phap"] == pp) & (gt["luot"] == l)]["ms"])
                    for l in range(1, C.DO_THOI_GIAN["so_luot"] + 1)} for pp in ("SHAP", "LIME")}
    for pp in ("SHAP", "LIME"):
        t = tg[pp]
        print(f"  {pp}: trung bình {C.vn(t['tb'], 1)} | p50 {C.vn(t['p50'], 1)} | p95 {C.vn(t['p95'], 1)} | "
              f"p99 {C.vn(t['p99'], 1)} ms | tạo explainer {C.vn(float(np.median(khoi_tao[pp])), 1)} ms")

    # 4. Hình
    C.muc("4. Vẽ hình")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    gia_tri = [0, 1 / 9, 2 / 8, 3 / 7, 4 / 6, 1]
    xs = np.arange(len(gia_tri))
    for dich, nhom, mau, ten in ((-0.2, 1, "#2e86c1", "dự đoán đúng"), (0.2, 0, "#c0392b", "dự đoán sai")):
        g = bang[bang["dung"] == nhom]["jaccard5"]
        ax.bar(xs + dich, [int(np.isclose(g, v).sum()) for v in gia_tri], width=0.4, color=mau,
               label=f"{ten} (n = {len(g)}, TB {C.vn(float(g.mean()) if len(g) else None, 3)})")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{C.vn(v, 3)}\n({k} trùng)" for k, v in enumerate(gia_tri)])
    ax.set_xlabel("Jaccard@5 giữa top 5 SHAP và top 5 LIME")
    ax.set_ylabel("Số mẫu")
    ax.set_title(f"Phân bố Jaccard@5 – HGB_B đã khóa, {n} mẫu; TB {C.vn(tat_ca['jaccard5_tb'], 3)}, "
                 f"mốc ngẫu nhiên 0,174 (giữa 1 và 2 đặc trưng trùng)", fontsize=10)
    ax.legend()
    C.luu_hinh(fig, os.path.join(dd.fig["lime"], "fig_jaccard_distribution.png"), dd)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    du_lieu = [gt[gt["phuong_phap"] == pp]["ms"].to_numpy() for pp in ("SHAP", "LIME")]
    ax.boxplot(du_lieu, showfliers=True, widths=0.5)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"SHAP\np50 {C.vn(tg['SHAP']['p50'], 1)} · p95 {C.vn(tg['SHAP']['p95'], 1)} ms",
                        f"LIME\np50 {C.vn(tg['LIME']['p50'], 1)} · p95 {C.vn(tg['LIME']['p95'], 1)} ms"])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(dau_phay)
    ax.set_ylabel("ms mỗi mẫu")
    ax.set_title(f"Thời gian giải thích một mẫu: {n} mẫu × {C.DO_THOI_GIAN['so_luot']} lượt, 1 luồng CPU, "
                 f"khởi động {C.DO_THOI_GIAN['khoi_dong']} lần không tính", fontsize=10)
    C.luu_hinh(fig, os.path.join(dd.fig["lime"], "fig_xai_latency.png"), dd)
    print("  khoa_xai\\figures\\lime\\fig_jaccard_distribution.png\n  khoa_xai\\figures\\lime\\fig_xai_latency.png")

    b55 = {"so_mau": n, "jaccard5": tat_ca["jaccard5_tb"], "top1_phan_tram": tat_ca["top1_phan_tram"],
           "jaccard5_dung": tat_ca["jaccard5_dung"], "jaccard5_sai": tat_ca["jaccard5_sai"],
           "on_dinh_lime_J_stab": float(bang_s["J_stab"].mean()),
           "trung_thanh_lime_R2_trung_binh": float(bang["lime_score_R2"].mean()),
           "shap_p50_ms": tg["SHAP"]["p50"], "shap_p95_ms": tg["SHAP"]["p95"],
           "lime_p50_ms": tg["LIME"]["p50"], "lime_p95_ms": tg["LIME"]["p95"]}
    tom = {"ngay_chay": C.bay_gio(), "mo_hinh_sha256": h, "bang_5_5": b55,
           "so_mau": {"tong": n, "dung": tat_ca["so_dung"], "sai": tat_ca["so_sai"],
                      "theo_lop": {d["lop_that"]: d["so_mau"] for d in theo_lop[1:]}},
           "dong_thuan": {"tat_ca": tat_ca, "theo_lop": theo_lop[1:], "phan_bo_jaccard": phan_bo,
                          "jaccard5_trung_vi": float(bang["jaccard5"].median()), "moc_ngau_nhien": C.MOC_NGAU_NHIEN_JACCARD},
           "on_dinh": {"so_mau": int(len(bang_s)), "hat": L["seed_on_dinh"], "J_stab_tb": float(bang_s["J_stab"].mean()),
                       "J12_tb": float(bang_s["J12"].mean()), "J13_tb": float(bang_s["J13"].mean()),
                       "J23_tb": float(bang_s["J23"].mean())},
           "shap_tat_dinh": {"chenh_lon_nhat_hai_lan": chenh_shap, "tat_dinh": chenh_shap == 0},
           "trung_thanh": {"chi_so": "exp.score: R² có trọng số của mô hình tuyến tính thay thế trên các mẫu nhiễu",
                           "R2_tb": float(bang["lime_score_R2"].mean()), "R2_trung_vi": float(bang["lime_score_R2"].median()),
                           "chenh_du_doan_cuc_bo_tb": float(pd.to_numeric(bang["chenh_du_doan_cuc_bo"]).mean())},
           "thoi_gian": {"giai_thich_ms": tg, "theo_luot": tg_luot,
                         "khoi_tao_ms": {pp: C.thong_ke(v) for pp, v in khoi_tao.items()},
                         "khoi_dong_khong_tinh": C.DO_THOI_GIAN["khoi_dong"], "so_luot": C.DO_THOI_GIAN["so_luot"],
                         "shap_check_additivity": False, "dau_vao_shap": "DataFrame 1 dòng",
                         "dau_vao_lime": "mảng 1 chiều, 2.000 mẫu nhiễu", "so_luong_cpu": 1},
           "cau_hinh_lime": {**L, "nen": int(len(nen)), "giai_thich": "lớp dự đoán", "so_theo": "exp.as_map() chỉ số gốc",
                             "hat_moi_mau": "đặt lại hạt 42 trước mỗi mẫu (cả bộ rời rạc hóa và LimeBase)",
                             "kieu_so_mau_nhieu": "float64, không ép về kiểu nguyên của dữ liệu (uint8, uint32)"},
           "phien_ban": {k: pb.get(k) for k in ("python", "numpy", "pandas", "scikit-learn", "shap", "lime")},
           "so_bo_theo_huong_dan": SO_BO, "giay": time.time() - t_bd,
           "mau_da_dung": {k: cfg["mau"][k]["sha256"] for k in ("local", "stability", "nen_lime")}}
    C.ghi_json(p_xong, tom, dd)

    C.tieu_de("BẢNG 5.5 – KẾT QUẢ (cột sơ bộ chép từ hướng dẫn; hai cột khác mô hình và khác tập mẫu)")
    hang = [("Số mẫu", SO_BO["so_mau"], str(n)),
            ("Jaccard@5", SO_BO["jaccard5"], C.vn(b55["jaccard5"], 3)),
            ("Top-1 Agreement", SO_BO["top1"], C.vn(b55["top1_phan_tram"], 1) + "%"),
            ("Jaccard – đúng", SO_BO["jaccard_dung"], C.vn(b55["jaccard5_dung"], 3) + f" (n = {tat_ca['so_dung']})"),
            ("Jaccard – sai", SO_BO["jaccard_sai"], C.vn(b55["jaccard5_sai"], 3) + f" (n = {tat_ca['so_sai']})"),
            ("Ổn định LIME", SO_BO["on_dinh"], C.vn(b55["on_dinh_lime_J_stab"], 3)),
            ("Trung thành LIME (R² TB)", SO_BO["trung_thanh"], C.vn(b55["trung_thanh_lime_R2_trung_binh"], 3)),
            ("SHAP p50 / p95", SO_BO["shap"], f"{C.vn(b55['shap_p50_ms'], 1)} / {C.vn(b55['shap_p95_ms'], 1)} ms"),
            ("LIME p50 / p95", SO_BO["lime"], f"{C.vn(b55['lime_p50_ms'], 1)} / {C.vn(b55['lime_p95_ms'], 1)} ms")]
    print(f"  {'Chỉ số':<26}{'HGB_B sơ bộ':<20}HGB_B đã khóa")
    for a, b, c in hang:
        print(f"  {a:<26}{b:<20}{c}")
    C.tieu_de(f"XONG BƯỚC 3 sau {C.vn((time.time() - t_bd) / 60, 1)} phút.\n"
              "Bước tiếp (khoảng 30 phút, không dùng máy trong lúc chạy): python 04_gateway_evaluation.py")


if __name__ == "__main__":
    ap = C.tao_parser("T3 – đối chiếu SHAP và LIME")
    ap.add_argument("--chay-lai", action="store_true", help="chạy lại dù đã có kết quả (chỉ khi em dặn)")
    C.chay(TEN, ap.parse_args(), main)
