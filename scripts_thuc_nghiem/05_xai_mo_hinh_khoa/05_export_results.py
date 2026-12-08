# -*- coding: utf-8 -*-
r"""T5 – Tổng hợp, đối chiếu kết quả và đóng gói gửi thầy (mục 7, 8 của hướng dẫn thực nghiệm bổ sung).

Cách chạy (sau bước 2, 3, 4; chạy lại được nhiều lần, ví dụ sau khi thêm ảnh dashboard vào khoa_xai\dashboard
hoặc sau khi vẽ lại hình đối chiếu bằng 06_ve_lai_hinh_doi_chieu.py):
    python 05_export_results.py

Làm gì:
 1. Kiểm đủ tệp đầu ra của T1–T4 và phương trình cân bằng gateway; liệt kê tệp còn thiếu; kiểm thư mục dashboard.
 2. results\final_summary.csv: các chỉ số chính của T2, T3, T4 (GW06 tắt XAI ghi N/A).
 3. results\bang_doi_chieu_so_bo_va_khoa.csv: hai cột "HGB_B sơ bộ" / "HGB_B đã khóa" (khác mô hình, khác tập mẫu,
    KHÔNG gọi chênh lệch là cải thiện). Cột sơ bộ: bảng 5.5 của hướng dẫn, SHAP và gateway sơ bộ còn lưu trên máy.
 4. results\bang_ket_qua.md: bảng 5.5, đồng thuận theo nhóm (toàn bộ, đúng, sai, từng lớp), 6.6 và các số chính,
    viết số kiểu Việt Nam để chép vào Chương 4.
 5. manifest.json, README.md (lệnh chạy, ý nghĩa thư mục, điều kiện đo, giới hạn, lỗi còn tồn tại), rồi gói
    CDTN_Linh_HGBB_XAI_Final.zip (không có mô hình, train/val đầy đủ, tập kiểm thử, token, khóa hay Secrets).

Bản 2 (08/12/2026): thêm Top-1 cho mẫu đúng / sai và bảng đồng thuận theo nhóm (tính lại từ
results\lime\shap_lime_comparison.csv, không chạy lại bước 3), ghi N/A cho GW06, ghi đúng đơn vị MiB cho RAM sơ bộ,
README thêm mục Điều kiện đo, Lỗi còn tồn tại, Cập nhật; kiểm thư mục dashboard và hình đối chiếu vẽ lại.
"""
import _chung as C  # đặt 1 luồng CPU trước khi nạp numpy

import glob  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

import pandas as pd  # noqa: E402

TEN = "05_export_results"
PHIEN_BAN_05 = "2 (08/12/2026)"
GOI = "CDTN_Linh_HGBB_XAI_Final"
CAN = {
    "T1": ["configs/experiment_config.json", "configs/model_sha256.txt", "configs/data_manifest.json",
           "requirements_run.txt"] + [f"samples/{v}" for v in C.TEN_MAU.values()],
    "T2": ["results/shap/" + t for t in ("shap_additivity.csv", "shap_additivity_summary.json", "shap_global.csv",
                                          "shap_by_class.csv", "shap_local.csv", "shap_contrastive.csv",
                                          "shap_summary.json")]
          + ["figures/shap/" + t for t in ("fig_shap_global.png", "fig_shap_by_class.png", "fig_contrastive_dos_ddos.png",
                                           "fig_contrastive_benign_recon.png")],
    "T3": ["results/lime/" + t for t in ("shap_lime_comparison.csv", "shap_lime_by_class.csv", "lime_stability.csv",
                                          "lime_local_fidelity.csv", "xai_latency.csv", "xai_summary.json")]
          + ["figures/lime/fig_jaccard_distribution.png", "figures/lime/fig_xai_latency.png"],
    "T4": ["results/gateway/gateway_all_runs.csv", "results/gateway/gateway_aggregate.csv",
           "results/gateway/gateway_tom_tat.json"]
          + [f"results/gateway/{m}_R{k}/gateway_{x}_{m}_R{k}.{e}" for k in range(1, C.SO_LAN_GATEWAY + 1)
             for m, *_ in C.KICH_BAN for x, e in (("log", "jsonl"), ("summary", "json"))]
          + ["figures/gateway/" + t for t in ("fig_gateway_throughput.png", "fig_gateway_latency.png",
                                              "fig_gateway_coverage.png", "fig_gateway_overload.png")],
}
SO_BO_GW = {"GW01": "gateway_summary_rate5.json", "GW02": "gateway_summary_rate10.json",
            "GW03": "gateway_summary_rate20.json", "GW04": "gateway_summary_rate50.json",
            "GW05": "gateway_summary_rate20_x300.json"}
CAP_NHAT_08_12 = [
    "Vẽ lại figures/shap/fig_contrastive_dos_ddos.png, fig_contrastive_benign_recon.png bằng 06_ve_lai_hinh_doi_chieu.py "
    "từ results/shap/shap_contrastive.csv, không tính lại SHAP (bản 07/12: chú thích ô dưới che thanh syn_flag_number, "
    "time_to_live; màu hai nhóm trùng màu chiều ủng hộ). Mã băm ở results/shap/ve_lai_hinh_doi_chieu.json.",
    "Thêm Top-1 cho mẫu đúng / sai và bảng đồng thuận theo nhóm (toàn bộ, đúng, sai, từng lớp; mục 5.2), tính lại từ "
    "results/lime/shap_lime_comparison.csv, không chạy lại bước 3.",
    "final_summary.csv ghi N/A cho các chỉ số XAI của GW06 (XAI tắt, mẫu số bằng 0).",
    "Bảng đối chiếu ghi RAM sơ bộ bằng MiB: tệp sơ bộ ghi nhãn MB nhưng tính bằng 2^20 byte.",
    "Thêm thư mục dashboard/ (ảnh chụp dashboard, GHI_CHU_DASHBOARD.md) và các mục Điều kiện đo, Lỗi còn tồn tại "
    "trong README.",
]


def doc(dd, rel):
    p = os.path.join(dd.ra, *rel.split("/"))
    return C.doc_json(p) if os.path.exists(p) else None


def gio(iso):
    """'2026-12-07T20:38:41+07:00' -> '20:38 ngày 07/12/2026'."""
    if not isinstance(iso, str) or len(iso) < 16:
        return "?"
    return f"{iso[11:16]} ngày {iso[8:10]}/{iso[5:7]}/{iso[:4]}"


def dong_thuan_theo_nhom(dd):
    """Jaccard@5 và Top-1 cho toàn bộ, mẫu đúng, mẫu sai và từng lớp thật (mục 5.2 của hướng dẫn).

    Tính lại từ results\\lime\\shap_lime_comparison.csv (mỗi dòng một mẫu do bước 3 ghi), không chạy lại LIME."""
    p = os.path.join(dd.res["lime"], "shap_lime_comparison.csv")
    if not os.path.exists(p):
        return None
    t = pd.read_csv(C.kiem_doc(p), encoding="utf-8-sig", dtype={"category": str, "du_doan": str})

    def tb(y, cot, nhan=1.0):
        return float(y[cot].mean()) * nhan if len(y) else None

    def tk(ten, y):
        d, s = y[y["dung"] == 1], y[y["dung"] == 0]
        return {"nhom": ten, "so_mau": int(len(y)), "so_dung": int(len(d)), "so_sai": int(len(s)),
                "jaccard5": tb(y, "jaccard5"), "jaccard5_dung": tb(d, "jaccard5"), "jaccard5_sai": tb(s, "jaccard5"),
                "top1": tb(y, "top1_trung", 100), "top1_dung": tb(d, "top1_trung", 100),
                "top1_sai": tb(s, "top1_trung", 100),
                "lime_R2_tb": tb(y, "lime_score_R2"),
                "lime_R2_duoi_0_1": int((y["lime_score_R2"] < 0.1).sum()) if "lime_score_R2" in y else None}
    lop = [c for c in C.CLASSES if c in set(t["category"])]
    return {"nguon": "results/lime/shap_lime_comparison.csv", "nguon_sha256": C.sha256(p),
            "tat_ca": tk("Tất cả", t), "theo_lop": [tk(c, t[t["category"] == c]) for c in lop]}


def main(dd, args):
    C.tieu_de("BƯỚC 5 (T5) – TỔNG HỢP, ĐỐI CHIẾU VÀ ĐÓNG GÓI  (05 bản " + PHIEN_BAN_05 + ")")
    t_bd = time.time()
    cfg = C.doc_cau_hinh(dd)
    pb = C.kiem_moi_truong(can_xai=True, in_ra=False)

    C.muc("1. Kiểm đủ tệp đầu ra")
    thieu, xong = {}, {}
    for buoc, ds in CAN.items():
        th = [t for t in ds if not os.path.exists(os.path.join(dd.ra, *t.split("/")))]
        thieu[buoc], xong[buoc] = th, not th
        C.dong(f"{buoc}: {len(ds) - len(th)}/{len(ds)} tệp", "đủ" if not th else "thiếu: " + ", ".join(th[:4])
               + (" …" if len(th) > 4 else ""), not th)
    s2, s3, s4 = doc(dd, "results/shap/shap_summary.json"), doc(dd, "results/lime/xai_summary.json"), \
        doc(dd, "results/gateway/gateway_tom_tat.json")
    ag_p = os.path.join(dd.res["gateway"], "gateway_aggregate.csv")
    ag = pd.read_csv(ag_p, encoding="utf-8-sig") if os.path.exists(ag_p) else None
    ar_p = os.path.join(dd.res["gateway"], "gateway_all_runs.csv")
    ar = pd.read_csv(ar_p, encoding="utf-8-sig") if os.path.exists(ar_p) else None
    if s4 is not None:
        C.dong("Cân bằng gateway ở mọi phiên bật XAI", "ĐÚNG" if s4["can_bang_moi_phien_bat_xai"] else "SAI",
               s4["can_bang_moi_phien_bat_xai"])
        C.dong("Mọi phiên dùng đúng mô hình khóa", ", ".join(x[:8] for x in s4["model_sha256_moi_phien"]),
               s4["model_sha256_moi_phien"] == [cfg["mo_hinh"]["sha256"]])
    anh = sorted(f for f in os.listdir(dd.dashboard) if os.path.isfile(os.path.join(dd.dashboard, f))) \
        if os.path.isdir(dd.dashboard) else []
    C.dong("dashboard/ (ảnh chụp, ghi chú)", f"{len(anh)} tệp" if anh else "TRỐNG", bool(anh))
    vl = doc(dd, "results/shap/ve_lai_hinh_doi_chieu.json")
    if vl:
        khop = all(os.path.exists(os.path.join(dd.fig["shap"], f)) and C.sha256(os.path.join(dd.fig["shap"], f)) == h
                   for f, h in vl["hinh_sha256"].items())
        C.dong("Hình đối chiếu hai lớp", f"vẽ lại lúc {gio(vl['ngay_ve_lai'])}"
               + ("" if khop else " – ĐÃ BỊ SỬA SAU KHI VẼ LẠI"), khop)
        if not khop:
            C.dung("hình đối chiếu khác mã băm ghi lúc vẽ lại: chạy lại python 06_ve_lai_hinh_doi_chieu.py rồi chạy lại bước 5.")
    else:
        C.dong("Hình đối chiếu hai lớp", "bản bước 2 (chưa vẽ lại bằng 06_ve_lai_hinh_doi_chieu.py)", False)
    dn = dong_thuan_theo_nhom(dd)
    if dn and s3:
        b = s3["bang_5_5"]
        lech = max(abs(dn["tat_ca"]["jaccard5"] - b["jaccard5"]), abs(dn["tat_ca"]["top1"] - b["top1_phan_tram"]),
                   abs(dn["tat_ca"]["jaccard5_dung"] - b["jaccard5_dung"]), abs(dn["tat_ca"]["jaccard5_sai"] - b["jaccard5_sai"]))
        C.dong("Đồng thuận tính lại khớp xai_summary.json", f"lệch lớn nhất {lech:.1e}", lech < 1e-9)
        if lech >= 1e-9:
            C.dung("shap_lime_comparison.csv không khớp xai_summary.json của bước 3. Không đóng gói; báo em.")
        C.dong("Top-1: mẫu đúng / mẫu sai", f"{C.vn(dn['tat_ca']['top1_dung'], 1)}% (n = {dn['tat_ca']['so_dung']}) / "
               f"{C.vn(dn['tat_ca']['top1_sai'], 1)}% (n = {dn['tat_ca']['so_sai']})")

    # 2. final_summary.csv
    C.muc("2. results\\final_summary.csv và bảng đối chiếu")
    fs = []

    def them(buoc, chi_so, gia_tri, don_vi="", ghi_chu=""):
        fs.append({"buoc": buoc, "chi_so": chi_so, "gia_tri": gia_tri, "don_vi": don_vi, "ghi_chu": ghi_chu})
    them("T1", "mô hình SHA-256", cfg["mo_hinh"]["sha256"])
    them("T1", "số vòng boosting", cfg["mo_hinh"]["n_iter"])
    for k, v in cfg["mau"].items():
        them("T1", f"số dòng {v['tep']}", v["so_dong"])
    if s2:
        ct = s2["cong_tinh"]
        them("T2", "cộng tính: sai số lớn nhất", ct["sai_so_lon_nhat"], "logit", f"{ct['so_mau']} mẫu × {ct['so_lop']} lớp")
        them("T2", "cộng tính: số ca vượt 1e-6", ct["so_ca_vuot_nguong"])
        them("T2", "SHAP toàn cục: top 5", "; ".join(s2["toan_cuc"]["top5"]), "", "I_j trung bình đều 8 lớp")
        them("T2", "hạng 1: lớp đóng góp lớn nhất", s2["toan_cuc"]["hang_1"]["lop_dong_gop_lon_nhat"], "%",
             f"{s2['toan_cuc']['hang_1']['ty_le_cua_lop_do_phan_tram']:.1f}")
        for g, t in s2["doi_chieu"]["theo_nhom"].items():
            them("T2", f"đối chiếu nhóm {g} ({t['cap']}): tổng Δ trung bình", t["tong_trung_binh"], "logit", f"n = {t['so_mau']}")
    if s3:
        b = s3["bang_5_5"]
        for k, dv in (("so_mau", ""), ("jaccard5", ""), ("top1_phan_tram", "%"), ("jaccard5_dung", ""),
                      ("jaccard5_sai", ""), ("on_dinh_lime_J_stab", ""), ("trung_thanh_lime_R2_trung_binh", ""),
                      ("shap_p50_ms", "ms"), ("shap_p95_ms", "ms"), ("lime_p50_ms", "ms"), ("lime_p95_ms", "ms")):
            them("T3", k, b[k], dv)
        if dn:
            them("T3", "top1_dung_phan_tram", dn["tat_ca"]["top1_dung"], "%",
                 f"n = {dn['tat_ca']['so_dung']}; tính lại từ shap_lime_comparison.csv")
            them("T3", "top1_sai_phan_tram", dn["tat_ca"]["top1_sai"], "%",
                 f"n = {dn['tat_ca']['so_sai']}; tính lại từ shap_lime_comparison.csv")
    if ag is not None:
        for _, r in ag.iterrows():
            for c, dv in (("Q_toc_do_thuc", "dòng/s"), ("det_p50_ms", "ms"), ("det_p95_ms", "ms"),
                          ("xai_dau_cuoi_p95_ms", "ms"), ("R_exp", "%"), ("R_drop", "%"), ("ram_dinh_mib", "MiB")):
                v, s = r[f"{c}_tb"], r[f"{c}_do_lech"]
                if v != v:
                    them("T4", f"{r['kich_ban']} {c}", "N/A", dv, "không áp dụng: XAI tắt, mẫu số bằng 0")
                else:
                    them("T4", f"{r['kich_ban']} {c}", v, dv, f"± {s:.3g} (độ lệch chuẩn, {int(r['so_lan'])} lần)")
    C.ghi_csv(pd.DataFrame(fs), os.path.join(dd.results, "final_summary.csv"), dd)

    # 3. đối chiếu sơ bộ / khóa
    dc = []
    GC = "Khác mô hình (592 / 407 vòng) và khác tập mẫu; không gọi chênh lệch là cải thiện."
    if s3:
        b = s3["bang_5_5"]
        sb = C.SO_BO_5_5
        ds55 = [("Số mẫu SHAP–LIME", sb["so_mau"], b["so_mau"]),
                ("Jaccard@5", sb["jaccard5"], C.vn(b["jaccard5"], 3)),
                ("Top-1 Agreement", sb["top1"], C.vn(b["top1_phan_tram"], 1) + "%"),
                ("Jaccard – đúng", sb["jaccard_dung"], C.vn(b["jaccard5_dung"], 3)),
                ("Jaccard – sai", sb["jaccard_sai"], C.vn(b["jaccard5_sai"], 3))]
        if dn:
            ds55 += [("Top-1 – đúng", "chưa báo cáo", C.vn(dn["tat_ca"]["top1_dung"], 1) + "%"),
                     ("Top-1 – sai", "chưa báo cáo", C.vn(dn["tat_ca"]["top1_sai"], 1) + "%")]
        ds55 += [("Ổn định LIME", sb["on_dinh"], C.vn(b["on_dinh_lime_J_stab"], 3)),
                 ("Trung thành LIME (R² trung bình)", sb["trung_thanh"], C.vn(b["trung_thanh_lime_R2_trung_binh"], 3)),
                 ("SHAP p50 / p95 (ms)", sb["shap"], f"{C.vn(b['shap_p50_ms'], 1)} / {C.vn(b['shap_p95_ms'], 1)}"),
                 ("LIME p50 / p95 (ms)", sb["lime"], f"{C.vn(b['lime_p50_ms'], 1)} / {C.vn(b['lime_p95_ms'], 1)}")]
        for ten, cu, moi in ds55:
            dc.append({"nhom": "SHAP–LIME (bảng 5.5)", "chi_so": ten, "HGB_B so bo": cu, "HGB_B da khoa": moi,
                       "ghi_chu": GC + (" Thời gian sơ bộ đo SHAP 30 mẫu, LIME 230 mẫu; đợt mới cùng danh sách."
                                        if "p50" in ten else "")})
    if s2:
        moi = s2["toan_cuc"]["top5"]
        p_cu = os.path.join(dd.processed, "shap_hgb_results.json")
        cu = None
        if os.path.exists(p_cu):
            ov = C.doc_json(p_cu)["global"]["overall"]
            cu = sorted(ov, key=lambda f: -ov[f])[:5]
        dc.append({"nhom": "SHAP toàn cục", "chi_so": "top 5 (I_j, trung bình đều 8 lớp)",
                   "HGB_B so bo": "; ".join(cu) if cu else "không còn tệp", "HGB_B da khoa": "; ".join(moi),
                   "ghi_chu": GC + " Cùng cách tổng hợp."})
    if ag is not None:
        for gw, tep in SO_BO_GW.items():
            p_cu = os.path.join(dd.demo, "du_lieu", "processed", tep)
            r = ag[ag["kich_ban"] == gw]
            if r.empty:
                continue
            r = r.iloc[0]
            cu = C.doc_json(p_cu) if os.path.exists(p_cu) else None
            if cu:
                tt = cu.get("counters", {})
                cu_q = cu["rows"] / cu["stream_seconds"] if cu.get("stream_seconds") else None
                cu_rexp = 100 * tt.get("explained", 0) / cu["alerts"] if cu.get("alerts") else None
            for ten, gcu, gmoi in (
                    ("tốc độ thực (dòng/s)", C.vn(cu_q, 2) if cu else "-", C.vn(r["Q_toc_do_thuc_tb"], 2)),
                    ("Det. p50 / p95 (ms)", f"{C.vn(cu['detect_ms']['p50'], 2)} / {C.vn(cu['detect_ms']['p95'], 2)}" if cu else "-",
                     f"{C.vn(r['det_p50_ms_tb'], 2)} / {C.vn(r['det_p95_ms_tb'], 2)}"),
                    ("XAI p95 đầu cuối (ms)", C.vn((cu.get("explain_delay_ms") or {}).get("p95"), 0) if cu else "-",
                     C.vn(r["xai_dau_cuoi_p95_ms_tb"], 0)),
                    ("R_exp (%)", C.vn(cu_rexp, 1) if cu else "-", C.vn(r["R_exp_tb"], 1)),
                    ("RAM đỉnh", (C.vn(cu.get("ram_peak_mb"), 0) + " MiB") if cu else "-", C.vn(r["ram_dinh_mib_tb"], 0) + " MiB")):
                dc.append({"nhom": f"Gateway {gw}", "chi_so": ten, "HGB_B so bo": gcu, "HGB_B da khoa": gmoi,
                           "ghi_chu": GC + " Sơ bộ: một lần chạy, 1.000 dòng tập kiểm thử cũ chia theo dòng; đã khóa: "
                                           "trung bình 3 lần, 1.000 dòng tập kiểm định bản khóa."
                                      + (" RAM sơ bộ: tệp cũ ghi nhãn MB nhưng tính bằng 2^20 byte, tức MiB."
                                         if ten == "RAM đỉnh" else "")})
        r6 = ag[ag["kich_ban"] == "GW06"]
        if not r6.empty:
            dc.append({"nhom": "Gateway GW06", "chi_so": "chỉ phát hiện (đối chứng)", "HGB_B so bo": "không có",
                       "HGB_B da khoa": f"Q {C.vn(r6.iloc[0]['Q_toc_do_thuc_tb'], 2)} dòng/s; RAM {C.vn(r6.iloc[0]['ram_dinh_mib_tb'], 0)} MiB",
                       "ghi_chu": "Kịch bản mới."})
    C.ghi_csv(pd.DataFrame(dc), os.path.join(dd.results, "bang_doi_chieu_so_bo_va_khoa.csv"), dd)
    print("  khoa_xai\\results\\final_summary.csv\n  khoa_xai\\results\\bang_doi_chieu_so_bo_va_khoa.csv")

    # 4. bang_ket_qua.md
    md = [f"# Kết quả thực nghiệm bổ sung trên HGB_B đã khóa ({cfg['mo_hinh']['sha256'][:8]}…)", "",
          f"Tổng hợp lúc {C.bay_gio()}. Mẫu lấy từ tập kiểm định của bản khóa (cùng tệp nguồn với tập huấn luyện), "
          "không mở tập kiểm thử cuối. Số chính thức giữ nguyên: macro-F1 0,6089; DR 93,64%; FAR 38,30% (một tệp Benign).", ""]
    if s2:
        ct = s2["cong_tinh"]
        h1 = s2["toan_cuc"]["hang_1"]
        md += ["## T2 – SHAP", "",
               f"- Cộng tính ({ct['so_mau']} mẫu × {ct['so_lop']} lớp, logit): sai số trung bình {ct['sai_so_trung_binh']:.1e}, "
               f"p95 {ct['sai_so_p95']:.1e}, lớn nhất {ct['sai_so_lon_nhat']:.1e}; {ct['so_ca_vuot_nguong']} ca vượt 10⁻⁶.",
               f"- Toàn cục ({C.vn(s2['toan_cuc']['so_mau'])} mẫu): top 5 = {', '.join(s2['toan_cuc']['top5'])}. Hạng 1 "
               f"{h1['dac_trung']}: lớp đóng góp lớn nhất {h1['lop_dong_gop_lon_nhat']} "
               f"({C.vn(h1['ty_le_cua_lop_do_phan_tram'], 1)}%), phần của Mirai {C.vn(h1['ty_le_Mirai_phan_tram'], 1)}%."]
        for f, t in s2["toan_cuc"]["tra_loi"].items():
            md.append(f"- {t['ten']} ({f}): hạng {t['hang_moi']}" + (f" (sơ bộ: hạng {t['hang_so_bo']})" if t["hang_so_bo"] else ""))
        for g, t in s2["doi_chieu"]["theo_nhom"].items():
            md.append(f"- Đối chiếu nhóm {g} ({t['cap']}, n = {t['so_mau']}): tổng Δ trung bình {C.vn(t['tong_trung_binh'], 3)} logit; "
                      f"{C.vn(t['ty_le_ung_ho_lop_1_phan_tram'], 0)}% mẫu nghiêng về lớp 1; đặc trưng chính: "
                      + ", ".join(f"{x['dac_trung']} ({C.vn(x['dphi_tb'], 2)})" for x in t["top5_trung_binh"][:3]))
        md.append("")
    if s3:
        b = s3["bang_5_5"]
        sb = C.SO_BO_5_5
        md += ["## Bảng 5.5 – SHAP và LIME", "", "| Chỉ số | HGB_B sơ bộ | HGB_B đã khóa |", "|---|---|---|",
               f"| Số mẫu | {sb['so_mau']} | {b['so_mau']} (đúng {s3['so_mau']['dung']}, sai {s3['so_mau']['sai']}) |",
               f"| Jaccard@5 | {sb['jaccard5']} | {C.vn(b['jaccard5'], 3)} |",
               f"| Top-1 Agreement | {sb['top1']} | {C.vn(b['top1_phan_tram'], 1)}% |",
               f"| Jaccard – đúng | {sb['jaccard_dung']} | {C.vn(b['jaccard5_dung'], 3)} |",
               f"| Jaccard – sai | {sb['jaccard_sai']} | {C.vn(b['jaccard5_sai'], 3)} |",
               f"| Ổn định LIME | {sb['on_dinh']} | {C.vn(b['on_dinh_lime_J_stab'], 3)} |",
               f"| Trung thành LIME (R² TB) | {sb['trung_thanh']} | {C.vn(b['trung_thanh_lime_R2_trung_binh'], 3)} |",
               f"| SHAP p50 / p95 | {sb['shap']} | {C.vn(b['shap_p50_ms'], 1)} / {C.vn(b['shap_p95_ms'], 1)} ms |",
               f"| LIME p50 / p95 | {sb['lime']} | {C.vn(b['lime_p50_ms'], 1)} / {C.vn(b['lime_p95_ms'], 1)} ms |", "",
               "Hai cột dùng mô hình và tập mẫu khác nhau, không suy ra cải thiện do huấn luyện lại. Mốc ngẫu nhiên Jaccard@5 = 0,174.", ""]
        if dn:
            md += ["## Đồng thuận SHAP–LIME theo nhóm (mục 5.2)", "",
                   f"Tính lại từ {dn['nguon']} (mỗi dòng một mẫu của bước 3), không chạy lại LIME.", "",
                   "| Nhóm | Số mẫu (đúng / sai) | Jaccard@5: tất cả / đúng / sai | Top-1 (%): tất cả / đúng / sai |",
                   "|---|---|---|---|"]
            for x in [dn["tat_ca"]] + dn["theo_lop"]:
                md.append(f"| {x['nhom']} | {x['so_mau']} ({x['so_dung']} / {x['so_sai']}) | "
                          f"{C.vn(x['jaccard5'], 3)} / {C.vn(x['jaccard5_dung'], 3)} / {C.vn(x['jaccard5_sai'], 3)} | "
                          f"{C.vn(x['top1'], 1)} / {C.vn(x['top1_dung'], 1)} / {C.vn(x['top1_sai'], 1)} |")
            md.append("")
    if ag is not None:
        def ct_(r, c, nd):
            v, s = r[f"{c}_tb"], r[f"{c}_do_lech"]
            return "N/A" if v != v else C.vn(v, nd) + ("" if s != s else f" ± {C.vn(s, nd)}")
        md += ["## Bảng 6.6 – Gateway (trung bình ± độ lệch chuẩn, 3 lần)", "",
               "| Mã | Tốc độ thực (dòng/s) | Det. p50 (ms) | Det. p95 (ms) | XAI p95 đầu cuối (ms) | R_exp (%) | RAM đỉnh (MiB) |",
               "|---|---|---|---|---|---|---|"]
        for _, r in ag.iterrows():
            md.append(f"| {r['kich_ban']} | {ct_(r, 'Q_toc_do_thuc', 2)} | {ct_(r, 'det_p50_ms', 2)} | {ct_(r, 'det_p95_ms', 2)} | "
                      f"{ct_(r, 'xai_dau_cuoi_p95_ms', 0)} | {ct_(r, 'R_exp', 1)} | {ct_(r, 'ram_dinh_mib', 0)} |")
        md += ["", "| Mã | N_det | N_alert | N_exp | N_drop | N_error | Tồn đọng |", "|---|---|---|---|---|---|---|"]
        for _, r in ag.iterrows():
            md.append(f"| {r['kich_ban']} | {ct_(r, 'N_det', 0)} | {ct_(r, 'N_alert', 0)} | {ct_(r, 'N_exp', 0)} | "
                      f"{ct_(r, 'N_drop', 0)} | {ct_(r, 'N_error', 0)} | {ct_(r, 'ton_dong', 0)} |")
        if s4:
            md += ["", f"Cân bằng N_alert = N_exp + N_drop + N_error + tồn đọng ở mọi phiên bật XAI: "
                       f"{'đúng' if s4['can_bang_moi_phien_bat_xai'] else 'SAI'}. Phân loại đủ 1.000 dòng ở mọi phiên: "
                       f"{'đúng' if s4['phat_hien_du_1000_moi_phien'] else 'SAI'}. Đây là thử nghiệm phát lại dữ liệu, "
                       "không phải bắt gói trực tiếp."]
    with open(C.kiem_ghi(os.path.join(dd.results, "bang_ket_qua.md"), dd), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("  khoa_xai\\results\\bang_ket_qua.md")

    # 5. manifest, README, gói
    C.muc("3. manifest.json, README.md và gói zip")
    man0 = doc(dd, "configs/data_manifest.json") or {}
    may = C.thong_tin_may()
    manifest = {"ten_goi": GOI, "ngay_dong_goi": C.bay_gio(), "ma_thuc_nghiem_ban": C.PHIEN_BAN_MA,
                "ban_05_export_results": PHIEN_BAN_05,
                "mo_hinh": {"ten": "HGB_B đã khóa", "sha256": cfg["mo_hinh"]["sha256"], "n_iter": cfg["mo_hinh"]["n_iter"],
                            "mib": cfg["mo_hinh"]["mib"]},
                "du_lieu": man0.get("tep", {}), "ho_so_niem_phong": man0.get("ho_so_niem_phong"),
                "mau": man0.get("mau", {}),
                "ngay_chay": {"T1": cfg["ngay_tao"], "T2": (s2 or {}).get("ngay_chay"), "T3": (s3 or {}).get("ngay_chay"),
                              "T4": (s4 or {}).get("ngay_tong_hop"), "ve_lai_hinh_doi_chieu": (vl or {}).get("ngay_ve_lai")},
                "hat": {"chinh": C.SEED, "lime_on_dinh": C.LIME["seed_on_dinh"],
                        "rut_mau": "numpy default_rng([42, tập, lớp, …]) mỗi tập, mỗi lớp một dòng con"},
                "thuc_nghiem_hoan_thanh": xong, "tep_con_thieu": {k: v for k, v in thieu.items() if v},
                "hinh_doi_chieu_ve_lai": vl,
                "dashboard": {f: C.sha256(os.path.join(dd.dashboard, f)) for f in anh},
                "cap_nhat_08_12": CAP_NHAT_08_12,
                "phien_ban_thu_vien": pb, "may": may, "so_luong_cpu": 1}
    C.ghi_json(os.path.join(dd.ra, "manifest.json"), manifest, dd)

    lenh = [("T1", "01_check_model.py"), ("T2", "02_shap_evaluation.py"), ("T3", "03_lime_comparison.py"),
            ("T4", "04_gateway_evaluation.py"), ("vẽ lại hình đối chiếu, 08/12", "06_ve_lai_hinh_doi_chieu.py"),
            ("T5", "05_export_results.py")]
    readme = [f"# {GOI}", "",
              "Thực nghiệm bổ sung SHAP, LIME và gateway trên mô hình HGB_B đã khóa (SHA-256 "
              f"`{cfg['mo_hinh']['sha256']}`, {cfg['mo_hinh']['n_iter']} vòng, {C.vn(cfg['mo_hinh']['mib'], 2)} MiB), theo "
              "Hướng dẫn thực nghiệm bổ sung của PGS. TS Hoàng Trọng Minh. Số chính thức giữ nguyên: macro-F1 0,6089; "
              "DR 93,64%; FAR 38,30% (một tệp Benign).", "",
              "## Lệnh chạy thực tế", "",
              "Môi trường: `D:\\doan\\venv_thu` (Python " + str(pb.get("python")) + ", scikit-learn " + str(pb.get("scikit-learn"))
              + ", numpy " + str(pb.get("numpy")) + ", pandas " + str(pb.get("pandas")) + ", shap " + str(pb.get("shap"))
              + ", lime " + str(pb.get("lime")) + "); mọi script tự đặt OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS = 1.", "",
              "```powershell", "D:\\doan\\venv_thu\\Scripts\\Activate.ps1",
              "cd D:\\doan\\demo_web\\scripts_thuc_nghiem\\05_xai_mo_hinh_khoa"] + [f"python {s}    # {b}" for b, s in lenh] + ["```", "",
              "Đường dẫn trong gói là tương đối so với thư mục gói. Dữ liệu gốc: `tach_file/train.parquet`, `tach_file/val.parquet` "
              "(không đưa vào gói; mã băm trong manifest.json).", "",
              "## Ý nghĩa thư mục", "",
              "- `configs/`: experiment_config.json (toàn bộ cấu hình, hạt, số mẫu thực tế), model_sha256.txt, data_manifest.json.",
              "- `samples/`: 6 tập mẫu cố định của T1 (XAI-Global, XAI-Local = xai_comparison_samples, XAI-Additivity, "
              "XAI-Stability, XAI-Contrastive, Gateway-Replay) và 20.000 dòng nền LIME.",
              "- `scripts/`: 01–05 (T1–T5), 06_ve_lai_hinh_doi_chieu.py (vẽ lại hình đối chiếu từ CSV), _chung.py (phần dùng chung), "
              "gateway_cli_khoa.py (bản sao riêng của gateway_cli.py), README.md.",
              "- `results/shap`, `results/lime`, `results/gateway` (mỗi phiên một thư mục GWxx_Rk), `final_summary.csv`, "
              "`bang_doi_chieu_so_bo_va_khoa.csv`, `bang_ket_qua.md`.",
              "- `figures/`: hình T2, T3, T4. `logs/`: màn hình từng script, từng phiên và nhật ký mọi lần chạy (nhat_ky_chay.txt).",
              f"- `dashboard/`: {len(anh)} tệp: ảnh chụp các trang dashboard dùng mô hình khóa và GHI_CHU_DASHBOARD.md "
              "(nội dung cập nhật, cách chụp, sai khác so với kế hoạch).", ""]
    readme += ["## Điều kiện đo", "",
               "- Một luồng tính toán: mọi script đặt OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS = 1 trước khi nạp numpy.",
               f"- Máy: {may.get('cpu')}, {may.get('so_nhan_vat_ly')} nhân / {may.get('so_luong_logic')} luồng logic, "
               f"RAM {C.vn(may.get('ram_gib'), 1)} GiB, {may.get('he_dieu_hanh')}.",
               "- Các bước chạy lần lượt, không chồng nhau (logs/nhat_ky_chay.txt): T1 xong " + gio(cfg["ngay_tao"])
               + ", T2 " + gio((s2 or {}).get("ngay_chay") or "") + ", T3 " + gio((s3 or {}).get("ngay_chay") or "")
               + ", T4 " + gio((s4 or {}).get("ngay_tong_hop") or "") + "."]
    if s3 and s3.get("thoi_gian", {}).get("theo_luot"):
        tl = s3["thoi_gian"]["theo_luot"]
        readme.append("- Hướng dẫn chạy yêu cầu khi đo T3, T4: cắm sạc, máy không ngủ, tắt trình duyệt và ứng dụng nặng, "
                      "không mở demo cùng lúc. Gói không ghi lại chế độ nguồn của máy. Độ ổn định giữa ba lượt đo T3 "
                      "(p50 theo lượt): SHAP " + " / ".join(C.vn(tl["SHAP"][k]["p50"], 1) for k in sorted(tl["SHAP"]))
                      + " ms; LIME " + " / ".join(C.vn(tl["LIME"][k]["p50"], 1) for k in sorted(tl["LIME"])) + " ms.")
    readme += ["",
               "## Giới hạn và sai lệch so với kế hoạch", "",
               "- Tập kiểm định của bản khóa dùng chung tệp nguồn với tập huấn luyện: tỷ lệ đúng, FAR trên mẫu và trên luồng gateway "
               "lạc quan hơn số đánh giá cuối, không phải số đánh giá.",
               "- Hai cột sơ bộ / đã khóa khác mô hình và khác tập mẫu; không gọi chênh lệch là cải thiện.",
               "- Gateway là phát lại dữ liệu trên máy cá nhân, không phải bắt gói trực tiếp.",
               f"- Số mẫu thực tế: XAI-Local {C.vn(cfg['mau']['local']['so_dong'])}, XAI-Global "
               f"{C.vn(cfg['mau']['global']['so_dong'])}, XAI-Contrastive "
               + ", ".join(f"{k} {v}" for k, v in cfg["mau"]["contrastive"]["theo_nhom"].items())
               + ". Không giảm số mẫu, số lượt so với kế hoạch; "
               "lớp thiếu mẫu (BruteForce, Web ở XAI-Global) lấy toàn bộ tập kiểm định của lớp đó.",
               "- Rút mẫu làm luôn trong 01_check_model.py (kế hoạch đặt ở script 02_build_samples.py). Gateway chạy bằng bản sao "
               "gateway_cli_khoa.py để không đổi trang Gateway trực tiếp trong lúc đo.",
               "- Dashboard: nền LIME 20.000 dòng (kế hoạch 5.000) để cùng cấu hình T3; dùng các tệp mẫu của thực nghiệm thay tệp mới "
               "sample_val_khoa_500_with_label.csv; ô Bộ số liệu cho 5 trang thay một thẻ SHAP; biến XAIIDS_XAI thay XAIIDS_XAI_DIR; "
               "không chạy gom_demo_len_web.py (công cụ này xóa sạch demo_web), sửa thẳng demo_web. Chi tiết trong "
               "dashboard/GHI_CHU_DASHBOARD.md."]
    if any(thieu.values()):
        readme.append("- Còn thiếu: " + "; ".join(f"{k}: {len(v)} tệp" for k, v in thieu.items() if v) + ".")
    if s4 and s4.get("thieu"):
        readme.append(f"- Gateway thiếu phiên: {', '.join(s4['thieu'])}.")
    loi = []
    if ag is not None:
        def gt(gw, c):
            r = ag[ag["kich_ban"] == gw]
            return float(r.iloc[0][f"{c}_tb"]) if not r.empty else None
        loi.append(f"Gateway bão hòa khi bật SHAP: GW03, GW04 đặt 20 và 50 dòng/s chỉ đạt {C.vn(gt('GW03', 'Q_toc_do_thuc'), 2)} "
                   f"và {C.vn(gt('GW04', 'Q_toc_do_thuc'), 2)} dòng/s; phát hiện p50 tăng lên {C.vn(gt('GW03', 'det_p50_ms'), 1)}–"
                   f"{C.vn(gt('GW04', 'det_p50_ms'), 1)} ms (GW02: {C.vn(gt('GW02', 'det_p50_ms'), 1)} ms; GW06 tắt XAI ở "
                   f"20 dòng/s: {C.vn(gt('GW06', 'det_p50_ms'), 1)} ms). Bước phát hiện và SHAP chạy chung một tiến trình "
                   "Python (khóa GIL). Hướng sửa: tách worker XAI sang tiến trình riêng.")
        loi.append(f"Quá tải GW05 (trễ giả lập 300 ms mỗi lần giải thích): chỉ {C.vn(gt('GW05', 'R_exp'), 1)}% cảnh báo được "
                   f"giải thích, {C.vn(gt('GW05', 'N_drop'), 0)} cảnh báo bị bỏ mỗi lần; phát hiện vẫn đủ "
                   f"{C.vn(gt('GW05', 'N_det'), 0)}/{C.vn(C.SO_DONG_GATEWAY)} dòng.")
    if ar is not None and s3 and "giai_thich_p50_ms" in ar:
        sh = ar[ar["kich_ban"].isin(["GW01", "GW02", "GW03", "GW04"])]["giai_thich_p50_ms"].dropna()
        if len(sh):
            loi.append(f"Thời gian một lần SHAP trong gateway (p50 {C.vn(sh.min(), 1)}–{C.vn(sh.max(), 1)} ms ở GW01–GW04) thấp "
                       f"hơn khi đo riêng ở T3 (p50 {C.vn(s3['bang_5_5']['shap_p50_ms'], 1)} ms); chưa xác định nguyên nhân "
                       "(giả thuyết: Windows xếp tiến trình lên nhân P hoặc nhân E khác nhau của CPU). Bảng 5.5 dùng số T3.")
    loi.append("LIME đợt này đo một luồng tính toán nên chậm hơn số sơ bộ (đo nhiều luồng): không so thời gian giữa hai cột.")
    if dn and dn["tat_ca"].get("lime_R2_duoi_0_1") is not None:
        loi.append(f"R² cục bộ của LIME thấp (trung bình {C.vn(dn['tat_ca']['lime_R2_tb'], 3)}; "
                   f"{dn['tat_ca']['lime_R2_duoi_0_1']}/{dn['tat_ca']['so_mau']} mẫu dưới 0,1): LIME chỉ dùng để đối chiếu, "
                   "không dùng để kết luận.")
    loi.append("Heatmap figures/shap/fig_shap_by_class.png dùng thang màu tuyến tính: ô lớn nhất (Mirai × mean_packet_size) "
               "làm các ô khác nhạt; đọc theo số in trong ô (dashboard dùng thang căn bậc hai).")
    loi.append("Dashboard: bảng nằm trong tab chưa mở đôi khi vẽ thiếu cho tới khi bấm vào tab (cách Streamlit vẽ bảng ẩn); "
               "gateway chạy trong trang chậm hơn chạy bằng dòng lệnh vì dùng chung CPU với giao diện; nhãn \"MB\" của RAM và "
               "dung lượng trên dashboard và trong nhật ký gateway cũ thực chất là MiB (2^20 byte).")
    readme += ["", "## Lỗi còn tồn tại", ""] + [f"{i}. {x}" for i, x in enumerate(loi, 1)]
    readme += ["", "## Cập nhật ngày 08/12/2026 (sau lần đóng gói đầu lúc 21:38 ngày 07/12)", ""]
    readme += [f"- {x}" for x in CAP_NHAT_08_12]
    if not vl:
        readme.append("- Lưu ý: lần đóng gói này chưa có hình vẽ lại (chưa chạy 06_ve_lai_hinh_doi_chieu.py).")
    with open(C.kiem_ghi(os.path.join(dd.ra, "README.md"), dd), "w", encoding="utf-8") as f:
        f.write("\n".join(readme) + "\n")

    p_zip = C.kiem_ghi(os.path.join(dd.ra, f"{GOI}.zip"), dd)
    thu_muc_ma = os.path.dirname(os.path.abspath(__file__))
    tep = [("README.md", os.path.join(dd.ra, "README.md")), ("manifest.json", os.path.join(dd.ra, "manifest.json")),
           ("requirements_run.txt", os.path.join(dd.ra, "requirements_run.txt"))]
    for sub in ("configs", "samples", "results", "figures", "logs", "dashboard"):
        for p in sorted(glob.glob(os.path.join(dd.ra, sub, "**", "*"), recursive=True)):
            if os.path.isfile(p):
                tep.append((os.path.relpath(p, dd.ra).replace("\\", "/"), p))
    for p in sorted(glob.glob(os.path.join(thu_muc_ma, "*.py")) + glob.glob(os.path.join(thu_muc_ma, "*.md"))):
        tep.append(("scripts/" + os.path.basename(p), p))
    cam = (".joblib", ".env", "secrets.toml")
    n_tep = 0
    with zipfile.ZipFile(p_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for ten, p in tep:
            if ten.lower().endswith(cam) or not os.path.exists(p):
                continue
            C.kiem_doc(p)
            z.write(p, f"{GOI}/{ten}")
            n_tep += 1
        for sub in ("dashboard",):
            if not os.listdir(os.path.join(dd.ra, sub)):
                z.writestr(f"{GOI}/{sub}/", "")
    print(f"  khoa_xai\\{GOI}.zip: {n_tep} tệp, {C.vn(os.path.getsize(p_zip) / 2**20, 1)} MiB")
    con = [k for k, v in xong.items() if not v]
    C.tieu_de(f"XONG BƯỚC 5 sau {C.vn(time.time() - t_bd, 0)} s. "
              + ("Đủ kết quả T1–T4." if not con else f"CÒN THIẾU: {', '.join(con)} (xem mục 1).")
              + ("" if anh else " Thư mục dashboard còn TRỐNG.")
              + "\nGửi em ảnh màn hình này.")


if __name__ == "__main__":
    ap = C.tao_parser("T5 – tổng hợp, đối chiếu và đóng gói")
    C.chay(TEN, ap.parse_args(), main)
