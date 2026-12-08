# -*- coding: utf-8 -*-
r"""T5 – Tổng hợp, đối chiếu kết quả và đóng gói gửi thầy (mục 7, 8 của hướng dẫn thực nghiệm bổ sung).

Cách chạy (sau bước 2, 3, 4; chạy lại được nhiều lần, ví dụ sau khi thêm ảnh dashboard vào khoa_xai\dashboard):
    python 05_export_results.py

Làm gì:
 1. Kiểm đủ tệp đầu ra của T1–T4 và phương trình cân bằng gateway; liệt kê tệp còn thiếu.
 2. results\final_summary.csv: các chỉ số chính của T2, T3, T4.
 3. results\bang_doi_chieu_so_bo_va_khoa.csv: hai cột "HGB_B sơ bộ" / "HGB_B đã khóa" (khác mô hình, khác tập mẫu,
    KHÔNG gọi chênh lệch là cải thiện). Cột sơ bộ: bảng 5.5 của hướng dẫn, SHAP và gateway sơ bộ còn lưu trên máy.
 4. results\bang_ket_qua.md: bảng 5.5, 6.6 và các số chính, viết số kiểu Việt Nam để chép vào Chương 4.
 5. manifest.json, README.md, rồi gói CDTN_Linh_HGBB_XAI_Final.zip (không có mô hình, train/val đầy đủ, tập kiểm thử,
    token, khóa hay Secrets).
"""
import _chung as C  # đặt 1 luồng CPU trước khi nạp numpy

import glob  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

import pandas as pd  # noqa: E402

TEN = "05_export_results"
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


def doc(dd, rel):
    p = os.path.join(dd.ra, *rel.split("/"))
    return C.doc_json(p) if os.path.exists(p) else None


def main(dd, args):
    C.tieu_de("BƯỚC 5 (T5) – TỔNG HỢP, ĐỐI CHIẾU VÀ ĐÓNG GÓI")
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
    if s4 is not None:
        C.dong("Cân bằng gateway ở mọi phiên bật XAI", "ĐÚNG" if s4["can_bang_moi_phien_bat_xai"] else "SAI",
               s4["can_bang_moi_phien_bat_xai"])
        C.dong("Mọi phiên dùng đúng mô hình khóa", ", ".join(x[:8] for x in s4["model_sha256_moi_phien"]),
               s4["model_sha256_moi_phien"] == [cfg["mo_hinh"]["sha256"]])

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
    if ag is not None:
        for _, r in ag.iterrows():
            for c, dv in (("Q_toc_do_thuc", "dòng/s"), ("det_p50_ms", "ms"), ("det_p95_ms", "ms"),
                          ("xai_dau_cuoi_p95_ms", "ms"), ("R_exp", "%"), ("R_drop", "%"), ("ram_dinh_mib", "MiB")):
                them("T4", f"{r['kich_ban']} {c}", r[f"{c}_tb"], dv, f"± {r[f'{c}_do_lech']:.3g} (độ lệch chuẩn, {int(r['so_lan'])} lần)")
    C.ghi_csv(pd.DataFrame(fs), os.path.join(dd.results, "final_summary.csv"), dd)

    # 3. đối chiếu sơ bộ / khóa
    dc = []
    GC = "Khác mô hình (592 / 407 vòng) và khác tập mẫu; không gọi chênh lệch là cải thiện."
    if s3:
        b = s3["bang_5_5"]
        sb = C.SO_BO_5_5
        for ten, cu, moi in (("Số mẫu SHAP–LIME", sb["so_mau"], b["so_mau"]),
                             ("Jaccard@5", sb["jaccard5"], C.vn(b["jaccard5"], 3)),
                             ("Top-1 Agreement", sb["top1"], C.vn(b["top1_phan_tram"], 1) + "%"),
                             ("Jaccard – đúng", sb["jaccard_dung"], C.vn(b["jaccard5_dung"], 3)),
                             ("Jaccard – sai", sb["jaccard_sai"], C.vn(b["jaccard5_sai"], 3)),
                             ("Ổn định LIME", sb["on_dinh"], C.vn(b["on_dinh_lime_J_stab"], 3)),
                             ("Trung thành LIME (R² trung bình)", sb["trung_thanh"], C.vn(b["trung_thanh_lime_R2_trung_binh"], 3)),
                             ("SHAP p50 / p95 (ms)", sb["shap"], f"{C.vn(b['shap_p50_ms'], 1)} / {C.vn(b['shap_p95_ms'], 1)}"),
                             ("LIME p50 / p95 (ms)", sb["lime"], f"{C.vn(b['lime_p50_ms'], 1)} / {C.vn(b['lime_p95_ms'], 1)}")):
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
                    ("RAM đỉnh", (C.vn(cu.get("ram_peak_mb"), 0) + " MB") if cu else "-", C.vn(r["ram_dinh_mib_tb"], 0) + " MiB")):
                dc.append({"nhom": f"Gateway {gw}", "chi_so": ten, "HGB_B so bo": gcu, "HGB_B da khoa": gmoi,
                           "ghi_chu": GC + " Sơ bộ: một lần chạy, 1.000 dòng tập kiểm thử cũ chia theo dòng; đã khóa: "
                                           "trung bình 3 lần, 1.000 dòng tập kiểm định bản khóa."})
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
    manifest = {"ten_goi": GOI, "ngay_dong_goi": C.bay_gio(), "ma_thuc_nghiem_ban": C.PHIEN_BAN_MA,
                "mo_hinh": {"ten": "HGB_B đã khóa", "sha256": cfg["mo_hinh"]["sha256"], "n_iter": cfg["mo_hinh"]["n_iter"],
                            "mib": cfg["mo_hinh"]["mib"]},
                "du_lieu": man0.get("tep", {}), "ho_so_niem_phong": man0.get("ho_so_niem_phong"),
                "mau": man0.get("mau", {}),
                "ngay_chay": {"T1": cfg["ngay_tao"], "T2": (s2 or {}).get("ngay_chay"), "T3": (s3 or {}).get("ngay_chay"),
                              "T4": (s4 or {}).get("ngay_tong_hop")},
                "hat": {"chinh": C.SEED, "lime_on_dinh": C.LIME["seed_on_dinh"],
                        "rut_mau": "numpy default_rng([42, tập, lớp, …]) mỗi tập, mỗi lớp một dòng con"},
                "thuc_nghiem_hoan_thanh": xong, "tep_con_thieu": {k: v for k, v in thieu.items() if v},
                "phien_ban_thu_vien": pb, "may": C.thong_tin_may(), "so_luong_cpu": 1}
    C.ghi_json(os.path.join(dd.ra, "manifest.json"), manifest, dd)
    lenh = [("T1", "01_check_model.py"), ("T2", "02_shap_evaluation.py"), ("T3", "03_lime_comparison.py"),
            ("T4", "04_gateway_evaluation.py"), ("T5", "05_export_results.py")]
    readme = [f"# {GOI}", "",
              "Thực nghiệm bổ sung SHAP, LIME và gateway trên mô hình HGB_B đã khóa (SHA-256 "
              f"`{cfg['mo_hinh']['sha256']}`, {cfg['mo_hinh']['n_iter']} vòng, {C.vn(cfg['mo_hinh']['mib'], 2)} MiB), theo "
              "Hướng dẫn thực nghiệm bổ sung của PGS. TS Hoàng Trọng Minh.", "",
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
              "- `scripts/`: 5 script, _chung.py (phần dùng chung) và gateway_cli_khoa.py (bản sao riêng của gateway_cli.py).",
              "- `results/shap`, `results/lime`, `results/gateway` (mỗi phiên một thư mục GWxx_Rk), `final_summary.csv`, "
              "`bang_doi_chieu_so_bo_va_khoa.csv`, `bang_ket_qua.md`.",
              "- `figures/`: hình T2, T3, T4. `logs/`: màn hình từng script, từng phiên và nhật ký mọi lần chạy (nhat_ky_chay.txt).",
              "- `dashboard/`: ảnh và ghi chú cập nhật dashboard.", "",
              "## Giới hạn và sai lệch so với kế hoạch", "",
              "- Tập kiểm định của bản khóa dùng chung tệp nguồn với tập huấn luyện: tỷ lệ đúng, FAR trên mẫu và trên luồng gateway "
              "lạc quan hơn số đánh giá cuối, không phải số đánh giá.",
              "- Hai cột sơ bộ / đã khóa khác mô hình và khác tập mẫu; không gọi chênh lệch là cải thiện.",
              "- Gateway là phát lại dữ liệu trên máy cá nhân, không phải bắt gói trực tiếp.",
              f"- Số mẫu thực tế: XAI-Local {cfg['mau']['local']['so_dong']}, XAI-Global {cfg['mau']['global']['so_dong']}, "
              f"XAI-Contrastive {cfg['mau']['contrastive']['theo_nhom']}."]
    if any(thieu.values()):
        readme.append("- Còn thiếu: " + "; ".join(f"{k}: {len(v)} tệp" for k, v in thieu.items() if v) + ".")
    if s4 and s4.get("thieu"):
        readme.append(f"- Gateway thiếu phiên: {', '.join(s4['thieu'])}.")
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
              + "\nGửi em ảnh màn hình này; em kiểm số rồi làm tiếp phần dashboard.")


if __name__ == "__main__":
    ap = C.tao_parser("T5 – tổng hợp, đối chiếu và đóng gói")
    C.chay(TEN, ap.parse_args(), main)
