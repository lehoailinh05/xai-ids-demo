# -*- coding: utf-8 -*-
r"""T4 – Thực nghiệm gateway trên HGB_B đã khóa: 6 kịch bản × 3 lần = 18 phiên, rồi tổng hợp (mục 6 của hướng dẫn).

Cách chạy (sau bước 1; khoảng 30 phút; cắm sạc, tắt ứng dụng nặng, không dùng máy trong lúc chạy):
    python 04_gateway_evaluation.py
Bị ngắt giữa chừng thì chạy lại đúng lệnh trên: phiên đã xong được giữ nguyên, chỉ chạy các phiên còn thiếu.
Chỉ tổng hợp lại từ các phiên đã có:  python 04_gateway_evaluation.py --chi-tong-hop

Mỗi phiên gọi gateway_cli_khoa.py (bản sao riêng của gateway_cli.py, xem mô tả trong tệp đó) với mô hình khoa_xai\model
(đã so SHA-256), tệp phát lại samples\gateway_replay_samples.csv (1.000 dòng, cùng thứ tự cho mọi phiên), ghi vào
results\gateway\GWxx_Rk. Thứ tự chạy: lần 1 của GW01…GW06, rồi lần 2, lần 3 (xen kẽ để máy nóng dần không dồn vào một kịch bản).
Kịch bản (mục 6.3): GW01–GW04 tốc độ 5, 10, 20, 50 dòng/s, SHAP bất đồng bộ; GW05 20 dòng/s thêm trễ XAI 300 ms;
GW06 20 dòng/s chỉ phát hiện (đối chứng chi phí XAI).
Kết quả tổng hợp: gateway_all_runs.csv, gateway_aggregate.csv (trung bình ± độ lệch chuẩn), 4 hình trong figures\gateway.
"""
import _chung as C  # đặt 1 luồng CPU trước khi nạp numpy

import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEN = "04_gateway_evaluation"
CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gateway_cli_khoa.py")


def p_tom_tat(dd, ma):
    return os.path.join(dd.res["gateway"], ma, f"gateway_summary_{ma}.json")


def doc_tom_tat(dd, ma):
    p = p_tom_tat(dd, ma)
    if not os.path.exists(p):
        return None
    try:
        d = C.doc_json(p)
    except Exception:
        return None
    return d if d.get("hoan_tat") else None


def chay_phien(dd, cfg, ma, toc_do, tre, tat_xai):
    out = C.kiem_ghi(os.path.join(dd.res["gateway"], ma), dd)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    env.update({"XAIIDS_DIR": dd.model, "GW_INPUT": os.path.join(dd.samples, C.TEN_MAU["replay"]),
                "GW_OUT_DIR": out, "GW_RUN_ID": ma, "GW_MODEL_SHA256": cfg["mo_hinh"]["sha256"],
                "GW_NO_XAI": "1" if tat_xai else "0", "GW_DTYPES": json.dumps(cfg["dtypes"]),
                "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    env.pop("GW_TAG", None)
    p_log = C.kiem_ghi(os.path.join(dd.logs, f"{ma}.txt"), dd)
    with open(p_log, "w", encoding="utf-8") as f:
        kq = subprocess.run([sys.executable, CLI, str(toc_do), str(C.SO_DONG_GATEWAY), str(tre)], env=env, stdout=f,
                            stderr=subprocess.STDOUT, cwd=os.path.dirname(CLI))
    return kq.returncode, p_log


def lay(d, *khoa):
    for k in khoa:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def dong_phien(d, lan):
    return {"ma_phien": d["ma_phien"], "kich_ban": d["kich_ban"], "lan": lan, "toc_do_dat": d["toc_do_dat"],
            "che_do": d["che_do"], "xai_bat": d["xai_bat"], "tre_them_ms": d["tre_them_ms"],
            "N_in": d["N_in"], "N_det": d["N_det"], "N_alert": d["N_alert"], "N_exp": d["N_exp"], "N_drop": d["N_drop"],
            "N_error": d["N_error"], "ton_dong": d["ton_dong"], "can_bang_N_alert": d["can_bang_N_alert"],
            "T_det_s": d["T_det_s"], "Q_toc_do_thuc": d["Q_mau_moi_s"], "R_det": d["R_det_phan_tram"],
            "R_exp": d["R_exp_phan_tram"], "R_drop": d["R_drop_phan_tram"],
            "det_p50_ms": lay(d, "detect_ms", "p50"), "det_p95_ms": lay(d, "detect_ms", "p95"),
            "det_p99_ms": lay(d, "detect_ms", "p99"), "xu_ly_p95_ms": lay(d, "handle_ms", "p95"),
            "giai_thich_p50_ms": lay(d, "explain_ms", "p50"), "giai_thich_p95_ms": lay(d, "explain_ms", "p95"),
            "cho_hang_doi_p95_ms": lay(d, "queue_wait_ms", "p95"),
            "xai_dau_cuoi_p50_ms": lay(d, "explain_e2e_ms", "p50"), "xai_dau_cuoi_p95_ms": lay(d, "explain_e2e_ms", "p95"),
            "xai_dau_cuoi_p99_ms": lay(d, "explain_e2e_ms", "p99"),
            "xu_ly_het_hang_doi_s": d["thoi_gian_xu_ly_het_hang_doi_sau_phat_s"],
            "hoan_tat_giai_thich_s": d["thoi_gian_hoan_tat_giai_thich_s"], "ram_dinh_mib": d["ram_dinh_mib"],
            "luong_FAR": d["luong_FAR"], "luong_ty_le_phat_hien": d["luong_ty_le_phat_hien"],
            "model_sha256": d["model_sha256"], "tep_mau_sha256": d["tep_mau_sha256"],
            "bat_dau": d["bat_dau"], "ket_thuc": d["ket_thuc"]}


def tong_hop(dd, cfg):
    C.muc("Tổng hợp 18 phiên (mục 6.5 – 6.8)")
    dong, thieu = [], []
    for lan in range(1, C.SO_LAN_GATEWAY + 1):
        for ma, *_ in C.KICH_BAN:
            d = doc_tom_tat(dd, f"{ma}_R{lan}")
            if d is None:
                thieu.append(f"{ma}_R{lan}")
            else:
                dong.append(dong_phien(d, lan))
    if not dong:
        C.dung("chưa có phiên nào xong.")
    tat = pd.DataFrame(dong).sort_values(["kich_ban", "lan"]).reset_index(drop=True)
    C.ghi_csv(tat, os.path.join(dd.res["gateway"], "gateway_all_runs.csv"), dd)
    so = ["toc_do_dat", "N_in", "N_det", "N_alert", "N_exp", "N_drop", "N_error", "ton_dong", "T_det_s",
          "Q_toc_do_thuc", "R_det", "R_exp", "R_drop", "det_p50_ms", "det_p95_ms", "det_p99_ms", "xu_ly_p95_ms",
          "giai_thich_p50_ms", "giai_thich_p95_ms", "cho_hang_doi_p95_ms", "xai_dau_cuoi_p50_ms",
          "xai_dau_cuoi_p95_ms", "xai_dau_cuoi_p99_ms", "xu_ly_het_hang_doi_s", "hoan_tat_giai_thich_s",
          "ram_dinh_mib", "luong_FAR", "luong_ty_le_phat_hien"]
    t2 = tat.copy()
    for c in so:
        t2[c] = pd.to_numeric(t2[c], errors="coerce")
    g = t2.groupby("kich_ban")
    tb, sd = g[so].mean(), g[so].std(ddof=1)
    agg = pd.DataFrame({"kich_ban": tb.index, "so_lan": g.size().reindex(tb.index).to_numpy(),
                        "che_do": g["che_do"].first().reindex(tb.index).to_numpy(),
                        "can_bang_moi_lan": g["can_bang_N_alert"].apply(
                            lambda s: None if s.isna().all() else bool(s.fillna(False).all())).reindex(tb.index).to_numpy()})
    for c in so:
        agg[f"{c}_tb"] = tb[c].to_numpy()
        agg[f"{c}_do_lech"] = sd[c].to_numpy()
    agg = agg.reset_index(drop=True)
    C.ghi_csv(agg, os.path.join(dd.res["gateway"], "gateway_aggregate.csv"), dd)
    if thieu:
        print(f"  CHÚ Ý: còn thiếu {len(thieu)} phiên: {', '.join(thieu)} (tổng hợp trên các phiên đã có).")

    def ct(r, c, nd=1):
        v, s = r.get(f"{c}_tb"), r.get(f"{c}_do_lech")
        if v is None or v != v:
            return "N/A"
        return C.vn(v, nd) + ("" if s is None or s != s else f" ± {C.vn(s, nd)}")

    C.tieu_de("BẢNG 6.6 – KẾT QUẢ GATEWAY (trung bình ± độ lệch chuẩn qua các lần chạy)")
    print(f"  {'Mã':<5}{'Tốc độ thực':<17}{'Det. p50':<15}{'Det. p95':<15}{'XAI p95 đầu cuối':<22}{'R_exp %':<15}RAM đỉnh MiB")
    for _, r in agg.iterrows():
        print(f"  {r['kich_ban']:<5}{ct(r, 'Q_toc_do_thuc', 2):<17}{ct(r, 'det_p50_ms', 2):<15}{ct(r, 'det_p95_ms', 2):<15}"
              f"{ct(r, 'xai_dau_cuoi_p95_ms', 0):<22}{ct(r, 'R_exp', 1):<15}{ct(r, 'ram_dinh_mib', 0)}")
    print("\n  Số đếm (trung bình): mã | N_det | cảnh báo | giải thích | bỏ | lỗi | tồn | cân bằng mọi lần")
    for _, r in agg.iterrows():
        print(f"  {r['kich_ban']:<5}| {ct(r, 'N_det', 0)} | {ct(r, 'N_alert', 0)} | {ct(r, 'N_exp', 0)} | {ct(r, 'N_drop', 0)} | "
              f"{ct(r, 'N_error', 0)} | {ct(r, 'ton_dong', 0)} | "
              f"{'N/A (tắt XAI)' if pd.isna(r['can_bang_moi_lan']) else ('ĐÚNG' if bool(r['can_bang_moi_lan']) else 'SAI')}")

    plt, dau_phay = C.plt_cai()
    ma_ds = list(agg["kich_ban"])
    nhan = []
    for _, r in agg.iterrows():
        kb = next(k for k in C.KICH_BAN if k[0] == r["kich_ban"])
        nhan.append(f"{kb[0]}\n{kb[1]} dòng/s" + ("\n+300 ms" if kb[2] else "") + ("\nkhông XAI" if kb[3] else ""))
    x = np.arange(len(ma_ds))

    def thanh(ax, cot, dich, rong, mau, ten):
        v = agg[f"{cot}_tb"].to_numpy(dtype=float)
        s = np.nan_to_num(agg[f"{cot}_do_lech"].to_numpy(dtype=float))
        ax.bar(x + dich, np.nan_to_num(v), rong, yerr=s, capsize=3, color=mau, label=ten)
        return v

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - 0.2, agg["toc_do_dat_tb"], 0.4, color="#bdc3c7", label="tốc độ đặt")
    v = thanh(ax, "Q_toc_do_thuc", 0.2, 0.4, "#2e86c1", "tốc độ thực Q = N_det / T_det")
    for i, vv in enumerate(v):
        ax.text(x[i] + 0.2, vv, C.vn(vv, 1), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(nhan, fontsize=8.5)
    ax.set_ylabel("dòng/giây")
    ax.yaxis.set_major_formatter(dau_phay)
    ax.set_title("Thông lượng gateway – HGB_B đã khóa, 1.000 dòng phát lại, trung bình ± độ lệch chuẩn 3 lần")
    ax.legend()
    C.luu_hinh(fig, os.path.join(dd.fig["gateway"], "fig_gateway_throughput.png"), dd)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    thanh(a1, "det_p50_ms", -0.2, 0.4, "#5dade2", "p50")
    thanh(a1, "det_p95_ms", 0.2, 0.4, "#1b4f72", "p95")
    a1.set_xticks(x)
    a1.set_xticklabels(nhan, fontsize=8)
    a1.set_ylabel("ms")
    a1.yaxis.set_major_formatter(dau_phay)
    a1.set_title("Độ trễ suy luận (phát hiện một dòng)")
    a1.legend()
    thanh(a2, "giai_thich_p95_ms", -0.27, 0.27, "#f5b041", "tính giải thích p95")
    thanh(a2, "cho_hang_doi_p95_ms", 0.0, 0.27, "#af601a", "chờ hàng đợi p95")
    thanh(a2, "xai_dau_cuoi_p95_ms", 0.27, 0.27, "#c0392b", "giải thích đầu cuối p95")
    a2.set_xticks(x)
    a2.set_xticklabels(nhan, fontsize=8)
    a2.set_yscale("symlog", linthresh=10)
    a2.set_ylabel("ms (thang log)")
    a2.set_title("Độ trễ giải thích (GW06 tắt XAI: N/A)")
    a2.legend(fontsize=8)
    C.luu_hinh(fig, os.path.join(dd.fig["gateway"], "fig_gateway_latency.png"), dd)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    v = thanh(ax, "R_exp", 0, 0.55, "#28b463", "R_exp")
    for i, vv in enumerate(v):
        ax.text(x[i], (0 if vv != vv else vv) + 1, "N/A" if vv != vv else C.vn(vv, 1) + "%", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(nhan, fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% cảnh báo được giải thích")
    ax.set_title("Tỷ lệ giải thích R_exp = 100 · N_exp / N_alert")
    C.luu_hinh(fig, os.path.join(dd.fig["gateway"], "fig_gateway_coverage.png"), dd)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    e_ = np.nan_to_num(agg["N_exp_tb"].to_numpy(dtype=float))
    d_ = np.nan_to_num(agg["N_drop_tb"].to_numpy(dtype=float))
    l_ = np.nan_to_num(agg["N_error_tb"].to_numpy(dtype=float))
    t_ = np.nan_to_num(agg["ton_dong_tb"].to_numpy(dtype=float))
    ax.bar(x, e_, color="#28b463", label="đã giải thích")
    ax.bar(x, d_, bottom=e_, color="#e74c3c", label="bỏ giải thích (hàng đợi đầy)")
    ax.bar(x, l_, bottom=e_ + d_, color="#7d3c98", label="lỗi giải thích")
    ax.bar(x, t_, bottom=e_ + d_ + l_, color="#f1c40f", label="tồn đọng")
    al = agg["N_alert_tb"].to_numpy(dtype=float)
    khong_xai = agg["N_exp_tb"].isna().to_numpy()
    if khong_xai.any():
        ax.bar(x[khong_xai], al[khong_xai], color="#d5d8dc", hatch="//", edgecolor="#909497",
               label="tắt XAI (không đưa vào hàng đợi)")
    for i in range(len(x)):
        rd = agg["R_drop_tb"].iloc[i]
        ax.text(x[i], al[i] * 1.02, f"cảnh báo {C.vn(al[i], 0)}" + ("" if rd != rd else f"\nbỏ {C.vn(rd, 1)}%"),
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, np.nanmax(al) * 1.28)
    ax.set_xticks(x)
    ax.set_xticklabels(nhan, fontsize=8.5)
    ax.set_ylabel("số cảnh báo (trung bình 3 lần)")
    ax.set_title("Quá tải hàng đợi XAI (50 phần tử): phát hiện vẫn đủ, chỉ bỏ tác vụ giải thích", pad=12)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    C.luu_hinh(fig, os.path.join(dd.fig["gateway"], "fig_gateway_overload.png"), dd)
    for t in ("fig_gateway_throughput.png", "fig_gateway_latency.png", "fig_gateway_coverage.png", "fig_gateway_overload.png"):
        print(f"  khoa_xai\\figures\\gateway\\{t}")

    tom = {"ngay_tong_hop": C.bay_gio(), "so_phien": int(len(tat)), "thieu": thieu,
           "can_bang_moi_phien_bat_xai": bool(tat[tat["xai_bat"]]["can_bang_N_alert"].fillna(False).all()),
           "phat_hien_du_1000_moi_phien": bool((pd.to_numeric(tat["N_det"]) == C.SO_DONG_GATEWAY).all()),
           "model_sha256_moi_phien": sorted(set(tat["model_sha256"])),
           "tep_mau_sha256_moi_phien": sorted(set(tat["tep_mau_sha256"])),
           "bang_6_6": [{"kich_ban": r["kich_ban"], "toc_do_thuc": r["Q_toc_do_thuc_tb"],
                         "det_p50_ms": r["det_p50_ms_tb"], "det_p95_ms": r["det_p95_ms_tb"],
                         "xai_p95_dau_cuoi_ms": r["xai_dau_cuoi_p95_ms_tb"], "R_exp": r["R_exp_tb"],
                         "ram_dinh_mib": r["ram_dinh_mib_tb"]} for _, r in agg.iterrows()],
           "may": C.thong_tin_may()}
    C.ghi_json(os.path.join(dd.res["gateway"], "gateway_tom_tat.json"), tom, dd)
    print(f"\n  Cân bằng N_alert = N_exp + N_drop + N_error + tồn đọng ở mọi phiên bật XAI: "
          f"{'ĐÚNG' if tom['can_bang_moi_phien_bat_xai'] else 'SAI'}; phân loại đủ {C.SO_DONG_GATEWAY} dòng mọi phiên: "
          f"{'ĐÚNG' if tom['phat_hien_du_1000_moi_phien'] else 'SAI'}")
    return thieu


def main(dd, args):
    C.tieu_de("BƯỚC 4 (T4) – GATEWAY TRÊN HGB_B ĐÃ KHÓA: 6 KỊCH BẢN × 3 LẦN")
    t_bd = time.time()
    cfg = C.doc_cau_hinh(dd)
    pb = C.kiem_moi_truong(can_xai=True)
    if not os.path.exists(CLI):
        C.dung(f"thiếu {CLI}.")
    if args.chi_tong_hop:
        tong_hop(dd, cfg)
        return
    C.muc("Kiểm tra trước khi chạy")
    h_m = C.sha256(os.path.join(dd.model, C.TEN_MO_HINH))
    C.dong("Mô hình cho gateway (khoa_xai\\model)", h_m[:16] + "…", h_m == cfg["mo_hinh"]["sha256"])
    if h_m != cfg["mo_hinh"]["sha256"]:
        C.dung("bản sao mô hình khác bản khóa: chạy lại bước 1.")
    p_rp = os.path.join(dd.samples, C.TEN_MAU["replay"])
    h_rp = C.sha256(p_rp)
    C.dong("Tệp phát lại gateway_replay_samples.csv", h_rp[:16] + "…", h_rp == cfg["mau"]["replay"]["sha256"])
    if h_rp != cfg["mau"]["replay"]["sha256"]:
        C.dung("tệp phát lại khác lúc bước 1 ghi.")
    C.dong("Python dùng cho các phiên", sys.executable)
    viec = []
    for lan in range(1, C.SO_LAN_GATEWAY + 1):
        for ma, toc, tre, tat, che_do in C.KICH_BAN:
            viec.append((f"{ma}_R{lan}", ma, toc, tre, tat, che_do))
    con = [v for v in viec if doc_tom_tat(dd, v[0]) is None]
    if not con:
        print("  Cả 18 phiên đã xong trước đó; chỉ tổng hợp lại.")
    else:
        uoc = sum(C.SO_DONG_GATEWAY / v[2] + (C.HANG_DOI * 0.4 if v[3] else 3) + 8 for v in con)
        print(f"  Còn {len(con)}/{len(viec)} phiên, ước khoảng {C.vn(uoc / 60, 0)} phút. Cắm sạc, không dùng máy cho đến khi "
              "thấy chữ XONG BƯỚC 4.")
        print("  Bị ngắt thì chạy lại đúng lệnh này: phiên đã xong được giữ, chỉ chạy phiên còn thiếu.")
    for so, (ma_phien, ma, toc, tre, tat, che_do) in enumerate(viec, 1):
        if doc_tom_tat(dd, ma_phien) is not None:
            print(f"  [{so:>2}/18] {ma_phien}: đã có, giữ nguyên")
            continue
        print(f"  [{so:>2}/18] {ma_phien} ({toc} dòng/s, {che_do}) ... ", end="", flush=True)
        t0 = time.time()
        rc, p_log = chay_phien(dd, cfg, ma_phien, toc, tre, tat)
        d = doc_tom_tat(dd, ma_phien)
        if rc != 0 or d is None:
            print("LỖI")
            try:
                with open(p_log, encoding="utf-8", errors="replace") as f:
                    print("".join(f.readlines()[-25:]))
            except OSError:
                pass
            C.dung(f"phiên {ma_phien} không chạy xong (mã thoát {rc}). Nhật ký: {dd.ngan(p_log)}")
        cb = d["can_bang_N_alert"]

        def na(v):
            return "N/A" if v is None else v
        print(f"xong {time.time() - t0:4.0f} s | phân loại {d['N_det']} | cảnh báo {d['N_alert']} | giải thích {na(d['N_exp'])} | "
              f"bỏ {na(d['N_drop'])} | lỗi {na(d['N_error'])} | tồn {na(d['ton_dong'])} | cân bằng "
              f"{'N/A' if cb is None else ('ĐÚNG' if cb else 'SAI')} | Q {C.vn(d['Q_mau_moi_s'], 2)}/s")
    thieu = tong_hop(dd, cfg)
    C.tieu_de(f"XONG BƯỚC 4 sau {C.vn((time.time() - t_bd) / 60, 1)} phút" + (f" (còn thiếu {len(thieu)} phiên)" if thieu else "")
              + ".\nBước tiếp: python 05_export_results.py")


if __name__ == "__main__":
    ap = C.tao_parser("T4 – gateway trên HGB_B đã khóa (18 phiên) và tổng hợp")
    ap.add_argument("--chi-tong-hop", action="store_true", help="chỉ tổng hợp từ các phiên đã có, không chạy phiên mới")
    C.chay(TEN, ap.parse_args(), main)
