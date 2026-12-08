# -*- coding: utf-8 -*-
r"""T1 – Kiểm tra mô hình, dữ liệu và cố định tập mẫu (mục 3 của hướng dẫn thực nghiệm bổ sung).

Cách chạy (trong venv cũ):
    cd D:\doan\demo_web\scripts_thuc_nghiem\05_xai_mo_hinh_khoa
    python 01_check_model.py

Làm gì:
 1. So ĐỦ 64 ký tự SHA-256 của mô hình, train, val, danh sách đặc trưng với hồ sơ niêm phong (config_lock.json);
    config_lock.json phải khớp config_lock.sha256.txt.
 2. Nạp mô hình, xác nhận: HistGradientBoostingClassifier, 18 đặc trưng, 8 lớp, 407 vòng, random_state 42.
 3. Đọc val.parquet (chỉ đọc), dự đoán bằng mô hình khóa, rút 6 tập mẫu với hạt 42 (mục 3.4), rút 20.000 dòng nền
    LIME từ train.parquet (mục 5.1). Lớp thiếu mẫu thì lấy hết, ghi số thực tế, không lấy lặp.
 4. Ghi khoa_xai\configs (experiment_config.json, model_sha256.txt, data_manifest.json), khoa_xai\samples,
    bản sao mô hình cho gateway (khoa_xai\model) và requirements_run.txt (pip freeze).
Chạy lại: tập mẫu phải ra giống hệt lần trước (cùng mã băm); nếu khác, script dừng và không ghi đè.
Không mở tập kiểm thử cuối (test_theo_file.parquet), không đụng phòng thi.
"""
import _chung as C  # đặt 1 luồng CPU trước khi nạp numpy

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEN = "01_check_model"
COT_PHU = ["source_file", "src_file", "file", "label"]   # giữ lại nếu val.parquet có (tệp nguồn, nhãn chi tiết)


def tim_danh_sach_dac_trung(obj, ket_qua):
    """Tìm mọi danh sách 18 chuỗi trong config_lock.json (danh sách đặc trưng đã khóa)."""
    if isinstance(obj, list):
        if len(obj) == C.KY_VONG["n_features"] and all(isinstance(x, str) for x in obj):
            ket_qua.append(obj)
        for x in obj:
            tim_danh_sach_dac_trung(x, ket_qua)
    elif isinstance(obj, dict):
        for v in obj.values():
            tim_danh_sach_dac_trung(v, ket_qua)
    return ket_qua


def rut(idx, k, hat):
    """Rút k phần tử không lặp, hạt cố định; ít hơn k thì lấy hết. Trả về chỉ số đã sắp tăng."""
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) <= k:
        return np.sort(idx)
    rng = np.random.default_rng(hat)
    return np.sort(rng.choice(idx, size=k, replace=False))


def ghi_mau(dd, khoa, df, chay_lai):
    """Ghi một tập mẫu; nếu tệp đã có thì phải giống hệt (cùng mã băm), không ghi đè."""
    p = os.path.join(dd.samples, C.TEN_MAU[khoa])
    C.kiem_ghi(p, dd)
    if p.endswith(".parquet"):
        # parquet: so nội dung (không so từng byte vì siêu dữ liệu tệp có thể khác giữa các lần ghi)
        if os.path.exists(p):
            cu = C.doc_parquet(p).reset_index(drop=True)
            if cu.equals(df.reset_index(drop=True)):
                return C.sha256(p), "giữ nguyên (giống hệt lần trước)"
            if not chay_lai:
                C.dung(f"{C.TEN_MAU[khoa]} đã có và KHÁC kết quả rút lần này. Tập mẫu phải cố định nên script không ghi đè. "
                       "Chụp màn hình gửi em.")
        df.to_parquet(p, index=False)
        return C.sha256(p), "đã ghi"
    b = df.to_csv(index=False).encode("utf-8-sig")
    h = C.sha256_bytes(b)
    if os.path.exists(p):
        h_cu = C.sha256(p)
        if h_cu == h:
            return h, "giữ nguyên (giống hệt lần trước)"
        if not chay_lai:
            C.dung(f"{C.TEN_MAU[khoa]} đã có và KHÁC kết quả rút lần này (mã cũ {h_cu[:12]}…, mới {h[:12]}…). "
                   "Tập mẫu phải cố định nên script không ghi đè. Chụp màn hình gửi em.")
    with open(p, "wb") as f:
        f.write(b)
    return h, "đã ghi"


def main(dd, args):
    C.tieu_de("BƯỚC 1 (T1) – KIỂM TRA MÔ HÌNH, DỮ LIỆU VÀ CỐ ĐỊNH TẬP MẪU")
    t_bd = time.time()
    pb = C.kiem_moi_truong(can_xai=True)
    may = C.thong_tin_may()
    C.muc("Máy chạy")
    C.dong("CPU", may["cpu"])
    C.dong("Số nhân / luồng logic / RAM", f"{may['so_nhan_vat_ly']} / {may['so_luong_logic']} / {C.vn(may['ram_gib'], 1)} GiB")
    C.dong("Số luồng tính toán (OMP, MKL, OPENBLAS, NUMEXPR)", ", ".join(str(v) for v in may["so_luong_tinh_toan"].values()))

    # 1. Hồ sơ niêm phong
    C.muc("1. Mã băm so với hồ sơ niêm phong (đủ 64 ký tự)")
    p_lock = os.path.join(dd.tach, "config_lock.json")
    p_lock_sha = os.path.join(dd.tach, "config_lock.sha256.txt")
    for p in (p_lock, p_lock_sha):
        if not os.path.exists(p):
            C.dung(f"thiếu {p}.")
    h_lock = C.sha256(p_lock)
    with open(p_lock_sha, encoding="utf-8-sig") as f:
        kv_lock = (f.read().split() or [""])[0].strip().lower()
    C.dong("config_lock.json khớp config_lock.sha256.txt", h_lock[:16] + "…", h_lock == kv_lock)
    if h_lock != kv_lock:
        C.dung("config_lock.json không khớp tệp mã băm của nó: hồ sơ niêm phong đã bị sửa.")
    with open(p_lock, encoding="utf-8-sig") as f:
        lock_txt = f.read()
    lock = json.loads(lock_txt)
    lock_thuong = lock_txt.lower()

    tep = [("Mô hình model_HGB_B.joblib", dd.mo_hinh_goc, "model_sha256"),
           ("train.parquet", os.path.join(dd.tach, "train.parquet"), "train_sha256"),
           ("val.parquet", os.path.join(dd.tach, "val.parquet"), "val_sha256"),
           ("selected_features.json", os.path.join(dd.tach, "selected_features.json"), "features_sha256")]
    ma = {}
    for ten, p, khoa in tep:
        if not os.path.exists(p):
            C.dung(f"thiếu {p}. Theo hướng dẫn mục 3.4: dừng và báo giảng viên; không thay bằng tập kiểm thử.")
        h = C.sha256(p)
        ok = h == C.KY_VONG[khoa] and h in lock_thuong
        C.dong(ten, h[:16] + "…", ok)
        if not ok:
            C.dung(f"mã băm {ten} = {h} không khớp hồ sơ niêm phong ({C.KY_VONG[khoa]}).")
        ma[khoa] = h
    print(f"  SHA-256 đầy đủ của mô hình: {ma['model_sha256']}")

    # 2. Danh sách đặc trưng
    C.muc("2. Danh sách 18 đặc trưng")
    feats = C.doc_json(os.path.join(dd.tach, "selected_features.json"))["selected"]
    C.dong("Số đặc trưng trong selected_features.json", len(feats), len(feats) == C.KY_VONG["n_features"])
    # selected_features.json đã khớp mã băm trong hồ sơ niêm phong ở mục 1; đối chiếu thêm danh sách ghi trong config_lock
    ds_lock = tim_danh_sach_dac_trung(lock, [])
    if any(list(x) == list(feats) for x in ds_lock):
        C.dong("Danh sách trong config_lock.json", "trùng, đúng thứ tự", True)
    elif any(set(x) == set(feats) for x in ds_lock):
        C.dong("Danh sách trong config_lock.json", "cùng 18 đặc trưng, ghi theo thứ tự khác", True)
    else:
        print("  (không thấy danh sách 18 đặc trưng trong config_lock.json; dựa vào mã băm của selected_features.json)")
    print("  Thứ tự: " + ", ".join(feats))

    # 3. Mô hình
    C.muc("3. Nạp mô hình và xác nhận thông số (mục 3.3)")
    m, _ = C.nap_mo_hinh(dd.mo_hinh_goc, C.KY_VONG["model_sha256"])
    cl = [str(c) for c in m.classes_]
    params = m.get_params()
    kiem = [("Loại mô hình", type(m).__name__, type(m).__name__ == "HistGradientBoostingClassifier"),
            ("Dung lượng tệp", f"{C.vn(os.path.getsize(dd.mo_hinh_goc))} byte = "
                               f"{C.vn(os.path.getsize(dd.mo_hinh_goc) / 2**20, 2)} MiB",
             os.path.getsize(dd.mo_hinh_goc) == C.KY_VONG["model_bytes"]),
            ("Số đặc trưng (n_features_in_)", m.n_features_in_, m.n_features_in_ == C.KY_VONG["n_features"]),
            ("Số lớp", len(cl), len(cl) == 8),
            ("Thứ tự lớp (classes_)", ", ".join(cl), cl == C.CLASSES),
            ("Số vòng boosting (n_iter_)", m.n_iter_, m.n_iter_ == C.KY_VONG["n_iter"]),
            ("random_state", params.get("random_state"), params.get("random_state") == C.KY_VONG["random_state"])]
    fn = getattr(m, "feature_names_in_", None)
    if fn is not None:
        kiem.append(("Tên đặc trưng lúc huấn luyện trùng thứ tự", "có" if list(fn) == list(feats) else "KHÔNG",
                     list(fn) == list(feats)))
    sai = False
    for ten, gt, ok in kiem:
        C.dong(ten, gt, ok)
        sai |= not ok
    if sai:
        C.dung("mô hình không đúng thông số đã khóa.")
    C.dong("SHAP dùng", "TreeExplainer, tree_path_dependent, đầu ra thô (logit trước softmax)")
    C.dong("Số luồng CPU", "1")

    # 4. Dữ liệu
    C.muc("4. Dữ liệu (chỉ đọc)")
    p_val, p_train = os.path.join(dd.tach, "val.parquet"), os.path.join(dd.tach, "train.parquet")
    cot_val = C.cot_parquet(p_val)
    thieu = [c for c in feats + ["category"] if c not in cot_val]
    if thieu:
        C.dung("val.parquet thiếu cột: " + ", ".join(thieu))
    cot_phu = [c for c in COT_PHU if c in cot_val]
    val = C.doc_parquet(p_val, columns=feats + ["category"] + cot_phu)
    chi_so_goc = None
    if not isinstance(val.index, pd.RangeIndex) or val.index.start != 0 or val.index.step != 1:
        chi_so_goc = val.index.to_numpy()
    val = val.reset_index(drop=True)
    n_train = C.so_dong_parquet(p_train)
    C.dong("Số dòng val.parquet", C.vn(len(val)), len(val) == C.KY_VONG["val_rows"])
    C.dong("Số dòng train.parquet", C.vn(n_train), n_train == C.KY_VONG["train_rows"])
    y = val["category"].astype(str).to_numpy()
    dem = {c: int((y == c).sum()) for c in C.CLASSES}
    ok_lop = dem == C.KY_VONG["val_lop"] and set(np.unique(y)) <= set(C.CLASSES)
    C.dong("Số dòng từng lớp của val", ", ".join(f"{c} {C.vn(v)}" for c, v in dem.items()), ok_lop)
    if len(val) != C.KY_VONG["val_rows"] or n_train != C.KY_VONG["train_rows"] or not ok_lop:
        C.dung("dữ liệu không đúng bản đã khóa.")
    dtypes = {f: str(val[f].dtype) for f in feats}
    C.dong("Kiểu số của 18 đặc trưng", ", ".join(sorted(set(dtypes.values()))))
    C.dong("Cột tệp nguồn trong val", ", ".join(c for c in cot_phu if c != "label") or "không có (ghi nguồn là val.parquet và số dòng)")
    if not np.isfinite(val[feats].to_numpy(dtype="float64")).all():
        C.dung("val.parquet có giá trị NaN hoặc vô hạn trong 18 đặc trưng.")

    # 5. Dự đoán trên val (chỉ để rút mẫu, không phải số đánh giá)
    C.muc("5. Dự đoán trên tập kiểm định bằng mô hình khóa (chỉ để rút mẫu)")
    t0 = time.perf_counter()
    X = val[feats]
    P = m.predict_proba(X)
    k_du = P.argmax(axis=1)
    du = np.array(cl, dtype=object)[k_du].astype(str)
    k_that = np.array([cl.index(c) for c in y])
    print(f"  Dự đoán {C.vn(len(val))} dòng trong {C.vn(time.perf_counter() - t0, 1)} s")
    nham = pd.crosstab(pd.Series(y, name="that"), pd.Series(du, name="du_doan")).reindex(
        index=C.CLASSES, columns=C.CLASSES, fill_value=0)
    dung_tung_lop = {c: int(nham.loc[c, c]) for c in C.CLASSES}
    for c in C.CLASSES:
        print(f"  {c:<11} đúng {C.vn(dung_tung_lop[c]):>8} / {C.vn(dem[c]):>8}   sai {C.vn(dem[c] - dung_tung_lop[c]):>7}")
    print(f"  DoS → DDoS: {C.vn(int(nham.loc['DoS', 'DDoS']))} dòng; Benign → Recon: {C.vn(int(nham.loc['Benign', 'Recon']))} dòng")
    print("  (Tập kiểm định dùng chung tệp nguồn với tập huấn luyện nên các số này lạc quan, KHÔNG phải số đánh giá.)")

    # 6. Rút mẫu (mục 3.4)
    C.muc("6. Rút 6 tập mẫu cố định, hạt 42 (mục 3.4)")
    n = len(val)
    tat_ca = np.arange(n)
    S = C.SEED
    K = C.CO_MAU
    chon, mo_ta = {}, {}

    g = [rut(tat_ca[y == c], K["global_moi_lop"], [S, 1, i]) for i, c in enumerate(C.CLASSES)]
    chon["global"] = np.concatenate(g)
    mo_ta["global"] = {"cach_rut": f"tối đa {K['global_moi_lop']} dòng mỗi lớp thật",
                       "theo_lop": {c: int(len(g[i])) for i, c in enumerate(C.CLASSES)}}

    loc, theo_lop_local = [], {}
    for i, c in enumerate(C.CLASSES):
        d_ = rut(tat_ca[(y == c) & (du == c)], K["local_dung"], [S, 2, i, 0])
        s_ = rut(tat_ca[(y == c) & (du != c)], K["local_sai"], [S, 2, i, 1])
        loc += [d_, s_]
        theo_lop_local[c] = {"dung": int(len(d_)), "sai": int(len(s_))}
    chon["local"] = np.concatenate(loc)
    mo_ta["local"] = {"cach_rut": f"mỗi lớp thật tối đa {K['local_dung']} dự đoán đúng + {K['local_sai']} sai, không lặp",
                      "theo_lop": theo_lop_local}

    chon["additivity"] = rut(tat_ca, K["additivity"], [S, 3])
    mo_ta["additivity"] = {"cach_rut": f"{K['additivity']} dòng ngẫu nhiên trên toàn tập kiểm định"}

    # 30 dòng ổn định: lấy luân phiên từng lớp trong XAI-Local (đã xáo bằng hạt cố định) cho đủ các lớp
    hang = []
    for i, c in enumerate(C.CLASSES):
        ds = chon["local"][y[chon["local"]] == c]
        hang.append(list(np.random.default_rng([S, 4, i]).permutation(ds)))
    stab = []
    while len(stab) < K["stability"] and any(hang):
        for h_ in hang:
            if h_ and len(stab) < K["stability"]:
                stab.append(h_.pop(0))
    chon["stability"] = np.array(sorted(stab, key=lambda r: (C.CLASSES.index(y[r]), r)), dtype=np.int64)
    mo_ta["stability"] = {"cach_rut": f"{K['stability']} dòng lấy luân phiên từng lớp trong XAI-Local (hạt cố định)",
                          "theo_lop": {c: int((y[chon['stability']] == c).sum()) for c in C.CLASSES}}

    nhom = [("A", "DoS", "DDoS", "DDoS", "DoS", K["contrastive_sai"]),
            ("B", "Benign", "Recon", "Recon", "Benign", K["contrastive_sai"]),
            ("C", "DoS", "DoS", "DDoS", "DoS", K["contrastive_dung"]),
            ("D", "Benign", "Benign", "Recon", "Benign", K["contrastive_dung"])]
    con, con_nhom, dem_nhom = [], [], {}
    for j, (ten_n, that, dd_, l1, l2, k) in enumerate(nhom):
        r_ = rut(tat_ca[(y == that) & (du == dd_)], k, [S, 5, j])
        con.append(r_)
        con_nhom += [(ten_n, that, dd_, l1, l2)] * len(r_)
        dem_nhom[ten_n] = int(len(r_))
    chon["contrastive"] = np.concatenate(con)
    mo_ta["contrastive"] = {"cach_rut": "A: DoS→DDoS ≤ 20; B: Benign→Recon ≤ 20; C: DoS đúng ≤ 10; D: Benign đúng ≤ 10",
                            "cap_lop": {"A": "DDoS – DoS", "B": "Recon – Benign", "C": "DDoS – DoS", "D": "Recon – Benign"},
                            "theo_nhom": dem_nhom}

    chon["replay"] = rut(tat_ca, K["replay"], [S, 6])
    mo_ta["replay"] = {"cach_rut": f"{K['replay']} dòng ngẫu nhiên, phát lại theo thứ tự dòng trong val.parquet",
                       "theo_lop": {c: int((y[chon['replay']] == c).sum()) for c in C.CLASSES}}

    def bang(idx):
        d = pd.DataFrame({"ma_dong": idx.astype(np.int64)})
        if chi_so_goc is not None:
            d["chi_so_goc"] = chi_so_goc[idx]
        d["nguon"] = "tach_file/val.parquet"
        for c in cot_phu:
            d[c] = val[c].to_numpy()[idx]
        d["category"] = y[idx]
        d["du_doan"] = du[idx]
        d["dung"] = (y[idx] == du[idx]).astype(int)
        d["xac_suat_du_doan"] = P[idx, k_du[idx]]
        d["xac_suat_nhan_that"] = P[idx, k_that[idx]]
        for f in feats:
            d[f] = X[f].to_numpy()[idx]
        return d

    bang_mau = {k: bang(v) for k, v in chon.items()}
    cn = pd.DataFrame(con_nhom, columns=["nhom", "nhan_that_nhom", "du_doan_nhom", "lop_1", "lop_2"])
    bang_mau["contrastive"] = pd.concat([cn[["nhom", "lop_1", "lop_2"]], bang_mau["contrastive"]], axis=1)
    bang_mau["replay"].insert(0, "thu_tu_phat", np.arange(len(bang_mau["replay"])))

    # nền LIME: 20.000 dòng train (mục 5.1)
    tr = C.doc_parquet(p_train, columns=feats)
    k_nen = min(K["nen_lime"], len(tr))
    idx_nen = rut(np.arange(len(tr)), k_nen, [S, 7])
    nen = tr.iloc[idx_nen].reset_index(drop=True)
    nen.insert(0, "ma_dong_train", idx_nen.astype(np.int64))
    del tr
    bang_mau["nen_lime"] = nen
    mo_ta["nen_lime"] = {"cach_rut": f"{k_nen} dòng ngẫu nhiên của train.parquet (bản khóa), hạt 42"}

    ket_mau = {}
    for khoa in ["global", "local", "additivity", "stability", "contrastive", "replay", "nen_lime"]:
        h, tt = ghi_mau(dd, khoa, bang_mau[khoa], args.chay_lai)
        ket_mau[khoa] = {"tep": C.TEN_MAU[khoa], "so_dong": int(len(bang_mau[khoa])), "sha256": h, **mo_ta[khoa]}
        print(f"  {C.TEN_MAU[khoa]:<30} {C.vn(len(bang_mau[khoa])):>6} dòng   {tt}")
    print("  XAI-Global theo lớp:  " + ", ".join(f"{c} {v}" for c, v in mo_ta["global"]["theo_lop"].items()))
    print("  XAI-Local (đúng/sai): " + ", ".join(f"{c} {v['dung']}/{v['sai']}" for c, v in theo_lop_local.items()))
    print("  XAI-Contrastive:      " + ", ".join(f"{k} {v}" for k, v in dem_nhom.items()))
    for c, v in theo_lop_local.items():
        if v["dung"] < K["local_dung"] or v["sai"] < K["local_sai"]:
            print(f"  Ghi chú: lớp {c} chỉ có {v['dung']} đúng / {v['sai']} sai (ít hơn {K['local_dung']}/{K['local_sai']}), "
                  "lấy hết, không lấy lặp.")
    for k_, v in dem_nhom.items():
        can = K["contrastive_sai"] if k_ in "AB" else K["contrastive_dung"]
        if v < can:
            print(f"  Ghi chú: nhóm {k_} chỉ có {v} mẫu (ít hơn {can}), lấy hết.")

    # 7. Bản sao mô hình cho gateway
    C.muc("7. Bản sao mô hình cho gateway (khoa_xai\\model)")
    for ten in (C.TEN_MO_HINH, "selected_features.json"):
        nguon, dich = os.path.join(dd.tach, ten), os.path.join(dd.model, ten)
        C.kiem_ghi(dich, dd)
        h_nguon = C.sha256(nguon)
        if not (os.path.exists(dich) and C.sha256(dich) == h_nguon):
            shutil.copy2(nguon, dich)
        ok = C.sha256(dich) == h_nguon
        C.dong(ten, "đã chép, khớp mã băm" if ok else "SAI", ok)
        if not ok:
            C.dung(f"bản sao {ten} không khớp bản gốc.")

    # 8. Cấu hình, mã băm, danh mục dữ liệu, môi trường
    C.muc("8. Ghi cấu hình thực nghiệm")
    cfg = {
        "ngay_tao": C.bay_gio(), "ma_thuc_nghiem_ban": C.PHIEN_BAN_MA,
        "mo_hinh": {"ten": "HGB_B đã khóa", "tep": "tach_file/" + C.TEN_MO_HINH, "sha256": ma["model_sha256"],
                    "byte": os.path.getsize(dd.mo_hinh_goc), "mib": round(os.path.getsize(dd.mo_hinh_goc) / 2**20, 2),
                    "loai": type(m).__name__, "n_iter": int(m.n_iter_), "n_features": int(m.n_features_in_),
                    "classes": cl, "random_state": params.get("random_state"),
                    "tham_so": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                for k, v in params.items()}},
        "features": list(feats), "dtypes": dtypes, "seed": C.SEED,
        "shap": {"explainer": "TreeExplainer", "feature_perturbation": "tree_path_dependent", "model_output": "raw",
                 "don_vi": "logit (điểm thô trước softmax)", "phien_ban": pb.get("shap")},
        "lime": {**C.LIME, "nen": int(k_nen), "phien_ban": pb.get("lime")},
        "do_thoi_gian": {**C.DO_THOI_GIAN, "so_luong_cpu": 1},
        "nguong_cong_tinh": C.NGUONG_CONG_TINH, "moc_ngau_nhien_jaccard5": C.MOC_NGAU_NHIEN_JACCARD,
        "gateway": {"kich_ban": [{"ma": a, "toc_do": b, "tre_them_ms": c_, "tat_xai": d_, "che_do": e}
                                 for a, b, c_, d_, e in C.KICH_BAN],
                    "so_lan": C.SO_LAN_GATEWAY, "so_dong": C.SO_DONG_GATEWAY, "hang_doi": C.HANG_DOI},
        "mau": ket_mau,
        "cot_phu_trong_mau": cot_phu,
        "ghi_chu": ["Mẫu lấy từ tập kiểm định của bản khóa; tập này dùng chung tệp nguồn với tập huấn luyện, nên tỷ lệ "
                    "đúng, FAR trên mẫu và trên luồng gateway lạc quan hơn số đánh giá cuối.",
                    "Không mở tập kiểm thử cuối (test_theo_file.parquet). Số chính thức giữ nguyên: macro-F1 0,6089; "
                    "DR 93,64%; FAR 38,30% (một tệp Benign)."],
        "moi_truong": pb, "may": may,
    }
    p_cfg = os.path.join(dd.configs, "experiment_config.json")
    if os.path.exists(p_cfg):            # chạy lại: giữ ngày tạo lần đầu, ghi thêm ngày kiểm lại
        try:
            cu = C.doc_json(p_cfg)
            cfg["ngay_tao"] = cu.get("ngay_tao", cfg["ngay_tao"])
            cfg["lan_kiem_lai"] = list(cu.get("lan_kiem_lai", [])) + [C.bay_gio()]
        except Exception:
            pass
    C.ghi_json(p_cfg, cfg, dd)
    with open(C.kiem_ghi(os.path.join(dd.configs, "model_sha256.txt"), dd), "w", encoding="utf-8") as f:
        f.write(f"{ma['model_sha256']}  {C.TEN_MO_HINH}\n")
    man = {"ngay_tao": C.bay_gio(),
           "ho_so_niem_phong": {"config_lock.json": h_lock, "khop_config_lock.sha256.txt": h_lock == kv_lock},
           "tep": {"tach_file/" + C.TEN_MO_HINH: {"sha256": ma["model_sha256"], "byte": os.path.getsize(dd.mo_hinh_goc)},
                   "tach_file/train.parquet": {"sha256": ma["train_sha256"], "so_dong": n_train,
                                               "byte": os.path.getsize(p_train)},
                   "tach_file/val.parquet": {"sha256": ma["val_sha256"], "so_dong": int(len(val)),
                                             "byte": os.path.getsize(p_val), "theo_lop": dem},
                   "tach_file/selected_features.json": {"sha256": ma["features_sha256"]}},
           "mau": {v["tep"]: {"sha256": v["sha256"], "so_dong": v["so_dong"]} for v in ket_mau.values()},
           "khong_mo": ["test_moi/test_theo_file.parquet (tập kiểm thử cuối)", "phòng thi"]}
    C.ghi_json(os.path.join(dd.configs, "data_manifest.json"), man, dd)
    C.ghi_json(os.path.join(dd.configs, "val_du_doan_tom_tat.json"),
               {"ghi_chu": "Chỉ dùng để rút mẫu. Tập kiểm định dùng chung tệp với tập huấn luyện: KHÔNG phải số đánh giá.",
                "ma_tran_nham_lan": {c: {c2: int(nham.loc[c, c2]) for c2 in C.CLASSES} for c in C.CLASSES}}, dd)
    try:
        fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120)
        noi_dung = fr.stdout if fr.returncode == 0 else f"# pip freeze lỗi: {fr.stderr}\n"
    except Exception as e:
        noi_dung = f"# không chạy được pip freeze: {e}\n"
    with open(C.kiem_ghi(os.path.join(dd.ra, "requirements_run.txt"), dd), "w", encoding="utf-8") as f:
        f.write(f"# python {pb['python']} ({sys.executable}), {C.bay_gio()}\n" + noi_dung)
    for p in ("configs\\experiment_config.json", "configs\\model_sha256.txt", "configs\\data_manifest.json",
              "configs\\val_du_doan_tom_tat.json", "requirements_run.txt"):
        print(f"  khoa_xai\\{p}")

    C.tieu_de(f"XONG BƯỚC 1 sau {C.vn((time.time() - t_bd) / 60, 1)} phút. Mô hình {ma['model_sha256'][:8]}… đúng bản khóa; "
              f"đã cố định {len(ket_mau)} tệp mẫu.\nBước tiếp: python 02_shap_evaluation.py")


if __name__ == "__main__":
    ap = C.tao_parser("T1 – kiểm tra mô hình, dữ liệu và cố định tập mẫu")
    ap.add_argument("--chay-lai", action="store_true",
                    help="cho ghi đè tập mẫu khác lần trước (chỉ dùng khi em dặn)")
    C.chay(TEN, ap.parse_args(), main)
