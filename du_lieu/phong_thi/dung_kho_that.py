# dung_kho_that.py - DỰNG KHO ĐỀ THẬT cho phòng thi kín. Chạy thật MỘT lần, SAU KHI đã gửi thầy mã băm mã nguồn.
#
#   python D:\doan\phong_thi\dung_kho_that.py --chay-thu   kiểm tra đầu vào, đếm dòng đủ điều kiện, in mã băm mã nguồn.
#                                                         KHÔNG quét dữ liệu gốc, KHÔNG ghi file nào.
#   python D:\doan\phong_thi\dung_kho_that.py              dựng kho thật vào D:\doan\phong_thi\that\ (từ chối nếu đã có)
#
# Nguồn đề: DDoS, DoS, Mirai lấy từ 30 tệp dự phòng trong held_out_files.json; Benign lấy từ các dòng ứng viên của tệp
# Benign đã giữ cho test mà test cuối CHƯA rút (cùng tệp với test cuối, khác dòng).
# Chọn dòng giống rut_test_theo_file.py: chỉ dòng ứng viên (ngoài mẫu 10% cũ), bỏ dòng trùng vector 38 đặc trưng với
# train/val mới, rút ngẫu nhiên không lặp bằng RandomState(HAT_GIONG_RUT + chỉ số lớp). Dòng đọc lại từ dữ liệu gốc phải
# khớp từng dòng với kho ứng viên (lớp, mã băm 38 đặc trưng, tên tệp nguồn).
# Chia đề giống kho diễn tập: mỗi lớp hoán vị ngẫu nhiên, xếp theo tệp nguồn rồi chia lần lượt cho các đề.
# Chỉ in số đếm và mã băm, KHÔNG in nội dung dòng nào. Chỉ ghi vào phong_thi\that\ và phong_thi\nhat_ky_dung_kho_that.txt.
import argparse, hashlib, os, shutil, sys, time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from phong_thi_loi import (CATS, GOC, HERE, LOP_DE, MA_NGUON, TACH, TEST_DIR, Dung, J, bay_gio, doc_json, doc_khoa,
                           ghi_json, moi_truong, sha_file, sha_ma_nguon)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---- các con số chốt TRƯỚC khi dựng; mã băm của file này (gửi thầy) cam kết luôn các con số này
SO_DE, DONG_MOI_LOP = 20, 5000
HAT_GIONG_RUT, HAT_GIONG_CHIA = 20261119, 20261120

PROC = J(os.path.dirname(GOC), "processed")
RAW_CANDIDATES = [os.environ.get("RAW_PARQUET", ""), r"D:\xai-iot-ids\data\raw\kaggle\ciciot2023.parquet",
                  r"D:\xai-iot-ids\archive\ciciot2023.parquet"]
DROP = ["binary_label", "source_file", "rate_was_infinite"]    # như step1b
META = ["label", "category"]                                   # như step1c
BATCH = 500_000                                                # như các script trước
CODE = {c: i for i, c in enumerate(CATS)}
KHO, TAM = J(GOC, "that"), J(GOC, "that.dang_dung")
NHAT_KY_DUNG = J(GOC, "nhat_ky_dung_kho_that.txt")
MA_NGUON_KHO = MA_NGUON + ("dung_kho_that.py",)


def ghi_su_dung(msg):
    with open(NHAT_KY_DUNG, "a", encoding="utf-8") as f:
        f.write(f"{bay_gio()} | {msg}\n")


def to32(df):
    """Ép float64 -> float32 từng cột, ĐÚNG như step1b, xay_pool_test_moi.py, rut_test_theo_file.py."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    return df


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Dựng kho đề thật cho phòng thi kín")
    ap.add_argument("--chay-thu", action="store_true", help="chỉ kiểm tra và đếm, không quét dữ liệu gốc, không ghi gì")
    a = ap.parse_args()
    t0 = time.time()
    print("=== DỰNG KHO ĐỀ THẬT CHO PHÒNG THI ===" + ("  (CHẠY THỬ: không quét dữ liệu gốc, không ghi gì)" if a.chay_thu else ""))
    print("Python đang dùng:", sys.executable)
    mt = moi_truong()
    print(f"  Python {mt['python']} | numpy {mt['numpy']} | pandas {mt['pandas']} | pyarrow {mt['pyarrow']}")
    ma_nguon = {n: sha_ma_nguon(J(HERE, n)) for n in MA_NGUON_KHO}
    print("Mã nguồn (gửi thầy TRƯỚC khi dựng kho thật):")
    for n, h in ma_nguon.items():
        print(f"  {n:20s}: {h}")
    print(f"Kế hoạch: {SO_DE} đề x {len(LOP_DE)} lớp x {DONG_MOI_LOP:,} dòng | hạt giống rút {HAT_GIONG_RUT}, chia {HAT_GIONG_CHIA}")
    if os.path.exists(KHO):
        raise Dung(f"đã có kho thật ở {KHO}. Kho thật chỉ dựng MỘT lần: không xóa, không dựng lại.")
    if not a.chay_thu:
        ghi_su_dung("BẮT ĐẦU dựng kho thật")

    # ---- 1. Đầu vào phải khớp mã băm đã ghi lúc khóa (08/11) và lúc rút test cuối
    khoa = doc_khoa()                                         # kiểm tra mã băm file khóa, lấy 18 đặc trưng
    lock = doc_json(J(TACH, "config_lock.json"))
    FEATS18 = khoa["features"]
    vao = {"train.parquet": J(TACH, "train.parquet"), "val.parquet": J(TACH, "val.parquet"),
           "selected_features.json": J(TACH, "selected_features.json"),
           "held_out_files.json": J(TEST_DIR, "held_out_files.json"), "pool_info.json": J(TEST_DIR, "pool_info.json")}
    for k, p in vao.items():
        if not os.path.exists(p):
            raise Dung("không thấy " + p)
        if sha_file(p) != lock["inputs_sha256"][k]:
            raise Dung(f"{k} đã thay đổi sau khi khóa cấu hình")
    info_p, test_p = J(TEST_DIR, "test_theo_file_info.json"), J(TEST_DIR, "test_theo_file.parquet")
    for p in (info_p, test_p, J(PROC, "keep_mask.npy")):
        if not os.path.exists(p):
            raise Dung("không thấy " + p)
    info = doc_json(info_p)
    if sha_file(test_p) != info["test_parquet_sha256"]:
        raise Dung("test_theo_file.parquet khác mã băm lúc rút test cuối")
    pool = {n: J(TEST_DIR, n) for n in info["pool_files_sha256"]}
    for n, p in pool.items():
        if not os.path.exists(p) or sha_file(p) != info["pool_files_sha256"][n]:
            raise Dung(f"{n} bị thiếu hoặc đã đổi kể từ lúc rút test cuối")
    print("Đầu vào (file khóa, train/val mới, danh sách tệp giữ lại, kho ứng viên, test cuối): KHỚP mã băm đã ghi")

    # ---- 2. Kho ứng viên và tệp nguồn của từng lớp
    pp, pc = np.load(pool["pool_positions.npy"]), np.load(pool["pool_category.npy"])
    ph, pfc = np.load(pool["pool_hash38.npy"]), np.load(pool["pool_file_code.npy"])
    fnames = doc_json(pool["pool_files_info.json"])["file_names_by_code"]
    pinfo, held = doc_json(vao["pool_info.json"]), doc_json(vao["held_out_files.json"])
    if not (len(pp) == len(pc) == len(ph) == len(pfc)):
        raise Dung("các mảng pool_*.npy không cùng độ dài")
    name2code = {n: i for i, n in enumerate(fnames)}
    nguon = {c: sorted(held["reserve_files"].get(c, [])) for c in LOP_DE if c != "Benign"}
    nguon["Benign"] = sorted(held["test_files"].get("Benign", []))
    if len(nguon["Benign"]) != 1:
        raise Dung(f"lớp Benign có {len(nguon['Benign'])} tệp test, mong đợi đúng 1")
    for c in LOP_DE:
        if not nguon[c]:
            raise Dung(f"lớp {c} không có tệp nguồn")
        lost = [f for f in nguon[c] if f not in name2code]
        if lost:
            raise Dung(f"{len(lost)} tệp nguồn của lớp {c} không có trong pool_files_info.json")
    ma_tep = {c: np.array(sorted(name2code[f] for f in nguon[c])) for c in LOP_DE}
    for c in LOP_DE:
        if (pc[np.isin(pfc, ma_tep[c])] != CODE[c]).any():
            raise Dung(f"tệp nguồn của lớp {c} có ứng viên mang lớp khác")
    print(f"Kho ứng viên: {len(pp):,} dòng | tệp nguồn: " + ", ".join(f"{c} {len(nguon[c])}" for c in LOP_DE))

    # ---- 3. Tên cột của dữ liệu gốc (chỉ đọc phần mô tả, chưa đọc dòng nào)
    raw = next((p for p in RAW_CANDIDATES if p and os.path.exists(p)), None)
    if raw is None:
        raise Dung("không thấy file dữ liệu gốc ở: " + " | ".join(p for p in RAW_CANDIDATES if p))
    pf = pq.ParquetFile(raw)
    N = pf.metadata.num_rows
    if N != int(pinfo["raw_rows"]):
        raise Dung(f"file gốc có {N:,} dòng, pool_info.json ghi {int(pinfo['raw_rows']):,}")
    cols = [c for c in pf.schema_arrow.names if c not in DROP]
    FEATURES = [c for c in cols if c not in META]
    if len(FEATURES) != int(info["n_features_38"]) or any(c not in FEATURES for c in FEATS18):
        raise Dung("cột của dữ liệu gốc khác lúc rút test cuối")

    def h38(df):
        return pd.util.hash_pandas_object(to32(df[FEATURES]), index=False).to_numpy()

    def h18(df):
        return pd.util.hash_pandas_object(df[FEATS18].astype("float32"), index=False).to_numpy()

    # ---- 4. Mã băm train/val mới, vị trí dòng của test cuối và của train/val cũ
    tr = pd.read_parquet(vao["train.parquet"], columns=FEATURES)
    va = pd.read_parquet(vao["val.parquet"], columns=FEATURES)
    trv38 = np.unique(np.concatenate([h38(tr), h38(va)]))
    h18_tr, h18_va = np.unique(h18(tr)), np.unique(h18(va))
    print(f"Đã băm train mới {len(tr):,} dòng và val mới {len(va):,} dòng")
    del tr, va
    test_pos = pd.read_parquet(test_p, columns=["src_row"])["src_row"].to_numpy(dtype=np.int64)   # chỉ đọc VỊ TRÍ dòng
    if len(test_pos) != int(info["rows_total"]):
        raise Dung("số dòng test cuối khác test_theo_file_info.json")
    old_rows = np.concatenate([pd.read_parquet(J(PROC, s + "_with_source.parquet"), columns=["src_row"])["src_row"]
                               .to_numpy(dtype=np.int64) for s in ("train", "val")])

    # ---- 5. Chọn dòng: mỗi lớp một hạt giống riêng = HAT_GIONG_RUT + chỉ số lớp trong CATS
    can = SO_DE * DONG_MOI_LOP
    chon, st = [], {}
    for c in LOP_DE:
        k = CODE[c]
        m = (pc == k) & np.isin(pfc, ma_tep[c])
        s = {"tep_nguon": len(nguon[c]), "ung_vien": int(m.sum())}
        if c == "Benign":
            da = m & np.isin(pp, test_pos)
            if int(da.sum()) != int(info["per_class"]["Benign"]["drawn"]):
                raise Dung(f"tìm thấy {int(da.sum()):,} dòng Benign của test cuối, test_theo_file_info.json ghi "
                           f"{int(info['per_class']['Benign']['drawn']):,}")
            m &= ~da
            s["da_dung_cho_test_cuoi"] = int(da.sum())
        idx = np.flatnonzero(m)
        same = np.isin(ph[idx], trv38)
        idx = idx[~same]
        s.update({"trung_vector38_train_val_moi": int(same.sum()), "du_dieu_kien": int(len(idx)), "rut": can})
        if len(idx) < can:
            raise Dung(f"lớp {c} chỉ có {len(idx):,} dòng đủ điều kiện, cần {can:,}")
        chon.append(np.sort(np.random.RandomState(HAT_GIONG_RUT + k).choice(idx, size=can, replace=False)))
        st[c] = s
    sel = np.concatenate(chon)
    sel = sel[np.argsort(pp[sel], kind="stable")]
    sel_pos = pp[sel]

    # ---- 6. Kiểm tra dòng đã chọn (chỉ dùng vị trí và mã băm, không đọc nội dung)
    keep = np.load(J(PROC, "keep_mask.npy"))
    test_h = ph[np.isin(pp, test_pos)]
    kt = {"vi_tri_khong_lap": bool(np.unique(sel_pos).size == sel_pos.size),
          "deu_la_dong_da_lam_sach": bool(len(keep) == N and keep[sel_pos].all()),
          "khong_trung_dong_test_cuoi": not bool(np.isin(sel_pos, test_pos).any()),
          "khong_thuoc_train_val_cu": not bool(np.isin(sel_pos, old_rows).any()),
          "khong_trung_vector38_train_val_moi": not bool(np.isin(ph[sel], trv38).any()),
          "khong_trung_vector38_test_cuoi": not bool(np.isin(ph[sel], test_h).any()),
          "vector38_khong_lap": bool(np.unique(ph[sel]).size == sel.size),
          "dung_tep_nguon_tung_lop": all(bool(np.isin(pfc[sel][pc[sel] == CODE[c]], ma_tep[c]).all()) for c in LOP_DE)}
    del keep, old_rows
    sai = [k for k, v in kt.items() if not v]
    if sai:
        raise Dung("kiểm tra dòng đã chọn KHÔNG đạt: " + ", ".join(sai))

    print(f"\n{'lớp':8s}{'tệp':>5s}{'ứng viên':>12s}{'đã dùng test':>14s}{'trùng tr/va':>13s}{'đủ điều kiện':>14s}{'rút':>10s}")
    for c in LOP_DE:
        s = st[c]
        print(f"{c:8s}{s['tep_nguon']:>5d}{s['ung_vien']:>12,}{s.get('da_dung_cho_test_cuoi', 0):>14,}"
              f"{s['trung_vector38_train_val_moi']:>13,}{s['du_dieu_kien']:>14,}{s['rut']:>10,}")
    print("Kiểm tra dòng đã chọn: không lặp, đều là dòng đã làm sạch, không trùng test cuối, không thuộc train/val cũ,")
    print("không trùng vector 38 đặc trưng với train/val mới và test cuối, đúng tệp nguồn của từng lớp: ĐẠT")
    if a.chay_thu:
        print(f"\nCHẠY THỬ ĐẠT sau {time.time() - t0:,.0f}s. CHƯA quét dữ liệu gốc, CHƯA ghi file nào.")
        print("Bước tiếp: gửi thầy 3 mã nguồn ở trên, rồi mới chạy thật:")
        print(f"  python {J(HERE, 'dung_kho_that.py')}")
        return

    # ---- 7. Một lượt qua dữ liệu gốc: lấy đúng các dòng đã chọn
    if os.path.exists(TAM):
        print("Lần dựng trước dừng giữa chừng: xóa phần dở dang và dựng lại từ đầu (cùng hạt giống nên ra cùng kết quả).")
        shutil.rmtree(TAM)
    print(f"\nĐã chọn {len(sel_pos):,} dòng. Bắt đầu đọc lại các dòng này từ dữ liệu gốc...", flush=True)
    pieces, pos, got, t1 = [], 0, 0, time.time()
    for i, batch in enumerate(pf.iter_batches(batch_size=BATCH, columns=cols + ["source_file"])):
        df = batch.to_pandas()
        n = len(df)
        lo, hi = np.searchsorted(sel_pos, pos, "left"), np.searchsorted(sel_pos, pos + n, "left")
        if hi > lo:
            pieces.append(df.iloc[sel_pos[lo:hi] - pos].reset_index(drop=True))
            got += hi - lo
        pos += n
        if i % 10 == 0:
            print(f"  đã đọc {pos:,} dòng | lấy được {got:,}/{len(sel_pos):,} | {time.time() - t1:,.0f}s", flush=True)
        if got == len(sel_pos):
            break
    if got != len(sel_pos):
        raise Dung(f"chỉ lấy được {got:,}/{len(sel_pos):,} dòng")
    F = pd.concat(pieces, ignore_index=True)
    del pieces

    # ---- 8. Dòng đọc lại phải KHỚP TỪNG DÒNG với kho ứng viên
    code = F["category"].map(CODE)
    if code.isna().any() or not (code.to_numpy(dtype=np.int8) == pc[sel]).all():
        raise Dung("lớp của dòng đọc lại không khớp pool_category.npy")
    F38 = to32(F[FEATURES])
    h = pd.util.hash_pandas_object(F38, index=False).to_numpy()
    if not (h == ph[sel]).all():
        raise Dung("mã băm 38 đặc trưng của dòng đọc lại không khớp pool_hash38.npy")
    src = F["source_file"].astype(str).to_numpy()
    if not (src == np.array(fnames, dtype=object)[pfc[sel]].astype(str)).all():
        raise Dung("tên tệp nguồn của dòng đọc lại không khớp pool_file_code.npy")
    kt["doc_lai_khop_kho_ung_vien"] = True
    print(f"KIỂM CHỨNG ĐẠT: {len(F):,} dòng đọc lại khớp lớp, mã băm 38 đặc trưng và tệp nguồn với kho ứng viên")

    t18 = h18(F38)
    out = F38[FEATS18].copy()
    out["category"] = F["category"].to_numpy()
    out["label"] = F["label"].to_numpy()
    out["source_file"] = src
    out["src_row"] = sel_pos
    out["hash38"] = h
    out["seen18_train"] = np.isin(t18, h18_tr)
    out["seen18_val"] = np.isin(t18, h18_va)
    del F, F38

    # ---- 9. Chia đề như kho diễn tập
    rng = np.random.default_rng(HAT_GIONG_CHIA)
    parts = [[] for _ in range(SO_DE)]
    for c in LOP_DE:
        s = out[out["category"] == c]
        s = s.iloc[rng.permutation(len(s))].copy()
        s["_k"] = rng.random(len(s))
        s = s.sort_values(["source_file", "_k"], kind="mergesort").drop(columns="_k")
        g = np.arange(len(s)) % SO_DE
        for d in range(SO_DE):
            parts[d].append(s[g == d])
        m = out["category"] == c
        vc = out.loc[m, "source_file"].value_counts()
        st[c].update({"tep_da_rut": {str(x): int(y) for x, y in vc.items()}, "so_tep_da_rut": int(len(vc)),
                      "tep_lon_nhat_pct": round(float(vc.iloc[0] / m.sum() * 100), 2),
                      "seen18_train_pct": round(float(out.loc[m, "seen18_train"].mean() * 100), 2),
                      "seen18_train_or_val_pct": round(float((out.loc[m, "seen18_train"] | out.loc[m, "seen18_val"])
                                                             .mean() * 100), 2)})
    os.makedirs(J(TAM, "de"))
    ds = []
    print()
    for d in range(SO_DE):
        ten = f"de_{d + 1:03d}"
        p = pd.concat(parts[d]).sort_values("src_row").reset_index(drop=True)
        tep = J(TAM, "de", ten + ".parquet")
        p.to_parquet(tep, index=False)
        ds.append({"ten": ten, "tep": "de/" + ten + ".parquet", "sha256": sha_file(tep), "so_dong": int(len(p)),
                   "theo_lop": {c: int((p["category"] == c).sum()) for c in LOP_DE},
                   "so_tep_nguon": int(p["source_file"].nunique())})
        print(f"  {ten}: {len(p):,} dòng, {p['source_file'].nunique()} tệp nguồn")

    bk = {"kho": "that",
          "loai": "THẬT (thực nghiệm mới sau test cuối 10/11): DDoS, DoS, Mirai từ 30 tệp dự phòng; Benign từ các dòng chưa "
                  "dùng của tệp Benign đã giữ cho test (cùng tệp với test cuối, khác dòng)",
          "nguon": raw, "nguon_so_dong": int(N), "khoa_cau_hinh_sha256": khoa["lock_sha"],
          "test_cuoi_sha256": info["test_parquet_sha256"], "pool_files_sha256": info["pool_files_sha256"],
          "tep_nguon": nguon, "lop": LOP_DE, "so_de": SO_DE, "dong_moi_lop": DONG_MOI_LOP,
          "hat_giong_rut": HAT_GIONG_RUT, "hat_giong_chia": HAT_GIONG_CHIA,
          "cach_rut": "như rut_test_theo_file.py: dòng ứng viên của các tệp nguồn (Benign bỏ thêm các dòng test cuối đã rút), "
                      "bỏ dòng trùng vector 38 đặc trưng với train/val mới, mỗi lớp "
                      "RandomState(hat_giong_rut + chỉ số lớp trong CATS).choice không lặp",
          "cach_chia": "mỗi lớp: hoán vị ngẫu nhiên bằng default_rng(hat_giong_chia), xếp theo tệp nguồn rồi chia lần lượt "
                       "cho các đề (đều theo tệp)",
          "cot_trong_de": list(out.columns), "theo_lop": st, "kiem_tra": kt, "vi_tri_sha256": sha_arr(sel_pos.astype("<i8")),
          "ma_nguon_sha256": ma_nguon, "moi_truong": moi_truong(), "luc": bay_gio(), "giay_dung": round(time.time() - t0, 1),
          "de": ds}
    ghi_json(J(TAM, "bang_ke.json"), bk)
    os.rename(TAM, KHO)
    ma_bk = sha_file(J(KHO, "bang_ke.json"))
    ghi_su_dung(f"XONG dựng kho thật: {SO_DE} đề, mã bảng kê {ma_bk}")
    print(f"\nĐÃ DỰNG KHO THẬT: {SO_DE} đề x {len(LOP_DE)} lớp x {DONG_MOI_LOP:,} dòng, sau {time.time() - t0:,.0f}s")
    for c in LOP_DE:
        print(f"  {c:7s}: rút từ {st[c]['so_tep_da_rut']} tệp, tệp lớn nhất chiếm {st[c]['tep_lon_nhat_pct']:.1f}%")
    print("MÃ BẢNG KÊ (SHA-256 của bang_ke.json):", ma_bk)
    print("KHÔNG mở các tệp đề trước buổi thi. Bước tiếp:")
    print(f"  python {J(HERE, 'phong_thi.py')} niem-phong --kho that")


if __name__ == "__main__":
    try:
        main()
    except Dung as e:
        print("\nDỪNG:", e)
        if "--chay-thu" not in sys.argv:
            try:
                ghi_su_dung("DỪNG: " + str(e))
            except Exception:
                pass
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nĐã dừng giữa chừng. Chưa có kho thật. Chạy lại đúng lệnh vừa rồi: phần dở dang được dựng lại từ đầu, "
              "cùng hạt giống nên ra cùng kết quả.")
        sys.exit(1)
