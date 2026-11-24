# -*- coding: utf-8 -*-
r"""KIỂM TRA ĐỘC LẬP PHÒNG THI WEB. Viết riêng, KHÔNG gọi mã của module phong_thi_kin; phần chính chỉ cần thư viện
chuẩn của Python.

Cách chạy:
  python kiem_tra_phong_thi_web.py <thư mục>                  thư mục có nhat_ky.jsonl, niem_phong.json, bang_ke.json,
                                                              phong.json (ví dụ tải từ kho GitHub sổ công khai)
  python kiem_tra_phong_thi_web.py --url https://<demo>/exam  tải thẳng từ API của phòng thi
  thêm  --ma-dau-so <mã>   mã đầu sổ đã lưu từ trước (giấy chứng nhận có ghi): phải còn nằm trong sổ (chống cắt đuôi)
  thêm  --cham-lai --mo-hinh <tệp .joblib>   chấm lại các đề đã bốc bằng mô hình (cần pandas, scikit-learn, joblib)

Kiểm: (1) móc xích sổ; (2) dòng khởi tạo khớp niêm phong, bảng kê, phong.json; (3) từng lượt bốc: SHA-256(r) = c,
c ghi trước chuỗi t, hạt giống và chỉ số tính lại ra đúng đề, đề chưa từng bốc; (4) từng kết quả: mã mô hình khớp
niêm phong, mọi chỉ số tính lại từ ma trận nhầm lẫn khớp; (5) nếu có tệp: mã tệp dự đoán, mã đề đã bốc, ma trận nhầm
lẫn tính lại từ tệp; (6) tùy chọn: chấm lại bằng mô hình.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sys
import urllib.request

KHONG = "0" * 64
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DAT, SAI, LUU_Y = "ĐẠT", "SAI", "LƯU Ý"
DUNG_SAI = 2e-6


def sha(b):
    return hashlib.sha256(b).hexdigest()


def json_chuan(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class KetQua:
    def __init__(self):
        self.dong = []

    def them(self, muc, kq, chi_tiet=""):
        self.dong.append((muc, kq, chi_tiet))

    def dem(self, kq):
        return sum(1 for x in self.dong if x[1] == kq)


def doc_so(b, kq):
    """Móc xích: mỗi dòng có 'truoc' = SHA-256 các byte của dòng trước."""
    if b.startswith(b"\xef\xbb\xbf"):
        kq.them("Sổ: định dạng", SAI, "có BOM ở đầu tệp")
        return None, None
    if b and not b.endswith(b"\n"):
        kq.them("Sổ: định dạng", SAI, "dòng cuối chưa có ký tự xuống dòng (ghi dở hoặc bị cắt)")
        return None, None
    dong, ma, truoc = [], [], KHONG
    for so, x in enumerate(b.split(b"\n")[:-1] if b else [], 1):
        x = x.rstrip(b"\r")
        try:
            e = json.loads(x.decode("utf-8"))
        except Exception:
            kq.them("Sổ: móc xích", SAI, f"dòng {so} không phải JSON")
            return None, None
        if e.get("i") != so or e.get("truoc") != truoc:
            kq.them("Sổ: móc xích", SAI, f"đứt ở dòng {so}: số thứ tự hoặc mã dòng trước không khớp")
            return None, None
        m = sha(x)
        dong.append(e)
        ma.append(m)
        truoc = m
    kq.them("Sổ: móc xích", DAT, f"{len(dong)} dòng, mã đầu sổ {truoc}")
    return dong, ma


TEN_MA = {"c": "mã cam kết c", "r": "số bí mật r", "hat_giong": "hạt giống", "ma_niem_phong": "mã niêm phong",
          "bang_ke_sha256": "mã bảng kê kho đề", "phong_sha256": "mã tệp phong.json",
          "doi_chieu_train_sha256": "mã tệp đối chiếu train", "du_lieu_sha256": "mã băm tệp dữ liệu đã nộp",
          "du_doan_sha256": "mã băm tệp dự đoán", "de_sha256": "mã băm tệp đề", "sha256": "mã băm mô hình"}
HUONG_DAN_DAU_SO = ("Mã đầu sổ là mã của một dòng sổ (64 ký tự): lấy ở 'Mã đầu sổ hiện tại' (thẻ Sổ công khai) "
                    "hoặc 'Mã đầu sổ lúc cấp giấy' trong giấy chứng nhận.")


def cac_ma_khac_trong_so(dong):
    """Các mã 64 ký tự hex ghi TRONG nội dung sổ (mã cam kết, r, hạt giống, mã tệp...), kèm chỗ ghi.
    Chỉ để nhận ra khi người dùng dán nhầm loại mã vào ô mã đầu sổ."""
    out = {}

    def di(o, i, loai, ma_thi, khoa=None):
        if isinstance(o, dict):
            mt = o.get("ma_thi", ma_thi)
            for k, v in o.items():
                di(v, i, loai, mt, k)
        elif isinstance(o, list):
            for v in o:
                di(v, i, loai, ma_thi, khoa)
        elif isinstance(o, str) and HEX64.match(o) and o not in out:
            out[o] = (TEN_MA.get(khoa, f"mã '{khoa}'") + (f" của lần thi {ma_thi}" if ma_thi else "")
                      + f" (ghi ở dòng {i}, loại {loai})")

    for e in dong:
        di(e.get("noi_dung"), e.get("i"), e.get("loai"), None)
    return out


def kiem_ma_dau_so(kq, nhap, dong, ma):
    """Mã đầu sổ người dùng giữ từ trước phải còn là mã của một dòng trong sổ (chống cắt đuôi / thay sổ).
    Dán nhầm loại mã (vd mã cam kết c) hoặc dán thiếu ký tự thì báo LƯU Ý và chỉ cách lấy đúng mã, không kết luận sổ hỏng."""
    m = re.sub(r"[\s.…]", "", str(nhap)).lower()
    muc = "Mã đầu sổ đã lưu"
    if m in ma:
        kq.them(muc, DAT, f"có trong sổ ở dòng {ma.index(m) + 1}")
        return
    khac = cac_ma_khac_trong_so(dong)
    if m in khac:
        kq.them(muc, LUU_Y, f"mã bạn nhập là {khac[m]}, không phải mã đầu sổ, nên chưa kiểm được chống cắt đuôi. "
                + HUONG_DAN_DAU_SO)
        return
    if m == KHONG:
        kq.them(muc, LUU_Y, "mã toàn số 0 là 'mã dòng trước' của dòng 1, không phải mã đầu sổ. " + HUONG_DAN_DAU_SO)
        return
    if re.fullmatch(r"[0-9a-f]{8,63}", m):
        khop = [i for i, x in enumerate(ma, 1) if x.startswith(m)]
        if len(khop) == 1 and len(m) >= 16:
            kq.them(muc, DAT, f"{len(m)} ký tự đầu khớp mã dòng {khop[0]} (dán đủ 64 ký tự thì chắc chắn tuyệt đối)")
            return
        if khop:
            kq.them(muc, LUU_Y, f"chỉ có {len(m)} ký tự, khớp phần đầu mã dòng {', '.join(map(str, khop))}; "
                    "dán ít nhất 16 ký tự, tốt nhất đủ 64, để kiểm chắc chắn")
            return
    if not HEX64.match(m):
        kq.them(muc, LUU_Y, f"'{str(nhap).strip()[:20]}' không phải mã SHA-256 (cần 64 ký tự 0-9, a-f), nên chưa kiểm. "
                + HUONG_DAN_DAU_SO)
        return
    kq.them(muc, SAI, "không có trong sổ này: sổ đã bị cắt hoặc thay, hoặc mã này thuộc một sổ khác "
            "(ví dụ sổ thử trên máy khác)")


def tinh_lai(mt, lop_mh, lop_lanh, cap):
    """Mọi chỉ số từ ma trận nhầm lẫn {nhãn thật: {nhãn đoán: số dòng}}, viết lại độc lập."""
    lops = [c for c in lop_mh if c in mt and sum(mt[c].values()) > 0]
    n = sum(sum(r.values()) for r in mt.values())
    out, f1s = {"so_dong": n, "lop": lops, "theo_lop": {}}, []
    for c in lops:
        n_that = sum(mt[c].values())
        tp = mt[c].get(c, 0)
        n_doan = sum(r.get(c, 0) for r in mt.values())
        rec = tp / n_that
        pre = tp / n_doan if n_doan else 0.0
        f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
        f1s.append(f1)
        out["theo_lop"][c] = {"n": n_that, "recall": rec, "precision": pre, "f1": f1}
    out["macro_f1"] = sum(f1s) / len(f1s) if f1s else None
    out["accuracy"] = sum(mt[c].get(c, 0) for c in lops) / n if n else None
    out["doan_ra_lop_ngoai_de"] = sum(v for r in mt.values() for k, v in r.items() if k not in lops) / n if n else None
    if lop_lanh in lops:
        nb = sum(mt[lop_lanh].values())
        out["bao_dong_gia"] = (nb - mt[lop_lanh].get(lop_lanh, 0)) / nb
    tc = [c for c in lops if c != lop_lanh]
    if tc:
        nt = sum(sum(mt[c].values()) for c in tc)
        out["ty_le_phat_hien"] = sum(sum(mt[c].values()) - mt[c].get(lop_lanh, 0) for c in tc) / nt
    nc = {f"{a}->{b}": mt[a].get(b, 0) / sum(mt[a].values()) for a, b in cap if a in lops}
    if nc:
        out["nham_cap"] = nc
    return out


def so_chi_so(cs, lop_mh, lop_lanh, cap):
    """Trả về danh sách chỗ lệch giữa chỉ số ghi trong sổ và chỉ số tính lại từ ma trận."""
    t = tinh_lai(cs.get("ma_tran_nham") or {}, lop_mh, lop_lanh, cap)
    lech = []
    if t["so_dong"] != cs.get("so_dong"):
        lech.append(f"số dòng {cs.get('so_dong')} ≠ tổng ma trận {t['so_dong']}")
    if t["lop"] != cs.get("lop"):
        lech.append("danh sách lớp")
    for k in ("macro_f1", "accuracy", "doan_ra_lop_ngoai_de", "bao_dong_gia", "ty_le_phat_hien"):
        a, b = cs.get(k), t.get(k)
        if (a is None) != (b is None) or (a is not None and abs(a - b) > DUNG_SAI):
            lech.append(k)
    for c, v in t["theo_lop"].items():
        g = (cs.get("theo_lop") or {}).get(c) or {}
        if g.get("n") != v["n"] or any(abs((g.get(k) if g.get(k) is not None else -9) - v[k]) > DUNG_SAI
                                       for k in ("recall", "precision", "f1")):
            lech.append(f"lớp {c}")
    for k, v in (t.get("nham_cap") or {}).items():
        if abs((cs.get("nham_cap") or {}).get(k, -9) - v) > DUNG_SAI:
            lech.append(k)
    if set((cs.get("nham_cap") or {})) != set(t.get("nham_cap") or {}):
        lech.append("nham_cap")
    return lech, t


def ma_tran_tu_tep(nhan, doan):
    mt = {}
    for a, b in zip(nhan, doan):
        r = mt.setdefault(a, {})
        r[b] = r.get(b, 0) + 1
    return mt


def doc_csv_gz(b, cot):
    """Đọc một cột của CSV (có thể nén gzip) bằng thư viện chuẩn."""
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    r = csv.reader(io.StringIO(b.decode("utf-8-sig")))
    dau = next(r)
    i = dau.index(cot)
    return [x[i] for x in r if x]


def kiem_tra(so_b, np_b, bk_b=None, phong_b=None, lay_tep=None, ma_dau_so=None):
    """so_b, np_b, bk_b, phong_b: bytes của sổ, niem_phong.json, bang_ke.json, phong.json.
    lay_tep(ten) -> bytes|None để lấy tệp phụ: 'du_doan/<mã>__<mô hình>.csv.gz', 'de_da_boc/<tệp đề>'."""
    kq = KetQua()
    dong, ma = doc_so(so_b, kq)
    if dong is None:
        return kq
    if not dong:
        kq.them("Sổ: khởi tạo", SAI, "sổ rỗng")
        return kq
    ma_np = sha(np_b)
    npj = json.loads(np_b.decode("utf-8"))
    g = dong[0]
    gnd = g.get("noi_dung") or {}
    if g.get("loai") != "khoi_tao" or gnd.get("ma_niem_phong") != ma_np:
        kq.them("Khởi tạo: mã niêm phong", SAI, f"dòng 1 ghi {gnd.get('ma_niem_phong')}, SHA-256(niem_phong.json) = {ma_np}")
        return kq
    kq.them("Khởi tạo: mã niêm phong", DAT, ma_np)
    if gnd.get("mo_hinh") != npj.get("mo_hinh") or gnd.get("phong_sha256") != npj.get("phong_sha256"):
        kq.them("Khởi tạo: mô hình, cấu hình", SAI, "dòng khởi tạo khác niêm phong")
    else:
        kq.them("Khởi tạo: mô hình, cấu hình", DAT, ", ".join(f"{m['ten']} {m['sha256'][:12]}…" for m in npj["mo_hinh"]))
    ph = {}
    if phong_b is not None:
        if sha(phong_b) != npj.get("phong_sha256"):
            kq.them("Cấu hình phong.json", SAI, "SHA-256 khác mã trong niêm phong")
        else:
            kq.them("Cấu hình phong.json", DAT, "khớp niêm phong")
            ph = json.loads(phong_b.decode("utf-8"))
    else:
        ph = npj.get("phong") or {}
        kq.them("Cấu hình phong.json", LUU_Y, "không có tệp phong.json; dùng bản chép trong niêm phong")
    lop_mh = ph.get("lop") or []
    lop_lanh = ph.get("lop_lanh", "Benign")
    cap = [tuple(x) for x in ph.get("cap_nham", [])]
    cot_nhan = ph.get("cot_nhan", "category")
    sha_mh = {m["ten"]: m["sha256"] for m in npj["mo_hinh"]}
    de_bk, bk_sha = {}, npj.get("bang_ke_sha256")
    if bk_sha:
        if bk_b is None:
            kq.them("Bảng kê kho đề", SAI, "thiếu bang_ke.json")
            return kq
        if sha(bk_b) != bk_sha or gnd.get("bang_ke_sha256") != bk_sha:
            kq.them("Bảng kê kho đề", SAI, "SHA-256 khác mã trong niêm phong hoặc dòng khởi tạo")
            return kq
        de_bk = {d["ten"]: d for d in json.loads(bk_b.decode("utf-8"))["de"]}
        kq.them("Bảng kê kho đề", DAT, f"{len(de_bk)} đề, mã {bk_sha[:16]}…")
    thi, da_boc, lan_cuoi, nop_cuoi = {}, [], 0, 0
    loi_luot = []
    so_luot = {"boc": 0, "huy": 0, "nop": 0, "ket_qua": 0}
    for e, m in zip(dong[1:], ma[1:]):
        loai, nd, i = e.get("loai"), e.get("noi_dung") or {}, e.get("i")
        mt = nd.get("ma_thi")
        x = thi.get(mt)
        try:
            if loai == "cam_ket":
                assert nd["lan"] == lan_cuoi + 1 and mt == f"B{nd['lan']:04d}", f"dòng {i}: số lượt bốc không liên tiếp"
                assert HEX64.match(nd["c"] or ""), f"dòng {i}: mã cam kết không phải 64 ký tự hex"
                lan_cuoi = nd["lan"]
                thi[mt] = {"loai": "boc", "cam_ket": nd}
            elif loai == "nhan_so":
                assert x and x["loai"] == "boc" and set(x) == {"loai", "cam_ket"}, f"dòng {i}: nhận chuỗi sai trình tự"
                assert 4 <= len(nd["t"]) <= 200, f"dòng {i}: chuỗi dài bất thường"
                x["nhan_so"] = nd
            elif loai == "boc_de":
                assert x and "nhan_so" in x and "boc_de" not in x and "huy" not in x, f"dòng {i}: bốc đề sai trình tự"
                ck = x["cam_ket"]
                assert sha(nd["r"].encode("utf-8")) == ck["c"], f"{mt}: SHA-256(r) khác mã cam kết"
                con = sorted(set(de_bk) - set(da_boc))
                assert nd["de_con_lai"] == len(con), f"{mt}: số đề còn lại sai"
                hg = sha(json_chuan({"bang_ke": bk_sha, "lan": ck["lan"], "niem_phong": ma_np, "r": nd["r"],
                                     "t": x["nhan_so"]["t"]}))
                assert hg == nd["hat_giong"], f"{mt}: hạt giống tính lại khác"
                assert int(hg, 16) % len(con) == nd["chi_so"] and con[nd["chi_so"]] == nd["de"], f"{mt}: đề tính lại khác"
                assert de_bk[nd["de"]]["sha256"] == nd["de_sha256"], f"{mt}: mã đề khác bảng kê"
                da_boc.append(nd["de"])
                x["boc_de"] = nd
                so_luot["boc"] += 1
            elif loai == "huy":
                assert x and x["loai"] == "boc" and "boc_de" not in x and "huy" not in x, f"dòng {i}: hủy sai trình tự"
                if nd.get("r") is not None:
                    assert sha(nd["r"].encode("utf-8")) == x["cam_ket"]["c"], f"{mt}: số bí mật công bố khi hủy khác cam kết"
                else:
                    loi_luot.append((f"{mt}: hủy không công bố số bí mật", LUU_Y, nd.get("ly_do", "")))
                x["huy"] = nd
                so_luot["huy"] += 1
            elif loai == "nop_de":
                assert mt == f"N{nop_cuoi + 1:04d}", f"dòng {i}: số lần nộp không liên tiếp"
                assert HEX64.match(nd["du_lieu_sha256"]), f"dòng {i}: mã dữ liệu sai dạng"
                nop_cuoi += 1
                thi[mt] = {"loai": "nop", "nop_de": nd}
                so_luot["nop"] += 1
            elif loai == "ket_qua":
                assert x and "ket_qua" not in x and "huy" not in x, f"dòng {i}: kết quả sai trình tự"
                if x["loai"] == "boc":
                    assert "boc_de" in x and nd.get("de") == x["boc_de"]["de"], f"{mt}: kết quả không khớp đề đã bốc"
                    tl = de_bk[nd["de"]].get("theo_lop")
                else:
                    tl = x["nop_de"].get("theo_lop")
                for ten, v in nd["theo_mo_hinh"].items():
                    assert sha_mh.get(ten) == v["sha256"], f"{mt}: mô hình {ten} khác mã niêm phong"
                    lech, t = so_chi_so(v["chi_so"], lop_mh, lop_lanh, cap)
                    assert not lech, f"{mt} {ten}: chỉ số không khớp ma trận ({', '.join(lech)})"
                    if tl:
                        assert {c: v2["n"] for c, v2 in t["theo_lop"].items()} == {c: k for c, k in tl.items() if k}, \
                            f"{mt} {ten}: số dòng theo lớp khác {'bảng kê' if x['loai'] == 'boc' else 'dòng nộp đề'}"
                x["ket_qua"] = nd
                x["ma_ket_qua"] = m
                so_luot["ket_qua"] += 1
            elif loai == "loi":
                assert x, f"dòng {i}: lỗi của lần thi không có"
                loi_luot.append((f"{mt}: có dòng báo lỗi", LUU_Y, nd.get("loi", "")))
            elif loai == "khoi_tao":
                raise AssertionError(f"dòng {i}: khởi tạo lần hai")
            else:
                loi_luot.append((f"dòng {i}: loại '{loai}' lạ", LUU_Y, ""))
        except (AssertionError, KeyError, TypeError, ValueError) as ex:
            loi_luot.append((f"Lần thi {mt or '?'}", SAI, str(ex) or type(ex).__name__))
    for muc, k, ct in loi_luot:
        kq.them(muc, k, ct)
    if not any(k == SAI for _, k, _ in loi_luot):
        kq.them("Trình tự và tính lại từng lần thi", DAT,
                f"{so_luot['boc']} lượt bốc, {so_luot['huy']} lượt hủy, {so_luot['nop']} lần nộp, "
                f"{so_luot['ket_qua']} kết quả; mọi hạt giống, đề, chỉ số tính lại đều khớp")
    cho = [mt for mt, x in thi.items() if x["loai"] == "boc" and set(x) == {"loai", "cam_ket"}]
    if cho:
        kq.them("Lượt bốc đang chờ chuỗi", LUU_Y, ", ".join(cho) + " (chưa bốc, chưa mở số bí mật)")
    if lay_tep is not None:
        so_tep, thieu, sai_tep = 0, 0, []
        for mt, x in thi.items():
            if "ket_qua" not in x:
                continue
            nhan = None
            if x["loai"] == "boc":
                d = de_bk[x["boc_de"]["de"]]
                b = lay_tep("de_da_boc/" + os.path.basename(d["tep"]))
                if b is None:
                    thieu += 1
                elif sha(b) != d["sha256"]:
                    sai_tep.append(f"{mt}: tệp đề khác bảng kê")
                else:
                    nhan = doc_csv_gz(b, cot_nhan)
            for ten, v in x["ket_qua"]["theo_mo_hinh"].items():
                b = lay_tep(f"du_doan/{mt}__{ten}.csv.gz")
                if b is None:
                    thieu += 1
                    continue
                b = gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
                if sha(b) != v["du_doan_sha256"]:
                    sai_tep.append(f"{mt} {ten}: tệp dự đoán khác mã trong sổ")
                    continue
                so_tep += 1
                if nhan is not None:
                    doan = doc_csv_gz(b, "du_doan")
                    if ma_tran_tu_tep(nhan, doan) != v["chi_so"]["ma_tran_nham"]:
                        sai_tep.append(f"{mt} {ten}: ma trận tính lại từ tệp đề + tệp dự đoán khác sổ")
        if sai_tep:
            kq.them("Tệp đề và tệp dự đoán", SAI, "; ".join(sai_tep[:5]))
        elif so_tep:
            kq.them("Tệp đề và tệp dự đoán", DAT, f"{so_tep} tệp dự đoán đúng mã; ma trận tính lại từ tệp khớp sổ"
                    + (f"; {thieu} tệp không lấy được" if thieu else ""))
        elif thieu:
            kq.them("Tệp đề và tệp dự đoán", LUU_Y, f"không lấy được {thieu} tệp")
    if ma_dau_so:
        kiem_ma_dau_so(kq, ma_dau_so, dong, ma)
    kq.thi, kq.de_bk, kq.cot_nhan, kq.dac_trung = thi, de_bk, cot_nhan, ph.get("dac_trung") or []
    return kq


def cham_lai(kq, lay_tep, duong_mo_hinh, ten_mo_hinh):
    """Dự đoán lại các đề đã bốc bằng mô hình tải về (argmax predict_proba, ép float32), so với tệp dự đoán."""
    import joblib
    import numpy as np
    import pandas as pd
    m = joblib.load(duong_mo_hinh)
    lop = np.array([str(c) for c in m.classes_], dtype=object)
    dem, lech = 0, []
    for mt, x in kq.thi.items():
        if x["loai"] != "boc" or "ket_qua" not in x or ten_mo_hinh not in x["ket_qua"]["theo_mo_hinh"]:
            continue
        b = lay_tep("de_da_boc/" + os.path.basename(kq.de_bk[x["boc_de"]["de"]]["tep"]))
        d = lay_tep(f"du_doan/{mt}__{ten_mo_hinh}.csv.gz")
        if b is None or d is None:
            continue
        df = pd.read_csv(io.BytesIO(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b))
        p = lop[m.predict_proba(df[kq.dac_trung].astype("float32")).argmax(axis=1)].astype(str)
        luu = doc_csv_gz(d, "du_doan")
        dem += 1
        if list(p) != luu:
            lech.append(f"{mt}: {sum(a != b for a, b in zip(p, luu))} dòng khác")
    kq.them(f"Chấm lại bằng mô hình {ten_mo_hinh}", SAI if lech else (DAT if dem else LUU_Y),
            "; ".join(lech) if lech else (f"{dem} đề: dự đoán trùng từng dòng" if dem else "không có đề nào để chấm lại"))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Kiểm tra độc lập phòng thi web")
    ap.add_argument("thu_muc", nargs="?")
    ap.add_argument("--url")
    ap.add_argument("--ma-dau-so")
    ap.add_argument("--cham-lai", action="store_true")
    ap.add_argument("--mo-hinh")
    ap.add_argument("--ten-mo-hinh", default="HGB_B")
    a = ap.parse_args()
    if not a.thu_muc and not a.url:
        ap.error("cần <thư mục> hoặc --url")

    if a.url:
        goc = a.url.rstrip("/")

        def lay(ten):
            try:
                req = urllib.request.Request(f"{goc}/so/{ten}", headers={"User-Agent": "kiem-tra-phong-thi"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read()
            except Exception:
                return None
    else:
        def lay(ten):
            p = os.path.join(a.thu_muc, *ten.split("/"))
            if os.path.exists(p):
                with open(p, "rb") as f:
                    return f.read()
            return None
    so_b, np_b = lay("nhat_ky.jsonl"), lay("niem_phong.json")
    if so_b is None or np_b is None:
        sys.exit("DỪNG: không lấy được nhat_ky.jsonl hoặc niem_phong.json")
    kq = kiem_tra(so_b, np_b, lay("bang_ke.json"), lay("phong.json"), lay_tep=lay, ma_dau_so=a.ma_dau_so)
    if a.cham_lai:
        if not a.mo_hinh:
            sys.exit("DỪNG: --cham-lai cần --mo-hinh <tệp joblib>")
        cham_lai(kq, lay, a.mo_hinh, a.ten_mo_hinh)
    print("KIỂM TRA ĐỘC LẬP PHÒNG THI WEB (script riêng, không gọi mã của module)")
    for muc, k, ct in kq.dong:
        print(f"  [{k:5s}] {muc}" + (f": {ct}" if ct else ""))
    print(f"\nKẾT LUẬN: {kq.dem(DAT)} ĐẠT, {kq.dem(SAI)} SAI, {kq.dem(LUU_Y)} LƯU Ý")
    print("Giới hạn: script chỉ chứng minh sổ tự khớp và khớp niêm phong. Cắt bớt đuôi sổ chỉ lộ ra khi có mã đầu sổ "
          "lưu từ trước (--ma-dau-so) hoặc bản sao sổ ở nơi khác (lịch sử GitHub).")
    return 1 if kq.dem(SAI) else 0


if __name__ == "__main__":
    sys.exit(main())
