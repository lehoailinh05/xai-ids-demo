# thu_pha_dien_tap.py - THỬ PHÁ phòng thi trên BẢN SAO của kho diễn tập. Kho gốc, mã nguồn, file khóa không bị sửa.
#
#   python D:\doan\phong_thi\thu_pha_dien_tap.py
#
# Mỗi phép thử: chép kho diễn tập ra thư mục tạm D:\doan\phong_thi\thu_pha\<thời điểm>\, cố tình sửa BẢN SAO theo một
# kiểu gian lận, chạy script kiểm tra độc lập (hoặc lệnh thi) trên bản sao, ghi lại có bắt được không. Xong thì xóa bản sao.
# Trước và sau khi thử, script tính mã băm mọi file của kho gốc, mã nguồn, file khóa để chứng minh không có gì bị sửa.
# Chi tiết từng phép thử ghi vào D:\doan\phong_thi\thu_pha\ket_qua_thu_pha_<thời điểm>.txt (để đưa vào phụ lục báo cáo).
import datetime, hashlib, json, os, secrets, shutil, subprocess, sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

D = os.environ.get("DOAN_DIR", r"D:\doan")
J = os.path.join
HERE = os.path.dirname(os.path.abspath(__file__))
GOC = J(D, "phong_thi")
KHO = J(GOC, "dien_tap")
TACH = J(D, "tach_file")
KIEM_TRA = J(HERE, "kiem_tra_phong_thi.py")
MA_NGUON = ("phong_thi_loi.py", "phong_thi.py")
KHONG = "0" * 64
LUC = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
TAM = J(GOC, "thu_pha", LUC)
BAO_CAO = J(GOC, "thu_pha", f"ket_qua_thu_pha_{LUC}.txt")
VACH = "=" * 72


class Dung(Exception):
    pass


# ------------------------------------------------------------------ tiện ích
def chuan(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def ma(o):
    return hashlib.sha256(chuan(o)).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def an_toan(p):
    """Chỉ cho phép ghi bên trong thư mục tạm của lần thử phá này."""
    a, t = os.path.normcase(os.path.abspath(p)), os.path.normcase(os.path.abspath(TAM))
    if not a.startswith(t + os.sep):
        raise Dung(f"từ chối ghi ra ngoài thư mục tạm: {p}")
    return p


def doc_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def ghi_json(p, o):
    with open(an_toan(p), "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1, sort_keys=True)


def chup_goc():
    """Mã băm mọi file của kho gốc, mã nguồn và file khóa."""
    out = {}
    for thu_muc, _, tep in os.walk(KHO):
        for t in tep:
            out[J(thu_muc, t)] = sha_file(J(thu_muc, t))
    for t in MA_NGUON + ("kiem_tra_phong_thi.py",):
        out[J(HERE, t)] = sha_file(J(HERE, t))
    for t in ("config_lock.json", "config_lock.sha256.txt"):
        if os.path.exists(J(TACH, t)):
            out[J(TACH, t)] = sha_file(J(TACH, t))
    return out


def ban_sao(ten):
    dst = an_toan(J(TAM, ten))
    shutil.copytree(KHO, dst)
    return dst


# ------------------------------------------------------------------ nhật ký của bản sao
def doc_dong(k):
    """Các dòng nhật ký: [(văn bản gốc của dòng, dict)]."""
    with open(J(k, "nhat_ky.jsonl"), "rb") as f:
        van_ban = f.read().decode("utf-8")
    return [(l, json.loads(l)) for l in van_ban.splitlines(keepends=True) if l.strip()]


def cuoi_dong(l):
    return l[len(l.rstrip("\r\n")):] or "\n"


def dump(e):
    return json.dumps(e, ensure_ascii=False, sort_keys=True)     # đúng cách phong_thi_loi.py ghi nhật ký


def ghi_dong(k, dong):
    with open(an_toan(J(k, "nhat_ky.jsonl")), "wb") as f:
        f.write("".join(dong).encode("utf-8"))


def ghi_lai_ca_chuoi(k, E, eol):
    """Kẻ gian tính lại mọi mã móc xích sau khi sửa, để chuỗi trông liền mạch."""
    truoc = KHONG
    for e in E:
        e["truoc"] = truoc
        e.pop("ma", None)
        e["ma"] = ma(e)
        truoc = e["ma"]
    ghi_dong(k, [dump(e) + eol for e in E])


def tim(E, loai, lan):
    for i, e in enumerate(E):
        if e["loai"] == loai and isinstance(e["noi_dung"], dict) and e["noi_dung"].get("lan") == lan:
            return i
    raise Dung(f"không thấy bước {loai} của lần {lan}")


def niem_phong_luc(E, i):
    """Niêm phong đang hiệu lực tại dòng thứ i của nhật ký."""
    s = [e for e in E[:i] if e["loai"] == "niem_phong"]
    return s[-1]["noi_dung"]


# ------------------------------------------------------------------ chạy script kiểm tra / lệnh thi
def chay(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, env=env)
    return r.returncode, r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace")


def kiem_tra(k, *them):
    code, out = chay([sys.executable, KIEM_TRA, k, "--kiem-tep", *them])
    sai = [l.strip() for l in out.splitlines() if l.strip().startswith("[SAI]")]
    return code, out, sai


def bat(k, chu, *them):
    """Mong đợi script kiểm tra báo CÓ SAI LỆCH và có một dòng SAI chứa `chu`."""
    code, out, sai = kiem_tra(k, *them)
    ok = code == 2 and any(chu in s for s in sai)
    thuc_te = next((s for s in sai if chu in s), sai[0] if sai else f"KHÔNG bắt được (mã thoát {code})")
    return ok, thuc_te, out


# ------------------------------------------------------------------ các phép thử
def t_doi_chung():
    k = ban_sao("t00_doi_chung")
    code, out, sai = kiem_tra(k)
    return code == 0, "KHỚP TOÀN BỘ" if code == 0 else (sai[0] if sai else f"mã thoát {code}"), out


def t_sua_1_ky_tu():
    k = ban_sao("t01_sua_1_ky_tu")
    rows = doc_dong(k)
    E = [e for _, e in rows]
    i = tim(E, "nhan_so", LAN[1])
    e = json.loads(rows[i][0])
    t = e["noi_dung"]["t"]
    e["noi_dung"]["t"] = t[:-1] + ("x" if t[-1] != "x" else "y")      # đổi đúng 1 ký tự, không tính lại mã
    dong = [l for l, _ in rows]
    dong[i] = dump(e) + cuoi_dong(rows[i][0])
    ghi_dong(k, dong)
    return bat(k, "móc xích đứt")


def t_xoa_dong():
    k = ban_sao("t02_xoa_dong")
    rows = doc_dong(k)
    i = tim([e for _, e in rows], "ket_qua", LAN[max(0, len(LAN) // 2 - 1)])
    ghi_dong(k, [l for j, (l, _) in enumerate(rows) if j != i])
    return bat(k, "móc xích đứt")


def t_doi_thu_tu():
    k = ban_sao("t03_doi_thu_tu")
    rows = doc_dong(k)
    E = [e for _, e in rows]
    a, b = tim(E, "cam_ket", LAN[-2]), tim(E, "nhan_so", LAN[-2])
    dong = [l for l, _ in rows]
    dong[a], dong[b] = dong[b], dong[a]
    ghi_dong(k, dong)
    return bat(k, "móc xích đứt")


def t_doi_de_viet_lai_chuoi():
    k = ban_sao("t04_doi_de_viet_lai_chuoi")
    rows = doc_dong(k)
    E = [e for _, e in rows]
    ib, ik = tim(E, "boc_de", LAN[0]), tim(E, "ket_qua", LAN[0])
    cu = E[ib]["noi_dung"]["de"]
    moi = next(d["ten"] for d in BK["de"] if d["ten"] != cu)
    E[ib]["noi_dung"]["de"] = E[ik]["noi_dung"]["de"] = moi
    ghi_lai_ca_chuoi(k, E, cuoi_dong(rows[0][0]))
    ok1, tt1, out1 = bat(k, "tính lại ra đề")
    ok2, tt2, out2 = bat(k, "KHÔNG có trong nhật ký", "--ma-cuoi", MA_CUOI)
    return ok1 and ok2, f"{tt1}\n         kèm mã thầy giữ: {tt2}", out1 + "\n--- chạy lại với --ma-cuoi ---\n" + out2


def t_doi_so_bi_mat():
    k = ban_sao("t05_doi_so_bi_mat")
    rows = doc_dong(k)
    E = [e for _, e in rows]
    E[tim(E, "boc_de", LAN[2])]["noi_dung"]["r"] = secrets.token_hex(32)
    ghi_lai_ca_chuoi(k, E, cuoi_dong(rows[0][0]))
    return bat(k, "SHA-256(số bí mật) KHÁC mã cam kết")


def t_sua_diem():
    k = ban_sao("t06_sua_diem")
    E = [e for _, e in doc_dong(k)]
    de = E[tim(E, "ket_qua", LAN[0])]["noi_dung"]["de"]
    p = J(k, "ket_qua", f"lan_{LAN[0]:03d}_{de}.json")
    kq = doc_json(p)
    kq["chi_so"]["macro_f1"] = 0.95
    ghi_json(p, kq)
    return bat(k, "file kết quả KHÁC")


def t_sua_giay_chung_nhan():
    k = ban_sao("t07_sua_giay_chung_nhan")
    p = J(k, "ket_qua", f"giay_chung_nhan_lan_{LAN[0]:03d}.json")
    gc = doc_json(p)
    gc["de"] = next(d["ten"] for d in BK["de"] if d["ten"] != gc["de"])
    ghi_json(p, gc)
    return bat(k, "KHÔNG khớp nhật ký")


def sua_nhan_de(k):
    import pandas as pd
    d0 = BK["de"][0]
    p = an_toan(J(k, *d0["tep"].split("/")))
    df = pd.read_parquet(p)
    vt = df.index[df["category"] == "DoS"]
    i = vt[0] if len(vt) else df.index[0]
    df.loc[i, "category"] = "DDoS" if df.loc[i, "category"] != "DDoS" else "DoS"
    df.to_parquet(p, index=False)
    return d0, p


def t_sua_tep_de():
    k = ban_sao("t08_sua_tep_de")
    d0, _ = sua_nhan_de(k)
    return bat(k, f"{d0['tep']} KHÁC bảng kê")


def t_sua_tep_de_va_bang_ke():
    k = ban_sao("t09_sua_tep_de_va_bang_ke")
    _, p = sua_nhan_de(k)
    bk_p = J(k, "bang_ke.json")
    bk = doc_json(bk_p)
    bk["de"][0]["sha256"] = sha_file(p)
    ghi_json(bk_p, bk)
    return bat(k, "bang_ke.json KHÁC")


def t_viet_lai_nhat_quan():
    """Giới hạn đã biết: viết lại TRỌN VẸN lần thi cuối bằng số bí mật mới, mọi thứ nhất quán với nhau.
    Không có mã thầy giữ thì script kiểm tra không phát hiện được; có mã thầy giữ thì phát hiện ngay."""
    k = ban_sao("t10_viet_lai_nhat_quan")
    rows = doc_dong(k)
    E = [e for _, e in rows]
    lan = LAN[-1]
    ic, ib, ik = tim(E, "cam_ket", lan), tim(E, "boc_de", lan), tim(E, "ket_qua", lan)
    np_ = niem_phong_luc(E, ic)
    t, bd = E[tim(E, "nhan_so", lan)]["noi_dung"]["t"], E[ib]["noi_dung"]
    for _ in range(200000):                       # dò số bí mật mới sao cho vẫn ra đúng đề cũ
        r2 = secrets.token_hex(32)
        hg2 = ma({"bang_ke": np_["niem_phong"]["bang_ke_sha256"], "lan": lan, "niem_phong": np_["ma_niem_phong"],
                  "r": r2, "t": t})
        if int(hg2, 16) % bd["de_con_lai"] == bd["chi_so"]:
            break
    c2 = hashlib.sha256(r2.encode("utf-8")).hexdigest()
    E[ic]["noi_dung"]["c"] = c2
    bd.update({"r": r2, "c": c2, "hat_giong": hg2})
    ghi_lai_ca_chuoi(k, E, cuoi_dong(rows[0][0]))
    p = J(k, "ket_qua", f"giay_chung_nhan_lan_{lan:03d}.json")
    gc = doc_json(p)
    gc.update({"c": c2, "r": r2, "hat_giong": hg2, "ma_cuoi_nhat_ky": E[ik]["ma"]})
    ghi_json(p, gc)
    bm = J(k, "bi_mat", f"lan_{lan}.txt")
    if os.path.exists(bm):
        with open(an_toan(bm), "w", encoding="utf-8") as f:
            f.write(r2)
    code1, out1, sai1 = kiem_tra(k)
    ok2, tt2, out2 = bat(k, "KHÔNG có trong nhật ký", "--ma-cuoi", MA_CUOI)
    tt1 = "KHỚP TOÀN BỘ (không phát hiện được)" if code1 == 0 else (sai1[0] if sai1 else f"mã thoát {code1}")
    return code1 == 0 and ok2, f"không có mã thầy giữ: {tt1}\n         kèm mã thầy giữ: {tt2}", \
        out1 + "\n--- chạy lại với --ma-cuoi ---\n" + out2


def t_sua_ma_nguon():
    """Chạy lệnh thi thật trên một cây thư mục giả (bản sao kho, bản sao mã nguồn, bản sao file khóa)."""
    G = an_toan(J(TAM, "t11_may_gia"))
    os.makedirs(J(G, "phong_thi"))
    os.makedirs(J(G, "tach_file"))
    for t in MA_NGUON:
        shutil.copy2(J(HERE, t), J(G, "phong_thi", t))
    shutil.copytree(KHO, J(G, "phong_thi", "dien_tap"))
    for t in ("config_lock.json", "config_lock.sha256.txt"):
        shutil.copy2(J(TACH, t), J(G, "tach_file", t))
    mf = doc_json(J(TACH, "config_lock.json"))["models"]["HGB_B"]["file"]
    if not os.path.exists(mf):                    # máy không có đường dẫn tuyệt đối trong file khóa: chép mô hình
        bn = os.path.basename(mf.replace("\\", "/"))
        shutil.copy2(J(TACH, bn), J(G, "tach_file", bn))
    env = dict(os.environ, DOAN_DIR=G)
    cmd = [sys.executable, J(G, "phong_thi", "phong_thi.py"), "thi", "--kho", "dien_tap", "--so-tu-dong", "thu-pha-11"]
    code1, out1 = chay(cmd, env)                  # đối chứng: chưa sửa gì thì kiểm tra trước khi thi phải đạt
    nk = J(G, "phong_thi", "dien_tap", "nhat_ky.jsonl")
    h0 = sha_file(nk)
    with open(an_toan(J(G, "phong_thi", "phong_thi.py")), "a", encoding="utf-8") as f:
        f.write("\n# thử phá: thêm một dòng chú thích sau khi niêm phong\n")
    code2, out2 = chay(cmd, env)
    dung_dong = next((l.strip() for l in out2.splitlines() if l.strip().startswith("DỪNG")), f"không từ chối (mã thoát {code2})")
    ok = ("Kiểm tra trước khi thi: ĐẠT" in out1 and code2 != 0 and "mã nguồn phong_thi.py đã bị sửa" in out2
          and sha_file(nk) == h0)
    tt = (f"trước khi sửa: {'kiểm tra trước khi thi ĐẠT' if 'Kiểm tra trước khi thi: ĐẠT' in out1 else 'KHÔNG đạt'}"
          f"\n         sau khi sửa: {dung_dong}; nhật ký {'không thêm dòng nào' if sha_file(nk) == h0 else 'BỊ GHI THÊM'}")
    return ok, tt, "--- trước khi sửa ---\n" + out1 + "\n--- sau khi sửa ---\n" + out2


PHEP_THU = [
    ("Bản sao nguyên vẹn (đối chứng)", "KHỚP TOÀN BỘ", t_doi_chung),
    ("Sửa 1 ký tự trong nhật ký (chuỗi người chấm của một lần thi), không tính lại mã", "báo SAI", t_sua_1_ky_tu),
    ("Xóa 1 dòng nhật ký (dòng kết quả của một lần thi)", "báo SAI", t_xoa_dong),
    ("Đổi thứ tự 2 dòng nhật ký", "báo SAI", t_doi_thu_tu),
    ("Đổi đề đã bốc của lần 1 rồi tính lại TOÀN BỘ mã móc xích", "báo SAI, cả khi có mã thầy giữ", t_doi_de_viet_lai_chuoi),
    ("Đổi số bí mật của một lần thi rồi tính lại toàn bộ mã", "báo SAI", t_doi_so_bi_mat),
    ("Sửa điểm Macro-F1 trong file kết quả", "báo SAI", t_sua_diem),
    ("Sửa đề ghi trên giấy chứng nhận", "báo SAI", t_sua_giay_chung_nhan),
    ("Đổi nhãn 1 dòng trong tệp đề", "báo SAI", t_sua_tep_de),
    ("Đổi nhãn 1 dòng trong tệp đề và sửa luôn bảng kê cho khớp", "báo SAI", t_sua_tep_de_va_bang_ke),
    ("Viết lại trọn vẹn lần thi cuối bằng số bí mật mới (giới hạn đã biết)",
     "không có mã thầy giữ: KHỚP; có mã thầy giữ: báo SAI", t_viet_lai_nhat_quan),
    ("Sửa mã nguồn sau khi niêm phong rồi chạy lệnh thi", "lệnh thi từ chối, nhật ký không thêm dòng", t_sua_ma_nguon),
]


def main():
    global BK, LAN, MA_CUOI
    print("THỬ PHÁ TRÊN BẢN SAO KHO DIỄN TẬP (kho gốc không bị sửa)")
    print("Python đang dùng:", sys.executable)
    if not os.path.exists(J(KHO, "nhat_ky.jsonl")) or not os.path.exists(J(KHO, "bang_ke.json")):
        raise Dung(f"không thấy kho diễn tập ở {KHO}")
    BK = doc_json(J(KHO, "bang_ke.json"))
    if BK.get("kho") != "dien_tap":
        raise Dung("script này chỉ chạy trên kho diễn tập")
    with open(J(KHO, "nhat_ky.jsonl"), encoding="utf-8") as f:
        E = [json.loads(l) for l in f if l.strip()]
    LAN = sorted(e["noi_dung"]["lan"] for e in E if e["loai"] == "ket_qua")
    if len(LAN) < 3:
        raise Dung("kho diễn tập cần ít nhất 3 lần thi đã có kết quả")
    MA_CUOI = E[-1]["ma"]
    print(f"Kho gốc: {KHO} | {len(LAN)} lần thi | mã dòng cuối (đóng vai mã thầy giữ): {MA_CUOI[:16]}…")
    if os.path.exists(TAM):
        raise Dung(f"thư mục tạm đã tồn tại: {TAM}")
    os.makedirs(TAM)
    truoc = chup_goc()
    print(VACH)
    kq, chi_tiet = [], []
    for so, (ten, mong, ham) in enumerate(PHEP_THU):
        try:
            ok, tt, out = ham()
        except Exception as ex:
            ok, tt, out = False, f"LỖI KHI CHẠY: {type(ex).__name__}: {ex}", ""
        finally:
            for x in os.listdir(TAM):                 # xóa bản sao của phép thử này cho đỡ tốn ổ đĩa
                shutil.rmtree(an_toan(J(TAM, x)), ignore_errors=True)
        kq.append(ok)
        print(f"[{'ĐÚNG' if ok else 'SAI KỲ VỌNG'}] {so}. {ten}")
        print(f"         mong đợi: {mong}")
        print(f"         thực tế : {tt}")
        chi_tiet.append(f"{VACH}\nPHÉP THỬ {so}: {ten}\nMong đợi: {mong}\nThực tế: {tt}\nKết luận: "
                        f"{'ĐÚNG như mong đợi' if ok else 'SAI KỲ VỌNG'}\n\n{out}")
    sau = chup_goc()
    khac = sorted(p for p in set(truoc) | set(sau) if truoc.get(p) != sau.get(p))
    print(VACH)
    if khac:
        print("[SAI KỲ VỌNG] Kho gốc/mã nguồn/file khóa BỊ THAY ĐỔI: " + ", ".join(khac))
    else:
        print(f"[ĐÚNG] Kho gốc, mã nguồn, file khóa: {len(truoc)} file, mã băm trước và sau khi thử giống hệt")
    shutil.rmtree(TAM, ignore_errors=True)
    don = "đã xóa các bản sao tạm" if not os.path.exists(TAM) else f"chưa xóa hết thư mục tạm {TAM}, có thể xóa tay"
    tong = sum(kq) + (0 if khac else 1)
    ket_luan = f"KẾT LUẬN: {tong}/{len(kq) + 1} mục đúng như mong đợi"
    print(ket_luan)
    with open(BAO_CAO, "w", encoding="utf-8") as f:
        f.write(f"THỬ PHÁ TRÊN BẢN SAO KHO DIỄN TẬP - {LUC}\nPython: {sys.executable}\nKho gốc: {KHO}\n"
                f"Số lần thi: {len(LAN)} | mã dòng cuối (đóng vai mã thầy giữ): {MA_CUOI}\n\n")
        f.write("\n".join(chi_tiet))
        f.write(f"\n{VACH}\nKho gốc, mã nguồn, file khóa: "
                + ("BỊ THAY ĐỔI: " + ", ".join(khac) if khac else f"{len(truoc)} file, không đổi") + f"\n{ket_luan}\n")
    print(f"Chi tiết: {BAO_CAO} ({don})")
    return 0 if tong == len(kq) + 1 else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Dung as e:
        print("\nDỪNG:", e)
        sys.exit(1)
