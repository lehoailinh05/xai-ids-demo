# kiem_tra_phong_thi.py - KIỂM TRA một kho phòng thi (bản 2.1, 24/11/2026), dành cho thầy hoặc người ngoài nhóm.
# Script riêng do nhóm viết: chỉ dùng thư viện chuẩn của Python, KHÔNG gọi mã thi (phong_thi.py, phong_thi_loi.py),
# không cần dữ liệu hay mô hình. Bản 1 (dùng ngày 19/11) giữ nguyên trong kiem_tra_phong_thi_ban1_19_11.py.
# Bản 2.1 chỉ thêm cách tìm tệp mô hình khi --kiem-tep: nếu máy này không có đúng đường dẫn ghi trong niêm phong
# (ví dụ bản demo trên web, máy Linux không có ổ D:), tìm bản sao cùng tên trong thư mục tach_file cạnh kho, hoặc dùng
# --mo-hinh. Vẫn so SHA-256 với niêm phong, nên bản sao chỉ ĐẠT khi giống từng byte tệp đã niêm phong.
#
#   python kiem_tra_phong_thi.py <thư mục kho> [--ma-cuoi <mã dòng cuối do người ngoài nhóm giữ>]
#                                              [--ma-niem-phong <mã niêm phong do người ngoài nhóm giữ>]
#                                              [--kiem-tep] [--ma-nguon <thư mục chứa phong_thi.py>]
#                                              [--mo-hinh <tệp mô hình, khi máy này không có đường dẫn gốc>]
#
# Kiểm tra: nhật ký móc xích không bị sửa/xóa/chèn dòng ở giữa; niêm phong và bảng kê khớp nhật ký; mỗi lần thi có
# dòng cam kết ghi TRƯỚC dòng chuỗi người chấm; SHA-256(số bí mật) = mã cam kết; tính lại hạt giống và đề được bốc;
# mỗi đề chỉ dùng một lần; giấy chứng nhận (.json và .txt) khớp nhật ký đến từng con số; mã nguồn khớp niêm phong.
# --kiem-tep: tính lại mã băm các tệp đề, kết quả, dự đoán và mô hình.
#
# Script KHÔNG tự kiểm được: (1) giờ thật của các bước (nhật ký ghi theo đồng hồ máy nhóm; bằng chứng thời gian là tin
# nhắn người nhận giữ và số NIST, xem kiem_tra_nist.py); (2) nhật ký bị viết lại trọn vẹn hoặc bị cắt bớt ở cuối,
# trừ khi được đưa mã dòng cuối và mã niêm phong do NGƯỜI NGOÀI NHÓM giữ từ trước. Mã lấy từ chính nhật ký này thì
# luôn khớp, nên không chứng minh được gì.
import argparse, glob, hashlib, json, os, sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

J = os.path.join
KHONG = "0" * 64
KQ = {"dat": 0, "sai": 0, "luu_y": 0}
MA_NGUON = ("phong_thi_loi.py", "phong_thi.py")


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


def sha_ma_nguon(p):
    """Mã băm mã nguồn như lúc niêm phong: bỏ BOM, đổi xuống dòng Windows về \\n."""
    with open(p, "rb") as f:
        txt = f.read().decode("utf-8-sig").replace("\r\n", "\n")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def dat(m):
    KQ["dat"] += 1
    print("  [ĐẠT] " + m)


def sai(m):
    KQ["sai"] += 1
    print("  [SAI] " + m)


def luu_y(m):
    KQ["luu_y"] += 1
    print("  [LƯU Ý] " + m)


def dong_giay_txt(gc, cs):
    """Dựng lại giấy chứng nhận .txt từ giấy .json và file kết quả, đúng định dạng phong_thi.py in ra (trừ dòng lệnh cuối)."""
    L = [f"GIẤY CHỨNG NHẬN LẦN THI {gc['lan']} - kho '{gc['kho']}'",
         "(DIỄN TẬP: đề lấy từ test cuối đã chấm, KHÔNG phải kết quả chính thức)" if gc["kho"] == "dien_tap" else "",
         f"Thời điểm: {gc['luc']}", "",
         f"Mã niêm phong        : {gc['ma_niem_phong']}", f"Mô hình HGB_B        : {gc['mo_hinh_sha256']}",
         f"Bảng kê kho đề       : {gc['bang_ke_sha256']}", "",
         f"Mã cam kết (công bố TRƯỚC khi người chấm gõ chuỗi): {gc['c']}",
         f"Chuỗi người chấm gõ ({'tự động, chỉ dùng khi diễn tập' if gc['nhap'] == 'tu_dong' else 'gõ tay'}): {gc['t']}",
         f"Số bí mật của module (mở sau)                   : {gc['r']}",
         f"Hạt giống bốc đề                                : {gc['hat_giong']}",
         f"Đề được bốc: {gc['de']} (thứ {gc['chi_so'] + 1} trong {gc['de_con_lai']} đề chưa dùng), SHA-256 {gc['de_sha256']}", "",
         f"Kết quả trên {cs['so_dong']:,} dòng, {len(cs['lop'])} lớp ({', '.join(cs['lop'])}):",
         f"  Macro-F1 {cs['macro_f1']:.4f} | accuracy {cs['accuracy']:.4f}"
         + (f" | báo động giả {cs['bao_dong_gia']:.4f}" if "bao_dong_gia" in cs else "")
         + (f" | phát hiện tấn công {cs['ty_le_phat_hien']:.4f}" if "ty_le_phat_hien" in cs else "")
         + (f" | DoS bị đoán DDoS {cs['dos_thanh_ddos']:.4f}" if "dos_thanh_ddos" in cs else "")]
    for c, v in cs["theo_lop"].items():
        L.append(f"  {c:7s}: recall {v['recall']:.4f} | precision {v['precision']:.4f} | F1 {v['f1']:.4f} | {v['n']:,} dòng")
    dc = gc.get("doi_chieu_10_11")
    if dc:
        L.append("")
        if dc.get("trang_thai") == "đã đối chiếu":
            L.append(f"Đối chiếu với dự đoán đã lưu ngày 10/11: trùng {dc['khop']:,}/{dc['tong']:,} dòng"
                     + (f", {dc['khong_tim_thay']:,} dòng không tìm thấy" if dc["khong_tim_thay"] else ""))
        else:
            L.append("Đối chiếu với dự đoán đã lưu ngày 10/11: " + dc.get("trang_thai", "?"))
    L += ["", f"Mã dòng cuối nhật ký (dòng {gc['dong_cuoi_nhat_ky']}): {gc['ma_cuoi_nhat_ky']}",
          "Gửi mã dòng cuối này cho thầy. Thầy kiểm tra bằng:"]
    return L


def main():
    ap = argparse.ArgumentParser(description="Kiểm tra một kho phòng thi (bản 2)")
    ap.add_argument("thu_muc")
    ap.add_argument("--ma-cuoi", help="mã dòng cuối nhật ký do người ngoài nhóm giữ")
    ap.add_argument("--ma-niem-phong", help="mã niêm phong do người ngoài nhóm giữ")
    ap.add_argument("--kiem-tep", action="store_true")
    ap.add_argument("--ma-nguon", help="thư mục chứa phong_thi.py và phong_thi_loi.py (mặc định: thư mục cha của kho)")
    ap.add_argument("--mo-hinh", help="tệp mô hình để tính lại mã khi --kiem-tep (mặc định: đường dẫn ghi trong niêm phong; máy này không có thì tìm bản sao cùng tên trong thư mục tach_file cạnh kho)")
    a = ap.parse_args()
    K = a.thu_muc
    print("KIỂM TRA PHÒNG THI (bản 2.1; script riêng, chỉ dùng thư viện chuẩn, không gọi mã thi):", os.path.abspath(K))

    # 1. nhật ký móc xích
    print("\n1. Nhật ký móc xích")
    p = J(K, "nhat_ky.jsonl")
    if not os.path.exists(p):
        sai("không thấy nhat_ky.jsonl")
        return ket_thuc()
    E, truoc = [], KHONG
    with open(p, encoding="utf-8") as f:
        for so, dong in enumerate(f, 1):
            if not dong.strip():
                continue
            try:
                e = json.loads(dong)
            except ValueError:
                sai(f"dòng {so} không đọc được")
                return ket_thuc()
            if e.get("i") != len(E) + 1 or e.get("truoc") != truoc or ma({k: v for k, v in e.items() if k != "ma"}) != e.get("ma"):
                sai(f"móc xích đứt ở dòng {so}: nhật ký đã bị sửa, xóa hoặc chèn dòng")
                return ket_thuc()
            E.append(e)
            truoc = e["ma"]
    dat(f"{len(E)} dòng, móc xích liền mạch, mã dòng cuối {E[-1]['ma'] if E else '-'}")
    if a.ma_cuoi:
        vt = [e["i"] for e in E if e["ma"] == a.ma_cuoi.strip().lower()]
        if vt:
            dat(f"mã đối chiếu (--ma-cuoi) nằm ở dòng {vt[0]}; sau đó có thêm {len(E) - vt[0]} dòng")
        else:
            sai("mã đối chiếu (--ma-cuoi) KHÔNG có trong nhật ký: nhật ký đã bị viết lại hoặc cắt bớt")
    else:
        print("  (không có mã đối chiếu --ma-cuoi: nếu nhật ký bị viết lại trọn vẹn hoặc bị cắt bớt ở cuối thì không phát hiện được)")

    # 2. khởi tạo, niêm phong, bảng kê, mã nguồn
    print("\n2. Niêm phong, bảng kê và mã nguồn")
    if not E or E[0]["loai"] != "khoi_tao":
        sai("dòng đầu nhật ký không phải khởi tạo")
        return ket_thuc()
    seals = [e for e in E if e["loai"] == "niem_phong"]
    if not seals:
        sai("chưa có niêm phong")
        return ket_thuc()
    seal_theo_ma = {}
    for s in seals:
        nd = s["noi_dung"]
        seal_theo_ma[nd["ma_niem_phong"]] = nd
        if ma(nd["niem_phong"]) == nd["ma_niem_phong"]:
            dat(f"niêm phong dòng {s['i']}: nội dung khớp mã {nd['ma_niem_phong']}")
        else:
            sai(f"niêm phong dòng {s['i']}: nội dung không khớp mã")
        if nd["niem_phong"].get("lan_niem_phong", 1) > 1:
            luu_y(f"niêm phong lại lần {nd['niem_phong']['lan_niem_phong']}, lý do: {nd['niem_phong'].get('ly_do')}")
        if nd["niem_phong"].get("bang_ke_sha256") != E[0]["noi_dung"].get("bang_ke_sha256"):
            sai(f"niêm phong dòng {s['i']} trỏ tới bảng kê khác lúc khởi tạo")
    if a.ma_niem_phong:
        if a.ma_niem_phong.strip().lower() in seal_theo_ma:
            dat("mã niêm phong đối chiếu (--ma-niem-phong) có trong nhật ký")
        else:
            sai("mã niêm phong đối chiếu (--ma-niem-phong) KHÔNG có trong nhật ký")
    np_p = J(K, "niem_phong.json")
    if os.path.exists(np_p):
        with open(np_p, encoding="utf-8") as f:
            if ma(json.load(f)) == seals[-1]["noi_dung"]["ma_niem_phong"]:
                dat("niem_phong.json khớp niêm phong mới nhất trong nhật ký")
            else:
                sai("niem_phong.json KHÁC niêm phong mới nhất trong nhật ký")
    else:
        luu_y("không có niem_phong.json để đối chiếu")
    bk_p = J(K, "bang_ke.json")
    if not os.path.exists(bk_p):
        sai("không thấy bang_ke.json: không tính lại được việc bốc đề")
        return ket_thuc()
    if sha_file(bk_p) == E[0]["noi_dung"]["bang_ke_sha256"]:
        dat(f"bang_ke.json khớp mã lúc khởi tạo {E[0]['noi_dung']['bang_ke_sha256']}")
    else:
        sai("bang_ke.json KHÁC mã lúc khởi tạo")
    with open(bk_p, encoding="utf-8") as f:
        BK = json.load(f)
    tat_ca = sorted(d["ten"] for d in BK["de"])
    sha_de = {d["ten"]: d["sha256"] for d in BK["de"]}
    print(f"  Kho có {len(tat_ca)} đề. {BK.get('loai', '')}")
    thu_muc_nguon = a.ma_nguon or os.path.dirname(os.path.abspath(K))
    mn = seals[-1]["noi_dung"]["niem_phong"].get("ma_nguon", {})
    for n in MA_NGUON:
        pp = J(thu_muc_nguon, n)
        if n not in mn:
            luu_y(f"niêm phong không ghi mã của {n}")
        elif not os.path.exists(pp):
            luu_y(f"không có {pp} để so với mã nguồn trong niêm phong")
        elif sha_ma_nguon(pp) == mn[n]:
            dat(f"mã nguồn {n} khớp niêm phong")
        elif BK.get("kho") == "dien_tap":
            luu_y(f"mã nguồn {pp} khác bản lúc niêm phong kho diễn tập (mã có thể đã sửa sau diễn tập); "
                  "dùng --ma-nguon trỏ tới bản mã lúc đó để so")
        else:
            sai(f"mã nguồn {pp} KHÁC mã đã niêm phong")

    # 3. từng lần thi, theo đúng thứ tự trong nhật ký
    print("\n3. Từng lần thi")
    seal_hien, da_dung, lan_tt = None, [], {}
    for e in E:
        loai, nd = e["loai"], e["noi_dung"]
        if loai == "niem_phong":
            seal_hien = nd
            continue
        if loai not in ("cam_ket", "nhan_so", "boc_de", "ket_qua", "huy"):
            continue
        lan = nd["lan"]
        st = lan_tt.setdefault(lan, {})
        if loai in st:
            sai(f"lần {lan}: bước '{loai}' xuất hiện hai lần")
        st[loai] = e
        if loai == "cam_ket":
            if seal_hien is None or nd["ma_niem_phong"] != seal_hien["ma_niem_phong"]:
                sai(f"lần {lan}: cam kết không gắn với niêm phong đang hiệu lực")
        elif loai == "nhan_so":
            if "cam_ket" not in st:
                sai(f"lần {lan}: dòng chuỗi người chấm ghi TRƯỚC dòng cam kết")
        elif loai == "huy":
            if "nhan_so" in st:
                sai(f"lần {lan}: hủy SAU khi người chấm đã gõ chuỗi (không được phép)")
            elif "cam_ket" in st and hashlib.sha256(nd["r"].encode("utf-8")).hexdigest() == st["cam_ket"]["noi_dung"]["c"]:
                luu_y(f"lần {lan}: bị hủy trước khi người chấm gõ chuỗi (số bí mật đã công bố, khớp cam kết). Chỉ hợp lệ nếu "
                      "hủy TRƯỚC phút NIST đã báo; nhật ký không ghi phút đó nên phải đối chiếu với tin báo trước")
            else:
                sai(f"lần {lan}: hủy nhưng số bí mật không khớp cam kết")
        elif loai == "boc_de":
            ok = True
            if "cam_ket" not in st or "nhan_so" not in st:
                sai(f"lần {lan}: bốc đề khi chưa có đủ cam kết và chuỗi người chấm")
                continue
            c, t = st["cam_ket"]["noi_dung"]["c"], st["nhan_so"]["noi_dung"]["t"]
            if hashlib.sha256(nd["r"].encode("utf-8")).hexdigest() != c or nd.get("c") != c:
                sai(f"lần {lan}: SHA-256(số bí mật) KHÁC mã cam kết")
                ok = False
            if nd.get("t") != t:
                sai(f"lần {lan}: chuỗi dùng để bốc khác chuỗi người chấm đã gõ")
                ok = False
            con = [d for d in tat_ca if d not in da_dung]
            hg = ma({"bang_ke": seal_hien["niem_phong"]["bang_ke_sha256"], "lan": lan,
                     "niem_phong": seal_hien["ma_niem_phong"], "r": nd["r"], "t": t})
            if hg != nd["hat_giong"]:
                sai(f"lần {lan}: tính lại hạt giống ra khác nhật ký")
                ok = False
            if not con:
                sai(f"lần {lan}: bốc khi kho đã hết đề")
                continue
            if len(con) != nd["de_con_lai"] or con[int(hg, 16) % len(con)] != nd["de"]:
                sai(f"lần {lan}: tính lại ra đề {con[int(hg, 16) % len(con)]}, nhật ký ghi {nd['de']}")
                ok = False
            if nd["de"] in da_dung:
                sai(f"lần {lan}: đề {nd['de']} đã dùng trước đó")
                ok = False
            da_dung.append(nd["de"])
            nhap = st["nhan_so"]["noi_dung"].get("nhap")
            if ok:
                dat(f"lần {lan}: dòng cam kết ghi trước dòng chuỗi, số bí mật khớp cam kết, tính lại đúng đề {nd['de']} "
                    f"(thứ {nd['chi_so'] + 1}/{len(con)})" + ("; chuỗi nhập TỰ ĐỘNG (chỉ hợp lệ khi diễn tập)" if nhap == "tu_dong" else ""))
        elif loai == "ket_qua":
            if "boc_de" not in st or st["boc_de"]["noi_dung"]["de"] != nd["de"]:
                sai(f"lần {lan}: kết quả cho đề khác đề đã bốc")
            elif a.kiem_tep:
                kq_p = J(K, "ket_qua", f"lan_{lan:03d}_{nd['de']}.json")
                dd_p = J(K, "ket_qua", f"lan_{lan:03d}_{nd['de']}_du_doan.parquet")
                for ten, pp, h in (("kết quả", kq_p, nd["ket_qua_sha256"]), ("dự đoán", dd_p, nd["du_doan_sha256"])):
                    if not os.path.exists(pp):
                        luu_y(f"lần {lan}: không có file {ten} để tính lại mã")
                    elif sha_file(pp) == h:
                        dat(f"lần {lan}: file {ten} khớp mã trong nhật ký")
                    else:
                        sai(f"lần {lan}: file {ten} KHÁC mã trong nhật ký")
    for lan, st in sorted(lan_tt.items()):
        if "ket_qua" not in st and "huy" not in st:
            luu_y(f"lần {lan}: chưa hoàn tất (đang dở ở bước {list(st)[-1]})")

    # 4. giấy chứng nhận: so TỪNG trường của giấy .json với nhật ký, rồi dựng lại giấy .txt để so từng dòng
    print("\n4. Giấy chứng nhận")
    gcs = sorted(glob.glob(J(K, "ket_qua", "giay_chung_nhan_lan_*.json")))
    if not gcs:
        luu_y("chưa có giấy chứng nhận nào")
    for g in gcs:
        ten = os.path.basename(g)
        try:
            with open(g, encoding="utf-8") as f:
                gc = json.load(f)
            st = lan_tt[gc["lan"]]
            ck, ns, bd, kq_e = (st[k] for k in ("cam_ket", "nhan_so", "boc_de", "ket_qua"))
            seal = seal_theo_ma[ck["noi_dung"]["ma_niem_phong"]]
            mong = {"c": ck["noi_dung"]["c"], "t": ns["noi_dung"]["t"], "nhap": ns["noi_dung"].get("nhap"),
                    "r": bd["noi_dung"]["r"], "hat_giong": bd["noi_dung"]["hat_giong"], "de": bd["noi_dung"]["de"],
                    "chi_so": bd["noi_dung"]["chi_so"], "de_con_lai": bd["noi_dung"]["de_con_lai"],
                    "de_sha256": sha_de.get(bd["noi_dung"]["de"]), "ma_niem_phong": seal["ma_niem_phong"],
                    "bang_ke_sha256": seal["niem_phong"]["bang_ke_sha256"],
                    "mo_hinh_sha256": seal["niem_phong"]["mo_hinh"]["sha256"],
                    "du_doan_sha256": kq_e["noi_dung"]["du_doan_sha256"], "ket_qua_sha256": kq_e["noi_dung"]["ket_qua_sha256"],
                    "tom_tat": kq_e["noi_dung"]["tom_tat"], "ma_cuoi_nhat_ky": kq_e["ma"], "dong_cuoi_nhat_ky": kq_e["i"]}
            lech = [k for k, v in mong.items() if gc.get(k) != v]
        except (KeyError, TypeError, ValueError) as ex:
            sai(f"{ten}: thiếu trường hoặc không có lần thi tương ứng trong nhật ký ({ex})")
            continue
        if lech:
            sai(f"{ten}: KHÔNG khớp nhật ký ở {', '.join(lech)}")
            continue
        dat(f"{ten}: khớp nhật ký ở mọi trường (mã, đề, điểm tóm tắt, mã dòng cuối)")
        # giấy .txt
        txt = g[:-5] + ".txt"
        kq_p = J(K, "ket_qua", f"lan_{gc['lan']:03d}_{gc['de']}.json")
        if not os.path.exists(txt):
            luu_y(f"{ten[:-5]}.txt: không có giấy .txt")
            continue
        if not os.path.exists(kq_p) or sha_file(kq_p) != gc["ket_qua_sha256"]:
            luu_y(f"{ten[:-5]}.txt: không có file kết quả đúng mã để dựng lại giấy .txt")
            continue
        with open(kq_p, encoding="utf-8") as f:
            cs = json.load(f)["chi_so"]
        if any(cs.get(k) != v for k, v in gc["tom_tat"].items()):
            sai(f"lan_{gc['lan']:03d}: điểm trong file kết quả KHÁC điểm tóm tắt trong nhật ký")
            continue
        with open(txt, encoding="utf-8") as f:
            thuc = f.read().rstrip("\n").split("\n")
        mong_txt = dong_giay_txt(gc, cs)
        cuoi_dung = len(thuc) == len(mong_txt) + 1 and thuc[-1].rstrip().endswith(f"--ma-cuoi {gc['ma_cuoi_nhat_ky']}")
        khac = [i for i, (x, y) in enumerate(zip(thuc, mong_txt), 1) if x.rstrip() != y.rstrip()]
        if not khac and cuoi_dung:
            dat(f"{ten[:-5]}.txt: từng dòng khớp giấy .json và file kết quả")
        elif khac:
            i = khac[0]
            sai(f"{ten[:-5]}.txt: dòng {i} KHÁC. Giấy ghi: '{thuc[i - 1].strip()}' | đúng phải là: '{mong_txt[i - 1].strip()}'")
        else:
            sai(f"{ten[:-5]}.txt: số dòng hoặc dòng lệnh cuối KHÁC giấy .json")

    # 5. tệp
    if a.kiem_tep:
        print("\n5. Tính lại mã băm các tệp")
        for d in BK["de"]:
            pp = J(K, *d["tep"].split("/"))
            if not os.path.exists(pp):
                luu_y(f"không có tệp {d['tep']}")
            elif sha_file(pp) == d["sha256"]:
                dat(f"{d['tep']} khớp bảng kê")
            else:
                sai(f"{d['tep']} KHÁC bảng kê")
        mh = seals[-1]["noi_dung"]["niem_phong"]["mo_hinh"]
        tep_mh = tim_mo_hinh(a.mo_hinh, mh.get("tep", ""), K)
        if tep_mh:
            khop = sha_file(tep_mh) == mh["sha256"]
            ghi = "" if tep_mh == mh.get("tep") else f" (bản sao trên máy chạy kiểm tra; niêm phong ghi {mh.get('tep', '')})"
            (dat if khop else sai)(f"mô hình {tep_mh} " + ("khớp niêm phong" if khop else "KHÁC niêm phong") + ghi)
        else:
            luu_y("không có tệp mô hình trên máy này để tính lại mã")
    return ket_thuc()


def tim_mo_hinh(chi_dinh, goc, K):
    """Tệp mô hình để tính lại mã: --mo-hinh nếu có; không thì đường dẫn ghi trong niêm phong; máy này không có đường
    dẫn đó (vd bản web trên Linux) thì tìm bản sao cùng tên trong thư mục tach_file cạnh kho. Trả None nếu không thấy."""
    if chi_dinh:
        return chi_dinh if os.path.isfile(chi_dinh) else None
    if goc and os.path.isfile(goc):
        return goc
    g = (goc or "").replace("\\", "/")
    duoi = g.split("/tach_file/")[-1] if "/tach_file/" in g else g.rsplit("/", 1)[-1]
    if not duoi:
        return None
    for tm in (J(K, "..", "..", "tach_file"), J(K, "..", "tach_file")):
        q = os.path.normpath(J(tm, *duoi.split("/")))
        if os.path.isfile(q):
            return q
    return None


def ket_thuc():
    print(f"\nKẾT LUẬN: {KQ['dat']} ĐẠT | {KQ['sai']} SAI | {KQ['luu_y']} LƯU Ý")
    print("KHỚP TOÀN BỘ" if KQ["sai"] == 0 else "CÓ SAI LỆCH: không công nhận kết quả của kho này cho tới khi giải thích được")
    print("Giới hạn: giờ công bố cam kết và phút NIST cần đối chiếu với tin báo trước và beacon.nist.gov "
          "(kiem_tra_nist.py). Nếu không có mã dòng cuối được lưu giữ độc lập từ trước thì không phát hiện được trường hợp "
          "nhật ký bị viết lại toàn bộ.")
    sys.exit(0 if KQ["sai"] == 0 else 2)


if __name__ == "__main__":
    main()
