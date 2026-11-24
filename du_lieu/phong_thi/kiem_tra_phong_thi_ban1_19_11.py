# kiem_tra_phong_thi.py - KIỂM TRA ĐỘC LẬP một kho phòng thi (dành cho thầy hoặc người ngoài nhóm).
# Chỉ dùng thư viện chuẩn của Python, KHÔNG dùng mã của nhóm, không cần dữ liệu hay mô hình.
#
#   python kiem_tra_phong_thi.py <thư mục kho> [--ma-cuoi <mã dòng cuối thầy đã nhận>]
#                                              [--ma-niem-phong <mã niêm phong thầy đã nhận>] [--kiem-tep]
#
# Kiểm tra: nhật ký móc xích không bị sửa/xóa/chèn dòng; niêm phong và bảng kê khớp nhật ký; mỗi lần thi có mã cam kết
# công bố trước khi người chấm gõ chuỗi; SHA-256(số bí mật) = mã cam kết; tính lại hạt giống và đề được bốc; mỗi đề chỉ
# dùng một lần; giấy chứng nhận khớp nhật ký. --kiem-tep: tính lại mã băm các tệp đề, kết quả, dự đoán và mô hình.
import argparse, glob, hashlib, json, os, sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

J = os.path.join
KHONG = "0" * 64
KQ = {"dat": 0, "sai": 0, "luu_y": 0}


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


def dat(m):
    KQ["dat"] += 1
    print("  [ĐẠT] " + m)


def sai(m):
    KQ["sai"] += 1
    print("  [SAI] " + m)


def luu_y(m):
    KQ["luu_y"] += 1
    print("  [LƯU Ý] " + m)


def main():
    ap = argparse.ArgumentParser(description="Kiểm tra độc lập một kho phòng thi")
    ap.add_argument("thu_muc")
    ap.add_argument("--ma-cuoi")
    ap.add_argument("--ma-niem-phong")
    ap.add_argument("--kiem-tep", action="store_true")
    a = ap.parse_args()
    K = a.thu_muc
    print("KIỂM TRA ĐỘC LẬP PHÒNG THI:", os.path.abspath(K))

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
            dat(f"mã thầy đã nhận nằm ở dòng {vt[0]}; sau đó có thêm {len(E) - vt[0]} dòng")
        else:
            sai("mã thầy đã nhận KHÔNG có trong nhật ký: nhật ký đã bị viết lại")

    # 2. khởi tạo, niêm phong, bảng kê
    print("\n2. Niêm phong và bảng kê")
    if not E or E[0]["loai"] != "khoi_tao":
        sai("dòng đầu nhật ký không phải khởi tạo")
        return ket_thuc()
    seals = [e for e in E if e["loai"] == "niem_phong"]
    if not seals:
        sai("chưa có niêm phong")
        return ket_thuc()
    for s in seals:
        nd = s["noi_dung"]
        if ma(nd["niem_phong"]) == nd["ma_niem_phong"]:
            dat(f"niêm phong dòng {s['i']}: nội dung khớp mã {nd['ma_niem_phong']}")
        else:
            sai(f"niêm phong dòng {s['i']}: nội dung không khớp mã")
        if nd["niem_phong"].get("lan_niem_phong", 1) > 1:
            luu_y(f"niêm phong lại lần {nd['niem_phong']['lan_niem_phong']}, lý do: {nd['niem_phong'].get('ly_do')}")
        if nd["niem_phong"].get("bang_ke_sha256") != E[0]["noi_dung"].get("bang_ke_sha256"):
            sai(f"niêm phong dòng {s['i']} trỏ tới bảng kê khác lúc khởi tạo")
    if a.ma_niem_phong:
        if a.ma_niem_phong.strip().lower() in [s["noi_dung"]["ma_niem_phong"] for s in seals]:
            dat("mã niêm phong thầy đã nhận có trong nhật ký")
        else:
            sai("mã niêm phong thầy đã nhận KHÔNG có trong nhật ký")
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
    print(f"  Kho có {len(tat_ca)} đề. {BK.get('loai', '')}")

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
                sai(f"lần {lan}: nhận chuỗi người chấm TRƯỚC khi công bố mã cam kết")
        elif loai == "huy":
            if "nhan_so" in st:
                sai(f"lần {lan}: hủy SAU khi người chấm đã gõ chuỗi (không được phép)")
            elif "cam_ket" in st and hashlib.sha256(nd["r"].encode("utf-8")).hexdigest() == st["cam_ket"]["noi_dung"]["c"]:
                luu_y(f"lần {lan}: bị hủy trước khi người chấm gõ chuỗi; số bí mật đã công bố, khớp cam kết")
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
                dat(f"lần {lan}: cam kết công bố trước, số bí mật khớp, tính lại đúng đề {nd['de']} "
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

    # 4. giấy chứng nhận
    print("\n4. Giấy chứng nhận")
    ma_set = {e["ma"] for e in E}
    gcs = sorted(glob.glob(J(K, "ket_qua", "giay_chung_nhan_lan_*.json")))
    if not gcs:
        luu_y("chưa có giấy chứng nhận nào")
    for g in gcs:
        with open(g, encoding="utf-8") as f:
            gc = json.load(f)
        st = lan_tt.get(gc["lan"], {})
        try:
            ok = (gc["c"] == st["cam_ket"]["noi_dung"]["c"] and gc["t"] == st["nhan_so"]["noi_dung"]["t"]
                  and gc["r"] == st["boc_de"]["noi_dung"]["r"] and gc["hat_giong"] == st["boc_de"]["noi_dung"]["hat_giong"]
                  and gc["de"] == st["boc_de"]["noi_dung"]["de"]
                  and gc["ket_qua_sha256"] == st["ket_qua"]["noi_dung"]["ket_qua_sha256"]
                  and gc["ma_cuoi_nhat_ky"] in ma_set)
        except KeyError:
            ok = False
        (dat if ok else sai)(f"{os.path.basename(g)}: " + ("khớp nhật ký" if ok else "KHÔNG khớp nhật ký"))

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
        if os.path.exists(mh.get("tep", "")):
            (dat if sha_file(mh["tep"]) == mh["sha256"] else sai)(f"mô hình {mh['tep']} " +
                                                                  ("khớp niêm phong" if sha_file(mh["tep"]) == mh["sha256"] else "KHÁC niêm phong"))
        else:
            luu_y("không có tệp mô hình trên máy này để tính lại mã")
    return ket_thuc()


def ket_thuc():
    print(f"\nKẾT LUẬN: {KQ['dat']} ĐẠT | {KQ['sai']} SAI | {KQ['luu_y']} LƯU Ý")
    print("KHỚP TOÀN BỘ" if KQ["sai"] == 0 else "CÓ SAI LỆCH: không công nhận kết quả của kho này cho tới khi giải thích được")
    sys.exit(0 if KQ["sai"] == 0 else 2)


if __name__ == "__main__":
    main()
