# kiem_tra_nist.py (bản 2, 20/11/2026) - KIỂM TRA SỐ NIST đã dùng làm chuỗi bốc đề ở từng lần thi.
# Chỉ dùng thư viện chuẩn của Python. Bản 1 (dùng ngày 19/11) giữ trong kiem_tra_nist_ban1_19_11.py.
# Bản 2 sửa: giờ trong nhật ký được hiểu theo múi giờ của máy nhóm lúc thi (mặc định +07:00), nên chạy trên máy
# đặt múi giờ khác (UTC, châu Âu, Colab...) vẫn ra đúng; bản 1 khi đó báo sai cả 12 lần.
#
#   python D:\doan\phong_thi\kiem_tra_nist.py                so với các số NIST đã lưu trong D:\doan\phong_thi\nist\
#   python D:\doan\phong_thi\kiem_tra_nist.py --truc-tuyen   so thêm với beacon.nist.gov (cần mạng)
#   --mui-gio +07:00   múi giờ của máy đã ghi nhật ký (mặc định +07:00, giờ Việt Nam)
#
# Với mỗi lần thi trong nhật ký kho thi: chuỗi người chấm phải có dạng nist-<chain>-<pulse>:<128 ký tự hex>, phải khớp
# đúng số NIST (outputValue) của pulse đó, và pulse đó phải phát SAU lúc module công bố mã cam kết (giờ ghi trong nhật ký).
# Giờ gửi tin cam kết thì máy không kiểm tra được: đối chiếu cột "phút NIST" với tin nhắn mà người nhận đang giữ.
# Chỉ ĐỌC nhật ký và các tệp NIST đã lưu; kết quả ghi vào nist\kiem_tra_nist_<kho>_<thời điểm>.txt
import argparse, datetime, glob, json, os, re, sys, urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

D = os.environ.get("DOAN_DIR", r"D:\doan")
J = os.path.join
GOC = J(D, "phong_thi")
NIST_DIR = J(GOC, "nist")
URL = "https://beacon.nist.gov/beacon/2.0/chain/{}/pulse/{}"
MAU = re.compile(r"^nist-(\d+)-(\d+):([0-9A-Fa-f]{128})$")


def doc_nhat_ky(kho):
    p = J(GOC, kho, "nhat_ky.jsonl")
    if not os.path.exists(p):
        sys.exit(f"DỪNG: không thấy {p}")
    buoc = {}
    with open(p, encoding="utf-8") as f:
        for dong in f:
            if dong.strip():
                e = json.loads(dong)
                nd = e["noi_dung"]
                if isinstance(nd, dict) and "lan" in nd:
                    buoc.setdefault(nd["lan"], {})[e["loai"]] = e
    return buoc


def pulse_da_luu(kho, lan, chain, pulse):
    p = J(NIST_DIR, f"{kho}_lan_{lan:03d}_nist_{chain}_{pulse}.json")
    if not os.path.exists(p):
        khac = glob.glob(J(NIST_DIR, f"*_nist_{chain}_{pulse}.json"))
        if not khac:
            return None, None
        p = khac[0]
    with open(p, encoding="utf-8") as f:
        return json.load(f)["pulse"], os.path.basename(p)


def pulse_tren_mang(chain, pulse):
    req = urllib.request.Request(URL.format(chain, pulse), headers={"Accept": "application/json", "User-Agent": "phong-thi-kin"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))["pulse"]


def main():
    ap = argparse.ArgumentParser(description="Kiểm tra số NIST đã dùng ở từng lần thi")
    ap.add_argument("--kho", default="that")
    ap.add_argument("--truc-tuyen", action="store_true", help="so thêm với beacon.nist.gov")
    ap.add_argument("--mui-gio", default="+07:00", help="múi giờ của máy đã ghi nhật ký, ví dụ +07:00")
    a = ap.parse_args()
    m_tz = re.match(r"^([+-])(\d{1,2}):?(\d{2})?$", a.mui_gio.strip())
    if not m_tz:
        sys.exit("DỪNG: --mui-gio phải có dạng +07:00")
    TZ = datetime.timezone((1 if m_tz.group(1) == "+" else -1) * datetime.timedelta(hours=int(m_tz.group(2)), minutes=int(m_tz.group(3) or 0)))
    buoc = doc_nhat_ky(a.kho)
    dong_in, so_dat, so_lan = [], 0, 0
    tieu_de = (f"{'lần':>4} {'đề':7} {'pulse':>8} {'phút NIST':>9} {'cam kết lúc':>11} {'trước NIST':>10} "
               f"{'khớp số lưu':>11}" + (f" {'khớp mạng':>9}" if a.truc_tuyen else "") + "  kết luận")
    for lan in sorted(buoc):
        b = buoc[lan]
        if "nhan_so" not in b:
            dong_in.append(f"{lan:>4} {'-':7} {'-':>8} {'-':>9} {'-':>11} {'-':>10} {'-':>11}"
                           + (f" {'-':>9}" if a.truc_tuyen else "") + "  (hủy hoặc chưa nhận chuỗi, không tính)")
            continue
        so_lan += 1
        de = b.get("boc_de", {}).get("noi_dung", {}).get("de", "?")
        t = b["nhan_so"]["noi_dung"]["t"]
        ck = datetime.datetime.fromisoformat(b["cam_ket"]["luc"])
        ck = (ck.replace(tzinfo=TZ) if ck.tzinfo is None else ck).astimezone(TZ)   # giờ máy nhóm, không theo máy đang kiểm tra
        m = MAU.match(t.strip())
        if not m:
            dong_in.append(f"{lan:>4} {de:7} {'-':>8} {'-':>9} {ck:%H:%M:%S} {'-':>10} {'-':>11}"
                           + (f" {'-':>9}" if a.truc_tuyen else "") + "  CHUỖI KHÔNG PHẢI SỐ NIST")
            continue
        chain, pulse, val = int(m.group(1)), int(m.group(2)), m.group(3).upper()
        p, tep = pulse_da_luu(a.kho, lan, chain, pulse)
        khop_luu = None if p is None else (p["outputValue"].upper() == val and int(p["pulseIndex"]) == pulse)
        khop_mang = None
        if a.truc_tuyen:
            try:
                q = pulse_tren_mang(chain, pulse)
                khop_mang = q["outputValue"].upper() == val and int(q["pulseIndex"]) == pulse
                p = p or q
            except Exception as ex:
                khop_mang = f"lỗi mạng ({type(ex).__name__})"
        if p is None:
            dong_in.append(f"{lan:>4} {de:7} {pulse:>8} {'?':>9} {ck:%H:%M:%S} {'?':>10} {'không có':>11}"
                           + (f" {str(khop_mang):>9}" if a.truc_tuyen else "") + "  CHƯA KIỂM ĐƯỢC (chạy --truc-tuyen)")
            continue
        phat = datetime.datetime.fromisoformat(p["timeStamp"].replace("Z", "+00:00")).astimezone(TZ)
        truoc = ck < phat
        if khop_luu is False or khop_mang is False:
            kl = "SAI: chuỗi KHÁC số NIST của pulse này"
        elif not truoc:
            kl = "SAI: số NIST phát TRƯỚC lúc cam kết"
        elif khop_luu or khop_mang is True:
            kl = "ĐẠT"
        else:
            kl = "CHƯA KIỂM ĐƯỢC"
        so_dat += kl == "ĐẠT"
        o_luu = "không có" if khop_luu is None else ("có" if khop_luu else "KHÔNG")
        o_mang = "có" if khop_mang is True else "KHÔNG" if khop_mang is False else str(khop_mang)
        dong_in.append(f"{lan:>4} {de:7} {pulse:>8} {phat:%H:%M}".ljust(30) + f" {ck:%H:%M:%S}".rjust(12)
                       + f" {'có' if truoc else 'KHÔNG':>10} {o_luu:>11}" + (f" {o_mang:>9}" if a.truc_tuyen else "")
                       + "  " + kl)
    ket = (f"KẾT LUẬN: {so_dat}/{so_lan} lần có chuỗi bốc đề đúng là số NIST, khớp số NIST"
           + (" trên beacon.nist.gov" if a.truc_tuyen else " đã lưu") + ", và phát sau lúc công bố mã cam kết.")
    nhac = (f"Giờ cam kết lấy từ nhật ký (đồng hồ máy nhóm, hiểu theo múi giờ {a.mui_gio}); mọi giờ in ra theo múi giờ đó. "
            "Bằng chứng ngoài là giờ gửi tin cam kết mà người nhận đang giữ: tin của mỗi lần phải gửi TRƯỚC 'phút NIST' "
            "của lần đó.")
    out = ["KIỂM TRA SỐ NIST - kho " + a.kho + " - " + datetime.datetime.now().isoformat(timespec="seconds"), "",
           tieu_de] + dong_in + ["", ket, nhac]
    print("\n".join(out))
    os.makedirs(NIST_DIR, exist_ok=True)
    tep_kq = J(NIST_DIR, f"kiem_tra_nist_{a.kho}_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(tep_kq, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("Đã lưu:", tep_kq)
    return 0 if so_dat == so_lan else 2


if __name__ == "__main__":
    sys.exit(main())
