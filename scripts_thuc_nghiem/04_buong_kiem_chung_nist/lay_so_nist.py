# lay_so_nist.py - LẤY SỐ NIST cho một lần thi (chạy ở TERMINAL THỨ HAI, trong lúc terminal thứ nhất đang chờ chuỗi).
#
#   python D:\doan\phong_thi\lay_so_nist.py
#
# 1. Đọc nhật ký kho thi, tìm lần thi đang chờ chuỗi (đã công bố mã cam kết, chưa nhận chuỗi).
# 2. Chọn phút NIST = bây giờ + 3 phút (làm tròn lên), in sẵn tin nhắn gửi thầy: mã cam kết + phút NIST sẽ dùng.
# 3. Chờ tới phút đó, lấy đúng số NIST Randomness Beacon phát lúc đó (beacon.nist.gov), kiểm tra mốc giờ,
#    lưu bản gốc vào D:\doan\phong_thi\nist\ để ai cũng tra lại được.
# 4. In chuỗi để dán vào terminal đang thi:  nist-<chainIndex>-<pulseIndex>:<outputValue 128 ký tự>
# Script chỉ ĐỌC nhật ký kho thi, không ghi gì vào kho thi.
import argparse, datetime, json, os, subprocess, sys, time, urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

D = os.environ.get("DOAN_DIR", r"D:\doan")
J = os.path.join
GOC = J(D, "phong_thi")
LUU = J(GOC, "nist")
URL = "https://beacon.nist.gov/beacon/2.0/pulse/time/{}"
VACH = "=" * 72


class Dung(Exception):
    pass


def chep(text):
    """Chép vào bộ nhớ tạm (clipboard) của Windows để chỉ cần Ctrl+V; không chép được thì trả về False."""
    if os.name != "nt":
        return False
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $env:PHONG_THI_CHEP"],
                       env=dict(os.environ, PHONG_THI_CHEP=text), check=True, timeout=20, capture_output=True)
        return True
    except Exception:
        return False


def lan_dang_cho(kho):
    p = J(GOC, kho, "nhat_ky.jsonl")
    if not os.path.exists(p):
        raise Dung(f"không thấy nhật ký {p}")
    buoc = {}
    with open(p, encoding="utf-8") as f:
        for dong in f:
            if dong.strip():
                e = json.loads(dong)
                nd = e["noi_dung"]
                if isinstance(nd, dict) and "lan" in nd:
                    buoc.setdefault(nd["lan"], {})[e["loai"]] = nd
    cho = [lan for lan, b in buoc.items() if "cam_ket" in b and not ({"nhan_so", "huy"} & set(b))]
    if not cho:
        raise Dung("chưa có lần thi nào đang chờ chuỗi. Ở terminal thứ nhất, chạy lệnh thi trước, "
                   "đợi hiện MÃ CAM KẾT, rồi mới chạy script này.")
    lan = max(cho)
    return lan, buoc[lan]["cam_ket"]["c"]


def lay_pulse(phut):
    """Lấy đúng số NIST phát lúc `phut`; thử lại tới khi NIST công bố (tối đa khoảng 3 phút)."""
    ms = int(phut.timestamp() * 1000)
    can = phut.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:00.000Z")
    url = URL.format(ms)
    loi = ""
    for _ in range(18):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "phong-thi-kin"})
            with urllib.request.urlopen(req, timeout=20) as r:
                tho = r.read().decode("utf-8")
            p = json.loads(tho)["pulse"]
            if p.get("timeStamp") == can and len(p.get("outputValue", "")) == 128:
                return p, tho, url
            loi = f"NIST trả về số lúc {p.get('timeStamp')}, cần số lúc {can}"
        except Exception as ex:
            loi = f"{type(ex).__name__}: {ex}"
        print(f"  chưa lấy được ({loi}); thử lại sau 10 giây...", flush=True)
        time.sleep(10)
    raise Dung(f"không lấy được số NIST lúc {can} ({loi}).\n  Cách tay: mở trình duyệt vào {url}\n"
               "  rồi gõ vào terminal đang thi chuỗi dạng nist-<chainIndex>-<pulseIndex>:<outputValue>")


def main():
    ap = argparse.ArgumentParser(description="Lấy số NIST cho lần thi đang chờ chuỗi")
    ap.add_argument("--kho", default="that")
    ap.add_argument("--phut", help="tự chọn phút NIST dạng HH:MM (giờ máy, hôm nay); mặc định bây giờ + 3 phút")
    ap.add_argument("--thu-mang", action="store_true", help="chỉ thử lấy số NIST mới nhất để kiểm tra mạng")
    ap.add_argument("--lay-lai", metavar="HH:MM",
                    help="lấy lại số NIST của phút ĐÃ báo thầy (khi script bị dừng giữa chừng); không soạn tin mới")
    a = ap.parse_args()
    if a.thu_mang:
        url = "https://beacon.nist.gov/beacon/2.0/pulse/last"
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "phong-thi-kin"})
            with urllib.request.urlopen(req, timeout=20) as r:
                p = json.loads(r.read().decode("utf-8"))["pulse"]
        except Exception as ex:
            raise Dung(f"không kết nối được NIST ({type(ex).__name__}: {ex}). Thử mở trình duyệt vào {url}")
        luc = datetime.datetime.fromisoformat(p["timeStamp"].replace("Z", "+00:00")).astimezone()
        print(f"MẠNG ĐẠT: lấy được số NIST mới nhất, pulse số {p['pulseIndex']}, phát lúc {luc:%H:%M} ngày {luc:%d/%m/%Y} "
              f"(giờ máy), dài {len(p['outputValue'])} ký tự")
        return
    lan, c = lan_dang_cho(a.kho)
    bay_gio = datetime.datetime.now().astimezone()
    if a.phut or a.lay_lai:
        h, m = (int(x) for x in (a.lay_lai or a.phut).split(":"))
        phut = bay_gio.replace(hour=h, minute=m, second=0, microsecond=0)
    else:
        t = bay_gio + datetime.timedelta(minutes=3)
        phut = t.replace(second=0, microsecond=0) + (datetime.timedelta(minutes=1) if (t.second or t.microsecond) else datetime.timedelta(0))
    if not a.lay_lai and phut < bay_gio + datetime.timedelta(minutes=1):
        raise Dung("phút NIST phải sau bây giờ ít nhất 1 phút")
    hhmm, ngay = phut.strftime("%H:%M"), phut.strftime("%d/%m/%Y")
    utc = phut.astimezone(datetime.timezone.utc).strftime("%H:%M")
    lech = phut.utcoffset()
    mui = "giờ Việt Nam" if lech == datetime.timedelta(hours=7) else f"giờ máy, lệch UTC {lech}"
    if a.lay_lai:
        print(VACH)
        print(f"LẤY LẠI số NIST phát lúc {hhmm} ngày {ngay} ({mui}) cho lần thi {lan}, mã cam kết {c[:16]}…")
        print(f"Chỉ dùng khi tin báo thầy phút {hhmm} cho lần {lan} ĐÃ GỬI TRƯỚC {hhmm}. Không soạn tin mới.")
        print(VACH, flush=True)
    else:
        bao_thay(a.kho, lan, c, hhmm, ngay, mui, utc)
    while True:
        con = (phut - datetime.datetime.now().astimezone()).total_seconds() + 5
        if con <= 0:
            break
        print(f"  chờ tới {hhmm}: còn {int(con)} giây", flush=True)
        time.sleep(min(15, con))
    p, tho, url = lay_pulse(phut)
    os.makedirs(LUU, exist_ok=True)
    tep = J(LUU, f"{a.kho}_lan_{lan:03d}_nist_{p['chainIndex']}_{p['pulseIndex']}.json")
    with open(tep, "w", encoding="utf-8") as f:
        f.write(tho)
    chuoi = f"nist-{p['chainIndex']}-{p['pulseIndex']}:{p['outputValue']}"
    print(VACH)
    print(f"Số NIST phát lúc {hhmm} ({mui}) = {p['timeStamp']} (giờ quốc tế), pulse số {p['pulseIndex']}")
    print(f"Tra lại: {p.get('uri') or url}   | đã lưu: {tep}")
    print("CHUỖI ĐỂ DÁN VÀO TERMINAL ĐANG THI:")
    print()
    print(chuoi)
    print()
    if chep(chuoi):
        print("-> ĐÃ CHÉP SẴN chuỗi trên: bấm chuột vào terminal đang thi, nhấn Ctrl+V rồi Enter.")
    else:
        print("-> Bôi đen cả chuỗi trên (kể cả phần bị xuống dòng), Ctrl+C, bấm vào terminal đang thi, Ctrl+V, Enter.")
    print(VACH)


def bao_thay(kho, lan, c, hhmm, ngay, mui, utc):
    print(VACH)
    print(f"LẦN THI {kho.upper()} số {lan} đang chờ chuỗi. GỬI THẦY TIN SAU NGAY BÂY GIỜ (trước {hhmm}):")
    print()
    tin = f"Lần {lan} - mã cam kết: {c}. Chuỗi bốc đề là số NIST Beacon phát lúc {hhmm} ngày {ngay} ({mui}, {utc} UTC)."
    print(tin)
    print()
    if chep(tin):
        print("-> ĐÃ CHÉP SẴN tin nhắn trên: mở Zalo chat với thầy, nhấn Ctrl+V rồi gửi.")
    else:
        print("-> Bôi đen cả dòng tin nhắn trên, Ctrl+C, rồi dán vào Zalo gửi thầy.")
    print(f"Nếu tới {hhmm} mà chưa gửi được tin: KHÔNG dán chuỗi. Ở terminal đang thi nhấn Ctrl+C, rồi chạy lại lệnh thi.")
    print("Trong lúc chờ, ĐỪNG nhấn Ctrl+C ở cửa sổ này (sẽ dừng script). Lỡ dừng: chạy lại với --lay-lai " + hhmm)
    print(VACH, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Dung as e:
        print("\nDỪNG:", e)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nĐã dừng. Nếu ĐÃ gửi thầy tin báo phút NIST: chạy lại với --lay-lai HH:MM (đúng phút đã báo). "
              "Nếu CHƯA gửi: chạy lại như thường.")
        sys.exit(1)
