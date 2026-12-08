import json, os, subprocess, sys

QMAX = 50   # phải bằng QMAX trong gateway_cli.py


# ---- (gom_demo_len_web) Bản web: mỗi lúc chỉ một gateway trên máy chủ dùng chung. Trên máy nhóm các hàm này không làm gì.
import time as _time_gw


def _web():
    return os.environ.get("XAIIDS_WEB") == "1"


def _tep_khoa(data_dir):
    return os.path.join(data_dir, ".gateway_web_dang_chay.json")


def _ghi_khoa(data_dir, pid, rate, n):
    if not _web():
        return
    du_kien = float(n) / max(float(rate), 1.0) * 1.6 + 30.0      # máy chủ web chạy chậm hơn tốc độ đặt
    try:
        with open(_tep_khoa(data_dir), "w", encoding="utf-8") as f:
            json.dump({"pid": int(pid), "t0": _time_gw.time(), "du_kien_giay": du_kien}, f)
    except OSError:
        pass


def ban_khac(data_dir):
    """Bản web: trả lời nhắn nếu một gateway khác còn đang chạy trên máy chủ; ngược lại trả None."""
    if not _web():
        return None
    try:
        with open(_tep_khoa(data_dir), encoding="utf-8") as f:
            k = json.load(f)
        pid, t0, du_kien = int(k["pid"]), float(k["t0"]), float(k.get("du_kien_giay", 600))
    except Exception:
        return None
    da_chay = _time_gw.time() - t0
    if da_chay > max(1800.0, 3 * du_kien):          # khóa quá cũ: coi như đã hết
        return None
    try:
        import psutil
        pr = psutil.Process(pid)
        if pr.status() == psutil.STATUS_ZOMBIE or not any("gateway_cli" in str(a) for a in pr.cmdline()):
            return None
    except Exception:
        return None
    con = max(0.0, du_kien - da_chay)
    return ("Máy chủ web đang chạy một gateway khác (có người xem khác vừa bấm chạy). Bản web chỉ cho chạy một gateway "
            "mỗi lúc để các phiên không ghi đè nhật ký của nhau và máy chủ miễn phí không quá tải. "
            + (f"Thử lại sau khoảng {int(con // 60) + 1} phút." if con > 0 else "Thử lại sau ít phút."))


def log_names(rate, extra_ms):
    """Tên file nhật ký và tóm tắt của phiên chạy từ ứng dụng (khác tên phiên chạy bằng dòng lệnh)."""
    tag = (f"_x{int(extra_ms)}" if extra_ms else "") + "_live"
    core = f"rate{int(rate)}{tag}"
    return f"gateway_log_{core}.jsonl", f"gateway_summary_{core}.json"


def log_names_file(rate):
    """Tên nhật ký và tóm tắt của phiên phát lại một tệp tải lên (gateway_cli.py ghi vào thư mục riêng)."""
    return f"gateway_log_file_rate{int(rate)}.jsonl", f"gateway_summary_file_rate{int(rate)}.json"


def start(cli_path, data_dir, rate, n, extra_ms, input_path=None, out_dir=None):
    _ban = ban_khac(data_dir)
    if _ban:
        raise RuntimeError(_ban)
    env = dict(os.environ)
    env["XAIIDS_DIR"] = data_dir
    env["GW_TAG"] = "_live"
    env["PYTHONIOENCODING"] = "utf-8"
    out_path = os.path.join(data_dir, "gateway_live_stdout.txt")
    if input_path:
        env["GW_INPUT"] = input_path
        env["GW_OUT_DIR"] = out_dir or os.path.dirname(input_path)
        os.makedirs(env["GW_OUT_DIR"], exist_ok=True)
        out_path = os.path.join(env["GW_OUT_DIR"], "gateway_file_stdout.txt")
    out = open(out_path, "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, cli_path, str(rate), str(n), str(extra_ms)],
                         cwd=os.path.dirname(cli_path), env=env, stdout=out, stderr=subprocess.STDOUT)
    _ghi_khoa(data_dir, p.pid, rate, n)
    return p, out, out_path


def log_names_khoa(rate, extra_ms):
    """07/12 (lần 13): tên nhật ký và tóm tắt của phiên chạy từ ứng dụng trên HGB_B đã khóa (gateway_cli.py, GW_KHOA=1)."""
    tag = (f"_x{int(extra_ms)}" if extra_ms else "") + "_live"
    core = f"khoa_rate{int(rate)}{tag}"
    return f"gateway_log_{core}.jsonl", f"gateway_summary_{core}.json"


def start_khoa(cli_path, lock_dir, input_path, out_dir, rate, n, extra_ms, sha256, web_lock_dir, nguon=None):
    """07/12 (lần 13): chạy gateway trên HGB_B đã khóa: mô hình lock_dir/model_HGB_B.joblib (gateway so SHA-256 với sha256
    trước khi nạp, lệch thì dừng), phát lại input_path (tệp mẫu tập kiểm định hoặc tệp tải lên), nhật ký ghi vào out_dir.
    web_lock_dir: thư mục giữ khóa "một gateway mỗi lúc" của bản web (dùng chung với gateway sơ bộ)."""
    _ban = ban_khac(web_lock_dir)
    if _ban:
        raise RuntimeError(_ban)
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ)
    env.update({"XAIIDS_DIR": lock_dir, "GW_INPUT": input_path, "GW_OUT_DIR": out_dir, "GW_KHOA": "1",
                "GW_KHOA_SHA256": sha256, "GW_TAG": "_live", "PYTHONIOENCODING": "utf-8"})
    if nguon:
        env["GW_NGUON"] = nguon
    out_path = os.path.join(out_dir, "gateway_khoa_stdout.txt")
    out = open(out_path, "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, cli_path, str(rate), str(n), str(extra_ms)],
                         cwd=os.path.dirname(cli_path), env=env, stdout=out, stderr=subprocess.STDOUT)
    _ghi_khoa(web_lock_dir, p.pid, rate, n)
    return p, out, out_path


def read_progress(log_path):
    """Đọc nhật ký đang được ghi. Trả về None nếu chưa có file. (07/12, lần 13: sự kiện explain_error của gateway bắt lỗi
    được đếm riêng, không tính là đã giải thích.)"""
    if not os.path.exists(log_path):
        return None
    det, exp, err = [], [], 0
    try:
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except Exception:
                    continue   # dòng cuối có thể đang ghi dở
                t = e.get("type")
                if t == "detect":
                    det.append(e)
                elif t == "explain":
                    exp.append(e)
                elif t == "explain_error":
                    err += 1
    except OSError:
        return None
    queued = sum(1 for e in det if e.get("explain") == "queued")
    dropped = sum(1 for e in det if e.get("explain") == "dropped")
    return {
        "processed": len(det),
        "alerts": sum(1 for e in det if e.get("alert")),
        "queued": queued,
        "dropped": dropped,
        "explained": len(exp),
        "errors": err,
        "pending": max(queued - len(exp) - err, 0),
        "detect_ms": [e["detect_ms"] for e in det],
        "last_explain": exp[-1] if exp else None,
        "last_alert": [e for e in det if e.get("alert")][-1] if any(e.get("alert") for e in det) else None,
    }


def tail_text(path, n=20):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""
