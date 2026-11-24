import json, os, subprocess, sys

QMAX = 50   # phải bằng QMAX trong gateway_cli.py


def log_names(rate, extra_ms):
    """Tên file nhật ký và tóm tắt của phiên chạy từ ứng dụng (khác tên phiên chạy bằng dòng lệnh)."""
    tag = (f"_x{int(extra_ms)}" if extra_ms else "") + "_live"
    core = f"rate{int(rate)}{tag}"
    return f"gateway_log_{core}.jsonl", f"gateway_summary_{core}.json"


def log_names_file(rate):
    """Tên nhật ký và tóm tắt của phiên phát lại một tệp tải lên (gateway_cli.py ghi vào thư mục riêng)."""
    return f"gateway_log_file_rate{int(rate)}.jsonl", f"gateway_summary_file_rate{int(rate)}.json"


def start(cli_path, data_dir, rate, n, extra_ms, input_path=None, out_dir=None):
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
    return p, out, out_path


def read_progress(log_path):
    """Đọc nhật ký đang được ghi. Trả về None nếu chưa có file."""
    if not os.path.exists(log_path):
        return None
    det, exp = [], []
    try:
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except Exception:
                    continue   # dòng cuối có thể đang ghi dở
                (det if e.get("type") == "detect" else exp).append(e)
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
        "pending": max(queued - len(exp), 0),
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
