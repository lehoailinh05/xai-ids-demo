"""Thành phần giao diện dùng chung (phong cách trung tâm giám sát an ninh, nền tối).

Mọi con số hiển thị đều đọc từ file kết quả và nhật ký thật trong thư mục dữ liệu (XAIIDS_DIR: số sơ bộ; XAIIDS_XAI: kết quả
thực nghiệm trên mô hình khóa, 07/12); không có số minh họa.
Các hàm cũ (header, strip, section, note, alert_bar) giữ nguyên tên và cấu trúc HTML để các trang và script kiểm tra
độc lập (code_pipeline_v2/kiem_tra_doc_lap.py) vẫn đọc được.
"""
import datetime
import glob
import hashlib
import html
import json
import numbers
import os
import re
import time

import numpy as np
import pandas as pd
import streamlit as st

# ---------- Cấu hình đường dẫn tập trung ----------
DATA_DIR = os.environ.get("XAIIDS_DIR", r"D:\doan\processed")
SAMPLE_DIR = os.environ.get("XAIIDS_SAMPLES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_sample"))


def p(*names):
    return os.path.join(DATA_DIR, *names)


def doc_json(name, mac_dinh=None):
    try:
        with open(p(name), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return mac_dinh


def _main_model():
    """Tên mô hình chính ghi trong test_results.json (bản v1: HGB_B; bản v2: mô hình chọn lại trên validation)."""
    return (doc_json("test_results.json") or {}).get("main_model", "HGB_B")


MAIN = _main_model()
MODEL_FILE = f"model_{MAIN}.joblib"

# ---------- Cách ghi số kiểu Việt Nam (bản web 28/11): 0,7026 · 307.781 · 38,3% ----------
_DOI_DAU = str.maketrans({",": ".", ".": ","})
VN = {"decimal": ",", "thousands": "."}   # cho bảng pandas Styler: df.style.format(..., **ui.VN)


class _So:
    """Bọc một số để f-string ghi kiểu Việt Nam: f"{so(x):.4f}" -> 0,7026; f"{so(n):,}" -> 307.781.
    Giá trị không phải số (chuỗi, None) giữ nguyên như f-string thường."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __format__(self, spec):
        s = format(self.v, spec)
        return s.translate(_DOI_DAU) if isinstance(self.v, numbers.Number) else s


def so(v):
    return _So(v)


def so_gon(v):
    """Giá trị đặc trưng ghi gọn, kiểu Việt Nam: 37,51 · 0,004213 · 12.346 · 3 (bảng giải thích SHAP)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "–" if v is None else str(v)
    if x != x:
        return "–"
    s = f"{x:,.0f}" if abs(x) >= 1000 else (f"{x:.0f}" if x == int(x) else f"{x:.4g}")
    return s.translate(_DOI_DAU)


# 29/11: nhật ký gốc ghi trên máy Windows của nhóm có đường dẫn D:\doan\..., C:\Users\<tên>\AppData\Local\Temp\...
# Khi hiển thị thì rút gọn (tệp gốc không đổi, vẫn tải được nguyên văn).
_MAY_NHOM = [
    (re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s]+[\\/]AppData[\\/]Local[\\/]Temp(?=[\\/\s]|$)"), "<thư mục tạm>"),
    (re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s]+(?=[\\/\s]|$)"), "<thư mục người dùng>"),
    (re.compile(r"[A-Za-z]:[\\/]doan[\\/]"), ""),
    (re.compile(r"[A-Za-z]:[\\/]doan(?=[\s,.;:)\]|]|$)"), "<thư mục chuyên đề>"),
]


def ngan_may(s):
    """Rút gọn đường dẫn trên máy nhóm khi hiển thị: D:\\doan\\test_moi\\x -> test_moi\\x;
    C:\\Users\\<tên>\\AppData\\Local\\Temp\\y -> <thư mục tạm>\\y."""
    s = str(s)
    for mau, thay in _MAY_NHOM:
        s = mau.sub(thay, s)
    return s


_SO_CHAM = re.compile(r"(?<![\w.])(-?\d+)\.(\d+)(?![\w.])")


def so_trong_chu(s):
    """Số thập phân dấu chấm trong câu chữ do thư viện sinh ra (vd quy tắc LIME "0.00 < rst_flag_number <= 1.00")
    ghi lại bằng dấu phẩy. Không đụng tên tệp (x.csv) hay số phiên bản (1.2.3)."""
    return _SO_CHAM.sub(r"\1,\2", str(s))


_LOCALE_VN = {"number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["", " ₫"]}}


_LOCALE_DUNG = []


def _locale_dung():
    """Altair trên máy này nhận cấu hình locale không (kiểm một lần). Không nhận thì biểu đồ giữ cách ghi mặc định."""
    if not _LOCALE_DUNG:
        try:
            import altair as alt
            alt.Config(locale=_LOCALE_VN).to_dict()
            _LOCALE_DUNG.append(True)
        except Exception:
            _LOCALE_DUNG.append(False)
    return _LOCALE_DUNG[0]


def bd(chart):
    """Biểu đồ Altair ghi số kiểu Việt Nam ở trục và ô chú thích khi rê chuột (0,61; 1.234)."""
    if not _locale_dung():
        return chart
    try:
        import altair as alt
        c = chart.copy(deep=False)
        cfg = alt.Config() if c.config is alt.Undefined else c.config.copy(deep=True)
        cfg.locale = _LOCALE_VN
        c.config = cfg
        return c
    except Exception:
        return chart

# ---------- Bảng màu ----------
INK, MUTED, LINE = "#E6EDF3", "#8B98A8", "#1E2733"
NAVY, TEAL, BLUE = "#0B0F17", "#38BDF8", "#3B82F6"
ALERT, WARN, OK = "#EF4444", "#F59E0B", "#22C55E"
TONE = {"ok": OK, "alert": ALERT, "warn": WARN, "info": BLUE, "": INK}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{--bg:#0B0F17;--panel:#10161F;--panel2:#0D131B;--line:#1E2733;--ink:#E6EDF3;--muted:#8B98A8;--dim:#5F6B7A;
--blue:#3B82F6;--teal:#38BDF8;--ok:#22C55E;--warn:#F59E0B;--alert:#EF4444;--mono:'JetBrains Mono',ui-monospace,Consolas,monospace}
.stApp{background:var(--bg)}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input, .stApp textarea,
.stApp [data-testid="stTab"]{font-family:'Be Vietnam Pro','Segoe UI',system-ui,sans-serif}
.block-container{padding-top:1rem;padding-bottom:3rem;max-width:1480px}
[data-testid="stHeader"]{background:transparent;pointer-events:none}
[data-testid="stHeader"] button,[data-testid="stHeader"] a,[data-testid="stHeader"] [role="button"]{pointer-events:auto}
h1,h2,h3,h4{color:var(--ink);letter-spacing:-.01em}
/* ---------- thanh bên ---------- */
[data-testid="stSidebar"]{background:#0A0E15;border-right:1px solid var(--line)}
[data-testid="stSidebarNav"]::before{content:"XAI-IDS IoT";display:block;font-weight:700;font-size:1rem;color:var(--ink);
 padding:14px 16px 2px 58px;min-height:22px;
 background:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='34' height='34' viewBox='0 0 34 34'><rect x='.5' y='.5' width='33' height='33' rx='8' fill='%23111A26' stroke='%233B82F6'/><path d='M17 8l7 3v5c0 4.6-3 8.6-7 10-4-1.4-7-5.4-7-10v-5z' fill='none' stroke='%2393C5FD' stroke-width='1.6'/><path d='M14 17l2.2 2.2 4-4.2' fill='none' stroke='%2322C55E' stroke-width='1.6'/></svg>") no-repeat 14px 12px}
[data-testid="stSidebarNavItems"]::before{content:"Phát hiện xâm nhập IoT có giải thích";display:block;font-size:.74rem;color:var(--muted);
 padding:0 16px 14px 58px;margin:0 0 6px 0;border-bottom:1px solid var(--line)}
[data-testid="stNavSectionHeader"]{text-transform:uppercase;letter-spacing:.09em;font-size:.72rem !important;color:var(--dim) !important;font-weight:600}
[data-testid="stSidebarNavLink"]{border-radius:8px}
[data-testid="stSidebarNavLink"] span{color:var(--ink)}
[data-testid="stSidebarNavLink"][aria-current="page"]{background:#141C28;box-shadow:inset 3px 0 0 var(--blue)}
.may{border:1px solid var(--line);background:var(--panel2);border-radius:10px;padding:12px 14px;margin:14px 0 6px 0;font-size:.8rem;color:var(--muted)}
.may .r{display:flex;justify-content:space-between;align-items:center;margin:3px 0}
.may b{color:var(--ink);font-weight:600}
.may .m{font-family:var(--mono);color:var(--ink)}
.may .ok{color:var(--ok)} .may .warn{color:var(--warn)}
/* ---------- thanh trạng thái trên cùng ---------- */
.sbar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:6px 0 14px 0;margin-bottom:16px;border-bottom:1px solid var(--line)}
.sbar .sp{flex:1}
.lab{font-family:var(--mono);font-size:.8rem;font-weight:600;color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:4px 10px;background:var(--panel2)}
.st{display:inline-flex;align-items:center;gap:7px;font-size:.76rem;font-weight:600;letter-spacing:.04em;text-transform:uppercase;
 border:1px solid currentColor;border-radius:6px;padding:4px 10px;background:rgba(255,255,255,.02)}
.st .d{width:7px;height:7px;border-radius:50%;background:currentColor}
.st.ok{color:var(--ok)} .st.alert{color:var(--alert)} .st.warn{color:var(--warn)} .st.info{color:var(--teal)}
.sbl{font-size:.82rem;color:var(--muted)}
.bell{position:relative;display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;border:1px solid var(--line);
 border-radius:8px;color:var(--muted)}
.bell .n{position:absolute;top:-6px;right:-6px;background:var(--alert);color:#fff;font-size:.66rem;font-weight:700;border-radius:999px;padding:1px 5px}
a.bell{text-decoration:none;cursor:pointer} a.bell:hover{border-color:var(--teal)}
.bellbox{position:relative;display:inline-block}
.bellbox>summary{list-style:none;cursor:pointer}
.bellbox>summary::-webkit-details-marker{display:none}
.bellbox>summary:hover{border-color:var(--teal)}
.bellpanel{position:absolute;right:0;top:42px;width:340px;z-index:9999;background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:10px 12px;box-shadow:0 10px 30px rgba(0,0,0,.45);text-align:left}
.bellpanel .bh{font-size:.86rem;font-weight:700;color:var(--ink)}
.bellpanel .bs{font-size:.72rem;color:var(--muted);margin:2px 0 8px 0}
.bellpanel .bi{display:flex;align-items:center;gap:8px;padding:6px 0;border-top:1px solid var(--line);font-size:.8rem;color:var(--ink)}
.bellpanel .bd{width:7px;height:7px;border-radius:50%;background:var(--warn);flex:none}
.bellpanel .bt{flex:1}
.bellpanel .bp{font-family:var(--mono);color:var(--muted)}
.bellpanel .bm{font-size:.78rem;color:var(--muted);padding:6px 0;border-top:1px solid var(--line)}
.bellpanel .bf{display:block;margin-top:6px;padding-top:8px;border-top:1px solid var(--line);font-size:.8rem;color:var(--teal);text-decoration:none}
.who{display:flex;align-items:center;gap:10px}
.who .av{width:34px;height:34px;border-radius:50%;background:#1A2433;color:#93C5FD;display:flex;align-items:center;justify-content:center;font-size:.78rem;font-weight:700}
.who .t{font-size:.85rem;color:var(--ink);font-weight:600;line-height:1.15} .who .s{font-size:.74rem;color:var(--muted)}
/* ---------- tiêu đề trang ---------- */
.topbar{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;flex-wrap:wrap;margin:2px 0 18px 0}
.tb-title{font-size:1.75rem;font-weight:700;line-height:1.2;color:var(--ink)}
.tb-sub{margin-top:6px;font-size:.92rem;color:var(--muted);max-width:75ch;line-height:1.5}
.tb-facts{display:flex;gap:8px;flex-wrap:wrap}
.fact{display:flex;flex-direction:column;gap:1px;padding:6px 12px;border:1px solid var(--line);border-radius:8px;background:var(--panel2)}
.fk{font-size:.68rem;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.fv{font-size:.86rem;font-weight:600;color:var(--ink);font-family:var(--mono)}
/* ---------- thẻ số liệu ---------- */
.strip-t{font-size:.72rem;font-weight:600;color:var(--muted);margin:16px 0 0 2px;text-transform:uppercase;letter-spacing:.08em}
.strip, .bar{display:flex;flex-wrap:wrap;background:var(--panel);border:1px solid var(--line);border-radius:12px;margin:8px 0 16px 0;overflow:hidden}
.cell, .chip{flex:1 1 160px;padding:16px 20px;border-left:1px solid var(--line)}
.cell:first-child, .chip:first-child{border-left:none}
/* 28/11: dải ô số chia đều khi khung hẹp (6 ô thành 3 + 3), không để một ô lẻ một hàng */
.stripw{container-type:inline-size}
.strip{flex-wrap:nowrap}
.strip > .cell{flex:1 1 0;min-width:0;margin:-1px 0 0 -1px;border-left:1px solid var(--line);border-top:1px solid var(--line)}
.strip > .cell.big{flex:1.4 1 0}
.strip .cl, .strip .cv, .strip .cn{overflow-wrap:break-word}
@container (max-width: 640px){.strip.n4{flex-wrap:wrap} .strip.n4 > .cell, .strip.n4 > .cell.big{flex:1 1 calc(50% - 2px)}}
@container (max-width: 800px){.strip.n5{flex-wrap:wrap} .strip.n5 > .cell, .strip.n5 > .cell.big{flex:1 1 calc(33.33% - 2px)}}
@container (max-width: 960px){.strip.n6{flex-wrap:wrap} .strip.n6 > .cell, .strip.n6 > .cell.big{flex:1 1 calc(33.33% - 2px)}}
@container (max-width: 1100px){.strip.n7{flex-wrap:wrap} .strip.n7 > .cell, .strip.n7 > .cell.big{flex:1 1 calc(25% - 2px)}}
@container (max-width: 1240px){.strip.n8{flex-wrap:wrap} .strip.n8 > .cell, .strip.n8 > .cell.big{flex:1 1 calc(25% - 2px)}}
@container (max-width: 480px){.strip{flex-wrap:wrap} .strip > .cell, .strip > .cell.big{flex:1 1 calc(50% - 2px)}}
.cl, .chip .l{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;font-weight:600}
.cv, .chip .v{font-size:1.45rem;font-weight:700;color:var(--ink);font-variant-numeric:tabular-nums;line-height:1.3;margin-top:8px}
.cell.alert .cv, .chip.red .v{color:var(--alert)}
.cell.warn .cv{color:var(--warn)}
.cell.ok .cv{color:var(--ok)}
.cell.big{flex:1.4 1 220px;background:linear-gradient(135deg,rgba(34,197,94,.07),transparent)}
.cell.big.alert{background:linear-gradient(135deg,rgba(239,68,68,.10),transparent)}
.cell.big.warn{background:linear-gradient(135deg,rgba(245,158,11,.09),transparent)}
.cell.big .cv{font-size:1.75rem;display:flex;align-items:center;gap:10px}
.cell.big .cv::before{content:"";width:10px;height:10px;border-radius:50%;background:currentColor;flex:none}
.cn{font-size:.78rem;color:var(--muted);margin-top:4px}
/* ---------- khung, mục ---------- */
.sec{margin:22px 0 8px 0;padding-bottom:8px;border-bottom:1px solid var(--line)}
.sec-t{font-size:1.02rem;font-weight:600;color:var(--ink)}
.sec-d{font-size:.84rem;color:var(--muted);margin-top:2px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:0 0 16px 0}
.ph{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;padding-bottom:12px;margin-bottom:14px;border-bottom:1px solid var(--line)}
.pt{font-size:1rem;font-weight:600;color:var(--ink)} .ps{font-size:.8rem;color:var(--muted);margin-top:2px}
.lg{display:flex;gap:14px;flex-wrap:wrap;font-size:.76rem;color:var(--muted)} .lg i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}
.note{border:1px solid var(--line);border-left:4px solid var(--teal);background:var(--panel2);border-radius:8px;padding:10px 14px;margin:8px 0 14px 0;font-size:.88rem;color:var(--ink);line-height:1.55}
.note.warn{border-left-color:var(--warn)} .note.alert{border-left-color:var(--alert)} .note.ok{border-left-color:var(--ok)}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:.76rem;font-weight:600}
.steps{display:flex;gap:8px;align-items:center;margin:2px 0 10px 0;font-size:.86rem;flex-wrap:wrap;color:var(--muted)}
.step{padding:3px 12px;border-radius:999px;border:1px solid var(--line);background:var(--panel2);color:var(--muted)}
.step.on{background:#14223A;color:#BFDBFE;border-color:#1E3A8A}
/* ---------- sơ đồ luồng ---------- */
.flow{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));column-gap:20px;row-gap:40px;padding:18px 2px 6px 2px}
.fn{position:relative;background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:11px 11px 10px 11px;min-width:0}
.fn.lk::after{content:"";position:absolute;top:50%;right:-21px;width:20px;border-top:2px dashed var(--blue);opacity:.8}
.fn.up::before{content:"";position:absolute;left:50%;top:-41px;height:40px;border-left:2px dashed var(--ok);opacity:.7}
.fh{display:flex;align-items:center;gap:6px;font-size:.84rem;font-weight:600;color:var(--ink)}
.fh svg{flex:none;color:var(--muted)} .fh .tt{flex:1;min-width:0;overflow-wrap:anywhere}
.fh .d{width:8px;height:8px;border-radius:50%;flex:none}
.fm{font-family:var(--mono);font-size:.72rem;color:var(--muted);margin:6px 0 9px 0;line-height:1.45;overflow-wrap:anywhere}
.fb{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;font-family:var(--mono);font-size:.7rem;color:var(--muted)}
.fb .tr{flex:1 1 40px;height:4px;border-radius:3px;background:#1A2330;overflow:hidden} .fb .tr i{display:block;height:4px}
/* ---------- bảng trạng thái ML-IDS ---------- */
.box2{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--line);border-radius:10px;overflow:hidden;margin-bottom:6px}
.box2 > div{padding:12px 14px;background:var(--panel2)} .box2 > div + div{border-left:1px solid var(--line)}
.box2 .full{grid-column:1 / span 2;border-left:none !important;border-top:1px solid var(--line)}
.bl{font-size:.68rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;font-weight:600;margin-bottom:8px}
.bv{font-size:1.05rem;font-weight:700;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.bv .d{width:8px;height:8px;border-radius:50%;background:currentColor}
.tag{font-size:.68rem;font-weight:700;letter-spacing:.04em;border:1px solid currentColor;border-radius:5px;padding:1px 7px}
.mono{font-family:var(--mono)}
.kv{display:flex;justify-content:space-between;gap:12px;padding:9px 0;border-bottom:1px solid var(--line);font-size:.86rem}
.kv:last-child{border-bottom:none} .kv .k{color:var(--muted)} .kv .v{color:var(--ink);font-weight:600;font-family:var(--mono);text-align:right}
/* ---------- dòng thời gian ---------- */
.tl{border-left:2px solid var(--line);margin:6px 0 0 8px;padding-left:18px}
.tli{position:relative;padding:0 0 14px 0}
.tli::before{content:"";position:absolute;left:-25px;top:4px;width:10px;height:10px;border-radius:50%;background:var(--blue);border:2px solid var(--bg)}
.tli.ev::before{background:var(--alert)} .tli.lock::before{background:var(--ok)}
.tlt{font-family:var(--mono);font-size:.74rem;color:var(--muted)} .tlh{font-size:.9rem;color:var(--ink);font-weight:600} .tld{font-size:.8rem;color:var(--muted)}
/* ---------- thành phần Streamlit ---------- */
[data-testid="stTabs"] button[role="tab"]{font-weight:500;padding:8px 14px}
[data-testid="stTabs"] button[aria-selected="true"]{color:#93C5FD;font-weight:600}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:8px}
/* 28/11: nút của ô tải tệp ghi tiếng Việt (chữ "Upload" có sẵn của Streamlit) */
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"]{font-size:0 !important}
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] > *{display:none !important}
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"]::after{content:"Chọn tệp";font-size:.875rem;line-height:1.6}
/* 29/11: dòng phụ "20MB per file • ..." của Streamlit ghi tiếng Việt (bỏ qua nếu khung này có chứa nút) */
[data-testid="stFileUploaderDropzoneInstructions"]:not(:has(button)){font-size:0 !important}
[data-testid="stFileUploaderDropzoneInstructions"]:not(:has(button)) > *{display:none !important}
[data-testid="stFileUploaderDropzoneInstructions"]:not(:has(button))::after{content:"Tối đa 20 MB mỗi tệp";font-size:.82rem;color:var(--muted)}
[data-testid="stExpander"]{background:var(--panel);border-radius:10px}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]){background:var(--panel)}
[data-testid="stVerticalBlock"][height], [data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line) !important;border-radius:12px !important}
@keyframes xaiblink{0%,100%{opacity:1}50%{opacity:.45}}
.alertbar{display:flex;align-items:center;gap:12px;background:#7F1D1D;color:#FFFFFF;border:1px solid var(--alert);border-radius:8px;padding:12px 18px;margin:8px 0 14px 0;font-weight:600;font-size:.96rem}
.alertbar .dot{width:12px;height:12px;border-radius:50%;background:#FFFFFF;flex:none}
.alertbar.blink, .alertbar.blink .dot{animation:xaiblink 1.2s ease-in-out infinite}
.alertbar.calm{background:rgba(239,68,68,.08);color:#FCA5A5;border:1px solid var(--alert)}
.alertbar.calm .dot{background:var(--alert)}
/* ---------- cập nhật liên tục (trang Tổng quan) ---------- */
.stApp [data-stale="true"]{opacity:1 !important;transition:none !important}
@keyframes xaipulse{0%{box-shadow:0 0 0 0 currentColor}70%{box-shadow:0 0 0 7px rgba(0,0,0,0)}100%{box-shadow:0 0 0 0 rgba(0,0,0,0)}}
.st.nhay .d{animation:xaipulse 1.6s ease-out infinite}
.live{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 16px 12px 16px;margin:6px 0 14px 0}
.live .lr{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.live .lt{font-size:.86rem;color:var(--muted)} .live .lt b{color:var(--ink);font-weight:600}
.live .sp{flex:1}
.live .lc{font-family:var(--mono);font-size:.82rem;color:var(--muted)} .live .lc b{color:var(--ink);font-weight:600}
.live .clk{font-family:var(--mono);font-size:1.05rem;font-weight:600;color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:2px 10px;background:var(--panel2)}
.live .pg{height:4px;border-radius:3px;background:#1A2330;margin-top:11px;overflow:hidden}
.live .pg i{display:block;height:4px}
@keyframes xaidashx{to{background-position:10px 0}}
@keyframes xaidashy{to{background-position:0 10px}}
.flow.chay .fn.lk::after{border-top:none;height:2px;margin-top:-1px;opacity:1;
 background:repeating-linear-gradient(90deg,var(--blue) 0 6px,transparent 6px 10px);background-size:10px 2px;animation:xaidashx .45s linear infinite}
.flow.chay .fn.up::before{border-left:none;width:2px;margin-left:-1px;opacity:.9;
 background:repeating-linear-gradient(180deg,var(--ok) 0 6px,transparent 6px 10px);background-size:2px 10px;animation:xaidashy .45s linear infinite}
.fn.hot{border-color:rgba(239,68,68,.55);box-shadow:0 0 0 1px rgba(239,68,68,.2),0 0 18px rgba(239,68,68,.16)}
.fn.hot .fh .d{animation:xaipulse 1.6s ease-out infinite}
.feed{font-family:var(--mono);font-size:.76rem;border:1px solid var(--line);border-radius:8px;background:#0A0F16;overflow:hidden}
.ev{display:grid;grid-template-columns:74px 54px 86px 58px minmax(0,1fr) 120px;gap:10px;align-items:center;padding:6px 12px;
 border-bottom:1px solid #141B25;color:var(--muted);white-space:nowrap}
.ev:last-child{border-bottom:none}
.ev > span{overflow:hidden;text-overflow:ellipsis}
.ev.h{font-family:'Be Vietnam Pro','Segoe UI',sans-serif;font-size:.66rem;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);background:var(--panel2)}
.ev .lb{font-weight:600} .ev .ms{color:var(--ink)}
.ev.a{background:rgba(239,68,68,.045)} .ev.a .lb{color:var(--alert)} .ev.b .lb{color:var(--ok)} .ev.x .lb{color:var(--teal)}
.ev.d .ms{color:var(--warn)}
.ev .th.ok{color:var(--ok)} .ev .th.sai{color:var(--warn)}
@keyframes xaiin{from{background-color:rgba(59,130,246,.24);transform:translateY(-3px)}to{transform:none}}
.ev.moi{animation:xaiin .9s ease-out}
.gauge{position:relative;margin:6px 0 2px 0}
.gauge .gz{display:flex;height:8px;border-radius:4px;overflow:hidden;opacity:.8}
.gauge .gz i{display:block;height:8px}
.gauge .gm{position:absolute;top:-4px;width:4px;height:16px;border-radius:2px;background:var(--ink);box-shadow:0 0 0 2px var(--panel);transform:translateX(-50%)}
.gl{position:relative;height:14px;margin-bottom:8px;font-family:var(--mono);font-size:.66rem;color:var(--dim)}
.gl span{position:absolute;transform:translateX(-50%)} .gl span:first-child{transform:none} .gl span:last-child{transform:translateX(-100%)}
@media (prefers-reduced-motion: reduce){.alertbar.blink, .alertbar.blink .dot, .st.nhay .d, .flow.chay .fn.lk::after,
 .flow.chay .fn.up::before, .fn.hot .fh .d, .ev.moi{animation:none}}
/* 28/11: sơ đồ luồng co theo khung chứa (kể cả khi mở thanh bên); chỉ cuộn ngang khi khung rất hẹp (điện thoại) */
.floww{container-type:inline-size}
@container (max-width: 820px){.flow{column-gap:12px;row-gap:34px} .fn{padding:9px 8px} .fh{font-size:.78rem;gap:4px}
 .fm{font-size:.66rem} .fb{font-size:.64rem} .fn.lk::after{right:-13px;width:12px} .fn.up::before{top:-35px;height:34px}}
@container (max-width: 560px){.flow{grid-template-columns:repeat(5,120px);overflow-x:auto}}
"""

# ---------- Biểu tượng (SVG nét, theo màu chữ) ----------
_I = {
    "db": "<ellipse cx='12' cy='5' rx='8' ry='3'/><path d='M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5'/><path d='M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3'/>",
    "router": "<rect x='3' y='13' width='18' height='7' rx='2'/><path d='M7 17h.01M11 17h.01'/><path d='M8 9a6 6 0 0 1 8 0M5 6a10 10 0 0 1 14 0'/>",
    "cpu": "<rect x='6' y='6' width='12' height='12' rx='2'/><path d='M9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4'/>",
    "queue": "<path d='M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01'/>",
    "log": "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><path d='M14 2v6h6M8 13h8M8 17h6'/>",
    "shap": "<path d='M3 20h18'/><rect x='5' y='11' width='3' height='9'/><rect x='10.5' y='6' width='3' height='14'/><rect x='16' y='14' width='3' height='6'/>",
    "check": "<path d='M12 2l8 3.5v5.5c0 5-3.4 9.4-8 11-4.6-1.6-8-6-8-11V5.5z'/><path d='M8.5 12l2.5 2.5 4.5-5'/>",
    "bell": "<path d='M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9'/><path d='M13.7 21a2 2 0 0 1-3.4 0'/>",
}


def icon(ten, size=16):
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.8' "
            f"stroke-linecap='round' stroke-linejoin='round'>{_I[ten]}</svg>")


def esc(x):
    return html.escape(str(x))


def page_config():
    try:
        st.set_page_config(page_title="XAI-IDS IoT", page_icon=":material/shield:", layout="wide")
    except Exception:
        pass


def inject_css():
    st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)


def header(title, subtitle="", facts=None):
    chips = "".join(
        f'<div class="fact"><span class="fk">{esc(k)}</span><span class="fv">{esc(v)}</span></div>'
        for k, v in (facts or []))
    st.markdown(
        f'<div class="topbar"><div class="tb-main"><div class="tb-title">{esc(title)}</div>'
        f'<div class="tb-sub">{esc(subtitle)}</div></div><div class="tb-facts">{chips}</div></div>',
        unsafe_allow_html=True)


def strip(items, title=None):
    """items: danh sách (nhãn, giá trị, ghi chú, sắc thái); sắc thái: info, alert, warn, ok, rỗng; thêm 'big' cho ô trạng thái."""
    cells = "".join(
        f'<div class="cell {esc(tone)}"><div class="cl">{esc(label)}</div>'
        f'<div class="cv">{esc(value)}</div>' + (f'<div class="cn">{esc(note)}</div>' if note else "") + "</div>"
        for label, value, note, tone in items)
    if title:
        st.markdown(f'<div class="strip-t">{esc(title)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="stripw"><div class="strip n{len(items)}">{cells}</div></div>', unsafe_allow_html=True)


def section(title, desc=""):
    d = f'<div class="sec-d">{esc(desc)}</div>' if desc else ""
    st.markdown(f'<div class="sec"><div class="sec-t">{esc(title)}</div>{d}</div>', unsafe_allow_html=True)


def note(text, kind="info"):
    st.markdown(f'<div class="note {esc(kind)}">{esc(text)}</div>', unsafe_allow_html=True)


def alert_bar(text, blink=True):
    cls = "alertbar blink" if blink else "alertbar calm"
    st.markdown(f'<div class="{cls}"><span class="dot"></span><span>{esc(text)}</span></div>', unsafe_allow_html=True)


def panel_head(title, sub="", right_html=""):
    return (f'<div class="ph"><div><div class="pt">{esc(title)}</div>' + (f'<div class="ps">{esc(sub)}</div>' if sub else "")
            + f"</div><div>{right_html}</div></div>")


def status_chip(text, tone="ok", live=False):
    return f'<span class="st {esc(tone)}{" nhay" if live else ""}"><span class="d"></span>{esc(text)}</span>'


def kv_rows(rows):
    return "".join(f'<div class="kv"><span class="k">{esc(k)}</span><span class="v" style="color:{TONE.get(t, INK)}">{esc(v)}</span></div>'
                   for k, v, t in rows)


# ---------- Phiên gateway (nhật ký thật) ----------
def ten_phien(fname):
    b = os.path.basename(str(fname))
    m = re.match(r"gateway_log_(GW\d+)_R(\d+)\.jsonl$", b)          # 07/12 (lần 13): phiên thực nghiệm mô hình khóa
    if m:
        return f"{m.group(1)} lần {m.group(2)} · {mo_ta_kich_ban(m.group(1))}"
    m = re.match(r"gateway_log_khoa_rate(\d+)((?:_x\d+)?)_live\.jsonl$", b)
    if m:
        return (f"{m.group(1)} dòng/s" + (f" · thử tải +{m.group(2)[2:]} ms" if m.group(2) else "")
                + " · chạy từ ứng dụng")
    core = b.replace("gateway_log_rate", "").replace(".jsonl", "")
    rate, _, tag = core.partition("_")
    parts = tag.split("_") if tag else []
    s = f"{rate} dòng/s"
    x = next((t[1:] for t in parts if t.startswith("x") and t[1:].isdigit()), None)
    if x:
        s += f" · thử tải +{x} ms"
    if "live" in parts:
        s += " · chạy từ ứng dụng"
    return s


def ds_phien():
    """Các nhật ký gateway, mới sửa trước."""
    return sorted(glob.glob(p("gateway_log_rate*.jsonl")), key=os.path.getmtime, reverse=True)


def phien_mac_dinh():
    """Phiên đang ghi (gateway trực tiếp) nếu có; nếu không, phiên đầu tiên theo tên (giống trang Giám sát Gateway,
    thường là 10 dòng/s – phiên dùng cho số liệu báo cáo), bỏ qua phiên thử tải giả lập (_x...)."""
    ds = ds_phien()
    if not ds:
        return None
    dang = [f for f in ds if dang_ghi(f)]
    if dang:
        return dang[0]
    thuong = sorted(f for f in ds if not any(t.startswith("x") and t[1:].isdigit() for t in os.path.basename(f)[:-6].split("_")))
    return (thuong or sorted(ds))[0]


def nhip_phien(path, S=None):
    """Số giây giữa hai dòng liên tiếp của phiên. Gateway phát dòng i vào lúc i/tốc độ kể từ đầu phiên; khi có tóm tắt
    thì dùng tốc độ thực (rows / stream_seconds), nếu chưa có thì dùng tốc độ đặt ghi trong tên file."""
    if S and S.get("rows") and S.get("stream_seconds"):
        return S["stream_seconds"] / S["rows"]
    r = _toc_do_tu_ten(path)
    return 1.0 / r if r else 0.1


def _toc_do_tu_ten(path):
    """Tốc độ đặt đọc từ tên nhật ký: gateway_log_rate10..., gateway_log_khoa_rate10..., gateway_log_GW02_R1 (theo kịch bản)."""
    b = os.path.basename(str(path))
    m = re.match(r"gateway_log_(GW\d+)_R\d+\.jsonl$", b)
    if m:
        try:
            return float(kich_ban_gw().get(m.group(1), {}).get("toc_do") or 0) or None
        except (TypeError, ValueError):
            return None
    m = re.match(r"gateway_log_(?:khoa_)?rate(\d+)", b)
    return float(m.group(1)) if m else None


def _chuan_hoa_tom_tat(S):
    """Tóm tắt phiên của gateway mô hình khóa (N_in, toc_do_dat, ...) được thêm các khóa của bản cũ (rows, rate_per_s, ...),
    để mọi trang đọc chung một kiểu. Không sửa tệp, không đổi số: chỉ đặt tên khác cho cùng giá trị."""
    if not isinstance(S, dict) or "N_in" not in S:
        return S
    S.setdefault("rows", S.get("N_in"))
    S.setdefault("rate_per_s", S.get("toc_do_dat"))
    S.setdefault("stream_seconds", S.get("thoi_gian_phat_lai_s"))
    S.setdefault("alerts", S.get("N_alert"))
    S.setdefault("counters", {"explained": S.get("N_exp") or 0, "dropped": S.get("N_drop") or 0,
                              "pending": S.get("ton_dong") or 0, "error": S.get("N_error") or 0})
    S.setdefault("ram_peak_mb", S.get("ram_dinh_mib"))
    S.setdefault("queue_max", S.get("hang_doi_toi_da"))
    S.setdefault("extra_explain_delay_ms", S.get("tre_them_ms") or 0)
    S.setdefault("explain_delay_ms", S.get("explain_e2e_ms"))
    S.setdefault("stream_far", S.get("luong_FAR"))
    S.setdefault("stream_detection", S.get("luong_ty_le_phat_hien"))
    return S


def gio_ghi(path, S=None, fmt="%d/%m %H:%M"):
    """Thời điểm ghi phiên: giờ bắt đầu ghi trong tóm tắt (phiên mô hình khóa); không có thì giờ sửa tệp.
    Trên web, Git không giữ giờ sửa tệp nên giờ bắt đầu trong tóm tắt mới là giờ thật của phiên."""
    t = (S or {}).get("bat_dau")
    if t:
        try:
            return datetime.datetime.fromisoformat(str(t)).strftime(fmt)
        except ValueError:
            pass
    try:
        return time.strftime(fmt, time.localtime(os.path.getmtime(path)))
    except OSError:
        return "–"


@st.cache_data(show_spinner=False, max_entries=16)
def doc_phien(path, mtime):
    det, exp = [], {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:            # dòng cuối có thể đang được ghi dở (phiên trực tiếp)
                continue
            if e.get("type") == "detect":
                det.append(e)
            elif e.get("type") == "explain":
                exp[e["id"]] = e
    d_, b_ = os.path.split(path)
    sp = os.path.join(d_, b_.replace("gateway_log_", "gateway_summary_").replace(".jsonl", ".json"))
    S = None
    if os.path.exists(sp):
        try:
            with open(sp, encoding="utf-8") as f:
                S = _chuan_hoa_tom_tat(json.load(f))
        except (OSError, ValueError):                  # tóm tắt đang được ghi (phiên trực tiếp vừa xong)
            S = None
    return pd.DataFrame(det), exp, S


def dang_ghi(path, giay=5):
    if path is not None and os.path.basename(str(path)).startswith("gateway_log_GW"):
        return False        # 18 phiên của thực nghiệm đã xong; trên web giờ sửa tệp là giờ tải mã về, không phải đang ghi
    try:
        return path is not None and time.time() - os.path.getmtime(path) < giay
    except OSError:
        return False


# ---------- 07/12 (lần 13): bộ số liệu mô hình khóa (thực nghiệm bổ sung T1–T5) ----------
# Kết quả chính của đề tài dùng thống nhất HGB_B đã khóa (huấn luyện trên tập tách theo tệp nguồn). Thư mục XAIIDS_XAI
# (mặc định du_lieu/khoa_xai) là bản chép kết quả thực nghiệm bổ sung 07/12 (D:\doan\khoa_xai, bỏ thư mục model và tệp zip);
# mô hình đọc ở XAIIDS_LOCK (tach_file) và được so SHA-256 với bản khóa trước khi dùng. Số sơ bộ (thăm dò, test cũ chia theo
# dòng) vẫn xem được khi chọn bộ số liệu "Sơ bộ" ở thanh bên. Không đụng niêm phong, điểm kiểm thử cuối, trang kiểm chứng.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
XAI_DIR = os.environ.get("XAIIDS_XAI", os.path.join(_APP_DIR, "du_lieu", "khoa_xai"))
LOCK_DIR = os.environ.get("XAIIDS_LOCK", r"D:\doan\tach_file")
SHA_KHOA = "308e1bff5443d10c690ad1146c4cc0a8940e5db3021c53caf7aa82345908c837"   # HGB_B đã khóa (config_lock.json)
BO_SO_LIEU = {"khoa": "Mô hình khóa (kết quả chính)", "so_bo": "Sơ bộ (thăm dò, test cũ)"}
_KB_MAC_DINH = {"GW01": (5, 0, False), "GW02": (10, 0, False), "GW03": (20, 0, False), "GW04": (50, 0, False),
                "GW05": (20, 300, False), "GW06": (20, 0, True)}
MAU_KHOA = {   # tệp mẫu của thực nghiệm (đều rút từ tập kiểm định của bản khóa, seed 42): tên hiển thị
    "xai_comparison_samples.csv": "240 cảnh báo đúng/sai (20 đúng + 10 sai mỗi lớp)",
    "xai_contrastive_samples.csv": "60 dòng đối chiếu hai lớp (DoS/DDoS, Benign/Recon)",
    "gateway_replay_samples.csv": "1.000 dòng phát lại gateway",
    "xai_global_samples.csv": "3.565 dòng SHAP toàn cục (tối đa 500 mỗi lớp)",
}


def px(*names):
    return os.path.join(XAI_DIR, *names)


@st.cache_data(show_spinner=False, max_entries=64)
def _doc_json_tep(path, mtime):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def doc_json_x(*names, mac_dinh=None):
    """Đọc một tệp JSON trong thư mục kết quả mô hình khóa (XAIIDS_XAI)."""
    p_ = px(*names)
    try:
        return _doc_json_tep(p_, os.path.getmtime(p_))
    except Exception:
        return mac_dinh


@st.cache_data(show_spinner=False, max_entries=64)
def _doc_csv_tep(path, mtime):
    return pd.read_csv(path, encoding="utf-8-sig")


def doc_csv_x(*names):
    """Đọc một bảng CSV kết quả (ghi UTF-8 có BOM) trong thư mục mô hình khóa; không có tệp thì trả None."""
    p_ = px(*names)
    try:
        return _doc_csv_tep(p_, os.path.getmtime(p_)).copy()
    except Exception:
        return None


def co_khoa():
    """Có bộ kết quả mô hình khóa (cấu hình thực nghiệm) trong XAIIDS_XAI không."""
    return os.path.exists(px("configs", "experiment_config.json"))


def cfg_khoa():
    return doc_json_x("configs", "experiment_config.json", mac_dinh={}) or {}


def thong_tin_khoa():
    """Phiên bản, mã nhận dạng mô hình, tập dữ liệu và thời điểm thực nghiệm của bộ số liệu mô hình khóa."""
    cfg = cfg_khoa()
    mh = cfg.get("mo_hinh") or {}
    mt = cfg.get("moi_truong") or {}
    sha = str(mh.get("sha256") or SHA_KHOA)
    tao = str(cfg.get("ngay_tao") or "")
    return {"ten": str(mh.get("ten") or "HGB_B đã khóa"), "sha": sha, "sha8": sha[:8],
            "n_iter": mh.get("n_iter", 407), "mib": mh.get("mib", 22.38), "so_dt": mh.get("n_features", 18),
            "ngay": str(cfg.get("ma_thuc_nghiem_ban") or "07/12/2026"), "ngay_tao": tao,
            "du_lieu": "CICIoT2023, tách theo tệp nguồn", "mau": "mẫu tập kiểm định của bản khóa",
            "python": mt.get("python", "?"), "sklearn": mt.get("scikit-learn", "?"), "shap": mt.get("shap", "?"),
            "lime": mt.get("lime", "?"), "co": bool(cfg)}


def mo_hinh_khoa_path():
    return os.path.join(LOCK_DIR, "model_HGB_B.joblib")


def dac_trung_khoa():
    """18 đặc trưng của bản khóa (selected_features.json trong LOCK_DIR; dự phòng: cấu hình thực nghiệm)."""
    try:
        return _doc_json_tep(os.path.join(LOCK_DIR, "selected_features.json"),
                             os.path.getmtime(os.path.join(LOCK_DIR, "selected_features.json")))["selected"]
    except Exception:
        return list(cfg_khoa().get("features") or [])


@st.cache_data(show_spinner=False, max_entries=8)
def _sha256_tep(path, mtime, size):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def kiem_mo_hinh_khoa():
    """('khop' | 'lech' | 'thieu', sha256 đọc được) của tệp mô hình trong LOCK_DIR so với SHA-256 của bản khóa."""
    p_ = mo_hinh_khoa_path()
    try:
        s_ = os.stat(p_)
    except OSError:
        return "thieu", ""
    got = _sha256_tep(p_, s_.st_mtime, s_.st_size)
    return ("khop" if got == thong_tin_khoa()["sha"] else "lech"), got


def ket_qua_cuoi():
    """Điểm kiểm thử cuối của HGB_B (tách theo tệp, chấm một lần), đọc nguyên văn từ cùng tệp với trang Kết quả cuối.
    Trả về dict {macro_f1, far, det} (số thực) hoặc None. Không tính lại, không sửa."""
    try:
        d = os.environ.get("XAIIDS_TEST", r"D:\doan\test_moi")
        R = _doc_json_tep(os.path.join(d, "test_results_theo_file.json"),
                          os.path.getmtime(os.path.join(d, "test_results_theo_file.json")))
        o = R["models"]["HGB_B"]["overall"]
        return {"macro_f1": float(o["macro_f1"]["value"]), "far": float(o["far"]["value"]),
                "det": float(o["det"]["value"])}
    except Exception:
        return None


def kich_ban_gw():
    """{mã: {toc_do, tre_them_ms, tat_xai}} của 6 kịch bản gateway, đọc ở experiment_config.json (dự phòng: bảng gốc)."""
    out = {k: {"toc_do": a, "tre_them_ms": b, "tat_xai": c} for k, (a, b, c) in _KB_MAC_DINH.items()}
    for kb in ((cfg_khoa().get("gateway") or {}).get("kich_ban") or []):
        if isinstance(kb, dict) and kb.get("ma"):
            out[str(kb["ma"])] = {"toc_do": kb.get("toc_do"), "tre_them_ms": kb.get("tre_them_ms") or 0,
                                  "tat_xai": bool(kb.get("tat_xai"))}
    return out


def mo_ta_kich_ban(ma):
    kb = kich_ban_gw().get(ma, {})
    s = f"{kb.get('toc_do', '?')} dòng/s"
    if kb.get("tat_xai"):
        return s + " · tắt XAI (đối chứng)"
    if kb.get("tre_them_ms"):
        return s + f" · thử tải +{int(kb['tre_them_ms'])} ms"
    return s + " · SHAP"


def la_phien_khoa(path):
    b = os.path.basename(str(path or ""))
    return b.startswith("gateway_log_GW") or b.startswith("gateway_log_khoa_")


def ds_phien_khoa():
    """Nhật ký gateway trên mô hình khóa: 18 phiên của thực nghiệm (GW01_R1 … GW06_R3, theo thứ tự kịch bản) rồi các phiên
    chạy từ ứng dụng (thư mục live, mới trước)."""
    tn = sorted(glob.glob(px("results", "gateway", "GW*_R*", "gateway_log_GW*_R*.jsonl")),
                key=lambda f: os.path.basename(f))
    try:
        app = sorted(glob.glob(px("live", "gateway_log_khoa_rate*.jsonl")), key=os.path.getmtime, reverse=True)
    except OSError:
        app = []
    return tn + app


def ds_phien_bo(bo=None):
    return ds_phien_khoa() if (bo or bo_so_lieu()) == "khoa" else ds_phien()


def phien_mac_dinh_bo(bo=None):
    """Phiên mặc định của bộ số liệu: đang ghi (gateway trực tiếp) nếu có; bộ khóa: GW02 lần 1 (10 dòng/s, SHAP)."""
    if (bo or bo_so_lieu()) != "khoa":
        return phien_mac_dinh()
    ds = ds_phien_khoa()
    if not ds:
        return None
    dang = [f for f in ds if dang_ghi(f)]
    if dang:
        return dang[0]
    return next((f for f in ds if os.path.basename(f) == "gateway_log_GW02_R1.jsonl"), ds[0])


def bo_so_lieu():
    """Bộ số liệu đang xem: 'khoa' (mặc định khi có kết quả mô hình khóa) hoặc 'so_bo'. Giữ qua các trang."""
    try:
        v = st.session_state.get("_bo_so_lieu")
    except Exception:
        v = None
    if v == "khoa" and not co_khoa():
        return "so_bo"
    return v if v in BO_SO_LIEU else ("khoa" if co_khoa() else "so_bo")


def the_bo_so_lieu(bo):
    """Thẻ ở thanh bên: phiên bản, mã nhận dạng mô hình, tập dữ liệu, thời điểm thực nghiệm của bộ số liệu đang xem."""
    if bo == "khoa":
        T = thong_tin_khoa()
        kq, _ = kiem_mo_hinh_khoa()
        trang_thai = {"khop": '<span class="ok">● SHA-256 khớp bản khóa</span>',
                      "lech": '<span class="warn">● SHA-256 KHÔNG khớp bản khóa</span>',
                      "thieu": '<span class="warn">● Thiếu tệp mô hình khóa</span>'}[kq]
        dong = [("Mô hình", f"HGB_B khóa · {T['n_iter']} vòng"), ("SHA-256", f"{T['sha8']}…"),
                ("Dữ liệu", "tách theo tệp"), ("Thực nghiệm", T["ngay"]),
                ("scikit-learn", str(T["sklearn"])), ("SHAP · LIME", f"{T['shap']} · {T['lime']}")]
    else:
        trang_thai = '<span class="warn">● Số thăm dò, không phải kết quả chính</span>'
        dong = [("Mô hình", f"{MAIN} · thăm dò"), ("Dữ liệu", "test cũ, chia dòng"),
                ("Đã chấm", "2 lần (28/10, 31/10)")]
    st.markdown('<div class="may">' + "".join(f'<div class="r"><span>{esc(k)}</span><span class="m">{esc(v)}</span></div>'
                                              for k, v in dong)
                + f'<div class="r">{trang_thai}</div></div>', unsafe_allow_html=True)


def chon_bo_so_lieu(ep=None):
    """Ô chọn bộ số liệu ở thanh bên của các trang Vận hành và An ninh AI; lựa chọn giữ khi chuyển trang.
    ep: buộc một bộ và khóa ô chọn (ví dụ khi gateway trực tiếp của bộ đó đang chạy). Trả về 'khoa' hoặc 'so_bo'."""
    hien = ep if ep in BO_SO_LIEU else bo_so_lieu()
    if hien == "khoa" and not co_khoa():
        hien = "so_bo"
    st.session_state["_bo_so_lieu"] = hien
    st.session_state["_bsl_o"] = hien       # đặt trước khi vẽ ô chọn: ô bị xóa trạng thái khi sang trang không có nó

    def _doi():
        st.session_state["_bo_so_lieu"] = st.session_state.get("_bsl_o", hien)

    with st.sidebar:
        st.radio("Bộ số liệu", list(BO_SO_LIEU), key="_bsl_o", format_func=BO_SO_LIEU.get, on_change=_doi,
                 disabled=bool(ep) or not co_khoa(),
                 help="Mô hình khóa: HGB_B đã khóa (SHA-256 308e1bff…), kết quả thực nghiệm bổ sung 07/12, là kết quả chính. "
                      "Sơ bộ: số thăm dò trên mô hình và test cũ chia theo dòng, giữ để đối chiếu. "
                      "Trang Kết quả cuối và hai trang kiểm chứng không đổi theo ô này.")
        the_bo_so_lieu(hien)
    return hien


NGUONG_DE_DOA = (0.10, 0.50)     # tỷ lệ cảnh báo trong 50 dòng gần nhất: < 10% bình thường, < 50% nghi ngờ, còn lại tấn công


def muc_de_doa(det, n=50):
    if det is None or len(det) == 0:
        return "CHƯA CÓ DỮ LIỆU", "info", 0, 0
    tail = det.tail(n)
    k, m = int(tail["alert"].sum()), len(tail)
    r = k / m
    if r < NGUONG_DE_DOA[0]:
        return "BÌNH THƯỜNG", "ok", k, m
    if r < NGUONG_DE_DOA[1]:
        return "NGHI NGỜ", "warn", k, m
    return "TẤN CÔNG", "alert", k, m


# ---------- Khung chung: thanh trạng thái, thanh bên ----------
def gateway_dang_chay():
    """Tiến trình gateway trực tiếp do ứng dụng khởi động (trang Tổng quan SOC hoặc Gateway trực tiếp), nếu đang chạy."""
    L = st.session_state.get("gw_live")
    return L if L and L["proc"].poll() is None else None


def ds_chuong(det, n=8):
    """Các cảnh báo cần người xem (xác suất dưới 0,6), mới nhất trước, để hiện trong chuông thông báo."""
    if det is None or len(det) == 0:
        return []
    x = det[det["alert"].to_numpy(bool) & (det["p"].to_numpy() < 0.6)].tail(n).iloc[::-1]
    return [[int(r.id), str(r.pred), float(r.p)] for r in x.itertuples()]


def chuong_html(thap, ds):
    """Chuông thông báo: bấm mở danh sách cảnh báo cần người xem (thẻ details, không cần JavaScript)."""
    if thap:
        dong = "".join(
            f'<div class="bi"><span class="bd"></span><span class="bt"><b>{esc(pred)}</b> · dòng #{i}</span>'
            f'<span class="bp">p = {so(p):.3f}</span></div>'.replace("p = 0.", "p = 0,").replace("p = 1.", "p = 1,")
            for i, pred, p in ds)
        them = (f'<div class="bm">… và {thap - len(ds)} cảnh báo khác</div>' if thap > len(ds) else "")
        than = dong + them
    else:
        than = '<div class="bm">Không có cảnh báo nào cần người xem.</div>'
    return (
        '<details class="bellbox"><summary class="bell" title="Bấm để xem các cảnh báo cần người xem">'
        + icon("bell", 17) + (f'<span class="n">{thap}</span>' if thap else "") + '</summary>'
        '<div class="bellpanel"><div class="bh">Cảnh báo cần người xem'
        + (f' <b>({thap})</b>' if thap else "") + '</div>'
        '<div class="bs">Xác suất của lớp dự đoán dưới 0,6; mới nhất xếp trước.</div>'
        + than +
        '<a class="bf" href="/Phan_tich_va_dieu_tra" target="_self">Mở trang Điều tra cảnh báo →</a></div></details>')


def _khoa_mo_hinh():
    """Mô hình chính đã khóa (tách theo tệp nguồn) trong config_lock.json: (tên, 8 ký tự đầu SHA-256)."""
    try:
        d = os.environ.get("XAIIDS_LOCK", r"D:\doan\tach_file")
        with open(os.path.join(d, "config_lock.json"), encoding="utf-8-sig") as f:
            m = json.load(f).get("models", {}).get("HGB_B", {})
        return "HGB_B", str(m.get("sha256", ""))[:8]
    except Exception:
        return "HGB_B", ""


def status_bar(nhom=None):
    """Thanh trạng thái trên cùng. Khi trang Tổng quan SOC đang phát lại hoặc chạy trực tiếp, trang đó ghi trạng thái tại
    thời điểm đang xem vào st.session_state['_sb'] và thanh này hiện đúng trạng thái đó; nếu không, đọc phiên mặc định.
    nhom="kiem_chung" (Kết quả cuối, Buồng kiểm chứng độc lập, Hộp đen công khai): các trang này chấm mô hình đã khóa,
    không xem phiên gateway, nên thanh chỉ ghi mô hình đã khóa và giờ, không có mức đe dọa và chuông thông báo."""
    if nhom == "kiem_chung":
        ten, ma = _khoa_mo_hinh()
        st.markdown(
            '<div class="sbar"><span class="lab">XAI-IDS · KIỂM CHỨNG</span>' + status_chip("Mô hình đã khóa", "ok")
            + '<span class="sbl">Mô hình</span><span class="lab" title="Mô hình chính đã khóa, huấn luyện trên tập tách '
            f'theo tệp nguồn; SHA-256 bắt đầu bằng {esc(ma)}">{esc(ten)} · tách theo tệp'
            + (f' · {esc(ma)}…' if ma else "") + '</span><span class="sp"></span>'
            f'<span class="lab" title="Giờ máy chạy demo">{time.strftime("%H:%M:%S")}</span>'
            '<span class="who"><span><div class="t">Chuyên đề tốt nghiệp</div></span></span></div>',
            unsafe_allow_html=True)
        return
    BO = bo_so_lieu()
    sb = st.session_state.get("_sb")
    if sb and time.time() - sb["ts"] < 4 and sb.get("bo", "so_bo") == BO:
        muc, tone, k, m, thap = sb["muc"], sb["tone"], sb["k"], sb["m"], sb["thap"]
        ds = sb.get("ds", [])
        gw = status_chip(sb["che_do"], sb["che_do_tone"], live=sb.get("live", False))
    else:
        path = phien_mac_dinh_bo(BO)
        try:
            det = doc_phien(path, os.path.getmtime(path))[0] if path else None
        except OSError:
            det = None
        muc, tone, k, m = muc_de_doa(det)
        thap = int(((det["alert"]) & (det["p"] < 0.6)).sum()) if det is not None and len(det) else 0
        ds = ds_chuong(det)
        gw = (status_chip("Gateway trực tiếp", "ok", live=True) if gateway_dang_chay() or dang_ghi(path)
              else status_chip("Phiên đã ghi", "info"))
    if BO == "khoa":
        # 07/12 (lần 13): ghi phiên bản, mã nhận dạng mô hình, tập dữ liệu và thời điểm thực nghiệm (mục 7 hướng dẫn T5)
        T = thong_tin_khoa()
        nhan = "XAI-IDS · MÔ HÌNH KHÓA"
        mo_hinh = (f'<span class="sbl">Mô hình</span><span class="lab" title="{esc(T["ten"])}, {T["n_iter"]} vòng boosting, '
                   f'SHA-256 {esc(T["sha"])}">HGB_B khóa · {esc(T["sha8"])}…</span>'
                   f'<span class="sbl">Dữ liệu</span><span class="lab" title="{esc(T["du_lieu"])}; luồng gateway và mẫu giải thích '
                   f'lấy từ tập kiểm định của bản khóa">tách theo tệp</span>'
                   f'<span class="sbl">Thực nghiệm</span><span class="lab" title="Thực nghiệm bổ sung T1–T5 trên mô hình khóa">'
                   f'{esc(T["ngay"])}</span>')
    else:
        TR = doc_json("test_results.json") or {}
        nhan = "XAI-IDS · DỮ LIỆU " + ("V2" if "test_opening_note" in TR else "THĂM DÒ")
        mo_hinh = f'<span class="sbl">Mô hình</span><span class="lab" title="Mô hình thăm dò, test cũ chia theo dòng">{esc(MAIN)} · sơ bộ</span>'
    st.markdown(
        f'<div class="sbar"><span class="lab">{nhan}</span>{gw}'
        f'<span class="sbl">Mối đe dọa</span><span title="Tỷ lệ cảnh báo trong {m} dòng gần nhất của phiên: {k}/{m}. '
        f'Dưới 10%: bình thường; 10–50%: nghi ngờ; từ 50%: tấn công.">{status_chip(muc, tone, live=(tone == "alert"))}</span>'
        f'{mo_hinh}<span class="sp"></span>'
        f'<span class="lab" title="Giờ máy chạy demo">{time.strftime("%H:%M:%S")}</span>'
        f'{chuong_html(thap, ds)}'
        '<span class="who"><span><div class="t">Chuyên đề tốt nghiệp</div></span></span></div>',
        unsafe_allow_html=True)


def sidebar_may():
    """Thẻ 'Máy chạy demo' ở thanh bên: số đo thật của máy đang chạy ứng dụng. Gọi bên trong `with st.sidebar:`."""
    try:
        import psutil
        cpu = f"{psutil.cpu_percent(interval=0.1):.0f}%"
        ram = f"{so(psutil.Process().memory_info().rss / 2**30):.2f} GB"
    except Exception:
        cpu, ram = "–", "–"
    co_mh = os.path.exists(mo_hinh_khoa_path() if bo_so_lieu() == "khoa" else p(MODEL_FILE))
    trang_thai = ('<span class="ok">● Mô hình đã sẵn sàng</span>' if co_mh else '<span class="warn">● Thiếu file mô hình</span>')
    L = gateway_dang_chay()
    gw = (f'<div class="r"><span class="ok">● Gateway đang chạy</span><span class="m">PID {L["proc"].pid}</span></div>' if L else "")
    st.markdown(
        f'<div class="may"><div class="r"><span>Máy chạy demo</span><span class="m">{esc(os.environ.get("COMPUTERNAME", "local"))}</span></div>'
        f'<div class="r">{trang_thai}</div>{gw}'
        f'<div class="r"><span>CPU <b>{cpu}</b></span><span>RAM ứng dụng <b>{ram}</b></span></div>'
        f'<div class="r"><span>Giờ</span><span class="m">{time.strftime("%H:%M:%S")}</span></div></div>',
        unsafe_allow_html=True)


def sidebar_footer():
    st.sidebar.caption("Chuyên đề tốt nghiệp. Dữ liệu CICIoT2023. Số đo có sẵn (phiên đã ghi, bảng kết quả) lấy trên máy cá nhân; chạy trực tiếp trên web thì đo trên máy chủ web dùng chung, "
                       "không suy ra cho thiết bị biên hay yêu cầu thời gian thực.")


def flow(nodes, chay=False):
    """Sơ đồ luồng xử lý: nodes = [{ten, icon, phu, pct, nhan_pct, mau, hang, cot, noi_phai, noi_tren, hot}] (hàng 1 hoặc 2,
    cột 1..5). chay=True: đường nối chuyển động (đang có dữ liệu đi qua); hot=True: nút vừa xử lý một cảnh báo."""
    out = []
    for n in nodes:
        cls = ("fn" + (" lk" if n.get("noi_phai") else "") + (" up" if n.get("noi_tren") else "")
               + (" hot" if n.get("hot") else ""))
        bar = ""
        if n.get("pct") is not None:
            w = max(0.0, min(1.0, float(n["pct"])))
            bar = (f'<div class="fb"><span class="tr"><i style="width:{w * 100:.0f}%;background:{n.get("mau", OK)}"></i></span>'
                   f'<span>{esc(n.get("nhan_pct", f"{w * 100:.0f}%"))}</span></div>')
        out.append(
            f'<div class="{cls}" style="grid-row:{n.get("hang", 1)};grid-column:{n.get("cot", 1)}" title="{esc(n.get("goi_y", ""))}">'
            f'<div class="fh">{icon(n["icon"])}<span class="tt">{esc(n["ten"])}</span>'
            f'<span class="d" style="background:{n.get("mau", OK)};color:{n.get("mau", OK)}"></span></div>'
            f'<div class="fm">{esc(n["phu"])}</div>{bar}</div>')
    return f'<div class="floww"><div class="flow{" chay" if chay else ""}">' + "".join(out) + "</div></div>"


def dong_ho(giay):
    """Đồng hồ phiên mm:ss."""
    giay = max(0.0, float(giay))
    return f"{int(giay // 60):02d}:{int(giay % 60):02d}"
