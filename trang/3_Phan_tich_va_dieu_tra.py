import datetime, hashlib, inspect, json, os, time
import numpy as np, pandas as pd, joblib, shap, streamlit as st
import altair as alt
import ui_common as ui
from sklearn.metrics import classification_report, confusion_matrix

D = ui.DATA_DIR
LOG = ui.p("app_analysis_log.jsonl")
# Bản web (công cụ gom đặt XAIIDS_WEB=1): máy chủ dùng chung cho mọi người xem, nên quyết định và ghi chú của mỗi người chỉ
# giữ trong phiên của người đó, không ghi vào tệp nhật ký chung. Trên máy nhóm: ghi nối vào tệp như trước.
WEB = os.environ.get("XAIIDS_WEB") == "1"
MAX_ROWS, TOPK = 100000, 8
LEVELS = ["Cần xem xét", "Khá chắc", "Rất chắc"]
LCOL = {"Cần xem xét": ui.WARN, "Khá chắc": ui.TEAL, "Rất chắc": "#3B4A5A"}
DECISIONS = ["Xác nhận là tấn công", "Báo động giả (lưu lượng bình thường)", "Cần theo dõi thêm", "Bỏ qua"]

ui.inject_css()
BO = ui.chon_bo_so_lieu()
LK = BO == "khoa"          # 07/12 (lần 13): điều tra trên HGB_B đã khóa, tệp mẫu của thực nghiệm, LIME như T3
TK = ui.thong_tin_khoa()
TEN_KHOA = "HGB_B đã khóa"
SAMPLE_DIR = ui.px("samples") if LK else ui.SAMPLE_DIR
MODEL_PATH = ui.mo_hinh_khoa_path() if LK else ui.p(ui.MODEL_FILE)
FEATS_PATH = os.path.join(ui.LOCK_DIR, "selected_features.json") if LK else ui.p("selected_features.json")
MA_MH = f"khoa:{TK['sha']}" if LK else f"so_bo:{ui.MAIN}"
if LK and ui.kiem_mo_hinh_khoa()[0] != "khop":
    ui.note("Tệp mô hình khóa (tach_file/model_HGB_B.joblib) không có hoặc SHA-256 không khớp bản khóa, nên trang không nạp. "
            "Chọn bộ Sơ bộ ở thanh bên để xem số thăm dò.", "alert")
    st.stop()

INFO = {
    "DDoS": ("Từ chối dịch vụ phân tán: nhiều nguồn cùng gửi lưu lượng lớn làm quá tải mục tiêu.",
             "Giới hạn tốc độ và lọc lưu lượng tại gateway, chặn các nguồn bất thường, kiểm tra thiết bị trong mạng có bị chiếm quyền không."),
    "DoS": ("Từ chối dịch vụ từ một nguồn: gửi dồn dập gói tin làm dịch vụ chậm hoặc ngừng.",
            "Giới hạn tốc độ kết nối, chặn nguồn gửi bất thường, xem nhật ký thiết bị bị nhắm tới."),
    "Mirai": ("Botnet Mirai: thiết bị IoT bị nhiễm được điều khiển để gửi lưu lượng tấn công.",
              "Cô lập thiết bị nghi nhiễm, đổi mật khẩu mặc định, cập nhật firmware."),
    "Recon": ("Do thám: quét cổng, dò thiết bị và dịch vụ trước khi tấn công.",
              "Theo dõi nguồn quét, đóng cổng và dịch vụ không cần thiết, cảnh báo khi một nguồn lặp lại nhiều lần."),
    "Spoofing": ("Giả mạo (ARP/DNS): chen vào giữa luồng truyền để nghe lén hoặc chuyển hướng.",
                 "Kiểm tra bảng ARP/DNS, bật bảo vệ ARP, dùng mã hóa trên đường truyền."),
    "BruteForce": ("Dò mật khẩu vào dịch vụ quản trị của thiết bị.",
                   "Khóa tạm tài khoản sau nhiều lần sai, dùng mật khẩu mạnh, tắt quản trị từ xa nếu không cần."),
    "Web": ("Tấn công ứng dụng web (SQL injection, XSS, command injection, backdoor...).",
            "Cập nhật và vá ứng dụng, kiểm tra dữ liệu đầu vào, xem nhật ký ứng dụng web."),
}
VI = {
    "mean_packet_size": "kích thước gói tin trung bình", "max_packet_size": "kích thước gói tin lớn nhất",
    "min_packet_size": "kích thước gói tin nhỏ nhất", "std_packet_size": "độ lệch chuẩn kích thước gói tin",
    "inter_arrival_time": "thời gian trung bình giữa các gói tin", "time_to_live": "TTL (thời gian sống của gói tin)",
    "header_length": "độ dài tiêu đề gói tin", "protocol_type": "số hiệu giao thức IP",
    "ack_flag_number": "mức cờ ACK trong cửa sổ gói", "psh_flag_number": "mức cờ PSH trong cửa sổ gói",
    "syn_flag_number": "mức cờ SYN trong cửa sổ gói", "rst_flag_number": "mức cờ RST trong cửa sổ gói",
    "fin_flag_number": "mức cờ FIN trong cửa sổ gói", "tcp": "tỷ lệ gói TCP", "udp": "tỷ lệ gói UDP",
    "http": "tỷ lệ gói HTTP", "https": "tỷ lệ gói HTTPS", "ssh": "tỷ lệ gói SSH",
}

def doc_nhat_ky_tep():
    """Các sự kiện trong tệp nhật ký (bỏ qua dòng hỏng)."""
    evs = []
    if os.path.exists(LOG):
        with open(LOG, encoding="utf-8") as f:
            for line in f:
                try:
                    evs.append(json.loads(line))
                except Exception:
                    pass
    return evs


def write_log(events):
    if WEB:
        st.session_state.setdefault("nk_phien", []).extend(events)
        return
    with open(LOG, "a", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def cac_quyet_dinh():
    """Mọi quyết định đã lưu, cũ trước mới sau: trong tệp nhật ký, cộng (bản web) các quyết định lưu trong phiên này."""
    evs = [dict(e, nguon="nhật ký có sẵn" if WEB else "nhật ký") for e in doc_nhat_ky_tep() if e.get("type") == "decision"]
    if WEB:
        evs += [dict(e, nguon="phiên này") for e in st.session_state.get("nk_phien", [])]
    return evs


def gio_ngan(t):
    try:
        return datetime.datetime.fromisoformat(str(t)).strftime("%d/%m/%Y %H:%M")
    except Exception:
        return str(t)


now = lambda: datetime.datetime.now().isoformat(timespec="seconds")

@st.cache_resource
def load_all(model_path, feats_path):
    feats = json.load(open(feats_path, encoding="utf-8"))["selected"]
    m = joblib.load(model_path)
    return feats, m, shap.TreeExplainer(m)

FEATS, m, expl = load_all(MODEL_PATH, FEATS_PATH)
CL = [str(c) for c in m.classes_]
BEN = CL.index("Benign")
# LIME: bộ sơ bộ giữ như cũ (nền 5.000 dòng train.parquet, 8 đặc trưng); bộ khóa dùng đúng cấu hình T3: nền 20.000 dòng train
# của bản khóa, 18 đặc trưng, rời rạc hóa tứ phân vị, đặt lại hạt 42 cho cả bộ rời rạc hóa và LimeBase, mẫu nhiễu đưa vào mô hình
# dạng float64 (không ép về kiểu nguyên uint8/uint32 của dữ liệu).
LIME_NEN = ui.px("samples", "lime_background_20k.parquet") if LK else ui.p("train.parquet")
LIME_SO_NEN = None if LK else 5000
LIME_SO_DT = len(FEATS) if LK else 8


@st.cache_resource(show_spinner=False)
def lime_explainer(nen_path, so_nen, feats_t, cl_t):
    from lime.lime_tabular import LimeTabularExplainer
    tr = pd.read_parquet(nen_path, columns=list(feats_t))
    if so_nen:
        tr = tr.sample(n=min(so_nen, len(tr)), random_state=42)
    bg = tr.to_numpy(dtype="float64")
    return LimeTabularExplainer(bg, feature_names=list(feats_t), class_names=list(cl_t), mode="classification",
                                discretize_continuous=True, random_state=42)


def run_lime(x, k):
    ex = lime_explainer(LIME_NEN, LIME_SO_NEN, tuple(FEATS), tuple(CL))
    rs = np.random.RandomState(42)
    ex.random_state = rs
    if LK:
        for phan in ("discretizer", "base"):        # như T3: bộ rời rạc hóa và LimeBase dùng chung một bộ sinh số
            d_ = getattr(ex, phan, None)
            if d_ is not None and hasattr(d_, "random_state"):
                d_.random_state = rs
        fn = lambda a: m.predict_proba(pd.DataFrame(np.asarray(a, dtype=np.float64), columns=FEATS))
    else:
        if hasattr(ex, "base"):
            ex.base.random_state = rs
        fn = lambda a: m.predict_proba(pd.DataFrame(a, columns=FEATS).astype("float32"))
    t0 = time.perf_counter()
    e = ex.explain_instance(np.asarray(x, dtype="float64"), fn, labels=(k,), num_features=LIME_SO_DT, num_samples=2000)
    ms = (time.perf_counter() - t0) * 1000
    mp = sorted(e.as_map()[k], key=lambda t_: -abs(t_[1]))
    sc = getattr(e, "score", None)
    sc = sc.get(k) if isinstance(sc, dict) else sc
    rule = dict((int(i_), r_) for (i_, _), (r_, _) in zip(e.as_map()[k], e.as_list(label=k)))
    return {"ms": ms, "idx": [int(i) for i, _ in mp], "w": [float(w) for _, w in mp],
            "rule": [rule.get(int(i), FEATS[int(i)]) for i, _ in mp], "r2": (float(sc) if sc is not None else None)}

def run_pipeline(Xo, n_raw, n_drop, n_shap_req, slow):
    """Cho file đi qua từng bước như gateway (nạp, phân loại theo lô, xếp hàng đợi, giải thích SHAP) và hiện tiến độ."""
    n = len(Xo)
    box = st.container(border=True)
    with box:
        tieu_de = st.empty()
        tieu_de.markdown("**Đang xử lý file theo từng bước:** nạp, phân loại, xếp hàng đợi, giải thích SHAP")
        l1 = st.empty()
        b2 = st.progress(0.0, text="2. Phân loại theo lô: chờ")
        l3 = st.empty()
        b4 = st.progress(0.0, text="4. Giải thích SHAP: chờ")
        last = st.empty()
    l1.markdown(f"**1. Nạp và kiểm tra:** xong. Đọc {ui.so(n_raw):,} dòng, bỏ {ui.so(n_drop):,} dòng lỗi, còn {ui.so(n):,} dòng hợp lệ.")
    l3.markdown("**3. Xếp hàng đợi:** chờ")

    # Bước 2: phân loại theo lô
    nch = max(1, min(20, n))
    parts = np.array_split(np.arange(n), nch)
    P = np.empty((n, len(CL)), dtype="float64")
    cms, done, n_al_run = [], 0, 0
    for idx in parts:
        t0 = time.perf_counter()
        pp = m.predict_proba(Xo.iloc[idx])
        cms.append((time.perf_counter() - t0) * 1000)
        P[idx] = pp
        done += len(idx)
        n_al_run += int((pp.argmax(axis=1) != BEN).sum())
        b2.progress(done / n, text=f"2. Phân loại theo lô: {ui.so(done):,}/{ui.so(n):,} dòng, {ui.so(n_al_run):,} bị báo là tấn công")
        if slow:
            time.sleep(0.12)

    # Bước 3: xếp hàng đợi (độ tin cậy thấp xếp trước)
    pm = P.max(axis=1)
    p2 = np.sort(P, axis=1)[:, -2]
    pi = P.argmax(axis=1)
    lvl = np.where((pm < 0.6) | (p2 > 0.25), 0, np.where(pm < 0.9, 1, 2))
    order = np.where(pi != BEN)[0]
    order = order[np.argsort(pm[order], kind="stable")]
    n_al = len(order)
    cnt = [int((lvl[order] == k_).sum()) for k_ in range(3)]
    l3.markdown(f"**3. Xếp hàng đợi:** {ui.so(n_al):,} cảnh báo vào hàng đợi, độ tin cậy thấp xếp trước "
                f"(Cần xem xét {ui.so(cnt[0]):,}, Khá chắc {ui.so(cnt[1]):,}, Rất chắc {ui.so(cnt[2]):,}).")
    if slow:
        time.sleep(0.4)

    # Bước 4: giải thích SHAP theo thứ tự hàng đợi
    k_total = min(int(n_shap_req), n_al)
    sh, ems = {}, []
    t_all = time.perf_counter()
    if k_total == 0:
        b4.progress(1.0, text="4. Giải thích SHAP: bỏ qua" + (" (không có cảnh báo)" if n_al == 0 else " (đặt 0 cảnh báo)"))
    for j, pos in enumerate(order[:k_total]):
        t0 = time.perf_counter()
        sv = expl.shap_values(Xo.iloc[[pos]])
        ms = (time.perf_counter() - t0) * 1000
        sv = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)
        v = sv[0, :, int(pi[pos])]
        rid = int(Xo.index[pos])
        sh[rid] = {"v": v, "ms": ms}
        ems.append(ms)
        left = (k_total - j - 1) * float(np.mean(ems)) / 1000
        b4.progress((j + 1) / k_total, text=(f"4. Giải thích SHAP: xong {k_total}/{k_total} cảnh báo" if j + 1 == k_total else
                                             f"4. Giải thích SHAP: {j + 1}/{k_total} cảnh báo, còn khoảng {ui.so(left):,.0f} giây"))
        top = int(np.argmax(np.abs(v)))
        last.caption(f"Vừa giải thích cảnh báo #{rid}: nghi là {CL[int(pi[pos])]}, đặc trưng ảnh hưởng nhiều nhất là "
                     f"{FEATS[top]} (SHAP {ui.so(v[top]):+.2f}), tính trong {ui.so(ms):,.0f} ms.")
    shap_total_s = time.perf_counter() - t_all
    tieu_de.markdown("**Đã xử lý xong file (4/4 bước):** nạp, phân loại, xếp hàng đợi, giải thích SHAP")
    if k_total:
        last.caption(f"Xong. Đã giải thích {k_total}/{ui.so(n_al):,} cảnh báo đầu hàng đợi; các cảnh báo còn lại được giải thích khi bạn bấm vào dòng.")
    return {"P": P, "classify_ms": float(sum(cms)), "chunk_ms": cms, "n": n, "n_raw": n_raw, "n_drop": n_drop,
            "n_alert": n_al, "levels": cnt, "shap": sh, "shap_ms": ems, "shap_total_s": shap_total_s,
            "k_shap": k_total, "slow": bool(slow)}


# ---------- Nạp dữ liệu (thanh bên) ----------
with st.sidebar:
    st.header("Nạp dữ liệu")
    src = st.radio("Nguồn", ["File mẫu có sẵn", "Tải file lên"])
    if src.startswith("File"):
        if LK:      # tệp mẫu của thực nghiệm bổ sung (đều rút từ tập kiểm định của bản khóa), không gồm nền LIME
            files = [f for f in ui.MAU_KHOA if os.path.exists(os.path.join(SAMPLE_DIR, f))]
        else:
            files = sorted(f for f in os.listdir(SAMPLE_DIR) if f.endswith((".csv", ".parquet"))) if os.path.isdir(SAMPLE_DIR) else []
        if not files:
            st.error("Chưa có file mẫu."); st.stop()
        fname = st.selectbox("Chọn file", files, key=("chon_tep_khoa" if LK else "chon_tep_so_bo"),
                             index=(0 if LK else next((i for i, f_ in enumerate(files) if "with_label" in f_), 0)),
                             format_func=(lambda f_: f"{f_} · {ui.MAU_KHOA.get(f_, '')}") if LK else str)
        path = os.path.join(SAMPLE_DIR, fname)
        raw = pd.read_parquet(path) if fname.endswith(".parquet") else pd.read_csv(path, encoding="utf-8-sig")
        with open(path, "rb") as fh_:
            fsha = hashlib.sha256(fh_.read()).hexdigest()
    else:
        up = st.file_uploader("CSV hoặc Parquet", type=["csv", "parquet"])
        if up is None:
            st.info("Chọn một file để bắt đầu."); st.stop()
        fname = up.name
        fsha = hashlib.sha256(up.getvalue()).hexdigest()
        up.seek(0)
        raw = pd.read_parquet(up) if fname.endswith(".parquet") else pd.read_csv(up, encoding="utf-8-sig")

missing = [f for f in FEATS if f not in raw.columns]
if missing:
    st.error("File thiếu các cột: " + ", ".join(missing)); st.stop()
if len(raw) > MAX_ROWS:
    st.sidebar.warning(f"Chỉ xử lý {ui.so(MAX_ROWS):,} dòng đầu.")
    raw = raw.iloc[:MAX_ROWS]
raw = raw.reset_index(drop=True)
X = raw[FEATS].apply(pd.to_numeric, errors="coerce")
ok = np.isfinite(X.to_numpy(dtype="float64")).all(axis=1)
if (~ok).any():
    st.sidebar.warning(f"Bỏ {ui.so(int((~ok).sum())):,} dòng có giá trị thiếu hoặc vô hạn.")
Xo = X[ok].astype("float32")
if len(Xo) == 0:
    st.error("Không còn dòng hợp lệ."); st.stop()

# ---------- Quy trình xử lý (thanh bên) ----------
pipes = st.session_state.setdefault("pipes", {})
FK = f"{BO}|{fname}"          # khóa trạng thái theo bộ số liệu: hai mô hình không dùng chung kết quả đã tính
pkey = f"{FK}|{len(Xo)}|{float(Xo.to_numpy(dtype='float64').sum()):.8g}"
with st.sidebar:
    st.divider()
    st.subheader("Quy trình xử lý file")
    use_pipe = st.checkbox("Chạy từng bước khi nạp file", value=True, key="pp_on",
                           help="Nạp, phân loại theo lô, xếp hàng đợi rồi giải thích SHAP theo thứ tự hàng đợi, giống chuỗi xử lý của gateway.")
    pp_slow = st.checkbox("Chạy chậm để dễ quan sát", value=True, key="pp_slow", disabled=not use_pipe)
    pp_n = st.slider("Số cảnh báo giải thích SHAP sẵn", 0, 300, 60, step=10, key="pp_n", disabled=not use_pipe)
    pp_replay = st.button("Chạy lại quy trình cho file này", disabled=not use_pipe)
    st.caption("Đổi tham số rồi bấm Chạy lại để áp dụng. Cảnh báo ngoài số giải thích sẵn vẫn được giải thích khi bấm vào dòng.")
if pp_replay:
    pipes.pop(pkey, None)

# ---------- Phân loại ----------
@st.cache_data(show_spinner="Đang phân loại...")
def run_predict(Xin, ma_mo_hinh):
    t0 = time.perf_counter()
    P = m.predict_proba(Xin)
    return P, (time.perf_counter() - t0) * 1000

@st.cache_data(show_spinner=False)
def zmat(Xin):
    A = Xin.to_numpy(dtype="float64")
    sd = A.std(axis=0)
    sd[sd == 0] = 1.0
    return (A - A.mean(axis=0)) / sd

if LK:
    ui.header("Điều tra cảnh báo",
              "Xem hàng đợi cảnh báo theo độ tin cậy, đọc giải thích và ghi quyết định của bạn vào nhật ký. SHAP là phương pháp giải "
              "thích chính; LIME (nền 20.000 dòng, cấu hình như thực nghiệm T3) chỉ để đối chiếu; đối chiếu hai lớp cho biết vì sao mô "
              "hình chọn lớp này thay vì lớp kia.",
              [("Mô hình", f"HGB_B khóa · {TK['sha8']}…"), ("File đang mở", fname), ("Số dòng", f"{ui.so(len(Xo)):,}"),
               ("Thực nghiệm", TK["ngay"])])
else:
    ui.header("Điều tra cảnh báo",
              "Xem hàng đợi cảnh báo theo độ tin cậy, đọc giải thích và ghi quyết định của bạn vào nhật ký. "
              "SHAP là phương pháp giải thích chính; LIME chỉ để đối chiếu.",
              [("Mô hình", ui.MAIN), ("File đang mở", fname), ("Số dòng", f"{ui.so(len(Xo)):,}")])
    ui.note("Bộ số liệu SƠ BỘ: mô hình thăm dò. Kết quả chính dùng HGB_B đã khóa: chọn Mô hình khóa ở thanh bên.")

if use_pipe and pkey not in pipes:
    pipes[pkey] = run_pipeline(Xo, len(raw), int((~ok).sum()), pp_n, pp_slow)
    while len(pipes) > 3:
        pipes.pop(next(iter(pipes)))
pipe = pipes.get(pkey) if use_pipe else None
if pipe is not None:
    P, batch_ms = pipe["P"], pipe["classify_ms"]
else:
    P, batch_ms = run_predict(Xo, MA_MH)
shap_pre = pipe["shap"] if pipe is not None else {}
ids = Xo.index.to_numpy()
oi = np.argsort(P, axis=1)
res = pd.DataFrame({
    "row_id": ids,
    "pred": [CL[i] for i in oi[:, -1]],
    "p_max": P.max(axis=1),
    "second": [CL[i] for i in oi[:, -2]],
    "p2": np.sort(P, axis=1)[:, -2],
})
res["alert"] = res.pred != "Benign"
res["level"] = np.where((res.p_max < 0.6) | (res.p2 > 0.25), "Cần xem xét",
                        np.where(res.p_max < 0.9, "Khá chắc", "Rất chắc"))
has_label = "category" in raw.columns
if has_label:
    res["true"] = raw.loc[ids, "category"].astype(str).to_numpy()

n_alert = int(res.alert.sum())
n_review = int((res.alert & (res.level == "Cần xem xét")).sum())
# Cảnh báo "đã xử lý" = có quyết định trong nhật ký cho đúng file này (cùng tên; quyết định mới còn ghi mã băm của file, nên
# file khác nội dung trùng tên không bị tính). Một cảnh báo có nhiều quyết định thì lấy quyết định mới nhất.
dec_all = cac_quyet_dinh()
xl = {}
for e_ in dec_all:
    if e_.get("file") != fname or ("file_sha256" in e_ and e_["file_sha256"] != fsha):
        continue
    if (e_.get("mo_hinh") == TEN_KHOA) != LK:          # quyết định trên mô hình khóa và trên mô hình sơ bộ tính riêng
        continue
    try:
        xl[int(e_["row_id"])] = e_
    except (KeyError, TypeError, ValueError):
        pass
n_done = int(res.alert[res.row_id.astype(int).isin(set(xl))].sum())

# ---------- Thông số hệ thống (thanh bên) ----------
with st.sidebar:
    st.divider()
    st.subheader("Thông số hệ thống")
    try:
        st.write(f"Kích thước mô hình: **{ui.so(os.path.getsize(MODEL_PATH) / 2**20):.1f} MB**"
                 + (f" (HGB_B đã khóa, SHA-256 {TK['sha8']}…)" if LK else ""))
    except Exception:
        pass
    try:
        import psutil
        st.write(f"RAM của tiến trình: **{ui.so(psutil.Process().memory_info().rss / 1e6):,.0f} MB**")
    except Exception:
        st.caption("Chưa cài psutil nên chưa đo được RAM (pip install psutil).")
    st.write(f"Phân loại cả lô: **{ui.so(batch_ms):,.0f} ms** ({ui.so(batch_ms / len(res)):.3f} ms/dòng)")
    st.caption("Đo trên máy chủ web (dùng chung cho mọi người xem) tại thời điểm hiện tại. RAM gồm cả Streamlit, SHAP và dữ liệu đang nạp, "
               "không phải mức tối thiểu để chạy mô hình.")

# ---------- Thanh trạng thái ----------
st.markdown(f"""
<div class="steps">
  <span class="step on">1. Đã nạp: {fname}</span> →
  <span class="step on">2. Đã phân tích {ui.so(len(res)):,} dòng</span> →
  <span class="step on">3. Điều tra: đã xử lý {n_done}/{n_alert}</span>
</div>
<div class="bar">
  <div class="chip"><div class="l">Dòng</div><div class="v">{ui.so(len(res)):,}</div></div>
  <div class="chip red"><div class="l">Cảnh báo</div><div class="v">{ui.so(n_alert):,}</div></div>
  <div class="chip"><div class="l">Cần xem xét</div><div class="v">{ui.so(n_review):,}</div></div>
  <div class="chip"><div class="l">Thời gian phân loại (cả lô)</div><div class="v">{ui.so(batch_ms):,.0f} ms</div></div>
</div>
""", unsafe_allow_html=True)

# ---------- Tóm tắt quy trình xử lý ----------
if pipe is not None:
    with st.expander("Quy trình xử lý file này: nạp, phân loại, xếp hàng đợi, giải thích SHAP"):
        cm_ = np.asarray(pipe["chunk_ms"])
        sm_ = pipe["shap_ms"]
        st.dataframe(pd.DataFrame({
            "Bước": ["1. Nạp và kiểm tra", "2. Phân loại theo lô", "3. Xếp hàng đợi", "4. Giải thích SHAP"],
            "Kết quả": [
                f"{ui.so(pipe['n_raw']):,} dòng đọc được, {ui.so(pipe['n_drop']):,} bỏ, {ui.so(pipe['n']):,} hợp lệ",
                f"{len(cm_)} lô, {ui.so(pipe['n_alert']):,} dòng bị báo là tấn công",
                f"{ui.so(pipe['n_alert']):,} cảnh báo (Cần xem xét {ui.so(pipe['levels'][0]):,}, Khá chắc {ui.so(pipe['levels'][1]):,}, Rất chắc {ui.so(pipe['levels'][2]):,}), tin cậy thấp xếp trước",
                f"{ui.so(pipe['k_shap']):,}/{ui.so(pipe['n_alert']):,} cảnh báo đầu hàng đợi đã giải thích sẵn",
            ],
            "Thời gian": [
                "—",
                f"tổng {ui.so(pipe['classify_ms']):,.0f} ms, trung vị {ui.so(np.median(cm_)):.1f} ms mỗi lô",
                "—",
                (f"trung vị {ui.so(np.median(sm_)):,.0f} ms mỗi cảnh báo, tổng {ui.so(pipe['shap_total_s']):.1f} giây" if sm_ else "—"),
            ]}), hide_index=True)
        st.caption("File được xử lý theo lô trong một tiến trình của trang này; gateway thật chạy ở trang Gateway trực tiếp. "
                   + ("Khi bật chạy chậm, trang chờ thêm 0,12 giây giữa các lô chỉ để dễ quan sát; thời gian ở bảng là thời gian mô hình thật. "
                      if pipe["slow"] else "")
                   + "Muốn xem lại từng bước, bấm Chạy lại quy trình ở thanh bên.")

# ---------- Số liệu toàn bộ test, tải kết quả, đối chiếu nhãn ----------
if LK:
    _kq = ui.ket_qua_cuoi()
    _cau = (f"HGB_B đã khóa: điểm kiểm thử cuối (test tách theo tệp, chấm một lần) Macro-F1 = {ui.so(_kq['macro_f1']):.4f}, "
            f"báo động giả (FAR, một tệp Benign) = {ui.so(_kq['far'] * 100):.2f}%, tỷ lệ phát hiện = {ui.so(_kq['det'] * 100):.2f}% "
            "(trang Kết quả cuối). " if _kq else "Điểm kiểm thử cuối của HGB_B đã khóa ở trang Kết quả cuối. ")
    _cau += ("Các tệp mẫu ở đây rút từ tập kiểm định (dùng chung tệp nguồn với tập huấn luyện) với số dòng mỗi lớp được ấn định, "
             "nên tỷ lệ đúng trên một tệp mẫu không phải số đánh giá.")
    if "du_doan" in raw.columns:
        _dd = raw.loc[ids, "du_doan"].astype(str).to_numpy()
        _khop = int((_dd == res.pred.to_numpy()).sum())
        _cau += (f" Kiểm lại: dự đoán của trang trùng cột du_doan ghi lúc rút mẫu (bước T1) ở {ui.so(_khop):,}/{ui.so(len(res)):,} dòng.")
    st.caption(_cau)
try:
    if LK:
        raise KeyError("bộ khóa không dùng test cũ")
    R = json.load(open(ui.p("test_results.json"), encoding="utf-8"))
    mm = R["models"][R["main_model"]]
    st.caption(f"Mô hình {R['main_model']}: trên toàn bộ test cũ chia theo dòng ({ui.so(R['test_rows']):,} dòng, thăm dò) Macro-F1 = {ui.so(mm['macro_f1']):.4f}, "
               f"báo động giả (FAR) = {ui.so(mm['false_alarm_rate'] * 100):.2f}%, tỷ lệ phát hiện = {ui.so(mm['detection_rate'] * 100):.2f}%. "
               "Kết quả trên một file nhỏ có thể lệch nhiều so với các số này. Đánh giá cuối (test tách theo tệp) ở trang Kết quả cuối.")
except Exception:
    pass

st.download_button("Tải kết quả phân loại (CSV)", res.to_csv(index=False).encode("utf-8"),
                   file_name="ket_qua_phan_loai.csv")

if has_label:
    with st.expander("Đối chiếu với nhãn trong file (chỉ áp dụng cho file đang chọn)"):
        acc = float((res.true == res.pred).mean())
        isb = res.true == "Benign"
        msg = f"Độ chính xác trên file này: {ui.so(acc * 100):.2f}%."
        if isb.any():
            msg += f" Benign bị báo là tấn công: {int(res.alert[isb].sum())}/{int(isb.sum())}."
        st.write(msg)
        # 25/11 tối: chỉ tính các lớp CÓ trong file. Trước đây lớp vắng (ví dụ BruteForce 0 dòng) vẫn hiện 0.000 và bị
        # tính vào trung bình macro, kéo trung bình xuống sai.
        labs = [c for c in CL if bool((res.true == c).any())]
        vang = [c for c in CL if c not in labs]
        ngoai = sorted(set(res.true) - set(CL))
        if not labs:
            st.info("Nhãn trong file không thuộc các lớp của mô hình (" + ", ".join(ngoai[:8]) + "), nên không đối chiếu được.")
        else:
            rep = pd.DataFrame(classification_report(res.true, res.pred, labels=labs, output_dict=True, zero_division=0)).T
            rep = rep.loc[labs + ["macro avg"], ["precision", "recall", "f1-score", "support"]]
            rep.index = labs + [f"Trung bình macro ({len(labs)} lớp)"]
            rep.columns = ["Precision", "Recall", "F1", "Số dòng"]
            st.dataframe(rep.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "Số dòng": "{:,.0f}"},
                                          **ui.VN), column_config={"_index": st.column_config.Column(width="medium")})
            ghi = []
            if vang:
                ghi.append("Lớp không có dòng nào trong file nên không có trong bảng và không tính vào trung bình: "
                           + ", ".join(vang) + ".")
                n_vang = int(res.pred.isin(vang).sum())
                if n_vang:
                    ghi.append(f"Có {ui.so(n_vang):,} dòng bị đoán là lớp không có trong file; các dòng này đã tính là sai "
                               "ở cột Recall của lớp thật.")
            if ngoai:
                ghi.append(f"Có {ui.so(int(res.true.isin(ngoai).sum())):,} dòng mang nhãn không thuộc các lớp của mô hình ("
                           + ", ".join(ngoai[:8]) + "), không có trong bảng.")
            if ghi:
                st.caption(" ".join(ghi))
            cm = pd.DataFrame(confusion_matrix(res.true, res.pred, labels=CL), index=CL, columns=CL)
            st.markdown("Ma trận nhầm lẫn (hàng = nhãn trong file, cột = dự đoán)")
            st.dataframe(cm.style.background_gradient(cmap="Blues", axis=None))
        st.caption("Lớp có ít dòng cho số đo rất nhiễu. "
                   + ("Tệp mẫu của thực nghiệm ấn định số dòng mỗi lớp (ví dụ 20 đúng + 10 sai mỗi lớp) nên không dùng để tính "
                      "Macro-F1 chính thức." if LK else
                      "File mẫu 'by_class' có phân bố nhân tạo nên không dùng để tính Macro-F1 chính thức."))

# ---------- Biểu đồ theo loại tấn công (bấm vào cột để lọc hàng đợi) ----------
attack_classes = [c for c in CL if c != "Benign"]
picked = []
if n_alert:
    vc = res[res.alert].pred.value_counts().rename_axis("label").reset_index(name="n")
    pick = alt.selection_point(name="cls", fields=["label"])
    chart = (alt.Chart(vc).mark_bar(cornerRadiusEnd=4, color=ui.ALERT)
             .encode(y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                     x=alt.X("n:Q", title="Số cảnh báo", scale=alt.Scale(zero=True)),
                     opacity=alt.condition(pick, alt.value(1.0), alt.value(0.45)),
                     tooltip=["label", "n"])
             .add_params(pick).properties(height=max(170, 34 * len(vc))))
    st.markdown("**Cảnh báo theo loại tấn công** (bấm vào một cột để lọc hàng đợi bên dưới)")
    try:
        evc = st.altair_chart(ui.bd(chart), on_select="rerun", key="cls_chart", width="stretch")
        picked = [d["label"] for d in evc.selection.get("cls", [])]
    except Exception:
        st.altair_chart(ui.bd(chart), width="stretch")

# ---------- Hàng đợi (trái) và khu điều tra (phải) ----------
left, right = st.columns([2, 3], gap="large")

with left:
    st.subheader("Hàng đợi cảnh báo")
    # 29/11: bộ lọc dạng nút (st.pills). Từ Streamlit 1.63, nút đặt thẳng trong cột mặc định nằm một hàng và cuộn ngang
    # (Recon, Spoofing, Web bị khuất), nên đặt wrap=True cho xuống dòng; bản Streamlit chưa có tham số này thì bỏ qua.
    # Khóa của ô loại tấn công gồm cả danh sách loại: đổi sang file có loại khác thì ô chọn lại đủ mọi loại.
    try:
        _xd = {"wrap": True} if "wrap" in inspect.signature(st.pills).parameters else {}
    except (TypeError, ValueError):
        _xd = {}
    lv_sel = st.pills("Mức tin cậy", LEVELS, selection_mode="multi", default=LEVELS, key="loc_muc_tin_cay", **_xd) or []
    cls_sel = (st.pills("Loại tấn công", attack_classes, selection_mode="multi", default=attack_classes,
                        key="loc_loai_tan_cong|" + "|".join(attack_classes), **_xd) or []) if attack_classes else []
    only_todo = st.checkbox("Chỉ hiện chưa xử lý", value=False, help="Ẩn các cảnh báo đã có quyết định trong nhật ký.")

    q = res[res.alert & res.level.isin(lv_sel) & res.pred.isin(cls_sel)].copy()
    if picked:
        q = q[q.pred.isin(picked)]
        st.caption("Đang lọc theo biểu đồ: " + ", ".join(picked) + " (bấm lại cột để bỏ lọc).")
    q["done"] = q.row_id.map(lambda r: int(r) in xl)
    n_xl_q = int(q.done.sum())
    if only_todo:
        q = q[~q.done]
    q = q.sort_values(["done", "p_max"], ascending=[True, True]).reset_index(drop=True)

    if only_todo:
        dem = f"{ui.so(len(q)):,} cảnh báo chưa xử lý (đã ẩn {ui.so(n_xl_q):,} cảnh báo đã có quyết định)"
    elif n_xl_q:
        dem = f"{ui.so(len(q)):,} cảnh báo, trong đó {ui.so(n_xl_q):,} đã có quyết định (dấu ✓ ở cột Xử lý, xếp cuối hàng đợi)"
    else:
        dem = f"{ui.so(len(q)):,} cảnh báo, chưa cảnh báo nào có quyết định"
    # 25/11: bỏ ba con số 62/82/99% viết cố định (không có tệp kết quả nào chứng minh); khi file có nhãn thì tính ngay trên file.
    cap_mtc = ("Mức tin cậy lấy từ xác suất của mô hình: Cần xem xét khi xác suất cao nhất dưới 0,6 hoặc lớp đứng thứ hai "
               "trên 0,25 (mô hình phân vân giữa hai loại); Khá chắc từ 0,6 đến dưới 0,9; Rất chắc từ 0,9.")
    if has_label:
        tl = []
        for lv in LEVELS:
            m_lv = res.alert & (res.level == lv)
            if int(m_lv.sum()):
                tl.append(f"{lv} {float((res.true[m_lv] == res.pred[m_lv]).mean()) * 100:.0f}% "
                          f"({ui.so(int(m_lv.sum())):,} cảnh báo)")
        m_xx = res.alert & (res.level == "Cần xem xét")
        if tl:
            cap_mtc += " Trên file này, tỷ lệ đoán đúng loại theo từng mức: " + ", ".join(tl) + "."
        if int(m_xx.sum()):
            cap_mtc += (f" Trong các cảnh báo Cần xem xét, {float((res.true[m_xx] != 'Benign').mean()) * 100:.0f}% "
                        "là tấn công thật.")
    view = pd.DataFrame({
        "Mã": q.row_id.to_numpy(),
        "Xử lý": np.where(q.done, "✓", ""),
        "Loại": q.pred.to_numpy(),
        "Tin cậy (%)": (q.p_max * 100).to_numpy(),
        "Mức": q.level.to_numpy(),
    })
    if pipe is not None:
        view["SHAP"] = np.where(q.row_id.map(lambda r_: int(r_) in shap_pre).to_numpy(), "Đã giải thích", "—")
    st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)   # 28/11: chừa chỗ cho thanh công cụ của bảng
    ev = st.dataframe(
        view, hide_index=True, height=520, width="stretch",
        on_select="rerun", selection_mode="single-row",
        column_config={
            "Mã": st.column_config.NumberColumn("Mã", format="%d", width="small"),
            "Xử lý": st.column_config.TextColumn("Xử lý", width="small",
                                                 help="✓: cảnh báo đã có quyết định trong nhật ký (xem cuối trang)"),
            "Tin cậy (%)": st.column_config.ProgressColumn("Tin cậy (%)", min_value=0, max_value=100, format="%.0f"),
        },
    )
    st.caption(dem + ". Độ tin cậy thấp xếp trước. Bấm vào một dòng để điều tra.")
    st.caption(cap_mtc)
    rows = ev.selection.rows
    if rows and not st.session_state.pop("skip_sel", False) and rows[0] < len(q):
        st.session_state["sel_id"] = (FK, int(q.row_id.iloc[rows[0]]))
    cur = st.session_state.get("sel_id")
    sel = cur[1] if cur and cur[0] == FK and bool((res.row_id == cur[1]).any()) else None

with right:
    st.subheader("Khu điều tra")
    if sel is None:
        st.info("Chọn một cảnh báo ở hàng đợi bên trái.")
    else:
        r0 = res[res.row_id == sel].iloc[0]
        pos = int(np.where(ids == sel)[0][0])
        pr = pd.Series(P[pos], index=CL).sort_values(ascending=False)
        col = LCOL[r0.level]
        st.markdown(
            f'<div style="border:1px solid rgba(128,128,128,.3);border-left:8px solid #ef4444;'
            f'border-radius:12px;padding:14px 20px;background:rgba(128,128,128,.07);margin-bottom:10px">'
            f'<div style="font-size:1.25rem;font-weight:700">Cảnh báo #{sel} '
            f'<span style="display:inline-block;padding:2px 11px;border-radius:999px;font-size:.78rem;'
            f'font-weight:600;background:{col}33;color:{col}">{r0.level}</span></div>'
            f'<div style="margin-top:4px;opacity:.85">Nghi là <b>{r0.pred}</b> &nbsp;·&nbsp; '
            f'độ tin cậy {r0.p_max:.0%}</div></div>', unsafe_allow_html=True)
        if r0.level == "Cần xem xét":
            st.warning(f"Mô hình đang phân vân giữa {pr.index[0]} ({pr.iloc[0]:.0%}) và "
                       f"{pr.index[1]} ({pr.iloc[1]:.0%}). Nên kiểm tra kỹ trước khi kết luận.")

        a, b = st.columns([2, 3])
        with a:
            st.markdown("**Xác suất theo lớp**")
            pdf = pr.head(5).rename_axis("label").reset_index(name="p")
            st.altair_chart(ui.bd(alt.Chart(pdf).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("label:N", sort="-x", title=None),
                x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
                color=alt.condition(alt.datum.label == "Benign", alt.value(ui.OK), alt.value(ui.ALERT)),
                tooltip=["label", alt.Tooltip("p:Q", format=".1%")]).properties(height=190)),
                width="stretch")
        with b:
            desc, tip = INFO.get(r0.pred, ("", ""))
            st.markdown(f"**Đây là loại gì?** {desc}")
            st.markdown(f"**Gợi ý xử lý chung:** {tip}")
            st.caption("Gợi ý chung theo loại tấn công, không do mô hình tạo ra; cần người có chuyên môn xác nhận.")

        row = Xo.iloc[[pos]]
        pre = shap_pre.get(int(sel))
        if pre is not None:
            v, ex_ms = np.asarray(pre["v"]), float(pre["ms"])
        else:
            t0 = time.perf_counter()
            sv = expl.shap_values(row)
            ex_ms = (time.perf_counter() - t0) * 1000
            sv = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)
            v = sv[0, :, CL.index(r0.pred)]
        o = np.argsort(-np.abs(v))[:TOPK]
        vals = row.iloc[0].to_numpy()
        lines = [f"- **{VI.get(FEATS[i], FEATS[i])}** (`{FEATS[i]}` = {ui.so(vals[i]):.4g}) "
                 f"{'đẩy về' if v[i] > 0 else 'kéo ngược khỏi'} {r0.pred} (SHAP {ui.so(v[i]):+.2f})" for i in o[:5]]
        st.markdown(f"**Vì sao hệ thống nghi là {r0.pred}?** (5 đặc trưng ảnh hưởng nhiều nhất, "
                    f"tính trong {ui.so(ex_ms):,.0f} ms{', đã giải thích sẵn trong quy trình' if pre is not None else ''})\n\n" + "\n".join(lines))
        st.caption("SHAP là phương pháp giải thích chính: TreeSHAP tính chính xác giá trị Shapley cho mô hình cây, "
                   "tổng các đóng góp cộng giá trị nền bằng đúng đầu ra của mô hình và chạy lại cho cùng kết quả. "
                   "SHAP mô tả cách mô hình dùng các đặc trưng để ra dự đoán, không phải nguyên nhân thật "
                   "của cuộc tấn công. LIME bên dưới chỉ để đối chiếu.")
        # [NHOM1_SHAP_LOGIT_CONTRASTIVE]
        # 07/12 (lần 12): kiểm cộng tính bằng chính đầu ra của mô hình (m.decision_function) cho cả 8 lớp, và tính
        # softmax từ điểm thô dựng lại bằng SHAP để so với xác suất mô hình trả về; câu viết lại cho rõ phép cộng.
        _ev = np.asarray(expl.expected_value, dtype=float).ravel()
        _c1 = CL.index(r0.pred)
        _sv8_key = f"sv8|{FK}|{sel}"
        _sv8 = st.session_state.get(_sv8_key)
        if _sv8 is None:
            _sv_raw = expl.shap_values(row)
            _sv8 = (np.stack(_sv_raw, axis=2) if isinstance(_sv_raw, list) else np.asarray(_sv_raw))[0]
            st.session_state[_sv8_key] = _sv8
        _z_shap = _ev + np.asarray(_sv8, dtype=float).sum(axis=0)      # điểm thô dựng lại từ SHAP, đủ 8 lớp
        _p_shap = np.exp(_z_shap - _z_shap.max())
        _p_shap = _p_shap / _p_shap.sum()
        _phi0_1 = float(_ev[_c1])
        _sum_phi_1 = float(np.sum(_sv8[:, _c1]))
        _z1_shap = float(_z_shap[_c1])
        try:
            _z_mod = np.asarray(m.decision_function(row), dtype=float).ravel()
            _lech = float(np.max(np.abs(_z_mod - _z_shap)))
        except Exception:
            _z_mod, _lech = None, None
        _p_mod = float(pr.iloc[0])
        _cau = (f"**Đơn vị SHAP và kiểm tra cộng tính (lớp {r0.pred}):** SHAP tính trên điểm thô (logit, trước softmax). "
                f"Giá trị nền φ₀ `{ui.so(_phi0_1):+.4f}` cộng tổng 18 đóng góp SHAP `{ui.so(_sum_phi_1):+.4f}` "
                f"được điểm thô **`{ui.so(_z1_shap):+.4f}`**")
        if _lech is not None:
            _cau += (f", {'khớp' if _lech < 1e-3 else 'lệch so với'} điểm thô do mô hình tự tính "
                     f"`{ui.so(float(_z_mod[_c1])):+.4f}` (chênh lớn nhất trên 8 lớp: {ui.so(_lech):.1e})")
        _cau += (f". Đưa điểm thô của cả 8 lớp qua softmax được **{ui.so(float(_p_shap[_c1]) * 100):.1f}%**, "
                 f"{'bằng' if abs(float(_p_shap[_c1]) - _p_mod) < 5e-4 else 'so với'} xác suất mô hình trả về "
                 f"({ui.so(_p_mod * 100):.1f}%).")
        st.caption(_cau)

        # SHAP đối chiếu lớp 1 với lớp 2 cho cảnh báo "Cần xem xét"
        # 07/12 (lần 13), bộ khóa: hiện cho mọi cảnh báo (mục "đối chiếu hai lớp" của hướng dẫn T5), chọn được lớp so sánh;
        # mặc định là nhãn thật khi tệp có nhãn và mô hình đoán sai (ví dụ DoS bị đoán DDoS), nếu không là lớp xác suất thứ hai.
        _that = str(r0.true) if (has_label and "true" in r0.index) else None
        _sai = bool(_that) and _that != r0.pred and _that in CL
        if (r0.level == "Cần xem xét" or LK) and len(pr) >= 2:
            _ds_c2 = [str(c_) for c_ in pr.index if str(c_) != r0.pred]
            _c2_md = _that if (LK and _sai) else _ds_c2[0]     # lớp có xác suất cao thứ hai
            with st.expander(
                (f"SHAP đối chiếu hai lớp: vì sao {r0.pred} mà không phải lớp khác"
                 + (f" (nhãn trong file: {_that})" if _sai else "")) if LK else
                f"SHAP đối chiếu trực tiếp: {r0.pred} ({ui.so(float(pr.iloc[0])*100):.0f}%) so với "
                f"{_c2_md} ({ui.so(float(pr[_c2_md])*100):.0f}%)",
                expanded=(r0.level == "Cần xem xét" or _sai),
            ):
                if LK:
                    _c2_name = st.selectbox("Lớp so sánh", _ds_c2, index=_ds_c2.index(_c2_md), key=f"dc2|{FK}|{sel}",
                                            format_func=lambda c_: f"{c_} (xác suất {ui.so(float(pr[c_]) * 100):.1f}%)"
                                                                   + (" · nhãn trong file" if c_ == _that else ""))
                else:
                    _c2_name = _c2_md
                _c2 = CL.index(_c2_name)
                _p2 = float(pr[_c2_name])
                _d_phi0 = float(_ev[_c1] - _ev[_c2])
                _d_phi = _sv8[:, _c1] - _sv8[:, _c2]
                _d_sum = float(np.sum(_d_phi))
                _d_tot = _d_phi0 + _d_sum
                _log_r = float(np.log(max(float(pr.iloc[0]), 1e-12) / max(_p2, 1e-12)))
                st.caption(
                    f"Hiệu điểm thô giữa hai lớp: hiệu giá trị nền (φ₀ của {r0.pred} trừ φ₀ của {_c2_name}) "
                    f"`{ui.so(_d_phi0):+.4f}` cộng tổng hiệu SHAP `{ui.so(_d_sum):+.4f}` được **`{ui.so(_d_tot):+.4f}`**, "
                    f"{'đúng bằng' if abs(_d_tot - _log_r) < 1e-3 else 'so với'} ln(p₁/p₂) = `{ui.so(_log_r):+.4f}` "
                    f"tính từ xác suất mô hình (p₁, p₂ là xác suất của {r0.pred} và {_c2_name}: "
                    f"{ui.so(float(pr.iloc[0]) * 100):.1f}% và {ui.so(_p2 * 100):.1f}%). "
                    f"Thanh đỏ đẩy về **{r0.pred}**; thanh xanh đẩy về **{_c2_name}**."
                )
                _od = np.argsort(-np.abs(_d_phi))[:TOPK]
                _cdf = pd.DataFrame({
                    "feature": [FEATS[i] for i in _od],
                    "delta": [float(_d_phi[i]) for i in _od],
                })
                st.altair_chart(
                    ui.bd(alt.Chart(_cdf).mark_bar(cornerRadiusEnd=3).encode(
                        y=alt.Y("feature:N", sort=alt.EncodingSortField("delta", op="max", order="descending"), title=None),
                        x=alt.X("delta:Q", title=f"Hiệu SHAP (logit): + đẩy về {r0.pred}, − đẩy về {_c2_name}"),
                        color=alt.condition(alt.datum.delta > 0, alt.value(ui.ALERT), alt.value(ui.TEAL)),
                        tooltip=["feature", alt.Tooltip("delta:Q", format="+.4f")],
                    ).properties(height=max(180, 32 * len(_cdf)))),
                    width="stretch",
                )
                _tbl_d = pd.DataFrame({
                    "Đặc trưng": [FEATS[i] for i in _od],
                    "Hiệu SHAP (logit)": [_d_phi[i] for i in _od],
                    "Giá trị": [vals[i] for i in _od],
                    "Nghiêng về": [r0.pred if _d_phi[i] > 0 else _c2_name for i in _od],
                })
                st.dataframe(
                    _tbl_d.style.format({"Hiệu SHAP (logit)": lambda x_: f"{ui.so(x_):+.4f}", "Giá trị": ui.so_gon}),
                    hide_index=True, width="stretch",
                )
        top = [{"feature": FEATS[i], "shap": float(v[i]), "value": float(vals[i])} for i in o]
        key_cmp = f"{FK}|{sel}"
        with st.expander("Xem chi tiết SHAP"):
            t = pd.DataFrame({"Đặc trưng": [FEATS[i] for i in o], "SHAP": v[o], "Giá trị": vals[o]}).set_index("Đặc trưng")
            tb = pd.DataFrame({"feature": [str(x) for x in t.index], "shap": [float(x) for x in t["SHAP"]]})
            st.altair_chart(
                ui.bd(alt.Chart(tb).mark_bar(cornerRadiusEnd=3).encode(
                    y=alt.Y("feature:N", sort=alt.EncodingSortField("shap", op="max", order="descending"), title=None),
                    x=alt.X("shap:Q", title="Đóng góp SHAP"),
                    color=alt.condition(alt.datum.shap > 0, alt.value(ui.ALERT), alt.value(ui.TEAL)),
                    tooltip=["feature", alt.Tooltip("shap:Q", format="+.4f")]).properties(height=max(180, 34 * len(tb)))),
                width="stretch")
            st.caption("Đỏ: đẩy dự đoán về nhãn này. Xanh: kéo ngược khỏi nhãn này.")
            st.dataframe(t.style.format({"SHAP": lambda x_: f"{ui.so(x_):+.4f}", "Giá trị": ui.so_gon}), width="stretch")

        # ---------- LIME (tính khi bấm nút) ----------
        with st.expander("Đối chiếu với LIME (phương pháp phụ)"):
            st.caption("LIME dựng một mô hình tuyến tính cục bộ quanh cảnh báo này từ 2.000 điểm nhiễu loạn ngẫu nhiên, "
                       "nên kết quả thay đổi theo seed. Chỉ dùng để đối chiếu với SHAP, không dùng để kết luận. "
                       "Chậm hơn SHAP nên chỉ tính khi bạn bấm nút.")
            lkey = f"lime|{FK}|{sel}"
            if st.button("Tính LIME cho cảnh báo này", key="bt_" + lkey):
                with st.spinner("Đang tính LIME..."):
                    try:
                        st.session_state[lkey] = run_lime(vals, CL.index(r0.pred))
                    except ModuleNotFoundError:
                        st.session_state[lkey] = {"error": "Chưa cài thư viện lime. Chạy: pip install lime"}
                    except FileNotFoundError:
                        st.session_state[lkey] = {"error": ("Thiếu lime_background_20k.parquet trong du_lieu/khoa_xai/samples" if LK else
                                                         "Thiếu train.parquet trong thư mục dữ liệu")
                                                        + " (LIME cần nó làm dữ liệu nền)."}
                    except Exception as ex_:
                        st.session_state[lkey] = {"error": f"{type(ex_).__name__}: {ex_}"}
            lr = st.session_state.get(lkey)
            if lr and "error" in lr:
                ui.note(lr["error"], "alert")
            elif lr:
                s5 = [int(i) for i in o[:5]]
                l5 = lr["idx"][:5]
                jac = len(set(s5) & set(l5)) / max(len(set(s5) | set(l5)), 1)
                # 29/11: ngưỡng trong quy tắc LIME ghi dấu phẩy thập phân như các số khác trên trang (0.04 -> 0,04).
                # Bỏ cột Đặc trưng (quy tắc đã ghi tên đặc trưng) và bỏ độ rộng cố định: 3 cột tự co vừa khung bên phải,
                # không đẩy cột Trọng số ra ngoài.
                st.dataframe(pd.DataFrame({
                    "Quy tắc LIME": [ui.so_trong_chu(r_) for r_ in lr["rule"][:5]],
                    "Trọng số": lr["w"][:5],
                    "Trong top 5 SHAP": ["Có" if i in s5 else "Không" for i in l5]}).style.format(
                    {"Trọng số": lambda x_: f"{ui.so(x_):+.4f}"}), hide_index=True, width="stretch",
                    column_config={"Trong top 5 SHAP": st.column_config.TextColumn(
                        "Trong top 5 SHAP", help="Đặc trưng của quy tắc này có nằm trong 5 đặc trưng SHAP lớn nhất không")})
                st.markdown(f"Độ trùng top 5 giữa SHAP và LIME (Jaccard@5): **{ui.so(jac):.2f}**"
                            + (f", R² cục bộ của LIME: **{ui.so(lr['r2']):.3f}**" if LK and lr.get("r2") is not None else "")
                            + f". Thời gian tính: LIME {ui.so(lr['ms']):,.0f} ms, SHAP {ui.so(ex_ms):,.0f} ms.")
                if LK:
                    cap = ("Mỗi quy tắc ghi tên đặc trưng và khoảng giá trị. Trọng số dương nghĩa là đặc trưng đẩy về nhãn dự đoán, âm là kéo "
                           "ngược lại. Cấu hình như thực nghiệm T3: 2.000 mẫu nhiễu, nền 20.000 dòng train của bản khóa, rời rạc hóa tứ phân "
                           "vị, 18 đặc trưng, hạt 42 đặt lại trước mỗi lần (cả bộ rời rạc hóa), mẫu nhiễu đưa vào mô hình dạng float64. "
                           "Độ trùng thấp không cho biết phương pháp nào đúng.")
                    _b = (ui.doc_json_x("results", "lime", "xai_summary.json", mac_dinh={}) or {})
                    _b55 = _b.get("bang_5_5") or {}
                    if _b55:
                        cap += (f" Trên {_b55['so_mau']} mẫu của T3 (Bảng 5.5): Jaccard@5 trung bình {ui.so(_b55['jaccard5']):.3f} "
                                f"(mốc ngẫu nhiên {ui.so((_b.get('dong_thuan') or {}).get('moc_ngau_nhien', 0.174)):.3f}), top-1 trùng "
                                f"{ui.so(_b55['top1_phan_tram']):.1f}%, ổn định LIME {ui.so(_b55['on_dinh_lime_J_stab']):.3f}, R² trung bình "
                                f"{ui.so(_b55['trung_thanh_lime_R2_trung_binh']):.3f}; SHAP p50 {ui.so(_b55['shap_p50_ms']):.1f} ms, LIME p50 "
                                f"{ui.so(_b55['lime_p50_ms']):.1f} ms (1 luồng CPU, máy cá nhân).")
                else:
                    cap = ("Mỗi quy tắc ghi tên đặc trưng và khoảng giá trị. Trọng số dương nghĩa là đặc trưng đẩy về nhãn dự đoán, "
                           "âm là kéo ngược lại. Cấu hình: 2.000 mẫu, dữ liệu nền 5.000 dòng "
                           "của tập train, seed 42, tham số mặc định của thư viện lime. Độ trùng thấp không cho biết phương pháp nào đúng.")
                    try:
                        jm = json.load(open(ui.p("lime_jaccard_results.json"), encoding="utf-8"))["summary"]["j5_mean"]
                        cap += f" Trung bình ngoại tuyến trên các mẫu đã đo: Jaccard@5 = {ui.so(jm):.2f}."
                    except Exception:
                        pass
                st.caption(cap)
                # [NHOM1_JACCARD_EXPLAIN]
                _j_note = (
                    "**Vì sao Jaccard@5 giữa SHAP và LIME thường thấp?** "
                    "LIME chia khoảng giá trị liên tục (`discretize_continuous=True`), sinh 2.000 mẫu nhiễu loạn ngẫu nhiên "
                    "độc lập từng chiều rồi khớp hồi quy tuyến tính cục bộ; trong khi TreeSHAP tính chính xác đóng góp "
                    "trên cấu trúc rẽ nhánh phi tuyến của cây. "
                )
                try:
                    if LK:          # bộ khóa: cặp tương quan đo trên 20.000 dòng nền LIME của bản khóa (shap_summary.json)
                        _nt = (ui.doc_json_x("results", "shap", "shap_summary.json", mac_dinh={}) or {}).get("nhom_tuong_quan") or {}
                        _pairs = [{"Đặc trưng 1": c_["dac_trung_1"], "Đặc trưng 2": c_["dac_trung_2"],
                                   "Spearman": c_["spearman"], "Pearson": c_["pearson"]} for c_ in (_nt.get("cap") or [])]
                        _nguon_tq = (f"đo trên 20.000 dòng nền LIME (train của bản khóa) có **{len(_pairs)} cặp đặc trưng tương quan "
                                     f"mạnh** (|r| ≥ {ui.so(_nt.get('nguong', 0.65)):.2f} theo Spearman hoặc Pearson)")
                    else:
                        _cfg_p = os.path.join(os.path.dirname(os.path.dirname(__file__)), "du_lieu", "cau_hinh_thuc_nghiem.json")
                        _pairs = json.load(open(_cfg_p, encoding="utf-8")).get("high_corr_pairs", [])
                        _nguon_tq = (f"đo trên 50.000 dòng tập train (18 đặc trưng) cho thấy có **{len(_pairs)} cặp đặc trưng tương "
                                     "quan mạnh** (|r| ≥ 0,65 theo Spearman hoặc Pearson)")
                    if _pairs:
                        _top3 = "; ".join(
                            f"`{p_['Đặc trưng 1']}` ↔ `{p_['Đặc trưng 2']}` (Spearman {ui.so(p_['Spearman']):.2f}, Pearson {ui.so(p_['Pearson']):.2f})"
                            for p_ in _pairs[:3]
                        )
                        _j_note += (
                            f"Ngoài ra, {_nguon_tq}, nổi bật: {_top3}. Khi các đặc trưng mang thông tin chồng lấn, "
                            "LIME và TreeSHAP có thể chia trọng số cho các đặc trưng đại diện khác nhau."
                        )
                except Exception:
                    pass
                st.caption(_j_note)

        if has_label:
            with st.expander("Đối chiếu với nhãn trong file"):
                st.write(f"Nhãn trong file: **{r0.true}** — dự đoán {'ĐÚNG' if r0.true == r0.pred else 'SAI'}.")

        # ---------- Bước 6a: dòng giống cảnh báo này ----------
        with st.expander("Các dòng giống cảnh báo này (theo đặc trưng)"):
            Z = zmat(Xo)
            dist = np.sqrt(((Z - Z[pos]) ** 2).sum(axis=1))
            dist[pos] = np.inf
            nn = np.argsort(dist)[:5]
            pred_arr = res.pred.to_numpy()
            simdf = pd.DataFrame({
                "Mã": ids[nn],
                "Loại (dự đoán)": pred_arr[nn],
                "Tin cậy (%)": res.p_max.to_numpy()[nn] * 100,
                "Khoảng cách": dist[nn],
            })
            if has_label:
                simdf["Nhãn trong file"] = res.true.to_numpy()[nn]
            st.dataframe(simdf.style.format({"Khoảng cách": "{:.4f}"}, **ui.VN), hide_index=True, width="stretch", column_config={
                "Mã": st.column_config.NumberColumn("Mã", format="%d"),
                "Tin cậy (%)": st.column_config.ProgressColumn("Tin cậy (%)", min_value=0, max_value=100, format="%.0f"),
                "Khoảng cách": st.column_config.NumberColumn("Khoảng cách"),
            })
            same = int((pred_arr[nn] == r0.pred).sum())
            st.caption(f"{same}/5 dòng gần nhất cũng được dự đoán là {r0.pred}. Khoảng cách tính trên các đặc trưng "
                       "đã chuẩn hóa trong file này; 'giống' chỉ là gần nhau về số đo, không đảm bảo cùng nguyên nhân.")

        # ---------- Bước 6b: so sánh hai cảnh báo ----------
        with st.expander("So sánh với một cảnh báo khác"):
            others = res[res.alert & (res.row_id != sel)].sort_values("p_max").head(500)
            lab2 = {int(r.row_id): f"#{int(r.row_id)} · {r.pred} · tin cậy {r.p_max:.0%}" for r in others.itertuples()}
            other = st.selectbox("Chọn cảnh báo để so sánh", list(lab2.keys()), index=None,
                                 format_func=lambda r_: lab2[r_], placeholder="Chọn một cảnh báo",
                                 key=f"cmp_{key_cmp}")
            if other is not None:
                r1 = res[res.row_id == other].iloc[0]
                pos1 = int(np.where(ids == other)[0][0])
                sv1 = expl.shap_values(Xo.iloc[[pos1]])
                sv1 = np.stack(sv1, axis=2) if isinstance(sv1, list) else np.asarray(sv1)
                v1 = sv1[0, :, CL.index(r1.pred)]
                vals1 = Xo.iloc[pos1].to_numpy()
                c1, c2 = st.columns(2)
                c1.markdown(f"**#{sel}** · {r0.pred} · tin cậy {r0.p_max:.0%} · {r0.level}")
                c2.markdown(f"**#{other}** · {r1.pred} · tin cậy {r1.p_max:.0%} · {r1.level}")
                oo = np.argsort(-(np.abs(v) + np.abs(v1)))[:TOPK]
                cmp_df = pd.DataFrame({
                    "Đặc trưng": [VI.get(FEATS[i], FEATS[i]) for i in oo],
                    f"Giá trị #{sel}": vals[oo],
                    f"Giá trị #{other}": vals1[oo],
                    f"SHAP #{sel} ({r0.pred})": v[oo],
                    f"SHAP #{other} ({r1.pred})": v1[oo],
                })
                st.dataframe(cmp_df.style.format({c_: ((lambda x_: f"{ui.so(x_):+.4f}") if c_.startswith("SHAP") else ui.so_gon)
                                                  for c_ in cmp_df.columns if c_ != "Đặc trưng"}),
                             hide_index=True, width="stretch")
                st.caption("Hai cảnh báo " + ("cùng" if r0.pred == r1.pred else "khác") + " loại dự đoán. "
                           "SHAP mỗi cảnh báo tính cho lớp mà mô hình dự đoán; chỉ so sánh độ lớn giữa hai cảnh báo khi cùng lớp.")

        # ---------- Quyết định (Bước 4) ----------
        st.markdown("#### Quyết định của bạn")
        key = f"{FK}|{sel}"
        e_xl = xl.get(int(sel))
        if e_xl is not None:
            st.info(f"Cảnh báo này đã có quyết định: **{e_xl.get('decision', '')}** (lúc {gio_ngan(e_xl.get('time'))}, "
                    f"{e_xl.get('nguon', 'nhật ký')}). Lưu quyết định mới thì quyết định mới nhất được tính.")
        choice = st.radio("Chọn cách xử lý", DECISIONS, key=f"ch_{key}")
        note = st.text_input("Ghi chú (tùy chọn)", key=f"nt_{key}")
        if WEB:
            st.caption("Bản web: quyết định và ghi chú chỉ lưu trong phiên của bạn, người xem khác không thấy; "
                       "tải lại trang (F5) thì mất. Muốn giữ, bấm Tải nhật ký ở cuối trang.")
        if st.button("Lưu quyết định vào nhật ký", key=f"sv_{key}", type="primary"):
            write_log([{"type": "decision", "time": now(), "file": fname, "file_sha256": fsha, "row_id": int(sel),
                        "pred": r0.pred, "p": round(float(r0.p_max), 4), "level": r0.level,
                        "decision": choice, "note": note, "explain_ms": round(ex_ms, 1), "top": top}
                       | ({"mo_hinh": TEN_KHOA, "model_sha256": TK["sha"]} if LK else {})])
            nxt = q[(~q.done) & (q.row_id != sel)]
            if len(nxt):
                st.session_state["sel_id"] = (FK, int(nxt.row_id.iloc[0]))
            st.session_state["skip_sel"] = True
            st.toast(f"Đã lưu quyết định cho #{sel}. Chuyển sang cảnh báo tiếp theo.")
            st.rerun()

# ---------- Nhật ký quyết định ----------
st.divider()
with st.expander("Nhật ký quyết định đã lưu"):
    if WEB:
        st.caption("Bản web: 'nhật ký có sẵn' là các quyết định đã lưu khi chạy thử trên máy cá nhân, đưa lên cùng bản web; "
                   "'phiên này' là quyết định bạn lưu, chỉ bạn thấy và mất khi tải lại trang.")
    dd = pd.DataFrame(dec_all)
    if dd.empty:
        st.info("Chưa có quyết định nào được lưu.")
    else:
        st.write(f"Tổng số quyết định: **{len(dd)}**")
        st.dataframe(dd["decision"].value_counts().rename_axis("Quyết định").reset_index(name="Số quyết định"), hide_index=True)
        cols = [c_ for c_ in ["time", "file", "row_id", "pred", "level", "p", "decision", "note"] + (["nguon"] if WEB else [])
                if c_ in dd.columns]
        # 25/11 tối: bảng hiển thị dùng tên cột tiếng Việt, giờ dạng ngày/tháng/năm; tệp tải về vẫn giữ nguyên tên trường.
        bang_nk = dd[cols].iloc[::-1].head(200).copy()
        if "time" in bang_nk.columns:
            bang_nk["time"] = bang_nk["time"].map(gio_ngan)
        if "p" in bang_nk.columns:
            bang_nk["p"] = pd.to_numeric(bang_nk["p"], errors="coerce") * 100
        bang_nk = bang_nk.rename(columns={"time": "Thời điểm", "file": "File", "row_id": "Mã cảnh báo", "pred": "Dự đoán",
                                          "level": "Mức", "p": "Tin cậy (%)", "decision": "Quyết định", "note": "Ghi chú",
                                          "nguon": "Nguồn"})
        st.dataframe(bang_nk.style.format({"Tin cậy (%)": "{:.1f}"} if "Tin cậy (%)" in bang_nk.columns else {}, **ui.VN),
                     hide_index=True, width="stretch", column_config={
            "Mã cảnh báo": st.column_config.NumberColumn("Mã cảnh báo", format="%d"),
            "Tin cậy (%)": st.column_config.NumberColumn("Tin cậy (%)")})
        if WEB:
            data_nk = "".join(json.dumps({k_: v_ for k_, v_ in e_.items() if k_ != "nguon"}, ensure_ascii=False) + "\n"
                              for e_ in dec_all).encode("utf-8")
        else:
            with open(LOG, "rb") as fh:
                data_nk = fh.read()
        st.download_button("Tải nhật ký (JSONL)", data_nk, file_name="app_analysis_log.jsonl")
