import sys, json, time
import numpy as np, pandas as pd, joblib, shap
from lime.lime_tabular import LimeTabularExplainer
sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED, TOPK, N_SAMPLES = 42, 5, 2000
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]
m = joblib.load(D + r"\model_HGB_B.joblib")
CL = [str(c) for c in m.classes_]; cid = {c: i for i, c in enumerate(CL)}
sh = json.load(open(D + r"\shap_hgb_results.json", encoding="utf-8"))

te = pd.read_parquet(D + r"\test.parquet", columns=FEATS + ["category"])
X = te[FEATS].astype("float32").reset_index(drop=True)
y = te["category"].astype(str).to_numpy()
pred = m.predict(X).astype(str)

tr = pd.read_parquet(D + r"\train.parquet", columns=FEATS)
tr = tr.sample(n=20000, random_state=SEED)[FEATS].astype("float32")   # chỉ dùng TRAIN để LIME học phân phối

def predict_fn(a):
    return m.predict_proba(pd.DataFrame(a, columns=FEATS).astype("float32"))

def make_explainer(seed):
    return LimeTabularExplainer(tr.to_numpy(), feature_names=FEATS, class_names=CL,
                                mode="classification", discretize_continuous=True, random_state=seed)

def lime_top(expl, row, label, k=TOPK):
    e = expl.explain_instance(row, predict_fn, labels=[label], num_features=len(FEATS), num_samples=N_SAMPLES)
    w = sorted(e.as_map()[label], key=lambda t: -abs(t[1]))
    return [FEATS[i] for i, _ in w[:k]], [(FEATS[i], float(v)) for i, v in w[:k]]

def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0

expl = make_explainer(SEED)
rng = np.random.default_rng(SEED)

# ---- 1) ca cục bộ: so SHAP và LIME ----
print("=== LIME so với SHAP trên các ca cục bộ ===")
local_out = []
for c in sh["local"]:
    r = c["test_row"]; p = c["pred"]
    shap_top = [d["feature"] for d in c["top_pred_class"]]
    lime_f, lime_w = lime_top(expl, X.iloc[r].to_numpy(), cid[p])
    j = jac(shap_top, lime_f)
    local_out.append({"test_row": r, "true": c["true"], "pred": p, "jaccard": j,
                      "shap_top": shap_top, "lime_top": lime_f})
    print(f"[{'ĐÚNG' if c['correct'] else 'SAI '}] dòng {r} {c['true']}->{p}  Jaccard@5={j:.2f}")
    print("   SHAP:", ", ".join(shap_top))
    print("   LIME:", ", ".join(lime_f))

# ---- 2) Jaccard trên nhiều mẫu ----
gidx = np.array(sh["global"]["sample_idx"])
pick = []
for c in CL:
    cor = gidx[(y[gidx] == c) & (pred[gidx] == c)]
    wr = gidx[(y[gidx] == c) & (pred[gidx] != c)]
    pick += list(rng.permutation(cor)[:20]) + list(rng.permutation(wr)[:10])
pick = np.array(pick)
print(f"\nSố mẫu so sánh: {len(pick)}  (đúng={int((y[pick]==pred[pick]).sum())}, sai={int((y[pick]!=pred[pick]).sum())})")

expl_shap = shap.TreeExplainer(m)
sv = expl_shap.shap_values(X.iloc[pick])
sv = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)

rows = []; t_lime = []
for n, r in enumerate(pick):
    p = pred[r]
    s_top = [FEATS[i] for i in np.argsort(-np.abs(sv[n, :, cid[p]]))[:TOPK]]
    t0 = time.perf_counter()
    l_top, _ = lime_top(expl, X.iloc[r].to_numpy(), cid[p])
    t_lime.append((time.perf_counter() - t0) * 1000)
    rows.append({"row": int(r), "true": y[r], "pred": p, "correct": bool(y[r] == p),
                 "j5": jac(s_top, l_top), "j3": jac(s_top[:3], l_top[:3]),
                 "top1_same": s_top[0] == l_top[0]})
    if (n + 1) % 50 == 0:
        print(f"  LIME {n + 1}/{len(pick)}", flush=True)
df = pd.DataFrame(rows)

print("\n=== Jaccard SHAP-LIME ===")
print(f"Toàn bộ   : J@5 trung bình={df.j5.mean():.3f} trung vị={df.j5.median():.3f} | J@3={df.j3.mean():.3f} | top-1 trùng={df.top1_same.mean()*100:.1f}%")
for flag, name in [(True, "Dự đoán đúng"), (False, "Dự đoán sai ")]:
    d = df[df.correct == flag]
    if len(d):
        print(f"{name}: n={len(d)}  J@5={d.j5.mean():.3f}  J@3={d.j3.mean():.3f}  top-1 trùng={d.top1_same.mean()*100:.1f}%")
print("Theo lớp thật (J@5):")
for c in CL:
    d = df[df.true == c]
    if len(d):
        print(f"  {c:<11} n={len(d):<3} J@5={d.j5.mean():.3f}")

# ---- 3) Độ ổn định LIME (SHAP tất định => 1.0) ----
stab_rows = list(pick[::max(1, len(pick) // 30)][:30])
stab = []
for r in stab_rows:
    p = pred[r]; tops = []
    for sd in [1, 2, 3]:
        f, _ = lime_top(make_explainer(sd), X.iloc[r].to_numpy(), cid[p]); tops.append(f)
    stab.append(np.mean([jac(tops[0], tops[1]), jac(tops[0], tops[2]), jac(tops[1], tops[2])]))
print(f"\n=== Độ ổn định LIME (3 hạt giống, {len(stab_rows)} mẫu): Jaccard@5 trung bình giữa các lần chạy = {np.mean(stab):.3f} (min {np.min(stab):.2f}) ===")

# ---- 4) Thời gian ----
ts = []
for r in pick[:30]:
    t0 = time.perf_counter(); expl_shap.shap_values(X.iloc[[r]]); ts.append((time.perf_counter() - t0) * 1000)
print("\n=== Thời gian giải thích 1 mẫu (1 dòng, máy này) ===")
print(f"SHAP: p50={np.percentile(ts,50):.0f} ms  p95={np.percentile(ts,95):.0f} ms")
print(f"LIME: p50={np.percentile(t_lime,50):.0f} ms  p95={np.percentile(t_lime,95):.0f} ms  (num_samples={N_SAMPLES})")

json.dump({"model": "HGB_B", "topk": TOPK, "lime_num_samples": N_SAMPLES, "seed": SEED,
           "local": local_out, "jaccard_rows": rows,
           "summary": {"j5_mean": float(df.j5.mean()), "j5_median": float(df.j5.median()),
                       "j3_mean": float(df.j3.mean()), "top1_same": float(df.top1_same.mean()),
                       "j5_correct": float(df[df.correct].j5.mean()),
                       "j5_wrong": float(df[~df.correct].j5.mean()) if (~df.correct).any() else None},
           "lime_stability_j5_mean": float(np.mean(stab)), "lime_stability_j5_min": float(np.min(stab)),
           "time_ms": {"shap_p50": float(np.percentile(ts, 50)), "shap_p95": float(np.percentile(ts, 95)),
                       "lime_p50": float(np.percentile(t_lime, 50)), "lime_p95": float(np.percentile(t_lime, 95))}},
          open(D + r"\lime_jaccard_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nĐã lưu lime_jaccard_results.json")