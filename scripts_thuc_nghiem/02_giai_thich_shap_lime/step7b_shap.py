import sys, json, time
import numpy as np, pandas as pd, joblib, shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
SEED, PER_CLASS, TOPK = 42, 500, 5
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]
m = joblib.load(D + r"\model_HGB_B.joblib")
CL = [str(c) for c in m.classes_]
cid = {c: i for i, c in enumerate(CL)}

te = pd.read_parquet(D + r"\test.parquet", columns=FEATS + ["category"])
X = te[FEATS].astype("float32").reset_index(drop=True)
y = te["category"].astype(str).to_numpy()
pred = m.predict(X).astype(str)
proba = m.predict_proba(X)
rng = np.random.default_rng(SEED)

expl = shap.TreeExplainer(m)
def shap3d(df):
    sv = expl.shap_values(df)
    return np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)

# ---------- SHAP toàn cục ----------
idx = []
for c in CL:
    pool = np.where(y == c)[0]
    idx += list(rng.choice(pool, size=min(PER_CLASS, len(pool)), replace=False))
idx = np.array(sorted(idx))
print("Số mẫu SHAP toàn cục:", len(idx))

t0 = time.time(); parts = []
for s in range(0, len(idx), 500):
    parts.append(shap3d(X.iloc[idx[s:s + 500]]))
    print(f"  {min(s + 500, len(idx))}/{len(idx)}  ({time.time() - t0:.0f}s)", flush=True)
sv = np.concatenate(parts)
t_glob = time.time() - t0
print(f"Tổng {t_glob:.0f}s = {t_glob / len(idx) * 1000:.1f} ms/mẫu")

# SHAP của lớp THẬT của từng mẫu: "vì sao mẫu này là lớp đó"
per_class = {}
for c in CL:
    mask = y[idx] == c
    per_class[c] = np.abs(sv[mask][:, :, cid[c]]).mean(axis=0)
overall = np.mean([per_class[c] for c in CL], axis=0)   # mỗi lớp trọng số bằng nhau
order = np.argsort(-overall)
print("\nTop 10 đặc trưng (mean|SHAP|, trung bình đều các lớp):")
for i in order[:10]:
    print(f"  {FEATS[i]:<22}{overall[i]:.4f}")
print("\nTop 5 theo từng lớp:")
for c in CL:
    o = np.argsort(-per_class[c])[:5]
    print(f"  {c:<11}" + ", ".join(f"{FEATS[i]}({per_class[c][i]:.2f})" for i in o))

fig, ax = plt.subplots(figsize=(8, 6))
o = order[:15][::-1]
ax.barh([FEATS[i] for i in o], overall[o])
ax.set_xlabel("mean |SHAP| (trung bình đều 8 lớp)")
ax.set_title("SHAP toàn cục - HGB_B")
plt.tight_layout(); plt.savefig(D + r"\shap_global_hgb.png", dpi=150); plt.close()

# ---------- SHAP cục bộ: ca đúng và ca sai ----------
wanted = [("DoS", "DDoS"), ("DDoS", "DoS"), ("Web", "Recon"), ("Benign", "Recon"),
          ("BruteForce", "Benign"),
          ("Benign", "Benign"), ("DDoS", "DDoS"), ("Mirai", "Mirai"), ("Recon", "Recon")]
N_EACH = 2
cases = []
for t, p in wanted:
    pool = np.where((y == t) & (pred == p))[0]
    if len(pool) == 0:
        print("Không có ca", t, "->", p); continue
    for r in rng.choice(pool, size=min(N_EACH, len(pool)), replace=False):
        cases.append((t, p, int(r)))

def top(vals, row, k):
    o = np.argsort(-np.abs(vals))[:k]
    return [{"feature": FEATS[i], "shap": float(vals[i]), "value": float(row[i])} for i in o]

local = []
print("\n=== SHAP cục bộ ===")
for t, p, r in cases:
    t0 = time.perf_counter()
    a = shap3d(X.iloc[[r]])[0]
    ms = (time.perf_counter() - t0) * 1000
    row = X.iloc[r].to_numpy()
    rec = {"test_row": r, "true": t, "pred": p, "correct": t == p,
           "p_pred": float(proba[r, cid[p]]), "p_true": float(proba[r, cid[t]]),
           "explain_ms": ms, "top_pred_class": top(a[:, cid[p]], row, TOPK)}
    if t != p:
        rec["top_true_class"] = top(a[:, cid[t]], row, TOPK)
    local.append(rec)
    print(f"\n[{'ĐÚNG' if t == p else 'SAI '}] dòng {r}: thật={t} -> đoán={p}  "
          f"(P đoán={rec['p_pred']:.2f}, P thật={rec['p_true']:.2f}, {ms:.0f} ms)")
    for d in rec["top_pred_class"]:
        print(f"    đẩy về {p}: {d['feature']:<20} SHAP={d['shap']:+.3f}  giá trị={d['value']:.4g}")
    if t != p:
        for d in rec["top_true_class"]:
            print(f"    đẩy về {t}: {d['feature']:<20} SHAP={d['shap']:+.3f}  giá trị={d['value']:.4g}")

json.dump({"model": "HGB_B", "features": FEATS, "classes": CL, "seed": SEED,
           "global": {"n_samples": int(len(idx)), "per_class_n": PER_CLASS, "seconds": t_glob,
                      "sample_idx": [int(i) for i in idx],
                      "overall": {FEATS[i]: float(overall[i]) for i in order},
                      "per_class": {c: {FEATS[i]: float(per_class[c][i]) for i in range(len(FEATS))} for c in CL}},
           "local": local},
          open(D + r"\shap_hgb_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nĐã lưu shap_hgb_results.json và shap_global_hgb.png")