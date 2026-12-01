import os, sys, json, time
import numpy as np
import pandas as pd

PROC = sys.argv[1] if len(sys.argv) > 1 else r"D:\doan\processed"
N_PER_CLASS = int(sys.argv[2]) if len(sys.argv) > 2 else 2000   # so dong truy van moi lop
CLASS_COL = "category"
SEED = 42
CHUNK = 50

feats = json.load(open(os.path.join(PROC, "selected_features.json"), encoding="utf-8"))["selected"]
tr = pd.read_parquet(os.path.join(PROC, "train.parquet"), columns=feats + [CLASS_COL])
te = pd.read_parquet(os.path.join(PROC, "test.parquet"), columns=feats + [CLASS_COL])
for name, df in (("train", tr), ("test", te)):
    miss = [c for c in feats + [CLASS_COL] if c not in df.columns]
    if miss:
        print("LOI: thieu cot", miss, "trong", name)
        print("Cac cot hien co:", list(df.columns))
        sys.exit(1)
print(f"train {len(tr):,} dong, test {len(te):,} dong, {len(feats)} dac trung")
if len(tr) < 100000:
    print("CANH BAO: train.parquet co ve la ban mau, can file train day du trong D:\\doan\\processed")

# ---- 1. trung lap chinh xac tren 18 dac trung ----
print("\n[1] Dang tim dong test trung het mot dong train tren 18 dac trung (khoang 1-2 phut) ...", flush=True)
t0 = time.time()
key = feats
tr_keys = tr[key].drop_duplicates()
tr_keys["_in_train"] = 1
m = te[key].merge(tr_keys, on=key, how="left")
te_dup = m["_in_train"].notna().to_numpy()
te_dup_by_class = pd.Series(te_dup).groupby(te[CLASS_COL].to_numpy()).agg(["mean", "sum", "size"])
print(f"\n[1] Dong test co 18 dac trung TRUNG HET voi mot dong train: {te_dup.mean()*100:.2f}% ({te_dup.sum():,}/{len(te):,})  ({time.time()-t0:.0f}s)")
print((te_dup_by_class.assign(mean=lambda d: d["mean"]*100)
       .rename(columns={"mean": "% trung", "sum": "so dong trung", "size": "so dong"}).round(2)).to_string())

# ---- 2. khoang cach gan nhat ----
mu = tr[feats].mean().to_numpy(dtype=np.float64).copy()
sd = tr[feats].std().to_numpy(dtype=np.float64).copy()
sd[sd == 0] = 1.0
Xtr = ((tr[feats].to_numpy(dtype=np.float64) - mu) / sd).astype(np.float32)
labtr = tr[CLASS_COL].to_numpy()
sq = (Xtr ** 2).sum(1)

rng = np.random.default_rng(SEED)


def sample_idx(labels, n):
    out = []
    for c in np.unique(labels):
        ix = np.where(labels == c)[0]
        out.append(rng.choice(ix, size=min(n, len(ix)), replace=False))
    return np.concatenate(out)


def nn_dist(Q, ten, exclude_self_idx=None):
    """Khoang cach Euclid den dong gan nhat trong train (da chuan hoa). Tra ve (dist, nhan cua dong gan nhat)."""
    t_bd = time.time()
    d_out = np.empty(len(Q), dtype=np.float32)
    l_out = np.empty(len(Q), dtype=object)
    for s in range(0, len(Q), CHUNK):
        if (s // CHUNK) % 50 == 0:
            print(f"    {ten}: {s:,}/{len(Q):,} dong, da chay {time.time() - t_bd:.0f}s", flush=True)
        q = Q[s:s + CHUNK]
        d2 = sq[None, :] - 2.0 * (q @ Xtr.T) + (q ** 2).sum(1)[:, None]
        if exclude_self_idx is not None:
            ex = exclude_self_idx[s:s + CHUNK]
            d2[np.arange(len(q)), ex] = np.inf
        j = d2.argmin(1)
        d_out[s:s + CHUNK] = np.sqrt(np.maximum(d2[np.arange(len(q)), j], 0))
        l_out[s:s + CHUNK] = labtr[j]
    return d_out, l_out


ti = sample_idx(te[CLASS_COL].to_numpy(), N_PER_CLASS)
Xte = ((te[feats].to_numpy(dtype=np.float64)[ti] - mu) / sd).astype(np.float32)
lab_te = te[CLASS_COL].to_numpy()[ti]
print(f"\n[2] Khoang cach gan nhat (da chuan hoa), {len(ti):,} dong test lay mau, toi da {N_PER_CLASS} dong moi lop ...")
t0 = time.time()
d_te, nl_te = nn_dist(Xte, "test->train")
print(f"    xong test->train ({time.time()-t0:.0f}s)")

ri = sample_idx(labtr, N_PER_CLASS)
t0 = time.time()
d_tr, nl_tr = nn_dist(Xtr[ri], "train->train", exclude_self_idx=ri)
print(f"    xong train->train (bo chinh no) ({time.time()-t0:.0f}s)")

rows = []
for c in sorted(np.unique(lab_te)):
    a, b = d_te[lab_te == c], d_tr[labtr[ri] == c]
    rows.append({
        "lop": c, "n_test": int((lab_te == c).sum()),
        "test->train median": np.median(a), "train->train median": np.median(b),
        "ti so": np.median(a) / max(np.median(b), 1e-9),
        "% test co lang gieng <0.01": (a < 0.01).mean() * 100,
        "% train co lang gieng <0.01": (b < 0.01).mean() * 100,
        "% lang gieng cung nhan (test)": (nl_te[lab_te == c] == c).mean() * 100,
    })
res = pd.DataFrame(rows).set_index("lop")
print(res.round(4).to_string())
a, b = d_te, d_tr
print(f"\nTong: test->train median {np.median(a):.4f}, train->train median {np.median(b):.4f}, "
      f"ti so {np.median(a)/max(np.median(b),1e-9):.3f}")
print("Cach doc: ti so ~1 nghia la test nam gan train dung bang cac dong train gan nhau, dung voi chia ngau nhien.")
print("Ti so ~1 va nhieu dong co lang gieng gan nhu trung (<0.01) cho thay co dong gan nhu song sinh giua hai tap;")
print("khong chung minh duoc chung cung phien mang, vi file khong co IP/thoi gian.")

out = os.path.join(PROC, "ro_ri_kiem_tra.json")
json.dump({"exact_dup_test_in_train_pct": float(te_dup.mean() * 100),
           "exact_dup_by_class": {k: float(v["mean"] * 100) for k, v in te_dup_by_class.iterrows()},
           "per_class": json.loads(res.to_json(orient="index")),
           "n_per_class": N_PER_CLASS, "seed": SEED}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nDa luu:", out)