import json, os, sys, time, warnings
import numpy as np, pandas as pd, joblib
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings("ignore")

D = r"D:\doan\processed"
EXT = "parquet"
a = sys.argv[1:]
if "--dir" in a: D = a[a.index("--dir") + 1]
if "--ext" in a: EXT = a[a.index("--ext") + 1]
MAXITER = int(a[a.index("--maxiter") + 1]) if "--maxiter" in a else 40
BALANCED = "--balanced" in a
SEED = 42
LABEL = "category"
N_LAT = 2000

def load(n):
    p = os.path.join(D, f"{n}.{EXT}")
    return pd.read_parquet(p) if EXT == "parquet" else pd.read_csv(p)

FEATS = json.load(open(os.path.join(D, "selected_features.json"), encoding="utf-8"))["selected"]
train, val = load("train"), load("val")   # KHONG doc test
Xtr = train[FEATS].to_numpy(dtype="float32"); ytr = train[LABEL].astype(str).to_numpy()
Xva = val[FEATS].to_numpy(dtype="float32");   yva = val[LABEL].astype(str).to_numpy()
N_LAT = min(N_LAT, len(Xva))
print(f"Train {len(Xtr):,} dong, val {len(Xva):,} dong, {len(FEATS)} dac trung. Khong dung test.")

sc = StandardScaler().fit(Xtr)            # chi fit tren train
mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam", batch_size=512,
                    max_iter=MAXITER, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
                    random_state=SEED, verbose=True)
t0 = time.perf_counter()
if BALANCED:
    w = compute_sample_weight("balanced", ytr)
    try:
        mlp.fit(sc.transform(Xtr), ytr, sample_weight=w)
        print("Huan luyen co trong so lop (balanced).")
    except TypeError:
        print("Ban sklearn nay khong ho tro sample_weight cho MLP -> huan luyen khong trong so.")
        mlp.fit(sc.transform(Xtr), ytr)
else:
    mlp.fit(sc.transform(Xtr), ytr)
train_s = time.perf_counter() - t0
print(f"Huan luyen xong sau {mlp.n_iter_} epoch, {train_s:.0f} giay")
pipe = Pipeline([("sc", sc), ("mlp", mlp)])
mpath = os.path.join(D, "model_MLP.joblib")
joblib.dump(pipe, mpath)

hgb = joblib.load(os.path.join(D, "model_HGB_B.joblib"))
CL = [str(c) for c in hgb.classes_]

def evaluate(model, name):
    P = model.predict_proba(Xva)
    pred = np.array([str(c) for c in model.classes_])[P.argmax(axis=1)]
    isb = yva == "Benign"
    res = dict(macro_f1=float(f1_score(yva, pred, labels=CL, average="macro", zero_division=0)),
               acc=float((pred == yva).mean()),
               far=float((pred[isb] != "Benign").mean()),
               det=float((pred[~isb] != "Benign").mean()))
    res["per_class_f1"] = dict(zip(CL, f1_score(yva, pred, labels=CL, average=None, zero_division=0).round(4).tolist()))
    t = time.perf_counter(); model.predict_proba(Xva); res["batch_rows_per_s"] = len(Xva) / (time.perf_counter() - t)
    lat = []
    for i in range(N_LAT):
        t = time.perf_counter(); model.predict_proba(Xva[i:i + 1]); lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)
    res["lat_ms"] = dict(median=float(np.median(lat)), p95=float(np.percentile(lat, 95)), p99=float(np.percentile(lat, 99)))
    return res

print("Dang danh gia tren VALIDATION (ca do toc do mot dong, mat vai phut)...")
R = {"HGB_B": evaluate(hgb, "HGB_B"), "MLP": evaluate(pipe, "MLP")}
R["HGB_B"]["size_mb"] = os.path.getsize(os.path.join(D, "model_HGB_B.joblib")) / 1e6
R["MLP"]["size_mb"] = os.path.getsize(mpath) / 1e6
R["MLP"]["epochs"] = int(mlp.n_iter_); R["MLP"]["train_seconds"] = float(train_s); R["MLP"]["balanced"] = BALANCED
R["note"] = "Tat ca tren tap validation. Toc do do tren may nay, mot dong moi lan goi predict_proba."

print("\n=== SO SANH TREN VALIDATION ===")
rows = []
for k in ["HGB_B", "MLP"]:
    r = R[k]
    rows.append(dict(mo_hinh=k, macro_f1=round(r["macro_f1"], 4), acc=round(r["acc"], 4), far=round(r["far"], 4), det=round(r["det"], 4),
                     size_mb=round(r["size_mb"], 2), lat_median_ms=round(r["lat_ms"]["median"], 3),
                     lat_p95_ms=round(r["lat_ms"]["p95"], 3), lat_p99_ms=round(r["lat_ms"]["p99"], 3),
                     batch_rows_s=int(r["batch_rows_per_s"])))
print(pd.DataFrame(rows).set_index("mo_hinh").T.to_string())
print("\n=== F1 THEO LOP (validation) ===")
print(pd.DataFrame({k: R[k]["per_class_f1"] for k in ["HGB_B", "MLP"]}).to_string())
out = os.path.join(D, "mlp_val_results.json")
json.dump(R, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nDa luu:", out, "va", mpath)