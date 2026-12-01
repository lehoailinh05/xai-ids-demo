import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"          # 1 luong, giong bang so sanh tren tap test
import json, sys, time, platform
import numpy as np, pandas as pd, joblib, sklearn

D = os.environ.get("XAIIDS_DIR", r"D:\doan\processed")
WARM, N = 50, 1000
feats = json.load(open(os.path.join(D, "selected_features.json"), encoding="utf-8"))["selected"]
val = pd.read_parquet(os.path.join(D, "val.parquet"), columns=feats)   # chi doc validation, khong doc test
X = val[feats].to_numpy(dtype="float32")[:WARM + N]
print(f"Do tren {N} dong validation, bo {WARM} lan dau, 1 luong CPU.")


def measure(model):
    for i in range(WARM):
        model.predict_proba(X[i:i + 1])
    lat = []
    for i in range(WARM, WARM + N):
        t = time.perf_counter()
        model.predict_proba(X[i:i + 1])
        lat.append((time.perf_counter() - t) * 1000)
    a = np.array(lat)
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean())}


R = {"protocol": f"1 luong CPU, bo {WARM} lan dau, {N} lan goi predict_proba mot dong, dong lay tu tap validation",
     "python": platform.python_version(), "sklearn": sklearn.__version__}
for name, fn in (("HGB_B", "model_HGB_B.joblib"), ("MLP", "model_MLP.joblib")):
    m = joblib.load(os.path.join(D, fn))
    R[name] = measure(m)
    print(f"{name}: p50 {R[name]['p50_ms']:.3f} ms | p95 {R[name]['p95_ms']:.3f} ms | p99 {R[name]['p99_ms']:.3f} ms")
out = os.path.join(D, "mlp_latency_1thread.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print("Da ghi", out)