import sys, json, time
import numpy as np, pandas as pd, joblib, shap
sys.stdout.reconfigure(encoding="utf-8")

D = r"D:\doan\processed"
FEATS = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]
m = joblib.load(D + r"\model_HGB_B.joblib")
te = pd.read_parquet(D + r"\test.parquet", columns=FEATS + ["category"])
X = te[FEATS].astype("float32").iloc[:20]

expl = shap.TreeExplainer(m)

def to3d(sv):
    return np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)

t0 = time.time(); a2 = to3d(expl.shap_values(X.iloc[:2])); t2 = time.time() - t0
t0 = time.time(); a20 = to3d(expl.shap_values(X)); t20 = time.time() - t0
print(f"2 dòng : {t2:.3f}s  ({t2/2*1000:.1f} ms/dòng)")
print(f"20 dòng: {t20:.3f}s  ({t20/20*1000:.1f} ms/dòng)")
print("shape SHAP:", a20.shape, "(dòng, đặc trưng, lớp)")

raw = m.decision_function(X)
ev = np.asarray(expl.expected_value).reshape(1, -1)
recon = ev + a20.sum(axis=1)
print("Sai số cộng tính lớn nhất:", float(np.abs(recon - raw).max()))