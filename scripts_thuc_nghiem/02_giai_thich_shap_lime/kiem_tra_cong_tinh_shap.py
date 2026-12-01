# -*- coding: utf-8 -*-
"""Kiem tra tinh cong tinh cua SHAP tren mo hinh HGB_B cua demo (thuc nghiem 1).
Voi moi dong va moi lop: tong SHAP cua 18 dac trung + gia tri co so phai bang dau ra tho cua mo hinh.
Chi DOC file (model, selected_features.json, test.parquet), khong ghi gi vao D:\\doan\\processed.

Cach chay (trong thu muc demo, da bat venv_thu):
    python kiem_tra_cong_tinh_shap.py          (300 dong, mac dinh)
    python kiem_tra_cong_tinh_shap.py 1000     (1000 dong)
Gui lai toan bo phan in ra man hinh cho minh de dien vao bao cao."""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import shap

D = os.environ.get("XAIIDS_DIR", r"D:\doan\processed")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300

feats = json.load(open(os.path.join(D, "selected_features.json"), encoding="utf-8-sig"))["selected"]
m = joblib.load(os.path.join(D, "model_HGB_B.joblib"))
cl = [str(c) for c in m.classes_]
X = pd.read_parquet(os.path.join(D, "test.parquet"), columns=feats).sample(N, random_state=42).astype("float32")

ex = shap.TreeExplainer(m)
t0 = time.perf_counter()
sv = ex.shap_values(X, check_additivity=False)   # tu so sanh ben duoi, khong de shap dung giua chung
sv = np.stack(sv, axis=2) if isinstance(sv, list) else np.asarray(sv)      # (n, 18, so_lop)
base = np.asarray(ex.expected_value, dtype=float).reshape(-1)              # (so_lop,)
rec = sv.sum(axis=1) + base                                                # (n, so_lop)
raw = np.asarray(m.decision_function(X), dtype=float)                      # (n, so_lop)
err = np.abs(rec - raw)

print("Mo hinh:", os.path.join(D, "model_HGB_B.joblib"))
print(f"So dong kiem tra: {N} (seed 42), so lop: {len(cl)}, so dac trung: {len(feats)}, thoi gian SHAP: {time.perf_counter() - t0:.1f} s")
print(f"Sai lech lon nhat |tong SHAP + co so - dau ra tho|: {err.max():.3e}")
print(f"Sai lech trung binh: {err.mean():.3e}")
print("Sai lech lon nhat theo lop:")
for j, c in enumerate(cl):
    print(f"  {c:<12} {err[:, j].max():.3e}")
print("Lop du doan tu dau ra tho == lop du doan tu (tong SHAP + co so):",
      bool((raw.argmax(axis=1) == rec.argmax(axis=1)).all()))
print("shap", shap.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
