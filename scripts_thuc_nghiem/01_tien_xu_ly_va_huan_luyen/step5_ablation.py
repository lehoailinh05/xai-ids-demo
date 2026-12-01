import json, time, gc
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

D = r"D:\doan\processed"
SEED = 42
CUR = json.load(open(D + r"\selected_features.json", encoding="utf-8"))["selected"]
OLD = ["max_packet_size", "mean_packet_size", "header_length", "time_to_live", "ack_flag_number",
       "std_packet_size", "tcp", "inter_arrival_time", "min_packet_size", "https", "psh_flag_number",
       "udp", "protocol_type", "syn_flag_number", "llc", "rst_flag_number", "http", "fin_flag_number"]
SETS = {
    "A_hien_tai_18":               CUR,
    "B_bo_total_sum_packet_count": [f for f in CUR if f not in ("total_sum", "packet_count")],
    "C_bo_18_goc_cua_nhom":        OLD,
}
cols = sorted(set(CUR) | set(OLD)) + ["category"]
tr = pd.read_parquet(D + r"\train.parquet", columns=cols)
va = pd.read_parquet(D + r"\val.parquet", columns=cols)      # CHỈ dùng val, không đụng test
classes = sorted(tr["category"].unique())

results = {}
for name, feats in SETS.items():
    t0 = time.time()
    m = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_features="sqrt",
                               class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    m.fit(tr[feats].astype("float32"), tr["category"])
    pred = m.predict(va[feats].astype("float32"))
    f1 = f1_score(va["category"], pred, average=None, labels=classes)
    results[name] = {"n_features": len(feats), "macro_f1": float(f1.mean()),
                     "f1_by_class": dict(zip(classes, map(float, f1))), "seconds": round(time.time() - t0)}
    print(f"{name:30s} {len(feats)} đặc trưng | Macro-F1 val = {f1.mean():.4f} | {time.time() - t0:.0f}s", flush=True)
    del m; gc.collect()

print("\nF1 theo lớp (val):")
print(f"{'':30s}" + "".join(f"{c[:8]:>10s}" for c in classes))
for name, r in results.items():
    print(f"{name:30s}" + "".join(f"{r['f1_by_class'][c]:>10.3f}" for c in classes))
json.dump(results, open(D + r"\ablation_val.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nĐã lưu ablation_val.json")