import json, os, sys
import numpy as np, pandas as pd, joblib

D = r"D:\doan\processed"
EXT = "parquet"
a = sys.argv[1:]
if "--dir" in a: D = a[a.index("--dir") + 1]
if "--ext" in a: EXT = a[a.index("--ext") + 1]
LABEL = "category"
p_ = os.path.join(D, f"val.{EXT}")
val = pd.read_parquet(p_) if EXT == "parquet" else pd.read_csv(p_)
FEATS = json.load(open(os.path.join(D, "selected_features.json"), encoding="utf-8"))["selected"]
m = joblib.load(os.path.join(D, "model_HGB_B.joblib"))
CL = [str(c) for c in m.classes_]

P = m.predict_proba(val[FEATS].astype("float32"))
oi = np.argsort(P, axis=1)
pred = np.array([CL[i] for i in oi[:, -1]])
pmax = P.max(axis=1)
p2 = np.sort(P, axis=1)[:, -2]
true = val[LABEL].astype(str).to_numpy()
ok = pred == true
alert = pred != "Benign"
true_attack = true != "Benign"
# dung dung quy tac cua ung dung
level = np.where((pmax < 0.6) | (p2 > 0.25), "Can xem xet", np.where(pmax < 0.9, "Kha chac", "Rat chac"))

print(f"Tap validation: {len(val):,} dong; {int(alert.sum()):,} canh bao (du doan khac Benign)")
print("\n=== A. Theo muc tin cay (chi tinh cac CANH BAO) ===")
rows = []
for lv in ["Can xem xet", "Kha chac", "Rat chac"]:
    s = alert & (level == lv)
    n = int(s.sum())
    rows.append(dict(muc=lv, so_canh_bao=n, ti_le=round(n / max(1, int(alert.sum())) * 100, 1),
                     dung_loai=round(float(ok[s].mean()) * 100, 1) if n else float("nan"),
                     la_tan_cong_that=round(float(true_attack[s].mean()) * 100, 1) if n else float("nan")))
ta = pd.DataFrame(rows).set_index("muc")
print(ta.to_string())
print("  dung_loai = % canh bao co du doan dung ca LOAI tan cong")
print("  la_tan_cong_that = % canh bao thuc su la tan cong (khong phai Benign) = 1 - ti le bao dong gia")

print("\n=== B. Hieu chinh xac suat top-1 (tat ca dong) ===")
bins = np.linspace(0, 1, 11)
idx = np.clip(np.digitize(pmax, bins) - 1, 0, 9)
ece = 0.0
rb = []
for b in range(10):
    s = idx == b
    if s.sum() == 0:
        continue
    conf, acc = float(pmax[s].mean()), float(ok[s].mean())
    ece += s.mean() * abs(conf - acc)
    rb.append(dict(khoang=f"{bins[b]:.1f}-{bins[b + 1]:.1f}", n=int(s.sum()), tin_cay_tb=round(conf * 100, 1), dung_thuc_te=round(acc * 100, 1)))
print(pd.DataFrame(rb).to_string(index=False))
print(f"  ECE (sai lech trung binh giua tin cay va ti le dung) = {ece * 100:.2f} diem phan tram")
print("  Neu 'tin_cay_tb' xa 'dung_thuc_te' thi xac suat chua duoc hieu chinh: khong goi la 'xac suat dung'.")

print("\n=== C. Ti le sai theo nguong p_max (tat ca dong) ===")
for thr in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    lo, hi = pmax < thr, pmax >= thr
    print(f"  p_max < {thr:.2f}: {lo.mean() * 100:5.1f}% dong, sai {100 - ok[lo].mean() * 100 if lo.any() else float('nan'):5.1f}% | "
          f"p_max >= {thr:.2f}: sai {100 - ok[hi].mean() * 100 if hi.any() else float('nan'):5.1f}%")

out = dict(levels=ta.reset_index().to_dict("records"), ece=float(ece), bins=rb)
json.dump(out, open(os.path.join(D, "verify_levels_val.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nDa luu:", os.path.join(D, "verify_levels_val.json"))