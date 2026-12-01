import json, os, sys
import numpy as np, pandas as pd, joblib
from sklearn.metrics import f1_score

D = r"D:\doan\processed"
EXT = "parquet"
SPLIT = "val"
a = sys.argv[1:]
if "--dir" in a: D = a[a.index("--dir") + 1]
if "--ext" in a: EXT = a[a.index("--ext") + 1]
if "--split" in a: SPLIT = a[a.index("--split") + 1]
LABEL = "category"

def load(n):
    p = os.path.join(D, f"{n}.{EXT}")
    return pd.read_parquet(p) if EXT == "parquet" else pd.read_csv(p)

FEATS = json.load(open(os.path.join(D, "selected_features.json"), encoding="utf-8"))["selected"]
m = joblib.load(os.path.join(D, "model_HGB_B.joblib"))
train, val, other = load("train"), load("val"), load(SPLIT)
if SPLIT == "test":
    print("LUU Y: day la lan xem test them mot lan. Chi dung de mo ta, KHONG dung de chon/chinh mo hinh. Ghi vao bao cao.")
H = lambda d: pd.util.hash_pandas_object(d[FEATS].astype("float32"), index=False)
ht, hv, ho = H(train), H(val), H(other)

print(f"=== A. Tap danh gia: {SPLIT} ({len(other):,} dong) ===")
seen = ho.isin(set(ht)).to_numpy()
print(f"  Dong co vector dac trung (18) da xuat hien trong train: {seen.sum():,} ({seen.mean() * 100:.1f}%)")
y = other[LABEL].astype(str).to_numpy()
p = m.predict(other[FEATS].astype("float32")).astype(str)

def metrics(yy, pp):
    if len(yy) == 0:
        return dict(n=0, macro_f1=float("nan"), acc=float("nan"), far=float("nan"), det=float("nan"))
    labs = sorted(set(yy))
    isb = yy == "Benign"
    return dict(n=len(yy), macro_f1=f1_score(yy, pp, labels=labs, average="macro", zero_division=0),
                acc=float((yy == pp).mean()),
                far=float((pp[isb] != "Benign").mean()) if isb.any() else float("nan"),
                det=float((pp[~isb] != "Benign").mean()) if (~isb).any() else float("nan"))

rows = {"tat ca": metrics(y, p), "da thay trong train": metrics(y[seen], p[seen]), "chua thay trong train": metrics(y[~seen], p[~seen])}
tb = pd.DataFrame(rows).T
tb["n"] = tb["n"].astype(int)
print(tb.round(4).to_string())
print("  (Macro-F1 tinh tren cac lop co mat trong tung nhom con; nhom con it dong thi nhieu)")

print("=== B. Ti le dong 'da thay' theo lop ===")
sf = pd.DataFrame({"lop": y, "seen": seen}).groupby("lop")["seen"].agg(["size", "mean"])
sf.columns = ["so_dong", "ti_le_da_thay"]
sf["ti_le_da_thay"] = (sf["ti_le_da_thay"] * 100).round(1)
print(sf.sort_values("so_dong", ascending=False).to_string())

print("=== C. Tran do chinh xac vi dac trung trung nhau nhan khac nhau (train+val) ===")
tv = pd.concat([train[[LABEL]], val[[LABEL]]], ignore_index=True)
g = pd.DataFrame({"h": pd.concat([ht, hv], ignore_index=True).to_numpy(), "y": tv[LABEL].astype(str).to_numpy()})
cn = g.groupby(["h", "y"]).size().rename("n").reset_index()
ceil = cn.groupby("h")["n"].max().sum() / len(g)
print(f"  Do chinh xac toi da cua MOT bo phan loai bat ky tren 18 dac trung nay (chon nhan da so trong moi nhom trung): {ceil * 100:.2f}%")
cn = cn.sort_values(["h", "n"], ascending=[True, False])
cn["rk"] = cn.groupby("h").cumcount()
maj = cn[cn.rk == 0].set_index("h")["y"]
mi = cn[cn.rk > 0].copy()
mi["da_so"] = mi["h"].map(maj)
pairs = mi.groupby(["da_so", "y"])["n"].sum().sort_values(ascending=False).head(10)
print("  Cap nhan hay trung dac trung (nhan da so -> nhan thieu so: so dong thieu so):")
for (mj, mn), v in pairs.items():
    print(f"    {mj} -> {mn}: {v:,}")

out = dict(split=SPLIT, seen_share=float(seen.mean()), table=tb.to_dict(), ceiling=float(ceil))
json.dump(out, open(os.path.join(D, f"verify_overlap_{SPLIT}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Da luu:", os.path.join(D, f"verify_overlap_{SPLIT}.json"))