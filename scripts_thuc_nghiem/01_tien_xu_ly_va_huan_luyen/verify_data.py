import json, os, sys
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

D = r"D:\doan\processed"
EXT = "parquet"
args = sys.argv[1:]
if "--dir" in args:
    D = args[args.index("--dir") + 1]
if "--ext" in args:
    EXT = args[args.index("--ext") + 1]
LABEL = "category"
SPLITS = ["train", "val", "test"]

def load(name):
    p = os.path.join(D, f"{name}.{EXT}")
    return pd.read_parquet(p) if EXT == "parquet" else pd.read_csv(p)

FEATS = json.load(open(os.path.join(D, "selected_features.json"), encoding="utf-8"))["selected"]
data = {s: load(s) for s in SPLITS}
report = {"features": FEATS}
ok = True
def flag(cond, msg_ok, msg_bad):
    global ok
    print(("  [DAT] " if cond else "  [CAN XEM] ") + (msg_ok if cond else msg_bad))
    if not cond:
        ok = False

print("=== 1. Kich thuoc va ti le chia ===")
n = {s: len(d) for s, d in data.items()}
tot = sum(n.values())
for s in SPLITS:
    print(f"  {s:5s}: {n[s]:>9,} dong ({n[s] / tot * 100:.2f}%)")
report["rows"] = n
flag(abs(n["train"] / tot - 0.70) < 0.01 and abs(n["val"] / tot - 0.15) < 0.01 and abs(n["test"] / tot - 0.15) < 0.01,
     "Ti le chia gan 70/15/15", "Ti le chia lech khoi 70/15/15 qua 1%")

print("=== 2. Cot dac trung va nhan ===")
for s in SPLITS:
    miss = [f for f in FEATS + [LABEL] if f not in data[s].columns]
    flag(not miss, f"{s}: du {len(FEATS)} dac trung + cot nhan", f"{s}: thieu cot {miss}")
flag(len(FEATS) == 18, "Co dung 18 dac trung", f"So dac trung = {len(FEATS)} (de cuong ghi 18)")
bad = [f for f in FEATS if f.lower() in ("label", "category", "label_detail", "packet_count")]
flag(not bad, "Khong co cot nhan/ro ri ten da biet trong dac trung", f"Dac trung nghi ro ri: {bad}")

print("=== 3. Phan bo nhan theo tap (ti le moi lop trong tung tap) ===")
cnt = pd.DataFrame({s: data[s][LABEL].astype(str).value_counts() for s in SPLITS}).fillna(0).astype(int)
cnt["tong"] = cnt.sum(axis=1)
for s in SPLITS:
    cnt[f"%{s}"] = (cnt[s] / cnt["tong"] * 100).round(1)
print(cnt.to_string())
report["class_counts"] = cnt[SPLITS + ["tong"]].to_dict()
big = cnt[cnt["tong"] >= 100]
dev = ((big["%train"] - 70).abs() > 3) | ((big["%val"] - 15).abs() > 3) | ((big["%test"] - 15).abs() > 3)
flag(not dev.any(), "Lop co >=100 dong deu chia gan 70/15/15 (phan tang)",
     "Lop lech ti le >3%: " + ", ".join(big.index[dev]))
print("  Luu y: lop < 100 dong cho ti le nhieu, khong ket luan.")

print("=== 4. Gia tri thieu / vo han ===")
for s in SPLITS:
    X = data[s][FEATS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
    nbad = int((~np.isfinite(X)).any(axis=1).sum())
    flag(nbad == 0, f"{s}: khong co NaN/inf", f"{s}: {nbad} dong co NaN/inf")

print("=== 5. Trung mau (bang bam dac trung) ===")
def hashes(d):
    return pd.util.hash_pandas_object(d[FEATS].astype("float32"), index=False)
H = {s: hashes(data[s]) for s in SPLITS}
for s in SPLITS:
    dup = int(H[s].duplicated().sum())
    print(f"  Trung ngay trong {s}: {dup:,} dong")
    report[f"dup_within_{s}"] = dup
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    shared = int(H[b].isin(set(H[a])).sum())
    flag(shared == 0, f"{b} khong co dong trung voi {a}", f"{shared:,} dong cua {b} co dac trung trung voi {a}")
    report[f"overlap_{a}_{b}"] = shared

print("=== 6. Xung dot nhan (cung dac trung, khac nhan) ===")
for s in SPLITS:
    g = pd.DataFrame({"h": H[s].to_numpy(), "y": data[s][LABEL].astype(str).to_numpy()}).groupby("h")["y"].nunique()
    nconf = int((g > 1).sum())
    flag(nconf == 0, f"{s}: khong co xung dot nhan", f"{s}: {nconf:,} nhom dac trung co >1 nhan")
    report[f"label_conflict_{s}"] = nconf

print("=== 7. Kiem tra ro ri don gian (cay 1 dac trung, Macro-F1 tren val) ===")
sub = data["train"].sample(min(60000, len(data["train"])), random_state=42)
ytr = sub[LABEL].astype(str)
yva = data["val"][LABEL].astype(str)
leak = {}
for f in FEATS:
    t = DecisionTreeClassifier(max_depth=3, random_state=42).fit(sub[[f]].astype("float32"), ytr)
    leak[f] = float(f1_score(yva, t.predict(data["val"][[f]].astype("float32")), average="macro"))
ls = pd.Series(leak).sort_values(ascending=False)
print(ls.round(3).to_string())
report["single_feature_macro_f1_val"] = ls.to_dict()
flag(ls.max() < 0.6, "Khong dac trung don le nao du doan gan het cac lop (khong thay dau hieu ro ri ro rang)",
     f"'{ls.index[0]}' mot minh dat Macro-F1 {ls.iloc[0]:.2f} tren val - can xem co ro ri nhan khong")

out = os.path.join(D, "verify_data_report.json")
json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print("\nKET LUAN:", "TAT CA DAT" if ok else "CO MUC CAN XEM XET (xem dong [CAN XEM])")
print("Da luu:", out)