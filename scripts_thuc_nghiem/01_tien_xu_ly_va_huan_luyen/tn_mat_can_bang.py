import os, json, glob
import pandas as pd
import joblib
from sklearn.metrics import classification_report, f1_score

PROC = r"D:\doan\processed"

feats = json.load(open(os.path.join(PROC, "selected_features.json"), encoding="utf-8"))["selected"]
tr = pd.read_parquet(os.path.join(PROC, "train.parquet"))
val_path = glob.glob(os.path.join(PROC, "val*.parquet"))[0]
va = pd.read_parquet(val_path)
print("train:", len(tr), "dong | validation:", len(va), "dong (", os.path.basename(val_path), ")")

print("\nSo dong moi lop trong train:")
print(tr["category"].value_counts())

model = joblib.load(os.path.join(PROC, "model_HGB_B.joblib"))
print("\nSieu tham so HGB_B:")
print(model.get_params())

pred = model.predict(va[feats])
print("\nMacro-F1 tren validation:", round(f1_score(va["category"], pred, average="macro"), 4), "(ky vong khoang 0.704)")
print(classification_report(va["category"], pred, digits=4))