import os
import pandas as pd

RAW = r"D:\xai-iot-ids\archive\ciciot2023.parquet"
PROC = r"D:\doan\processed"
OUT = r"D:\doan\processed\so_sanh_phan_bo.csv"
LABEL = "category"


def build(raw_labels, splits):
    tab = pd.DataFrame({"goc": raw_labels.astype(str).value_counts()})
    for k, s in splits.items():
        tab[k] = s.astype(str).value_counts()
    tab = tab.fillna(0).astype("int64")
    for c in list(tab.columns):
        tab["%" + c] = (tab[c] / tab[c].sum() * 100).round(2)
    tab["ti_so_test/goc"] = (tab["%test"] / tab["%goc"]).round(2)
    return tab.sort_values("goc", ascending=False)


def main():
    raw = pd.read_parquet(RAW, columns=[LABEL])[LABEL]
    splits = {sp: pd.read_parquet(os.path.join(PROC, sp + ".parquet"), columns=[LABEL])[LABEL]
              for sp in ("train", "val", "test")}
    tab = build(raw, splits)
    pd.set_option("display.width", 200)
    print(tab.to_string())
    print("\nTong dong: goc %s | train %s | val %s | test %s" % tuple(
        format(int(tab[c].sum()), ",") for c in ("goc", "train", "val", "test")))
    tab.to_csv(OUT, encoding="utf-8-sig")
    print("Da luu:", OUT)
    print("Ti so test/goc > 1: nhom chiem ty le cao hon sau khi bo trung; < 1: thap hon.")


if __name__ == "__main__":
    main()