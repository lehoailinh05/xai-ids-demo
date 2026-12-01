import json, os, sys
import pandas as pd
import pyarrow.parquet as pq

D = sys.argv[1] if len(sys.argv) > 1 else r"D:\xai-iot-ids\archive"
pf_path = os.path.join(D, "ciciot2023.parquet")
rep_path = os.path.join(D, "cleaning_report.json")

pf = pq.ParquetFile(pf_path)
meta = pf.metadata
print("File:", pf_path)
print("Dung luong: %.1f MB" % (os.path.getsize(pf_path) / 1e6))
print("TONG SO DONG: %s" % format(meta.num_rows, ","))
print("So cot:", meta.num_columns, "| so row group:", meta.num_row_groups)
print("\nTen cot va kieu:")
for f in pf.schema_arrow:
    print("  %-28s %s" % (f.name, f.type))

cands = [c for c in pf.schema_arrow.names if c.strip().lower() in ("label", "category", "class", "label_detail", "attack")]
print("\nCot co the la nhan:", cands)
for c in cands:
    s = pd.read_parquet(pf_path, columns=[c])[c].astype(str)
    vc = s.value_counts()
    print("\n== Cot '%s': %d gia tri khac nhau" % (c, len(vc)))
    for k, v in vc.head(40).items():
        print("  %-32s %12s  %6.2f%%" % (k, format(int(v), ","), v / len(s) * 100))
    if len(vc) > 40:
        print("  ... con %d nhan nua" % (len(vc) - 40))

print("\n" + "=" * 60)
print("NOI DUNG cleaning_report.json")
print("=" * 60)
if os.path.exists(rep_path):
    print(json.dumps(json.load(open(rep_path, encoding="utf-8")), indent=1, ensure_ascii=False)[:9000])
else:
    print("Khong thay", rep_path)