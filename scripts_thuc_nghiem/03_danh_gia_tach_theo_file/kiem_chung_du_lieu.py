import glob, os, sys
import pandas as pd

if len(sys.argv) < 2:
    print("Cach dung: python kiem_chung_du_lieu.py <thu_muc_csv_goc_tu_kaggle>")
    sys.exit(1)

root = sys.argv[1]
files = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))
print("So file csv:", len(files))
if not files:
    sys.exit(0)

size = sum(os.path.getsize(f) for f in files)
print("Tong dung luong: %.2f GB" % (size / 1e9))
print("5 file dau:")
for f in files[:5]:
    print("  ", os.path.relpath(f, root), "%.1f MB" % (os.path.getsize(f) / 1e6))

head = pd.read_csv(files[0], nrows=5)
print("So cot:", head.shape[1])
print("Ten cot:", list(head.columns))

lab = next((c for c in head.columns if str(c).strip().lower() == "label"), None)
if lab is None:
    print("Khong thay cot 'label'. Gui ten cot o tren cho Claude.")
    sys.exit(0)

total = 0
cnt = pd.Series(dtype="int64")
for i, f in enumerate(files, 1):
    for ch in pd.read_csv(f, usecols=[lab], chunksize=1_000_000):
        total += len(ch)
        cnt = cnt.add(ch[lab].value_counts(), fill_value=0)
    if i % 20 == 0 or i == len(files):
        print("  da doc %d/%d file, %s dong" % (i, len(files), format(total, ",")))

cnt = cnt.astype("int64").sort_values(ascending=False)
print("\nTONG SO DONG GOC: %s" % format(total, ","))
print("SO NHAN KHAC NHAU: %d" % len(cnt))
print("\nPhan bo nhan goc:")
for k, v in cnt.items():
    print("  %-32s %12s  %6.2f%%" % (k, format(int(v), ","), v / total * 100))