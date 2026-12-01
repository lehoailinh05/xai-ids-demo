import json, os, sys
import numpy as np
import pandas as pd

RAW = r"D:\xai-iot-ids\archive\ciciot2023.parquet"
PROC = r"D:\doan\processed"
N = 1000
LABEL = "category"


def norm(df, cols):
    out = pd.DataFrame(index=range(len(df)))
    for c in cols:
        if c == LABEL:
            out[c] = df[c].astype(str).to_numpy()
        else:
            out[c] = df[c].to_numpy().astype("float32").astype("float64")
    return out


def hashes(df, cols):
    return pd.util.hash_pandas_object(norm(df, cols), index=False).to_numpy()


def find_in_raw(sample_hash_sets, raw_chunks, cols, report_every=10):
    found = {k: set() for k in sample_hash_sets}
    for i, ch in enumerate(raw_chunks, 1):
        h = hashes(ch, cols)
        hs = set(h.tolist())
        for k, s in sample_hash_sets.items():
            found[k] |= (s & hs)
        if i % report_every == 0:
            print("  da quet %d lo du lieu goc" % i, flush=True)
    return {k: len(v) for k, v in found.items()}


def main():
    import pyarrow.parquet as pq
    FE = json.load(open(os.path.join(PROC, "selected_features.json"), encoding="utf-8"))["selected"]
    cols = FE + [LABEL]
    sets, sizes = {}, {}
    for sp in ("train", "val", "test"):
        df = pd.read_parquet(os.path.join(PROC, sp + ".parquet"), columns=cols)
        df = df.sample(n=min(N, len(df)), random_state=7).reset_index(drop=True)
        h = hashes(df, cols)
        sets[sp] = set(h.tolist())
        sizes[sp] = len(sets[sp])
        print("%-5s lay %d dong mau (%d dong khac nhau)" % (sp, len(df), sizes[sp]))
    pf = pq.ParquetFile(RAW)
    print("Quet file goc %s dong, %d lo..." % (format(pf.metadata.num_rows, ","), pf.metadata.num_row_groups))
    chunks = (b.to_pandas() for b in pf.iter_batches(batch_size=500_000, columns=cols))
    res = find_in_raw(sets, chunks, cols)
    print("\nKET QUA: so dong mau (khac nhau) tim thay trong file goc, khop ca %d dac trung va nhan" % len(FE))
    for sp in ("train", "val", "test"):
        print("  %-5s %d / %d  (%.1f%%)" % (sp, res[sp], sizes[sp], res[sp] / sizes[sp] * 100))


if __name__ == "__main__":
    main()