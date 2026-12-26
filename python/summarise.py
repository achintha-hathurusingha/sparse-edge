"""Prints tables from results/<machine>_*.csv. Each cell is the median over separate runs (min-max).
PyTorch runs in three ways; the tables show the fastest of them."""
import csv, glob, statistics as st, collections, os
R = os.path.join(os.path.dirname(__file__), "..", "results")
COUNT = {"c24_256": 4, "c48_128": 4, "c96_64": 6, "c192_32": 10, "c384_16": 12}  # blocks of each shape in the network
WAYS = {"pytorch": "default", "pytorch-channels-last": "channels last", "pytorch-compiled": "compiled"}
d = collections.defaultdict(list)
for f in sorted(glob.glob(R + "/*.csv")):
    for r in csv.DictReader(open(f)):
        d[os.path.basename(f).split("_")[0], int(r["threads"]), r["case"], r["engine"]].append(float(r["median_ms"]))
cell = lambda v, n=2: f"{st.median(v):.{n}f} ({min(v):.{n}f}-{max(v):.{n}f})"


def engines(m, t, c):
    """Runs of the fastest PyTorch way, ONNX Runtime and SparseEdge."""
    way = min(WAYS, key=lambda w: st.median(d[m, t, c, w]))
    return way, [d[m, t, c, way], d[m, t, c, "onnxruntime"], d[m, t, c, "sparse-edge"]]


print("| Machine | PyTorch, as is | PyTorch, fastest way | ONNX Runtime | SparseEdge | vs best other |\n|---|---|---|---|---|---|")
for m, t in sorted({k[:2] for k in d if k[2] == "net_256"}):
    way, v = engines(m, t, "net_256")
    a, b, c = map(st.median, v)
    print(f"| {m}, {t} cores | {cell(d[m, t, 'net_256', 'pytorch'], 0)} | {cell(v[0], 0)}, {WAYS[way]} | {cell(v[1], 0)} | {cell(v[2], 0)} | {min(a, b) / c:.2f}x |")
for m, t in sorted({k[:2] for k in d if k[2] in COUNT}):
    print(f"\n**{m}, {t} core(s)**, ms per block\n\n| Block (channels_size) | PyTorch, fastest way | ONNX Runtime | SparseEdge | vs best other |\n|---|---|---|---|---|")
    tot = [0, 0, 0]
    for c, n in COUNT.items():
        way, v = engines(m, t, c)
        md = [st.median(x) for x in v]
        tot = [a + n * b for a, b in zip(tot, md)]
        print(f"| {c} | {cell(v[0])}, {WAYS[way]} | {cell(v[1])} | {cell(v[2])} | {min(md[:2]) / md[2]:.2f}x |")
    print(f"| all 36 blocks, added up | {tot[0]:.0f} | {tot[1]:.0f} | {tot[2]:.0f} | {min(tot[:2]) / tot[2]:.2f}x |")
