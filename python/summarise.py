"""Prints one table per machine from results/<machine>_*.csv. Each cell is the median over separate runs (min-max)."""
import csv, glob, statistics as st, collections, os
R = os.path.join(os.path.dirname(__file__), "..", "results")
COUNT = {"c24_256": 4, "c48_128": 4, "c96_64": 6, "c192_32": 10, "c384_16": 12}  # blocks of each shape in the student
d = collections.defaultdict(list)
for f in sorted(glob.glob(R + "/*.csv")):
    for r in csv.DictReader(open(f)):
        d[os.path.basename(f).split("_")[0], r["threads"], r["case"], r["engine"]].append(float(r["median_ms"]))
E = ["pytorch", "onnxruntime", "sparse-edge"]
for m, t in sorted({k[:2] for k in d}):
    print(f"\n**{m}, {t} core(s)**, ms per block\n\n| Block (channels_size) | PyTorch | ONNX Runtime | SparseEdge | vs best other |\n|---|---|---|---|---|")
    tot = dict.fromkeys(E, 0)
    for c, n in COUNT.items():
        v = {e: d[m, t, c, e] for e in E}
        md = {e: st.median(x) for e, x in v.items()}
        for e in E: tot[e] += n * md[e]
        print(f"| {c} | " + " | ".join(f"{md[e]:.2f} ({min(v[e]):.2f}-{max(v[e]):.2f})" for e in E) + f" | {min(md['pytorch'], md['onnxruntime']) / md['sparse-edge']:.2f}x |")
    print("| all 36 blocks, added up | " + " | ".join(f"{tot[e]:.0f}" for e in E) + f" | {min(tot['pytorch'], tot['onnxruntime']) / tot['sparse-edge']:.2f}x |")
