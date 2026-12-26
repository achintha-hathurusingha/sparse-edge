"""Times the same blocks (same weights, same input) in PyTorch and ONNX Runtime. Usage: bench_baselines.py DIR 1,4
Writes DIR/<case>.bin for the Rust benchmark on the first run.
Each thread is fixed to its own core, exactly as in the Rust benchmark, so no engine loses time to threads sharing one."""
import os, sys, time
from pathlib import Path

CPUS = sorted(os.sched_getaffinity(0))
if "GOMP_CPU_AFFINITY" not in os.environ:  # read once when PyTorch loads, so set it and start again
    os.environ["GOMP_CPU_AFFINITY"] = " ".join(map(str, CPUS))
    os.execv(sys.executable, [sys.executable] + sys.argv)
import numpy as np
import torch
from common import make, save

INF = float("inf")
CASES = {  # the five block shapes of the 24-channel student on a 256x256 image
    "c24_256": (24, 256, 256, "affine", 8.0), "c48_128": (48, 128, 128), "c96_64": (96, 64, 64),
    "c192_32": (192, 32, 32), "c384_16": (384, 16, 16)}


def clock(f, warm=5, n=30):
    for _ in range(warm):
        f()
    t = []
    for _ in range(n):
        a = time.perf_counter()
        f()
        t.append((time.perf_counter() - a) * 1e3)
    return f"{np.median(t):.3f},{np.percentile(t, 90):.3f}"


if __name__ == "__main__":
    out, threads = Path(sys.argv[1]), [int(t) for t in sys.argv[2].split(",")]
    out.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    print("engine,case,threads,median_ms,p90_ms,max_error")
    for name, a in CASES.items():
        m, x = make(*a)
        if not (out / f"{name}.bin").exists():
            save(out / f"{name}.bin", m, x)
        if not (out / f"{name}.onnx").exists():
            torch.onnx.export(m, x, str(out / f"{name}.onnx"), opset_version=17, input_names=["x"], dynamo=False)
        for t in threads:
            torch.set_num_threads(t)
            with torch.inference_mode():
                y = m(x).numpy()
                print(f"pytorch,{name},{t},{clock(lambda: m(x))},0", flush=True)
            o = ort.SessionOptions()
            o.intra_op_num_threads = t
            if t > 1:  # one entry per extra thread; ONNX Runtime counts CPUs from 1
                o.add_session_config_entry("session.intra_op_thread_affinities", ";".join(str(c + 1) for c in CPUS[1:t]))
            os.sched_setaffinity(0, CPUS)
            s = ort.InferenceSession(str(out / f"{name}.onnx"), o, providers=["CPUExecutionProvider"])
            os.sched_setaffinity(0, CPUS[:1])
            f = {"x": x.numpy()}
            e = np.abs(s.run(None, f)[0] - y).max()
            print(f"onnxruntime,{name},{t},{clock(lambda: s.run(None, f))},{e:.1e}", flush=True)
            del s
