"""End-to-end synthetic run: generate -> per-trace pipeline -> assemble ->
validation tables -> analyses A to E. Usage (from repo root):

    G1_WINDOW=40000 G1_LLC_SCALE=32 python -m scripts.run_synthetic
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, synth, readers, pipeline, assemble, analysis, ipc_model  # noqa: E402
from src import validate_sampling, reuse                                          # noqa: E402

N_WINDOWS = int(os.environ.get("G1_NWIN", 16))
TRACES = int(os.environ.get("G1_TRACES", 2))
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

rows, frames, timing = [], [], []
for bm, (cat, split) in synth.BENCHMARKS.items():
    for tr in range(TRACES):
        t0 = time.time()
        raw = synth.generate(bm, tr, N_WINDOWS, config.WINDOW)
        sp = f"data/{bm}_{tr}.csv.gz"
        raw.to_csv(sp, index=False)
        df = readers.load_stream(sp)
        w = pipeline.process_trace(df, N_WINDOWS)
        cs = ipc_model.champsim_like(w, config.WINDOW, config.BASE_SIZE, seed=tr)
        cp = f"data/{bm}_{tr}_champsim.csv"
        cs.to_csv(cp, index=False)
        w = w.merge(readers.load_champsim(cp), on="window_id")
        w.insert(0, "trace_id", tr)
        w.insert(0, "benchmark", bm)
        w["category"], w["split"] = cat, split
        frames.append(w)
        rows.append(dict(benchmark=bm, trace_id=tr, category=cat, split=split,
                         stream_path=sp, champsim_path=cp))
        timing.append(dict(benchmark=bm, trace_id=tr, accesses=len(df), seconds=time.time() - t0))
        print(f"{bm}:{tr} {len(df)} accesses {time.time() - t0:.1f}s", flush=True)

pd.DataFrame(rows).to_csv("configs/manifest.csv", index=False)
readers.load_manifest("configs/manifest.csv")          # split-conflict check
pd.DataFrame(timing).to_csv("results/timing.csv", index=False)
t = assemble.derive(pd.concat(frames, ignore_index=True), config.WINDOW)
chk = assemble.write(t, "results")
print(chk.groupby(["check", "severity"])["passed"].mean())

# ---- validation tables ----------------------------------------------------
val = []
for bm in ("stream_triad", "loop_thrash", "graph_bfs", "kv_zipf"):
    df = readers.load_stream(f"data/{bm}_0.csv.gz")
    val.append(validate_sampling.validate(df, bm, ks=(8, 16, 32)))
v = pd.concat(val)
v.to_csv("results/sampling_validation.csv", index=False)
k, g = validate_sampling.smallest_ok_k(v)
print("smallest k under threshold:", k, dict(g))

rv = []
for bm in ("loop_thrash", "graph_bfs", "kv_zipf"):
    df = readers.load_stream(f"data/{bm}_0.csv.gz")
    nw = N_WINDOWS
    ex = reuse.summarise(df.window.values, reuse.reuse_distance(df.line.values), nw)
    for rate in (0.1, 0.01):
        m, d = reuse.stream_reuse(df.line.values, rate)
        sh = reuse.summarise(df.window.values[m], d, nw)
        for q in ("reuse_p50", "reuse_p90"):
            rel = np.nanmedian(np.abs(sh[q] - ex[q]) / ex[q])
            rv.append(dict(trace=bm, rate=rate, quantity=q, median_rel_err=rel))
pd.DataFrame(rv).to_csv("results/reuse_validation.csv", index=False)

analysis.main("results/window_table_ext.csv", "results", "figures")
print("done")
