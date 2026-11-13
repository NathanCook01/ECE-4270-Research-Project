"""Real-data driver: reads configs/manifest.csv (columns: benchmark, trace_id,
category, split, stream_path, champsim_path) and produces the official table.

    export G1_WARMUP=<from starter kit>
    python -m scripts.run_real [--only BENCH ...] [--sample-sets 128] [--reuse-rate 0.01]

Each trace is independent; on a cluster submit one job per trace with --only
and run `python -m scripts.run_real --assemble-only` at the end.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config, readers, pipeline, assemble, analysis  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="configs/manifest.csv")
ap.add_argument("--only", action="append")
ap.add_argument("--sample-sets", type=int, default=None)
ap.add_argument("--reuse-rate", type=float, default=None)
ap.add_argument("--assemble-only", action="store_true")
ap.add_argument("--no-analysis", action="store_true")
a = ap.parse_args()

m = readers.load_manifest(a.manifest)
os.makedirs("results/per_trace", exist_ok=True)
if not a.assemble_only:
    for r in m.itertuples():
        if a.only and r.benchmark not in a.only:
            continue
        df = readers.load_stream(r.stream_path)
        w = pipeline.process_trace(df, sample_sets=a.sample_sets, reuse_rate=a.reuse_rate)
        cs = readers.load_champsim(r.champsim_path).rename(
            columns=config.CHAMPSIM_COLS)
        w = w.merge(cs, on="window_id", how="left")
        w.insert(0, "trace_id", r.trace_id)
        w.insert(0, "benchmark", r.benchmark)
        w["category"], w["split"] = r.category, r.split
        w.to_csv(f"results/per_trace/{r.benchmark}_{r.trace_id}.csv.gz", index=False)
        print("done", r.benchmark, r.trace_id, flush=True)

parts = [pd.read_csv(f"results/per_trace/{r.benchmark}_{r.trace_id}.csv.gz")
         for r in m.itertuples()
         if os.path.exists(f"results/per_trace/{r.benchmark}_{r.trace_id}.csv.gz")]
t = assemble.derive(pd.concat(parts, ignore_index=True), config.WINDOW)
assemble.write(t, "results")
if not a.no_analysis:
    analysis.main("results/window_table_ext.csv")
