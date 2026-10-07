"""Trace manifest: one row per trace.  Build configs/manifest.csv from the starter kit's manifest.

columns: benchmark,trace_id,trace_path,dump_path,champsim_noprefetch,champsim_ideal,category,split
split in {dev, val, heldout}  (aliases accepted: development, validation, held-out, test)
"""
import pandas as pd

_SPLIT = {"dev": "dev", "development": "dev", "train": "dev",
          "val": "val", "validation": "val",
          "heldout": "heldout", "held-out": "heldout", "held_out": "heldout", "test": "heldout"}


def load_manifest(path="configs/manifest.csv") -> pd.DataFrame:
    m = pd.read_csv(path, dtype=str).fillna("")
    m["split"] = m["split"].str.lower().map(_SPLIT)
    if m["split"].isna().any():
        raise ValueError("Unknown split label in manifest")
    # rule 6.3: a benchmark must live in exactly one split
    bad = m.groupby("benchmark")["split"].nunique()
    if (bad > 1).any():
        raise ValueError(f"Benchmarks in >1 split: {list(bad[bad > 1].index)}")
    return m


def key(row) -> str:
    return f"{row['benchmark']}__{row['trace_id']}"
