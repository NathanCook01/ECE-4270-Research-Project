"""Readers for the access stream, the manifest and ChampSim per-window output."""
import numpy as np
import pandas as pd

from . import config


def load_stream(path):
    """Load an LLC access dump, keep demand accesses, return program-ordered frame
    with columns inst, pc, line, is_load, window (after warm-up)."""
    if str(path).endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, names=None)
    df = df[config.STREAM_COLS]
    df = df[df["type"].isin(config.DEMAND_TYPES)]
    df = df[df["inst"] >= config.WARMUP].copy()
    df["line"] = np.right_shift(df["addr"].to_numpy(np.int64), config.LINE_BITS)
    df["is_load"] = (df["type"] == "LOAD").astype(np.int8)
    df["window"] = ((df["inst"] - config.WARMUP) // config.WINDOW).astype(np.int64)
    return df[["inst", "pc", "line", "is_load", "window"]].reset_index(drop=True)


def load_manifest(path):
    m = pd.read_csv(path)
    need = {"benchmark", "trace_id", "category", "split", "stream_path", "champsim_path"}
    missing = need - set(m.columns)
    if missing:
        raise ValueError(f"manifest missing columns {missing}")
    splits = m.groupby("benchmark")["split"].nunique()
    bad = splits[splits > 1]
    if len(bad):
        raise ValueError(f"benchmarks in more than one split: {list(bad.index)}")
    return m


def load_champsim(path):
    """Per-window ChampSim CSV -> window_id, instructions, cycles_nopf, cycles_ideal."""
    df = pd.read_csv(path)
    return df
