"""Per-trace pipeline: one continuous pass per policy and size, then windowing.

Pipeline A (student A): stream -> cache simulator -> miss counts per window.
Pipeline B (student B): stream -> features, reuse, predictors.
They meet only in assemble.py on (benchmark, trace_id, window_id).
"""
import numpy as np
import pandas as pd

from . import config, cachesim, reuse, features, predictors


def run_cachesim(df, n_windows, sizes=None, sample_sets=None, return_hits=False):
    sizes = sizes or config.LLC_SIZES
    cols, keep = {}, {}
    for tag, size in sizes.items():
        mask, hits = cachesim.simulate_policies(df["line"].values, size, sample_sets=sample_sets)
        pw = cachesim.per_window(df["window"].values[mask], hits, n_windows)
        cols[f"llc_acc_{tag}"] = pw["accesses"]
        for p in ("lru", "srrip", "opt"):
            cols[f"miss_{p}_{tag}"] = pw[f"miss_{p}"]
        if return_hits:
            keep[tag] = (mask, hits)
    out = pd.DataFrame(cols)
    out.insert(0, "window_id", np.arange(n_windows))
    return (out, keep) if return_hits else out


def run_reuse(df, n_windows, rate=None):
    rate = config.REUSE_RATE if rate is None else rate
    mask, dist = reuse.stream_reuse(df["line"].values, rate)
    s = reuse.summarise(df["window"].values[mask], dist, n_windows)
    return pd.DataFrame({"window_id": np.arange(n_windows), **s})


def run_features(df, n_windows):
    return features.window_features(df, n_windows)


def run_predictors(df, n_windows):
    ld = df[df["is_load"] == 1]
    res = predictors.run_predictors(ld["pc"].values, ld["line"].values)
    pw = predictors.per_window(ld["window"].values, res, n_windows)
    return pd.DataFrame({"window_id": np.arange(n_windows), **pw})


def oracle_proxy(df, mask, hits, n_windows, lookback=None, nbr=None):
    """Stretch goal 1: share of SRRIP misses whose line, or a neighbour within
    +/-nbr lines, was touched in the preceding `lookback` accesses. An upper-
    bound-style proxy for how many misses a near-sighted prefetcher could cover."""
    lookback = lookback or config.PROXY_LOOKBACK
    nbr = nbr or config.PROXY_NEIGHBOR
    lines = df["line"].values
    win = df["window"].values
    pos_full = np.nonzero(mask)[0]
    miss_pos = pos_full[hits["srrip"] == 0]
    last = {}
    covered = np.zeros(n_windows)
    total = np.zeros(n_windows)
    mp = set(miss_pos.tolist())
    for i, L in enumerate(lines.tolist()):
        if i in mp:
            w = win[i]
            total[w] += 1
            for d in range(-nbr, nbr + 1):
                j = last.get(L + d, -10 ** 12)
                if i - j <= lookback and (d != 0 or j >= 0):
                    covered[w] += 1
                    break
        last[L] = i
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total > 0, covered / total, np.nan)
    return pd.DataFrame({"window_id": np.arange(n_windows), "oracle_proxy": share})


def process_trace(df, n_windows=None, sample_sets=None, reuse_rate=None, proxy=True):
    n_windows = n_windows or int(df["window"].max()) + 1
    cs, keep = run_cachesim(df, n_windows, sample_sets=sample_sets, return_hits=True)
    parts = [cs, run_reuse(df, n_windows, reuse_rate), run_features(df, n_windows),
             run_predictors(df, n_windows)]
    if proxy:
        m, h = keep[config.BASE_SIZE]
        parts.append(oracle_proxy(df, m, h, n_windows))
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on="window_id", how="left")
    return out
