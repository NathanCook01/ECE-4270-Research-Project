"""Exact reuse distance in O(n log n) (Fenwick tree) + SHARDS-style spatial sampling."""
import numpy as np
import pandas as pd
from .jit import njit


@njit(cache=True)
def _add(tree, i, v):
    i += 1
    while i < len(tree):
        tree[i] += v
        i += i & -i


@njit(cache=True)
def _prefix(tree, i):          # sum of positions [0, i)
    s = 0
    while i > 0:
        s += tree[i]
        i -= i & -i
    return s


@njit(cache=True)
def _reuse(ids, n_ids):
    n = len(ids)
    tree = np.zeros(n + 1, np.int64)
    last = np.full(n_ids, -1, np.int64)
    out = np.full(n, -1, np.int64)               # -1 => first access (infinite distance)
    for t in range(n):
        x = ids[t]
        p = last[x]
        if p >= 0:
            out[t] = _prefix(tree, t) - _prefix(tree, p + 1)   # distinct lines strictly between
            _add(tree, p, -1)
        _add(tree, t, 1)
        last[x] = t
    return out


def reuse_distances(lines):
    ids, inv = np.unique(lines, return_inverse=True)
    return _reuse(inv.astype(np.int64), len(ids))


def shards_keep(lines, rate):
    """Spatial sampling: keep a line iff its hash falls in the lowest `rate` fraction."""
    h = ((lines.astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)).astype(np.float64) / 2**32
    return h < rate


def stream_reuse(lines, rate=1.0):
    """Reuse distance for every kept access. Returns (dist, keep_mask); with sampling the
    distances are scaled by 1/rate (SHARDS)."""
    if rate >= 1.0:
        return reuse_distances(lines), np.ones(len(lines), bool)
    keep = shards_keep(lines, rate)
    d = reuse_distances(lines[keep])
    d = np.where(d >= 0, np.round(d / rate).astype(np.int64), -1)
    return d, keep


def window_reuse_summary(dist, wid, n_win):
    """Per-window p50/p90 of FINITE distances and the share of first-time accesses."""
    df = pd.DataFrame({"w": wid, "d": dist})
    fin = df[df.d >= 0].groupby("w")["d"].quantile([0.5, 0.9]).unstack()
    fin.columns = ["reuse_p50", "reuse_p90"]
    cold = df.assign(c=(df.d < 0)).groupby("w")["c"].mean().rename("reuse_cold_frac")
    out = pd.concat([fin, cold], axis=1).reindex(range(n_win))
    out.index.name = "window_id"
    return out.reset_index()
