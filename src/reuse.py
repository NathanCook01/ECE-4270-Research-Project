"""Reuse (stack) distance: exact O(n log n) via a Fenwick tree, plus SHARDS.

Reuse distance of access i to line L = number of DISTINCT lines touched since
the previous access to L (Mattson et al. 1970). -1 encodes infinity (first use).
SHARDS (Waldspurger et al., FAST 2015) keeps a line iff hash(L) mod P < R*P
and scales the measured distance by 1/R.
"""
import numpy as np

from .jit import njit, HAVE_NUMBA


@njit(cache=True)
def _reuse_kernel(ids, n_unique, bit, last, out):
    n = len(ids)
    for i in range(n):
        l = ids[i]
        p = last[l]
        if p >= 0:
            # count active positions in (p, i): prefix(i) - prefix(p+1)
            s = 0
            j = i              # prefix sum over [0, i-1] uses 1-based index i
            while j > 0:
                s += bit[j]
                j -= j & (-j)
            j = p + 1          # prefix sum over [0, p]
            while j > 0:
                s -= bit[j]
                j -= j & (-j)
            out[i] = s
            j = p + 1          # deactivate old position p
            while j <= n:
                bit[j] -= 1
                j += j & (-j)
        j = i + 1              # activate position i
        while j <= n:
            bit[j] += 1
            j += j & (-j)
        last[l] = i
    return out


def reuse_distance(lines):
    lines = np.asarray(lines, dtype=np.int64)
    n = len(lines)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    uniq, ids = np.unique(lines, return_inverse=True)
    if HAVE_NUMBA:
        out = _reuse_kernel(ids.astype(np.int64), len(uniq), np.zeros(n + 1, np.int64),
                            np.full(len(uniq), -1, np.int64), np.full(n, -1, np.int64))
    else:
        out = _reuse_kernel(ids.tolist(), len(uniq), [0] * (n + 1), [-1] * len(uniq), [-1] * n)
    return np.asarray(out, dtype=np.int64)


def _hash(lines):
    x = np.asarray(lines, dtype=np.uint64)
    x = (x ^ (x >> np.uint64(33))) * np.uint64(0xff51afd7ed558ccd)
    x = (x ^ (x >> np.uint64(33))) * np.uint64(0xc4ceb9fe1a85ec53)
    return x ^ (x >> np.uint64(33))


def stream_reuse(lines, rate=1.0):
    """Returns (mask, distances) where distances align with lines[mask].
    Distances are scaled by 1/rate; -1 means infinite."""
    lines = np.asarray(lines, dtype=np.int64)
    if rate >= 1.0:
        return np.ones(len(lines), bool), reuse_distance(lines)
    P = 1 << 24
    mask = (_hash(lines) % np.uint64(P)) < np.uint64(int(rate * P))
    d = reuse_distance(lines[mask])
    scaled = np.where(d >= 0, np.round(d / rate).astype(np.int64), -1)
    return mask, scaled


def summarise(window_ids, dist, n_windows):
    """Per-window p50 and p90 of finite distances and share of first-time uses."""
    p50 = np.full(n_windows, np.nan)
    p90 = np.full(n_windows, np.nan)
    cold = np.full(n_windows, np.nan)
    order = np.argsort(window_ids, kind="stable")
    w_sorted = window_ids[order]
    d_sorted = dist[order]
    bounds = np.searchsorted(w_sorted, np.arange(n_windows + 1))
    for w in range(n_windows):
        d = d_sorted[bounds[w]:bounds[w + 1]]
        if len(d) == 0:
            continue
        fin = d[d >= 0]
        cold[w] = 1.0 - len(fin) / len(d)
        if len(fin):
            p50[w], p90[w] = np.percentile(fin, [50, 90])
    return {"reuse_p50": p50, "reuse_p90": p90, "cold_share": cold}
