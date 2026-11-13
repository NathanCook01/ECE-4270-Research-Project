"""Set-associative LLC simulator: LRU, SRRIP (2-bit RRPV) and Belady OPT.

Design rules (research plan, Section 1 and 6):
  * Each policy is simulated ONCE over the whole continuous (set-sampled)
    stream. Windows only slice the statistics afterwards (np.bincount).
  * Sets are independent, so simulating a subset of sets is exact for those
    sets for all three policies, and OPT <= LRU, SRRIP still holds exactly.
  * Storage is a flat array indexed s*ways + w so the same kernel runs under
    Numba (numpy arrays) or plain Python (lists, ~5x faster than numpy scalars).
"""
import numpy as np

from .jit import njit, HAVE_NUMBA
from . import config

INF = np.iinfo(np.int64).max


def _store(n, fill):
    if HAVE_NUMBA:
        return np.full(n, fill, dtype=np.int64)
    return [fill] * n


def _seq(a):
    return a if HAVE_NUMBA else a.tolist()


# --------------------------------------------------------------------------
# Kernels. Each returns a 0/1 hit vector aligned with the input stream.
# --------------------------------------------------------------------------
@njit(cache=True)
def _lru(sets, tags, ways, tag, last, hit):
    for i in range(len(tags)):
        base = sets[i] * ways
        t = tags[i]
        found = -1
        inv = -1
        for w in range(ways):
            x = tag[base + w]
            if x == t:
                found = w
                break
            if x == -1 and inv == -1:
                inv = w
        if found >= 0:
            hit[i] = 1
            last[base + found] = i + 1
            continue
        if inv >= 0:
            v = inv
        else:
            v = 0
            m = last[base]
            for w in range(1, ways):
                if last[base + w] < m:
                    m = last[base + w]
                    v = w
        tag[base + v] = t
        last[base + v] = i + 1
    return hit


@njit(cache=True)
def _srrip(sets, tags, ways, tag, rrpv, hit):
    # 2-bit RRPV: insert at 2 (long re-reference), hit -> 0, victim has 3.
    for i in range(len(tags)):
        base = sets[i] * ways
        t = tags[i]
        found = -1
        inv = -1
        for w in range(ways):
            x = tag[base + w]
            if x == t:
                found = w
                break
            if x == -1 and inv == -1:
                inv = w
        if found >= 0:
            hit[i] = 1
            rrpv[base + found] = 0
            continue
        if inv >= 0:
            v = inv
        else:
            v = -1
            while v < 0:
                for w in range(ways):
                    if rrpv[base + w] == 3:
                        v = w
                        break
                if v < 0:
                    for w in range(ways):
                        rrpv[base + w] += 1
        tag[base + v] = t
        rrpv[base + v] = 2
    return hit


@njit(cache=True)
def _opt(sets, tags, nxt, ways, bypass, tag, nu, hit):
    # Belady MIN: evict the block whose next use is furthest in the future.
    for i in range(len(tags)):
        base = sets[i] * ways
        t = tags[i]
        found = -1
        inv = -1
        for w in range(ways):
            x = tag[base + w]
            if x == t:
                found = w
                break
            if x == -1 and inv == -1:
                inv = w
        if found >= 0:
            hit[i] = 1
            nu[base + found] = nxt[i]
            continue
        if inv >= 0:
            tag[base + inv] = t
            nu[base + inv] = nxt[i]
            continue
        v = 0
        m = nu[base]
        for w in range(1, ways):
            if nu[base + w] > m:
                m = nu[base + w]
                v = w
        if bypass == 1 and nxt[i] >= m:
            continue            # incoming block is reused last: do not insert
        tag[base + v] = t
        nu[base + v] = nxt[i]
    return hit


# --------------------------------------------------------------------------
def next_use(lines):
    """Index of the next access to the same line (INF if none). O(n log n)."""
    lines = np.asarray(lines, dtype=np.int64)
    n = len(lines)
    nxt = np.full(n, INF, dtype=np.int64)
    if n < 2:
        return nxt
    order = np.lexsort((np.arange(n), lines))
    same = lines[order[1:]] == lines[order[:-1]]
    nxt[order[:-1][same]] = order[1:][same]
    return nxt


def prev_use(lines):
    """Index of the previous access to the same line (-1 if none)."""
    lines = np.asarray(lines, dtype=np.int64)
    n = len(lines)
    prv = np.full(n, -1, dtype=np.int64)
    if n < 2:
        return prv
    order = np.lexsort((np.arange(n), lines))
    same = lines[order[1:]] == lines[order[:-1]]
    prv[order[1:][same]] = order[:-1][same]
    return prv


def geometry(size_bytes, ways=None):
    ways = ways or config.LLC_WAYS
    n_sets = size_bytes // ((1 << config.LINE_BITS) * ways)
    assert n_sets > 0 and (n_sets & (n_sets - 1)) == 0, "sets must be a power of two"
    return n_sets, ways


def sampled_sets(n_sets, k, seed=config.SEED):
    """Pick k of n_sets sets uniformly at random (k=0 or k>=n_sets: all)."""
    if k <= 0 or k >= n_sets:
        return np.arange(n_sets)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_sets, size=k, replace=False))


def simulate_policies(lines, size_bytes, ways=None, sample_sets=None,
                      policies=("lru", "srrip", "opt"), opt_bypass=False, seed=config.SEED):
    """Simulate each policy once over the continuous stream.

    Returns (mask, hits) where mask selects the accesses that fall in sampled
    sets and hits[policy] is a uint8 vector aligned with lines[mask].
    """
    lines = np.asarray(lines, dtype=np.int64)
    n_sets, ways = geometry(size_bytes, ways)
    k = config.SAMPLE_SETS if sample_sets is None else sample_sets
    chosen = sampled_sets(n_sets, k, seed)
    set_of = lines & (n_sets - 1)
    if len(chosen) == n_sets:
        mask = np.ones(len(lines), dtype=bool)
        remap = set_of
    else:
        lut = np.full(n_sets, -1, dtype=np.int64)
        lut[chosen] = np.arange(len(chosen))
        mask = lut[set_of] >= 0
        remap = lut[set_of[mask]]
    sl = lines[mask]
    ns = len(chosen)
    S, T = _seq(remap.astype(np.int64)), _seq(sl)
    out = {}
    for p in policies:
        hit = _store(len(sl), 0)
        if p == "lru":
            h = _lru(S, T, ways, _store(ns * ways, -1), _store(ns * ways, 0), hit)
        elif p == "srrip":
            h = _srrip(S, T, ways, _store(ns * ways, -1), _store(ns * ways, 3), hit)
        elif p == "opt":
            nx = _seq(next_use(sl))
            h = _opt(S, T, nx, ways, int(opt_bypass), _store(ns * ways, -1),
                     _store(ns * ways, 0), hit)
        else:
            raise ValueError(p)
        out[p] = np.asarray(h, dtype=np.uint8)
    return mask, out


def per_window(window_ids, hits, n_windows):
    """Credit accesses and misses to windows after the continuous run."""
    acc = np.bincount(window_ids, minlength=n_windows)
    res = {"accesses": acc}
    for p, h in hits.items():
        res[f"miss_{p}"] = np.bincount(window_ids, weights=1 - h.astype(np.int64),
                                       minlength=n_windows).astype(np.int64)
    return res
