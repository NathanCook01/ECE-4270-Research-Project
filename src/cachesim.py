"""Offline set-associative LLC simulator: LRU, SRRIP (2-bit, HP) and Belady OPT.

Rule 6.2: simulate ONCE over the whole continuous stream, then credit each miss to
its window.  Never restart/flush at a window boundary."""
import numpy as np
from .jit import njit
from . import config as cfg

LRU, SRRIP, OPT = 0, 1, 2
POLICIES = {"lru": LRU, "srrip": SRRIP, "opt": OPT}
BIG = np.int64(2**62)


@njit(cache=True)
def _next_use(ids, n_ids):
    n = len(ids)
    nxt = np.empty(n, np.int64)
    last = np.full(n_ids, 2**62, np.int64)
    for t in range(n - 1, -1, -1):
        x = ids[t]
        nxt[t] = last[x]
        last[x] = t
    return nxt


@njit(cache=True)
def _simulate(lines, nxt, n_sets, ways, policy):
    n = len(lines)
    tags = np.full((n_sets, ways), -1, np.int64)
    st = np.zeros((n_sets, ways), np.int64)
    miss = np.zeros(n, np.bool_)
    for t in range(n):
        x = lines[t]
        s = x % n_sets
        hit = -1
        for w in range(ways):
            if tags[s, w] == x:
                hit = w
                break
        if hit >= 0:
            if policy == 0:
                st[s, hit] = t
            elif policy == 1:
                st[s, hit] = 0
            else:
                st[s, hit] = nxt[t]
            continue
        miss[t] = True
        v = -1
        for w in range(ways):               # fill an empty way first
            if tags[s, w] == -1:
                v = w
                break
        if v < 0:
            if policy == 0:                 # LRU: oldest last-use time
                v = 0
                for w in range(1, ways):
                    if st[s, w] < st[s, v]:
                        v = w
            elif policy == 2:               # OPT: furthest next use
                v = 0
                for w in range(1, ways):
                    if st[s, w] > st[s, v]:
                        v = w
            else:                           # SRRIP: find RRPV==3, ageing the set if none
                while v < 0:
                    for w in range(ways):
                        if st[s, w] == 3:
                            v = w
                            break
                    if v < 0:
                        for w in range(ways):
                            st[s, w] += 1
        tags[s, v] = x
        if policy == 0:
            st[s, v] = t
        elif policy == 1:
            st[s, v] = 2                    # SRRIP insertion: "long" re-reference interval
        else:
            st[s, v] = nxt[t]
    return miss


def sample_mask(n_sets, k, seed=cfg.SEED):
    """Boolean mask over sets. k<=0 or k>=n_sets -> every set."""
    if k <= 0 or k >= n_sets:
        return np.ones(n_sets, bool)
    rng = np.random.default_rng(seed)
    m = np.zeros(n_sets, bool)
    m[rng.choice(n_sets, k, replace=False)] = True
    return m


def simulate_policies(lines, wid, n_win, n_sets, ways, k_sets, policies=("lru", "srrip", "opt")):
    """Run policies on the (optionally set-sampled) stream.
    Returns {policy: (accesses_per_window, misses_per_window)} and the per-access miss arrays."""
    mask = sample_mask(n_sets, k_sets)
    keep = mask[lines % n_sets]
    ln, wd = lines[keep], wid[keep]
    ids, inv = np.unique(ln, return_inverse=True)
    inv = inv.astype(np.int64)
    nxt = _next_use(inv, len(ids)) if "opt" in policies else np.zeros(len(ln), np.int64)
    acc = np.bincount(wd, minlength=n_win)[:n_win]
    out, miss_arrays = {}, {}
    for p in policies:
        miss = _simulate(ln, nxt, n_sets, ways, POLICIES[p])
        miss_arrays[p] = miss
        out[p] = (acc, np.bincount(wd[miss], minlength=n_win)[:n_win])
    return out, miss_arrays
