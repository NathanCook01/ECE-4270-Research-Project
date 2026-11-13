"""Synthetic workload generator with known ground truth (for testing only).

Each benchmark is a mix of access-pattern components whose behaviour under
LRU / SRRIP / OPT is textbook-predictable, so the pipeline can be checked
before any real trace is touched. Sizes assume G1_LLC_SCALE=32, i.e. the
"2 MB" LLC holds 1024 lines and "4 MB" holds 2048 lines.
"""
import numpy as np
import pandas as pd


class Stream:
    def __init__(self, rng, base, stride=1):
        self.pos, self.stride = base, stride

    def take(self, n, rng):
        out = self.pos + self.stride * np.arange(n, dtype=np.int64)
        self.pos = out[-1] + self.stride if n else self.pos
        return out


class Loop:
    def __init__(self, rng, base, footprint):
        self.base, self.fp, self.i = base, footprint, 0

    def take(self, n, rng):
        idx = (self.i + np.arange(n)) % self.fp
        self.i = (self.i + n) % self.fp
        return self.base + idx


class Uniform:
    def __init__(self, rng, base, footprint):
        self.base, self.fp = base, footprint

    def take(self, n, rng):
        return self.base + rng.integers(0, self.fp, n)


class Chase:
    def __init__(self, rng, base, footprint):
        self.base, self.perm, self.cur = base, rng.permutation(footprint), 0

    def take(self, n, rng):
        out = np.empty(n, np.int64)
        c = self.cur
        perm = self.perm
        for k in range(n):
            c = perm[c]
            out[k] = c
        self.cur = c
        return self.base + out


class Zipf:
    def __init__(self, rng, base, footprint, a=1.1):
        self.base, self.fp = base, footprint
        r = np.arange(1, footprint + 1, dtype=float)
        p = r ** (-a)
        self.cdf = np.cumsum(p / p.sum())
        self.map = rng.permutation(footprint)

    def take(self, n, rng):
        k = np.searchsorted(self.cdf, rng.random(n))
        return self.base + self.map[np.minimum(k, self.fp - 1)]


class Stencil:
    """Three-point vertical stencil: rows i-1, i, i+1 of a row-major grid."""
    def __init__(self, rng, base, row):
        self.base, self.row, self.i = base, row, row

    def take(self, n, rng):
        m = (n + 2) // 3
        c = self.i + np.arange(m)
        self.i += m
        out = np.stack([c - self.row, c, c + self.row], 1).ravel()[:n]
        return self.base + out


class Tiled:
    """Re-sweeps a tile `reps` times before moving to the next tile."""
    def __init__(self, rng, base, tile, reps):
        self.base, self.tile, self.reps, self.t = base, tile, reps, 0

    def take(self, n, rng):
        per = self.tile * self.reps
        idx = self.t + np.arange(n)
        self.t += n
        tile_no = idx // per
        return self.base + tile_no * self.tile + (idx % per) % self.tile


# ---------------------------------------------------------------------------
def _components(name, rng, j):
    """Returns list of phases; each phase = list of (component, weight, pc_base)."""
    B = lambda k: (k + 1) << 28           # disjoint address regions
    s = 1 + 0.15 * j                       # per-trace parameter jitter
    if name == "stream_triad":
        return [[(Stream(rng, B(0)), .34, 0x400), (Stream(rng, B(1)), .33, 0x410),
                 (Stream(rng, B(2)), .33, 0x420)]]
    if name == "stencil2d":
        return [[(Stencil(rng, B(0), int(300 * s)), .8, 0x500),
                 (Stream(rng, B(1)), .2, 0x510)]]
    if name == "loop_thrash":
        return [[(Loop(rng, B(0), int(1300 * s)), .85, 0x600),
                 (Stream(rng, B(1)), .15, 0x610)]]
    if name == "tiled_mm":
        return [[(Tiled(rng, B(0), int(600 * s), 8), .7, 0x700),
                 (Stream(rng, B(1)), .3, 0x710)]]
    if name == "graph_bfs":
        return [[(Stream(rng, B(0)), .35, 0x800), (Zipf(rng, B(1), int(40000 * s), 0.9), .5, 0x810),
                 (Uniform(rng, B(2), 60000), .15, 0x820)]]
    if name == "pointer_chase":
        return [[(Chase(rng, B(0), int(80000 * s)), .9, 0x900), (Loop(rng, B(1), 64), .1, 0x910)]]
    if name == "kv_zipf":
        return [[(Zipf(rng, B(0), int(20000 * s), 1.05), .7, 0xA00),
                 (Uniform(rng, B(1), 200000), .1, 0xA10), (Loop(rng, B(2), 200), .2, 0xA20)]]
    if name == "phased_app":
        return [[(Loop(rng, B(0), int(1400 * s)), .9, 0xB00), (Stream(rng, B(1)), .1, 0xB10)],
                [(Stream(rng, B(2)), .5, 0xB20), (Stream(rng, B(3), 2), .5, 0xB30)],
                [(Uniform(rng, B(4), 100000), .8, 0xB40), (Loop(rng, B(5), 300), .2, 0xB50)],
                [(Stencil(rng, B(6), 400), 1.0, 0xB60)]]
    raise KeyError(name)


BENCHMARKS = {   # name: (category, split)
    "stream_triad": ("streaming", "dev"),
    "loop_thrash": ("regular", "dev"),
    "graph_bfs": ("irregular", "dev"),
    "kv_zipf": ("server", "dev"),
    "tiled_mm": ("regular", "dev"),
    "stencil2d": ("regular", "val"),
    "pointer_chase": ("irregular", "heldout"),
    "phased_app": ("mixed", "heldout"),
}


STORE_PCS = {0x420, 0x510, 0x610, 0x710, 0xB10, 0xB30}   # store (RFO) streams


def generate(name, trace_idx, n_windows, window, mem_ratio=0.05, seed=0):
    """mem_ratio = LLC demand accesses per instruction (0.05 = 50 APKI)."""
    rng = np.random.default_rng(seed * 1000 + trace_idx * 17 + sum(map(ord, name)) % 997)
    phases = _components(name, rng, trace_idx)
    n_inst = n_windows * window
    n_acc = int(n_inst * mem_ratio)
    inst = np.sort(rng.choice(n_inst, size=n_acc, replace=False))
    win = inst // window
    lines = np.empty(n_acc, np.int64)
    pcs = np.empty(n_acc, np.int64)
    # phase schedule: change every 3-5 windows for multi-phase benchmarks
    sched, p, w = [], 0, 0
    while w < n_windows:
        L = int(rng.integers(3, 6)) if len(phases) > 1 else n_windows
        sched += [p % len(phases)] * L
        p += 1
        w += L
    start = 0
    for wi in range(n_windows):
        end = int(np.searchsorted(win, wi + 1))
        n = end - start
        comps = phases[sched[wi]]
        wts = np.array([c[1] for c in comps])
        who = rng.choice(len(comps), size=n, p=wts / wts.sum())
        for ci, (comp, _, pcb) in enumerate(comps):
            sel = np.nonzero(who == ci)[0]
            if len(sel):
                lines[start + sel] = comp.take(len(sel), rng)
                pcs[start + sel] = pcb
        start = end
    typ = np.where(np.isin(pcs, list(STORE_PCS)), "RFO", "LOAD").astype(object)
    df = pd.DataFrame({"inst": inst, "pc": pcs, "addr": (lines << 6) + rng.integers(0, 64, n_acc),
                       "type": typ})
    # add writebacks that the reader must drop
    wb = df.sample(frac=0.05, random_state=1).assign(type="WRITEBACK")
    return pd.concat([df, wb]).sort_values("inst", kind="stable").reset_index(drop=True)
