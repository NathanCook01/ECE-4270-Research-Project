"""Delta-history (k=2) and stride (k=1) predictors, one table per PC, hardware-like
direct-mapped tables.  State persists across windows (continuous, like real hardware);
accuracy/coverage are reported per window.

accuracy = correct / attempted   coverage = attempted / total loads"""
import numpy as np
from .jit import njit


@njit(cache=True)
def _run(pcs, lines, k, p_tag, p_last, p_h1, p_h2, p_n, t_ok, t_pc, t_d1, t_d2, t_val, pmask, tmask):
    correct = 0
    attempted = 0
    for i in range(len(pcs)):
        pc = pcs[i]
        x = lines[i]
        base = (pc ^ (pc >> 16)) * 31
        pi = base & pmask
        if p_tag[pi] == pc:
            d = x - p_last[pi]
            if p_n[pi] >= k:
                d1 = p_h1[pi]
                d2 = 0
                if k == 2:
                    d2 = p_h2[pi]
                ti = (base + d1 * 17 + d2 * 131) & tmask
                if t_ok[ti] and t_pc[ti] == pc and t_d1[ti] == d1 and t_d2[ti] == d2:
                    attempted += 1
                    if t_val[ti] == d:
                        correct += 1
                t_ok[ti] = True              # learn: this history was followed by d
                t_pc[ti] = pc
                t_d1[ti] = d1
                t_d2[ti] = d2
                t_val[ti] = d
            p_h2[pi] = p_h1[pi]
            p_h1[pi] = d
            if p_n[pi] < 2:
                p_n[pi] += 1
        else:                                # new PC (or evicted): reset its history
            p_tag[pi] = pc
            p_n[pi] = 0
            p_h1[pi] = 0
            p_h2[pi] = 0
        p_last[pi] = x
    return correct, attempted


class DeltaPredictor:
    def __init__(self, k=2, pc_bits=16, table_bits=20):
        assert k in (1, 2)
        self.k = k
        self.pmask, self.tmask = (1 << pc_bits) - 1, (1 << table_bits) - 1
        n, m = 1 << pc_bits, 1 << table_bits
        self.p_tag = np.full(n, -1, np.int64)
        self.p_last, self.p_h1, self.p_h2 = (np.zeros(n, np.int64) for _ in range(3))
        self.p_n = np.zeros(n, np.int64)
        self.t_ok = np.zeros(m, np.bool_)
        self.t_pc, self.t_d1, self.t_d2, self.t_val = (np.zeros(m, np.int64) for _ in range(4))

    def process(self, pcs, lines):
        """pcs, lines: int64 arrays of one window's demand LOADS (time order).
        Returns (accuracy, coverage)."""
        if len(pcs) == 0:
            return float("nan"), float("nan")
        c, a = _run(pcs, lines, self.k, self.p_tag, self.p_last, self.p_h1, self.p_h2, self.p_n,
                    self.t_ok, self.t_pc, self.t_d1, self.t_d2, self.t_val, self.pmask, self.tmask)
        return (c / a if a else float("nan")), a / len(pcs)
