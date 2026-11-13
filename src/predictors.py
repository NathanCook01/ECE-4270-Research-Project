"""Hardware-like delta predictors with finite direct-mapped tables.

stride (k=1):        predict next delta = last delta of this PC.
delta-history (k=2): table indexed by hash(PC, d1, d2) stores the delta that
                     followed that history last time (a simplified
                     delta-correlating predictor, cf. GHB/PC-DC, VLDP).
State persists across windows, as in hardware. Per window:
  accuracy  = correct / attempted          (blank if attempted = 0)
  coverage  = attempted / loads
  effective = correct / loads              (used in analysis D)
"""
import numpy as np

from .jit import njit, HAVE_NUMBA
from . import config

NONE = -(1 << 62)


@njit(cache=True)
def _mix(a, b):
    h = (a * 0x9E3779B1 + b) & 0xFFFFFFFFFFFF
    h ^= h >> 17
    h = (h * 0x85EBCA6B) & 0xFFFFFFFFFFFF
    h ^= h >> 13
    return h


@njit(cache=True)
def _run(pcs, lines, mask_bits, last_line, last_d1, last_d2, last_pc_tag,
         dh_tag, dh_pred, att_s, cor_s, att_d, cor_d):
    msk = (1 << mask_bits) - 1
    for i in range(len(pcs)):
        pc = pcs[i]
        ln = lines[i]
        k = _mix(pc, 0) & msk
        if last_pc_tag[k] != pc:            # PC table miss: allocate
            last_pc_tag[k] = pc
            last_line[k] = ln
            last_d1[k] = NONE
            last_d2[k] = NONE
            continue
        d = ln - last_line[k]
        d1 = last_d1[k]
        d2 = last_d2[k]
        # stride predictor
        if d1 != NONE:
            att_s[i] = 1
            if d1 == d:
                cor_s[i] = 1
        # delta-history predictor
        if d1 != NONE and d2 != NONE:
            h = _mix(_mix(pc, d1 & 0xFFFFFFFF), d2 & 0xFFFFFFFF)
            j = h & msk
            tg = h >> mask_bits
            if dh_tag[j] == tg:
                att_d[i] = 1
                if dh_pred[j] == d:
                    cor_d[i] = 1
            dh_tag[j] = tg
            dh_pred[j] = d
        last_d2[k] = d1
        last_d1[k] = d
        last_line[k] = ln


def run_predictors(pcs, lines, table_bits=None):
    tb = table_bits or config.PRED_TABLE_BITS
    n = len(pcs)
    T = 1 << tb
    if HAVE_NUMBA:
        z = lambda v: np.full(T, v, np.int64)
        o = lambda: np.zeros(n, np.int64)
        P, L = np.asarray(pcs, np.int64), np.asarray(lines, np.int64)
    else:
        z = lambda v: [v] * T
        o = lambda: [0] * n
        P, L = np.asarray(pcs, np.int64).tolist(), np.asarray(lines, np.int64).tolist()
    att_s, cor_s, att_d, cor_d = o(), o(), o(), o()
    _run(P, L, tb, z(0), z(NONE), z(NONE), z(-1), z(-1), z(0), att_s, cor_s, att_d, cor_d)
    return {k: np.asarray(v, np.int64) for k, v in
            dict(att_s=att_s, cor_s=cor_s, att_d=att_d, cor_d=cor_d).items()}


def per_window(window_ids, res, n_windows):
    loads = np.bincount(window_ids, minlength=n_windows).astype(float)
    out = {}
    for tag, a, c in (("stride", "att_s", "cor_s"), ("delta", "att_d", "cor_d")):
        att = np.bincount(window_ids, weights=res[a], minlength=n_windows)
        cor = np.bincount(window_ids, weights=res[c], minlength=n_windows)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{tag}_pred_acc"] = np.where(att > 0, cor / att, np.nan)
            out[f"{tag}_pred_cov"] = np.where(loads > 0, att / loads, np.nan)
            out[f"{tag}_pred_eff"] = np.where(loads > 0, cor / loads, np.nan)
    return out
