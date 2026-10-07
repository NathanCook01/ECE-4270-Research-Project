"""Per-window workload features from the RAW trace (per-PC deltas need PCs of all loads)."""
import numpy as np
import pandas as pd
from . import trace_reader as tr
from .predictors import DeltaPredictor


def delta_features(pc, line):
    """Entropy and stride regularity of per-PC line deltas, weighted by #deltas of each PC.
    PCs with < 3 accesses in the window are skipped (as in the guide)."""
    nan = (np.nan, np.nan)
    if len(pc) < 3:
        return nan
    order = np.argsort(pc, kind="stable")                  # group by PC, keep time order inside
    p, l = pc[order], line[order]
    same = p[1:] == p[:-1]
    d, dp = (l[1:] - l[:-1])[same], p[1:][same]
    if len(d) == 0:
        return nan
    c = pd.DataFrame({"pc": dp, "d": d}).groupby(["pc", "d"], sort=False).size().rename("c").reset_index()
    c["tot"] = c.groupby("pc")["c"].transform("sum")
    c = c[c.tot >= 2]                                      # >=3 accesses => >=2 deltas
    if c.empty:
        return nan
    pr = c["c"] / c["tot"]
    c = c.assign(h=-(pr * np.log2(pr)))
    g = c.groupby("pc").agg(H=("h", "sum"), mx=("c", "max"), tot=("tot", "first"))
    w = g["tot"]
    return float((g["H"] * w).sum() / w.sum()), float(((g["mx"] / g["tot"]) * w).sum() / w.sum())


def features_for_trace(path, warmup=None):
    """One row per full window: features + delta/stride predictor accuracy & coverage."""
    dp, sp = DeltaPredictor(k=2), DeltaPredictor(k=1)
    rows = []
    for wid, recs in tr.iter_windows(path, warmup):
        refs = tr.mem_refs(recs)
        ld = refs["is_load"]
        pcs, lines = refs["pc"][ld], refs["line"][ld]
        ent, reg = delta_features(pcs, lines)
        dacc, dcov = dp.process(pcs, lines)
        sacc, scov = sp.process(pcs, lines)
        rows.append(dict(window_id=wid, delta_entropy=ent, stride_regularity=reg,
                         working_set_lines=int(len(np.unique(refs["line"]))),
                         n_loads=int(ld.sum()), n_stores=int((~ld).sum()),
                         delta_pred_acc=dacc, delta_pred_cov=dcov,
                         stride_pred_acc=sacc, stride_pred_cov=scov))
    return pd.DataFrame(rows)
