"""Set-sampling validation: whole-trace miss rate with k sampled sets vs all sets.

Report the smallest k whose |error| is below config.SAMPLING_ERROR_MAX_PP for
every policy on every validation trace; otherwise raise k or simulate fully.
Several random set choices (seeds) give the spread of the estimator.
"""
import numpy as np
import pandas as pd

from . import cachesim, config


def validate(df, name, ks=(16, 32, 64), seeds=(0, 1, 2), size_tag=None):
    size_tag = size_tag or config.BASE_SIZE
    size = config.LLC_SIZES[size_tag]
    lines = df["line"].values
    _, full = cachesim.simulate_policies(lines, size, sample_sets=0)
    ref = {p: 1 - h.mean() for p, h in full.items()}
    rows = []
    for k in ks:
        for s in seeds:
            _, sub = cachesim.simulate_policies(lines, size, sample_sets=k, seed=s)
            for p, h in sub.items():
                est = 1 - h.mean()
                rows.append(dict(trace=name, size=size_tag, k=k, seed=s, policy=p,
                                 full_mr=ref[p], sampled_mr=est,
                                 err_pp=100 * (est - ref[p])))
    return pd.DataFrame(rows)


def smallest_ok_k(v):
    g = v.assign(abs_err=v.err_pp.abs()).groupby("k")["abs_err"].max()
    ok = g[g < config.SAMPLING_ERROR_MAX_PP]
    return (int(ok.index.min()) if len(ok) else None), g
