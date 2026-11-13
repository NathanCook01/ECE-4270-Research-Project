"""Per-window workload features from the access stream.

Per-PC line deltas capture the regularity a PC-indexed prefetcher could learn.
Entropy and top-delta share are averaged over PCs weighted by the number of
deltas per PC, so a handful of rare PCs cannot dominate a window.
"""
import numpy as np
import pandas as pd


def pc_deltas(df):
    """Adds column 'delta' = line - previous line of the same PC (NaN at first use).
    df must be in program order and contain columns pc, line."""
    prev = df.groupby("pc", sort=False)["line"].shift(1)
    return (df["line"] - prev)


def window_features(df, n_windows):
    """df columns: window, pc, line, is_load. Returns one row per window."""
    out = pd.DataFrame({"window_id": np.arange(n_windows)})
    d = df.assign(delta=pc_deltas(df)).dropna(subset=["delta"])
    d = d.astype({"delta": np.int64})

    c = d.groupby(["window", "pc", "delta"], sort=False).size().rename("c").reset_index()
    n_wp = c.groupby(["window", "pc"])["c"].transform("sum")
    c["p"] = c["c"] / n_wp
    c["plogp"] = -c["p"] * np.log2(c["p"])
    per_pc = c.groupby(["window", "pc"]).agg(H=("plogp", "sum"), top=("p", "max"),
                                             n=("c", "sum")).reset_index()
    per_pc["wH"] = per_pc["H"] * per_pc["n"]
    per_pc["wT"] = per_pc["top"] * per_pc["n"]
    agg = per_pc.groupby("window").agg(wH=("wH", "sum"), wT=("wT", "sum"), n=("n", "sum"),
                                       pcs=("pc", "nunique"))
    ent = (agg["wH"] / agg["n"]).rename("delta_entropy")
    reg = (agg["wT"] / agg["n"]).rename("stride_regularity")

    # Global (PC-agnostic) delta entropy: what an address-only predictor sees.
    g = df["line"].diff()
    gd = pd.DataFrame({"window": df["window"], "g": g}).dropna()
    gc = gd.groupby(["window", "g"]).size().rename("c").reset_index()
    gc["p"] = gc["c"] / gc.groupby("window")["c"].transform("sum")
    gH = (-gc["p"] * np.log2(gc["p"])).groupby(gc["window"]).sum().rename("global_delta_entropy")

    basic = df.groupby("window").agg(accesses=("line", "size"),
                                     working_set=("line", "nunique"),
                                     load_share=("is_load", "mean"),
                                     distinct_pcs=("pc", "nunique"))
    feats = pd.concat([basic, ent, reg, gH], axis=1).reset_index().rename(
        columns={"window": "window_id"})
    return out.merge(feats, on="window_id", how="left")
