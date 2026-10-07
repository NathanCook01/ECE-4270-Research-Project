"""python -m src.run_cachesim [--only BENCH] [--reuse-rate 1.0]
Per trace: LRU/SRRIP/OPT at 1/2/4 MB (continuous over the whole trace, set-sampled if
cfg.SAMPLE_SETS>0) + reuse-distance summary -> results/cachesim/<key>.csv"""
import argparse
import numpy as np
import pandas as pd
from . import config as cfg
from .manifest import load_manifest, key
from .stream_reader import load_stream
from .cachesim import simulate_policies
from .reuse import stream_reuse, window_reuse_summary


def process(r, reuse_rate):
    lines, wid, _ = load_stream(r["dump_path"])
    n_win = int(wid.max()) + 1
    df = pd.DataFrame({"window_id": np.arange(n_win)})
    df["llc_demand_accesses"] = np.bincount(wid, minlength=n_win)      # unsampled
    dist, keep = stream_reuse(lines, reuse_rate)
    df = df.merge(window_reuse_summary(dist, wid[keep], n_win), on="window_id")
    for label in cfg.LLC_KB:
        res, _ = simulate_policies(lines, wid, n_win, cfg.n_sets(label), cfg.WAYS, cfg.SAMPLE_SETS)
        for pol, (acc, miss) in res.items():
            df[f"miss_{pol}_{label}"] = miss
            df[f"missrate_{pol}_{label}"] = np.where(acc > 0, miss / np.maximum(acc, 1), np.nan)
        df[f"acc_sampled_{label}"] = acc
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/manifest.csv")
    ap.add_argument("--only")
    ap.add_argument("--reuse-rate", type=float, default=1.0)
    a = ap.parse_args()
    out = cfg.RESULTS / "cachesim"
    out.mkdir(parents=True, exist_ok=True)
    for _, r in load_manifest(a.manifest).iterrows():
        if a.only and r["benchmark"] != a.only:
            continue
        f = out / f"{key(r)}.csv"
        if f.exists():
            continue
        print("cachesim", key(r), flush=True)
        process(r, a.reuse_rate).to_csv(f, index=False)


if __name__ == "__main__":
    main()
