"""Week-2 deliverable: set-sampling vs full-cache error on 3-5 traces.
python -m src.validate_sampling --only mcf --only lbm --k 64 128 256
Writes results/sampling_validation.csv; pick the smallest k whose max error is under the agreed threshold."""
import argparse
import numpy as np
import pandas as pd
from . import config as cfg
from .manifest import load_manifest, key
from .stream_reader import load_stream
from .cachesim import simulate_policies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/manifest.csv")
    ap.add_argument("--only", action="append", required=True, help="benchmark name (repeat 3-5 times)")
    ap.add_argument("--k", type=int, nargs="+", default=[64, 128, 256])
    a = ap.parse_args()
    m = load_manifest(a.manifest)
    rows = []
    for _, r in m[m.benchmark.isin(a.only)].iterrows():
        lines, wid, _ = load_stream(r["dump_path"])
        n_win = int(wid.max()) + 1
        for label in cfg.LLC_KB:
            ns = cfg.n_sets(label)
            full, _ = simulate_policies(lines, wid, n_win, ns, cfg.WAYS, 0)
            for k in a.k:
                samp, _ = simulate_policies(lines, wid, n_win, ns, cfg.WAYS, k)
                for pol in full:
                    fa, fm = full[pol]
                    sa, sm = samp[pol]
                    fr = np.where(fa > 0, fm / np.maximum(fa, 1), np.nan)
                    sr = np.where(sa > 0, sm / np.maximum(sa, 1), np.nan)
                    err = np.abs(sr - fr) * 100                      # percentage points
                    rows.append(dict(key=key(r), size=label, k=k, policy=pol,
                                     mean_err_pp=np.nanmean(err), p95_err_pp=np.nanpercentile(err, 95),
                                     max_err_pp=np.nanmax(err)))
                print("validated", key(r), label, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cfg.RESULTS / "sampling_validation.csv", index=False)
    print(df.groupby("k")[["mean_err_pp", "p95_err_pp", "max_err_pp"]].max())


if __name__ == "__main__":
    main()
