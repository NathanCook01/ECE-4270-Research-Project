"""python -m src.run_features [--only BENCH] : per-trace features -> results/features/<key>.csv"""
import argparse
from . import config as cfg
from .manifest import load_manifest, key
from .features import features_for_trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/manifest.csv")
    ap.add_argument("--only")
    a = ap.parse_args()
    out = cfg.RESULTS / "features"
    out.mkdir(parents=True, exist_ok=True)
    for _, r in load_manifest(a.manifest).iterrows():
        if a.only and r["benchmark"] != a.only:
            continue
        f = out / f"{key(r)}.csv"
        if f.exists():
            continue                                    # resumable
        print("features", key(r), flush=True)
        features_for_trace(r["trace_path"]).to_csv(f, index=False)


if __name__ == "__main__":
    main()
