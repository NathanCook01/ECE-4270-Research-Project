#!/bin/sh
# End-to-end smoke test on synthetic data (no starter kit needed). ~1-3 min without numba.
set -e
cd "$(dirname "$0")/.."
export G1_WINDOW=20000 G1_WARMUP=20000 G1_WAYS=4 G1_LLC_KB="16,32,64" G1_SAMPLE_SETS=0
rm -rf results/features results/cachesim results/*.csv results/*.txt figures/*.png tests/synth
python tests/make_synthetic.py
cp tests/synth/manifest.csv configs/manifest.csv
python -m src.run_features
python -m src.run_cachesim
python -m src.assemble
python -m src.analysis --k 4
