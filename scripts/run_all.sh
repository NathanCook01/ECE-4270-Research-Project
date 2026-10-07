#!/bin/sh
# Rebuild every table and figure from the raw inputs (all steps are resumable).
set -e
cd "$(dirname "$0")/.."
export G1_WARMUP=${G1_WARMUP:?set from starter kit}     # never default this
python -m src.run_features
python -m src.run_cachesim --reuse-rate "${REUSE_RATE:-1.0}"
python -m src.assemble
python -m src.analysis
