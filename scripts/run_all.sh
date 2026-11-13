#!/bin/sh
set -e
python -m tests.test_units
G1_WINDOW=250000 G1_LLC_SCALE=32 python -m scripts.run_synthetic
python scripts/make_paper_figures.py
