# Group 1 - Workload predictability and headroom

Pipeline (all steps resumable, all outputs generated from scripts):

```
scripts/dump_streams.sh      # ChampSim no-prefetch run with access dump   (fill template from starter kit)
scripts/run_headroom.sh      # ChampSim no-prefetch + ideal-memory runs    (fill template from starter kit)
python -m src.run_features   # per-window entropy, stride regularity, working set, delta/stride predictor
python -m src.run_cachesim   # LRU/SRRIP/OPT @ 1/2/4 MB (continuous, set-sampled) + reuse distance
python -m src.assemble       # official table (results/window_table.csv) + extended table + checks.csv
python -m src.analysis       # analyses A-E, figures/, results/analysis_*.csv
```

## First 30 minutes
1. `pip install -r requirements.txt`  (numba is strongly recommended)
2. `G1_WARMUP=0 python tests/test_units.py`            -> 6 PASS lines
3. `sh tests/run_synthetic.sh`                        -> whole pipeline on fake data (no starter kit needed)
4. Copy `configs/manifest.example.csv` to `configs/manifest.csv` and fill it from the starter kit.
5. Edit **only** `src/config.py` for things that must match the kit (WARMUP via env var, WAYS, LLC sizes,
   dump column names, ChampSim column names). Every such line is marked `CHECK`.

## Things that are deliberately NOT guessed
`G1_WARMUP` (must be set), dump schema, ChampSim result schema, LLC associativity, the "no headroom" epsilon.
Document the values the project leads gave you here once known.
