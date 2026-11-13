# When Does Learning Pay? Workload predictability and headroom (Group 1)

Window-level measurement of replacement headroom (LRU / SRRIP / Belady OPT),
memory headroom (ChampSim no-prefetch vs ideal memory) and access-stream
predictability, plus analyses A to E.

```
pip install -r requirements.txt          # numba optional but ~50x faster
python -m tests.test_units               # 7 PASS lines
G1_WINDOW=250000 G1_LLC_SCALE=32 python -m scripts.run_synthetic   # ~2 min
python scripts/make_paper_figures.py
# real data
export G1_WARMUP=<kit>; python -m scripts.run_real
```

Layout: `src/config.py` (all assumptions, CHECK items), `cachesim.py`,
`reuse.py`, `features.py`, `predictors.py`, `pipeline.py`, `assemble.py`,
`analysis.py`, `validate_sampling.py`, `synth.py` + `ipc_model.py` (synthetic
only), `seqmodel.py` (stretch, needs PyTorch).

Rule: every policy is simulated once over the whole continuous trace; windows
only slice the statistics afterwards.
