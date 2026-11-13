"""SYNTHETIC STAND-IN for ChampSim no-prefetch and ideal-memory runs.

Used only by the synthetic pipeline so that H_mem and analysis D can be
exercised end to end. Real results MUST come from ChampSim (run_headroom.sh).
Model: cycles = I*CPI0 + (hits*L_llc + misses*L_mem) / MLP, where MLP grows
with stride regularity (regular streams overlap misses; pointer chases do not).
Ideal memory turns every LLC miss into an LLC hit.
"""
import numpy as np
import pandas as pd

CPI0, L_LLC, L_MEM = 0.5, 40.0, 200.0


def champsim_like(win_df, window_instr, size_tag="2mb", seed=0):
    rng = np.random.default_rng(seed)
    acc = win_df[f"llc_acc_{size_tag}"].values.astype(float)
    miss = win_df[f"miss_lru_{size_tag}"].values.astype(float)   # ChampSim default LRU
    reg = np.nan_to_num(win_df["stride_regularity"].values, nan=0.0)
    mlp = 1.0 + 7.0 * reg
    I = np.full(len(acc), float(window_instr))
    noise = rng.normal(1.0, 0.01, len(acc))
    cyc_nopf = (I * CPI0 + ((acc - miss) * L_LLC + miss * L_MEM) / mlp) * noise
    cyc_ideal = (I * CPI0 + acc * L_LLC / mlp) * noise
    return pd.DataFrame({"window_id": win_df["window_id"], "instructions": I.astype(np.int64),
                         "cycles_nopf": cyc_nopf, "cycles_ideal": cyc_ideal,
                         "llc_load_miss": miss.astype(np.int64)})
