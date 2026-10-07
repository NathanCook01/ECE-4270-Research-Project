"""Generate a tiny synthetic 'starter kit' so the whole pipeline can be tested end to end
before the real one arrives.   python tests/make_synthetic.py  -> tests/synth/
Env for the run:  see tests/run_synthetic.sh"""
import lzma, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.trace_reader import RECORD

W = int(os.environ["G1_WINDOW"]); WARM = int(os.environ["G1_WARMUP"])
OUT = Path(__file__).parent / "synth"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(1)
N_WIN = 12
PERM = rng.permutation(3000)
PAT_MPKI = {"stream": 2.0, "loop": 14.0, "rand": 25.0, "chase": 18.0}


class Gen:
    def __init__(s): s.stream = 0; s.loop = 0; s.chase = 0

    def make(s, pat, n):
        if pat == "stream":
            l = 10_000 + s.stream + np.arange(n); s.stream += n; pc = np.full(n, 0x400100)
        elif pat == "loop":
            l = 500_000 + (s.loop + np.arange(n)) % 700; s.loop += n; pc = np.full(n, 0x400200)
        elif pat == "rand":
            l = 2_000_000 + rng.integers(0, 100_000, n); pc = 0x400300 + 4 * rng.integers(0, 4, n)
        else:
            idx = (s.chase + np.arange(n)) % len(PERM); l = 900_000 + PERM[idx]; s.chase += n; pc = np.full(n, 0x400400)
        return l.astype(np.int64), pc.astype(np.int64)


BENCH = {  # name: (category, split, phase pattern per window)
    "streamy": ("regular", "dev", ["stream"] * 12),
    "loopy": ("regular", "dev", ["loop"] * 12),
    "randy": ("irregular", "dev", ["rand"] * 12),
    "graphy": ("graph", "val", ["chase"] * 6 + ["rand"] * 6),
    "mixy": ("server", "heldout", ["stream", "stream", "loop", "loop", "rand", "chase"] * 2),
    "mixy2": ("server", "heldout", ["loop", "rand", "stream", "chase"] * 3),
}
man = []
for b, (cat, split, pats) in BENCH.items():
    g = Gen(); recs = np.zeros((WARM + N_WIN * W,), RECORD); dump = []; champ = []
    recs["ip"] = 0x1000 + (np.arange(len(recs)) % 64)
    for w in range(-1, N_WIN):                              # window -1 == warm-up
        lo = WARM + w * W if w >= 0 else 0
        n = W if w >= 0 else WARM
        pat = pats[max(w, 0)]
        ld = rng.random(n) < 0.3
        idx = np.flatnonzero(ld)
        l, pc = g.make(pat, len(idx))
        recs["ip"][lo + idx] = pc
        recs["src_mem"][lo + idx, 0] = (l << 6) | rng.integers(0, 64, len(idx))
        st = np.flatnonzero((~ld) & (rng.random(n) < 0.08))
        sl = 3_000_000 + rng.integers(0, 64, len(st))
        recs["ip"][lo + st] = 0x400500
        recs["dst_mem"][lo + st, 0] = sl << 6
        for ii, ll, ty in ((idx, l, "LOAD"), (st, sl, "RFO")):
            dump.append(pd.DataFrame({"inst": lo + ii, "level": "LLC", "type": ty, "line": ll, "pc": 0}))
        if w >= 0:
            mp = PAT_MPKI[pat] * rng.uniform(.9, 1.1)
            champ.append((w, W, 1.8, 2.0))
    d = pd.concat(dump).sort_values("inst", kind="stable"); d.to_csv(OUT / f"{b}.dump.csv", index=False)
    with lzma.open(OUT / f"{b}.trace.xz", "wb") as f: f.write(recs.tobytes())
    rows_np, rows_id = [], []
    for w in range(N_WIN):
        pat = pats[w]; mp = PAT_MPKI[pat] * rng.uniform(.9, 1.1)
        ipc_np = 2.0 / (1 + 0.06 * mp)
        rows_np.append((w, W, int(W / ipc_np), ipc_np, mp)); rows_id.append((w, W, int(W / 2.0), 2.0, 0.0))
    cols = ["window_id", "instructions", "cycles", "ipc", "llc_mpki"]
    pd.DataFrame(rows_np, columns=cols).to_csv(OUT / f"{b}.np.csv", index=False)
    pd.DataFrame(rows_id, columns=cols).to_csv(OUT / f"{b}.ideal.csv", index=False)
    man.append(dict(benchmark=b, trace_id="t0", trace_path=OUT / f"{b}.trace.xz", dump_path=OUT / f"{b}.dump.csv",
                    champsim_noprefetch=OUT / f"{b}.np.csv", champsim_ideal=OUT / f"{b}.ideal.csv", category=cat, split=split))
pd.DataFrame(man).to_csv(OUT / "manifest.csv", index=False)
print("synthetic kit written to", OUT)
