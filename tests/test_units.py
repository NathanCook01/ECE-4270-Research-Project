"""Hand-checkable unit tests.  Run: G1_WARMUP=0 python -m pytest tests/test_units.py  (or python tests/test_units.py)"""
import os
os.environ.setdefault("G1_WARMUP", "0")
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cachesim import simulate_policies
from src.reuse import reuse_distances
from src.features import delta_features
from src.predictors import DeltaPredictor


def run(seq, sets=1, ways=2):
    seq = np.array(seq, np.int64); w = np.zeros(len(seq), np.int64)
    _, m = simulate_policies(seq, w, 1, sets, ways, 0)
    return {p: m[p].astype(int).tolist() for p in m}


def test_loop_abc():                         # A B C A B C A B C in 1 set x 2 ways (guide 12.2)
    r = run([0, 1, 2] * 3)
    assert r["lru"] == [1] * 9
    assert r["opt"] == [1, 1, 1, 0, 1, 0, 1, 0, 1]


def test_opt_never_worse():
    rng = np.random.default_rng(0)
    for _ in range(20):
        seq = rng.integers(0, 12, 300)
        r = run(seq, sets=2, ways=3)
        assert sum(r["opt"]) <= min(sum(r["lru"]), sum(r["srrip"]))


def test_srrip_scan_resistance():            # hot lines 0,1 re-used; scan of one-shot lines must not flush them (SRRIP)
    seq = []
    for i in range(50):
        seq += [0, 1, 0, 1] + [100 + i]
    r = run(seq, ways=2)
    assert sum(r["srrip"]) < sum(r["lru"])


def test_reuse_distance():                    # A B C B A -> [-1,-1,-1,1,2]
    assert reuse_distances(np.array([0, 1, 2, 1, 0])).tolist() == [-1, -1, -1, 1, 2]


def test_features_stride():                   # one PC striding by 1 line: entropy 0, regularity 1
    pc = np.full(10, 7, np.int64); line = np.arange(10, dtype=np.int64)
    e, r = delta_features(pc, line)
    assert e == 0 and r == 1


def test_predictors():
    p = DeltaPredictor(k=1)
    acc, cov = p.process(np.full(50, 3, np.int64), np.arange(50, dtype=np.int64) * 4)
    assert acc == 1.0 and cov > 0.9


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
