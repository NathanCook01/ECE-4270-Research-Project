"""Unit tests mirroring the guide's textbook cases. Run: python -m tests.test_units"""
import numpy as np
import pandas as pd

from src import cachesim, reuse, features, predictors


def _sim(lines, ways, policy, **kw):
    size = len(set([0])) * ways * 64          # one set
    _, h = cachesim.simulate_policies(np.array(lines) * 1, size, ways=ways, sample_sets=0,
                                      policies=(policy,), **kw)
    return "".join("H" if x else "M" for x in h[policy])


def test_abc_loop():
    s = [1, 2, 3] * 3                         # A B C A B C A B C, 2-way, one set
    assert _sim(s, 2, "lru") == "MMMMMMMMM", _sim(s, 2, "lru")
    assert _sim(s, 2, "opt") == "MMMHMHMHM", _sim(s, 2, "opt")


def test_reuse_abcba():
    d = reuse.reuse_distance(np.array([1, 2, 3, 2, 1]))
    assert d.tolist() == [-1, -1, -1, 1, 2], d


def test_opt_le_others_random():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.integers(0, 200, 3000)
        _, h = cachesim.simulate_policies(s, 8 * 4 * 64, ways=4, sample_sets=0)
        m = {p: (1 - v).sum() for p, v in h.items()}
        assert m["opt"] <= m["lru"] and m["opt"] <= m["srrip"], m


def test_srrip_scan_resistance():
    hot = list(range(6))
    s = []
    for r in range(40):
        s += hot * 2 + list(range(1000 + 4 * r, 1000 + 4 * r + 4))   # hot set + short scan
    _, h = cachesim.simulate_policies(np.array(s), 8 * 64, ways=8, sample_sets=0)
    assert h["srrip"].sum() > h["lru"].sum(), (h["srrip"].sum(), h["lru"].sum())


def test_stride_entropy():
    n = 2000
    df = pd.DataFrame({"window": np.zeros(n, int), "pc": np.full(n, 7),
                       "line": np.arange(n) * 2, "is_load": np.ones(n, int)})
    f = features.window_features(df, 1)
    assert f.delta_entropy[0] < 1e-9 and abs(f.stride_regularity[0] - 1) < 1e-9
    rng = np.random.default_rng(1)
    df["line"] = rng.integers(0, 10 ** 7, n)
    f = features.window_features(df, 1)
    assert f.delta_entropy[0] > 9 and f.stride_regularity[0] < 0.01


def test_stride_predictor():
    n = 5000
    r = predictors.run_predictors(np.full(n, 3), np.arange(n) * 4, table_bits=10)
    acc = r["cor_s"].sum() / r["att_s"].sum()
    accd = r["cor_d"].sum() / max(r["att_d"].sum(), 1)
    assert acc > 0.99 and accd > 0.99, (acc, accd)


def test_set_sampling_exact_per_set():
    rng = np.random.default_rng(3)
    s = rng.integers(0, 5000, 20000)
    mfull, hfull = cachesim.simulate_policies(s, 64 * 8 * 64, ways=8, sample_sets=0)
    msub, hsub = cachesim.simulate_policies(s, 64 * 8 * 64, ways=8, sample_sets=16)
    for p in hfull:      # the sampled sets must behave identically inside the full run
        assert (hfull[p][msub[mfull]] == hsub[p]).all()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
