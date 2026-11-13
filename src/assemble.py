"""Join per-trace results into the official window table and run quality checks.

Definitions (never clip H_repl at zero; negative windows are legitimate
because OPT is optimal over the whole trace, not within each window):
  H_repl   = (MR_srrip - MR_opt) / MR_srrip
  capture  = (M_lru - M_srrip) / (M_lru - M_opt)      undefined if MR_lru-MR_opt < eps
  H_mem    = IPC_ideal - IPC_nopf ; H_mem_rel = H_mem / IPC_nopf
New publication metrics:
  dMPKI_opt   = MPKI_srrip - MPKI_opt   (absolute misses/kilo-instr. a perfect
                                          replacement policy removes beyond SRRIP)
  prefetchable= H_mem_rel * delta_pred_eff (headroom a simple predictor reaches)
  learn_gap   = H_mem_rel * (1 - delta_pred_eff) (headroom left for learning)
"""
import numpy as np
import pandas as pd

from . import config

OFFICIAL = ["benchmark", "trace_id", "window_id", "start_inst", "mpki", "delta_entropy",
            "stride_regularity", "reuse_p50", "reuse_p90", "working_set", "h_repl",
            "capture", "h_mem", "delta_pred_acc", "cluster"]


def derive(t, window_instr):
    t = t.copy()
    notes = [[] for _ in range(len(t))]
    kI = window_instr / 1000.0
    for tag in config.LLC_SIZES:
        acc = t[f"llc_acc_{tag}"].astype(float).replace(0, np.nan)
        mr = {p: t[f"miss_{p}_{tag}"] / acc for p in ("lru", "srrip", "opt")}
        with np.errstate(invalid="ignore", divide="ignore"):
            t[f"h_repl_{tag}"] = (mr["srrip"] - mr["opt"]) / mr["srrip"]
            gap = mr["lru"] - mr["opt"]
            cap = (t[f"miss_lru_{tag}"] - t[f"miss_srrip_{tag}"]) / \
                  (t[f"miss_lru_{tag}"] - t[f"miss_opt_{tag}"])
        nh = gap < config.NO_HEADROOM_ABS
        t[f"capture_{tag}"] = cap.where(~nh)
        for i in np.nonzero(nh.values)[0]:
            notes[i].append(f"no_headroom_{tag}")
        for i in np.nonzero((t[f"h_repl_{tag}"] < 0).values)[0]:
            notes[i].append(f"neg_h_repl_{tag}")
        for p in ("lru", "srrip", "opt"):
            t[f"mpki_{p}_{tag}"] = t[f"miss_{p}_{tag}"] / kI
        t[f"dmpki_opt_{tag}"] = t[f"mpki_srrip_{tag}"] - t[f"mpki_opt_{tag}"]
    b = config.BASE_SIZE
    t["h_repl"] = t[f"h_repl_{b}"]
    t["capture"] = t[f"capture_{b}"]
    t["mpki"] = t[f"mpki_lru_{b}"]
    if "cycles_nopf" in t:
        ipc0 = t["instructions"] / t["cycles_nopf"]
        ipc1 = t["instructions"] / t["cycles_ideal"]
        t["ipc_nopf"], t["ipc_ideal"] = ipc0, ipc1
        t["h_mem"] = ipc1 - ipc0
        t["h_mem_rel"] = t["h_mem"] / ipc0
        eff = t["delta_pred_eff"].fillna(0.0)
        t["prefetchable"] = t["h_mem_rel"] * eff
        t["learn_gap"] = t["h_mem_rel"] * (1 - eff)
    t["start_inst"] = t["window_id"] * window_instr
    t["notes"] = [";".join(n) for n in notes]
    return t


def checks(t):
    rows = []
    for (bm, tr), g in t.groupby(["benchmark", "trace_id"]):
        for tag in config.LLC_SIZES:
            lru, sr, op = (g[f"miss_{p}_{tag}"].sum() for p in ("lru", "srrip", "opt"))
            rows.append(dict(benchmark=bm, trace_id=tr, check=f"opt<=lru,srrip_{tag}",
                             severity="hard", passed=bool(op <= lru and op <= sr),
                             detail=f"lru={lru} srrip={sr} opt={op}"))
            rows.append(dict(benchmark=bm, trace_id=tr, check=f"srrip<=lru_{tag}",
                             severity="soft", passed=bool(sr <= lru), detail=f"{sr} vs {lru}"))
        if "instructions" in g:
            ok = (g["instructions"] == g["instructions"].iloc[0]).all()
            rows.append(dict(benchmark=bm, trace_id=tr, check="champsim_instr_per_window",
                             severity="hard", passed=bool(ok), detail=""))
            b = config.BASE_SIZE
            ours = g[f"miss_lru_{b}"].sum()
            theirs = g["llc_load_miss"].sum()
            rel = abs(ours - theirs) / max(theirs, 1)
            rows.append(dict(benchmark=bm, trace_id=tr, check="lru_vs_champsim_mpki",
                             severity="soft", passed=bool(rel <= config.LRU_VS_CHAMPSIM_TOL),
                             detail=f"rel_diff={rel:.3f}"))
        rows.append(dict(benchmark=bm, trace_id=tr, check="window_ids_contiguous",
                         severity="hard",
                         passed=bool((np.diff(np.sort(g["window_id"])) == 1).all()), detail=""))
    return pd.DataFrame(rows)


def write(t, outdir):
    t.to_csv(f"{outdir}/window_table_ext.csv", index=False)
    cols = [c for c in OFFICIAL if c in t.columns]
    t[cols].to_csv(f"{outdir}/window_table.csv", index=False)
    c = checks(t)
    c.to_csv(f"{outdir}/checks.csv", index=False)
    hard = c[(c.severity == "hard") & (~c.passed)]
    if len(hard):
        raise SystemExit(f"HARD CHECK FAILURES:\n{hard}")
    return c
