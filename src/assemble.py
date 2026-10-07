"""python -m src.assemble : join features + cachesim + ChampSim runs -> official table (6.4),
extended table, and the 11.3 quality checks (results/checks.csv)."""
import argparse
import numpy as np
import pandas as pd
from . import config as cfg
from .manifest import load_manifest, key

OFFICIAL = ("benchmark,trace_id,window_id,start_inst,end_inst,delta_entropy,stride_regularity,reuse_p50,"
            "reuse_p90,working_set_lines,mpki_noprefetch,missrate_lru_1mb,missrate_srrip_1mb,missrate_opt_1mb,"
            "missrate_lru_2mb,missrate_srrip_2mb,missrate_opt_2mb,missrate_lru_4mb,missrate_srrip_4mb,"
            "missrate_opt_4mb,h_repl_2mb,capture_2mb,ipc_noprefetch,ipc_ideal,h_mem,delta_pred_acc,"
            "cluster_id,notes").split(",")
CHAMP_BASE_LLC = "2mb"        # CHECK: LLC size of the starter-kit's base ChampSim config (for the LRU cross-check)


def read_champsim(path, suffix):
    c = cfg.CHAMPSIM_COLS
    d = pd.read_csv(path)
    d = d.rename(columns={c["window_id"]: "window_id", c["ipc"]: f"ipc_{suffix}", c["mpki"]: f"mpki_{suffix}",
                          c["instructions"]: f"instr_{suffix}", c["cycles"]: f"cycles_{suffix}"})
    return d[["window_id", f"ipc_{suffix}", f"mpki_{suffix}", f"instr_{suffix}", f"cycles_{suffix}"]]


def derive(df):
    notes = [[] for _ in range(len(df))]
    for s in cfg.LLC_KB:
        lru, sr, op = (df[f"missrate_{p}_{s}"] for p in ("lru", "srrip", "opt"))
        df[f"abs_gap_srrip_opt_{s}"] = sr - op
        df[f"h_repl_{s}"] = np.where(sr > 0, (sr - op) / sr.where(sr > 0), np.nan)
        nohead = (lru - op) < cfg.NO_HEADROOM_EPS
        df[f"no_headroom_{s}"] = nohead
        df[f"capture_{s}"] = np.where(nohead, np.nan, (lru - sr) / (lru - op).where(~nohead))
        for i in np.flatnonzero(nohead.to_numpy()):
            notes[i].append(f"no_headroom_{s}")
        for i in np.flatnonzero((df[f"h_repl_{s}"] < 0).to_numpy()):          # report, never clip
            notes[i].append(f"neg_h_repl_{s}")
    df["h_mem"] = df["ipc_ideal"] - df["ipc_noprefetch"]
    if cfg.SAMPLE_SETS:
        for n in notes:
            n.append(f"set_sampled_{cfg.SAMPLE_SETS}")
    df["notes"] = [";".join(n) for n in notes]
    return df


def trace_checks(r, f, c, n_champ_np, n_champ_id):
    k, rows = key(r), []

    def add(name, ok, detail=""):
        rows.append(dict(key=k, check=name, ok=bool(ok), detail=detail))
    for s in cfg.LLC_KB:                                                 # hard check (OPT is optimal per set)
        tot = {p: c[f"miss_{p}_{s}"].sum() for p in ("lru", "srrip", "opt")}
        add(f"opt<=lru,srrip_{s}", tot["opt"] <= min(tot["lru"], tot["srrip"]), str(tot))
        add(f"srrip<=lru_{s}(soft)", tot["srrip"] <= tot["lru"], "may legitimately fail on LRU-friendly traces")
    add("same_window_count", len(f) == len(c) == n_champ_np == n_champ_id,
        f"features={len(f)} cachesim={len(c)} champsim_np={n_champ_np} champsim_ideal={n_champ_id}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/manifest.csv")
    a = ap.parse_args()
    R = cfg.RESULTS
    frames, checks = [], []
    for _, r in load_manifest(a.manifest).iterrows():
        k = key(r)
        f = pd.read_csv(R / "features" / f"{k}.csv")
        c = pd.read_csv(R / "cachesim" / f"{k}.csv")
        np_ = read_champsim(r["champsim_noprefetch"], "noprefetch")
        id_ = read_champsim(r["champsim_ideal"], "ideal")
        checks += trace_checks(r, f, c, len(np_), len(id_))
        d = f.merge(c, on="window_id").merge(np_, on="window_id").merge(id_, on="window_id")
        # per-window instruction/cycle bookkeeping vs window size
        checks.append(dict(key=k, check="champsim_instr_per_window", ok=bool((d["instr_noprefetch"] == cfg.WINDOW).all()),
                           detail="every ChampSim window must hold exactly WINDOW instructions"))
        lru_mpki = d[f"missrate_lru_{CHAMP_BASE_LLC}"] * d["llc_demand_accesses"] * 1000 / cfg.WINDOW
        rel = abs(lru_mpki.sum() - d["mpki_noprefetch"].sum()) / max(d["mpki_noprefetch"].sum(), 1e-9)
        checks.append(dict(key=k, check="lru_vs_champsim_mpki", ok=bool(rel < 0.15), detail=f"rel_diff={rel:.3f}"))
        d.insert(0, "benchmark", r["benchmark"]); d.insert(1, "trace_id", r["trace_id"])
        d["start_inst"] = d["window_id"] * cfg.WINDOW          # CHECK: counted from end of warm-up
        d["end_inst"] = d["start_inst"] + cfg.WINDOW
        frames.append(d)
    df = derive(pd.concat(frames, ignore_index=True))
    df["cluster_id"] = np.nan
    df.to_csv(R / "window_table_ext.csv", index=False)
    df.reindex(columns=OFFICIAL).to_csv(R / "window_table.csv", index=False)
    chk = pd.DataFrame(checks)
    chk.to_csv(R / "checks.csv", index=False)
    print(chk.groupby("check")["ok"].agg(["sum", "count"]))
    hard = chk[(~chk.ok) & ~chk.check.str.contains("soft")]
    if len(hard):
        print("FAILED CHECKS:\n", hard.to_string())


if __name__ == "__main__":
    main()
