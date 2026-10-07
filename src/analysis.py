"""Analyses A-E.  python -m src.analysis [--k 5]   (after src.assemble)
Outputs: results/analysis_*.csv|txt, figures/*.png ; also fills cluster_id in the tables."""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from . import config as cfg
from .manifest import load_manifest

R, F = cfg.RESULTS, cfg.FIGURES
FEATS = ["delta_entropy", "stride_regularity", "reuse_p50", "reuse_p90", "working_set_lines",
         "mpki_noprefetch", "h_repl_2mb", "capture_2mb", "h_mem", "delta_pred_acc"]
LOG = {"mpki_noprefetch", "working_set_lines", "reuse_p50", "reuse_p90"}
WORKLOAD = ["delta_entropy", "stride_regularity", "reuse_p50", "reuse_p90", "working_set_lines", "mpki_noprefetch"]


def _box(ax, data, labels):
    """Version-proof boxplot (matplotlib renamed labels->tick_labels in 3.9)."""
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)


def load():
    df = pd.read_csv(R / "window_table_ext.csv")
    # Accuracy is undefined when the predictor attempted nothing (coverage 0).  Those are the LEAST
    # predictable windows; dropping them would bias D and E.  Treat "no prediction made" as 0 accuracy.
    df["delta_pred_acc"] = df["delta_pred_acc"].fillna(0.0).where(df["delta_pred_cov"].notna(), np.nan)
    m = load_manifest()[["benchmark", "trace_id", "category", "split"]]
    df = df.merge(m, on=["benchmark", "trace_id"], how="left")
    df["trace"] = df["benchmark"] + "__" + df["trace_id"].astype(str)
    return df


# ---------------------------------------------------------------- A
def analysis_A(df):
    cats = sorted(df.category.unique())
    fig, ax = plt.subplots(2, 5, figsize=(20, 7))
    for a, f in zip(ax.ravel(), FEATS):
        _box(a, [df.loc[df.category == c, f].dropna() for c in cats], cats)
        a.set_title(f); a.tick_params(axis="x", rotation=30)
        if f in LOG:
            a.set_yscale("symlog")
    fig.tight_layout(); fig.savefig(F / "A_feature_distributions.png", dpi=150); plt.close(fig)
    df.groupby("category")[FEATS].median().to_csv(R / "analysis_A_category_medians.csv")


# ---------------------------------------------------------------- E (clustering) -- also feeds B
def _prep(df, feats):
    X = df[feats].copy()
    for f in feats:
        if f in LOG:
            X[f] = np.log1p(X[f].clip(lower=0))
    if "capture_2mb" in feats:                     # undefined (no headroom) => nothing left to capture
        X["capture_2mb"] = X["capture_2mb"].fillna(1.0)
    ok = X.notna().all(axis=1)
    return X[ok], ok


def analysis_E_cluster(df, k=None):
    X, ok = _prep(df, FEATS)
    Z = StandardScaler().fit_transform(X)
    scores = []
    for kk in range(3, 9):
        lab = KMeans(kk, n_init=10, random_state=cfg.SEED).fit_predict(Z)
        scores.append(dict(k=kk, silhouette=silhouette_score(Z, lab, sample_size=min(10000, len(Z)), random_state=cfg.SEED)))
    sc = pd.DataFrame(scores); sc.to_csv(R / "analysis_E_k_scores.csv", index=False)
    k = int(k or sc.loc[sc.silhouette.idxmax(), "k"])
    labs = [KMeans(k, n_init=10, random_state=s).fit_predict(Z) for s in range(5)]
    ari = np.mean([adjusted_rand_score(labs[i], labs[j]) for i in range(5) for j in range(i + 1, 5)])
    df["cluster_id"] = np.nan
    df.loc[ok[ok].index, "cluster_id"] = labs[0]
    prof = df.groupby("cluster_id")[FEATS].median()
    prof["n_windows"] = df.groupby("cluster_id").size()
    prof["n_benchmarks"] = df.groupby("cluster_id")["benchmark"].nunique()
    prof.to_csv(R / "analysis_E_cluster_profiles.csv")
    comp = PCA(2, random_state=cfg.SEED).fit_transform(Z)
    fig, a = plt.subplots(figsize=(7, 6))
    sct = a.scatter(comp[:, 0], comp[:, 1], c=labs[0], cmap="tab10", s=6)
    a.legend(*sct.legend_elements(), title="cluster"); a.set_xlabel("PC1"); a.set_ylabel("PC2")
    a.set_title(f"k={k}  seed-stability ARI={ari:.2f}   (PCA is for plotting only)")
    fig.savefig(F / "E_pca_clusters.png", dpi=150); plt.close(fig)
    t = DecisionTreeClassifier(max_depth=3, random_state=cfg.SEED).fit(df.loc[ok, WORKLOAD], labs[0])
    (R / "analysis_E_cluster_rules.txt").write_text(export_text(t, feature_names=WORKLOAD))
    print(f"[E] k={k} silhouette={sc.silhouette.max():.3f} seed-stability ARI={ari:.3f}")
    return df


def _tree_task(df, name, feats, target_dev_fn):
    ok = df[feats].notna().all(axis=1) & df["split"].notna()
    d = df[ok]
    dev, thr = d[d.split == "dev"], None
    y_all, thr = target_dev_fn(d, dev)
    t = DecisionTreeClassifier(max_depth=3, random_state=cfg.SEED).fit(dev[feats], y_all[dev.index])
    rows = []
    for sp in ("dev", "val", "heldout"):
        s = d[d.split == sp]
        if len(s) == 0:
            continue
        y = y_all[s.index]
        pred = t.predict(s[feats])
        rows.append(dict(task=name, split=sp, n=len(s), accuracy=(pred == y).mean(),
                         balanced_acc=balanced_accuracy_score(y, pred) if y.nunique() > 1 else np.nan,
                         majority_baseline=max(y.mean(), 1 - y.mean())))
    (R / f"analysis_E_tree_{name}.txt").write_text(f"thresholds: {thr}\n" + export_text(t, feature_names=feats))
    fig, a = plt.subplots(figsize=(14, 6))
    plot_tree(t, feature_names=feats, class_names=["no", "yes"], filled=True, ax=a, fontsize=8)
    fig.savefig(F / f"E_tree_{name}.png", dpi=150); plt.close(fig)
    return pd.DataFrame(rows)


def analysis_E_trees(df):
    def t1(d, dev):                    # high replacement headroom (threshold = DEV median, applied everywhere)
        th = dev["h_repl_2mb"].median()
        return (d["h_repl_2mb"] > th), {"h_repl_2mb_median_dev": th}

    def t2(d, dev):                    # memory-bound AND predictable
        a, b = dev["h_mem"].median(), dev["delta_pred_acc"].median()
        return ((d["h_mem"] > a) & (d["delta_pred_acc"] > b)), {"h_mem_median_dev": a, "pred_acc_median_dev": b}
    res = pd.concat([_tree_task(df, "high_h_repl", WORKLOAD, t1),
                     _tree_task(df, "memory_bound_and_predictable", WORKLOAD, t2)])
    res.to_csv(R / "analysis_E_tree_accuracy.csv", index=False)
    print(res.to_string(index=False))


# ---------------------------------------------------------------- B
def analysis_B(df):
    d = df.sort_values(["trace", "window_id"])
    chg = d.groupby("trace")["cluster_id"].apply(lambda s: (s.dropna().diff().dropna() != 0).mean()).rename("regime_change_rate")
    chg.to_frame().join(d.drop_duplicates("trace").set_index("trace")[["category"]]).to_csv(R / "analysis_B_regime_change.csv")
    pick = list(chg.sort_values(ascending=False).index[:4]) + list(chg.sort_values().index[:2])
    cols = ["delta_entropy", "mpki_noprefetch", "h_repl_2mb", "h_mem", "cluster_id"]
    fig, ax = plt.subplots(len(cols), len(pick), figsize=(3.2 * len(pick), 9), sharex="col", squeeze=False)
    for j, t in enumerate(pick):
        s = d[d.trace == t]
        for i, c in enumerate(cols):
            (ax[i, j].step if c == "cluster_id" else ax[i, j].plot)(s.window_id, s[c])
            if j == 0: ax[i, j].set_ylabel(c)
        ax[0, j].set_title(f"{t}\nchange={chg[t]:.2f}", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "B_phase_timeseries.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- C
def analysis_C(df):
    rows = []
    fig, ax = plt.subplots(1, 3, figsize=(20, 5), sharey=True)
    for a, s in zip(ax, cfg.LLC_KB):
        order = sorted(df.benchmark.unique())
        _box(a, [df.loc[df.benchmark == b, f"h_repl_{s}"].dropna() for b in order], order)
        a.axhline(0, c="k", lw=.5); a.set_title(f"H_repl @ {s}"); a.tick_params(axis="x", rotation=90, labelsize=6)
        w = df[f"missrate_srrip_{s}"] * df["llc_demand_accesses"]             # miss-weighted
        for thr in (0.10, 0.20, 0.30):
            hi = df[f"h_repl_{s}"] > thr
            rows.append(dict(size=s, thr=thr, share_windows=hi.mean(),
                             share_miss_weighted=float((w * hi).sum() / w.sum()),
                             share_windows_mpki_ge_1=float(hi[df.mpki_noprefetch >= 1].mean()),
                             share_negative_h_repl=float((df[f"h_repl_{s}"] < 0).mean())))
    fig.tight_layout(); fig.savefig(F / "C_hrepl_distributions.png", dpi=130); plt.close(fig)
    pd.DataFrame(rows).to_csv(R / "analysis_C_shares.csv", index=False)
    fig, a = plt.subplots(figsize=(6, 5))
    m = df.dropna(subset=["capture_2mb", "h_repl_2mb"])
    sc = a.scatter(m["h_repl_2mb"], m["capture_2mb"], c=np.log10(1 + m["mpki_noprefetch"]), s=6, cmap="viridis")
    plt.colorbar(sc, label="log10(1+MPKI)"); a.set_xlabel("H_repl (2MB)"); a.set_ylabel("capture (2MB)")
    a.set_ylim(-1, 1.5); fig.savefig(F / "C_capture_vs_hrepl.png", dpi=150); plt.close(fig)
    tgt = df.assign(prime=(df.h_repl_2mb > 0.2) & (df.capture_2mb < 0.5))
    tgt.groupby("benchmark")["prime"].mean().sort_values(ascending=False).to_csv(R / "analysis_C_high_headroom_low_capture.csv")


# ---------------------------------------------------------------- D
def _boot_spearman(d, x, y, B=1000, seed=cfg.SEED):
    rng = np.random.default_rng(seed)
    groups = {b: g[[x, y]].to_numpy() for b, g in d.groupby("benchmark")}
    names = list(groups)
    vals = []
    for _ in range(B):                                             # bootstrap over BENCHMARKS, not windows
        arr = np.vstack([groups[n] for n in rng.choice(names, len(names))])
        vals.append(spearmanr(arr[:, 0], arr[:, 1])[0])
    return np.nanpercentile(vals, [2.5, 97.5])


def analysis_D(df):
    d = df.dropna(subset=["h_mem", "delta_pred_acc"]).copy()
    d["effective_pred"] = d["delta_pred_acc"] * d["delta_pred_cov"]
    out = []
    for p in ("delta_pred_acc", "effective_pred"):
        rho = spearmanr(d["h_mem"], d[p])[0]
        lo, hi = _boot_spearman(d, "h_mem", p)
        out.append(dict(predictor=p, spearman=rho, ci95_lo=lo, ci95_hi=hi, n_windows=len(d), n_benchmarks=d.benchmark.nunique()))
    pd.DataFrame(out).to_csv(R / "analysis_D_spearman.csv", index=False)
    hm, pm = d["h_mem"].median(), d["delta_pred_acc"].median()
    q = pd.crosstab(np.where(d.h_mem > hm, "high_mem_headroom", "low_mem_headroom"),
                    np.where(d.delta_pred_acc > pm, "high_predictability", "low_predictability"))
    q.to_csv(R / "analysis_D_quadrants.csv"); print(q)
    fig, a = plt.subplots(figsize=(6.5, 5))
    sc = a.scatter(d["delta_pred_acc"], d["h_mem"], c=np.log10(1 + d["mpki_noprefetch"]), s=6, cmap="viridis")
    plt.colorbar(sc, label="log10(1+MPKI)")
    a.axvline(pm, c="k", lw=.5); a.axhline(hm, c="k", lw=.5)
    a.set_xlabel("delta-history predictor accuracy"); a.set_ylabel("H_mem (IPC ideal - IPC no-pf)")
    fig.savefig(F / "D_hmem_vs_predictability.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None, help="force number of clusters (default: best silhouette)")
    a = ap.parse_args()
    F.mkdir(exist_ok=True)
    df = load()
    analysis_A(df)
    df = analysis_E_cluster(df, a.k)
    analysis_E_trees(df)
    analysis_B(df)
    analysis_C(df)
    analysis_D(df)
    for fn in ("window_table_ext.csv", "window_table.csv"):                # write cluster ids back
        t = pd.read_csv(R / fn)
        t["cluster_id"] = df["cluster_id"].to_numpy()
        t.to_csv(R / fn, index=False)


if __name__ == "__main__":
    main()
