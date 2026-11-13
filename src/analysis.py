"""Analyses A to E on the assembled window table.

Statistics rules: medians/percentiles for skewed quantities; bootstrap over
BENCHMARKS (not windows); never average H_repl over all windows -- report
unweighted, miss-weighted and MPKI-filtered shares.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from . import config

CLUSTER_FEATURES = ["delta_entropy", "stride_regularity", "log_reuse_p50", "log_reuse_p90",
                    "log_working_set", "log_mpki", "h_repl", "capture_imp", "delta_pred_eff"]
TREE_FEATURES = ["delta_entropy", "stride_regularity", "log_reuse_p50", "log_reuse_p90",
                 "log_working_set", "log_mpki", "cold_share", "global_delta_entropy"]
COLORS = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#b5838d"]


def prepare(t):
    t = t.copy()
    for c in ("reuse_p50", "reuse_p90", "working_set", "mpki"):
        t[f"log_{c}"] = np.log10(1 + t[c].fillna(t[c].median()))
    t["capture_imp"] = t["capture"].fillna(1.0).clip(-1, 2)   # no headroom => nothing left
    t["delta_pred_eff"] = t["delta_pred_eff"].fillna(0.0)
    t["delta_pred_acc0"] = t["delta_pred_acc"].fillna(0.0)    # no attempts => 0 (Sec. 11)
    return t


# ---------------------------------------------------------------- A
def analysis_A(t, out, fig):
    feats = ["delta_entropy", "stride_regularity", "log_reuse_p50", "log_working_set",
             "log_mpki", "delta_pred_eff"]
    med = t.groupby("category")[feats].median()
    med.to_csv(f"{out}/analysis_A_category_medians.csv")
    cats = sorted(t["category"].unique())
    f, ax = plt.subplots(2, 3, figsize=(11, 6))
    for a, c in zip(ax.ravel(), feats):
        a.boxplot([t.loc[t.category == k, c].dropna() for k in cats], showfliers=False)
        a.set_xticks(range(1, len(cats) + 1), cats, rotation=30, fontsize=8)
        a.set_title(c, fontsize=9)
    f.tight_layout()
    f.savefig(f"{fig}/A_feature_distributions.png", dpi=150)
    plt.close(f)
    return med


# ---------------------------------------------------------------- E (clusters first; B uses them)
def analysis_E_clusters(t, out, fig, k=None, seeds=5):
    X = StandardScaler().fit_transform(t[CLUSTER_FEATURES].fillna(0).values)
    sil = {}
    for kk in range(2, 9):
        lab = KMeans(kk, n_init=10, random_state=0).fit_predict(X)
        sil[kk] = silhouette_score(X, lab)
    best = k or max(sil, key=sil.get)
    labs = [KMeans(best, n_init=10, random_state=s).fit_predict(X) for s in range(seeds)]
    aris = [adjusted_rand_score(labs[0], l) for l in labs[1:]]
    t = t.assign(cluster=labs[0])
    prof = t.groupby("cluster")[CLUSTER_FEATURES + ["h_mem_rel"]].median()
    prof["n_windows"] = t.groupby("cluster").size()
    prof.to_csv(f"{out}/analysis_E_cluster_profiles.csv")
    pd.DataFrame({"k": list(sil), "silhouette": list(sil.values())}).to_csv(
        f"{out}/analysis_E_silhouette.csv", index=False)
    with open(f"{out}/analysis_E_stability.txt", "w") as fh:
        fh.write(f"k={best} seed-stability ARI mean={np.mean(aris):.3f} min={np.min(aris):.3f}\n")
    P = PCA(2, random_state=0).fit(X)
    Z = P.transform(X)
    f, a = plt.subplots(figsize=(6, 4.5))
    for c in range(best):
        m = labs[0] == c
        a.scatter(Z[m, 0], Z[m, 1], s=8, alpha=.6, color=COLORS[c % 8], label=f"cluster {c}")
    a.set_xlabel(f"PC1 ({P.explained_variance_ratio_[0]:.0%})")
    a.set_ylabel(f"PC2 ({P.explained_variance_ratio_[1]:.0%})")
    a.legend(fontsize=7, frameon=False)
    f.tight_layout()
    f.savefig(f"{fig}/E_pca_clusters.png", dpi=150)
    plt.close(f)
    return t, best, sil, aris


# ---------------------------------------------------------------- B
def analysis_B(t, out, fig, show=None):
    rows = []
    for (bm, tr), g in t.sort_values("window_id").groupby(["benchmark", "trace_id"]):
        c = g["cluster"].values
        rows.append(dict(benchmark=bm, trace_id=tr, windows=len(c),
                         regime_change_rate=float(np.mean(c[1:] != c[:-1])) if len(c) > 1 else 0,
                         distinct_clusters=len(set(c))))
    rc = pd.DataFrame(rows)
    rc.to_csv(f"{out}/analysis_B_regime_change.csv", index=False)
    show = show or list(rc.sort_values("regime_change_rate", ascending=False)["benchmark"]
                        .drop_duplicates()[:4])
    f, ax = plt.subplots(len(show), 1, figsize=(8, 1.9 * len(show)), sharex=True)
    ax = np.atleast_1d(ax)
    for a, bm in zip(ax, show):
        g = t[(t.benchmark == bm)].sort_values("window_id")
        g = g[g.trace_id == g.trace_id.iloc[0]]
        a.plot(g.window_id, g.h_repl, color=COLORS[0], label="H_repl (2MB)")
        a.plot(g.window_id, g.stride_regularity, color=COLORS[1], label="stride regularity")
        a2 = a.twinx()
        a2.step(g.window_id, g.cluster, where="mid", color="gray", alpha=.5)
        a2.set_yticks([])
        a.set_title(bm, fontsize=9, loc="left")
    ax[0].legend(fontsize=7, frameon=False, ncol=2)
    ax[-1].set_xlabel("window")
    f.tight_layout()
    f.savefig(f"{fig}/B_phase_timeseries.png", dpi=150)
    plt.close(f)
    return rc


# ---------------------------------------------------------------- C
def analysis_C(t, out, fig):
    rows = []
    for tag in config.LLC_SIZES:
        h = t[f"h_repl_{tag}"]
        w = t[f"miss_srrip_{tag}"]
        mp = t[f"mpki_srrip_{tag}"] >= config.MPKI_FILTER
        for thr in (0.1, 0.2, 0.3):
            rows.append(dict(size=tag, threshold=thr,
                             share_unweighted=float((h > thr).mean()),
                             share_miss_weighted=float((w * (h > thr)).sum() / w.sum()),
                             share_mpki_ge1=float((h[mp] > thr).mean()) if mp.any() else np.nan))
    sh = pd.DataFrame(rows)
    sh.to_csv(f"{out}/analysis_C_shares.csv", index=False)
    b = config.BASE_SIZE
    hl = t[(t[f"h_repl_{b}"] > 0.2) & (t[f"capture_{b}"] < 0.5) & (t[f"mpki_srrip_{b}"] >= 1)]
    hl[["benchmark", "trace_id", "window_id", f"h_repl_{b}", f"capture_{b}", f"mpki_srrip_{b}"]] \
        .to_csv(f"{out}/analysis_C_high_headroom_low_capture.csv", index=False)
    f, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, tag in enumerate(config.LLC_SIZES):
        v = t[f"h_repl_{tag}"].dropna().sort_values()
        ax[0].plot(v.values, np.linspace(0, 1, len(v)), color=COLORS[i], label=tag.upper())
    ax[0].set_xlabel("H_repl"); ax[0].set_ylabel("CDF over windows"); ax[0].legend(frameon=False)
    cats = sorted(t.category.unique())
    for i, c in enumerate(cats):
        g = t[t.category == c]
        ax[1].scatter(g[f"h_repl_{b}"], g[f"capture_{b}"].clip(-1, 1.2), s=9, alpha=.6,
                      color=COLORS[i], label=c)
    ax[1].axvline(0.2, ls=":", c="k"); ax[1].axhline(0.5, ls=":", c="k")
    ax[1].set_xlabel("H_repl (2MB)"); ax[1].set_ylabel("capture (2MB), clipped to [-1, 1.2]")
    ax[1].legend(fontsize=7, frameon=False)
    f.tight_layout()
    f.savefig(f"{fig}/C_hrepl_capture.png", dpi=150)
    plt.close(f)
    return sh, hl


# ---------------------------------------------------------------- D
def bench_bootstrap_spearman(t, x, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    bms = t["benchmark"].unique()
    groups = {b: t[t.benchmark == b] for b in bms}
    rho = spearmanr(t[x], t[y], nan_policy="omit").statistic
    boots = []
    for _ in range(B):
        pick = rng.choice(bms, len(bms), replace=True)
        s = pd.concat([groups[b] for b in pick])
        boots.append(spearmanr(s[x], s[y], nan_policy="omit").statistic)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return rho, lo, hi


def analysis_D(t, out, fig):
    rho, lo, hi = bench_bootstrap_spearman(t, "h_mem_rel", "delta_pred_eff")
    pd.DataFrame([dict(x="h_mem_rel", y="delta_pred_eff", rho=rho, ci_lo=lo, ci_hi=hi)]) \
        .to_csv(f"{out}/analysis_D_spearman.csv", index=False)
    mh, mp = t["h_mem_rel"].median(), t["delta_pred_eff"].median()
    q = pd.crosstab(pd.Series(np.where(t.h_mem_rel > mh, "high H_mem", "low H_mem"), name="memory_headroom"),
                    pd.Series(np.where(t.delta_pred_eff > mp, "high", "low"), name="predictability"))
    q.to_csv(f"{out}/analysis_D_quadrants.csv")
    f, a = plt.subplots(figsize=(6, 4.5))
    for i, c in enumerate(sorted(t.category.unique())):
        g = t[t.category == c]
        a.scatter(g.delta_pred_eff, g.h_mem_rel, s=9, alpha=.6, color=COLORS[i], label=c)
    a.axvline(mp, ls=":", c="k"); a.axhline(mh, ls=":", c="k")
    a.set_xlabel("effective predictability (delta-history)")
    a.set_ylabel("relative memory headroom H_mem / IPC")
    a.set_title(f"Spearman rho={rho:.2f} [{lo:.2f}, {hi:.2f}] (benchmark bootstrap)", fontsize=9)
    a.legend(fontsize=7, frameon=False)
    f.tight_layout()
    f.savefig(f"{fig}/D_hmem_vs_predictability.png", dpi=150)
    plt.close(f)
    return (rho, lo, hi), q


# ---------------------------------------------------------------- E (trees)
def analysis_E_trees(t, out, fig, depth=3):
    dev = t[t.split == "dev"]
    res, rules = [], []
    for target in ("h_repl", "h_mem_rel"):
        thr = dev[target].median()                           # dev-only threshold
        y = lambda d: (d[target] > thr).astype(int)
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=10, random_state=0)
        clf.fit(dev[TREE_FEATURES].fillna(0), y(dev))
        maj = int(y(dev).mean() >= 0.5)
        rules.append(f"== target {target} > {thr:.3f} ==\n" +
                     export_text(clf, feature_names=TREE_FEATURES))
        for split in ("dev", "val", "heldout"):
            d = t[t.split == split]
            if len(d) == 0:
                continue
            acc = (clf.predict(d[TREE_FEATURES].fillna(0)) == y(d)).mean()
            base = (y(d) == maj).mean()
            res.append(dict(target=target, split=split, n=len(d), tree_acc=acc,
                            majority_acc=base))
    r = pd.DataFrame(res)
    r.to_csv(f"{out}/analysis_E_tree_accuracy.csv", index=False)
    with open(f"{out}/analysis_E_tree_rules.txt", "w") as fh:
        fh.write("\n".join(rules))
    return r


def main(table, out="results", fig="figures", k=None):
    os.makedirs(out, exist_ok=True); os.makedirs(fig, exist_ok=True)
    t = prepare(pd.read_csv(table))
    analysis_A(t, out, fig)
    t, best, sil, aris = analysis_E_clusters(t, out, fig, k)
    analysis_B(t, out, fig)
    analysis_C(t, out, fig)
    if "h_mem_rel" in t:
        analysis_D(t, out, fig)
    analysis_E_trees(t, out, fig)
    t.to_csv(f"{out}/window_table_clustered.csv", index=False)
    from .assemble import OFFICIAL                     # official schema now incl. cluster
    t[[c for c in OFFICIAL if c in t.columns]].to_csv(f"{out}/window_table.csv", index=False)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results/window_table_ext.csv")
    ap.add_argument("--k", type=int, default=None)
    a = ap.parse_args()
    main(a.table, k=a.k)
