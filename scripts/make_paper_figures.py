"""Extra paper figures: pipeline overview, per-benchmark miss rates by policy,
set-sampling error vs k, headroom vs LLC size. Run after run_synthetic."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

C = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# 1. pipeline diagram ------------------------------------------------------
f, a = plt.subplots(figsize=(10, 3.6))
a.set_xlim(0, 10); a.set_ylim(0, 4); a.axis("off")


def box(x, y, w, h, txt, col):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=col, ec="#333", lw=.8))
    a.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8)


def arr(x0, y0, x1, y1):
    a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1, color="#333"))


box(0.1, 1.6, 1.5, 0.9, "ChampSim traces\n+ LLC access dumps", "#e8eef4")
box(2.2, 2.7, 2.0, 0.9, "A: stream reader\n(demand only, line=addr>>6)", "#dbe8f2")
box(4.6, 2.7, 2.2, 0.9, "Cache sim, 1 pass/policy\nLRU | SRRIP | OPT\n(set-sampled, 1/2/4 MB)", "#dbe8f2")
box(2.2, 0.4, 2.0, 0.9, "B: trace reader\n(per-PC deltas)", "#f6e3dc")
box(4.6, 0.4, 2.2, 0.9, "Features, reuse (Fenwick,\nSHARDS), delta predictors", "#f6e3dc")
box(4.6, 1.55, 2.2, 0.9, "ChampSim runs:\nno-prefetch, ideal memory", "#f6e3dc")
box(7.2, 1.55, 1.3, 0.9, "assemble.py\njoin on window", "#e5efe8")
box(8.75, 1.55, 1.15, 0.9, "Analyses\nA-E", "#e5efe8")
arr(1.6, 2.2, 2.2, 3.1); arr(1.6, 1.9, 2.2, 0.9); arr(1.6, 2.0, 4.6, 2.0)
arr(4.2, 3.15, 4.6, 3.15); arr(4.2, 0.85, 4.6, 0.85)
arr(6.8, 3.1, 7.2, 2.2); arr(6.8, 0.9, 7.2, 1.8); arr(6.8, 2.0, 7.2, 2.0); arr(8.5, 2.0, 8.75, 2.0)
a.text(5.7, 3.75, "windows slice statistics AFTER one continuous run", ha="center", fontsize=8,
       style="italic", color="#2a6f97")
f.tight_layout(); f.savefig("figures/P0_pipeline.png", dpi=170); plt.close(f)

t = pd.read_csv("results/window_table_ext.csv")

# 2. miss rate by policy -----------------------------------------------------
g = t.groupby("benchmark")[["llc_acc_2mb", "miss_lru_2mb", "miss_srrip_2mb", "miss_opt_2mb"]].sum()
mr = g[["miss_lru_2mb", "miss_srrip_2mb", "miss_opt_2mb"]].div(g["llc_acc_2mb"], axis=0)
mr = mr.sort_values("miss_opt_2mb")
f, a = plt.subplots(figsize=(9, 3.4))
x = np.arange(len(mr)); w = 0.27
for i, (c, lab) in enumerate(zip(mr.columns, ["LRU", "SRRIP", "OPT (Belady)"])):
    a.bar(x + (i - 1) * w, mr[c], w, color=C[i % len(C)], label=lab)
a.set_xticks(x, mr.index, rotation=20); a.set_ylabel("LLC miss rate (2 MB-equiv.)")
a.set_ylim(0, 1.18); a.legend(frameon=False, ncol=3, loc="upper left"); f.tight_layout()
f.savefig("figures/P1_missrate_by_policy.png", dpi=170); plt.close(f)

# 3. sampling validation ------------------------------------------------------
v = pd.read_csv("results/sampling_validation.csv")
v["abs"] = v.err_pp.abs()
s = v.groupby(["trace", "k"])["abs"].max().unstack(0)
f, a = plt.subplots(figsize=(5.2, 3.4))
for i, c in enumerate(s.columns):
    a.plot(s.index, s[c], "o-", color=C[i % len(C)], label=c)
a.axhline(2.0, ls=":", c="k"); a.text(s.index.min(), 2.3, "2 pp threshold", fontsize=8)
a.set_xscale("log", base=2); a.set_xlabel("sampled sets k (of 64)"); a.set_ylabel("max |error| (pp)")
a.legend(frameon=False, fontsize=8); f.tight_layout()
f.savefig("figures/P2_sampling_error.png", dpi=170); plt.close(f)

# 4. headroom vs size -----------------------------------------------------------
f, a = plt.subplots(figsize=(7, 3.4))
sizes = ["1mb", "2mb", "4mb"]
med = t.groupby("benchmark")[[f"h_repl_{s}" for s in sizes]].median()
for i, (bm, r) in enumerate(med.iterrows()):
    a.plot([1, 2, 4], r.values, "o-", color=plt.cm.tab10(i), label=bm)
a.set_xscale("log", base=2); a.set_xticks([1, 2, 4], ["1 MB", "2 MB", "4 MB"])
a.set_ylabel("median H_repl"); a.legend(frameon=False, fontsize=7, ncol=2)
f.tight_layout(); f.savefig("figures/P3_hrepl_vs_size.png", dpi=170); plt.close(f)
print("ok")
