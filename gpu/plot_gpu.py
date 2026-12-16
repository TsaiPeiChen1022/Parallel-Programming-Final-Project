#!/usr/bin/env python3
"""GPU figures from results/gpu_*.csv (medians of the 5 timed runs).

usage: python3 gpu/plot_gpu.py [results_dir] [figures_dir]
  figures/gpu_kernel.png          kernel time: ECL-CC vs. sampled variants (k=2, directed / both directions)
  figures/gpu_time_breakdown.png  share of GPU end-to-end time: pinned H2D, best kernel, D2H
  figures/gpu_thresholds.png      degree-threshold / block-size sweep, time relative to the default
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(FIG, exist_ok=True)

# same reference palette and axis style as the CPU side's scripts/plot.py
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight",
})

GRAPHS = ["2d-2e20.sym", "USA-road-d.USA", "europe_osm", "delaunay_n24", "r4-2e23.sym", "rmat22.sym",
          "kron_g500-logn21", "soc-LiveJournal1", "in-2004", "uk-2002", "cit-Patents", "as-skitter"]
SHORT = {"2d-2e20.sym": "2d-2e20", "USA-road-d.USA": "road-USA", "europe_osm": "europe-osm",
         "delaunay_n24": "delaunay", "r4-2e23.sym": "r4-2e23", "rmat22.sym": "rmat22",
         "kron_g500-logn21": "kron21", "soc-LiveJournal1": "LiveJournal", "cit-Patents": "patents"}
short = lambda g: SHORT.get(g, g)


def load(name):
    df = pd.read_csv(os.path.join(RES, f"gpu_{name}.csv"))
    assert (df.verified == 1).all(), f"unverified rows in gpu_{name}.csv"
    return df


def note(df, key):
    return df.note.str.extract(key + r"=([0-9.eE+-]+)")[0].astype(float)


def med(df):
    return df.groupby(["variant", "graph"]).time_s.median().unstack(0) * 1000  # ms


# ---- 1. kernel time: baseline vs. sampling --------------------------------------------------
k = pd.concat([med(load("baseline")), med(load("sample"))], axis=1).loc[GRAPHS]
series = [("baseline", "ECL-CC (original)", SLOTS[0]), ("sample2-dir", "sampling k=2, directed", SLOTS[1]),
          ("sample2-both", "sampling k=2, both directions", SLOTS[2])]
fig, ax = plt.subplots(figsize=(13, 4.6))
x, w = np.arange(len(GRAPHS)), 0.27
for i, (col, lab, c) in enumerate(series):
    ax.bar(x + (i - 1) * w, k[col], w, color=c, label=lab, edgecolor="white", linewidth=1)
ax.set_yscale("log")
ax.set_xticks(x, [short(g) for g in GRAPHS], rotation=30, ha="right")
ax.set_ylabel("kernel time [ms] (log)")
ax.set_title("RTX 5090: kernel time (init + compute + flatten), median of 5", loc="left", pad=28)
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
best = k[["baseline", "sample2-dir", "sample2-both"]].min(axis=1)
for xi, g in enumerate(GRAPHS):
    ax.text(xi, k.loc[g].max() * 1.12, f"{k.loc[g, 'baseline'] / best[g]:.1f}×", ha="center", fontsize=9, color=TEXT2)
ax.text(1.0, -0.32, "number above each group: original / best variant", transform=ax.transAxes, ha="right",
        fontsize=9, color=TEXT2)
fig.savefig(os.path.join(FIG, "gpu_kernel.png"))
plt.close(fig)

# ---- 2. end-to-end breakdown: pinned H2D + best kernel + D2H ----------------------------------
# same definition as gpu/summarize_gpu.py: pinned H2D (gpu_transfer.csv) + best kernel + D2H (gpu_baseline.csv)
def xfer(df, key):
    df = df.copy()
    df[key] = note(df, key) * 1000
    return df.groupby("graph")[key].median().loc[GRAPHS]
parts = pd.DataFrame({"H2D (pinned)": xfer(load("transfer"), "h2d"), "kernel (best variant)": best,
                      "D2H": xfer(load("baseline"), "d2h")})
share = parts.div(parts.sum(axis=1), axis=0) * 100
order = share["kernel (best variant)"].sort_values(ascending=False).index[::-1]
fig, ax = plt.subplots(figsize=(10, 5.2))
left = np.zeros(len(order))
for (col, c) in zip(parts.columns, [SLOTS[0], SLOTS[1], SLOTS[6]]):
    v = share.loc[order, col].values
    ax.barh(np.arange(len(order)), v, left=left, color=c, label=col, edgecolor="white", linewidth=2, height=0.7)
    left += v
for i, g in enumerate(order):
    ax.text(101, i, f"{parts.loc[g].sum():.1f} ms, transfer {100 - share.loc[g, 'kernel (best variant)']:.0f}%",
            va="center", fontsize=9, color=TEXT2)
ax.set_yticks(np.arange(len(order)), [short(g) for g in order])
ax.set_xlim(0, 100)
ax.set_xlabel("share of GPU end-to-end time [%]")
ax.grid(axis="y", visible=False)
ax.set_title("Transfers dominate: share of pinned H2D + kernel + D2H", loc="left", pad=28)
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
fig.savefig(os.path.join(FIG, "gpu_time_breakdown.png"))
plt.close(fig)

# ---- 3. threshold / block-size sweep (no sampling) -------------------------------------------
th = med(load("thresh")).loc[GRAPHS]
DEFAULT = "tl16-th352-b256"
cols = ["tl4-th352-b256", "tl8-th352-b256", "tl32-th352-b256", "tl64-th352-b256",
        "tl16-th64-b256", "tl16-th128-b256", "tl16-th1024-b256", "tl16-th4096-b256", "tl16-thinf-b256",
        "tl16-th352-b128", "tl16-th352-b512", "tl16-th352-b1024"]
cols = [c for c in cols if c in th.columns]
rel = th[cols].div(th[DEFAULT], axis=0)
def changed(c):  # each column changes one parameter of the default
    tl, thr, blk = c.split("-")
    if tl != "tl16":
        return "T_LOW\n" + tl[2:]
    if thr != "th352":
        return "T_HIGH\n" + thr[2:].replace("inf", "∞")
    return "block\n" + blk[1:]
names = [changed(c) for c in cols]
cmap = LinearSegmentedColormap.from_list("div", [SLOTS[0], "#f2f2f2", SLOTS[7]])
fig, ax = plt.subplots(figsize=(14, 6.2))
im = ax.imshow(rel.values, cmap=cmap, norm=TwoSlopeNorm(vcenter=1.0, vmin=0.5, vmax=2.0), aspect="auto")
for i in range(rel.shape[0]):
    for j in range(rel.shape[1]):
        v = rel.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if v > 1.7 or v < 0.6 else TEXT)
ax.set_xticks(np.arange(len(cols)), names, fontsize=9.5)
ax.set_yticks(np.arange(len(GRAPHS)), [short(g) for g in GRAPHS])
ax.grid(False)
ax.set_title(f"Kernel time relative to the original thresholds (T_LOW=16, T_HIGH=352, block=256); no sampling",
             loc="left", pad=12)
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("time / default (<1 faster)")
fig.savefig(os.path.join(FIG, "gpu_thresholds.png"))
plt.close(fig)
print("wrote", ", ".join(f"{FIG}/{f}" for f in ["gpu_kernel.png", "gpu_time_breakdown.png", "gpu_thresholds.png"]))
