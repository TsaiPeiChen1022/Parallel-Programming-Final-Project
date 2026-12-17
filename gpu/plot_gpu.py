#!/usr/bin/env python3
"""GPU figures from results/gpu_*.csv (medians of the 5 timed runs).

usage: python3 gpu/plot_gpu.py [results_dir] [figures_dir]
  figures/gpu_kernel.png          kernel time: ECL-CC vs. sampled variants (k=2, directed / both directions)
  figures/gpu_time_breakdown.png  share of GPU end-to-end time: pinned H2D, best kernel, D2H
  figures/gpu_thresholds.png      degree-threshold / block-size sweep, time relative to the default
  figures/gpu_half.png            full vs. half CSR (lower triangle only): E2E breakdown and speedup over the CPU
  figures/gpu_newg.png            break-even check: measured E2E speedup vs. CPU throughput, 12 original + 11 new graphs
  figures/gpu_zc.png              zero-copy vs. pinned: E2E speedup over the CPU for all 23 graphs
"""
import os
import sys

import matplotlib
import matplotlib.ticker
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
# ---- 4. half CSR: transfer only the lower-triangle edges ---------------------------------------
# same definitions as gpu/summarize_gpu.py: E2E = pinned H2D + best kernel + D2H, all from gpu_half.csv
# (full and half rows come from the same job); CPU best = min of the CPU_MS triple there.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_gpu import CPU_MS  # noqa: E402
hd = load("half")
hd = hd.assign(h2d=note(hd, "h2d") * 1000, d2h=note(hd, "d2h") * 1000, lb=note(hd, "lo_build") * 1000,
               t=hd.time_s * 1000)
hm = hd.groupby(["variant", "graph"])[["t", "h2d", "d2h", "lb"]].median()
def hv(v, col):
    return hm.loc[v][col].reindex(GRAPHS)
full = pd.DataFrame({"H2D (pinned)": hv("full-pinned", "h2d"),
                     "kernel (best variant)": pd.concat([hv(v, "t") for v in ["full-pinned", "full-sample2-dir-pinned",
                                                                          "full-sample2-both-pinned"]], axis=1).min(axis=1),
                     "D2H": hv("full-pinned", "d2h")})
half = pd.DataFrame({"H2D (pinned)": hv("half", "h2d"),
                     "kernel (best variant)": pd.concat([hv("half", "t"), hv("half-sample2-dir", "t")], axis=1).min(axis=1),
                     "D2H": hv("half", "d2h")})
ef, ea = full.sum(axis=1), half.sum(axis=1)
eb = ea + hv("half", "lb")
cpu = pd.Series({g: min(CPU_MS[g]) for g in GRAPHS})
sp = pd.DataFrame({"full CSR": cpu / ef, "half CSR, stored (a)": cpu / ea, "half CSR, built on the fly (b)": cpu / eb})
order = sp["half CSR, stored (a)"].sort_values().index
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.4), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
y = np.arange(len(order))
for off, df, tag in [(0.19, full, "full"), (-0.19, half, "half")]:
    left = np.zeros(len(order))
    for col, c in zip(df.columns, [SLOTS[0], SLOTS[1], SLOTS[6]]):
        v = (df.loc[order, col] / ef.loc[order] * 100).values
        ax1.barh(y + off, v, left=left, color=c, height=0.36, edgecolor="white", linewidth=1.5,
                 label=col if tag == "full" else None)
        left += v
    for i, g in enumerate(order):
        tot = df.loc[g].sum()
        txt = f"{tag} {tot:.1f} ms" + ("" if tag == "full" else f" ({(tot / ef[g] - 1) * 100:+.0f}%)")
        ax1.text(left[i] + 1, i + off, txt, va="center", fontsize=8.5, color=TEXT2)
ax1.set_yticks(y, [short(g) for g in order])
ax1.set_xlim(0, 135)
ax1.set_xticks([0, 25, 50, 75, 100])
ax1.set_xlabel("GPU end-to-end time, % of full CSR (upper bar: full, lower bar: half)")
ax1.grid(axis="y", visible=False)
ax1.set_title("Half CSR halves H2D", loc="left", pad=28)
ax1.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
for i, (col, c) in enumerate(zip(sp.columns, [SLOTS[0], SLOTS[2], SLOTS[7]])):
    ax2.barh(y + (1 - i) * 0.27, sp.loc[order, col], 0.27, color=c, label=col, edgecolor="white", linewidth=1)
ax2.set_xscale("log")
ax2.axvline(1, color=TEXT2, linewidth=1)
ax2.set_xlim(0.05, 10)
ax2.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
ax2.set_xlabel("CPU best time / GPU end-to-end time (log; >1: GPU faster)")
ax2.grid(axis="y", visible=False)
ax2.set_title("Speedup over the CPU (8 threads, final version)", loc="left", pad=28)
ax2.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9.5)
fig.savefig(os.path.join(FIG, "gpu_half.png"))
plt.close(fig)
print(pd.concat([full.sum(axis=1).rename("E2E full"), ea.rename("E2E half"), eb.rename("E2E half+build"), sp], axis=1).round(2).to_string())

# ---- 5. out-of-sample break-even check (E9/G1) --------------------------------------------------
# numbers come straight from summarize_gpu.half_table (same definitions as gpu_summary.md)
from summarize_gpu import load as sload, half_table, NEWG, CPU_NEWG_MS, PRED  # noqa: E402
pts = {}
for csvname, graphs, cpums in [("half", GRAPHS, CPU_MS), ("newg", NEWG, CPU_NEWG_MS)]:
    rows = half_table([], sload(os.path.join(RES, f"gpu_{csvname}.csv")), graphs, cpums)
    assert all(r["ok"] for r in rows.values()), f"unverified rows in gpu_{csvname}.csv"
    pts[csvname] = rows
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
for ax, key, line, title, pi in [(axs[0], "ef", 7.0, "Full CSR: predicted break-even ~7 G edges/s", 0),
                                 (axs[1], "ea", 13.5, "Half CSR stored: predicted break-even ~13-14 G edges/s", 1)]:
    ax.axhline(1, color=TEXT2, linewidth=1)
    ax.axvline(line, color=SLOTS[7], linewidth=1.2, linestyle="--")
    ax.text(line * 1.04, 0.27, f"{line:g} G edges/s", color=SLOTS[7], fontsize=9)
    lab_pts = []
    for csvname, mk, lab in [("half", "o", "12 original graphs (rule derived here)"), ("newg", "s", "11 new graphs (predicted beforehand)")]:
        for g, r in pts[csvname].items():
            x, y = r["edges"] / r["cpu"] / 1e6, r["cpu"] / r[key]
            miss = csvname == "newg" and (y > 1) != (PRED[g][pi] == "GPU")
            c = SLOTS[7] if miss else (SLOTS[0] if csvname == "half" else SLOTS[2])
            ax.scatter(x, y, s=60, marker=mk, color=c if csvname == "newg" else "white", edgecolors=c, linewidths=1.6,
                       zorder=3, label=lab if g == next(iter(pts[csvname])) else None)
            if csvname == "newg" or g in ("USA-road-d.USA", "kron_g500-logn21"):  # label the new graphs; originals are in gpu_half.png
                lab_pts.append((x, y, short(g) + (" (miss)" if miss else ""), miss, csvname == "newg"))
    # alternate label sides along y so neighbouring labels do not overlap
    # hand-placed labels where the alternation still collides (half-CSR panel, middle cluster)
    manual = {(1, "rgg_n_2_23_s0"): (-8, 7, "right"), (1, "wiki-Talk"): (-8, -13, "right"),
              (1, "coAuthorsDBLP"): (8, -13, "left"), (1, "cage15"): (8, 6, "left")}
    for i, (x, y, t, miss, new) in enumerate(sorted(lab_pts, key=lambda p: p[1])):
        right = i % 2 == 0
        dx, dy, ha = manual.get((pi, t), (7 if right else -7, -3, "left" if right else "right"))
        ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=8.5, color=SLOTS[7] if miss else (TEXT if new else TEXT2))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 30)
    ax.set_ylim(0.25, 8)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.set_yticks([0.3, 0.5, 1, 2, 5], ["0.3", "0.5", "1", "2", "5"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("CPU best throughput [G edges/s] (8 threads, final version)")
    ax.set_title(title, loc="left", pad=28)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9.5)
axs[0].set_ylabel("CPU best time / GPU end-to-end time (>1: GPU faster)")
fig.savefig(os.path.join(FIG, "gpu_newg.png"))
plt.close(fig)

# ---- 6. zero-copy vs. pinned (G2) -------------------------------------------------------------
# same definitions as the zero-copy section of gpu/summarize_gpu.py; all rows from gpu_zc.csv
zd = load("zc")
zd = zd.assign(h2d=note(zd, "h2d") * 1000, d2h=note(zd, "d2h") * 1000, t=zd.time_s * 1000)
zm = zd.groupby(["variant", "graph"])[["t", "h2d", "d2h"]].median()
ALLG = GRAPHS + NEWG
def zv(v, col):
    return zm.loc[v][col].reindex(ALLG)
def e2e(vs, base):
    return zv(base, "h2d") + pd.concat([zv(v, "t") for v in vs], axis=1).min(axis=1) + zv(base, "d2h")
cpu_all = pd.Series({g: min(dict(CPU_MS, **CPU_NEWG_MS)[g]) for g in ALLG})
zsp = pd.DataFrame({
    "pinned, full CSR": cpu_all / e2e(["full-pinned", "full-sample2-dir-pinned", "full-sample2-both-pinned"], "full-pinned"),
    "zero-copy, full CSR (+ sampling)": cpu_all / e2e(["zc", "zc-sample2-dir", "zc-sample2-both"], "zc"),
    "pinned, half CSR stored": cpu_all / e2e(["half", "half-sample2-dir"], "half")})
order = (zsp.iloc[:, 1] / zsp.iloc[:, 0]).sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(10, 7.6))
y = np.arange(len(order))
# dot plot (log x: bars would have no meaningful baseline); grey segment = change from pinned to zero-copy
ax.hlines(y, zsp.loc[order].iloc[:, 0], zsp.loc[order].iloc[:, 1], color="#c8c8c8", linewidth=2.5, zorder=1)
for col, c, mk in zip(zsp.columns, [SLOTS[0], SLOTS[1], SLOTS[2]], ["o", "D", "s"]):
    ax.scatter(zsp.loc[order, col], y, s=70, marker=mk, color=c, edgecolors="white", linewidths=1.2, label=col, zorder=3)
ax.set_yticks(y, [short(g) + (" *" if g in NEWG else "") for g in order])
ax.invert_yaxis()
ax.set_xscale("log")
ax.axvline(1, color=TEXT2, linewidth=1)
ax.set_xlim(0.25, 8)
ax.set_xticks([0.3, 0.5, 1, 2, 5], ["0.3", "0.5", "1", "2", "5"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("CPU best time / GPU end-to-end time (log; >1: GPU faster)   * = new graph (E9)")
ax.grid(axis="y", alpha=0.35)
ax.set_title("Zero-copy + sampling skips the giant component's edges (top: zero-copy helps most)", loc="left", pad=28)
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
fig.savefig(os.path.join(FIG, "gpu_zc.png"))
plt.close(fig)

print("wrote", ", ".join(f"{FIG}/{f}" for f in ["gpu_kernel.png", "gpu_time_breakdown.png", "gpu_thresholds.png", "gpu_half.png", "gpu_newg.png", "gpu_zc.png"]))
