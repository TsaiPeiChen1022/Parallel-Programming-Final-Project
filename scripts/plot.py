#!/usr/bin/env python3
"""Turns results/*.csv into figures (figures/*.png) and summary tables (results/summary.md).

Every timing is the median of the timed runs of one configuration.
usage: python scripts/plot.py [results_dir] [figures_dir]
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(FIG, exist_ok=True)

# ---- style: reference palette (light), fixed slot per entity, recessive axes ----
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})

GRAPH_ORDER = ["2d-2e20", "grid-4k", "USA-road-d.USA", "europe_osm", "delaunay_n24", "r4-2e23",
               "er-2e23-d2", "rmat22", "kron_g500-logn21", "soc-LiveJournal1", "in-2004", "uk-2002",
               "cit-Patents", "as-skitter", "citationCiteseer", "amazon0601", "coPapersDBLP", "path-16m"]
SHORT = {"USA-road-d.USA": "road-USA", "europe_osm": "europe-osm", "delaunay_n24": "delaunay",
         "kron_g500-logn21": "kron21", "soc-LiveJournal1": "LiveJournal", "cit-Patents": "patents",
         "citationCiteseer": "citeseer", "coPapersDBLP": "coPapersDBLP", "er-2e23-d2": "er-sparse"}


def short(g):
    return SHORT.get(g, g)


def order_graphs(gs):
    gs = list(dict.fromkeys(gs))
    return [g for g in GRAPH_ORDER if g in gs] + sorted(g for g in gs if g not in GRAPH_ORDER)


def load(exp):
    files = glob.glob(os.path.join(RES, f"*_{exp}.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    bad = df[(df.verified == 0) & ~df.note.astype(str).str.contains("timeout")]
    if len(bad):
        print(f"WARNING {exp}: {len(bad)} unverified rows", bad[["impl", "variant", "graph"]].drop_duplicates().values)
    df["timeout"] = df.note.astype(str).str.contains("timeout")
    df["label"] = df.impl + ":" + df.variant
    return df


def med(df, keys):
    g = df.groupby(keys, as_index=False).agg(time_s=("time_s", "median"), edges=("edges", "first"),
                                             timeout=("timeout", "max"), n=("time_s", "size"))
    g["meps"] = g.edges / g.time_s / 1e6
    return g


def bars(ax, table, series, colors, ylabel, log=False, labels=None):
    """grouped bars: table index = graphs, columns = series"""
    graphs = list(table.index)
    k = len(series)
    width = 0.8 / k
    x = np.arange(len(graphs))
    for i, s in enumerate(series):
        if s not in table:
            continue
        ax.bar(x + (i - (k - 1) / 2) * width, table[s].values, width * 0.9, color=colors[i],
               label=(labels or {}).get(s, s), linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels([short(g) for g in graphs], rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


md = ["# Result summary (median of timed runs)\n"]

# ---------------------------------------------------------------- graph stats
st_path = os.path.join(RES, "graph_stats.csv")
if os.path.exists(st_path):
    st = pd.read_csv(st_path).drop_duplicates("graph").set_index("graph")
    st = st.loc[order_graphs(st.index)]
    md.append("## Graphs\n\n" + st.to_markdown() + "\n")

# ---------------------------------------------------------------- E1 algorithms
ALG = [("uf:default", "Union-find (serial)"), ("bfs:default", "BFS (serial)"),
       ("lp:default", "Label propagation"), ("sv:default", "Shiloach-Vishkin"),
       ("afforest:r2", "Afforest"), ("ecl-cc:baseline", "ECL-CC (original)"),
       ("ecl-opt:dynamic+auto2", "ECL-CC (ours)")]
ALG_COLOR = {k: SLOTS[i] for i, (k, _) in enumerate(ALG)}
df = load("algos")
if df is not None:
    # ECL's own rmat22 / r4-2e23 files: only for the CPU/GPU comparison, kept out of the E1 figures
    ecl = df[df.graph.str.endswith("-ecl")]
    if len(ecl):
        t = ecl[ecl.threads == 8].groupby(["graph", "impl", "variant"]).time_s.median().unstack(["impl", "variant"])
        md.append("## ECL-site versions of rmat22 / r4-2e23 (CPU/GPU comparison), 8 threads: time [ms]\n\n"
                  + (t * 1e3).round(1).to_markdown() + "\n")
    df = df[~df.graph.str.endswith("-ecl")].copy()
    df.loc[df.impl == "ecl-base", "label"] = "ecl-cc:baseline"
    m = med(df, ["graph", "label"])
    t = m.pivot(index="graph", columns="label", values="time_s").loc[order_graphs(m.graph)]
    to = m.pivot(index="graph", columns="label", values="timeout").loc[t.index].fillna(False).astype(bool)
    keys = [k for k, _ in ALG if k in t]
    names = dict(ALG)
    tt = t[keys].copy()
    md.append("## E1 algorithms, 8 threads: time [ms] (`>` = hit the 60 s limit)\n")
    show = tt.copy().map(lambda v: f"{v*1e3:.1f}")
    for k in keys:
        show.loc[to[k], k] = ">60000"
    show.columns = [names[k] for k in keys]
    md.append(show.to_markdown() + "\n")
    base = t["ecl-cc:baseline"]
    sp = pd.DataFrame({names[k]: base / t[k] for k in keys})
    md.append("Speedup over original ECL-CC (8 threads):\n\n" + sp.map(lambda v: f"{v:.2f}").to_markdown() + "\n")
    # throughput chart
    thr = (m.pivot(index="graph", columns="label", values="meps").loc[t.index])
    thr = thr.mask(to)
    fig, ax = plt.subplots(figsize=(13, 4.8))
    bars(ax, thr, keys, [ALG_COLOR[k] for k in keys], "throughput [Medges/s], log", log=True, labels=names)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.set_title("Connected components on all 8 cores (higher is better; missing bar = >60 s)", pad=58, loc="left")
    save(fig, "e1_algorithms_throughput.png")

    # diverging heatmap: speedup over original ECL-CC, graphs grouped by structure
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    GROUPS = [("mesh / road", ["2d-2e20", "grid-4k", "USA-road-d.USA", "europe_osm", "delaunay_n24", "path-16m"]),
              ("random", ["r4-2e23", "er-2e23-d2", "rmat22", "kron_g500-logn21"]),
              ("social / web / citation", ["soc-LiveJournal1", "in-2004", "uk-2002", "cit-Patents", "as-skitter",
                                           "citationCiteseer", "amazon0601", "coPapersDBLP"])]
    cols = ["lp:default", "sv:default", "afforest:r2", "ecl-opt:dynamic+auto2"]
    cnames = ["Label\npropagation", "Shiloach-\nVishkin", "Afforest", "ECL-CC\n(ours)"]
    rows = [g for _, gs in GROUPS for g in gs if g in sp.index]
    val = np.log2(pd.DataFrame({c: base / t[c] for c in cols}).loc[rows].astype(float))
    val = val.mask(to.loc[rows, cols].values)
    cmap = LinearSegmentedColormap.from_list("div", ["#c2521a", "#f4a36f", "#e9e9e9", "#7fb0ea", "#1b5fae"])
    fig, ax = plt.subplots(figsize=(8.4, 10.5))
    ax.imshow(val.values, cmap=cmap, norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=2), aspect="auto")
    for i, g in enumerate(rows):
        for j, c in enumerate(cols):
            v = val.iloc[i, j]
            x = 2 ** v if not np.isnan(v) else 0
            txt = ">60 s" if np.isnan(v) else (f"{x:.3f}x" if x < 0.01 else f"{x:.2f}x")
            dark = (not np.isnan(v)) and (v > 1.35 or v < -2.2)
            ax.text(j, i, txt, ha="center", va="center", fontsize=11, color="#ffffff" if dark else TEXT)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cnames, fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([short(g) for g in rows], fontsize=11)
    ax.grid(False)
    for side in ["left", "bottom", "top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    y = -0.5
    for name, gs in GROUPS:
        k = len([g for g in gs if g in rows])
        if y > -0.5:
            ax.axhline(y, color="#ffffff", linewidth=4)
        ax.text(len(cols) - 0.4, y + k / 2, name, rotation=270, va="center", ha="left", fontsize=11, color=TEXT2)
        y += k
    ax.set_title("Speedup over original ECL-CC, 8 threads\n(blue = faster, orange = slower)", loc="left", fontsize=12, pad=50)
    save(fig, "e1_speedup_heatmap.png")

# ---------------------------------------------------------------- E2 scaling
df = load("scaling")
if df is not None:
    m = med(df, ["graph", "impl", "variant", "device", "threads"])
    graphs = order_graphs(m.graph)
    serial = m[(m.threads == 1) & (m.impl == "ecl-base") & (m.device == "mixed")].set_index("graph").time_s
    cols = 4
    rows = int(np.ceil(len(graphs) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(14, 3.1 * rows), sharex=True, squeeze=False)
    lines = [("ecl-base", "mixed", "ECL-CC, big cores first", SLOTS[0]),
             ("ecl-opt", "mixed", "ours, big cores first", SLOTS[1]),
             ("ecl-base", "little", "ECL-CC, little cores only", SLOTS[2]),
             ("afforest", "mixed", "Afforest, big cores first", SLOTS[6])]
    for ax, g in zip(axs.flat, graphs):
        for impl, dev, lab, c in lines:
            s = m[(m.graph == g) & (m.impl == impl) & (m.device == dev)].sort_values("threads")
            if len(s):
                ax.plot(s.threads, serial[g] / s.time_s, marker="o", markersize=4, color=c, label=lab)
        ax.axvspan(4.5, 8.5, color="#f4f4f4", zorder=0)
        ax.set_title(short(g), fontsize=10, loc="left")
        ax.set_xticks([1, 2, 4, 6, 8])
    for ax in axs.flat[len(graphs):]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("speedup vs ECL-CC 1T")
    for ax in axs[-1]:
        ax.set_xlabel("threads (shaded: little cores added)")
    axs.flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Strong scaling: threads 1-4 run on Zen5 big cores, 5-8 add Zen5c little cores", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "e2_scaling.png")
    t = m[m.impl == "ecl-base"].pivot_table(index="graph", columns=["device", "threads"], values="time_s")
    md.append("## E2 scaling (ECL-CC original), time [ms]\n\n" + (t * 1e3).round(1).loc[order_graphs(t.index)].to_markdown() + "\n")

# ---------------------------------------------------------------- E3 scheduling
df = load("sched")
if df is not None:
    m = med(df, ["graph", "label", "device"])
    SCH = [("ecl-base:default", "original (guided)"), ("ecl-opt:static", "static"),
           ("ecl-opt:dynamic-c64", "dynamic,64"), ("ecl-opt:dynamic-c1024", "dynamic,1024"),
           ("ecl-opt:dynamic-c4096", "dynamic,4096"),
           ("ecl-opt:guided", "guided"), ("ecl-opt:hetero", "hetero-static"),
           ("ecl-opt:static+eb", "static + edge-bal."), ("ecl-opt:dynamic+eb", "dynamic + edge-bal."),
           ("ecl-opt:hetero+eb", "hetero + edge-bal."), ("ecl-opt:guided+auto", "auto, guided"),
           ("ecl-opt:dynamic+auto", "auto v1, dynamic"), ("ecl-opt:hetero+auto", "auto, hetero")]
    names = dict(SCH)
    for dev in ["mixed8", "big4", "little4"]:
        d = m[m.device == dev]
        if not len(d):
            continue
        t = d.pivot(index="graph", columns="label", values="time_s").loc[order_graphs(d.graph)]
        rel = t.div(t["ecl-base:default"], axis=0)
        keys = [k for k, _ in SCH if k in rel]
        md.append(f"## E3 scheduling on {dev}: time relative to original ECL-CC (lower is better)\n\n"
                  + rel[keys].rename(columns=names).round(3).to_markdown() + "\n")
        if dev == "mixed8":
            fig, ax = plt.subplots(figsize=(13, 4.6))
            sel = ["ecl-opt:static", "ecl-opt:hetero", "ecl-opt:guided", "ecl-opt:dynamic-c1024"]
            sel = [k for k in sel if k in rel]
            bars(ax, rel, sel, SLOTS[:len(sel)], "time / original ECL-CC", labels=names)
            ax.axhline(1, color=TEXT2, linewidth=1)
            ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
            ax.set_title("Loop schedule on 4 big + 4 little cores (lower is better)", pad=40, loc="left")
            save(fig, "e3_schedules_mixed8.png")
    # per-thread busy time: imbalance picture for one graph
    tr = df[df.note.str.contains("busy=") & (df.device == "mixed8")].copy()
    if len(tr):
        tr["busy"] = tr.note.str.extract(r"busy=([0-9./]+)")[0].str.split("/").apply(lambda v: [float(x) for x in v])
        pick = [k for k in ["ecl-opt:static", "ecl-opt:hetero", "ecl-opt:dynamic-c1024", "ecl-opt:hetero+eb"] if k in set(tr.label)]
        for g in [x for x in ["USA-road-d.USA", "soc-LiveJournal1", "kron_g500-logn21", "uk-2002"] if x in set(tr.graph)]:
            fig, axs = plt.subplots(1, len(pick), figsize=(3.2 * len(pick), 3.2), sharey=True)
            for ax, k in zip(np.atleast_1d(axs), pick):
                rows = tr[(tr.graph == g) & (tr.label == k)]
                b = np.median(np.array(rows.busy.tolist()), axis=0) * 1e3
                cols = [SLOTS[0] if i % 2 == 0 else SLOTS[1] for i in range(len(b))]
                ax.bar(range(len(b)), b, color=cols, width=0.8, linewidth=0)
                ax.set_title(names.get(k, k), fontsize=10, loc="left")
                ax.set_xticks(range(len(b)))
                ax.set_xticklabels([f"{'B' if i % 2 == 0 else 'L'}{i}" for i in range(len(b))], fontsize=8)
                ax.grid(axis="x", visible=False)
            np.atleast_1d(axs)[0].set_ylabel("main-phase finish time [ms]")
            from matplotlib.patches import Patch
            fig.legend(handles=[Patch(color=SLOTS[0], label="Zen5 big core"), Patch(color=SLOTS[1], label="Zen5c little core")],
                       ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.02))
            fig.suptitle(f"{short(g)}: per-thread finish time (B = Zen5 big core, L = Zen5c little core)",
                         x=0.01, ha="left", fontsize=11)
            fig.tight_layout()
            save(fig, f"e3_thread_busy_{short(g)}.png")

# ---------------------------------------------------------------- E3b ratio sweep
df = load("ratio")
if df is not None:
    m = med(df, ["graph", "variant"])
    m["eb"] = m.variant.str.contains("eb")
    m["ratio"] = m.variant.str.extract(r"-r([0-9.]+)")[0].astype(float)
    graphs = order_graphs(m.graph)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, g in enumerate(graphs[:8]):
        s = m[(m.graph == g) & m.eb].sort_values("ratio")
        r1 = s[s.ratio == 1.0].time_s.values[0]
        ax.plot(s.ratio, s.time_s / r1, marker="o", markersize=4, color=SLOTS[i], label=short(g))
    ax.axvline(5.09 / 3.51, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(5.09 / 3.51 + 0.02, ax.get_ylim()[1], "clock ratio 1.45", color=TEXT2, va="top", fontsize=9)
    ax.set_xlabel("weight of a big core relative to a little core")
    ax.set_ylabel("time / time at ratio 1.0")
    ax.legend(ncol=2, fontsize=8)
    ax.set_title("hetero + edge-balanced static schedule: choosing the big/little weight", loc="left")
    save(fig, "e3b_ratio_sweep.png")
    best = m[m.eb].loc[m[m.eb].groupby("graph").time_s.idxmin()][["graph", "ratio"]]
    md.append("## E3b best big/little weight (hetero+eb)\n\n" + best.to_markdown(index=False) + "\n")

# ---------------------------------------------------------------- E4 ablation
df = load("ablation")
if df is not None:
    m = med(df, ["graph", "label"])
    t = m.pivot(index="graph", columns="label", values="time_s").loc[order_graphs(m.graph)]
    ABL = [("ecl-opt:guided-noskip0", "reimplemented (same as original)"),
           ("ecl-opt:guided", "+ skip init edge"), ("ecl-opt:dynamic", "+ dynamic,1024"),
           ("ecl-opt:dynamic+eb", "+ edge-balanced"), ("ecl-opt:dynamic+s2", "+ sampling"),
           ("ecl-opt:dynamic+eb+s2", "+ edge-bal. + sampling"),
           ("ecl-opt:dynamic+eb+s2u", "+ edge-bal. + undirected sampling"),
           ("ecl-opt:dynamic+eb+s2c", "+ edge-bal. + sampling + compress"),
           ("ecl-opt:dynamic+auto", "auto v1: avg degree"),
           ("ecl-opt:dynamic+auto2", "auto v2: + skew (ours)"), ("afforest:r2", "Afforest")]
    CHART = ["ecl-opt:guided", "ecl-opt:dynamic", "ecl-opt:dynamic+auto", "ecl-opt:dynamic+auto2", "afforest:r2"]
    keys = [k for k, _ in ABL if k in t]
    names = dict(ABL)
    sp = pd.DataFrame({k: t["ecl-base:default"] / t[k] for k in keys})
    fig, ax = plt.subplots(figsize=(17, 4.8))
    ck = [k for k in CHART if k in sp]
    bars(ax, sp, ck, [SLOTS[0], SLOTS[1], SLOTS[2], SLOTS[6], SLOTS[3]][:len(ck)], "speedup over original ECL-CC", labels=names)
    ax.axhline(1, color=TEXT2, linewidth=1)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False)
    ax.set_title("Optimization ablation, 8 threads (higher is better)", pad=36, loc="left")
    save(fig, "e4_ablation.png")
    gm = np.exp(np.log(sp).mean())
    md.append("## E4 ablation: speedup over original ECL-CC (8 threads)\n\n"
              + sp.rename(columns=names).round(2).to_markdown() + "\n\nGeometric mean:\n\n"
              + gm.rename(index=names).round(3).to_frame("geomean").to_markdown() + "\n")
    sk = {}
    for k, col in [("ecl-opt:dynamic+eb+s2", "directed"), ("ecl-opt:dynamic+eb+s2u", "both directions"),
                   ("ecl-opt:dynamic+auto2", "auto v2")]:
        ms = df[df.label == k].copy()
        sk[col] = ms.note.str.extract(r"skip=([0-9.]+)")[0].astype(float).groupby(ms.graph).median()
    sk = pd.DataFrame(sk)
    md.append("Fraction of vertices skipped by sampling (in the largest component after 2 rounds; empty = no sampling):\n\n"
              + sk.loc[order_graphs(sk.index)].round(3).to_markdown() + "\n")

# ---------------------------------------------------------------- E5 reorder
df = load("reorder")
if df is not None:
    df["ro"] = df.variant.str.extract(r"\+ro-(\w+)")[0].fillna("none")
    df["alg"] = df.impl + ":" + df.variant.str.replace(r"\+ro-\w+", "", regex=True)
    m = med(df, ["graph", "alg", "ro"])
    algs = [("ecl-base:default", "ECL-CC (original)"), ("ecl-opt:dynamic+auto2", "ECL-CC (ours)"),
            ("afforest:r2", "Afforest"), ("uf:default", "Union-find (serial)")]
    ros = ["none", "bfs", "degree", "random"]
    graphs = order_graphs(m.graph)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    ros_shown = ["bfs", "degree", "random"]
    for j, (ax, (a, lab)) in enumerate(zip(axs, algs[:3])):
        d = m[m.alg == a].pivot(index="graph", columns="ro", values="time_s").loc[graphs]
        rel = d.div(d["none"], axis=0)
        bars(ax, rel, ros_shown, [SLOTS[0], SLOTS[1], SLOTS[2]], "time / original order" if j == 0 else "",
             labels={"bfs": "BFS order", "degree": "degree-sorted (high first)", "random": "random"})
        ax.axhline(1, color=TEXT2, linewidth=1)
        ax.set_title(lab, loc="left")
    axs[1].legend(loc="upper right", frameon=False)
    fig.suptitle("Effect of vertex ordering, 8 threads (lower is better; 1 = original order)", x=0.01, ha="left")
    save(fig, "e5_reorder.png")
    t = m.pivot_table(index=["graph", "alg"], columns="ro", values="time_s")
    md.append("## E5 vertex ordering: time [ms]\n\n" + (t[ros] * 1e3).round(1).to_markdown() + "\n")

# ---------------------------------------------------------------- E6 params
df = load("params")
if df is not None:
    h = df[df.variant.str.contains(r"-h\d+")].copy()
    if len(h):
        h["heavy"] = h.variant.str.extract(r"-h(\d+)")[0].astype(int)
        m = med(h, ["graph", "heavy"])
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for i, g in enumerate(order_graphs(m.graph)):
            s = m[m.graph == g].sort_values("heavy")
            ax.plot(s.heavy, s.time_s / s.time_s.min(), marker="o", markersize=4, color=SLOTS[i % 8], label=short(g))
        ax.set_xscale("log", base=2)
        ax.set_xlabel("heavy-vertex threshold (degree)")
        ax.set_ylabel("time / best")
        ax.legend(ncol=2, fontsize=8)
        ax.set_title("Edge-balanced: threshold for splitting high-degree vertices", loc="left")
        save(fig, "e6_heavy_threshold.png")
    s = df[df.variant.str.contains(r"\+s\d+$") | (df.impl == "afforest")].copy()
    if len(s):
        s["k"] = np.where(s.impl == "afforest", s.variant.str.extract(r"r(\d+)")[0], s.variant.str.extract(r"\+s(\d+)")[0]).astype(int)
        m = med(s, ["graph", "impl", "k"])
        t = m.pivot_table(index="graph", columns=["impl", "k"], values="time_s")
        md.append("## E6 sampling rounds k: time [ms]\n\n" + (t * 1e3).round(1).loc[order_graphs(t.index)].to_markdown() + "\n")

# ---------------------------------------------------------------- E7 huge pages + hardware counters
E7_ALGS = [("ecl-base", "ECL-CC (original)", SLOTS[0]), ("ecl-opt", "ours", SLOTS[1]), ("afforest", "Afforest", SLOTS[6])]
df = load("hp")
if df is not None:
    df["hp"] = df.variant.str.endswith("+hp")
    m = df.groupby(["graph", "impl", "hp"]).agg(time_s=("time_s", "median"), edges=("edges", "first")).reset_index()
    t = m.pivot_table(index=["graph"], columns=["impl", "hp"], values="time_s")
    t = t.loc[order_graphs(t.index)]
    sp = pd.DataFrame({a: t[(a, False)] / t[(a, True)] for a, _, _ in E7_ALGS if (a, True) in t})
    edges = m.groupby("graph").edges.first()
    perf = None
    pp = os.path.join(RES, "cpu_perf.csv")
    if os.path.exists(pp):
        perf = pd.read_csv(pp)
        perf["count"] = pd.to_numeric(perf["count"], errors="coerce")
        perf["little"] = perf.cpu % 2 == 1
    def counters(sel):  # per run, summed over the 8 CPUs; index graph, columns (impl, event)
        q = perf[sel].groupby(["graph", "impl", "event"]).agg(count=("count", "sum"), runs=("runs", "first")).reset_index()
        q["per_run"] = q["count"] / q.runs
        return q.pivot_table(index="graph", columns=["impl", "event"], values="per_run")
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    bars(axes[0], sp, [a for a, _, _ in E7_ALGS], [c for _, _, c in E7_ALGS], "time 4 KB pages / time 2 MB pages",
         labels={a: l for a, l, _ in E7_ALGS})
    axes[0].axhline(1, color=TEXT2, linewidth=1)
    axes[0].set_ylim(0.9, max(1.1, sp.values.max() * 1.05))
    axes[0].set_title("Speedup from transparent huge pages (8 threads, median of 10 runs)", loc="left", pad=30)
    axes[0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    if perf is not None:
        c4 = counters((perf.reorder == "none") & (perf.hp == 0)).loc[order_graphs(sp.index)]
        ch = counters((perf.reorder == "none") & (perf.hp == 1)).loc[order_graphs(sp.index)]
        ev = "ls_l1_d_tlb_miss.all_l2_miss"
        tl = pd.DataFrame({"4 KB": c4[("ecl-opt", ev)] / edges, "2 MB": ch[("ecl-opt", ev)] / edges}).loc[sp.index]
        bars(axes[1], tl, ["4 KB", "2 MB"], [SLOTS[1], SLOTS[2]], "L2 DTLB misses per edge (ours)",
             labels={"4 KB": "4 KB pages", "2 MB": "2 MB huge pages"})
        axes[1].set_title("Why: page walks per edge drop (ours)", loc="left", pad=30)
        axes[1].legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    save(fig, "e7_hugepages.png")
    md.append("## E7 huge pages: time [ms] (median of 10 runs) and speedup 4 KB / 2 MB\n\n"
              + pd.concat([(t * 1e3).round(1), sp.round(3).add_prefix("speedup ")], axis=1).to_markdown() + "\n")
    md.append("Geomean speedup from huge pages: " + ", ".join(
        f"{a} {np.exp(np.log(sp[a]).mean()):.3f}" for a, _, _ in E7_ALGS if a in sp) + "\n")
    if perf is not None:
        names = {"instructions": "instr/edge", "ls_dmnd_fills_from_sys.all": "L1D demand fills/edge",
                 "ls_dmnd_fills_from_sys.dram_io_all": "DRAM demand fills/edge",
                 "ls_l1_d_tlb_miss.all_l2_miss": "L2 DTLB misses/edge"}
        fig, axes = plt.subplots(2, 2, figsize=(16, 8.4))
        panels = [("instructions", axes[0, 0]), ("IPC", axes[0, 1]),
                  ("ls_dmnd_fills_from_sys.dram_io_all", axes[1, 0]), ("ls_l1_d_tlb_miss.all_l2_miss", axes[1, 1])]
        for evn, ax in panels:
            if evn == "IPC":
                tab = pd.DataFrame({a: c4[(a, "instructions")] / c4[(a, "cycles")] for a, _, _ in E7_ALGS})
                yl = "instructions per cycle"
            else:
                tab = pd.DataFrame({a: c4[(a, evn)] / edges.loc[c4.index] for a, _, _ in E7_ALGS})
                yl = names[evn]
            bars(ax, tab, [a for a, _, _ in E7_ALGS], [c for _, _, c in E7_ALGS], yl, log=evn != "IPC",
                 labels={a: l for a, l, _ in E7_ALGS})
            ax.set_title(yl + " (4 KB pages, 8 threads)", loc="left")
        axes[0, 0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=10)
        fig.tight_layout()
        save(fig, "e7_counters.png")
        rows = []
        for g in c4.index:
            for a, l, _ in E7_ALGS:
                r = {"graph": g, "alg": a, "time_ms": t.loc[g, (a, False)] * 1e3}
                for e, n in names.items():
                    r[n] = c4.loc[g, (a, e)] / edges[g]
                r["IPC"] = c4.loc[g, (a, "instructions")] / c4.loc[g, (a, "cycles")]
                r["L2 DTLB misses/edge (2 MB)"] = ch.loc[g, (a, "ls_l1_d_tlb_miss.all_l2_miss")] / edges[g]
                rows.append(r)
        md.append("## E7 hardware counters per edge (4 KB pages unless noted; summed over 8 CPUs, per run)\n\n"
                  + pd.DataFrame(rows).round(4).to_markdown(index=False) + "\n")
        # big vs little IPC (same thread placement as all experiments: CPUs 0,2,4,6 big; 1,3,5,7 little)
        q = perf[(perf.reorder == "none") & (perf.hp == 0) & perf.event.isin(["cycles", "instructions"])]
        q = q.groupby(["graph", "impl", "little", "event"])["count"].sum().unstack("event")
        q["IPC"] = q.instructions / q.cycles
        ipc = q.IPC.unstack("little").rename(columns={False: "IPC big", True: "IPC little"})
        ipc["little/big"] = ipc["IPC little"] / ipc["IPC big"]
        md.append("## E7 IPC on big (Zen5) vs little (Zen5c) cores\n\n" + ipc.round(3).to_markdown() + "\n")
        # vertex order: counters with the original vs. reordered IDs (4 KB pages)
        ro = perf[(perf.hp == 0) & perf.graph.isin(perf[perf.reorder != "none"].graph.unique())]
        q = ro.groupby(["graph", "reorder", "impl", "event"]).agg(c=("count", "sum"), r=("runs", "first")).reset_index()
        q["per_edge"] = q.c / q.r / q.graph.map(edges)
        q = q.pivot_table(index=["graph", "impl"], columns=["event", "reorder"], values="per_edge")
        md.append("## E7 vertex order vs. counters per edge (4 KB pages)\n\n" + q.round(4).to_markdown() + "\n")

# ---------------------------------------------------------------- E8 init reads only the first neighbor
df = load("init1")
if df is not None:
    m = med(df, ["graph", "label"])
    t = m.pivot_table(index="graph", columns="label", values="time_s")
    t = t.loc[order_graphs(t.index)]
    base = t["ecl-base:default"]
    series = [("ecl-opt:dynamic+auto2", "ours (auto v2)", SLOTS[1]),
              ("ecl-opt:dynamic+auto2+i1", "ours + init-first (final)", SLOTS[2]),
              ("afforest:r2", "Afforest", SLOTS[6])]
    sp = pd.DataFrame({k: base / t[k] for k, _, _ in series})
    fig, ax = plt.subplots(figsize=(15, 4.8))
    bars(ax, sp, [k for k, _, _ in series], [c for _, _, c in series], "speedup over original ECL-CC",
         labels={k: l for k, l, _ in series})
    ax.axhline(1, color=TEXT2, linewidth=1)
    ax.set_title("E8: init reads only the first neighbor (same batch, 8 threads, median of 5)", loc="left", pad=30)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    save(fig, "e8_init_first.png")
    gm = lambda x: float(np.exp(np.log(x).mean()))
    init = df.assign(init_ms=df.note.str.extract(r"phases=([\d.]+)/")[0].astype(float) * 1e3)
    init = init[init.impl == "ecl-opt"].groupby(["graph", "variant"]).init_ms.median().unstack()
    out = (t * 1e3).round(2)
    out["init phase ours [ms]"] = init["dynamic+auto2"].round(2)
    out["init phase +i1 [ms]"] = init["dynamic+auto2+i1"].round(2)
    out["+i1 / ours"] = (t["ecl-opt:dynamic+auto2"] / t["ecl-opt:dynamic+auto2+i1"]).round(3)
    md.append("## E8 init-first, 8 threads: time [ms]\n\n" + out.to_markdown() + "\n")
    md.append("Geomean speedup over original: " + ", ".join(f"{l} {gm(sp[k]):.3f}" for k, l, _ in series)
              + f"; +i1 vs ours {gm(t['ecl-opt:dynamic+auto2'] / t['ecl-opt:dynamic+auto2+i1']):.3f}\n")

# ---------------------------------------------------------------- E9 auto rules on unseen graphs
df = load("newg")
st9_path = os.path.join(RES, "graph_stats_e9.csv")
if df is not None and os.path.exists(st9_path):
    st9 = pd.read_csv(st9_path).drop_duplicates("graph").set_index("graph")
    st9["skew"] = st9.max_deg / st9.avg_deg
    m = med(df, ["graph", "label"])
    t = m.pivot_table(index="graph", columns="label", values="time_s")
    NOS, DIR, BOTH = "ecl-opt:dynamic", "ecl-opt:dynamic+eb+s2", "ecl-opt:dynamic+eb+s2u"
    AUTO, FINAL = "ecl-opt:dynamic+auto2", "ecl-opt:dynamic+auto2+i1"
    names = {NOS: "no sampling", DIR: "directed", BOTH: "both directions"}
    def choice(g):  # what --auto picks (same rule as src/ecl_opt.cpp)
        r = st9.loc[g]
        return NOS if r.avg_deg < 4 else (BOTH if r.max_deg >= 16 * r.avg_deg else DIR)
    gs = sorted(t.index, key=lambda g: (st9.loc[g].avg_deg >= 4, st9.loc[g, "skew"]))
    rows = []
    for g in gs:
        opts = t.loc[g, [NOS, DIR, BOTH]]
        best = opts.idxmin(); pick = choice(g)
        rows.append({"graph": g, "avg deg": round(st9.loc[g].avg_deg, 2), "max deg": int(st9.loc[g].max_deg),
                     "skew": round(st9.loc[g, "skew"], 1),
                     **{f"{names[k]} [ms]": round(opts[k] * 1e3, 2) for k in (NOS, DIR, BOTH)},
                     "auto picks": names[pick], "fastest": names[best],
                     "auto / fastest": round(t.loc[g, AUTO] / opts.min(), 3),
                     "picked / fastest": round(opts[pick] / opts.min(), 3),
                     "directed / both": round(opts[DIR] / opts[BOTH], 3),
                     "final speedup vs original": round(t.loc[g, "ecl-base:default"] / t.loc[g, FINAL], 2),
                     "Afforest speedup vs original": round(t.loc[g, "ecl-base:default"] / t.loc[g, "afforest:r2"], 2)})
    tab = pd.DataFrame(rows).set_index("graph")
    gm = lambda x: float(np.exp(np.log(x).mean()))
    md.append("## E9 auto rules on 11 unseen graphs (8 threads, median of 2x9 runs)\n\n" + tab.to_markdown() + "\n")
    md.append(f"auto picked the fastest option on {(tab['auto picks'] == tab['fastest']).sum()}/{len(tab)} graphs; "
              f"geomean picked/fastest {gm(tab['picked / fastest']):.3f}, worst {tab['picked / fastest'].max():.3f}. "
              f"Final version geomean speedup over original {gm(tab['final speedup vs original']):.3f}, "
              f"Afforest {gm(tab['Afforest speedup vs original']):.3f}.\n")
    # figure: left = skew vs directed/both (design set + unseen), right = speedups on the unseen graphs
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ab = load("ablation")
    if ab is not None and os.path.exists(st_path):
        st0 = pd.read_csv(st_path).drop_duplicates("graph").set_index("graph")
        ta = med(ab, ["graph", "label"]).pivot_table(index="graph", columns="label", values="time_s")
        tr = [g for g in ta.index if g in st0.index and st0.loc[g].avg_deg >= 4]
        x0 = [st0.loc[g].max_deg / st0.loc[g].avg_deg for g in tr]
        y0 = [ta.loc[g, DIR] / ta.loc[g, BOTH] for g in tr]
        a1.scatter(x0, y0, s=60, facecolors="none", edgecolors=TEXT2, linewidths=1.5, label="design set (E4, used to pick 16)")
    dense = [g for g in gs if st9.loc[g].avg_deg >= 4]
    x1 = [st9.loc[g, "skew"] for g in dense]; y1 = [tab.loc[g, "directed / both"] for g in dense]
    a1.scatter(x1, y1, s=70, color=SLOTS[1], edgecolors="white", linewidths=1.5, zorder=3, label="unseen graphs (E9)")
    for g, x, y in zip(dense, x1, y1):
        a1.annotate(short(g), (x, y), xytext=(5, 4), textcoords="offset points", fontsize=9, color=TEXT)
    a1.axvline(16, color=SLOTS[6], linewidth=1.5, linestyle="--")
    a1.axhline(1, color=TEXT2, linewidth=1)
    a1.set_xscale("log")
    a1.set_xlabel("degree skew = max degree / avg degree (log)")
    a1.set_ylabel("time directed / time both directions\n(>1: sampling both directions is faster)")
    a1.set_title("Sampling direction vs degree skew (avg degree >= 4)", loc="left")
    a1.legend(loc="lower right", fontsize=9)
    a1.annotate("threshold 16", (16, 1), xytext=(6, -14), textcoords="offset points", color=SLOTS[6], fontsize=9)
    sp = pd.DataFrame({k: t["ecl-base:default"] / t[k] for k in (FINAL, "afforest:r2")}).loc[gs]
    bars(a2, sp, [FINAL, "afforest:r2"], [SLOTS[2], SLOTS[6]], "speedup over original ECL-CC",
         labels={FINAL: "ours, final version", "afforest:r2": "Afforest"})
    a2.axhline(1, color=TEXT2, linewidth=1)
    a2.set_title("Unseen graphs: speedup over original ECL-CC (8 threads, median of 18 runs)", loc="left", pad=24)
    a2.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    save(fig, "e9_unseen_graphs.png")

open(os.path.join(RES, "summary.md"), "w").write("\n".join(md))
print("wrote", os.path.join(RES, "summary.md"))
