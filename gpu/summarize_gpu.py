#!/usr/bin/env python3
"""Summarise results/gpu_*.csv (COLLAB_GPU.md format) into median tables (markdown).

usage: python3 gpu/summarize_gpu.py [results_dir] > results/gpu_summary.md
"""
import csv
import glob
import os
import statistics
import sys
from collections import defaultdict

GRAPHS = ["2d-2e20.sym", "USA-road-d.USA", "europe_osm", "delaunay_n24", "r4-2e23.sym", "rmat22.sym",
          "kron_g500-logn21", "soc-LiveJournal1", "in-2004", "uk-2002", "cit-Patents", "as-skitter"]

# CPU 8-thread medians (ms) reported by the CPU session: original ECL-CC OpenMP / CPU-optimised / Afforest
# (r4-2e23 / rmat22: CPU rerun on the ECL-site .egr files, same md5 as the GPU side; cpu_algos.csv names *-ecl)
CPU_MS = {
    "USA-road-d.USA": (80.5, 82.4, 76.5), "europe_osm": (123.6, 110.0, 143.4), "delaunay_n24": (63.1, 51.3, 49.8),
    "r4-2e23.sym": (59.0, 31.6, 23.8), "rmat22.sym": (32.7, 24.2, 26.1), "kron_g500-logn21": (34.5, 12.6, 15.3),
    "soc-LiveJournal1": (34.2, 17.8, 17.0), "in-2004": (6.0, 5.3, 3.9), "uk-2002": (101.7, 90.6, 72.3),
    "cit-Patents": (24.7, 27.6, 29.6), "as-skitter": (8.4, 4.3, 3.0), "2d-2e20.sym": (2.7, 1.1, 1.3),
}


def note_field(note, key):
    for part in note.split(";"):
        if part.startswith(key + "="):
            return float(part.split("=", 1)[1])
    return None


def load(path):
    d = defaultdict(lambda: {"t": [], "x": [], "h2d": [], "d2h": [], "ok": True, "edges": 0, "ncc": None, "note": ""})
    with open(path) as f:
        for r in csv.DictReader(f):
            k = (r["variant"], r["graph"])
            e = d[k]
            e["edges"] = int(r["edges"])
            if r["time_s"] == "":
                e["note"] = r["note"]
                continue
            e["t"].append(float(r["time_s"]))
            e["x"].append(float(r["transfer_s"]))
            h = note_field(r["note"], "h2d")
            if h is not None:
                e["h2d"].append(h)
                e["d2h"].append(note_field(r["note"], "d2h"))
            e["ok"] &= r["verified"] == "1"
            e["ncc"] = r["ncc"]
    return d


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def main():
    rdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
    data = {}
    for p in sorted(glob.glob(os.path.join(rdir, "gpu_*.csv"))):
        name = os.path.basename(p)[:-4]
        data[name] = load(p)

    out = []
    base = data.get("gpu_baseline", {})
    samp = data.get("gpu_sample", {})
    pin = data.get("gpu_transfer", {})
    out.append("## GPU (RTX 5090) vs CPU (Ryzen AI 7 350, 8 threads): median ms\n")
    out.append("| graph | edges | ncc | GPU ECL-CC | GPU sample2-dir | GPU sample2-both | best GPU speedup | H2D pageable | H2D pinned | transfer share (pageable) | CPU ECL-CC | CPU best | GPU-best vs CPU-best (kernel only) | GPU end-to-end (pinned H2D+best+D2H) vs CPU best |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in GRAPHS:
        b = base.get(("baseline", g))
        if not b or not b["t"]:
            out.append(f"| {g} | | | missing | | | | | | | | | | |")
            continue
        tb = med(b["t"]) * 1e3
        sd = samp.get(("sample2-dir", g))
        sb = samp.get(("sample2-both", g))
        td = med(sd["t"]) * 1e3 if sd and sd["t"] else float("nan")
        tbo = med(sb["t"]) * 1e3 if sb and sb["t"] else float("nan")
        best = min(x for x in (tb, td, tbo) if x == x)
        h2d = med(b["h2d"]) * 1e3
        p = pin.get(("baseline-pinned", g))
        h2dp = med(p["h2d"]) * 1e3 if p and p["h2d"] else float("nan")
        xfer = med(b["x"]) * 1e3
        share = xfer / (xfer + tb) * 100
        d2h = med(b["d2h"]) * 1e3
        h2d_best = h2dp if h2dp == h2dp else h2d
        e2e = h2d_best + best + d2h
        cpu = CPU_MS.get(g, (float("nan"),) * 3)
        cpubest = min(cpu)
        ok = all(e["ok"] for e in (b, sd, sb) if e)
        flag = "" if ok else " (VERIFY FAIL)"
        out.append(f"| {g}{flag} | {b['edges']:,} | {b['ncc']} | {tb:.3f} | {td:.3f} | {tbo:.3f} | {tb / best:.2f}x | {h2d:.2f} | {h2dp:.2f} | {share:.0f}% | {cpu[0]:.1f} | {cpubest:.1f} | {cpubest / best:.1f}x | {e2e:.1f} ms -> {cpubest / e2e:.2f}x |")

    th = data.get("gpu_thresh")
    if th:
        variants = []
        for (v, g) in th:
            if v not in variants:
                variants.append(v)
        out.append("\n## Threshold / block-size sweep (median ms; baseline config = tl16-th352-b256)\n")
        out.append("| variant | " + " | ".join(GRAPHS) + " |")
        out.append("|---|" + "---|" * len(GRAPHS))
        for v in variants:
            cells = []
            for g in GRAPHS:
                e = th.get((v, g))
                cells.append(f"{med(e['t']) * 1e3:.3f}" + ("" if e["ok"] else "!") if e and e["t"] else "")
            out.append(f"| {v} | " + " | ".join(cells) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
