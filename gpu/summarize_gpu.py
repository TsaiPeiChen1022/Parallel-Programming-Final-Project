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

# CPU 8-thread medians (ms): original ECL-CC OpenMP / CPU-optimised / Afforest.
# CPU final version (--init-first): medians of origin/main results/cpu_init1.csv
#   (ecl-base/default, ecl-opt/dynamic+auto2+i1, afforest/r2; CPU main a679742).
# r4-2e23 / rmat22: cpu_init1.csv only has the CPU side's own generated graphs of those names,
#   so these two keep the ECL-graph reruns from the auto v2 version (cpu_algos.csv *-ecl).
CPU_MS = {
    "2d-2e20.sym": (2.67, 1.05, 1.27), "USA-road-d.USA": (81.32, 69.99, 76.49), "europe_osm": (120.92, 105.06, 143.48),
    "delaunay_n24": (59.58, 47.93, 48.96), "kron_g500-logn21": (33.53, 9.91, 15.05),
    "soc-LiveJournal1": (42.03, 17.36, 17.04), "in-2004": (6.10, 4.46, 3.94), "uk-2002": (101.76, 77.24, 73.10),
    "cit-Patents": (24.22, 17.74, 27.82), "as-skitter": (7.58, 4.08, 3.10),
    "r4-2e23.sym": (60.9, 33.3, 25.3), "rmat22.sym": (31.9, 23.4, 26.5),  # auto v2, ECL graphs
}

# E9/G1 out-of-sample graphs, ordered by CPU throughput; same three CPU versions, medians of the 18 runs
# in origin/main results/cpu_newg.csv (8 threads). Predictions were pre-registered in GPU_NOTES §5.
NEWG = ["roadNet-CA", "web-Google", "coAuthorsDBLP", "wiki-Talk", "rajat31", "rgg_n_2_23_s0", "cage15",
        "audikw_1", "com-Orkut", "coPapersCiteseer", "hollywood-2009"]
CPU_NEWG_MS = {
    "roadNet-CA": (4.72, 5.48, 4.98), "web-Google": (4.98, 4.03, 3.99), "coAuthorsDBLP": (1.12, 0.70, 0.98),
    "wiki-Talk": (6.23, 2.98, 2.97), "rajat31": (4.01, 11.62, 6.14), "rgg_n_2_23_s0": (41.91, 35.24, 26.20),
    "cage15": (19.11, 23.92, 29.82), "audikw_1": (12.63, 16.91, 31.74), "com-Orkut": (39.96, 16.90, 15.79),
    "coPapersCiteseer": (7.25, 2.00, 1.92), "hollywood-2009": (21.82, 6.14, 6.89),
}
# predicted winner (full CSR, half CSR stored), written before the GPU runs
PRED = {g: ("GPU", "GPU") for g in NEWG[:8]}
PRED.update({g: ("CPU", "CPU") for g in NEWG[8:]})


def note_field(note, key):
    for part in note.split(";"):
        if part.startswith(key + "="):
            return float(part.split("=", 1)[1])
    return None


def load(path):
    d = defaultdict(lambda: {"t": [], "x": [], "h2d": [], "d2h": [], "lb": [], "lb1": [], "lbt": 0, "ok": True, "edges": 0, "ncc": None, "note": ""})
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
            lbv = note_field(r["note"], "lo_build")
            if lbv is not None:
                e["lb"].append(lbv)
                e["lb1"].append(note_field(r["note"], "lo_build_1t"))
                e["lbt"] = int(note_field(r["note"], "lo_build_threads"))
            h = note_field(r["note"], "h2d")
            if h is not None:
                e["h2d"].append(h)
                e["d2h"].append(note_field(r["note"], "d2h"))
            e["ok"] &= r["verified"] == "1"
            e["ncc"] = r["ncc"]
    return d


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def half_table(out, half, graphs, cpu_ms):
    """Full vs half CSR table; returns per-graph numbers for further use."""
    rows = {}
    out.append("| graph | H2D full | H2D half | half/full | best kernel full | kernel half | kernel half-sample2-dir | host build (T threads) | build 1 thread | E2E full | E2E half (a) | E2E half+build (b) | vs CPU best: full | (a) | (b) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in graphs:
        f = half.get(("full-pinned", g)); h = half.get(("half", g)); hs = half.get(("half-sample2-dir", g))
        sd = half.get(("full-sample2-dir-pinned", g)); sb = half.get(("full-sample2-both-pinned", g))
        if not (f and h and hs and sd and sb and f["t"] and h["t"]):
            continue
        hf, hh = med(f["h2d"]) * 1e3, med(h["h2d"]) * 1e3
        ks = {"ecl-cc": med(f["t"]) * 1e3, "sample2-dir": med(sd["t"]) * 1e3, "sample2-both": med(sb["t"]) * 1e3}
        kname = min(ks, key=ks.get)
        kf = ks[kname]
        kh0, khs = med(h["t"]) * 1e3, med(hs["t"]) * 1e3
        kh = min(kh0, khs)
        lb, lb1, lbt = med(h["lb"]) * 1e3, med(h["lb1"]) * 1e3, h["lbt"]
        ef = hf + kf + med(f["d2h"]) * 1e3
        ea = hh + kh + med(h["d2h"]) * 1e3
        eb = ea + lb
        c = min(cpu_ms.get(g, (float("nan"),)))
        ok = all(e["ok"] for e in (f, h, hs, sd, sb))
        out.append(f"| {g}{'' if ok else ' (VERIFY FAIL)'} | {hf:.2f} | {hh:.2f} | {hh / hf:.2f} | {kf:.3f} | {kh0:.3f} | {khs:.3f} | {lb:.1f} (T={lbt}) | {lb1:.1f} | {ef:.2f} | {ea:.2f} | {eb:.1f} | {c / ef:.2f}x | {c / ea:.2f}x | {c / eb:.2f}x |")
        rows[g] = dict(cpu=c, ef=ef, ea=ea, eb=eb, kf=kf, kname=kname, ks=ks, edges=f["edges"], ok=ok)
    return rows


def main():
    rdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
    data = {}
    for p in sorted(glob.glob(os.path.join(rdir, "gpu_*.csv"))):
        name = os.path.basename(p)[:-4]
        with open(p) as f:
            if "variant" not in f.readline().split(","):
                continue  # not a results CSV (e.g. gpu_graphs_manifest.csv)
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
    half = data.get("gpu_half")
    if half:
        out.append("\n## Half CSR (lower triangle only; same job for full and half rows; median ms)\n")
        out.append("E2E = pinned H2D + best kernel + D2H. (a) half CSR already stored; (b) half CSR built on the host from the full CSR before H2D (build_threads from the note; this cluster allows 2 CPUs per GPU job).\n")
        half_table(out, half, GRAPHS, CPU_MS)
    newg = data.get("gpu_newg")
    if newg:
        out.append("\n## Out-of-sample graphs (E9/G1; one job; median ms; same columns as the half-CSR table)\n")
        rows = half_table(out, newg, NEWG, CPU_NEWG_MS)
        out.append("\n### Pre-registered predictions vs measured winner (end-to-end)\n")
        out.append("| graph | edges | CPU best ms | CPU Gedges/s | kernel share of full E2E | best full-CSR kernel | predicted full | measured full | predicted half (a) | measured half (a) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        hit = [0, 0]
        for g in NEWG:
            r = rows.get(g)
            if not r:
                continue
            c, ef, ea, kf, kname = r["cpu"], r["ef"], r["ea"], r["kf"], r["kname"]
            mf, ma = ("GPU" if c / ef > 1 else "CPU"), ("GPU" if c / ea > 1 else "CPU")
            pf, pa = PRED[g]
            hit[0] += mf == pf
            hit[1] += ma == pa
            mark = lambda m, p, e: f"{m} ({c / e:.2f}x)" + ("" if m == p else " MISS")
            out.append(f"| {g} | {r['edges']:,} | {c:.2f} | {r['edges'] / c / 1e6:.2f} | {kf / ef * 100:.0f}% | {kname} | {pf} | {mark(mf, pf, ef)} | {pa} | {mark(ma, pa, ea)} |")
        out.append(f"\nPredictions right: full CSR {hit[0]}/{len(rows)}, half CSR stored {hit[1]}/{len(rows)}.")
    zc = data.get("gpu_zc")
    if zc:
        out.append("\n## Zero-copy (G2): nlist in mapped host memory, read by the kernels over PCIe (one job; median ms)\n")
        out.append("E2E = H2D (pinned: nindex+nlist; zero-copy: nindex only, 0 for zc-idx) + best kernel + D2H. Kernel time of zero-copy variants includes reading the edges over PCIe; GPU L2 flushed before each zero-copy run.\n")
        out.append("| graph | E2E pinned full | E2E pinned half (a) | zc kernel (ecl-cc / dir / both) | zc-idx kernel | zc H2D (nindex) | E2E zc full | zc-half kernel (plain / dir) | E2E zc half | zc full / pinned full | zc half / pinned half | best of all vs CPU best |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        cpu_all = dict(CPU_MS, **CPU_NEWG_MS)
        for g in GRAPHS + NEWG:
            ent = {v: zc.get((v, g)) for v in ("full-pinned", "full-sample2-dir-pinned", "full-sample2-both-pinned", "half", "half-sample2-dir",
                                                "zc", "zc-sample2-dir", "zc-sample2-both", "zc-idx", "zc-half", "zc-half-sample2-dir")}
            if not all(e and e["t"] for e in ent.values()):
                continue
            m = lambda v, key="t": med(ent[v][key]) * 1e3
            d2h = m("full-pinned", "d2h")
            ef = m("full-pinned", "h2d") + min(m(v) for v in ("full-pinned", "full-sample2-dir-pinned", "full-sample2-both-pinned")) + d2h
            ea = m("half", "h2d") + min(m("half"), m("half-sample2-dir")) + m("half", "d2h")
            kz = [m("zc"), m("zc-sample2-dir"), m("zc-sample2-both")]
            ezf = m("zc", "h2d") + min(kz) + m("zc", "d2h")
            ezi = m("zc-idx", "h2d") + m("zc-idx") + m("zc-idx", "d2h")
            khz = [m("zc-half"), m("zc-half-sample2-dir")]
            ezh = m("zc-half", "h2d") + min(khz) + m("zc-half", "d2h")
            c = min(cpu_all.get(g, (float("nan"),)))
            best = min(ef, ea, ezf, ezi, ezh)
            ok = all(e["ok"] for e in ent.values())
            out.append(f"| {g}{'' if ok else ' (VERIFY FAIL)'} | {ef:.2f} | {ea:.2f} | {kz[0]:.2f} / {kz[1]:.2f} / {kz[2]:.2f} | {m('zc-idx'):.2f} (E2E {ezi:.2f}) | {m('zc', 'h2d'):.2f} | {ezf:.2f} | {khz[0]:.2f} / {khz[1]:.2f} | {ezh:.2f} | {ezf / ef:.2f} | {ezh / ea:.2f} | {c / best:.2f}x |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
