#!/bin/bash
# G2 zero-copy: pinned references and zero-copy variants in ONE job, 12 original + 11 new graphs.
# Usage: srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_zc.sh orig   # 12 original graphs
#        srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_zc.sh newg   # 11 out-of-sample graphs
# (two jobs because all 23 graphs x 11 variants exceed the ~5 min GPU job limit; each set is one job)
# Zero-copy (-Z): nlist in cudaHostAllocMapped memory, read by the kernels over PCIe (no nlist H2D);
# -Zi also maps nindex. The GPU L2 is flushed before every timed zero-copy run.
cd "$(dirname "$0")/.."
B=gpu/bin/ecl_cc_bench
case "$1" in
  orig) G="2d-2e20.sym USA-road-d.USA europe_osm delaunay_n24 r4-2e23.sym rmat22.sym kron_g500-logn21 soc-LiveJournal1
in-2004 uk-2002 cit-Patents as-skitter" ;;
  newg) G="roadNet-CA web-Google coAuthorsDBLP wiki-Talk rajat31 rgg_n_2_23_s0 cage15 audikw_1 com-Orkut coPapersCiteseer
hollywood-2009" ;;
  *) echo "usage: $0 orig|newg"; exit 1 ;;
esac
v() { gpu/run_gpu.sh $B gpu_zc "$@" -- $G; }
v full-pinned -p
v full-sample2-dir-pinned -p -k 2 -m dir
v full-sample2-both-pinned -p -k 2 -m both
v half -H -T 2
v half-sample2-dir -H -T 2 -k 2 -m dir
v zc -Z
v zc-sample2-dir -Z -k 2 -m dir
v zc-sample2-both -Z -k 2 -m both
v zc-idx -Zi
v zc-half -Z -H -T 2
v zc-half-sample2-dir -Z -H -T 2 -k 2 -m dir
