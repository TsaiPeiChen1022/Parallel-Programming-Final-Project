#!/usr/bin/env bash
# 10-minute TA demo. Run from the repo root on the head node:
#   srun -p mixed -w nova-c05 -N1 -n1 -c8 --exclusive -t 10 scripts/demo.sh
# Shows: correctness checking, original vs. optimized ECL-CC vs. Afforest, the effect of the
# loop schedule on big/little cores, and the structure-dependent behaviour.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
G="${GRAPH_DIR:-/tmp/${USER}_cc/graphs}"
B="$ROOT/bin/ccbench"
export OMP_PROC_BIND=close OMP_NUM_THREADS=8
fmt() { awk -F, 'NR>1 && $9==3 {printf "  %-9s %-26s %-18s %8.2f ms  ncc=%-8s verified=%s\n", $3, $4, $5, $10*1000, $12, $13}'; }

echo "== node: $(hostname), $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "== 1) original vs. ours vs. Afforest on three graph structures (8 threads, last of 3 runs)"
for g in USA-road-d.USA soc-LiveJournal1 kron_g500-logn21; do
  OMP_PLACES="{0},{2},{4},{6},{1},{3},{5},{7}" "$B" --header -r 3 \
    --cfg "-a ecl-base" --cfg "-a ecl-opt --auto --sched dynamic --init-first" --cfg "-a afforest" "$G/$g.egr" 2>/dev/null | fmt
done

echo "== 2) loop schedule on 4 big + 4 little cores (road-USA): per-thread finish time [ms]"
OMP_PLACES="{0},{1},{2},{3},{4},{5},{6},{7}" "$B" --header -r 3 \
  --cfg "-a ecl-opt --sched static --trace" --cfg "-a ecl-opt --sched hetero --trace" \
  --cfg "-a ecl-opt --sched dynamic --trace" "$G/USA-road-d.USA.egr" 2>/dev/null |
  awk -F, 'NR>1 && $9==3 {split($14,a,"busy="); n=split(a[2],b,"/"); printf "  %-8s total %6.1f ms | threads (B L B L ...):", $4, $10*1000;
           for(i=1;i<=n;i++) printf " %5.1f", b[i]*1000; print ""}'

echo "== 3) why structure matters: label propagation rounds grow with the diameter"
for g in kron_g500-logn21 2d-2e20; do
  OMP_PLACES="{0},{2},{4},{6},{1},{3},{5},{7}" "$B" --header -r 3 --time-limit 20 --cfg "-a lp" --cfg "-a ecl-opt --auto --sched dynamic --init-first" "$G/$g.egr" 2>/dev/null |
    awk -F, 'NR>1 && $9==3 {printf "  %-9s %-18s %8.2f ms  %s\n", $3, $5, $10*1000, ($14 ~ /iters/ ? gensub(/.*iters=([0-9]+).*/, "rounds=\\1", 1, $14) : "")}'
done
