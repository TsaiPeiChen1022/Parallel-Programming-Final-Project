#!/bin/bash
# Run a GPU CC benchmark over the shared graph list and append to results/<csv>.
# Usage (from the project root):
#   srun -p nvidia --gres=gpu:nvidia:1 gpu/run_gpu.sh <binary> <csv-name> <variant> [extra args] [-- graph ...]
# e.g. srun -p nvidia --gres=gpu:nvidia:1 gpu/run_gpu.sh gpu/bin/ecl_cc_bench gpu_baseline baseline
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN=$1; CSV=$2; VARIANT=$3; shift 3
EXTRA=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do EXTRA+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
GRAPHS=("$@")
if [ ${#GRAPHS[@]} -eq 0 ]; then
  GRAPHS=(2d-2e20.sym USA-road-d.USA europe_osm delaunay_n24 r4-2e23.sym rmat22.sym
          kron_g500-logn21 soc-LiveJournal1 in-2004 uk-2002 cit-Patents as-skitter)
fi
mkdir -p "$ROOT/results/logs" "$ROOT/graphs/refcache"
LOG="$ROOT/results/logs/${CSV}.log"
echo "=== $(date -Is) host=$(hostname) bin=$BIN variant=$VARIANT extra=${EXTRA[*]:-} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" >> "$LOG"
for g in "${GRAPHS[@]}"; do
  f="$ROOT/graphs/$g.egr"
  if [ ! -s "$f" ]; then echo "missing $g" | tee -a "$LOG"; continue; fi
  "$ROOT/$BIN" "$f" -n "$g" -o "$ROOT/results/$CSV.csv" -v "$VARIANT" -c "$ROOT/graphs/refcache/$g.ref" "${EXTRA[@]}" 2>&1 | tee -a "$LOG" | grep -E '^(graph|median|skipped)|MISMATCH|ERROR'
done
