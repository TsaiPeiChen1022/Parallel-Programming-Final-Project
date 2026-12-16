#!/usr/bin/env bash
# Runs one experiment on the current node and appends rows to results/cpu_<exp>.csv.
# Meant to run inside an exclusive allocation, e.g.
#   srun -p mixed -w nova-c05 -N1 -n1 -c8 --exclusive -t 120 scripts/run_exp.sh algos
#
# Node: AMD Ryzen AI 7 350. Even CPUs (0,2,4,6) = Zen5 "big" cores (5.1 GHz max),
#       odd CPUs (1,3,5,7) = Zen5c "little" cores (3.5 GHz max).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/bin/ccbench"
G="${GRAPH_DIR:-/tmp/${USER}_cc/graphs}"
RES="$ROOT/results"
EXP="$1"; shift || true
mkdir -p "$RES/logs"
OUT="$RES/cpu_${EXP}.csv"
LOG="$RES/logs/${EXP}_$(hostname)_$(date +%m%d-%H%M).log"
RUNS="${RUNS:-5}"

MAIN="2d-2e20 USA-road-d.USA europe_osm delaunay_n24 r4-2e23 rmat22 kron_g500-logn21 soc-LiveJournal1 in-2004 uk-2002 cit-Patents as-skitter"
EXTRA="grid-4k path-16m er-2e23-d2 citationCiteseer amazon0601 coPapersDBLP"
ALL="$MAIN $EXTRA"

PL_MIXED="{0},{2},{4},{6},{1},{3},{5},{7}"   # big cores first: T<=4 uses only big cores
PL_BIG="{0},{2},{4},{6}"
PL_LITTLE="{1},{3},{5},{7}"
PL_INTERLEAVED="{0},{1},{2},{3},{4},{5},{6},{7}"
export OMP_PROC_BIND=close

# run <device-label> <places> <threads> <graph> <ccbench args...>
run() {
  local dev=$1 places=$2 threads=$3 graph=$4; shift 4
  [[ -s "$G/$graph.egr" ]] || { echo "missing $graph" | tee -a "$LOG"; return; }
  local hdr=""; [[ -s "$OUT" ]] || hdr="--header"
  echo "== $(date +%T) $dev T=$threads $graph $*" >> "$LOG"
  OMP_PLACES="$places" OMP_NUM_THREADS=$threads CC_DEVICE="$dev" \
    "$BIN" $hdr -r "$RUNS" -w 1 "$@" "$G/$graph.egr" >> "$OUT" 2>> "$LOG"
}

{ echo "# $(date)  $(hostname)  exp=$EXP  commit=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)"
  grep -m1 'model name' /proc/cpuinfo
  for c in 0 1 2 3 4 5 6 7; do printf 'cpu%d:%s ' $c "$(cat /sys/devices/system/cpu/cpu$c/cpufreq/cpuinfo_max_freq)"; done; echo
} >> "$LOG"

case "$EXP" in
  # E1: algorithm comparison on all graphs, all 8 cores
  algos)
    for g in ${GRAPHS:-$ALL}; do
      run mixed8 "$PL_MIXED" 8 "$g" --time-limit 60 \
        --cfg "-a uf" --cfg "-a bfs" --cfg "-a ecl-base" --cfg "-a afforest" \
        --cfg "-a sv" --cfg "-a lp" --cfg "-a ecl-opt --auto --sched dynamic"
    done ;;

  # E2: strong scaling. big cores are filled first, then little cores.
  scaling)
    for g in ${GRAPHS:-$MAIN}; do
      run mixed "$PL_MIXED" 8 "$g" \
        --cfg "-a ecl-base -t 1" --cfg "-a ecl-base -t 2" --cfg "-a ecl-base -t 4" \
        --cfg "-a ecl-base -t 6" --cfg "-a ecl-base -t 8" \
        --cfg "-a ecl-opt --auto --sched dynamic -t 1" --cfg "-a ecl-opt --auto --sched dynamic -t 2" \
        --cfg "-a ecl-opt --auto --sched dynamic -t 4" --cfg "-a ecl-opt --auto --sched dynamic -t 6" \
        --cfg "-a ecl-opt --auto --sched dynamic -t 8" \
        --cfg "-a afforest -t 1" --cfg "-a afforest -t 4" --cfg "-a afforest -t 8"
      run little "$PL_LITTLE" 4 "$g" \
        --cfg "-a ecl-base -t 1" --cfg "-a ecl-base -t 2" --cfg "-a ecl-base -t 4" \
        --cfg "-a ecl-opt --auto --sched dynamic -t 1" --cfg "-a ecl-opt --auto --sched dynamic -t 4"
    done ;;

  # E3: scheduling on heterogeneous cores (with per-thread busy time)
  sched)
    for g in ${GRAPHS:-$MAIN}; do
      for dev in ${DEVS:-big4 little4 mixed8}; do
        case $dev in big4) places=$PL_BIG t=4;; little4) places=$PL_LITTLE t=4;; mixed8) places=$PL_INTERLEAVED t=8;; esac
        name=$dev
        run "$name" "$places" "$t" "$g" \
          --cfg "-a ecl-base" \
          --cfg "-a ecl-opt --sched static --trace" \
          --cfg "-a ecl-opt --sched dynamic --chunk 64 --trace" \
          --cfg "-a ecl-opt --sched dynamic --chunk 1024 --trace" \
          --cfg "-a ecl-opt --sched guided --trace" \
          --cfg "-a ecl-opt --sched hetero --trace" \
          --cfg "-a ecl-opt --sched static --eb --trace" \
          --cfg "-a ecl-opt --sched dynamic --eb --trace" \
          --cfg "-a ecl-opt --sched hetero --eb --trace" \
          --cfg "-a ecl-opt --sched dynamic --chunk 4096 --trace" \
          --cfg "-a ecl-opt --auto --sched guided" \
          --cfg "-a ecl-opt --auto --sched dynamic" \
          --cfg "-a ecl-opt --auto --sched hetero"
      done
    done ;;

  # E3b: speed-ratio sweep for the hetero schedule (8 threads, interleaved big/little)
  ratio)
    for g in ${GRAPHS:-$MAIN}; do
      cfgs=()
      for r in 1.0 1.2 1.4 1.6 1.8 2.0 2.5; do
        cfgs+=(--cfg "-a ecl-opt --sched hetero --ratio $r --trace")
        cfgs+=(--cfg "-a ecl-opt --sched hetero --eb --ratio $r --trace")
      done
      run mixed8 "$PL_INTERLEAVED" 8 "$g" "${cfgs[@]}"
    done ;;

  # E4: optimization ablation, 8 threads
  ablation)
    for g in ${GRAPHS:-$ALL}; do
      run mixed8 "$PL_MIXED" 8 "$g" \
        --cfg "-a ecl-base" \
        --cfg "-a ecl-opt --sched guided --no-skip0" \
        --cfg "-a ecl-opt --sched guided" \
        --cfg "-a ecl-opt --sched dynamic" \
        --cfg "-a ecl-opt --sched dynamic --eb" \
        --cfg "-a ecl-opt --sched dynamic --sample 2" \
        --cfg "-a ecl-opt --sched dynamic --eb --sample 2" \
        --cfg "-a ecl-opt --sched dynamic --eb --sample 2 --sample-undirected" \
        --cfg "-a ecl-opt --sched dynamic --eb --sample 2 --compress-init" \
        --cfg "-a ecl-opt --auto --auto-skew 0 --sched dynamic" \
        --cfg "-a ecl-opt --auto --sched dynamic" \
        --cfg "-a afforest"
    done ;;

  # E5: vertex ordering (locality) study
  reorder)
    for g in ${REORDER_GRAPHS:-USA-road-d.USA europe_osm delaunay_n24 2d-2e20 soc-LiveJournal1 kron_g500-logn21 in-2004 rmat22}; do
      for ro in none random degree bfs; do
        run mixed8 "$PL_MIXED" 8 "$g" --reorder "$ro" \
          --cfg "-a ecl-base" --cfg "-a ecl-opt --auto --sched dynamic" --cfg "-a afforest" --cfg "-a uf"
      done
    done ;;

  # E6: parameter sensitivity: heavy-vertex threshold and sampling rounds
  params)
    for g in ${HEAVY_GRAPHS-kron_g500-logn21 soc-LiveJournal1 uk-2002 rmat22 as-skitter}; do
      cfgs=()
      for h in 64 256 1024 4096 16384 65536 262144 1048576; do
        cfgs+=(--cfg "-a ecl-opt --sched dynamic --eb --heavy $h")
      done
      run mixed8 "$PL_MIXED" 8 "$g" "${cfgs[@]}"
    done
    for g in ${GRAPHS:-$MAIN}; do
      run mixed8 "$PL_MIXED" 8 "$g" \
        --cfg "-a ecl-opt --sched dynamic --eb" \
        --cfg "-a ecl-opt --sched dynamic --eb --sample 1" --cfg "-a ecl-opt --sched dynamic --eb --sample 2" \
        --cfg "-a ecl-opt --sched dynamic --eb --sample 3" --cfg "-a ecl-opt --sched dynamic --eb --sample 4" \
        --cfg "-a ecl-opt --sched dynamic --eb --sample 8" \
        --cfg "-a afforest --rounds 1" --cfg "-a afforest --rounds 2" --cfg "-a afforest --rounds 4"
    done ;;

  stats)
    for g in ${GRAPHS:-$ALL}; do
      OMP_NUM_THREADS=8 "$BIN" -a stats "$G/$g.egr" 2>>"$LOG" | tail -n +$([[ -s "$RES/graph_stats.csv" ]] && echo 2 || echo 1) >> "$RES/graph_stats.csv"
    done ;;

  *) echo "unknown experiment $EXP"; exit 1 ;;
esac
echo "# done $(date)" >> "$LOG"
