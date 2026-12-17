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

  # E7: transparent huge pages (2 MB) vs. 4 KB pages, and hardware counters (perf stat).
  #   cpu_hp.csv   : timings, 3 algorithms x {4 KB, huge pages}, two alternating rounds
  #   cpu_perf.csv : per-CPU counters summed over the 5 timed runs (warm-up excluded), one algorithm per process
  hp)
    ALGS=("-a ecl-base" "-a ecl-opt --auto --sched dynamic" "-a afforest")
    EV="${PERF_EVENTS:-cycles,instructions,ls_l1_d_tlb_miss.all_l2_miss,ls_dmnd_fills_from_sys.all,ls_dmnd_fills_from_sys.dram_io_all}"
    PCSV="$RES/cpu_perf.csv"
    [[ -s "$PCSV" ]] || echo "graph,impl,variant,hp,reorder,cpu,event,count,enabled_pct,runs" > "$PCSV"
    FIFO_DIR=$(mktemp -d)
    perfrun() {  # perfrun <graph> <hp 0|1> <reorder> <algo args...>
      local g=$1 hp=$2 ro=$3; shift 3
      [[ -s "$G/$g.egr" ]] || return
      local ctl=$FIFO_DIR/ctl ack=$FIFO_DIR/ack pf=$FIFO_DIR/perf.txt
      rm -f $ctl $ack; mkfifo $ctl $ack
      local extra=(); [[ $hp == 1 ]] && extra+=(--hugepages); [[ $ro != none ]] && extra+=(--reorder "$ro")
      echo "== $(date +%T) perf hp=$hp ro=$ro $g $*" >> "$LOG"
      local rows
      # passive waiting: idle threads sleep instead of spinning, so counters reflect real work only
      rows=$(OMP_WAIT_POLICY=passive OMP_PLACES="$PL_MIXED" OMP_NUM_THREADS=8 CC_DEVICE=mixed8 CC_PERF_CTL=$ctl CC_PERF_ACK=$ack \
        perf stat -a -A -C 0-7 -x, -o $pf -e "$EV" -D -1 --control fifo:$ctl,$ack -- \
        "$BIN" -r "$RUNS" -w 1 "${extra[@]}" "$@" "$G/$g.egr" 2>> "$LOG")
      echo "$rows" >> "$LOG"
      local impl variant
      impl=$(echo "$rows" | head -1 | cut -d, -f3); variant=$(echo "$rows" | head -1 | cut -d, -f4)
      grep -v '^#' $pf | awk -F, -v g="$g" -v i="$impl" -v v="$variant" -v hp=$hp -v ro=$ro -v r="$RUNS" \
        'NF>=6 && $1 ~ /^CPU/ {sub("CPU","",$1); print g","i","v","hp","ro","$1","$4","$2","$6","r}' >> "$PCSV"
    }
    for g in ${GRAPHS:-$MAIN}; do
      for round in 1 2; do
        for hp in 0 1; do
          cfgs=(); for a in "${ALGS[@]}"; do cfgs+=(--cfg "$a"); done
          if [[ $hp == 1 ]]; then run mixed8 "$PL_MIXED" 8 "$g" --hugepages "${cfgs[@]}"
          else run mixed8 "$PL_MIXED" 8 "$g" "${cfgs[@]}"; fi
        done
      done
      for hp in 0 1; do for a in "${ALGS[@]}"; do perfrun "$g" $hp none $a; done; done
      case $g in  # E5 follow-up: why does the vertex order matter so much?
        USA-road-d.USA|europe_osm) for a in "${ALGS[@]}"; do perfrun "$g" 0 bfs $a; done ;;
        kron_g500-logn21|in-2004)  for a in "${ALGS[@]}"; do perfrun "$g" 0 degree $a; done ;;
      esac
    done
    rm -rf "$FIFO_DIR" ;;

  # E8: init looks only at the first neighbor (found with the E7 phase/counter analysis), same batch
  init1)
    for g in ${GRAPHS:-$ALL}; do
      run mixed8 "$PL_MIXED" 8 "$g" --time-limit 60 \
        --cfg "-a ecl-base" --cfg "-a afforest" --cfg "-a sv" \
        --cfg "-a ecl-opt --auto --sched dynamic" --cfg "-a ecl-opt --auto --sched dynamic --init-first"
    done ;;

  # E9: validate the --auto rules on graphs never used to design them (scripts/get_graphs.sh new).
  #   Every sampling choice auto can make is run explicitly, so we can check whether auto picked the fastest:
  #   no sampling (avg degree < 4), directed sampling (skew < 16), sampling both directions (skew >= 16).
  #   Graph statistics (incl. max degree -> skew) go to results/graph_stats_e9.csv.
  newg)
    RUNS=${RUNS_E9:-9}
    for g in ${GRAPHS:-web-Google com-Orkut hollywood-2009 wiki-Talk coPapersCiteseer coAuthorsDBLP audikw_1 cage15 rgg_n_2_23_s0 roadNet-CA rajat31}; do
      [[ -s "$G/$g.egr" ]] || { echo "missing $g" | tee -a "$LOG"; continue; }
      SF="$RES/graph_stats_e9.csv"
      OMP_NUM_THREADS=8 "$BIN" -a stats "$G/$g.egr" 2>>"$LOG" | tail -n +$([[ -s "$SF" ]] && echo 2 || echo 1) >> "$SF"
      for round in 1 2; do   # two rounds, configurations in a different order, to expose drift
        cfgs=(--cfg "-a ecl-base" --cfg "-a ecl-opt --sched dynamic" \
              --cfg "-a ecl-opt --sched dynamic --eb --sample 2" \
              --cfg "-a ecl-opt --sched dynamic --eb --sample 2 --sample-undirected" \
              --cfg "-a ecl-opt --auto --sched dynamic" --cfg "-a ecl-opt --auto --sched dynamic --init-first" \
              --cfg "-a afforest")
        if [[ $round == 2 ]]; then
          rev=(); for ((i=${#cfgs[@]}-2; i>=0; i-=2)); do rev+=("${cfgs[i]}" "${cfgs[i+1]}"); done; cfgs=("${rev[@]}")
        fi
        run mixed8 "$PL_MIXED" 8 "$g" --time-limit 60 "${cfgs[@]}"
      done
    done ;;

  stats)
    for g in ${GRAPHS:-$ALL}; do
      OMP_NUM_THREADS=8 "$BIN" -a stats "$G/$g.egr" 2>>"$LOG" | tail -n +$([[ -s "$RES/graph_stats.csv" ]] && echo 2 || echo 1) >> "$RES/graph_stats.csv"
    done ;;

  *) echo "unknown experiment $EXP"; exit 1 ;;
esac
echo "# done $(date)" >> "$LOG"
