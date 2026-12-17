#!/usr/bin/env bash
# Runs an experiment as a series of short Slurm jobs (student QOS: 10 min, 2 jobs at a time),
# one job per graph (and per device for "sched"), always on the same node for comparable timings.
#   scripts/submit.sh <exp> <node> [graph ...]
# Example: scripts/submit.sh ablation nova-c05
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP=$1 NODE=$2; shift 2
MAIN="2d-2e20 USA-road-d.USA europe_osm delaunay_n24 r4-2e23 rmat22 kron_g500-logn21 soc-LiveJournal1 in-2004 uk-2002 cit-Patents as-skitter"
EXTRA="grid-4k path-16m er-2e23-d2 citationCiteseer amazon0601 coPapersDBLP"
if [[ $# -gt 0 ]]; then LIST="$*"
else
  case $EXP in
    algos|ablation|stats|init1) LIST="$MAIN $EXTRA" ;;
    newg) LIST="web-Google com-Orkut hollywood-2009 wiki-Talk coPapersCiteseer coAuthorsDBLP audikw_1 cage15 rgg_n_2_23_s0 roadNet-CA rajat31" ;;
    reorder) LIST="USA-road-d.USA europe_osm delaunay_n24 2d-2e20 soc-LiveJournal1 kron_g500-logn21 in-2004 rmat22" ;;
    *) LIST="$MAIN" ;;
  esac
fi
job() {  # job <env assignments...>
  env "$@" srun -p mixed -w "$NODE" -N1 -n1 -c8 --exclusive -t 10 -J "cc-$EXP" "$ROOT/scripts/run_exp.sh" "$EXP" \
    || echo "job failed: $EXP $*" >&2
}
for g in $LIST; do
  case $EXP in
    sched)   for d in big4 little4 mixed8; do job GRAPHS="$g" DEVS="$d"; done ;;
    reorder) job REORDER_GRAPHS="$g" ;;
    params)  job HEAVY_GRAPHS="$g" GRAPHS="$g" ;;
    *)       job GRAPHS="$g" ;;
  esac
done
