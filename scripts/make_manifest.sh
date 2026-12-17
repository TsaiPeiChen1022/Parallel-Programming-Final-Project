#!/usr/bin/env bash
# Writes results/graphs_manifest.csv: name, bytes, md5, nodes, edges, source of every .egr used.
# The graphs themselves are too big for GitHub; scripts/get_graphs.sh rebuilds them.
# Run on the node that holds the graphs:
#   srun -p mixed -w nova-c05 -N1 -n1 -c8 -t 10 scripts/make_manifest.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
G="${GRAPH_DIR:-/tmp/${USER}_cc/graphs}"
OUT="$ROOT/results/graphs_manifest.csv"
src() {
  local n=$1
  case $n in
    *-ecl) echo "https://userweb.cs.txstate.edu/~burtscher/research/ECLgraph/${n%-ecl}.sym.egr" ;;
    *) local line; line=$(grep -E "^(ss|gen) .* $n( |$)|^gen $n " "$ROOT/scripts/get_graphs.sh" | head -1 | sed 's/ *#.*//')
       [[ -z $line ]] && line=$(grep -m1 '^NEW_SRC=' "$ROOT/scripts/get_graphs.sh" | grep -oE "[A-Za-z0-9_]+/$n( |\")" | tr -d '" ' | sed 's#/# #; s#^#ss #')
       [[ $line == "ss "*" "* && $(wc -w <<<"$line") == 3 ]] && line="$line $n"
       if [[ $line == ss* ]]; then set -- $line; echo "https://suitesparse-collection-website.herokuapp.com/MM/$2/$3.tar.gz (symmetrized, dedup, no self loops)"
       else echo "graphtool ${line#gen $n }"; fi ;;
  esac
}
echo "graph,bytes,md5,nodes,edges,source" > "$OUT"
for f in "$G"/*.egr; do
  n=$(basename "$f" .egr)
  read -r nodes edges < <(od -An -t d4 -N 8 "$f")
  printf '%s,%s,%s,%s,%s,"%s"\n' "$n" "$(stat -c %s "$f")" "$(md5sum "$f" | cut -d' ' -f1)" "$nodes" "$edges" "$(src "$n")" >> "$OUT"
done
cat "$OUT"
