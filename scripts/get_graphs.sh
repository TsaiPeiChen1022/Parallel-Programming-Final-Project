#!/usr/bin/env bash
# Builds the benchmark graph set as .egr files in $GRAPH_DIR (node-local disk).
#
# Why not the .egr files from the ECL website? From the course cluster that server
# delivers ~0.2 MB/s (7.7 GB would take >10 h) and the home quota is 4 GB. The same
# graphs are in the SuiteSparse Matrix Collection (~13 MB/s here), so we stream each
# MatrixMarket archive through graphtool, which symmetrizes it and removes self loops
# and duplicate edges -- the same preprocessing as ECL's converters. The Galois
# synthetic graphs (grid / random / RMAT) are regenerated locally with graphtool.
#
# usage: GRAPH_DIR=/tmp/pp26s125_cc/graphs scripts/get_graphs.sh [small|all|new [name ...]]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GT="$ROOT/bin/graphtool"
OUT="${GRAPH_DIR:-/tmp/${USER}_cc/graphs}"
SET="${1:-all}"
mkdir -p "$OUT"
SS=https://suitesparse-collection-website.herokuapp.com/MM

ss() {  # ss <Group> <Name> <output name>
  local grp=$1 name=$2 out=$3
  [[ -s "$OUT/$out.egr" ]] && { echo "have $out"; return; }
  echo "downloading $grp/$name -> $out"
  curl -sfL --retry 3 "$SS/$grp/$name.tar.gz" | tar -xzO "$name/$name.mtx" | "$GT" mm - "$OUT/$out.egr.part"
  mv "$OUT/$out.egr.part" "$OUT/$out.egr"
}
ecl() {  # ecl <ECL file name> <output name> <md5>: original .egr from the ECL site (slow, ~0.2 MB/s)
  local name=$1 out=$2 sum=$3
  [[ -s "$OUT/$out.egr" ]] && { echo "have $out"; return; }
  echo "downloading ECL $name -> $out (slow)"
  curl -sfL --retry 3 -C - -o "$OUT/$out.egr.part" "https://userweb.cs.txstate.edu/~burtscher/research/ECLgraph/$name"
  echo "$sum  $OUT/$out.egr.part" | md5sum -c - && mv "$OUT/$out.egr.part" "$OUT/$out.egr"
}
gen() {  # gen <output name> <graphtool args...>
  local out=$1; shift
  [[ -s "$OUT/$out.egr" ]] && { echo "have $out"; return; }
  "$GT" "$@" "$OUT/$out.egr.part" && mv "$OUT/$out.egr.part" "$OUT/$out.egr"
}

# --- E9 validation set: graphs never used while designing or tuning --auto (chosen before any
#     measurement, to cover families the 18-graph set lacks: FEM / circuit / geometric meshes with
#     high average degree, collaboration, social, web, talk, road). "new name ..." fetches a subset.
NEW_SRC="SNAP/web-Google SNAP/com-Orkut LAW/hollywood-2009 SNAP/wiki-Talk DIMACS10/coPapersCiteseer DIMACS10/coAuthorsDBLP GHS_psdef/audikw_1 vanHeukelum/cage15 DIMACS10/rgg_n_2_23_s0 SNAP/roadNet-CA Rajat/rajat31"
if [[ "$SET" == new ]]; then
  shift
  for src in $NEW_SRC; do
    g=${src#*/}
    [[ $# -gt 0 && " $* " != *" $g "* ]] && continue
    ss "${src%/*}" "$g" "$g"
  done
  exit 0
fi

# --- small graphs (correctness / quick tests) ---
ss DIMACS10 citationCiteseer citationCiteseer
ss SNAP amazon0601 amazon0601
ss DIMACS10 coPapersDBLP coPapersDBLP
gen 2d-2e20 grid 1024 1024
[[ "$SET" == small ]] && exit 0

# --- main benchmark set (same graphs as the ECL-CC paper / ECLgraph page) ---
ss SNAP as-Skitter as-skitter
ss LAW in-2004 in-2004
ss SNAP cit-Patents cit-Patents
ss SNAP soc-LiveJournal1 soc-LiveJournal1
ss DIMACS10 delaunay_n24 delaunay_n24
ss DIMACS10 road_usa USA-road-d.USA
ss DIMACS10 europe_osm europe_osm
ss DIMACS10 kron_g500-logn21 kron_g500-logn21
ss LAW uk-2002 uk-2002
gen r4-2e23 er 8388608 8          # uniform random, avg degree 8 (like Galois r4-2e23)
gen rmat22 rmat 22 8               # R-MAT scale 22 (like Galois rmat22.sym)

# --- extra synthetic graphs for the structure study ---
gen grid-4k grid 4096 4096         # 16.8M vertices, diameter ~8k
gen path-16m path 16777216         # worst case diameter (label propagation pathological)
gen er-2e23-d2 er 8388608 2        # sparse random: many components, no giant component

# --- ECL's own versions of the two synthetic graphs, used only for the CPU/GPU comparison
#     (the GPU side uses these files). Opt-in because the ECL server is slow.
if [[ "${WITH_ECL:-0}" == 1 ]]; then
  ecl rmat22.sym.egr rmat22-ecl 8b94126b621121d1e2da3ffed626581d
  ecl r4-2e23.sym.egr r4-2e23-ecl bec65c06473c0dbd259753cf8fb364f7
fi

ls -la "$OUT"
