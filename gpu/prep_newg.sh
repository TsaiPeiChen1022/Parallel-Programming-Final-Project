#!/bin/bash
# E9/G1: download the 11 out-of-sample graphs from SuiteSparse and convert to .egr
# (symmetrise, drop self loops, sort, dedupe: gpu/mtx2egr.cpp). Run on the login node.
# Usage: gpu/prep_newg.sh   (log: results/logs/graph_prep_newg.log)
cd "$(dirname "$0")/.."
LIST="SNAP/web-Google SNAP/com-Orkut LAW/hollywood-2009 SNAP/wiki-Talk DIMACS10/coPapersCiteseer
DIMACS10/coAuthorsDBLP GHS_psdef/audikw_1 vanHeukelum/cage15 DIMACS10/rgg_n_2_23_s0 SNAP/roadNet-CA Rajat/rajat31"
mkdir -p graphs/ss
one() {
  gn=$1; n=${gn#*/}
  [ -s graphs/$n.egr ] && { echo "skip $n"; return; }
  curl -fsSL --retry 5 -o graphs/ss/$n.tar.gz.part https://suitesparse-collection-website.herokuapp.com/MM/$gn.tar.gz &&
  mv graphs/ss/$n.tar.gz.part graphs/ss/$n.tar.gz &&
  r=$(tar xzOf graphs/ss/$n.tar.gz $n/$n.mtx | gpu/bin/mtx2egr - graphs/$n.egr) &&
  echo "done $n $r" && rm graphs/ss/$n.tar.gz || echo "FAIL $n"
}
export -f one
echo "$LIST" | tr ' ' '\n' | grep . | xargs -P 4 -I{} bash -c 'one {}'
