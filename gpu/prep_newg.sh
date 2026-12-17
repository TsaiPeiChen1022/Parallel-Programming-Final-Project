#!/bin/bash
# E9/G1: download the 11 out-of-sample graphs from SuiteSparse and convert to .egr
# (symmetrise, drop self loops, sort, dedupe: gpu/mtx2egr.cpp). Run on the login node.
# Usage: gpu/prep_newg.sh   (log: results/logs/graph_prep_newg.log)
# The home quota is too small for these graphs, so the .egr files live in $STORE (default /work/$USER/graphs)
# and graphs/<name>.egr is a symlink to them (gpu4 is both the login and the GPU node).
cd "$(dirname "$0")/.."
export STORE=${STORE:-/work/$USER/graphs}
mkdir -p "$STORE/ss"
LIST="SNAP/web-Google SNAP/com-Orkut LAW/hollywood-2009 SNAP/wiki-Talk DIMACS10/coPapersCiteseer
DIMACS10/coAuthorsDBLP GHS_psdef/audikw_1 vanHeukelum/cage15 DIMACS10/rgg_n_2_23_s0 SNAP/roadNet-CA Rajat/rajat31"
one() {
  gn=$1; n=${gn#*/}
  [ -s graphs/$n.egr ] && { echo "skip $n"; return; }
  curl -fsSL --retry 5 -o $STORE/ss/$n.tar.gz.part https://suitesparse-collection-website.herokuapp.com/MM/$gn.tar.gz &&
  mv $STORE/ss/$n.tar.gz.part $STORE/ss/$n.tar.gz &&
  r=$(tar xzOf $STORE/ss/$n.tar.gz $n/$n.mtx | gpu/bin/mtx2egr - $STORE/$n.egr) &&
  ln -sfn $STORE/$n.egr graphs/$n.egr &&
  echo "done $n $r" && rm $STORE/ss/$n.tar.gz || echo "FAIL $n"
}
export -f one
echo "$LIST" | tr ' ' '\n' | grep . | xargs -P 4 -I{} bash -c 'one {}'
