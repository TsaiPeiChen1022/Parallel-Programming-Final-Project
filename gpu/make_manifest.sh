#!/bin/bash
# Write results/gpu_graphs_manifest.csv: where each .egr came from, its size, header and md5.
cd "$(dirname "$0")/.."
ECL=https://userweb.cs.txstate.edu/~burtscher/research/ECLgraph
SS=https://suitesparse-collection-website.herokuapp.com/MM
declare -A SRC=(
  [2d-2e20.sym]="ecl" [rmat22.sym]="ecl" [r4-2e23.sym]="ecl"
  [internet]="ecl" [rmat16.sym]="ecl" [USA-road-d.NY]="ecl" [citationCiteseer]="ecl" [amazon0601]="ecl"
  [coPapersDBLP]="DIMACS10/coPapersDBLP" [in-2004]="LAW/in-2004" [as-skitter]="SNAP/as-Skitter"
  [cit-Patents]="SNAP/cit-Patents" [soc-LiveJournal1]="SNAP/soc-LiveJournal1"
  [kron_g500-logn21]="DIMACS10/kron_g500-logn21" [delaunay_n24]="DIMACS10/delaunay_n24"
  [USA-road-d.USA]="DIMACS10/road_usa" [europe_osm]="DIMACS10/europe_osm" [uk-2002]="LAW/uk-2002"
  [web-Google]="SNAP/web-Google" [com-Orkut]="SNAP/com-Orkut" [hollywood-2009]="LAW/hollywood-2009"
  [wiki-Talk]="SNAP/wiki-Talk" [coPapersCiteseer]="DIMACS10/coPapersCiteseer" [coAuthorsDBLP]="DIMACS10/coAuthorsDBLP"
  [audikw_1]="GHS_psdef/audikw_1" [cage15]="vanHeukelum/cage15" [rgg_n_2_23_s0]="DIMACS10/rgg_n_2_23_s0"
  [roadNet-CA]="SNAP/roadNet-CA" [rajat31]="Rajat/rajat31")
echo "graph,nodes,edges,bytes,md5,source,url"
for f in graphs/*.egr; do
  g=$(basename "$f" .egr); s=${SRC[$g]:-unknown}
  read n e < <(head -c 8 "$f" | od -An -td4)
  if [ "$s" = ecl ]; then src="ecl-site"; url="$ECL/$g.egr"; else src="suitesparse+mtx2egr"; url="$SS/$s.tar.gz"; fi
  echo "$g,$n,$e,$(stat -L -c%s "$f"),$(md5sum < "$f" | cut -c1-32),$src,$url"
done
