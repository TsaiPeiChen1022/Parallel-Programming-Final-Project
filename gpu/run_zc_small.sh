#!/bin/bash
# G2 correctness record: zero-copy variants on the 6 small graphs (gpu_smallgraphs.csv)
cd "$(dirname "$0")/.."
B=gpu/bin/ecl_cc_bench
SMALL="internet rmat16.sym USA-road-d.NY citationCiteseer amazon0601 coPapersDBLP"
gpu/run_gpu.sh $B gpu_smallgraphs zc -Z -- $SMALL
gpu/run_gpu.sh $B gpu_smallgraphs zc-idx -Zi -- $SMALL
gpu/run_gpu.sh $B gpu_smallgraphs zc-sample2-dir -Z -k 2 -m dir -- $SMALL
gpu/run_gpu.sh $B gpu_smallgraphs zc-sample2-both -Z -k 2 -m both -- $SMALL
gpu/run_gpu.sh $B gpu_smallgraphs zc-half -Z -H -T 2 -- $SMALL
gpu/run_gpu.sh $B gpu_smallgraphs zc-half-sample2-dir -Z -H -T 2 -k 2 -m dir -- $SMALL
