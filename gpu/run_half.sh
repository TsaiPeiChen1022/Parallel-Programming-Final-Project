#!/bin/bash
# Half-CSR (lower triangle) experiment: full-CSR pinned references and half variants in ONE job.
# Usage: srun -p nvidia --gres=gpu:nvidia:1 gpu/run_half.sh
# Host lower-CSR build uses -T 2: this cluster allows at most 2 CPUs per GPU job (-c 8 is rejected).
cd "$(dirname "$0")/.."
B=gpu/bin/ecl_cc_bench
SMALL="internet rmat16.sym USA-road-d.NY citationCiteseer amazon0601 coPapersDBLP"
# correctness record on the small graphs
gpu/run_gpu.sh $B gpu_smallgraphs half -H -- $SMALL
gpu/run_gpu.sh $B gpu_smallgraphs half-sample2-dir -H -k 2 -m dir -- $SMALL
# main graphs
gpu/run_gpu.sh $B gpu_half full-pinned -p
gpu/run_gpu.sh $B gpu_half full-sample2-dir-pinned -p -k 2 -m dir
gpu/run_gpu.sh $B gpu_half full-sample2-both-pinned -p -k 2 -m both
gpu/run_gpu.sh $B gpu_half half -H -T 2
gpu/run_gpu.sh $B gpu_half half-sample2-dir -H -T 2 -k 2 -m dir
