#!/bin/bash
# E9/G1: the 11 out-of-sample graphs, all variants in ONE job (same rules as run_half.sh).
# Usage: srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_newg.sh
cd "$(dirname "$0")/.."
B=gpu/bin/ecl_cc_bench
G="roadNet-CA web-Google coAuthorsDBLP wiki-Talk rajat31 rgg_n_2_23_s0 cage15 audikw_1 com-Orkut coPapersCiteseer hollywood-2009"
gpu/run_gpu.sh $B gpu_newg full-pinned -p -- $G
gpu/run_gpu.sh $B gpu_newg full-sample2-dir-pinned -p -k 2 -m dir -- $G
gpu/run_gpu.sh $B gpu_newg full-sample2-both-pinned -p -k 2 -m both -- $G
gpu/run_gpu.sh $B gpu_newg half -H -T 2 -- $G
gpu/run_gpu.sh $B gpu_newg half-sample2-dir -H -T 2 -k 2 -m dir -- $G
