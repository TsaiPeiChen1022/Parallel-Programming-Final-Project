#!/bin/bash
# Full GPU experiment set in one Slurm job (same physical GPU for all numbers).
# Usage: srun -p nvidia --gres=gpu:nvidia:1 gpu/run_all.sh
cd "$(dirname "$0")/.."
B=gpu/bin/ecl_cc_bench
gpu/run_gpu.sh $B gpu_baseline baseline
gpu/run_gpu.sh $B gpu_sample sample2-dir -k 2 -m dir
gpu/run_gpu.sh $B gpu_sample sample2-both -k 2 -m both
gpu/run_gpu.sh $B gpu_transfer baseline-pinned -p
gpu/run_thresh.sh
