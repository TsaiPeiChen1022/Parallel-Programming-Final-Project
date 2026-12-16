#!/bin/bash
# Does threshold tuning stack with sampling? All in one job; tl16-b256 rows are the in-job reference.
cd "$(dirname "$0")/.."
for c in 16_352_b256 32_352_b256 64_352_b256 32_352_b512; do
  tl=${c%%_*}; b=${c##*_b}
  for m in dir both; do
    gpu/run_gpu.sh gpu/bin/ecl_cc_t$c gpu_opt "tl$tl-b$b-sample2-$m" -k 2 -m $m
  done
done
