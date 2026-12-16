#!/bin/bash
# Threshold / block-size sensitivity sweep for ECL-CC's thread/warp/block work split.
# Usage: srun -p nvidia --gres=gpu:nvidia:1 gpu/run_thresh.sh [-- graph ...]
cd "$(dirname "$0")/.."
CONFIGS="4_352_b256 8_352_b256 16_352_b256 32_352_b256 64_352_b256
         16_64_b256 16_128_b256 16_1024_b256 16_4096_b256 16_1000000000_b256
         16_352_b128 16_352_b512 16_352_b1024"
for c in $CONFIGS; do
  tl=${c%%_*}; rest=${c#*_}; th=${rest%%_*}; b=${c##*_b}
  [ "$th" = 1000000000 ] && thn=inf || thn=$th
  gpu/run_gpu.sh gpu/bin/ecl_cc_t$c gpu_thresh "tl$tl-th$thn-b$b" "$@"
done
