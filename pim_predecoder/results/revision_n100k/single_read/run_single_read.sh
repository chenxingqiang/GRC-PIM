#!/usr/bin/env bash
# Single-read (T=1) baseline against the paired 4-read B' on the same
# codewords: 3 seeds x 5 p_bit x 20,000 codewords per scale.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
for S in 1 2 3; do
  python3 -m pim_predecoder.experiments.single_read --matrix_info 1024 --matrix_rate 16_17 \
    --seed $S --n_codewords 20000 --with_t4 \
    --out pim_predecoder/results/revision_n100k/single_read/single_read_1024_s$S.json &
  python3 -m pim_predecoder.experiments.single_read --matrix_info 256 --matrix_rate 8_9 \
    --seed $S --n_codewords 20000 --with_t4 \
    --out pim_predecoder/results/revision_n100k/single_read/single_read_256_s$S.json &
done
wait
