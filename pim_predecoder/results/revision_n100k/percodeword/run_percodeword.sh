#!/usr/bin/env bash
# Per-codeword gate evaluation on a 10,000-codeword prefix of each published
# E2 stream (seeds 1-10, five p_bit, both scales), deployed Eq. (7) band.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
OUT=pim_predecoder/results/revision_n100k/percodeword
run() {  # scale rate steps batch tau_d tau_max seed
  python3 -m pim_predecoder.experiments.percodeword --matrix_info $1 --matrix_rate $2 \
    --train_steps $3 --train_batch $4 --seed $7 --n_codewords 10000 --eval_chunk 2000 \
    --drift_score_threshold $5 --drift_score_max $6 --model_gate_threshold 0.6 \
    --out $OUT/pc_$1_s$7.npz > $OUT/logs_pc_$1_s$7.log 2>&1
}
mkdir -p $OUT
for S in 1 2 3 4 5 6 7 8 9 10; do
  run 1024 16_17 600 48 0.004 0.021 $S &
  run 256 8_9 900 128 0.002 0.025 $S &
  if (( S % 3 == 0 )); then wait; fi
done
wait
echo PERCW_DONE
