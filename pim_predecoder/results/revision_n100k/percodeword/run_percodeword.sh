#!/usr/bin/env bash
# Gate granularity on the published E2 streams (strict stream follow, paired
# single-read baseline). 10 seeds x 5 p_bit x 2 scales, 10,000 decoded
# codewords out of each 100,000-codeword stream.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY="${PY:-.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
OUT=pim_predecoder/results/revision_n100k/percodeword
A=pim_predecoder/results/revision_n100k/recal
run() { # scale rate steps batch tau_d tau_max seed tag
  "$PY" -m pim_predecoder.experiments.percodeword --matrix_info $1 --matrix_rate $2 \
    --train_steps $3 --train_batch $4 --seed $7 \
    --drift_score_threshold $5 --drift_score_max $6 --model_gate_threshold 0.6 \
    --archive $A/E2_$1_s$7_n100k_$8.json --out $OUT/pc_$1_s$7.npz \
    > $OUT/logs_pc_$1_s$7.log 2>&1
}
for S in 1 2 3 4 5 6 7 8 9 10; do
  run 1024 16_17 600 48 0.004 0.021 $S td011 &
  run 256 8_9 900 128 0.002 0.025 $S td005 &
  if (( S % 5 == 0 )); then wait; fi
done
wait
echo PERCW_DONE
