#!/usr/bin/env bash
# Does training across drift persistences remove the persistence-two harm?
#
# Three calibrator variants at T = 4, 1024 symbols, seeds 1-3:
#   mix     trained with the drift persistence drawn per step from {2,3,4,5}
#   mixraw  the same, plus the 2T order-carrying raw reads as features
#   raw3    raw-read features, trained at persistence 3 only
# Each is evaluated at test persistence K = 1..5, p_bit = 5e-3, 20,000
# codewords per seed in 2,000-codeword blocks, with the deployed thresholds
# (use_gemv records the deployed decision; GEMV_ungated_* the model itself).
# The deployed model (trained at 3, 13 features) is in ../persist/.
#
# Phase 1 trains each model once (K = 3 evaluation); phase 2 reuses the
# cached checkpoints, so parallel runs never race on the same cache file.
set -euo pipefail
OUT="pim_predecoder/results/review_response/mixed"
LOGS="pim_predecoder/results/review_response/logs"
mkdir -p "$OUT" "$LOGS"
N_CW="${N_CW:-20000}"
JOBS="${JOBS:-14}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_one() {  # variant K seed
  local v="$1" K="$2" seed="$3" extra=()
  case "$v" in
    mix)    extra=(--train_drift_persist 2 3 4 5) ;;
    mixraw) extra=(--train_drift_persist 2 3 4 5 --raw_bit_features) ;;
    raw3)   extra=(--raw_bit_features) ;;
  esac
  local out="$OUT/${v}_K${K}_s${seed}.json"
  [[ -f "$out" && "${FORCE:-0}" != 1 ]] && { echo "skip $v K$K s$seed"; return 0; }
  .venv/bin/python -m pim_predecoder.experiments.gemv \
    --matrix_info 1024 --matrix_rate 16_17 \
    --train_p_drift 5e-3 --train_p_row_burst 5e-3 \
    --test_p_drift 5e-3 --test_p_row_burst 5e-3 \
    --drift_persist "$K" --p_bits 5e-3 \
    --n_codewords "$N_CW" --eval_chunk 2000 --n_cycles 4 \
    --train_steps 600 --train_batch 48 --hidden 24 --bp_iters 3 \
    --drift_score_threshold 0.004 --drift_score_max 0.021 \
    --model_gate_threshold 0.6 \
    --seed "$seed" --eval_seed "$seed" "${extra[@]}" \
    --out_json "$out" --label "${v}_K${K}_s${seed}" \
    > "$LOGS/mixed_${v}_K${K}_s${seed}.log" 2>&1
  echo "done $v K$K s$seed"
}
export -f run_one; export OUT LOGS N_CW FORCE

for v in mix mixraw raw3; do for s in 1 2 3; do echo "$v 3 $s"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
for v in mix mixraw raw3; do for K in 1 2 4 5; do for s in 1 2 3; do echo "$v $K $s"; done; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
echo "mixed done"
