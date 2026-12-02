#!/usr/bin/env bash
# Order-aware features on a channel without the window-boundary artefact.
#
# The default channel starts every drift event inside the read window, so
# early reads are wrong less often than late ones. --drift_pre_window draws
# the start from [-(K-1), T): the window is cut from a stationary drift
# process and the covered-read patterns are symmetric under read reversal.
#
# T = 4, persistence 3, 1024 symbols, p_bit = 5e-3, 20,000 codewords per seed
# in 2,000-codeword blocks, seeds 1-3, gates open (no thresholds passed):
#   pre13   13 order-invariant features, trained and tested on the stationary channel
#   preraw  13 features + 2T raw reads,  trained and tested on the stationary channel
#   xfer13  deployed 13-feature model (trained on the default channel), tested stationary
#   xferraw raw-read model trained on the default channel, tested stationary
set -euo pipefail
OUT="pim_predecoder/results/review_response/stationary"
LOGS="pim_predecoder/results/review_response/logs"
mkdir -p "$OUT" "$LOGS"
N_CW="${N_CW:-20000}"
JOBS="${JOBS:-12}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_one() {  # variant seed
  local v="$1" seed="$2" extra=()
  case "$v" in
    pre13)   extra=(--train_drift_pre_window) ;;
    preraw)  extra=(--train_drift_pre_window --raw_bit_features) ;;
    xfer13)  extra=() ;;
    xferraw) extra=(--raw_bit_features) ;;
  esac
  local out="$OUT/${v}_s${seed}.json"
  [[ -f "$out" && "${FORCE:-0}" != 1 ]] && { echo "skip $v s$seed"; return 0; }
  .venv/bin/python -m pim_predecoder.experiments.gemv \
    --matrix_info 1024 --matrix_rate 16_17 \
    --train_p_drift 5e-3 --train_p_row_burst 5e-3 \
    --test_p_drift 5e-3 --test_p_row_burst 5e-3 \
    --drift_persist 3 --drift_pre_window --p_bits 5e-3 \
    --n_codewords "$N_CW" --eval_chunk 2000 --n_cycles 4 \
    --train_steps 600 --train_batch 48 --hidden 24 --bp_iters 3 \
    --seed "$seed" --eval_seed "$seed" ${extra[@]+"${extra[@]}"} \
    --out_json "$out" --label "${v}_s${seed}" \
    > "$LOGS/stationary_${v}_s${seed}.log" 2>&1
  echo "done $v s$seed"
}
export -f run_one; export OUT LOGS N_CW FORCE
for v in pre13 preraw xfer13 xferraw; do for s in 1 2 3; do echo "$v $s"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
echo "stationary done"
