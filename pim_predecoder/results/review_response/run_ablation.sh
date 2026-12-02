#!/usr/bin/env bash
# Source of the raw-read advantage on the stationary channel.
#
# On the stationary channel the raw-read model (13 features + 2T raw reads,
# 625 parameters) gains 1.79x against 1.47x for the 13-feature model, and the
# gain does not depend on read order. Two probes separate the candidates:
#   precap  13 features + 8 order-invariant columns (625 parameters, the raw-read
#           model's width and parameter count, no ordering information)
#   pretim  13 features + the adjacent-cycle transition indicators (575
#           parameters): where the reads changed, without the raw levels
# Same setting as run_stationary.sh: T = 4, persistence 3, 1024 symbols,
# p_bit = 5e-3, 20,000 codewords per seed in 2,000-codeword blocks, seeds 1-3,
# trained and tested on the stationary channel, gates open.
set -euo pipefail
OUT="pim_predecoder/results/review_response/stationary"
LOGS="pim_predecoder/results/review_response/logs"
mkdir -p "$OUT" "$LOGS"
N_CW="${N_CW:-20000}"
JOBS="${JOBS:-6}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_one() {  # variant seed
  local v="$1" seed="$2" kind=""
  case "$v" in
    precap) kind=capacity ;;
    pretim) kind=timing ;;
  esac
  local out="$OUT/${v}_s${seed}.json"
  [[ -f "$out" && "${FORCE:-0}" != 1 ]] && { echo "skip $v s$seed"; return 0; }
  .venv/bin/python -m pim_predecoder.experiments.gemv \
    --matrix_info 1024 --matrix_rate 16_17 \
    --train_p_drift 5e-3 --train_p_row_burst 5e-3 \
    --test_p_drift 5e-3 --test_p_row_burst 5e-3 \
    --drift_persist 3 --drift_pre_window --train_drift_pre_window \
    --extra_features "$kind" --p_bits 5e-3 \
    --n_codewords "$N_CW" --eval_chunk 2000 --n_cycles 4 \
    --train_steps 600 --train_batch 48 --hidden 24 --bp_iters 3 \
    --seed "$seed" --eval_seed "$seed" \
    --out_json "$out" --label "${v}_s${seed}" \
    > "$LOGS/stationary_${v}_s${seed}.log" 2>&1
  echo "done $v s$seed"
}
export -f run_one; export OUT LOGS N_CW FORCE
for v in precap pretim; do for s in 1 2 3; do echo "$v $s"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
echo "ablation done"
