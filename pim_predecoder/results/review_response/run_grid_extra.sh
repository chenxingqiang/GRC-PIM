#!/usr/bin/env bash
# Companion to run_grid.sh: (a) T = 5 at the trained persistence, at the same
# 20,000-codeword / 10-block budget, to resolve the screening-sweep outlier;
# (b) calibrators retrained on the longer persistence (K = 5) at T = 4, 6, 8,
# so the K = 5 column is not only a train/test mismatch.
set -euo pipefail
OUT="pim_predecoder/results/review_response/grid"
LOGS="pim_predecoder/results/review_response/logs"
mkdir -p "$OUT" "$LOGS"
N_CW="${N_CW:-20000}"
JOBS="${JOBS:-6}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_one() {  # T K seed tag extra...
  local T="$1" K="$2" seed="$3" tag="$4"; shift 4
  local out="$OUT/grid_T${T}_K${K}${tag}_s${seed}.json"
  [[ -f "$out" && "${FORCE:-0}" != 1 ]] && { echo "skip $out"; return 0; }
  .venv/bin/python -m pim_predecoder.experiments.gemv \
    --matrix_info 1024 --matrix_rate 16_17 \
    --train_p_drift 5e-3 --train_p_row_burst 5e-3 \
    --test_p_drift 5e-3 --test_p_row_burst 5e-3 \
    --drift_persist "$K" --p_bits 5e-3 \
    --n_codewords "$N_CW" --eval_chunk 2000 --n_cycles "$T" \
    --train_steps 600 --train_batch 48 --hidden 24 --bp_iters 3 \
    --seed "$seed" --eval_seed "$seed" \
    --out_json "$out" --label "grid_T${T}_K${K}${tag}_s${seed}" "$@" \
    > "$LOGS/grid_T${T}_K${K}${tag}_s${seed}.log" 2>&1
  echo "done T$T K$K$tag s$seed"
}
export -f run_one; export OUT LOGS N_CW FORCE
{
  for s in 1 2 3; do
    echo "run_one 5 3 $s ''"
    echo "run_one 5 5 $s ''"
    for T in 4 5 6 8; do echo "run_one $T 5 $s m --train_drift_persist 5"; done
  done
} | xargs -P "$JOBS" -I{} bash -c '{}'
echo "grid extra done"
