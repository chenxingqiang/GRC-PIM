#!/usr/bin/env bash
# Read-budget grid: read depth T x drift persistence K.
#
# Why this exists: the read-depth sweep conflates "more reads" with "the
# drift event is shorter than half the window". A column inverted for K of T
# reads is outvoted by B' once K < T/2, so at K = 3 the T = 6 point ties the
# vote and B' wins with no calibrator at all. This grid separates the two
# mechanisms: K is held at its trained value (3) and at a longer value (5),
# and T runs 4, 6, 8. Ungated (no thresholds passed), 20,000 codewords per
# seed in 2,000-codeword blocks, seeds 1-3, deployed 1024-symbol code.
set -euo pipefail
OUT="pim_predecoder/results/review_response/grid"
LOGS="pim_predecoder/results/review_response/logs"
mkdir -p "$OUT" "$LOGS"
N_CW="${N_CW:-20000}"
CHUNK=2000
JOBS="${JOBS:-14}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_one() {
  local T="$1" K="$2" seed="$3"
  local out="$OUT/grid_T${T}_K${K}_s${seed}.json"
  [[ -f "$out" && "${FORCE:-0}" != 1 ]] && { echo "skip T$T K$K s$seed"; return 0; }
  .venv/bin/python -m pim_predecoder.experiments.gemv \
    --matrix_info 1024 --matrix_rate 16_17 \
    --train_p_drift 5e-3 --train_p_row_burst 5e-3 \
    --test_p_drift 5e-3 --test_p_row_burst 5e-3 \
    --drift_persist "$K" --p_bits 5e-3 \
    --n_codewords "$N_CW" --eval_chunk "$CHUNK" --n_cycles "$T" \
    --train_steps 600 --train_batch 48 --hidden 24 --bp_iters 3 \
    --seed "$seed" --eval_seed "$seed" \
    --out_json "$out" --label "grid_T${T}_K${K}_s${seed}" \
    > "$LOGS/grid_T${T}_K${K}_s${seed}.log" 2>&1
  echo "done T$T K$K s$seed"
}
export -f run_one; export OUT LOGS N_CW CHUNK FORCE

for T in 4 6 8; do for K in 3 5; do for s in 1 2 3; do printf '%s %s %s\n' "$T" "$K" "$s"; done; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
echo "grid done"
