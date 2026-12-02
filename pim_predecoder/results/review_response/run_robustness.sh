#!/usr/bin/env bash
# Robustness of the deployed 1024-symbol calibrator to three assumptions the
# headline sweep holds fixed, plus the held-out acceptance-score screen.
#
#   pmis    receiver flip rate wrong by 0.25x .. 4x (channel unchanged)
#   persist drift persistence 1 .. 4 cycles (trained at 3)
#   burst   row-burst rate 0 .. 2e-2 (trained at 5e-3)
#   screen  acceptance score of every headline model on a held-out stream
#
# Deployed thresholds are passed so use_gemv records the deployed decision;
# the GEMV_ungated_* fields carry the calibrator's own outcome either way.
# Models are loaded from _cache/; nothing is retrained.
set -euo pipefail
OUT="pim_predecoder/results/review_response"
LOGS="$OUT/logs"
mkdir -p "$OUT"/{pmis,persist,burst,screen} "$LOGS"
N_CW="${N_CW:-20000}"
JOBS="${JOBS:-14}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

run_1024() {   # name subdir seed extra-args...
  local name="$1" sub="$2" seed="$3"; shift 3
  local out="$OUT/$sub/${name}_s${seed}.json"
  [[ -f "$out" && "${FORCE:-0}" != 1 ]] && { echo "skip $name s$seed"; return 0; }
  .venv/bin/python -m pim_predecoder.experiments.gemv \
    --matrix_info 1024 --matrix_rate 16_17 \
    --train_p_drift 5e-3 --train_p_row_burst 5e-3 \
    --n_codewords "$N_CW" --eval_chunk 2000 --n_cycles 4 \
    --train_steps 600 --train_batch 48 --hidden 24 --bp_iters 3 \
    --drift_score_threshold 0.004 --drift_score_max 0.021 \
    --model_gate_threshold 0.6 \
    --seed "$seed" --eval_seed "$seed" \
    --out_json "$out" --label "${name}_s${seed}" "$@" \
    > "$LOGS/${sub}_${name}_s${seed}.log" 2>&1
  echo "done $sub $name s$seed"
}
run_screen() {  # scale info rate steps batch tau_d tau_max seed
  local scale="$1" info="$2" rate="$3" steps="$4" batch="$5" td="$6" tm="$7" seed="$8"
  local out="$OUT/screen/screen_${scale}_s${seed}.json"
  [[ -f "$out" && "${FORCE:-0}" != 1 ]] && { echo "skip screen $scale s$seed"; return 0; }
  .venv/bin/python -m pim_predecoder.experiments.gemv \
    --matrix_info "$info" --matrix_rate "$rate" \
    --train_p_drift 5e-3 --train_p_row_burst 5e-3 \
    --test_p_drift 5e-3 --test_p_row_burst 5e-3 \
    --p_bits 5e-3 3e-3 1e-3 3e-4 1e-4 \
    --n_codewords 4000 --eval_chunk 2000 --n_cycles 4 \
    --train_steps "$steps" --train_batch "$batch" --hidden 24 --bp_iters 3 \
    --drift_score_threshold "$td" --drift_score_max "$tm" \
    --model_gate_threshold 0.6 \
    --seed "$seed" --eval_seed 101 \
    --out_json "$out" --label "screen_${scale}_s${seed}" \
    > "$LOGS/screen_${scale}_s${seed}.log" 2>&1
  echo "done screen $scale s$seed"
}
export -f run_1024 run_screen; export OUT LOGS N_CW FORCE

{
  for s in 1 2 3; do
    for f in 0.25 0.5 1 2 4; do
      echo "run_1024 f${f} pmis $s --test_p_drift 5e-3 --test_p_row_burst 5e-3 --p_bits 5e-3 1e-3 --llr_p_factor $f"
    done
    for k in 1 2 3 4; do
      echo "run_1024 K${k} persist $s --test_p_drift 5e-3 --test_p_row_burst 5e-3 --p_bits 5e-3 --drift_persist $k"
    done
    for b in 0 1e-3 5e-3 1e-2 2e-2; do
      echo "run_1024 b${b} burst $s --test_p_drift 5e-3 --test_p_row_burst $b --p_bits 1e-3"
    done
  done
  for s in 1 2 3 4 5 6 7 8 9 10; do
    echo "run_screen 1024 1024 16_17 600 48 0.004 0.021 $s"
    echo "run_screen 256 256 8_9 900 128 0.002 0.025 $s"
  done
} | xargs -P "$JOBS" -I{} bash -c '{}'
echo "robustness done"
