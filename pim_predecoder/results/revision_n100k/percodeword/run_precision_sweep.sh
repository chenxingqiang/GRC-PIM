#!/usr/bin/env bash
# Paired float / integer-model diagnostic on the first block of every
# published E2 stream: 10 seeds x 5 p_bit x 2 scales (scripts/paired_precision_sweep.py).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY="${PY:-.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
OUT=pim_predecoder/results/revision_n100k/percodeword/precision_sweep
mkdir -p "$OUT"
for S in 1 2 3 4 5 6 7 8 9 10; do
  for SCALE in 1024 256; do
    "$PY" -m pim_predecoder.scripts.paired_precision_sweep --scale $SCALE --seeds $S \
      > "$OUT/log_${SCALE}_s${S}.log" 2>&1 &
  done
  if (( S % 5 == 0 )); then wait; fi
done
wait
echo PPS_DONE
