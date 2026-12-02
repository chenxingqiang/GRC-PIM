#!/usr/bin/env bash
# Logic-only synthesis of GRC_PIM_TOP with the per-symbol buffers left as
# unmapped memory macros instead of flip-flops.
#
# run_synth.sh maps every per-symbol array (likelihood accumulators, anchors,
# the 104-bit feature word, the residual output and the acceptance score) to
# flip-flops, which is why the block area grows by ~1,860 um^2 per symbol.
# This script reads the RTL with -nomem2reg, keeps those five arrays as $mem
# cells, maps everything else to Nangate45, and reports
#   (a) the logic area outside the buffers, and
#   (b) the bit count of the buffers that were left unmapped.
# It assumes no bit-cell area: costing the buffers as SRAM is done downstream
# from (b). It is an area decomposition, not a redesign: the RTL reads these
# arrays combinationally, and a macro-based block would need a registered
# read, which is not implemented here.
#
# Usage: run_synth_mem.sh -N n_symbols [-o out.json] [-l liberty]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
VDIR="$ROOT/pim_predecoder/rtl"
LIBERTY="/tmp/lib/ng45.lib"
N_SYMBOLS=8
OUT=""
while getopts "N:o:l:" opt; do
  case "$opt" in
    N) N_SYMBOLS="$OPTARG" ;;
    o) OUT="$OPTARG" ;;
    l) LIBERTY="$OPTARG" ;;
    *) echo "usage: $0 -N n_symbols [-o out.json] [-l liberty]" >&2; exit 2 ;;
  esac
done
command -v yosys >/dev/null 2>&1 || { echo "yosys not found" >&2; exit 1; }
[ -r "$LIBERTY" ] || { echo "liberty not readable: $LIBERTY" >&2; exit 1; }
OUT="${OUT:-$VDIR/synth_mem/synth_mem_n${N_SYMBOLS}.json}"
mkdir -p "$(dirname "$OUT")"
BASE="${OUT%.json}"
LOG="$BASE.log"
SYM_IDX_W=$(python3 -c "import math,sys; print(max(1, math.ceil(math.log2(int(sys.argv[1])))))" "$N_SYMBOLS")
cd "$ROOT"

yosys -l "$LOG" -p "
read_liberty -lib $LIBERTY;
read_verilog -nomem2reg $VDIR/INT8_GEMV_MLP.v $VDIR/DRIFT_DETECTOR.v \
             $VDIR/DRIFT_DETECTOR_CODEWORD.v $VDIR/GRC_LLR_LUT.v \
             $VDIR/LLR_INT8_TO_ECC3.v $VDIR/GRC_PIM_TOP.v;
chparam -set N_SYMBOLS $N_SYMBOLS -set N_BITS $((2 * N_SYMBOLS)) -set SYM_IDX_W $SYM_IDX_W GRC_PIM_TOP;
hierarchy -top GRC_PIM_TOP;
proc; flatten; opt -full;
memory -nomap; opt;
select -set bufs c:accum_mem c:anchor_mem c:feat_mem c:gemv_mem c:sym_gate_mem;
memory_map t:\$mem_v2 @bufs %d;
opt; techmap; opt;
dfflibmap -liberty $LIBERTY;
abc -liberty $LIBERTY;
opt_clean;
tee -o $BASE.left.txt select -list t:\$mem_v2;
stat -liberty $LIBERTY;
" >/dev/null

python3 "$VDIR/synth_mem_report.py" "$LOG" "$BASE.left.txt" "$OUT" "$N_SYMBOLS"
