"""Area of GRC_PIM_TOP with the per-symbol buffers costed as memory macros.

Combines two syntheses of the same RTL at each codeword size:
  synth_scale/synth_n{N}.json   everything mapped to flip-flops (run_synth.sh)
  synth_mem/synth_mem_n{N}.json logic only, the five per-symbol buffers left
                                as unmapped macros (run_synth_mem.sh)

The logic-only area is projected to 40 nm exactly like the full block
(NAND2-equivalent count, 60 % placement utilisation, weight bank added). The
buffers are then added at an *assumed* effective area per bit, i.e. bit cell
plus the macro's periphery. No memory compiler was run and no bit-cell value
is taken from a library: BIT_UM2 are stated assumptions that bracket a small
macro, and the break-even column gives the bit area at which the block reaches
TARGET of the decoder, so the reader can substitute a real macro.

Stdlib only. Run from the repo root:
  python3 pim_predecoder/rtl/synth_mem_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path

RTL = Path(__file__).resolve().parent
NAND2_NG45 = 0.798
NAND2_40 = 0.65
UTIL = 0.60
WEIGHT_BANK_40 = 6000.0          # um^2, as in run_synth.sh
DECODER_MM2 = 0.8
BIT_UM2 = (0.5, 1.0)             # assumed effective um^2 per bit at 40 nm
TARGET = 0.10                    # fraction of the decoder for the break-even


def logic_40nm_um2(area_ng45: float) -> float:
    return area_ng45 / NAND2_NG45 * NAND2_40 / UTIL + WEIGHT_BANK_40


def main() -> None:
    rows = []
    for n in (8, 32, 128, 288, 1088):
        mem_path = RTL / "synth_mem" / f"synth_mem_n{n}.json"
        if not mem_path.exists():
            continue
        mem = json.loads(mem_path.read_text())
        full = json.loads((RTL / "synth_scale" / f"synth_n{n}.json").read_text())
        full_mm2 = full["total_area_mm2_40nm"]
        logic_mm2 = logic_40nm_um2(mem["logic_area_um2_ng45"]) / 1e6
        bits_all = mem["buffer_bits_all"]
        bits_core = mem["buffer_bits_without_feature_word"]
        row = dict(
            n_symbols=n,
            flipflop_block_mm2_40nm=full_mm2,
            logic_only_mm2_40nm=round(logic_mm2, 5),
            buffer_share_of_flipflop_block=round(1 - logic_mm2 / full_mm2, 4),
            buffer_bits_all=bits_all,
            buffer_bits_without_feature_word=bits_core,
            ff_cost_um2_per_buffer_bit_40nm=round(
                (full_mm2 - logic_mm2) * 1e6 / bits_all, 2),
            breakeven_um2_per_bit_all=round(
                (TARGET * DECODER_MM2 - logic_mm2) * 1e6 / bits_all, 3),
            breakeven_um2_per_bit_without_feature_word=round(
                (TARGET * DECODER_MM2 - logic_mm2) * 1e6 / bits_core, 3),
        )
        for b in BIT_UM2:
            row[f"total_mm2_all_at_{b}"] = round(logic_mm2 + bits_all * b / 1e6, 4)
            row[f"total_mm2_core_at_{b}"] = round(logic_mm2 + bits_core * b / 1e6, 4)
        rows.append(row)
        print(f"N={n:5d}  flip-flop block {full_mm2:.3f} mm2 "
              f"({full_mm2 / DECODER_MM2:.0%} of decoder) | logic only "
              f"{logic_mm2:.4f} mm2 ({logic_mm2 / DECODER_MM2:.1%}) | buffers "
              f"{row['buffer_share_of_flipflop_block']:.0%} of the block, "
              f"{bits_all:,} bit ({bits_core:,} w/o feature word), "
              f"{row['ff_cost_um2_per_buffer_bit_40nm']} um2/bit as flip-flops")
        for b in BIT_UM2:
            ta, tc = row[f"total_mm2_all_at_{b}"], row[f"total_mm2_core_at_{b}"]
            print(f"         at {b} um2/bit: {ta:.3f} mm2 ({ta / DECODER_MM2:.0%}) "
                  f"all buffers, {tc:.3f} mm2 ({tc / DECODER_MM2:.0%}) without the feature word")
        print(f"         break-even for {TARGET:.0%} of the decoder: "
              f"{row['breakeven_um2_per_bit_all']} um2/bit (all), "
              f"{row['breakeven_um2_per_bit_without_feature_word']} um2/bit (w/o feature word)")
    out = RTL / "synth_mem" / "summary.json"
    out.write_text(json.dumps(dict(
        assumptions=dict(nand2_um2_40nm=NAND2_40, pr_utilisation=UTIL,
                         weight_bank_um2_40nm=WEIGHT_BANK_40,
                         decoder_mm2_40nm=DECODER_MM2,
                         assumed_effective_bit_um2=list(BIT_UM2),
                         breakeven_target_fraction_of_decoder=TARGET),
        rows=rows), indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
