"""Parse a run_synth_mem.sh log into a JSON report.

Checks that exactly the five per-symbol buffers were left unmapped, reads the
mapped logic area and flip-flop count, and records the buffer bit counts.
No bit-cell area is assumed here.
"""
from __future__ import annotations

import json
import re
import sys

# Word width of each per-symbol buffer in GRC_PIM_TOP (FIELD = 3 lanes).
BUFFER_BITS = {
    "accum_mem": 3 * 12,     # per-read likelihood accumulators
    "anchor_mem": 3 * 8,     # max-normalised int8 anchor
    "feat_mem": 13 * 8,      # 13-feature word delivered on FEAT_IN
    "gemv_mem": 3 * 8,       # calibrated output
    "sym_gate_mem": 16,      # per-symbol acceptance score (Q16)
}


def main(log: str, left_path: str, out: str, n_symbols: int) -> None:
    text = open(log).read()
    area = float(re.findall(
        r"Chip area for module \S*GRC_PIM_TOP\S*: ([0-9.]+)", text)[-1])
    left = sorted(line.strip().split("/")[-1]
                  for line in open(left_path) if line.strip())
    if left != sorted(BUFFER_BITS):
        raise SystemExit(f"unmapped memories {left} != {sorted(BUFFER_BITS)}")

    tail = text[text.rfind("Printing statistics"):]
    ff = re.findall(r"^\s+(\d+)\s+([0-9.E+]+)\s+(DFF\S*)$", tail, re.M)
    flops = sum(int(count) for count, _, _ in ff)
    flop_area = sum(float(a) for _, a, _ in ff)
    cells = re.findall(r"^\s+(\d+)\s+(?:[0-9.E+]+\s+)?cells$", tail, re.M)

    per_symbol = sum(BUFFER_BITS.values())
    report = {
        "n_symbols": n_symbols,
        "logic_area_um2_ng45": area,
        "logic_cells": int(cells[-1]) if cells else None,
        "logic_flops": flops,
        "logic_flop_area_um2_ng45": round(flop_area, 1),
        "unmapped_memories": left,
        "buffer_bits_per_symbol": BUFFER_BITS,
        "buffer_bits_all": per_symbol * n_symbols,
        "buffer_bits_without_feature_word":
            (per_symbol - BUFFER_BITS["feat_mem"]) * n_symbols,
    }
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"N={n_symbols}: logic outside buffers {area:,.0f} um2 (Nangate45), "
          f"{flops} flops; buffers {report['buffer_bits_all']:,} bit "
          f"({report['buffer_bits_without_feature_word']:,} without the feature word)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
