"""Aggregate the multi-seed neural-BP sweep into mean +/- s.d. per operating point.

Reads results/revision_n100k/nbp/neural_bp_1024_s{S}_st{STEPS}.json and prints
a per-p_bit summary plus a ready LaTeX table body. The per-seed gain is
BER_BP / BER_NBP computed within each seed, then averaged, matching the
manuscript's other baseline tables (mean of per-seed ratios, not ratio of
means).
"""
from __future__ import annotations

import glob
import json
import math
import sys
from statistics import mean, pstdev


def sci(x: float) -> str:
    if x <= 0:
        return "0"
    e = math.floor(math.log10(x))
    return rf"${x / 10 ** e:.2f}\times10^{{{e}}}$"


def main(pattern: str) -> None:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files match {pattern}")
    per_seed = [json.loads(open(f).read()) for f in files]
    seeds = [d["seed"] for d in per_seed]
    p_bits = [r["p_bit"] for r in per_seed[0]["rows"]]
    print(f"seeds={seeds} files={len(files)} params={per_seed[0]['n_params']}")

    all_gains = []
    print("% --- multi-seed 1024 table body (mean +/- s.d.) ---")
    for p in p_bits:
        bp = [next(r for r in d["rows"] if r["p_bit"] == p)["Bp_post_BER"]
              for d in per_seed]
        nbp = [next(r for r in d["rows"] if r["p_bit"] == p)["NBP_post_BER"]
               for d in per_seed]
        gains = [b / n for b, n in zip(bp, nbp) if n > 0]
        all_gains += gains
        gm, gs = mean(gains), (pstdev(gains) if len(gains) > 1 else 0.0)
        print(f"${p:g}$ & {sci(mean(bp))} & {sci(mean(nbp))} & "
              f"${gm:.2f}\\pm{gs:.2f}\\times$ \\\\")
    print(f"% overall gain mean={mean(all_gains):.3f} "
          f"min={min(all_gains):.3f} max={max(all_gains):.3f} "
          f"n={len(all_gains)}")
    # headline point
    p5 = 5e-3
    bp5 = [next(r for r in d["rows"] if r["p_bit"] == p5)["Bp_post_BER"]
           for d in per_seed]
    nbp5 = [next(r for r in d["rows"] if r["p_bit"] == p5)["NBP_post_BER"]
            for d in per_seed]
    g5 = [b / n for b, n in zip(bp5, nbp5)]
    print(f"% @5e-3: gain mean={mean(g5):.3f} s.d.={pstdev(g5):.3f} "
          f"per-seed={[round(x, 3) for x in g5]}")


if __name__ == "__main__":
    pat = sys.argv[1] if len(sys.argv) > 1 else \
        "pim_predecoder/results/revision_n100k/nbp/neural_bp_1024_s*_st800.json"
    main(pat)
