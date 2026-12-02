"""Net-inverted-read analysis of the read-budget grid.

A drift event starts at a uniformly drawn read s in [0, T) and inverts one bit
of a column for the reads [s, min(T, s + K)), so it covers k = min(K, T - s)
of the T reads. With per-read penalty L = ln((1 - p) / p), B' scores the true
symbol against the symbol the inverted bit points to with margin

    l(true) - l(wrong) = L * (T - 2k),

so the prior is right when k < T/2, tied at k = T/2 and confidently wrong by
m * L, m = 2k - T, when k > T/2. (If the inverted bit lands on the illegal
pair 11 no legal symbol is favoured and B' stays right.)

For every (T, K) cell this script lists the event classes, the fraction of
events that invert a strict majority of the reads, the fraction that tie, and
the mean wrong margin in reads, and puts them next to the measured B' error
rate and calibrator gain. The residual is bounded by c per lane, so it can
move the margin by at most 2c nats: `reach` is 2c / (m * L).

Stdlib only. Run from the repo root:
  python3 pim_predecoder/results/review_response/margin_analysis.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
P_BIT = 5e-3
CLIP = 2.0
L = math.log((1 - P_BIT) / P_BIT)


def event_classes(T: int, K: int) -> dict:
    ks = [min(K, T - s) for s in range(T)]
    ms = [2 * k - T for k in ks]
    wrong = [m for m in ms if m > 0]
    return dict(
        covered_reads=ks,
        frac_majority=len(wrong) / T,
        frac_tie=sum(m == 0 for m in ms) / T,
        mean_wrong_margin_reads=mean(wrong) if wrong else 0.0,
        min_wrong_margin_reads=min(wrong) if wrong else 0,
    )


def measured(pattern: str) -> dict | None:
    files = sorted(ROOT.glob(pattern))
    if not files:
        return None
    bp, gm, gains = [], [], []
    for f in files:
        r = json.loads(f.read_text())["rows"][0]
        g = r.get("GEMV_ungated_post_BER", r["GEMV_post_BER"])
        bp.append(r["Bp_post_BER"])
        gm.append(g)
        if g > 0:
            gains.append(r["Bp_post_BER"] / g)
    return dict(n=len(files), bp=mean(bp), gemv=mean(gm),
                gain=mean(gains) if gains else float("nan"),
                gain_sd=stdev(gains) if len(gains) > 1 else 0.0)


# (label, T, K as simulated, training persistence, result pattern)
CELLS = [
    ("T4 K1", 4, 1, 3, "persist/K1_s*.json"),
    ("T4 K2", 4, 2, 3, "persist/K2_s*.json"),
    ("T4 K3", 4, 3, 3, "grid/grid_T4_K3_s*.json"),
    ("T5 K3", 5, 3, 3, "grid/grid_T5_K3_s*.json"),
    ("T6 K3", 6, 3, 3, "grid/grid_T6_K3_s*.json"),
    ("T8 K3", 8, 3, 3, "grid/grid_T8_K3_s*.json"),
    ("T4 K5", 4, 5, 5, "grid/grid_T4_K5m_s*.json"),
    ("T5 K5", 5, 5, 5, "grid/grid_T5_K5m_s*.json"),
    ("T6 K5", 6, 5, 5, "grid/grid_T6_K5m_s*.json"),
    ("T8 K5", 8, 5, 5, "grid/grid_T8_K5m_s*.json"),
]


def main() -> None:
    rows = []
    print(f"L = ln((1-p)/p) = {L:.2f} nat at p = {P_BIT:g}; "
          f"residual reach 2c = {2 * CLIP:.1f} nat")
    print("cell    reads covered            maj   tie   mean m  reach   "
          "B' BER     gain")
    for label, T, K, trained, pattern in CELLS:
        ev = event_classes(T, K)
        ms = measured(pattern)
        if ms is None:
            continue
        m = ev["mean_wrong_margin_reads"]
        reach = (2 * CLIP) / (m * L) if m > 0 else float("nan")
        rows.append(dict(label=label, T=T, K=K, trained_persistence=trained,
                         **ev, reach=reach, **ms))
        print(f"{label:7s} {str(ev['covered_reads']):24s} "
              f"{ev['frac_majority']:.2f}  {ev['frac_tie']:.2f}  "
              f"{m:5.2f}  {reach:6.2f}  {ms['bp']:.2e}  "
              f"{ms['gain']:.2f}+-{ms['gain_sd']:.2f}")
    out = ROOT / "margin_summary.json"
    out.write_text(json.dumps(dict(p_bit=P_BIT, penalty_nat=L, clip=CLIP,
                                   rows=rows), indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
