"""Summarise the paired float / integer-model sweep (paired_precision_sweep.py).

For each scale and p_bit, over the ten seeds: mean BER (SER at 256) of the
float anchor, float hybrid, integer anchor and integer hybrid; per-seed
gains; float and integer acceptance counts; how often the integer hybrid
is worse than its own anchor; and the residual/anchor magnitude ratio that
explains it. Writes ``precision_sweep/summary.json`` and prints a table.

    .venv/bin/python -m pim_predecoder.scripts.paired_precision_summary
"""
from __future__ import annotations

import glob
import json
import statistics as st
from pathlib import Path

from pim_predecoder.paths import RESULTS

SWEEP = RESULTS / "revision_n100k" / "percodeword" / "precision_sweep"


def _ms(v):
    """Mean and s.d. over the finite entries; zero-error blocks give inf ratios."""
    f = [x for x in v if x == x and abs(x) != float("inf")]
    if not f:
        return (float("nan"), 0.0, 0)
    return (st.mean(f), st.stdev(f) if len(f) > 1 else 0.0, len(f))


def summarise(d: Path = SWEEP) -> dict:
    out = {}
    for scale in (1024, 256):
        metric = "BER" if scale == 1024 else "SER"
        files = sorted(glob.glob(str(d / f"pps_{scale}_s*.json")))
        by_p: dict[float, list[dict]] = {}
        for f in files:
            j = json.loads(Path(f).read_text())
            for r in j["rows"]:
                by_p.setdefault(r["p_bit"], []).append(r)
        agg = {}
        for p, rows in sorted(by_p.items(), reverse=True):
            g = lambda name: [r["paths"][name][metric] for r in rows]  # noqa: E731
            fa, fh, ia, ih = g("float_anchor"), g("float_hybrid"), g("int8_anchor"), g("int8_hybrid")
            sa, sh = g("sat3_anchor"), g("sat3_hybrid")
            has_v2 = all("v2_anchor" in r["paths"] for r in rows)
            va, vh = (g("v2_anchor"), g("v2_hybrid")) if has_v2 else ([], [])
            ratio = lambda a, b: [x / y if y > 0 else float("inf") for x, y in zip(a, b)]  # noqa: E731
            agg[f"{p:.0e}"] = dict(
                n_seeds=len(rows), metric=metric,
                float_anchor=_ms(fa), float_hybrid=_ms(fh),
                int8_anchor=_ms(ia), int8_hybrid=_ms(ih),
                sat3_anchor=_ms(sa), sat3_hybrid=_ms(sh),
                float_gain_seeds=ratio(fa, fh), int_gain_seeds=ratio(ia, ih),
                int_anchor_over_float_anchor=_ms(ratio(ia, fa)),
                int_hybrid_over_float_hybrid=_ms(ratio(ih, fh)),
                float_accept=sum(r["float_accept"] for r in rows),
                int_accept=sum(r["int_accept"] for r in rows),
                both_accept=sum(r["both_accept"] for r in rows),
                words=2000 * len(rows),
                int_hybrid_worse_than_int_anchor=sum(1 for a, b in zip(ia, ih) if b > a),
                int_hybrid_worse_than_float_hybrid=sum(1 for a, b in zip(fh, ih) if b > a),
                drift_band_disagreements=sum(r["drift_band_disagreements"] for r in rows),
                residual_over_anchor_float=_ms([r["residual_abs_mean_float"] / r["anchor_abs_mean_float"] for r in rows]),
                residual_over_anchor_int=_ms([r["residual_abs_mean_int"] / r["anchor_abs_mean_int"] for r in rows]),
                argmax_flip_float=_ms([r["argmax_flip_float"] for r in rows]),
                argmax_flip_int=_ms([r["argmax_flip_int"] for r in rows]),
                float_score_mean=_ms([r["float_score_mean"] for r in rows]),
                int_score_mean=_ms([r["int_score_mean"] for r in rows]),
            )
            if has_v2:
                bits = lambda name: sum(r["paths"][name]["bit_errors"] for r in rows)  # noqa: E731
                agg[f"{p:.0e}"].update(
                    v2_anchor=_ms(va), v2_hybrid=_ms(vh),
                    v2_anchor_over_float_anchor=_ms(ratio(va, fa)),
                    v2_hybrid_over_float_hybrid=_ms(ratio(vh, fh)),
                    v2_pooled_anchor_bits_over_float=bits("v2_anchor") / max(bits("float_anchor"), 1),
                    v2_pooled_hybrid_bits_over_float=bits("v2_hybrid") / max(bits("float_hybrid"), 1),
                    v2_accept=sum(r["v2_accept"] for r in rows),
                    v2_float_gate_disagree=sum(r["v2_float_disagree"] for r in rows),
                    v2_hybrid_worse_than_float_hybrid=sum(1 for a, b in zip(fh, vh) if b > a),
                    v2_hybrid_better_than_float_hybrid=sum(1 for a, b in zip(fh, vh) if b < a),
                    v2_residual_abs_mean_nat=_ms([r["v2_residual_abs_mean_nat"] for r in rows]),
                    v2_argmax_flip=_ms([r["v2_argmax_flip"] for r in rows]),
                )
        out[str(scale)] = agg
        print(f"=== {scale}-symbol ({metric}), {len(files)} seeds x first 2,000-codeword block ===")
        print("p_bit   F-anchor  F-hybrid  I-anchor  I-hybrid | acc F/I (of n) | I-hyb worse than I-anc | |res|/|anc| F / I | flip F / I")
        for p, a in agg.items():
            n = 2000 * a["n_seeds"]
            print(f"{p:>6}  {a['float_anchor'][0]:.2e}  {a['float_hybrid'][0]:.2e}  {a['int8_anchor'][0]:.2e}  {a['int8_hybrid'][0]:.2e} | "
                  f"{a['float_accept']}/{a['int_accept']} ({n}) | {a['int_hybrid_worse_than_int_anchor']}/{a['n_seeds']} seeds | "
                  f"{a['residual_over_anchor_float'][0]:.3f} / {a['residual_over_anchor_int'][0]:.1f} | "
                  f"{a['argmax_flip_float'][0]:.4f} / {a['argmax_flip_int'][0]:.3f}")
        if all("v2_hybrid" in a for a in agg.values()):
            print("p_bit   V2-anchor V2-hybrid | V2/F anchor (pooled bits) V2/F hybrid (pooled bits) | acc F/V2 disagree | blocks V2 worse/better")
            for p, a in agg.items():
                print(f"{p:>6}  {a['v2_anchor'][0]:.2e}  {a['v2_hybrid'][0]:.2e} | {a['v2_pooled_anchor_bits_over_float']:.4f}                  {a['v2_pooled_hybrid_bits_over_float']:.4f}                 | "
                      f"{a['float_accept']}/{a['v2_accept']} {a['v2_float_gate_disagree']} | {a['v2_hybrid_worse_than_float_hybrid']}/{a['v2_hybrid_better_than_float_hybrid']}")
        print()
    (d / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    summarise()
