"""Calibrator variants against drift persistence (T = 4, 1024 symbols).

deployed  13 order-invariant features, trained at persistence 3 (../persist)
mix       13 features, persistence drawn per step from {2,3,4,5}
mixraw    13 features + 2T raw reads, persistence from {2,3,4,5}
raw3      13 features + 2T raw reads, trained at persistence 3

Prints mean error rates, the per-seed gain (B'/model, ungated), the per-seed
bit-error counts, the mean acceptance score and the deployed gate decisions.
Persistence 5 is the same channel as 4 at T = 4 (events are truncated at the
end of the read window), so it is listed only as a consistency check.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
VARIANTS = (
    ("deployed", "persist/K{K}_s*.json"),
    ("mix", "mixed/mix_K{K}_s*.json"),
    ("mixraw", "mixed/mixraw_K{K}_s*.json"),
    ("raw3", "mixed/raw3_K{K}_s*.json"),
)


def main() -> None:
    out = []
    for name, pattern in VARIANTS:
        for K in (1, 2, 3, 4, 5):
            files = sorted(ROOT.glob(pattern.format(K=K)))
            if not files:
                continue
            rows = [json.loads(f.read_text())["rows"][0] for f in files]
            bp = [r["Bp_bit_errors"] for r in rows]
            gm = [r["GEMV_ungated_bit_errors"] for r in rows]
            gains = [b / g for b, g in zip(bp, gm) if g > 0]
            rec = dict(
                variant=name, K=K, n=len(rows),
                bp_ber=mean(r["Bp_post_BER"] for r in rows),
                model_ber=mean(r["GEMV_ungated_post_BER"] for r in rows),
                gain=mean(gains) if gains else float("nan"),
                gain_sd=stdev(gains) if len(gains) > 1 else 0.0,
                bp_bit_errors=bp, model_bit_errors=gm,
                gate=mean(r["GEMV_gate"] for r in rows),
                admitted=sum(bool(r["use_gemv"]) for r in rows),
            )
            out.append(rec)
            print(f"{name:8s} K={K} B'={rec['bp_ber']:.3e} model={rec['model_ber']:.3e} "
                  f"gain={rec['gain']:.2f}+-{rec['gain_sd']:.2f} "
                  f"errors {bp} -> {gm} gate={rec['gate']:.2f} "
                  f"admitted {rec['admitted']}/{rec['n']}")
    (ROOT / "mixed_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
