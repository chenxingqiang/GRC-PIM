"""Summarise the stationary-channel runs (run_stationary.sh) into stationary_summary.json.

Variants (T=4, persistence 3, 1024 symbols, p_bit=5e-3, 20,000 codewords per seed, seeds 1-3, gates open):
  pre13    13 features, trained and tested on the stationary channel
  preraw   13 features + 2T raw reads, trained and tested on the stationary channel
  xfer13   deployed model (trained on the default channel), tested stationary
  xferraw  raw-read model trained on the default channel, tested stationary
Gain is the per-seed ratio of B' to model bit errors, mean and sample s.d.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
VARIANTS = ("pre13", "preraw", "precap", "pretim", "xfer13", "xferraw")


def main() -> None:
    out = {}
    for v in VARIANTS:
        files = sorted((ROOT / "stationary").glob(f"{v}_s[0-9].json"))
        rows = [json.loads(p.read_text())["rows"][0] for p in files]
        gains = [r["Bp_bit_errors"] / r["GEMV_ungated_bit_errors"] for r in rows]
        out[v] = dict(
            n=len(rows),
            bp_ber=mean(r["Bp_post_BER"] for r in rows),
            model_ber=mean(r["GEMV_ungated_post_BER"] for r in rows),
            gain=mean(gains), gain_sd=stdev(gains),
            per_seed=[round(g, 3) for g in gains],
            gate=mean(r["GEMV_gate"] for r in rows),
            drift=mean(r["drift_score"] for r in rows),
        )
        o = out[v]
        print(f"{v:8s} n={o['n']} B'={o['bp_ber']:.3e} model={o['model_ber']:.3e} "
              f"gain={o['gain']:.2f}+-{o['gain_sd']:.2f} {o['per_seed']} "
              f"gate={o['gate']:.2f} drift={o['drift']:.4f}")
    (ROOT / "stationary_summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
