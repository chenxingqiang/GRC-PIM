"""Pool order_diagnostic_s{1,2,3}.json into order_summary.json.

Per read order: symbol error rate after decoding and gain over B' (mean and
sample s.d. of per-seed ratios) for the deployed and the raw-read model, and
the pooled prior error rate of the tied class (pattern 0011).
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
TIES = ("0011", "1100")


def summarise(stem: str, out_name: str) -> None:
    runs = [json.loads(p.read_text())
            for p in sorted(ROOT.glob(f"{stem}_s[0-9]*.json"))]
    if not runs:
        return
    CLASSES = tuple(runs[0]["tally"]["forward"]["bprime"])
    print(f"== {stem}")
    out = dict(seeds=[r["seed"] for r in runs],
               codewords_per_seed=runs[0]["blocks"] * runs[0]["block_size"])
    for order in ("forward", "reversed"):
        ser = {}
        for path in ("bprime", "deployed", "raw"):
            ser[path] = [sum(r["tally"][order][path][c]["post_err"] for c in CLASSES)
                         / sum(r["tally"][order][path][c]["n"] for c in CLASSES)
                         for r in runs]
        rec = {}
        for path in ("deployed", "raw"):
            g = [b / x for b, x in zip(ser["bprime"], ser[path])]
            rec[path] = dict(gain=mean(g), gain_sd=stdev(g),
                             per_seed=[round(x, 3) for x in g])
        for path in ("bprime", "deployed", "raw"):
            n = sum(r["tally"][order][path][c]["n"]
                    for r in runs for c in TIES if c in CLASSES)
            e = sum(r["tally"][order][path][c]["prior_err"]
                    for r in runs for c in TIES if c in CLASSES)
            rec[f"tie_prior_error_{path}"] = e / n
        out[order] = rec
        print(order, {k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in rec.items()})
    (ROOT / out_name).write_text(json.dumps(out, indent=2))


def main() -> None:
    summarise("order_diagnostic", "order_summary.json")
    summarise("order_diagnostic_stationary", "order_summary_stationary.json")


if __name__ == "__main__":
    main()
