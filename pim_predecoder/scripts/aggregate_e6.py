"""Aggregate E6 per-block results: pooled integer counts + hierarchical paired bootstrap.

Usage:
  python -m pim_predecoder.scripts.aggregate_e6 \
    --glob 'pim_predecoder/results/revision_n100k/e6/blocks/e6_*.json' \
    --out pim_predecoder/results/revision_n100k/e6/summary.json [--reps 10000]

Each input file is one (channel, test_k, seed) cell of per-block integer counts.
Grouping is by (channel, test_k); files are the seeds.  For every method the pooled
gain is sum(bit_errors Bp)/sum(bit_errors method); the 95% interval is a hierarchical
paired bootstrap that resamples seeds, then drift blocks within each seed, always with
the same block selection applied to Bp and every method (paired).
"""
from __future__ import annotations
import argparse, glob as globmod, json
from pathlib import Path
import numpy as np

METHODS = ["Bp", "temperature", "hist_lut", "ordered_lut", "grc"]


def load_cells(pattern):
    cells = {}
    for f in sorted(globmod.glob(pattern)):
        d = json.loads(Path(f).read_text())
        ch = d["config"]["channel"]; k = int(d["config"]["test_k"]); seed = int(d["config"]["seed"])
        cells.setdefault((ch, k), {})[seed] = d
    return cells


def block_counts(d, method):
    return np.array([b["methods"][method]["bit_errors"] for b in d["blocks"]], float)


def block_bits(d):
    return np.array([b["n_bits"] for b in d["blocks"]], float)


def pooled(cells_for_group):
    """cells_for_group: {seed: d}. Return per-method pooled errors and bits."""
    err = {m: 0.0 for m in METHODS}; bits = 0.0
    for seed, d in cells_for_group.items():
        b = block_bits(d).sum(); bits += b
        for m in METHODS:
            err[m] += block_counts(d, m).sum()
    return err, bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cells = load_cells(a.glob)
    summary = {}
    for (ch, k), seeds in sorted(cells.items()):
        seed_ids = list(seeds.keys())
        err, bits = pooled(seeds)
        ber = {m: err[m] / bits for m in METHODS}
        bp = err["Bp"]
        gains = {m: (bp / err[m] if err[m] > 0 else float("nan")) for m in METHODS}
        # hierarchical paired bootstrap
        reps = {m: [] for m in METHODS if m != "Bp"}
        for _ in range(a.reps):
            pick = rng.choice(seed_ids, size=len(seed_ids), replace=True)
            acc = {m: 0.0 for m in METHODS}; accbit = 0.0
            for s in pick:
                d = seeds[int(s)]
                nb = len(d["blocks"]); idx = rng.integers(0, nb, size=nb)
                accbit += block_bits(d)[idx].sum()
                for m in METHODS:
                    acc[m] += block_counts(d, m)[idx].sum()
            for m in METHODS:
                if m != "Bp" and acc[m] > 0:
                    reps[m].append(acc["Bp"] / acc[m])
        key = f"{ch}_K{k}"
        summary[key] = {"bits": bits, "counts": {m: err[m] for m in METHODS},
                        "ber": ber, "gain": gains, "seeds": seed_ids}
        for m in reps:
            arr = np.array(reps[m]); lo, hi = np.percentile(arr, [2.5, 97.5])
            summary[key].setdefault("ci95", {})[m] = [float(lo), float(hi)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=2))
    for key, v in summary.items():
        row = "  ".join(f"{m}:{v['gain'][m]:.2f}x[{v.get('ci95',{}).get(m,[float('nan')]*2)[0]:.2f},{v.get('ci95',{}).get(m,[float('nan')]*2)[1]:.2f}]"
                        for m in METHODS if m != "Bp")
        print(f"{key} bits={v['bits']:.0f}  {row}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
