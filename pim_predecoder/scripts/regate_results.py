"""Re-apply the drift band to replayed result files.

After ``replay_drift_eq7.py`` has rewritten ``drift_score`` on the Eq. (7)
scale, the gate decision stored in each row (``use_gemv``) still reflects the
band the run was executed with on the superseded statistic. The gates enter
the result only through the indicators ``tau_d <= d <= tau_d_max`` and
``gbar >= tau_g``, so the decision any band would have produced follows by
composition: an admitted point reports the calibrator's ungated outcome and a
rejected point reports B' exactly (the same rule ``experiments/gemv.py``
applies at run time). This script does that composition in place and records
the change.

For a row whose new decision is *open* the ungated outcome must be available.
Runs made after the ``GEMV_ungated_*`` fields were added carry it; a row whose
stored decision was open already holds it in ``GEMV_post*``; otherwise the
forced-open companion run (``*_ungated_full.json``) of the same seed and
stream is consulted, as ``result_data._ungated_value`` does. If none exists the
row is left open only if it was open before, and the file is reported.

Usage (from the repository root)::

    python3 -m pim_predecoder.scripts.regate_results --scale 1024 \
        --tau_d 0.004 --tau_d_max 0.021 --glob 'pim_predecoder/results/revision_n100k/recal/E2_1024_*.json' --write
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

GEMV_FIELDS = ("GEMV_post", "GEMV_post_BER", "GEMV_iters",
               "GEMV_symbol_errors", "GEMV_bit_errors")
BP_OF = {"GEMV_post": "Bp_post", "GEMV_post_BER": "Bp_post_BER",
         "GEMV_iters": "Bp_iters", "GEMV_symbol_errors": "Bp_symbol_errors",
         "GEMV_bit_errors": "Bp_bit_errors"}


def _ungated_fields(row: dict, companion_row: dict | None) -> dict | None:
    """Return the calibrator's forced-open values for the five GEMV fields."""
    out = {}
    for f in GEMV_FIELDS:
        uf = f.replace("GEMV_post", "GEMV_ungated_post") if f.startswith("GEMV_post") \
            else f.replace("GEMV_", "GEMV_ungated_")
        if uf in row:
            out[f] = row[uf]
    if len(out) == len(GEMV_FIELDS):
        return out
    if row.get("use_gemv"):
        return {f: row.get(f) for f in GEMV_FIELDS}
    if companion_row is not None:
        return {f: companion_row.get(f) for f in GEMV_FIELDS}
    return None


def regate_file(path: Path, tau_d: float | None, tau_d_max: float | None,
                tau_g: float | None, write: bool) -> dict:
    blob = json.loads(path.read_text())
    if blob.get("drift_score_definition") != "eq7_consecutive_cycle_disagreement":
        return {"file": str(path), "skipped": "not replayed"}
    if blob.get("drift_score_threshold") is None and blob.get("drift_score_max") is None:
        # Diagnostic run executed with the drift gate disabled (e.g. the
        # p_drift sweep or the ungated E5 runs): the band must not be applied
        # retroactively, the scores alone were re-derived.
        return {"file": str(path), "skipped": "run had no drift band"}
    companion = None
    cand = path.with_name(path.stem + "_ungated_full.json")
    if cand.exists():
        companion = {r["p_bit"]: r for r in json.loads(cand.read_text())["rows"]}
    # The acceptance gate keeps the file's own threshold unless overridden.
    if tau_g is None:
        tau_g = blob.get("model_gate_threshold")
    # A run executed with only the lower bound (the upper-bound ablation of
    # the device-model cross-check) keeps that configuration: re-place the
    # bound it had, do not add the one it deliberately lacked.
    had_max = blob.get("drift_score_max") is not None
    if "drift_band_regated" in blob:
        had_max = blob["drift_band_regated"].get("had_max", had_max)
    if not had_max:
        tau_d_max = None
    changes = []
    unresolved = []
    for row in blob["rows"]:
        if row.get("use_gemv") is None:
            continue
        d = row["drift_score"]
        g = row.get("GEMV_gate")
        use = True
        if tau_d is not None and d < tau_d:
            use = False
        if tau_d_max is not None and d > tau_d_max:
            use = False
        if tau_g is not None and g is not None and g < tau_g:
            use = False
        old = bool(row["use_gemv"])
        if use == old:
            continue
        if use:
            vals = _ungated_fields(row, companion.get(row["p_bit"]) if companion else None)
            if vals is None or any(v is None for v in vals.values()):
                unresolved.append(row["p_bit"])
                continue
        else:
            # Preserve the ungated outcome before overwriting with B'.
            for f in GEMV_FIELDS:
                uf = f.replace("GEMV_post", "GEMV_ungated_post") if f.startswith("GEMV_post") \
                    else f.replace("GEMV_", "GEMV_ungated_")
                row.setdefault(uf, row.get(f))
            vals = {f: row.get(BP_OF[f]) for f in GEMV_FIELDS}
        for f, v in vals.items():
            if v is not None:
                row[f] = v
        row["use_gemv"] = use
        changes.append((row["p_bit"], old, use))
    blob["drift_score_threshold"] = tau_d
    blob["drift_score_max"] = tau_d_max
    if tau_g is not None:
        blob["model_gate_threshold"] = tau_g
    for row in blob["rows"]:
        row["drift_score_max"] = tau_d_max
    blob["drift_band_regated"] = {"tau_d": tau_d, "tau_d_max": tau_d_max,
                                  "had_max": had_max,
                                  "changes": [list(c) for c in changes]}
    if write:
        path.write_text(json.dumps(blob, indent=2) + "\n")
    return {"file": str(path), "changes": changes, "unresolved": unresolved}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--glob", action="append", required=True)
    ap.add_argument("--tau_d", type=float, required=True)
    ap.add_argument("--tau_d_max", type=float, required=True)
    ap.add_argument("--tau_g", type=float, default=None,
                    help="leave unset to keep each file's own tau_g")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    files = []
    for g in args.glob:
        files += sorted(glob.glob(g, recursive=True))
    n_changed = 0
    bad = 0
    for f in files:
        r = regate_file(Path(f), args.tau_d, args.tau_d_max, args.tau_g, args.write)
        if "skipped" in r:
            print(f"[skip] {f}: {r['skipped']}")
            continue
        if r["unresolved"]:
            bad += 1
            print(f"[UNRESOLVED] {f}: cannot open gate at p_bit {r['unresolved']}")
        if r["changes"]:
            n_changed += 1
            print(f"[regate] {f}: " + ", ".join(
                f"p={p:.0e} {'open' if o else 'closed'}->{'open' if n else 'closed'}"
                for p, o, n in r["changes"]))
    print(f"{len(files)} files, {n_changed} with changed decisions, {bad} unresolved")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
