"""Replay archived evaluation streams and re-score them with Eq. (7).

Why this exists
---------------
Until this revision ``core.gemv_calibrator.global_drift_score`` returned
``4 * var`` over the cycle axis, whereas the manuscript's Eq. (7), the released
RTL (``DRIFT_DETECTOR_CODEWORD``) and its bit-accurate model
(``hw.llr.hw_drift_score_q16``) all use the consecutive-cycle disagreement
rate. The two statistics are not rescalings of each other (their ratio varies
from about 1.5 to 2.4 with the channel), so every archived drift score, and
every threshold calibrated on it, has to be re-derived on the statistic the
hardware actually gates on.

The drift score is a function of the noisy read stream only. Every archived
run draws that stream from one seeded generator in a fixed order (codeword
info symbols, then channel noise, block by block), and neither the decoder nor
the calibrator consumes NumPy randomness, so the stream can be regenerated
exactly without re-running any decoding. This script does that, and proves
the replay is exact by recomputing the superseded ``4 * var`` statistic and
checking it against the value stored in the file before it writes anything.

What it writes (with ``--write``)
---------------------------------
Per operating-point row:

* ``drift_score``            Eq. (7), codeword-weighted mean over blocks
* ``drift_score_sd``         across-block s.d. of the Eq. (7) block scores
* ``drift_score_blocks``     per-block Eq. (7) scores
* ``drift_score_cw_sd``      across-codeword s.d. (per-codeword granularity)
* ``drift_score_cw_min`` / ``drift_score_cw_max``
* ``drift_score_legacy_var4``  the value the file held before replay

Top level: ``drift_score_definition = "eq7_consecutive_cycle_disagreement"``
and ``drift_score_replay`` with the verification result. The gate decision
(``use_gemv``) is *not* touched here; ``regate_results.py`` applies the
re-placed band afterwards.

Usage (from the repository root)::

    python3 -m pim_predecoder.scripts.replay_drift_eq7 FILE.json [...] [--write]
    python3 -m pim_predecoder.scripts.replay_drift_eq7 --glob 'pim_predecoder/results/revision_n100k/recal/*.json' --write

The aihwkit channel needs the interpreter that has aihwkit installed; pass
``--python`` or set ``AIHW_PY`` and the script re-executes itself there.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from pim_predecoder.core.codec import GF, encode, load_HG
from pim_predecoder.core.gemv_calibrator import (
    global_drift_score,
    global_drift_score_legacy_var4,
)
from pim_predecoder.core.noise3d import (
    apply_pim_noise_3d,
    apply_pim_noise_aihwkit,
    apply_pim_noise_conductance,
)

REPO = Path(__file__).resolve().parent.parent.parent
DEFINITION = "eq7_consecutive_cycle_disagreement"


def _per_codeword_eq7(noisy_3d: np.ndarray) -> np.ndarray:
    """Eq. (7) evaluated per codeword, shape (B,)."""
    return np.not_equal(noisy_3d[:, 1:, :], noisy_3d[:, :-1, :]).mean(axis=(1, 2))


def replay(meta: dict, rows: list[dict], hg_cache: dict,
           tol: float = 2e-6) -> dict:
    """Regenerate the stream of one result file and score it.

    Returns a dict with per-row replay results and the verification verdict.
    """
    info_len = int(meta["matrix_info"])
    rate = meta["matrix_rate"]
    key = (info_len, rate)
    if key not in hg_cache:
        hg_cache[key] = load_HG(repo_root=str(REPO), info_length=info_len,
                                rate=rate)
    _, G = hg_cache[key]

    n_cw = int(meta["n_codewords"])
    n_cycles = int(meta.get("n_cycles") or 4)
    seed = meta.get("eval_seed")
    if seed is None:
        seed = meta.get("seed")
    if seed is None:
        # Older result files record neither key; their runs used the seed in
        # the file name (``..._s3_...``) for the stream, and 1 if there is none.
        m = re.search(r"_s(\d+)(?:_|\.|$)", str(meta.get("_path", "")))
        seed = int(m.group(1)) if m else 1
    chunk = meta.get("eval_chunk")
    block = int(chunk) if chunk else n_cw
    block = max(1, min(block, n_cw))
    channel = meta.get("channel", "synthetic") or "synthetic"
    cond = dict(meta.get("cond_params") or {})
    p_drift = float(meta.get("test_p_drift", 0.0) or 0.0)
    p_burst = float(meta.get("test_p_row_burst", 0.0) or 0.0)
    persist = int(meta.get("drift_persist", 3) or 3)

    rng = np.random.default_rng(int(seed))
    out_rows = []
    max_err = 0.0
    for row in rows:
        p = float(row["p_bit"])
        legacy_blocks, eq7_blocks, weights = [], [], []
        cw_scores = []
        done = 0
        while done < n_cw:
            size = min(block, n_cw - done)
            info = rng.integers(0, GF, size=(size, G.shape[0]))
            if channel == "conductance":
                clean = encode(info, G)
                noisy = apply_pim_noise_conductance(
                    clean, n_cycles=n_cycles, rng=rng, **cond)
            elif channel == "aihwkit":
                clean = encode(info, G)
                noisy = apply_pim_noise_aihwkit(
                    clean, n_cycles=n_cycles, rng=rng, **cond)
            else:
                # Both drift statistics see only flips_t XOR flips_{t+1}
                # (respectively the per-position variance of the flips), so
                # the clean codeword cancels; the info draw above keeps the
                # generator state identical to the archived run and the
                # encode is skipped. Verified in tests/test_scripts_replay.py.
                zeros = np.zeros((size, G.shape[1]), dtype=np.int64)
                noisy = apply_pim_noise_3d(
                    zeros, n_cycles=n_cycles, p_indep=p, p_drift=p_drift,
                    drift_persist=persist, p_row_burst=p_burst, rng=rng)
            legacy_blocks.append(global_drift_score_legacy_var4(noisy))
            eq7_blocks.append(global_drift_score(noisy))
            cw_scores.append(_per_codeword_eq7(noisy))
            weights.append(size)
            done += size

        w = np.asarray(weights, dtype=np.float64)
        legacy_mean = float(np.average(legacy_blocks, weights=w))
        stored = row.get("drift_score_legacy_var4", row.get("drift_score"))
        err = abs(legacy_mean - float(stored)) if stored is not None else float("nan")
        max_err = max(max_err, err) if err == err else max_err
        blocks_ok = True
        stored_blocks = row.get("drift_score_blocks_legacy_var4",
                                None if "drift_score_legacy_var4" in row
                                else row.get("drift_score_blocks"))
        if stored_blocks:
            sb = np.asarray(stored_blocks, dtype=np.float64)
            if sb.shape[0] == len(legacy_blocks):
                blocks_ok = bool(np.max(np.abs(sb - np.asarray(legacy_blocks))) < tol)
            else:
                blocks_ok = False
        cw = np.concatenate(cw_scores)
        eq7 = np.asarray(eq7_blocks)
        out_rows.append({
            "p_bit": p,
            "legacy_var4_replayed": legacy_mean,
            "legacy_var4_stored": stored,
            "legacy_abs_err": err,
            "legacy_blocks_match": blocks_ok,
            "eq7_mean": float(np.average(eq7, weights=w)),
            "eq7_sd": float(np.std(eq7, ddof=1)) if len(eq7) > 1 else 0.0,
            "eq7_blocks": [round(float(x), 7) for x in eq7],
            "eq7_cw_sd": float(np.std(cw, ddof=1)) if cw.size > 1 else 0.0,
            "eq7_cw_min": float(cw.min()),
            "eq7_cw_max": float(cw.max()),
            "eq7_cw_q01": float(np.quantile(cw, 0.01)),
            "eq7_cw_q99": float(np.quantile(cw, 0.99)),
            "legacy_blocks_replayed": [round(float(x), 7) for x in legacy_blocks],
        })
    verified = all(
        (r["legacy_abs_err"] == r["legacy_abs_err"] and r["legacy_abs_err"] < tol)
        and r["legacy_blocks_match"] for r in out_rows)
    return {"rows": out_rows, "verified": verified, "max_abs_err": max_err,
            "seed": int(seed), "block": block, "channel": channel}


def apply(path: Path, rep: dict, write: bool) -> None:
    blob = json.loads(path.read_text())
    for row, r in zip(blob["rows"], rep["rows"]):
        if "drift_score_legacy_var4" not in row:
            row["drift_score_legacy_var4"] = row.get("drift_score")
            if row.get("drift_score_blocks"):
                row["drift_score_blocks_legacy_var4"] = row["drift_score_blocks"]
        row["drift_score"] = r["eq7_mean"]
        row["drift_score_sd"] = r["eq7_sd"]
        row["drift_score_blocks"] = r["eq7_blocks"]
        row["drift_score_cw_sd"] = r["eq7_cw_sd"]
        row["drift_score_cw_min"] = r["eq7_cw_min"]
        row["drift_score_cw_max"] = r["eq7_cw_max"]
        row["drift_score_cw_q01"] = r["eq7_cw_q01"]
        row["drift_score_cw_q99"] = r["eq7_cw_q99"]
    blob["drift_score_definition"] = DEFINITION
    blob["drift_score_replay"] = {
        "verified_against_legacy_var4": rep["verified"],
        "max_abs_err": rep["max_abs_err"],
        "stream_seed": rep["seed"],
        "block": rep["block"],
    }
    if write:
        path.write_text(json.dumps(blob, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--glob", action="append", default=[])
    ap.add_argument("--write", action="store_true",
                    help="rewrite the files in place (only if replay verified)")
    ap.add_argument("--force", action="store_true",
                    help="write even if the legacy check fails")
    ap.add_argument("--python", default=os.environ.get("AIHW_PY"),
                    help="interpreter with aihwkit, for channel=aihwkit files")
    args = ap.parse_args(argv)

    files = [Path(f) for f in args.files]
    for g in args.glob:
        files += [Path(f) for f in sorted(glob.glob(g, recursive=True))]
    if not files:
        ap.error("no files")

    hg_cache: dict = {}
    n_ok = n_bad = 0
    deferred = []
    for path in files:
        blob = json.loads(path.read_text())
        if not isinstance(blob, dict) or "rows" not in blob:
            print(f"[skip] {path}: no rows")
            continue
        meta = {k: v for k, v in blob.items() if k != "rows"}
        meta["_path"] = path.name
        if "matrix_info" not in meta or not any("drift_score" in r for r in blob["rows"]):
            print(f"[skip] {path}: not a channel-sweep result")
            continue
        if meta.get("channel") == "aihwkit":
            try:
                import aihwkit  # noqa: F401
            except ImportError:
                deferred.append(path)
                continue
        rep = replay(meta, blob["rows"], hg_cache)
        tag = "OK " if rep["verified"] else "MISMATCH"
        n_ok += rep["verified"]
        n_bad += not rep["verified"]
        print(f"[{tag}] {path}  seed={rep['seed']} block={rep['block']} "
              f"max|err|={rep['max_abs_err']:.2e}  "
              + "  ".join(f"p={r['p_bit']:.0e}:{r['legacy_var4_replayed']:.4f}->{r['eq7_mean']:.4f}"
                          for r in rep["rows"]))
        if args.write and (rep["verified"] or args.force):
            apply(path, rep, write=True)
    if deferred:
        if not args.python:
            print(f"[skip] {len(deferred)} aihwkit files need --python/AIHW_PY")
        else:
            cmd = [args.python, "-m", "pim_predecoder.scripts.replay_drift_eq7",
                   *map(str, deferred)] + (["--write"] if args.write else []) \
                  + (["--force"] if args.force else [])
            print(f"[aihwkit] re-executing under {args.python} for {len(deferred)} files")
            return subprocess.call(cmd, cwd=str(REPO))
    print(f"verified {n_ok}, mismatched {n_bad}")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
