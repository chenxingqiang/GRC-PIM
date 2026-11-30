"""Analyse the per-codeword gate runs (experiments/percodeword.py).

For every (scale, seed, p_bit) the run stores per-codeword post-decoding
error counts of B', of the ungated calibrator and of the decode whose LLRs
were selected codeword by codeword by the deployed gate (``sel``), together
with each codeword's Eq. (7) drift score (float and the RTL's Q16 value) and
mean acceptance score. This script turns them into the quantities a
per-codeword deployment has to be judged on:

  * deployed BER/SER under the block gate (distinct from the published whole-stream gate) and under the
    per-codeword gate (true decode of the per-codeword-selected LLRs), with
    the agreement between that decode and post-hoc selection between the two
    per-path decodes (they can differ marginally because BP early stopping
    is batch-level);
  * coverage, false-rejection rate P(reject | correction beneficial) and
    harmful-correction leakage P(accept | correction harmful), where a
    correction is beneficial/harmful when the calibrator's post-decoding bit
    errors on that codeword are below/above B''s;
  * worst-case degradation: the largest per-codeword excess of the deployed
    output over B', and the fraction of codewords degraded;
  * a risk-coverage curve over tau_g (post-hoc selection, tau_d band fixed);
  * Python-versus-RTL drift-gate agreement: the float Eq. (7) decision against
    the Q16 decision the RTL takes, and how many codewords sit within one LSB
    of a bound.

    python3 -m pim_predecoder.scripts.percodeword_analysis \
        --dir pim_predecoder/results/revision_n100k/percodeword
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as stats
from pathlib import Path

import numpy as np

TAU_G_GRID = (0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 0.95)


def _rate(x: np.ndarray, denom: int) -> float:
    return float(x.sum()) / denom


def risk_counts(use, beneficial, harmful):
    """Integer event counts; merge across seeds before dividing for pooled risk."""
    return dict(total=use.size, accepted=int(use.sum()),
                beneficial=int(beneficial.sum()), rejected_beneficial=int((~use & beneficial).sum()),
                harmful=int(harmful.sum()), accepted_harmful=int((use & harmful).sum()))


def pooled_risk(counts):
    totals = {k: sum(c[k] for c in counts) for k in counts[0]}
    def ratio(num, den):
        return totals[num] / totals[den] if totals[den] else None
    return dict(**totals, coverage=ratio("accepted", "total"),
                false_rejection=ratio("rejected_beneficial", "beneficial"),
                harmful_leakage=ratio("accepted_harmful", "harmful"))


def analyse_point(z: np.lib.npyio.NpzFile, tag: str, n_bits: int, n_sym: int,
                  tau_d: float, tau_max: float, tau_g: float,
                  stream_use: bool | None = None) -> dict:
    g = lambda k: z[f"{tag}/{k}"]  # noqa: E731
    bp, ug, sel, t1 = g("bp_bit"), g("ug_bit"), g("sel_bit"), g("t1_bit")
    bp_s, ug_s, sel_s, t1_s = g("bp_sym"), g("ug_sym"), g("sel_sym"), g("t1_sym")
    drift, q16, gate = g("drift"), g("drift_q16"), g("gate")
    blk_use, cw_use = g("blk_use"), g("cw_use")
    n = bp.shape[0]
    tot_bits, tot_sym = n * n_bits, n * n_sym

    posthoc = np.where(cw_use, ug, bp)
    beneficial = ug < bp
    harmful = ug > bp
    deployed_blk = np.where(blk_use, ug, bp)

    # Python float decision vs RTL Q16 decision (same thresholds in Q16).
    td_q, tm_q = round(tau_d * 65535), round(tau_max * 65535)
    py_drift_ok = (drift >= tau_d) & (drift <= tau_max)
    rtl_drift_ok = (q16 >= td_q) & (q16 <= tm_q)
    near = (np.abs(q16 - td_q) <= 1) | (np.abs(q16 - tm_q) <= 1)

    # Stream-level decision: the one the published table took for this whole
    # seed x p_bit (from the archive), applied to the decoded prefix.
    stream_dep = np.where(bool(stream_use), ug, bp) if stream_use is not None else deployed_blk
    stream_dep_s = np.where(bool(stream_use), ug_s, bp_s) if stream_use is not None else np.where(blk_use, ug_s, bp_s)
    out = dict(
        n_codewords=int(n),
        counts=risk_counts(cw_use, beneficial, harmful),
        in_band_counts=risk_counts(cw_use[py_drift_ok], beneficial[py_drift_ok], harmful[py_drift_ok]),
        block_rejected=int((~blk_use).sum()),
        readmitted=int((~blk_use & cw_use).sum()),
        newly_rejected=int((blk_use & ~cw_use).sum()),
        single_read_BER=_rate(t1, tot_bits), single_read_SER=_rate(t1_s, tot_sym),
        stream_gated_BER=_rate(stream_dep, tot_bits), stream_gated_SER=_rate(stream_dep_s, tot_sym),
        Bp_BER=_rate(bp, tot_bits), ungated_BER=_rate(ug, tot_bits),
        block_gated_BER=_rate(deployed_blk, tot_bits),
        percw_gated_BER=_rate(sel, tot_bits),
        percw_posthoc_BER=_rate(posthoc, tot_bits),
        Bp_SER=_rate(bp_s, tot_sym), ungated_SER=_rate(ug_s, tot_sym),
        block_gated_SER=_rate(np.where(blk_use, ug_s, bp_s), tot_sym),
        percw_gated_SER=_rate(sel_s, tot_sym),
        sel_vs_posthoc_agree=float(np.mean(sel == posthoc)),
        coverage_block=float(blk_use.mean()),
        coverage_percw=float(cw_use.mean()),
        frac_beneficial=float(beneficial.mean()),
        frac_harmful=float(harmful.mean()),
        frac_neutral=float((ug == bp).mean()),
        false_rejection=float((~cw_use[beneficial]).mean()) if beneficial.any() else float("nan"),
        harmful_leakage=float(cw_use[harmful].mean()) if harmful.any() else float("nan"),
        benefit_forgone_bits=int((bp - ug)[beneficial & ~cw_use].sum()),
        harm_admitted_bits=int((ug - bp)[harmful & cw_use].sum()),
        worst_cw_excess_bits=int(np.max(sel - bp)),
        frac_cw_degraded=float(np.mean(sel > bp)),
        frac_cw_improved=float(np.mean(sel < bp)),
        drift_mean=float(drift.mean()), drift_cw_sd=float(drift.std(ddof=1)),
        drift_reject_frac=float((~py_drift_ok).mean()),
        gate_mean=float(gate.mean()), gate_cw_sd=float(gate.std(ddof=1)),
        gate_reject_frac=float((gate < tau_g).mean()),
        py_rtl_drift_agree=float(np.mean(py_drift_ok == rtl_drift_ok)),
        n_within_1lsb=int(near.sum()),
    )
    # Risk-coverage over tau_g (post-hoc selection, tau_d band fixed).
    curve = []
    for tg in TAU_G_GRID:
        use = py_drift_ok & (gate >= tg)
        dep = np.where(use, ug, bp)
        curve.append(dict(
            tau_g=tg, coverage=float(use.mean()),
            counts=risk_counts(use, beneficial, harmful),
            false_rejection=float((~use[beneficial]).mean()) if beneficial.any() else float("nan"),
            harmful_leakage=float(use[harmful].mean()) if harmful.any() else float("nan"),
            deployed_BER=_rate(dep, tot_bits),
            gain=float(bp.sum() / dep.sum()) if dep.sum() > 0 else float("inf"),
            worst_cw_excess_bits=int(np.max(dep - bp)),
            frac_cw_degraded=float(np.mean(dep > bp)),
        ))
    out["risk_coverage"] = curve
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="pim_predecoder/results/revision_n100k/percodeword")
    args = ap.parse_args(argv)
    d = Path(args.dir)
    summary: dict[str, dict] = {}
    for scale in (1024, 256):
        per_point: dict[float, list[dict]] = {}
        files = sorted(glob.glob(str(d / f"pc_{scale}_s*.npz")))
        for f in files:
            meta = json.loads(Path(f).with_suffix(".json").read_text())
            z = np.load(f)
            n_sym = meta["n_symbols"]
            for p in meta["p_bits"]:
                tag = f"p{p:.0e}"
                srow = next((x for x in meta["summary"] if x["p_bit"] == p), {})
                r = analyse_point(z, tag, 2 * n_sym, n_sym,
                                  meta["drift_score_threshold"], meta["drift_score_max"],
                                  meta["model_gate_threshold"],
                                  stream_use=srow.get("archive_use_gemv"))
                r["seed"] = meta["seed"]
                per_point.setdefault(p, []).append(r)
        if not per_point:
            continue
        agg = {}
        for p, rows in sorted(per_point.items(), reverse=True):
            def m(k):
                v = [r[k] for r in rows if r[k] == r[k]]
                return (stats.mean(v), stats.stdev(v) if len(v) > 1 else 0.0) if v else (float("nan"), 0.0)
            keys = ("Bp_BER", "ungated_BER", "block_gated_BER", "percw_gated_BER",
                    "Bp_SER", "ungated_SER", "block_gated_SER", "percw_gated_SER",
                    "single_read_BER", "single_read_SER", "stream_gated_BER", "stream_gated_SER",
                    "coverage_block", "coverage_percw", "frac_beneficial", "frac_harmful",
                    "frac_neutral", "false_rejection", "harmful_leakage",
                    "frac_cw_degraded", "frac_cw_improved", "sel_vs_posthoc_agree",
                    "drift_reject_frac", "gate_reject_frac", "py_rtl_drift_agree",
                    "drift_mean", "drift_cw_sd", "gate_mean", "gate_cw_sd")
            a = {k: m(k) for k in keys}
            a["worst_cw_excess_bits_max"] = max(r["worst_cw_excess_bits"] for r in rows)
            a["n_within_1lsb_total"] = sum(r["n_within_1lsb"] for r in rows)
            a["n_codewords_total"] = sum(r["n_codewords"] for r in rows)
            a["n_seeds"] = len(rows)
            a["pooled"] = pooled_risk([r["counts"] for r in rows])
            a["pooled_in_drift_band"] = pooled_risk([r["in_band_counts"] for r in rows])
            a["block_to_codeword"] = {k: sum(r[k] for r in rows) for k in
                                      ("block_rejected", "readmitted", "newly_rejected")}
            # per-seed gains (B'/deployed), block vs per-codeword
            metric = "BER" if scale == 1024 else "SER"
            a["gain_block_seeds"] = [r[f"Bp_{metric}"] / r[f"block_gated_{metric}"] if r[f"block_gated_{metric}"] > 0 else float("inf") for r in rows]
            a["gain_percw_seeds"] = [r[f"Bp_{metric}"] / r[f"percw_gated_{metric}"] if r[f"percw_gated_{metric}"] > 0 else float("inf") for r in rows]
            a["gain_ungated_seeds"] = [r[f"Bp_{metric}"] / r[f"ungated_{metric}"] if r[f"ungated_{metric}"] > 0 else float("inf") for r in rows]
            a["gain_stream_seeds"] = [r[f"Bp_{metric}"] / r[f"stream_gated_{metric}"] if r[f"stream_gated_{metric}"] > 0 else float("inf") for r in rows]
            # Paired single-read ratios on the same reads.
            a["t1_over_bp_seeds"] = [r[f"single_read_{metric}"] / r[f"Bp_{metric}"] if r[f"Bp_{metric}"] > 0 else float("inf") for r in rows]
            a["t1_over_percw_seeds"] = [r[f"single_read_{metric}"] / r[f"percw_gated_{metric}"] if r[f"percw_gated_{metric}"] > 0 else float("inf") for r in rows]
            a["t1_over_stream_seeds"] = [r[f"single_read_{metric}"] / r[f"stream_gated_{metric}"] if r[f"stream_gated_{metric}"] > 0 else float("inf") for r in rows]
            # risk-coverage averaged over seeds
            rc = []
            for i, tg in enumerate(TAU_G_GRID):
                pts = [r["risk_coverage"][i] for r in rows]
                rc.append(dict(
                    tau_g=tg, pooled=pooled_risk([x["counts"] for x in pts]),
                    coverage=stats.mean(x["coverage"] for x in pts),
                    false_rejection=stats.mean(x["false_rejection"] for x in pts if x["false_rejection"] == x["false_rejection"]),
                    harmful_leakage=stats.mean(x["harmful_leakage"] for x in pts if x["harmful_leakage"] == x["harmful_leakage"]),
                    gain=stats.mean(x["gain"] for x in pts),
                    worst_cw_excess_bits=max(x["worst_cw_excess_bits"] for x in pts),
                    frac_cw_degraded=stats.mean(x["frac_cw_degraded"] for x in pts),
                ))
            a["risk_coverage"] = rc
            agg[f"{p:.0e}"] = a
        summary[str(scale)] = agg
        (d / f"summary_{scale}.json").write_text(json.dumps(agg, indent=2) + "\n")
        metric = "BER" if scale == 1024 else "SER"
        print(f"=== {scale}-symbol ({metric}), {len(files)} seeds x 10,000 codewords ===")
        print("p_bit   T=1       B'        ungated   stream    block     percw   | cov(blk) cov(cw) | P(rej|ben) P(acc|harm) | worst+bits degraded% | py=rtl")
        for p, a in agg.items():
            print(f"{p:>6}  {a[f'single_read_{metric}'][0]:.3e} {a[f'Bp_{metric}'][0]:.3e} {a[f'ungated_{metric}'][0]:.3e} {a[f'stream_gated_{metric}'][0]:.3e} {a[f'block_gated_{metric}'][0]:.3e} {a[f'percw_gated_{metric}'][0]:.3e} | "
                  f"{a['coverage_block'][0]:.3f}   {a['coverage_percw'][0]:.3f} | "
                  f"{a['false_rejection'][0]:.3f}      {a['harmful_leakage'][0]:.3f}      | "
                  f"{a['worst_cw_excess_bits_max']:>4d}      {100*a['frac_cw_degraded'][0]:.2f}%   | {a['py_rtl_drift_agree'][0]:.4f}")
        print()
    (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
