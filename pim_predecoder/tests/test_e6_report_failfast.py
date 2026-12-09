"""The E6 report must fail loudly on missing calibration fields (review P1).

The pre-submission review required that missing NLL/Brier fields in a block
raise instead of silently counting as zero ("runner 的 missing NLL/Brier 最好
fail-fast"). These tests pin that behaviour, including end to end: the report
program run on a block file violating the requirement must exit non-zero with
a diagnostic, while a valid control succeeds.
"""
import json
import subprocess
import sys

import numpy as np
import pytest

from pim_predecoder.scripts.e6_report import bc, bern

METHODS = ["Bp", "temperature", "hist_lut", "ordered_lut", "grc"]


def _block(methods):
    return {"blocks": [{"n_bits": 8, "n_symbols": 4, "methods": methods}]}


def test_missing_nll_sum_raises_keyerror():
    d = _block({"Bp": {"bit_errors": 1, "brier_sum": 0.5}})  # no nll_sum
    with pytest.raises(KeyError):
        bern(d, "Bp")


def test_present_fields_are_returned_not_defaulted():
    d = _block({"Bp": {"bit_errors": 3, "nll_sum": 1.25, "brier_sum": 0.5}})
    assert bern(d, "Bp") == pytest.approx(np.array([1.25]))
    assert bc(d, "Bp") == pytest.approx(np.array([3.0]))


def _result_file(path, *, drop_field_from=None):
    def block():
        methods = {}
        for name in METHODS:
            d = {"bit_errors": 3, "symbol_errors": 2, "brier_sum": 0.4,
                 "nll_sum": 1.1}
            if name == drop_field_from:
                del d["nll_sum"]
            methods[name] = d
        return {"block": 0, "n_codewords": 10, "n_bits": 80, "n_symbols": 40,
                "methods": methods}
    path.write_text(json.dumps(
        {"config": {"channel": "original", "test_k": 3, "seed": 1},
         "blocks": [block(), block()]}))


def _run_report(tmp_path, sub):
    return subprocess.run(
        [sys.executable, "-m", "pim_predecoder.scripts.e6_report",
         "--glob", str(tmp_path / sub / "e6_*.json"),
         "--outdir", str(tmp_path / f"out_{sub}"), "--reps", "20"],
        capture_output=True, text=True)


def test_report_program_rejects_invalid_manifest(tmp_path):
    (tmp_path / "bad").mkdir()
    _result_file(tmp_path / "bad" / "e6_original_K3_s1.json",
                 drop_field_from="hist_lut")
    r = _run_report(tmp_path, "bad")
    assert r.returncode != 0
    assert "nll_sum" in r.stderr and "KeyError" in r.stderr


def test_report_program_accepts_valid_manifest(tmp_path):
    (tmp_path / "good").mkdir()
    _result_file(tmp_path / "good" / "e6_original_K3_s1.json")
    r = _run_report(tmp_path, "good")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "out_good" / "summary.json").exists()


def test_report_pools_by_total_symbols_not_block_mean(tmp_path):
    """Review P0-1: NLL/Brier must be pooled (sum of per-block sums divided by
    the total symbol count), not an unweighted mean of block scores. Two
    blocks of very different size discriminate the two estimators."""
    (tmp_path / "in").mkdir()
    def blk(i, nsym, nll):
        return {"block": i, "n_codewords": nsym // 4, "n_bits": nsym * 2,
                "n_symbols": nsym,
                "methods": {m: {"bit_errors": 1, "symbol_errors": 1,
                                "nll_sum": nll, "brier_sum": nll / 2}
                            for m in METHODS}}
    (tmp_path / "in" / "e6_original_K3_s1.json").write_text(json.dumps(
        {"config": {"channel": "original", "test_k": 3, "seed": 1},
         "blocks": [blk(0, 10, 10.0), blk(1, 1000, 10.0)]}))
    r = subprocess.run(
        [sys.executable, "-m", "pim_predecoder.scripts.e6_report",
         "--glob", str(tmp_path / "in" / "e6_*.json"),
         "--outdir", str(tmp_path / "out"), "--reps", "20"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    row = (tmp_path / "out" / "calibration_metrics.csv").read_text().splitlines()[1]
    nll = float(row.split(",")[2])
    pooled = 20.0 / 1010           # sum of sums / total symbols
    block_mean = (10.0 / 10 + 10.0 / 1000) / 2
    assert nll == pytest.approx(pooled, rel=1e-12)
    assert abs(nll - block_mean) > 0.4
