"""Tests for pim_predecoder.cosim batch/regression/cascade/decode."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pim_predecoder.cosim.batch import (
    CosimConfig,
    compare_logs,
    generate_trace,
    run_verilog,
    write_golden,
    write_stimulus,
)
from pim_predecoder.cosim.cascade import (
    CascadeConfig,
    _flat_to_llr9,
    _llr9_to_flat,
    compare_cascade_log,
    generate_cascade_golden,
    write_cascade_stimulus,
)
from pim_predecoder.cosim.regression import run_regression_python
from pim_predecoder.paths import RTL


K1024_DIGEST = (
    "ddca4e5409bdf7a49abe1d9167f4d14ddfad2550279ef3e92519dd8c715fb19c"
)


def test_generate_trace_defaults():
    trace = generate_trace()
    assert trace.cfg.n_symbols == 8
    assert trace.cfg.n_cycles == 4
    assert len(trace.cycle_rows) == 32
    assert len(trace.symbol_rows) == 8
    assert "drift_q16" in trace.batch_row


def test_write_stimulus_and_golden(tmp_path: Path):
    trace = generate_trace(CosimConfig(n_symbols=4, n_cycles=2, seed=1))
    stim = write_stimulus(trace, tmp_path)
    gold = write_golden(trace, tmp_path)
    assert stim.is_file()
    assert gold.is_file()
    data = json.loads(gold.read_text())
    assert len(data["cycle_rows"]) == 8


def test_compare_logs_pass_with_golden(tmp_path: Path):
    trace = generate_trace(CosimConfig(n_symbols=2, n_cycles=2, seed=0))
    gold_path = write_golden(trace, tmp_path)
    # Synthesize rtl.log from golden (perfect match)
    golden = json.loads(gold_path.read_text())
    lines = []
    for row in golden["cycle_rows"]:
        cl = " ".join(str(x) for x in row["cllr"])
        ac = " ".join(str(x) for x in row["accum"])
        lines.append(f"CYCLE {row['cy']} {row['sym']} {row['adc']} {cl} {ac}")
    for row in golden["symbol_rows"]:
        out = " ".join(str(x) for x in row["llr_out"])
        lines.append(f"OUT {row['sym']} {out} {row['gate_q16']}")
    br = golden["batch_row"]
    lines.append(f"BATCH {br['drift_q16']} {br['gate_mean_q16']} {int(br['use_gemv'])}")
    rtl_path = tmp_path / "rtl.log"
    rtl_path.write_text("\n".join(lines) + "\n")
    result = compare_logs(gold_path, rtl_path)
    assert result["pass"] is True


def test_llr9_flat_roundtrip():
    llr9 = np.array([[-3, 0, 2], [1, -1, 3]], dtype=np.int32)
    flat = _llr9_to_flat(llr9)
    back = _flat_to_llr9(flat, 2)
    assert np.array_equal(back, llr9)


def test_generate_cascade_golden():
    golden, trace = generate_cascade_golden(CascadeConfig())
    assert "ecc_input_flat" in golden
    assert "merged_llr9" in golden
    assert trace.cfg.n_symbols == 8


def test_write_cascade_stimulus(tmp_path: Path):
    golden, trace = generate_cascade_golden(CascadeConfig(n_grc_symbols=4))
    write_cascade_stimulus(golden, trace, tmp_path)
    assert (tmp_path / "stimulus.txt").is_file()
    assert (tmp_path / "buffer_llr.txt").is_file()
    assert (tmp_path / "golden.json").is_file()


def test_compare_cascade_log_pass(tmp_path: Path):
    golden, _ = generate_cascade_golden(CascadeConfig())
    gold_path = tmp_path / "golden.json"
    gold_path.write_text(json.dumps(golden))
    flat = golden["ecc_input_flat"]
    rtl_path = tmp_path / "rtl.log"
    rtl_path.write_text("PRIORS " + " ".join(str(b) for b in flat) + "\n")
    result = compare_cascade_log(gold_path, rtl_path)
    assert result["pass"] is True


def test_regression_python_k1024_digest():
    rep = run_regression_python(n_symbols=1024, n_cycles=4, seed=42)
    assert rep["digest"] == K1024_DIGEST
    assert rep["n_symbol_rows"] == 1024


@pytest.mark.rtl
def test_drift_bounds_tb(require_iverilog, tmp_path):
    """Q16 drift scaling and the band-pass gate bounds, in RTL.

    Covers the overflow the widened product fixes: at 3998 accumulated
    comparisons the intermediate disagree*65535 exceeds 2^32, and the original
    32-bit expression reported 15981 instead of 32767.
    """
    exe = tmp_path / "tb_drift"
    build = subprocess.run(
        ["iverilog", "-g2005", "-o", str(exe), "-s", "tb_drift_bounds",
         str(RTL / "tb_drift_bounds.v"),
         str(RTL / "DRIFT_DETECTOR_CODEWORD.v"),
         str(RTL / "DRIFT_DETECTOR.v")],
        capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "ALL CHECKS PASSED" in run.stdout, run.stdout
    assert "FAIL" not in run.stdout, run.stdout


@pytest.mark.rtl
def test_cosim_batch_rtl(require_iverilog):
    trace = generate_trace(CosimConfig(n_symbols=8, n_cycles=4, seed=42))
    out_dir = RTL / "cosim"
    write_stimulus(trace, out_dir)
    write_golden(trace, out_dir)
    rtl_log = run_verilog(out_dir, trace.cfg)
    result = compare_logs(out_dir / "golden.json", rtl_log)
    assert result["pass"] is True


@pytest.mark.rtl
def test_cosim_rtl_residual_path_applied(require_iverilog):
    """E2 reads and production INT8 features: the dual gate opens and the RTL
    emits the fixed-point residual-corrected LLRs, bit-exact with the golden
    model (fixed_point.FixedPointParams.forward), on a 32-symbol stream."""
    trace = generate_trace(CosimConfig(n_symbols=32, n_cycles=4, seed=1, realistic=True))
    assert trace.batch_row["use_gemv"] is True
    changed = sum(1 for r in trace.symbol_rows if r["llr_out"] != r["anchor"])
    assert changed >= 8, "stimulus must exercise the residual on many symbols"
    out_dir = RTL / "cosim"
    write_stimulus(trace, out_dir)
    write_golden(trace, out_dir)
    rtl_log = run_verilog(out_dir, trace.cfg)
    result = compare_logs(out_dir / "golden.json", rtl_log)
    assert result["pass"] is True, result["errors"][:5]
    # Leave the default 8-symbol stimulus in place for the other benches.
    base = generate_trace(CosimConfig(n_symbols=8, n_cycles=4, seed=42))
    write_stimulus(base, out_dir)
    write_golden(base, out_dir)


@pytest.mark.rtl
def test_cosim_modules_main(require_iverilog):
    modules = [
        "pim_predecoder.cosim.batch",
        "pim_predecoder.cosim.cascade",
        "pim_predecoder.cosim.decode",
    ]
    for mod in modules:
        proc = subprocess.run(
            [sys.executable, "-m", mod],
            cwd=str(RTL.parent.parent),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{mod} failed:\n{proc.stderr}\n{proc.stdout}"


@pytest.mark.rtl
def test_drift_score_python_rtl_permutations(require_iverilog, tmp_path):
    """Python Eq. (7) and the RTL detector agree on every cycle ordering.

    One drift-score definition is shared by the manuscript, the Python
    evaluation (``core.gemv_calibrator.global_drift_score``) and the RTL
    (``DRIFT_DETECTOR_CODEWORD``). This test closes the chain in hardware:
    for random multi-cycle reads it streams the natural order and every
    permutation of the T=4 cycles through the RTL and checks the published
    Q16 score against the Python value, plus the degenerate cases (identical
    reads, alternating reads, a single flip at the edge versus the middle of
    the sequence) where the superseded variance statistic would not match.
    """
    from itertools import permutations

    import numpy as np

    from pim_predecoder.core.gemv_calibrator import global_drift_score
    from pim_predecoder.core.noise3d import apply_pim_noise_3d
    from pim_predecoder.hw.llr import hw_drift_score_q16

    n_bits, n_rows = 64, 4
    rng = np.random.default_rng(7)
    sym = rng.integers(0, 3, size=(1, n_bits // 2))
    natural = apply_pim_noise_3d(sym, n_rows, 0.05, p_drift=0.02,
                                 p_row_burst=0.05, rng=rng)
    cases = [natural[:, list(p), :] for p in permutations(range(n_rows))]
    ident = np.zeros((1, n_rows, n_bits), dtype=np.int64)
    alt = ident.copy(); alt[0, 1::2, :] = 1
    edge = ident.copy(); edge[0, 3, :] = 1
    middle = ident.copy(); middle[0, 1, :] = 1
    cases += [ident, alt, edge, middle]

    rows_file = tmp_path / "rows.hex"
    with rows_file.open("w") as fh:
        for b in cases:
            for t in range(n_rows):
                word = 0
                for i in range(n_bits):
                    word |= int(b[0, t, i]) << i
                fh.write(f"{word:0{n_bits // 4}x}\n")

    exe = tmp_path / "tb_drift_stream"
    build = subprocess.run(
        ["iverilog", "-g2005", "-o", str(exe), "-s", "tb_drift_stream",
         f"-Ptb_drift_stream.N_BITS={n_bits}",
         f"-Ptb_drift_stream.N_ROWS={n_rows}",
         f"-Ptb_drift_stream.N_CW={len(cases)}",
         str(RTL / "tb_drift_stream.v"),
         str(RTL / "DRIFT_DETECTOR_CODEWORD.v")],
        capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run(["vvp", str(exe), f"+rows={rows_file}"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    got = {}
    for line in run.stdout.splitlines():
        if line.startswith("SCORE"):
            _, cw, q = line.split()
            got[int(cw)] = int(q)
    assert len(got) == len(cases), run.stdout
    for k, b in enumerate(cases):
        py = global_drift_score(b)
        # hw_drift_score_q16 now reproduces the RTL's truncating integer
        # division exactly, so the comparison is equality, not +/-1 LSB.
        rtl = got[k]
        assert hw_drift_score_q16(b) == rtl, (k, py, rtl)
        assert abs(py - rtl / 65535.0) <= 1.0 / 65535.0, (k, py, rtl)
    # The RTL must also see the order dependence the formula has.
    assert got[len(cases) - 2] != got[len(cases) - 1]      # edge != middle


@pytest.mark.rtl
def test_drift_score_rtl_deployed_width(require_iverilog, tmp_path):
    """The detector at the deployed codeword width, on real read patterns.

    N_BITS = 2*1088 = 2176 is the 1024-symbol code; the previous test used a
    64-bit stimulus. Ten real per-codeword reads from the per-codeword runs are
    replayed through the RTL and compared with the model exactly.
    """
    import numpy as np

    from pim_predecoder.hw.llr import hw_drift_score_q16

    n_bits, n_rows, n_cw = 2176, 4, 10
    rng = np.random.default_rng(11)
    # Realistic drift: a few columns inverted for three consecutive cycles.
    reads = np.zeros((n_cw, n_rows, n_bits), dtype=np.int64)
    for cw in range(n_cw):
        cols = rng.choice(n_bits, size=12, replace=False)
        start = int(rng.integers(0, n_rows))
        reads[cw, start:min(n_rows, start + 3), cols] = 1
        ind = rng.random((n_rows, n_bits)) < 0.01
        reads[cw] ^= ind.astype(np.int64)

    rows_file = tmp_path / "rows2176.hex"
    with rows_file.open("w") as fh:
        for b in reads:
            for t in range(n_rows):
                word = 0
                for i in range(n_bits):
                    word |= int(b[t, i]) << i
                fh.write(f"{word:0{n_bits // 4}x}\n")

    exe = tmp_path / "tb_drift_wide"
    build = subprocess.run(
        ["iverilog", "-g2005", "-o", str(exe), "-s", "tb_drift_stream",
         f"-Ptb_drift_stream.N_BITS={n_bits}",
         f"-Ptb_drift_stream.N_ROWS={n_rows}",
         f"-Ptb_drift_stream.N_CW={n_cw}",
         str(RTL / "tb_drift_stream.v"),
         str(RTL / "DRIFT_DETECTOR_CODEWORD.v")],
        capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run(["vvp", str(exe), f"+rows={rows_file}"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    got = {}
    for line in run.stdout.splitlines():
        if line.startswith("SCORE"):
            _, cw, q = line.split()
            got[int(cw)] = int(q)
    assert len(got) == n_cw, run.stdout
    for cw in range(n_cw):
        m = hw_drift_score_q16(reads[cw:cw + 1])
        assert m == got[cw], (cw, m, got[cw])
