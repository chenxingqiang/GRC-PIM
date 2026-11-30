"""Tests for pim_predecoder.hw.simulate / fixed_point / export_weights / verify_cosim."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pim_predecoder.core.gemv_calibrator import GEMVResidualCalibrator, build_gemv_features
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.hw import fixed_point as fx
from pim_predecoder.hw.export_weights import export_checkpoint
from pim_predecoder.hw.simulate import (
    GemvMlpHw,
    GrcPimSim,
    normalise_anchor,
    read_lanes,
    run_self_test,
)
from pim_predecoder.hw.verify_cosim import run_verify


def test_lut_tables():
    # tanh: odd, bounded by c * ANCHOR_SCALE, monotone; sigmoid: monotone, 0.5 at 0.
    assert fx.TANH_LUT[128] == 0 and fx.TANH_LUT.max() == fx.CLIP * fx.ANCHOR_SCALE
    assert np.all(np.diff(fx.TANH_LUT.astype(int)) >= 0)
    assert np.all(np.diff(fx.SIGMOID_LUT) >= 0) and fx.SIGMOID_LUT[128] == 32768
    assert fx.SIGMOID_LUT[0] < 400 and fx.SIGMOID_LUT[-1] > 65100


def test_read_lanes_and_normalisation():
    assert read_lanes(0, 0, 11).tolist() == [0, -11, -11]
    assert read_lanes(1, 1, 11).tolist() == [-22, -11, -11]   # illegal 11
    assert normalise_anchor(np.array([-300, -22, -44])).tolist() == [-128, 0, -22]
    assert fx.penalty(5e-3) == 11 and fx.penalty(1e-4) == 18


def test_anchor_int_matches_soft_product_argmax(rng):
    from pim_predecoder.core.gemv_calibrator import soft_llr_product
    sym = rng.integers(0, 3, size=(4, 64))
    reads = apply_pim_noise_3d(sym, 4, 5e-3, p_drift=5e-3, p_row_burst=5e-3, rng=rng)
    anchor, _ = fx.anchor_int(reads, fx.penalty(5e-3))
    soft = soft_llr_product(reads, 5e-3)
    assert anchor.shape == soft.shape and anchor.max() == 0 and anchor.min() >= -128
    # Same ordering of candidates wherever the float anchor is not tied.
    tied = (soft == soft.max(-1, keepdims=True)).sum(-1) > 1
    assert np.array_equal(anchor.argmax(-1)[~tied], soft.argmax(-1)[~tied])
    # Scale: unsaturated lanes are the float LLR in 1/ANCHOR_SCALE nat, up to
    # the per-read rounding of the penalty (|11 - 2 ln(199)| = 0.41 per unit).
    ok = anchor > -128
    np.testing.assert_allclose(anchor[ok], soft[ok] * fx.ANCHOR_SCALE, rtol=0.05, atol=0.5)


def test_fixed_point_tracks_float_model(gemv_checkpoint, rng):
    model = GEMVResidualCalibrator()
    model.load_state_dict(torch.load(gemv_checkpoint, weights_only=True, map_location="cpu"))
    model.eval()
    sym = rng.integers(0, 3, size=(8, 256))
    calib = apply_pim_noise_3d(sym, 4, 3e-3, p_drift=5e-3, p_row_burst=5e-3, rng=rng)
    cf, _ = build_gemv_features(calib, 3e-3)
    params = fx.export_v2(model, cf.reshape(-1, 13))
    reads = apply_pim_noise_3d(sym, 4, 5e-3, p_drift=5e-3, p_row_burst=5e-3, rng=rng)
    feats, fp = build_gemv_features(reads, 5e-3)
    with torch.no_grad():
        llr, gate = model(torch.from_numpy(feats), torch.from_numpy(fp))
    anchor, _ = fx.anchor_int(reads, fx.penalty(5e-3))
    out, gq, _, _ = params.forward(fx.quantise_features(feats), anchor)
    res_f = (llr.numpy() - fp)
    res_i = (out.astype(np.int16) - anchor) / fx.ANCHOR_SCALE
    # Residual correlation and gate agreement are the properties the RTL needs.
    assert np.corrcoef(res_f.ravel(), res_i.ravel())[0, 1] > 0.95
    assert np.abs(gq / 65535 - gate.numpy()[..., 0]).max() < 0.05
    assert np.abs(res_i).max() <= fx.CLIP


def test_gemv_mlp_hw_forward(rtl_weights_dir):
    mlp = GemvMlpHw.from_weights_dir(rtl_weights_dir)
    llr, gate = mlp.forward(np.zeros(13, dtype=np.int8), np.array([0, -11, -22], dtype=np.int8))
    assert llr.shape == (3,) and 0 <= gate <= 65535
    assert np.abs(llr.astype(int) - [0, -11, -22]).max() <= fx.CLIP * fx.ANCHOR_SCALE


def test_grc_pim_sim_anchor_fallback():
    sim = GrcPimSim(n_cycles=2, mlp=GemvMlpHw.from_weights_dir())
    sim.feed_cycle(1, 0)
    sim.feed_cycle(1, 0)
    r = sim.finish_symbol(np.full(13, 4, dtype=np.int8), noisy_bits_cycles=[(1, 0), (1, 0)])
    assert r["anchor"] == [-22, -44, 0]
    assert r["drift_q16"] == 0 and r["use_gemv"] is False and r["llr_out"] == r["anchor"]


def test_run_self_test():
    st = run_self_test()
    assert st["all_pass"] is True


def test_run_verify_small(hg_1024):
    rep = run_verify(info_length=1024, rate="16_17", p_bit=5e-3,
                     n_codewords=4, n_cycles=4, seed=1, checkpoint=None)
    assert rep["n_codewords"] == 4
    assert rep["llr_frontend"]["prob_argmax_agree"] > 0.9


def test_run_verify_with_checkpoint(gemv_checkpoint):
    rep = run_verify(info_length=1024, rate="16_17", p_bit=5e-3,
                     n_codewords=4, seed=1, checkpoint=gemv_checkpoint)
    assert "ber_gemv_float" in rep and "gate_mean" in rep


def test_export_checkpoint_roundtrip(tmp_path: Path, gemv_checkpoint):
    out = tmp_path / "weights"
    meta = export_checkpoint(gemv_checkpoint, out, hidden=24)
    assert meta["hidden"] == 24 and (out / "requant.hex").is_file()
    params = fx.FixedPointParams.load(out)
    rom = GemvMlpHw.from_weights_dir(out)
    x = np.arange(-6, 7, dtype=np.int8)
    a = np.array([0, -11, -22], dtype=np.int8)
    llr, gate = rom.forward(x, a)
    out2, g2, _, _ = params.forward(x[None], a[None])
    assert llr.tolist() == out2[0].tolist() and gate == int(g2[0])
