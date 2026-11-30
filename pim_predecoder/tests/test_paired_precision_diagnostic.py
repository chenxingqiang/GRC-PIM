"""Independent scalar and boundary checks for the paired diagnostic."""
import json

import numpy as np
import torch

from pim_predecoder.core.gemv_calibrator import build_gemv_features
from pim_predecoder.hw.legacy_int8 import quantize_int8_legacy as _quantize_int8
from pim_predecoder.hw.feat import float_feat_to_int8
from pim_predecoder.hw.llr import (
    bits_to_adc_word, hw_drift_score_q16, int8_to_llr3, message_llr_int,
)
from pim_predecoder.hw.legacy_int8 import LegacyGemvMlpHw as GemvMlpHw
from pim_predecoder.scripts import paired_precision_diagnostic as diag


def test_rom_matches_checkpoint_without_reexport():
    hw = GemvMlpHw.from_weights_dir()
    state = torch.load(diag.REPO / diag.CHECKPOINT, weights_only=True, map_location="cpu")
    for layer in ("fc1", "fc2", "gate"):
        for parameter, suffix in (("weight", "w"), ("bias", "b")):
            expected, _ = _quantize_int8(state[f"{layer}.{parameter}"].numpy())
            actual = getattr(hw, f"{layer}_{suffix}")
            np.testing.assert_array_equal(actual.ravel(), expected.ravel())


def test_real_feature_rows_and_integer_datapath(rng):
    # Every possible four-read, two-bit history in each column position.
    histories = (np.arange(256)[:, None] >> np.arange(8)) & 1
    reads = np.stack([histories, histories[::-1]], axis=1).reshape(256, 2, 4, 2)
    reads = reads.transpose(0, 2, 1, 3).reshape(256, 4, 4)
    feats, _ = build_gemv_features(reads, diag.P)
    hw = GemvMlpHw.from_weights_dir()
    anchor = diag.integer_anchor(reads)
    q = float_feat_to_int8(feats)
    corrected, scores = diag.integer_mlp(hw, q, anchor)
    drift, q16 = diag.drift_scores(reads)
    for i, cycles in enumerate(reads):
        assert q16[i] == hw_drift_score_q16(cycles[None])
        assert drift[i] == (cycles[:-1] != cycles[1:]).mean()
        for s in range(2):
            pairs = cycles[:, 2*s:2*s+2]
            a = sum(message_llr_int(bits_to_adc_word(*pair)) for pair in pairs)
            np.testing.assert_array_equal(anchor[i, s], a)
            row = float_feat_to_int8(feats[i, s])
            np.testing.assert_array_equal(q[i, s], row)
            expected, score = hw.forward(row, a.astype(np.int8))
            np.testing.assert_array_equal(corrected[i, s], expected)
            assert scores[i, s] == score

    # Full signed-byte range, including overflows at the anchor+delta adder.
    x = rng.integers(-128, 128, (512, 13), dtype=np.int8)
    a = rng.choice(np.array([-128, 127], np.int8), size=(len(x), 3))
    corr, score = diag.integer_mlp(hw, x, a)
    reference = [hw.forward(row, anc) for row, anc in zip(x, a)]
    np.testing.assert_array_equal(corr, [v[0] for v in reference])
    np.testing.assert_array_equal(score, [v[1] for v in reference])
    delta, _ = diag.integer_mlp(hw, x, np.zeros_like(a))
    wide_sum = a.astype(np.int16) + delta
    assert np.any(wide_sum > 127) and np.any(wide_sum < -128)


def test_gate_lut_and_codeword_thresholds():
    # Construct an exact preactivation byte: acc = 16 * x[0].
    hw = GemvMlpHw.from_weights_dir()
    hw.gate_w[:] = 0
    hw.gate_w[0] = 16
    hw.gate_b[:] = 0
    x = np.zeros((8, 13), np.int8)
    x[:, 0] = [-128, -8, -7, 0, 1, 8, 9, 127]
    _, q = diag.integer_mlp(hw, x, np.zeros((8, 3), np.int8))
    np.testing.assert_array_equal(q, [2621, 2621, 19660, 19660, 45875, 45875, 62914, 62914])

    # Lower/upper drift endpoints inclusive. Last symbol tips exact score sum
    # across equality, with one case just 1 Q16 unit short *in the sum*.
    scores = np.tile([39320, 39322], (6, 1))
    scores[-2:, 1] += [-1, 1]
    mean, use = diag.integer_gate(np.array([261, 262, 1376, 1377, 262, 1376]), scores)
    np.testing.assert_array_equal(mean, [39321, 39321, 39321, 39321, 39320, 39321])
    np.testing.assert_array_equal(use, [False, True, True, False, False, True])


def test_sat3_raw_lanes_and_mux_fallback():
    lane = np.arange(-128, 128, dtype=np.int8)
    # The V1 adapter saturated the raw lanes (no shift); V2 shifts first.
    np.testing.assert_array_equal(diag.sat3(lane), [int8_to_llr3(i, shift=0) for i in lane])
    # Clipping after max-normalising would give a different prior for [8,4,0].
    a = diag.sat3(np.tile([8, 4, 0], (2, 3, 1)))
    out = diag.sat3(np.tile([-8, 3, 1], (2, 3, 1)))
    mux = diag.mux_sensitivity(a, out, np.array([True, False]), 2)
    np.testing.assert_array_equal(mux[0], [[-4, 3, 1], [-4, 3, 1], [3, 3, 0]])
    np.testing.assert_array_equal(mux[1], [[3, 3, 0]] * 3)


def test_released_block_result():
    # Cheap regression for the recorded run; the diagnostic itself additionally
    # fails on any per-word archive mismatch before writing its result.
    r = json.loads(diag.OUTPUT.read_text())
    gate = r["gate"]
    assert (gate["float_accept"], gate["int_accept"], gate["disagree"]) == (1993, 1970, 23)
    assert round(gate["float_score_mean"], 4) == 0.9845
    assert round(gate["int_score_mean"], 4) == 0.6251
    assert not any(r["archive_check"]["per_word_mismatches"].values())
    with np.load(diag.ARCHIVE) as z:
        for name, tag in [("float_anchor", "bp"), ("float_hybrid", "sel")]:
            m = r["software_bp"][name]
            assert m["bit_errors"] == z[f"p5e-03/{tag}_bit"][:2000].sum()
            assert m["symbol_errors"] == z[f"p5e-03/{tag}_sym"][:2000].sum()
    for m in r["software_bp"].values():
        assert m["BER"] == m["bit_errors"] / 4352000
        assert m["SER"] == m["symbol_errors"] / 2176000
        assert m["iterations"] == 3
