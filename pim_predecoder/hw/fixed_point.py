"""Fixed-point GRC-PIM datapath that tracks the floating-point algorithm.

The released INT8 prototype (``hw/simulate.GemvMlpHw``) accumulates a 3-bit
LLR look-up for the anchor and adds an unscaled accumulator slice as the
residual, so its output is not the algorithm of the manuscript (the paired
diagnostics in ``scripts/paired_precision_*`` quantify the gap). This module
is the integer datapath that replaces it. Every operation is an integer
operation a small digital block can perform, and the Python here is the
bit-exact golden model for the revised RTL (``rtl/INT8_GEMV_MLP.v`` V2).

Fixed scales (constants, shared by Python and RTL):

* ``ANCHOR_SCALE = 2``   LSB per nat for every LLR lane. The anchor is the
  max-normalised four-read log-likelihood, saturated to int8 [-128, 0], i.e.
  [-64, 0] nat. Floors of -16 and -32 nat were measured to cost B' a 5x and
  (at p_bit = 1e-4) a 3x BER penalty; -64 nat costs none at any tested point.
  The residual is bounded by |c| = 2 nat = 4 LSB.
* ``PRE_SCALE = 16``     LSB per nat for the two pre-activations that feed the
  tanh and sigmoid look-ups; int8 covers +-8 nat, past which both saturate.

Per-checkpoint integer parameters (``export_v2``):

* ``fc1_w, fc1_b``  int8 weights with the per-feature INT8 divisors folded in
  (so the dot product is one scale), int32 bias in accumulator units;
* ``fc2_w, fc2_b``, ``gate_w, gate_b`` likewise;
* three requantisers ``(M, n)``: ``y = (acc * M + 2**(n-1)) >> n`` then
  saturate, mapping each accumulator into the next layer's int8 scale.

Two constant look-ups (checkpoint independent): ``TANH_LUT[z] = round(16 *
c * tanh(z / 16 / c))`` and ``SIGMOID_LUT[g] = round(65535 * sigma(g / 16))``.
The output is ``sat8(anchor + round(TANH_LUT[z] * SIGMOID_LUT[g] / 65536))``,
i.e. the manuscript's ``l_B' + g(x) * c tanh(./c)`` in 1/ANCHOR_SCALE-nat units.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pim_predecoder.core.codec import GF

ANCHOR_SCALE = 2
PRE_SCALE = 16
CLIP = 2.0
GATE_Q = 65535

# INT8 contract for the 13 off-chip features (hw/feat.py uses the same
# constants). Feature i is sent as round(127 * (f_i + OFFSET_i) / DIVISOR_i).
FEAT_DIVISORS = np.array([2.5, 2.5, 2.5, 1, 1, 1, 1, 0.5, 0.5, 1, 1, 1.1, 1], np.float64)
FEAT_OFFSETS = np.array([0, 0, 0, 0, 0, 0, 0, -0.5, -0.5, 0, 0, 0, 0], np.float64)


def penalty(p_bit: float) -> int:
    """Per-unit-Hamming-distance log-likelihood penalty in 1/ANCHOR_SCALE-nat units."""
    return int(round(ANCHOR_SCALE * (np.log(1 - p_bit) - np.log(p_bit))))


def quantise_features(feats: np.ndarray) -> np.ndarray:
    x = (feats.astype(np.float64) + FEAT_OFFSETS) / FEAT_DIVISORS
    return np.clip(np.round(x * 127.0), -128, 127).astype(np.int8)


_CAND = np.array([[0, 0], [0, 1], [1, 0]], dtype=np.int64)


def anchor_int(reads: np.ndarray, pen: int) -> tuple[np.ndarray, np.ndarray]:
    """(int8 max-normalised anchor, int16 raw accumulator) from (B, T, 2n) bits.

    Per read and candidate the lane receives ``-dist * pen``; the T reads are
    summed (int16), the per-symbol maximum subtracted, and the result
    saturated to [-128, 0]. In hardware this is a 4-entry look-up per read
    plus a 3-lane accumulator; the normalisation is three compares.
    """
    b, t, two_n = reads.shape
    bits = reads.reshape(b, t, two_n // 2, 2).astype(np.int64)
    dist = np.abs(bits[..., None, :] - _CAND[None, None, None]).sum(-1)  # (B,T,n,3)
    acc = (-dist * pen).sum(axis=1).astype(np.int16)                          # (B,n,3)
    norm = acc - acc.max(axis=-1, keepdims=True)
    return np.clip(norm, -128, 0).astype(np.int8), acc


def _sym_quant(w: np.ndarray) -> tuple[np.ndarray, float]:
    peak = max(float(np.abs(w).max()), 1e-12)
    scale = 127.0 / peak
    return np.clip(np.round(w * scale), -127, 127).astype(np.int8), scale


def _requant_const(ratio: float, bits: int = 15) -> tuple[int, int]:
    """Integer (M, n) with M < 2**bits such that M / 2**n ~= ratio."""
    n = 0
    while ratio * 2 ** (n + 1) < 2 ** bits and n < 40:
        n += 1
    return int(round(ratio * 2 ** n)), n


def requant(acc: np.ndarray, m: int, n: int) -> np.ndarray:
    y = (acc.astype(np.int64) * m + (1 << (n - 1))) >> n
    return np.clip(y, -128, 127).astype(np.int8)


TANH_LUT = np.round(ANCHOR_SCALE * CLIP * np.tanh(np.arange(-128, 128) / PRE_SCALE / CLIP)).astype(np.int8)
SIGMOID_LUT = np.round(GATE_Q / (1 + np.exp(-np.arange(-128, 128) / PRE_SCALE))).astype(np.int32)


def lut(table: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return table[idx.astype(np.int64) + 128]


@dataclass
class FixedPointParams:
    fc1_w: np.ndarray   # (24, 13) int8
    fc1_b: np.ndarray   # (24,) int32, accumulator units
    fc2_w: np.ndarray   # (3, 24) int8
    fc2_b: np.ndarray   # (3,) int32
    gate_w: np.ndarray  # (13,) int8
    gate_b: np.ndarray  # (1,) int32
    rq1: tuple[int, int]   # accumulator -> hidden int8
    rq2: tuple[int, int]   # accumulator -> z int8 (PRE_SCALE per nat)
    rqg: tuple[int, int]   # accumulator -> g int8 (PRE_SCALE per nat)
    meta: dict

    def forward(self, feat_i8: np.ndarray, anchor_i8: np.ndarray):
        """Vectorised golden model. feat (..., 13) int8, anchor (..., 3) int8.

        Returns (out int8 (..., 3), gate Q16 int32 (...), z int8, g int8).
        """
        x = feat_i8.astype(np.int64)
        acc1 = x @ self.fc1_w.T.astype(np.int64) + self.fc1_b
        h = np.maximum(requant(acc1, *self.rq1), 0).astype(np.int64)
        acc2 = h @ self.fc2_w.T.astype(np.int64) + self.fc2_b
        z = requant(acc2, *self.rq2)
        accg = x @ self.gate_w.astype(np.int64) + self.gate_b[0]
        g = requant(accg, *self.rqg)
        delta = lut(TANH_LUT, z).astype(np.int64)                 # 1/16 nat
        gate = lut(SIGMOID_LUT, g).astype(np.int64)                # Q16
        scaled = (delta * gate[..., None] + (1 << 15)) >> 16
        out = np.clip(anchor_i8.astype(np.int64) + scaled, -128, 127).astype(np.int8)
        return out, gate.astype(np.int32), z, g

    # ----- serialisation -------------------------------------------------
    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)

        def hexfile(name, values, width):
            mask = (1 << width) - 1
            lines = [f"{int(v) & mask:0{width // 4}x}" for v in np.asarray(values).reshape(-1)]
            (out_dir / f"{name}.hex").write_text("\n".join(lines) + "\n")

        hexfile("fc1_w", self.fc1_w, 8)
        hexfile("fc1_b", self.fc1_b, 32)
        hexfile("fc2_w", self.fc2_w, 8)
        hexfile("fc2_b", self.fc2_b, 32)
        hexfile("gate_w", self.gate_w, 8)
        hexfile("gate_b", self.gate_b, 32)
        hexfile("requant", [self.rq1[0], self.rq1[1], self.rq2[0], self.rq2[1],
                            self.rqg[0], self.rqg[1]], 32)
        hexfile("tanh_lut", TANH_LUT, 8)
        hexfile("sigmoid_lut", SIGMOID_LUT, 16)
        (out_dir / "quant_meta.json").write_text(json.dumps(
            dict(self.meta, format="v2", anchor_scale=ANCHOR_SCALE, pre_scale=PRE_SCALE,
                 clip=CLIP, rq1=list(self.rq1), rq2=list(self.rq2), rqg=list(self.rqg),
                 feat_divisors=FEAT_DIVISORS.tolist(), feat_offsets=FEAT_OFFSETS.tolist()),
            indent=2) + "\n")

    @classmethod
    def load(cls, d: Path) -> "FixedPointParams":
        meta = json.loads((d / "quant_meta.json").read_text())
        if meta.get("format") != "v2":
            raise ValueError(f"{d} does not hold v2 fixed-point parameters")

        def rd(name, width, signed=True):
            vals = [int(l, 16) for l in (d / f"{name}.hex").read_text().split()]
            a = np.array(vals, dtype=np.int64)
            if signed:
                a = np.where(a >= 1 << (width - 1), a - (1 << width), a)
            return a

        return cls(fc1_w=rd("fc1_w", 8).reshape(24, 13).astype(np.int8),
                   fc1_b=rd("fc1_b", 32).astype(np.int32),
                   fc2_w=rd("fc2_w", 8).reshape(3, 24).astype(np.int8),
                   fc2_b=rd("fc2_b", 32).astype(np.int32),
                   gate_w=rd("gate_w", 8).astype(np.int8),
                   gate_b=rd("gate_b", 32).astype(np.int32),
                   rq1=tuple(meta["rq1"]), rq2=tuple(meta["rq2"]), rqg=tuple(meta["rqg"]),
                   meta=meta)


def export_v2(model, calib_feats: np.ndarray, checkpoint: str = "") -> FixedPointParams:
    """Quantise a GEMVResidualCalibrator into FixedPointParams.

    ``calib_feats`` (M, 13) float features from the training channel set the
    hidden-layer int8 scale (its 99.9th percentile maps to 127).
    """
    import torch
    with torch.no_grad():
        w1 = model.fc1.weight.cpu().numpy().astype(np.float64)
        b1 = model.fc1.bias.cpu().numpy().astype(np.float64)
        w2 = model.fc2.weight.cpu().numpy().astype(np.float64)
        b2 = model.fc2.bias.cpu().numpy().astype(np.float64)
        wg = model.gate.weight.cpu().numpy().astype(np.float64).reshape(-1)
        bg = float(model.gate.bias.cpu().numpy()[0])
        hidden = torch.relu(model.fc1(torch.from_numpy(calib_feats.astype(np.float32)))).numpy()
    # Feature i arrives as x_q = 127 (f_i + off_i) / div_i, so fold the
    # divisor into the weight and the offset into the bias.
    sx = 127.0 / FEAT_DIVISORS                                   # x_q = sx * (f + off)
    w1f = w1 / sx                                                 # w1f * x_q = w1 * (f + off)
    b1f = b1 - w1 @ FEAT_OFFSETS
    wgf = wg / sx
    bgf = bg - wg @ FEAT_OFFSETS
    q1, s1 = _sym_quant(w1f)                                      # acc1 = s1 * pre1
    h_max = max(float(np.quantile(hidden, 0.999)), 1e-6)
    sh = 127.0 / h_max                                            # h_q = sh * h
    q2, s2 = _sym_quant(w2 / sh)                                  # acc2 = s2 * sh * h_q/sh ... = s2 * z... see below
    qg, sg = _sym_quant(wgf)
    # acc2 = sum q2 * h_q = s2 * sum (w2/sh) * sh * h = s2 * (w2 h); so z = acc2 / s2 (+ b2).
    return FixedPointParams(
        fc1_w=q1, fc1_b=np.round(b1f * s1).astype(np.int32),
        fc2_w=q2, fc2_b=np.round(b2 * s2).astype(np.int32),
        gate_w=qg, gate_b=np.round(np.array([bgf]) * sg).astype(np.int32),
        rq1=_requant_const(sh / s1), rq2=_requant_const(PRE_SCALE / s2), rqg=_requant_const(PRE_SCALE / sg),
        meta=dict(checkpoint=checkpoint, hidden=24, scales=dict(s1=s1, sh=sh, s2=s2, sg=sg, h_max=h_max)))
