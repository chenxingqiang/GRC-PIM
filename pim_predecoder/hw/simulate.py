"""Cycle-level Python model of GRC_PIM_TOP (V2 fixed-point datapath).

Mirrors, bit for bit:
  - LLR_READ_LUT + lane accumulation + max-normalised int8 anchor
    (``fixed_point.anchor_int``)
  - DRIFT_DETECTOR_CODEWORD Q16 score (``hw.llr.hw_drift_score_q16``)
  - GEMV_MLP_CORE / GEMV_MLP_PIPE (``fixed_point.FixedPointParams.forward``)
  - the dual gate of GRC_PIM_TOP (drift band and summed acceptance score)

The superseded INT8 prototype is in ``hw/legacy_int8.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pim_predecoder.hw import fixed_point as fx
from pim_predecoder.hw.llr import hw_drift_score_q16
from pim_predecoder.paths import RTL_WEIGHTS

WEIGHTS_DIR = RTL_WEIGHTS
# Must match the defaults in rtl/GRC_PIM_TOP.v (1024-symbol band, Eq. (7)).
TAU_D_Q16 = 262      # 0.004 * 65535
TAU_D_MAX_Q16 = 1376  # 0.021 * 65535
TAU_G_Q16 = 39321    # 0.6
DEFAULT_PENALTY = fx.penalty(5e-3)   # 11 at ANCHOR_SCALE = 2


def read_lanes(hi: int, lo: int, pen: int) -> np.ndarray:
    """LLR_READ_LUT: -dist * PENALTY for candidates (0,0), (0,1), (1,0)."""
    d = np.array([hi + lo, hi + (1 - lo), (1 - hi) + lo], dtype=np.int32)
    return -d * pen


def normalise_anchor(acc: np.ndarray) -> np.ndarray:
    """Max-normalise three accumulated lanes and saturate to int8 [-128, 0]."""
    d = acc.astype(np.int64) - int(acc.max())
    return np.clip(d, -128, 0).astype(np.int8)


@dataclass
class GemvMlpHw:
    """Per-symbol wrapper over the V2 golden model, matching the RTL ports."""
    params: fx.FixedPointParams

    @classmethod
    def from_weights_dir(cls, d: Path = WEIGHTS_DIR) -> "GemvMlpHw":
        return cls(fx.FixedPointParams.load(Path(d)))

    @property
    def meta(self) -> dict:
        return self.params.meta

    def forward(self, feat_i8: np.ndarray, llr_anchor_i8: np.ndarray) -> tuple[np.ndarray, int]:
        out, gate, _, _ = self.params.forward(
            np.asarray(feat_i8, dtype=np.int8).reshape(1, 13),
            np.asarray(llr_anchor_i8, dtype=np.int8).reshape(1, 3))
        return out[0], int(gate[0])


@dataclass
class GrcPimSim:
    n_cycles: int = 4
    penalty: int = DEFAULT_PENALTY
    tau_d_q16: int = TAU_D_Q16
    tau_d_max_q16: int = TAU_D_MAX_Q16
    tau_g_q16: int = TAU_G_Q16
    accum: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int32))
    cycle_cnt: int = 0
    gate_sum: int = 0
    gate_cnt: int = 0
    drift_q16: int = 0
    mlp: GemvMlpHw | None = None

    def reset_symbol(self) -> None:
        self.accum[:] = 0
        self.cycle_cnt = 0

    def feed_cycle(self, hi: int, lo: int, *, cycle_last: bool = True) -> None:
        self.accum += read_lanes(hi, lo, self.penalty)
        if cycle_last:
            self.cycle_cnt += 1

    def finish_symbol(self, feat_i8: np.ndarray | None, *,
                      noisy_bits_cycles: list[tuple[int, int]] | None = None) -> dict:
        if noisy_bits_cycles is not None and len(noisy_bits_cycles) >= 2:
            bits_3d = np.array(noisy_bits_cycles, dtype=np.int8)[None, :, :]
            self.drift_q16 = hw_drift_score_q16(bits_3d)
        anchor = normalise_anchor(self.accum)
        gate_mean_q16, use_gemv, llr_out = 0, False, anchor.copy()
        if feat_i8 is not None and self.mlp is not None:
            llr_gemv, gate_q16 = self.mlp.forward(feat_i8, anchor)
            self.gate_sum += gate_q16
            self.gate_cnt += 1
            gate_mean_q16 = self.gate_sum // max(1, self.gate_cnt)
            use_gemv = (self.tau_d_q16 <= self.drift_q16 <= self.tau_d_max_q16
                        and self.gate_sum >= self.tau_g_q16 * self.gate_cnt)
            if use_gemv:
                llr_out = llr_gemv
        return {"accum": self.accum.tolist(), "anchor": anchor.tolist(),
                "llr_out": llr_out.tolist(), "drift_q16": self.drift_q16,
                "gate_mean_q16": gate_mean_q16, "use_gemv": use_gemv}


def run_self_test() -> dict:
    """Sanity checks on the lane LUT, normalisation, LUTs and the drift score."""
    results: dict = {"tests": []}
    lanes = read_lanes(1, 0, 11)
    results["tests"].append({"name": "lanes_read_10", "pass": lanes.tolist() == [-11, -22, 0],
                             "got": lanes.tolist()})
    anchor = normalise_anchor(np.array([-44, -22, -300]))
    results["tests"].append({"name": "normalise_saturates", "pass": anchor.tolist() == [-22, 0, -128],
                             "got": anchor.tolist()})
    results["tests"].append({"name": "tanh_lut_odd_bounded",
                             "pass": int(fx.TANH_LUT[128]) == 0 and int(fx.TANH_LUT.max()) == 4
                             and bool(np.all(fx.TANH_LUT[128:] + fx.TANH_LUT[128::-1][:128] == 0))})
    results["tests"].append({"name": "sigmoid_lut_monotonic",
                             "pass": bool(np.all(np.diff(fx.SIGMOID_LUT) >= 0)) and int(fx.SIGMOID_LUT[128]) == 32768})
    identical = np.zeros((1, 4, 4), dtype=np.int8)
    results["tests"].append({"name": "drift_identical_zero", "pass": hw_drift_score_q16(identical) == 0})
    flip = np.array([[[0, 0, 0, 0], [1, 1, 1, 1]]], dtype=np.int8)
    results["tests"].append({"name": "drift_all_flip_high", "pass": hw_drift_score_q16(flip) == 65535})
    results["all_pass"] = all(t["pass"] for t in results["tests"])
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(run_self_test(), indent=2))
