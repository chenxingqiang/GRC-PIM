"""The superseded INT8 prototype (release before the V2 fixed-point datapath).

Kept so that the paired diagnostics that document its failure
(scripts/paired_precision_diagnostic.py, scripts/paired_precision_sweep.py)
remain reproducible. Its ROMs live in rtl/Weights_v1. Its arithmetic:

* anchor = four-read sum of the 3-bit MESSAGE_TRANS look-up (units of the
  ECC decoder's 3-bit LLR, not nats);
* hidden = relu(acc[11:4]); delta = acc[11:4] (no bound, no gate multiply);
* gate = 4-step sigmoid LUT on acc[11:4];
* LLR_OUT = int8(anchor + delta).

Per-layer weights were scaled to +-127 independently and never rescaled back,
so the residual is one order of magnitude larger than the anchor.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pim_predecoder.paths import RTL

LEGACY_WEIGHTS = RTL / "Weights_v1"


def _read_hex_int8(path: Path) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    return np.array(vals, dtype=np.uint8).view(np.int8)


def _gate_pre_hw(acc: int) -> int:
    v = (acc >> 4) & 0xFF
    return v - 256 if v >= 128 else v


def _relu_hw(acc: int) -> int:
    return max(0, _gate_pre_hw(acc))


def _sigmoid_lut_q16(x: int) -> int:
    if x <= -8:
        return 2621
    if x <= 0:
        return 19660
    if x <= 8:
        return 45875
    return 62914


def quantize_int8_legacy(arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-tensor symmetric quantisation of the V1 export (peak -> 127)."""
    arr = arr.astype(np.float64)
    peak = max(float(np.abs(arr).max()), 1e-12)
    scale = 127.0 / peak
    return np.clip(np.round(arr * scale), -128, 127).astype(np.int8), scale


@dataclass
class LegacyGemvMlpHw:
    fc1_w: np.ndarray
    fc1_b: np.ndarray
    fc2_w: np.ndarray
    fc2_b: np.ndarray
    gate_w: np.ndarray
    gate_b: np.ndarray
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_weights_dir(cls, d: Path = LEGACY_WEIGHTS) -> "LegacyGemvMlpHw":
        meta = json.loads((d / "quant_meta.json").read_text())
        return cls(
            fc1_w=_read_hex_int8(d / "fc1_w.hex").reshape(24, 13),
            fc1_b=_read_hex_int8(d / "fc1_b.hex").reshape(24),
            fc2_w=_read_hex_int8(d / "fc2_w.hex").reshape(3, 24),
            fc2_b=_read_hex_int8(d / "fc2_b.hex").reshape(3),
            gate_w=_read_hex_int8(d / "gate_w.hex").reshape(13),
            gate_b=_read_hex_int8(d / "gate_b.hex").reshape(1),
            meta=meta,
        )

    def forward(self, feat_i8: np.ndarray, llr_anchor_i8: np.ndarray) -> tuple[np.ndarray, int]:
        hidden = np.zeros(24, dtype=np.int8)
        for h in range(24):
            s = int(self.fc1_b[h])
            for i in range(13):
                s += int(feat_i8[i]) * int(self.fc1_w[h, i])
            hidden[h] = np.int8(_relu_hw(s))
        delta = np.zeros(3, dtype=np.int8)
        for o in range(3):
            s = int(self.fc2_b[o])
            for h in range(24):
                s += int(hidden[h]) * int(self.fc2_w[o, h])
            delta[o] = np.int8(_gate_pre_hw(s))
        gs = int(self.gate_b[0])
        for i in range(13):
            gs += int(feat_i8[i]) * int(self.gate_w[i])
        gate_q16 = _sigmoid_lut_q16(_gate_pre_hw(gs))
        llr_out = llr_anchor_i8.astype(np.int16) + delta.astype(np.int16)
        return llr_out.astype(np.int8), gate_q16
