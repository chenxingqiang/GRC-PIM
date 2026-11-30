"""Export a trained GEMV calibrator to the V2 fixed-point ROMs for the RTL.

Writes, into ``--out-dir``: ``fc1_w/fc1_b/fc2_w/fc2_b/gate_w/gate_b.hex`` (int8
weights, int32 biases in accumulator units), ``requant.hex`` (three (M, n)
pairs), ``tanh_lut.hex`` / ``sigmoid_lut.hex`` (checkpoint independent) and
``quant_meta.json``. See ``hw/fixed_point.py`` for the arithmetic.

The hidden-layer scale is calibrated on a training-channel draw (E2 strong
drift at p_bit = 3e-3, a fixed calibration seed), never on test streams.

Usage:
  python3 -m pim_predecoder.hw.export_weights \\
      --checkpoint pim_predecoder/_cache/gemv_k1024_n1088_r16_17_T4_d5e-03_b5e-03_s600_bs48_h24_seed1.pt \\
      --out-dir pim_predecoder/rtl/Weights
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch

from pim_predecoder.core.codec import GF, encode, load_HG
from pim_predecoder.core.gemv_calibrator import GEMVResidualCalibrator, build_gemv_features
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.hw import fixed_point as fx
from pim_predecoder.paths import REPO, RTL_WEIGHTS

CALIB_SEED = 12345
CALIB_P_BIT = 3e-3
CALIB_CODEWORDS = 200


def matrix_from_checkpoint(checkpoint: Path) -> tuple[int, str]:
    m = re.search(r"_k(\d+)_n\d+_r(\d+_\d+)_", checkpoint.name)
    if not m:
        raise ValueError(f"cannot infer code matrix from {checkpoint.name}")
    return int(m.group(1)), m.group(2)


def calibration_features(G: np.ndarray, n_cycles: int = 4) -> np.ndarray:
    rng = np.random.default_rng(CALIB_SEED)
    clean = encode(rng.integers(0, GF, size=(CALIB_CODEWORDS, G.shape[0])), G)
    reads = apply_pim_noise_3d(clean, n_cycles=n_cycles, p_indep=CALIB_P_BIT,
                               p_drift=5e-3, drift_persist=3, p_row_burst=5e-3, rng=rng)
    feats, _ = build_gemv_features(reads, CALIB_P_BIT)
    return feats.reshape(-1, feats.shape[-1])


def export_checkpoint(checkpoint: Path, out_dir: Path, hidden: int = 24) -> dict:
    model = GEMVResidualCalibrator(hidden=hidden)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    info, rate = matrix_from_checkpoint(Path(checkpoint))
    _, G = load_HG(REPO, info, rate)
    params = fx.export_v2(model, calibration_features(G), checkpoint=str(checkpoint))
    params.save(Path(out_dir))
    print(f"[export] wrote V2 fixed-point ROMs to {out_dir}")
    return params.meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=RTL_WEIGHTS)
    ap.add_argument("--hidden", type=int, default=24)
    args = ap.parse_args()
    export_checkpoint(args.checkpoint, args.out_dir, hidden=args.hidden)


if __name__ == "__main__":
    main()
