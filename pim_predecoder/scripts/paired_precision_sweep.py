"""Paired float / integer-model diagnostic over every published E2 seed.

Extends ``paired_precision_diagnostic`` (seed 1, K=1024, one block) to the
first 2,000-codeword block of every seed x p_bit x scale of the per-codeword
replay. For each point the same four reads are turned into

  float_anchor   the probabilistic four-read B' (the headline baseline),
  float_hybrid   B' with the checkpoint's gated, tanh-bounded residual on
                 words the floating-point gate admits,
  int8_anchor    the 3-bit LLR look-up accumulated over four reads, as
                 GRC_PIM_TOP holds it,
  int8_hybrid    GRC_PIM_TOP.OUT_LLR: anchor + acc[11:4] residual on words
                 the integer gate admits (per-layer INT8 weights quantised
                 exactly as hw/export_weights.py does, no ROM files needed),
  sat3_anchor /  the two integer priors after the LLR_INT8_TO_ECC3 adapter's
  sat3_hybrid    componentwise saturation to [-4, 3],
  v2_anchor /    the revised fixed-point datapath (hw/fixed_point.py): int8
  v2_hybrid      LLR lanes at 1/2 nat, requantised INT8 MLP, tanh and sigmoid
                 look-ups, residual scaled by the gate; calibrated on a fixed
                 training-channel draw disjoint from every test stream,

and decodes each with the same software GF(3) BP decoder (3 iterations,
block-level syndrome stop). The float columns are checked word for word
against the archived per-codeword arrays, which pins the stream alignment.
Everything is software BP on model priors; nothing here is an ECC_TOP or
silicon error rate.

    .venv/bin/python -m pim_predecoder.scripts.paired_precision_sweep \
        --scale 1024 --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pim_predecoder.core.codec import GF, bp_decode, encode, load_HG
from pim_predecoder.core.gemv_calibrator import GEMVResidualCalibrator, build_gemv_features
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.experiments.gemv import _train_or_load_gemv
from pim_predecoder.experiments.percodeword import _per_cw_errors
from pim_predecoder.hw.export_weights import calibration_features
from pim_predecoder.hw.feat import float_feat_to_int8
from pim_predecoder.hw import fixed_point as fx
from pim_predecoder.hw.legacy_int8 import LegacyGemvMlpHw as GemvMlpHw, quantize_int8_legacy as _quantize_int8
from pim_predecoder.paths import REPO, RESULTS
from pim_predecoder.scripts.paired_precision_diagnostic import (
    drift_scores, integer_anchor, integer_mlp, sat3,
)

DEST = RESULTS / "revision_n100k" / "percodeword"
P_BITS = (5e-3, 3e-3, 1e-3, 3e-4, 1e-4)
SCALES = {
    1024: dict(rate="16_17", steps=600, batch=48, band=(0.004, 0.021)),
    256: dict(rate="8_9", steps=900, batch=128, band=(0.002, 0.025)),
}
TAU_G = 0.6
BLOCK, N_CW, T = 2000, 100000, 4


def v2_params(model, G) -> fx.FixedPointParams:
    """Fixed-point export calibrated on a training-channel draw (not test data)."""
    return fx.export_v2(model, calibration_features(G))


def quantised_hw(model: GEMVResidualCalibrator) -> GemvMlpHw:
    """The ROM the export script would write for this checkpoint, in memory."""
    q = {name: _quantize_int8(p.detach().cpu().numpy())[0]
         for name, p in (("fc1_w", model.fc1.weight), ("fc1_b", model.fc1.bias),
                         ("fc2_w", model.fc2.weight), ("fc2_b", model.fc2.bias),
                         ("gate_w", model.gate.weight), ("gate_b", model.gate.bias))}
    return GemvMlpHw(fc1_w=q["fc1_w"].reshape(24, 13), fc1_b=q["fc1_b"].reshape(24),
                     fc2_w=q["fc2_w"].reshape(3, 24), fc2_b=q["fc2_b"].reshape(3),
                     gate_w=q["gate_w"].reshape(13), gate_b=q["gate_b"].reshape(1))


def _q16(x: float) -> int:
    return round(x * 65535)


@torch.inference_mode()
def point(model, hw, reads, p, band, archive, tag, H, clean, v2=None):
    d_min, d_max = band
    lo, hi, g_q = _q16(d_min), _q16(d_max), _q16(TAU_G)
    feats, fp = build_gemv_features(reads, p)
    llr, gate = model(torch.from_numpy(feats), torch.from_numpy(fp))
    llr, fscore = llr.numpy(), gate.mean(dim=(1, 2)).numpy()
    drift, q16 = drift_scores(reads)
    fu = (drift >= d_min) & (drift <= d_max) & (fscore >= TAU_G)
    anchor = integer_anchor(reads)
    corr, scores = integer_mlp(hw, float_feat_to_int8(feats), anchor)
    total = scores.sum(axis=1, dtype=np.int64)
    iu = (q16 >= lo) & (q16 <= hi) & (total >= g_q * scores.shape[1])
    priors = dict(
        float_anchor=fp, float_hybrid=np.where(fu[:, None, None], llr, fp),
        int8_anchor=anchor, int8_hybrid=np.where(iu[:, None, None], corr, anchor))
    priors["sat3_anchor"] = sat3(priors["int8_anchor"])
    priors["sat3_hybrid"] = sat3(priors["int8_hybrid"])
    v2_stats = {}
    if v2 is not None:
        anc2, _ = fx.anchor_int(reads, fx.penalty(p))
        out2, gq2, _, _ = v2.forward(fx.quantise_features(feats), anc2)
        vu = (q16 >= lo) & (q16 <= hi) & (gq2.sum(axis=1, dtype=np.int64) >= g_q * gq2.shape[1])
        # v2 priors are in 1/ANCHOR_SCALE nat; convert for the float decoder.
        priors["v2_anchor"] = anc2.astype(np.float32) / fx.ANCHOR_SCALE
        priors["v2_hybrid"] = np.where(vu[:, None, None], out2, anc2).astype(np.float32) / fx.ANCHOR_SCALE
        v2_stats = dict(v2_accept=int(vu.sum()), v2_float_disagree=int((vu != fu).sum()),
                        v2_score_mean=float(gq2.mean() / 65535),
                        v2_residual_abs_mean_nat=float(np.abs(out2.astype(np.int16) - anc2).mean() / fx.ANCHOR_SCALE),
                        v2_argmax_flip=float((out2.argmax(-1) != anc2.argmax(-1)).mean()))

    # Stream alignment: float decisions must match the archived replay.
    ref = {k: archive[f"{tag}/{k}"][:BLOCK] for k in ("drift_q16", "cw_use", "bp_bit", "sel_bit")}
    assert np.array_equal(q16, ref["drift_q16"]), "drift_q16 differs from archive"
    assert np.array_equal(fu, ref["cw_use"]), "float gate decisions differ from archive"

    out = dict(p_bit=p, float_accept=int(fu.sum()), int_accept=int(iu.sum()),
               both_accept=int((fu & iu).sum()), float_only=int((fu & ~iu).sum()),
               int_only=int((~fu & iu).sum()),
               float_score_mean=float(fscore.mean(dtype=np.float64)),
               int_score_mean=float(total.mean() / scores.shape[1] / 65535),
               drift_band_disagreements=int(np.count_nonzero(
                   ((drift >= d_min) & (drift <= d_max)) != ((q16 >= lo) & (q16 <= hi)))),
               residual_abs_mean_float=float(np.abs(llr - fp).mean()),
               residual_abs_mean_int=float(np.abs(corr.astype(np.int16) - anchor).mean()),
               anchor_abs_mean_float=float(np.abs(fp).mean()),
               anchor_abs_mean_int=float(np.abs(anchor).mean()),
               argmax_flip_float=float((llr.argmax(-1) != fp.argmax(-1)).mean()),
               argmax_flip_int=float((corr.argmax(-1) != anchor.argmax(-1)).mean()),
               paths={}, **v2_stats)
    for name, prior in priors.items():
        l = prior.astype(np.float32)
        l -= l.max(axis=-1, keepdims=True)
        x, _, it = bp_decode(l, H, n_iter=3, early_stop=True)
        sym, bit = _per_cw_errors(x, clean)
        if name == "float_anchor":
            assert np.array_equal(bit, ref["bp_bit"]), "float B' decode differs from archive"
        if name == "float_hybrid":
            assert np.array_equal(bit, ref["sel_bit"]), "float gated decode differs from archive"
        out["paths"][name] = dict(bit_errors=int(bit.sum()), symbol_errors=int(sym.sum()),
                                  BER=float(bit.sum() / (2 * clean.size)),
                                  SER=float(sym.sum() / clean.size), iterations=int(it))
    return out


def run_seed(scale: int, seed: int) -> dict:
    cfg = SCALES[scale]
    H, G = load_HG(REPO, scale, cfg["rate"])
    model = _train_or_load_gemv(
        G, n_cycles=T, p_drift=5e-3, p_row_burst=5e-3, n_steps=cfg["steps"],
        hidden=24, train_batch=cfg["batch"], device="cpu", seed=seed,
        matrix_tag=f"k{G.shape[0]}_n{G.shape[1]}_r{cfg['rate']}").eval()
    hw = quantised_hw(model)
    v2 = v2_params(model, G)
    archive = np.load(DEST / f"pc_{scale}_s{seed}.npz")
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for p in P_BITS:
        tag = f"p{p:.0e}"
        done, bidx = 0, 0
        while done < N_CW:
            size = min(BLOCK, N_CW - done)
            info = rng.integers(0, GF, size=(size, G.shape[0]))
            clean = encode(info, G)
            reads = apply_pim_noise_3d(clean, n_cycles=T, p_indep=p, p_drift=5e-3,
                                       drift_persist=3, p_row_burst=5e-3, rng=rng)
            if bidx == 0:
                rows.append(point(model, hw, reads, p, cfg["band"], archive, tag, H, clean, v2))
                r = rows[-1]
                print(f"[{scale} s{seed}] p={p:.0e} accept F/I {r['float_accept']}/{r['int_accept']} "
                      f"BER F {r['paths']['float_anchor']['BER']:.2e}->{r['paths']['float_hybrid']['BER']:.2e} "
                      f"I {r['paths']['int8_anchor']['BER']:.2e}->{r['paths']['int8_hybrid']['BER']:.2e} "
                      f"V2 {r['paths']['v2_anchor']['BER']:.2e}->{r['paths']['v2_hybrid']['BER']:.2e} acc {r['v2_accept']} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
            done += size
            bidx += 1
    return dict(scale=scale, seed=seed, n_symbols=int(G.shape[1]), block_codewords=BLOCK,
                band=list(cfg["band"]), tau_g=TAU_G, rows=rows,
                scope="software BP on float vs integer-model priors; first block of each "
                      "archived E2 stream; not ECC_TOP or silicon BER")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", type=int, choices=sorted(SCALES), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--out_dir", type=Path, default=DEST / "precision_sweep")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        res = run_seed(args.scale, seed)
        out = args.out_dir / f"pps_{args.scale}_s{seed}.json"
        out.write_text(json.dumps(res, indent=1) + "\n")
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
