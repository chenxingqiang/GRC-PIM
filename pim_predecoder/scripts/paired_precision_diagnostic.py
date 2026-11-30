"""Paired software-BP diagnostic, not ECC_TOP BER. Run from the repository root:

    .venv/bin/python -m pim_predecoder.scripts.paired_precision_diagnostic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pim_predecoder.core.codec import GF, bp_decode, encode, load_HG
from pim_predecoder.core.gemv_calibrator import GEMVResidualCalibrator, build_gemv_features
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.experiments.percodeword import _per_cw_errors
from pim_predecoder.hw.feat import float_feat_to_int8
from pim_predecoder.hw.llr import message_llr_int
from pim_predecoder.hw.legacy_int8 import LegacyGemvMlpHw as GemvMlpHw
from pim_predecoder.hw.simulate import TAU_D_Q16, TAU_D_MAX_Q16, TAU_G_Q16
from pim_predecoder.paths import REPO, RESULTS

DEST = RESULTS / "revision_n100k" / "percodeword"
ARCHIVE = DEST / "pc_1024_s1.npz"
OUTPUT = DEST / "paired_precision_diagnostic.json"
CHECKPOINT = "pim_predecoder/_cache/gemv_k1024_n1088_r16_17_T4_d5e-03_b5e-03_s600_bs48_h24_seed1.pt"
B, K, T, P = 2000, 1024, 4, 0.005
D_MIN, D_MAX, G_MIN = 0.004, 0.021, 0.6


def integer_anchor(reads):
    # bits_to_adc_word(first, second), CIM_E=1; illegal 11 maps to default 110.
    adc = (reads[..., 1::2] << 2) | (reads[..., ::2] << 1)
    lut = np.stack([message_llr_int(i) for i in range(8)])
    return lut[adc].sum(axis=1, dtype=np.int16).astype(np.int8)


def integer_mlp(hw, feat_i8, anchor):
    """Vectorised GemvMlpHw.forward; one row per symbol, no dequantisation."""
    def byte_slice(acc):
        return (acc >> 4).astype(np.int8)  # signed acc[11:4], NOT saturation

    # All 13- or 24-term biased MACs fit signed 20 bits even at int8 extrema.
    x = feat_i8.astype(np.int32)
    hidden = np.maximum(byte_slice(x @ hw.fc1_w.T + hw.fc1_b), 0).astype(np.int32)
    delta = byte_slice(hidden @ hw.fc2_w.T + hw.fc2_b)
    pre = byte_slice(x @ hw.gate_w + hw.gate_b)
    score = np.select([pre <= -8, pre <= 0, pre <= 8], [2621, 19660, 45875], 62914)
    # LLR_OUT is an 8-bit addition, not a score-weighted or clipped residual.
    return (anchor.astype(np.int16) + delta).astype(np.int8), score


def drift_scores(reads):
    diff = reads[:, 1:] != reads[:, :-1]
    count = diff.sum(axis=(1, 2), dtype=np.int64)
    total = diff.shape[1] * diff.shape[2]
    return count / total, count * 65535 // total


def integer_gate(drift_q16, scores):
    total = scores.sum(axis=1, dtype=np.int64)
    n = scores.shape[1]
    use = ((drift_q16 >= TAU_D_Q16) & (drift_q16 <= TAU_D_MAX_Q16)
           & (total >= TAU_G_Q16 * n))
    return total // n, use


def sat3(raw):
    return np.clip(raw, -4, 3)


def mux_sensitivity(anchor3, out3, use, k):
    """Assume all info rows written, USE_GRC_LLR=USE_GEMV, BUFFER_LLR=sat3(anchor)."""
    prior = anchor3.copy()
    prior[use, :k] = out3[use, :k]
    return prior


@torch.inference_mode()
def make_priors(reads, chunk):
    hw = GemvMlpHw.from_weights_dir()   # legacy V1 ROMs (rtl/Weights_v1)
    if hw.meta["checkpoint"] != CHECKPOINT:
        raise ValueError("ROM metadata does not identify the seed-1 K1024 checkpoint")
    model = GEMVResidualCalibrator(hidden=hw.meta["hidden"], clip=hw.meta["clip"]).eval()
    model.load_state_dict(torch.load(REPO / CHECKPOINT, weights_only=True, map_location="cpu"))
    shape = (len(reads), reads.shape[2] // 2, GF)
    fp, fp_sel = (np.empty(shape, np.float32) for _ in range(2))
    anchor, out = (np.empty(shape, np.int8) for _ in range(2))
    fscore, iscore = np.empty(len(reads), np.float32), np.empty(len(reads), np.int32)
    fu, iu = (np.empty(len(reads), bool) for _ in range(2))
    drift, q16 = drift_scores(reads)
    for start in range(0, len(reads), chunk):
        s = slice(start, start + chunk)
        feats, float_anchor = build_gemv_features(reads[s], P)
        fp[s] = float_anchor
        llr, gate = model(torch.from_numpy(feats), torch.from_numpy(float_anchor))
        fscore[s] = gate.mean(dim=(1, 2)).numpy()
        fu[s] = (drift[s] >= D_MIN) & (drift[s] <= D_MAX) & (fscore[s] >= G_MIN)
        fp_sel[s] = np.where(fu[s, None, None], llr.numpy(), fp[s])
        anchor[s] = integer_anchor(reads[s])
        corr, scores = integer_mlp(hw, float_feat_to_int8(feats), anchor[s])
        iscore[s], iu[s] = integer_gate(q16[s], scores)
        out[s] = np.where(iu[s, None, None], corr, anchor[s])
    # Adapter acts on raw signed lanes, BEFORE any optional BP normalisation.
    anchor3, out3 = sat3(anchor), sat3(out)
    priors = dict(float_anchor=fp, float_hybrid=fp_sel, int8_anchor=anchor,
                  int8_hybrid=out, sat3_anchor=anchor3, sat3_hybrid=out3,
                  mux_sensitivity=mux_sensitivity(anchor3, out3, iu, K))
    return priors, drift, q16, fscore, iscore, fu, iu


def run(chunk=64):
    if chunk < 1:
        raise ValueError("chunk must be positive")
    h, g = load_HG(REPO, K, "16_17")
    rng = np.random.default_rng(1)
    # Do NOT chunk these draws: column events are shared across this E2 block.
    clean = encode(rng.integers(0, GF, size=(B, K)), g)
    reads = apply_pim_noise_3d(clean, n_cycles=T, p_indep=P, p_drift=P,
                             drift_persist=3, p_row_burst=P, rng=rng)
    priors, drift, q16, fs, iq, fu, iu = make_priors(reads, chunk)
    with np.load(ARCHIVE) as z:
        ref = {k: z[f"p5e-03/{k}"][:B] for k in
               ("block", "drift", "drift_q16", "gate", "cw_use",
                "bp_bit", "bp_sym", "sel_bit", "sel_sym")}
    checks = {}

    def check(key, actual):
        mismatches = int(np.count_nonzero(actual != ref[key]))
        if mismatches:
            raise ValueError(f"{key}: {mismatches}/{B} words differ from {ARCHIVE.name}")
        checks[key] = mismatches

    check("block", np.zeros(B, dtype=int))
    check("drift", drift.astype(np.float32))
    check("drift_q16", q16)
    check("cw_use", fu)
    # Float score reductions can vary in their last bits between BLAS backends.
    np.testing.assert_allclose(fs, ref["gate"], rtol=0, atol=3e-7)
    decoded, metrics = {}, {}
    for name, prior in priors.items():
        # Unit-scale float conversion, max-normalised per symbol. Early stop
        # requires ALL syndromes zero, so decode the entire original block.
        llr = prior.astype(np.float32)
        llr -= llr.max(axis=-1, keepdims=True)
        x, _, it = bp_decode(llr, h, n_iter=3, early_stop=True)
        decoded[name] = x.astype(np.int8)
        sym, bit = _per_cw_errors(x, clean)
        if name.startswith("float"):
            tag = "bp" if name == "float_anchor" else "sel"
            check(tag + "_sym", sym)
            check(tag + "_bit", bit)
        ns, nb = int(sym.sum()), int(bit.sum())
        metrics[name] = dict(bit_errors=nb, BER=nb / (2 * clean.size),
                             symbol_errors=ns, SER=ns / clean.size, iterations=it)
        print(f"{name}: {nb} bit errors, {ns} symbol errors, {it} iterations", flush=True)

    disagreements = {}
    for a, b in [("float_anchor", "int8_anchor"), ("float_hybrid", "int8_hybrid"),
                 ("int8_hybrid", "sat3_hybrid"), ("sat3_hybrid", "mux_sensitivity")]:
        sym, bit = _per_cw_errors(decoded[a], decoded[b])
        disagreements[f"{a}_vs_{b}"] = dict(
            prior_argmax_symbols=int((priors[a].argmax(-1) != priors[b].argmax(-1)).sum()),
            decoded_symbols=int(sym.sum()), decoded_bits=int(bit.sum()),
            decoded_codewords=int((sym != 0).sum()))

    # Distinguish gate disagreement from damage on words BOTH gates admit.
    admitted = fu & iu
    raw = priors["int8_hybrid"]
    float_top = priors["float_hybrid"][admitted].argmax(-1)
    admitted_disagree = int((float_top != raw[admitted].argmax(-1)).sum())
    adapter = {}
    for path in ("anchor", "hybrid"):
        raw, clipped = priors["int8_" + path], priors["sat3_" + path]
        def tied_top(x):
            return int(((x == x.max(axis=-1, keepdims=True)).sum(axis=-1) > 1).sum())
        adapter[path] = dict(clipped_lanes=int((raw != clipped).sum()),
                             tied_top_before=tied_top(raw), tied_top_after=tied_top(clipped))

    return dict(
        scope="First E2 model-channel block only; post-decode rates are software BP, not RTL/ECC_TOP BER.",
        inputs=dict(checkpoint=CHECKPOINT, rom="pim_predecoder/rtl/Weights_v1",
                    reference=str(ARCHIVE.relative_to(REPO)), prefix="p5e-03/[0:2000]"),
        channel=dict(seed=1, block=0, K=K, N=g.shape[1], codewords=B, reads=T,
                     p_indep=P, p_drift=P, drift_persist=3, p_row_burst=P,
                     total_bits=2 * clean.size, total_symbols=clean.size),
        policy=dict(gate="per codeword over all 1088 symbols, inclusive thresholds",
                    float_band=[D_MIN, D_MAX], float_gate_min=G_MIN,
                    q16_band=[TAU_D_Q16, TAU_D_MAX_Q16], q16_gate_min=TAU_G_Q16,
                    float_prior="B' is the probabilistic four-read soft product; admitted words take the checkpoint's gated, tanh-bounded residual.",
                    int8="CIM_E=1, ADC=(second bit << 2)|(first bit << 1); sum 4 MESSAGE_TRANS priors; FEAT_IN via float_feat_to_int8. OUT_LLR on admission is int8(anchor + signed acc[11:4] delta), without float residual scaling; else anchor.",
                    sat3="Componentwise sat[-4,3] on raw int8 lanes for ALL symbols; adapter-only, not the mux.",
                    mux_sensitivity="Hypothetical BUFFER_LLR=sat3(four-read integer anchor) everywhere. USE_GRC_LLR=USE_GEMV; all admitted info rows written. Only admitted [0:1024] take sat3(OUT_LLR); parity and all rejects use buffer. Not a measured buffer stream.",
                    bp="Unit-scale float32 priors, max-normalised after adapter; GF(3) bp_decode, cap 3, syndrome stop across full block; no ECC_BUFFER stream, mux timing or ECC_TOP decode simulated."),
        archive_check=dict(per_word_mismatches=checks, gate_max_abs_diff=float(np.max(np.abs(fs - ref["gate"])))),
        gate=dict(float_score_mean=float(fs.mean(dtype=np.float64)), int_score_mean=float(iq.mean() / 65535),
                  int_score_units="mean of GATE_MEAN_Q16 (truncated per word) / 65535",
                  drift_float_mean=float(drift.mean()), drift_q16_mean=float(q16.mean()),
                  drift_band_disagreements=int(np.count_nonzero(
                      ((drift >= D_MIN) & (drift <= D_MAX)) != ((q16 >= TAU_D_Q16) & (q16 <= TAU_D_MAX_Q16)))),
                  float_accept=int(fu.sum()), int_accept=int(iu.sum()), both_accept=int((fu & iu).sum()),
                  both_reject=int((~fu & ~iu).sum()), float_only=int((fu & ~iu).sum()),
                  int_only=int((~fu & iu).sum()), disagree=int((fu != iu).sum())),
        software_bp=metrics, pair_disagreement=disagreements,
        both_accept_prior_argmax=dict(disagree_symbols=admitted_disagree, symbols=int(float_top.size)),
        adapter_effect=adapter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk", type=int, default=64, help="frontend codewords per chunk (never RNG or BP)")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run(args.chunk)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
