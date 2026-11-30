"""Per-codeword gate evaluation on the published E2 streams.

The headline tables gate once per 2,000-codeword block: the drift score and
the acceptance score are block means and one decision covers the block. The
released RTL publishes a drift score and takes a gate decision once per
*codeword*. This experiment evaluates the gate at that granularity on a prefix
of the same seeded streams as the headline tables (``--n_codewords`` of the
100,000 per seed, same block structure, same checkpoints), recording for every
codeword

  * the B' post-decoding error counts,
  * the ungated calibrator post-decoding error counts,
  * the Eq. (7) drift score of that codeword,
  * the mean acceptance score of that codeword,

and the error counts of a third decode in which each codeword's LLR is
selected by its *own* gate decision before the decoder runs (``sel``). The
third decode is what a per-codeword deployment produces; it is kept separate
from post-hoc selection between the two per-path decodes because BP early
stopping is batch-level, so the two can differ marginally. Everything the
reviewer asked for -- per-codeword BER/SER, false-rejection rate
P(reject | correction beneficial), harmful-correction leakage
P(accept | correction harmful), worst-case degradation and a risk-coverage
curve over tau_g -- is a function of these arrays and is computed by
``scripts/percodeword_analysis.py``.

Example (1024-symbol scale, seed 1, first 10,000 codewords)::

    python3 -m pim_predecoder.experiments.percodeword \
        --matrix_info 1024 --matrix_rate 16_17 --train_steps 600 \
        --train_batch 48 --seed 1 --n_codewords 10000 \
        --drift_score_threshold <tau_d> --drift_score_max <tau_d_max> \
        --model_gate_threshold 0.6 --out results/.../pc_1024_s1.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pim_predecoder.core.codec import GF, encode, load_HG
from pim_predecoder.core.gemv_calibrator import (
    build_gemv_features,
    soft_llr_product,
)
from pim_predecoder.core.noise import symbols_to_bits
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.experiments.gemv import _decode, _train_or_load_gemv
from pim_predecoder.hw.llr import hw_drift_score_q16

DEFAULT_P_BITS = (5e-3, 3e-3, 1e-3, 3e-4, 1e-4)


def _per_cw_errors(x: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sym = np.not_equal(x, ref).sum(axis=1)
    bit = np.not_equal(symbols_to_bits(x), symbols_to_bits(ref)).sum(axis=1)
    return sym.astype(np.int32), bit.astype(np.int32)


def _per_cw_eq7(noisy: np.ndarray) -> np.ndarray:
    return np.not_equal(noisy[:, 1:, :], noisy[:, :-1, :]).mean(axis=(1, 2))


def _per_cw_q16(noisy: np.ndarray) -> np.ndarray:
    return np.asarray([hw_drift_score_q16(noisy[i:i + 1]) for i in range(noisy.shape[0])],
                      dtype=np.int32)


@torch.no_grad()
def _model_llr_and_gate(model, noisy, p_bit, device, chunk):
    """Calibrator LLR (B, n, 3) and per-codeword mean acceptance score (B,)."""
    model.eval()
    out, gates = [], []
    for s in range(0, noisy.shape[0], chunk):
        feats, llr_bp = build_gemv_features(noisy[s:s + chunk], p_bit,
                                            raw_bits=model.raw_bits)
        x = torch.from_numpy(feats).to(device)
        anchor = torch.from_numpy(llr_bp).to(device)
        llr, gate = model.forward(x, anchor)
        llr = llr - llr.max(dim=-1, keepdim=True).values
        out.append(llr.cpu().numpy().astype(np.float32))
        gates.append(gate.mean(dim=(1, 2)).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0), np.concatenate(gates, axis=0)


def run(args) -> None:
    repo = Path(__file__).resolve().parent.parent.parent
    H, G = load_HG(repo_root=str(repo), info_length=args.matrix_info,
                   rate=args.matrix_rate)
    matrix_tag = f"k{G.shape[0]}_n{G.shape[1]}_r{args.matrix_rate}"
    model = _train_or_load_gemv(
        G, n_cycles=args.n_cycles, p_drift=args.train_p_drift,
        p_row_burst=args.train_p_row_burst, n_steps=args.train_steps,
        hidden=args.hidden, train_batch=args.train_batch, device=args.device,
        seed=args.seed, matrix_tag=matrix_tag, clip=args.clip,
        residual_l2=args.residual_lambda,
    )
    eval_seed = args.eval_seed if args.eval_seed is not None else args.seed
    rng = np.random.default_rng(eval_seed)
    block = int(args.eval_chunk)
    n_cw = int(args.n_codewords)
    tau_d, tau_max, tau_g = (args.drift_score_threshold, args.drift_score_max,
                             args.model_gate_threshold)

    store: dict[str, np.ndarray] = {}
    summary = []
    t0 = time.time()
    for p in args.p_bits:
        cols = {k: [] for k in ("bp_sym", "bp_bit", "ug_sym", "ug_bit",
                                "sel_sym", "sel_bit", "drift", "drift_q16",
                                "gate", "block", "blk_drift", "blk_gate",
                                "blk_use", "cw_use")}
        done = 0
        bidx = 0
        while done < n_cw:
            size = min(block, n_cw - done)
            info = rng.integers(0, GF, size=(size, G.shape[0]))
            clean = encode(info, G)
            noisy = apply_pim_noise_3d(
                clean, n_cycles=args.n_cycles, p_indep=p,
                p_drift=args.test_p_drift, drift_persist=args.drift_persist,
                p_row_burst=args.test_p_row_burst, rng=rng)
            llr_bp = soft_llr_product(noisy, p)
            llr_ug, gate_cw = _model_llr_and_gate(model, noisy, p, args.device,
                                                  args.chunk)
            drift_cw = _per_cw_eq7(noisy)
            q16_cw = _per_cw_q16(noisy)

            # Block-level decision, as in the published tables.
            blk_drift = float(drift_cw.mean())
            blk_gate = float(gate_cw.mean())
            blk_use = True
            if tau_d is not None and blk_drift < tau_d:
                blk_use = False
            if tau_max is not None and blk_drift > tau_max:
                blk_use = False
            if tau_g is not None and blk_gate < tau_g:
                blk_use = False

            # Per-codeword decision, as the RTL takes it.
            cw_use = np.ones(size, dtype=bool)
            if tau_d is not None:
                cw_use &= drift_cw >= tau_d
            if tau_max is not None:
                cw_use &= drift_cw <= tau_max
            if tau_g is not None:
                cw_use &= gate_cw >= tau_g
            llr_sel = np.where(cw_use[:, None, None], llr_ug, llr_bp)

            x_bp, _ = _decode(llr_bp, H, args.bp_iters)
            x_ug, _ = _decode(llr_ug, H, args.bp_iters)
            x_sel, _ = _decode(llr_sel, H, args.bp_iters)
            for name, x in (("bp", x_bp), ("ug", x_ug), ("sel", x_sel)):
                s, b = _per_cw_errors(x, clean)
                cols[f"{name}_sym"].append(s)
                cols[f"{name}_bit"].append(b)
            cols["drift"].append(drift_cw.astype(np.float32))
            cols["drift_q16"].append(q16_cw)
            cols["gate"].append(gate_cw)
            cols["block"].append(np.full(size, bidx, dtype=np.int16))
            cols["blk_drift"].append(np.full(size, blk_drift, dtype=np.float32))
            cols["blk_gate"].append(np.full(size, blk_gate, dtype=np.float32))
            cols["blk_use"].append(np.full(size, blk_use, dtype=bool))
            cols["cw_use"].append(cw_use)
            done += size
            bidx += 1

        tag = f"p{p:.0e}"
        arrs = {k: np.concatenate(v) for k, v in cols.items()}
        for k, v in arrs.items():
            store[f"{tag}/{k}"] = v
        n_sym = G.shape[1]
        n_bits = 2 * n_sym
        bp_ber = arrs["bp_bit"].sum() / (n_cw * n_bits)
        ug_ber = arrs["ug_bit"].sum() / (n_cw * n_bits)
        sel_ber = arrs["sel_bit"].sum() / (n_cw * n_bits)
        blk_dep = np.where(arrs["blk_use"], arrs["ug_bit"], arrs["bp_bit"]).sum() / (n_cw * n_bits)
        summary.append(dict(
            p_bit=p, Bp_post_BER=float(bp_ber), ungated_BER=float(ug_ber),
            block_gated_BER=float(blk_dep), percw_gated_BER=float(sel_ber),
            Bp_post_SER=float(arrs["bp_sym"].sum() / (n_cw * n_sym)),
            ungated_SER=float(arrs["ug_sym"].sum() / (n_cw * n_sym)),
            block_gated_SER=float(np.where(arrs["blk_use"], arrs["ug_sym"], arrs["bp_sym"]).sum() / (n_cw * n_sym)),
            percw_gated_SER=float(arrs["sel_sym"].sum() / (n_cw * n_sym)),
            coverage_percw=float(arrs["cw_use"].mean()),
            coverage_block=float(arrs["blk_use"].mean()),
            drift_mean=float(arrs["drift"].mean()), drift_cw_sd=float(arrs["drift"].std(ddof=1)),
            gate_mean=float(arrs["gate"].mean()), gate_cw_sd=float(arrs["gate"].std(ddof=1)),
        ))
        print(f"p={p:.0e} B'={bp_ber:.3e} ungated={ug_ber:.3e} block-gated={blk_dep:.3e} "
              f"per-cw-gated={sel_ber:.3e} cov(cw)={arrs['cw_use'].mean():.3f} "
              f"cov(blk)={arrs['blk_use'].mean():.3f} drift={arrs['drift'].mean():.4f} "
              f"gate={arrs['gate'].mean():.3f}  [{time.time() - t0:.0f}s]", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **store)
    meta = dict(
        matrix_info=args.matrix_info, matrix_rate=args.matrix_rate,
        n_symbols=int(G.shape[1]), n_codewords=n_cw, eval_chunk=block,
        n_cycles=args.n_cycles, seed=args.seed, eval_seed=eval_seed,
        test_p_drift=args.test_p_drift, test_p_row_burst=args.test_p_row_burst,
        drift_persist=args.drift_persist, drift_score_threshold=tau_d,
        drift_score_max=tau_max, model_gate_threshold=tau_g,
        drift_score_definition="eq7_consecutive_cycle_disagreement",
        p_bits=list(args.p_bits), bp_iters=args.bp_iters,
        train_steps=args.train_steps, train_batch=args.train_batch,
        summary=summary,
    )
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out} and {out.with_suffix('.json')}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--matrix_info", type=int, default=1024)
    ap.add_argument("--matrix_rate", default="16_17")
    ap.add_argument("--n_cycles", type=int, default=4)
    ap.add_argument("--train_p_drift", type=float, default=5e-3)
    ap.add_argument("--train_p_row_burst", type=float, default=5e-3)
    ap.add_argument("--test_p_drift", type=float, default=5e-3)
    ap.add_argument("--test_p_row_burst", type=float, default=5e-3)
    ap.add_argument("--drift_persist", type=int, default=3)
    ap.add_argument("--train_steps", type=int, default=600)
    ap.add_argument("--train_batch", type=int, default=48)
    ap.add_argument("--hidden", type=int, default=24)
    ap.add_argument("--clip", type=float, default=2.0)
    ap.add_argument("--residual_lambda", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval_seed", type=int, default=None)
    ap.add_argument("--n_codewords", type=int, default=10000)
    ap.add_argument("--eval_chunk", type=int, default=2000)
    ap.add_argument("--p_bits", type=float, nargs="+", default=list(DEFAULT_P_BITS))
    ap.add_argument("--bp_iters", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--drift_score_threshold", type=float, default=None)
    ap.add_argument("--drift_score_max", type=float, default=None)
    ap.add_argument("--model_gate_threshold", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
