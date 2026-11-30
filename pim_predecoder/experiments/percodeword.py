"""Gate granularity on the *same* read stream as the published E2 runs.

The published tables take one gate decision for a whole seed x operating point:
the per-block drift and acceptance scores are averaged over the run's 50
blocks and compared with the thresholds once (``experiments/gemv.py``). The
released RTL instead publishes a drift score and takes a decision once per
codeword. This experiment measures both, plus an intermediate block-level
decision, without leaving the original stream.

It replays each seed's E2 stream exactly. The generator is consumed in the
same order as the published run -- codeword info symbols then channel noise,
50 blocks of 2,000 codewords per operating point, points in descending
p_bit -- so block ``b`` of every point here is block ``b`` of the archive.
That equivalence is *checked*, not assumed: the per-block drift score
recomputed here must equal the archived ``drift_score_blocks`` on every
block (``--archive``). Because decodes are the expensive part, only the first
``--n_decode_codewords`` codewords of each point are decoded (default
10,000 = 5 blocks); the remaining blocks are drawn so the stream stays
aligned.

For each decoded codeword the run records the post-decoding bit and symbol
error counts of four paths that all see the *same* four noisy reads:

  bp   B' (the four-read soft product)
  ug   the ungated calibrator
  sel  the LLR set chosen codeword by codeword by that codeword's own gate
       decision (what per-codeword hardware emits)
  t1   the single-read reference: ``init_llr_from_bits`` on cycle 0 of the
       very same reads, i.e. the prior scheme's one-read likelihood with no
       extra draw

``t1`` is therefore sample-paired with the four-read paths, which the separate
single-read sweep could not be.

    python3 -m pim_predecoder.experiments.percodeword \
        --matrix_info 1024 --matrix_rate 16_17 --seed 4 \
        --drift_score_threshold 0.004 --drift_score_max 0.021 \
        --archive pim_predecoder/results/revision_n100k/recal/E2_1024_s4_n100k_td011.json \
        --out pim_predecoder/results/revision_n100k/percodeword/pc_1024_s4.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pim_predecoder.core.codec import GF, encode, init_llr_from_bits, load_HG
from pim_predecoder.core.gemv_calibrator import (
    build_gemv_features,
    soft_llr_product,
)
from pim_predecoder.core.noise import symbols_to_bits
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.experiments.gemv import _decode, _train_or_load_gemv
from pim_predecoder.hw.llr import hw_drift_score_q16

DEFAULT_P_BITS = (5e-3, 3e-3, 1e-3, 3e-4, 1e-4)


def _per_cw_errors(x: np.ndarray, ref: np.ndarray):
    sym = np.not_equal(x, ref).sum(axis=1).astype(np.int32)
    bit = np.not_equal(symbols_to_bits(x), symbols_to_bits(ref)).sum(axis=1).astype(np.int32)
    return sym, bit


def _per_cw_eq7(noisy: np.ndarray) -> np.ndarray:
    return np.not_equal(noisy[:, 1:, :], noisy[:, :-1, :]).mean(axis=(1, 2))


@torch.no_grad()
def _model_llr_and_gate(model, noisy, p_bit, device, chunk):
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
    model = _train_or_load_gemv(
        G, n_cycles=args.n_cycles, p_drift=args.train_p_drift,
        p_row_burst=args.train_p_row_burst, n_steps=args.train_steps,
        hidden=args.hidden, train_batch=args.train_batch, device=args.device,
        seed=args.seed, matrix_tag=f"k{G.shape[0]}_n{G.shape[1]}_r{args.matrix_rate}",
        clip=args.clip, residual_l2=args.residual_lambda,
    )
    archive = json.loads(Path(args.archive).read_text())
    archived = {r["p_bit"]: r for r in archive["rows"]}
    rng = np.random.default_rng(args.seed)
    block = int(args.eval_chunk)
    n_cw = int(args.n_codewords)
    n_dec_blocks = max(1, int(np.ceil(args.n_decode_codewords / block)))
    tau_d, tau_max, tau_g = (args.drift_score_threshold, args.drift_score_max,
                             args.model_gate_threshold)

    store: dict[str, np.ndarray] = {}
    summary = []
    checks = []
    t0 = time.time()
    for p in args.p_bits:
        cols = {k: [] for k in ("bp_bit", "bp_sym", "ug_bit", "ug_sym",
                                "sel_bit", "sel_sym", "t1_bit", "t1_sym",
                                "drift", "drift_q16", "gate", "block",
                                "blk_drift", "blk_gate", "blk_use", "cw_use")}
        all_block_drift, all_block_gate = [], []
        done, bidx = 0, 0
        while done < n_cw:
            size = min(block, n_cw - done)
            info = rng.integers(0, GF, size=(size, G.shape[0]))
            clean = encode(info, G)
            noisy = apply_pim_noise_3d(
                clean, n_cycles=args.n_cycles, p_indep=p,
                p_drift=args.test_p_drift, drift_persist=args.drift_persist,
                p_row_burst=args.test_p_row_burst, rng=rng)
            drift_cw = _per_cw_eq7(noisy)
            all_block_drift.append(float(drift_cw.mean()))
            if bidx < n_dec_blocks:
                llr_bp = soft_llr_product(noisy, p)
                llr_ug, gate_cw = _model_llr_and_gate(model, noisy, p,
                                                      args.device, args.chunk)
                q16_cw = np.asarray([hw_drift_score_q16(noisy[i:i + 1])
                                     for i in range(size)], dtype=np.int32)
                blk_drift = float(drift_cw.mean())
                blk_gate = float(gate_cw.mean())
                all_block_gate.append(blk_gate)
                blk_use = not ((tau_d is not None and blk_drift < tau_d)
                               or (tau_max is not None and blk_drift > tau_max)
                               or (tau_g is not None and blk_gate < tau_g))
                cw_use = np.ones(size, dtype=bool)
                if tau_d is not None:
                    cw_use &= drift_cw >= tau_d
                if tau_max is not None:
                    cw_use &= drift_cw <= tau_max
                if tau_g is not None:
                    cw_use &= gate_cw >= tau_g
                llr_sel = np.where(cw_use[:, None, None], llr_ug, llr_bp)
                llr_t1 = init_llr_from_bits(noisy[:, 0, :], p_bit=p)
                for name, llr in (("bp", llr_bp), ("ug", llr_ug),
                                  ("sel", llr_sel), ("t1", llr_t1)):
                    x, _ = _decode(llr, H, args.bp_iters)
                    s, b = _per_cw_errors(x, clean)
                    cols[f"{name}_sym"].append(s)
                    cols[f"{name}_bit"].append(b)
                cols["drift"].append(drift_cw.astype(np.float32))
                cols["drift_q16"].append(q16_cw)
                cols["gate"].append(gate_cw)
                cols["block"].append(np.full(size, bidx, dtype=np.int16))
                cols["blk_drift"].append(np.full(size, blk_drift, dtype=np.float32))
                cols["blk_gate"].append(np.full(size, blk_gate, dtype=np.float32))
                cols["blk_use"].append(np.full(size, blk_use))
                cols["cw_use"].append(cw_use)
            done += size
            bidx += 1

        # Stream alignment check against the archive.
        src = archived.get(p)
        if src is not None and src.get("drift_score_blocks"):
            ref = np.asarray(src["drift_score_blocks"], dtype=np.float64)
            got = np.asarray(all_block_drift, dtype=np.float64)
            if ref.shape[0] == got.shape[0]:
                checks.append(dict(p_bit=p, max_abs_block_err=float(np.max(np.abs(ref - got)))))
        tag = f"p{p:.0e}"
        arrs = {k: np.concatenate(v) for k, v in cols.items()}
        for k, v in arrs.items():
            store[f"{tag}/{k}"] = v
        n_sym = G.shape[1]
        nb, ns = arrs["bp_bit"].shape[0], n_sym
        rate = {k: float(arrs[k].sum()) for k in arrs if k.endswith(("_bit", "_sym"))}
        summary.append(dict(
            p_bit=p, n_decoded=int(nb),
            Bp_post_BER=rate["bp_bit"] / (nb * 2 * ns),
            ungated_BER=rate["ug_bit"] / (nb * 2 * ns),
            block_gated_BER=float(np.where(arrs["blk_use"], arrs["ug_bit"], arrs["bp_bit"]).sum()) / (nb * 2 * ns),
            percw_gated_BER=rate["sel_bit"] / (nb * 2 * ns),
            single_read_BER=rate["t1_bit"] / (nb * 2 * ns),
            Bp_post_SER=rate["bp_sym"] / (nb * ns),
            ungated_SER=rate["ug_sym"] / (nb * ns),
            block_gated_SER=float(np.where(arrs["blk_use"], arrs["ug_sym"], arrs["bp_sym"]).sum()) / (nb * ns),
            percw_gated_SER=rate["sel_sym"] / (nb * ns),
            single_read_SER=rate["t1_sym"] / (nb * ns),
            coverage_block=float(arrs["blk_use"].mean()),
            coverage_percw=float(arrs["cw_use"].mean()),
            drift_mean=float(arrs["drift"].mean()),
            drift_cw_sd=float(arrs["drift"].std(ddof=1)),
            gate_mean=float(arrs["gate"].mean()),
            gate_cw_sd=float(arrs["gate"].std(ddof=1)),
            archive_use_gemv=src.get("use_gemv") if src else None,
            archive_drift_score=src.get("drift_score") if src else None,
            archive_gate_score=src.get("GEMV_gate") if src else None,
            stream_drift_mean_all_blocks=float(np.mean(all_block_drift)),
            stream_blocks=int(len(all_block_drift)),
        ))
        print(f"p={p:.0e} nd={nb} B'={summary[-1]['Bp_post_BER']:.3e} "
              f"ug={summary[-1]['ungated_BER']:.3e} blk={summary[-1]['block_gated_BER']:.3e} "
              f"cw={summary[-1]['percw_gated_BER']:.3e} t1={summary[-1]['single_read_BER']:.3e} "
              f"[{time.time() - t0:.0f}s]", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **store)
    meta = dict(
        matrix_info=args.matrix_info, matrix_rate=args.matrix_rate,
        n_symbols=int(G.shape[1]), n_codewords=n_cw, n_decoded_blocks=n_dec_blocks,
        eval_chunk=block, n_cycles=args.n_cycles, seed=args.seed, eval_seed=args.seed,
        test_p_drift=args.test_p_drift, test_p_row_burst=args.test_p_row_burst,
        drift_persist=args.drift_persist, drift_score_threshold=tau_d,
        drift_score_max=tau_max, model_gate_threshold=tau_g,
        drift_score_definition="eq7_consecutive_cycle_disagreement",
        stream_follows_archive=args.archive, stream_checks=checks,
        block_use_semantics="per 2000-codeword block, on the decoded prefix",
        stream_use_semantics="one decision per seed x p_bit over all 50 blocks (the published table)",
        p_bits=list(args.p_bits), bp_iters=args.bp_iters,
        train_steps=args.train_steps, train_batch=args.train_batch,
        summary=summary,
    )
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    worst = max((c["max_abs_block_err"] for c in checks), default=float("nan"))
    print(f"wrote {out}; worst block-score deviation from the archive: {worst:.2e}")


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
    ap.add_argument("--n_codewords", type=int, default=100000,
                    help="stream length to replay; must match the archive")
    ap.add_argument("--n_decode_codewords", type=int, default=10000)
    ap.add_argument("--eval_chunk", type=int, default=2000)
    ap.add_argument("--p_bits", type=float, nargs="+", default=list(DEFAULT_P_BITS))
    ap.add_argument("--bp_iters", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--drift_score_threshold", type=float, default=None)
    ap.add_argument("--drift_score_max", type=float, default=None)
    ap.add_argument("--model_gate_threshold", type=float, default=0.6)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
