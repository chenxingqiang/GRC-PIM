"""Train and evaluate the neural-BP (Nachmani) baseline on the GRC-PIM channel.

Reviewer-requested learned-decoder baseline. The neural decoder
(:class:`pim_predecoder.core.neural_bp.NeuralBPGF3`) replaces the plain
sum-product ``bp_decode`` while consuming the *identical* B' fused soft-LLR
prior and the *identical* parity-check matrix, so the comparison isolates the
value of learned message weights from everything else in the pipeline.

Protocol
--------
* Channel: E2 matched strong drift (train and test), the headline scenario.
* Input: the training-free B' multi-cycle soft-LLR, exactly as fed to the
  reference decoder.
* Training: Nachmani multi-loss (per-iteration symbol cross-entropy to the true
  codeword), Adam, fresh E2 batches, p_bit sampled across the reported sweep.
* Report: B' + plain BP vs B' + neural BP, per p_bit, as post-decode BER/SER
  and the mean per-seed gain, matching the other baseline tables.

Run (1024-symbol, seed 1)::

    python3 -m pim_predecoder.experiments.neural_bp \\
        --matrix_info 1024 --matrix_rate 16_17 --seed 1 \\
        --train_steps 400 --n_codewords 8000 \\
        --out_json pim_predecoder/results/revision_n100k/nbp/neural_bp_1024_s1.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..core.codec import GF, bp_decode, encode, load_HG
from ..core.gemv_calibrator import soft_llr_product
from ..core.neural_bp import NeuralBPGF3, nbp_decode, nbp_matches_plain_bp
from ..core.noise import symbols_to_bits
from ..core.noise3d import apply_pim_noise_3d

# E2 "strong" drift channel (matches experiments.gemv / noise3d docs).
E2 = dict(p_drift=5e-3, drift_persist=3, p_row_burst=5e-3)
SWEEP = (1e-4, 3e-4, 1e-3, 3e-3, 5e-3)


def _sample_batch(G, p_bit, size, n_cycles, rng):
    clean = encode(rng.integers(0, GF, size=(size, G.shape[0])), G)
    noisy = apply_pim_noise_3d(clean, n_cycles=n_cycles, p_indep=p_bit,
                               rng=rng, **E2)
    llr = soft_llr_product(noisy, p_bit)
    return llr, clean


# Training samples p_bit with more mass on the high-error operating points,
# where the decoder actually has errors to learn from; the lowest points are
# already essentially error-free for plain BP.
TRAIN_P = (1e-4, 3e-4, 1e-3, 1e-3, 3e-3, 3e-3, 5e-3, 5e-3)


def train(model, H, G, *, n_cycles, steps, batch, lr, seed, device, reg=1e-3):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    hist = []
    for step in range(steps):
        p_bit = float(rng.choice(TRAIN_P))
        llr, clean = _sample_batch(G, p_bit, batch, n_cycles, rng)
        x = torch.as_tensor(llr, dtype=torch.float32, device=device)
        y = torch.as_tensor(clean, dtype=torch.long, device=device)
        posts = model.decode_trace(x)                      # list of (B, n, 3)
        ce = sum(F.cross_entropy(p.reshape(-1, GF), y.reshape(-1))
                 for p in posts) / len(posts)
        # Regularise the learned weights toward the plain-BP point (all ones),
        # so the net only departs from sum-product where it demonstrably helps.
        anchor = ((model.w_edge - 1.0) ** 2).mean() + \
            ((model.w_ch - 1.0) ** 2).mean()
        loss = ce + reg * anchor
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            hist.append((step, float(ce.item())))
    return hist


def _rates(x_hat, clean):
    sym_err = float(np.mean(x_hat != clean))
    bit_err = float(np.mean(symbols_to_bits(x_hat) != symbols_to_bits(clean)))
    return sym_err, bit_err


def evaluate(model, H, G, *, n_cycles, p_bits, n_codewords, seed, bp_iters,
             device, chunk):
    rng = np.random.default_rng(seed + 10_000)  # disjoint from training stream
    rows = []
    for p in p_bits:
        clean = encode(rng.integers(0, GF, size=(n_codewords, G.shape[0])), G)
        noisy = apply_pim_noise_3d(clean, n_cycles=n_cycles, p_indep=p,
                                   rng=rng, **E2)
        llr = soft_llr_product(noisy, p)
        x_bp, _, _ = bp_decode(llr, H, n_iter=bp_iters, early_stop=True)
        x_nbp, _, _ = nbp_decode(model, llr, device=device, chunk=chunk)
        bp_ser, bp_ber = _rates(x_bp, clean)
        nbp_ser, nbp_ber = _rates(x_nbp, clean)
        floor = 3.0 / (n_codewords * H.shape[1])
        rows.append(dict(
            p_bit=p, channel="synthetic_E2",
            Bp_post=bp_ser, Bp_post_BER=bp_ber,
            NBP_post=nbp_ser, NBP_post_BER=nbp_ber,
            gain_BER=(bp_ber / nbp_ber) if nbp_ber > 0 else float("inf"),
            gain_SER=(bp_ser / nbp_ser) if nbp_ser > 0 else float("inf"),
            resolution_floor=floor, n_codewords_eval=n_codewords,
        ))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix_info", type=int, default=1024)
    ap.add_argument("--matrix_rate", default="16_17")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n_cycles", type=int, default=4)
    ap.add_argument("--bp_iters", type=int, default=3)
    ap.add_argument("--train_steps", type=int, default=400)
    ap.add_argument("--train_batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--n_codewords", type=int, default=8000)
    ap.add_argument("--p_bits", type=float, nargs="*", default=list(SWEEP))
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache", default="pim_predecoder/_cache")
    ap.add_argument("--force_train", action="store_true")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    H, G = load_HG(".", args.matrix_info, args.matrix_rate)
    model = NeuralBPGF3(H, n_iter=args.bp_iters).to(args.device)

    # Faithfulness anchor: before any training the net is plain BP.
    probe = _sample_batch(G, 5e-3, 64, args.n_cycles, np.random.default_rng(0))[0]
    assert nbp_matches_plain_bp(H, probe, n_iter=args.bp_iters), \
        "untrained NeuralBPGF3 must reproduce bp_decode"

    ckpt = (Path(args.cache) /
            f"nbp_k{args.matrix_info}_r{args.matrix_rate}_T{args.n_cycles}"
            f"_it{args.bp_iters}_st{args.train_steps}_bs{args.train_batch}"
            f"_seed{args.seed}.pt")
    t0 = time.time()
    if ckpt.exists() and not args.force_train:
        model.load_state_dict(torch.load(ckpt, map_location=args.device))
        hist = [("cached", None)]
    else:
        hist = train(model, H, G, n_cycles=args.n_cycles, steps=args.train_steps,
                     batch=args.train_batch, lr=args.lr, seed=args.seed,
                     device=args.device)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt)
    train_s = time.time() - t0

    t1 = time.time()
    rows = evaluate(model, H, G, n_cycles=args.n_cycles, p_bits=args.p_bits,
                    n_codewords=args.n_codewords, seed=args.seed,
                    bp_iters=args.bp_iters, device=args.device, chunk=args.chunk)
    eval_s = time.time() - t1

    out = dict(
        baseline="neural_bp_nachmani",
        matrix_info=args.matrix_info, matrix_rate=args.matrix_rate,
        seed=args.seed, n_cycles=args.n_cycles, bp_iters=args.bp_iters,
        channel="E2", train_steps=args.train_steps, train_batch=args.train_batch,
        lr=args.lr, n_codewords=args.n_codewords,
        n_params=int(model.w_edge.numel() + model.w_ch.numel()),
        train_seconds=round(train_s, 2), eval_seconds=round(eval_s, 2),
        train_loss_hist=hist, rows=rows,
    )
    outp = Path(args.out_json)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))

    print(f"[neural_bp] {args.matrix_info}/{args.matrix_rate} seed {args.seed} "
          f"params={out['n_params']} train={train_s:.1f}s eval={eval_s:.1f}s")
    for r in rows:
        print(f"  p={r['p_bit']:.0e}: B' {r['Bp_post_BER']:.4g} -> "
              f"NBP {r['NBP_post_BER']:.4g}  gain {r['gain_BER']:.3f}x (BER)")
    print(f"[neural_bp] wrote {outp}")


if __name__ == "__main__":
    main()
