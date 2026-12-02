"""Why do raw reads help? Per-event-class errors and a read-order reversal.

Two calibrators at T = 4, drift persistence 3, 1024 symbols, p_bit = 5e-3:
  deployed  13 order-invariant features
  raw       13 features + the 2T raw reads (order-aware)

The channel is re-implemented here only to keep the drift events: an event on
a bit column starting at read s inverts reads [s, min(T, s+3)), so the
inverted-read pattern of a drifted bit is one of
  1110 (s=0, majority)   0111 (s=1, majority)
  0011 (s=2, tie)        0001 (s=3, single read)
Events never start before the window, so in this simulator read 0 is wrong
only for s = 0 and a 2-2 tie always has the *early* reads right.

Reported per symbol class (class of the one drifted bit of the symbol):
prior error rate before decoding and symbol error rate after decoding, for
B', the deployed model and the raw-read model. The whole evaluation is then
repeated with the read order reversed, which leaves every order-invariant
quantity (B', the 13 features, the drift score) unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from pim_predecoder.core.codec import GF, bp_decode, encode, load_HG  # noqa: E402
from pim_predecoder.core.gemv_calibrator import (  # noqa: E402
    GEMVResidualCalibrator, soft_llr_product)
from pim_predecoder.core.noise import symbols_to_bits  # noqa: E402
from pim_predecoder.paths import CACHE  # noqa: E402

T, K, P_BIT, P_DRIFT, P_BURST = 4, 3, 5e-3, 5e-3, 5e-3
CLASSES = ("none", "1110", "0111", "1100", "0011", "1000", "0001", "other")


def channel(clean: np.ndarray, rng: np.random.Generator, pre_window: bool = False):
    """apply_pim_noise_3d with the per-column drift mask returned.

    ``pre_window`` selects the stationary channel, in which an event may
    already be in progress at the first read (start drawn from [-(K-1), T)).
    """
    B, n = clean.shape
    bits = symbols_to_bits(clean).astype(np.int64)
    out = np.broadcast_to(bits[:, None, :], (B, T, 2 * n)).copy()
    out ^= (rng.random(out.shape) < P_BIT).astype(np.int64)
    mask = np.zeros((T, 2 * n), dtype=np.int64)
    lead = K - 1 if pre_window else 0
    n_events = rng.binomial(2 * n * (T + lead), P_DRIFT)
    cols = rng.integers(0, 2 * n, size=n_events)
    starts = rng.integers(-lead, T, size=n_events)
    for c, s in zip(cols, starts):
        mask[max(0, int(s)):min(T, int(s) + K), int(c)] ^= 1
    out ^= mask[None, :, :]
    burst = rng.random((B, T)) < P_BURST
    idx = np.where(burst)
    bc = rng.integers(0, 2 * n, size=idx[0].shape[0])
    out[idx[0], idx[1], bc] ^= 1
    return out, mask


def symbol_classes(mask: np.ndarray) -> np.ndarray:
    n = mask.shape[1] // 2
    pat = ["".join(str(v) for v in mask[:, c]) for c in range(2 * n)]
    cls = np.empty(n, dtype=object)
    for i in range(n):
        a, b = pat[2 * i], pat[2 * i + 1]
        hit = [p for p in (a, b) if p != "0" * T]
        if not hit:
            cls[i] = "none"
        elif len(hit) == 1 and hit[0] in CLASSES:
            cls[i] = hit[0]
        else:
            cls[i] = "other"
    return cls


def load(seed: int, raw: bool, pre: bool = False) -> GEMVResidualCalibrator:
    tag = f"gemv_k1024_n1088_r16_17_T4_d5e-03_b5e-03_s600_bs48_h24_seed{seed}"
    if raw:
        tag += "_raw"
    if pre:
        tag += "_pre"
    model = GEMVResidualCalibrator(hidden=24, clip=2.0,
                                   raw_bit_cycles=T if raw else 0)
    model.load_state_dict(torch.load(CACHE / f"{tag}.pt", map_location="cpu"))
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=20)
    ap.add_argument("--block_size", type=int, default=200)
    ap.add_argument("--stationary", action="store_true",
                    help="Stationary channel, with the models trained on it.")
    args = ap.parse_args()
    torch.set_num_threads(1)

    H, G = load_HG(repo_root=str(REPO / "pim_predecoder"),
                   info_length=1024, rate="16_17")
    models = {"deployed": load(args.seed, False, args.stationary),
              "raw": load(args.seed, True, args.stationary)}
    rng = np.random.default_rng(1000 + args.seed)
    paths = ("bprime", "deployed", "raw")
    tally = {order: {p: {c: dict(n=0, prior_err=0, post_err=0) for c in CLASSES}
                     for p in paths} for order in ("forward", "reversed")}

    for _ in range(args.blocks):
        info = rng.integers(0, GF, size=(args.block_size, G.shape[0]))
        clean = encode(info, G)
        noisy, mask = channel(clean, rng, args.stationary)
        cls = symbol_classes(mask)
        for order in ("forward", "reversed"):
            reads = noisy if order == "forward" else noisy[:, ::-1, :].copy()
            llrs = {"bprime": soft_llr_product(reads, P_BIT)}
            for name, model in models.items():
                llrs[name], _ = model.soft_llr(reads, P_BIT)
            for p in paths:
                prior_wrong = llrs[p].argmax(axis=-1) != clean
                x_hat, _, _ = bp_decode(llrs[p], H, n_iter=3, early_stop=True)
                post_wrong = x_hat != clean
                for c in CLASSES:
                    sel = cls == c
                    t = tally[order][p][c]
                    t["n"] += int(sel.sum()) * args.block_size
                    t["prior_err"] += int(prior_wrong[:, sel].sum())
                    t["post_err"] += int(post_wrong[:, sel].sum())

    stem = "order_diagnostic_stationary" if args.stationary else "order_diagnostic"
    out = Path(__file__).resolve().parent / f"{stem}_s{args.seed}.json"
    out.write_text(json.dumps(dict(seed=args.seed, blocks=args.blocks,
                                   stationary=args.stationary,
                                   block_size=args.block_size, tally=tally),
                              indent=2))
    for order in ("forward", "reversed"):
        print(f"== seed {args.seed}, read order {order}, "
              f"{'stationary' if args.stationary else 'default'} channel")
        for p in paths:
            tot_n = sum(tally[order][p][c]["n"] for c in CLASSES)
            tot_e = sum(tally[order][p][c]["post_err"] for c in CLASSES)
            parts = []
            for c in CLASSES:
                t = tally[order][p][c]
                if t["n"]:
                    parts.append(f"{c}: {t['prior_err'] / t['n']:.3f}->"
                                 f"{t['post_err'] / t['n']:.3f}")
            print(f"  {p:9s} SER {tot_e / tot_n:.3e} | " + "  ".join(parts))


if __name__ == "__main__":
    main()
