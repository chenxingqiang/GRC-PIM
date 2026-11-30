"""Single-read baseline: the prior scheme's likelihood, one read, same decoder.

The headline comparison of the manuscript is GRC-PIM against B' with both
reading every symbol T = 4 times. The channel-decoder reference (Shi et al.)
forms its likelihood from a single readout, so the 4-read schemes spend about
4x the readout time and energy. This experiment measures the single-read
scheme on the same channels and p_bit grid -- the likelihood is
``init_llr_from_bits`` on one read, which is the construction of the
reference (and is what B' reduces to at T = 1) -- followed by the same GF(3)
BP decoder, so the three rows the comparison needs sit on one table:

    prior single-read PIM-ECC   T=1   init_llr_from_bits   GF(3) BP
    multi-read baseline         T=4   B'                   GF(3) BP
    GRC-PIM                     T=4   B' + residual + gate GF(3) BP

The T=1 stream is drawn with the same seeds as the T=4 sweeps but is not
sample-paired with them (a 4-read draw consumes the generator differently);
the comparison is therefore between independent streams of the same channel.
No model is loaded or trained.

    python3 -m pim_predecoder.experiments.single_read --matrix_info 1024 \
        --matrix_rate 16_17 --seed 1 --n_codewords 20000 --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pim_predecoder.core.codec import GF, encode, init_llr_from_bits, load_HG
from pim_predecoder.core.gemv_calibrator import soft_llr_product
from pim_predecoder.core.noise import symbols_to_bits
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.experiments.gemv import _count_err, _decode

DEFAULT_P_BITS = (5e-3, 3e-3, 1e-3, 3e-4, 1e-4)


def run(args) -> None:
    repo = Path(__file__).resolve().parent.parent.parent
    H, G = load_HG(repo_root=str(repo), info_length=args.matrix_info,
                   rate=args.matrix_rate)
    rng = np.random.default_rng(args.seed)
    block = int(args.eval_chunk)
    n_cw = int(args.n_codewords)
    rows = []
    t0 = time.time()
    for p in args.p_bits:
        counts = {k: np.zeros(4, dtype=np.int64) for k in ("T1", "T4_Bp")}
        raw = np.zeros(2, dtype=np.int64)
        done = 0
        while done < n_cw:
            size = min(block, n_cw - done)
            info = rng.integers(0, GF, size=(size, G.shape[0]))
            clean = encode(info, G)
            # Single read: one cycle of the same channel.
            noisy1 = apply_pim_noise_3d(
                clean, n_cycles=1, p_indep=p, p_drift=args.test_p_drift,
                drift_persist=args.drift_persist,
                p_row_burst=args.test_p_row_burst, rng=rng)
            llr1 = init_llr_from_bits(noisy1[:, 0, :], p_bit=p)
            x1, _ = _decode(llr1, H, args.bp_iters)
            counts["T1"] += np.asarray(_count_err(x1, clean))
            raw += [int(np.not_equal(noisy1[:, 0, :],
                                     symbols_to_bits(clean)).sum()),
                    int(noisy1[:, 0, :].size)]
            if args.with_t4:
                noisy4 = apply_pim_noise_3d(
                    clean, n_cycles=4, p_indep=p, p_drift=args.test_p_drift,
                    drift_persist=args.drift_persist,
                    p_row_burst=args.test_p_row_burst, rng=rng)
                x4, _ = _decode(soft_llr_product(noisy4, p), H, args.bp_iters)
                counts["T4_Bp"] += np.asarray(_count_err(x4, clean))
            done += size
        row = dict(
            p_bit=p,
            T1_post_SER=float(counts["T1"][0] / counts["T1"][1]),
            T1_post_BER=float(counts["T1"][2] / counts["T1"][3]),
            T1_raw_read_BER=float(raw[0] / raw[1]),
            T1_symbol_errors=int(counts["T1"][0]),
            T1_bit_errors=int(counts["T1"][2]),
            n_codewords_eval=n_cw,
            resolution_floor=3.0 / (n_cw * H.shape[1]),
        )
        if args.with_t4:
            row.update(
                T4_Bp_post_SER=float(counts["T4_Bp"][0] / counts["T4_Bp"][1]),
                T4_Bp_post_BER=float(counts["T4_Bp"][2] / counts["T4_Bp"][3]),
            )
        rows.append(row)
        print(f"p={p:.0e} T1: raw={row['T1_raw_read_BER']:.3e} "
              f"SER={row['T1_post_SER']:.3e} BER={row['T1_post_BER']:.3e}"
              + (f"  T4 B': SER={row['T4_Bp_post_SER']:.3e} BER={row['T4_Bp_post_BER']:.3e}"
                 if args.with_t4 else "")
              + f"  [{time.time() - t0:.0f}s]", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        label=f"single_read_{args.matrix_info}_s{args.seed}",
        matrix_info=args.matrix_info, matrix_rate=args.matrix_rate,
        matrix_shape={"H": list(H.shape), "G": list(G.shape)},
        test_p_drift=args.test_p_drift, test_p_row_burst=args.test_p_row_burst,
        drift_persist=args.drift_persist, seed=args.seed, eval_seed=args.seed,
        n_codewords=n_cw, eval_chunk=block, bp_iters=args.bp_iters,
        channel="synthetic", read_cycles_T1=1, with_t4=bool(args.with_t4),
        rows=rows), indent=2) + "\n")
    print(f"wrote {out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--matrix_info", type=int, default=1024)
    ap.add_argument("--matrix_rate", default="16_17")
    ap.add_argument("--test_p_drift", type=float, default=5e-3)
    ap.add_argument("--test_p_row_burst", type=float, default=5e-3)
    ap.add_argument("--drift_persist", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n_codewords", type=int, default=20000)
    ap.add_argument("--eval_chunk", type=int, default=2000)
    ap.add_argument("--p_bits", type=float, nargs="+", default=list(DEFAULT_P_BITS))
    ap.add_argument("--bp_iters", type=int, default=3)
    ap.add_argument("--with_t4", action="store_true",
                    help="also decode a 4-read B' stream on the same codewords")
    ap.add_argument("--out", required=True)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
