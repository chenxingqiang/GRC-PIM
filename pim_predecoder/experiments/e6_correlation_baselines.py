"""E6 correlation-aware likelihood baselines (per-block integer counts).

Same four reads, same GF(3) BP decoder for every method. Methods:
  Bp            independence-assuming multi-read soft-LLR
  temperature   beta * Bp, beta fit on an independent train channel
  hist_lut      35-state order-invariant histogram likelihood (fallback to Bp on unseen pattern)
  ordered_lut   256-state ordered likelihood, hierarchical backoff to hist_lut then Bp
  grc           GRC-MLP with external block gate OFF (internal per-symbol g(x) retained)

Each run writes per-block integer counts so a paired hierarchical bootstrap can be
formed later by aggregate_e6.py.  Usage (one cell = one seed):

  python -m pim_predecoder.experiments.e6_correlation_baselines \
    --channel original --test-k 3 --seed 1 --n-codewords 20000 --block-size 2000 \
    --out pim_predecoder/results/revision_n100k/e6/blocks/e6_original_K3_s1.json
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np
import torch

from pim_predecoder.core.codec import GF, bp_decode, encode, load_HG
from pim_predecoder.core.noise import bits_to_symbols, symbols_to_bits
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.core.gemv_calibrator import GEMVResidualCalibrator, soft_llr_product

METHODS = ["Bp", "temperature", "hist_lut", "ordered_lut", "grc"]
_HIST = {t: i for i, t in enumerate(itertools.combinations_with_replacement(range(4), 4))}
NH = len(_HIST)          # 35
NO = 4 ** 4              # 256


def obs_of(noisy):
    B, T, two = noisy.shape
    b = noisy.reshape(B, T, two // 2, 2)
    return (b[..., 0] * 2 + b[..., 1]).astype(np.int64)


def hist_id(o):
    B, T, n = o.shape
    s = np.sort(o.transpose(0, 2, 1), -1)
    ids = np.empty((B, n), np.int64)
    for b in range(B):
        for j in range(n):
            ids[b, j] = _HIST[tuple(int(x) for x in s[b, j])]
    return ids


def order_id(o):
    B, T, n = o.shape
    w = (4 ** np.arange(T)).astype(np.int64)
    return (o.transpose(0, 2, 1) * w).sum(-1).astype(np.int64)


def gen(seed, premode, persist, nb, bs, T, p, pdrift, pburst, K_INFO, G):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nb):
        info = rng.integers(0, GF, size=(bs, K_INFO))
        clean = encode(info, G)
        noisy = apply_pim_noise_3d(clean, T, p, p_drift=pdrift, drift_persist=persist,
                                   p_row_burst=pburst, rng=rng, drift_pre_window=premode)
        out.append((noisy, clean))
    return out


def softmax(llr):
    z = llr - llr.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def ece(probs, truth, nbin=15):
    conf = probs.max(-1); pred = probs.argmax(-1); acc = (pred == truth).astype(np.float64)
    edges = np.linspace(0.0, 1.0, nbin + 1)
    e = 0.0; N = conf.size
    for k in range(nbin):
        lo, hi = edges[k], edges[k + 1]
        m = (conf > lo) & (conf <= hi) if k < nbin - 1 else (conf >= lo) & (conf <= hi)
        n = m.sum()
        if n:
            e += abs(acc[m].mean() - conf[m].mean()) * n / N
    return float(e)


def fit_temperature(L, A):
    best = (1e9, 1.0)
    for beta in np.linspace(0.1, 4.0, 80):
        lp = softmax(beta * L)
        ce = -np.log(np.clip(lp[..., 0] * (A == 0) + lp[..., 1] * (A == 1) + lp[..., 2] * (A == 2), 1e-12, 1)).mean()
        if ce < best[0]:
            best = (ce, beta)
    return best[1]


def build_models(K_INFO, G, T, p, pdrift, pburst, train_premode, train_k,
                 n_train, bs, train_seed, alpha):
    blocks = gen(train_seed, train_premode, train_k, max(1, n_train // bs), bs,
                 T, p, pdrift, pburst, K_INFO, G)
    cnt_h = np.zeros((NH, 3)); cnt_o = np.zeros((NO, 3))
    Lfor = []; Afor = []
    for noisy, clean in blocks:
        o = obs_of(noisy); hi = hist_id(o); oi = order_id(o)
        np.add.at(cnt_h, (hi.reshape(-1), clean.reshape(-1)), 1)
        np.add.at(cnt_o, (oi.reshape(-1), clean.reshape(-1)), 1)
        Lfor.append(soft_llr_product(noisy, p)); Afor.append(clean)
    beta = fit_temperature(np.concatenate(Lfor, 0), np.concatenate(Afor, 0))
    return cnt_h, cnt_o, beta, alpha


def lut_llr(ids, cnt, bp, alpha, min_count=0, fallback=None):
    """log((n+alpha)/rowsum) where the pattern is supported; else fallback per symbol."""
    tot = cnt.sum(-1)                              # (N,) observations per pattern
    seen = tot >= max(min_count, 1)                # (N,) bool: pattern supported
    tab = np.log((cnt + alpha) / (cnt + alpha).sum(-1, keepdims=True))  # (N,3)
    mask = seen[ids]                               # (B,n) per-symbol support
    out = (bp.copy() if fallback is None else fallback.copy())
    out[mask] = tab[ids[mask]]
    return out, mask


def load_grc(repo, seed, device="cpu"):
    cache = Path(repo) / "pim_predecoder/_cache"
    p = cache / f"gemv_k1024_n1088_r16_17_T4_d5e-03_b5e-03_s600_bs48_h24_seed{seed}.pt"
    if not p.is_file():
        raise FileNotFoundError(
            f"Required GRC checkpoint missing: {p}. Refusing to substitute another "
            f"seed's checkpoint, which would silently change the experiment protocol.")
    m = GEMVResidualCalibrator(in_features=13, hidden=24, clip=2.0)
    m.load_state_dict(torch.load(str(p), map_location=device)); m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--scale", type=int, default=1024)
    ap.add_argument("--rate", default="16_17")
    ap.add_argument("--channel", choices=["original", "stationary"], default="original")
    ap.add_argument("--train-channel", choices=["original", "stationary"], default="original")
    ap.add_argument("--train-k", type=int, default=3)
    ap.add_argument("--test-k", type=int, default=3)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--p-bit", type=float, default=5e-3)
    ap.add_argument("--p-drift", type=float, default=5e-3)
    ap.add_argument("--p-row-burst", type=float, default=5e-3)
    ap.add_argument("--bp-iters", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-codewords", type=int, default=20000)
    ap.add_argument("--block-size", type=int, default=2000)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--train-seed", type=int, default=909)
    ap.add_argument("--lut-alpha", type=float, default=0.5)
    ap.add_argument("--lut-min-count", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    H, G = load_HG(a.repo, info_length=a.scale, rate=a.rate)
    K_INFO = a.scale
    premode = a.channel == "stationary"
    trpre = a.train_channel == "stationary"
    cnt_h, cnt_o, beta, alpha = build_models(
        K_INFO, G, a.T, a.p_bit, a.p_drift, a.p_row_burst, trpre, a.train_k,
        a.n_train, min(a.block_size, a.n_codewords), a.train_seed, a.lut_alpha)
    grc = load_grc(a.repo, a.seed)

    nb = int(np.ceil(a.n_codewords / a.block_size))
    dblk = gen(100000 + 1000 * a.seed + 10 * a.test_k + int(premode), premode, a.test_k,
               nb, a.block_size, a.T, a.p_bit, a.p_drift, a.p_row_burst, K_INFO, G)

    blocks = []
    for bi, (noisy, clean) in enumerate(dblk):
        n_bits = int(clean.size * 2); n_sym = int(clean.size)
        bp = soft_llr_product(noisy, a.p_bit)
        o = obs_of(noisy); hi = hist_id(o); oi = order_id(o)
        hist_llr, _ = lut_llr(hi, cnt_h, bp, alpha, min_count=1)
        order_llr, _ = lut_llr(oi, cnt_o, hist_llr, alpha, min_count=a.lut_min_count, fallback=hist_llr)
        grc_llr, _ = grc.soft_llr(noisy, a.p_bit)
        llrs = {"Bp": bp, "temperature": beta * bp, "hist_lut": hist_llr,
                "ordered_lut": order_llr, "grc": grc_llr}
        rec = {"block": bi, "n_codewords": int(clean.shape[0]), "n_bits": n_bits,
               "n_symbols": n_sym, "methods": {}}
        for name in METHODS:
            llr = llrs[name]
            x, _, _ = bp_decode(llr, H, n_iter=a.bp_iters, early_stop=True)
            bit_err = int((symbols_to_bits(x) != symbols_to_bits(clean)).sum())
            sym_err = int((x != clean).sum())
            p_soft = softmax(llr)
            onehot = (clean[..., None] == np.arange(3)).astype(np.float64)
            nll = float(-np.log(np.clip((p_soft * onehot).sum(-1), 1e-12, 1)).sum())
            brier = float(((p_soft - onehot) ** 2).sum(-1).sum())
            rec["methods"][name] = dict(bit_errors=bit_err, symbol_errors=sym_err,
                                        nll_sum=nll, brier_sum=brier, ece=ece(p_soft, clean))
        blocks.append(rec)

    out = {"config": vars(a), "beta": beta, "lut_alpha": alpha,
           "n_hist": NH, "n_ordered": NO, "blocks": blocks}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    tot = {m: sum(b["methods"][m]["bit_errors"] for b in blocks) for m in METHODS}
    bits = sum(b["n_bits"] for b in blocks)
    print(f"wrote {a.out}  bits={bits}  beta={beta:.3f}  " +
          "  ".join(f"{m}:{tot[m]}" for m in METHODS))


if __name__ == "__main__":
    main()
