"""How many of the T reads does an error invert on the device-calibrated channel?

The main-text criterion says the calibrator can only help where an
impairment inverts a majority of the T reads of a bit: below half, B' outvotes
it; at half it ties; above half B' is confidently wrong and a bounded residual
can at most narrow the margin. On the synthetic channel the number of inverted
reads k is set by the drift persistence. This script measures k directly on
aihwkit's ReRamCMONoiseModel channel (fitted to measured CMO/HfOx ReRAM), using
the same level placement, ADC rule and static/per-read split as
``apply_pim_noise_aihwkit`` in pim_predecoder/core/noise3d.py, at the fourteen
operating points of the device cross-check.

For every bit of every symbol it records k, the number of reads (out of T = 4)
whose bit differs from the stored bit, and whether the symbol's *static* state
(programming + drift, drawn once per cell) already decodes to a wrong level.
It then classifies the B' prior per symbol as right, tied or wrong, using the
measured flip rate as B' does in the cross-check runs, and joins the result to
the archived ungated gain and gate decision at each point.

Run with the aihwkit interpreter from the repository root:
  .venv-aihwkit/bin/python \
      pim_predecoder/results/revision_n100k/ood/aihwkit/inverted_reads.py
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from pim_predecoder.core.codec import GF, encode, load_HG  # noqa: E402
from pim_predecoder.core.gemv_calibrator import soft_llr_product  # noqa: E402
from pim_predecoder.core.noise import symbols_to_bits  # noqa: E402
from pim_predecoder.core.noise3d import AIHWKIT_G_MAX_US, AIHWKIT_G_MIN_US  # noqa: E402

HERE = Path(__file__).resolve().parent
T = 4
N_CODEWORDS = 500
SEEDS = (1, 2, 3)


def sample(code_sym: np.ndarray, rng: np.random.Generator, params: dict):
    """Mirror of apply_pim_noise_aihwkit that also returns the static symbols."""
    from aihwkit.inference.noise.reram import ReRamCMONoiseModel

    torch.manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
    g_min, g_max = AIHWKIT_G_MIN_US, AIHWKIT_G_MAX_US
    pitch = params["level_pitch_us"]
    centre = 0.5 * (g_min + g_max)
    levels = centre + (np.arange(GF, dtype=np.float64) - (GF - 1) / 2.0) * pitch
    thresholds = (levels[:-1] + levels[1:]) / 2.0

    static = ReRamCMONoiseModel(
        g_max=g_max, g_min=g_min, acceptance_range=params["acceptance_range"],
        prog_noise_scale=params["prog_noise_scale"],
        drift_scale=params["drift_scale"], read_noise_scale=0.0)
    read = ReRamCMONoiseModel(
        g_max=g_max, g_min=g_min, acceptance_range=params["acceptance_range"],
        read_noise_scale=params["read_noise_scale"], drift_scale=0.0)

    g_target = torch.as_tensor(levels[code_sym % GF], dtype=torch.float32)
    g_prog = static.apply_programming_noise_to_conductance(g_target)
    g_static = static.apply_drift_noise_to_conductance(
        g_prog, g_prog, params["t_inference"])
    b, n = g_static.shape
    g_rep = g_static.unsqueeze(1).expand(b, T, n).contiguous()
    if params["read_noise_scale"] > 0:
        g_reads = read.apply_drift_noise_to_conductance(
            g_rep, g_rep, params["t_inference"])
    else:
        g_reads = g_rep
    sym_static = np.digitize(g_static.numpy(), thresholds).astype(np.int64)
    sym_reads = np.digitize(g_reads.numpy(), thresholds).astype(np.int64)
    bits = np.stack([(sym_reads >> 1) & 1, sym_reads & 1], axis=-1).reshape(b, T, 2 * n)
    return bits, sym_static


def analyse(label: str, params: dict, G: np.ndarray) -> dict:
    k_hist = np.zeros(T + 1, dtype=np.int64)          # per erroneous bit
    k_hist_static = np.zeros(T + 1, dtype=np.int64)   # bits of statically wrong symbols
    sym_total = sym_static_wrong = 0
    prior = dict(right=0, tied=0, wrong=0)
    prior_wrong_static = 0
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        info = rng.integers(0, GF, size=(N_CODEWORDS, G.shape[0]))
        clean = encode(info, G)
        bits, sym_static = sample(clean, rng, params)
        ref = symbols_to_bits(clean)                    # (B, 2n)
        flips = bits != ref[:, None, :]                 # (B, T, 2n)
        k = flips.sum(axis=1)                           # (B, 2n)
        static_wrong = (sym_static % GF) != clean       # (B, n), includes illegal 11
        static_wrong = static_wrong | (sym_static == 3)
        sw_bits = np.repeat(static_wrong, 2, axis=1)
        k_hist += np.bincount(k.ravel(), minlength=T + 1)
        k_hist_static += np.bincount(k[sw_bits].ravel(), minlength=T + 1)
        sym_total += clean.size
        sym_static_wrong += int(static_wrong.sum())

        p_eff = float(flips.mean())
        llr = soft_llr_product(bits, min(max(p_eff, 1e-9), 0.5 - 1e-9))
        top = llr.max(axis=-1, keepdims=True)
        n_top = (llr >= top - 1e-6).sum(axis=-1)
        true_top = np.take_along_axis(llr, clean[..., None], axis=-1)[..., 0] >= top[..., 0] - 1e-6
        right = true_top & (n_top == 1)
        tied = true_top & (n_top > 1)
        wrong = ~true_top
        prior["right"] += int(right.sum())
        prior["tied"] += int(tied.sum())
        prior["wrong"] += int(wrong.sum())
        prior_wrong_static += int((wrong & static_wrong).sum())

    err_bits = k_hist[1:].sum()
    share = {f"k{j}": float(k_hist[j] / err_bits) for j in range(1, T + 1)}
    return dict(
        label=label,
        bits_with_error=float(err_bits / (sym_total * 2)),
        k_share=share,
        majority_share=float(k_hist[3:].sum() / err_bits),     # k > T/2
        tie_share=float(k_hist[2] / err_bits),                 # k = T/2
        minority_share=float(k_hist[1] / err_bits),            # k < T/2
        static_wrong_symbol_rate=sym_static_wrong / sym_total,
        static_k_share={f"k{j}": float(k_hist_static[j] / max(k_hist_static[1:].sum(), 1))
                        for j in range(1, T + 1)},
        prior_right=prior["right"] / sym_total,
        prior_tied=prior["tied"] / sym_total,
        prior_wrong=prior["wrong"] / sym_total,
        prior_wrong_static_share=prior_wrong_static / max(prior["wrong"], 1),
    )


def archived(label: str) -> dict:
    """Ungated gain (mean of per-seed ratios), drift score and gate from the cross-check."""
    g, use, drift = [], [], []
    for s in SEEDS:
        bp = json.loads((HERE / f"agrid_1024_{label}_s{s}_bp.json").read_text())["rows"][0]
        ug = json.loads((HERE / f"agrid_1024_{label}_s{s}_ug.json").read_text())["rows"][0]
        g.append(ug["Bp_post_BER"] / ug["GEMV_post_BER"])
        use.append(bool(bp["use_gemv"]))
        drift.append(bp["drift_score"])
    return dict(ungated_gain=mean(g), admitted=all(use), drift_score=mean(drift))


def main() -> None:
    H, G = load_HG(repo_root=str(ROOT / "pim_predecoder"), info_length=1024, rate="16_17")
    rows = []
    for f in sorted(glob.glob(str(HERE / "agrid_1024_*_s1_bp.json"))):
        label = re.search(r"agrid_1024_(\w+?)_s1_bp", f).group(1)
        params = json.loads(Path(f).read_text())["cond_params"]
        row = analyse(label, params, G)
        row.update(archived(label))
        row["params"] = params
        rows.append(row)
        print(f"{label:7s} err-bit {row['bits_with_error']:.4f}  k1/k2/k3/k4 "
              + " ".join(f"{row['k_share'][f'k{j}']:.2f}" for j in range(1, T + 1))
              + f"  majority {row['majority_share']:.2f}  static-wrong sym "
              f"{row['static_wrong_symbol_rate']:.4f}  prior wrong {row['prior_wrong']:.4f}"
              f" (static {row['prior_wrong_static_share']:.2f}) tied {row['prior_tied']:.4f}"
              f"  | drift {row['drift_score']:.4f} gate {'open' if row['admitted'] else 'closed'}"
              f"  ungated {row['ungated_gain']:.2f}x", flush=True)
    out = HERE / "inverted_reads_summary.json"
    out.write_text(json.dumps(dict(T=T, codewords_per_seed=N_CODEWORDS, seeds=list(SEEDS),
                                   rows=rows), indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
