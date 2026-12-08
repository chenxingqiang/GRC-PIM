"""E6 protocol audit: support coverage, smoothing sensitivity, LLR convention, BP scale.

Re-uses the interfaces in e6_correlation_baselines.py; writes a small JSON report.
  python -m pim_predecoder.scripts.audit_e6 --out pim_predecoder/results/revision_n100k/e6/audit.json
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np

from pim_predecoder.core.codec import GF, bp_decode, encode, load_HG
from pim_predecoder.core.noise import symbols_to_bits
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.core.gemv_calibrator import soft_llr_product
from pim_predecoder.experiments.e6_correlation_baselines import (
    METHODS, NH, NO, obs_of, hist_id, order_id, lut_llr, softmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T, p, pdrift, pburst, K = 4, 5e-3, 5e-3, 5e-3, 1024
    H, G = load_HG(a.repo, info_length=K, rate="16_17")

    def gen(seed, premode, persist, nb, bs):
        rng = np.random.default_rng(seed); out = []
        for _ in range(nb):
            clean = encode(rng.integers(0, GF, size=(bs, K)), G)
            out.append((apply_pim_noise_3d(clean, T, p, p_drift=pdrift, drift_persist=persist,
                                           p_row_burst=pburst, rng=rng, drift_pre_window=premode), clean))
        return out

    tr = gen(909, False, 3, 4, 500)
    cnt_h = np.zeros((NH, 3)); cnt_o = np.zeros((NO, 3)); sup_h = set(); sup_o = set()
    for noisy, clean in tr:
        o = obs_of(noisy); hi = hist_id(o); oi = order_id(o)
        np.add.at(cnt_h, (hi.ravel(), clean.ravel()), 1)
        np.add.at(cnt_o, (oi.ravel(), clean.ravel()), 1)
        sup_h |= set(np.unique(hi).tolist()); sup_o |= set(np.unique(oi).tolist())

    res = {"support": {"hist_seen": len(sup_h), "hist_total": NH,
                       "ordered_seen": len(sup_o), "ordered_total": NO}}

    # coverage + error share of unseen ordered patterns
    for premode, persist, tag in [(False, 3, "origK3"), (False, 2, "origK2")]:
        un_h = un_o = tot = err_o = err_un = 0
        for noisy, clean in gen(5000 + persist, premode, persist, 2, 500):
            o = obs_of(noisy); oi = order_id(o)
            un_h += int((~np.isin(hist_id(o), list(sup_h))).sum())
            uo = ~np.isin(oi, list(sup_o)); un_o += int(uo.sum()); tot += oi.size
            tab = np.log((cnt_o + 0.5) / (cnt_o + 0.5).sum(-1, keepdims=True))
            x, _, _ = bp_decode(tab[oi], H, 3, True)
            e = (symbols_to_bits(x) != symbols_to_bits(clean))
            err_o += int(e.sum()); err_un += int((e & np.repeat(uo, 2, axis=1)).sum())
        res.setdefault("coverage", {})[tag] = {"unseen_hist_frac": un_h / tot,
                                               "unseen_order_frac": un_o / tot,
                                               "order_err_unseen_share": err_un / max(err_o, 1)}

    # BP scale invariance
    def scale_ok(premode, persist):
        noisy, clean = gen(7000, premode, persist, 1, 500)[0]
        ll = np.log((cnt_o + 0.5) / (cnt_o + 0.5).sum(-1, keepdims=True))[order_id(obs_of(noisy))]
        x1, _, _ = bp_decode(ll, H, 3, True); x2, _, _ = bp_decode(ll - ll.max(-1, keepdims=True), H, 3, True)
        return bool((x1 == x2).all())
    res["scale_invariant"] = {"origK3": scale_ok(False, 3), "statK2": scale_ok(True, 2)}

    # smoothing sensitivity on orig K3
    def smooth():
        dblk = gen(8000, False, 3, 2, 500); s = {}
        for al in (0.1, 0.5, 1.0):
            tab_h = np.log((cnt_h + al) / (cnt_h + al).sum(-1, keepdims=True))
            ebp = eh = 0; bits = 0
            for noisy, clean in dblk:
                bp = soft_llr_product(noisy, p)
                for nm, ll in (("bp", bp), ("hist", tab_h[hist_id(obs_of(noisy))])):
                    x, _, _ = bp_decode(ll, H, 3, True)
                    e = int((symbols_to_bits(x) != symbols_to_bits(clean)).sum())
                    if nm == "bp": ebp += e
                    else: eh += e
                bits += clean.size * 2
            s[al] = {"hist_gain": ebp / max(eh, 1), "bits": bits}
        return s
    res["smoothing_origK3"] = smooth()

    # toy convention
    tab_h = np.log((cnt_h + 0.5) / (cnt_h + 0.5).sum(-1, keepdims=True))
    tab_o = np.log((cnt_o + 0.5) / (cnt_o + 0.5).sum(-1, keepdims=True))
    toy = {}
    for name, reads in {"all_correct": [1, 1, 1, 1], "three_one": [1, 1, 1, 2],
                        "two_two": [1, 1, 2, 2], "all_wrong": [2, 2, 2, 2]}.items():
        obs = np.array(reads).reshape(1, T, 1)
        bits = np.stack([(obs >> 1) & 1, obs & 1], -1).reshape(1, T, 2)
        toy[name] = {"bp_argmax": int(soft_llr_product(bits, p)[0, 0].argmax()),
                     "hist_argmax": int(tab_h[hist_id(obs)[0, 0]].argmax()),
                     "order_argmax": int(tab_o[order_id(obs)[0, 0]].argmax())}
    res["toy_argmax_true_symbol_1"] = toy
    # Phase-0 diagnostics: backoff trigger rate, LLR ranges, class prior
    diag_draw = gen(9001, False, 3, 2, 500)
    tab_h2 = np.log((cnt_h + 0.5) / (cnt_h + 0.5).sum(-1, keepdims=True))
    tab_o2 = np.log((cnt_o + 0.5) / (cnt_o + 0.5).sum(-1, keepdims=True))
    MINC = 8
    seen_o = cnt_o.sum(-1) >= MINC
    seen_h = cnt_h.sum(-1) >= 1
    n_sym = 0; backoff_o = 0; unseen_h = 0
    rng_hist = [np.inf, -np.inf]; rng_ord = [np.inf, -np.inf]; rng_bp = [np.inf, -np.inf]
    prior = np.zeros(3)
    for noisy, clean in diag_draw:
        o = obs_of(noisy); hi = hist_id(o); oi = order_id(o)
        backoff_o += int((~seen_o[oi]).sum()); unseen_h += int((~seen_h[hi]).sum()); n_sym += hi.size
        prior += np.bincount(clean.ravel(), minlength=3)
        lh = tab_h2[hi]; lo = tab_o2[oi]; lb = soft_llr_product(noisy, p)
        for arr, rg in ((lh, rng_hist), (lo, rng_ord), (lb, rng_bp)):
            rg[0] = min(rg[0], float(arr.min())); rg[1] = max(rg[1], float(arr.max()))
    res["diagnostics"] = {
        "ordered_backoff_frac(min_count=%d)" % MINC: backoff_o / n_sym,
        "hist_unseen_frac": unseen_h / n_sym,
        "llr_range_hist": rng_hist, "llr_range_ordered": rng_ord, "llr_range_bp": rng_bp,
        "class_prior_true": (prior / prior.sum()).round(4).tolist()}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
