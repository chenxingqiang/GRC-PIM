import sys, json, itertools
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pim_predecoder.core.codec import GF, load_HG, encode, bp_decode
from pim_predecoder.core.noise import symbols_to_bits
from pim_predecoder.core.noise3d import apply_pim_noise_3d
from pim_predecoder.core.gemv_calibrator import GEMVResidualCalibrator, soft_llr_product

K_INFO = 1024
P = 5e-3
PDRIFT = 5e-3
PBURST = 5e-3
T = 4
H, G = load_HG(str(ROOT), info_length=K_INFO, rate='16_17')
_, N = H.shape[0], G.shape[1]
print(f'H {H.shape} G {G.shape} N={N}', flush=True)

# ---------- observation helpers ----------
def obs_of(noisy):  # (B,T,2n) -> (B,T,n) values in 0..3
    B, Tt, two_n = noisy.shape
    b = noisy.reshape(B, Tt, two_n // 2, 2)
    return (b[..., 0] * 2 + b[..., 1]).astype(np.int64)

_HIST = {t: i for i, t in enumerate(itertools.combinations_with_replacement(range(4), T))}
NH = len(_HIST)
def hist_id(obs):  # (B,T,n) -> (B,n) in 0..34
    B, Tt, n = obs.shape
    s = np.sort(obs.transpose(0, 2, 1), axis=-1)  # (B,n,T)
    ids = np.empty((B, n), np.int64)
    for b in range(B):
        for j in range(n):
            ids[b, j] = _HIST[tuple(int(x) for x in s[b, j])]
    return ids

def order_id(obs):  # (B,T,n) -> (B,n) in 0..4^T-1
    B, Tt, n = obs.shape
    w = (4 ** np.arange(Tt)).astype(np.int64)
    return (obs.transpose(0, 2, 1) * w).sum(-1).astype(np.int64)

NO = 4 ** T

# ---------- data gen ----------
def gen(seed, premode, persist, nb, bs):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nb):
        info = rng.integers(0, GF, size=(bs, K_INFO))
        clean = encode(info, G)  # (bs, N)
        noisy = apply_pim_noise_3d(clean, T, P, p_drift=PDRIFT,
                                   drift_persist=persist, p_row_burst=PBURST,
                                   rng=rng, drift_pre_window=premode)
        out.append((noisy, clean))
    return out

# ---------- LUT / temperature training on ORIGINAL channel, K=3, sep seed ----------
print('training LUT/temperature on original K=3 (seed 909, 4000 cw)...', flush=True)
tr = gen(909, False, 3, nb=8, bs=500)
cnt_h = np.zeros((NH, 3)); cnt_o = np.zeros((NO, 3))
llr_for_beta = []; a_for_beta = []
for noisy, clean in tr:
    o = obs_of(noisy)
    hi = hist_id(o); oi = order_id(o)
    for b in range(0, clean.shape[0], 400):
        hb = hi[b:b+400].reshape(-1); ob = oi[b:b+400].reshape(-1); ab = clean[b:b+400].reshape(-1)
        np.add.at(cnt_h, (hb, ab), 1)
        np.add.at(cnt_o, (ob, ab), 1)
    llr_for_beta.append(soft_llr_product(noisy, P))
    a_for_beta.append(clean)
lut_h = np.log(cnt_h + 0.5)
lut_o = np.log(cnt_o + 0.5)
# fit temperature beta on the same validation reads
L = np.concatenate(llr_for_beta, 0); A = np.concatenate(a_for_beta, 0)
best = (1e9, 1.0)
for beta in np.linspace(0.1, 4.0, 80):
    z = beta * L
    z = z - z.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    ce = -logp[np.arange(A.size), A.reshape(-1)].mean() if False else None
    # per-symbol CE
    idx = np.arange(A.shape[0])[:, None], np.arange(A.shape[1])[None, :]
    ce = -logp[..., :][idx[0], idx[1], A].mean()
    if ce < best[0]: best = (ce, beta)
BETA = best[1]
print(f'temperature beta={BETA:.3f} (val CE {best[0]:.4f})', flush=True)

# ---------- GRC model (ungated) per seed ----------
def load_gemv(seed):
    cache = ROOT / 'pim_predecoder/_cache'
    p = cache / f'gemv_k1024_n1088_r16_17_T4_d5e-03_b5e-03_s600_bs48_h24_seed{seed}.pt'
    if not p.exists():
        p = cache / 'gemv_k1024_n1088_r16_17_T4_d5e-03_b5e-03_s600_bs48_h24_seed1.pt'
    m = GEMVResidualCalibrator(in_features=13, hidden=24, clip=2.0)
    m.load_state_dict(torch.load(str(p), map_location='cpu'))
    m.eval()
    # force gate open (ungated residual) so LUT/temp/GRC share "no gate" footing
    with torch.no_grad():
        m.gate.weight.zero_(); m.gate.bias.fill_(40.0)
    return m

METHODS = ['bp', 'temp', 'hist', 'order', 'gemv']
def decode_err(llr, clean):
    x, _, _ = bp_decode(llr, H, n_iter=3, early_stop=True)
    return int((symbols_to_bits(x) != symbols_to_bits(clean)).sum()), x.size

def run_config(seed, premode, persist, nb, bs):
    model = load_gemv(seed)
    per = {m: np.zeros(5, np.int64) for m in METHODS}   # not used; placeholder
    e = {m: 0 for m in METHODS}; bits = 0
    blocks = {m: [] for m in METHODS}
    rng_seed = 1000 * seed + int(premode) * 7 + persist
    for noisy, clean in gen(rng_seed, premode, persist, nb, bs):
        n_bit_total = clean.size * 2
        llr = {
            'bp': soft_llr_product(noisy, P),
            'temp': BETA * soft_llr_product(noisy, P),
            'hist': lut_h[hist_id(obs_of(noisy))],
            'order': lut_o[order_id(obs_of(noisy))],
        }
        gl, _ = model.soft_llr(noisy, P)
        llr['gemv'] = gl
        for m in METHODS:
            x, _, _ = bp_decode(llr[m], H, n_iter=3, early_stop=True)
            err = int((symbols_to_bits(x) != symbols_to_bits(clean)).sum())
            blocks[m].append(err / n_bit_total)
            e[m] += err
        bits += n_bit_total
    return {m: (e[m], bits, blocks[m]) for m in METHODS}

results = {}
seeds = [1, 2, 3]
nb, bs = 4, 500
for premode, chname in [(False, 'orig'), (True, 'stat')]:
    for persist in (2, 3, 4):
        agg = {m: {'err': 0, 'bits': 0, 'blocks': []} for m in METHODS}
        for s in seeds:
            r = run_config(s, premode, persist, nb, bs)
            for m in METHODS:
                er, bt, bl = r[m]
                agg[m]['err'] += er; agg[m]['bits'] += bt; agg[m]['blocks'] += bl
            print(f'  {chname} K={persist} seed={s} done', flush=True)
        key = f'{chname}_K{persist}'
        results[key] = {}
        bpb = agg['bp']['err'] / agg['bp']['bits']
        for m in METHODS:
            ber = agg[m]['err'] / agg[m]['bits']
            gain = bpb / ber if ber > 0 else float('nan')
            results[key][m] = {'ber': ber, 'gain_vs_bp': gain,
                               'blocks': agg[m]['blocks']}
        print(f'{key}: ' + '  '.join(f'{m}={results[key][m]["gain_vs_bp"]:.2f}x(BER {results[key][m]["ber"]:.2e})' for m in METHODS), flush=True)

# block bootstrap for gain of each method vs bp (paired blocks)
rng = np.random.default_rng(7)
summary = {}
for key, d in results.items():
    nblk = len(d['bp']['blocks'])
    bp_blk = np.array(d['bp']['blocks'])
    summary[key] = {}
    for m in METHODS:
        if m == 'bp': continue
        mb = np.array(d[m]['blocks'])
        g0 = (bp_blk.sum()) / (mb.sum())
        reps = []
        for _ in range(2000):
            idx = rng.integers(0, len(bp_blk), len(bp_blk))
            den = mb[idx].sum()
            if den > 0: reps.append(bp_blk[idx].sum() / den)
        lo, hi = np.percentile(reps, [2.5, 97.5]) if reps else (float('nan'),) * 2
        summary[key][m] = {'gain': float(g0), 'ci': [float(lo), float(hi)]}

out = {'beta': BETA, 'config': {'n': K_INFO, 'T': T, 'p': P, 'pdrift': PDRIFT,
       'pburst': PBURST, 'seeds': seeds, 'nb': nb, 'bs': bs,
       'lut_train': 'original K=3, seed909, 4000cw'},
       'raw': {k: {m: results[k][m]['ber'] for m in METHODS} for k in results},
       'gain_ci': summary}
ROOT/'pim_predecoder/results/revision_n100k/e6/e6_correlation_lut.json'.write_text(json.dumps(out, indent=2))
print('\nWROTE /tmp/e6_result.json')
for key in summary:
    print(key, {m: (round(summary[key][m]['gain'],2), [round(x,2) for x in summary[key][m]['ci']]) for m in summary[key]})
