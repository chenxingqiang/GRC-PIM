"""Tests for pim_predecoder.core.neural_bp (Nachmani neural-BP baseline)."""
from __future__ import annotations

import numpy as np
import pytest

from pim_predecoder.core.codec import bp_decode, encode
from pim_predecoder.core.gemv_calibrator import soft_llr_product
from pim_predecoder.core.noise3d import apply_pim_noise_3d

torch = pytest.importorskip("torch")

from pim_predecoder.core.neural_bp import (  # noqa: E402
    NeuralBPGF3,
    nbp_decode,
    nbp_matches_plain_bp,
)


def _prior(H, G, seed, n=96, p_bit=5e-3):
    rng = np.random.default_rng(seed)
    clean = encode(rng.integers(0, 3, size=(n, G.shape[0])), G)
    noisy = apply_pim_noise_3d(clean, n_cycles=4, p_indep=p_bit, p_drift=5e-3,
                               drift_persist=3, p_row_burst=5e-3, rng=rng)
    return soft_llr_product(noisy, p_bit), clean


def test_edge_table_is_row_regular(hg_default):
    H, _ = hg_default
    m = NeuralBPGF3(H, n_iter=3)
    # Every check appears exactly Dc times; every listed edge is a real H entry.
    assert m.edge_tab.shape == (H.shape[0], m.Dc)
    assert m.E == int((H != 0).sum())
    assert m.Dc == int((H != 0).sum(axis=1).max())


@pytest.mark.parametrize("scale", ["default", "1024"])
def test_untrained_nbp_is_bit_identical_to_bp(scale, hg_default, hg_1024):
    H, G = hg_default if scale == "default" else hg_1024
    llr, _ = _prior(H, G, seed=1)
    assert nbp_matches_plain_bp(H, llr, n_iter=3)
    model = NeuralBPGF3(H, n_iter=3)
    x_nbp, _, iters = nbp_decode(model, llr)
    x_bp, _, _ = bp_decode(llr, H, n_iter=3, early_stop=False)
    assert iters == 3
    assert np.array_equal(x_nbp, x_bp)


def test_weights_are_learnable_and_differentiable(hg_default):
    H, G = hg_default
    llr, clean = _prior(H, G, seed=2)
    model = NeuralBPGF3(H, n_iter=3)
    x = torch.as_tensor(llr, dtype=torch.float32)
    y = torch.as_tensor(clean, dtype=torch.long)
    post = model.decode_trace(x)[-1]
    loss = torch.nn.functional.cross_entropy(post.reshape(-1, 3), y.reshape(-1))
    loss.backward()
    assert model.w_edge.grad is not None
    assert torch.isfinite(model.w_edge.grad).all()
    assert model.w_ch.grad is not None and torch.isfinite(model.w_ch.grad).all()


def test_perturbing_weights_changes_decisions(hg_default):
    H, G = hg_default
    llr, _ = _prior(H, G, seed=3, p_bit=5e-3)
    base = NeuralBPGF3(H, n_iter=3)
    x_base, _, _ = nbp_decode(base, llr)
    pert = NeuralBPGF3(H, n_iter=3)
    with torch.no_grad():
        pert.w_edge.mul_(0.2)  # strongly damp messages -> must change output
    x_pert, _, _ = nbp_decode(pert, llr)
    assert not np.array_equal(x_base, x_pert)
