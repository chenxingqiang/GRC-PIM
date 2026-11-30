"""Neural belief propagation (Nachmani et al.) over GF(3), on the same H.

This is the learned-decoder baseline the manuscript's Discussion flags as
directly comparable but previously unimplemented. It is a differentiable
PyTorch re-implementation of the sum-product BP decoder in
:func:`pim_predecoder.core.codec.bp_decode`, unrolled over ``n_iter``
iterations with Nachmani-style learnable weights on the messages
(Nachmani, Be'ery, Burshtein, "Learning to decode linear codes using deep
learning", Allerton 2016; the nonbinary generalisation keeps the
sum-product check node and weights only the variable-node messages).

Design choices that make it a *faithful, directly comparable* baseline:

  * Same parity-check matrix ``H``, same GF(3) sum-product check node, and the
    same B' fused soft-LLR prior as the input. The neural decoder is a drop-in
    replacement for ``bp_decode`` acting on an identical prior, so any
    difference is attributable to the learned message weights alone.
  * Only the variable node carries weights: iteration ``t`` scales the channel
    prior by ``w_ch[t]`` and each check->variable message by a per-edge weight
    ``w_edge[t, e]``. With every weight equal to one the recursion reduces
    *exactly* to :func:`bp_decode`; :func:`nbp_matches_plain_bp` asserts the
    hard decisions are bit-identical, which is the module's correctness anchor.
  * Trained with the Nachmani multi-loss: the symbol cross-entropy to the true
    codeword is summed over every unrolled iteration, not just the last.

The decoder exposes the same ``(x_hat, post_llr, iters_used)`` return contract
as ``bp_decode`` (``iters_used`` is always ``n_iter``; the unrolled network has
no early stop), so experiment code can swap one for the other.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .codec import GF, bp_decode


def _gf3_inv(a: int) -> int:
    return a  # inv(1)=1, inv(2)=2 in GF(3)


class NeuralBPGF3(nn.Module):
    """Unrolled, weighted GF(3) sum-product decoder for a fixed H.

    Args:
      H:       (m, n) GF(3) parity-check matrix (regular row/column degree).
      n_iter:  number of unrolled BP iterations (decoder depth).
    """

    def __init__(self, H: np.ndarray, n_iter: int = 3):
        super().__init__()
        H = np.asarray(H) % GF
        self.m, self.n = H.shape
        self.n_iter = int(n_iter)

        j_idx, i_idx = np.where(H != 0)
        h_val = H[j_idx, i_idx].astype(np.int64)
        self.E = int(j_idx.shape[0])

        # Regular code: group edges into a dense (m, Dc) table.
        order = np.argsort(j_idx, kind="stable")
        j_sorted = j_idx[order]
        counts = np.bincount(j_sorted, minlength=self.m)
        Dc = int(counts.max())
        if counts.min() != Dc:
            raise ValueError("NeuralBPGF3 requires a row-regular H "
                             f"(row degrees {counts.min()}..{Dc})")
        self.Dc = Dc
        # edge_table[j, k] = global edge id of the k-th edge of check j
        self.edge_table = order.reshape(self.m, Dc)

        # Per-edge forward/backward GF(3) permutations, in edge order.
        fperm = np.zeros((self.E, GF), dtype=np.int64)   # s' -> inv_h * s'
        bperm = np.zeros((self.E, GF), dtype=np.int64)   # s  -> (-h * s)
        ar = np.arange(GF)
        for e in range(self.E):
            h = int(h_val[e])
            fperm[e] = (_gf3_inv(h) * ar) % GF
            bperm[e] = (-h * ar) % GF

        # Buffers (indices and groupings), registered so .to(device) moves them.
        self.register_buffer("i_idx", torch.as_tensor(i_idx, dtype=torch.long))
        et = torch.as_tensor(self.edge_table, dtype=torch.long)
        self.register_buffer("edge_tab", et)
        # Grouped permutations: (m, Dc, 3)
        self.register_buffer(
            "fperm_g", torch.as_tensor(fperm[self.edge_table], dtype=torch.long))
        self.register_buffer(
            "bperm_g", torch.as_tensor(bperm[self.edge_table], dtype=torch.long))

        # Learnable weights, initialised to 1 so the net starts as plain BP.
        self.w_edge = nn.Parameter(torch.ones(self.n_iter, self.E))
        self.w_ch = nn.Parameter(torch.ones(self.n_iter))

    # -- GF(3) sum-product convolution in the log domain ---------------------
    @staticmethod
    def _logconv3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """(a * b)[k] = logsumexp_i a[i] + b[(k-i) mod 3]; last dim is GF(3)."""
        terms = torch.stack([
            torch.stack([a[..., i] + b[..., (k - i) % GF] for i in range(GF)],
                        dim=-1)
            for k in range(GF)
        ], dim=-2)                                   # (..., 3_out, 3_in)
        return torch.logsumexp(terms, dim=-1)        # (..., 3_out)

    def _check_update(self, mu_v2c: torch.Tensor) -> torch.Tensor:
        """Standard (unweighted) GF(3) sum-product check node.

        mu_v2c: (B, E, 3) -> mu_c2v: (B, E, 3), normalised per symbol.
        """
        B = mu_v2c.shape[0]
        # Gather into check groups and permute to the GF-target domain.
        mu_g = mu_v2c[:, self.edge_tab, :]                       # (B, m, Dc, 3)
        fperm = self.fperm_g.unsqueeze(0).expand(B, -1, -1, -1)
        mu_perm = torch.gather(mu_g, -1, fperm)                  # (B, m, Dc, 3)

        Dc = self.Dc
        fwd = [None] * Dc
        bwd = [None] * Dc
        fwd[0] = mu_perm[:, :, 0, :]
        for k in range(1, Dc):
            fwd[k] = self._logconv3(fwd[k - 1], mu_perm[:, :, k, :])
        bwd[Dc - 1] = mu_perm[:, :, Dc - 1, :]
        for k in range(Dc - 2, -1, -1):
            bwd[k] = self._logconv3(bwd[k + 1], mu_perm[:, :, k, :])

        out = [None] * Dc
        out[0] = bwd[1]
        out[Dc - 1] = fwd[Dc - 2]
        for k in range(1, Dc - 1):
            out[k] = self._logconv3(fwd[k - 1], bwd[k + 1])
        out = torch.stack(out, dim=2)                            # (B, m, Dc, 3)

        # Permute back to the x_e domain and normalise.
        bperm = self.bperm_g.unsqueeze(0).expand(B, -1, -1, -1)
        out_x = torch.gather(out, -1, bperm)                     # (B, m, Dc, 3)
        out_x = out_x - out_x.amax(dim=-1, keepdim=True)

        # Scatter back from (m, Dc) groups to the flat edge list.
        mu_c2v = out_x.new_zeros(B, self.E, GF)
        mu_c2v[:, self.edge_tab.reshape(-1), :] = out_x.reshape(B, -1, GF)
        return mu_c2v

    def forward(self, llr: torch.Tensor) -> torch.Tensor:
        """Run the unrolled decoder.

        llr: (B, n, 3) prior log-likelihoods.
        Returns a list of per-iteration posteriors is avoided; instead the
        final posterior (B, n, 3) is returned. Use :meth:`decode_trace` for the
        per-iteration posteriors needed by the training multi-loss.
        """
        return self.decode_trace(llr)[-1]

    def decode_trace(self, llr: torch.Tensor) -> list[torch.Tensor]:
        """Return the posterior LLR after every iteration (for multi-loss)."""
        mu_v2c = llr[:, self.i_idx, :].clone()       # (B, E, 3)
        posts: list[torch.Tensor] = []
        for t in range(self.n_iter):
            mu_c2v = self._check_update(mu_v2c)                  # (B, E, 3)
            w_e = self.w_edge[t].view(1, self.E, 1)
            mu_c2v_w = w_e * mu_c2v
            # Weighted posterior per variable: w_ch*prior + sum_e w_e*mu_c2v.
            post = self.w_ch[t] * llr
            post = post.index_add(1, self.i_idx, mu_c2v_w)
            posts.append(post - post.amax(dim=-1, keepdim=True))
            # Outgoing v->c excludes its own incoming (weighted) message.
            mu_v2c = post[:, self.i_idx, :] - mu_c2v_w
            mu_v2c = mu_v2c - mu_v2c.amax(dim=-1, keepdim=True)
        return posts


@torch.no_grad()
def nbp_decode(model: NeuralBPGF3, llr: np.ndarray,
               device: str = "cpu", chunk: int = 2048
               ) -> tuple[np.ndarray, np.ndarray, int]:
    """Decode a (B, n, 3) prior with a trained NeuralBPGF3; bp_decode contract."""
    model.eval()
    B = llr.shape[0]
    posts = np.empty_like(llr, dtype=np.float32)
    for s in range(0, B, chunk):
        t = torch.as_tensor(llr[s:s + chunk], dtype=torch.float32, device=device)
        posts[s:s + chunk] = model(t).cpu().numpy()
    x_hat = posts.argmax(axis=-1)
    return x_hat, posts, model.n_iter


def nbp_matches_plain_bp(H: np.ndarray, llr: np.ndarray,
                         n_iter: int = 3) -> bool:
    """True iff an all-ones NeuralBPGF3 reproduces bp_decode's hard decisions.

    This is the faithfulness anchor: the learned decoder at initialisation must
    be bit-identical to the reference sum-product decoder it generalises.
    """
    model = NeuralBPGF3(H, n_iter=n_iter)
    x_nbp, _, _ = nbp_decode(model, llr)
    # bp_decode without early stop runs the full n_iter, matching the unroll.
    x_bp, _, _ = bp_decode(llr, H, n_iter=n_iter, early_stop=False)
    return bool(np.array_equal(x_nbp, x_bp))
