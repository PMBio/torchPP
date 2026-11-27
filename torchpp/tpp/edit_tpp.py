# Adapted from editpp (https://github.com/martenlienen/editpp), Copyright (c) 2026 David Lüdke & Marten Lienen &
# Technical University of Munich, MIT License; modified for TorchPP. See THIRD_PARTY_NOTICES.md.
"""EdiTPP: edit-based flow matching for unmarked temporal point processes.

Implements Lüdke, Lienen, Kollovieh, Günnemann, "Edit-Based Flow Matching for Temporal Point
Processes", ICLR 2026 (arXiv:2510.06050), following the official implementation
https://github.com/martenlienen/editpp (MIT licence, see THIRD_PARTY_NOTICES.md). A continuous-time Markov chain of
insert / delete / substitute edits transports a homogeneous Poisson noise sequence on ``[0, T]``
to a data sequence. The edit rates are learned with the Edit Flows Bregman loss (Havasi et al.,
2025) in an auxiliary space where noise and data are aligned by Needleman–Wunsch.

Sequences are handled in the reference's flat ("jagged") layout: a 1-D tensor of all times plus
per-sequence lengths, each sequence wrapped by the boundary events ``0`` and ``T``. Random draws
follow the reference's order, so with copied weights and generators the model reproduces the
reference loss and sampling trajectories.

The alignment of noise and data is a dynamic program. ``numba`` (optional) compiles it; without
it a pure-Python version runs and a warning says so. The model is unmarked (``D = 1``) and
belongs to the generative family (:class:`~torchpp.tpp.base_tpp.GenerativeTPP`).
"""

from __future__ import annotations

import copy
import math
import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from torchpp.tpp.base_tpp import GenerativeTPP
from torchpp.utils.event_data import BatchedMVEventData, MVEventData, TokenRoles

try:
    import numba

    _jit = numba.njit(cache=False)
except ImportError:  # numba is optional
    numba = None
    _jit = lambda f: f  # noqa: E731

EPS = -float("inf")  # blank token of the alignment space


# ----------------------------------------------------------------------------------- alignment
def _align_delta_py(x: np.ndarray, y: np.ndarray, epsilon: float, delta: float, p: int):
    """Minimum-cost alignment of sorted ``x`` (noise) and ``y`` (data), paper Eq. (12)-(13).

    Matching ``x_i`` with ``y_j`` costs ``|x_i - y_j|^p`` and requires ``|x_i - y_j| < delta`` and
    ``x_{i-1} < y_j < x_{i+1}``; an insertion or deletion costs ``delta^p / 2`` and is admissible
    only where it keeps the two aligned sequences jointly sorted. Ties prefer match, then
    deletion, then insertion. Returns the aligned pair padded with ``epsilon`` for blanks.
    """
    n, m = len(x), len(y)
    D_match = np.abs(x.reshape(-1, 1) - y.reshape(1, -1)) ** p
    for i in range(n):
        for j in range(m):
            ok = D_match[i, j] < delta**p
            if i > 0:
                ok = ok and y[j] > x[i - 1]
            if i < n - 1:
                ok = ok and y[j] < x[i + 1]
            if not ok:
                D_match[i, j] = np.inf

    c = delta**p / 2
    D_del = np.full((n + 1, m + 1), c, dtype=x.dtype)
    D_ins = np.full((n + 1, m + 1), c, dtype=x.dtype)
    for i in range(n):
        for j in range(m):
            D_del[i, j] = c if x[i] < y[j] else np.inf
            D_ins[i, j] = c if x[i] > y[j] else np.inf

    D_prev = np.zeros(m + 1, dtype=x.dtype)
    for j in range(1, m + 1):
        D_prev[j] = D_prev[j - 1] + D_ins[0, j - 1]
    D_curr = np.empty(m + 1, dtype=x.dtype)
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)
    for i in range(1, n + 1):
        D_curr[0] = D_prev[0] + D_del[i - 1, 0]
        for j in range(1, m + 1):
            best = D_prev[j - 1] + D_match[i - 1, j - 1]
            bp = 0
            c_del = D_prev[j] + D_del[i - 1, j]
            if c_del < best:
                best = c_del
                bp = 1
            c_ins = D_curr[j - 1] + D_ins[i, j - 1]
            if c_ins < best:
                best = c_ins
                bp = 2
            back[i, j] = bp
            D_curr[j] = best
        D_prev, D_curr = D_curr, D_prev

    zx = np.empty(n + m, dtype=x.dtype)
    zy = np.empty(n + m, dtype=y.dtype)
    i, j, k = n, m, n + m - 1
    while i > 0 and j > 0:
        bp = back[i, j]
        if bp == 0:
            zx[k], zy[k] = x[i - 1], y[j - 1]
            i, j = i - 1, j - 1
        elif bp == 1:
            zx[k], zy[k] = x[i - 1], epsilon
            i -= 1
        else:
            zx[k], zy[k] = epsilon, y[j - 1]
            j -= 1
        k -= 1
    while i > 0:
        zx[k], zy[k] = x[i - 1], epsilon
        i, k = i - 1, k - 1
    while j > 0:
        zx[k], zy[k] = epsilon, y[j - 1]
        j, k = j - 1, k - 1
    return zx[k + 1 :], zy[k + 1 :]


_align_delta = _jit(_align_delta_py)
_warned_no_numba = False


def align_delta(x: np.ndarray, y: np.ndarray, delta: float, p: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Align two sorted float32 time arrays; blanks are ``-inf``."""
    global _warned_no_numba
    if numba is None and not _warned_no_numba:
        warnings.warn("numba not installed: EdiTPP alignment runs in pure Python and is slow.")
        _warned_no_numba = True
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32)
    return _align_delta(x, y, EPS, float(delta), int(p))


def align_batch(
    x0: Sequence[Tensor], x1: Sequence[Tensor], delta: float, T: Optional[float] = None
) -> Tuple[Tensor, Tensor]:
    """Align a batch, pad blanks to the longest alignment, optionally wrap with ``0`` and ``T``.

    The boundary columns go *after* the blank padding (``[0, z..., eps, ..., T]``), as in the
    reference ``DeltaAligner``; the layout matters for reproducing its random draws.
    """
    pairs = [align_delta(a.numpy(), b.numpy(), delta) for a, b in zip(x0, x1)]
    L = max([len(a) for a, _ in pairs], default=0)
    z0 = np.full((len(pairs), L), EPS, dtype=np.float32)
    z1 = np.full((len(pairs), L), EPS, dtype=np.float32)
    for b, (a, c) in enumerate(pairs):
        z0[b, : len(a)] = a
        z1[b, : len(c)] = c
    z0, z1 = torch.from_numpy(z0), torch.from_numpy(z1)
    if T is not None:
        lo = torch.zeros(len(pairs), 1)
        hi = torch.full((len(pairs), 1), float(T))
        z0 = torch.cat([lo, z0, hi], dim=1)
        z1 = torch.cat([lo, z1, hi], dim=1)
    return z0, z1


# --------------------------------------------------------------------------- jagged sequences
def _seq_idx(lens: Tensor) -> Tensor:
    return torch.repeat_interleave(torch.arange(len(lens), device=lens.device), lens)


def _token_pos(lens: Tensor) -> Tensor:
    starts = lens.cumsum(0) - lens
    return torch.arange(int(lens.sum()), device=lens.device) - starts.repeat_interleave(lens)


def _rm_blanks(z: Tensor) -> Tuple[Tensor, Tensor]:
    keep = z != EPS
    return z[keep], keep.sum(1)


def _rm_blanks_idx(z: Tensor) -> Tensor:
    """Index into ``rm_blanks(z)`` of each position's last non-blank (``-1`` if none)."""
    keep = z != EPS
    within = keep.cumsum(-1) - 1
    counts = keep.sum(-1)
    return torch.where(within == -1, within, within + (counts.cumsum(0) - counts)[:, None])


def _split(x: Tensor, lens: Tensor) -> List[Tensor]:
    return list(torch.split(x, lens.tolist()))


def _join(seqs: Sequence[Tensor], device=None) -> Tuple[Tensor, Tensor]:
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long, device=device)
    x = torch.cat(list(seqs)) if len(seqs) else torch.empty(0, device=device)
    return x.to(device=device, dtype=torch.float32), lens


def _wrap(seqs: Sequence[Tensor], T: float) -> List[Tensor]:
    return [torch.cat([s.new_zeros(1), s, s.new_full((1,), T)]).float() for s in seqs]


def _interp_bins(zt: Tensor, z1: Tensor, n_bins: int) -> Tuple[Tensor, Tensor]:
    """Insertion bin of ``z1`` relative to the neighbouring non-blanks of each blank in ``zt``."""
    B, L = zt.shape
    valid = zt != EPS
    idx = torch.arange(L, device=zt.device).expand(B, -1)
    left = torch.cummax(torch.where(valid, idx, -1), dim=1)[0]
    right = torch.cummin(torch.where(valid, idx, L).flip(1), dim=1)[0].flip(1)
    gap = ~valid & (left >= 0) & (right < L)
    lv = torch.gather(zt, 1, left.clamp(min=0))
    rv = torch.gather(zt, 1, right.clamp(max=L - 1))
    pos = (z1 - lv) / (rv - lv).clamp(min=1e-6)
    pos = pos.clamp(0.0, 1.0 - torch.finfo(pos.dtype).eps)
    bins = torch.where(gap, (pos * n_bins).floor().long(), torch.full_like(zt, -1, dtype=torch.long))
    return bins, gap


# ------------------------------------------------------------------------------- kappa schedules
def _kappa(name: str, s: Tensor) -> Tensor:
    if name == "cosine":
        return 1 - torch.cos(0.5 * torch.pi * s) ** 2
    if name == "linear":
        return s
    if name == "cubic":
        return s**3
    raise ValueError(f"Unknown kappa schedule {name!r}")


def _kappa_coef(name: str, s: Tensor) -> Tensor:
    """``kappa'(s) / (1 - kappa(s))``, clamped as in the reference."""
    if name == "cosine":
        r = 0.5 * torch.pi * s
        return torch.pi * torch.sin(r) / torch.cos(r).clamp(min=1e-3)
    if name == "linear":
        return 1 / (1 - s).clamp(min=1e-3)
    if name == "cubic":
        return 3 * s**2 / (1 - s**3).clamp(min=1e-3)
    raise ValueError(f"Unknown kappa schedule {name!r}")


# ---------------------------------------------------------------------------------- the network
class NyquistEmbedding(nn.Module):
    """Sine/cosine embedding of ``t in [0, 1]``; frequencies from 1/8 to Nyquist / (2 phi)."""

    def __init__(self, size: int, expected_rate: int = 100):
        super().__init__()
        k = size // 2
        golden = (1 + np.sqrt(5)) / 2
        freqs = np.geomspace(1 / 8, expected_rate / 2 / (2 * golden), num=k)
        self.register_buffer("scale", torch.tensor(np.repeat(2 * np.pi * freqs, 2), dtype=torch.float32),
                             persistent=False)
        self.register_buffer("bias", torch.tensor(np.tile([0, np.pi / 2], k), dtype=torch.float32),
                             persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        return torch.addcmul(self.bias, self.scale, t[..., None]).sin()


def _mlp(d_in: int, d_out: int, d_hidden: int, n_hidden: int = 1) -> nn.Sequential:
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, d_hidden), nn.SiLU()]
        d = d_hidden
    return nn.Sequential(*layers, nn.Linear(d, d_out))


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _Attention(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads, self.head_dim, self.dropout = n_heads, d // n_heads, dropout
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, h: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        B, S, d = h.shape
        q, k, v = (p(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
                   for p in (self.q_proj, self.k_proj, self.v_proj))
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.head_dim**-0.5,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(o.transpose(1, 2).reshape(B, S, d))


class _SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _LlamaLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.self_attn = _Attention(d, n_heads, dropout)
        self.mlp = _SwiGLU(d, d)
        self.input_layernorm = _RMSNorm(d)
        self.post_attention_layernorm = _RMSNorm(d)

    def forward(self, h: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        h = h + self.self_attn(self.input_layernorm(h), cos, sin, mask)
        return h + self.mlp(self.post_attention_layernorm(h))


class _Llama(nn.Module):
    """Bidirectional Llama trunk equal to ``transformers.LlamaModel`` with intermediate size ``d``."""

    def __init__(self, d: int, n_layers: int, n_heads: int, dropout: float, rope_theta: float = 10000.0):
        super().__init__()
        self.layers = nn.ModuleList(_LlamaLayer(d, n_heads, dropout) for _ in range(n_layers))
        self.norm = _RMSNorm(d)
        hd = d // n_heads
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, h: Tensor, key_mask: Tensor) -> Tensor:
        pos = torch.arange(h.shape[1], device=h.device, dtype=torch.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(h.dtype), emb.sin().to(h.dtype)
        mask = key_mask[:, None, None, :]
        for layer in self.layers:
            h = layer(h, cos, sin, mask)
        return self.norm(h)


class EditRateNet(nn.Module):
    """Rate model ``u_s(.|x_s)``: per-event log-rates and bin logits (``LlamaWithHead``).

    Module names mirror the reference so its ``state_dict`` loads directly.
    """

    def __init__(self, T: float, max_len: int, hidden_size: int = 64, num_layers: int = 2,
                 num_heads: int = 4, num_head_layers: int = 1, n_ins_bins: int = 64,
                 n_sub_bins: int = 64, max_log_lambda: float = 32.0, dropout: float = 0.0):
        super().__init__()
        if n_sub_bins % 2:
            raise ValueError("n_sub_bins must be even.")
        H = hidden_size
        self.T = float(T)
        self.max_seq_len = int(1.5 * max_len)
        self.n_ins_bins, self.n_sub_bins, self.max_log_lambda = n_ins_bins, n_sub_bins, max_log_lambda
        self.model = _Llama(H, num_layers, num_heads, dropout)
        self.head = _mlp(H, 3 + n_ins_bins + n_sub_bins, 4 * H, num_head_layers)
        self.t_emb = nn.Sequential(NyquistEmbedding(H), _mlp(H, H, 4 * H))
        self.embed_tokens = nn.Sequential(NyquistEmbedding(H), _mlp(H, H, 4 * H))
        self.count_emb = nn.Sequential(NyquistEmbedding(H), _mlp(H, H, 4 * H))

    def forward(self, x: Tensor, lens: Tensor, s: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Wrapped jagged batch ``(x, lens)`` at flow time ``s`` (B,) ->
        ``(log_lambda_ins, log_lambda_del, log_lambda_sub, Q_ins_logits, Q_sub_logits)`` per event."""
        tok = self.embed_tokens(x / self.T)
        cond = [self.t_emb(s.to(tok.dtype)), self.count_emb(lens / self.max_seq_len)]
        B, S = len(lens), int(lens.max()) + len(cond)
        seq, pos = _seq_idx(lens), _token_pos(lens) + len(cond)
        h = tok.new_zeros(B, S, tok.shape[-1])
        for i, c in enumerate(cond):
            h[:, i] = c
        h[seq, pos] = tok
        key_mask = torch.arange(S, device=x.device)[None, :] < (lens + len(cond))[:, None]
        out = self.head(self.model(h, key_mask)[seq, pos])
        rates, q_ins, q_sub = out.split([3, self.n_ins_bins, self.n_sub_bins], dim=-1)
        rates = self.max_log_lambda * torch.tanh(rates)
        return rates[:, 0], rates[:, 1], rates[:, 2], q_ins, q_sub


# ------------------------------------------------------------------------------------ the model
class EditTPP(GenerativeTPP):
    """EdiTPP (Lüdke et al., 2026) for unmarked sequences on a fixed window ``[0, T]``.

    Trained unconditionally with the Edit Flows Bregman loss; forecasting and infilling condition
    at sampling time (paper Alg. 1). Defaults are the paper's shared hyperparameters (Table 5).
    Evaluation uses an EMA copy of the rate network, updated on every training ``loss()`` call.

    Args:
        T: window end ``t_max`` (raw data units).
        max_len: longest sequence in the dataset (normalises the length token).
        noise_rate: rate of the homogeneous Poisson noise, per raw time unit.
        delta: maximum substitution distance as a fraction of ``T`` (also the alignment cut-off).
        per_sequence_mean: rescale :meth:`loss` so that dividing its sum by the batch's event count
            (as ``train.py`` does) yields the reference's mean over sequences.
    """

    def __init__(
        self,
        *,
        T: float,
        max_len: int,
        num_event_types: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        num_head_layers: int = 1,
        n_ins_bins: int = 64,
        n_sub_bins: int = 64,
        delta: float = 0.01,
        max_log_lambda: float = 32.0,
        noise_rate: float = 1.0,
        kappa: str = "cosine",
        low_discrepancy: bool = True,
        rate_penalty_weight: float = 1.0,
        num_steps: int = 100,
        sample_batch_size: int = 512,
        dropout: float = 0.0,
        ema_beta: float = 0.9999,
        ema_update_after_step: int = 100,
        ema_power: float = 2 / 3,
        per_sequence_mean: bool = True,
        eval_seed: int = 0,
        time_scale: float = 1.0,
        seed: Optional[int] = 42,
        terminating: bool = False,
        token_roles: Optional[TokenRoles] = None,
    ):
        if num_event_types != 1:
            raise ValueError("EditTPP models unmarked sequences (num_event_types=1).")
        if terminating:
            raise ValueError("EditTPP does not support terminating mode.")
        super().__init__(D=1, seed=seed, terminating=False, time_scale=time_scale, token_roles=token_roles)
        self.T = float(T)
        self.delta = float(delta) * self.T
        self.noise_rate = float(noise_rate)
        self.kappa = kappa
        _kappa(kappa, torch.zeros(1))
        self.low_discrepancy = low_discrepancy
        self.rate_penalty_weight = rate_penalty_weight
        self.num_steps = num_steps
        self.sample_batch_size = sample_batch_size
        self.per_sequence_mean = per_sequence_mean
        self.eval_seed = eval_seed
        self.net = EditRateNet(self.T, max_len, hidden_size, num_layers, num_heads, num_head_layers,
                               n_ins_bins, n_sub_bins, max_log_lambda, dropout)
        self.ema_net = copy.deepcopy(self.net).requires_grad_(False)
        self.ema_beta, self.ema_update_after_step, self.ema_power = ema_beta, ema_update_after_step, ema_power
        self.register_buffer("ema_step", torch.tensor(0, dtype=torch.long))
        self._train_gen = torch.Generator().manual_seed(0 if seed is None else seed)

    # ------------------------------------------------------------------ EMA (ema_pytorch semantics)
    @torch.no_grad()
    def update_ema(self) -> None:
        """One EMA step: copy for the first ``update_after_step`` steps, then lerp with warm-up decay."""
        step = int(self.ema_step)
        self.ema_step += 1
        src, dst = list(self.net.parameters()), list(self.ema_net.parameters())
        if step <= self.ema_update_after_step:
            torch._foreach_copy_(dst, src)
            return
        epoch = step + 1 - self.ema_update_after_step - 1
        decay = 0.0 if epoch <= 0 else min(1 - (1 + epoch) ** -self.ema_power, self.ema_beta)
        torch._foreach_lerp_(dst, src, 1.0 - decay)

    def _eval_net(self) -> EditRateNet:
        return self.ema_net if self.ema_beta > 0 else self.net

    # ------------------------------------------------------------------------------------ noise
    def sample_noise(self, n: int, gen: torch.Generator) -> List[Tensor]:
        """Homogeneous Poisson sequences on ``[0, T]`` (reference ``PoissonPointProcess``)."""
        t = torch.empty((n, int(100 * self.noise_rate * self.T)), device=gen.device)
        t = t.exponential_(self.noise_rate, generator=gen).cumsum(dim=1)
        keep = t < self.T
        return list(torch.split(t[keep], keep.sum(1).tolist()))

    # ------------------------------------------------------------------------------------ loss
    def _times(self, ts: BatchedMVEventData) -> List[Tensor]:
        tp, n = ts.time_points.detach().cpu(), ts.real_counts.cpu().tolist()
        seqs = [torch.sort(tp[b, : n[b]].float()).values for b in range(len(n))]
        if any(len(s) and (s[0] < 0 or s[-1] > self.T) for s in seqs):
            raise ValueError(f"EditTPP expects event times in [0, T={self.T:g}].")
        return seqs

    def aligned_pair(self, x1: Sequence[Tensor], gen: torch.Generator) -> Tuple[Tensor, Tensor]:
        """Draw noise for each data sequence and align both (independent coupling), wrapped."""
        x0 = self.sample_noise(len(x1), gen)
        return align_batch([s.cpu() for s in x0], [s.cpu() for s in x1], self.delta, self.T)

    def bregman_loss(self, z0: Tensor, z1: Tensor, gen: torch.Generator,
                     net: Optional[EditRateNet] = None) -> Tensor:
        """Per-sequence Edit Flows loss (paper Eq. 14) for aligned, wrapped ``z0``/``z1`` (B, L)."""
        net = self.net if net is None else net
        B = z0.shape[0]
        if self.low_discrepancy:
            offset = torch.rand((), generator=gen, device=gen.device)
            s = torch.remainder(torch.arange(B, device=gen.device) / B + offset, 1)
        else:
            s = torch.rand(B, generator=gen, device=gen.device)
        take_z1 = torch.rand(z1.shape, generator=gen, device=gen.device) <= _kappa(self.kappa, s)[:, None]
        dev = self.time_scale.device
        s, z1 = s.to(dev), z1.to(dev)
        zt = torch.where(take_z1.to(dev), z1, z0.to(dev))

        x, lens = _rm_blanks(zt)
        l_ins, l_del, l_sub, q_ins, q_sub = net(x, lens, s)
        seq, tpos = _seq_idx(lens), _token_pos(lens)
        not_last = tpos != (lens - 1)[seq]
        not_pad = (tpos != 0) & not_last
        rate = l_ins.exp() * not_last + (l_del.exp() + l_sub.exp()) * not_pad
        penalty = torch.zeros(B, device=dev, dtype=rate.dtype).index_add_(0, seq, rate)

        # One target edit per aligned position where z_s differs from z_1 (Eq. 16).
        z1_eps, zt_eps = z1 == EPS, zt == EPS
        idx = _rm_blanks_idx(zt)
        g = idx.clamp(min=0)
        term_del = z1_eps * l_del[g]
        ins_bins, gap = _interp_bins(zt, z1, net.n_ins_bins)
        term_ins = (zt_eps & gap) * (l_ins[g] + F.log_softmax(q_ins, -1)[g, ins_bins])
        both = ~(z1_eps | zt_eps)
        sub_bins = torch.where(
            both,
            ((z1 - (zt - self.delta)) / (2 * self.delta) * net.n_sub_bins).floor()
            .clamp(0, net.n_sub_bins - 1).long(),
            0,
        )
        term_sub = both * (l_sub[g] + F.log_softmax(q_sub, -1)[g, sub_bins])
        active = (idx != -1) & (z1 != zt)
        log_rates = (active * (term_del + term_ins + term_sub)).sum(-1)
        return self.rate_penalty_weight * penalty - _kappa_coef(self.kappa, s) * log_rates

    def _generative_loss(self, ts: BatchedMVEventData) -> Tensor:
        """Per-sequence training loss ``(B,)``; EMA-evaluated with a fixed seed in eval mode."""
        training = self.training and torch.is_grad_enabled()
        if training:
            self.update_ema()
            gen, net = self._train_gen, self.net
        else:
            gen, net = torch.Generator().manual_seed(self.eval_seed), self._eval_net()
        x1 = self._times(ts)
        z0, z1 = self.aligned_pair(x1, gen)
        out = self.bregman_loss(z0, z1, gen, net)
        if self.per_sequence_mean:
            out = out * (sum(len(s) for s in x1) / max(len(x1), 1))
        return out

    # ---------------------------------------------------------------------------------- sampling
    def _euler_step(self, net: EditRateNet, x: Tensor, lens: Tensor, s: Tensor, h: float,
                    gen: torch.Generator, protect: Optional[Tensor] = None):
        """One Euler step of the edit CTMC: draw edits from ``h * rate`` and apply them in parallel."""
        l_ins, l_del, l_sub, q_ins, q_sub = net(x, lens, s.expand(len(lens)))

        def fire(p):
            return torch.rand(p.shape, dtype=p.dtype, device=p.device, generator=gen) < p

        p_ins, p_del, p_sub = h * l_ins.exp(), h * l_del.exp(), h * l_sub.exp()
        op_ins, op_del, op_sub = fire(p_ins), fire(p_del), fire(p_sub)
        overlap = op_sub & op_del
        prefer_sub = fire(p_sub / (p_sub + p_del).clamp(min=1e-8))
        op_sub = op_sub & ~(overlap & ~prefer_sub)
        op_del = op_del & ~(overlap & prefer_sub)
        tok_ins = torch.multinomial(torch.softmax(q_ins, -1), 1, generator=gen)[:, 0]
        tok_sub = torch.multinomial(torch.softmax(q_sub, -1), 1, generator=gen)[:, 0]
        return self.apply_edits(x, lens, op_ins, op_del, op_sub, tok_ins, tok_sub,
                                q_ins.shape[-1], q_sub.shape[-1], gen, protect)

    def apply_edits(self, x: Tensor, lens: Tensor, op_ins: Tensor, op_del: Tensor, op_sub: Tensor,
                    tok_ins: Tensor, tok_sub: Tensor, nb_ins: int, nb_sub: int, gen: torch.Generator,
                    protect: Optional[Tensor] = None):
        """Apply per-event edits to a wrapped jagged batch (reference ``Operations.apply``).

        ``op_*`` flag the edit at each event, ``tok_*`` its bin; insertion ``i`` goes between events
        ``i`` and ``i+1``. Returns the edited ``(x, lens)`` and the ``(ins, del, sub)`` counts.
        """
        dev = x.device
        op_ins, op_del, op_sub = op_ins.clone(), op_del.clone(), op_sub.clone()
        # Boundary events are never deleted or moved; nothing is inserted after T.
        last = lens.cumsum(0) - 1
        first = last - lens + 1
        op_ins[last] = False
        op_del[first] = op_del[last] = False
        op_sub[first] = op_sub[last] = False
        if protect is not None:
            op_del[protect] = False
            op_sub[protect] = False
        counts = (int(op_ins.sum()), int(op_del.sum()), int(op_sub.sum()))

        n, n_ins = len(x), counts[0]
        u_sub = torch.rand(n, device=dev, dtype=x.dtype, generator=gen)
        moved = torch.lerp(x - self.delta, x + self.delta, (tok_sub + u_sub) / nb_sub)
        lo, hi = torch.tensor(0.0, device=dev), torch.tensor(self.T, device=dev)
        moved = moved.clamp(min=torch.nextafter(lo, hi), max=torch.nextafter(hi, lo))
        x_sub = torch.where(op_sub, moved, x)

        # Insertions interpolate between the pre-substitution neighbours.
        base = torch.argwhere(op_ins)[:, 0]
        is_new = torch.zeros(n + n_ins, device=dev, dtype=torch.bool)
        is_new[base + torch.arange(1, n_ins + 1, device=dev)] = True
        y = x.new_empty(n + n_ins)
        y[~is_new] = x_sub
        u_ins = torch.rand(n_ins, device=dev, dtype=x.dtype, generator=gen)
        y[is_new] = torch.lerp(x[base], x[base + 1], (tok_ins[op_ins] + u_ins) / nb_ins)
        drop = torch.zeros(n + n_ins, device=dev, dtype=torch.bool)
        drop[~is_new] = op_del
        seq = torch.empty(n + n_ins, device=dev, dtype=torch.long)
        seq[~is_new] = _seq_idx(lens)
        seq[is_new] = _seq_idx(lens)[op_ins]
        y, seq = y[~drop], seq[~drop]
        lens = torch.zeros_like(lens).index_add_(0, seq, torch.ones_like(seq))

        # Substitutions can reorder events: sort within each sequence.
        order = torch.argsort(y, stable=True)
        order = order[torch.argsort(seq[order], stable=True)]
        return y[order], lens, counts

    def _device_gen(self, rng) -> torch.Generator:
        if isinstance(rng, torch.Generator):
            return rng
        dev = self.time_scale.device
        seed = int(rng) if rng is not None else int(torch.randint(2**62, (1,)))
        return torch.Generator(dev).manual_seed(seed)

    @torch.no_grad()
    def _generate_batch(self, n: int, num_steps: int, gen: torch.Generator):
        net, dev = self._eval_net(), self.time_scale.device
        x, lens = _join(_wrap(self.sample_noise(n, gen), self.T), dev)
        h, ops = 1.0 / num_steps, np.zeros(3, dtype=np.int64)
        for s in torch.linspace(0.0, 1.0, num_steps + 1, device=dev)[:-1]:
            x, lens, c = self._euler_step(net, x, lens, s, h, gen)
            ops += c
        return [q[1:-1] for q in _split(x, lens)], ops

    @torch.no_grad()
    def generate(self, n: int, num_steps: Optional[int] = None, rng=None,
                 return_ops: bool = False):
        """Draw ``n`` unconditional sequences on ``[0, T]`` (CTMC from noise, Euler steps).

        With ``return_ops`` also returns the total ``(ins, del, sub)`` edits applied (Table 13).
        """
        gen, steps = self._device_gen(rng), num_steps or self.num_steps
        out, ops = [], np.zeros(3, dtype=np.int64)
        for start in range(0, n, self.sample_batch_size):
            seqs, c = self._generate_batch(min(self.sample_batch_size, n - start), steps, gen)
            out += [q.cpu() for q in seqs]
            ops += c
        return (out, ops) if return_ops else out

    @torch.no_grad()
    def conditional_generate(self, observed: Sequence[Tensor], a, b=None,
                             num_steps: Optional[int] = None, rng=None, return_ops: bool = False):
        """Generate the events in ``[a, b)`` given the events of ``observed`` outside it (Alg. 1).

        ``a``/``b`` are scalars or per-sequence tensors; ``b=None`` forecasts up to ``T``. The
        observed part follows a fresh draw of the noisy interpolation between its aligned noise and
        data at every step, while the free part evolves under the learned rates.
        """
        net, dev = self._eval_net(), self.time_scale.device
        gen, steps = self._device_gen(rng), num_steps or self.num_steps
        B = len(observed)
        a = torch.as_tensor(a, dtype=torch.float32).expand(B).to(dev)
        b = torch.full((B,), math.inf, device=dev) if b is None else torch.as_tensor(
            b, dtype=torch.float32).expand(B).to(dev)

        def outside(seqs):
            return [q[(q < a[i]) | (q >= b[i])] for i, q in enumerate(seqs)]

        noise = self.sample_noise(B, gen)
        x, lens = _join(_wrap(noise, self.T), dev)
        cond = outside([q.to(dev).float() for q in observed])
        zc0, zc1 = align_batch([q.cpu() for q in outside([q.to(dev) for q in noise])],
                               [q.cpu() for q in cond], self.delta)
        zc0, zc1 = zc0.to(dev), zc1.to(dev)
        h, ops = 1.0 / steps, np.zeros(3, dtype=np.int64)
        for s in torch.linspace(0.0, 1.0, steps + 1, device=dev)[:-1]:
            seq = _seq_idx(lens)
            protect = (x < a[seq]) | (x >= b[seq])
            x, lens, c = self._euler_step(net, x, lens, s, h, gen, protect)
            ops += c
            take = torch.rand(zc1.shape, device=dev, generator=gen) <= _kappa(self.kappa, s + h)
            xc, lc = _rm_blanks(torch.where(take, zc1, zc0))
            merged = []
            for i, (q, qc) in enumerate(zip(_split(x, lens), _split(xc, lc))):
                inner = q[1:-1]
                free = inner[(inner >= a[i]) & (inner < b[i])]
                merged.append(torch.cat([q[:1], torch.sort(torch.cat([free, qc])).values, q[-1:]]))
            x, lens = _join(merged, dev)
        out = [q[1:-1] for q in _split(x, lens)]
        out = [q[(q >= a[i]) & (q < b[i])].cpu() for i, q in enumerate(out)]
        return (out, ops) if return_ops else out

    def forecast(self, histories: Sequence[Tensor], t_start, num_steps: Optional[int] = None,
                 rng=None) -> List[Tensor]:
        """Forecast ``[t_start, T]`` from the events before ``t_start`` (one draw per sequence)."""
        return self.conditional_generate(histories, t_start, None, num_steps, rng)

    def _history_mode(self) -> str:
        return "optional"

    def _draw_events(self, history: Optional[MVEventData], start: Optional[float], rng) -> Tuple[Tensor, float]:
        """Unconditional: a sequence on ``[0, T]``. Forecasting: the events in ``[start, T]`` given the
        events of ``history`` before ``start``."""
        if history is None:
            return self.generate(1, rng=rng)[0], self.T
        hist = history.time_points[history.time_points < start]
        return self.forecast([hist], start, rng=rng)[0], self.T

    @torch.no_grad()
    def infill(self, ts: MVEventData, t1, t2, num_steps: Optional[int] = None, rng=None) -> Tensor:
        """Generate the events in ``[t1, t2)`` given the events of ``ts`` on both sides."""
        return self.conditional_generate([ts.time_points], float(t1), float(t2), num_steps, rng)[0]
