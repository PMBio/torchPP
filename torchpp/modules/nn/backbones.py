"""Linear-cost sequence backbones on ``(B, L, d)`` embeddings with a padding mask.

Two backbones, each causal or bidirectional:

* :class:`MambaBackbone` stacks selective state-space layers (Mamba; Gu & Dao, 2023) in pure
  PyTorch. The scan is a chunked log-step parallel scan; :func:`selective_scan_reference` is the
  sequential recurrence it is tested against. ``delta_mode="time"`` makes the step size the
  inter-event time, as in the Mamba Hawkes Process (Dai et al., 2024).
* :class:`LocalAttentionBackbone` stacks transformer layers whose attention is restricted to a
  window of ``w`` positions. Memory is ``O(L w)`` (blocked computation, no ``L x L`` mask).

Both take ``x`` of shape ``(B, L, d)`` and a boolean ``mask`` of shape ``(B, L)`` (``True`` = real
position, padding trailing) and return ``(B, L, d)`` with zeros at padding. A causal backbone's
output at ``l`` depends only on the inputs at positions ``<= l``. A bidirectional one runs a second
pass on the sequence reversed within its true length, so padding never enters the reversed scan.

Times are in the model's internal (scaled) unit. The backbones are generic and are used by
:mod:`torchpp.modules.nn.sequence_encoders` for causal TPP encoders and can be used by generative
models as a bidirectional point-set encoder.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


# ---------------------------------------------------------------------------
# Padding-aware reversal
# ---------------------------------------------------------------------------


def flip_padded(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Reverse each sequence within its true length; padding stays at the end.

    Args:
        x: ``(B, L, ...)``.
        mask: ``(B, L)`` bool, trailing padding.

    Returns:
        ``(B, L, ...)`` with ``out[b, l] = x[b, n_b - 1 - l]`` for ``l < n_b`` and ``out[b, l] = x[b, l]`` otherwise.
    """
    B, L = mask.shape
    n = mask.sum(dim=1, keepdim=True)  # (B, 1)
    pos = torch.arange(L, device=mask.device).unsqueeze(0)  # (1, L)
    idx = torch.where(pos < n, n - 1 - pos, pos)  # (B, L)
    return x.gather(1, idx.view(B, L, *([1] * (x.dim() - 2))).expand_as(x))


# ---------------------------------------------------------------------------
# Selective scan
# ---------------------------------------------------------------------------


def _discretise(u, delta, A, B, zoh: bool):
    """``dA = exp(delta A)`` and the input term ``dBu``, both ``(b, l, d, N)``."""
    dA = torch.exp(delta.unsqueeze(-1) * A)  # (b, l, d, N)
    if zoh:
        bbar = torch.expm1(delta.unsqueeze(-1) * A) / A * B.unsqueeze(2)  # (ΔA)^-1 (exp(ΔA) - I) Δ B
    else:
        bbar = delta.unsqueeze(-1) * B.unsqueeze(2)
    return dA, bbar * u.unsqueeze(-1)


def selective_scan_reference(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    *,
    zoh: bool = True,
) -> torch.Tensor:
    """Sequential selective state-space recurrence ``h_l = exp(delta_l A) h_{l-1} + Bbar_l u_l``, ``y_l = C_l h_l + D u_l``.

    Args:
        u: ``(b, L, d)`` input.
        delta: ``(b, L, d)`` step sizes (``>= 0``; zero leaves the state unchanged and adds no input).
        A: ``(d, N)`` state matrix (diagonal, negative).
        B, C: ``(b, L, N)`` input and output projections.
        D: ``(d,)`` skip weights or ``None``.
        zoh: Zero-order-hold input term ``(exp(delta A) - 1) / A * B``; otherwise ``delta * B``.

    Returns:
        ``(b, L, d)``.
    """
    b, L, d = u.shape
    dA, dBu = _discretise(u, delta, A, B, zoh)
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for l in range(L):
        h = dA[:, l] * h + dBu[:, l]
        ys.append((h * C[:, l].unsqueeze(1)).sum(-1))
    y = torch.stack(ys, dim=1) if ys else u.new_zeros(b, 0, d)
    return y if D is None else y + u * D


def linear_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """States of ``h_l = a_l h_{l-1} + b_l`` from ``h_{-1} = h0`` by a log-step scan.

    ``a, b``: ``(batch, n, *state)``, ``h0``: ``(batch, *state)``; real or complex. Returns ``(batch, n, *state)``.
    """
    b = torch.cat([a[:, :1] * h0.unsqueeze(1) + b[:, :1], b[:, 1:]], dim=1)
    n = a.shape[1]
    k = 1
    while k < n:
        b = torch.cat([b[:, :k], a[:, k:] * b[:, :-k] + b[:, k:]], dim=1)
        a = torch.cat([a[:, :k], a[:, k:] * a[:, :-k]], dim=1)
        k *= 2
    return b


def _scan_chunk(u, delta, A, B, C, h, zoh):
    """One chunk of the parallel scan: ``(y, last state)``."""
    dA, dBu = _discretise(u, delta, A, B, zoh)
    hs = linear_scan(dA, dBu, h)  # (b, n, d, N)
    return (hs * C.unsqueeze(2)).sum(-1), hs[:, -1]


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    *,
    zoh: bool = True,
    chunk: int = 256,
    checkpoint: bool = True,
) -> torch.Tensor:
    """Selective scan equal to :func:`selective_scan_reference`, computed by a chunked parallel scan.

    Each chunk of ``chunk`` positions is scanned with a log-step associative scan (every product of
    decays is in ``[0, 1]``, so there is no overflow) and the last state is carried to the next chunk.
    Without gradients the working memory is ``O(b * chunk * d * N)``. With gradients, each chunk creates
    about ``2 log2(chunk) + 4`` tensors of that size; with ``checkpoint=True`` (default) they are freed after the
    forward pass of the chunk and recomputed in the backward pass, so only the chunk inputs and the carried
    states are kept. Measured on a laptop CPU (2 layers, d_model 32, d_state 16, batch 4, L = 4096, forward plus
    backward, one process): peak RSS 3.76 GB without and 1.31 GB with checkpointing, at equal wall time. Arguments and result as in
    :func:`selective_scan_reference`.
    """
    b, L, d = u.shape
    h = u.new_zeros(b, d, A.shape[1])
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (u, delta, A, B, C))
    ys = []
    for s in range(0, L, chunk):
        sl = slice(s, min(s + chunk, L))
        args = (u[:, sl], delta[:, sl], A, B[:, sl], C[:, sl], h)
        if checkpoint and needs_grad:
            y, h = torch.utils.checkpoint.checkpoint(_scan_chunk, *args, zoh, use_reentrant=False)
        else:
            y, h = _scan_chunk(*args, zoh)
        ys.append(y)
    y = torch.cat(ys, dim=1) if ys else u.new_zeros(b, 0, d)
    return y if D is None else y + u * D


# ---------------------------------------------------------------------------
# Mamba
# ---------------------------------------------------------------------------

_DELTA_MODES = ("selective", "time", "time_selective")


class MambaBlock(nn.Module):
    """One Mamba mixer: in-projection, causal depthwise convolution, selective scan, gate, out-projection.

    Args:
        d_model: Width of the input and output.
        d_state: State size ``N`` per channel.
        d_conv: Kernel size of the causal depthwise convolution.
        expand: The inner width is ``expand * d_model``.
        delta_mode: Where the step size comes from. ``"selective"``: ``softplus(Linear(x))`` (Mamba).
            ``"time"``: the inter-event time ``dt`` itself, shared over channels (Mamba Hawkes Process);
            channels differ through ``A``. ``"time_selective"``: ``dt * softplus(Linear(x))``, starting at
            ``dt`` (adaptive step scaling in the spirit of A-MHP).
        zoh: Zero-order-hold discretisation of the input term (as in the Mamba Hawkes Process); otherwise ``delta * B``.
        delta_floor: Only for the time-aware modes. ``"learned"`` adds ``softplus(c)`` with a learned per-channel
            ``c`` (initially 0.05) to the step size, so that events with equal times (``dt = 0``, e.g. the codes
            of one EHR visit) still enter the state. ``"none"`` uses the step size as is (the Mamba Hawkes Process
            paper): a zero step neither decays the state nor adds input, so such an event reaches later positions
            only through the convolution (``d_conv - 1`` positions per layer).
        chunk: Chunk length of the parallel scan.
        sequential: Use the sequential reference scan (testing).
        checkpoint_scan: Recompute each chunk of the parallel scan in the backward pass when gradients are
            needed (``torch.utils.checkpoint``), see :func:`selective_scan`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        delta_mode: str = "selective",
        zoh: bool = True,
        delta_floor: str = "learned",
        chunk: int = 256,
        sequential: bool = False,
        checkpoint_scan: bool = True,
    ) -> None:
        super().__init__()
        if delta_mode not in _DELTA_MODES:
            raise ValueError(f"delta_mode must be one of {_DELTA_MODES}, got '{delta_mode}'.")
        if delta_floor not in ("learned", "none"):
            raise ValueError(f"delta_floor must be 'learned' or 'none', got '{delta_floor}'.")
        self.delta_mode, self.zoh, self.chunk, self.sequential = delta_mode, bool(zoh), int(chunk), bool(sequential)
        self.checkpoint_scan = bool(checkpoint_scan)
        self.delta_floor = delta_floor if delta_mode != "selective" else "none"
        self.d_inner, self.d_state, self.d_conv = expand * d_model, d_state, d_conv
        d_in, N = self.d_inner, d_state
        self.in_proj = nn.Linear(d_model, 2 * d_in, bias=False)
        self.conv = nn.Conv1d(d_in, d_in, d_conv, groups=d_in, padding=d_conv - 1)
        self.dt_rank = math.ceil(d_model / 16)
        self.uses_selective_delta = delta_mode != "time"
        self.x_proj = nn.Linear(d_in, (self.dt_rank if self.uses_selective_delta else 0) + 2 * N, bias=False)
        if self.uses_selective_delta:
            self.dt_proj = nn.Linear(self.dt_rank, d_in)
            if delta_mode == "selective":
                dt0 = torch.exp(torch.rand(d_in) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
                bias0 = dt0 + torch.log(-torch.expm1(-dt0))  # inverse softplus
            else:  # softplus(bias) = 1 and a small weight: the step starts at dt
                nn.init.normal_(self.dt_proj.weight, std=0.01)
                bias0 = torch.full((d_in,), math.log(math.e - 1.0))
            with torch.no_grad():
                self.dt_proj.bias.copy_(bias0)
        if self.delta_floor == "learned":
            self.floor_raw = nn.Parameter(torch.full((d_in,), math.log(math.expm1(0.05))))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1, dtype=torch.float32)).repeat(d_in, 1))
        self.D = nn.Parameter(torch.ones(d_in))
        self.out_proj = nn.Linear(d_in, d_model, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, dt: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``x`` ``(B, L, d_model)``, ``mask`` ``(B, L)`` bool, ``dt`` ``(B, L)`` inter-event times (modes with time); returns ``(B, L, d_model)``."""
        B, L, _ = x.shape
        m = mask.unsqueeze(-1).to(x.dtype)
        xz = self.in_proj(x)
        xi, z = xz.chunk(2, dim=-1)
        xi = (xi * m).transpose(1, 2)  # (B, d_in, L)
        xi = F.silu(self.conv(xi)[..., :L]).transpose(1, 2) * m  # (B, L, d_in)
        proj = self.x_proj(xi)
        N = self.d_state
        if self.uses_selective_delta:
            low, Bm, Cm = proj.split([self.dt_rank, N, N], dim=-1)
            sel = F.softplus(self.dt_proj(low))  # (B, L, d_in)
        else:
            Bm, Cm = proj.split([N, N], dim=-1)
        if self.delta_mode == "selective":
            delta = sel
        else:
            if dt is None:
                raise ValueError(f"delta_mode '{self.delta_mode}' needs the inter-event times dt.")
            dt = dt.to(x.dtype).unsqueeze(-1)
            delta = dt if self.delta_mode == "time" else dt * sel
            delta = delta.expand(B, L, self.d_inner)
            if self.delta_floor == "learned":
                delta = delta + F.softplus(self.floor_raw.to(x.dtype))
        delta = delta * m  # padding: state unchanged, no input
        A = -torch.exp(self.A_log.to(x.dtype))
        scan = selective_scan_reference if self.sequential else selective_scan
        kw = {} if self.sequential else dict(chunk=self.chunk, checkpoint=self.checkpoint_scan)
        y = scan(xi, delta, A, Bm, Cm, self.D.to(x.dtype), zoh=self.zoh, **kw)
        return self.out_proj(y * F.silu(z)) * m


class _MambaLayer(nn.Module):
    """Pre-norm residual Mamba layer, optionally bidirectional."""

    def __init__(self, d_model, *, bidirectional, combine, share_weights, dropout, **block_kw) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd = MambaBlock(d_model, **block_kw)
        self.bidirectional = bidirectional
        self.combine = combine
        if bidirectional:
            self.bwd = self.fwd if share_weights else MambaBlock(d_model, **block_kw)
            if combine == "concat":
                self.merge = nn.Linear(2 * d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, dt, dt_next):
        h = self.norm(x)
        y = self.fwd(h, mask, dt)
        if self.bidirectional:
            yb = flip_padded(self.bwd(flip_padded(h, mask), mask, None if dt_next is None else flip_padded(dt_next, mask)), mask)
            y = y + yb if self.combine == "sum" else self.merge(torch.cat([y, yb], dim=-1))
        return x + self.drop(y)


class MambaBackbone(nn.Module):
    """Stack of selective state-space layers on ``(B, L, d_model)`` with a padding mask.

    Causal by default (output ``l`` depends on positions ``<= l``). With ``bidirectional=True`` every
    layer adds a scan over the sequence reversed within its true length (Vision Mamba / Bi-Mamba).

    Args:
        d_model: Width.
        n_layers: Number of layers.
        d_state, d_conv, expand, delta_mode, zoh, delta_floor, chunk, sequential, checkpoint_scan: See :class:`MambaBlock`.
        bidirectional: Add the reversed pass in every layer.
        combine: ``"sum"`` or ``"concat"`` (concatenate and project) the two directions.
        share_weights: The reversed pass shares the forward pass's weights. With ``combine="sum"``
            the backbone is then exactly equivariant to reversing the input sequence.
        dropout: Dropout on each layer's residual branch.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int = 2,
        *,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        delta_mode: str = "selective",
        zoh: bool = True,
        delta_floor: str = "learned",
        chunk: int = 256,
        sequential: bool = False,
        checkpoint_scan: bool = True,
        bidirectional: bool = False,
        combine: str = "sum",
        share_weights: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if combine not in ("sum", "concat"):
            raise ValueError(f"combine must be 'sum' or 'concat', got '{combine}'.")
        self.d_model, self.bidirectional, self.delta_mode = d_model, bool(bidirectional), delta_mode
        self.layers = nn.ModuleList(
            _MambaLayer(
                d_model, bidirectional=self.bidirectional, combine=combine, share_weights=share_weights, dropout=dropout,
                d_state=d_state, d_conv=d_conv, expand=expand, delta_mode=delta_mode, zoh=zoh, delta_floor=delta_floor,
                chunk=chunk, sequential=sequential, checkpoint_scan=checkpoint_scan,
            )
            for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, dt: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode ``x`` ``(B, L, d_model)``.

        Args:
            x: Embeddings.
            mask: ``(B, L)`` bool, ``True`` at real positions (trailing padding).
            dt: ``(B, L)`` time since the previous event in internal units, required by the time-aware
                ``delta_mode`` values. The reversed pass uses the time to the next event.

        Returns:
            ``(B, L, d_model)``, zero at padding.
        """
        m = mask.unsqueeze(-1).to(x.dtype)
        x = x * m
        dt_next = None
        if dt is not None:
            dt = dt * mask
            nxt = torch.cat([dt[:, 1:], torch.zeros_like(dt[:, :1])], dim=1)
            dt_next = nxt * mask
        for layer in self.layers:
            x = layer(x, mask, dt, dt_next)
        return self.norm(x) * m


# ---------------------------------------------------------------------------
# Local attention
# ---------------------------------------------------------------------------


def local_attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_mask: torch.Tensor, window: int, bidirectional: bool
) -> torch.Tensor:
    """Attention with an explicit ``L x L`` band mask: key ``j`` is visible to query ``l`` iff ``-w <= j - l <= 0`` (or ``<= w``).

    ``q, k, v``: ``(B, H, L, dh)``; ``key_mask``: ``(B, L)`` bool. Rows without a visible key give zeros.
    """
    L = q.shape[2]
    rel = torch.arange(L, device=q.device).view(1, L) - torch.arange(L, device=q.device).view(L, 1)  # j - l
    band = (rel >= -window) & (rel <= (window if bidirectional else 0))
    allowed = band.view(1, 1, L, L) & key_mask.view(key_mask.shape[0], 1, 1, L)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    att = torch.nan_to_num(att.masked_fill(~allowed, float("-inf")).softmax(-1), nan=0.0)
    return att @ v


def local_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor,
    window: int,
    bidirectional: bool,
    *,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Windowed attention computed blockwise, equal to :func:`local_attention_reference`.

    The sequence is cut into blocks of ``window`` positions; the queries of a block attend to the
    keys of the previous, the same and (bidirectional) the next block, with the exact band mask
    applied inside. Scores have shape ``(B, H, L / w, w, 2w or 3w)``: memory ``O(L w)``.

    Args:
        q, k, v: ``(B, H, L, dh)``.
        key_mask: ``(B, L)`` bool, ``True`` at real keys.
        window: ``w``; key ``j`` is visible to query ``l`` for ``-w <= j - l <= 0`` (causal) or ``<= w``.
        bidirectional: Window on both sides.
        dropout_p: Dropout on the attention weights.

    Returns:
        ``(B, H, L, dh)``; zeros where no key is visible.
    """
    Bsz, H, L, dh = q.shape
    w = int(window)
    if w < 1:
        raise ValueError(f"window must be at least 1, got {window}.")
    nb = -(-L // w)
    Lp = nb * w
    pad = Lp - L

    def blocks(x):  # (B, H, L, dh) -> (B, H, nb, w, dh)
        return F.pad(x, (0, 0, 0, pad)).view(Bsz, H, nb, w, dh)

    def neighbours(x):  # (B, H, nb, w, ...) -> (B, H, nb, 2w or 3w, ...)
        zero = torch.zeros_like(x[:, :, :1])
        prev = torch.cat([zero, x[:, :, :-1]], dim=2)
        parts = [prev, x]
        if bidirectional:
            parts.append(torch.cat([x[:, :, 1:], zero], dim=2))
        return torch.cat(parts, dim=3)

    qb, kb, vb = blocks(q), neighbours(blocks(k)), neighbours(blocks(v))
    km = F.pad(key_mask, (0, pad), value=False).view(Bsz, 1, nb, w, 1)
    km = neighbours(km.expand(Bsz, H, nb, w, 1)).squeeze(-1)  # (B, H, nb, K) bool; zero-padding is False
    K = kb.shape[3]
    rel = torch.arange(K, device=q.device).view(1, K) - w - torch.arange(w, device=q.device).view(w, 1)  # j - l
    band = (rel >= -w) & (rel <= (w if bidirectional else 0))  # (w, K)
    allowed = band.view(1, 1, 1, w, K) & km.unsqueeze(3)
    att = torch.einsum("bhnqd,bhnkd->bhnqk", qb, kb) / math.sqrt(dh)
    att = torch.nan_to_num(att.masked_fill(~allowed, float("-inf")).softmax(-1), nan=0.0)
    if dropout_p > 0.0:
        att = F.dropout(att, dropout_p)
    out = torch.einsum("bhnqk,bhnkd->bhnqd", att, vb)
    return out.reshape(Bsz, H, Lp, dh)[:, :, :L]


class LocalSelfAttention(nn.Module):
    """Multi-head windowed self-attention (see :func:`local_attention`)."""

    def __init__(self, d_model: int, n_heads: int, window: int, bidirectional: bool, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.n_heads, self.window, self.bidirectional, self.dropout = n_heads, window, bidirectional, dropout

    def forward(self, x: torch.Tensor, mask: torch.Tensor, *, reference: bool = False) -> torch.Tensor:
        B, L, C = x.shape
        q, k, v = (t.view(B, L, self.n_heads, C // self.n_heads).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        if reference:
            y = local_attention_reference(q, k, v, mask, self.window, self.bidirectional)
        else:
            y = local_attention(q, k, v, mask, self.window, self.bidirectional, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, L, C))


class _LocalBlock(nn.Module):
    def __init__(self, d_model, n_heads, window, bidirectional, dropout) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = LocalSelfAttention(d_model, n_heads, window, bidirectional, dropout)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, reference=False):
        x = x + self.drop(self.attn(self.ln1(x), mask, reference=reference))
        return x + self.drop(self.mlp(self.ln2(x)))


class LocalAttentionBackbone(nn.Module):
    """Stack of pre-norm transformer layers with sliding-window attention on ``(B, L, d_model)``.

    Position ``l`` attends to ``[l - window, l]`` (causal) or ``[l - window, l + window]``
    (``bidirectional=True``), restricted to real positions. The receptive field grows with depth.
    The backbone adds no position information; the caller puts it into ``x`` (for example a time embedding).

    Args:
        d_model: Width.
        n_layers: Number of layers.
        n_heads: Attention heads (divide ``d_model``).
        window: Window ``w``.
        bidirectional: Window on both sides.
        dropout: Dropout on attention weights and residual branches.
    """

    def __init__(
        self, d_model: int, n_layers: int = 2, n_heads: int = 4, *, window: int = 16, bidirectional: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model, self.window, self.bidirectional = d_model, window, bool(bidirectional)
        self.layers = nn.ModuleList(
            _LocalBlock(d_model, n_heads, window, self.bidirectional, dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, *, reference: bool = False) -> torch.Tensor:
        """Encode ``x`` ``(B, L, d_model)`` with ``mask`` ``(B, L)`` bool; returns ``(B, L, d_model)``, zero at padding.

        ``reference=True`` uses the full ``L x L`` band mask (testing).
        """
        m = mask.unsqueeze(-1).to(x.dtype)
        x = x * m
        for layer in self.layers:
            x = layer(x, mask, reference)
        return self.norm(x) * m
