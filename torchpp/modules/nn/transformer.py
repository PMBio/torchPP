# The transformer encoder is adapted from Delphi (https://github.com/gerstung-lab/Delphi, Copyright (c) 2024 Gerstung Lab,
# MIT), which builds on nanoGPT (https://github.com/karpathy/nanoGPT, Copyright (c) 2022 Andrej Karpathy, MIT).
# Modified for TorchPP. See THIRD_PARTY_NOTICES.md.

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from torchpp.utils.event_data import BatchedMVEventData
from torchpp.modules.nn.encoder import SequenceEncoder


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of event times followed by a linear map, ``(B, L) -> (B, L, n_embd)``."""

    def __init__(self, n_embd: int, norm_factor: float = 1.0, max_wavelen: float = 10000.0):
        super().__init__()
        if n_embd % 2 != 0:
            raise ValueError(f"n_embd must be even, got {n_embd}.")
        div_term = torch.exp(torch.arange(0, n_embd, 2) * (-math.log(max_wavelen) / n_embd))
        self.register_buffer("div_term", div_term)
        self.n_embd = n_embd
        self.linear = torch.nn.Linear(n_embd, n_embd, bias=False)

        self.norm_factor = norm_factor

    def forward(self, x: torch.Tensor):
        """Embed event times ``x`` of shape ``(B, L)``."""
        t = x / self.norm_factor
        y = torch.zeros(x.shape[0], x.shape[1], self.n_embd, device=x.device)
        y[..., 0::2] = torch.sin(t * self.div_term)
        y[..., 1::2] = torch.cos(t * self.div_term)
        y = self.linear(y)

        return y


class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False"""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError(f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head}).")
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x, attn_mask):
        B, T, C = x.size()
        # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T_total) -> (B, nh, T, T_total)
        # manual implementation of attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(attn_mask.unsqueeze(1) == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        # Rows where every key was masked produce NaN after softmax (softmax of all-(-inf)).
        # Replace those NaNs with 0 so the attention output is a zero vector instead of NaN.
        att = torch.nan_to_num(att, nan=0.0)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, T_total) x (B, nh, T_total, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y, att, (k, v)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, attn_mask):
        y, att, new_kv = self.attn(self.ln_1(x), attn_mask)
        x = x + y
        x = x + self.mlp(self.ln_2(x))
        return x, att


@dataclass
class TransformerConfig:
    num_event_types: int
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.1
    token_dropout: float = 0.0
    bias: bool = False
    add_bos: bool = False  # has_origin: prepend a learned <bos> at an encoder-internal L->L+1


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig, add_bos: bool = False):
        super().__init__()
        self.config = config
        self.add_bos = bool(add_bos or getattr(config, "add_bos", False))

        self.mods = nn.ModuleDict(
            dict(
                event_emb=nn.Embedding(config.num_event_types + 1, config.n_embd),  # Add an event type for padding
                time_emb=TimeEmbedding(n_embd=config.n_embd),
                token_drop=nn.Dropout(config.token_dropout),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
        # Created after the weight init above, so models without an origin draw the same
        # initial weights for a given seed.
        if self.add_bos:
            self.bos_emb = nn.Parameter(torch.empty(config.n_embd))
            torch.nn.init.normal_(self.bos_emb, mean=0.0, std=0.02)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ts: BatchedMVEventData):

        event_types = (
            ts.event_types + 1
        )  # Shift event types by 1 so padding (0) is separate from the first event type (1).
        tok_emb = self.mods.event_emb(event_types)  # (B, L, n_embd)

        if self.add_bos:
            # has_origin: prepend the learned <bos> (position 0 = the before-any-event
            # state) at time 0; the augmented mask has <bos> attend only to itself and
            # every real event attend to it.  Output is (B, L+1, n_embd); NOT a D+1-typed batch.
            aug_times, attn_mask = ts.bos_augmented_times_and_mask()  # (B, L+1), (B, L+1, L+1)
            bos = self.bos_emb.to(tok_emb.dtype).view(1, 1, -1).expand(tok_emb.shape[0], 1, -1)
            tok_emb = torch.cat([bos, tok_emb], dim=1)  # (B, L+1, n_embd)
            time_emb = self.mods.time_emb(aug_times.unsqueeze(-1))  # (B, L+1, n_embd)
        else:
            attn_mask = ts.attention_mask(mask_padding=True)
            time_emb = self.mods.time_emb(ts.time_points.unsqueeze(-1))  # (B, L, n_embd)

        x = self.mods.token_drop(tok_emb) * (1 - self.config.token_dropout)
        x = x + time_emb
        x = self.mods.drop(x)

        att = []
        for i, block in enumerate(self.mods.h):
            x, a = block(x, attn_mask)
            att.append(a)
        x = self.mods.ln_f(x)
        att = torch.stack(att)

        misc = dict()
        misc["attn_mask"] = attn_mask
        misc["attn"] = att

        return x, misc


# ---------------------------------------------------------------------------
# SequenceEncoder implementation
# ---------------------------------------------------------------------------


class TransformerEncoder(SequenceEncoder):
    """Causal transformer encoder that satisfies the :class:`SequenceEncoder` contract.

    Wraps :class:`Transformer` and exposes its context embeddings as the
    ``(B, L, n_embd)`` output required by
    :class:`~torchpp.tpp.neural.NeuralTPP`.

    Args:
        config: :class:`TransformerConfig` describing the transformer architecture.
        has_origin: When True, prepend a learned ``<bos>`` internally so ``forward``
            returns ``(B, L+1, n_embd)`` (position 0 = the before-any-event state).
    """

    causal = True  # inclusive time mask: position k sees events up to its own time

    def __init__(self, config: TransformerConfig, has_origin: bool = False) -> None:
        super().__init__(n_embd=config.n_embd, num_event_types=config.num_event_types)
        self.config = config
        self.has_origin = bool(has_origin or getattr(config, "add_bos", False))
        # forward emits the (B, L+1, ...) origin column directly (no zeros-dummy prepend).
        self.prepends_origin = self.has_origin
        self.transformer = Transformer(config, add_bos=self.has_origin)

    def forward(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Run the transformer and return ``(B, L, n_embd)`` context embeddings.

        NaN values in the output (e.g. from fully-masked padding positions) are
        replaced with zeros so that downstream heads receive a neutral signal.

        Args:
            ts: Batched event sequences of shape ``(B, L)``.

        Returns:
            Context tensor of shape ``(B, L, n_embd)``.
        """
        x, _ = self.transformer(ts)
        return torch.nan_to_num(x, nan=0.0)
