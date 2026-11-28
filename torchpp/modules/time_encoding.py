"""Sinusoidal time encodings shared by the encoders, heads and kernels.

Two families. The transformer-style encoding has geometric wavelengths from ``2 pi`` to
``2 pi * max_wavelen`` (:func:`sinusoidal_div_term` + :func:`interleave_sin_cos`); the modules that
use it keep their own persistent ``div_term`` buffer. The Nyquist encoding
(:class:`NyquistEmbedding`) spans frequencies from 1/8 cycle to the Nyquist rate of a window.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def sinusoidal_div_term(n: int, max_wavelen: float = 10000.0) -> torch.Tensor:
    """Angular frequencies ``exp(-2i log(max_wavelen) / n)``, ``i = 0 .. n/2 - 1``.  ``(n // 2,)`` float32."""
    return torch.exp(torch.arange(0, n, 2) * (-math.log(max_wavelen) / n))


def interleave_sin_cos(angle: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """``[sin(a_0), cos(a_0), sin(a_1), cos(a_1), ...]`` along the last axis.  ``(..., n/2) -> (..., n)``.

    Args:
        angle: Angles, ``time * div_term``.
        dtype: Dtype of the result; the angle's own dtype when ``None``.
    """
    out = torch.zeros(*angle.shape[:-1], 2 * angle.shape[-1], device=angle.device, dtype=angle.dtype if dtype is None else dtype)
    out[..., 0::2] = torch.sin(angle)
    out[..., 1::2] = torch.cos(angle)
    return out


def sinusoidal_features(t: torch.Tensor, div_term: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Like :func:`interleave_sin_cos` of ``t * div_term``, with the product formed separately for sin and cos.

    The two products keep the autograd graph of the sin and cos terms apart, so time-derivatives
    taken through the encoding (the ``score_matching`` objective) round exactly as the inline form.

    Args:
        t: Times with a trailing axis of size 1, ``(..., 1)``.
        div_term: Angular frequencies, ``(n/2,)``.
        dtype: Dtype of the result; the dtype of ``t * div_term`` when ``None``.
    """
    angle = t * div_term
    out = torch.zeros(*angle.shape[:-1], 2 * angle.shape[-1], device=angle.device, dtype=angle.dtype if dtype is None else dtype)
    out[..., 0::2] = torch.sin(t * div_term)
    out[..., 1::2] = torch.cos(t * div_term)
    return out


class NyquistEmbedding(nn.Module):
    """Sine/cosine features of ``t`` in a window of length ``period``, ``(...) -> (..., dim)``.

    Frequencies are geometrically spaced from 1/8 to ``max_rate / 2 / (2 phi)`` cycles over the
    window (``phi`` the golden ratio). The buffers are not persistent.

    Args:
        dim: Feature width (even).
        max_rate: Events per window that set the highest frequency.
        period: Window length in the units of ``t``.
    """

    def __init__(self, dim: int, max_rate: float, period: float = 1.0):
        super().__init__()
        k = dim // 2
        golden_ratio = (1 + np.sqrt(5)) / 2
        frequencies = np.geomspace(1 / 8, max_rate / 2 / (2 * golden_ratio), num=k)
        scale = np.repeat(2 * np.pi * frequencies / period, 2)
        bias = np.tile(np.array([0, np.pi / 2]), k)
        self.register_buffer("scale", torch.from_numpy(scale.astype(np.float32)), persistent=False)
        self.register_buffer("bias", torch.from_numpy(bias.astype(np.float32)), persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return torch.addcmul(self.bias, self.scale, t[..., None]).sin()
