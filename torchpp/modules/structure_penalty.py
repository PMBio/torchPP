"""Sparsity and low-rank penalties on a ``(D, D)`` excitation matrix ``[target, source]``.

Three penalties, each with a differentiable value (for gradient and L-BFGS training) and a
proximal operator (a building block for proximal-gradient solvers):

* ``"l1"``: ``sum |A|``; prox is soft thresholding.
* ``"group"``: group lasso ``sum_g ||A_g||_2`` over the columns (``groups="source"``: all effects of
  one source type vanish together) or the rows (``groups="target"``: one target type is not
  excited by anything); prox is block soft thresholding.
* ``"nuclear"``: ``sum_i sigma_i(A)``; prox is singular-value thresholding.

With ``exclude_diagonal`` the diagonal (self-excitation) is left out of the penalty and of the
proximal operator.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

KINDS = ("l1", "group", "nuclear")
GROUPS = ("source", "target")


@dataclass(frozen=True)
class StructurePenalty:
    """Configuration of an excitation-matrix penalty.

    Attributes:
        kind: ``"l1"``, ``"group"`` or ``"nuclear"``.
        lam: Strength per scored event: the trainer's loss is the negative log-likelihood per
            scored event, and ``lam * penalty(A)`` is added to it, so ``lam`` does not depend on
            the dataset size. ``0`` disables the penalty.
        groups: ``"source"`` (columns) or ``"target"`` (rows); used by ``"group"`` only.
        exclude_diagonal: Leave the diagonal out of the penalty.
    """

    kind: str = "l1"
    lam: float = 0.0
    groups: str = "source"
    exclude_diagonal: bool = False

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"penalty kind must be one of {KINDS}, got {self.kind!r}")
        if self.groups not in GROUPS:
            raise ValueError(f"groups must be one of {GROUPS}, got {self.groups!r}")
        if self.kind == "nuclear" and self.exclude_diagonal:
            raise ValueError("the nuclear penalty does not support exclude_diagonal (the hollow matrix has no useful rank).")
        if not self.lam >= 0:
            raise ValueError(f"lam must be >= 0, got {self.lam}")


def _masked(A: torch.Tensor, exclude_diagonal: bool) -> torch.Tensor:
    if not exclude_diagonal:
        return A
    return A * (1.0 - torch.eye(A.shape[0], dtype=A.dtype, device=A.device))


def penalty_value(A: torch.Tensor, spec: StructurePenalty) -> torch.Tensor:
    """Unscaled penalty of ``A`` ``(D, D)``; a differentiable scalar."""
    A = _masked(A, spec.exclude_diagonal)
    if spec.kind == "l1":
        return A.abs().sum()
    if spec.kind == "group":
        return torch.linalg.vector_norm(A, dim=0 if spec.groups == "source" else 1).sum()
    return torch.linalg.svdvals(A).sum()


@torch.no_grad()
def prox(A: torch.Tensor, spec: StructurePenalty, tau: float) -> torch.Tensor:
    """Proximal operator of ``tau * penalty`` at ``A`` ``(D, D)``; returns a new ``(D, D)`` tensor.

    With ``exclude_diagonal`` the diagonal of the result equals that of ``A``.
    """
    if tau <= 0:
        return A.clone()
    X = _masked(A, spec.exclude_diagonal)
    if spec.kind == "l1":
        out = torch.sign(X) * (X.abs() - tau).clamp(min=0.0)
    elif spec.kind == "group":
        dim = 0 if spec.groups == "source" else 1
        norm = torch.linalg.vector_norm(X, dim=dim, keepdim=True)
        out = X * (1.0 - tau / norm.clamp(min=1e-30)).clamp(min=0.0)
    else:
        U, S, Vh = torch.linalg.svd(X)
        out = (U * (S - tau).clamp(min=0.0)) @ Vh
    if spec.exclude_diagonal:
        eye = torch.eye(A.shape[0], dtype=torch.bool, device=A.device)
        out = torch.where(eye, A, out)
    return out
