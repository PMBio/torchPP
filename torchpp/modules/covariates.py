"""Static covariates for intensity models: an encoder and a multiplicative baseline.

:class:`CovariateEncoder` maps the covariates of a batch (``{name: (B, dim)}``) to a design
matrix ``(B, out_dim)``. :class:`CovariateBaseline` wraps any baseline module and scales its
intensity by ``exp(x · beta_d)`` (a Cox-type proportional-intensity model)::

    mu_d(t | x) = mu_d(t) * exp(x . beta_d)

The factor is constant in time, so the closed-form cumulative intensity of the wrapped
baseline is kept. A sequence without covariates is the reference subject ``x = 0``.
Covariates are never rescaled with time.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ..utils.event_data import BatchedMVEventData, DatasetStats, _covariate_moments
from ..utils.init_record import records_init
from .intensity import BaselineIntensityModule

_STD_FLOOR = 1e-6


@dataclass(frozen=True)
class CovariateField:
    """One configured covariate.

    Args:
        name: Key in ``MVEventData.covariates``.
        kind: ``"numeric"`` (``dim`` real values) or ``"categorical"`` (one integer code in
            ``0 .. num_categories-1``; stored as a ``(1,)`` tensor).
        dim: Length of a numeric covariate.
        num_categories: Number of levels of a categorical covariate.
    """

    name: str
    kind: str = "numeric"
    dim: int = 1
    num_categories: int = 0

    def __post_init__(self):
        if not self.name.isidentifier():
            raise ValueError(f"Covariate name {self.name!r} must be a valid identifier.")
        if self.kind == "numeric":
            if self.dim < 1:
                raise ValueError(f"Numeric covariate '{self.name}' needs dim >= 1.")
        elif self.kind == "categorical":
            if self.num_categories < 2:
                raise ValueError(f"Categorical covariate '{self.name}' needs num_categories >= 2.")
        else:
            raise ValueError(f"Covariate '{self.name}': kind must be 'numeric' or 'categorical', got {self.kind!r}.")


class CovariateEncoder(nn.Module):
    """Design matrix of the configured covariates.

    Numeric covariates are standardised with the buffers ``mean_<name>`` / ``std_<name>``
    (identity until :meth:`fit_standardization`). Categorical covariates are coded relative
    to level 0 (``categorical_coding="reference"``, ``num_categories - 1`` columns) or one-hot
    (``num_categories`` columns; not identifiable together with a free baseline level).

    Args:
        fields: The covariates to use, in column order.
        standardize: Standardise numeric covariates with the stored mean and std.
        missing: ``"error"`` raises on NaN entries; ``"zero"`` replaces a missing numeric entry
            by 0 (the stored mean when ``standardize`` is on, else the value 0) and a missing category by the all-zero row (the
            reference level under ``"reference"`` coding, no level under ``"onehot"`` coding).
        categorical_coding: ``"reference"`` or ``"onehot"``.
    """

    _tpp_recorded = True  # constructor arguments are recorded for checkpoints

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        records_init(cls)

    def __init__(
        self,
        fields: Sequence[CovariateField],
        standardize: bool = True,
        missing: str = "error",
        categorical_coding: str = "reference",
    ):
        super().__init__()
        fields = tuple(fields)
        if missing not in ("error", "zero"):
            raise ValueError(f"missing must be 'error' or 'zero', got {missing!r}.")
        if categorical_coding not in ("reference", "onehot"):
            raise ValueError(f"categorical_coding must be 'reference' or 'onehot', got {categorical_coding!r}.")
        names = [f.name for f in fields]
        if len(set(names)) != len(names):
            raise ValueError(f"Covariate names must be unique, got {names}.")
        self.fields = fields
        self.standardize = standardize
        self.missing = missing
        self.categorical_coding = categorical_coding
        for f in fields:
            if f.kind == "numeric":
                self.register_buffer(f"mean_{f.name}", torch.zeros(f.dim))
                self.register_buffer(f"std_{f.name}", torch.ones(f.dim))

    @property
    def out_dim(self) -> int:
        """Number of design-matrix columns."""
        total = 0
        for f in self.fields:
            if f.kind == "numeric":
                total += f.dim
            else:
                total += f.num_categories - (1 if self.categorical_coding == "reference" else 0)
        return total

    def column_names(self) -> list:
        """Name of every design-matrix column, in order."""
        out = []
        for f in self.fields:
            if f.kind == "numeric":
                out += [f.name if f.dim == 1 else f"{f.name}[{i}]" for i in range(f.dim)]
            else:
                levels = range(1, f.num_categories) if self.categorical_coding == "reference" else range(f.num_categories)
                out += [f"{f.name}={k}" for k in levels]
        return out

    @torch.no_grad()
    def fit_standardization(self, stats_or_seqs: Union[DatasetStats, Sequence]) -> "CovariateEncoder":
        """Set the standardisation buffers from a :class:`DatasetStats` or a list of sequences.

        Statistics are those of the numeric covariates in native units; std is floored at 1e-6.
        Does nothing when ``standardize`` is False or the source carries no covariates.
        """
        if not self.standardize:
            return self
        if isinstance(stats_or_seqs, DatasetStats):
            mean, std = stats_or_seqs.covariate_mean, stats_or_seqs.covariate_std
        else:
            mean, std = _covariate_moments(list(stats_or_seqs), torch.device("cpu"))
        if mean is None:
            return self
        for f in self.fields:
            if f.kind != "numeric":
                continue
            if f.name not in mean:
                raise KeyError(f"Covariate '{f.name}' is not in the statistics (keys: {sorted(mean)}).")
            m, s = mean[f.name], std[f.name]
            if m.shape != (f.dim,):
                raise ValueError(f"Covariate '{f.name}' has statistics of shape {tuple(m.shape)}, expected ({f.dim},).")
            getattr(self, f"mean_{f.name}").copy_(m.to(getattr(self, f"mean_{f.name}")))
            getattr(self, f"std_{f.name}").copy_(s.clamp(min=_STD_FLOOR).to(getattr(self, f"std_{f.name}")))
        return self

    def forward(
        self,
        cov: Optional[Mapping[str, torch.Tensor]],
        B: int,
        device: Union[torch.device, str],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Design matrix ``(B, out_dim)`` of a batch's covariates ``cov`` (``{name: (B, dim)}`` or ``None``).

        ``None`` gives zeros (the reference subject). A configured key missing from a non-None
        ``cov`` raises ``KeyError``.
        """
        if cov is None or self.out_dim == 0:
            return torch.zeros(B, self.out_dim, device=device, dtype=dtype)
        cols = []
        for f in self.fields:
            if f.name not in cov.keys():
                raise KeyError(f"Covariate '{f.name}' is configured but missing from the batch (keys: {sorted(cov.keys())}).")
            x = cov[f.name].to(device)
            if x.dim() == 1:
                x = x.unsqueeze(-1)
            if x.shape[0] != B or x.shape[-1] != (f.dim if f.kind == "numeric" else 1):
                raise ValueError(
                    f"Covariate '{f.name}' has shape {tuple(x.shape)}, expected ({B}, {f.dim if f.kind == 'numeric' else 1})."
                )
            cols.append(self._numeric(f, x, dtype) if f.kind == "numeric" else self._categorical(f, x, dtype))
        return torch.cat(cols, dim=1)

    def _numeric(self, f: CovariateField, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        x = x.to(dtype)
        nan = torch.isnan(x)
        if self.missing == "error" and bool(nan.any()):
            raise ValueError(f"Covariate '{f.name}' contains NaN; use missing='zero' to replace it by 0 (the mean after standardisation).")
        if self.standardize:
            x = (x - getattr(self, f"mean_{f.name}").to(x)) / getattr(self, f"std_{f.name}").to(x)
        return torch.where(nan, torch.zeros_like(x), x)

    def _categorical(self, f: CovariateField, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        raw = x[:, 0]
        nan = torch.isnan(raw) if raw.is_floating_point() else torch.zeros_like(raw, dtype=torch.bool)
        if bool(nan.any()) and self.missing == "error":
            raise ValueError(f"Covariate '{f.name}' contains NaN; use missing='zero' to treat it as the reference level.")
        code = torch.where(nan, torch.zeros_like(raw), raw).long() if raw.is_floating_point() else raw.long()
        if raw.is_floating_point() and bool((torch.where(nan, torch.zeros_like(raw), raw) != code).any()):
            raise ValueError(f"Categorical covariate '{f.name}' must hold integer codes.")
        if bool(((code < 0) | (code >= f.num_categories)).any()):
            raise ValueError(f"Categorical covariate '{f.name}' has a code outside 0..{f.num_categories - 1}.")
        onehot = torch.nn.functional.one_hot(code, f.num_categories).to(dtype)
        onehot = onehot * (~nan).unsqueeze(-1).to(dtype)  # a missing level is the all-zero row
        return onehot[:, 1:] if self.categorical_coding == "reference" else onehot


records_init(CovariateEncoder)


class CovariateBaseline(BaselineIntensityModule):
    """Wraps a baseline: ``mu_d(t | x) = mu_d(t) * exp(x . beta_d)``.

    ``x`` is the encoded covariate vector of the sequence (zeros when it has none) and
    ``beta`` ``(out_dim, D)`` starts at zero, so the module starts as the wrapped baseline.
    The factor does not depend on time: a closed-form cumulative intensity of ``base`` stays
    closed-form. ``beta`` is per unit of the encoded covariates; :meth:`coefficients` converts
    it to native covariate units.

    Args:
        base: The baseline to scale.
        covariates: Encoder of the covariates.
    """

    def __init__(self, base: BaselineIntensityModule, covariates: CovariateEncoder):
        super().__init__(base.D)
        self.base = base
        self.covariates = covariates
        self.beta = nn.Parameter(torch.zeros(covariates.out_dim, base.D))

    @property
    def constrained(self) -> bool:
        return getattr(self.base, "constrained", True)

    @property
    def smooth_in_time(self) -> bool:
        return self.base.smooth_in_time

    def log_factor(self, ts: BatchedMVEventData) -> torch.Tensor:
        """``x . beta`` per sequence and type.  ``(B, D)``."""
        B = ts.time_points.shape[0]
        x = self.covariates(ts.covariates, B, self.beta.device, self.beta.dtype)
        return x @ self.beta

    def _factor(self, ts: BatchedMVEventData) -> torch.Tensor:
        return self.log_factor(ts).exp()

    def coefficients(self, native: bool = True) -> torch.Tensor:
        """``beta`` ``(out_dim, D)``; with ``native`` per unit of the raw covariate (divided by its std)."""
        beta = self.beta.detach()
        if not native or not self.covariates.standardize:
            return beta
        scale = []
        for f in self.covariates.fields:
            if f.kind == "numeric":
                scale.append(getattr(self.covariates, f"std_{f.name}").to(beta))
            else:
                n = f.num_categories - (1 if self.covariates.categorical_coding == "reference" else 0)
                scale.append(torch.ones(n).to(beta))
        return beta / torch.cat(scale).unsqueeze(-1) if scale else beta

    def breakpoints(self) -> Optional[torch.Tensor]:
        return self.base.breakpoints()

    def transform_params(self) -> Tuple[torch.Tensor, ...]:
        """``(*base params, exp(beta))``."""
        return (*self.base.transform_params(), self.beta.exp())

    def intensity(self, t: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """``mu_d(t | x)`` at one time per sequence: ``t`` ``(B,)`` -> ``(B, D)``."""
        if t.shape[0] != ts.time_points.shape[0]:
            raise ValueError(
                f"CovariateBaseline.intensity needs one time per sequence, got {t.shape[0]} for {ts.time_points.shape[0]}."
            )
        return self.base.intensity(t, ts) * self._factor(ts)

    def intensities_at_queries(self, query_times: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """``(B, Q)`` -> ``(B, Q, D)``."""
        return self.base.intensities_at_queries(query_times, ts) * self._factor(ts).unsqueeze(1)

    def cumulative_intensity(self, T: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """``Lambda_d(T | x)`` from 0.  ``T`` ``(B,)``, ``(B, 1)`` or ``(B, D)`` -> ``(B, D)``."""
        return self.base.cumulative_intensity(T, ts) * self._factor(ts)

    def _cumulative_intensity(self, T: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        return self.base._cumulative_intensity(T, ts) * self._factor(ts)

    def cumulative_intensity_at(self, T: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """``(B, Q)`` or ``(B, Q, D)`` -> ``(B, Q, D)``."""
        return self.base.cumulative_intensity_at(T, ts) * self._factor(ts).unsqueeze(1)

    def event_intensities(self, ts: BatchedMVEventData) -> torch.Tensor:
        """Intensity of each observed event's type at its time.  ``(B, L)``; padding is 0."""
        factor = self._factor(ts)  # (B, D)
        per_event = torch.gather(factor, 1, ts.event_types_idx_safe)  # (B, L)
        return self.base.event_intensities(ts) * per_event
