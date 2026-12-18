"""Private mixin of :class:`~torchpp.tpp.base_tpp.IntensityBasedTPP`: grid."""

import math
from typing import Optional, Sequence

import torch

from ..utils.event_data import BatchedMVEventData
from ..utils.intensity_grid import IntensityGrid
from ..utils.math import invert_CI
from .base_tpp import _DIV_FLOOR, _GRID_TARGET_CDF_MARGIN, _USE_CI_DEFAULT


class _IntensityGridMixin:
    """Intensity grids and what is read off them: grid marginals, the next-event mean and the inverse CDF.

    Private methods only; the grid is built from the model's intensity and, with a closed-form CI, its cumulative intensity.
    The inversion methods run in scaled units: they take a scaled ``ts`` and return a scaled time (the public
    ``time_quantile`` shell multiplies by the time scale). A model can override the inversion with an analytical one."""

    def _grid_funcs(self, integrate_marginal_via_grid: bool, type_mask: Optional[torch.Tensor]):
        """Scaled intensity (and exact CI, if used) for a grid, restricted to ``type_mask``."""
        ci_func = None
        if self.ci_config.mode == "closed_form" and not integrate_marginal_via_grid:

            def ci_func(t, ts):
                return self._cumulative_intensity_scaled(t, ts)

        if type_mask is None:
            return self._intensity_scaled, ci_func
        drop = ~type_mask

        def intensity_func(t, ts):
            return self._intensity_scaled(t, ts).masked_fill(drop, 0.0)

        masked_ci_func = None
        if ci_func is not None:

            def masked_ci_func(t, ts):
                return ci_func(t, ts).masked_fill(drop, 0.0)

        return intensity_func, masked_ci_func

    def _retained_types(self, ignore_indices: Optional[Sequence[int]] = None) -> Optional[torch.Tensor]:
        """``(D,)`` bool of the types that compete for the next event: predictable and not
        in ``ignore_indices``.  ``None`` when every type is retained."""
        keep = self.predictable_mask.clone()
        if ignore_indices:
            keep[list(ignore_indices)] = False
        return None if bool(keep.all()) else keep

    def _build_intensity_grid(
        self,
        t_start: torch.Tensor,
        t_end: torch.Tensor,
        ts: BatchedMVEventData,
        num_points: Optional[int] = None,
        integrate_marginal_via_grid: bool = True,
        type_mask: Optional[torch.Tensor] = None,
    ) -> IntensityGrid:
        """
        Build a pre-computed intensity grid over [t_start, t_end].

        This evaluates the intensity function once on a uniform grid and computes
        cumulative intensity. For analytical CI models, exact CI values are used
        via the analytical cumulative_intensity function. For numerical CI models,
        CI is approximated via trapezoidal prefix sums over the intensity grid.

        When ``integrate_marginal_via_grid=True``, the trapezoidal path is used
        even for analytical CI models, avoiding the expensive per-grid-point CI
        evaluations.  With ≥200 grid points the approximation error is negligible.

        The resulting IntensityGrid can be queried for intensity and CI at any
        grid point in O(1), or at arbitrary points via interpolation.

        Args:
            t_start: Start times. Shape: (B,)
            t_end: End times. Shape: (B,)
            ts: Batched event data.
            num_points: Number of grid points.
            integrate_marginal_via_grid: When True, always use trapezoidal CI
                even if the model has analytical CI.
            type_mask: Optional ``(D,)`` bool; types where it is False are removed from
                the process (zero intensity and CI).

        Returns:
            IntensityGrid with pre-computed values.
        """
        # Grids operate in scaled units (scaled ts + scaled cores) so grid density is
        # scale-covariant; the public time_* / prob_* shells feed a scaled batch and
        # convert the result.
        if num_points is None:
            num_points = self.ci_config.grid_num_points
        intensity_func, ci_func = self._grid_funcs(integrate_marginal_via_grid, type_mask)
        return IntensityGrid.build(
            intensity_func=intensity_func,
            t_start=t_start,
            t_end=t_end,
            ts=ts,
            num_points=num_points,
            ci_func=ci_func,
            right_limit_dtype=self._time_compare_dtype(ts),
        )

    def _build_intensity_grid_until(
        self,
        t_start: torch.Tensor,
        ts: BatchedMVEventData,
        points_per_unit_time: Optional[float] = None,
        target_cdf: Optional[float] = _USE_CI_DEFAULT,
        T_max: Optional[torch.Tensor] = None,
        chunk_duration: Optional[float] = None,
        max_chunks: Optional[int] = None,
        integrate_marginal_via_grid: bool = True,
        type_mask: Optional[torch.Tensor] = None,
    ) -> IntensityGrid:
        """
        Build an IntensityGrid incrementally until a stopping condition is met.

        Grows the grid in chunks, stopping when CDF >= target_cdf and/or T_max
        is reached. Grid density is controlled by ``points_per_unit_time``.

        This avoids the guess-and-rebuild pattern: the grid starts small and
        extends only as far as needed, reusing all intermediate evaluations.
        The resulting grid can be directly used for marginals, mean time,
        median time, and CDF inversion without any additional intensity evaluations.

        Args:
            t_start: Start times. Shape: (B,)
            ts: Batched event data.
            points_per_unit_time: Number of grid points per unit of scaled time.
                Higher = more accurate integration but more intensity evaluations.
            target_cdf: Stop when CDF >= this value for all batch elements.
                Set to None to disable (must then provide T_max).
            T_max: Hard upper time limit. Shape: (B,) or None.
            chunk_duration: Duration of each extension chunk in scaled time.
            max_chunks: Maximum number of chunks (safety limit).
            type_mask: Optional ``(D,)`` bool; types where it is False are removed from
                the process, so the CDF stopping rule applies to the retained types.

        Returns:
            IntensityGrid covering [t_start, t_stop].
        """
        # Scaled units (see _build_intensity_grid): scaled cores + scaled batch.
        cfg = self.ci_config
        if points_per_unit_time is None:
            points_per_unit_time = cfg.grid_points_per_unit_time
        if target_cdf is _USE_CI_DEFAULT:  # None stays None (disables the CDF stop)
            target_cdf = cfg.grid_target_cdf
        if chunk_duration is None:
            chunk_duration = cfg.grid_chunk_duration
        if max_chunks is None:
            max_chunks = cfg.grid_max_chunks
        intensity_func, ci_func = self._grid_funcs(integrate_marginal_via_grid, type_mask)
        return IntensityGrid.build_until(
            intensity_func=intensity_func,
            t_start=t_start,
            ts=ts,
            points_per_unit_time=points_per_unit_time,
            target_cdf=target_cdf,
            T_max=T_max,
            ci_func=ci_func,
            chunk_duration=chunk_duration,
            max_chunks=max_chunks,
            right_limit_dtype=self._time_compare_dtype(ts),
            finished=self._no_next_event(ts) if self.terminating else None,
        )

    def _inverse_marginal_cumulative_intensity(
        self,
        u: torch.Tensor,
        ts: BatchedMVEventData,
    ) -> torch.Tensor:
        """
        Invert the marginal cumulative intensity to find t such that Λ(t) = u.
        t is here in absolute (scaled) time.

        Default implementation: Uses Bracketed-Newton's method from utils.py.
        Override for analytical solutions or more efficient implementations.

        Args:
            u: Target cumulative intensity values. Shape: (batch_size,)
            ts: Historical events (batched, padded sequences). Shape: (batch_size, seq_len)

        Returns:
            Time values t such that cumulative_intensity(t) ≈ u. Shape: same as u

        Useful for sampling and other applications requiring CI inversion.
        """
        if u.shape[0] != ts.time_points.shape[0]:
            raise ValueError("u must have one entry per sequence.")

        device = ts.time_points.device
        cfg = self.sampling_config

        # For numerical CI models, use grid-based inversion to avoid repeated
        # numerical integration during rootfinding (each Newton step would
        # otherwise trigger a full numerical CI computation).
        if self.ci_config.mode != "closed_form":
            t_start = torch.zeros(u.shape[0], device=device, dtype=torch.float64)

            # Convert target CI to equivalent CDF for the grid stopping condition
            target_cdf = float((1.0 - torch.exp(-u.max())).item())
            target_cdf = min(target_cdf + _GRID_TARGET_CDF_MARGIN, cfg.quantile_cap)

            intensity_func, _ = self._grid_funcs(True, self._retained_types())
            grid = IntensityGrid.build_until(
                intensity_func=intensity_func,
                t_start=t_start,
                ts=ts,
                points_per_unit_time=self._grid_inversion_density(cfg),
                target_cdf=target_cdf,
                T_max=None,
                right_limit_dtype=self._time_compare_dtype(ts),
                finished=self._no_next_event(ts) if self.terminating else None,
            )

            # Check the grid covers the target CI for all batch elements
            ci_at_end = grid.total_ci().sum(dim=1)  # (B,)
            if (ci_at_end >= u).all():
                # Grid-based inversion: find t where total_ci = u
                total_ci_grid = grid.ci_prefix.sum(dim=2)  # (B, num_points)
                k = torch.searchsorted(total_ci_grid, u.unsqueeze(1), right=False).squeeze(1)
                k = k.clamp(min=1, max=grid.num_points - 1)

                ci_lo = torch.gather(total_ci_grid, 1, (k - 1).unsqueeze(1)).squeeze(1)
                ci_hi = torch.gather(total_ci_grid, 1, k.unsqueeze(1)).squeeze(1)
                t_lo = torch.gather(grid.t_grid, 1, (k - 1).unsqueeze(1)).squeeze(1)
                t_hi = torch.gather(grid.t_grid, 1, k.unsqueeze(1)).squeeze(1)

                dci = (ci_hi - ci_lo).clamp(min=_DIV_FLOOR)
                frac = ((u - ci_lo) / dci).clamp(0.0, 1.0)

                return t_lo + frac * (t_hi - t_lo)
            # else: fall through to Newton's method

        # Analytical CI or grid fallback: use bracketed Newton's method.  Both sums drop
        # context (non-predictable) columns so the inverted total matches the role-masked
        # survival; a no-op under the default all-True mask.
        def ci_func(t: torch.Tensor) -> torch.Tensor:
            ci = self._cumulative_intensity_scaled(t, ts, ci_config=self._predictive_ci_config())  # (B,D)
            return self._predictable_sum(ci)  # (B,)

        def intensity_func(t: torch.Tensor) -> torch.Tensor:
            lam = self._intensity_scaled(t, ts)  # (B,D)
            return self._predictable_sum(lam)  # (B,)

        origin = self._forecast_origin(ts)
        t_star = invert_CI(
            cumulative_intensity_func=ci_func,
            intensity_func=intensity_func,
            target=u,
            bracket_init=(origin, origin + cfg.bracket_width),
            tol=cfg.newton_tol,
            max_newton_iters=cfg.newton_max_iters,
        )
        return t_star

    def _inverse_CDF(self, u: torch.Tensor, ts: BatchedMVEventData) -> torch.Tensor:
        """
        Invert the CDF to find T such that P( t_next < T) = u.
        Also known as the quantile function. It is only defined for T >= last event time.
        If you want to sample inbetween events, use the _inverse_marginal_cumulative_intensity function,
        or cut of the history ts.

        For analytical CI models, transforms u → target CI and delegates to
        _inverse_marginal_cumulative_intensity (Newton's method).

        For numerical CI models, builds an IntensityGrid from t_last until
        CDF >= max(u), then uses grid-based interpolation for O(1) lookup.
        This avoids repeated numerical integration during rootfinding.

        Args:
            u: Target CDF values. Shape: (batch_size,)
            ts: Historical events. Shape: (batch_size, seq_len)

        Returns:
            Time values T such that CDF(T) ≈ u. Shape: same as u

        Useful for sampling and other applications requiring CDF inversion.
        """
        cfg = self.sampling_config
        # Grid-based CDF inversion (numerical CI by default; forceable via
        # SamplingConfig.inversion_method).
        u = u.to(torch.float64).clamp(max=cfg.quantile_cap)  # float32 would round the cap to 1
        if self._resolve_inversion_method(cfg) == "grid":
            # Build the grid from the forecast origin until the CDF passes the largest quantile.
            target_cdf = min(float(u.max().item()) + _GRID_TARGET_CDF_MARGIN, 1.0 - 0.1 * (1.0 - cfg.quantile_cap))
            grid = self._build_intensity_grid_until(
                t_start=self._forecast_origin(ts),
                ts=ts,
                points_per_unit_time=self._grid_inversion_density(cfg),
                target_cdf=target_cdf,
                T_max=None,
                type_mask=self._retained_types(),
            )
            return self._inverse_cdf_from_grid(grid, u)

        # Analytical CI: transform u to target cumulative intensity
        device = ts.time_points.device
        target_ci = -torch.log1p(-u).to(device)  # (B,)

        # The CDF starts at the forecast origin.  Offset by the predictable-only Λ(origin) so
        # it matches the role-masked total the inversion targets (context types are excluded
        # from the survival, mirroring _windowed_total_ci).
        target_ci += self._predictable_sum(
            self._cumulative_intensity_scaled(self._forecast_origin(ts), ts, ci_config=self._predictive_ci_config())
        )  # (B,)

        t_star = self._inverse_marginal_cumulative_intensity(target_ci, ts)  # (B,)

        return t_star

    def _build_integration_grid(
        self,
        ts: BatchedMVEventData,
        T_max: Optional[torch.Tensor] = None,
        num_points: Optional[int] = None,
        points_per_unit_time: Optional[float] = None,
        integrate_marginal_via_grid: bool = True,
        ignore_indices: Optional[Sequence[int]] = None,
    ) -> IntensityGrid:
        """
        Build an IntensityGrid from the forecast origin to T_max for marginal computations.

        This is the shared grid construction used by _marginal_class_distribution
        and _mean_next_event_time. It grows the grid incrementally until
        CDF >= 0.999 or T_max is reached.

        When T_max is provided, the grid is built with a fixed number of points
        (num_points) over [t_last, T_max]. When T_max is None, the grid grows
        incrementally using _build_intensity_grid_until with the specified
        points_per_unit_time density.

        Args:
            ts: Historical events (batched, padded). Shape: (batch_size, seq_len)
            T_max: Upper integration limit. Shape: (batch_size,) or None.
                   If None, automatically determined by growing until CDF >= 0.999.
            num_points: Number of grid points (only used when T_max is provided).
            points_per_unit_time: Grid density (only used when T_max is None).
            integrate_marginal_via_grid: When True, always derive cumulative
                intensity via trapezoidal prefix sums over the intensity grid,
                even for analytical-CI models.  This avoids calling the
                analytical CI function at every grid point (≈ 2× speedup for
                Hawkes).  Set False for exact analytical CI on the grid.
            ignore_indices: Types removed from the process (in addition to the context
                types); the grid grows until the retained process reaches the target CDF.

        Returns:
            IntensityGrid over [origin, T_max] with intensities and CI prefix sums;
            removed types have zero intensity and CI.
        """
        origin = self._forecast_origin(ts)  # (B,)
        type_mask = self._retained_types(ignore_indices)

        if T_max is not None:
            return self._build_intensity_grid(
                origin,
                T_max,
                ts,
                num_points=num_points,
                integrate_marginal_via_grid=integrate_marginal_via_grid,
                type_mask=type_mask,
            )

        return self._build_intensity_grid_until(
            t_start=origin,
            ts=ts,
            points_per_unit_time=points_per_unit_time,
            T_max=None,
            integrate_marginal_via_grid=integrate_marginal_via_grid,
            type_mask=type_mask,
        )

    @staticmethod
    def _grid_trapezoid(values: torch.Tensor, grid: IntensityGrid) -> torch.Tensor:
        """Trapezoid over the grid axis (dim 1), each row only up to ``grid.row_end``.

        Points past a row's ``row_end`` exist only because other rows needed a longer grid;
        repeating the row's last valid point gives them zero width.
        """
        n = grid.t_grid.shape[1]
        t = grid.t_grid if values.dim() == 2 else grid.t_grid.unsqueeze(-1).expand_as(values)
        if grid.row_end is None or bool((grid.row_end >= n).all()):
            return torch.trapezoid(values, t, dim=1)
        shape = (-1, n) + (1,) * (values.dim() - 2)
        valid = (torch.arange(n, device=values.device).unsqueeze(0) < grid.row_end.unsqueeze(1)).view(shape)
        last = (grid.row_end - 1).view((-1, 1) + (1,) * (values.dim() - 2)).expand((-1, 1) + values.shape[2:])
        t_cut = torch.where(valid, t, t.gather(1, last))
        v_cut = torch.where(valid, values, values.gather(1, last))
        return torch.trapezoid(v_cut, t_cut, dim=1)

    @staticmethod
    def _marginal_class_distribution_from_grid(grid: IntensityGrid) -> torch.Tensor:
        """
        Compute marginal class distribution from a pre-built IntensityGrid.

            p(m | H_t) = ∫ λ_m(s) S(s) ds / ∑_d ∫ λ_d(s) S(s) ds

        Args:
            grid: Pre-built IntensityGrid over [t_last, T_max].

        Returns:
            Marginal class probabilities. Shape: (B, D)
        """
        total_ci = grid.ci_prefix.sum(dim=2, keepdim=True)  # (B, num_points, 1)
        survival = torch.exp(-total_ci)  # (B, num_points, 1)

        integrands = grid.intensities * survival  # (B, num_points, D)
        marginal_probs = _IntensityGridMixin._grid_trapezoid(integrands, grid)  # (B, D)

        total_prob = marginal_probs.sum(dim=1, keepdim=True).clamp(min=_DIV_FLOOR)
        return marginal_probs / total_prob

    @staticmethod
    def _mean_next_event_time_from_grid(grid: IntensityGrid, target_cdf: Optional[float] = None) -> torch.Tensor:
        """
        Compute the mean next event time from a pre-built IntensityGrid.

        Uses the survival function identity:
            E[t_next] = t_N + ∫_{t_N}^{T_max} S(t) dt

        where S(t) = exp(-∑_d ΔΛ_d(t)) is the survival function.

        Args:
            grid: Pre-built IntensityGrid over [t_last, T_max].
            target_cdf: The CDF the grid was grown to.  Rows whose CDF never reached it
                (probability mass at infinity, or a horizon beyond the grid budget) get
                ``inf``: they have no finite mean.

        Returns:
            Mean next event time for each batch element. Shape: (B,)
        """
        total_ci = grid.ci_prefix.sum(dim=2)  # (B, num_points)
        survival = torch.exp(-total_ci)  # (B, num_points)

        # E[t] = t_last + ∫_{t_last}^{T_max} S(t) dt, each row up to its own stopping point
        # (points beyond it were added only for other rows of the batch).
        mean = grid.t_start + _IntensityGridMixin._grid_trapezoid(survival, grid)  # (B,)
        if target_cdf is None:
            return mean
        unresolved = total_ci[:, -1] < -math.log1p(-target_cdf) * (1.0 - 1e-9)
        return torch.where(unresolved, torch.full_like(mean, float("inf")), mean)

    def _marginal_class_distribution(
        self,
        ts: BatchedMVEventData,
        T_max: Optional[torch.Tensor] = None,
        num_points: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Compute the marginal class distribution p(m | H_t) for the next event.

        This marginalizes over time to get the probability of each event type
        for the next event, regardless of when it occurs:

            p(m | H_t) = ∫_{t_N}^{∞} p(m, s | H_t) ds
                       = ∫_{t_N}^{∞} λ_m(s) exp(-∑_d (Λ_d(s) - Λ_d(t_N))) ds

        Since we cannot integrate to infinity, we integrate up to T_max where
        the survival probability is negligible (CDF ≈ 1).

        Args:
            ts: Historical events (batched, padded). Shape: (batch_size, seq_len)
            T_max: Upper integration limit. Shape: (batch_size,) or None.
                   If None, automatically determined based on when CDF ≈ 0.999.
            num_points: Number of quadrature points for numerical integration.

        Returns:
            Marginal class probabilities for each batch. Shape: (batch_size, D)
            Each row sums to approximately 1 (may be slightly less if T_max is too small).

        Mathematical derivation:
            The joint PDF of the next event at time s with type m is:
                p(s, m | H_t) = λ_m(s) × exp(-∑_d (Λ_d(s) - Λ_d(t_N)))

            Integrating over time gives the marginal over event types:
                p(m | H_t) = ∫_{t_N}^{∞} λ_m(s) × S(s) ds

            where S(s) = exp(-∑_d (Λ_d(s) - Λ_d(t_N))) is the survival function.
        """
        grid = self._build_integration_grid(ts, T_max=T_max, num_points=num_points)
        return self._marginal_class_distribution_from_grid(grid)

    def _mean_next_event_time(
        self,
        ts: BatchedMVEventData,
        T_max: Optional[torch.Tensor] = None,
        num_points: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Compute the expected next event time E[t_next | H_t].

        Uses the survival function identity:
            E[t_next] = t_N + ∫_{t_N}^{T_max} S(t) dt

        where S(t) = exp(-∑_d (Λ_d(t) - Λ_d(t_N))) is the survival function
        and t_N is the time of the last observed event.

        Args:
            ts: Historical events (batched, padded). Shape: (batch_size, seq_len)
            T_max: Upper integration limit. Shape: (batch_size,) or None.
                   If None, automatically determined based on when CDF ≈ 0.999.
            num_points: Number of quadrature points for numerical integration.

        Returns:
            Expected next event time for each batch element. Shape: (batch_size,)
        """
        grid = self._build_integration_grid(ts, T_max=T_max, num_points=num_points)
        target_cdf = None if T_max is not None else self.ci_config.grid_target_cdf
        return self._mean_next_event_time_from_grid(grid, target_cdf=target_cdf)

    @staticmethod
    def _inverse_cdf_from_grid(grid: IntensityGrid, u: torch.Tensor) -> torch.Tensor:
        """
        Invert the CDF using a pre-built IntensityGrid to find t such that CDF(t) = u.

        The CDF is:
            CDF(t) = 1 - exp(-∑_d ΔΛ_d(t))

        so we need ∑_d ΔΛ_d(t) = -log(1 - u). We find this by searching the
        grid's total CI prefix sums and linearly interpolating.

        Args:
            grid: Pre-built IntensityGrid over [t_last, T_max].
            u: Target CDF values ∈ (0, 1). Shape: (B,)

        Returns:
            Time values t such that CDF(t) ≈ u. Shape: (B,).  ``inf`` where the grid's
            CDF never reaches ``u`` (probability mass at infinity).
        """
        # Target total CI: CDF(t) = 1 - exp(-total_ci(t)) = u
        # => total_ci(t) = -log(1 - u)
        target_ci = -torch.log1p(-u)  # (B,)

        # Total CI at each grid point: sum over dimensions
        total_ci_grid = grid.ci_prefix.sum(dim=2)  # (B, num_points)

        # For each batch element, find the grid segment where total CI crosses target
        # searchsorted finds the index k such that total_ci_grid[:, k-1] < target <= total_ci_grid[:, k]
        k = torch.searchsorted(total_ci_grid, target_ci.unsqueeze(1), right=False).squeeze(1)  # (B,)
        k = k.clamp(min=1, max=grid.num_points - 1)  # (B,)

        # Gather CI and time values at the bracketing grid points
        ci_lo = torch.gather(total_ci_grid, 1, (k - 1).unsqueeze(1)).squeeze(1)  # (B,)
        ci_hi = torch.gather(total_ci_grid, 1, k.unsqueeze(1)).squeeze(1)  # (B,)
        t_lo = torch.gather(grid.t_grid, 1, (k - 1).unsqueeze(1)).squeeze(1)  # (B,)
        t_hi = torch.gather(grid.t_grid, 1, k.unsqueeze(1)).squeeze(1)  # (B,)

        # Linear interpolation within the segment
        dci = (ci_hi - ci_lo).clamp(min=_DIV_FLOOR)
        frac = (target_ci - ci_lo) / dci  # (B,)
        frac = frac.clamp(0.0, 1.0)

        t_star = t_lo + frac * (t_hi - t_lo)  # (B,)
        unreached = target_ci > total_ci_grid[:, -1]
        return torch.where(unreached, torch.full_like(t_star, float("inf")), t_star)
