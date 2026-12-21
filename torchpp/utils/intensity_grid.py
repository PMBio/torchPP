"""Pre-computed intensity grid with cumulative-intensity lookup (used by the intensity-based families)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import torch

from .event_data import BatchedMVEventData
from .math import right_limit

# build_until geometric continuation (when the fixed-duration loop exhausts max_chunks without
# reaching target_cdf — a low-rate / heavy-tail process).  Growing the chunk geometrically covers
# any finite-mean horizon in a handful of steps; 2^64 is effectively unbounded.
_BUILD_UNTIL_GEOM_GROWTH = 2.0
_BUILD_UNTIL_GEOM_STEPS = 64


@dataclass
class IntensityGrid:
    """
    Pre-computed intensity values on a time grid with cumulative intensity via
    trapezoidal prefix sums.

    This avoids the N² problem where methods like _marginal_class_distribution
    call cumulative_intensity at each grid point, and each CI call itself
    evaluates intensity at ~100 internal grid points.

    Instead, we evaluate intensity once on a shared grid and derive CI from
    trapezoidal prefix sums over that grid.

    Attributes:
        t_grid: Time grid points. Shape: (B, num_points)
        intensities: Intensity values at each grid point. Shape: (B, num_points, D)
        ci_prefix: Cumulative intensity prefix sums (trapezoidal rule).
                   ci_prefix[:, k, :] = ∫_{t_grid[:,0]}^{t_grid[:,k]} λ(s) ds
                   Shape: (B, num_points, D)
        t_start: Start times of the grid. Shape: (B,)
        row_end: Per-row number of valid points (set by :meth:`build_until`): the grid length
                 when that row first reached its stopping condition. Later points exist only
                 because other rows needed a longer grid. ``None`` means all points are valid.
    """

    t_grid: torch.Tensor  # (B, num_points)
    intensities: torch.Tensor  # (B, num_points, D)
    ci_prefix: torch.Tensor  # (B, num_points, D)
    t_start: torch.Tensor  # (B,)
    row_end: Optional[torch.Tensor] = None  # (B,) long

    @staticmethod
    def build(
        intensity_func: Callable,
        t_start: torch.Tensor,
        t_end: torch.Tensor,
        ts: BatchedMVEventData,
        num_points: int = 200,
        ci_func: Optional[Callable] = None,
        right_limit_dtype: Optional[torch.dtype] = None,
    ) -> IntensityGrid:
        """
        Build an IntensityGrid by evaluating the intensity function on a uniform grid.

        The cumulative intensity (CI) prefix sums can be computed in two ways:
        - If ``ci_func`` is provided (analytical CI models), CI values are computed
          exactly at each grid point as ``ci_func(t_k, ts) - ci_func(t_start, ts)``.
        - Otherwise, CI is approximated via trapezoidal prefix sums over the
          evaluated intensities (used by numerical CI models).

        Args:
            intensity_func: Model intensity; called once with the full (B, M) time grid and returning (B, M, D).
            t_start: Start times. Shape: (B,)
            t_end: End times. Shape: (B,)
            ts: Batched event data.
            num_points: Number of grid points.
            ci_func: Optional analytical cumulative intensity function
                (t, ts) -> (B, D) giving Λ(t). When provided, ci_prefix is
                computed as ci_func(t_k) - ci_func(t_start) instead of
                trapezoidal approximation. This gives exact CI values for
                models with closed-form cumulative intensity, but costs more compute.
            right_limit_dtype: Event-time dtype.  When given, the first grid point is
                evaluated at its right limit (:func:`right_limit`), so a grid starting at an
                event integrates the post-jump intensity.

        Returns:
            IntensityGrid with pre-computed intensities and cumulative intensity prefix sums.
        """
        device = t_start.device
        B = t_start.shape[0]

        alpha = torch.linspace(0, 1, num_points, device=device)  # (num_points,)
        t_grid = t_start.unsqueeze(1) + (t_end - t_start).unsqueeze(1) * alpha.unsqueeze(0)  # (B, num_points)
        t_eval = t_grid
        if right_limit_dtype is not None:
            t_eval = torch.cat([right_limit(t_grid[:, :1], right_limit_dtype), t_grid[:, 1:]], dim=1)

        # One multi-query pass over the whole grid.  ``intensity_func`` (the model's
        # ``intensity``) accepts ``(B, M)`` and returns ``(B, M, D)`` — numerically
        # identical to the per-point loop, but a single vectorised call.
        intensities = intensity_func(t=t_eval, ts=ts)  # (B, num_points, D)

        if ci_func is not None:
            # Analytical CI: compute exact CI at each grid point relative to t_start
            ci_base = ci_func(t_start, ts)  # (B, D)
            ci_list = [ci_func(t_grid[:, k], ts) - ci_base for k in range(num_points)]  # list of (B, D)
            ci_prefix = torch.stack(ci_list, dim=1)  # (B, num_points, D)
        else:
            # Numerical: trapezoidal prefix sums
            dt = t_grid[:, 1:] - t_grid[:, :-1]  # (B, num_points-1)

            # Trapezoidal increments: 0.5 * (f(t_k) + f(t_{k+1})) * dt
            avg_intensity = 0.5 * (intensities[:, :-1, :] + intensities[:, 1:, :])  # (B, num_points-1, D)
            increments = avg_intensity * dt.unsqueeze(2)  # (B, num_points-1, D)

            # Prefix sums: ci_prefix[:, 0, :] = 0, ci_prefix[:, k, :] = sum of increments up to k-1
            ci_prefix = torch.zeros(B, num_points, intensities.shape[2], device=device, dtype=intensities.dtype)
            ci_prefix[:, 1:, :] = torch.cumsum(increments, dim=1)

        return IntensityGrid(
            t_grid=t_grid,
            intensities=intensities,
            ci_prefix=ci_prefix,
            t_start=t_start,
        )

    @property
    def num_points(self) -> int:
        return self.t_grid.shape[1]

    @property
    def D(self) -> int:
        return self.intensities.shape[2]

    @property
    def B(self) -> int:
        return self.t_grid.shape[0]

    def ci_at_grid(self, k: int) -> torch.Tensor:
        """
        Return the cumulative intensity from t_start to t_grid[:, k].

        Args:
            k: Grid index.

        Returns:
            CI values. Shape: (B, D)
        """
        return self.ci_prefix[:, k, :]

    def intensity_at_grid(self, k: int) -> torch.Tensor:
        """
        Return the intensity at t_grid[:, k].

        Args:
            k: Grid index.

        Returns:
            Intensity values. Shape: (B, D)
        """
        return self.intensities[:, k, :]

    def ci_at_t(self, t: torch.Tensor) -> torch.Tensor:
        """
        Interpolate cumulative intensity at arbitrary time points t using the
        pre-computed prefix sums and intensities.

        For each batch element, finds the grid segment containing t and computes:
            CI(t) = ci_prefix[k] + 0.5 * (intensity[k] + intensity_interp(t)) * (t - t_grid[k])

        where intensity_interp is linearly interpolated between grid points.

        Args:
            t: Time points. Shape: (B,)

        Returns:
            Cumulative intensity at t. Shape: (B, D)
        """
        B = t.shape[0]

        # Find which segment t falls into: k such that t_grid[:, k] <= t < t_grid[:, k+1]
        # searchsorted gives the insertion point, so subtract 1 and clamp
        k = torch.searchsorted(self.t_grid, t.unsqueeze(1), right=True).squeeze(1) - 1  # (B,)
        k = k.clamp(min=0, max=self.num_points - 2)  # (B,)

        k_expanded = k.unsqueeze(1).unsqueeze(2).expand(B, 1, self.D)  # (B, 1, D)
        ci_k = torch.gather(self.ci_prefix, 1, k_expanded).squeeze(1)  # (B, D)
        lam_k = torch.gather(self.intensities, 1, k_expanded).squeeze(1)  # (B, D)

        k1_expanded = (k + 1).unsqueeze(1).unsqueeze(2).expand(B, 1, self.D)
        lam_k1 = torch.gather(self.intensities, 1, k1_expanded).squeeze(1)  # (B, D)

        t_k = torch.gather(self.t_grid, 1, k.unsqueeze(1)).squeeze(1)  # (B,)
        t_k1 = torch.gather(self.t_grid, 1, (k + 1).unsqueeze(1)).squeeze(1)  # (B,)

        dt_segment = t_k1 - t_k  # (B,)
        dt = t - t_k  # (B,)

        frac = torch.where(dt_segment > 0, dt / dt_segment, torch.zeros_like(dt))  # (B,)

        # Linearly interpolate intensity at t
        lam_t = lam_k + frac.unsqueeze(1) * (lam_k1 - lam_k)  # (B, D)

        # Trapezoidal increment from t_k to t
        ci_increment = 0.5 * (lam_k + lam_t) * dt.unsqueeze(1)  # (B, D)

        return ci_k + ci_increment  # (B, D)

    def total_ci(self) -> torch.Tensor:
        """
        Return the total cumulative intensity over the full grid range.

        Returns:
            Total CI. Shape: (B, D)
        """
        return self.ci_prefix[:, -1, :]

    def intensity_at_t(self, t: torch.Tensor) -> torch.Tensor:
        """
        Interpolate intensity at arbitrary time points t using linear interpolation
        between grid points.

        Args:
            t: Time points. Shape: (B,)

        Returns:
            Interpolated intensity at t. Shape: (B, D)
        """
        B = t.shape[0]

        k = torch.searchsorted(self.t_grid, t.unsqueeze(1), right=True).squeeze(1) - 1  # (B,)
        k = k.clamp(min=0, max=self.num_points - 2)

        k_exp = k.unsqueeze(1).unsqueeze(2).expand(B, 1, self.D)
        k1_exp = (k + 1).unsqueeze(1).unsqueeze(2).expand(B, 1, self.D)
        lam_k = torch.gather(self.intensities, 1, k_exp).squeeze(1)  # (B, D)
        lam_k1 = torch.gather(self.intensities, 1, k1_exp).squeeze(1)  # (B, D)

        t_k = torch.gather(self.t_grid, 1, k.unsqueeze(1)).squeeze(1)  # (B,)
        t_k1 = torch.gather(self.t_grid, 1, (k + 1).unsqueeze(1)).squeeze(1)  # (B,)
        dt_seg = (t_k1 - t_k).clamp(min=1e-12)
        frac = ((t - t_k) / dt_seg).clamp(0, 1)  # (B,)

        return lam_k + frac.unsqueeze(1) * (lam_k1 - lam_k)  # (B, D)

    def extend(
        self,
        intensity_func: Callable,
        t_new_end: torch.Tensor,
        ts: BatchedMVEventData,
        num_new_points: int,
        ci_func: Optional[Callable] = None,
    ) -> IntensityGrid:
        """
        Extend this grid to cover [t_start, t_new_end] by appending new grid points.

        The new points are uniformly spaced from the current grid's last time
        to ``t_new_end``. Cumulative intensity prefix sums continue seamlessly
        from the existing grid.

        Args:
            intensity_func: Model intensity; called once with the full (B, M) time grid and returning (B, M, D).
            t_new_end: New end times. Shape: (B,)
            ts: Batched event data.
            num_new_points: Number of *new* grid points to append (excluding the
                junction point, which is the last point of the current grid).
            ci_func: Optional analytical CI function, same as in build().

        Returns:
            A new IntensityGrid covering [t_start, t_new_end] with the original
            points plus the new points appended.
        """
        device = self.t_grid.device

        t_cur_end = self.t_grid[:, -1]  # (B,)
        ci_at_cur_end = self.ci_prefix[:, -1, :]  # (B, D)
        lam_at_cur_end = self.intensities[:, -1, :]  # (B, D)

        # Build new uniform grid from t_cur_end to t_new_end (exclusive of t_cur_end itself)
        alpha = torch.linspace(0, 1, num_new_points + 1, device=device)[1:]  # skip 0 (= cur end)
        new_t_grid = t_cur_end.unsqueeze(1) + (t_new_end - t_cur_end).unsqueeze(1) * alpha.unsqueeze(
            0
        )  # (B, num_new_points)

        new_intensities = intensity_func(t=new_t_grid, ts=ts)  # (B, num_new_points, D) — one multi-query pass

        if ci_func is not None:
            # Analytical CI relative to original t_start
            ci_base = ci_func(self.t_start, ts)  # (B, D)
            new_ci_list = [ci_func(new_t_grid[:, k], ts) - ci_base for k in range(num_new_points)]
            new_ci_prefix = torch.stack(new_ci_list, dim=1)  # (B, num_new_points, D)
        else:
            # Trapezoidal: first increment bridges from current last point to first new point
            # Prepend the last intensity from the current grid for computing increments
            all_new_lam = torch.cat([lam_at_cur_end.unsqueeze(1), new_intensities], dim=1)  # (B, num_new_points+1, D)
            all_new_t = torch.cat([t_cur_end.unsqueeze(1), new_t_grid], dim=1)  # (B, num_new_points+1)

            dt = all_new_t[:, 1:] - all_new_t[:, :-1]  # (B, num_new_points)
            avg_lam = 0.5 * (all_new_lam[:, :-1, :] + all_new_lam[:, 1:, :])  # (B, num_new_points, D)
            increments = avg_lam * dt.unsqueeze(2)  # (B, num_new_points, D)

            # Continue from ci_at_cur_end
            new_ci_prefix = ci_at_cur_end.unsqueeze(1) + torch.cumsum(increments, dim=1)  # (B, num_new_points, D)

        return IntensityGrid(
            t_grid=torch.cat([self.t_grid, new_t_grid], dim=1),
            intensities=torch.cat([self.intensities, new_intensities], dim=1),
            ci_prefix=torch.cat([self.ci_prefix, new_ci_prefix], dim=1),
            t_start=self.t_start,
        )

    @staticmethod
    def build_until(
        intensity_func: Callable,
        t_start: torch.Tensor,
        ts: BatchedMVEventData,
        points_per_unit_time: float = 200.0,
        target_cdf: Optional[float] = 0.999,
        T_max: Optional[torch.Tensor] = None,
        ci_func: Optional[Callable] = None,
        chunk_duration: float = 0.1,
        max_chunks: int = 100,
        right_limit_dtype: Optional[torch.dtype] = None,
        finished: Optional[torch.Tensor] = None,
    ) -> IntensityGrid:
        """
        Build an IntensityGrid incrementally until a stopping condition is met.

        Grows the grid in chunks of fixed duration, stopping when:
          1. CDF ≥ target_cdf for ALL batch elements (if target_cdf is set), OR
          2. The grid reaches T_max for ALL batch elements (if T_max is set), OR
          3. max_chunks is reached (safety bound).

        If both target_cdf and T_max are set, the grid extends until the CDF
        condition is satisfied OR T_max is reached, whichever comes first per
        batch element.

        Grid density is controlled by ``points_per_unit_time``, giving uniform
        resolution regardless of the total time range.

        Args:
            intensity_func: Model intensity; called once with the full (B, M) time grid and returning (B, M, D).
            t_start: Start times. Shape: (B,)
            ts: Batched event data.
            points_per_unit_time: Number of grid points per unit of scaled time.
                Higher = more accurate integration but more intensity evaluations.
            target_cdf: Stop when CDF ≥ this value for all batch elements.
                CDF(t) = 1 - exp(-Σ_d ΔΛ_d(t)). Set to None to disable.
            T_max: Hard upper time limit. Shape: (B,) or None.
                When set, the grid will not extend past these times.
            ci_func: Optional analytical CI function, same as in build().
            chunk_duration: Duration of each extension chunk in scaled time units.
            max_chunks: Maximum number of chunks (safety limit).
            right_limit_dtype: Event-time dtype; evaluates the first point at its right
                limit (see :meth:`build`).
            finished: Optional ``(B,)`` bool; rows with no further event (zero intensity for
                good, e.g. a terminating process whose types have all occurred).  They count as
                done at the first check, so they neither extend the grid nor trigger the
                mass-at-infinity warning.

        Returns:
            IntensityGrid covering [t_start, t_stop] where t_stop is determined
            by the stopping conditions.
        """
        device = t_start.device
        B = t_start.shape[0]

        # Compute target total CI from target_cdf: Σ_d ΔΛ_d = -log(1 - target_cdf)
        target_total_ci = None
        if target_cdf is not None:
            target_total_ci = -math.log1p(-target_cdf)  # float64: float32 rounds targets near 1 to inf

        points_per_chunk = max(int(round(points_per_unit_time * chunk_duration)), 5)

        t_end = t_start + chunk_duration  # (B,)
        if T_max is not None:
            t_end = torch.min(t_end, T_max)

        grid = IntensityGrid.build(
            intensity_func=intensity_func,
            t_start=t_start,
            t_end=t_end,
            ts=ts,
            num_points=points_per_chunk,
            ci_func=ci_func,
            right_limit_dtype=right_limit_dtype,
        )

        row_end = torch.full((B,), -1, dtype=torch.long, device=device)
        for _ in range(max_chunks - 1):
            total_ci = grid.ci_prefix[:, -1, :].sum(dim=1)  # (B,)

            if target_total_ci is not None:
                done = total_ci >= target_total_ci
            else:
                done = torch.zeros(B, dtype=torch.bool, device=device)  # only T_max ends the grid
            if finished is not None:
                done = done | finished

            if T_max is not None:
                at_tmax = grid.t_grid[:, -1] >= T_max
                done = done | at_tmax  # reaching T_max also counts as done

            row_end = torch.where(done & (row_end < 0), grid.t_grid.shape[1], row_end)
            if done.all():
                break

            cur_end = grid.t_grid[:, -1]  # (B,)
            new_end = cur_end + chunk_duration  # (B,)
            if T_max is not None:
                new_end = torch.min(new_end, T_max)

            grid = grid.extend(
                intensity_func=intensity_func,
                t_new_end=new_end,
                ts=ts,
                num_new_points=points_per_chunk,
                ci_func=ci_func,
            )

        # Geometric continuation: the fixed-duration loop above caps the horizon at
        # ``t_start + chunk_duration * max_chunks``.  For a low-rate / heavy-tail process the CDF
        # target may not be met by then, which would truncate the grid (and bias the mean/median
        # time and the marginal type distribution).  Keep extending with a geometrically growing
        # chunk until the target is reached, then warn if it still is not.  This is a no-op when
        # the loop above already converged (the first check breaks immediately), so any sequence
        # that met ``target_cdf`` within ``max_chunks`` keeps its exact grid.  Skipped when a hard
        # ``T_max`` bounds the horizon (reaching it is a legitimate stop, not a shortfall).
        if target_total_ci is not None and T_max is None:
            chunk = chunk_duration
            for _ in range(_BUILD_UNTIL_GEOM_STEPS):
                reached = grid.ci_prefix[:, -1, :].sum(dim=1) >= target_total_ci
                if finished is not None:
                    reached = reached | finished
                row_end = torch.where(reached & (row_end < 0), grid.t_grid.shape[1], row_end)
                if bool(reached.all()):
                    break
                chunk = chunk * _BUILD_UNTIL_GEOM_GROWTH
                grid = grid.extend(
                    intensity_func=intensity_func,
                    t_new_end=grid.t_grid[:, -1] + chunk,
                    ts=ts,
                    num_new_points=points_per_chunk,
                    ci_func=ci_func,
                )
            short = grid.ci_prefix[:, -1, :].sum(dim=1) < target_total_ci
            if finished is not None:
                short = short & ~finished
            n_short = int(short.sum())
            if n_short:
                warnings.warn(
                    f"IntensityGrid.build_until did not reach target_cdf for {n_short}/{B} sequences "
                    "even after geometric extension: the next-event distribution has (near) mass at "
                    "infinity. Their mean / quantile next-event times are reported as inf; if this is "
                    "unexpected, check the data's time scaling.",
                    stacklevel=2,
                )

        n = grid.t_grid.shape[1]
        grid.row_end = torch.where(row_end < 0, n, row_end)
        return grid
