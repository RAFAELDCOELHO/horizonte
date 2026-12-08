"""Probabilistic forecast metrics for quantile forecasts.

A quantile forecast predicts, for each observation, the target value at a set of
quantile levels ``τ`` (e.g. 0.1 / 0.5 / 0.9). These metrics score the sharpness
and calibration such forecasts add over a point forecast:

- :func:`crps_quantile` — the Continuous Ranked Probability Score, approximated
  from the quantile forecast. CRPS is the integral of the pinball (quantile) loss
  over ``τ``: ``CRPS = 2 ∫_0^1 ρ_τ(y, q_τ) dτ`` (Gneiting & Raftery 2007), which
  we evaluate by trapezoidal integration over the predicted quantile levels only,
  i.e. over ``[τ_min, τ_max]`` (a "central" CRPS, smaller than the full one), and
  rewards a forecast whose predictive distribution is close to the observation.
- :func:`coverage_rate` — the empirical fraction of observations that land inside
  a central prediction interval. A calibrated 10/90 interval covers ≈ 0.80.
- :func:`interval_width` — the mean width of that interval, the sharpness term
  (narrower is better, but only while coverage stays calibrated).

Full predictive distribution (the frontier-grade scoring, added after the 3-point
CRPS above proved to ignore the tails and the calibration of the delivered
interval): :func:`dense_walk_forward` rebuilds, for every issue, a 99-level
quantile function from the delivered median and the *same* residual window the
production conformal calibrator uses; :func:`crps_dense` integrates the pinball
loss over the whole of τ ∈ (0, 1); :func:`pit_values`, :func:`reliability`,
:func:`conditional_coverage` and :func:`ramp_mask` are the diagnostics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

# numpy>=2 renamed trapz -> trapezoid; fall back for older numpy.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _pinball(y: np.ndarray, q_preds: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Pinball loss per (observation, quantile): ``(n, m)``.

    ``ρ_τ(y, q) = (y - q) τ`` when ``y >= q`` else ``(q - y)(1 - τ)`` — the check
    (quantile) loss, minimized in expectation by the true ``τ``-quantile.
    """
    diff = y[:, None] - q_preds  # y - q
    return np.where(diff >= 0, diff * quantiles, -diff * (1.0 - quantiles))


def crps_quantile(y_true: ArrayLike, q_preds: ArrayLike, quantiles: ArrayLike) -> float:
    """CRPS of a quantile forecast, averaged over observations.

    ``q_preds`` is ``(n_obs, n_quantiles)`` with column ``j`` the forecast at
    ``quantiles[j]``. At least two levels are required, strictly ascending in
    ``(0, 1)`` (``ValueError`` otherwise). Each row of ``q_preds`` is sorted before
    scoring, so a crossed row (e.g. ``[8, 4, 6]``) scores like its ordered version.

    Integrates the pinball loss over ``τ`` by the trapezoidal rule and applies the
    factor 2 from ``CRPS = 2 ∫ ρ_τ dτ``. **The integral covers only
    ``[τ_min, τ_max]``**, not ``[0, 1]``: with ``τ = 0.1 / 0.5 / 0.9`` this is a
    "central 80 % CRPS": for N(0, 1) it is about 19 % below the full CRPS
    (0.460 vs 1/√π = 0.564; the tails beyond the outer levels are not scored, and
    the 3-point trapezoid is coarse: a dense grid over [0.1, 0.9] gives 0.525).
    It is comparable across forecasts scored with the same levels, not with a
    full-range CRPS.
    """
    true = np.asarray(y_true, dtype=float)
    preds = np.asarray(q_preds, dtype=float)
    taus = np.asarray(quantiles, dtype=float)
    if true.size == 0:
        raise ValueError("metrics require at least one observation")
    if preds.ndim != 2 or preds.shape[0] != true.shape[0]:
        raise ValueError(
            f"q_preds must be (n_obs, n_quantiles) with n_obs={true.shape[0]}, "
            f"got {preds.shape}"
        )
    if preds.shape[1] != taus.shape[0]:
        raise ValueError(
            f"q_preds has {preds.shape[1]} quantile columns but {taus.shape[0]} "
            "quantile levels were given"
        )

    if taus.ndim != 1 or taus.shape[0] < 2:
        raise ValueError("crps_quantile needs at least 2 quantile levels")
    if not np.all(np.diff(taus) > 0):
        raise ValueError("quantile levels must be strictly ascending")

    losses = _pinball(true, np.sort(preds, axis=1), taus)  # (n, m)
    per_obs_crps = 2.0 * _trapezoid(losses, taus, axis=1)
    return float(np.mean(per_obs_crps))


def coverage_rate(y_true: ArrayLike, q_low: ArrayLike, q_high: ArrayLike) -> float:
    """Empirical coverage: fraction of observations within ``[q_low, q_high]``.

    Endpoints count as covered. For a calibrated central 10/90 interval this is
    ≈ 0.80; below target means the interval is too narrow (over-confident), above
    means too wide.
    """
    true = np.asarray(y_true, dtype=float)
    low = np.asarray(q_low, dtype=float)
    high = np.asarray(q_high, dtype=float)
    if not (true.shape == low.shape == high.shape):
        raise ValueError("y_true, q_low, q_high must share the same shape")
    if true.size == 0:
        raise ValueError("metrics require at least one observation")
    inside = (true >= low) & (true <= high)
    return float(np.mean(inside))


def calibration_plot_data(
    y_true: ArrayLike, q_preds: ArrayLike, quantile_levels: ArrayLike
) -> dict[float, float]:
    """Reliability-diagram data: empirical coverage at each nominal quantile level.

    For each level ``τ`` returns ``P(y <= q_τ)`` — the fraction of observations at
    or below the predicted ``τ``-quantile. A calibrated forecast lands on the
    diagonal (``empirical ≈ τ``); the central 10/90 interval's coverage is
    ``value[0.9] - value[0.1]`` (calibrated ≈ 0.80). Returns ``{level: coverage}``.
    """
    true = np.asarray(y_true, dtype=float)
    preds = np.asarray(q_preds, dtype=float)
    levels = np.asarray(quantile_levels, dtype=float)
    if preds.ndim != 2 or preds.shape[0] != true.shape[0]:
        raise ValueError(
            f"q_preds must be (n_obs, n_quantiles) with n_obs={true.shape[0]}, "
            f"got {preds.shape}"
        )
    if preds.shape[1] != levels.shape[0]:
        raise ValueError("q_preds columns must match the number of quantile levels")
    return {
        float(level): float(np.mean(true <= preds[:, j]))
        for j, level in enumerate(levels)
    }


def interval_width(q_low: ArrayLike, q_high: ArrayLike) -> float:
    """Mean width ``q_high - q_low`` of the prediction interval (sharpness)."""
    low = np.asarray(q_low, dtype=float)
    high = np.asarray(q_high, dtype=float)
    if low.shape != high.shape:
        raise ValueError("q_low and q_high must share the same shape")
    if low.size == 0:
        raise ValueError("metrics require at least one observation")
    return float(np.mean(high - low))


# --------------------------------------------------------------------------
# Full predictive distribution
# --------------------------------------------------------------------------

#: 99 equally spaced levels ``i/100``: 100 cells of probability 0.01 each.
DENSE_LEVELS = np.arange(1, 100) / 100.0


def predictive_quantiles(
    median: ArrayLike,
    offsets: ArrayLike,
    *,
    spread: ArrayLike | None = None,
    floor: float | None = 0.0,
) -> np.ndarray:
    """Quantile function ``q_τ = max(q50 + spread · offset_τ, floor)``, ``(n, m)``.

    ``offsets`` are the empirical quantiles of the calibration residuals
    ``y - q50`` (``(n, m)``, one row per forecast); ``spread`` multiplies them
    back when the calibrator scored a row on a normalised scale (sunrise hours).
    ``floor=0`` encodes ``generation >= 0`` exactly as the production interval
    clips its lower end. Rows are sorted so the result is a valid quantile
    function. NaN offsets (no residual yet for that group) stay NaN.
    """
    q50 = np.asarray(median, dtype=float)[:, None]
    off = np.asarray(offsets, dtype=float)
    scale = 1.0 if spread is None else np.asarray(spread, dtype=float)[:, None]
    q = q50 + scale * off
    if floor is not None:
        q = np.maximum(q, floor)
    return np.sort(q, axis=1)  # NaN rows stay NaN (sorted to the end)


def aligned_quantiles(
    median: ArrayLike,
    offsets: ArrayLike,
    low: ArrayLike,
    high: ArrayLike,
    levels: ArrayLike = DENSE_LEVELS,
    *,
    spread: ArrayLike | None = None,
    floor: float | None = 0.0,
) -> np.ndarray:
    """Window distribution warped so that it reproduces the DELIVERED interval.

    Piecewise-linear warp of the window quantile offsets ``d_τ = s·(Q_τ - Q_0.5)``
    (``s`` = ``spread``): the lower half (τ < 0.5) is scaled by
    ``(low - q50) / d_0.1`` and the upper half by ``(high - q50) / d_0.9``, so that

    * level 0.1 is exactly ``low`` (the delivered ``conf_lo``),
    * level 0.5 is exactly the delivered ``median``,
    * level 0.9 is exactly ``high`` (``conf_hi``),

    and the shape between and beyond the anchors is the window's own. The result
    is clipped at ``floor`` (generation >= 0) and sorted, so it is monotone. If a
    half of the window has no spread (``d`` = 0, e.g. all residuals equal) the
    half falls back to a linear ramp from the median to the anchor, and a
    delivered bound equal to the median collapses that half onto the median.
    Rows with NaN or infinite anchors, or a NaN window, give NaN rows.
    ``levels`` must contain 0.1, 0.5 and 0.9.
    """
    lv = np.asarray(levels, dtype=float)
    idx = {}
    for t in (0.1, 0.5, 0.9):
        hit = np.flatnonzero(np.isclose(lv, t))
        if hit.size != 1:
            raise ValueError(f"levels must contain {t}")
        idx[t] = int(hit[0])
    q50 = np.asarray(median, dtype=float)[:, None]
    lo = np.asarray(low, dtype=float)[:, None]
    hi = np.asarray(high, dtype=float)[:, None]
    scale = 1.0 if spread is None else np.asarray(spread, dtype=float)[:, None]
    off = scale * np.asarray(offsets, dtype=float)
    d = off - off[:, idx[0.5] : idx[0.5] + 1]
    lower, upper = lv < 0.5, lv > 0.5

    def shape(d_anchor: np.ndarray, ramp: np.ndarray) -> np.ndarray:
        # fraction of the anchor offset reached at each level (linear ramp if flat)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = d / d_anchor
        return np.where(np.abs(d_anchor) > 1e-12, g, ramp)

    out = np.broadcast_to(q50, d.shape).copy()
    ramp_lo = (0.5 - lv)[None, :] / 0.4
    ramp_hi = (lv - 0.5)[None, :] / 0.4
    g_lo = shape(d[:, idx[0.1] : idx[0.1] + 1], ramp_lo)
    g_hi = shape(d[:, idx[0.9] : idx[0.9] + 1], ramp_hi)
    with np.errstate(invalid="ignore"):  # inf bounds are masked to NaN below
        out[:, lower] = (q50 + (lo - q50) * g_lo)[:, lower]
        out[:, upper] = (q50 + (hi - q50) * g_hi)[:, upper]
    if floor is not None:
        out = np.maximum(out, floor)
    out = np.sort(out, axis=1)
    # exact anchors (the multiplication above can be off by one ulp)
    out[:, idx[0.1]] = np.maximum(lo[:, 0], floor) if floor is not None else lo[:, 0]
    out[:, idx[0.5]] = q50[:, 0]
    out[:, idx[0.9]] = hi[:, 0]
    out = np.sort(out, axis=1)
    bad = ~np.isfinite(np.c_[lo, hi, q50]).all(axis=1) | np.isnan(d).any(axis=1)
    out[bad] = np.nan
    return out


def realign_to_served(
    dense: ArrayLike,
    median: ArrayLike,
    offsets: ArrayLike,
    low: ArrayLike,
    high: ArrayLike,
    levels: ArrayLike = DENSE_LEVELS,
) -> tuple[np.ndarray, np.ndarray]:
    """``(grid, served)``: ``dense`` with each row that has a finite SERVED interval
    (``low``/``high``: the q10/q90 of the locked file) re-aligned to it by
    :func:`aligned_quantiles` with the row's window ``offsets`` (its shape); the other
    rows keep ``dense`` (the replay). ``served`` marks the re-aligned rows.

    A holdout is scored on what was served, not on an interval replayed today: a
    refit rewrites the calibration seed and the ONS revises the realized, so the
    replay can move the band (H112).
    """
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    served = np.isfinite(low) & np.isfinite(high)
    grid = np.array(dense, dtype=float, copy=True)
    if served.any():
        grid[served] = aligned_quantiles(
            np.asarray(median, dtype=float)[served],
            np.asarray(offsets, dtype=float)[served],
            low[served],
            high[served],
            levels,
        )
    return grid, served


class _DenseRecorder:
    """Calibrator wrapper: same ``update``/``interval``, also records the window.

    ``conformalize`` drives it exactly as it drives the bare calibrator, so the
    residual window behind every dense quantile is by construction the one that
    produced the delivered interval (same hours, same ``obs_cutoff`` rule, same
    length). Only :class:`models.d1.MondrianMedian` keeps the window this class
    reads (``_residuals`` per target hour, ``_spread`` for normalised hours).
    """

    def __init__(self, inner: Any, levels: np.ndarray) -> None:
        self.inner = inner
        self.levels = levels
        # per interval() call: rows' index, median, spread, window offsets, lo, hi.
        # predictive/aligned quantiles are row-wise, so they run once over all rows.
        self._parts: list[tuple[pd.Index, ...]] = []

    def update(self, rows: pd.DataFrame) -> None:
        self.inner.update(rows)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.inner.interval(rows)
        hours = rows["hour"].to_numpy(int)
        table: dict[int, np.ndarray] = {}
        by_length: dict[int, list[tuple[int, np.ndarray]]] = {}
        for hour in np.unique(hours):
            window = self.inner._residuals.get(int(hour))
            if window:
                by_length.setdefault(len(window), []).append(
                    (int(hour), np.fromiter(window, float))
                )
            else:
                table[int(hour)] = np.full(len(self.levels), np.nan)
        for items in by_length.values():  # one np.quantile per window length
            stacked = np.quantile(
                np.stack([values for _, values in items]), self.levels, axis=1
            ).T
            for (hour, _), offsets in zip(items, stacked, strict=True):
                table[hour] = offsets
        self._parts.append(
            (
                rows.index,
                rows["q0.5"].to_numpy(float),
                self.inner._spread(rows),
                np.vstack([table[int(h)] for h in hours]),
                lo,
                hi,
            )
        )
        return lo, hi

    def distributions(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """``(window, aligned)`` dense quantiles of every recorded row."""
        index = self._parts[0][0].append([part[0] for part in self._parts[1:]])
        median, spread, offsets, lo, hi = (
            np.concatenate([part[i] for part in self._parts]) for i in range(1, 6)
        )
        dense = predictive_quantiles(median, offsets, spread=spread)
        aligned = aligned_quantiles(median, offsets, lo, hi, self.levels, spread=spread)
        return (
            pd.DataFrame(dense, index=index, columns=self.levels),
            pd.DataFrame(aligned, index=index, columns=self.levels),
        )


def dense_walk_forward(
    raw: pd.DataFrame, calibrator: Any, levels: ArrayLike = DENSE_LEVELS
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Production conformal pass that also returns the dense predictive quantiles.

    ``raw`` is what ``models.d1.conformalize`` takes (``issue_date``, ``hour``,
    ``target_time``, ``y``, ``q0.1/0.5/0.9``; unique index). Returns
    ``(conformalized, aligned, window)``, the last two ``(n, len(levels))`` with
    columns = levels, aligned to ``raw.index``. ``conformalized`` is exactly
    ``conformalize(raw, calibrator)`` (``conf_lo``/``conf_hi``).

    **Window distribution** (``window``, a diagnostic). For a row issued on day D,
    target hour h, with ``W = {(y - q50)/s}`` the last (up to 60) *already
    observed* residuals of hour h (``s`` = the model's own q10-q90 spread at the
    normalised sunrise hours, else 1): ``q_τ = max(q50 + s · Q_τ(W), 0)`` with
    ``Q_τ`` the linearly interpolated empirical quantile. Its 10-90 interval
    covers less than the delivered one (finite-sample ranks and ACI widen the
    latter).

    **Aligned distribution** (``aligned``, the primary one, what is delivered):
    the window distribution warped by :func:`aligned_quantiles` so that levels
    0.1 / 0.5 / 0.9 are exactly ``conf_lo`` / the delivered q50 / ``conf_hi``.
    Its 10-90 coverage therefore equals the delivered interval's.
    """
    from models.d1 import conformalize

    lv = np.asarray(levels, dtype=float)
    recorder = _DenseRecorder(calibrator, lv)
    out = conformalize(raw, recorder)
    window, aligned = recorder.distributions()
    window, aligned = window.reindex(raw.index), aligned.reindex(raw.index)
    return out.reindex(raw.index), aligned, window


def _validated(y: ArrayLike, q: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y, dtype=float)
    preds = np.asarray(q, dtype=float)
    if true.size == 0:
        raise ValueError("metrics require at least one observation")
    if preds.ndim != 2 or preds.shape[0] != true.shape[0]:
        raise ValueError(f"q must be (n_obs, n_levels) with n_obs={true.shape[0]}")
    return true, preds


def crps_dense_per_obs(
    y: ArrayLike, q: ArrayLike, levels: ArrayLike = DENSE_LEVELS
) -> np.ndarray:
    """Full CRPS of each observation: ``2 ∫_0^1 ρ_τ(y, q_τ) dτ`` (Gneiting-Raftery).

    ``q`` is ``(n, m)`` at ``levels`` (default :data:`DENSE_LEVELS`). The
    trapezoid runs over the grid padded with ``τ = 0`` and ``τ = 1`` where the
    quantile is held at the outermost one, so the whole of ``(0, 1)`` is covered
    (a dense-grid CRPS of N(0,1) is 0.5641 vs the closed form 1/√π = 0.5642).
    A point forecast (all levels equal) scores ``|y - x|`` exactly. Rows with a
    NaN quantile give NaN.
    """
    true, preds = _validated(y, q)
    lv = np.asarray(levels, dtype=float)
    padded = np.concatenate(
        [preds[:, :1], np.sort(preds, axis=1), preds[:, -1:]], axis=1
    )
    taus = np.concatenate([[0.0], lv, [1.0]])
    return 2.0 * _trapezoid(_pinball(true, padded, taus), taus, axis=1)


def crps_dense(y: ArrayLike, q: ArrayLike, levels: ArrayLike = DENSE_LEVELS) -> float:
    """Mean of :func:`crps_dense_per_obs` over the observations (NaN rows skipped)."""
    return float(np.nanmean(crps_dense_per_obs(y, q, levels)))


def pinball_by_level(
    y: ArrayLike, q: ArrayLike, levels: ArrayLike = DENSE_LEVELS
) -> np.ndarray:
    """Mean pinball loss at each quantile level, ``(m,)`` (NaN rows skipped)."""
    true, preds = _validated(y, q)
    return np.nanmean(_pinball(true, preds, np.asarray(levels, dtype=float)), axis=0)


def pit_values(y: ArrayLike, q: ArrayLike, *, seed: int = 0) -> np.ndarray:
    """Randomised PIT of each observation under the quantile function ``q``.

    ``q`` is ``(n, m)`` at the equally spaced levels ``i/(m+1)``: ``m+1`` cells
    of equal mass. The PIT is ``(k + U · (k' - k + 1)) / (m + 1)`` with ``k`` the
    number of quantiles strictly below ``y``, ``k'`` the number at or below it and
    ``U ~ Uniform(0, 1)`` (seeded). The jitter spreads ties (the point mass at 0
    MW of night solar or a calm wind farm) so a calibrated forecast gives a flat
    histogram. Rows with a NaN observation or quantile give NaN.
    """
    true, preds = _validated(y, q)
    preds = np.sort(preds, axis=1)
    below = (preds < true[:, None]).sum(axis=1)
    at_or_below = (preds <= true[:, None]).sum(axis=1)
    u = np.random.default_rng(seed).uniform(size=true.shape[0])
    pit = (below + u * (at_or_below - below + 1)) / (preds.shape[1] + 1)
    bad = np.isnan(true) | np.isnan(preds).any(axis=1)
    return np.where(bad, np.nan, pit)


def pit_histogram(pit: ArrayLike, bins: int = 10) -> np.ndarray:
    """Share of PIT values per equal-width bin (sums to 1; uniform = 1/bins)."""
    values = np.asarray(pit, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        raise ValueError("metrics require at least one observation")
    counts, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
    return counts / values.size


def reliability(pit: ArrayLike, levels: ArrayLike) -> np.ndarray:
    """Reliability curve: observed ``P(y <= q_τ)`` = ``mean(PIT <= τ)`` per level."""
    values = np.asarray(pit, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        raise ValueError("metrics require at least one observation")
    return np.array([float(np.mean(values <= t)) for t in np.asarray(levels, float)])


def pit_uniformity(
    pit: ArrayLike,
    days: ArrayLike,
    *,
    levels: ArrayLike,
    bins: int = 10,
    block: int = 7,
    n_boot: int = 1000,
    grid: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Formal uniformity test of the PIT and the reliability curve with 95 % CIs.

    Two statistics: Kolmogorov-Smirnov ``sup_t |F(t) - t|`` (exact, from the sorted
    PIT) and Pearson's chi-square over ``bins`` equal-width bins. The hours of one
    issue day share the weather, so the iid p-values (``*_p_iid``, scipy) are
    anticonservative; the ``*_p_block`` ones come from a circular moving-block
    bootstrap of whole issue days (``block`` neighbouring days in sorted order; a gap
    in the calendar is closed, not skipped), centred: the null law of
    the deviation from uniform is approximated by that of the resampled curve around
    the observed one (KS on a ``grid``-point grid). Reliability ``P(PIT <= τ)`` per
    level gets the bootstrap percentile interval (``rel_lo``/``rel_hi``) and ``band``
    is the half-width of the simultaneous 95 % band around the whole ECDF. NaN PITs
    are dropped; deterministic in ``seed``. Approximate: a persistence between days
    longer than ``block`` makes ``*_p_block`` and ``band`` optimistic (a Monte Carlo
    with AR(1) 0.7 between days rejected 1/40 at 5 % with ``block=7`` and 16/40 with
    ``block=1``; a reviewer's longer run measured 10-18 % with ``block=7``).
    """
    from scipy import stats

    values = np.asarray(pit, dtype=float)
    labels = np.asarray(days)
    if values.shape != labels.shape:
        raise ValueError("pit and days must have the same shape")
    keep = ~np.isnan(values)
    values, labels = values[keep], labels[keep]
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("PIT values must lie in [0, 1]")
    _, day = np.unique(labels, return_inverse=True)  # sorted days, gaps closed
    n_days, n = int(day.max()) + 1 if values.size else 0, values.size
    if n_days < block:
        raise ValueError(f"need at least block={block} days, got {n_days}")
    lev = np.asarray(levels, dtype=float)
    ts = np.arange(1, grid) / grid

    def per_day(points: np.ndarray) -> np.ndarray:  # (n_days, len(points)) counts
        hit = (values[:, None] <= points[None, :]).astype(float)
        out = np.zeros((n_days, points.size))
        np.add.at(out, day, hit)
        return out

    cnt = np.bincount(day, minlength=n_days).astype(float)
    cum, rel_day = per_day(ts), per_day(lev)
    bin_day = np.zeros((n_days, bins))
    np.add.at(bin_day, (day, np.minimum((values * bins).astype(int), bins - 1)), 1.0)
    share = bin_day.sum(axis=0) / n
    chi2 = float(n * bins * np.sum((share - 1.0 / bins) ** 2))
    curve = cum.sum(axis=0) / n
    ks_grid = float(np.max(np.abs(curve - ts)))

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, size=(n_boot, n_blocks))  # circular: every day
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n_days]
    idx %= n_days  # equally likely, the ends included
    weight = np.zeros((n_boot, n_days))
    np.add.at(weight, (np.repeat(np.arange(n_boot), n_days), idx.ravel()), 1.0)
    total = (weight @ cnt)[:, None]
    dev_ks = np.max(np.abs(weight @ cum / total - curve), axis=1)
    dev_chi2 = n * bins * np.sum((weight @ bin_day / total - share) ** 2, axis=1)
    rel_boot = weight @ rel_day / total
    return {
        "n": int(n),
        "n_days": n_days,
        "ks": float(stats.kstest(values, "uniform").statistic),
        "ks_p_iid": float(stats.kstest(values, "uniform").pvalue),
        "ks_p_block": float((1 + np.sum(dev_ks >= ks_grid)) / (1 + n_boot)),
        "chi2": chi2,
        "chi2_p_iid": float(stats.chi2.sf(chi2, bins - 1)),
        "chi2_p_block": float((1 + np.sum(dev_chi2 >= chi2)) / (1 + n_boot)),
        "band": float(np.percentile(dev_ks, 95)),
        "levels": lev,
        "reliability": rel_day.sum(axis=0) / n,
        "rel_lo": np.percentile(rel_boot, 2.5, axis=0),
        "rel_hi": np.percentile(rel_boot, 97.5, axis=0),
    }


def pit_summary(pit: ArrayLike, groups: ArrayLike, bins: int = 10) -> pd.DataFrame:
    """PIT diagnostics per group, reusing :func:`pit_histogram` and :func:`reliability`.

    One row per group label (sorted). Columns: ``n`` (non-NaN PIT values), ``b1`` to
    ``b<bins>`` (share per equal-width bin; uniform = 1/bins), ``max_dev`` (largest
    ``|share - 1/bins|``), ``worst_bin`` (1-based bin of that deviation) and
    ``p_le_q50`` (``P(y <= q50)`` = ``mean(PIT <= 0.5)``; calibrated = 0.5).
    """
    values = np.asarray(pit, dtype=float)
    labels = np.asarray(groups)
    if values.shape != labels.shape:
        raise ValueError("pit and groups must have the same shape")
    rows = {}
    for g in np.unique(labels):
        sel = values[labels == g]
        sel = sel[~np.isnan(sel)]
        hist = pit_histogram(sel, bins=bins)  # raises when the group is all NaN
        dev = np.abs(hist - 1.0 / bins)
        rows[g] = {
            "n": sel.size,
            **{f"b{i + 1}": hist[i] for i in range(bins)},
            "max_dev": float(dev.max()),
            "worst_bin": int(dev.argmax()) + 1,
            "p_le_q50": float(reliability(sel, [0.5])[0]),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def ramp_mask(
    y: ArrayLike,
    day: ArrayLike,
    hour: ArrayLike,
    *,
    quantile: float = 0.9,
    horizon: int = 3,
) -> np.ndarray:
    """Ramp hours: ``|y_t - y_{t-horizon}|`` (same target day) at or above its
    ``quantile``-quantile (default: the top decile of the 3 h change) and non-zero.

    The change is taken within each ``day`` ordered by ``hour`` (the first
    ``horizon`` hours of a day have none and are never flagged). Pass only the
    rows to be ranked (e.g. daylight rows for solar) so the threshold is theirs.
    """
    frame = pd.DataFrame(
        {"y": np.asarray(y, float), "day": np.asarray(day), "hour": np.asarray(hour)}
    )
    frame["pos"] = np.arange(len(frame))
    frame = frame.sort_values(["day", "hour"])
    change = frame.groupby("day")["y"].diff(horizon).abs()
    threshold = change.quantile(quantile)
    flagged = ((change >= threshold) & (change > 0)).to_numpy()
    out = np.zeros(len(frame), dtype=bool)
    out[frame["pos"].to_numpy()] = flagged
    return out


def interval_score(
    y: ArrayLike, lo: ArrayLike, hi: ArrayLike, alpha: float
) -> np.ndarray:
    """Interval (Winkler) score of the central ``1 - alpha`` interval, per observation.

    Gneiting & Raftery (2007, eq. 43): ``(hi - lo) + (2/alpha)(lo - y) 1{y < lo}
    + (2/alpha)(y - hi) 1{y > hi}``: width plus a penalty ``2/alpha`` times the
    miss. It equals ``(2/alpha)`` times the sum of the pinball losses at
    ``alpha/2`` and ``1 - alpha/2``. Lower is better; same unit as ``y``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y_, lo_, hi_ = (np.asarray(v, dtype=float) for v in (y, lo, hi))
    if np.any(lo_ > hi_):
        raise ValueError("interval has lo > hi")
    k = 2.0 / alpha
    return (hi_ - lo_) + k * np.maximum(lo_ - y_, 0.0) + k * np.maximum(y_ - hi_, 0.0)


def crps_by_lead(
    crps: ArrayLike, lead_hours: ArrayLike, *, block: int = 1, origin: int | None = None
) -> pd.DataFrame:
    """Mean per-observation CRPS by lead time (hours from issue to target).

    ``lead_hours`` labels each CRPS; leads are grouped in blocks of ``block``
    hours counted from ``origin`` (default: the smallest lead), labelled
    ``"a–b h"``. NaN losses are skipped and empty blocks are absent. Columns:
    ``crps`` (mean) and ``n``.
    """
    loss = np.asarray(crps, dtype=float)
    lead = np.asarray(lead_hours, dtype=int)
    if loss.shape != lead.shape:
        raise ValueError("crps and lead_hours must have the same shape")
    start0 = int(lead.min()) if origin is None else origin
    first = start0 + ((lead - start0) // block) * block
    frame = pd.DataFrame({"first": first, "crps": loss}).dropna()
    out = frame.groupby("first")["crps"].agg(crps="mean", n="count").sort_index()
    out.index = [f"{a}–{a + block - 1} h" for a in out.index]
    return out


def conditional_coverage(
    y: ArrayLike, low: ArrayLike, high: ArrayLike, groups: pd.Series | ArrayLike
) -> pd.DataFrame:
    """Coverage of ``[low, high]`` per group: columns ``n`` and ``coverage``.

    Rows with a NaN bound or observation are dropped. Index = group label.
    """
    y_ = np.asarray(y, float)
    lo_ = np.asarray(low, float)
    hi_ = np.asarray(high, float)
    ok = ~(np.isnan(y_) | np.isnan(lo_) | np.isnan(hi_))
    hit = ((y_ >= lo_) & (y_ <= hi_)).astype(float)
    frame = pd.DataFrame({"g": np.asarray(groups)[ok], "hit": hit[ok]})
    out = frame.groupby("g", observed=True)["hit"].agg(n="count", coverage="mean")
    out.index.name = None
    return out


__all__ = [
    "DENSE_LEVELS",
    "crps_quantile",
    "coverage_rate",
    "interval_width",
    "calibration_plot_data",
    "predictive_quantiles",
    "aligned_quantiles",
    "realign_to_served",
    "dense_walk_forward",
    "crps_dense",
    "crps_dense_per_obs",
    "pinball_by_level",
    "pit_values",
    "pit_histogram",
    "reliability",
    "pit_uniformity",
    "pit_summary",
    "ramp_mask",
    "conditional_coverage",
    "interval_score",
    "crps_by_lead",
]
