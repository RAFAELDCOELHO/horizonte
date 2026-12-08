"""Forecast comparison: Diebold-Mariano with HAC variance, HLN correction, Holm.

**Unit of the test.** Hourly losses of a D+1 forecast are strongly dependent
within an issue (24 targets share one NWP run and one synoptic state) and across
neighbouring days (weather regimes). The test therefore runs on the *daily*
series of mean loss differentials (:func:`dm_test_by_day`), one observation per
issue day, with a Newey-West (Bartlett) long-run variance. The default lag is 6
days: the daily counterpart of the ``24 * 7 - 1 = 167`` hours (6.96 days) that an
hourly test would need to span one week of regime persistence. An hourly
:func:`dm_test` stays available (``lag=167``) but the daily form is the one the
frozen protocol (``config/eval_protocol.toml``) declares.

**Small sample.** Harvey, Leybourne & Newbold (1997): the statistic is scaled by
``sqrt((n + 1 - 2h + h(h-1)/n) / n)`` and compared with Student ``t(n-1)``. With
the daily series ``h = 1`` (a D+1 issue is a one-step-ahead forecast of the daily
loss). HLN was derived for the rectangular kernel with ``h - 1`` lags; applying it
with a Bartlett kernel is the usual conservative-in-practice choice.

**Sign.** ``d_t = loss_a - loss_b``: a negative ``mean_diff`` / ``stat`` means
``a`` has the smaller loss (is better). The p-value is two-sided.

**Multiplicity.** :func:`holm_adjust` is the Holm step-down correction (controls
the family-wise error rate; uniformly more powerful than Bonferroni).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats

DEFAULT_LAG_DAYS = 6


@dataclass(frozen=True)
class DMResult:
    n: int
    lag: int
    mean_diff: float  # mean of loss_a - loss_b
    dm_stat: float  # classical DM statistic (asymptotically N(0,1))
    stat: float  # statistic used for the p-value (HLN-scaled when hln=True)
    p_value: float  # two-sided
    hln: bool


def newey_west_variance(d: ArrayLike, lag: int) -> float:
    """Bartlett-kernel long-run variance of the mean's ``sqrt(n)``-scaled error.

    ``γ_0 + 2 Σ_{l=1}^{lag} (1 - l/(lag+1)) γ_l`` with ``γ_l = (1/n) Σ d̃_t d̃_{t-l}``
    on the demeaned series; non-negative by construction.
    """
    x = np.asarray(d, dtype=float)
    n = x.size
    centred = x - x.mean()
    var: float = float(centred @ centred) / n
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - k / (lag + 1)
        var += 2.0 * weight * float(centred[k:] @ centred[:-k]) / n
    return var


def dm_test(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    *,
    lag: int = DEFAULT_LAG_DAYS,
    horizon: int = 1,
    hln: bool = True,
) -> DMResult:
    """Diebold-Mariano test of equal expected loss, HAC variance, optional HLN.

    ``lag`` is capped at ``n - 1``. Identical series give ``p = 1``. A zero
    variance with a non-zero mean gives ``p = 0``.
    """
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("loss_a and loss_b must be 1-D arrays of the same length")
    n = a.size
    if n < 2:
        raise ValueError("Diebold-Mariano needs at least 2 observations")
    d = a - b
    used = min(lag, n - 1)
    mean = float(d.mean())
    var = newey_west_variance(d, used)
    if var <= 1e-18:
        dm = 0.0 if abs(mean) < 1e-15 else float(np.sign(mean) * np.inf)
    else:
        dm = mean / np.sqrt(var / n)
    stat = dm
    if hln:
        stat = dm * np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
        p = 2.0 * stats.t.sf(abs(stat), n - 1)
    else:
        p = 2.0 * stats.norm.sf(abs(stat))
    return DMResult(n, used, mean, float(dm), float(stat), float(p), hln)


def dm_test_by_day(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    days: ArrayLike,
    *,
    lag: int = DEFAULT_LAG_DAYS,
    horizon: int = 1,
    hln: bool = True,
) -> DMResult:
    """:func:`dm_test` on the per-day mean of ``loss_a - loss_b`` (days ascending).

    ``days`` labels each hourly loss with its issue day. Days with no scored hour
    are simply absent; the lag counts scored days.
    """
    d = pd.Series(np.asarray(loss_a, float) - np.asarray(loss_b, float))
    daily = d.groupby(np.asarray(days)).mean().sort_index().to_numpy()
    return dm_test(daily, np.zeros_like(daily), lag=lag, horizon=horizon, hln=hln)


def holm_adjust(pvalues: ArrayLike, m: int | None = None) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as the input, capped at 1).

    ``m`` is the declared size of the family when it exceeds the number of tests
    actually run: the missing ones count as p = 1 (never rejected), so the
    correction cannot get lighter just because a cell had no data.
    """
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    if m is not None and m < n:
        raise ValueError(f"family m={m} is smaller than the {n} p-values given")
    if n == 0:
        return p.copy()
    m = n if m is None else m
    order = np.argsort(p, kind="stable")
    stepped = np.minimum(1.0, (m - np.arange(n)) * p[order])
    adjusted = np.empty(n)
    adjusted[order] = np.maximum.accumulate(stepped)
    return adjusted


def block_bootstrap_skill(
    loss_model: ArrayLike,
    loss_base: ArrayLike,
    days: ArrayLike,
    *,
    block: int = 7,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Skill ``1 - mean(model)/mean(base)`` with a 95 % moving-block bootstrap CI.

    The losses are averaged per issue day (the unit of the DM test) and whole
    ``block``-day runs are resampled, which keeps the weather-regime dependence
    between neighbouring days. Returns ``(skill, lo, hi)``; deterministic in ``seed``.
    """
    frame = pd.DataFrame(
        {
            "m": np.asarray(loss_model, float),
            "b": np.asarray(loss_base, float),
            "d": np.asarray(days),
        }
    )
    daily = frame.groupby("d")[["m", "b"]].mean().sort_index().to_numpy()
    n = len(daily)
    if n < block:
        raise ValueError(f"need at least block={block} days, got {n}")
    skill = 1.0 - daily[:, 0].mean() / daily[:, 1].mean()
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = daily[idx].mean(axis=1)  # (n_boot, 2)
    boot = 1.0 - means[:, 0] / means[:, 1]
    return (
        float(skill),
        float(np.percentile(boot, 2.5)),
        float(np.percentile(boot, 97.5)),
    )


__all__ = [
    "DEFAULT_LAG_DAYS",
    "DMResult",
    "block_bootstrap_skill",
    "dm_test",
    "dm_test_by_day",
    "holm_adjust",
    "newey_west_variance",
]
