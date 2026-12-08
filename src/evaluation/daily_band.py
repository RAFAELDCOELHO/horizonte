"""Day-level readings of a forecast: the energy band, how normal the day is, the change.

Everything here works on the energy of a whole UTC-3 day (a day counts only with
24 hourly values), never on sums of hourly quantiles (those do not give a quantile
of the total).

* ``band_table`` / ``energy_band``: the P10-P90 band of the day's energy, the method
  of ``scripts/plants_week.py``: daily residual ``r = sum(realized) - sum(q50)``;
  band = the day's ``q50`` + quantiles of ``r`` over the last 90 closed days. The
  tail level is not fixed at 10 %: for each day it is the one whose band would have
  hit closest to 80 % over the previous 365 days (past data only), and the coverage
  reported is the hit rate of the bands *as issued* (level and band both chosen
  before the day), over the last 365 days. Nothing here reads the evaluated day.
* ``typical_range``: where the forecast energy sits among the realized days of the
  same time of year (+-15 days, every closed year).
* ``sold_quantiles``: the 19 quantiles (p5..p95) of the day's energy, the same 90-day
  residual window as the band, for the "I have X MWh sold" reading.
* ``bias_reading`` / ``hour_profile``: ``sum(realized - q50) / sum(q50)`` with a
  block-bootstrap CI, and the error per hour of the day, on whole days only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from evaluation.significance import block_bootstrap_skill

WINDOW_DAYS = 90  # residual window of the band (plants_week.BAND_WINDOW_DAYS)
MIN_DAYS = 60  # fewer known residuals / coverage days than this: no band shown
COVERAGE_DAYS = 365  # look-back that picks the tail level and measures the coverage
NOMINAL = 0.80
GAP_DAYS = 2  # issue D (13 h) targets D+1; the newest realized day it knows is D-1
TAILS = tuple(round(float(p), 2) for p in np.arange(0.14, 0.0199, -0.01))
DEFAULT_TAIL = 0.10  # until 60 days of hits exist to choose from
HALF_WINDOW = 15
TYPICAL_MIN_DAYS = 45
LAST_YEAR_MIN_DAYS = 15
SCALE_DAYS = 365  # capacity proxy: trailing max of the hourly series (as the models)
SCALE_MIN_DAYS = 300
SOLD_LEVELS = tuple(range(5, 100, 5))  # percent: p5..p95, 19 values, no extrapolation
BIAS_MIN_DAYS = 7  # the bootstrap's block: fewer days give no interval
# below two blocks the moving-block bootstrap has a handful of distinct resamples
# (one at n == block): the CI is published but not read as an interval
BIAS_CI_MIN_DAYS = 2 * BIAS_MIN_DAYS
HOUR_MIN_DAYS = 30  # fewer days than this and an hour's error is mostly weather luck
DAYLIGHT_SHARE = 0.25  # a solar hour is "strong sun" above 25 % of the peak hour's mean


def daily_energy(hourly: pd.Series, full_hours: int = 24) -> pd.Series:
    """Sum per UTC-3 day (naive date index), only days with ``full_hours`` values."""
    hourly = hourly.dropna()
    if hourly.empty:
        return hourly
    days = hourly.index.normalize().tz_localize(None)
    grouped = hourly.groupby(days)
    out = grouped.sum()
    return out[grouped.count() >= full_hours]


def daily_residuals(q50_hourly: pd.Series, realized_hourly: pd.Series) -> pd.Series:
    """``sum(realized) - sum(q50)`` per target day complete in both (naive dates)."""
    both = pd.concat(
        [daily_energy(realized_hourly), daily_energy(q50_hourly)],
        axis=1,
        join="inner",
        sort=True,
    )
    return (both.iloc[:, 0] - both.iloc[:, 1]).rename("r")


def band_table(resid: pd.Series) -> pd.DataFrame:
    """Per target day: band (``lo``, ``hi``), ``tail``, ``n_days``, ``coverage``.

    Every value on row ``d`` uses residuals of days <= ``d - GAP_DAYS`` only
    (rolling windows shifted by the gap), so any row can be read at issue time. The
    table runs a few days past the newest residual, for the days still to come.
    """
    if resid.empty:
        return pd.DataFrame()
    days = pd.date_range(resid.index.min(), resid.index.max() + pd.Timedelta(days=6))
    r = resid.reindex(days)
    roll = r.rolling(WINDOW_DAYS, min_periods=MIN_DAYS)
    count = roll.count().shift(GAP_DAYS)
    lo = {p: roll.quantile(p).shift(GAP_DAYS) for p in TAILS}
    hi = {p: roll.quantile(1 - p).shift(GAP_DAYS) for p in TAILS}
    hits = pd.DataFrame(
        {
            p: ((r >= lo[p]) & (r <= hi[p])).where(lo[p].notna() & r.notna())
            for p in TAILS
        }
    ).astype(float)
    # level chosen on hits known before the day: the one closest to NOMINAL
    past = hits.rolling(COVERAGE_DAYS, min_periods=MIN_DAYS).mean().shift(GAP_DAYS)
    gap = (past - NOMINAL).abs().fillna(np.inf).to_numpy()
    col = np.where(
        np.isfinite(gap).any(axis=1), gap.argmin(axis=1), TAILS.index(DEFAULT_TAIL)
    )
    tail = pd.Series(np.array(TAILS)[col], index=days)
    lo_m = pd.DataFrame(lo).to_numpy()
    hi_m = pd.DataFrame(hi).to_numpy()
    rows = np.arange(len(days))
    hit_p = pd.Series(hits.to_numpy()[rows, col], index=days)
    cover = hit_p.rolling(COVERAGE_DAYS, min_periods=MIN_DAYS).mean().shift(GAP_DAYS)
    n_cov = hit_p.rolling(COVERAGE_DAYS, min_periods=MIN_DAYS).count().shift(GAP_DAYS)
    return pd.DataFrame(
        {
            "lo": lo_m[rows, col],
            "hi": hi_m[rows, col],
            "tail": tail,
            "n_days": count,
            "coverage": cover,
            "coverage_days": n_cov,
        },
        index=days,
    )


def energy_band(
    table: pd.DataFrame, target_day: pd.Timestamp, q50_mwh: float
) -> dict | None:
    """The band contract for one day, or ``None`` without 60 residual days and a
    measured coverage. ``q10_mwh``/``q90_mwh`` are absolute MWh of the day."""
    day = pd.Timestamp(target_day).normalize()
    if table.empty or day not in table.index or not np.isfinite(q50_mwh):
        return None
    row = table.loc[day]
    if not (row["n_days"] >= MIN_DAYS and row["coverage_days"] >= MIN_DAYS):
        return None
    return {
        "q10_mwh": round(max(0.0, q50_mwh + float(row["lo"])), 1),
        "q90_mwh": round(max(0.0, q50_mwh + float(row["hi"])), 1),
        "n_days": int(row["n_days"]),
        "coverage": round(float(row["coverage"]), 3),
        "window_days": WINDOW_DAYS,
        "coverage_days": int(row["coverage_days"]),
        "tail": float(row["tail"]),
    }


def sold_quantiles(
    resid: pd.Series, target_day: pd.Timestamp, q50_mwh: float
) -> dict | None:
    """p5..p95 of the day's energy in absolute MWh: the day's ``q50`` plus the
    quantiles of the daily residuals of the ``WINDOW_DAYS`` days ending ``GAP_DAYS``
    before the target (the window of ``band_table``; the newest day it may read is
    the one already published when the forecast was issued). ``None`` below
    ``MIN_DAYS`` residuals. Energy is floored at 0. Raw empirical quantiles: the
    tail level of the band is not applied here.
    """
    day = pd.Timestamp(target_day).normalize()
    if resid.empty or not np.isfinite(q50_mwh):
        return None
    end = day - pd.Timedelta(days=GAP_DAYS)
    window = resid[
        (resid.index <= end) & (resid.index > end - pd.Timedelta(days=WINDOW_DAYS))
    ]
    if len(window) < MIN_DAYS:
        return None
    levels = [p / 100 for p in SOLD_LEVELS]
    q = np.quantile(window.to_numpy(float), levels)
    return {
        "levels": list(SOLD_LEVELS),
        "mwh": [round(max(0.0, float(q50_mwh + v)), 1) for v in q],
        "n_days": int(len(window)),
        "window_days": WINDOW_DAYS,
    }


def full_day_pairs(q50_hourly: pd.Series, realized_hourly: pd.Series) -> pd.DataFrame:
    """Hourly ``y`` (realized) and ``q50`` on the days complete in both."""
    both = pd.concat(
        [
            realized_hourly[~realized_hourly.index.duplicated()].rename("y"),
            q50_hourly[~q50_hourly.index.duplicated()].rename("q50"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if both.empty:
        return both
    days = both.index.normalize().tz_localize(None)
    return both[both.groupby(days)["y"].transform("size") >= 24].sort_index()


def _day_keys(pairs: pd.DataFrame) -> pd.DatetimeIndex:
    return pairs.index.normalize().tz_localize(None)


def bias_reading(pairs: pd.DataFrame, last_days: int | None = None) -> dict | None:
    """``sum(y - q50) / sum(q50)`` in %, 95 % moving-block CI (the shared bootstrap).

    The bootstrap's "skill" ``1 - mean(y)/mean(q50)`` (per day) is exactly minus the
    bias, so the interval is its mirror; same as ``monthly_report._bias``. Positive:
    the realized ran above the forecast. ``last_days`` keeps the newest target days.
    ``None`` below ``BIAS_MIN_DAYS`` days or without forecast energy.
    """
    if pairs.empty:
        return None
    keys = _day_keys(pairs)
    if last_days is not None:
        keep = keys > keys.max() - pd.Timedelta(days=last_days)
        pairs, keys = pairs[keep], keys[keep]
    n_days = int(keys.nunique())
    forecast = float(pairs["q50"].sum())
    if n_days < BIAS_MIN_DAYS or forecast <= 0:
        return None
    skill, low, high = block_bootstrap_skill(pairs["y"], pairs["q50"], keys.to_numpy())
    return {
        "bias_pct": round(-skill * 100, 1),
        "bias_ci": [round(-high * 100, 1), round(-low * 100, 1)],
        "ci_estimable": n_days >= BIAS_CI_MIN_DAYS,
        "n_days": n_days,
        "from": f"{keys.min():%Y-%m-%d}",
        "to": f"{keys.max():%Y-%m-%d}",
        "forecast_mwh": round(forecast, 1),
        "realized_mwh": round(float(pairs["y"].sum()), 1),
    }


def hour_profile(pairs: pd.DataFrame, capacity_mw: float, tech: str) -> dict | None:
    """Mean absolute error and mean bias (MW and % of capacity) per hour of the day.

    ``best``/``worst`` are the hours of least/most MAE; for solar only the hours of
    strong sun are candidates (a night hour at 0 MW is not "reliable"). ``None``
    below ``HOUR_MIN_DAYS`` days.
    """
    if pairs.empty or capacity_mw <= 0:
        return None
    keys = _day_keys(pairs)
    n_days = int(keys.nunique())
    if n_days < HOUR_MIN_DAYS:
        return None
    err = pairs["y"] - pairs["q50"]
    by = pairs.assign(err=err, abs_err=err.abs(), hour=pairs.index.hour).groupby("hour")
    mae, bias, real, n = (
        by["abs_err"].mean(),
        by["err"].mean(),
        by["y"].mean(),
        by["y"].size(),
    )
    sun = real >= DAYLIGHT_SHARE * real.max() if tech == "sol" else real.notna()
    hours = [
        {
            "hour": h,
            "n": int(n.get(h, 0)),
            "mae_mw": round(float(mae[h]), 1),
            "mae_pct": round(float(mae[h]) / capacity_mw * 100, 2),
            "bias_mw": round(float(bias[h]), 1),
            "bias_pct": round(float(bias[h]) / capacity_mw * 100, 2),
            "daylight": bool(sun[h]),
        }
        for h in range(24)
        if h in mae.index
    ]
    if len(hours) < 24:
        return None
    pool = [r for r in hours if r["daylight"] and r["n"] >= HOUR_MIN_DAYS]
    out = {
        "n_days": n_days,
        "from": f"{keys.min():%Y-%m-%d}",
        "to": f"{keys.max():%Y-%m-%d}",
        "capacity_mw": round(float(capacity_mw), 1),
        "daylight_only": tech == "sol",
        "hours": hours,
    }
    if len(pool) >= 2:
        best, worst = (
            min(pool, key=lambda r: r["mae_mw"]),
            max(pool, key=lambda r: r["mae_mw"]),
        )
        if best["hour"] != worst["hour"]:
            out["best"] = {"hour": best["hour"], "mae_mw": best["mae_mw"]}
            out["worst"] = {"hour": worst["hour"], "mae_mw": worst["mae_mw"]}
    return out


def capacity_scale(hourly: pd.Series) -> pd.Series:
    """Trailing 365-day max of the hourly series, per naive date (the capacity proxy
    the models already use); ``NaN`` where fewer than 300 days are behind it."""
    hourly = hourly.dropna()
    if hourly.empty:
        return hourly
    day_max = hourly.groupby(hourly.index.normalize().tz_localize(None)).max()
    day_max = day_max.reindex(pd.date_range(day_max.index.min(), day_max.index.max()))
    return day_max.rolling(SCALE_DAYS, min_periods=SCALE_MIN_DAYS).max()


def typical_range(
    daily: pd.Series,
    target_day: pd.Timestamp,
    energy_mwh: float,
    scale: pd.Series | None = None,
    *,
    half_window: int = HALF_WINDOW,
    min_days: int = TYPICAL_MIN_DAYS,
) -> dict | None:
    """Percentile (0-100) of ``energy_mwh`` among the realized days within
    ``half_window`` days of the same date in every closed year before the target's.

    ``scale`` (``capacity_scale``): when given, each past day is brought to the
    capacity of the target day (``energy * scale[target] / scale[day]``) so a fleet
    that grew several-fold is not compared with its old size; days without a scale
    are left out. ``None`` once fewer than ``min_days`` days are left.
    """
    target = pd.Timestamp(target_day).normalize()
    if daily.empty or not np.isfinite(energy_mwh):
        return None
    values = daily
    if scale is not None:
        ref = scale.dropna()
        ref = ref[ref.index < target]
        if ref.empty:
            return None
        s = scale.reindex(daily.index)
        values = (daily * ref.iloc[-1] / s).where(s > 0).dropna()
    spans: dict[int, pd.Series] = {}
    for year in sorted({d.year for d in values.index if d.year < target.year}):
        centre = _same_date(year, target)
        span = values[
            (values.index >= centre - pd.Timedelta(days=half_window))
            & (values.index <= centre + pd.Timedelta(days=half_window))
        ]
        if len(span):
            spans[year] = span
    if not spans:
        return None
    pool = pd.concat(spans.values())
    if len(pool) < min_days:
        return None
    below = (pool < energy_mwh).sum() + 0.5 * (pool == energy_mwh).sum()
    p10, p50, p90 = (float(pool.quantile(q)) for q in (0.1, 0.5, 0.9))
    last_year = max(spans)
    out = {
        "percentile": round(100.0 * float(below) / len(pool), 1),
        "p10_mwh": round(p10, 1),
        "p50_mwh": round(p50, 1),
        "p90_mwh": round(p90, 1),
        "n_days": int(len(pool)),
        "years": sorted(spans),
        "half_window_days": half_window,
        "scaled_to_capacity": scale is not None,
    }
    if last_year == target.year - 1 and len(spans[last_year]) >= LAST_YEAR_MIN_DAYS:
        out["last_year"] = {
            "year": last_year,
            "p50_mwh": round(float(spans[last_year].median()), 1),
            "n_days": int(len(spans[last_year])),
        }
    return out


def _same_date(year: int, target: pd.Timestamp) -> pd.Timestamp:
    """The target's month and day in ``year`` (29 Feb becomes 28 Feb)."""
    day = 28 if (target.month, target.day) == (2, 29) else target.day
    return pd.Timestamp(year, target.month, day)


def change_since_issue(today_mwh: float, previous_mwh: float) -> dict | None:
    """Today's number against what the previous emission said for the same day."""
    if not (np.isfinite(today_mwh) and np.isfinite(previous_mwh)) or previous_mwh <= 0:
        return None
    return {
        "previous_mwh": round(float(previous_mwh), 1),
        "delta_mwh": round(float(today_mwh - previous_mwh), 1),
        "delta_pct": round(100.0 * (today_mwh / previous_mwh - 1), 1),
    }


__all__: Sequence[str] = [
    "band_table",
    "capacity_scale",
    "bias_reading",
    "change_since_issue",
    "daily_energy",
    "daily_residuals",
    "energy_band",
    "full_day_pairs",
    "hour_profile",
    "sold_quantiles",
    "typical_range",
]
