"""Feature engineering over canonical frames.

Operates on the DataFrame produced by :func:`data.io.records_to_frame` (one row
per site-hour, canonical columns). Every function is pure: it returns a new frame
and never mutates its input.

Three families of features live here:

- **ENSO lags** — the monthly ONI (``data.sources.enso``) joined onto each row at
  fixed teleconnection lags of 3–6 months (CLAUDE.md). The join is *exact-month*:
  the lag-``L`` feature for a row in month ``t`` uses ONI from month ``t-L`` only,
  which is the leakage guarantee (`t-L` is always strictly before `t`).
- **Clear-sky index** — ``ghi / clearsky_ghi`` clipped to ``[0, 1.2]``; the single
  most predictive solar feature (a cloud-cover proxy). Undefined at night
  (clearsky == 0) → NaN.
- **Wind shear exponent** — the empirical power-law α from the 10 m / 100 m wind
  pair, ``ln(ws100/ws10) / ln(100/10)``, clipped to the physical range
  ``[0.05, 0.40]``. Feeds later hub-height extrapolation. NaN when either height
  is missing (e.g. NASA POWER provides 10 m + 50 m, not 100 m).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.sources.enso import ONI_SERIES_NAME

# Teleconnection lags, in months, applied to ONI (CLAUDE.md: ENSO defasada 3–6m).
ENSO_LAG_MONTHS: tuple[int, ...] = (3, 4, 5, 6)

# Autoregressive lags, in hours, applied to the target ``y``. Cover intra-day
# ramps (1–6 h), the step-between (12 h), the day-behind diurnal cycle (24 h), the
# two-day (48 h), and the week-behind synoptic memory (168 h) that matters for NE
# wind. All are >= 1 h, so a lag feature never references the current hour.
TARGET_LAG_HOURS: tuple[int, ...] = (1, 2, 3, 6, 12, 24, 48, 168)

# Clip bounds.
CLEARSKY_INDEX_CLIP: tuple[float, float] = (0.0, 1.2)
WIND_SHEAR_CLIP: tuple[float, float] = (0.05, 0.40)

# Heights (m) of the wind pair the shear exponent is fitted on.
WIND_SHEAR_LOW_M = 10.0
WIND_SHEAR_HIGH_M = 100.0


def enso_lag_column(lag: int) -> str:
    """Canonical column name for the ``lag``-month ONI feature."""
    return f"enso_oni_lag{lag}m"


def _month_periods(timestamps: pd.Series) -> pd.Series:
    """Calendar-month period of each (tz-aware UTC-3) timestamp, as wall-clock.

    The canonical timestamps are already UTC-3 local time, so the local month is
    the one we want; tz info is dropped before taking the period to avoid a UTC
    shift at month boundaries.
    """
    ts = pd.to_datetime(timestamps)
    if ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)
    return ts.dt.to_period("M")


def add_enso_lags(
    frame: pd.DataFrame,
    oni: pd.Series,
    *,
    lags: tuple[int, ...] = ENSO_LAG_MONTHS,
) -> pd.DataFrame:
    """Add ``enso_oni_lag{L}m`` columns by exact-month join at each lag ``L``.

    ``oni`` is the month-end-indexed series from :func:`data.sources.enso.fetch_oni`.
    For a row in month ``t``, the lag-``L`` value is ONI from month ``t-L`` (NaN if
    that month is absent). Exact-month selection is what makes the feature
    leakage-free: ``t-L`` is always strictly earlier than ``t``.
    """
    out = frame.copy()
    oni_by_period = oni.copy()
    oni_by_period.index = oni.index.to_period("M")

    record_period = _month_periods(out["timestamp"])
    for lag in lags:
        lagged = record_period - lag
        out[enso_lag_column(lag)] = lagged.map(oni_by_period).astype(float)
    return out


def target_lag_column(lag: int) -> str:
    """Canonical column name for the ``lag``-hour autoregressive target feature."""
    return f"y_lag_{lag}h"


def add_target_lags(
    frame: pd.DataFrame,
    *,
    lags: tuple[int, ...] = TARGET_LAG_HOURS,
    target: str = "y",
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Add ``y_lag_{L}h`` columns: the target observed ``L`` hours before each row.

    ``y_lag_{L}h[t] = y[t - L hours]`` by exact-time reindex (NaN when that hour is
    absent, e.g. a gap or the start of the series). This is the leakage guarantee:
    ``t-L`` is always strictly earlier than ``t``, so a lag feature never references
    ``y[t]`` (the current hour, which persistence uses) or any future value. Call
    after the target column is present; assumes rows are sorted and unique on
    ``timestamp_col`` (as :func:`data.merge.build_feature_frame` guarantees).
    """
    out = frame.copy()
    series = out.set_index(timestamp_col)[target]
    for lag in lags:
        lagged = series.reindex(series.index - pd.Timedelta(hours=lag))
        out[target_lag_column(lag)] = lagged.to_numpy()
    return out


def add_clearsky_index(
    frame: pd.DataFrame,
    *,
    clip: tuple[float, float] = CLEARSKY_INDEX_CLIP,
) -> pd.DataFrame:
    """Add ``clearsky_index = ghi_wm2 / clearsky_ghi_wm2`` clipped to ``clip``.

    NaN where ``clearsky_ghi_wm2`` is missing or zero (no clear-sky reference,
    e.g. at night), so the ratio is never a division by zero.
    """
    out = frame.copy()
    ghi = out["ghi_wm2"]
    clearsky = out["clearsky_ghi_wm2"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = ghi / clearsky
    ratio = ratio.where(clearsky > 0)
    out["clearsky_index"] = ratio.clip(lower=clip[0], upper=clip[1])
    return out


def add_wind_shear_exponent(
    frame: pd.DataFrame,
    *,
    clip: tuple[float, float] = WIND_SHEAR_CLIP,
) -> pd.DataFrame:
    """Add the per-row wind-shear exponent, clipped to ``clip``.

    α = ``ln(ws100/ws10) / ln(100/10)`` from the 10 m / 100 m wind pair; NaN when
    either speed is missing or non-positive. Negative shear (low-level jet) clips
    up to the lower physical bound; very high shear clips down to the upper bound.
    """
    out = frame.copy()
    low = out["wind_speed_10m"]
    high = out["wind_speed_100m"]
    valid = (low > 0) & (high > 0)
    log_height_ratio = np.log(WIND_SHEAR_HIGH_M / WIND_SHEAR_LOW_M)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.log(high / low) / log_height_ratio
    alpha = alpha.where(valid)
    out["wind_shear_exponent"] = alpha.clip(lower=clip[0], upper=clip[1])
    return out


def build_features(
    frame: pd.DataFrame,
    oni: pd.Series,
    *,
    enso_lags: tuple[int, ...] = ENSO_LAG_MONTHS,
) -> pd.DataFrame:
    """Apply every feature transform to a canonical frame, in order."""
    out = add_enso_lags(frame, oni, lags=enso_lags)
    out = add_clearsky_index(out)
    out = add_wind_shear_exponent(out)
    return out


__all__ = [
    "ENSO_LAG_MONTHS",
    "TARGET_LAG_HOURS",
    "CLEARSKY_INDEX_CLIP",
    "WIND_SHEAR_CLIP",
    "WIND_SHEAR_LOW_M",
    "WIND_SHEAR_HIGH_M",
    "ONI_SERIES_NAME",
    "enso_lag_column",
    "target_lag_column",
    "add_enso_lags",
    "add_target_lags",
    "add_clearsky_index",
    "add_wind_shear_exponent",
    "build_features",
]
