"""Recent ONS curtailment state + calendar flags as D+1 features (candidate 7).

The ONS constrained-off CSV of day D-1 is out by ~12:07 BRT of D (one sample, see
``data.sources.ons_curtailment``), so every cut feature reads hours <= D-1 23:00 only
(``obs_cutoff``). ``lag_days=2`` is the conservative twin (newest hour D-2 23:00).
Same definitions as ``scripts/experiments/potential_target.py`` (copied, not imported:
that experiment is owned by another front); see ``docs/results/advanced_d1.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.holidays_br import holiday_features
from data.operational import obs_cutoff
from data.plants import Plant
from data.sources import ons_curtailment as oc

RAW_CUT_DIR = Path("data/raw/ons_curtailment")
CUT_START = "2024-02"  # first month of the constrained-off CSVs we hold
CUT_HOT = 0.01  # an hour "with cut": cut > 1 % of capacity
CUT_COLS: tuple[str, ...] = (
    "cut_last",
    "cut_mean_24h",
    "cut_mean_7d",
    "cut_hot_7d",
    "cut_d1_hour",
    "cut_d7_hour",
    "cut_hour_mean7",
)
CAL_COLS: tuple[str, ...] = (
    "is_sat",
    "is_sun",
    "hol_eve",
    "hol_after",
    "hol_bridge",
    "hol_uf",
)


def load_cut_hourly(
    plant: Plant, root: Path = RAW_CUT_DIR, *, until: pd.Timestamp | None = None
) -> pd.Series:
    """Hourly mean curtailed MW (all ONS reasons) from the half-hourly CSVs."""
    end = pd.Timestamp.now() if until is None else until.tz_localize(None)
    half = oc.load_plant_halfhourly(
        [plant], root, pd.period_range(CUT_START, end, freq="M")
    )
    if half.empty:
        raise FileNotFoundError(f"no curtailment CSV for {plant.id} under {root}")
    cols = [c for c in half.columns if c.startswith("cut_")]
    slot = half.set_index("timestamp")[cols].sum(axis=1)
    hourly = slot.groupby(slot.index.floor("h")).mean().rename("cut_mw")
    return hourly if until is None else hourly[hourly.index <= until]


def _at(series: pd.Series, when: pd.DatetimeIndex) -> np.ndarray:
    when = pd.DatetimeIndex(when)
    if (series.index.tz is None) != (when.tz is None):  # reindex would give all NaN
        raise ValueError("timezone mismatch between cut series and lookup times")
    return series.reindex(pd.DatetimeIndex(when)).to_numpy(dtype=float)


def cut_state_features(
    cut: pd.Series,
    capacity: float,
    issue_dates: pd.DatetimeIndex,
    lag_days: int = 1,
) -> pd.DataFrame:
    """One row per (issue day, target hour) with the cut state at the cutoff.

    Fractions of capacity, timestamps <= D-1 23:00 (minus ``lag_days - 1`` days).
    """
    share = cut.astype(float) / capacity
    grid = pd.date_range(share.index.min(), share.index.max(), freq="1h")
    share = share.reindex(grid)
    hot = (share > CUT_HOT).astype(float).where(share.notna())
    days = pd.DatetimeIndex(issue_dates).normalize()
    shift = pd.Timedelta(days=lag_days - 1)
    cutoff = pd.DatetimeIndex([obs_cutoff(d) for d in days]) - shift
    daily = pd.DataFrame(
        {
            "issue_date": days,
            "cut_last": _at(share, cutoff),
            "cut_mean_24h": _at(share.rolling(24, min_periods=24).mean(), cutoff),
            "cut_mean_7d": _at(share.rolling(168, min_periods=168).mean(), cutoff),
            "cut_hot_7d": _at(hot.rolling(168, min_periods=168).mean(), cutoff),
        }
    )
    out = daily.merge(pd.DataFrame({"hour": range(24)}), how="cross")
    midnight = pd.DatetimeIndex(out["issue_date"].map(lambda d: obs_cutoff(d))) + (
        pd.Timedelta(hours=1)
    )
    offset = pd.TimedeltaIndex(pd.to_timedelta(out["hour"], unit="h"))
    d1 = midnight - pd.Timedelta(days=lag_days) + offset
    out["cut_d1_hour"] = _at(share, d1)
    out["cut_d7_hour"] = _at(share, d1 - pd.Timedelta(days=6))
    stack = np.stack([_at(share, d1 - pd.Timedelta(days=k)) for k in range(7)])
    count = np.isfinite(stack).sum(axis=0)
    out["cut_hour_mean7"] = np.where(
        count >= 4, np.nansum(stack, axis=0) / np.maximum(count, 1), np.nan
    )
    return out


def calendar_features(target_time: pd.Series, uf: str) -> pd.DataFrame:
    """Calendar of the target day known in advance (risk-model flags, UF-aware)."""
    day = target_time.dt.tz_localize(None).dt.normalize()
    hol = holiday_features(pd.DatetimeIndex(day.unique()), uf=uf).reindex(day)
    return pd.DataFrame(
        {
            "is_sat": (day.dt.dayofweek == 5).astype(int).to_numpy(),
            "is_sun": (day.dt.dayofweek == 6).astype(int).to_numpy(),
            "hol_eve": hol["hol_eve"].to_numpy(),
            "hol_after": hol["hol_after"].to_numpy(),
            "hol_bridge": hol["hol_bridge"].to_numpy(),
            "hol_uf": hol["hol_today"].to_numpy(),
        }
    )


def add_cut_features(
    frame: pd.DataFrame, cut: pd.Series, plant: Plant, lag_days: int = 1
) -> list[str]:
    """Write the 13 columns into ``frame`` (rows keyed by issue_date, hour)."""
    days = pd.DatetimeIndex(frame["issue_date"].unique())
    keys = frame[["issue_date", "hour"]]
    state = keys.merge(
        cut_state_features(cut, plant.capacity_mw, days, lag_days),
        on=["issue_date", "hour"],
        how="left",
    )
    cal = calendar_features(frame["target_time"], plant.uf)
    new = pd.concat([state[list(CUT_COLS)], cal[list(CAL_COLS)]], axis=1)
    frame[list(new.columns)] = new.to_numpy()  # one assignment: no fragmentation
    return list(new.columns)
