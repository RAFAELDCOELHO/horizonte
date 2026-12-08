"""ONS curtailment state features (candidate 7 of docs/results/advanced_d1.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.cut_features import CAL_COLS, CUT_COLS, calendar_features, cut_state_features
from data.operational import obs_cutoff

HOURS = pd.date_range(
    pd.Timestamp("2025-01-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2025-03-31 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)
DAY = pd.Timestamp("2025-03-10")


def _cut() -> pd.Series:
    return pd.Series(np.arange(len(HOURS), dtype=float) % 17, index=HOURS)


def test_features_read_nothing_after_the_cutoff() -> None:
    clean = cut_state_features(_cut(), 100.0, pd.DatetimeIndex([DAY]))
    poisoned = _cut().copy()
    poisoned[poisoned.index > obs_cutoff(DAY)] = 1e6
    dirty = cut_state_features(poisoned, 100.0, pd.DatetimeIndex([DAY]))
    pd.testing.assert_frame_equal(clean, dirty)
    assert set(CUT_COLS) <= set(clean.columns) and len(clean) == 24


def test_lag_two_days_is_the_conservative_shift() -> None:
    cut = _cut()
    one = cut_state_features(cut, 100.0, pd.DatetimeIndex([DAY]), lag_days=1)
    two = cut_state_features(cut, 100.0, pd.DatetimeIndex([DAY]), lag_days=2)
    newest = obs_cutoff(DAY)
    assert one["cut_last"].iloc[0] == cut[newest] / 100.0
    assert two["cut_last"].iloc[0] == cut[newest - pd.Timedelta(days=1)] / 100.0


def test_calendar_flags_cover_weekend_and_holidays() -> None:
    target = pd.Series(
        pd.to_datetime(["2025-03-08 10:00", "2025-03-09 10:00", "2025-03-10 10:00"])
    ).dt.tz_localize(FORTALEZA_TZ)
    flags = calendar_features(target, "CE")
    assert flags["is_sat"].tolist() == [1, 0, 0] and flags["is_sun"].tolist() == [
        0,
        1,
        0,
    ]
    assert list(flags.columns) == list(CAL_COLS)
