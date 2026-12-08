"""``_map_days`` == ``Series.map`` (values, dtype, index, name), once per day."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.operational import _map_days, issue_time, obs_cutoff


def _days(unit: str = "ns", tz: str | None = None, dup_index: bool = False):  # noqa: ANN202
    days = pd.date_range("2026-01-01", periods=9, freq="D", tz=tz).as_unit(unit)
    rng = np.random.default_rng(0)
    values = days[rng.integers(0, len(days), 300)]  # unsorted, many repeats
    index = np.arange(300) % 7 if dup_index else np.arange(300)[::-1] + 40
    return pd.Series(values, index=index, name="issue_date")


@pytest.mark.parametrize("fn", [issue_time, obs_cutoff])
@pytest.mark.parametrize("unit", ["ns", "us"])
@pytest.mark.parametrize("tz", [None, "America/Fortaleza"])
@pytest.mark.parametrize("dup_index", [False, True])
def test_map_days_equals_series_map_exactly(
    fn, unit: str, tz: str | None, dup_index: bool
) -> None:
    days = _days(unit, tz, dup_index)
    pd.testing.assert_series_equal(
        _map_days(days, fn), days.map(fn), check_exact=True, check_dtype=True
    )


def test_map_days_calls_the_function_once_per_distinct_day() -> None:
    days, calls = _days(), []

    def spy(day: pd.Timestamp) -> pd.Timestamp:
        calls.append(day)
        return issue_time(day)

    _map_days(days, spy)
    assert len(calls) == days.nunique() < len(days)


def test_map_days_leaves_missing_values_and_empty_input_to_series_map() -> None:
    empty = _days().iloc[0:0]
    pd.testing.assert_series_equal(_map_days(empty, obs_cutoff), empty.map(obs_cutoff))
    holes = _days()
    holes.iloc[3] = pd.NaT
    with pytest.raises(Exception) as ref:  # noqa: B017 -- whatever Series.map does
        holes.map(obs_cutoff)
    with pytest.raises(type(ref.value)):
        _map_days(holes, obs_cutoff)
