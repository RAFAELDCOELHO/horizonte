"""Raw-NWP baseline: monthly expanding isotonic power curve, no look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.baselines import expanding_isotonic, nwp_feature

TZ = "UTC-03:00"


def _frame(months: int = 6, seed: int = 0) -> pd.DataFrame:
    """Hourly issue rows (issue day D, target D+1) whose truth is a monotone curve."""
    rng = np.random.default_rng(seed)
    issues = pd.date_range("2025-01-01", periods=30 * months)
    hours = np.tile(np.arange(24), len(issues))
    issue = np.repeat(issues.to_numpy(), 24)
    target = pd.DatetimeIndex(issue).tz_localize(TZ) + pd.to_timedelta(
        24 + hours, unit="h"
    )
    x = rng.uniform(0.0, 12.0, size=len(issue))
    scale = np.full(len(issue), 100.0)
    y = scale * np.clip(x / 12.0, 0, 1) ** 2  # increasing in x
    return pd.DataFrame(
        {"issue_date": issue, "target_time": target, "x": x, "scale": scale, "y": y}
    )


def test_recovers_a_monotone_power_curve_from_the_past_only() -> None:
    f = _frame()
    pred = expanding_isotonic(f, "x", start=pd.Timestamp("2025-03-01"))
    late = (f["issue_date"] >= "2025-04-01").to_numpy()
    assert np.isfinite(pred[late]).all()
    # noise-free truth: a fitted isotonic curve interpolates it closely
    assert np.abs(pred[late] - f["y"].to_numpy()[late]).mean() < 1.5


def test_rows_before_start_and_the_first_month_without_history_are_nan() -> None:
    f = _frame(3)
    pred = expanding_isotonic(f, "x", start=pd.Timestamp("2025-01-01"))
    jan = (f["issue_date"] < "2025-02-01").to_numpy()
    assert np.isnan(pred[jan]).all()  # nothing earlier than January to learn from
    assert np.isfinite(pred[~jan]).all()
    later = expanding_isotonic(f, "x", start=pd.Timestamp("2025-03-01"))
    assert np.isnan(later[(f["issue_date"] < "2025-03-01").to_numpy()]).all()


def test_changing_the_future_does_not_change_the_past() -> None:
    f = _frame(6)
    base = expanding_isotonic(f, "x", start=pd.Timestamp("2025-02-01"))
    for cut in ("2025-03-01", "2025-04-01", "2025-05-01"):
        future = (f["issue_date"] >= cut).to_numpy()
        poisoned = f.copy()
        poisoned.loc[future, "y"] = 1e6  # the truth of the future moves ...
        poisoned.loc[future, "x"] = poisoned.loc[future, "x"][::-1].to_numpy()
        again = expanding_isotonic(poisoned, "x", start=pd.Timestamp("2025-02-01"))
        past = ~future
        np.testing.assert_array_equal(again[past], base[past])


def test_a_month_never_sees_its_own_truth() -> None:
    f = _frame(4)
    start = pd.Timestamp("2025-02-01")
    base = expanding_isotonic(f, "x", start=start)
    feb = (
        (f["issue_date"] >= "2025-02-01") & (f["issue_date"] < "2025-03-01")
    ).to_numpy()
    poisoned = f.copy()
    poisoned.loc[feb, "y"] = 1e6
    again = expanding_isotonic(poisoned, "x", start=start)
    np.testing.assert_array_equal(again[feb], base[feb])
    assert not np.array_equal(again[~feb], base[~feb])  # March does learn from Feb


def test_last_issue_of_the_previous_month_is_not_training_data() -> None:
    """Its D+1 targets fall in the new month, so they are still unknown at issue."""
    f = _frame(3)
    mar_start = pd.Timestamp("2025-03-01")
    base = expanding_isotonic(f, "x", start=mar_start)
    poisoned = f.copy()
    edge = f["target_time"] >= pd.Timestamp("2025-03-01", tz=TZ)
    pre = f["issue_date"] < mar_start
    assert (pre & edge).any()
    poisoned.loc[pre & edge, "y"] = 1e6  # Feb-28 issues whose target is already March
    again = expanding_isotonic(poisoned, "x", start=mar_start)
    np.testing.assert_array_equal(again, base)


def test_missing_x_is_filled_with_the_training_median_not_dropped() -> None:
    f = _frame(3)
    f.loc[f.index[-5:], "x"] = np.nan
    pred = expanding_isotonic(f, "x", start=pd.Timestamp("2025-03-01"))
    assert np.isfinite(pred[-5:]).all()


def test_nwp_feature_averages_sites_then_models_and_ignores_extras() -> None:
    f = pd.DataFrame(
        {
            "nwp_wind_speed_100m_a": [4.0],
            "nwp_wind_speed_100m_b": [6.0],  # gfs site mean = 5
            "nwp_ifs_wind_speed_100m_a": [9.0],  # ifs = 9
            "nwp_icon_wind_speed_100m_a": [7.0],  # icon = 7
            "nwp_wind_speed_100m_next_a": [99.0],  # not the target-hour feature
            "nwp_ifs_wind_speed_100m_a_plc": [99.0],  # a second ifs point: ignored
            "nwp_shortwave_radiation_a": [500.0],  # other variable
        }
    )
    assert nwp_feature(f, "wind_speed_100m").iloc[0] == pytest.approx(7.0)
    with pytest.raises(KeyError):
        nwp_feature(f, "temperature_2m")
