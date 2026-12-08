"""Tests for the feature-frame merge (site weather ⋈ subsystem generation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.features import TARGET_LAG_HOURS, target_lag_column
from data.merge import (
    ALL_SITES,
    TECH_SITES,
    build_feature_frame,
    build_feature_frame_regional_mean,
)

CAPACITY = {"NE": {"SOL": 8000, "EOL": 30000}}

# Three daytime hours; petrolina is missing at t3 to exercise the inner join.
T1 = pd.Timestamp("2024-01-15 10:00", tz=FORTALEZA_TZ)
T2 = pd.Timestamp("2024-01-15 11:00", tz=FORTALEZA_TZ)
T3 = pd.Timestamp("2024-01-15 12:00", tz=FORTALEZA_TZ)


def _w(site: str, ts: pd.Timestamp, ghi: float) -> dict:
    return {
        "location_id": site,
        "timestamp": ts,
        "source": "nasa_power",
        "ghi_wm2": ghi,
        "clearsky_ghi_wm2": 1000.0,
        "temp_2m_c": 30.0,
        "wind_speed_10m": 5.0,
        "wind_speed_50m": 6.0,
    }


def _weather() -> pd.DataFrame:
    rows = [
        _w("juazeiro", T1, 600.0),
        _w("juazeiro", T2, 610.0),
        _w("juazeiro", T3, 620.0),
        _w("petrolina", T1, 700.0),
        _w("petrolina", T2, 710.0),  # no T3
        _w("caetite", T1, 800.0),
        _w("caetite", T2, 810.0),
        _w("caetite", T3, 820.0),
    ]
    return pd.DataFrame(rows)


def _ons() -> pd.DataFrame:
    rows = [
        {
            "location_id": "ne_sol",
            "timestamp": ts,
            "source": "ons",
            "generation_mw": gen,
        }
        for ts, gen in [(T1, 1600.0), (T2, 2400.0), (T3, 3200.0)]
    ]
    return pd.DataFrame(rows)


def _oni() -> pd.Series:
    index = pd.date_range("2023-01-31", "2024-03-31", freq="ME")
    return pd.Series(np.linspace(-1.0, 1.5, len(index)), index=index, name="oni_anom")


def test_site_matched_frame_has_per_site_columns() -> None:
    frame = build_feature_frame(
        _weather(), _ons(), _oni(), tech="sol", capacity_ref=CAPACITY
    )
    for site in TECH_SITES["sol"]:
        assert f"ghi_wm2_{site}" in frame.columns
        assert f"clearsky_index_{site}" in frame.columns
    assert "y" in frame.columns
    assert "enso_oni_lag3m" in frame.columns
    assert "hour_sin" in frame.columns


def test_inner_join_drops_hours_missing_a_site() -> None:
    frame = build_feature_frame(
        _weather(), _ons(), _oni(), tech="sol", capacity_ref=CAPACITY
    )
    # petrolina missing at T3 -> only T1 and T2 survive.
    assert len(frame) == 2
    assert set(frame["timestamp"]) == {T1, T2}


def test_target_is_capacity_normalized() -> None:
    frame = build_feature_frame(
        _weather(), _ons(), _oni(), tech="sol", capacity_ref=CAPACITY
    )
    row = frame[frame["timestamp"] == T1].iloc[0]
    assert row["y"] == pytest.approx(1600.0 / 8000.0)


def test_no_analysis_only_columns_leak() -> None:
    frame = build_feature_frame(
        _weather(), _ons(), _oni(), tech="sol", capacity_ref=CAPACITY
    )
    assert "wind_speed_100m" not in frame.columns
    assert "wind_shear_exponent" not in frame.columns


def test_frame_carries_autoregressive_target_lags() -> None:
    frame = build_feature_frame(
        _weather(), _ons(), _oni(), tech="sol", capacity_ref=CAPACITY
    )
    for lag in TARGET_LAG_HOURS:
        assert target_lag_column(lag) in frame.columns
    # T1=10:00, T2=11:00 survive the join; y_lag_1h[T2] must be y[T1] (the past
    # hour), never y[T2] (the current hour). T1 has no prior hour -> NaN.
    by_ts = frame.set_index("timestamp")
    assert by_ts.loc[T2, target_lag_column(1)] == pytest.approx(1600.0 / 8000.0)
    assert by_ts.loc[T2, target_lag_column(1)] != pytest.approx(2400.0 / 8000.0)
    assert np.isnan(by_ts.loc[T1, target_lag_column(1)])


def test_regional_mean_averages_sites_into_single_columns() -> None:
    frame = build_feature_frame_regional_mean(
        _weather(), _ons(), _oni(), tech="sol", capacity_ref=CAPACITY
    )
    assert "ghi_wm2" in frame.columns  # unsuffixed
    assert "ghi_wm2_juazeiro" not in frame.columns
    row = frame[frame["timestamp"] == T1].iloc[0]
    assert row["ghi_wm2"] == pytest.approx((600.0 + 700.0 + 800.0) / 3.0)


def test_regional_mean_hour_with_a_nan_site_is_not_complete() -> None:
    """A site reporting the hour with ghi NaN (NASA -999) is not a complete hour."""
    weather = _weather()
    nan_row = (weather["location_id"] == "caetite") & (weather["timestamp"] == T2)
    weather.loc[nan_row, "ghi_wm2"] = np.nan
    frame = build_feature_frame_regional_mean(
        weather, _ons(), _oni(), tech="sol", capacity_ref=CAPACITY
    )
    ghi = frame.set_index("timestamp")["ghi_wm2"]
    assert np.isnan(ghi[T2])  # not a 2-site mean dressed as regional
    assert ghi[T1] == pytest.approx(700.0)


def _weather_all_sites() -> pd.DataFrame:
    """Two hours of weather for all five NE sites (per-site-wide ablation)."""
    rows = []
    for i, site in enumerate(ALL_SITES):
        rows += [_w(site, T1, 500.0 + i), _w(site, T2, 510.0 + i)]
    return pd.DataFrame(rows)


def test_per_site_wide_widens_all_five_sites() -> None:
    frame = build_feature_frame(
        _weather_all_sites(),
        _ons(),
        _oni(),
        tech="sol",
        capacity_ref=CAPACITY,
        style="per_site_wide",
    )
    # Every NE site contributes its own weather column, not just the tech-matched
    # three — this is the spatial-structure ablation.
    for site in ALL_SITES:
        assert f"ghi_wm2_{site}" in frame.columns
    # mossoro/fortaleza are wind sites, absent from the site-matched solar frame.
    assert "ghi_wm2_mossoro" in frame.columns
    assert "ghi_wm2_fortaleza" in frame.columns
    assert "y" in frame.columns


def test_site_matched_excludes_off_tech_sites() -> None:
    frame = build_feature_frame(
        _weather_all_sites(), _ons(), _oni(), tech="sol", capacity_ref=CAPACITY
    )  # default style="site_matched"
    assert "ghi_wm2_mossoro" not in frame.columns  # wind site, not in solar belt
    assert "ghi_wm2_juazeiro" in frame.columns
