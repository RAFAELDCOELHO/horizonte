"""Tests for forecasting feature prep, the leakage gate, and the two baselines.

The model data contract is a tidy hourly frame: a tz-aware UTC-3 ``timestamp``
column, a normalized target ``y``, and feature columns. Forecasters return a long
frame ``[origin, horizon, target_time, y_pred]``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from models.forecasting import (
    ANALYSIS_ONLY_FEATURES,
    ClimatologyForecaster,
    LeakageError,
    PersistenceForecaster,
    add_calendar_features,
    assert_no_analysis_only_features,
    cyclic_encode,
    denormalize_by_capacity,
    normalize_by_capacity,
    prediction_time_feature_columns,
    subsystem_capacity,
)

CAPACITY_REF = {"NE": {"EOL": 27400, "SOL": 4200}}


def _series_frame(periods: int = 72, start: str = "2024-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq="h", tz=FORTALEZA_TZ)
    return pd.DataFrame({"timestamp": idx, "y": np.arange(periods, dtype=float)})


# --------------------------------------------------------------------------- #
# Cyclic calendar encoding
# --------------------------------------------------------------------------- #


def test_cyclic_encode_origin_and_quarter() -> None:
    s0, c0 = cyclic_encode(0.0, 24)
    assert s0 == pytest.approx(0.0)
    assert c0 == pytest.approx(1.0)
    s6, c6 = cyclic_encode(6.0, 24)  # quarter turn
    assert s6 == pytest.approx(1.0)
    assert c6 == pytest.approx(0.0, abs=1e-9)


def test_cyclic_encode_unit_circle() -> None:
    values = np.array([0.0, 3.0, 7.0, 23.0])
    s, c = cyclic_encode(values, 24)
    assert np.allclose(s**2 + c**2, 1.0)


def test_add_calendar_features_known_timestamp() -> None:
    frame = pd.DataFrame(
        {"timestamp": [pd.Timestamp("2024-06-15 12:00", tz=FORTALEZA_TZ)], "y": [0.5]}
    )
    out = add_calendar_features(frame)
    row = out.iloc[0]
    # hour 12 -> angle pi -> sin 0, cos -1
    assert row["hour_sin"] == pytest.approx(0.0, abs=1e-9)
    assert row["hour_cos"] == pytest.approx(-1.0)
    # month 6 -> angle pi -> sin 0, cos -1
    assert row["month_sin"] == pytest.approx(0.0, abs=1e-9)
    assert row["month_cos"] == pytest.approx(-1.0)
    assert {"doy_sin", "doy_cos"} <= set(out.columns)


def test_add_calendar_features_does_not_mutate_input() -> None:
    frame = _series_frame(periods=3)
    before = list(frame.columns)
    add_calendar_features(frame)
    assert list(frame.columns) == before


# --------------------------------------------------------------------------- #
# Capacity normalization
# --------------------------------------------------------------------------- #


def test_normalize_and_denormalize_round_trip() -> None:
    assert normalize_by_capacity(13700.0, 27400.0) == pytest.approx(0.5)
    assert denormalize_by_capacity(0.5, 27400.0) == pytest.approx(13700.0)


def test_normalize_rejects_nonpositive_capacity() -> None:
    with pytest.raises(ValueError):
        normalize_by_capacity(1.0, 0.0)


def test_subsystem_capacity_lookup() -> None:
    assert subsystem_capacity("ne_eol", CAPACITY_REF) == 27400
    assert subsystem_capacity("ne_sol", CAPACITY_REF) == 4200


def test_subsystem_capacity_unknown_raises() -> None:
    with pytest.raises(KeyError):
        subsystem_capacity("ne_unknown", CAPACITY_REF)


# --------------------------------------------------------------------------- #
# Leakage gate (ERA5 analysis-only features must never be prediction-time inputs)
# --------------------------------------------------------------------------- #


def test_analysis_only_features_include_era5_derived() -> None:
    assert "wind_shear_exponent" in ANALYSIS_ONLY_FEATURES
    assert "wind_speed_100m" in ANALYSIS_ONLY_FEATURES


def test_assert_no_analysis_only_passes_for_clean_set() -> None:
    assert_no_analysis_only_features(
        ["hour_sin", "enso_oni_lag3m", "clearsky_index"]
    )  # no raise


def test_assert_no_analysis_only_raises_on_era5_feature() -> None:
    with pytest.raises(LeakageError):
        assert_no_analysis_only_features(["clearsky_index", "wind_shear_exponent"])


def test_prediction_time_feature_columns_drops_metadata_target_and_era5() -> None:
    columns = [
        "timestamp",
        "location_id",
        "source",
        "y",
        "hour_sin",
        "clearsky_index",
        "enso_oni_lag3m",
        "wind_shear_exponent",  # ERA5-derived -> dropped
        "wind_speed_100m",  # ERA5-only -> dropped
    ]
    selected = prediction_time_feature_columns(columns)
    assert selected == ["hour_sin", "clearsky_index", "enso_oni_lag3m"]
    assert_no_analysis_only_features(selected)  # the result is provably clean


# --------------------------------------------------------------------------- #
# Persistence baseline
# --------------------------------------------------------------------------- #


def test_persistence_forecasts_observed_value_at_origin() -> None:
    frame = _series_frame(periods=10)
    model = PersistenceForecaster().fit(frame)
    origin = frame["timestamp"].iloc[2]  # y == 2.0
    preds = model.predict(frame, pd.DatetimeIndex([origin]), [1, 3])
    assert set(preds["horizon"]) == {1, 3}
    assert (preds["y_pred"] == 2.0).all()
    expected_targets = [origin + pd.Timedelta(hours=h) for h in (1, 3)]
    assert sorted(preds["target_time"]) == sorted(expected_targets)


def test_persistence_unknown_origin_is_nan() -> None:
    frame = _series_frame(periods=5)
    model = PersistenceForecaster().fit(frame)
    stranger = pd.Timestamp("2030-01-01", tz=FORTALEZA_TZ)
    preds = model.predict(frame, pd.DatetimeIndex([stranger]), [1])
    assert np.isnan(preds["y_pred"].iloc[0])


# --------------------------------------------------------------------------- #
# Climatology baseline
# --------------------------------------------------------------------------- #


def _hour_valued_frame() -> pd.DataFrame:
    # y == hour-of-day, three January days, so mean over (hour, month=1) == hour.
    idx = pd.date_range("2024-01-01", periods=72, freq="h", tz=FORTALEZA_TZ)
    return pd.DataFrame({"timestamp": idx, "y": idx.hour.astype(float)})


def test_climatology_predicts_same_hour_same_month_mean() -> None:
    frame = _hour_valued_frame()
    model = ClimatologyForecaster().fit(frame)
    origin = frame["timestamp"].iloc[0]  # 2024-01-01 00:00
    preds = model.predict(frame, pd.DatetimeIndex([origin]), [1, 6]).set_index(
        "horizon"
    )
    assert preds.loc[1, "y_pred"] == pytest.approx(1.0)  # target hour 01
    assert preds.loc[6, "y_pred"] == pytest.approx(6.0)  # target hour 06


def test_climatology_unseen_key_falls_back_to_global_mean() -> None:
    frame = _hour_valued_frame().iloc[:6]  # only hours 0..5, global mean 2.5
    model = ClimatologyForecaster().fit(frame)
    origin = frame["timestamp"].iloc[0]
    preds = model.predict(frame, pd.DatetimeIndex([origin]), [10])  # target hour 10
    assert preds["y_pred"].iloc[0] == pytest.approx(2.5)


def test_climatology_members_expose_empirical_distribution() -> None:
    frame = _hour_valued_frame()
    model = ClimatologyForecaster().fit(frame)
    target = pd.Timestamp("2024-01-04 01:00", tz=FORTALEZA_TZ)  # hour 1, month 1
    members = model.predict_members(pd.DatetimeIndex([target]))
    assert len(members) == 1
    assert sorted(members[0].tolist()) == [1.0, 1.0, 1.0]  # three Jan days at hour 1
