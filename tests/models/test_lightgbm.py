"""Tests for the LightGBM forecasters (per-horizon and horizon-as-feature) + SHAP.

Uses a small synthetic frame whose target is a smooth function of the hour, so the
calendar features make it learnable and the tests stay fast and deterministic.
Requires the ``models`` extra (lightgbm, shap).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from evaluation.backtesting import walk_forward_evaluate
from models.forecasting import (
    LeakageError,
    LightGBMHorizonFeature,
    LightGBMPerHorizon,
    add_calendar_features,
    prediction_time_feature_columns,
)


def _learnable_frame(days: int = 40) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz=FORTALEZA_TZ)
    frame = add_calendar_features(pd.DataFrame({"timestamp": idx}))
    frame["y"] = 0.5 + 0.4 * np.sin(2.0 * np.pi * idx.hour.to_numpy() / 24.0)
    return frame


def _origins(
    frame: pd.DataFrame, start: int = 100, stop: int = 110
) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(frame["timestamp"].iloc[start:stop])


# --------------------------------------------------------------------------- #
# Per-horizon model
# --------------------------------------------------------------------------- #


def test_per_horizon_predict_shape_and_horizons() -> None:
    frame = _learnable_frame()
    model = LightGBMPerHorizon([1, 6]).fit(frame)
    origins = _origins(frame)
    preds = model.predict(frame, origins, [1, 6])
    assert list(preds.columns) == ["origin", "horizon", "target_time", "y_pred"]
    assert set(preds["horizon"]) == {1, 6}
    assert len(preds) == len(origins) * 2
    assert preds["y_pred"].notna().all()


def test_per_horizon_learns_the_signal() -> None:
    frame = _learnable_frame(days=40)
    metrics = walk_forward_evaluate(
        frame,
        lambda: LightGBMPerHorizon([1]),
        horizons=[1],
        initial_train_days=20,
        test_days=10,
    )
    assert metrics.loc[1, "rmse"] < 0.1  # signal amplitude is 0.4 -> clearly learned


def test_per_horizon_excludes_era5_features_from_training() -> None:
    frame = _learnable_frame()
    frame["wind_speed_100m"] = 7.0  # ERA5-only
    frame["wind_shear_exponent"] = 0.2  # ERA5-derived
    model = LightGBMPerHorizon([1]).fit(frame)
    assert "wind_shear_exponent" not in model.feature_columns
    assert "wind_speed_100m" not in model.feature_columns
    assert set(model.feature_columns) == set(
        prediction_time_feature_columns(frame.columns)
    )


def test_per_horizon_rejects_explicit_era5_feature() -> None:
    frame = _learnable_frame()
    frame["wind_shear_exponent"] = 0.2
    with pytest.raises(LeakageError):
        LightGBMPerHorizon(
            [1], feature_columns=["hour_sin", "wind_shear_exponent"]
        ).fit(frame)


def test_per_horizon_shap_ranks_calendar_signal_first() -> None:
    frame = _learnable_frame()
    model = LightGBMPerHorizon([1]).fit(frame)
    importance = model.shap_importance(frame.iloc[:200], horizon=1)
    assert isinstance(importance, pd.Series)
    assert list(importance.index) == sorted(
        importance.index, key=lambda c: -importance[c]
    )  # descending
    # the hour drives the signal, so an hour feature dominates
    assert importance.index[0] in {"hour_sin", "hour_cos"}
    assert model.top_shap_features(frame.iloc[:200], horizon=1, n=15)[:1] == [
        importance.index[0]
    ]


# --------------------------------------------------------------------------- #
# Horizon-as-feature model
# --------------------------------------------------------------------------- #


def test_horizon_feature_predict_shape() -> None:
    frame = _learnable_frame()
    model = LightGBMHorizonFeature([1, 6]).fit(frame)
    origins = _origins(frame)
    preds = model.predict(frame, origins, [1, 6])
    assert set(preds["horizon"]) == {1, 6}
    assert len(preds) == len(origins) * 2
    assert preds["y_pred"].notna().all()


def test_horizon_feature_learns_the_signal() -> None:
    frame = _learnable_frame(days=40)
    metrics = walk_forward_evaluate(
        frame,
        lambda: LightGBMHorizonFeature([1, 6]),
        horizons=[1, 6],
        initial_train_days=20,
        test_days=10,
    )
    assert metrics.loc[1, "rmse"] < 0.1
    assert metrics.loc[6, "rmse"] < 0.1


def test_horizon_feature_uses_horizon_as_a_feature() -> None:
    frame = _learnable_frame()
    model = LightGBMHorizonFeature([1, 6]).fit(frame)
    assert "horizon" in model.design_columns
    importance = model.shap_importance(frame.iloc[:200], horizon=1)
    assert "horizon" in importance.index
    top = model.top_shap_features(frame.iloc[:200], horizon=1, n=15)
    assert top == list(importance.head(15).index)
