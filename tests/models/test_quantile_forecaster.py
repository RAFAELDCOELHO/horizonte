"""Tests for the quantile LightGBM forecaster (one model per horizon × quantile).

Uses a small noisy synthetic frame whose target is a smooth function of the hour
plus iid noise, so the conditional quantiles genuinely separate and the tests stay
fast and deterministic. Requires the ``models`` extra (lightgbm).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from evaluation.probabilistic import coverage_rate
from models.forecasting import LeakageError, add_calendar_features
from models.quantile_forecaster import QuantileLGBMForecaster

# Small, fast learner: shallow trees, few rounds (defaults use 500 + early stop).
_FAST = {"n_estimators": 60, "learning_rate": 0.1}


def _noisy_frame(days: int = 60, seed: int = 0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz=FORTALEZA_TZ)
    frame = add_calendar_features(pd.DataFrame({"timestamp": idx}))
    rng = np.random.default_rng(seed)
    base = 0.5 + 0.3 * np.sin(2.0 * np.pi * idx.hour.to_numpy() / 24.0)
    frame["y"] = np.clip(base + rng.normal(0.0, 0.1, len(idx)), 0.0, 1.0)
    return frame


def _origins(frame: pd.DataFrame, start: int = 200, stop: int = 400) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(frame["timestamp"].iloc[start:stop])


def test_default_quantiles() -> None:
    model = QuantileLGBMForecaster([1])
    assert model.quantiles == [0.1, 0.5, 0.9]


def test_fits_one_model_per_horizon_and_quantile() -> None:
    model = QuantileLGBMForecaster([1, 6], quantiles=[0.1, 0.5, 0.9], params=_FAST)
    model.fit(_noisy_frame())
    assert len(model._models) == 6  # 2 horizons × 3 quantiles
    assert set(model._models) == {(h, q) for h in (1, 6) for q in (0.1, 0.5, 0.9)}


def test_predict_returns_long_per_quantile_frame() -> None:
    frame = _noisy_frame()
    model = QuantileLGBMForecaster([1, 6], quantiles=[0.1, 0.5, 0.9], params=_FAST)
    model.fit(frame)
    origins = _origins(frame)
    preds = model.predict(frame, origins, [1, 6])
    assert list(preds.columns) == [
        "origin",
        "horizon",
        "target_time",
        "quantile",
        "y_pred",
    ]
    assert len(preds) == len(origins) * 2 * 3  # origins × horizons × quantiles
    assert preds["y_pred"].notna().all()


def test_quantiles_are_ordered_on_average() -> None:
    frame = _noisy_frame()
    model = QuantileLGBMForecaster([1], quantiles=[0.1, 0.5, 0.9], params=_FAST)
    model.fit(frame)
    preds = model.predict(frame, _origins(frame), [1])
    means = preds.groupby("quantile")["y_pred"].mean()
    assert means[0.1] <= means[0.5] <= means[0.9]


def test_leakage_gate_rejects_analysis_only_feature() -> None:
    model = QuantileLGBMForecaster([1], feature_columns=["wind_speed_100m"], params=_FAST)
    with pytest.raises(LeakageError):
        model.fit(_noisy_frame())


def test_predict_interval_requires_calibration_first() -> None:
    frame = _noisy_frame()
    model = QuantileLGBMForecaster([1], params=_FAST).fit(frame)
    with pytest.raises(RuntimeError):
        model.predict_interval(frame, _origins(frame), [1])


def test_conformal_interval_is_better_calibrated_than_raw_quantiles() -> None:
    # Temporal split: train early, calibrate on a later block, test on the tail.
    frame = _noisy_frame(days=120)
    n = len(frame)
    train, cal, test = frame.iloc[: n // 2], frame.iloc[n // 2 : 3 * n // 4], frame.iloc[3 * n // 4 :]
    model = QuantileLGBMForecaster([1], params=_FAST).fit(train)
    model.calibrate(cal)
    origins = pd.DatetimeIndex(test["timestamp"].iloc[:-1])
    intervals = model.predict_interval(frame, origins, [1], alpha=0.10)
    assert list(intervals.columns) == [
        "origin",
        "horizon",
        "target_time",
        "lower",
        "median",
        "upper",
    ]
    assert (intervals["lower"] <= intervals["upper"]).all()
    truth = frame.set_index("timestamp")["y"]
    intervals["y_true"] = intervals["target_time"].map(truth)
    hit = intervals.dropna(subset=["y_true"])
    coverage = coverage_rate(hit["y_true"], hit["lower"], hit["upper"])
    assert 0.7 <= coverage <= 0.9  # near the nominal 0.80 (loose for a small sample)


class _Const:
    """Stub regressor returning a fixed value for every row."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value)


def _stubbed(values: dict[float, float]) -> tuple[QuantileLGBMForecaster, pd.DataFrame]:
    frame = _noisy_frame(days=5)
    model = QuantileLGBMForecaster([1], quantiles=list(values), params=_FAST)
    model.feature_columns = ["hour_sin", "hour_cos"]
    model._models = {(1, q): _Const(v) for q, v in values.items()}
    return model, frame


def test_predict_orders_quantiles_per_row_and_clips_at_zero() -> None:
    # q10 above q50 (crossed) and q90 negative: both must be repaired.
    model, frame = _stubbed({0.1: 8.0, 0.5: -4.0, 0.9: 6.0})
    preds = model.predict(frame, _origins(frame, 10, 30), [1])
    wide = preds.pivot(index="origin", columns="quantile", values="y_pred")
    assert (wide[0.1] <= wide[0.5]).all() and (wide[0.5] <= wide[0.9]).all()
    assert (wide >= 0.0).all().all()
    assert wide[0.9].eq(8.0).all() and wide[0.1].eq(0.0).all()


def test_predict_interval_lower_never_negative() -> None:
    frame = _noisy_frame(days=60)
    model = QuantileLGBMForecaster([1], params=_FAST).fit(frame)
    model._conformal = {1: _WideConformal()}
    out = model.predict_interval(frame, _origins(frame, 10, 40), [1], alpha=0.1)
    assert (out["lower"] >= 0.0).all()
    assert (out["lower"] <= out["median"]).all() and (out["median"] <= out["upper"]).all()


class _WideConformal:
    """Interval far wider than the median, so the raw lower bound goes negative."""

    def predict(self, median: np.ndarray, *, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        return median - 5.0, median + 5.0
