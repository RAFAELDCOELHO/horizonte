"""Tests for walk-forward (expanding-window) backtesting and skill scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from evaluation.backtesting import (
    climatology_crps,
    expanding_window_splits,
    walk_forward_evaluate,
)
from evaluation.metrics import mae
from models.forecasting import ClimatologyForecaster, PersistenceForecaster


def _daily_cycle_frame(days: int = 120) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz=FORTALEZA_TZ)
    y = np.sin(2.0 * np.pi * idx.hour.to_numpy() / 24.0)
    return pd.DataFrame({"timestamp": idx, "y": y.astype(float)})


# --------------------------------------------------------------------------- #
# Expanding-window splits
# --------------------------------------------------------------------------- #


def test_expanding_window_splits_expand_and_dont_overlap() -> None:
    idx = pd.DatetimeIndex(_daily_cycle_frame(days=120)["timestamp"])
    splits = list(expanding_window_splits(idx, initial_train_days=30, test_days=30))
    assert len(splits) == 3  # tests for days [30,60), [60,90), [90,120)
    (tr0, te0), (tr1, _), (_, te2) = splits
    assert tr0.max() < te0.min()  # train strictly precedes its test
    assert len(tr1) > len(tr0)  # window expands each fold
    assert te0.max() < te2.min()  # test windows are ordered, non-overlapping
    assert len(te0) == 30 * 24  # a 30-day test window of hourly data


def test_expanding_window_splits_stop_when_no_test_data() -> None:
    idx = pd.DatetimeIndex(_daily_cycle_frame(days=45)["timestamp"])
    splits = list(expanding_window_splits(idx, initial_train_days=30, test_days=30))
    assert len(splits) == 1  # only days [30,45) remain; next window is empty


# --------------------------------------------------------------------------- #
# Walk-forward evaluation + skill score
# --------------------------------------------------------------------------- #


def test_walk_forward_persistence_against_itself_is_zero_skill() -> None:
    frame = _daily_cycle_frame(days=120)
    metrics = walk_forward_evaluate(
        frame,
        PersistenceForecaster,
        horizons=[1, 12],
        initial_train_days=30,
        test_days=30,
    )
    assert set(metrics.index) == {1, 12}
    assert (metrics["n"] > 0).all()
    assert metrics.loc[1, "skill_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert metrics.loc[1, "crps"] == pytest.approx(metrics.loc[1, "mae"])  # point CRPS


def test_walk_forward_skips_horizon_with_no_target_data() -> None:
    frame = _daily_cycle_frame(days=60)
    metrics = walk_forward_evaluate(
        frame,
        PersistenceForecaster,
        horizons=[1, 100_000],  # 100k h is far beyond the data -> no targets
        initial_train_days=30,
        test_days=30,
    )
    assert set(metrics.index) == {1}  # the unreachable horizon is dropped


def test_walk_forward_climatology_beats_persistence_on_daily_cycle() -> None:
    frame = _daily_cycle_frame(days=120)
    metrics = walk_forward_evaluate(
        frame,
        ClimatologyForecaster,
        horizons=[12],
        initial_train_days=30,
        test_days=30,
    )
    # A pure daily cycle is learned exactly by climatology; persistence at the
    # anti-phase horizon (12 h) is badly wrong -> large positive skill.
    assert metrics.loc[12, "skill_rmse"] > 0.5
    assert metrics.loc[12, "rmse"] >= 0.0


# --------------------------------------------------------------------------- #
# Distribution-aware CRPS for climatology
# --------------------------------------------------------------------------- #


def test_climatology_crps_uses_empirical_distribution() -> None:
    # The (hour 0, month 1) distribution is {4, 6}; target y = 5 = its mean.
    idx = pd.to_datetime(
        ["2024-01-01 00:00", "2024-01-02 00:00", "2024-01-03 12:00"]
    ).tz_localize(FORTALEZA_TZ)
    frame = pd.DataFrame({"timestamp": idx, "y": [4.0, 6.0, 1.0]})
    model = ClimatologyForecaster().fit(frame)
    target = pd.DatetimeIndex([pd.Timestamp("2024-01-05 00:00", tz=FORTALEZA_TZ)])

    score = climatology_crps(model, [5.0], target)
    # Ensemble CRPS for members {4,6} at y=5 equals 0.5.
    assert score == pytest.approx(0.5)
    # A point forecast (the mean, 5) would give CRPS == MAE == 0; the distribution
    # makes CRPS meaningfully different.
    assert score != pytest.approx(mae([5.0], [5.0]))
