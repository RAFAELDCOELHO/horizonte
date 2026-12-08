"""Tests for forecasting metrics: RMSE, MAE, CRPS (point + ensemble), skill score."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evaluation.metrics import crps, mae, rmse, skill_score


def test_rmse_zero_for_perfect_forecast() -> None:
    assert rmse([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_rmse_known_value() -> None:
    assert rmse([0.0, 0.0], [3.0, 4.0]) == pytest.approx(math.sqrt(12.5))


def test_mae_known_value() -> None:
    assert mae([0.0, 0.0], [3.0, 4.0]) == pytest.approx(3.5)


def test_metrics_raise_on_length_mismatch() -> None:
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        mae([1.0, 2.0], [1.0])


def test_metrics_raise_on_empty() -> None:
    with pytest.raises(ValueError):
        rmse([], [])


def test_crps_point_forecast_equals_mae() -> None:
    # CRPS of a deterministic (delta) forecast reduces exactly to MAE.
    y = [0.0, 1.0, 2.0]
    f = [0.5, 0.5, 0.5]
    assert crps(y, f) == pytest.approx(mae(y, f))


def test_crps_single_member_ensemble_equals_mae() -> None:
    y = [0.0, 1.0, 2.0]
    ensemble = np.array([[0.5], [0.5], [0.5]])  # one member -> delta
    assert crps(y, ensemble) == pytest.approx(mae(y, [0.5, 0.5, 0.5]))


def test_crps_two_member_ensemble_known_value() -> None:
    # obs 0, members {-1, +1}: CRPS = mean|x-y| - 0.5*mean|x-x'|
    #   = 0.5*(1+1) - (1/(2*4))*(0+2+2+0) = 1 - 0.5 = 0.5
    y = [0.0]
    ensemble = np.array([[-1.0, 1.0]])
    assert crps(y, ensemble) == pytest.approx(0.5)


def test_crps_ensemble_raises_on_length_mismatch() -> None:
    with pytest.raises(ValueError):
        crps([0.0, 1.0], np.array([[0.5, 0.6]]))  # 2 obs, 1 ensemble row


def test_crps_ensemble_raises_on_empty() -> None:
    with pytest.raises(ValueError):
        crps([], np.empty((0, 3)))


def test_crps_sharp_correct_ensemble_beats_spread() -> None:
    # A tight ensemble on the truth scores better (lower) than a wide one.
    y = [0.0]
    tight = np.array([[-0.1, 0.0, 0.1]])
    wide = np.array([[-2.0, 0.0, 2.0]])
    assert crps(y, tight) < crps(y, wide)


def test_skill_score_perfect_model_is_one() -> None:
    assert skill_score(0.0, 1.0) == pytest.approx(1.0)


def test_skill_score_equal_to_reference_is_zero() -> None:
    assert skill_score(1.0, 1.0) == pytest.approx(0.0)


def test_skill_score_worse_than_reference_is_negative() -> None:
    assert skill_score(2.0, 1.0) == pytest.approx(-1.0)


def test_skill_score_nan_when_reference_zero() -> None:
    assert math.isnan(skill_score(0.5, 0.0))
