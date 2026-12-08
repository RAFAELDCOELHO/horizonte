"""Tests for EnbPI-style conformal prediction intervals."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.conformal import EnbPIConformal


def test_predict_offsets_are_residual_quantiles() -> None:
    residuals = np.linspace(-1.0, 1.0, 101)  # symmetric, quantiles are exact
    model = EnbPIConformal().fit(residuals)
    lower, upper = model.predict(np.array([5.0]), alpha=0.10)
    assert lower[0] == pytest.approx(5.0 + np.quantile(residuals, 0.10))
    assert upper[0] == pytest.approx(5.0 + np.quantile(residuals, 0.90))


def test_predict_is_vectorized_and_ordered() -> None:
    model = EnbPIConformal().fit(np.linspace(-2.0, 2.0, 201))
    point = np.array([0.0, 1.0, 2.0])
    lower, upper = model.predict(point, alpha=0.10)
    assert lower.shape == upper.shape == point.shape
    assert np.all(lower <= upper)


def test_asymmetric_residuals_give_asymmetric_band() -> None:
    # Right-skewed residuals: upper offset should exceed |lower offset|.
    rng = np.random.default_rng(0)
    residuals = rng.exponential(1.0, 5000) - 1.0
    model = EnbPIConformal().fit(residuals)
    lower, upper = model.predict(np.array([0.0]), alpha=0.10)
    assert abs(upper[0]) > abs(lower[0])


def test_calibrated_interval_hits_nominal_coverage() -> None:
    rng = np.random.default_rng(1)
    cal = rng.normal(0.0, 1.0, 10000)
    model = EnbPIConformal().fit(cal)
    fresh = rng.normal(0.0, 1.0, 10000)  # same distribution -> ~80% inside
    lower, upper = model.predict(np.zeros(10000), alpha=0.10)
    coverage = np.mean((fresh >= lower) & (fresh <= upper))
    assert 0.78 <= coverage <= 0.82


def test_fit_requires_residuals() -> None:
    with pytest.raises(ValueError):
        EnbPIConformal().fit(np.array([]))


def test_online_update_widens_interval_under_drift() -> None:
    rng = np.random.default_rng(2)
    model = EnbPIConformal(window=100).fit(rng.normal(0.0, 0.1, 100))
    lo0, hi0 = model.predict(np.array([0.0]), alpha=0.10)
    for residual in rng.normal(0.0, 1.0, 200):  # test residuals drift larger
        model.update(residual)
    lo1, hi1 = model.predict(np.array([0.0]), alpha=0.10)
    assert (hi1[0] - lo1[0]) > (hi0[0] - lo0[0])  # the band tracks the drift
