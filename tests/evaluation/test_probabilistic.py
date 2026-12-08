"""Tests for probabilistic forecast metrics: CRPS, coverage, interval width."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.probabilistic import (
    calibration_plot_data,
    coverage_rate,
    crps_quantile,
    interval_width,
)


def test_crps_quantile_zero_when_all_quantiles_hit_truth() -> None:
    # Every predicted quantile equals the observation -> pinball loss 0 everywhere.
    y = np.array([2.0, 2.0])
    q_preds = np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])
    assert crps_quantile(y, q_preds, [0.1, 0.5, 0.9]) == pytest.approx(0.0)


def test_crps_quantile_matches_hand_computed_trapezoid() -> None:
    # y=0, quantiles [.25,.5,.75], preds [-1,0,1]:
    #   pinball(.25) = (0-(-1))*.25 = .25 ; pinball(.5)=0 ; pinball(.75)=(1-0)*.25=.25
    #   2 * trapz([.25,0,.25], [.25,.5,.75]) = 2 * 0.0625 = 0.125
    y = np.array([0.0])
    q_preds = np.array([[-1.0, 0.0, 1.0]])
    assert crps_quantile(y, q_preds, [0.25, 0.5, 0.75]) == pytest.approx(0.125)


def test_crps_quantile_penalizes_a_wrong_forecast_more() -> None:
    y = np.array([0.0])
    good = np.array([[-0.5, 0.0, 0.5]])
    bad = np.array([[3.0, 4.0, 5.0]])
    qs = [0.1, 0.5, 0.9]
    assert crps_quantile(y, good, qs) < crps_quantile(y, bad, qs)


def test_crps_quantile_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError):
        crps_quantile(np.array([0.0]), np.array([[0.0, 1.0]]), [0.1, 0.5, 0.9])


def test_coverage_rate_is_fraction_inside_interval() -> None:
    y = np.arange(10, dtype=float)  # 0..9
    low = np.full(10, 0.5)
    high = np.full(10, 8.5)  # covers 1..8 -> 8 of 10
    assert coverage_rate(y, low, high) == pytest.approx(0.8)


def test_coverage_rate_counts_the_endpoints() -> None:
    y = np.array([0.0, 1.0, 2.0])
    assert coverage_rate(y, np.zeros(3), np.full(3, 2.0)) == pytest.approx(1.0)


def test_interval_width_is_mean_high_minus_low() -> None:
    low = np.array([0.0, 1.0])
    high = np.array([2.0, 5.0])  # widths 2, 4
    assert interval_width(low, high) == pytest.approx(3.0)


def test_calibration_plot_data_recovers_levels_for_a_calibrated_forecast() -> None:
    # A perfectly calibrated forecast predicts the true quantile at each level, so
    # empirical coverage P(y <= q_level) equals the level (the reliability diagonal).
    y = np.linspace(0.0, 1.0, 1001)
    levels = [0.1, 0.5, 0.9]
    q_preds = np.column_stack([np.full_like(y, np.quantile(y, lvl)) for lvl in levels])
    data = calibration_plot_data(y, q_preds, levels)
    for lvl in levels:
        assert data[lvl] == pytest.approx(lvl, abs=0.02)
    # The 10/90 interval's coverage is the difference of the two reliabilities.
    assert data[0.9] - data[0.1] == pytest.approx(0.8, abs=0.02)


def test_crps_quantile_unchanged_for_valid_sorted_input() -> None:
    # Values measured with the formula before the validation/sorting change.
    rng = np.random.default_rng(7)
    y = rng.normal(size=500)
    q3 = np.sort(rng.normal(size=(500, 3)), axis=1)
    q5 = np.sort(rng.normal(size=(500, 5)), axis=1)
    assert crps_quantile(y, q3, [0.1, 0.5, 0.9]) == pytest.approx(
        0.5880943758596634, abs=1e-12
    )
    assert crps_quantile(y, q5, [0.05, 0.25, 0.5, 0.75, 0.95]) == pytest.approx(
        0.6055769464156817, abs=1e-12
    )


def test_crps_quantile_99_levels_of_standard_normal_is_one_over_sqrt_pi() -> None:
    from scipy.stats import norm

    taus = np.arange(1, 100) / 100.0
    # Truth drawn from the same N(0,1): E[CRPS] = 1/sqrt(pi) for the full integral.
    y = norm.ppf((np.arange(1, 4001) - 0.5) / 4000)
    q_preds = np.tile(norm.ppf(taus), (y.size, 1))
    got = crps_quantile(y, q_preds, taus)
    assert got == pytest.approx(1 / np.sqrt(np.pi), abs=0.01)


def test_crps_quantile_rejects_a_single_quantile() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        crps_quantile(np.array([1.0]), np.array([[1.0]]), [0.5])


@pytest.mark.parametrize("taus", [[0.9, 0.5, 0.1], [0.1, 0.5, 0.5]])
def test_crps_quantile_rejects_unordered_or_repeated_levels(taus: list[float]) -> None:
    with pytest.raises(ValueError, match="ascending"):
        crps_quantile(np.array([1.0]), np.array([[0.0, 1.0, 2.0]]), taus)


def test_crps_quantile_crossed_row_scores_like_the_sorted_row() -> None:
    qs = [0.1, 0.5, 0.9]
    y = np.array([5.0])
    crossed = crps_quantile(y, np.array([[8.0, 4.0, 6.0]]), qs)
    ordered = crps_quantile(y, np.array([[4.0, 6.0, 8.0]]), qs)
    assert crossed == pytest.approx(ordered)
    assert ordered == pytest.approx(0.56)
