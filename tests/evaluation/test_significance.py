"""Diebold-Mariano (HAC, Harvey-Leybourne-Newbold) and Holm correction."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from evaluation.significance import (
    dm_test,
    dm_test_by_day,
    holm_adjust,
    newey_west_variance,
)


def test_holm_known_case() -> None:
    # sorted: .005 .01 .03 .04 -> x4 x3 x2 x1 = .02 .03 .06 .04 -> running max .06
    got = holm_adjust([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(got, [0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_keeps_order() -> None:
    got = holm_adjust([0.6, 0.9])
    np.testing.assert_allclose(got, [1.0, 1.0])
    assert holm_adjust([]).size == 0


def test_holm_is_never_smaller_than_the_raw_p() -> None:
    p = np.array([0.2, 0.001, 0.049, 0.5, 0.03])
    assert (holm_adjust(p) >= p).all()


def test_newey_west_lag_zero_is_the_biased_variance() -> None:
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert newey_west_variance(d, 0) == pytest.approx(2.0)


def test_newey_west_lag_one_hand_computed() -> None:
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    dc = d - 3.0
    gamma1 = (dc[1:] * dc[:-1]).sum() / 5  # (2 + 0 + 0 + 2) / 5 = 0.8
    expected = 2.0 + 2 * (1 - 1 / 2) * gamma1
    assert newey_west_variance(d, 1) == pytest.approx(expected)


def test_dm_iid_case_matches_hand_value() -> None:
    # d = [1..5]: mean 3, var 2 -> DM = 3 / sqrt(2/5); HLN factor sqrt(4/5), t(4).
    a = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
    b = np.ones(5)
    r = dm_test(a, b, lag=0, hln=True)
    dm = 3.0 / np.sqrt(2.0 / 5.0)
    assert r.dm_stat == pytest.approx(dm)
    assert r.stat == pytest.approx(dm * np.sqrt(4.0 / 5.0))
    assert r.p_value == pytest.approx(2 * stats.t.sf(abs(r.stat), 4))
    assert r.mean_diff == pytest.approx(3.0)
    assert r.n == 5


def test_dm_sign_negative_when_first_forecast_is_better() -> None:
    rng = np.random.default_rng(0)
    loss_b = rng.uniform(1, 2, size=200)
    loss_a = loss_b - 0.3
    r = dm_test(loss_a, loss_b, lag=3)
    assert r.mean_diff < 0 and r.stat < 0 and r.p_value < 1e-6


def test_dm_identical_losses_give_p_one() -> None:
    x = np.linspace(1, 2, 30)
    r = dm_test(x, x, lag=3)
    assert r.stat == 0.0 and r.p_value == 1.0


def test_dm_lag_is_capped_by_sample_size() -> None:
    r = dm_test(np.array([1.0, 2.0, 4.0]), np.array([0.0, 1.0, 1.0]), lag=50)
    assert r.lag == 2 and np.isfinite(r.p_value)


def test_dm_rejects_too_short_or_mismatched_input() -> None:
    with pytest.raises(ValueError):
        dm_test(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        dm_test(np.ones(5), np.ones(4))


def test_dm_by_day_aggregates_hours_before_testing() -> None:
    days = np.repeat(np.arange(40), 24)
    rng = np.random.default_rng(1)
    base = rng.uniform(1, 2, size=days.size)
    r = dm_test_by_day(base - 0.2, base, days, lag=6)
    assert r.n == 40 and r.lag == 6 and r.mean_diff == pytest.approx(-0.2)


def _ar1(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    e = rng.normal(size=n + 50)
    x = np.zeros(n + 50)
    for t in range(1, n + 50):
        x[t] = rho * x[t - 1] + e[t]
    return x[50:]


def test_hac_controls_size_under_serial_correlation_where_naive_does_not() -> None:
    # Equal-accuracy forecasts (true mean 0) with AR(1) loss differential.
    rng = np.random.default_rng(7)
    reps, n = 600, 250
    naive = hac = 0
    for _ in range(reps):
        d = _ar1(rng, n, 0.6)
        naive += dm_test(d, np.zeros(n), lag=0).p_value < 0.05
        hac += dm_test(d, np.zeros(n), lag=6).p_value < 0.05
    assert naive / reps > 0.20  # the naive variance over-rejects badly
    assert hac / reps < 0.13  # HAC brings it back near the nominal 5 %


def test_holm_with_declared_family_larger_than_the_tests_run() -> None:
    # two p-values in a declared family of 4: sorted .01 .04 -> x4 x3 = .04 .12
    got = holm_adjust([0.04, 0.01], m=4)
    np.testing.assert_allclose(got, [0.12, 0.04])
    # m == len(p) is the plain Holm; m < len(p) is a mistake
    np.testing.assert_allclose(
        holm_adjust([0.04, 0.01], m=2), holm_adjust([0.04, 0.01])
    )
    with pytest.raises(ValueError, match="m="):
        holm_adjust([0.04, 0.01, 0.5], m=2)


def test_block_bootstrap_skill_brackets_a_known_skill() -> None:
    from evaluation.significance import block_bootstrap_skill

    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(120), 24)
    base = 10.0 + rng.normal(scale=1.0, size=days.size)
    model = 0.6 * base  # skill is exactly 0.4 on every sample
    skill, lo, hi = block_bootstrap_skill(model, base, days, block=7, n_boot=200)
    assert skill == pytest.approx(0.4) and lo == pytest.approx(0.4)
    assert hi == pytest.approx(0.4)
    noisy = 0.6 * base + rng.normal(scale=2.0, size=days.size).clip(-1.5, 1.5)
    skill, lo, hi = block_bootstrap_skill(noisy, base, days, block=7, n_boot=300)
    assert lo < skill < hi and hi - lo > 0.0


def test_block_bootstrap_skill_is_deterministic_and_rejects_short_series() -> None:
    from evaluation.significance import block_bootstrap_skill

    days = np.repeat(np.arange(30), 4)
    rng = np.random.default_rng(2)
    a, b = rng.random(120), rng.random(120) + 0.5
    assert block_bootstrap_skill(a, b, days) == block_bootstrap_skill(a, b, days)
    with pytest.raises(ValueError, match="days"):
        block_bootstrap_skill(a[:8], b[:8], days[:8], block=7)
