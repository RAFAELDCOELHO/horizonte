"""Full-distribution scoring: dense CRPS, PIT, reliability, conditional coverage."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from evaluation.probabilistic import (
    DENSE_LEVELS,
    aligned_quantiles,
    conditional_coverage,
    crps_dense,
    crps_dense_per_obs,
    crps_quantile,
    dense_walk_forward,
    pinball_by_level,
    pit_histogram,
    pit_values,
    predictive_quantiles,
    ramp_mask,
    reliability,
)
from models.d1 import MondrianMedian, conformalize

_ND = NormalDist()


def _normal_quantiles(n_rows: int) -> np.ndarray:
    row = np.array([_ND.inv_cdf(t) for t in DENSE_LEVELS])
    return np.tile(row, (n_rows, 1))


def test_dense_levels_are_99_open_interval() -> None:
    assert len(DENSE_LEVELS) == 99
    assert DENSE_LEVELS[0] == pytest.approx(0.01)
    assert DENSE_LEVELS[-1] == pytest.approx(0.99)
    assert DENSE_LEVELS[9] == pytest.approx(0.10)


def test_full_crps_of_standard_normal_matches_closed_form() -> None:
    # E[CRPS(N(0,1), Y)] for Y ~ N(0,1) is 1/sqrt(pi). y on a deterministic
    # equal-probability grid -> the expectation without sampling noise.
    n = 4000
    y = np.array([_ND.inv_cdf((i + 0.5) / n) for i in range(n)])
    got = crps_dense(y, _normal_quantiles(n))
    assert got == pytest.approx(1 / np.sqrt(np.pi), abs=0.005)


def test_full_crps_of_a_point_mass_is_the_absolute_error() -> None:
    y = np.array([3.0, -1.0, 0.5])
    point = np.array([1.0, 1.0, 0.5])
    q = np.repeat(point[:, None], len(DENSE_LEVELS), axis=1)
    np.testing.assert_allclose(crps_dense_per_obs(y, q), np.abs(y - point))


def test_full_crps_is_at_least_the_central_one() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    q = _normal_quantiles(500)
    central = crps_quantile(y, q[:, [9, 49, 89]], [0.1, 0.5, 0.9])
    assert crps_dense(y, q) > central


def test_pinball_by_level_matches_hand_value() -> None:
    # y=0, quantile forecast 1 at every level: pinball = (1-0)(1-tau).
    q = np.ones((2, len(DENSE_LEVELS)))
    got = pinball_by_level(np.zeros(2), q)
    np.testing.assert_allclose(got, 1.0 - DENSE_LEVELS)


def test_pit_of_a_calibrated_forecast_is_uniform() -> None:
    rng = np.random.default_rng(1)
    n = 40000
    y = rng.normal(size=n)
    hist = pit_histogram(pit_values(y, _normal_quantiles(n)), bins=10)
    assert hist.sum() == pytest.approx(1.0)
    assert np.abs(hist - 0.1).max() < 0.01


def test_pit_of_an_overconfident_forecast_is_u_shaped() -> None:
    rng = np.random.default_rng(2)
    n = 20000
    y = rng.normal(size=n) * 2.0  # truth twice as wide as the forecast
    hist = pit_histogram(pit_values(y, _normal_quantiles(n)), bins=10)
    assert hist[0] > 0.2 and hist[-1] > 0.2
    assert hist[4] < 0.06


def test_pit_randomises_over_ties_at_a_point_mass() -> None:
    # Forecast mass entirely at 0 and y == 0: PIT must spread over [0, 1].
    n = 20000
    q = np.zeros((n, len(DENSE_LEVELS)))
    hist = pit_histogram(pit_values(np.zeros(n), q), bins=10)
    assert np.abs(hist - 0.1).max() < 0.02


def test_pit_is_nan_for_missing_forecast_rows() -> None:
    q = _normal_quantiles(2)
    q[1, 5] = np.nan
    pit = pit_values(np.array([0.0, 0.0]), q)
    assert np.isfinite(pit[0]) and np.isnan(pit[1])


def test_reliability_equals_level_for_calibrated_forecast() -> None:
    rng = np.random.default_rng(3)
    n = 40000
    pit = pit_values(rng.normal(size=n), _normal_quantiles(n))
    levels = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    np.testing.assert_allclose(reliability(pit, levels), levels, atol=0.01)


def test_ramp_mask_flags_top_decile_of_three_hour_change() -> None:
    hours = np.tile(np.arange(24), 10)
    day = np.repeat(np.arange(10), 24)
    y = np.zeros(240)
    y[day == 4] += np.where(hours[day == 4] >= 12, 100.0, 0.0)  # one big step
    flagged = ramp_mask(y, day, hours, quantile=0.9)
    assert flagged.sum() >= 1
    assert set(np.unique(day[flagged])) == {4}
    assert not flagged[hours < 3].any()  # no 3 h change at the start of a day


def test_conditional_coverage_by_group() -> None:
    y = np.array([1.0, 5.0, 1.0, 1.0])
    lo, hi = np.zeros(4), np.full(4, 2.0)
    g = pd.Series(["a", "a", "b", "b"])
    out = conditional_coverage(y, lo, hi, g)
    assert out.loc["a", "coverage"] == pytest.approx(0.5)
    assert out.loc["b", "coverage"] == pytest.approx(1.0)
    assert out["n"].tolist() == [2, 2]


# --- predictive distribution from the production calibrator's own window ---


def _frame(days: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for issue in pd.date_range("2025-01-01", periods=days):
        for h in range(24):
            base = 50.0 + 20.0 * np.sin(h / 24 * 2 * np.pi)
            tt = (issue + pd.Timedelta(days=1, hours=h)).tz_localize("UTC-03:00")
            rows.append(
                {
                    "issue_date": issue,
                    "hour": h,
                    "target_time": tt,
                    "q0.1": base - 8,
                    "q0.5": base,
                    "q0.9": base + 8,
                    "y": base + rng.normal(scale=6.0),
                }
            )
    return pd.DataFrame(rows)


def test_predictive_quantiles_floor_and_order() -> None:
    q50 = np.array([1.0, 50.0])
    offsets = np.tile(np.linspace(-10, 10, 99), (2, 1))
    q = predictive_quantiles(q50, offsets)
    assert (q >= 0).all()
    assert (np.diff(q, axis=1) >= 0).all()
    assert q[1, 49] == pytest.approx(50.0)


def test_dense_walk_forward_uses_the_calibrator_window() -> None:
    frame = _frame()
    cal = MondrianMedian(60, miscoverage=0.2, gamma=0.005)
    out, _aligned, dense = dense_walk_forward(frame, cal)
    # reference: a fresh calibrator through the production conformalize
    ref = conformalize(frame, MondrianMedian(60, miscoverage=0.2, gamma=0.005))
    pd.testing.assert_series_equal(out["conf_lo"], ref["conf_lo"].reindex(out.index))
    pd.testing.assert_series_equal(out["conf_hi"], ref["conf_hi"].reindex(out.index))
    # the last issue day: dense median = q50 + median of that hour's last residuals
    last = frame["issue_date"].max()
    row = frame[(frame["issue_date"] == last) & (frame["hour"] == 7)].iloc[0]
    hist = frame[
        (frame["hour"] == 7)
        & (
            frame["target_time"]
            <= last.tz_localize("UTC-03:00") - pd.Timedelta(hours=1)
        )
    ].tail(60)
    expected = row["q0.5"] + np.median(hist["y"] - hist["q0.5"])
    idx = frame.index[(frame["issue_date"] == last) & (frame["hour"] == 7)][0]
    assert dense.loc[idx, 0.5] == pytest.approx(max(expected, 0.0))
    assert list(dense.columns) == list(DENSE_LEVELS)


def test_dense_walk_forward_does_not_peek_at_future_targets() -> None:
    frame = _frame()
    clean = dense_walk_forward(frame, MondrianMedian(60, miscoverage=0.2))[2]
    poisoned = frame.copy()
    late = poisoned["issue_date"] >= pd.Timestamp("2025-02-05")
    poisoned.loc[late, "y"] += 1e6
    dirty = dense_walk_forward(poisoned, MondrianMedian(60, miscoverage=0.2))[2]
    early = (frame["issue_date"] <= pd.Timestamp("2025-02-05")).to_numpy()
    pd.testing.assert_frame_equal(clean[early], dirty[early])


def test_dense_walk_forward_normalises_sunrise_hours_like_the_calibrator() -> None:
    frame = _frame()
    cal = MondrianMedian(60, miscoverage=0.2, normalised_hours=(5, 6))
    out, _aligned, dense = dense_walk_forward(frame, cal)
    # constant 16 MW spread -> normalised residual offsets scale back by 16
    last = frame["issue_date"].max()
    i5 = frame.index[(frame["issue_date"] == last) & (frame["hour"] == 5)][0]
    hist = frame[
        (frame["hour"] == 5)
        & (
            frame["target_time"]
            <= last.tz_localize("UTC-03:00") - pd.Timedelta(hours=1)
        )
    ].tail(60)
    expected = frame.loc[i5, "q0.5"] + 16.0 * np.median(
        (hist["y"] - hist["q0.5"]) / 16.0
    )
    assert dense.loc[i5, 0.5] == pytest.approx(expected)
    assert out.loc[i5, "conf_lo"] <= out.loc[i5, "q0.5"]


# --- distribution aligned to the delivered interval ---------------------------


def _aligned_run(**cal_kwargs):
    frame = _frame()
    cal = MondrianMedian(60, miscoverage=0.2, gamma=0.005, **cal_kwargs)
    out, aligned, window = dense_walk_forward(frame, cal)
    ok = out["conf_lo"].notna() & np.isfinite(out["conf_hi"])
    return frame, out, aligned, window, ok


def test_aligned_grid_reproduces_the_delivered_levels_exactly() -> None:
    frame, out, aligned, _, ok = _aligned_run()
    assert ok.sum() > 400
    np.testing.assert_array_equal(
        aligned.loc[ok, 0.1].to_numpy(), out.loc[ok, "conf_lo"].to_numpy()
    )
    np.testing.assert_array_equal(
        aligned.loc[ok, 0.5].to_numpy(), frame.loc[ok, "q0.5"].to_numpy()
    )
    np.testing.assert_array_equal(
        aligned.loc[ok, 0.9].to_numpy(), out.loc[ok, "conf_hi"].to_numpy()
    )


def test_aligned_10_90_coverage_equals_the_delivered_coverage() -> None:
    frame, out, aligned, window, ok = _aligned_run()
    y = frame.loc[ok, "y"].to_numpy()
    delivered = np.mean((y >= out.loc[ok, "conf_lo"]) & (y <= out.loc[ok, "conf_hi"]))
    grid = np.mean((y >= aligned.loc[ok, 0.1]) & (y <= aligned.loc[ok, 0.9]))
    assert grid == delivered
    raw_grid = np.mean((y >= window.loc[ok, 0.1]) & (y <= window.loc[ok, 0.9]))
    assert raw_grid <= delivered + 1e-9  # the raw window never exceeds the delivered


def test_aligned_grid_is_monotone_nonnegative_and_keeps_window_shape() -> None:
    _, _, aligned, window, ok = _aligned_run()
    a = aligned[ok].to_numpy()
    assert (np.diff(a, axis=1) >= 0).all() and (a >= 0).all()
    # lower tail is a positive multiple of the window's: ordering of levels agrees
    assert (a[:, 0] <= a[:, 9]).all() and (a[:, 89] <= a[:, 98]).all()


def test_aligned_grid_handles_the_sunrise_normalisation() -> None:
    frame, out, aligned, _, ok = _aligned_run(normalised_hours=(5, 6))
    np.testing.assert_array_equal(
        aligned.loc[ok, 0.9].to_numpy(), out.loc[ok, "conf_hi"].to_numpy()
    )


def test_aligned_quantiles_known_case() -> None:
    lv = DENSE_LEVELS
    off = np.tile(np.linspace(-10, 10, 99), (1, 1))  # window: uniform on [-10, 10]
    q = aligned_quantiles([50.0], off, [30.0], [80.0], lv)
    assert q[0, 9] == 30.0 and q[0, 49] == 50.0 and q[0, 89] == 80.0
    # half-way down the lower half (level 0.3) sits half-way to the anchor
    d01, d03 = off[0, 9] - off[0, 49], off[0, 29] - off[0, 49]
    assert q[0, 29] == pytest.approx(50.0 + (30.0 - 50.0) * d03 / d01)


def test_aligned_quantiles_clip_at_zero_and_flat_windows() -> None:
    lv = DENSE_LEVELS
    off = np.zeros((1, 99))  # flat window: ramp fallback
    q = aligned_quantiles([10.0], off, [0.0], [30.0], lv)
    assert q[0, 9] == 0.0 and q[0, 89] == 30.0 and (q >= 0).all()
    assert (np.diff(q, axis=1) >= 0).all()
    # delivered bound equal to the median collapses that half
    q2 = aligned_quantiles([10.0], np.linspace(-5, 5, 99)[None, :], [10.0], [20.0], lv)
    assert (q2[0, :50] == 10.0).all()


def test_aligned_quantiles_nan_for_unbounded_or_missing_interval() -> None:
    off = np.tile(np.linspace(-5, 5, 99), (2, 1))
    q = aligned_quantiles([10.0, 10.0], off, [5.0, np.nan], [np.inf, 15.0])
    assert np.isnan(q).all()


# --- interval score (Winkler) and CRPS by lead time ---------------------------


def test_interval_score_by_hand() -> None:
    from evaluation.probabilistic import interval_score

    # alpha = 0.2 -> penalty factor 2/alpha = 10; interval [2, 6] has width 4.
    got = interval_score([4.0, 1.0, 9.0, 2.0, 6.0], 2.0, 6.0, 0.2)
    #   inside: 4 | below by 1: 4 + 10*1 | above by 3: 4 + 10*3 | on the edges: 4, 4
    np.testing.assert_allclose(got, [4.0, 14.0, 34.0, 4.0, 4.0])


def test_interval_score_alpha_scales_the_penalty_and_rejects_bad_input() -> None:
    from evaluation.probabilistic import interval_score

    # alpha = 0.5 -> factor 4: y = 8, [0, 4] -> 4 + 4*4 = 20
    assert interval_score([8.0], [0.0], [4.0], 0.5)[0] == pytest.approx(20.0)
    with pytest.raises(ValueError, match="alpha"):
        interval_score([1.0], [0.0], [2.0], 1.0)
    with pytest.raises(ValueError, match="lo > hi"):
        interval_score([1.0], [3.0], [2.0], 0.2)


def test_interval_score_is_the_scaled_sum_of_the_two_pinballs() -> None:
    """Gneiting-Raftery: IS = (2/alpha) (pinball_{a/2}(lo) + pinball_{1-a/2}(hi))."""
    from evaluation.probabilistic import _pinball, interval_score

    rng = np.random.default_rng(1)
    y = rng.normal(size=500)
    lo, hi, a = np.full(500, -1.0), np.full(500, 1.0), 0.2
    pin = (
        _pinball(y, lo[:, None], np.array([a / 2]))[:, 0]
        + _pinball(y, hi[:, None], np.array([1 - a / 2]))[:, 0]
    )
    np.testing.assert_allclose(interval_score(y, lo, hi, a), pin * 2 / a)


def test_crps_by_lead_groups_blocks_from_the_origin() -> None:
    from evaluation.probabilistic import crps_by_lead

    lead = np.arange(11, 35)  # emission 13:00, targets 00..23 of D+1
    crps = lead.astype(float)  # loss = lead, so block means are known
    out = crps_by_lead(crps, lead, block=6)
    assert list(out.index) == ["11–16 h", "17–22 h", "23–28 h", "29–34 h"]
    np.testing.assert_allclose(out["crps"], [13.5, 19.5, 25.5, 31.5])
    assert list(out["n"]) == [6, 6, 6, 6]


def test_crps_by_lead_skips_nan_and_empty_blocks() -> None:
    from evaluation.probabilistic import crps_by_lead

    lead = np.array([11, 12, 30, 31])
    crps = np.array([1.0, np.nan, 5.0, 7.0])
    out = crps_by_lead(crps, lead, block=6, origin=11)
    assert list(out.index) == ["11–16 h", "29–34 h"]
    np.testing.assert_allclose(out["crps"], [1.0, 6.0])
    assert list(out["n"]) == [1, 2]
