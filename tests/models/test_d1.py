"""D+1 models: quantile LightGBM, baselines, per-hour conformal, skill CI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.d1 import (
    QUANTILES,
    WIND_BIAS,
    WIND_EARLY_STOPPING,
    WIND_PARAMS,
    ClimatologyD1,
    D1QuantileModel,
    HourlyConformal,
    block_bootstrap_skill,
    recent_bias_correct,
    smart_persistence,
)


def _frame(n_days: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = pd.DataFrame(
        [(d, h) for d in days for h in range(24)], columns=["issue_date", "hour"]
    )
    rows["target_time"] = rows["issue_date"] + pd.to_timedelta(rows["hour"] + 24, "h")
    shape = np.clip(np.sin((rows["hour"] - 6) / 12 * np.pi), 0, None)
    rows["scale"] = 1000.0
    rows["clearsky_ghi"] = 900.0 * shape
    rows["same_hour_d1"] = 800 * shape + rng.normal(0, 20, len(rows)).clip(0)
    rows["last_obs"] = rows["mean_24h"] = rows["same_hour_d7"] = rows["same_hour_d1"]
    rows["kt_d1"] = 0.8
    rows["y"] = 800 * shape + rng.normal(0, 30, len(rows))
    return rows


FEATURES = ["hour", "clearsky_ghi", "same_hour_d1", "last_obs", "kt_d1"]


def test_quantile_model_returns_ordered_nonnegative_mw() -> None:
    frame = _frame()
    model = D1QuantileModel(FEATURES, params={"n_estimators": 30}).fit(frame)
    pred = model.predict(frame)
    cols = [f"q{q}" for q in QUANTILES]
    assert list(pred.columns) == cols
    assert (pred[cols].diff(axis=1).iloc[:, 1:] >= 0).all().all()
    assert (pred[cols] >= 0).all().all()
    assert pred["q0.5"].max() > 100  # de-normalized back to MW


def test_quantile_model_ignores_rows_without_target() -> None:
    frame = _frame()
    frame.loc[:100, "y"] = np.nan
    D1QuantileModel(FEATURES, params={"n_estimators": 5}).fit(frame)


def test_climatology_is_scale_relative_hour_month_mean() -> None:
    frame = _frame()
    clim = ClimatologyD1().fit(frame)
    test = frame.copy()
    test["scale"] = 2000.0  # doubled capacity -> doubled forecast
    noon = test["hour"] == 12
    expected = 2 * frame.loc[frame["hour"] == 12, "y"].mean()
    assert clim.predict(test)[noon].mean() == pytest.approx(expected, rel=0.05)


def test_smart_persistence_scales_clearsky_by_kt() -> None:
    frame = _frame(2)
    np.testing.assert_allclose(
        smart_persistence(frame), frame["kt_d1"] * frame["clearsky_ghi"]
    )


def test_hourly_conformal_uses_per_hour_residuals() -> None:
    conf = HourlyConformal(window=100)
    hours = np.array([0] * 50 + [12] * 50)
    residuals = np.concatenate([np.zeros(50), np.linspace(-100, 100, 50)])
    conf.update(hours, residuals)
    lo, hi = conf.interval(np.array([10.0, 500.0]), np.array([0, 12]), alpha=0.1)
    assert lo[0] == pytest.approx(10.0) and hi[0] == pytest.approx(10.0)
    assert lo[1] == pytest.approx(420.0) and hi[1] == pytest.approx(580.0)


def test_hourly_conformal_lower_bound_clipped_at_zero() -> None:
    conf = HourlyConformal(window=10)
    conf.update(np.zeros(10, dtype=int), np.full(10, -50.0))
    lo, _ = conf.interval(np.array([5.0]), np.array([0]), alpha=0.1)
    assert lo[0] == 0.0


def test_hourly_conformal_unseen_hour_is_nan() -> None:
    lo, hi = HourlyConformal(window=10).interval(np.array([1.0]), np.array([3]))
    assert np.isnan(lo[0]) and np.isnan(hi[0])


def test_block_bootstrap_ci_brackets_point_skill() -> None:
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(60), 24)
    y = rng.normal(size=days.size)
    good, ref = y + rng.normal(0, 0.5, y.size), y + rng.normal(0, 1.0, y.size)
    point, lo, hi = block_bootstrap_skill(y, good, ref, days, n_boot=200, seed=0)
    assert lo < point < hi
    assert lo > 0.3  # clearly better than the reference


def test_kt_d1_is_scale_normalized_in_design() -> None:
    from models.d1 import SCALED_FEATURES

    assert "kt_d1" in SCALED_FEATURES  # MW/(W/m²) grows with capacity


def test_hourly_conformal_upper_never_below_lower() -> None:
    conf = HourlyConformal(window=10)
    conf.update(np.zeros(10, dtype=int), np.full(10, -50.0))
    lo, hi = conf.interval(np.array([5.0]), np.array([0]), alpha=0.1)
    assert hi[0] >= lo[0] == 0.0


# --------------------------------------------------------------------------- #
# Calibrators: Mondrian CQR, ACI, and the leakage-safe online loop
# --------------------------------------------------------------------------- #


def _rows(hours, lo, mid, hi, y=None) -> pd.DataFrame:  # noqa: ANN001
    n = len(hours)
    return pd.DataFrame(
        {
            "hour": hours,
            "q0.1": np.full(n, lo, float),
            "q0.5": np.full(n, mid, float),
            "q0.9": np.full(n, hi, float),
            "y": np.full(n, np.nan) if y is None else np.asarray(y, float),
            "scale": 1000.0,
        }
    )


def test_cqr_score_is_signed_distance_outside_band() -> None:
    from models.d1 import cqr_score

    np.testing.assert_allclose(
        cqr_score(np.array([5.0, 0.0, 12.0]), np.full(3, 2.0), np.full(3, 10.0)),
        [-3.0, 2.0, 2.0],
    )


def test_mondrian_uses_finite_sample_quantile_per_group() -> None:
    from models.d1 import MondrianCQR

    cal = MondrianCQR(window=100, miscoverage=0.2)
    # Group 0: CQR scores 1..9 (y above q0.9=10 by 1..9).
    cal.update(_rows([0] * 9, 0, 5, 10, y=10 + np.arange(1, 10)))
    lo, hi = cal.interval(_rows([0, 7], 20, 25, 30))
    # k = ceil((n+1)(1-a)) = ceil(10*0.8) = 8 -> 8th smallest score = 8.
    assert lo[0] == pytest.approx(12.0) and hi[0] == pytest.approx(38.0)
    assert np.isnan(lo[1]) and np.isnan(hi[1])  # unseen group


def test_mondrian_too_few_scores_gives_unbounded_interval() -> None:
    from models.d1 import MondrianCQR

    cal = MondrianCQR(window=100, miscoverage=0.2)
    cal.update(_rows([0] * 3, 0, 5, 10, y=[11, 12, 13]))  # k=ceil(4*.8)=4 > 3
    lo, hi = cal.interval(_rows([0], 20, 25, 30))
    assert lo[0] == 0.0 and np.isinf(hi[0])


def test_mondrian_window_forgets_old_scores() -> None:
    from models.d1 import MondrianCQR

    cal = MondrianCQR(window=9, miscoverage=0.2)
    cal.update(_rows([0] * 9, 0, 5, 10, y=np.full(9, 110.0)))  # score 100
    cal.update(_rows([0] * 9, 0, 5, 10, y=np.full(9, 11.0)))  # score 1
    _, hi = cal.interval(_rows([0], 20, 25, 30))
    assert hi[0] == pytest.approx(31.0)


def test_aci_widens_after_miss_and_narrows_after_cover() -> None:
    from models.d1 import AdaptiveCQR

    cal = AdaptiveCQR(window=100, miscoverage=0.2, gamma=0.05)
    cal.update(_rows([0] * 50, 0, 5, 10, y=10 + np.linspace(0, 10, 50)))
    _, hi0 = cal.interval(_rows([0], 20, 25, 30))
    miss = _rows([0], 20, 25, 30, y=[500.0]).assign(conf_lo=0.0, conf_hi=40.0)
    cal.update(miss)
    assert cal.alpha(0) == pytest.approx(0.2 + 0.05 * (0.2 - 1.0))
    _, hi1 = cal.interval(_rows([0], 20, 25, 30))
    assert hi1[0] > hi0[0]
    hit = _rows([0], 20, 25, 30, y=[25.0]).assign(conf_lo=0.0, conf_hi=40.0)
    cal.update(hit)
    assert cal.alpha(0) == pytest.approx(0.16 + 0.05 * 0.2)


def test_conformalize_uses_only_residuals_observed_before_issue() -> None:
    from models.d1 import MondrianCQR, conformalize

    days = pd.date_range("2025-01-01", periods=10, freq="D")
    frames = []
    for i, day in enumerate(days):
        # Day 0 has huge misses; every other day is exactly on q0.9 (score 0).
        y = 1000.0 if i == 0 else 10.0
        rows = _rows([0] * 12, 0, 5, 10, y=[y] * 12)
        rows["issue_date"] = day
        # Latest D+1 hour (D+1 23:00) == cutoff of issue D+2: observable then.
        rows["target_time"] = (day + pd.Timedelta(hours=47)).tz_localize("-03:00")
        frames.append(rows)
    preds = pd.concat(frames, ignore_index=True)
    out = conformalize(preds, MondrianCQR(window=1000, miscoverage=0.2))
    hi = out.groupby("issue_date")["conf_hi"].first()
    assert np.isnan(hi.iloc[0]) and np.isnan(hi.iloc[1])  # nothing observed yet
    assert hi.iloc[2] > 900  # only the day-0 misses known
    assert hi.iloc[9] < hi.iloc[2]  # days 1-7 (score 0) now dominate


def test_mondrian_median_uses_two_sided_finite_sample_ranks() -> None:
    from models.d1 import MondrianMedian

    cal = MondrianMedian(window=100, miscoverage=0.2)
    cal.update(_rows([0] * 10, 0, 0, 0, y=np.arange(1, 11)))  # residuals 1..10
    lo, hi = cal.interval(_rows([0, 5], 0, 100, 0))
    # kl = floor(11*0.1) = 1 -> 1st (101); kh = ceil(11*0.9) = 10 -> 10th (110).
    # 101 > q0.5, so the lower bound is stretched down to the median (100).
    assert lo[0] == pytest.approx(100.0) and hi[0] == pytest.approx(110.0)
    assert np.isnan(lo[1]) and np.isnan(hi[1])  # unseen hour


def test_mondrian_median_too_few_residuals_is_unbounded() -> None:
    from models.d1 import MondrianMedian

    cal = MondrianMedian(window=100, miscoverage=0.2)
    cal.update(_rows([0] * 3, 0, 0, 0, y=[1.0, 2.0, 3.0]))
    lo, hi = cal.interval(_rows([0], 0, 100, 0))
    assert lo[0] == 0.0 and np.isinf(hi[0])


def test_mondrian_median_aci_adapts_per_hour() -> None:
    from models.d1 import MondrianMedian

    cal = MondrianMedian(window=100, miscoverage=0.2, gamma=0.05)
    cal.update(_rows([0] * 50, 0, 0, 0, y=np.linspace(-50, 50, 50)))
    lo0, hi0 = cal.interval(_rows([0], 0, 100, 0))
    miss = _rows([0], 0, 100, 0, y=[999.0]).assign(conf_lo=50.0, conf_hi=150.0)
    cal.update(miss)
    assert cal.alpha(0) == pytest.approx(0.2 + 0.05 * (0.2 - 1.0))
    assert cal.alpha(3) == pytest.approx(0.2)  # other hours untouched
    lo1, hi1 = cal.interval(_rows([0], 0, 100, 0))
    assert hi1[0] - lo1[0] > hi0[0] - lo0[0]


def test_mondrian_median_aci_driven_to_nonpositive_a_is_unbounded() -> None:
    # ACI can push a_t to <= 0 after a run of misses. The interval must then be
    # unbounded, never a finite pair read by rank 0 or a negative rank wrapping
    # around the window (the rank guards, not only the clip of a_t, hold this:
    # without the guards the lower bound reads a residual). Oracle by hand: 6 misses
    # at gamma 0.05 give a = 0.2 + 6 * 0.05 * (0.2 - 1) = -0.04; with n = 56
    # residuals the ranks are 0 (-> -inf, published as 0) and 57 > n (-> +inf).
    from models.d1 import MondrianMedian

    cal = MondrianMedian(window=100, miscoverage=0.2, gamma=0.05)
    cal.update(_rows([0] * 50, 0, 0, 0, y=np.linspace(-50, 50, 50)))
    miss = _rows([0], 0, 100, 0, y=[999.0]).assign(conf_lo=50.0, conf_hi=150.0)
    for _ in range(6):
        cal.update(miss)
    assert cal.alpha(0) == pytest.approx(-0.04)
    lo, hi = cal.interval(_rows([0], 0, 100, 0))
    assert lo[0] == 0.0 and np.isinf(hi[0])


def test_mondrian_median_without_gamma_ignores_issued_interval() -> None:
    from models.d1 import MondrianMedian

    cal = MondrianMedian(window=100, miscoverage=0.2)
    cal.update(_rows([0], 0, 0, 0, y=[5.0]).assign(conf_lo=0.0, conf_hi=1.0))
    assert cal.alpha(0) == pytest.approx(0.2)


def test_model_artifact_roundtrip_predicts_identically(tmp_path) -> None:  # noqa: ANN001
    frame = _frame()
    model = D1QuantileModel(FEATURES, params={"n_estimators": 20}).fit(frame)
    path = tmp_path / "sol.json.gz"
    digest = model.save(path, meta={"trained_through": "2026-09-30"})
    loaded = D1QuantileModel.load(path)
    pd.testing.assert_frame_equal(model.predict(frame), loaded.predict(frame))
    assert loaded.meta["trained_through"] == "2026-09-30"
    assert loaded.meta["sha256"] == digest and len(digest) == 64


def test_mondrian_median_interval_always_contains_the_median() -> None:
    # Recent residuals all negative (model over-forecasting) would put the
    # upper bound below q0.5; a public q10 <= q50 <= q90 must still hold.
    from models.d1 import MondrianMedian

    cal = MondrianMedian(window=100, miscoverage=0.2)
    cal.update(_rows([0] * 20, 0, 0, 0, y=-np.linspace(10, 30, 20)))
    lo, hi = cal.interval(_rows([0], 0, 100, 0))
    assert lo[0] <= 100.0 <= hi[0]


def test_mondrian_median_normalised_hours_scale_residuals_by_spread() -> None:
    # Sunrise: the same relative miss must give a band that grows with the
    # model's own q10-q90 spread, not the (tiny) residuals of the dark weeks.
    from models.d1 import MondrianMedian

    cal = MondrianMedian(window=100, miscoverage=0.2, normalised_hours=(5,))
    for hour in (5, 6):  # spread 10, residuals 10, 20, ..., 100
        cal.update(_rows([hour] * 10, 95, 100, 105, y=100 + 10 * np.arange(1, 11)))
    lo, hi = cal.interval(_rows([5, 6], 50, 100, 150))  # spread 100
    assert hi[0] == pytest.approx(100 + 10 * 100)  # 10th score (10) x 100
    assert hi[1] == pytest.approx(200.0)  # hour 6: plain MW residual (100)
    assert lo[0] <= 100.0 <= hi[0]


def test_mondrian_median_normalised_spread_is_floored() -> None:
    from models.d1 import MondrianMedian

    cal = MondrianMedian(window=100, miscoverage=0.2, normalised_hours=(5,))
    cal.update(_rows([5] * 10, 100, 100, 100, y=100 + np.arange(1, 11)))  # spread 0
    _, hi = cal.interval(_rows([5], 100, 100, 100))
    assert hi[0] == pytest.approx(110.0)  # floor of 1 MW keeps the score finite


def test_sunrise_calibrator_is_production_for_solar_only() -> None:
    import operational_d1 as od

    cal = od.make_calibrator("mondrian_median_aci_sunrise")
    assert "mondrian_median_aci_sunrise" in od.CALIBRATION_METHODS
    assert cal._normalised == frozenset(od.SUNRISE_HOURS) == {5, 6}
    # Promoted for solar after it held in both 2025 and 2026 ramp months;
    # sunrise normalisation has no physical meaning for wind.
    assert od.CALIBRATOR == {
        "sol": "mondrian_median_aci_sunrise",
        "eol": od.RECOMMENDED,
    }


# --------------------------------------------------------------------------- #
# Wind recipe: early stopping + recent-bias correction (docs/results/advanced_d1.md)
# --------------------------------------------------------------------------- #


def test_early_stopping_picks_a_tree_count_per_quantile_and_predicts() -> None:
    frame = _frame(80)
    frame["target_time"] = frame["target_time"].dt.tz_localize("America/Fortaleza")
    model = D1QuantileModel(FEATURES, params=WIND_PARAMS).fit(
        frame, early_stopping=WIND_EARLY_STOPPING
    )
    trees = {q: m.n_estimators for q, m in model._models.items()}
    assert all(20 <= n <= int(1.1 * WIND_EARLY_STOPPING["max"]) for n in trees.values())
    assert len(set(trees.values())) > 1 or trees  # a number per quantile
    pred = model.predict(frame)
    assert (pred["q0.1"] <= pred["q0.5"]).all() and (pred["q0.5"] <= pred["q0.9"]).all()
    plain = D1QuantileModel(FEATURES, params={"n_estimators": 7}).fit(frame)
    assert {m.n_estimators for m in plain._models.values()} == {7}  # default unchanged


def _history(
    days: int, bias: float, *, observed_until: int | None = None
) -> pd.DataFrame:
    rows = pd.DataFrame(
        [(d, h) for d in pd.date_range("2026-01-01", periods=days) for h in range(24)],
        columns=["issue_date", "hour"],
    )
    rows["q0.1"], rows["q0.5"], rows["q0.9"] = 40.0, 50.0, 60.0
    rows["y"] = 50.0 + bias
    if observed_until is not None:  # issue days after this one are not observed yet
        late = rows["issue_date"] > pd.Timestamp("2026-01-01") + pd.Timedelta(
            days=observed_until
        )
        rows.loc[late, "y"] = np.nan
    return rows


def test_recent_bias_shifts_all_quantiles_by_beta_times_the_recent_error() -> None:
    out = recent_bias_correct(_history(30, 8.0), 100.0, k=14, beta=0.5)
    late = out[out["issue_date"] >= pd.Timestamp("2026-01-20")]
    assert np.allclose(late["q0.5"], 54.0) and np.allclose(late["q0.1"], 44.0)
    assert np.allclose(late["q0.9"], 64.0)
    first = out[out["issue_date"] <= pd.Timestamp("2026-01-02")]
    assert np.allclose(first["q0.5"], 50.0)  # D-2 does not exist yet: untouched


def test_recent_bias_reads_only_errors_of_issue_days_up_to_d_minus_2() -> None:
    clean = _history(30, 8.0)
    poisoned = clean.copy()
    last_two = poisoned["issue_date"] >= pd.Timestamp("2026-01-29")
    poisoned.loc[last_two, "y"] = 1e6  # the targets of D-1 / D are not observed at D
    a = recent_bias_correct(clean, 100.0, k=14, beta=0.5)
    b = recent_bias_correct(poisoned, 100.0, k=14, beta=0.5)
    day = a["issue_date"] == pd.Timestamp("2026-01-30")
    cols = ["hour", "q0.1", "q0.5", "q0.9"]
    pd.testing.assert_frame_equal(a.loc[day, cols], b.loc[day, cols])  # D-2 and older


def test_recent_bias_keeps_the_index_of_its_input() -> None:
    hist = _history(20, 3.0).sample(frac=1.0, random_state=0)  # shuffled, odd index
    hist.index = hist.index + 1000
    out = recent_bias_correct(hist, 100.0)
    assert set(out.index) == set(hist.index)
    row = hist.index[0]
    assert out.loc[row, "issue_date"] == hist.loc[row, "issue_date"]
    assert out.loc[row, "hour"] == hist.loc[row, "hour"]


def test_recent_bias_is_same_hour_clipped_and_ordered() -> None:
    hist = _history(30, 0.0)
    hist.loc[hist["hour"] == 3, "y"] = 90.0  # hour 3 is under-forecast by 40 MW
    out = recent_bias_correct(hist, 70.0, k=7, beta=1.0)
    day = out[out["issue_date"] == pd.Timestamp("2026-01-25")].set_index("hour")
    assert day.loc[3, "q0.5"] == 70.0 and day.loc[3, "q0.9"] == 70.0  # capacity clip
    assert day.loc[4, "q0.5"] == 50.0  # other hours untouched
    assert (day["q0.1"] <= day["q0.5"]).all() and (day["q0.5"] <= day["q0.9"]).all()
    daily = recent_bias_correct(hist, 100.0, k=7, beta=1.0, mode="day")
    assert (
        daily.loc[daily["issue_date"] == pd.Timestamp("2026-01-25"), "q0.5"]
        .gt(50)
        .all()
    )


def test_recent_bias_placebo_offset_uses_older_errors() -> None:
    hist = _history(40, 0.0)
    hist.loc[hist["issue_date"] < pd.Timestamp("2026-01-10"), "y"] = 60.0  # old bias
    near = recent_bias_correct(hist, 100.0, k=5, beta=1.0)
    stale = recent_bias_correct(hist, 100.0, k=5, beta=1.0, offset=25)
    day = pd.Timestamp("2026-01-31")
    assert near.loc[near["issue_date"] == day, "q0.5"].eq(50.0).all()
    assert stale.loc[stale["issue_date"] == day, "q0.5"].gt(50.0).all()


def test_wind_recipe_constants_are_the_selected_ones() -> None:
    assert WIND_PARAMS["num_leaves"] == 4 and WIND_PARAMS["min_child_samples"] == 150
    assert WIND_BIAS == {"mode": "hour", "k": 14, "beta": 0.5}


def _rewrite_meta(path, **changes) -> None:  # noqa: ANN001, ANN003
    """Edit the ``meta`` of a saved artifact; a ``None`` value drops the key."""
    import gzip
    import json

    payload = json.loads(gzip.decompress(path.read_bytes()))
    for key, value in changes.items():
        if value is None:
            payload["meta"].pop(key, None)
        else:
            payload["meta"][key] = value
    raw = json.dumps(payload, sort_keys=True).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def test_artifact_sha_does_not_depend_on_n_jobs(tmp_path) -> None:  # noqa: ANN001
    frame = _frame(n_days=40)
    shas = {
        n_jobs: D1QuantileModel(
            FEATURES, params={"n_estimators": 15, "n_jobs": n_jobs}
        )
        .fit(frame)
        .save(tmp_path / f"m{n_jobs}.json.gz")
        for n_jobs in (1, 4, 8)
    }
    assert len(set(shas.values())) == 1, shas


def test_artifact_meta_records_schema_lightgbm_version_and_rows(tmp_path) -> None:  # noqa: ANN001
    import lightgbm

    from models.d1 import ARTIFACT_SCHEMA

    frame = _frame(n_days=20)
    frame.loc[:23, "y"] = np.nan  # rows without a target are not training rows
    path = tmp_path / "m.json.gz"
    D1QuantileModel(FEATURES, params={"n_estimators": 5}).fit(frame).save(path)
    meta = D1QuantileModel.load(path).meta
    assert meta["schema"] == ARTIFACT_SCHEMA and isinstance(meta["schema"], int)
    assert meta["lightgbm_version"] == lightgbm.__version__
    assert meta["n_rows"] == len(frame) - 24


def test_load_artifact_without_schema_still_works_and_warns(tmp_path, caplog) -> None:  # noqa: ANN001
    frame = _frame(n_days=20)
    path = tmp_path / "old.json.gz"
    model = D1QuantileModel(FEATURES, params={"n_estimators": 5}).fit(frame)
    model.save(path)
    _rewrite_meta(path, schema=None, lightgbm_version=None, n_rows=None)
    with caplog.at_level("WARNING", logger="models.d1"):
        loaded = D1QuantileModel.load(path)
    pd.testing.assert_frame_equal(model.predict(frame), loaded.predict(frame))
    assert "schema" in caplog.text


def test_load_artifact_with_future_schema_fails_clearly(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "future.json.gz"
    model = D1QuantileModel(FEATURES, params={"n_estimators": 5})
    model.fit(_frame(n_days=20)).save(path)
    _rewrite_meta(path, schema=999)
    with pytest.raises(ValueError, match=r"schema 999.*newer.*(upgrade|retrain)"):
        D1QuantileModel.load(path)


def test_block_bootstrap_default_blocks_are_a_week_wide() -> None:
    # Strong day-to-day autocorrelation: 1-day blocks understate the CI width.
    rng = np.random.default_rng(3)
    days = np.repeat(np.arange(120), 24)
    drift = np.repeat(np.cumsum(rng.normal(0, 0.4, 120)), 24)
    y = rng.normal(size=days.size)
    pred, ref = y + drift + rng.normal(0, 0.3, y.size), y + rng.normal(0, 0.6, y.size)
    _, lo1, hi1 = block_bootstrap_skill(y, pred, ref, days, block_days=1)
    _, lo7, hi7 = block_bootstrap_skill(y, pred, ref, days)
    assert (hi7 - lo7) > (hi1 - lo1)
    assert block_bootstrap_skill(y, pred, ref, days) == block_bootstrap_skill(
        y, pred, ref, days, block_days=7
    )


def test_block_bootstrap_block_longer_than_the_sample_is_clamped() -> None:
    # 10 days with 7-day blocks: clamped to 5, so the CI is not a degenerate point.
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(10), 4)
    y = rng.normal(size=days.size)
    point, lo, hi = block_bootstrap_skill(
        y, y + rng.normal(0, 0.3, y.size), y + rng.normal(0, 1.0, y.size), days,
        n_boot=200,
    )
    assert lo < point < hi
