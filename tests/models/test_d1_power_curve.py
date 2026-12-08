"""Power-curve scale: opt-in ``column_scale``, leak-free ``power_curve_slope``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.d1 import (
    HeteroscedasticMedian,
    MondrianMedian,
    column_scale,
    conformalize,
    power_curve_slope,
)

CAP = 100.0


def _preds(n_days: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = np.arange(24)
    days = pd.date_range("2025-01-01", periods=n_days)
    q50 = np.clip(
        50 + 30 * np.sin(hours / 24 * 2 * np.pi) + rng.normal(0, 5, (n_days, 24)), 1, 99
    )
    return pd.DataFrame(
        {
            "issue_date": np.repeat(days, 24),
            "hour": np.tile(hours, n_days),
            "target_time": (
                pd.Series(np.repeat(days, 24))
                + pd.to_timedelta(np.tile(hours, n_days) + 24, "h")
            ).dt.tz_localize("-03:00"),
            "q0.1": q50.ravel() - 10,
            "q0.5": q50.ravel(),
            "q0.9": q50.ravel() + 10,
            "y": q50.ravel() + rng.normal(0, 6, n_days * 24),
        }
    )


def test_column_of_ones_is_the_base_bit_for_bit() -> None:
    preds = _preds().assign(one=1.0)
    kw = {"miscoverage": 0.2, "gamma": 0.005}
    base = conformalize(preds, MondrianMedian(60, **kw))
    flat = conformalize(
        preds, HeteroscedasticMedian(60, score_scale=column_scale("one"), **kw)
    )
    default = conformalize(preds, HeteroscedasticMedian(60, **kw))
    pd.testing.assert_frame_equal(base, flat, check_exact=True)
    pd.testing.assert_frame_equal(base, default, check_exact=True)
    assert base["conf_lo"].notna().any()  # not vacuous


def test_column_scale_widens_the_band_where_the_column_is_larger() -> None:
    rows = pd.DataFrame(
        {"hour": 0, "q0.5": 50.0, "q0.1": 0.0, "q0.9": 0.0, "s": 1.0}, index=range(10)
    )
    rows["y"] = 50.0 + np.arange(1, 11)
    cal = HeteroscedasticMedian(100, miscoverage=0.2, score_scale=column_scale("s"))
    cal.update(rows)
    _, hi1 = cal.interval(rows.iloc[:1])
    _, hi3 = cal.interval(rows.iloc[:1].assign(s=3.0))
    assert np.isclose(hi3[0] - 50.0, 3.0 * (hi1[0] - 50.0))


def _curve_frame() -> pd.DataFrame:
    """Four months of hourly rows on a known curve: 0 below 3 m/s, linear to 12."""
    rng = np.random.default_rng(1)
    n = 24 * 120
    issue = pd.date_range("2025-01-01", periods=n, freq="h").normalize()
    wind = rng.uniform(0, 16, n)
    target = pd.DatetimeIndex(
        pd.date_range("2025-01-02", periods=n, freq="h", tz="-03:00")
    )
    y = CAP * np.clip((wind - 3) / 9, 0, 1) + rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "issue_date": issue,
            "target_time": target,
            "y": y,
            "cap": CAP,
            "wind_ms": wind,
        }
    )


def test_slope_recovers_the_steep_part_and_is_flat_outside() -> None:
    f = _curve_frame()
    f["slope"] = power_curve_slope(f)
    last = f[f["issue_date"] >= "2025-04-01"]
    steep = last[(last["wind_ms"] > 5) & (last["wind_ms"] < 10)]["slope"]
    flat = last[(last["wind_ms"] > 13.5) | (last["wind_ms"] < 1.5)]["slope"]
    assert np.isclose(steep.median(), 1 / 9, atol=0.03)
    assert flat.abs().max() < 0.03
    assert (
        f.loc[f["issue_date"] < "2025-02-01", "slope"].isna().all()
    )  # nothing to train on yet


def test_slope_of_the_past_does_not_depend_on_the_future() -> None:
    f = _curve_frame()
    base = power_curve_slope(f)
    cut = pd.Timestamp("2025-03-01")
    g = f.copy()
    late = g["issue_date"] >= cut
    g.loc[late, "y"] = 7.0 * g.loc[late, "y"] + 40  # rewrite the future truth ...
    g.loc[late, "wind_ms"] = 20.0 - g.loc[late, "wind_ms"]  # ... and its wind
    changed = power_curve_slope(g)
    past = (f["issue_date"] < cut).to_numpy()
    assert np.array_equal(base[past], changed[past], equal_nan=True)
    # a month does not see its own truth either: only y of March is rewritten
    h = f.copy()
    march = (h["issue_date"] >= cut) & (h["issue_date"] < "2025-04-01")
    h.loc[march, "y"] = 0.0
    own = power_curve_slope(h)
    assert np.array_equal(base[march.to_numpy()], own[march.to_numpy()], equal_nan=True)
    assert not np.array_equal(
        base[~past], changed[~past], equal_nan=True
    )  # the test can fail
