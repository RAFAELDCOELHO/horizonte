"""scripts/experiments/potential_target.py: target arithmetic and point-in-time."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "experiments"))
import potential_target as pt  # noqa: E402

from data.contracts import FORTALEZA_TZ  # noqa: E402

CAP = 80.0


def _hourly(first: str, hours: int, values) -> pd.Series:
    idx = pd.date_range(first, periods=hours, freq="1h", tz=FORTALEZA_TZ)
    return pd.Series(values, index=idx, dtype=float)


def test_potential_is_sum_capped_and_nan_without_cut() -> None:
    gen = _hourly("2026-01-01", 5, [10, 50, 30, 20, 0])
    cut = _hourly("2026-01-01", 4, [5, 60, -2, 0])  # 4 h only; one negative
    pot = pt.potential_series(gen, cut, CAP)
    assert pot.iloc[0] == 15  # realized + cut
    assert pot.iloc[1] == CAP  # 110 clipped to capacity
    assert pot.iloc[2] == 30  # negative cut counts as 0
    assert pot.iloc[3] == 20
    assert np.isnan(pot.iloc[4])  # cut unknown -> possible unknown
    known = pot.dropna()
    assert (known >= gen.reindex(known.index)).all() and (known <= CAP).all()


def _cut_series(days: int = 40, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return _hourly("2026-01-01", 24 * days, rng.uniform(0, 40, 24 * days))


@pytest.mark.parametrize("lag", [1, 2])
def test_cut_features_ignore_everything_after_the_cutoff(lag: int) -> None:
    cut = _cut_series()
    day = pd.Timestamp("2026-02-10")
    base = pt.cut_state_features(cut, CAP, pd.DatetimeIndex([day]), lag_days=lag)
    # newest hour a feature may read: D-lag 23:00 (D 13:00 sees D-1 complete)
    newest = day - pd.Timedelta(days=lag - 1) - pd.Timedelta(hours=1)
    poisoned = cut.copy()
    poisoned[poisoned.index > newest.tz_localize(FORTALEZA_TZ)] = 999.0
    after = pt.cut_state_features(poisoned, CAP, pd.DatetimeIndex([day]), lag_days=lag)
    pd.testing.assert_frame_equal(base, after)
    # not vacuous: the last allowed hour does move the features
    moved = cut.copy()
    moved[newest.tz_localize(FORTALEZA_TZ)] = 0.0
    other = pt.cut_state_features(moved, CAP, pd.DatetimeIndex([day]), lag_days=lag)
    assert not np.allclose(base["cut_last"], other["cut_last"])


def test_mc_product_degenerate_and_scaled() -> None:
    taus = pt.MC_TAUS
    m = 3
    pot_q = np.tile(np.linspace(10, 70, len(taus)), (m, 1))  # MW at each knot
    ones = np.ones_like(pot_q)
    out = pt.mc_product(pot_q, ones, taus, CAP)
    # retention 1: the product is the possible; q50 is a knot, so it is exact
    assert np.allclose(out[:, 1], pot_q[:, taus.index(0.5)], atol=0.2)
    assert (np.diff(out, axis=1) >= 0).all() and (out <= CAP).all()
    half = pt.mc_product(pot_q, 0.5 * ones, taus, CAP)
    assert np.allclose(half, 0.5 * out, atol=0.2)


def test_shuffle_days_moves_whole_days() -> None:
    days = pd.date_range("2026-01-01", periods=6)
    issue = pd.Series(np.repeat(days, 24))
    block = pd.DataFrame(
        {"x": np.repeat(np.arange(6), 24) * 100 + np.tile(np.arange(24), 6)}
    )
    out = pt.shuffle_days(block, issue, seed=0)
    assert sorted(out["x"].floordiv(100).unique()) == list(range(6))  # a permutation
    for d in range(6):  # each day's 24 rows come from a single donor, in hour order
        chunk = out["x"].iloc[24 * d : 24 * d + 24].to_numpy()
        assert (chunk // 100 == chunk[0] // 100).all()
        assert (chunk % 100 == np.arange(24)).all()


def _plant_result(gain_lo: float, cover: float, vs_placebo_lo: float = 0.01) -> dict:
    var = {"gain": (0.02, gain_lo, 0.04), "cover": cover,
           "gain_vs_placebo": (0.02, vs_placebo_lo, 0.04)}  # fmt: skip
    return {"variants": {"b": var, "c": var, "d": var}}


def test_verdict_needs_every_plant_and_the_coverage_band() -> None:
    ok = {"p1": _plant_result(0.01, 0.80), "p2": _plant_result(0.005, 0.78)}
    assert all(v["promote"] for v in pt.verdict(ok).values())
    one_fails = {"p1": _plant_result(0.01, 0.80), "p2": _plant_result(-0.001, 0.80)}
    assert not any(v["promote"] for v in pt.verdict(one_fails).values())
    off_band = {"p1": _plant_result(0.01, 0.80), "p2": _plant_result(0.01, 0.70)}
    assert not any(v["promote"] for v in pt.verdict(off_band).values())
    no_placebo = {"p1": _plant_result(0.01, 0.8, -0.01), "p2": _plant_result(0.01, 0.8)}
    assert pt.verdict(no_placebo)["c"]["promote"]  # the placebo rule is for (d) only
    assert not pt.verdict(no_placebo)["d"]["promote"]


def test_verdict_placebo_rule_covers_every_d_variant() -> None:
    res = _plant_result(0.01, 0.80)
    res["variants"]["d_lag2"] = res["variants"]["d"]
    res["variants"]["d_lag2"] = {
        **res["variants"]["d"],
        "gain_vs_placebo": (0, -0.01, 0.02),
    }
    out = pt.verdict({"p1": res, "p2": res}, ("d", "d_lag2"))
    assert out["d"]["promote"] and not out["d_lag2"]["promote"]


def test_cut_variant_frames_share_rows_and_calendar() -> None:
    days = pd.date_range("2026-02-01", periods=12)
    hours = pd.DataFrame(
        {"issue_date": np.repeat(days, 24), "hour": np.tile(range(24), 12)}
    )
    hours["target_time"] = (
        hours["issue_date"]
        + pd.Timedelta(days=1)
        + pd.to_timedelta(hours["hour"], unit="h")
    ).dt.tz_localize(FORTALEZA_TZ)
    frame = hours.assign(y=1.0)
    cut = _hourly(
        "2026-01-01", 24 * 40, np.random.default_rng(1).uniform(0, 40, 24 * 40)
    )
    d, x, lag2, feats_d, extra = pt.cut_variant_frames(frame, ["y"], cut, CAP, "CE")
    assert len(d) == len(x) == len(lag2) == len(frame) and feats_d == ["y", *extra]
    for col in pt.CAL_COLS:  # calendar is known ahead: identical in d and lag-2
        assert (d[col] == lag2[col]).all()
    assert not np.allclose(d["cut_last"].fillna(-1), lag2["cut_last"].fillna(-1))
