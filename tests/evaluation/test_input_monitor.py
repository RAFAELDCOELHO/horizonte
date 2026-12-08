"""Input monitor: PSI drift of the NWP, NWP run age / holes, ONS lag / gaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from evaluation import input_monitor as im

RNG_SEED = 7


def _frame(site: str, start: str, days: int, seed: int = RNG_SEED) -> pd.DataFrame:
    """Hourly previous-runs layout for ``site``: diurnal radiation, wind, cloud."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24, freq="h", tz=FORTALEZA_TZ)
    hour = ts.hour.to_numpy()
    sun = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
    out = {"timestamp": ts, "location_id": site}
    for variable, make in (
        ("shortwave_radiation", lambda: 900 * sun * rng.beta(5, 2, len(ts))),
        ("wind_speed_100m", lambda: rng.gamma(9, 2.0, len(ts))),
        ("cloud_cover", lambda: 100 * rng.beta(0.6, 0.6, len(ts))),
    ):
        base = make()
        out[im.nwp_column(variable, 1)] = base
        out[im.nwp_column(variable, 2)] = base + rng.normal(0, 0.01, len(ts))
    return pd.DataFrame(out)


# --- PSI ---------------------------------------------------------------------


def test_psi_is_small_for_same_distribution_and_large_for_3_sigma() -> None:
    rng = np.random.default_rng(RNG_SEED)
    ref = im.make_ref(rng.normal(10, 2, 5000))
    assert ref is not None
    same = [im.psi(ref, rng.normal(10, 2, 24)) for _ in range(200)]
    shifted = im.psi(ref, rng.normal(10 + 3 * 2, 2, 24))
    assert np.quantile(same, 0.99) < 1.0
    assert shifted > 2 * np.quantile(same, 0.99)
    assert shifted > 2.0


def test_psi_handles_point_mass_and_short_reference() -> None:
    zeros = np.r_[np.zeros(400), np.linspace(1, 100, 600)]  # cloud-like: 40 % at 0
    ref = im.make_ref(zeros)
    assert ref is not None and np.isfinite(im.psi(ref, np.zeros(24)))
    assert im.make_ref(np.arange(10.0)) is None  # too short to define bins
    assert np.isnan(im.psi(ref, np.array([1.0, 2.0])))  # too few values today


# --- effective run / age -------------------------------------------------------


def test_scheduled_runs_and_age_never_exceed_the_declared_maximum() -> None:
    eff = im.effective(_frame("x", "2026-03-01", 3), "wind_speed_100m")
    hour = pd.DatetimeIndex(eff["timestamp"]).hour
    assert set(eff.loc[hour <= 8, "version"]) == {1}
    assert set(eff.loc[hour >= 9, "version"]) == {2}
    assert eff["age_h"].max() == im.NWP_MAX_RUN_AGE_H  # the bound is tight


def test_hole_in_scheduled_run_takes_the_older_one_and_ages_the_row() -> None:
    frame = _frame("x", "2026-03-01", 3)
    col = im.nwp_column("wind_speed_100m", 2)
    third = im.nwp_column("wind_speed_100m", 3)
    frame[third] = frame[col] + 1
    hole = (frame["timestamp"].dt.day == 2) & frame["timestamp"].dt.hour.between(9, 14)
    frame.loc[hole, col] = np.nan
    eff = im.effective(frame, "wind_speed_100m")
    fell = eff[hole.to_numpy()]
    assert set(fell["version"]) == {3}
    assert fell["age_h"].min() > im.NWP_MAX_RUN_AGE_H
    assert fell["value"].notna().all()
    assert eff[~hole.to_numpy()]["age_h"].max() <= im.NWP_MAX_RUN_AGE_H


# --- history: alarm rate -------------------------------------------------------


def test_history_does_not_alarm_above_the_declared_rate() -> None:
    frames = {s: _frame(s, "2024-01-01", 3 * 365, seed=i) for i, s in enumerate("ab")}
    psi = im.history_psi(frames)  # leave-one-year-out, same-calendar-month reference
    thr = im.fit_thresholds(psi, q=im.THRESHOLD_QUANTILE)
    rate = im.alarm_rate(psi, thr)
    assert 0 < psi["psi"].notna().sum()
    assert rate <= im.DECLARED_ALARM_RATE


def test_streak_rule_needs_three_in_a_row() -> None:
    days = pd.date_range("2026-03-01", periods=8)
    psi = pd.DataFrame({"day": days, "psi": [0, 9, 9, 0, 9, 9, 9, 0.0]})
    psi["series"], psi["variable"] = "s", "wind_speed_100m"
    thr = {"wind_speed_100m": 1.0}
    flagged = im.alarm_days(psi, thr)
    assert list(flagged["day"]) == [days[6]]  # only the third day of the 3-run


# --- ONS -----------------------------------------------------------------------


def _ons(hours: int, end: str = "2026-10-12 23:00") -> pd.Series:
    idx = pd.date_range(end=end, periods=hours, freq="h", tz=FORTALEZA_TZ)
    return pd.Series(1.0, index=idx)


CUTOFF = pd.Timestamp("2026-10-12 23:00", tz=FORTALEZA_TZ)


def test_ons_lag_and_gap() -> None:
    clean = im.ons_findings(_ons(24 * 30), CUTOFF)
    assert clean == {"lag_h": 0.0, "gap_h": 0.0}
    late = im.ons_findings(_ons(24 * 30, "2026-10-10 20:00"), CUTOFF)
    assert late["lag_h"] == 51.0
    holed = _ons(24 * 30)
    holed.iloc[-100:-70] = np.nan  # 30 h of NaN inside the last 7 days
    assert im.ons_findings(holed, CUTOFF)["gap_h"] == 30.0
    dropped = _ons(24 * 30).drop(_ons(24 * 30).index[-60:-30])  # 30 h absent
    assert im.ons_findings(dropped, CUTOFF)["gap_h"] == 30.0
    old = _ons(24 * 30)
    old.iloc[: 24 * 10] = np.nan  # a hole older than the window is history
    assert im.ons_findings(old, CUTOFF)["gap_h"] == 0.0


def test_ons_judge_thresholds_are_what_the_operation_tolerates() -> None:
    assert im.judge_ons({"lag_h": 48.0, "gap_h": 24.0}) == "ok"
    assert im.judge_ons({"lag_h": 49.0, "gap_h": 0.0}) == im.ONS_LATE
    assert im.judge_ons({"lag_h": 0.0, "gap_h": 25.0}) == im.ONS_GAP
    assert im.judge_ons(None) == "acumulando"


def test_reference_roundtrip(tmp_path: Path) -> None:
    frames = {"a": _frame("a", "2024-01-01", 2 * 365)}
    ref = im.make_reference(frames)
    path = tmp_path / "ref.json"
    im.save_reference(ref, path)
    again = im.load_reference(path)
    assert again == ref and im.load_reference(tmp_path / "none.json") is None
    assert "a|wind_speed_100m|3" in ref["refs"]


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    not (ROOT / im.RAW_NWP).is_dir(),
    reason="training NWP cache (data/raw) is git-ignored",
)
def test_declared_thresholds_do_not_alarm_on_the_real_history() -> None:
    from data.plants import load_plants

    series = im.series_defs(load_plants(ROOT / "config/plants.toml"))
    table = im.history_psi(im.load_raw(ROOT), series)
    assert table["day"].nunique() > 900  # ~2.8 years of daily PSI
    assert im.alarm_rate(table, im.DRIFT_THRESHOLD) <= im.DECLARED_ALARM_RATE
    # and the rule is not vacuous: one day above the threshold does happen
    one_day = [
        (g["psi"] > im.DRIFT_THRESHOLD[v]).mean() for v, g in table.groupby("variable")
    ]
    assert all(0 < x < 0.02 for x in one_day)


@pytest.mark.skipif(
    not (ROOT / im.RAW_NWP).is_dir(),
    reason="training NWP cache (data/raw) is git-ignored",
)
@pytest.mark.parametrize(
    ("site", "variable"),
    [("cacimbas", "wind_speed_100m"), ("petrolina", "shortwave_radiation")],
)
def test_feature_shifted_3_sigma_alarms_on_the_real_history(
    site: str, variable: str
) -> None:
    """Every day of 2025 with that one feature moved +3 sigma (of its month): the rule
    must be in alarm (3 in a row) on nearly all of them."""
    frames = im.load_raw(ROOT)
    sv = im.site_values(frames[site], variable)
    rows = []
    for _, sub in sv.groupby("month"):
        sigma = sub["value"].std()
        for year in sub["year"].unique():
            ref = im.make_ref(sub.loc[sub["year"] != year, "value"].to_numpy())
            for day, g in sub[sub["year"] == year].groupby("day"):
                rows.append((site, variable, day, im.psi(ref, g["value"] + 3 * sigma)))
    table = pd.DataFrame(rows, columns=["series", "variable", "day", "psi"]).dropna()
    table = table[pd.to_datetime(table["day"]).dt.year == 2025]  # no NWP holes in 2025
    hit = im.alarm_days(table, im.DRIFT_THRESHOLD)
    days = pd.date_range("2025-01-01", "2025-12-31")
    flagged = pd.Series(days.isin(pd.to_datetime(hit["day"])), index=days)
    # a shift that starts on any day of the year is caught within 7 emissions
    caught = flagged[::-1].rolling(7, min_periods=1).max()[::-1].iloc[:-6]
    assert caught.mean() > 0.95
    assert flagged.mean() > 0.75  # and most days of the shift are in alarm
