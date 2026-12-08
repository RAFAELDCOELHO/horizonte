"""scripts/experiments/nwp_disagreement.py: the disagreement columns of H85, their
point-in-time rule and their leak tests (synthetic caches; the real run reads the local
caches, see the doc)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import nwp_disagreement as nd  # noqa: E402
from operational_d1 import NWP_TRAIN_START, fit_month_model  # noqa: E402
from sol_twostage import placebo_days  # noqa: E402

from data.operational import _map_days, issue_time, obs_cutoff  # noqa: E402
from data.sources.open_meteo import _to_utc, run_available_at  # noqa: E402
from models import d1  # noqa: E402

TZ = "America/Fortaleza"
VAR = "wind_speed_100m"


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 25)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _caches(sites: tuple[str, ...], variables=(VAR,), days: int = 12, seed: int = 5):
    """Previous-runs frames of the three models over the days around the issues."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-02-27", periods=24 * days, freq="h", tz=TZ)
    out = {}
    for m in nd.MODELS:
        parts = []
        for s in sites:
            tab = pd.DataFrame({"timestamp": idx, "location_id": s})
            for v in variables:
                for k in (1, 2):
                    tab[f"{v}_previous_day{k}"] = rng.uniform(1, 12, len(idx))
            parts.append(tab)
        out[m] = pd.concat(parts, ignore_index=True)
    return out


def _frame(caches, sites, variables=(VAR,), first="2025-03-01", days: int = 6):
    """The production-style frame: ``nwp_<tag><v>_<site>`` holds the scheduled run
    (version 1 for the target hours 00-08, version 2 afterwards)."""
    issue = pd.date_range(first, periods=days)
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    rows["target_time"] = (
        rows["issue_date"] + pd.to_timedelta(24 + rows["hour"], "h")
    ).dt.tz_localize(TZ)
    version = np.where(rows["hour"] <= 8, 1, 2)
    for m in nd.MODELS:
        for s in sites:
            tab = caches[m][caches[m]["location_id"] == s].set_index("timestamp")
            for v in variables:
                v1 = tab[f"{v}_previous_day1"].reindex(rows["target_time"]).to_numpy()
                v2 = tab[f"{v}_previous_day2"].reindex(rows["target_time"]).to_numpy()
                rows[f"nwp_{nd.TAGS[m]}{v}_{s}"] = np.where(version == 1, v1, v2)
    return rows


def test_model_columns_are_the_std_and_range_of_the_three_models() -> None:
    sites = ("a", "b")
    frame = _frame(_caches(sites), sites)
    cols = nd.model_columns(frame, (VAR,), sites)
    assert list(cols) == [
        *[f"dis_{k}_{VAR}_{s}" for s in sites for k in ("sd", "rng")],
        f"dis_sd_{VAR}_mean",
    ]
    row = 40
    trio = np.array([frame.loc[row, f"nwp_{t}{VAR}_a"] for t in nd.TAGS.values()])
    assert cols.loc[row, f"dis_sd_{VAR}_a"] == pytest.approx(trio.std())  # ddof 0
    assert cols.loc[row, f"dis_rng_{VAR}_a"] == pytest.approx(trio.max() - trio.min())
    sd_b = np.std([frame.loc[row, f"nwp_{t}{VAR}_b"] for t in nd.TAGS.values()])
    assert cols.loc[row, f"dis_sd_{VAR}_mean"] == pytest.approx((trio.std() + sd_b) / 2)
    single = nd.model_columns(frame, (VAR,), ("a",))
    assert list(single) == [f"dis_sd_{VAR}_a", f"dis_rng_{VAR}_a"]  # no mean column


def test_a_missing_value_gives_nan_and_a_row_depends_only_on_itself() -> None:
    sites = ("a",)
    frame = _frame(_caches(sites), sites)
    base = nd.model_columns(frame, (VAR,), sites)
    holed = frame.copy()
    holed.loc[10, f"nwp_ifs_{VAR}_a"] = np.nan
    other = frame.copy()
    other.loc[frame.index != 10, f"nwp_icon_{VAR}_a"] += 5.0
    assert np.isnan(nd.model_columns(holed, (VAR,), sites).loc[10]).all()
    after = nd.model_columns(other, (VAR,), sites)
    assert after.loc[10].equals(base.loc[10])  # other rows moved, this one did not


def test_run_columns_exist_only_where_version_one_is_the_scheduled_run() -> None:
    sites = ("a", "b")
    caches = _caches(sites)
    frame = _frame(caches, sites)
    cols = nd.run_columns(frame, caches, (VAR,), sites)
    early = (frame["hour"] <= 8).to_numpy()
    assert np.array_equal(nd.fresh_rows(frame), early)
    assert cols.loc[~early].isna().all().all()  # hours 09-23: no previous run cached
    row = int(np.flatnonzero(early)[3])
    diffs = []
    for m in nd.MODELS:
        tab = caches[m][caches[m]["location_id"] == "a"].set_index("timestamp")
        t = frame.loc[row, "target_time"]
        diffs.append(
            tab.loc[t, f"{VAR}_previous_day1"] - tab.loc[t, f"{VAR}_previous_day2"]
        )
    assert cols.loc[row, f"rev_abs_{VAR}_a"] == pytest.approx(np.mean(np.abs(diffs)))
    assert cols.loc[row, f"rev_sgn_{VAR}_a"] == pytest.approx(np.mean(diffs))
    caches["icon_global"].loc[:, f"{VAR}_previous_day2"] = np.nan  # a model without v2
    assert nd.run_columns(frame, caches, (VAR,), sites).isna().all().all()


def _all_available(frame: pd.DataFrame, cols: pd.DataFrame) -> bool:
    """Every row with a revision value used a run that exists at the issue (D 13:00)."""
    have = cols.notna().any(axis=1).to_numpy()
    issue = _to_utc(_map_days(frame["issue_date"], issue_time))
    ok = np.ones(len(frame), bool)
    for m in nd.MODELS:
        avail = run_available_at(frame["target_time"], 1, m)
        ok &= (avail <= issue).to_numpy()
    return bool(ok[have].all())


def test_the_availability_check_passes_and_catches_the_run_not_yet_published() -> None:
    sites = ("a",)
    caches = _caches(sites)
    frame = _frame(caches, sites)
    cols = nd.run_columns(frame, caches, (VAR,), sites)
    assert _all_available(frame, cols)
    # the red control: a version that also fills the hours 09-23 with version 1
    # (a run only published after the 13:00 issue) is caught
    leaky = cols.copy()
    leaky[:] = 1.0
    assert not _all_available(frame, leaky)


def test_the_column_counts_and_names_of_each_series() -> None:
    for series, (n_m, n_r) in {
        "ne_eol": (7, 6),
        "ne_sol": (14, 12),
        "cacimbas": (2, 2),
        "malhadinha": (2, 2),
    }.items():
        sites, variables = nd.sites_of(series), nd.VARIABLES[series]
        caches = _caches(sites, variables)
        frame = _frame(caches, sites, variables)
        m, r = nd.disagreement_columns(series, frame, caches)
        assert (m.shape[1], r.shape[1]) == (n_m, n_r), series
        assert not set(m) & set(r) and all(c.startswith("dis_") for c in m)
        assert all(c.startswith("rev_") for c in r)
    assert nd.sites_of("ne_eol") == ("fortaleza", "mossoro", "caetite")
    assert nd.sites_of("cacimbas") == ("cacimbas",)


def test_the_placebo_moves_all_columns_together_from_one_donor_day() -> None:
    sites = ("a", "b")
    caches = _caches(sites, days=40)
    frame = _frame(caches, sites, first="2025-03-01", days=30)
    m = nd.model_columns(frame, (VAR,), sites)
    r = nd.run_columns(frame, caches, (VAR,), sites)
    rows = pd.concat([frame[["issue_date", "hour"]], m, r], axis=1)
    cols = [*m.columns, *r.columns]
    shuffled = placebo_days(rows, cols)
    by_day = {d: g[cols].to_numpy() for d, g in rows.groupby("issue_date")}
    donors = set()
    for _, g in shuffled.groupby("issue_date"):
        match = [
            k
            for k, v in by_day.items()
            if np.array_equal(v, g[cols].to_numpy(), equal_nan=True)
        ]
        assert len(match) >= 1  # all 24 hours and every column come from one donor day
        donors.add(match[0])
    assert len(donors) > 1


def test_the_fit_of_a_month_ignores_every_row_after_its_cutoff() -> None:
    rng = np.random.default_rng(7)
    days = 330
    issue = pd.date_range("2024-03-01", periods=days)
    frame = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    frame["target_time"] = (
        frame["issue_date"] + pd.to_timedelta(24 + frame["hour"], "h")
    ).dt.tz_localize(TZ)
    wind = rng.uniform(0, 1, len(frame))
    frame["nwp_wind_speed_100m_a"] = wind * 40
    frame["dis_sd_wind_speed_100m_a"] = rng.uniform(0, 3, len(frame))
    frame["rev_abs_wind_speed_100m_a"] = np.where(
        frame["hour"] <= 8, rng.uniform(0, 2, len(frame)), np.nan
    )
    frame["scale"] = 20000.0
    frame["last_obs"] = 20000.0 * (0.2 + 0.6 * np.roll(wind, 24))
    frame["y"] = 20000.0 * (0.1 + 0.7 * wind) + rng.normal(0, 150, len(frame))
    feats = [
        "hour",
        "last_obs",
        "nwp_wind_speed_100m_a",
        "dis_sd_wind_speed_100m_a",
        "rev_abs_wind_speed_100m_a",
    ]
    month = pd.Timestamp("2024-12-01")
    test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
    clean = fit_month_model(frame, feats, NWP_TRAIN_START, month).predict(test)
    bad = frame.copy()
    late = bad["target_time"] > obs_cutoff(month)
    bad.loc[
        late,
        [
            "y",
            "dis_sd_wind_speed_100m_a",
            "rev_abs_wind_speed_100m_a",
            "nwp_wind_speed_100m_a",
        ],
    ] = 1e6
    poisoned = fit_month_model(bad, feats, NWP_TRAIN_START, month).predict(test)
    np.testing.assert_array_equal(clean.to_numpy(), poisoned.to_numpy())


def test_the_gate_items_and_the_control_rule() -> None:
    cmp = {
        "X vs P": {
            "crps": [0.012, 0.002, 0.02],
            "crps_2025": [0.01, 0, 0],
            "crps_2026": [0.015, 0, 0],
            "rmse": [0.01, 0, 0],
        },
        "X vs Xp": {"crps": [0.01, 0.001, 0.02]},
    }
    d = {"X": {"cover": 0.80, "pit_dev": 0.02}, "P": {"pit_dev": 0.015}}
    assert nd.gate_cell(d, cmp, True)["holds_cell"] is True
    cmp["X vs Xp"]["crps"] = [0.01, -0.001, 0.02]
    assert nd.gate_cell(d, cmp, True)["items"]["2_placebo"] is False
    cmp["X vs Xp"]["crps"] = [0.01, 0.001, 0.02]
    d["X"]["cover"] = 0.70
    assert nd.gate_cell(d, cmp, True)["items"]["5_cover"] is False
    assert nd.gate_cell(d, cmp, False)["items"]["7_equality"] is False
