"""Per-plant weekly forecast: lead frames, daily metrics, maintenance, issue."""

from __future__ import annotations

import collections
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import plants_week
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from data.plants import Plant
from data.sources.open_meteo import (
    NWP_MODEL,
    NWP_VARIABLES,
    WEEK_VERSIONS,
    nwp_column,
)
from models.d1 import D1QuantileModel

PLANT = Plant(
    id="eol_y", name="eol_y", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=86.1, ons_names=["EOL_Y"],
)  # fmt: skip
DAY = pd.Timestamp("2026-01-10")
HOURS = pd.date_range(
    pd.Timestamp("2025-04-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)


def _gen() -> pd.Series:
    noise = np.random.default_rng(0).uniform(0.4, 0.6, len(HOURS))
    return pd.Series(PLANT.capacity_mw * noise, index=HOURS)


def _nwp(seed: int = 1) -> pd.DataFrame:
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=9), freq="1h"
    )
    frame = pd.DataFrame({"timestamp": valid, "location_id": PLANT.id})
    rng = np.random.default_rng(seed)
    for variable in NWP_VARIABLES:
        for version in WEEK_VERSIONS:
            frame[nwp_column(variable, version)] = rng.uniform(0, 10, len(valid))
    return frame


def _oni() -> pd.Series:
    months = pd.date_range("2023-01-31", "2026-01-31", freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


@pytest.fixture(autouse=True)
def _in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests patch module functions, which spawn workers would not see;
    ``test_plants_week_parallel.py`` covers the workers."""
    monkeypatch.setenv("PLANTS_WEEK_WORKERS", "1")


# --------------------------------------------------------------------------- #
# plant_frame(lead_days)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("lead", [1, 3, 6])
def test_plant_frame_default_issue_dates_end_where_the_target_is_observed(
    lead: int,
) -> None:
    frame, _ = plants_d1.plant_frame(PLANT, _gen(), _nwp(), _oni(), lead_days=lead)
    last = frame["issue_date"].max()
    assert last == pd.Timestamp("2026-01-09") - pd.Timedelta(days=lead)
    assert frame["y"].notna().all()  # every target day is fully observed
    day = frame[frame["issue_date"] == last]
    assert day["target_time"].min() == pd.Timestamp("2026-01-09", tz=FORTALEZA_TZ)


def test_plant_frame_default_lead_is_the_d1_product() -> None:
    a, _ = plants_d1.plant_frame(PLANT, _gen(), _nwp(), _oni())
    b, _ = plants_d1.plant_frame(PLANT, _gen(), _nwp(), _oni(), lead_days=1)
    pd.testing.assert_frame_equal(a, b)


# --------------------------------------------------------------------------- #
# Daily aggregation
# --------------------------------------------------------------------------- #


def _hourly(days: list[str], drop: tuple[str, int] | None = None) -> pd.DataFrame:
    rows = []
    for d in days:
        for h in range(24):
            if drop == (d, h):
                continue
            rows.append(
                {
                    "issue_date": pd.Timestamp(d),
                    "hour": h,
                    "target_time": pd.Timestamp(d, tz=FORTALEZA_TZ)
                    + pd.Timedelta(days=2, hours=h),
                    "y": 10.0,
                    "q0.5": 8.0,
                    "same_hour_d1": 5.0,
                }
            )
    return pd.DataFrame(rows)


def test_daily_table_sums_complete_days_only() -> None:
    raw = _hourly(["2025-02-01", "2025-02-02"], drop=("2025-02-02", 13))
    clim = pd.Series(2.0, index=raw.index)
    daily = plants_week.daily_table(raw, clim)
    assert list(daily.index) == [pd.Timestamp("2025-02-01")]  # incomplete day dropped
    row = daily.iloc[0]
    assert (row["y"], row["q50"], row["persist"], row["clim"]) == (240, 192, 120, 48)
    assert row["work_y"] == 100 and row["work_q50"] == 80  # hours 7..16
    assert row["target_date"] == pd.Timestamp("2025-02-03")


# --------------------------------------------------------------------------- #
# Daily band: no lookahead
# --------------------------------------------------------------------------- #


def _resid(start: str, days: int, value: float) -> pd.Series:
    index = pd.date_range(start, periods=days, freq="D")
    return pd.Series(value, index=index)


def test_band_window_ignores_the_future_and_the_distant_past() -> None:
    start = pd.Timestamp("2025-03-01")
    rng = np.random.default_rng(0)
    known = pd.Series(
        rng.normal(size=90), index=pd.date_range("2024-12-01", periods=90, freq="D")
    )
    base = plants_week.band_window(known, start)
    poisoned = pd.concat(
        [
            _resid("2024-06-01", 30, -1e6),  # older than the 90-day window
            known,
            _resid("2025-03-01", 30, 1e6),  # the target day starts at/after `start`
        ]
    )
    assert plants_week.band_window(poisoned, start) == base
    assert base[0] < 0 < base[1]


def test_band_window_needs_enough_days() -> None:
    assert (
        plants_week.band_window(
            _resid("2025-02-01", 10, 1.0), pd.Timestamp("2025-03-01")
        )
        is None
    )


def test_band_coverage_uses_only_residuals_before_the_month() -> None:
    days = pd.date_range("2024-11-01", "2025-03-31", freq="D")
    resid = np.where(days >= pd.Timestamp("2025-03-01"), 100.0, 1.0)
    daily = pd.DataFrame(
        {"y": resid, "q50": 0.0, "target_date": days}, index=days
    )  # issue day == target day, enough for the check
    cover = plants_week.band_coverage(daily, pd.Timestamp("2025-02-01"))
    feb, mar = 28, 31
    # Feb: band [1, 1] from Nov-Jan, every day inside; Mar: band [1, 1], all outside.
    assert cover == pytest.approx(feb / (feb + mar))


def test_production_band_is_the_last_90_known_days() -> None:
    old = _resid("2024-01-01", 100, -50.0)
    recent = _resid("2024-06-01", 90, 3.0)
    daily = pd.DataFrame({"y": pd.concat([old, recent]).to_numpy(), "q50": 0.0})
    daily["target_date"] = list(old.index) + list(recent.index)
    daily.index = daily["target_date"]
    assert plants_week.production_band(daily) == (3.0, 3.0)


# --------------------------------------------------------------------------- #
# Maintenance metric on a toy example (computed by hand)
# --------------------------------------------------------------------------- #

REAL = np.array(
    [[5, 3, 9, 8, 7, 6], [2, 4, 1, 8, 9, 7], [6, 5, 4, 3, 2, 1]], dtype=float
)
PRED = np.array(
    [[4, 6, 9, 8, 7, 5], [3, 2, 1, 9, 9, 9], [1, 2, 3, 4, 5, 6]], dtype=float
)


def test_maintenance_metrics_toy_example() -> None:
    m = plants_week.maintenance_metrics(PRED, REAL, np.ones_like(REAL))
    # picks: lead1 (real 5), lead3 (real 1 = best), lead1 (real 6)
    assert m["n_weeks"] == 3
    assert m["hit_best"] == pytest.approx(1 / 3)
    assert m["hit_bottom2"] == pytest.approx(2 / 3)  # real 5 is 2nd lowest; 6 is 5th
    assert m["saved_mwh_vs_random"] == pytest.approx(1.0)
    assert m["max_saved_mwh"] == pytest.approx(10 / 3)
    # climatology has no day-to-day signal: ties go to the first day (D+1)
    assert m["clim_saved_mwh_vs_random"] == pytest.approx(2 / 3)


def test_perfect_forecast_captures_the_whole_maximum() -> None:
    m = plants_week.maintenance_metrics(REAL, REAL, np.ones_like(REAL))
    assert m["hit_best"] == 1.0 and m["hit_bottom2"] == 1.0
    assert m["saved_mwh_vs_random"] == pytest.approx(m["max_saved_mwh"])


def test_weekly_arrays_keeps_only_issue_days_with_six_complete_targets() -> None:
    index = pd.date_range("2025-01-01", periods=3, freq="D")
    dailies = {}
    for k in plants_week.LEADS:
        d = pd.DataFrame(
            {"work_q50": 1.0 * k, "work_y": 2.0 * k, "work_clim": 3.0 * k}, index=index
        )
        dailies[k] = d
    dailies[4] = dailies[4].drop(index[1])  # lead 4 lacks the middle issue day
    pred, real, clim = plants_week.weekly_arrays(dailies)
    assert pred.shape == real.shape == clim.shape == (2, 6)
    assert pred[0].tolist() == [1, 2, 3, 4, 5, 6]
    assert real[0].tolist() == [2, 4, 6, 8, 10, 12]


# --------------------------------------------------------------------------- #
# Daily issue, end to end on synthetic data (no network)
# --------------------------------------------------------------------------- #

BAND = {"band_mwh": [-100.0, 150.0]}


@pytest.fixture(scope="module")
def week_models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The per-lead models, fitted once per module (the slow part of every test);
    each test gets its own copy because some rewrite model files."""
    models = tmp_path_factory.mktemp("week_models")
    gen, nwp, oni = _gen(), _nwp(), _oni()
    for lead in plants_week.ISSUE_LEADS:
        frame, feats = plants_d1.plant_frame(PLANT, gen, nwp, oni, lead_days=lead)
        train = frame[frame["target_time"] <= obs_cutoff(DAY)]
        model = D1QuantileModel(feats, params={"n_estimators": 10}).fit(train)
        meta = {"trained_through": str(obs_cutoff(DAY)), "lead_days": lead}
        model.save(plants_week.week_model_path(PLANT.id, lead, models), meta=meta)
    return models


@pytest.fixture()
def workspace(
    week_models: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict:
    cache, models, official = tmp_path / "cache", tmp_path / "models", tmp_path / "off"
    for d in (cache, official):
        d.mkdir()
    shutil.copytree(week_models, models)
    gen, nwp, oni = _gen(), _nwp(), _oni()
    gen.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / f"{PLANT.id}.parquet", index=False
    )
    target = pd.date_range(
        pd.Timestamp("2026-01-11", tz=FORTALEZA_TZ), periods=24, freq="1h"
    )
    pd.DataFrame(
        {
            "issue_date": DAY,
            "plant_id": PLANT.id,
            "hour": range(24),
            "target_time": target,
            "q10": 10.0,
            "q50": 20.0,
            "q90": 30.0,
            "model_sha256": "abc",
            "model_trained_through": "2025-12-31 23:00:00-03:00",
        }
    ).to_parquet(official / "D+1_2026-01-10.parquet")
    backtest = tmp_path / "week_backtest.json"
    leads = {str(k): BAND for k in plants_week.LEADS}
    backtest.write_text(json.dumps({"plants": {PLANT.id: {"leads": leads}}}))
    calls = {"nwp": 0}
    extras_live: dict = {}  # model -> live frame, or an exception to raise

    def live(locs, issue, **kwargs):  # noqa: ANN001, ANN003, ANN202
        model = kwargs.get("model")
        if model is not None:  # an extra NWP, fetched only for the leads that use it
            assert tuple(kwargs["lead_days"]) == EXTRA_LEADS[model]
            got = extras_live[model]
            if isinstance(got, Exception):
                raise got
            return got
        assert tuple(kwargs["lead_days"]) == (2, 3, 4, 5, 6)
        calls["nwp"] += 1
        return nwp

    monkeypatch.setattr(plants_week, "refresh_plant_cache", lambda *a, **k: None)
    monkeypatch.setattr(plants_week, "fetch_oni", lambda **k: oni)
    monkeypatch.setattr(plants_week, "live_nwp_for_issue", live)
    return {
        "out": tmp_path / "out",
        "calls": calls,
        "extras_live": extras_live,
        "kwargs": {
            "cache_dir": cache,
            "models_dir": models,
            "official_dir": official,
            "backtest_path": backtest,
        },
        "official": official,
        "models": models,
        "gen": gen,
        "oni": oni,
    }


def test_issue_writes_six_days_of_24_hours_without_nan(workspace: dict) -> None:
    out = workspace["out"]
    got = plants_week.run(DAY, [PLANT], out, **workspace["kwargs"])
    path = out / "week_2026-01-10.parquet"
    assert path.exists()
    assert list(got.columns) == [
        "issue_date", "issued_at", "plant_id", "tech", "capacity_mw", "lead_days",
        "target_date", "hour", "target_time", "q10", "q50", "q90", "source",
        "model_sha256", "model_trained_through", "day_q10_mwh", "day_q50_mwh",
        "day_q90_mwh", "work_q50_mwh",
    ]  # fmt: skip
    assert len(got) == 6 * 24 and not got.isna().any().any()
    assert got.groupby("lead_days").size().to_dict() == dict.fromkeys(range(1, 7), 24)
    for lead, rows in got.groupby("lead_days"):
        assert (rows["target_date"] == DAY + pd.Timedelta(days=lead)).all()
        assert rows["hour"].tolist() == list(range(24))
        assert (rows["q10"] <= rows["q50"] + 1e-9).all()
        assert (rows["q50"] <= rows["q90"] + 1e-9).all()
        assert rows["q90"].max() <= PLANT.capacity_mw
        day50 = rows["q50"].sum()
        assert rows["day_q50_mwh"].iloc[0] == pytest.approx(day50)
        assert rows["day_q10_mwh"].iloc[0] == pytest.approx(max(day50 - 100, 0))
        assert rows["day_q90_mwh"].iloc[0] == pytest.approx(
            min(day50 + 150, 24 * PLANT.capacity_mw)
        )
        assert rows["work_q50_mwh"].iloc[0] == pytest.approx(
            rows.loc[rows["hour"].between(7, 16), "q50"].sum()
        )
    one = got[got["lead_days"] == 1]
    assert set(one["source"]) == {"d1_official"} and (one["q50"] == 20.0).all()
    assert set(got[got["lead_days"] > 1]["source"]) == {"week_model"}


def test_issue_is_idempotent(workspace: dict) -> None:
    out = workspace["out"]
    first = plants_week.run(DAY, [PLANT], out, **workspace["kwargs"])
    path = out / "week_2026-01-10.parquet"
    stamp = path.stat().st_mtime_ns
    second = plants_week.run(DAY, [PLANT], out, **workspace["kwargs"])
    assert workspace["calls"]["nwp"] == 1  # the second run never reached the network
    assert path.stat().st_mtime_ns == stamp
    pd.testing.assert_frame_equal(first, second)


def test_issue_refuses_without_the_official_d1(workspace: dict) -> None:
    (workspace["official"] / "D+1_2026-01-10.parquet").unlink()
    with pytest.raises(SystemExit, match="official D\\+1"):
        plants_week.run(DAY, [PLANT], workspace["out"], **workspace["kwargs"])
    assert not workspace["out"].exists()
    assert workspace["calls"]["nwp"] == 0


def test_issue_refuses_when_the_plant_is_missing_from_the_official_d1(
    workspace: dict,
) -> None:
    other = PLANT.model_copy(update={"id": "other"})
    with pytest.raises(SystemExit, match="other"):
        plants_week.run(DAY, [other], workspace["out"], **workspace["kwargs"])


def test_issue_refuses_when_ons_stops_before_the_cutoff(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    short = _gen().iloc[:-5]
    monkeypatch.setattr(plants_week, "load_plant_series", lambda p, c: short)
    with pytest.raises(SystemExit, match="ONS published less than"):
        plants_week.run(DAY, [PLANT], workspace["out"], **workspace["kwargs"])
    assert workspace["calls"]["nwp"] == 0


def test_replay_never_writes_into_the_log_directory() -> None:
    for extra in ([], ["--out", str(plants_week.WEEK_DIR)]):
        with pytest.raises(SystemExit):  # argparse error, before any work
            plants_week.main(["--stage", "issue", "--date", "2026-01-10", *extra])


# --------------------------------------------------------------------------- #
# Scheduled stops (config/outages.toml)
# --------------------------------------------------------------------------- #

STOPS = (
    '[[parada]]\nusina = "eol_y"\ninicio = 2026-01-13 08:00:00\n'
    'fim = 2026-01-13 12:00:00\nmw = 30\ntipo = "programada"\n'
    '[[parada]]\nusina = "eol_y"\ninicio = 2026-01-11 00:00:00\n'
    'fim = 2026-01-11 02:00:00\nmw = 10\ntipo = "forcada"\n'
)


def _week(workspace: dict, name: str, outages: Path) -> pd.DataFrame:
    return plants_week.run(
        DAY,
        [PLANT],
        workspace["out"].parent / name,
        outages_path=outages,
        **workspace["kwargs"],
    )


def test_without_stops_the_week_is_exactly_what_it_was(
    workspace: dict, tmp_path: Path
) -> None:
    empty = tmp_path / "empty.toml"
    empty.write_text("")
    a = _week(workspace, "a", tmp_path / "missing.toml")
    b = _week(workspace, "b", empty)
    cols = [c for c in a.columns if c != "issued_at"]
    assert not {"outage_mw", "available_mw", "raw_q50", "scheduled_stop"} & set(
        a.columns
    )
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_stops_discount_their_own_hours_in_each_lead(
    workspace: dict, tmp_path: Path
) -> None:
    free = _week(workspace, "free", tmp_path / "missing.toml")
    stops = tmp_path / "stops.toml"
    stops.write_text(STOPS)
    got = _week(workspace, "stop", stops)
    key = ["lead_days", "hour"]
    f, g = free.set_index(key), got.set_index(key)
    # lead 3 (Jan 13) 08-11 h: 30 of 86.1 MW
    hit = [(3, h) for h in (8, 9, 10, 11)]
    keep = 1 - 30 / 86.1
    np.testing.assert_allclose(g.loc[hit, "q50"], f.loc[hit, "q50"] * keep)
    assert (g.loc[hit, "outage_mw"] == 30).all()
    # lead 1 comes from the official file (no stop recorded there): the 00-01 h
    # stop of Jan 11 is applied on top of it, once.
    low = [(1, 0), (1, 1)]
    np.testing.assert_allclose(g.loc[low, "q50"], 20.0 * (1 - 10 / 86.1))
    assert (g.loc[low, "outage_mw"] == 10).all()
    # nothing else moved
    touched = set(hit) | set(low)
    rest = [i for i in g.index if i not in touched]
    for col in ("q10", "q50", "q90"):
        np.testing.assert_array_equal(g.loc[rest, col], f.loc[rest, col])
    assert (g.loc[rest, "outage_mw"] == 0).all()
    assert (g.loc[rest, "available_mw"] == PLANT.capacity_mw).all()
    assert not got.isna().any().any()


def test_day_columns_follow_the_stop_and_work_energy_stays_free(
    workspace: dict, tmp_path: Path
) -> None:
    free = _week(workspace, "free", tmp_path / "missing.toml")
    stops = tmp_path / "stops.toml"
    stops.write_text(STOPS)
    got = _week(workspace, "stop", stops)
    d3 = got[got["lead_days"] == 3].iloc[0]
    f3 = free[free["lead_days"] == 3].iloc[0]
    rows = got[got["lead_days"] == 3]
    assert d3["day_q50_mwh"] == pytest.approx(rows["q50"].sum())
    assert d3["day_q50_mwh"] < f3["day_q50_mwh"]
    assert d3["day_q90_mwh"] <= rows["available_mw"].sum() + 1e-9
    # work_q50_mwh (what the maintenance rule ranks) is the energy without the stop
    assert d3["work_q50_mwh"] == pytest.approx(f3["work_q50_mwh"])
    assert d3["work_q50_net_mwh"] < d3["work_q50_mwh"]
    assert bool(d3["scheduled_stop"]) and not bool(
        got[got["lead_days"] == 4]["scheduled_stop"].iloc[0]
    )


def _days(work: list[float], stopped: list[bool] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "target_date": pd.date_range("2026-01-11", periods=len(work)),
            "work_q50_mwh": work,
        }
    )
    if stopped is not None:
        frame["scheduled_stop"] = stopped
    return frame


def test_best_maintenance_day_is_the_old_rule_on_free_days() -> None:
    work = [50.0, 30.0, 40.0, 10.0, 60.0, 20.0]
    assert plants_week.maintenance_pick(_days(work))["best_day"] == "2026-01-14"
    free = [False] * 6
    assert plants_week.maintenance_pick(_days(work, free))["best_day"] == "2026-01-14"


def test_best_maintenance_day_skips_days_that_already_have_a_stop() -> None:
    work = [50.0, 30.0, 40.0, 10.0, 60.0, 20.0]
    stopped = [False, False, False, True, False, False]
    pick = plants_week.maintenance_pick(_days(work, stopped))
    assert pick["best_day"] == "2026-01-16"  # next lowest free day (20 MWh)
    assert pick["scheduled"] == ["2026-01-14"]
    everything = plants_week.maintenance_pick(_days(work, [True] * 5 + [False]))
    assert everything["best_day"] is None  # a single free day is no choice


def test_outages_json_lists_stops_with_lost_energy_and_the_pick(
    workspace: dict, tmp_path: Path
) -> None:
    stops = tmp_path / "stops.toml"
    stops.write_text(STOPS)
    week_dir = workspace["out"].parent / "stop"
    _week(workspace, "stop", stops)
    out = tmp_path / "outages.json"
    payload = plants_week.refresh_outages_json(
        [PLANT],
        outages_path=stops,
        out_path=out,
        week_dir=week_dir,
        morning_dir=tmp_path / "no_morning",
        now=pd.Timestamp("2026-01-11 01:00", tz=FORTALEZA_TZ),
    )
    assert json.loads(out.read_text()) == json.loads(json.dumps(payload))
    items = payload["plants"][PLANT.id]["outages"]
    assert [i["state"] for i in items] == ["ativa", "futura"]
    assert items[0]["mwh_lost_forecast"] == pytest.approx(
        20.0 * 10 / 86.1 * 2, abs=0.06
    )
    assert items[1]["forecast_hours_covered"] == 4
    maintenance = payload["plants"][PLANT.id]["maintenance"]
    assert "2026-01-13" in maintenance["scheduled"]
    assert maintenance["best_day"] != "2026-01-13"


# --------------------------------------------------------------------------- #
# Multi-NWP leads (GFS + IFS + ICON where the experiment promoted them)
# --------------------------------------------------------------------------- #

IFS, ICON = "ecmwf_ifs025", "icon_global"
MULTI_LEADS = {3: (IFS, ICON), 5: (IFS,)}  # the others stay GFS only
EXTRA_LEADS = {IFS: (3, 5), ICON: (3,)}  # the leads each extra model is fetched for
EXTRAS = {IFS: _nwp(2), ICON: _nwp(3)}
SCHEMA = [
    "issue_date", "issued_at", "plant_id", "tech", "capacity_mw", "lead_days",
    "target_date", "hour", "target_time", "q10", "q50", "q90", "source",
    "model_sha256", "model_trained_through", "day_q10_mwh", "day_q50_mwh",
    "day_q90_mwh", "work_q50_mwh",
]  # fmt: skip


@pytest.fixture(scope="module")
def multi_models(week_models: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``week_models`` with D+3 on GFS+IFS+ICON and D+5 on GFS+IFS (+ GFS-only twins),
    fitted once per module."""
    models = tmp_path_factory.mktemp("multi_models")
    shutil.copytree(week_models, models, dirs_exist_ok=True)
    gen, oni = _gen(), _oni()
    base_meta = {"trained_through": str(obs_cutoff(DAY))}
    for lead, used in MULTI_LEADS.items():
        extra = {m: EXTRAS[m] for m in used}
        frame, feats = plants_d1.plant_frame(
            PLANT, gen, _nwp(), oni, lead_days=lead, extra_nwp=extra
        )
        train = frame[frame["target_time"] <= obs_cutoff(DAY)]
        D1QuantileModel(feats, params={"n_estimators": 10}).fit(train).save(
            plants_week.week_model_path(PLANT.id, lead, models),
            meta={**base_meta, "lead_days": lead, "nwp_extra": list(used)},
        )
        twin_frame, twin_feats = plants_d1.plant_frame(
            PLANT, gen, _nwp(), oni, lead_days=lead
        )
        twin_train = twin_frame[twin_frame["target_time"] <= obs_cutoff(DAY)]
        D1QuantileModel(twin_feats, params={"n_estimators": 10}).fit(twin_train).save(
            plants_week.week_model_path(PLANT.id, lead, models, fallback=True),
            meta={**base_meta, "lead_days": lead, "nwp_extra": []},
        )
    return models


@pytest.fixture()
def multi(workspace: dict, multi_models: Path) -> dict:
    """``workspace`` with D+3 on GFS+IFS+ICON and D+5 on GFS+IFS (+ GFS-only twins)."""
    shutil.copytree(multi_models, workspace["models"], dirs_exist_ok=True)
    workspace["extras_live"].update(EXTRAS)
    return workspace


def _sha(workspace: dict, lead: int, *, fallback: bool = False) -> str:
    path = plants_week.week_model_path(
        PLANT.id, lead, workspace["models"], fallback=fallback
    )
    return D1QuantileModel.load(path).meta["sha256"]


def _week_run(ws: dict, name: str = "out") -> pd.DataFrame:
    return plants_week.run(DAY, [PLANT], ws["out"].parent / name, **ws["kwargs"])


def _sha_by_lead(got: pd.DataFrame) -> dict[int, str]:
    return got.groupby("lead_days")["model_sha256"].first().to_dict()


def test_multi_nwp_leads_issue_with_the_primary_and_keep_the_schema(
    multi: dict,
) -> None:
    got = _week_run(multi)
    shas = _sha_by_lead(got)
    assert shas[3] == _sha(multi, 3) and shas[5] == _sha(multi, 5)
    assert shas[2] == _sha(multi, 2) and shas[4] == _sha(multi, 4)  # GFS-only leads
    assert list(got.columns) == SCHEMA
    assert len(got) == 6 * 24 and not got.isna().any().any()
    assert set(got[got["lead_days"] > 1]["source"]) == {"week_model"}


def test_a_failed_extra_nwp_falls_back_only_the_leads_that_use_it(
    multi: dict, caplog: pytest.LogCaptureFixture
) -> None:
    from data.exceptions import SourceError

    multi["extras_live"][ICON] = SourceError("down")  # only lead 3 uses ICON
    with caplog.at_level("WARNING"):
        got = _week_run(multi)
    shas = _sha_by_lead(got)
    assert shas[3] == _sha(multi, 3, fallback=True)  # lead 3: GFS-only twin
    assert shas[5] == _sha(multi, 5)  # lead 5 does not use ICON
    assert "GFS-only fallback" in caplog.text and "D+3" in caplog.text
    assert list(got.columns) == SCHEMA and not got.isna().any().any()


def test_a_gap_in_a_live_extra_nwp_falls_back_that_lead_not_the_week(
    multi: dict, caplog: pytest.LogCaptureFixture
) -> None:
    gappy = EXTRAS[IFS].copy()
    day3 = pd.Timestamp("2026-01-13 12:00", tz=FORTALEZA_TZ)  # D+3 noon, every run
    for version in (3, 4, 5):  # the pair and the one more day back
        gappy.loc[
            gappy["timestamp"] == day3, nwp_column("wind_speed_100m", version)
        ] = np.nan
    multi["extras_live"][IFS] = gappy
    with caplog.at_level("WARNING"):
        got = _week_run(multi)
    shas = _sha_by_lead(got)
    assert shas[3] == _sha(multi, 3, fallback=True)
    assert shas[5] == _sha(multi, 5)
    assert "live NWP gaps" in caplog.text and not got.isna().any().any()


def test_no_fallback_artifact_means_no_week_issue(multi: dict) -> None:
    multi["extras_live"][IFS] = ValueError("schema")
    plants_week.week_model_path(PLANT.id, 5, multi["models"], fallback=True).unlink()
    with pytest.raises(RuntimeError, match="no GFS-only fallback"):
        _week_run(multi)
    assert not (multi["out"].parent / "out").exists()


def test_a_gfs_only_week_never_asks_for_extra_nwp(workspace: dict) -> None:
    got = _week_run(workspace)  # the live stub raises KeyError for any extra model
    assert list(got.columns) == SCHEMA


def test_week_extras_follow_the_variants_file_and_lead_one_is_the_d1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import operational_d1

    path = tmp_path / "v.json"
    path.write_text(json.dumps({"week": {PLANT.id: {"2": [IFS, ICON], "3": [IFS]}}}))
    monkeypatch.setattr(operational_d1, "NWP_VARIANTS_JSON", path)
    assert plants_week.week_extras(PLANT.id, 1) == tuple(plants_d1.EXTRA_NWP_MODELS)
    assert plants_week.week_extras(PLANT.id, 2) == (IFS, ICON)
    assert plants_week.week_extras(PLANT.id, 3) == (IFS,)
    assert plants_week.week_extras(PLANT.id, 4) == ()
    assert plants_week.week_extras("new_plant", 2) == ()


def test_week_frame_with_extras_drops_archive_holes_and_refuses_a_stale_cache() -> None:
    gen, oni = _gen(), _oni()
    extra = {IFS: EXTRAS[IFS].copy()}
    # lead 3: versions 3/4, and 5 (one more day back) that the hole would fall to
    cols = [nwp_column("wind_speed_100m", v) for v in (3, 4, 5)]
    hour = extra[IFS]["timestamp"].dt.hour
    base, feats_g, _ = plants_week.week_frame(PLANT, gen, _nwp(), oni, 2)
    frame, feats, dropped = plants_week.week_frame(PLANT, gen, _nwp(), oni, 2, extra)
    assert dropped == 0 and len(feats) == len(feats_g) + 5
    assert any(f.startswith("nwp_ifs_") for f in feats) and len(frame) == len(base)
    day5 = extra[IFS]["timestamp"].dt.day == 5
    extra[IFS].loc[(hour == 15) & day5, cols] = np.nan  # a few holes
    frame, _, dropped = plants_week.week_frame(PLANT, gen, _nwp(), oni, 3, extra)
    assert 0 < dropped and frame.filter(like="nwp_ifs_").notna().all().all()
    extra[IFS].loc[hour < 12, cols] = np.nan  # half the day: a stale cache
    with pytest.raises(RuntimeError, match="archive gaps"):
        plants_week.week_frame(PLANT, gen, _nwp(), oni, 3, extra)


def test_stage_refit_writes_a_primary_and_a_twin_for_multi_nwp_leads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import operational_d1

    path = tmp_path / "v.json"
    path.write_text(json.dumps({"week": {PLANT.id: {"3": [IFS, ICON], "5": [IFS]}}}))
    monkeypatch.setattr(operational_d1, "NWP_VARIANTS_JSON", path)
    monkeypatch.setattr(plants_week, "stage_nwp", lambda s, p: _nwp())
    monkeypatch.setattr(
        plants_week,
        "stage_nwp_extra",
        lambda s, p, models: {m: EXTRAS[m] for m in models},
    )
    monkeypatch.setattr(plants_week, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(plants_week, "load_plant_series", lambda p: _gen())
    monkeypatch.setattr(
        plants_week,
        "fit_month_model",
        lambda frame, feats, start, month: D1QuantileModel(
            feats, params={"n_estimators": 5}
        ).fit(frame[frame["target_time"] <= obs_cutoff(month)]),
    )
    models = tmp_path / "models"
    plants_week.stage_refit(
        None,
        [PLANT],
        month=pd.Timestamp("2026-01-01"),
        models_dir=models,
        archive_dir=tmp_path / "archive",
    )
    for lead, used in {2: (), 3: (IFS, ICON), 4: (), 5: (IFS,), 6: ()}.items():
        primary = D1QuantileModel.load(
            plants_week.week_model_path(PLANT.id, lead, models)
        )
        assert primary.meta["nwp_extra"] == list(used)
        twin = plants_week.week_model_path(PLANT.id, lead, models, fallback=True)
        assert twin.exists() == bool(used)  # a twin only where there is a fallback
        if used:
            gfs = D1QuantileModel.load(twin)
            assert gfs.meta["nwp_extra"] == []
            assert gfs.features == [
                f
                for f in primary.features
                if not f.startswith(("nwp_ifs_", "nwp_icon_"))
            ]
    assert len(list((tmp_path / "archive").glob("*.json.gz"))) == 5 + 2
    assert len(list((tmp_path / "cards").glob("*.md"))) == 5 + 2  # a card per save


def test_week_frame_refuses_a_fresh_run_truncated_behind_the_fallback() -> None:
    """Lead 3 fresh run (v3) missing for the morning hours, v4 whole: no NaN left,
    but the model would be a v4 model -- training refuses."""
    nwp = _nwp()
    nwp.loc[nwp["timestamp"].dt.hour < 12, nwp_column("wind_speed_100m", 3)] = np.nan
    with pytest.raises(RuntimeError, match="older run"):
        plants_week.week_frame(PLANT, _gen(), nwp, _oni(), 3)


# --------------------------------------------------------------------------- #
# A new plant without week artifacts never costs the others their week
# --------------------------------------------------------------------------- #


def test_a_new_plant_without_week_artifacts_is_skipped_and_the_rest_issued(
    workspace: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    new = PLANT.model_copy(update={"id": "nova"})
    got = plants_week.run(DAY, [PLANT, new], workspace["out"], **workspace["kwargs"])
    assert set(got["plant_id"]) == {PLANT.id}
    assert len(pd.read_parquet(workspace["out"] / "week_2026-01-10.parquet")) == 6 * 24
    out = capsys.readouterr().out
    assert "::warning::" in out and "nova" in out and PLANT.id not in out
    assert "plants_week.py --stage evaluate" in out  # how to generate the artifact


def test_a_plant_with_a_backtest_but_no_week_model_is_skipped_too(
    workspace: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    kwargs = workspace["kwargs"]
    bands = json.loads(kwargs["backtest_path"].read_text())
    bands["plants"]["nova"] = bands["plants"][PLANT.id]
    kwargs["backtest_path"].write_text(json.dumps(bands))
    official = pd.read_parquet(workspace["official"] / "D+1_2026-01-10.parquet")
    pd.concat([official, official.assign(plant_id="nova")]).to_parquet(
        workspace["official"] / "D+1_2026-01-10.parquet"
    )
    new = PLANT.model_copy(update={"id": "nova"})
    got = plants_week.run(DAY, [PLANT, new], workspace["out"], **kwargs)
    assert set(got["plant_id"]) == {PLANT.id}
    assert "::warning::" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# evaluate --plant: only that plant changes in the backtest and in the report
# --------------------------------------------------------------------------- #

OTHER = Plant(
    id="sol_x", name="sol_x", tech="sol", uf="PE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-7.88, lon=-38.70, capacity_mw=100.0, ons_names=["SOL_X"],
)  # fmt: skip


def _fake_result(scale: float) -> dict:
    lead = {
        "n_days": 600, "skill_clim": 0.2 * scale, "skill_clim_ci": [0.1, 0.3],
        "skill_persist": 0.3, "band_mwh": [-100.0 * scale, 120.0], "band_cover": 0.75,
        "useful": scale > 1,
    }  # fmt: skip
    extra = {
        "nwp": "GFS", "mean_day_mwh": 500.0 * scale, "rmse_mwh": 90.0,
        "nwp_rows_dropped": int(10 * scale), "target_from": "x", "target_to": "y",
    }  # fmt: skip
    maint = dict.fromkeys(
        ("hit_best", "hit_bottom2", "saved_mwh_vs_random", "max_saved_mwh",
         "mean_work_mwh", "clim_hit_best", "clim_hit_bottom2",
         "clim_saved_mwh_vs_random"), 0.5 * scale,
    )  # fmt: skip
    return {
        "from": "2025-01-02", "to": "2026-10-13",
        "leads": {str(k): lead for k in plants_week.LEADS},
        "extras": {k: extra for k in plants_week.LEADS},
        "maintenance": {"n_weeks": 90, **maint},
    }  # fmt: skip


@pytest.fixture
def evaluate_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """``stage_evaluate`` without network or models; ``ws['scale']`` = the numbers."""
    ws = {"scale": {PLANT.id: 1.0, OTHER.id: 2.0}}
    monkeypatch.setattr(plants_week, "WEEK_BACKTEST_JSON", tmp_path / "b.json")
    monkeypatch.setattr(plants_week, "WEEK_DOC", tmp_path / "w.md")
    monkeypatch.setattr(plants_week, "stage_nwp", lambda *a, **k: None)
    monkeypatch.setattr(plants_week, "stage_nwp_extra", lambda *a, **k: {})
    monkeypatch.setattr(plants_week, "fetch_oni", lambda **k: None)
    monkeypatch.setattr(
        plants_week, "walk_forwards", lambda *a, **k: collections.defaultdict(tuple)
    )
    monkeypatch.setattr(
        plants_week,
        "evaluate_plant",
        lambda s, plant, *a, **k: _fake_result(ws["scale"][plant.id]),
    )
    return ws


def _week_files() -> tuple[str, str]:
    return (
        plants_week.WEEK_BACKTEST_JSON.read_text(),
        plants_week.WEEK_DOC.read_text(),
    )


def test_evaluate_one_plant_equals_a_full_run_with_the_same_numbers(
    evaluate_ws: dict,
) -> None:
    both = [PLANT, OTHER]
    plants_week.stage_evaluate(None, both)
    old_json, old_doc = _week_files()
    evaluate_ws["scale"][OTHER.id] = 3.0  # only this plant is recomputed
    plants_week.stage_evaluate(None, [OTHER], catalog=both)
    got_json, got_doc = _week_files()
    assert got_json != old_json and got_doc != old_doc
    old, got = json.loads(old_json), json.loads(got_json)
    assert json.dumps(got["plants"][PLANT.id]) == json.dumps(old["plants"][PLANT.id])
    assert got["plants"][OTHER.id] != old["plants"][OTHER.id]
    plants_week.stage_evaluate(None, both)  # the full run, same numbers
    assert _week_files() == (got_json, got_doc)


def test_evaluate_one_plant_inserts_a_new_plant_in_config_order(
    evaluate_ws: dict,
) -> None:
    both = [PLANT, OTHER]
    plants_week.stage_evaluate(None, [OTHER])  # the file only knows sol_x
    plants_week.stage_evaluate(None, [PLANT], catalog=both)
    got_json, got_doc = _week_files()
    assert list(json.loads(got_json)["plants"]) == [PLANT.id, OTHER.id]
    plants_week.stage_evaluate(None, both)
    assert _week_files() == (got_json, got_doc)


def test_evaluate_without_catalog_keeps_only_the_given_plants(
    evaluate_ws: dict,
) -> None:
    plants_week.stage_evaluate(None, [PLANT, OTHER])
    plants_week.stage_evaluate(None, [PLANT])
    assert list(json.loads(_week_files()[0])["plants"]) == [PLANT.id]
    assert OTHER.id not in _week_files()[1]


@pytest.mark.parametrize("field", ["work_hours", "band_window_days"])
def test_evaluate_one_plant_refuses_other_parameters(
    evaluate_ws: dict, field: str
) -> None:
    both = [PLANT, OTHER]
    plants_week.stage_evaluate(None, both)
    payload = json.loads(plants_week.WEEK_BACKTEST_JSON.read_text())
    payload[field] = "other"
    plants_week.WEEK_BACKTEST_JSON.write_text(json.dumps(payload, indent=1) + "\n")
    before = _week_files()
    with pytest.raises(SystemExit, match="without --plant"):
        plants_week.stage_evaluate(None, [PLANT], catalog=both)
    assert _week_files() == before


def test_evaluate_one_plant_refuses_a_report_with_another_layout(
    evaluate_ws: dict,
) -> None:
    both = [PLANT, OTHER]
    plants_week.stage_evaluate(None, both)
    doc = plants_week.WEEK_DOC
    doc.write_text("# old format\n\n| usina |\n|---|\n| sol_x |\n")
    before = _week_files()
    with pytest.raises(SystemExit, match="without --plant"):
        plants_week.stage_evaluate(None, [PLANT], catalog=both)
    assert _week_files() == before  # neither file was touched


def test_evaluate_one_plant_refuses_when_the_report_is_missing(
    evaluate_ws: dict,
) -> None:
    both = [PLANT, OTHER]
    plants_week.stage_evaluate(None, both)
    plants_week.WEEK_DOC.unlink()
    with pytest.raises(SystemExit, match="without --plant"):
        plants_week.stage_evaluate(None, [PLANT], catalog=both)


# --------------------------------------------------------------------------- #
# Weather snapshot (inputs/week_<D>.parquet): the reason of "a previsão mudou"
# --------------------------------------------------------------------------- #


def _with_snapshot(ws: dict, name: str, inputs: Path) -> pd.DataFrame:
    return plants_week.run(
        DAY, [PLANT], ws["out"].parent / name, inputs_dir=inputs, **ws["kwargs"]
    )


def test_week_writes_the_weather_snapshot_once_and_never_overwrites(
    multi: dict, tmp_path: Path
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    _with_snapshot(multi, "a", inputs)
    path = inputs / "week_2026-01-10.parquet"
    snap = pd.read_parquet(path)
    # only the models each lead takes: D+3 GFS+IFS+ICON, D+5 GFS+IFS, the rest GFS
    seen = snap.groupby("lead")["model"].agg(lambda m: sorted(set(m))).to_dict()
    assert seen == {
        2: [NWP_MODEL],
        3: sorted([IFS, ICON, NWP_MODEL]),
        4: [NWP_MODEL],
        5: sorted([IFS, NWP_MODEL]),
        6: [NWP_MODEL],
    }
    assert (snap["location_id"] == PLANT.id).all()
    local = pd.DatetimeIndex(snap["timestamp"]).tz_localize(None).normalize()
    assert (local == DAY + pd.to_timedelta(snap["lead"].to_numpy(), unit="D")).all()
    runs = [c for c in snap.columns if "_run" in c]
    assert len(runs) == 12 and all(snap[c].dtype == "float32" for c in runs)
    # run0/1/2 of lead 3 are previous_day3/4/5 of the live frame, hour by hour
    gfs = snap[(snap["lead"] == 3) & (snap["model"] == NWP_MODEL)]
    live = _nwp().set_index("timestamp").loc[gfs["timestamp"]]
    for run, version in enumerate((3, 4, 5)):
        np.testing.assert_allclose(
            gfs[f"wind_speed_100m_run{run}"].to_numpy(),
            live[f"wind_speed_100m_previous_day{version}"].to_numpy(),
            rtol=1e-6,
        )
    first = path.read_bytes()
    _with_snapshot(multi, "b", inputs)  # another run for the same day: a no-op
    assert path.read_bytes() == first


def test_a_failing_snapshot_never_fails_the_week(
    workspace: dict, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    blocker = tmp_path / "inputs"
    blocker.write_text("a file where the directory should be")
    got = _with_snapshot(workspace, "a", blocker)
    assert (workspace["out"].parent / "a" / "week_2026-01-10.parquet").exists()
    assert len(got) == 6 * 24
    assert "::warning::week weather snapshot not written" in capsys.readouterr().out


def test_the_week_is_the_same_with_and_without_the_snapshot(
    multi: dict, tmp_path: Path
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    without = _week_run(multi, "without")
    with_ = _with_snapshot(multi, "with", inputs)
    # the small snapshot and the full week NWP (H142, read by the shadow sol_week)
    assert sorted(f.name for f in inputs.iterdir()) == [
        "week_2026-01-10.parquet",
        "week_nwp_2026-01-10.parquet",
    ]
    cols = [c for c in without.columns if c != "issued_at"]  # the run's clock
    pd.testing.assert_frame_equal(without[cols], with_[cols])
    assert plants_week.render_issue(without) == plants_week.render_issue(with_)
