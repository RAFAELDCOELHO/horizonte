"""Atualizacao da manha por usina: NWP das 06:30, sem vazamento, write-once, paradas."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import plants_morning
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from data.plants import Plant
from data.sources.open_meteo import (
    NWP_VARIABLES,
    nwp_column,
    run_available_at,
    select_version,
)
from models.d1 import D1QuantileModel

PLANT = Plant(
    id="eol_y", name="eol_y", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=86.1, ons_names=["EOL_Y"],
)  # fmt: skip
DAY = pd.Timestamp("2026-01-10")  # the morning D
EVE = DAY - pd.Timedelta(days=1)
HOURS = pd.date_range(
    pd.Timestamp("2025-04-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)
MORNING = plants_morning.morning_time(EVE)


@pytest.fixture(autouse=True)
def _serial_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fits run in this process (no spawn workers): several tests replace
    ``fit_month_model``. test_plants_morning_parallel.py covers the pool."""
    monkeypatch.setenv("MORNING_WORKERS", "1")


def _gen() -> pd.Series:
    noise = np.random.default_rng(0).uniform(0.4, 0.6, len(HOURS))
    return pd.Series(PLANT.capacity_mw * noise, index=HOURS)


def _nwp(seed: int = 1) -> pd.DataFrame:
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=4), freq="1h"
    )
    frame = pd.DataFrame({"timestamp": valid, "location_id": PLANT.id})
    rng = np.random.default_rng(seed)
    for variable in NWP_VARIABLES:
        for version in (1, 2):
            frame[nwp_column(variable, version)] = rng.uniform(0, 10, len(valid))
    return frame


def _oni() -> pd.Series:
    months = pd.date_range("2023-01-31", "2026-01-31", freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


def _morning(horizon: str, gen=None, nwp=None, **kw):  # noqa: ANN001, ANN003, ANN202
    return plants_morning.morning_frame(
        PLANT,
        _gen() if gen is None else gen,
        _nwp() if nwp is None else nwp,
        _oni(),
        horizon,
        issue_dates=pd.DatetimeIndex([EVE]),
        drop_holes=False,
        **kw,
    )


# --------------------------------------------------------------------------- #
# Which GFS run exists at 06:30
# --------------------------------------------------------------------------- #


def test_morning_is_06h30_brt_of_the_next_day() -> None:
    assert MORNING == pd.Timestamp("2026-01-10 06:30", tz=FORTALEZA_TZ)


def test_00z_of_d_is_out_at_06h30_and_06z_is_not() -> None:
    # init + 8 h: 00z -> 05:00 BRT is out at 06:30, 06z -> 11:00 BRT is not.
    v_00z = pd.Timestamp(
        "2026-01-10 21:00", tz=FORTALEZA_TZ
    )  # 00z of D+1: run 00z of D
    v_06z = pd.Timestamp(
        "2026-01-11 03:00", tz=FORTALEZA_TZ
    )  # 06z of D+1: run 06z of D
    assert run_available_at(v_00z, 1) <= MORNING
    assert run_available_at(v_06z, 1) > MORNING


def test_every_selected_version_was_available_at_0630() -> None:
    for horizon in plants_morning.HORIZONS:
        frame, _, _ = _morning(horizon)
        # the "next" label of shortwave looks one hour past the target hour
        for shift in (0, 1):
            valid = frame["target_time"] + pd.Timedelta(hours=shift)
            version = select_version(valid, MORNING, 1)
            assert set(version) <= {1, 2}
            for n in (1, 2):
                used = valid[version == n]
                assert (run_available_at(used, n) <= MORNING).all(), (horizon, n)


def test_morning_is_fresher_than_the_eve_only_where_a_newer_run_exists() -> None:
    eve13 = pd.Timestamp("2026-01-09 13:00", tz=FORTALEZA_TZ)
    frame, _, _ = _morning("today")
    v = frame["target_time"]
    morning_v = select_version(v, MORNING, 1)
    eve_v = select_version(v, eve13, 1)  # same pair, issued 17.5 h earlier
    assert (morning_v <= eve_v).all()
    late = v.dt.hour >= 12  # afternoon/evening: V >= 15z needs the D-1 run
    assert (morning_v[late] == 1).all() and (eve_v[late] == 2).all()


# --------------------------------------------------------------------------- #
# No leakage past 06:30
# --------------------------------------------------------------------------- #


def test_provenance_respects_the_0630_and_d2_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = {}
    real = plants_d1.assert_point_in_time

    def spy(frame, prov, **kw):  # noqa: ANN001, ANN003, ANN202
        seen["prov"], seen["kw"] = prov, kw
        real(frame, prov, **kw)

    monkeypatch.setattr(plants_d1, "assert_point_in_time", spy)
    _morning("tomorrow")
    prov = seen["prov"]
    assert "nwp_bound" in seen["kw"]
    nwp_cols = [c for c in prov.columns if c.startswith("nwp_")]
    assert nwp_cols
    for column in prov.columns:
        bound = MORNING if column in nwp_cols else obs_cutoff(EVE)
        assert (prov[column] <= bound).all(), f"{column} leaks past {bound}"


@pytest.mark.parametrize("horizon", ["today", "tomorrow"])
def test_features_do_not_move_with_data_after_the_cutoffs(horizon: str) -> None:
    clean, feats, _ = _morning(horizon)
    gen = _gen()
    gen[gen.index > obs_cutoff(EVE)] = 1e6  # D-1 observations: not out at 06:30
    nwp = _nwp()
    for variable in NWP_VARIABLES:  # runs that did not exist at 06:30
        col = nwp_column(variable, 1)
        late = run_available_at(nwp["timestamp"], 1) > MORNING
        nwp.loc[late, col] = 1e6
    poisoned, _, _ = _morning(horizon, gen=gen, nwp=nwp)
    cols = [c for c in clean.columns if c != "y"]
    pd.testing.assert_frame_equal(clean[cols], poisoned[cols])
    assert clean[feats].notna().all().all()


# --------------------------------------------------------------------------- #
# Backtest metrics, payload
# --------------------------------------------------------------------------- #


def _test_rows(model: np.ndarray, prev: np.ndarray, n_days: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    y = rng.uniform(10, 80, n_days * 17)
    return pd.DataFrame(
        {
            "issue_date": np.repeat(pd.date_range("2025-01-01", periods=n_days), 17),
            "y": y,
            "q50": model(y, rng),
            "prev": prev(y, rng),
            "persist": rng.uniform(10, 80, len(y)),
            "lo": y - 10,
            "hi": y + 10,
        }
    )


def _write_d1_seed(cache: Path, q50: float) -> None:
    hours = pd.date_range(EVE, periods=24, freq="1h", tz=FORTALEZA_TZ)
    pd.DataFrame(
        {
            "issue_date": EVE,
            "hour": range(24),
            "target_time": hours + pd.Timedelta(days=1),
            "q0.1": q50 - 1,
            "q0.5": q50,
            "q0.9": q50 + 1,
        }
    ).to_parquet(plants_d1.seed_path(PLANT.id, cache))


def test_previous_d1_is_the_production_seed_and_never_the_old_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("previous_d1 recomputed a walk-forward (old b_mnwp cache)")

    monkeypatch.setattr(plants_morning, "cached_walk_forward", boom)
    _write_d1_seed(tmp_path, 42.0)
    prev = plants_morning.previous_d1(PLANT, tmp_path)
    assert list(prev.columns) == ["issue_date", "hour", "target_time", "q0.5"]
    assert (prev["q0.5"] == 42.0).all() and len(prev) == 24


def test_previous_d1_without_the_production_seed_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="plants_d1.py --stage evaluate"):
        plants_morning.previous_d1(PLANT, tmp_path)


def test_metrics_say_useful_only_when_the_ci_clears_zero() -> None:
    better = _test_rows(
        lambda y, r: y + r.normal(0, 2, len(y)), lambda y, r: y + r.normal(0, 8, len(y))
    )
    block = plants_morning.horizon_metrics(better, 86.1, 17)
    assert block["useful"] and block["gain_ci"][0] > 0 and block["daily"]["gain"] > 0
    same = _test_rows(lambda y, r: y + 1.0, lambda y, r: y + 1.0)
    block = plants_morning.horizon_metrics(same, 86.1, 17)
    assert not block["useful"] and block["gain"] == pytest.approx(0.0)
    worse = _test_rows(
        lambda y, r: y + r.normal(0, 8, len(y)), lambda y, r: y + r.normal(0, 2, len(y))
    )
    assert not plants_morning.horizon_metrics(worse, 86.1, 17)["useful"]


def _issued(prev: float | None, outage: float = 0.0, useful: bool = True):  # noqa: ANN202
    hours = list(range(7, 24))
    cap = PLANT.capacity_mw
    q50 = np.full(17, 40.0) * (1 - outage / cap)
    forecast = pd.DataFrame(
        {
            "issue_date": DAY,
            "issued_at": pd.Timestamp("2026-01-10 09:30", tz="UTC"),
            "plant_id": PLANT.id,
            "horizon": "today",
            "hour": hours,
            "target_date": DAY,
            "q10": q50 * 0.5,
            "q50": q50,
            "q90": q50 * 1.5,
            "raw_q50": 40.0,
            "prev_q50": prev,
            "prev_source": "d1_eve",
            "outage_mw": outage,
            "available_mw": cap - outage,
        }
    )
    bt = {
        "plants": {
            PLANT.id: {
                "today": {
                    "useful": useful,
                    "band_mwh": [-50.0, 80.0],
                    "n_days": 400,
                    "gain": 0.05,
                },
                "tomorrow": {"useful": False},
            }
        }
    }
    return forecast, bt


def test_payload_energy_diff_and_changed_hours() -> None:
    forecast, bt = _issued(prev=30.0)
    forecast.loc[forecast["hour"] == 12, "prev_q50"] = 10.0
    payload = plants_morning.morning_payload(forecast, bt, [PLANT])
    assert payload["status"] == "ok" and payload["issue_date"] == "2026-01-10"
    today = payload["plants"][PLANT.id]["today"]
    assert today["energy_mwh"]["q50"] == pytest.approx(680.0)
    assert today["energy_mwh"]["q10"] == pytest.approx(630.0)  # 680 - 50
    assert today["energy_mwh"]["q90"] == pytest.approx(760.0)  # 680 + 80
    assert today["prev_energy_mwh"] == pytest.approx(490.0)
    assert today["diff_mwh"] == pytest.approx(190.0) and today[
        "diff_pct"
    ] == pytest.approx(38.8)
    assert today["top_changed_hours"][0] == {
        "hour": 12, "prev_mw": 10.0, "new_mw": 40.0, "diff_mw": 30.0
    }  # fmt: skip
    assert today["show"] and len(today["hourly"]) == 17
    assert "tomorrow" not in payload["plants"][PLANT.id]  # not issued in this frame


def test_payload_without_previous_emission_has_no_diff() -> None:
    forecast, bt = _issued(prev=None)
    today = plants_morning.morning_payload(forecast, bt, [PLANT])["plants"][PLANT.id][
        "today"
    ]
    assert today["diff_mwh"] is None and today["top_changed_hours"] == []


def test_payload_without_gain_is_sem_ganho_and_hidden() -> None:
    forecast, bt = _issued(prev=30.0, useful=False)
    payload = plants_morning.morning_payload(forecast, bt, [PLANT])
    assert payload["status"] == "sem_ganho"
    assert not payload["plants"][PLANT.id]["today"]["show"]
    assert (
        plants_morning.morning_payload(forecast.iloc[0:0], bt, [PLANT])["status"]
        == "no_morning"
    )
    assert (
        plants_morning.morning_payload(forecast, None, [PLANT])["status"]
        == "no_backtest"
    )


def test_payload_reports_the_energy_lost_to_a_stop() -> None:
    forecast, bt = _issued(prev=30.0, outage=43.05)
    today = plants_morning.morning_payload(forecast, bt, [PLANT])["plants"][PLANT.id][
        "today"
    ]
    assert today["outage_mwh_lost"] == pytest.approx(17 * 20.0)  # 40 -> 20 MW each hour
    assert today["energy_mwh"]["q90"] <= 17 * (PLANT.capacity_mw - 43.05)


# --------------------------------------------------------------------------- #
# Issue, end to end on synthetic data (no network)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def morning_trained(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Models + calibration seeds, fitted once per module (the slow part of every
    test); each test gets its own copy because some rewrite model files."""
    root = tmp_path_factory.mktemp("morning_trained")
    cache, models = root / "cache", root / "models"
    cache.mkdir()
    gen, nwp, oni = _gen(), _nwp(), _oni()
    for horizon in plants_morning.HORIZONS:
        frame, feats, _ = plants_morning.morning_frame(PLANT, gen, nwp, oni, horizon)
        train = frame[frame["target_time"] <= obs_cutoff(EVE)]
        model = D1QuantileModel(feats, params={"n_estimators": 10}).fit(train)
        meta = {"trained_through": str(obs_cutoff(EVE))}
        model.save(plants_morning.model_path(PLANT.id, horizon, models), meta=meta)
        seed = pd.concat([train, model.predict(train)], axis=1)
        seed[plants_morning.SEED_COLUMNS].to_parquet(
            plants_morning.seed_path(PLANT.id, horizon, cache)
        )
    return {"cache": cache, "models": models}


@pytest.fixture()
def workspace(
    morning_trained: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict:
    cache, models = tmp_path / "cache", tmp_path / "models"
    shutil.copytree(morning_trained["cache"], cache)
    shutil.copytree(morning_trained["models"], models)
    gen, nwp, oni = _gen(), _nwp(), _oni()
    gen.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / f"{PLANT.id}.parquet", index=False
    )
    calls = {"nwp": 0}
    extras_live: dict = {}  # model -> live frame, or an exception to raise

    def live(locs, issue, **kwargs):  # noqa: ANN001, ANN003, ANN202
        assert tuple(kwargs["lead_days"]) == (0, 1) and kwargs["versions"] == (1, 2)
        assert issue == MORNING
        model = kwargs.get("model")
        if model is not None:  # an extra NWP
            got = extras_live[model]
            if isinstance(got, Exception):
                raise got
            return got
        calls["nwp"] += 1
        return calls.get("nwp_frame", nwp)

    monkeypatch.setattr(plants_morning, "refresh_plant_cache", lambda *a, **k: None)
    monkeypatch.setattr(plants_morning, "fetch_oni", lambda **k: oni)
    monkeypatch.setattr(plants_morning, "live_nwp_for_issue", live)
    return {
        "calls": calls,
        "extras_live": extras_live,
        "gen": gen,
        "oni": oni,
        "nwp": nwp,
        "cache": cache,
        "out": tmp_path / "out",
        "outages": tmp_path / "outages.toml",
        "models": models,
        "kwargs": {
            "cache_dir": cache,
            "models_dir": models,
            "official_dir": tmp_path / "official",
            "week_dir": tmp_path / "week",
        },
    }


def _run(ws: dict, out: str = "out", **kw: object) -> pd.DataFrame:
    return plants_morning.run(
        DAY,
        [PLANT],
        ws["out"].parent / out,
        outages_path=ws["outages"],
        **ws["kwargs"],
        **kw,
    )


def test_issue_writes_today_from_07h_and_tomorrow(workspace: dict) -> None:
    got = _run(workspace)
    path = workspace["out"].parent / "out" / "morning_2026-01-10.parquet"
    assert path.exists()
    today, tomorrow = (got[got["horizon"] == h] for h in ("today", "tomorrow"))
    assert today["hour"].tolist() == list(range(7, 24))
    assert tomorrow["hour"].tolist() == list(range(24))
    assert (today["target_date"] == DAY).all()
    assert (tomorrow["target_date"] == DAY + pd.Timedelta(days=1)).all()
    assert today["target_time"].min() == pd.Timestamp(
        "2026-01-10 07:00", tz=FORTALEZA_TZ
    )
    assert tomorrow["target_time"].max() == pd.Timestamp(
        "2026-01-11 23:00", tz=FORTALEZA_TZ
    )
    assert not got[["q10", "q50", "q90"]].isna().any().any()
    assert (got["q10"] <= got["q50"]).all() and (got["q50"] <= got["q90"]).all()
    assert got["q90"].max() <= PLANT.capacity_mw
    assert set(got["nwp_version"]) <= {1, 2}
    assert (got["outage_mw"] == 0).all() and (
        got["available_mw"] == PLANT.capacity_mw
    ).all()


def test_issue_is_write_once(workspace: dict) -> None:
    first = _run(workspace)
    path = workspace["out"].parent / "out" / "morning_2026-01-10.parquet"
    stamp = path.stat().st_mtime_ns
    second = _run(workspace)
    assert workspace["calls"]["nwp"] == 1  # the second run never touched the network
    assert path.stat().st_mtime_ns == stamp
    pd.testing.assert_frame_equal(first, second)


def test_changing_data_after_0630_does_not_change_the_issue(workspace: dict) -> None:
    base = _run(workspace, "a")
    # ONS rows after D-2 23:00 appear later in the cache, and a run that only
    # exists after 06:30 shows up in the NWP: the morning must not see either.
    cache = workspace["cache"] / f"{PLANT.id}.parquet"
    series = pd.read_parquet(cache)
    series.loc[series["timestamp"] > obs_cutoff(EVE), "generation_mw"] = 1e6
    series.to_parquet(cache, index=False)
    nwp = workspace["nwp"].copy()
    for variable in NWP_VARIABLES:
        late = run_available_at(nwp["timestamp"], 1) > MORNING
        nwp.loc[late, nwp_column(variable, 1)] = 1e6
    workspace["calls"]["nwp_frame"] = nwp
    again = _run(workspace, "b")
    cols = [c for c in base.columns if c != "issued_at"]
    pd.testing.assert_frame_equal(base[cols], again[cols])


def test_scheduled_stop_hits_only_its_hours_and_leaves_the_rest_identical(
    workspace: dict,
) -> None:
    free = _run(workspace, "free")
    workspace["outages"].write_text(
        '[[parada]]\nusina = "eol_y"\ninicio = 2026-01-10 12:00:00\n'
        'fim = 2026-01-10 14:00:00\nmw = 43.05\ntipo = "programada"\n'
    )
    stopped = _run(workspace, "stop")
    assert (stopped["raw_q50"] == free["q50"]).all()  # the model is untouched
    hit = stopped["outage_mw"] > 0
    assert set(stopped.loc[hit, "hour"]) == {12, 13}
    assert (stopped.loc[hit, "horizon"] == "today").all()
    np.testing.assert_allclose(stopped.loc[hit, "q50"], free.loc[hit, "q50"] / 2)
    assert (stopped.loc[hit, "q90"] <= PLANT.capacity_mw / 2 + 1e-9).all()
    for col in ("q10", "q50", "q90"):
        np.testing.assert_array_equal(stopped.loc[~hit, col], free.loc[~hit, col])


def test_morning_history_skips_hours_with_a_stop(workspace: dict) -> None:
    workspace["outages"].write_text(
        '[[parada]]\nusina = "eol_y"\ninicio = 2026-01-10 12:00:00\n'
        'fim = 2026-01-10 14:00:00\nmw = 43.05\ntipo = "forcada"\n'
    )
    _run(workspace)
    log = workspace["out"].parent / "out"
    nxt = DAY + pd.Timedelta(days=1)
    hist = plants_morning._history(PLANT, "today", nxt, workspace["cache"], log)
    day = hist[hist["issue_date"] == EVE]  # D's log, on the eve's clock
    assert set(day["hour"]) == set(range(7, 24)) - {12, 13}


def test_issue_refuses_when_ons_is_stale(workspace: dict) -> None:
    cache = workspace["cache"] / f"{PLANT.id}.parquet"
    series = pd.read_parquet(cache)
    series[series["timestamp"] <= obs_cutoff(EVE) - pd.Timedelta(days=1)].to_parquet(
        cache, index=False
    )
    with pytest.raises(SystemExit, match="retry later"):
        _run(workspace)
    assert not (workspace["out"].parent / "out").exists()


def test_a_late_cron_after_the_window_is_a_no_op_when_the_morning_is_issued(
    monkeypatch, tmp_path
) -> None:  # noqa: ANN001
    # GitHub cron can fire hours late; the morning already issued at 06:30 is success.
    late = pd.Timestamp("2026-10-15 12:18", tz=FORTALEZA_TZ)
    monkeypatch.setattr(plants_morning, "_now", lambda: late)
    monkeypatch.setattr(plants_morning, "MORNING_DIR", tmp_path)
    monkeypatch.setattr(plants_morning, "run", lambda *a, **k: pytest.fail("re-issued"))
    plants_morning.morning_path(pd.Timestamp("2026-10-15"), tmp_path).touch()
    assert plants_morning.main(["--stage", "issue"]) == 0


def test_a_late_cron_with_no_morning_issued_still_fails(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    late = pd.Timestamp("2026-10-15 12:18", tz=FORTALEZA_TZ)
    monkeypatch.setattr(plants_morning, "_now", lambda: late)
    monkeypatch.setattr(plants_morning, "MORNING_DIR", tmp_path)
    with pytest.raises(SystemExit, match="window is over"):
        plants_morning.main(["--stage", "issue"])


def test_replay_never_writes_into_the_log_directory() -> None:
    with pytest.raises(SystemExit):
        plants_morning.main(
            [
                "--stage",
                "issue",
                "--date",
                "2026-01-10",
                "--out",
                str(plants_morning.MORNING_DIR),
            ]
        )


# --------------------------------------------------------------------------- #
# Multi-NWP horizons (GFS + IFS + ICON where the experiment promoted them)
# --------------------------------------------------------------------------- #

IFS, ICON = "ecmwf_ifs025", "icon_global"
EXTRAS = {IFS: _nwp(2), ICON: _nwp(3)}


@pytest.fixture(scope="module")
def multi_models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """ "today" on GFS+IFS+ICON (twin ``_m0_gfs``): the two files ``multi`` adds to the
    models of ``workspace``, fitted once per module."""
    models = tmp_path_factory.mktemp("multi_models")
    gen, oni = _gen(), _oni()
    meta = {"trained_through": str(obs_cutoff(EVE))}
    frame, feats, _ = plants_morning.morning_frame(
        PLANT, gen, _nwp(), oni, "today", extra_nwp=EXTRAS
    )
    train = frame[frame["target_time"] <= obs_cutoff(EVE)]
    D1QuantileModel(feats, params={"n_estimators": 10}).fit(train).save(
        plants_morning.model_path(PLANT.id, "today", models),
        meta={**meta, "nwp_extra": [IFS, ICON]},
    )
    base, bfeats, _ = plants_morning.morning_frame(PLANT, gen, _nwp(), oni, "today")
    D1QuantileModel(bfeats, params={"n_estimators": 10}).fit(
        base[base["target_time"] <= obs_cutoff(EVE)]
    ).save(
        plants_morning.model_path(PLANT.id, "today", models, fallback=True),
        meta={**meta, "nwp_extra": []},
    )
    return models


@pytest.fixture()
def multi(workspace: dict, multi_models: Path) -> dict:
    """``workspace`` with "today" on GFS+IFS+ICON (twin ``_m0_gfs``), "tomorrow" GFS."""
    shutil.copytree(multi_models, workspace["models"], dirs_exist_ok=True)
    workspace["extras_live"].update(EXTRAS)
    return workspace


def _sha(ws: dict, horizon: str, *, fallback: bool = False) -> str:
    path = plants_morning.model_path(PLANT.id, horizon, ws["models"], fallback=fallback)
    return D1QuantileModel.load(path).meta["sha256"]


def _shas(got: pd.DataFrame) -> dict[str, str]:
    return got.groupby("horizon")["model_sha256"].first().to_dict()


def test_multi_nwp_horizon_issues_with_the_primary_and_keeps_the_schema(
    multi: dict, workspace: dict
) -> None:
    got = _run(multi)
    shas = _shas(got)
    assert shas["today"] == _sha(multi, "today")
    assert shas["tomorrow"] == _sha(multi, "tomorrow")  # GFS only
    assert not got[["q10", "q50", "q90"]].isna().any().any()


@pytest.mark.parametrize("failed", [[IFS], [ICON], [IFS, ICON]])
def test_a_failed_extra_nwp_falls_back_only_that_horizon_with_a_warning(
    multi: dict, failed: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    from data.exceptions import SourceError

    for model in failed:
        multi["extras_live"][model] = SourceError("down")
    with caplog.at_level("WARNING"):
        got = _run(multi)
    shas = _shas(got)
    assert shas["today"] == _sha(multi, "today", fallback=True)
    assert shas["tomorrow"] == _sha(multi, "tomorrow")
    assert "GFS-only fallback" in caplog.text and "today" in caplog.text


def test_a_live_gap_in_an_extra_nwp_falls_back_instead_of_refusing(
    multi: dict, caplog: pytest.LogCaptureFixture
) -> None:
    gappy = EXTRAS[IFS].copy()
    noon = pd.Timestamp("2026-01-10 12:00", tz=FORTALEZA_TZ)
    for version in (1, 2):
        gappy.loc[
            gappy["timestamp"] == noon, nwp_column("wind_speed_100m", version)
        ] = np.nan
    multi["extras_live"][IFS] = gappy
    with caplog.at_level("WARNING"):
        got = _run(multi)
    assert _shas(got)["today"] == _sha(multi, "today", fallback=True)
    assert "live NWP gaps" in caplog.text


def test_no_fallback_artifact_means_no_morning_issue(multi: dict) -> None:
    multi["extras_live"][ICON] = ValueError("schema")
    plants_morning.model_path(
        PLANT.id, "today", multi["models"], fallback=True
    ).unlink()
    with pytest.raises(RuntimeError, match="no GFS-only fallback"):
        _run(multi)
    assert not multi["out"].exists()


def test_a_gfs_only_morning_never_asks_for_extra_nwp(workspace: dict) -> None:
    got = _run(workspace)  # the live stub raises KeyError for any extra model
    assert len(got) > 0


def test_morning_extras_follow_the_variants_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import operational_d1

    path = tmp_path / "v.json"
    path.write_text(json.dumps({"morning": {PLANT.id: {"today": [IFS, ICON]}}}))
    monkeypatch.setattr(operational_d1, "NWP_VARIANTS_JSON", path)
    assert plants_morning.morning_extras(PLANT.id, "today") == (IFS, ICON)
    assert plants_morning.morning_extras(PLANT.id, "tomorrow") == ()
    assert plants_morning.morning_extras("new_plant", "today") == ()


def test_morning_frame_with_extras_adds_their_columns_and_drops_holes() -> None:
    gen, oni = _gen(), _oni()
    base, feats_g, _ = plants_morning.morning_frame(PLANT, gen, _nwp(), oni, "tomorrow")
    frame, feats, dropped = plants_morning.morning_frame(
        PLANT, gen, _nwp(), oni, "tomorrow", extra_nwp=EXTRAS
    )
    assert dropped == 0 and len(frame) == len(base)
    assert len(feats) == len(feats_g) + 10  # two models x 5 columns
    hole = EXTRAS[IFS].copy()
    day5 = hole["timestamp"].dt.day == 5
    hole.loc[(hole["timestamp"].dt.hour == 15) & day5, nwp_column("cloud_cover", 1)] = (
        np.nan
    )
    hole.loc[(hole["timestamp"].dt.hour == 15) & day5, nwp_column("cloud_cover", 2)] = (
        np.nan
    )
    frame, _, dropped = plants_morning.morning_frame(
        PLANT, gen, _nwp(), oni, "tomorrow", extra_nwp={IFS: hole, ICON: EXTRAS[ICON]}
    )
    assert dropped > 0 and frame.filter(like="nwp_ifs_").notna().all().all()
    hole.loc[hole["timestamp"].dt.hour < 12, nwp_column("cloud_cover", 1)] = np.nan
    hole.loc[hole["timestamp"].dt.hour < 12, nwp_column("cloud_cover", 2)] = np.nan
    with pytest.raises(RuntimeError, match="archive gaps"):
        plants_morning.morning_frame(
            PLANT,
            gen,
            _nwp(),
            oni,
            "tomorrow",
            extra_nwp={IFS: hole, ICON: EXTRAS[ICON]},
        )


def test_stage_refit_writes_a_twin_only_for_the_multi_nwp_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import operational_d1

    path = tmp_path / "v.json"
    path.write_text(json.dumps({"morning": {PLANT.id: {"today": [IFS, ICON]}}}))
    monkeypatch.setattr(operational_d1, "NWP_VARIANTS_JSON", path)
    monkeypatch.setattr(plants_morning, "d1_nwp", lambda s, p: _nwp())
    monkeypatch.setattr(
        plants_morning,
        "d1_nwp_extra",
        lambda s, p, models: {m: EXTRAS[m] for m in models},
    )
    monkeypatch.setattr(plants_morning, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(plants_morning, "load_plant_series", lambda p: _gen())
    monkeypatch.setattr(
        plants_morning,
        "fit_month_model",
        lambda frame, feats, start, month: D1QuantileModel(
            feats, params={"n_estimators": 5}
        ).fit(frame[frame["target_time"] <= obs_cutoff(month)]),
    )
    models = tmp_path / "models"
    plants_morning.stage_refit(
        None,
        [PLANT],
        month=pd.Timestamp("2026-01-01"),
        models_dir=models,
        archive_dir=tmp_path / "archive",
    )
    today = D1QuantileModel.load(plants_morning.model_path(PLANT.id, "today", models))
    twin = D1QuantileModel.load(
        plants_morning.model_path(PLANT.id, "today", models, fallback=True)
    )
    tomorrow = D1QuantileModel.load(
        plants_morning.model_path(PLANT.id, "tomorrow", models)
    )
    assert today.meta["nwp_extra"] == [IFS, ICON] and twin.meta["nwp_extra"] == []
    assert tomorrow.meta["nwp_extra"] == []
    assert not plants_morning.model_path(
        PLANT.id, "tomorrow", models, fallback=True
    ).exists()
    assert len(list((tmp_path / "archive").glob("*.json.gz"))) == 3
    assert len(list((tmp_path / "cards").glob("*.md"))) == 3  # a card per save


def test_a_live_gap_in_one_plant_skips_it_and_issues_the_rest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    other = Plant(**{**PLANT.model_dump(), "id": "eol_z", "name": "eol_z"})

    def issue(plant: Plant) -> pd.DataFrame:
        if plant.id == PLANT.id:
            raise plants_morning.LiveGapError(f"{plant.id} today: live NWP has gaps")
        return pd.DataFrame({"plant_id": [plant.id]})

    with caplog.at_level("WARNING"):
        got = plants_morning.issue_each([PLANT, other], issue)
    assert got["plant_id"].tolist() == ["eol_z"]
    assert "eol_y today: live NWP has gaps" in caplog.text
    with pytest.raises(RuntimeError, match="no plant could be issued"):
        plants_morning.issue_each([PLANT], issue)


def _holes(ws: dict, *days: str) -> None:
    """Both GFS versions empty at noon of each day: no run to fall back on."""
    nwp = ws["nwp"].copy()
    for day in days:
        noon = pd.Timestamp(f"{day} 12:00", tz=FORTALEZA_TZ)
        for version in (1, 2):
            nwp.loc[
                nwp["timestamp"] == noon, nwp_column("wind_speed_100m", version)
            ] = np.nan
    ws["calls"]["nwp_frame"] = nwp


def test_a_live_gap_in_one_horizon_issues_the_other(
    workspace: dict, caplog: pytest.LogCaptureFixture
) -> None:
    _holes(workspace, "2026-01-11")  # tomorrow only
    with caplog.at_level("WARNING"):
        got = _run(workspace)
    assert set(got["horizon"]) == {"today"}
    assert "eol_y tomorrow: live NWP has gaps" in caplog.text


def test_a_live_gfs_gap_in_every_horizon_is_a_live_gap_error(workspace: dict) -> None:
    _holes(workspace, "2026-01-10", "2026-01-11")
    with pytest.raises(plants_morning.LiveGapError, match="no plant could be issued"):
        _run(workspace)
    assert not (workspace["out"] / "morning_2026-01-10.parquet").exists()


def test_morning_frame_refuses_a_truncated_fresh_run_the_fallback_would_hide(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """v1 gone for the morning hours but v2 whole: no NaN survives, yet training on
    it silently becomes a v2 model. Training refuses; a live issue only warns."""
    gen, oni = _gen(), _oni()
    nwp = _nwp()
    nwp.loc[nwp["timestamp"].dt.hour < 12, nwp_column("cloud_cover", 1)] = np.nan
    with pytest.raises(RuntimeError, match="older run"):
        plants_morning.morning_frame(PLANT, gen, nwp, oni, "tomorrow")
    with caplog.at_level("WARNING"):
        frame, _, dropped = _morning("tomorrow", nwp=nwp)
    assert dropped == 0 and frame["older_run_used"].any()
    assert "older NWP run" in caplog.text


def test_a_new_plant_without_morning_artifacts_is_skipped_and_the_rest_issued(
    workspace: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    new = PLANT.model_copy(update={"id": "nova"})
    got = plants_morning.run(
        DAY,
        [PLANT, new],
        workspace["out"].parent / "out",
        outages_path=workspace["outages"],
        **workspace["kwargs"],
    )
    assert set(got["plant_id"]) == {PLANT.id} and set(got["horizon"]) == {
        "today",
        "tomorrow",
    }
    out = capsys.readouterr().out
    assert "::warning::" in out and "nova" in out and PLANT.id not in out
    assert "plants_morning.py --stage evaluate" in out


def test_a_plant_with_models_but_no_seed_is_skipped_too(
    workspace: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    new = PLANT.model_copy(update={"id": "nova"})
    for horizon in plants_morning.HORIZONS:
        src = plants_morning.model_path(PLANT.id, horizon, workspace["models"])
        shutil.copy(
            src, plants_morning.model_path("nova", horizon, workspace["models"])
        )
    got = plants_morning.run(
        DAY,
        [PLANT, new],
        workspace["out"].parent / "out",
        outages_path=workspace["outages"],
        **workspace["kwargs"],
    )
    assert set(got["plant_id"]) == {PLANT.id}
    assert "seed" in capsys.readouterr().out


def test_no_plant_ready_is_a_refusal_not_an_empty_log(workspace: dict) -> None:
    new = PLANT.model_copy(update={"id": "nova"})
    with pytest.raises(SystemExit, match="nova"):
        plants_morning.run(
            DAY,
            [new],
            workspace["out"].parent / "out",
            outages_path=workspace["outages"],
            **workspace["kwargs"],
        )
    assert not (workspace["out"].parent / "out").exists()


# --------------------------------------------------------------------------- #
# evaluate --plant: only that plant changes in the backtest and in the report
# --------------------------------------------------------------------------- #

OTHER = Plant(
    id="sol_x", name="sol_x", tech="sol", uf="PE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-7.88, lon=-38.70, capacity_mw=100.0, ons_names=["SOL_X"],
)  # fmt: skip


def _block(gain: float) -> dict:
    return {
        "n_days": 600, "n_hours": 9000, "rmse_mw": 10.0, "rmse_prev_mw": 10.5,
        "gain": gain, "gain_ci": [gain - 0.01, gain + 0.01],
        "gain_ci_week": [gain - 0.02, gain + 0.02], "skill_persist": 0.3,
        "skill_persist_ci": [0.2, 0.4], "skill_persist_prev": 0.28, "cover": 0.8,
        "useful": gain > 0.05, "nwp": "GFS", "band_mwh": [-100.0, 120.0],
        "from": "2025-01-02", "to": "2026-10-13",
    }  # fmt: skip


def _results(gain: float) -> dict:
    return {"today": _block(gain), "tomorrow": _block(gain / 2)}


@pytest.fixture
def evaluate_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """``stage_evaluate`` without network or models; gains come from ``ws['gain']``."""
    ws = {"gain": {PLANT.id: 0.1, OTHER.id: 0.0}, "dir": tmp_path}
    monkeypatch.setattr(plants_morning, "BACKTEST_JSON", tmp_path / "b.json")
    monkeypatch.setattr(plants_morning, "MORNING_DOC", tmp_path / "m.md")
    for name in ("d1_nwp", "week_nwp", "d1_nwp_extra", "week_nwp_extra"):
        monkeypatch.setattr(plants_morning, name, lambda *a, **k: {})
    monkeypatch.setattr(plants_morning, "week_needed", lambda plants: ())
    monkeypatch.setattr(plants_morning, "fetch_oni", lambda **k: None)
    monkeypatch.setattr(
        plants_morning,
        "evaluate_plant",
        lambda s, plant, *a, **k: _results(ws["gain"][plant.id]),
    )
    return ws


def _files(ws: dict) -> tuple[str, str]:
    return (
        plants_morning.BACKTEST_JSON.read_text(),
        plants_morning.MORNING_DOC.read_text(),
    )


def test_evaluate_one_plant_equals_a_full_run_with_the_same_numbers(
    evaluate_ws: dict,
) -> None:
    both = [PLANT, OTHER]
    plants_morning.stage_evaluate(None, both)
    old_json, old_doc = _files(evaluate_ws)
    evaluate_ws["gain"][PLANT.id] = 0.2  # only this plant is recomputed
    plants_morning.stage_evaluate(None, [PLANT], catalog=both)
    got_json, got_doc = _files(evaluate_ws)
    assert got_json != old_json and got_doc != old_doc
    old, got = json.loads(old_json), json.loads(got_json)
    assert got["plants"][PLANT.id] == _results(0.2)
    assert json.dumps(got["plants"][OTHER.id]) == json.dumps(old["plants"][OTHER.id])
    plants_morning.stage_evaluate(None, both)  # the full run, same numbers
    assert _files(evaluate_ws) == (got_json, got_doc)


def test_evaluate_without_catalog_keeps_only_the_given_plants(
    evaluate_ws: dict,
) -> None:
    plants_morning.stage_evaluate(None, [PLANT, OTHER])
    plants_morning.stage_evaluate(None, [PLANT])
    got = json.loads(plants_morning.BACKTEST_JSON.read_text())
    assert list(got["plants"]) == [PLANT.id]


@pytest.mark.parametrize("field", ["schema_version", "criterion", "first_hour"])
def test_evaluate_one_plant_refuses_another_version_or_criterion(
    evaluate_ws: dict, field: str
) -> None:
    both = [PLANT, OTHER]
    plants_morning.stage_evaluate(None, both)
    path = plants_morning.BACKTEST_JSON
    payload = json.loads(path.read_text())
    payload[field] = "other"
    path.write_text(json.dumps(payload, indent=1) + "\n")
    before = path.read_text()
    with pytest.raises(SystemExit, match="without --plant"):
        plants_morning.stage_evaluate(None, [PLANT], catalog=both)
    assert path.read_text() == before


def test_payload_diffs_are_the_difference_of_the_published_numbers() -> None:
    # Oracle by hand: the site prints 17,2 -> 20,4 MW and 657,2 -> 660,4 MWh, so the
    # change it prints next to them must be +3,2 (not the raw 20,44 - 17,16 = 3,28,
    # printed +3,3, which read as a wrong subtraction on 29/10).
    forecast, bt = _issued(prev=40.0)
    noon = forecast["hour"] == 12
    forecast.loc[noon, "q50"] = 20.44
    forecast.loc[noon, "prev_q50"] = 17.16
    today = plants_morning.morning_payload(forecast, bt, [PLANT])["plants"][PLANT.id][
        "today"
    ]
    assert today["energy_mwh"]["q50"] == pytest.approx(660.4)
    assert today["prev_energy_mwh"] == pytest.approx(657.2)
    assert today["diff_mwh"] == pytest.approx(3.2)
    assert today["diff_pct"] == pytest.approx(0.5)  # 3,2 / 657,2
    assert today["top_changed_hours"][0] == {
        "hour": 12, "prev_mw": 17.2, "new_mw": 20.4, "diff_mw": 3.2
    }  # fmt: skip
