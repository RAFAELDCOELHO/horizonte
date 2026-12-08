"""Per-plant D+1: point-in-time gate, backtest frame, daily emission (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import forecast_plants
import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import (
    NWP_FEATURE_PREFIX,
    LeakageError,
    issue_time,
    obs_cutoff,
)
from data.outages import OutageError
from data.plants import Plant
from data.sources.open_meteo import NWP_VARIABLES, nwp_column
from evaluation.promotion import missing_card_labels
from models.d1 import D1QuantileModel


def _plant(pid: str, tech: str, uf: str, lat: float, lon: float, mw: float) -> Plant:
    return Plant(
        id=pid, name=pid, tech=tech, uf=uf, portfolio="atual", owner_now="x",
        submarket="NE", lat=lat, lon=lon, capacity_mw=mw, ons_names=[pid.upper()],
    )  # fmt: skip


# Synthetic on purpose: both techs stay covered whatever config/plants.toml holds.
PLANTS = [
    _plant("sol_x", "sol", "PE", -7.88, -38.70, 100.0),
    _plant("eol_y", "eol", "CE", -3.89, -41.03, 86.1),
]
DAY = pd.Timestamp("2026-01-10")
HOURS = pd.date_range(
    pd.Timestamp("2025-04-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)


def _gen(plant: Plant) -> pd.Series:
    hour = HOURS.hour.to_numpy()
    shape = np.where(hour >= 6, np.sin(np.pi * (hour - 6) / 12).clip(0), 0.0)
    noise = np.random.default_rng(0).uniform(0.9, 1.1, len(HOURS))
    values = plant.capacity_mw * 0.8 * (shape if plant.tech == "sol" else 0.5) * noise
    return pd.Series(values, index=HOURS)


EXTRA = plants_d1.EXTRA_NWP_MODELS


def _nwp(plant: Plant, seed: int = 1) -> pd.DataFrame:
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=3), freq="1h"
    )
    frame = pd.DataFrame({"timestamp": valid, "location_id": plant.id})
    rng = np.random.default_rng(seed)
    for variable in NWP_VARIABLES:
        for version in (1, 2):
            frame[nwp_column(variable, version)] = rng.uniform(0, 10, len(valid))
    return frame


def _oni() -> pd.Series:
    months = pd.date_range("2023-01-31", "2026-01-31", freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


def _frame(
    plant: Plant, gen: pd.Series | None = None, days: pd.DatetimeIndex | None = None
):
    return plants_d1.plant_frame(
        plant,
        _gen(plant) if gen is None else gen,
        _nwp(plant),
        _oni(),
        issue_dates=pd.DatetimeIndex([DAY]) if days is None else days,
    )


# --------------------------------------------------------------------------- #
# Point-in-time (requirement: no per-plant feature may use data > D-1 23:00)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("plant", PLANTS, ids=lambda p: p.id)
def test_no_plant_feature_uses_data_after_the_cutoff(
    plant: Plant, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = {}
    real = plants_d1.assert_point_in_time

    def spy(frame: pd.DataFrame, prov: pd.DataFrame) -> None:
        seen["prov"], seen["frame"] = prov, frame
        real(frame, prov)

    monkeypatch.setattr(plants_d1, "assert_point_in_time", spy)
    _frame(plant)
    prov, frame = seen["prov"], seen["frame"]
    assert len(prov.columns) > 10
    for column in prov.columns:
        bound = (
            issue_time(DAY)
            if column.startswith(NWP_FEATURE_PREFIX)
            else obs_cutoff(DAY)
        )
        assert (prov[column] <= bound).all(), f"{plant.id}.{column} leaks past {bound}"
    assert {f"{NWP_FEATURE_PREFIX}wind_speed_100m_{plant.id}"} <= set(frame.columns)


@pytest.mark.parametrize("plant", PLANTS, ids=lambda p: p.id)
def test_features_do_not_move_when_future_observations_change(plant: Plant) -> None:
    gen = _gen(plant)
    poisoned = gen.copy()
    # Extra hours after the cutoff, wildly different: a feature reading them moves.
    future = pd.date_range(
        obs_cutoff(DAY) + pd.Timedelta(hours=1), periods=72, freq="1h"
    )
    poisoned = pd.concat([poisoned, pd.Series(1e6, index=future)])
    clean, _ = _frame(plant, gen)
    dirty, _ = _frame(plant, poisoned)
    cols = [c for c in clean.columns if c != "y"]
    pd.testing.assert_frame_equal(clean[cols], dirty[cols])


def test_gate_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    real = plants_d1.build_d1_frame

    def leaky(*args, **kwargs):  # noqa: ANN002, ANN003
        frame, prov = real(*args, **kwargs)
        prov["last_obs"] = obs_cutoff(DAY) + pd.Timedelta(hours=1)
        return frame, prov

    monkeypatch.setattr(plants_d1, "build_d1_frame", leaky)
    with pytest.raises(LeakageError, match="last_obs"):
        _frame(PLANTS[0])


def test_plant_frame_uses_the_plants_own_clearsky_and_nwp() -> None:
    a, b = PLANTS[0], PLANTS[-1]
    fa, _ = _frame(a)
    fb, _ = _frame(b)
    assert f"{NWP_FEATURE_PREFIX}wind_speed_100m_{a.id}" in fa.columns
    assert f"{NWP_FEATURE_PREFIX}wind_speed_100m_{b.id}" not in fa.columns
    if (a.lat, a.lon) != (b.lat, b.lon):
        assert not np.allclose(fa["clearsky_ghi"], fb["clearsky_ghi"])


# --------------------------------------------------------------------------- #
# Daily emission, end to end on synthetic data (no network)
# --------------------------------------------------------------------------- #


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    cache, models = tmp_path / "cache", tmp_path / "models"
    cache.mkdir()
    plant = PLANTS[0]
    gen = _gen(plant)
    gen.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / f"{plant.id}.parquet", index=False
    )
    frame, feats = plants_d1.plant_frame(plant, gen, _nwp(plant), _oni())
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {"trained_through": str(obs_cutoff(DAY)), "plant_id": plant.id}
    model.save(models / f"{plant.id}.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]].to_parquet(
        cache / f"calib_seed_{plant.id}.parquet"
    )
    monkeypatch.setattr(forecast_plants, "refresh_plant_cache", lambda *a, **k: None)
    monkeypatch.setattr(forecast_plants, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(
        forecast_plants, "live_nwp_for_issue", lambda locs, issue: _nwp(plant)
    )
    return {
        "plant": plant,
        "kwargs": {
            "cache_dir": cache,
            "models_dir": models,
            "history_dir": tmp_path / "log",
        },
        "out": tmp_path / "out",
        "models": models,
        "model": model,
        "feats": feats,
    }


def test_run_issues_once_and_passes_the_gate(workspace: dict) -> None:
    plant, out = workspace["plant"], workspace["out"]
    first = forecast_plants.run(DAY, [plant], out, **workspace["kwargs"])
    path = out / "D+1_2026-01-10.parquet"
    assert path.exists()
    assert len(first) == 24 and set(first["plant_id"]) == {plant.id}
    assert first["target_time"].min() == pd.Timestamp("2026-01-11", tz=FORTALEZA_TZ)
    assert first["target_time"].max() == pd.Timestamp(
        "2026-01-11 23:00", tz=FORTALEZA_TZ
    )
    assert (first["q10"] <= first["q50"]).all() and (first["q50"] <= first["q90"]).all()
    assert first["q90"].max() <= plant.capacity_mw and first["q10"].min() >= 0
    stamp = path.stat().st_mtime_ns
    again = forecast_plants.run(DAY, [plant], out, **workspace["kwargs"])
    assert path.stat().st_mtime_ns == stamp  # idempotent: no rewrite
    assert again["issued_at"].iloc[0] == first["issued_at"].iloc[0]


def test_run_refuses_to_replay_with_a_model_trained_after_the_cutoff(
    workspace: dict,
) -> None:
    plant = workspace["plant"]
    workspace["model"].save(
        workspace["models"] / f"{plant.id}.json.gz",
        meta={"trained_through": str(obs_cutoff(DAY + pd.Timedelta(days=30)))},
    )
    with pytest.raises(RuntimeError, match="trained"):
        forecast_plants.run(DAY, [plant], workspace["out"], **workspace["kwargs"])


def test_run_waits_when_ons_has_not_published_the_cutoff_hour(workspace: dict) -> None:
    plant = workspace["plant"]
    late = DAY + pd.Timedelta(days=3)  # cache ends 2026-01-09 23:00
    with pytest.raises(SystemExit, match="retry"):
        forecast_plants.run(late, [plant], workspace["out"], **workspace["kwargs"])
    assert (
        not list(workspace["out"].glob("*.parquet"))
        if workspace["out"].exists()
        else True
    )


def test_backtest_summary_feeds_the_site() -> None:
    import plants_d1

    results = {
        "p1": {
            "n_days": 649,
            "range": (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-10")),
            "rows": {
                "model_b": {
                    "skill": 0.27,
                    "skill_ci": (0.24, 0.31),
                    "cover": 0.80,
                    "crpss": 0.46,
                }
            },
        }
    }
    assert plants_d1.backtest_summary(results) == {
        "plants": {
            "p1": {
                "n_days": 649,
                "from": "2025-01-01",
                "to": "2026-10-10",
                "skill": 0.27,
                "skill_ci": [0.24, 0.31],
                "coverage": 0.80,
                "crpss": 0.46,
            }
        }
    }


# --------------------------------------------------------------------------- #
# Emission guards: model age, non-finite intervals, sha archive
# --------------------------------------------------------------------------- #


def _resave(workspace: dict, trained_through: pd.Timestamp) -> None:
    plant = workspace["plant"]
    workspace["model"].save(
        workspace["models"] / f"{plant.id}.json.gz",
        meta={"trained_through": str(trained_through), "plant_id": plant.id},
    )


def test_run_refuses_a_model_whose_refit_was_missed_for_over_a_month(
    workspace: dict,
) -> None:
    # January issue expects trained_through Dec-31; Nov-30 only warns, older refuses.
    _resave(workspace, obs_cutoff(pd.Timestamp("2025-12-01")) - pd.Timedelta("1D"))
    with pytest.raises(RuntimeError, match="refit"):
        forecast_plants.run(
            DAY, [workspace["plant"]], workspace["out"], **workspace["kwargs"]
        )
    assert not list(workspace["out"].glob("*.parquet"))


def test_run_warns_when_the_model_is_one_refit_behind(
    workspace: dict, caplog: pytest.LogCaptureFixture
) -> None:
    _resave(workspace, obs_cutoff(pd.Timestamp("2025-12-01")))
    with caplog.at_level("WARNING"):
        out = forecast_plants.run(
            DAY, [workspace["plant"]], workspace["out"], **workspace["kwargs"]
        )
    assert len(out) == 24
    assert "refit" in caplog.text and "2025-11-30" in caplog.text


def test_run_is_silent_for_a_model_from_the_expected_month(
    workspace: dict, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        forecast_plants.run(
            DAY, [workspace["plant"]], workspace["out"], **workspace["kwargs"]
        )
    assert "refit" not in caplog.text


def test_infinite_interval_is_clipped_and_nan_is_refused(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, out = workspace["plant"], workspace["out"]

    class Bounds:
        def __init__(self, lo: float, hi: float) -> None:
            self.lo, self.hi = lo, hi

        def update(self, rows: pd.DataFrame) -> None:
            pass

        def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            return np.full(len(rows), self.lo), np.full(len(rows), self.hi)

    monkeypatch.setattr(
        forecast_plants, "make_calibrator", lambda m: Bounds(0.0, np.inf)
    )
    issued = forecast_plants.run(DAY, [plant], out, **workspace["kwargs"])
    assert np.isfinite(issued[["q10", "q50", "q90"]]).all().all()
    assert (issued["q90"] == plant.capacity_mw).all()

    monkeypatch.setattr(
        forecast_plants, "make_calibrator", lambda m: Bounds(np.nan, np.nan)
    )
    with pytest.raises(RuntimeError, match="non-finite"):
        forecast_plants.run(DAY, [plant], out / "other", **workspace["kwargs"])


def test_stage_refit_archives_an_immutable_copy_named_by_sha(
    workspace: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plant = workspace["plant"]
    monkeypatch.setattr(plants_d1, "stage_nwp", lambda s, p: _nwp(plant))
    monkeypatch.setattr(
        plants_d1,
        "stage_nwp_extra",
        lambda s, p: {m: _nwp(plant, i + 2) for i, m in enumerate(EXTRA)},
    )
    monkeypatch.setattr(plants_d1, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(plants_d1, "load_plant_series", lambda p: _gen(p))

    def quick_fit(frame, feats, start, month):  # noqa: ANN001, ANN202
        train = frame[frame["target_time"] <= obs_cutoff(month)]
        return D1QuantileModel(feats, params={"n_estimators": 5}).fit(train)

    monkeypatch.setattr(plants_d1, "fit_month_model", quick_fit)
    archive = tmp_path / "archive"
    plants_d1.stage_refit(
        None,
        [plant],
        month=pd.Timestamp("2026-01-01"),
        models_dir=workspace["models"],
        archive_dir=archive,
    )
    live = workspace["models"] / f"{plant.id}.json.gz"
    sha = D1QuantileModel.load(live).meta["sha256"]
    copy = archive / f"{plant.id}_{sha[:12]}.json.gz"
    assert copy.read_bytes() == live.read_bytes()
    assert D1QuantileModel.load(copy).meta["sha256"] == sha
    # the GFS-only twin is refit and archived too
    twin = workspace["models"] / f"{plant.id}_gfs.json.gz"
    twin_sha = D1QuantileModel.load(twin).meta["sha256"]
    assert (archive / f"{plant.id}_gfs_{twin_sha[:12]}.json.gz").read_bytes() == (
        twin.read_bytes()
    )
    cards = tmp_path / "cards"  # next to the archive: a complete card per artifact
    for name, digest in ((plant.id, sha), (f"{plant.id}_gfs", twin_sha)):
        card = cards / f"{name}_{digest[:12]}.md"
        assert missing_card_labels(card.read_text()) == []


def test_stage_refit_writes_a_multi_nwp_primary_and_a_gfs_only_twin(
    workspace: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plant = workspace["plant"]
    monkeypatch.setattr(plants_d1, "stage_nwp", lambda s, p: _nwp(plant))
    monkeypatch.setattr(
        plants_d1,
        "stage_nwp_extra",
        lambda s, p: {m: _nwp(plant, i + 2) for i, m in enumerate(EXTRA)},
    )
    monkeypatch.setattr(plants_d1, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(plants_d1, "load_plant_series", lambda p: _gen(p))
    monkeypatch.setattr(
        plants_d1,
        "fit_month_model",
        lambda frame, feats, start, month: D1QuantileModel(
            feats, params={"n_estimators": 5}
        ).fit(frame[frame["target_time"] <= obs_cutoff(month)]),
    )
    plants_d1.stage_refit(
        None,
        [plant],
        month=pd.Timestamp("2026-01-01"),
        models_dir=workspace["models"],
        archive_dir=tmp_path / "archive",
    )
    primary = D1QuantileModel.load(workspace["models"] / f"{plant.id}.json.gz")
    twin = D1QuantileModel.load(workspace["models"] / f"{plant.id}_gfs.json.gz")
    assert primary.meta["nwp_extra"] == list(EXTRA)
    assert twin.meta["nwp_extra"] == []
    assert any(f.startswith("nwp_ifs_") for f in primary.features)
    assert any(f.startswith("nwp_icon_") for f in primary.features)
    assert twin.features == [
        f for f in primary.features if not f.startswith(("nwp_ifs_", "nwp_icon_"))
    ]
    assert primary.meta["issue_month"] == twin.meta["issue_month"] == "2026-01-01"


def _twin(workspace: dict, monkeypatch: pytest.MonkeyPatch) -> Plant:
    """A second configured plant (copy of the first) with its own model/files."""
    plant, kw = workspace["plant"], workspace["kwargs"]
    twin = plant.model_copy(update={"id": f"{plant.id}x", "name": "Twin"})
    cache, models = kw["cache_dir"], kw["models_dir"]
    gen = _gen(twin)
    gen.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / f"{twin.id}.parquet", index=False
    )
    frame, feats = plants_d1.plant_frame(twin, gen, _nwp(twin), _oni())
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {"trained_through": str(obs_cutoff(DAY)), "plant_id": twin.id}
    model.save(models / f"{twin.id}.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]].to_parquet(
        cache / f"calib_seed_{twin.id}.parquet"
    )
    monkeypatch.setattr(
        forecast_plants,
        "live_nwp_for_issue",
        lambda locs, issue: pd.concat([_nwp(plant), _nwp(twin)], ignore_index=True),
    )
    return twin


def test_plant_added_to_config_is_appended_without_touching_locked_rows(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, out, kw = workspace["plant"], workspace["out"], workspace["kwargs"]
    first = forecast_plants.run(DAY, [plant], out, **kw)
    twin = _twin(workspace, monkeypatch)
    both = forecast_plants.run(DAY, [plant, twin], out, **kw)
    assert set(both["plant_id"]) == {plant.id, twin.id}
    locked = both[both["plant_id"] == plant.id].reset_index(drop=True)
    pd.testing.assert_frame_equal(locked, first)  # locked rows byte-for-byte
    path = out / "D+1_2026-01-10.parquet"
    pd.testing.assert_frame_equal(pd.read_parquet(path), both)
    stamp = path.stat().st_mtime_ns
    forecast_plants.run(DAY, [plant, twin], out, **kw)
    assert path.stat().st_mtime_ns == stamp  # nothing missing: no rewrite


def test_no_late_append_into_the_log_once_the_target_day_started(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, out, kw = workspace["plant"], workspace["out"], workspace["kwargs"]
    forecast_plants.run(DAY, [plant], out, **kw)
    twin = _twin(workspace, monkeypatch)
    monkeypatch.setattr(forecast_plants, "FORECAST_DIR", out)
    target_start = (DAY + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ)
    monkeypatch.setattr(forecast_plants, "_now", lambda: target_start)
    with pytest.raises(SystemExit, match="not prospective"):
        forecast_plants.run(DAY, [plant, twin], out, **kw)


# --------------------------------------------------------------------------- #
# Scheduled stops (config/outages.toml)
# --------------------------------------------------------------------------- #

STOP = (
    '[[parada]]\nusina = "sol_x"\ninicio = 2026-01-11 09:00:00\n'
    'fim = 2026-01-11 12:00:00\nmw = 40\ntipo = "programada"\n'
)


def _issue(workspace: dict, name: str, outages: Path) -> pd.DataFrame:
    return forecast_plants.run(
        DAY,
        [workspace["plant"]],
        workspace["out"].parent / name,
        outages_path=outages,
        **workspace["kwargs"],
    )


def test_without_stops_the_issue_is_exactly_what_it_was(
    workspace: dict, tmp_path: Path
) -> None:
    empty = tmp_path / "empty.toml"
    empty.write_text("# nothing scheduled\n")
    a = _issue(workspace, "a", tmp_path / "does_not_exist.toml")
    b = _issue(workspace, "b", empty)
    assert not {"outage_mw", "available_mw", "raw_q50"} & set(a.columns)
    cols = [c for c in a.columns if c != "issued_at"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    # a stop on another day, or on another plant, changes nothing either
    other = tmp_path / "other.toml"
    other.write_text(STOP.replace("2026-01-11", "2026-02-11"))
    c = _issue(workspace, "c", other)
    pd.testing.assert_frame_equal(a[cols], c[cols])


def test_a_stop_discounts_only_its_hours_and_is_recorded(
    workspace: dict, tmp_path: Path
) -> None:
    free = _issue(workspace, "free", tmp_path / "none.toml")
    stops = tmp_path / "stops.toml"
    stops.write_text(STOP)
    got = _issue(workspace, "stop", stops)
    hit = got["hour"].between(9, 11)
    assert (got.loc[hit, "outage_mw"] == 40).all() and (
        got.loc[hit, "available_mw"] == 60
    ).all()
    assert (got.loc[~hit, "outage_mw"] == 0).all()
    assert (got.loc[~hit, "available_mw"] == 100.0).all()
    np.testing.assert_allclose(got.loc[hit, "q50"], free.loc[hit, "q50"] * 0.6)
    assert (got.loc[hit, "q90"] <= 60 + 1e-9).all()
    assert (got["raw_q50"] == free["q50"]).all()
    for col in ("q10", "q50", "q90"):
        np.testing.assert_array_equal(got.loc[~hit, col], free.loc[~hit, col])
    # the calibration inputs are never discounted
    np.testing.assert_array_equal(got["raw_q10"], free["raw_q10"])
    np.testing.assert_array_equal(got["raw_q90"], free["raw_q90"])


def test_a_bad_schedule_refuses_to_issue(workspace: dict, tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text(STOP.replace("mw = 40", "mw = 400"))
    with pytest.raises(OutageError, match="passam da capacidade"):
        _issue(workspace, "bad", bad)
    assert not (workspace["out"].parent / "bad").exists()


def test_calibration_history_leaves_out_stopped_hours(
    workspace: dict, tmp_path: Path
) -> None:
    plant = workspace["plant"]
    log = tmp_path / "log"
    log.mkdir()
    hours = list(range(24))
    day = pd.Timestamp("2026-01-09")  # after the backtest seed
    pd.DataFrame(
        {
            "issue_date": day,
            "plant_id": plant.id,
            "hour": hours,
            "target_time": pd.date_range(
                "2026-01-10", periods=24, freq="1h", tz=FORTALEZA_TZ
            ),
            "q50": 10.0,
            "raw_q50": 20.0,
            "raw_q10": 5.0,
            "raw_q90": 30.0,
            "outage_mw": [50.0 if h < 3 else 0.0 for h in hours],
        }
    ).to_parquet(log / "D+1_2026-01-09.parquet")
    got = forecast_plants._calibration_history(
        plant, DAY, workspace["kwargs"]["cache_dir"], log
    )
    mine = got[got["issue_date"] == day]
    assert sorted(mine["hour"]) == list(range(3, 24))  # stopped hours left out
    assert (mine["q0.5"] == 20.0).all()  # the undiscounted median, not the q50


# --------------------------------------------------------------------------- #
# Multi-NWP production model: extras, GFS-only fallback, schema, gaps
# --------------------------------------------------------------------------- #

OUTPUT_COLUMNS = {
    "issue_date", "issued_at", "plant_id", "tech", "capacity_mw", "hour",
    "target_time", "horizon_h", "q10", "q50", "q90", "raw_q10", "raw_q90",
    "persistence", "clearsky_ghi", "nwp_version", "model_sha256",
    "model_trained_through", "calibrator", "served_by", "regime_flag",
    "inputs_sha256", "code_sha",
}  # fmt: skip


@pytest.fixture()
def multi(workspace: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The ``workspace`` plant with a GFS+IFS+ICON primary and its GFS-only twin."""
    plant, models = workspace["plant"], workspace["models"]
    extras = {m: _nwp(plant, i + 2) for i, m in enumerate(EXTRA)}
    frame, feats = plants_d1.plant_frame(
        plant, _gen(plant), _nwp(plant), _oni(), extra_nwp=extras
    )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    primary = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    base_meta = {"trained_through": str(obs_cutoff(DAY)), "plant_id": plant.id}
    primary.save(
        models / f"{plant.id}.json.gz", meta={**base_meta, "nwp_extra": list(EXTRA)}
    )
    workspace["model"].save(  # the GFS-only twin
        models / f"{plant.id}_gfs.json.gz", meta={**base_meta, "nwp_extra": []}
    )
    live = {"extras": extras}
    monkeypatch.setattr(
        forecast_plants,
        "live_extra_nwp",
        lambda locs, issue, wanted: {m: live["extras"].get(m) for m in wanted},
    )
    workspace["live"] = live
    return workspace


def _shas(models: Path, plant: Plant) -> tuple[str, str]:
    primary = D1QuantileModel.load(models / f"{plant.id}.json.gz").meta["sha256"]
    twin = D1QuantileModel.load(models / f"{plant.id}_gfs.json.gz").meta["sha256"]
    return primary, twin


def test_multi_nwp_issue_uses_the_primary_and_keeps_the_schema(multi: dict) -> None:
    plant = multi["plant"]
    issued = forecast_plants.run(DAY, [plant], multi["out"], **multi["kwargs"])
    primary, _ = _shas(multi["models"], plant)
    assert set(issued.columns) == OUTPUT_COLUMNS
    assert (issued["model_sha256"] == primary).all()
    assert (issued["served_by"] == "primary").all()
    assert len(issued) == 24 and issued[["q10", "q50", "q90"]].notna().all().all()


@pytest.mark.parametrize("failed", [[EXTRA[0]], [EXTRA[1]], list(EXTRA)])
def test_a_missing_extra_nwp_falls_back_to_gfs_only_with_a_warning(
    multi: dict, failed: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    plant = multi["plant"]
    for model in failed:
        multi["live"]["extras"][model] = None
    with caplog.at_level("WARNING"):
        issued = forecast_plants.run(DAY, [plant], multi["out"], **multi["kwargs"])
    _, twin = _shas(multi["models"], plant)
    assert (issued["model_sha256"] == twin).all()
    assert (issued["served_by"] == "gfs_twin").all()
    assert "GFS-only fallback" in caplog.text and failed[0] in caplog.text
    assert set(issued.columns) == OUTPUT_COLUMNS  # same schema as the primary


def test_gaps_in_a_live_extra_nwp_fall_back_instead_of_issuing_nan(
    multi: dict, caplog: pytest.LogCaptureFixture
) -> None:
    plant = multi["plant"]
    gappy = multi["live"]["extras"][EXTRA[0]].copy()
    gappy.loc[gappy["timestamp"].dt.hour == 12, nwp_column("wind_speed_100m", 1)] = (
        np.nan
    )
    gappy.loc[gappy["timestamp"].dt.hour == 12, nwp_column("wind_speed_100m", 2)] = (
        np.nan
    )
    multi["live"]["extras"][EXTRA[0]] = gappy
    with caplog.at_level("WARNING"):
        issued = forecast_plants.run(DAY, [plant], multi["out"], **multi["kwargs"])
    _, twin = _shas(multi["models"], plant)
    assert (issued["model_sha256"] == twin).all()
    assert (issued["served_by"] == "gfs_twin").all()
    assert issued[["q10", "q50", "q90"]].notna().all().all()
    assert "live NWP gaps" in caplog.text


def test_no_fallback_artifact_means_no_issue(multi: dict) -> None:
    plant = multi["plant"]
    multi["live"]["extras"][EXTRA[1]] = None
    (multi["models"] / f"{plant.id}_gfs.json.gz").unlink()
    with pytest.raises(RuntimeError, match="no GFS-only fallback"):
        forecast_plants.run(DAY, [plant], multi["out"], **multi["kwargs"])
    assert not list(multi["out"].glob("*.parquet")) if multi["out"].exists() else True


def test_a_gfs_gap_still_refuses_even_on_the_fallback_path(
    multi: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant = multi["plant"]
    multi["live"]["extras"][EXTRA[0]] = None
    gappy = _nwp(plant)
    for version in (1, 2):
        gappy[nwp_column("wind_speed_100m", version)] = np.nan
    monkeypatch.setattr(forecast_plants, "live_nwp_for_issue", lambda locs, i: gappy)
    with pytest.raises(RuntimeError, match="gaps"):
        forecast_plants.run(DAY, [plant], multi["out"], **multi["kwargs"])


def test_legacy_gfs_only_artifact_never_asks_for_extra_nwp(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("a GFS-only artifact must not fetch IFS/ICON")

    monkeypatch.setattr(forecast_plants, "live_extra_nwp", boom)
    issued = forecast_plants.run(
        DAY, [workspace["plant"]], workspace["out"], **workspace["kwargs"]
    )
    assert set(issued.columns) == OUTPUT_COLUMNS


def test_complete_rows_drops_archive_gaps_but_not_a_stale_cache() -> None:
    plant = PLANTS[1]
    extras = {m: _nwp(plant, i + 2) for i, m in enumerate(EXTRA)}
    frame, feats = plants_d1.plant_frame(
        plant, _gen(plant), _nwp(plant), _oni(), extra_nwp=extras,
        issue_dates=pd.date_range("2025-06-01", "2025-12-31"),
    )  # fmt: skip
    col = next(f for f in feats if f.startswith("nwp_ifs_wind"))
    gappy = frame.copy()
    gappy.loc[gappy.index[:30], col] = np.nan  # 30 of ~5000 rows: an archive gap
    kept = plants_d1.complete_rows(gappy, feats)
    assert len(kept) == len(gappy) - 30 and kept[col].notna().all()
    stale = frame.copy()
    stale.loc[stale.index[: len(stale) // 2], col] = np.nan  # half the cache missing
    with pytest.raises(RuntimeError, match="archive gaps"):
        plants_d1.complete_rows(stale, feats)


def test_live_extra_nwp_reports_a_failed_model_as_none(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from data.exceptions import SourceError

    def fake(locs, issue, *, model):  # noqa: ANN001, ANN202
        if model == EXTRA[0]:
            raise SourceError("503")
        return pd.DataFrame({"x": [1]})

    monkeypatch.setattr(plants_d1, "live_nwp_for_issue", fake)
    with caplog.at_level("WARNING"):
        out = plants_d1.live_extra_nwp([], DAY.tz_localize(FORTALEZA_TZ), EXTRA)
    assert out[EXTRA[0]] is None and out[EXTRA[1]] is not None
    assert EXTRA[0] in caplog.text


def test_complete_rows_refuses_a_fresh_run_truncated_behind_the_fallback() -> None:
    plant = PLANTS[1]
    frame, feats = plants_d1.plant_frame(
        plant, _gen(plant), _nwp(plant), _oni(),
        issue_dates=pd.date_range("2025-06-01", "2025-12-31"),
    )  # fmt: skip
    few = frame.assign(older_run_used=False)
    few.loc[few.index[:30], "older_run_used"] = True
    assert len(plants_d1.complete_rows(few, feats)) == len(few)
    stale = few.assign(older_run_used=False)
    stale.loc[stale.index[: len(stale) // 2], "older_run_used"] = True
    with pytest.raises(RuntimeError, match="older run"):
        plants_d1.complete_rows(stale, feats)


def test_stage_refit_refuses_a_gfs_twin_whose_fresh_run_is_truncated(
    workspace: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plant = workspace["plant"]
    monkeypatch.setattr(plants_d1, "stage_nwp", lambda s, p: _nwp(plant))
    monkeypatch.setattr(
        plants_d1,
        "stage_nwp_extra",
        lambda s, p: {m: _nwp(plant, i + 2) for i, m in enumerate(EXTRA)},
    )
    monkeypatch.setattr(plants_d1, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(plants_d1, "load_plant_series", lambda p: _gen(p))
    monkeypatch.setattr(
        plants_d1,
        "fit_month_model",
        lambda frame, feats, start, month: D1QuantileModel(
            feats, params={"n_estimators": 5}
        ).fit(frame[frame["target_time"] <= obs_cutoff(month)]),
    )
    real = plants_d1.plant_frame

    def gfs_only_stale(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        frame, feats = real(*args, **kwargs)
        if kwargs.get("extra_nwp") is None:  # the GFS-only twin's frame
            frame = frame.assign(older_run_used=True)  # fresh run missing everywhere
        return frame, feats

    monkeypatch.setattr(plants_d1, "plant_frame", gfs_only_stale)
    with pytest.raises(RuntimeError, match="older run"):
        plants_d1.stage_refit(
            None,
            [plant],
            month=pd.Timestamp("2026-01-01"),
            models_dir=workspace["models"],
            archive_dir=tmp_path / "archive",
        )


# --------------------------------------------------------------------------- #
# Hardened writes and provenance of the emission (ops)
# --------------------------------------------------------------------------- #


def _row_hash(frame: pd.DataFrame, columns: list[str]) -> int:
    return int(pd.util.hash_pandas_object(frame[columns], index=False).sum())


def _sink_rows(day: str = "2026-01-10") -> dict[str, pd.DataFrame]:
    hours = np.arange(24)
    return {
        "eol_y": pd.DataFrame(
            {
                "issue_date": pd.Timestamp(day),
                "hour": hours,
                "target_time": pd.Timestamp(day, tz=FORTALEZA_TZ)
                + pd.to_timedelta(hours + 24, unit="h"),
                "q0.5": 1.0 + hours,
            }
        )
    }


def _crashing_to_parquet(self, path, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN201
    Path(path).write_bytes(b"PAR1 half a file")  # a writer killed mid-way
    raise OSError("disk full")


def test_a_crash_while_appending_raw_q50_keeps_the_history_and_fails_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = plants_d1.raw_q50_path("eol_y", tmp_path)
    forecast_plants.append_raw_q50(_sink_rows("2026-01-09"), tmp_path)
    before = path.read_bytes()
    monkeypatch.setattr(pd.DataFrame, "to_parquet", _crashing_to_parquet)
    with pytest.raises(SystemExit, match="::error::"):
        forecast_plants.append_raw_q50(_sink_rows("2026-01-10"), tmp_path)
    assert path.read_bytes() == before  # the old history is whole
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_an_unreadable_raw_q50_history_is_set_aside_and_the_run_fails_loud(
    tmp_path: Path,
) -> None:
    path = plants_d1.raw_q50_path("eol_y", tmp_path)
    path.write_bytes(b"not a parquet file")  # what an interrupted write leaves
    with pytest.raises(SystemExit, match="::error::.*eol_y") as exc:
        forecast_plants.append_raw_q50(_sink_rows(), tmp_path)
    aside = list(tmp_path.glob("raw_q50_eol_y.parquet.bad-*"))
    assert len(aside) == 1 and aside[0].read_bytes() == b"not a parquet file"
    assert aside[0].name in str(exc.value)
    assert not path.exists()  # tomorrow's issue stops at the missing history


def test_a_healthy_raw_q50_history_keeps_the_first_write_of_each_day(
    tmp_path: Path,
) -> None:
    forecast_plants.append_raw_q50(_sink_rows(), tmp_path)
    again = {"eol_y": _sink_rows()["eol_y"].assign(**{"q0.5": 99.0})}
    forecast_plants.append_raw_q50(again, tmp_path)
    kept = pd.read_parquet(plants_d1.raw_q50_path("eol_y", tmp_path))
    assert len(kept) == 24 and kept["q0.5"].max() == 24.0


def _race(path: Path, monkeypatch: pytest.MonkeyPatch, rows: pd.DataFrame) -> dict:
    """Another run appends ``rows`` to the locked file while this one is working."""
    seen: dict = {}
    real = forecast_plants.fill_outage_defaults

    def racing(frame: pd.DataFrame) -> pd.DataFrame:
        other = pd.concat([pd.read_parquet(path), rows], ignore_index=True)
        forecast_plants.write_parquet_atomic(other, path)
        seen["bytes"] = path.read_bytes()
        return real(frame)

    monkeypatch.setattr(forecast_plants, "fill_outage_defaults", racing)
    return seen


def test_an_append_that_would_drop_rows_another_run_locked_fails_without_writing(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, out, kw = workspace["plant"], workspace["out"], workspace["kwargs"]
    first = forecast_plants.run(DAY, [plant], out, **kw)
    twin = _twin(workspace, monkeypatch)
    path = out / "D+1_2026-01-10.parquet"
    third = first.assign(plant_id="third_plant")  # the other run's plant
    seen = _race(path, monkeypatch, third)
    with pytest.raises(SystemExit, match="::error::"):
        forecast_plants.run(DAY, [plant, twin], out, **kw)
    assert path.read_bytes() == seen["bytes"]  # the other run's rows survive
    assert "third_plant" in set(pd.read_parquet(path)["plant_id"])


def test_an_append_fails_if_a_locked_value_would_change(tmp_path: Path) -> None:
    locked = pd.DataFrame(
        {"plant_id": ["a", "a"], "hour": [0, 1], "q50": [1.0, 2.0], "note": ["x", None]}
    )
    path = tmp_path / "D+1_2026-01-10.parquet"
    forecast_plants.write_parquet_atomic(locked, path)
    extra = pd.DataFrame({"plant_id": ["b"], "hour": [0], "q50": [3.0]})
    ok = pd.concat([locked, extra], ignore_index=True)
    forecast_plants._assert_locked_rows_kept(path, ok)  # no error: rows identical
    for bad in (
        ok.assign(q50=ok["q50"] + [0.0, 1e-9, 0.0]),  # one value moved
        ok.iloc[1:],  # one row gone
        ok.drop(columns="note"),  # one column gone
    ):
        with pytest.raises(SystemExit, match="::error::"):
            forecast_plants._assert_locked_rows_kept(path, bad)


def test_appending_to_a_log_without_served_by_leaves_the_old_rows_untouched(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    plant, out, kw = workspace["plant"], workspace["out"], workspace["kwargs"]
    first = forecast_plants.run(DAY, [plant], out, **kw)
    path = out / "D+1_2026-01-10.parquet"
    legacy = first.drop(columns="served_by")  # a file locked before the column
    forecast_plants.write_parquet_atomic(legacy, path)
    columns = list(legacy.columns)
    before = _row_hash(legacy, columns)
    twin = _twin(workspace, monkeypatch)
    both = forecast_plants.run(DAY, [plant, twin], out, **kw)
    old = both[both["plant_id"] == plant.id]
    new = both[both["plant_id"] == twin.id]
    assert _row_hash(old, columns) == before  # old rows: same values
    assert old["served_by"].isna().all()  # never invented for them
    assert (new["served_by"] == "primary").all()
    on_disk = pd.read_parquet(path)
    assert _row_hash(on_disk[on_disk["plant_id"] == plant.id], columns) == before


def test_a_replay_reproduces_an_issue_with_a_scheduled_stop_from_the_snapshot(
    workspace: dict, tmp_path: Path
) -> None:
    stops = tmp_path / "stops.toml"
    stops.write_text(STOP)
    logged = _issue(workspace, "withstop", stops)
    assert (logged["outage_mw"] > 0).any()
    stops.write_text("# the schedule was edited afterwards\n")  # replay ignores it
    replayed, exact = forecast_plants.replay(
        DAY,
        tmp_path / "replay",
        log_dir=workspace["out"].parent / "withstop",
        cache_dir=workspace["kwargs"]["cache_dir"],
        models_dir=workspace["models"],
    )
    assert exact is True
    pd.testing.assert_frame_equal(replayed, logged, check_exact=True)


# --------------------------------------------------------------------------- #
# Last resort: the plant issue always goes out, flagged, and the replay reproduces it
# --------------------------------------------------------------------------- #


@pytest.fixture()
def alerts(monkeypatch: pytest.MonkeyPatch) -> list:
    import notify

    sent: list = []
    monkeypatch.setattr(
        notify,
        "send",
        lambda title, body, html=None: sent.append((title, body)) or ["x"],
    )
    return sent


def _all_down(ws: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise ConnectionError("down")

    monkeypatch.setattr(forecast_plants, "refresh_plant_cache", boom)
    monkeypatch.setattr(forecast_plants, "live_nwp_for_issue", boom)
    monkeypatch.setattr(forecast_plants, "fetch_oni", boom)
    (ws["models"] / f"{ws['plant'].id}.json.gz").unlink()


def test_all_sources_failing_still_issues_the_plant_by_the_climatology(
    workspace: dict, monkeypatch: pytest.MonkeyPatch, alerts: list
) -> None:
    plant, kw = workspace["plant"], workspace["kwargs"]
    normal = forecast_plants.run(DAY, [plant], workspace["out"].parent / "n", **kw)
    _all_down(workspace, monkeypatch)
    out = forecast_plants.run(DAY, [plant], workspace["out"], last_resort=True, **kw)
    assert len(out) == 24 and set(out["served_by"]) == {"climatology"}
    assert out[["q10", "q50", "q90"]].notna().all().all()
    assert (out["q10"] <= out["q50"]).all() and (out["q50"] <= out["q90"]).all()
    assert out["q90"].max() <= plant.capacity_mw
    assert list(out.columns) == list(normal.columns) and out.dtypes.equals(
        normal.dtypes
    )
    ((title, body),) = alerts
    assert "último recurso" in title and plant.id in body
    with pytest.raises(ConnectionError):  # not the last slot: it raises, as before
        forecast_plants.run(DAY, [plant], workspace["out"].parent / "x", **kw)


def test_the_last_slot_changes_nothing_when_everything_works(
    workspace: dict, alerts: list
) -> None:
    plant, kw = workspace["plant"], workspace["kwargs"]
    plain = forecast_plants.run(DAY, [plant], workspace["out"].parent / "a", **kw)
    slot = forecast_plants.run(
        DAY, [plant], workspace["out"].parent / "b", last_resort=True, **kw
    )
    pd.testing.assert_frame_equal(
        plain.drop(columns="issued_at"),
        slot.drop(columns="issued_at"),
        check_exact=True,
    )
    assert set(slot["served_by"]) == {"primary"} and not alerts


def test_replay_reproduces_the_plant_last_resort_bit_for_bit_offline(
    workspace: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alerts: list
) -> None:
    _all_down(workspace, monkeypatch)
    kw = workspace["kwargs"]
    logged = forecast_plants.run(
        DAY, [workspace["plant"]], workspace["out"], last_resort=True, **kw
    )
    replayed, exact = forecast_plants.replay(
        DAY,
        tmp_path / "replay",
        log_dir=workspace["out"],
        cache_dir=kw["cache_dir"],
        models_dir=workspace["models"],
    )
    assert exact is True
    pd.testing.assert_frame_equal(replayed, logged, check_exact=True)


def test_regime_flag_is_a_field_only(
    workspace: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evaluation import input_monitor as im

    plant, kw = workspace["plant"], workspace["kwargs"]
    monkeypatch.setattr(forecast_plants, "REGIME_REFERENCE", tmp_path / "none.json")
    plain = forecast_plants.run(DAY, [plant], tmp_path / "p", **kw)
    assert set(plain["regime_flag"]) == {"sem_referencia"}
    edges = [(k + 1) * 10 / im.N_BINS + 100.0 for k in range(im.N_BINS - 1)]
    ref = {"edges": edges, "p": [1 / im.N_BINS] * im.N_BINS, "n": 1000}
    refs = {f"{plant.id}|{v}|{m}": ref for v in NWP_VARIABLES for m in range(1, 13)}
    path = tmp_path / "ref.json"
    path.write_text(json.dumps({"refs": refs, "n_bins": im.N_BINS}))
    monkeypatch.setattr(forecast_plants, "REGIME_REFERENCE", path)
    flagged = forecast_plants.run(DAY, [plant], tmp_path / "f", **kw)
    assert flagged["regime_flag"].str.startswith("psi:").all()
    pd.testing.assert_frame_equal(
        plain.drop(columns=["issued_at", "regime_flag"]),
        flagged.drop(columns=["issued_at", "regime_flag"]),
        check_exact=True,
    )


# --------------------------------------------------------------------------- #
# evaluate --plant: only that plant's entry of backtest.json changes
# --------------------------------------------------------------------------- #


def _fake_eval(scale: float):  # noqa: ANN202
    """A canned ``evaluate_plant`` result; ``scale`` tells two runs apart."""
    row = {
        "skill": 0.3 * scale, "skill_ci": (0.2 * scale, 0.4 * scale), "crps": 5.0,
        "crpss": 0.5 * scale, "cover": 0.8, "cover_raw": 0.7, "width": 0.4,
    }  # fmt: skip
    return {
        "rows": {"model_b": row, "climatology": row, "persistence": row},
        "n_days": 600,
        "range": (pd.Timestamp("2025-01-02"), pd.Timestamp("2026-10-13")),
        "rmse_mw": 10.0 * scale,
    }


@pytest.fixture
def evaluate_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """``stage_evaluate`` without network or models: every plant scores 2.0."""
    path = tmp_path / "backtest.json"
    monkeypatch.setattr(plants_d1, "BACKTEST_JSON", path)
    monkeypatch.setattr(plants_d1, "stage_nwp", lambda s, p: pd.DataFrame())
    monkeypatch.setattr(plants_d1, "stage_nwp_extra", lambda s, p: {})
    monkeypatch.setattr(plants_d1, "fetch_oni", lambda **k: pd.Series(dtype=float))
    monkeypatch.setattr(plants_d1, "recipe", lambda p: None)
    monkeypatch.setattr(plants_d1, "evaluate_plant", lambda *a, **k: _fake_eval(2.0))
    return {"path": path}


def _seed_backtest(path: Path) -> dict:
    old = plants_d1.backtest_summary(
        {"sol_x": _fake_eval(1.0), "eol_y": _fake_eval(1.0)}
    )
    path.write_text(json.dumps(old, indent=1) + "\n")
    return old


def test_evaluate_one_plant_keeps_the_other_byte_for_byte(evaluate_ws: dict) -> None:
    path = evaluate_ws["path"]
    old = _seed_backtest(path)
    plants_d1.stage_evaluate(None, [PLANTS[0]], catalog=PLANTS)
    got = json.loads(path.read_text())
    assert got["plants"]["sol_x"] != old["plants"]["sol_x"]
    assert got["plants"]["sol_x"]["rmse_mw"] == 20.0
    assert json.dumps(got["plants"]["eol_y"]) == json.dumps(old["plants"]["eol_y"])
    assert list(got["plants"]) == ["sol_x", "eol_y"]
    kept = {"sol_x": got["plants"]["sol_x"], "eol_y": old["plants"]["eol_y"]}
    expected = {"plants": kept}
    assert path.read_text() == json.dumps(expected, indent=1) + "\n"


def test_evaluate_one_plant_inserts_a_new_one_in_config_order(
    evaluate_ws: dict,
) -> None:
    path = evaluate_ws["path"]
    path.write_text(
        json.dumps(plants_d1.backtest_summary({"eol_y": _fake_eval(1.0)}), indent=1)
        + "\n"
    )
    plants_d1.stage_evaluate(None, [PLANTS[0]], catalog=PLANTS)
    assert list(json.loads(path.read_text())["plants"]) == ["sol_x", "eol_y"]


def test_evaluate_without_catalog_rewrites_the_file_as_before(
    evaluate_ws: dict,
) -> None:
    path = evaluate_ws["path"]
    _seed_backtest(path)
    plants_d1.stage_evaluate(None, [PLANTS[0]])
    assert json.loads(path.read_text()) == plants_d1.backtest_summary(
        {"sol_x": _fake_eval(2.0)}
    )


@pytest.mark.parametrize(
    "bad", ["[]", "not json", '{"version": 2, "plants": {}}', '{"plants": []}',
            '{"plants": {"eol_y": {"skill": 1}}}'],
)  # fmt: skip
def test_evaluate_one_plant_refuses_an_incompatible_file(
    evaluate_ws: dict, bad: str
) -> None:
    path = evaluate_ws["path"]
    path.write_text(bad)
    with pytest.raises(SystemExit, match="without --plant"):
        plants_d1.stage_evaluate(None, [PLANTS[0]], catalog=PLANTS)
    assert path.read_text() == bad
