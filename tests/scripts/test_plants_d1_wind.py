"""Wind recipe of the per-plant D+1 (docs/results/advanced_d1.md): artifacts, the
recent-bias correction at issue time, its history file and the backtest glue."""

from __future__ import annotations

import logging
from pathlib import Path

import forecast_plants
import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from data.plants import Plant
from data.sources.open_meteo import NWP_VARIABLES, nwp_column
from models.d1 import WIND_BIAS, D1QuantileModel, recent_bias_correct

WIND = Plant(
    id="eol_y", name="eol_y", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=86.1, ons_names=["EOL_Y"],
)  # fmt: skip
SOLAR = WIND.model_copy(update={"id": "sol_x", "tech": "sol", "name": "sol_x"})
DAY = pd.Timestamp("2026-01-10")
HOURS = pd.date_range(
    pd.Timestamp("2024-06-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)
LIGHT = {  # a recipe as quick as the real one is slow
    "params": {"num_leaves": 4, "n_estimators": 60, "learning_rate": 0.1},
    "early_stopping": {"days": 14, "rounds": 5, "max": 40},
    "bias": WIND_BIAS,
}


def _gen() -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(WIND.capacity_mw * rng.uniform(0.3, 0.6, len(HOURS)), index=HOURS)


def _nwp(seed: int = 1) -> pd.DataFrame:
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=3), freq="1h"
    )
    frame = pd.DataFrame({"timestamp": valid, "location_id": WIND.id})
    rng = np.random.default_rng(seed)
    for variable in NWP_VARIABLES:
        for version in (1, 2):
            frame[nwp_column(variable, version)] = rng.uniform(0, 10, len(valid))
    return frame


def _oni() -> pd.Series:
    months = pd.date_range("2023-01-31", "2026-01-31", freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


@pytest.fixture()
def wind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    cache, models, log = tmp_path / "cache", tmp_path / "models", tmp_path / "log"
    cache.mkdir()
    gen = _gen()
    gen.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / f"{WIND.id}.parquet", index=False
    )
    frame, feats = plants_d1.plant_frame(WIND, gen, _nwp(), _oni())
    today, _ = plants_d1.plant_frame(
        WIND, gen, _nwp(), _oni(), issue_dates=pd.DatetimeIndex([DAY])
    )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {
        "trained_through": str(obs_cutoff(DAY)),
        "plant_id": WIND.id,
        "bias": WIND_BIAS,
        "nwp_extra": [],
    }
    model.save(models / f"{WIND.id}.json.gz", meta=meta)
    raw = model.predict(train)
    seed = pd.concat([train, raw], axis=1)
    seed[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]].to_parquet(
        cache / f"calib_seed_{WIND.id}.parquet"
    )
    # model medians of the last 40 issue days; reality was 6 MW above them
    hist = seed[seed["issue_date"] < DAY][["issue_date", "hour", "target_time"]].copy()
    hist["q0.5"] = gen.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy() - 6.0
    hist = hist[hist["issue_date"] >= DAY - pd.Timedelta(days=40)]
    hist.to_parquet(plants_d1.raw_q50_path(WIND.id, cache))
    monkeypatch.setattr(forecast_plants, "refresh_plant_cache", lambda *a, **k: None)
    monkeypatch.setattr(forecast_plants, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(
        forecast_plants, "live_nwp_for_issue", lambda locs, issue: _nwp()
    )
    return {
        "gen": gen,
        "frame": frame,
        "day": today,
        "feats": feats,
        "model": model,
        "kwargs": {"cache_dir": cache, "models_dir": models, "history_dir": log},
        "out": tmp_path / "out",
        "cache": cache,
        "hist": hist,
    }


def test_recipe_is_wind_only_and_artifacts_carry_it() -> None:
    assert plants_d1.recipe(SOLAR) is None
    rec = plants_d1.recipe(WIND)
    assert rec and rec["bias"] == WIND_BIAS and rec["params"]["num_leaves"] == 4


def test_the_issue_adds_half_the_recent_error_to_every_quantile(wind: dict) -> None:
    issued = forecast_plants.run(DAY, [WIND], wind["out"], **wind["kwargs"])
    day = wind["day"]
    raw = wind["model"].predict(day)
    expected = np.clip(raw["q0.5"].to_numpy() + 3.0, 0, WIND.capacity_mw)
    # 6 MW error in every recent hour, beta 0.5: the median moves by 3 MW
    assert np.allclose(issued["q50"].to_numpy(), expected, atol=1e-6)
    assert (issued["raw_q10"] <= issued["q50"]).all()
    assert (issued["q50"] <= issued["q90"]).all()
    assert len(issued.columns) == 23  # 19 + served_by, regime_flag, sha256s


def test_an_artifact_without_bias_is_issued_as_before(wind: dict) -> None:
    model = wind["model"]
    model.save(
        Path(wind["kwargs"]["models_dir"]) / f"{WIND.id}.json.gz",
        meta={"trained_through": str(obs_cutoff(DAY)), "nwp_extra": []},
    )
    issued = forecast_plants.run(DAY, [WIND], wind["out"], **wind["kwargs"])
    day = wind["day"]
    assert np.allclose(issued["q50"], model.predict(day)["q0.5"].clip(0, 86.1))


def test_the_live_correction_equals_the_backtest_function(wind: dict) -> None:
    gen = wind["gen"]
    hist = forecast_plants._bias_history(
        WIND, DAY, gen, wind["cache"], wind["kwargs"]["history_dir"]
    )
    day = wind["day"]
    raw = wind["model"].predict(day)
    live = forecast_plants._bias_correct_issue(WIND, DAY, day, raw, WIND_BIAS, hist)
    both = pd.concat(
        [
            hist.assign(**{"q0.1": hist["q0.5"], "q0.9": hist["q0.5"]}),
            pd.DataFrame(
                {
                    "issue_date": DAY,
                    "hour": day["hour"].to_numpy(),
                    "y": np.nan,
                    **{c: raw[c].to_numpy() for c in ("q0.1", "q0.5", "q0.9")},
                }
            ),
        ],
        ignore_index=True,
    )
    full = recent_bias_correct(both, WIND.capacity_mw, k=14, beta=0.5)
    full = full[full["issue_date"] == DAY].sort_values("hour")
    assert np.allclose(live.sort_values("q0.5")["q0.5"], np.sort(full["q0.5"]))


def test_a_replay_never_sees_the_targets_after_the_cutoff(wind: dict) -> None:
    gen = wind["gen"]
    future = pd.Series(
        1e6,
        index=pd.date_range(
            obs_cutoff(DAY) + pd.Timedelta(hours=1), periods=48, freq="1h"
        ),
    )
    hist = forecast_plants._bias_history(
        WIND,
        DAY,
        pd.concat([gen, future]),
        wind["cache"],
        wind["kwargs"]["history_dir"],
    )
    seen = hist.loc[hist["y"].notna(), "target_time"]
    assert seen.max() <= obs_cutoff(DAY)
    assert hist["y"].max() < 1e5
    poisoned = hist.copy()
    poisoned.loc[poisoned.index[-1], "y"] = 5.0
    poisoned.loc[poisoned.index[-1], "target_time"] = obs_cutoff(DAY) + pd.Timedelta(
        "1h"
    )
    day = wind["day"]
    with pytest.raises(RuntimeError, match="observed after"):
        forecast_plants._bias_correct_issue(
            WIND, DAY, day, wind["model"].predict(day), WIND_BIAS, poisoned
        )


def test_stopped_hours_are_left_out_of_the_bias_history(wind: dict) -> None:
    log = Path(wind["kwargs"]["history_dir"])
    log.mkdir(parents=True, exist_ok=True)
    day = DAY - pd.Timedelta(days=5)
    pd.DataFrame(
        {
            "issue_date": day,
            "plant_id": WIND.id,
            "hour": list(range(24)),
            "outage_mw": [30.0 if h < 4 else 0.0 for h in range(24)],
        }
    ).to_parquet(log / "D+1_x.parquet")
    hist = forecast_plants._bias_history(WIND, DAY, wind["gen"], wind["cache"], log)
    mine = hist[hist["issue_date"] == day]
    assert mine.loc[mine["hour"] < 4, "y"].isna().all()
    assert mine.loc[mine["hour"] >= 4, "y"].notna().all()


def test_a_missing_history_file_refuses_to_issue(wind: dict) -> None:
    plants_d1.raw_q50_path(WIND.id, wind["cache"]).unlink()
    with pytest.raises(FileNotFoundError, match="raw_q50"):
        forecast_plants.run(DAY, [WIND], wind["out"], **wind["kwargs"])


def test_only_a_real_issue_appends_to_the_history_not_a_replay(
    wind: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = plants_d1.raw_q50_path(WIND.id, wind["cache"])
    before = len(pd.read_parquet(path))
    forecast_plants.run(DAY, [WIND], wind["out"], **wind["kwargs"])  # a replay dir
    assert len(pd.read_parquet(path)) == before
    monkeypatch.setattr(forecast_plants, "FORECAST_DIR", wind["out"].parent / "real")
    issued = forecast_plants.run(
        DAY, [WIND], wind["out"].parent / "real", **wind["kwargs"]
    )
    after = pd.read_parquet(path)
    assert len(after) == before + 24
    mine = after[after["issue_date"] == DAY].sort_values("hour")
    # the history keeps the model's uncorrected median, not the published one
    day = wind["day"]
    assert np.allclose(mine["q0.5"], wind["model"].predict(day)["q0.5"])
    assert not np.allclose(mine["q0.5"], issued["q50"])
    forecast_plants.append_raw_q50({WIND.id: mine}, wind["cache"])  # idempotent
    assert len(pd.read_parquet(path)) == before + 24


def test_stage_refit_stores_the_recipe_and_the_twin_gets_it_too(
    wind: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(plants_d1, "stage_nwp", lambda s, p: _nwp())
    monkeypatch.setattr(
        plants_d1,
        "stage_nwp_extra",
        lambda s, p: {m: _nwp(i + 2) for i, m in enumerate(plants_d1.EXTRA_NWP_MODELS)},
    )
    monkeypatch.setattr(plants_d1, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(plants_d1, "load_plant_series", lambda p: wind["gen"])
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)
    plants_d1.stage_refit(
        None,
        [WIND],
        month=pd.Timestamp("2026-01-01"),
        models_dir=tmp_path / "m",
        archive_dir=tmp_path / "a",
    )
    for fallback in (False, True):
        model = D1QuantileModel.load(
            plants_d1.model_path(WIND.id, tmp_path / "m", fallback=fallback)
        )
        assert model.meta["bias"] == WIND_BIAS
        assert model.meta["recipe"]["params"]["num_leaves"] == 4
        trees = [b.num_trees() for b in model._models.values()]
        assert all(20 <= n <= 44 for n in trees)  # early stopping, max 40 x 1.1


def test_solar_refit_keeps_the_default_model(
    wind: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = {}

    def fake(frame, feats, start, month):  # noqa: ANN001, ANN202
        called["default"] = True
        return D1QuantileModel(feats, params={"n_estimators": 3}).fit(
            frame[frame["target_time"] <= obs_cutoff(month)]
        )

    monkeypatch.setattr(plants_d1, "fit_month_model", fake)
    model = plants_d1.fit_plant_model(
        wind["frame"], wind["feats"], pd.Timestamp("2026-01-01"), SOLAR
    )
    assert called and "bias" not in model.meta


def test_write_raw_q50_keeps_live_rows_after_the_backtest(wind: dict) -> None:
    cache = wind["cache"]
    path = plants_d1.raw_q50_path(WIND.id, cache)
    live = pd.DataFrame(
        {
            "issue_date": pd.Timestamp("2026-02-01"),
            "hour": [0],
            "target_time": [pd.Timestamp("2026-02-02", tz=FORTALEZA_TZ)],
            "q0.5": [12.0],
        }
    )
    pd.concat([pd.read_parquet(path), live]).to_parquet(path)
    backtest = wind["frame"].assign(**{"q0.5": 1.0})
    plants_d1.write_raw_q50(WIND.id, backtest, cache)
    got = pd.read_parquet(path)
    last = backtest["issue_date"].max()
    assert (got[got["issue_date"] <= last]["q0.5"] == 1.0).all()  # backtest replaced
    after = got[got["issue_date"] > last]
    assert len(after) == 1 and (after["q0.5"].iloc[-1] == 12.0)  # the live row stays


def test_evaluate_seeds_the_calibrator_with_corrected_and_logs_raw_medians(
    wind: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    frame = wind["frame"]
    test = frame[frame["issue_date"] >= pd.Timestamp("2025-10-01")]
    raw = pd.concat(
        [test, wind["model"].predict(test).assign(**{"q0.5": lambda d: d["q0.5"]})],
        axis=1,
    )
    monkeypatch.setattr(plants_d1, "load_plant_series", lambda p, d=None: wind["gen"])
    monkeypatch.setattr(plants_d1, "cached_plant_walk_forward", lambda *a, **k: raw)
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)
    monkeypatch.setattr(plants_d1, "complete_rows", lambda f, feats: f)

    class _S:
        processed_dir = tmp_path

    plants_d1.evaluate_plant(
        _S(), WIND, _nwp(), _oni(), cache_dir=tmp_path / "c",
        extra_nwp={"icon_global": _nwp(3)},
    )  # fmt: skip
    seed = pd.read_parquet(plants_d1.seed_path(WIND.id, tmp_path / "c"))
    kept = pd.read_parquet(plants_d1.raw_q50_path(WIND.id, tmp_path / "c"))
    assert len(seed) == len(kept) == len(raw)
    merged = seed.merge(kept, on=["issue_date", "hour"], suffixes=("_seed", "_raw"))
    # the seed is the corrected median, the history the model's own
    assert not np.allclose(merged["q0.5_seed"], merged["q0.5_raw"])
    assert np.allclose(
        merged["q0.5_raw"].sort_values().to_numpy(),
        raw["q0.5"].sort_values().to_numpy(),
    )


def test_a_live_row_on_the_older_nwp_run_warns_but_still_issues(
    wind: dict, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real = forecast_plants.plant_frame

    def with_hole(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        frame, feats = real(*args, **kwargs)
        frame["older_run_used"] = True  # fresh run had a hole
        return frame, feats

    monkeypatch.setattr(forecast_plants, "plant_frame", with_hole)
    with caplog.at_level(logging.WARNING, logger="forecast_plants"):
        issued = forecast_plants.run(DAY, [WIND], wind["out"], **wind["kwargs"])
    assert len(issued) == 24  # warns, never blocks
    assert "eol_y: 24 live rows took the older NWP run" in caplog.text


def test_a_plant_appended_later_gets_its_own_snapshot_and_both_replay_exactly(
    wind: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import replay_inputs as ri

    other = WIND.model_copy(update={"id": "eol_z", "name": "eol_z"})
    cache, models = wind["cache"], Path(wind["kwargs"]["models_dir"])
    gen = wind["gen"]
    gen.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / "eol_z.parquet", index=False
    )

    def nwp_for(locs, issue):  # noqa: ANN001, ANN202
        return pd.concat([_nwp().assign(location_id=loc.location_id) for loc in locs])

    monkeypatch.setattr(forecast_plants, "live_nwp_for_issue", nwp_for)
    frame, feats = plants_d1.plant_frame(
        other, gen, nwp_for([other.location], None), _oni()
    )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    model.save(
        models / "eol_z.json.gz",
        meta={"trained_through": str(obs_cutoff(DAY)), "nwp_extra": []},
    )
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]].to_parquet(
        plants_d1.seed_path("eol_z", cache)
    )
    log = wind["out"]
    first = forecast_plants.run(DAY, [WIND], log, **wind["kwargs"])
    both = forecast_plants.run(DAY, [WIND, other], log, **wind["kwargs"])
    assert len(both) == 48 and both["inputs_sha256"].nunique() == 2
    pd.testing.assert_frame_equal(both.iloc[:24], first, check_exact=True)  # locked
    names = sorted(p.name for p in (log / "inputs").glob("2026-*"))
    assert names == ["2026-01-10_plants+eol_z.parquet", "2026-01-10_plants.parquet"]
    for sha in both["inputs_sha256"].unique():
        assert ri.locate(log / "inputs", DAY, sha) is not None

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("no network in a replay from a snapshot")

    for name in ("live_nwp_for_issue", "fetch_oni", "refresh_plant_cache"):
        monkeypatch.setattr(forecast_plants, name, boom)
    replayed, exact = forecast_plants.replay(
        DAY,
        tmp_path / "replay",
        log_dir=log,
        cache_dir=cache,
        models_dir=models,
        archive_dir=tmp_path / "no-archive",
    )
    assert exact is True and len(replayed) == 48
