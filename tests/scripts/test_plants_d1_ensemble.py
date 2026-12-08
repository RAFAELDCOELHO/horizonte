"""Wind ensemble in the per-plant D+1: the daily issue and its fallback layers, the
bias history of each member, the refit artifacts and the archive policy
(``docs/results/sota_tournament_a.md``, section 5 / "promovido")."""

from __future__ import annotations

import functools
import json
import shutil
from pathlib import Path
from unittest import mock

import forecast_explain
import forecast_plants
import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from data.plants import Plant
from data.sources.open_meteo import NWP_VARIABLES, nwp_column
from evaluation import shadow_reuse
from evaluation.promotion import missing_card_labels
from models import d1_ensemble as de
from models.d1 import WIND_BIAS, D1QuantileModel

torch = pytest.importorskip("torch")

WIND = Plant(
    id="eol_y", name="eol_y", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=86.1, ons_names=["EOL_Y"],
)  # fmt: skip
DAY = pd.Timestamp("2026-01-10")
EXTRA = plants_d1.EXTRA_NWP_MODELS
HOURS = pd.date_range(
    pd.Timestamp("2025-03-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)
TINY = {
    "nhits": {
        "length": 48, "stride": 6, "lr": 0.01, "wd": 0.0, "dropout": 0.0, "batch": 64,
        "max_epochs": 3, "patience": 2, "seeds": 2, "hidden": 16, "layers": 2,
        "pools": [4, 2, 1], "freqs": [4, 2, 1],
    },
    "tft": {
        "length": 24, "stride": 24, "lr": 0.01, "wd": 0.0, "dropout": 0.0, "batch": 64,
        "max_epochs": 2, "patience": 2, "seeds": 2, "d": 8, "heads": 2,
    },
}  # fmt: skip
OUTPUT_COLUMNS = {
    "issue_date", "issued_at", "plant_id", "tech", "capacity_mw", "hour",
    "target_time", "horizon_h", "q10", "q50", "q90", "raw_q10", "raw_q90",
    "persistence", "clearsky_ghi", "nwp_version", "model_sha256",
    "model_trained_through", "calibrator", "served_by", "regime_flag",
    "inputs_sha256", "code_sha",
}  # fmt: skip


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
            frame[nwp_column(variable, version)] = rng.uniform(1, 10, len(valid))
    return frame


def _oni() -> pd.Series:
    months = pd.date_range("2024-01-31", "2026-01-31", freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


@functools.cache
def _trained():
    """LightGBM primary + GFS twin + the three members, trained once for the module."""
    gen, nwp = _gen(), _nwp()
    extras = {m: _nwp(i + 2) for i, m in enumerate(EXTRA)}
    frame, feats = plants_d1.plant_frame(WIND, gen, nwp, _oni(), extra_nwp=extras)
    gfs_frame, gfs_feats = plants_d1.plant_frame(WIND, gen, nwp, _oni())
    cut = obs_cutoff(DAY)
    train = frame[frame["target_time"] <= cut]
    meta = {"trained_through": str(cut), "plant_id": WIND.id, "bias": WIND_BIAS}
    primary = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    twin = D1QuantileModel(gfs_feats, params={"n_estimators": 20}).fit(
        gfs_frame[gfs_frame["target_time"] <= cut]
    )
    with mock.patch.dict(de.CONFIGS, TINY):
        members = {
            n: de.fit_member(n, train, gen, WIND.id, cut, features=feats)
            for n in de.MEMBERS
        }
    return gen, extras, frame, feats, train, primary, twin, members, meta


@pytest.fixture()
def ens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    gen, extras, frame, feats, train, primary, twin, members, meta = _trained()
    cache, models, log = tmp_path / "cache", tmp_path / "models", tmp_path / "log"
    cache.mkdir()
    gen.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / f"{WIND.id}.parquet", index=False
    )
    psha = primary.save(
        models / f"{WIND.id}.json.gz", meta={**meta, "nwp_extra": list(EXTRA)}
    )
    twin.save(models / f"{WIND.id}_gfs.json.gz", meta={**meta, "nwp_extra": []})
    manifest = de.save_ensemble(
        members,
        models,
        WIND.id,
        {"prod_sha256": psha, "trained_through": meta["trained_through"]},
    )
    raw = primary.predict(train)
    seed = pd.concat([train, raw], axis=1)
    seed[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]].to_parquet(
        plants_d1.seed_path(WIND.id, cache)
    )
    recent = seed[
        (seed["issue_date"] < DAY) & (seed["issue_date"] >= DAY - pd.Timedelta(days=40))
    ][["issue_date", "hour", "target_time"]].copy()
    truth = gen.reindex(pd.DatetimeIndex(recent["target_time"])).to_numpy()
    for member, bias in ((None, 6.0), ("ae", 2.0), ("nhits", -4.0), ("tft", 0.0)):
        hist = recent.assign(**{"q0.5": truth - bias})  # each has its own habit
        hist.to_parquet(plants_d1.raw_q50_path(WIND.id, cache, member))
    monkeypatch.setattr(forecast_plants, "refresh_plant_cache", lambda *a, **k: None)
    monkeypatch.setattr(forecast_plants, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(forecast_plants, "live_nwp_for_issue", lambda locs, i: _nwp())
    live = {"extras": dict(extras)}
    monkeypatch.setattr(
        forecast_plants,
        "live_extra_nwp",
        lambda locs, issue, wanted: {m: live["extras"].get(m) for m in wanted},
    )
    return {
        "kwargs": {"cache_dir": cache, "models_dir": models, "history_dir": log},
        "out": tmp_path / "out",
        "models": models,
        "cache": cache,
        "log": log,
        "live": live,
        "primary_sha": psha,
        "twin_sha": D1QuantileModel.load(models / f"{WIND.id}_gfs.json.gz").meta[
            "sha256"
        ],
        "manifest": manifest,
        "members": members,
        "gen": gen,
        "feats": feats,
        "primary": primary,
    }


def _run(ens: dict, out: str = "out") -> pd.DataFrame:
    return forecast_plants.run(DAY, [WIND], ens["out"] / out, **ens["kwargs"])


def _expected(ens: dict, names: tuple[str, ...]) -> np.ndarray:
    """The mixture of ``names`` built from the public pieces, independently of run()."""
    gen = ens["gen"][ens["gen"].index <= obs_cutoff(DAY)]
    today, _ = plants_d1.plant_frame(
        WIND, gen, _nwp(), _oni(), issue_dates=pd.DatetimeIndex([DAY]),
        extra_nwp={m: _nwp(i + 2) for i, m in enumerate(EXTRA)},
    )  # fmt: skip
    kw = ens["kwargs"]

    def fixed(raw: pd.DataFrame, member: str | None) -> np.ndarray:
        hist = forecast_plants._bias_history(
            WIND, DAY, gen, kw["cache_dir"], kw["history_dir"], member
        )
        out = forecast_plants._bias_correct_issue(
            WIND, DAY, today, raw, WIND_BIAS, hist
        )
        return out[de.Q3].to_numpy()

    prod = fixed(ens["primary"].predict(today), None)
    members = {
        n: fixed(
            de.predict_member(ens["members"][n], today, gen, WIND.id, WIND.capacity_mw),
            n,
        )
        for n in names
    }
    return de.mix_rows(prod, members)


def test_the_full_ensemble_issue_mixes_prod_and_members_and_keeps_the_schema(
    ens: dict,
) -> None:
    issued = _run(ens)
    names = de.MEMBERS
    want = _expected(ens, names)
    assert set(issued.columns) == OUTPUT_COLUMNS and len(issued) == 24
    assert np.allclose(
        issued["q50"], np.clip(want[:, 1], 0, WIND.capacity_mw), atol=1e-6
    )
    assert np.allclose(issued["raw_q10"], want[:, 0], atol=1e-6)
    shas = {n: ens["manifest"]["members"][n]["sha256"] for n in names}
    assert (
        issued["model_sha256"] == de.ensemble_sha256(ens["primary_sha"], shas)
    ).all()
    assert (issued["model_sha256"] != ens["primary_sha"]).all()
    assert (issued["served_by"] == "primary").all()


def test_the_members_are_not_corrected_with_the_lightgbm_history(ens: dict) -> None:
    # same members, but every history file is the LightGBM's: the median must move
    a = _run(ens, "a")
    for name in de.MEMBERS:
        shutil.copy(
            plants_d1.raw_q50_path(WIND.id, ens["kwargs"]["cache_dir"]),
            plants_d1.raw_q50_path(WIND.id, ens["kwargs"]["cache_dir"], name),
        )
    b = _run(ens, "b")
    assert not np.allclose(a["q50"], b["q50"])


def test_torch_missing_degrades_to_the_analog_ensemble_alone(
    ens: dict, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(de, "torch_available", lambda: False)
    with caplog.at_level("WARNING"):
        issued = _run(ens)
    assert forecast_plants.FALLBACK_MEMBERS in caplog.text
    assert "torch unavailable" in caplog.text
    ae = ens["manifest"]["members"]["ae"]["sha256"]
    assert (
        issued["model_sha256"] == de.ensemble_sha256(ens["primary_sha"], {"ae": ae})
    ).all()
    assert np.allclose(
        issued["q50"],
        np.clip(_expected(ens, ("ae",))[:, 1], 0, WIND.capacity_mw),
        atol=1e-6,
    )
    assert set(issued.columns) == OUTPUT_COLUMNS
    assert (issued["served_by"] == "fallback_l1").all()  # members dropped, not all


@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_a_missing_or_invalid_member_artifact_drops_only_that_member(
    ens: dict, damage: str, caplog: pytest.LogCaptureFixture
) -> None:
    path = de.member_path(ens["models"], WIND.id, "nhits")
    if damage == "delete":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:-20] + b"x" * 20)
    with caplog.at_level("WARNING"):
        issued = _run(ens)
    assert forecast_plants.FALLBACK_MEMBERS in caplog.text and "nhits" in caplog.text
    shas = {n: ens["manifest"]["members"][n]["sha256"] for n in ("ae", "tft")}
    assert (
        issued["model_sha256"] == de.ensemble_sha256(ens["primary_sha"], shas)
    ).all()
    assert np.allclose(
        issued["q50"],
        np.clip(_expected(ens, ("ae", "tft"))[:, 1], 0, WIND.capacity_mw),
        atol=1e-6,
    )
    assert (issued["served_by"] == "fallback_l1").all()


def test_a_member_that_fails_at_predict_time_is_dropped_not_fatal(
    ens: dict, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real = de.predict_member

    def flaky(member, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        if member.name == "tft":
            raise RuntimeError("boom")
        return real(member, *a, **k)

    monkeypatch.setattr(de, "predict_member", flaky)
    with caplog.at_level("WARNING"):
        issued = _run(ens)
    assert forecast_plants.FALLBACK_MEMBERS in caplog.text and "boom" in caplog.text
    shas = {n: ens["manifest"]["members"][n]["sha256"] for n in ("ae", "nhits")}
    assert (
        issued["model_sha256"] == de.ensemble_sha256(ens["primary_sha"], shas)
    ).all()
    assert (issued["served_by"] == "fallback_l1").all()


def test_no_member_at_all_is_the_lightgbm_issue_of_before(
    ens: dict, caplog: pytest.LogCaptureFixture
) -> None:
    mixed = _run(ens, "mixed")
    de.manifest_path(ens["models"], WIND.id).unlink()
    with caplog.at_level("WARNING"):
        issued = _run(ens, "alone")
    assert forecast_plants.FALLBACK_LGBM in caplog.text
    assert (issued["model_sha256"] == ens["primary_sha"]).all()
    assert (issued["served_by"] == "fallback_l2").all()
    assert set(issued.columns) == OUTPUT_COLUMNS
    assert list(issued.dtypes) == list(mixed.dtypes)  # same schema in every path
    gen = ens["gen"][ens["gen"].index <= obs_cutoff(DAY)]
    today, _ = plants_d1.plant_frame(
        WIND, gen, _nwp(), _oni(), issue_dates=pd.DatetimeIndex([DAY]),
        extra_nwp={m: _nwp(i + 2) for i, m in enumerate(EXTRA)},
    )  # fmt: skip
    hist = forecast_plants._bias_history(
        WIND, DAY, gen, ens["kwargs"]["cache_dir"], ens["kwargs"]["history_dir"]
    )
    lgbm = forecast_plants._bias_correct_issue(
        WIND, DAY, today, ens["primary"].predict(today), WIND_BIAS, hist
    )
    assert np.allclose(issued["q50"], lgbm["q0.5"].clip(0, WIND.capacity_mw))


def test_a_member_without_its_own_history_is_not_corrected_with_anothers(
    ens: dict, caplog: pytest.LogCaptureFixture
) -> None:
    plants_d1.raw_q50_path(WIND.id, ens["kwargs"]["cache_dir"], "tft").unlink()
    with caplog.at_level("WARNING"):
        issued = _run(ens)
    assert (
        forecast_plants.FALLBACK_MEMBERS in caplog.text
        and "raw_q50_eol_y_tft" in caplog.text
    )
    assert (issued["served_by"] == "fallback_l1").all()
    shas = {n: ens["manifest"]["members"][n]["sha256"] for n in ("ae", "nhits")}
    assert (
        issued["model_sha256"] == de.ensemble_sha256(ens["primary_sha"], shas)
    ).all()


def test_a_missing_extra_nwp_uses_the_gfs_only_twin_and_no_members(
    ens: dict, caplog: pytest.LogCaptureFixture
) -> None:
    mixed = _run(ens, "mixed")
    ens["live"]["extras"][EXTRA[0]] = None
    with caplog.at_level("WARNING"):
        issued = _run(ens, "gfs")
    assert forecast_plants.FALLBACK_GFS in caplog.text
    assert (issued["model_sha256"] == ens["twin_sha"]).all()
    assert (issued["served_by"] == "gfs_twin").all()
    assert set(issued.columns) == OUTPUT_COLUMNS
    assert list(issued.dtypes) == list(mixed.dtypes)


def test_a_replay_never_uses_members_trained_after_its_cut(
    ens: dict, caplog: pytest.LogCaptureFixture
) -> None:
    early = DAY - pd.Timedelta(days=5)  # the members were trained through DAY's cut
    with caplog.at_level("WARNING"):
        got = forecast_plants._load_members(WIND, early, ens["models"])
    assert got == {} and "newer than the cut" in caplog.text
    assert forecast_plants.FALLBACK_LGBM in caplog.text
    assert set(forecast_plants._load_members(WIND, DAY, ens["models"])) == set(
        de.MEMBERS
    )


def test_live_issues_append_each_members_median_to_its_own_history(ens: dict) -> None:
    def row(median: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"issue_date": [DAY], "hour": [0], "target_time": [DAY], "q0.5": [median]}
        )

    sink = {WIND.id: row(1.0), f"{WIND.id}/tft": row(2.0)}
    forecast_plants.append_raw_q50(sink, ens["kwargs"]["cache_dir"])
    prod = pd.read_parquet(plants_d1.raw_q50_path(WIND.id, ens["kwargs"]["cache_dir"]))
    tft = pd.read_parquet(
        plants_d1.raw_q50_path(WIND.id, ens["kwargs"]["cache_dir"], "tft")
    )
    assert prod.loc[prod["issue_date"] == DAY, "q0.5"].tolist() == [1.0]
    assert tft.loc[tft["issue_date"] == DAY, "q0.5"].tolist() == [2.0]


def test_the_ensemble_issue_never_fails_the_job_on_a_non_finite_member(
    ens: dict, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    real = de.predict_member

    def nan_ae(member, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        out = real(member, *a, **k)
        return out * np.nan if member.name == "ae" else out

    monkeypatch.setattr(de, "predict_member", nan_ae)
    with caplog.at_level("WARNING"):
        issued = _run(ens)
    assert "non-finite" in caplog.text
    assert issued[["q10", "q50", "q90"]].notna().all().all()


# --------------------------------------------------------------------------- #
# plants_d1: history files, mixture glue, refit artifacts, archive policy
# --------------------------------------------------------------------------- #


def test_member_histories_have_their_own_file(tmp_path: Path) -> None:
    base = plants_d1.raw_q50_path("eol_y", tmp_path)
    assert base.name == "raw_q50_eol_y.parquet"
    assert (
        plants_d1.raw_q50_path("eol_y", tmp_path, "tft").name
        == "raw_q50_eol_y_tft.parquet"
    )


def test_mix_with_members_corrects_each_member_with_its_own_errors(
    tmp_path: Path,
) -> None:
    days = pd.date_range("2026-01-01", periods=20, freq="D")
    rows = pd.DataFrame(
        {"issue_date": np.repeat(days, 24), "hour": np.tile(range(24), 20)}
    )
    rows["target_time"] = (rows["issue_date"] + pd.Timedelta(days=1)).dt.tz_localize(
        FORTALEZA_TZ
    )
    rows["y"] = 50.0
    prod = rows.assign(**{"q0.1": 40.0, "q0.5": 50.0, "q0.9": 60.0})  # no bias to fix
    ae = rows.assign(**{"q0.1": 30.0, "q0.5": 40.0, "q0.9": 50.0})  # 10 MW low always
    members = {"ae": ae[de.Q3]}
    out = plants_d1.mix_with_members(
        WIND, prod, members, WIND_BIAS, tmp_path, write_history=True
    )
    last = out[out["issue_date"] == days[-1]]
    # ae after its own correction: 40 + 0.5 x 10 = 45; mixture 0.2 x 50 + 0.8 x 45
    assert np.allclose(last["q0.5"], 0.2 * 50 + 0.8 * 45)
    assert plants_d1.raw_q50_path(WIND.id, tmp_path, "ae").exists()
    first = out[out["issue_date"] == days[0]]  # no history yet: mixture of the raw
    assert np.allclose(first["q0.5"], 0.2 * 50 + 0.8 * 40)


def test_refit_ensemble_writes_verifiable_artifacts_and_archives_only_what_issued(
    ens: dict, tmp_path: Path
) -> None:
    gen, _, frame, feats, train, primary, _, members, _ = _trained()
    models, archive, log = tmp_path / "m", tmp_path / "a", tmp_path / "log"
    log.mkdir()
    month = pd.Timestamp("2026-01-01")
    with mock.patch.dict(de.CONFIGS, TINY):
        plants_d1.refit_ensemble(
            WIND, frame, feats, gen, month, "p1", models, archive, log
        )
        first = json.loads(de.manifest_path(models, WIND.id).read_text())
        assert not archive.exists()  # nothing outgoing yet
        got, skipped = de.load_ensemble(models, WIND.id)
        assert set(got) == set(de.MEMBERS) and not skipped
        assert first["prod_sha256"] == "p1" and first["issue_month"] == "2026-01-01"
        # a second refit while the first never issued a log: not archived
        plants_d1.refit_ensemble(
            WIND, frame, feats, gen, month, "p2", models, archive, log
        )
        assert not archive.exists()
        # ...but once a locked log carries the sha of (a subset of) the outgoing set
        second = json.loads(de.manifest_path(models, WIND.id).read_text())
        shas = {n: e["sha256"] for n, e in second["members"].items()}
        used = de.ensemble_sha256("p2", {"ae": shas["ae"]})  # a degraded day
        pd.DataFrame({"plant_id": [WIND.id], "model_sha256": [used]}).to_parquet(
            log / "D+1_2026-01-10.parquet"
        )
        plants_d1.refit_ensemble(
            WIND, frame, feats, gen, month, "p3", models, archive, log
        )
    names = sorted(p.name for p in archive.iterdir())
    assert len([n for n in names if n.endswith(".npz")]) == 3
    assert any(
        n.startswith(f"{WIND.id}_ensemble_") and n.endswith(".json") for n in names
    )
    assert all(shas[n][:12] in "".join(names) for n in shas)


def test_backtest_summary_carries_the_rmse_of_the_median() -> None:
    row = {"skill": 0.3, "skill_ci": (0.2, 0.4), "cover": 0.8, "crpss": 0.2}
    res = {
        "n_days": 10,
        "range": (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-10")),
        "rows": {"model_b": row},
        "rmse_mw": 17.6,
    }
    out = plants_d1.backtest_summary({"eol_y": res})
    assert out["plants"]["eol_y"]["rmse_mw"] == 17.6
    del res["rmse_mw"]  # results of the other stages (no ensemble) keep the old shape
    assert (
        "rmse_mw" not in plants_d1.backtest_summary({"eol_y": res})["plants"]["eol_y"]
    )


def test_the_ensemble_reads_only_columns_the_live_frame_has(ens: dict) -> None:
    gen = ens["gen"][ens["gen"].index <= obs_cutoff(DAY)]
    today, feats = plants_d1.plant_frame(
        WIND, gen, _nwp(), _oni(), issue_dates=pd.DatetimeIndex([DAY]),
        extra_nwp={m: _nwp(i + 2) for i, m in enumerate(EXTRA)},
    )  # fmt: skip
    assert set(de.required_columns(WIND.id)) <= set(today.columns)
    assert set(de.ws_cols(WIND.id)) <= set(today.columns)
    assert set(de.nn_cov_cols(WIND.id)) <= set(feats) | {
        "clearsky_ghi",
        "doy_sin",
        "doy_cos",
        "dow",
        "hol_today",
    }
    assert de.complete_rows(today, WIND.id).all()
    assert de.MODELS[1:] == tuple(EXTRA)  # the order the Analog Ensemble weights follow


def test_the_explanation_rebuilds_the_ensemble_q50_it_explains(
    ens: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue = bias-corrected LightGBM mixed with the members; the explanation used
    to redo the bare LightGBM (8.9 MW off in prod) and dropped the key variables."""
    issued = _run(ens)
    fe = forecast_explain
    monkeypatch.setattr(fe, "live_nwp_for_issue", lambda *a, **k: _nwp())
    monkeypatch.setattr(
        fe,
        "live_extra_nwp",
        lambda locs, issue, wanted: {m: ens["live"]["extras"][m] for m in wanted},
    )
    monkeypatch.setattr(fe, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(fe, "fetch_direction", lambda p, d, h: np.full(len(h), 80.0))
    monkeypatch.setattr(fe, "fetch_previous_runs", lambda *a, **k: _nwp())
    monkeypatch.setattr(
        fe, "_now", lambda: pd.Timestamp("2026-01-10 14:00", tz=FORTALEZA_TZ)
    )
    kw = ens["kwargs"]
    got = fe.run(
        DAY,
        [WIND],
        ens["out"] / "explain",
        cache_dir=kw["cache_dir"],
        models_dir=kw["models_dir"],
        official_dir=ens["out"] / "out",
    )
    p = got["plants"][WIND.id]
    bare = ens["primary"].predict(
        plants_d1.plant_frame(
            WIND, ens["gen"], _nwp(), _oni(), issue_dates=pd.DatetimeIndex([DAY]),
            extra_nwp={m: _nwp(i + 2) for i, m in enumerate(EXTRA)},
        )[0]
    )["q0.5"].clip(0, WIND.capacity_mw)  # fmt: skip
    assert np.abs(bare.to_numpy() - issued["q50"].to_numpy()).max() > 0.05
    assert p["reconstrucao_erro_max_mw"] <= forecast_explain.RECON_TOL_MW
    assert p["variaveis"] and not any("omitidas" in w for w in got["avisos"])
    assert any("LightGBM" in w for w in got["avisos"])  # only its share is explained


# --------------------------------------------------------------------------- #
# Input snapshot and replay
# --------------------------------------------------------------------------- #


def _replay(ens: dict, tmp_path: Path, **kwargs) -> tuple[pd.DataFrame, bool | None]:  # noqa: ANN003
    return forecast_plants.replay(
        DAY,
        tmp_path / "replay",
        log_dir=ens["out"] / "out",
        cache_dir=ens["cache"],
        models_dir=ens["models"],
        **kwargs,
    )


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("a replay from a snapshot must not touch the network")

    for name in ("live_nwp_for_issue", "fetch_oni", "live_extra_nwp"):
        monkeypatch.setattr(forecast_plants, name, boom)
    monkeypatch.setattr(forecast_plants, "refresh_plant_cache", boom)


def test_the_issue_records_its_inputs_and_artifacts(ens: dict) -> None:
    import replay_inputs as ri

    issued = _run(ens)
    (sha,) = issued["inputs_sha256"].unique()
    snapshot = ri.locate(ens["out"] / "out" / "inputs", DAY, sha)
    assert snapshot is not None and snapshot.name == "2026-01-10_plants.parquet"
    inputs = ri.load(snapshot, sha)
    art = inputs.meta["artifacts"][WIND.id]
    assert art["prod"] == ens["primary_sha"] and art["twin"] == ens["twin_sha"]
    assert set(art["members"]) == set(de.MEMBERS)
    assert set(inputs.extra) == set(EXTRA)
    assert (inputs.series[WIND.id].index <= obs_cutoff(DAY)).all()


def test_the_issue_records_the_libraries_and_the_lock_hash(ens: dict) -> None:
    import hashlib
    from importlib import metadata

    import replay_inputs as ri

    (sha,) = _run(ens)["inputs_sha256"].unique()
    snapshot = ri.locate(ens["out"] / "out" / "inputs", DAY, sha)
    assert snapshot is not None
    meta = ri.load(snapshot, sha).meta
    lock = Path(__file__).parents[2] / "constraints.txt"
    assert meta["lock_sha256"] == hashlib.sha256(lock.read_bytes()).hexdigest()
    for lib in ("lightgbm", "numpy", "pandas", "torch"):
        assert meta["libs"][lib] == metadata.version(lib), lib


def test_replay_is_bit_for_bit_after_the_cache_the_network_and_the_refit_change(
    ens: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged = _run(ens)
    # the ONS cache is revised, the live NWP is gone, a refit replaced every artifact
    revised = ens["gen"] * 1.02 + 1.0
    revised.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        ens["cache"] / f"{WIND.id}.parquet", index=False
    )
    archive = ens["models"].parent / "archive"
    archive.mkdir()
    for path in ens["models"].glob("*.json.gz"):
        sha = D1QuantileModel.load(path).meta["sha256"]
        shutil.copyfile(
            path, archive / f"{path.name.removesuffix('.json.gz')}_{sha[:12]}.json.gz"
        )
    for name in de.MEMBERS:
        entry = ens["manifest"]["members"][name]
        src = ens["models"] / entry["file"]
        shutil.copyfile(
            src, archive / f"{WIND.id}_ens_{name}_{entry['sha256'][:12]}.npz"
        )
        src.unlink()  # not active any more: only the archive has it
    for path in ens["models"].glob("*.json.gz"):
        path.unlink()
    _forbid_network(monkeypatch)
    replayed, exact = _replay(ens, tmp_path)
    assert exact is True
    pd.testing.assert_frame_equal(replayed, logged, check_exact=True)


def test_replay_reports_when_the_code_would_change_the_numbers(
    ens: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(ens)
    real = D1QuantileModel.predict
    monkeypatch.setattr(
        D1QuantileModel, "predict", lambda self, f: real(self, f) * (1 + 1e-12)
    )
    _, exact = _replay(ens, tmp_path)
    assert exact is False


def test_replay_of_a_log_without_snapshot_is_left_to_the_caller(
    ens: dict, tmp_path: Path
) -> None:
    logged = _run(ens)
    old = logged.drop(columns=["inputs_sha256", "code_sha"])
    old.to_parquet(forecast_plants.forecast_path(DAY, ens["out"] / "out"))
    replayed, exact = _replay(ens, tmp_path)
    assert exact is None and replayed.empty


def test_replay_refuses_an_altered_snapshot_or_a_missing_artifact(
    ens: dict, tmp_path: Path
) -> None:
    import replay_inputs as ri

    _run(ens)
    (ens["models"] / f"{WIND.id}.json.gz").unlink()
    with pytest.raises(ri.SnapshotError, match="no artifact with sha256"):
        _replay(ens, tmp_path)
    snap = ens["out"] / "out" / "inputs" / "2026-01-10_plants.parquet"
    blob = snap.read_bytes()
    snap.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ri.SnapshotError, match="missing or altered"):
        _replay(ens, tmp_path)


# --- promotion gate of the ensemble --------------------------------------------------

ACTIVE_MONTH = pd.Timestamp("2025-12-01")  # the ensemble in service: trained to Nov 30
MONTH = pd.Timestamp("2026-01-01")  # the refit under test: cutoff Dec 31 23:00


def _install_active(
    models: Path, *, corrupt: bool = False, libs: dict[str, str] | None = None
) -> dict:
    """Write the ensemble in service (trained through ``ACTIVE_MONTH``'s cutoff), on
    the clean labels or on labels +100 MW off (a bad ensemble). ``libs``: the library
    versions its manifest records (``_ensemble_meta`` does; here only on request)."""
    gen, _, frame, feats, *_ = _trained()
    cut = obs_cutoff(ACTIVE_MONTH)
    train = frame[
        (frame["issue_date"] >= plants_d1.NWP_TRAIN_START)
        & (frame["target_time"] <= cut)
    ]
    if corrupt:
        train = train.assign(y=train["y"] + 100.0)
    with mock.patch.dict(de.CONFIGS, TINY):
        members = {
            n: de.fit_member(n, train, gen, WIND.id, cut, features=feats)
            for n in de.MEMBERS
        }
    return de.save_ensemble(
        members,
        models,
        WIND.id,
        {
            "issue_month": str(ACTIVE_MONTH.date()),
            "trained_through": str(cut),
            "prod_sha256": "p0",
            **({"libs": libs} if libs else {}),
        },
    )


def _refit(models: Path, tmp_path: Path, *, bad_labels: bool = False, **kw):
    """The refit of ``MONTH``; ``bad_labels``: the labels before the active's cutoff
    are +100 MW off, so the candidate recipe is trained on corrupted data."""
    gen, _, frame, feats, *_ = _trained()
    if bad_labels:
        old = frame["target_time"] <= obs_cutoff(ACTIVE_MONTH)
        frame = frame.assign(y=frame["y"].where(~old, frame["y"] + 100.0))
    log = tmp_path / "log"
    log.mkdir(exist_ok=True)
    with mock.patch.dict(de.CONFIGS, TINY):
        return plants_d1.refit_ensemble(
            WIND, frame, feats, gen, MONTH, "p1", models, tmp_path / "arch", log, **kw
        )


def _snapshot(models: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(models.glob(f"{WIND.id}_ens*"))}


def test_a_worse_ensemble_is_rejected_the_active_stays_and_the_candidate_is_archived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    models = tmp_path / "models"
    _install_active(models)
    summary = tmp_path / "summary.txt"
    monkeypatch.setenv("REFIT_SUMMARY_FILE", str(summary))
    before = _snapshot(models)
    decision = _refit(models, tmp_path, bad_labels=True)
    assert decision["decision"] == "rejected" and decision["evaluated"] is True
    assert decision["rmse"]["ci95"][0] > 0
    after = _snapshot(models)
    # the members in service are byte for byte the same files; the manifest keeps
    # them and only follows the LightGBM that is now in place, and records the gate
    for name in before:
        if name.endswith(".npz"):
            assert after[name] == before[name]
    kept = json.loads(after[f"{WIND.id}_ensemble.json"])
    old = json.loads(before[f"{WIND.id}_ensemble.json"])
    assert kept["members"] == old["members"]
    assert kept["trained_through"] == old["trained_through"]
    assert kept["prod_sha256"] == "p1" and kept["prod_sha256_before"] == ["p0"]
    assert kept["last_gate"]["decision"] == "rejected"
    got, skipped = de.load_ensemble(models, WIND.id)
    assert set(got) == set(de.MEMBERS) and not skipped
    # the candidate is kept for the audit, with the decision in its manifest
    arch = tmp_path / "arch"
    copies = [p for p in arch.glob(f"{WIND.id}_ensemble_*.json")]
    assert len(copies) == 1
    rejected = json.loads(copies[0].read_text())
    assert rejected["promotion"]["decision"] == "rejected"
    assert len(list(arch.glob(f"{WIND.id}_ens_*.npz"))) == 3
    shas = {e["sha256"][:12] for e in rejected["members"].values()}
    assert shas.isdisjoint({e["sha256"][:12] for e in old["members"].values()})
    assert {p.name.split("_")[-1][:12] for p in arch.glob("*.npz")} == shas
    # card with the decision, warning for the operator, line for the summary
    (card,) = (tmp_path / "cards").glob(f"{WIND.id}_ensemble_*.md")
    text = card.read_text()
    assert "rejected" in text and "RMSE" in text and "Hash dos dados de treino" in text
    assert missing_card_labels(text) == []
    out = capsys.readouterr().out
    assert "::warning::" in out and f"{WIND.id}_ensemble rejeitado" in out
    assert f"{WIND.id}_ensemble rejeitado" in summary.read_text()


def test_an_equal_ensemble_is_promoted_with_the_decision_and_the_data_hash(
    tmp_path: Path,
) -> None:
    models = tmp_path / "models"
    _install_active(models)
    old = json.loads(de.manifest_path(models, WIND.id).read_text())
    decision = _refit(models, tmp_path)
    assert decision["decision"] == "promoted" and decision["evaluated"] is True
    # the shadow is the active's own recipe on the active's own rows: the same numbers
    assert decision["rmse"]["rel_change"] == pytest.approx(0, abs=1e-9)
    assert decision["n_days"] == 31
    manifest = json.loads(de.manifest_path(models, WIND.id).read_text())
    assert manifest["promotion"] == decision
    assert manifest["trained_through"] == str(obs_cutoff(MONTH))
    assert manifest["members"] != old["members"]
    assert manifest["prod_sha256"] == "p1" and "last_gate" not in manifest
    got, _ = de.load_ensemble(models, WIND.id)
    hashes = {m.meta["train_data_sha256"] for m in got.values()}
    assert hashes == {manifest["train_data_sha256"]} and len(next(iter(hashes))) == 64
    (card,) = (tmp_path / "cards").glob(f"{WIND.id}_ensemble_*.md")
    assert f"`{manifest['train_data_sha256']}`" in card.read_text()
    assert missing_card_labels(card.read_text()) == []
    assert not (tmp_path / "arch").exists() or not list(
        (tmp_path / "arch").glob("*_ensemble_*.json")
    )  # nothing rejected; the outgoing set never issued a log


def test_a_better_ensemble_replaces_a_bad_one(tmp_path: Path) -> None:
    models = tmp_path / "models"
    _install_active(models, corrupt=True)
    decision = _refit(models, tmp_path)
    assert decision["decision"] == "promoted"
    assert decision["rmse"]["rel_change"] < -0.05
    manifest = json.loads(de.manifest_path(models, WIND.id).read_text())
    assert manifest["trained_through"] == str(obs_cutoff(MONTH))


def test_force_promote_replaces_the_active_even_if_the_gate_rejects(
    tmp_path: Path,
) -> None:
    models = tmp_path / "models"
    _install_active(models)
    decision = _refit(models, tmp_path, bad_labels=True, force=True)
    assert decision["decision"] == "promoted" and decision["forced"] is True
    assert decision["gate_decision"] == "rejected"
    manifest = json.loads(de.manifest_path(models, WIND.id).read_text())
    assert manifest["promotion"]["forced"] is True


def test_an_unreadable_active_ensemble_cannot_be_compared_and_is_replaced(
    tmp_path: Path,
) -> None:
    models = tmp_path / "models"
    _install_active(models)
    de.member_path(models, WIND.id, "tft").unlink()
    decision = _refit(models, tmp_path)
    assert decision["decision"] == "promoted" and decision["evaluated"] is False
    assert "ilegível" in decision["reason"] and "tft" in decision["reason"]


def test_a_kept_ensemble_still_archives_when_it_is_later_replaced(
    tmp_path: Path,
) -> None:
    """The LightGBM in place changed while the members were kept: logs issued since
    carry the sha of (new LightGBM, old members); the outgoing set is still found."""
    models, arch, log = tmp_path / "m", tmp_path / "a", tmp_path / "log"
    log.mkdir()
    _install_active(models)
    path = de.manifest_path(models, WIND.id)
    manifest = json.loads(path.read_text())
    shas = {n: e["sha256"] for n, e in manifest["members"].items()}
    manifest.update(prod_sha256="p1", prod_sha256_before=["p0"])
    path.write_text(json.dumps(manifest))
    for prod in ("p0", "p1"):  # issued under either LightGBM
        sha = de.ensemble_sha256(prod, shas)
        pd.DataFrame({"plant_id": [WIND.id], "model_sha256": [sha]}).to_parquet(
            log / f"D+1_{prod}.parquet"
        )
        assert plants_d1.archive_outgoing_ensemble(WIND.id, models, arch, log)
        for f in arch.glob("*"):
            f.unlink()
    pd.DataFrame({"plant_id": [WIND.id], "model_sha256": ["x"]}).to_parquet(
        log / "D+1_p0.parquet"
    )
    (log / "D+1_p1.parquet").unlink()
    manifest["prod_sha256_before"] = []  # without the history it is not found
    path.write_text(json.dumps(manifest))
    assert plants_d1.archive_outgoing_ensemble(WIND.id, models, arch, log) == []


# --- the gate's shadow is the active member when it would be the same training -------


def _libs(**over: str) -> dict[str, str]:
    return {"numpy": np.__version__, "torch": torch.__version__, **over}


def _refit_counting(models: Path, root: Path, **kw) -> tuple[dict, int]:
    """``_refit`` into ``root``; the decision and how many members were trained."""
    root.mkdir(exist_ok=True)
    with mock.patch.object(de, "fit_member", wraps=de.fit_member) as fit:
        decision = _refit(models, root, **kw)
    return decision, fit.call_count


def test_the_shadow_is_the_active_members_and_the_decision_is_the_retrained_ones(
    tmp_path: Path,
) -> None:
    kept, again = tmp_path / "kept", tmp_path / "again"
    _install_active(kept / "models", libs=_libs())
    _install_active(again / "models")  # no libs recorded: nothing can be reused
    reused, n_reused = _refit_counting(kept / "models", kept)
    retrained, n_retrained = _refit_counting(again / "models", again)
    assert (n_reused, n_retrained) == (3, 6)  # the candidate's three, + the shadow's
    assert set(reused["shadow"].values()) == {"reaproveitado"}
    assert all(v.startswith("retreinado") for v in retrained["shadow"].values())
    # same predictions: reusing or retraining gives the very same judgement
    for key in ("rmse", "crps", "coverage", "n_days", "n_hours", "decision"):
        assert reused[key] == retrained[key], key
    (card,) = (kept / "cards").glob(f"{WIND.id}_ensemble_*.md")
    assert "Shadow do portão" in card.read_text()
    assert missing_card_labels(card.read_text()) == []


@pytest.mark.parametrize(
    ("what", "why"),
    [
        ("numpy", "versão de numpy"),
        ("torch", "versão de torch"),
        ("no_libs", "não registra as versões"),
        ("cfg", "configuração diferente"),
        ("data", "dados de treino diferentes"),
    ],
)
def test_the_shadow_is_retrained_when_anything_in_the_key_differs(
    tmp_path: Path, what: str, why: str
) -> None:
    libs = _libs(**{what: "0.0"} if what in ("numpy", "torch") else {})
    _install_active(tmp_path / "models", libs=None if what == "no_libs" else libs)
    tiny = {**TINY, "tft": {**TINY["tft"], "d": 16}} if what == "cfg" else TINY
    with mock.patch.object(de, "fit_member", wraps=de.fit_member) as fit:
        gen, _, frame, feats, *_ = _trained()
        if what == "data":
            old = frame["target_time"] <= obs_cutoff(ACTIVE_MONTH)
            frame = frame.assign(y=frame["y"].where(~old, frame["y"] + 1.0))
        log = tmp_path / "log"
        log.mkdir()
        with mock.patch.dict(de.CONFIGS, tiny):
            decision = plants_d1.refit_ensemble(
                WIND, frame, feats, gen, MONTH, "p1", tmp_path / "models",
                tmp_path / "arch", log,
            )  # fmt: skip
    assert fit.call_count >= 4
    assert why in " ".join(decision["shadow"].values())
    if what in ("numpy", "no_libs", "data"):  # nothing at all can be reused
        assert "reaproveitado" not in decision["shadow"].values()
    else:  # torch: only the numpy ae stays; cfg: only the tft is retrained
        assert "reaproveitado" in decision["shadow"].values()


def test_the_data_hash_without_fitting_is_the_one_fit_member_records() -> None:
    gen, _, frame, feats, train, _, _, members, meta = _trained()
    cut = pd.Timestamp(meta["trained_through"])
    got = shadow_reuse.member_data_sha256(train, gen, WIND.id, cut, feats)
    assert {m.meta["train_data_sha256"] for m in members.values()} == {got}


def test_the_ensemble_manifest_records_the_skew_guard(monkeypatch) -> None:  # noqa: ANN001
    from types import SimpleNamespace

    monkeypatch.setenv("SKEW_GUARD", "network_error")
    monkeypatch.setenv("GITHUB_RUN_ID", "9")
    member = SimpleNamespace(
        meta={"n_train_rows": 1, "train_data_sha256": "x", "torch": "2"}
    )
    train = pd.DataFrame(
        {"y": [1.0], "scale": [1.0], "target_time": [pd.Timestamp("2025-06-30")]}
    )
    meta = plants_d1._ensemble_meta(  # noqa: SLF001
        SimpleNamespace(id="p"),
        train,
        dict.fromkeys(de.MEMBERS, member),
        pd.Timestamp("2025-07-01"),
        "sha",
        {"decision": "promoted"},
    )
    assert meta["skew_guard"] == {"status": "network_error", "run_id": "9"}
