# ruff: noqa: F811
"""ne_points (docs/results/ne_nwp_points.md, H50): the NE wind shadow with the 9
regional indices of the 18 SIGA wind-farm points, an artifact of its own, wind only.

Same promises as ne_aifs: production is untouched (bit for bit, even when the shadow's
input is missing), the shadow replays bit for bit from the snapshot, and a missing NWP
is never invented."""

from __future__ import annotations

import re
import shutil
import sys
from datetime import date
from pathlib import Path

import forecast_daily
import numpy as np
import pandas as pd
import pytest
import shadow
import train_shadow
from test_forecast_daily import (  # noqa: F401 -- fixtures + helpers of the NE tests
    CAPACITY,
    DAY,
    HOURS,
    _forbid_network,
    _gen,
    _nwp,
    _oni,
    _revise_store,
    trained,
    workspace,
)
from test_shadow import (
    _no_snapshot_hash,
    _run,
    _shadow_file,
    _snapshot,
    _variant,
    assert_write_once,
    drop_production_log,
)

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.operational import obs_cutoff
from data.sources import open_meteo
from data.sources.open_meteo import NWP_VARIABLES, nwp_column
from evaluation.promotion import missing_card_labels
from models.d1 import D1QuantileModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_nwp_points as pts  # noqa: E402

POINTS = "ne_points"
BASE = ("ne_bias", "ne_level")
ALL = (*BASE, POINTS)
MODELS = pts.MODELS  # gfs_global, ecmwf_ifs025, icon_global
EXTRAS = ("ecmwf_ifs025", "icon_global")
COLS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]


def _points_nwp(seed: int) -> pd.DataFrame:
    """A live-shaped frame of the 18 points: all variables, versions 1 and 2."""
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=3), freq="1h"
    )
    rng = np.random.default_rng(seed)
    parts = []
    for point in pts.POINTS:
        part = pd.DataFrame({"timestamp": valid, "location_id": point.id})
        for variable in NWP_VARIABLES:
            for version in (1, 2):
                part[nwp_column(variable, version)] = rng.uniform(0, 10, len(valid))
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _frames(seed: int) -> dict[str, pd.DataFrame]:
    """What the fake Open-Meteo returns per model: the extras' NE sites, the points."""
    out: dict = {m: _nwp(seed=seed + i) for i, m in enumerate(EXTRAS)}
    out.update(
        {f"points:{m}": _points_nwp(seed + 10 + i) for i, m in enumerate(MODELS)}
    )
    return out


@pytest.fixture(scope="module")
def trained_points(trained: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``eol_points`` (production features + the 9 indices) and its seed."""
    root = tmp_path_factory.mktemp("points")
    frames = _frames(30)
    idx = {m: pts.regional_index(frames[f"points:{m}"]) for m in MODELS}
    extras = {m: frames[m] for m in EXTRAS}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pts, "fetch_oni", lambda **k: _oni())
        frame, _, feats = pts.build_points_frame(
            Settings(_env_file=None), _gen("eol"), trained["nwp"], extras, idx
        )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {
        "trained_through": str(obs_cutoff(DAY)),
        "tech": "eol",
        "nwp_extra": list(EXTRAS),
    }
    model.save(root / "eol_points.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[COLS].to_parquet(root / "eol_points_seed.parquet")
    return {"dir": root, "frames": frames, "features": feats, "frame": frame}


@pytest.fixture()
def points_ws(
    workspace: dict, trained_points: dict, monkeypatch: pytest.MonkeyPatch
) -> dict:
    """The NE workspace with ne_points active and a live Open-Meteo to fetch from."""
    shutil.copytree(trained_points["dir"], workspace["models"] / "shadow")
    state: dict = {"calls": [], "frames": dict(trained_points["frames"])}

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        state["calls"].append((model, grouped, len(locations)))
        if model is None:
            return workspace["nwp"]
        key = f"points:{model}" if len(locations) == len(pts.POINTS) else model
        frame = state["frames"][key]
        if isinstance(frame, Exception):
            raise frame
        return frame

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in BASE] + [
        shadow.Variant(
            POINTS, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("eol",)
        )
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    return {**workspace, "state": state}


def _production_without_points(
    ws: dict, monkeypatch: pytest.MonkeyPatch
) -> pd.DataFrame:
    shutil.rmtree(ws["out"])
    started = [_variant(n) for n in BASE]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    out = _run(ws)
    shutil.rmtree(ws["out"])
    return out


def test_the_registry_declares_ne_points_wind_only_from_the_next_day() -> None:
    variant = {v.name: v for v in shadow.load_registry()}[POINTS]
    assert variant.scope == "ne" and variant.status == "active"
    assert variant.techs == ("eol",)
    assert variant.start == pd.Timestamp("2026-10-18")
    assert "docs/results/ne_nwp_points.md" in variant.description
    assert POINTS in shadow.BUILDERS and POINTS in shadow.RECIPES
    assert shadow.RECIPES[POINTS].own_seed
    # ne_points_reg_bag (H103) reads the same points: one fetch for both
    # ne_chronos_c9 (H126) reads the same 18 points: one fetch for the three
    assert shadow.SHADOW_POINTS == {
        POINTS: MODELS,
        "ne_points_reg_bag": MODELS,
        "ne_chronos_c9": MODELS,
    }
    assert shadow.SHADOW_ARTIFACT[POINTS] == "eol_points"


def test_the_pinned_points_are_what_the_live_fetch_asks() -> None:
    locations = shadow.point_locations()
    assert [loc.location_id for loc in locations] == [p.id for p in pts.POINTS]
    assert len(locations) == 18


def test_ne_points_is_issued_next_to_production_from_the_same_snapshot(
    points_ws: dict,
) -> None:
    prod = _run(points_ws)
    logged = pd.read_parquet(_shadow_file(points_ws, POINTS))
    assert list(logged.columns) == [*prod.columns, "variant"]
    assert (logged["variant"] == POINTS).all()
    assert (logged["tech"] == "eol").all() and len(logged) == 24  # wind only
    eol = prod[prod["tech"] == "eol"].reset_index(drop=True)
    for col in ("issue_date", "hour", "target_time", "inputs_sha256", "issued_at"):
        assert logged[col].equals(eol[col])
    mine = D1QuantileModel.load(points_ws["models"] / "shadow" / "eol_points.json.gz")
    assert (logged["model_sha256"] == mine.meta["sha256"]).all()
    assert mine.meta["sha256"] not in set(prod["model_sha256"])
    assert not logged["q50"].equals(eol["q50"])
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()
    assert logged["q90"].max() <= CAPACITY["EOL"] and logged["q10"].min() >= 0
    assert set(mine.features) >= set(pts.index_features())


def test_the_points_cost_one_grouped_request_set_per_model_and_land_in_the_snapshot(
    points_ws: dict,
) -> None:
    prod = _run(points_ws)
    calls = [c for c in points_ws["state"]["calls"] if c[2] == len(pts.POINTS)]
    assert sorted(calls) == sorted((m, True, 18) for m in MODELS)  # once each, grouped
    snap = _snapshot(points_ws, prod)
    for m in MODELS:
        frame = snap.extra[f"points:{m}"]
        assert set(frame["location_id"]) == {p.id for p in pts.POINTS}
    assert set(snap.extra) == {*EXTRAS, *[f"points:{m}" for m in MODELS]}
    assert set(snap.nwp["location_id"]) == {"fortaleza", "mossoro", "caetite"} | {
        "juazeiro",
        "petrolina",
    }  # production's frame did not take the points in


def test_the_ne_points_log_is_write_once(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_write_once(
        monkeypatch,
        _shadow_file(points_ws, POINTS),
        POINTS,
        lambda i: _run(points_ws),
        lambda: drop_production_log(points_ws),
    )


def test_production_is_the_same_with_and_without_ne_points(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served rows bit for bit the same; only ``inputs_sha256`` moves (the snapshot
    now carries the points)."""
    with_points = _run(points_ws)
    without = _production_without_points(points_ws, monkeypatch)
    assert _no_snapshot_hash(with_points, without)
    assert with_points["inputs_sha256"].iloc[0] != without["inputs_sha256"].iloc[0]


@pytest.mark.parametrize("why", ["fetch_fails", "one_model_fails", "gap"])
def test_without_the_points_there_is_no_ne_points_and_production_is_intact(
    points_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    why: str,
) -> None:
    """A missing run, or a hole in one point, is not filled: no shadow that day, only a
    ``::warning::``; production and the other shadows run."""
    frames = points_ws["state"]["frames"]
    if why == "fetch_fails":
        for m in MODELS:
            frames[f"points:{m}"] = SourceError("open-meteo down")
    elif why == "one_model_fails":
        frames["points:icon_global"] = SourceError("open-meteo down")
    else:
        gap = frames["points:gfs_global"].copy()
        hole = (gap["location_id"] == "wp08") & (gap["timestamp"].dt.hour == 14)
        for version in (1, 2):
            gap.loc[hole, nwp_column("wind_speed_100m", version)] = np.nan
        frames["points:gfs_global"] = gap
    prod = _run(points_ws)
    out = capsys.readouterr().out
    assert (points_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").exists()
    assert not _shadow_file(points_ws, POINTS).exists()
    assert "::warning::" in out and POINTS in out
    assert all(_shadow_file(points_ws, n).exists() for n in BASE)
    if why == "one_model_fails":  # the snapshot says it was missing, not that it was 0
        assert _snapshot(points_ws, prod).extra["points:icon_global"] is None
    assert _no_snapshot_hash(prod, _production_without_points(points_ws, monkeypatch))


def test_a_crash_in_the_points_fetch_cannot_stop_production(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    points_ws["state"]["frames"]["points:gfs_global"] = RuntimeError("anything at all")
    prod = _run(points_ws)
    assert len(prod) == 48 and not _shadow_file(points_ws, POINTS).exists()
    assert _no_snapshot_hash(prod, _production_without_points(points_ws, monkeypatch))


def test_ne_points_replays_bit_for_bit_from_the_snapshot(
    points_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(points_ws)
    logged = pd.read_parquet(_shadow_file(points_ws, POINTS))
    _revise_store(points_ws)
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=points_ws["out"],
        models_dir=points_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys(ALL, True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / POINTS / _shadow_file(points_ws, POINTS).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_a_tampered_ne_points_log_makes_the_replay_fail(
    points_ws: dict, tmp_path: Path
) -> None:
    _run(points_ws)
    path = _shadow_file(points_ws, POINTS)
    logged = pd.read_parquet(path)
    logged.loc[0, "q50"] += 1.0
    logged.to_parquet(path)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=points_ws["out"],
        models_dir=points_ws["models"],
        shadow_exact=exact,
    )
    assert exact == {"ne_bias": True, "ne_level": True, POINTS: False}


def test_the_replay_finds_the_ne_points_artifact_by_the_sha_in_the_log(
    points_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retrained since the issue: the log's artifact is in the shadow archive."""
    _run(points_ws)
    active = points_ws["models"] / "shadow" / "eol_points.json.gz"
    sha = D1QuantileModel.load(active).meta["sha256"]
    archive = points_ws["models"] / "shadow" / "archive"
    archive.mkdir()
    shutil.move(active, archive / f"eol_points_{sha[:12]}.json.gz")
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=points_ws["out"],
        models_dir=points_ws["models"],
        shadow_exact=exact,
    )
    assert exact == dict.fromkeys(ALL, True)


def test_old_emissions_without_points_in_the_snapshot_still_replay_exactly(
    points_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = [_variant(n) for n in BASE]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    _run(points_ws)
    assert not [
        k for k in _snapshot(points_ws, _prod_of(points_ws)).extra if "points" in k
    ]
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=points_ws["out"],
        models_dir=points_ws["models"],
        shadow_exact=exact,
    )
    assert exact == dict.fromkeys(BASE, True)


def _prod_of(ws: dict) -> pd.DataFrame:
    return pd.read_parquet(ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet")


# --------------------------------------------------------------------------- #
# The monthly refit: index cache, artifact, workflow
# --------------------------------------------------------------------------- #

MONTH = pd.Timestamp("2026-01-01")
WORKFLOW = Path(__file__).parents[2] / ".github/workflows/refit-monthly.yml"


class FakeApi:
    """Stands in for ``open_meteo.fetch_previous_runs``: records the calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, pd.Timestamp, list[str]]] = []

    def __call__(  # noqa: ANN204
        self, location, start, end, *, client=None, versions=(1, 2),  # noqa: ANN001
        model="gfs_global", variables=open_meteo.NWP_VARIABLES,
    ):  # fmt: skip
        self.calls.append((model, location.location_id, start, list(variables)))
        hours = pd.date_range(
            start, end + pd.Timedelta(hours=23), freq="1h", tz="UTC"
        ).tz_convert(FORTALEZA_TZ)
        rng = np.random.default_rng(hours.size)
        frame = pd.DataFrame({"timestamp": hours, "location_id": location.location_id})
        for var in variables:
            for version in versions:
                frame[nwp_column(var, version)] = rng.uniform(0, 10, hours.size)
        return frame


def test_the_index_cache_fetches_only_the_open_months_and_only_wind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = FakeApi()
    monkeypatch.setattr(open_meteo, "fetch_previous_runs", api)
    cold = pts.sync_index(tmp_path, first=date(2026, 1, 1), today=date(2026, 3, 5))
    assert set(cold) == set(MODELS)
    for m in MODELS:  # one request per point (all in 2026), the unit the API bills
        assert cold[m]["requests"] == 18
        assert cold[m]["calls"] == pytest.approx(cold[m]["days"] / 14)
    assert {tuple(c[3]) for c in api.calls} == {("wind_speed_100m",)}
    files = sorted(tmp_path.glob("*/idx_*/*.parquet"))
    assert len(files) == 3 * 3 * 3  # models x regions x (jan, feb, mar)
    assert not list(tmp_path.glob("*/wp*"))  # the raw points never reach the cache
    closed = tmp_path / "gfs_global" / "idx_n" / "2026-01.parquet"
    before = closed.read_bytes()
    api.calls.clear()
    warm = pts.sync_index(tmp_path, first=date(2026, 1, 1), today=date(2026, 4, 2))
    assert {c[2] for c in api.calls} == {pd.Timestamp("2026-03-01")}  # not the history
    assert all(w["requests"] == 18 for w in warm.values())
    assert closed.read_bytes() == before  # closed months are never rewritten
    idx = pts.nwp_cache.read(tmp_path, "gfs_global", pts.index_locations())
    assert set(idx["location_id"]) == {"idx_n", "idx_c", "idx_s"}


def test_publish_ne_points_trains_the_production_recipe_plus_the_indices(
    trained_points: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame, feats = trained_points["frame"], trained_points["features"]

    def fast(frame, features, train_start, month):  # noqa: ANN001, ANN202
        train = frame[
            (frame["issue_date"] >= train_start)
            & (frame["target_time"] <= obs_cutoff(month))
        ]
        return D1QuantileModel(features, params={"n_estimators": 20}).fit(train)

    monkeypatch.setattr(train_shadow, "fit_month_model", fast)
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(frame, feats, MONTH, tmp_path, seed=seed, variant=POINTS)
    root = tmp_path / "shadow"
    model = D1QuantileModel.load(root / "eol_points.json.gz")
    assert model.meta["sha256"] == sha and model.meta["variant"] == POINTS
    assert model.meta["nwp_extra"] == list(EXTRAS)
    assert model.meta["train_start"] == "2024-03-01"  # production's: the wind archive
    assert model.meta["trained_through"] == str(obs_cutoff(MONTH))
    assert model.meta["experiment"] == "docs/results/ne_nwp_points.md"
    assert len(model.meta["points"]) == 18
    idx = [f for f in model.features if f.endswith(("_idx_n", "_idx_c", "_idx_s"))]
    assert len(idx) == 9 and set(idx) == set(pts.index_features())
    assert (root / "archive" / f"eol_points_{sha[:12]}.json.gz").exists()
    (card,) = (root / "cards").glob("eol_points_*.md")
    assert missing_card_labels(card.read_text()) == []
    seed_path = root / "eol_points_seed.parquet"
    first = seed_path.read_bytes()
    assert list(pd.read_parquet(seed_path).columns) == shadow.HISTORY_COLS
    train_shadow.publish(
        frame, feats, MONTH, tmp_path, seed=seed.assign(**{"q0.5": 9.0}), variant=POINTS
    )
    assert seed_path.read_bytes() == first  # the history that served stays
    assert not list(tmp_path.glob("*.json.gz"))  # nothing at the production level


def _step(name: str) -> str:
    text = (
        Path(__file__).parents[2] / ".github/workflows/refit-monthly.yml"
    ).read_text()
    job = text[text.index("\n  refit:") :]
    blocks = re.split(r"\n      - (?=name:|uses:|run:)", job)
    (block,) = [b for b in blocks if re.match(rf"name: {re.escape(name)}\n", b)]
    return block


