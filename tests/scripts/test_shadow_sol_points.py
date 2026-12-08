# ruff: noqa: F811
"""sol_points (docs/results/ne_solar_points.md, H55): the NE SOLAR shadow with the 27
regional GHI/cloud indices of the 12 SIGA UFV points (arm A of H53), an artifact of its
own, solar only.

Same promises as ne_points: production is untouched (bit for bit, even when the shadow's
input is missing), the shadow replays bit for bit from the snapshot, and a missing NWP
is never invented. Pre-registered quota cost: 30 requests, 12 locations each."""

from __future__ import annotations

import re
import shutil
import sys
from datetime import date
from pathlib import Path

import forecast_daily
import numpy as np
import nwp_cache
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
from test_shadow_points import trained_points  # noqa: F401 -- ne_points next to it

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.operational import obs_cutoff
from data.sources import open_meteo
from data.sources.open_meteo import NWP_VARIABLES, nwp_column
from evaluation.promotion import missing_card_labels
from evaluation.protocol import load_protocol
from models.d1 import D1QuantileModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_solar_points as spts  # noqa: E402

SOL = "sol_points"
BASE = ("ne_bias", "ne_level")
ALL = (*BASE, SOL)
MODELS = spts.MODELS  # gfs_global, ecmwf_ifs025, icon_global
EXTRAS = ("ecmwf_ifs025", "icon_global")
COLS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
N_POINTS = len(spts.POINTS)


def _points_nwp(seed: int, *, older: bool = False) -> pd.DataFrame:
    """A live-shaped frame of the 12 points: all variables, versions 1 and 2 (and the
    one-day-older run, 3, when ``older``)."""
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=3), freq="1h"
    )
    rng = np.random.default_rng(seed)
    parts = []
    for point in spts.POINTS:
        part = pd.DataFrame({"timestamp": valid, "location_id": point.id})
        for variable in NWP_VARIABLES:
            for version in (1, 2, 3) if older else (1, 2):
                part[nwp_column(variable, version)] = rng.uniform(0, 10, len(valid))
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _frames(seed: int) -> dict[str, pd.DataFrame]:
    """What the fake Open-Meteo returns per model: the extras' NE sites, the points."""
    out: dict = {m: _nwp(seed=seed + i) for i, m in enumerate(EXTRAS)}
    out.update(
        {f"sol_points:{m}": _points_nwp(seed + 10 + i) for i, m in enumerate(MODELS)}
    )
    return out


@pytest.fixture(scope="module")
def trained_sol(trained: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``sol_points`` (production + the 27 indices) and its seed."""
    root = tmp_path_factory.mktemp("solpoints")
    frames = _frames(40)
    idx = {m: spts.regional_index(frames[f"sol_points:{m}"]) for m in MODELS}
    extras = {m: frames[m] for m in EXTRAS}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(spts, "fetch_oni", lambda **k: _oni())
        frame, _, feats = spts.build_frame(
            _gen("sol"),
            trained["nwp"],
            extras,
            spts.index_specs(idx),
            spts.index_features(),
        )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {
        "trained_through": str(obs_cutoff(DAY)),
        "tech": "sol",
        "nwp_extra": list(EXTRAS),
    }
    model.save(root / "sol_points.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[COLS].to_parquet(root / "sol_points_seed.parquet")
    return {"dir": root, "frames": frames, "features": feats, "frame": frame}


@pytest.fixture()
def sol_ws(
    workspace: dict,
    trained_sol: dict,
    trained_points: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """The NE workspace with sol_points active and a live Open-Meteo to fetch from."""
    shutil.copytree(trained_sol["dir"], workspace["models"] / "shadow")
    frames = {**trained_points["frames"], **trained_sol["frames"]}  # + the wind points
    state: dict = {"calls": [], "frames": frames}

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        state["calls"].append((model, grouped, len(locations)))
        if model is None:
            return workspace["nwp"]
        prefix = {N_POINTS: "sol_points:", 18: "points:"}.get(len(locations), "")
        frame = state["frames"][f"{prefix}{model}"]
        if isinstance(frame, Exception):
            raise frame
        return frame

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in BASE] + [_sol_variant()]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    return {**workspace, "state": state}


def _sol_variant() -> shadow.Variant:
    return shadow.Variant(
        SOL, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("sol",)
    )


def _production_without_sol(ws: dict, monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    shutil.rmtree(ws["out"])
    started = [_variant(n) for n in BASE]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    out = _run(ws)
    shutil.rmtree(ws["out"])
    return out


# --------------------------------------------------------------------------- #
# Registry, points
# --------------------------------------------------------------------------- #


def test_the_registry_declares_sol_points_solar_only_from_2026_10_19() -> None:
    variant = {v.name: v for v in shadow.load_registry()}[SOL]
    assert variant.scope == "ne" and variant.status == "active"
    assert variant.techs == ("sol",) and variant.primary == "crps"
    assert variant.start == pd.Timestamp("2026-10-19")
    assert "docs/results/ne_solar_points.md" in variant.description
    assert "H55" in variant.description
    assert SOL in shadow.BUILDERS and SOL in shadow.RECIPES
    assert shadow.RECIPES[SOL].own_seed and not shadow.RECIPES[SOL].own_grid
    assert shadow.SHADOW_SOLAR_POINTS == {SOL: MODELS}
    assert shadow.SHADOW_ARTIFACT[SOL] == "sol_points"
    assert shadow.OWN_TECH[SOL] == "sol"
    assert shadow.SHADOW_NWP[SOL] == EXTRAS
    # the wind variants keep their own table and prefix (H103 reads ne_points' points)
    assert shadow.SHADOW_POINTS == {
        "ne_points": MODELS,
        "ne_points_reg_bag": MODELS,
        "ne_chronos_c9": MODELS,
    }
    assert shadow.POINTS_PREFIX != shadow.SOLAR_POINTS_PREFIX == "sol_points:"


def test_the_pinned_points_are_what_the_live_fetch_asks_and_the_h53_numbers() -> None:
    locations = shadow.solar_point_locations()
    assert [loc.location_id for loc in locations] == [p.id for p in spts.POINTS]
    assert len(locations) == 12
    # the H53 numbers, unchanged (docs/results/ne_solar_points.md, pre-registration)
    assert sum(p.mw for p in spts.POINTS) == pytest.approx(4661.4)
    by_region = {
        r: round(sum(p.mw for p in spts.POINTS if p.region == r), 1)
        for r in spts.REGIONS
    }
    assert by_region == {"n": 1708.9, "c": 1076.1, "s": 1876.4}
    assert (spts.POINTS[0].id, spts.POINTS[0].lat, spts.POINTS[0].lon) == (
        "sp01",
        -5.52,
        -37.07,
    )
    assert len(spts.index_features()) == 27


def test_it_refuses_to_issue_another_tech() -> None:
    with pytest.raises(ValueError, match="sol only"):
        shadow.issue_sol_points(
            "eol",
            DAY,
            pd.DataFrame(),
            pd.DataFrame(),
            pd.Series(dtype=float),
            1.0,
            pd.DataFrame(),
            pd.DataFrame(),
        )


# --------------------------------------------------------------------------- #
# Emission
# --------------------------------------------------------------------------- #


def test_sol_points_is_issued_next_to_production_from_the_same_snapshot(
    sol_ws: dict,
) -> None:
    prod = _run(sol_ws)
    logged = pd.read_parquet(_shadow_file(sol_ws, SOL))
    assert list(logged.columns) == [*prod.columns, "variant"]
    assert (logged["variant"] == SOL).all()
    assert (logged["tech"] == "sol").all() and len(logged) == 24  # solar only
    sol = prod[prod["tech"] == "sol"].reset_index(drop=True)
    for col in ("issue_date", "hour", "target_time", "inputs_sha256", "issued_at"):
        assert logged[col].equals(sol[col])
    mine = D1QuantileModel.load(sol_ws["models"] / "shadow" / "sol_points.json.gz")
    assert (logged["model_sha256"] == mine.meta["sha256"]).all()
    assert mine.meta["sha256"] not in set(prod["model_sha256"])
    assert not logged["q50"].equals(sol["q50"])
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()
    assert logged["q90"].max() <= CAPACITY["SOL"] and logged["q10"].min() >= 0
    assert set(mine.features) >= set(spts.index_features())
    assert (logged["clearsky_ghi"] == sol["clearsky_ghi"]).all()  # the scoreboard mask


def test_the_points_cost_one_grouped_request_set_per_model_and_land_in_the_snapshot(
    sol_ws: dict,
) -> None:
    prod = _run(sol_ws)
    calls = [c for c in sol_ws["state"]["calls"] if c[2] == N_POINTS]
    assert sorted(calls) == sorted((m, True, 12) for m in MODELS)  # once each, grouped
    snap = _snapshot(sol_ws, prod)
    for m in MODELS:
        frame = snap.extra[f"sol_points:{m}"]
        assert set(frame["location_id"]) == {p.id for p in spts.POINTS}
    assert set(snap.extra) == {*EXTRAS, *[f"sol_points:{m}" for m in MODELS]}
    assert set(snap.nwp["location_id"]) == {"fortaleza", "mossoro", "caetite"} | {
        "juazeiro",
        "petrolina",
    }  # production's frame did not take the points in


def test_the_measured_quota_cost_is_30_requests_and_360_weighted_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real ``live_nwp_for_issue`` with a counting fake of the one grouped request:
    10 runs per model x 3 models = 30 requests of 12 locations; weight of a request =
    locations x max(1, variables / 10) x max(1, days / 14) (published formula)."""
    requests: list[tuple[str, int, int, int]] = []

    def fake(locations, init_utc, *, client=None, forecast_days=4, model="x"):  # noqa: ANN001, ANN202
        requests.append((model, len(locations), forecast_days, len(NWP_VARIABLES)))
        hours = pd.date_range(
            init_utc, periods=forecast_days * 24, freq="1h", tz="UTC"
        ).tz_convert(FORTALEZA_TZ)
        return {
            loc.location_id: pd.DataFrame(
                {"timestamp": hours, "location_id": loc.location_id}
            ).assign(**dict.fromkeys(NWP_VARIABLES, 1.0))
            for loc in locations
        }

    monkeypatch.setattr(open_meteo, "fetch_single_run_group", fake)
    for model in MODELS:
        open_meteo.live_nwp_for_issue(
            shadow.solar_point_locations(),
            forecast_daily.issue_time(DAY),
            model=model,
            grouped=True,
        )
    assert len(requests) == 30
    assert {r[1] for r in requests} == {12}
    assert {r[0] for r in requests} == set(MODELS)
    weighted = sum(n * max(1, v / 10) * max(1, d / 14) for _, n, d, v in requests)
    assert weighted == pytest.approx(360.0)


def test_the_sol_points_log_is_write_once(
    sol_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_write_once(
        monkeypatch,
        _shadow_file(sol_ws, SOL),
        SOL,
        lambda i: _run(sol_ws),
        lambda: drop_production_log(sol_ws),
    )


def test_production_is_the_same_with_and_without_sol_points(
    sol_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served rows bit for bit the same; only ``inputs_sha256`` moves (the snapshot
    now carries the points)."""
    with_sol = _run(sol_ws)
    without = _production_without_sol(sol_ws, monkeypatch)
    assert _no_snapshot_hash(with_sol, without)
    assert with_sol["inputs_sha256"].iloc[0] != without["inputs_sha256"].iloc[0]


@pytest.mark.parametrize("why", ["fetch_fails", "one_model_fails", "gap"])
def test_without_the_points_there_is_no_sol_points_and_production_is_intact(
    sol_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    why: str,
) -> None:
    """A missing run, or a hole in one point, is not filled: no shadow that day, only a
    ``::warning::``; production and the other shadows run."""
    frames = sol_ws["state"]["frames"]
    if why == "fetch_fails":
        for m in MODELS:
            frames[f"sol_points:{m}"] = SourceError("open-meteo down")
    elif why == "one_model_fails":
        frames["sol_points:icon_global"] = SourceError("open-meteo down")
    else:
        gap = frames["sol_points:gfs_global"].copy()
        hole = (gap["location_id"] == "sp08") & (gap["timestamp"].dt.hour == 14)
        for version in (1, 2):
            gap.loc[hole, nwp_column("shortwave_radiation", version)] = np.nan
        frames["sol_points:gfs_global"] = gap
    prod = _run(sol_ws)
    out = capsys.readouterr().out
    assert (sol_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").exists()
    assert not _shadow_file(sol_ws, SOL).exists()
    assert "::warning::" in out and SOL in out
    assert all(_shadow_file(sol_ws, n).exists() for n in BASE)
    if why == "one_model_fails":  # the snapshot says it was missing, not that it was 0
        assert _snapshot(sol_ws, prod).extra["sol_points:icon_global"] is None
    assert _no_snapshot_hash(prod, _production_without_sol(sol_ws, monkeypatch))


def test_a_hole_in_the_scheduled_run_takes_the_older_run_like_production(
    sol_ws: dict,
) -> None:
    """Regression of 2026-10-18 (ne_points): the live GFS had a hole in the scheduled
    version at the points while the one-day-older run was whole. Production takes that
    run per hour; the regional index must carry it, so the variant is issued."""
    frames = sol_ws["state"]["frames"]
    older = _points_nwp(99, older=True)
    hole = (older["location_id"] == "sp08") & (older["timestamp"].dt.hour == 14)
    for variable in ("shortwave_radiation", "cloud_cover"):
        for version in (1, 2):
            older.loc[hole, nwp_column(variable, version)] = np.nan
    frames["sol_points:gfs_global"] = older
    _run(sol_ws)
    assert len(pd.read_parquet(_shadow_file(sol_ws, SOL))) == 24


def test_a_crash_in_the_points_fetch_cannot_stop_production(
    sol_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    sol_ws["state"]["frames"]["sol_points:gfs_global"] = RuntimeError("anything")
    prod = _run(sol_ws)
    assert len(prod) == 48 and not _shadow_file(sol_ws, SOL).exists()
    assert _no_snapshot_hash(prod, _production_without_sol(sol_ws, monkeypatch))


def test_wind_and_solar_points_live_side_by_side_in_one_snapshot(
    sol_ws: dict, trained_points: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ne_points (18 wind farms) and sol_points (12 UFV) fetch their own sets, record
    them under their own prefix, and each is issued for its own tech only."""
    shutil.copytree(
        trained_points["dir"], sol_ws["models"] / "shadow", dirs_exist_ok=True
    )
    started = [_variant(n) for n in BASE] + [
        _sol_variant(),
        shadow.Variant(
            "ne_points", "ne", "test", pd.Timestamp("2026-01-01"), "active", ("eol",)
        ),
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    prod = _run(sol_ws)
    snap = _snapshot(sol_ws, prod)
    assert {k for k in snap.extra if "points" in k} == {
        *[f"points:{m}" for m in MODELS],
        *[f"sol_points:{m}" for m in MODELS],
    }
    for m in MODELS:
        assert set(snap.extra[f"points:{m}"]["location_id"]).isdisjoint(
            set(snap.extra[f"sol_points:{m}"]["location_id"])
        )
    sol = pd.read_parquet(_shadow_file(sol_ws, SOL))
    wind = pd.read_parquet(_shadow_file(sol_ws, "ne_points"))
    assert (sol["tech"] == "sol").all() and (wind["tech"] == "eol").all()
    assert sol["model_sha256"].iloc[0] != wind["model_sha256"].iloc[0]


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #


def test_sol_points_replays_bit_for_bit_from_the_snapshot(
    sol_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(sol_ws)
    logged = pd.read_parquet(_shadow_file(sol_ws, SOL))
    _revise_store(sol_ws)
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=sol_ws["out"],
        models_dir=sol_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys(ALL, True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / SOL / _shadow_file(sol_ws, SOL).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_a_tampered_sol_points_log_makes_the_replay_fail(
    sol_ws: dict, tmp_path: Path
) -> None:
    _run(sol_ws)
    path = _shadow_file(sol_ws, SOL)
    logged = pd.read_parquet(path)
    logged.loc[0, "q50"] += 1.0
    logged.to_parquet(path)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=sol_ws["out"],
        models_dir=sol_ws["models"],
        shadow_exact=exact,
    )
    assert exact == {"ne_bias": True, "ne_level": True, SOL: False}


def test_the_replay_finds_the_sol_points_artifact_by_the_sha_in_the_log(
    sol_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retrained since the issue: the log's artifact is in the shadow archive."""
    _run(sol_ws)
    active = sol_ws["models"] / "shadow" / "sol_points.json.gz"
    sha = D1QuantileModel.load(active).meta["sha256"]
    archive = sol_ws["models"] / "shadow" / "archive"
    archive.mkdir()
    shutil.move(active, archive / f"sol_points_{sha[:12]}.json.gz")
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=sol_ws["out"],
        models_dir=sol_ws["models"],
        shadow_exact=exact,
    )
    assert exact == dict.fromkeys(ALL, True)


def test_old_emissions_without_solar_points_in_the_snapshot_still_replay_exactly(
    sol_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = [_variant(n) for n in BASE]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    prod = _run(sol_ws)
    assert not [k for k in _snapshot(sol_ws, prod).extra if "points" in k]
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=sol_ws["out"],
        models_dir=sol_ws["models"],
        shadow_exact=exact,
    )
    assert exact == dict.fromkeys(BASE, True)


# --------------------------------------------------------------------------- #
# The scoreboard
# --------------------------------------------------------------------------- #


def test_the_scoreboard_has_a_sol_points_cell_and_the_holm_family_is_nine(
    tmp_path: Path,
) -> None:
    from test_shadow_plants import _plants

    registry = [v for v in shadow.load_registry() if v.status == "active"]
    gen = {"sol": _gen("sol"), "eol": _gen("eol")}
    (tmp_path / "forecasts").mkdir()
    res = shadow.scoreboard(
        tmp_path / "forecasts",
        gen,
        load_protocol(),
        registry,
        {"sol": 9000.0, "eol": 25000.0},
        models_dir=tmp_path,
        plants=_plants(),
    )
    cell = res["cells"][(SOL, "sol")]
    assert (SOL, "eol") not in res["cells"]
    # 9 declared by H55 + ne_bias_hl against production and against ne_bias (H60); the
    # descriptive ne_scale_hl (H67) and ne_ens (H76b), family = false, add three cells
    # outside it
    members = [c for c in res["cells"].values() if c.get("in_family", True)]
    # and the descriptive plants_cutband (H74) two more, one per plant; ne_ens_mos (H90,
    # descriptive by the user's decision after H97) one more; ne_points_reg_bag (H103,
    # descriptive) two more, against production and against ne_points; sol_per_nwp
    # (H91, in the family by the H91 rule) one more in it; ne_chronos_c9 (H126,
    # descriptive) two more, against production and against ne_points; ne_c9_a_blend
    # (H134, in the family by the item 6 check) two more in it; plan_cut_state (H81b, in
    # the family by the H81 rule) one more in it; ne_wind_combo (H82b, descriptive) one
    # more outside it
    assert cell["family"] == 15 == len(members) and len(res["cells"]) == 26
    assert cell["primary"] == "crps" and cell["n_days"] == 0
    assert cell["verdict"] == "ainda não significativo (n=0)"
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "p Holm (m=15)" in text and "15 comparações" in text
    assert f"| `{SOL}` | NE solar | 0 |" in text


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


def test_the_index_cache_fetches_only_the_open_months_and_only_ghi_and_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = FakeApi()
    monkeypatch.setattr(open_meteo, "fetch_previous_runs", api)
    cold = spts.sync_index(tmp_path, first=date(2026, 1, 1), today=date(2026, 3, 5))
    assert set(cold) == set(MODELS)
    for m in MODELS:  # one request per point (all in 2026), the unit the API bills
        assert cold[m]["requests"] == N_POINTS
        assert cold[m]["calls"] == pytest.approx(cold[m]["days"] / 14)
    assert {tuple(c[3]) for c in api.calls} == {("shortwave_radiation", "cloud_cover")}
    files = sorted(tmp_path.glob("*/sidx_*/*.parquet"))
    assert len(files) == 3 * 3 * 3  # models x regions x (jan, feb, mar)
    assert not list(tmp_path.glob("*/sp*"))  # the raw points never reach the cache
    assert not list(tmp_path.glob("*/idx_*"))  # nor do they touch the wind index
    closed = tmp_path / "gfs_global" / "sidx_n" / "2026-01.parquet"
    before = closed.read_bytes()
    api.calls.clear()
    warm = spts.sync_index(tmp_path, first=date(2026, 1, 1), today=date(2026, 4, 2))
    assert {c[2] for c in api.calls} == {pd.Timestamp("2026-03-01")}  # not the history
    assert all(w["requests"] == N_POINTS for w in warm.values())
    assert closed.read_bytes() == before  # closed months are never rewritten
    idx = nwp_cache.read(tmp_path, "gfs_global", spts.index_locations())
    assert set(idx["location_id"]) == {"sidx_n", "sidx_c", "sidx_s"}
    assert {
        "shortwave_radiation_previous_day1",
        "cloud_cover_previous_day2",
    } <= set(idx.columns)


def test_the_index_cache_can_be_built_from_the_raw_points_without_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(open_meteo, "fetch_previous_runs", FakeApi())
    raw, cache = tmp_path / "raw", tmp_path / "cache"
    for m in MODELS:
        nwp_cache.sync(
            raw, m, spts.locations(), first=date(2026, 1, 1), today=date(2026, 2, 5),
            variables=spts.VARS,
        )  # fmt: skip
    monkeypatch.setattr(
        open_meteo, "fetch_previous_runs", lambda *a, **k: pytest.fail("a request")
    )
    assert spts.build_index(cache, raw) == 3 * 3 * 2  # models x regions x (jan, feb)
    want = spts.regional_index(nwp_cache.read(raw, "icon_global", spts.locations()))
    got = nwp_cache.read(cache, "icon_global", spts.index_locations())
    pd.testing.assert_frame_equal(
        got.sort_values(["location_id", "timestamp"]).reset_index(drop=True),
        want.sort_values(["location_id", "timestamp"]).reset_index(drop=True),
        check_like=True,
    )


def test_the_training_frame_is_production_plus_the_27_indices(
    trained_sol: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``solar_points_window_frame`` from a committed index cache (no sync): the 60
    production features + the 27 H53 columns, rows from the NWP archive start."""
    frames = trained_sol["frames"]
    for m in MODELS:
        idx = spts.regional_index(frames[f"sol_points:{m}"])
        idx["location_id"] = idx["location_id"].astype(str)
        spts.write_index(tmp_path, m, idx)
    monkeypatch.setattr(spts, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(
        train_shadow, "raw_or_fetched", lambda settings, model: _nwp(seed=len(model))
    )
    frame, feats = train_shadow.solar_points_window_frame(
        Settings(_env_file=None), _gen("sol"), tmp_path, sync=False
    )
    assert set(spts.index_features()) <= set(feats) and len(feats) == len(
        trained_sol["features"]
    )
    assert not set(feats) - set(frame.columns)
    assert (frame["issue_date"] >= train_shadow.POINTS_TRAIN_START).all()


def test_publish_sol_points_trains_the_production_recipe_plus_the_indices(
    trained_sol: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame, feats = trained_sol["frame"], trained_sol["features"]

    def fast(frame, features, train_start, month):  # noqa: ANN001, ANN202
        train = frame[
            (frame["issue_date"] >= train_start)
            & (frame["target_time"] <= obs_cutoff(month))
        ]
        return D1QuantileModel(features, params={"n_estimators": 20}).fit(train)

    monkeypatch.setattr(train_shadow, "fit_month_model", fast)
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(frame, feats, MONTH, tmp_path, seed=seed, variant=SOL)
    root = tmp_path / "shadow"
    model = D1QuantileModel.load(root / "sol_points.json.gz")
    assert model.meta["sha256"] == sha and model.meta["variant"] == SOL
    assert model.meta["tech"] == "sol" and model.meta["nwp_extra"] == list(EXTRAS)
    assert model.meta["train_start"] == "2024-03-01"  # production's: the NWP archive
    assert model.meta["trained_through"] == str(obs_cutoff(MONTH))
    assert model.meta["experiment"] == "docs/results/ne_solar_points.md"
    assert model.meta["calibrator"] == "mondrian_median_aci_sunrise"
    assert len(model.meta["points"]) == 12
    idx = [f for f in model.features if "_sidx_" in f]
    assert len(idx) == 27 and set(idx) == set(spts.index_features())
    assert (root / "archive" / f"sol_points_{sha[:12]}.json.gz").exists()
    (card,) = (root / "cards").glob("sol_points_*.md")
    assert missing_card_labels(card.read_text()) == []
    assert "Hash dos dados de treino" in card.read_text()  # train_data_sha256
    seed_path = root / "sol_points_seed.parquet"
    first = seed_path.read_bytes()
    assert list(pd.read_parquet(seed_path).columns) == shadow.HISTORY_COLS
    train_shadow.publish(
        frame, feats, MONTH, tmp_path, seed=seed.assign(**{"q0.5": 9.0}), variant=SOL
    )
    assert seed_path.read_bytes() == first  # the history that served stays
    assert not list(tmp_path.glob("*.json.gz"))  # nothing at the production level


def test_the_command_line_trains_sol_points_with_the_h53_seed(
    trained_sol: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    monkeypatch.setattr(
        train_shadow,
        "solar_points_window_frame",
        lambda settings, gen, cache: (trained_sol["frame"], trained_sol["features"]),
    )
    monkeypatch.setattr(
        train_shadow, "load_store_generation", lambda tech: seen.update(tech=tech)
    )
    monkeypatch.setattr(
        train_shadow,
        "publish",
        lambda *a, **k: seen.update(variant=k["variant"]) or "sha",
    )
    seed = tmp_path / "seed.parquet"
    trained_sol["frame"][COLS[:3]].assign(
        **{"q0.1": 1, "q0.5": 2, "q0.9": 3}
    ).to_parquet(seed)
    train_shadow.main(
        ["--variant", SOL, "--month", "2026-01-01", "--seed-from", str(seed)]
    )
    assert seen == {"tech": "sol", "variant": SOL}


def _step(name: str) -> str:
    text = WORKFLOW.read_text()
    job = text[text.index("\n  refit:") :]
    blocks = re.split(r"\n      - (?=name:|uses:|run:)", job)
    (block,) = [b for b in blocks if re.match(rf"name: {re.escape(name)}\n", b)]
    return block


