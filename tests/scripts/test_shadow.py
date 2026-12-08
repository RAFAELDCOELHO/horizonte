# ruff: noqa: F811
"""Shadow forecasts: registry, emission, replay, manifest, scoreboard.

A shadow variant is issued in the same run as production from the same input snapshot,
locked write-once under ``data/forecasts/shadow/<variant>/`` and never served. These
tests pin the three promises: production is untouched (bit for bit, even when the shadow
raises), the shadow replays bit for bit, and nothing that serves the public reads it.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import forecast_daily
import numpy as np
import operational_d1
import pandas as pd
import pytest
import replay_inputs as ri
import shadow
from operational_d1 import CALIBRATOR, make_calibrator
from test_forecast_daily import (  # noqa: F401 -- fixtures + helpers of the NE tests
    CAPACITY,
    DAY,
    _forbid_network,
    _gen,
    _nwp,
    _oni,
    _revise_store,
    trained,
    workspace,
)

from data import serving
from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.operational import obs_cutoff
from data.sources.open_meteo import nwp_column
from evaluation.protocol import load_protocol
from models.d1 import WIND_BIAS, D1QuantileModel, HeteroscedasticMedian

REPO = Path(__file__).parents[2]
NAME = "ne_bias"
LEVEL = "ne_level"
AIFS = "ne_aifs"
NAMES = (NAME, LEVEL)
ALL = (*NAMES, AIFS)
AIFS_NWP = "ecmwf_aifs025_single"
SHADOW_EXTRAS = ("ecmwf_ifs025", "icon_global", AIFS_NWP)
REAL_REGISTRY = shadow.load_registry


@pytest.fixture(autouse=True)
def _registry_started_before_the_fixtures(monkeypatch: pytest.MonkeyPatch) -> None:
    """The NE fixtures issue on 2026-01-10; the real variants start on 2026-10-17."""
    started = [
        shadow.Variant(n, "ne", "test", pd.Timestamp("2026-01-01"), "active")
        for n in NAMES
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)


def _run(ws: dict) -> pd.DataFrame:
    return forecast_daily.run(DAY, ws["out"], models_dir=ws["models"])


def _same_bits(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Bit for bit but the wall clock (``issued_at`` is ``now()`` of each run)."""
    drop = ["issued_at"]
    return (
        list(a.columns) == list(b.columns)
        and ri.compare_exact(
            a.drop(columns=drop), b.drop(columns=drop), ["tech", "hour"]
        )
        == []
    )


def _shadow_file(ws: dict, name: str = NAME) -> Path:
    return ws["out"] / "shadow" / name / f"D+1_{DAY:%Y-%m-%d}.parquet"


def drop_production_log(ws: dict) -> None:
    """Remove production's log of ``DAY``: the next run issues again and so reaches the
    shadows (else production returns early and ``write_parquet_once`` never runs)."""
    forecast_daily.forecast_path(DAY, ws["out"]).unlink()


def assert_write_once(
    monkeypatch: pytest.MonkeyPatch,
    log: Path,
    name: str,
    run: Callable[[int], object],
    between: Callable[[], None] | None,
) -> None:
    """``run(0)`` writes the shadow ``name``; ``run(1)`` (a later clock) reaches the
    shadow's write again and must find the log and leave it byte for byte. Asserts the
    status sequence ``["written", "exists"]``: equal bytes alone also hold when a run
    never gets to the shadow, or overwrites it with the same bytes.

    ``between`` re-arms an inline run (:func:`drop_production_log`). ``None`` is for a
    late emission (``emit_ens``), whose own guard skips a log that exists: the log is
    removed and, just before the shadow is built, put back as another run that won the
    race would, so only ``write_parquet_once`` stands between the clock and the log."""
    statuses: list[dict] = []
    race: list[bytes] = []

    def spying(real: Callable[..., dict]) -> Callable[..., dict]:
        def spy(*a: object, **k: object) -> dict:
            if race:
                log.write_bytes(race[0])  # the winner of the race
            statuses.append(real(*a, **k))
            return statuses[-1]

        return spy

    monkeypatch.setattr(shadow, "emit", spying(shadow.emit))
    monkeypatch.setattr(shadow, "emit_plants", spying(shadow.emit_plants))
    run(0)
    before = log.read_bytes()
    if between is None:
        log.unlink()
        race.append(before)
    else:
        between()
    run(1)
    assert [s[name] for s in statuses if name in s] == ["written", "exists"]
    assert log.read_bytes() == before


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


def test_registry_declares_the_ne_variants_from_the_first_snapshot_day() -> None:
    registry = [
        v for v in REAL_REGISTRY() if v.scope == "ne"
    ]  # plants: test_shadow_plants
    # ne_points (H50) starts a day later and sol_points (H55) and ne_bias_hl (H60) two,
    # ne_scale_hl (H67, descriptive) three:
    # tests/scripts/test_shadow_points.py, test_shadow_sol_points.py, test_shadow_hl.py,
    # test_shadow_scale_hl.py
    # ne_ens (H76b, descriptive) starts on 2026-10-23: tests/scripts/test_shadow_ens.py
    # ne_ens_mos (H90, in the family) on 2026-10-25: test_shadow_ens_mos.py
    # ne_points_reg_bag (H103, descriptive) on 2026-10-26: test_shadow_points_bag.py
    # sol_per_nwp (H91, arm C) on 2026-10-26: test_shadow_per_nwp.py
    # ne_chronos_c9 (H126, descriptive) on 2026-11-05: test_shadow_chronos.py
    # ne_c9_a_blend (H134, in the family) on 2026-11-06: test_shadow_blend.py
    # plan_cut_state (H81b, in the family) on 2026-11-25: test_shadow_plan_cut.py
    # ne_wind_combo (H82b, descriptive) on 2026-11-25: test_shadow_combo.py
    extra = [
        "ne_points",
        "sol_points",
        "ne_bias_hl",
        "ne_scale_hl",
        "ne_ens",
        "ne_ens_mos",
        "ne_points_reg_bag",
        "sol_per_nwp",
        "ne_chronos_c9",
        "ne_c9_a_blend",
        "plan_cut_state",
        "ne_wind_combo",
    ]
    assert [v.name for v in registry] == [*ALL, *extra]
    starts = {
        "ne_points": "2026-10-18",
        "sol_points": "2026-10-19",
        "ne_bias_hl": "2026-10-19",
        "ne_scale_hl": "2026-10-20",
        "ne_ens": "2026-10-23",
        "ne_ens_mos": "2026-10-25",
        "ne_points_reg_bag": "2026-10-26",
        "sol_per_nwp": "2026-10-26",
        "ne_chronos_c9": "2026-11-05",
        "ne_c9_a_blend": "2026-11-06",
        "plan_cut_state": "2026-11-25",
        "ne_wind_combo": "2026-11-25",
    }
    for variant in registry:
        assert variant.scope == "ne"
        assert variant.status == "active"
        assert variant.start == pd.Timestamp(starts.get(variant.name, "2026-10-17"))
        assert variant.description
    assert "docs/results/conformal_level.md" in registry[1].description
    assert "docs/results/aifs_d1.md" in registry[2].description
    assert [v.techs for v in registry] == [
        ("sol", "eol"),
        ("sol", "eol"),
        ("eol",),
        ("eol",),
        ("sol",),
        ("eol",),
        ("eol",),
        ("eol",),
        ("eol",),
        ("eol",),
        ("sol",),
        ("eol",),
        ("eol",),
        ("eol",),
        ("eol",),
    ]
    assert set(shadow.BUILDERS) == {*ALL, *extra}
    assert set(shadow.BUILDERS) | set(shadow.PLANT_BUILDERS) == set(shadow.RECIPES)
    assert shadow.SHADOW_NWP == {
        AIFS: SHADOW_EXTRAS,
        "ne_points": ("ecmwf_ifs025", "icon_global"),
        "sol_points": ("ecmwf_ifs025", "icon_global"),
        "ne_scale_hl": ("ecmwf_ifs025", "icon_global"),
        "ne_ens": ("ecmwf_ifs025", "icon_global"),
        "ne_ens_mos": ("ecmwf_ifs025", "icon_global"),
        "ne_points_reg_bag": ("ecmwf_ifs025", "icon_global"),
        "sol_per_nwp": ("ecmwf_ifs025", "icon_global"),
        "ne_chronos_c9": ("ecmwf_ifs025", "icon_global"),
        "plan_cut_state": ("ecmwf_ifs025", "icon_global"),
        "ne_wind_combo": ("ecmwf_ifs025", "icon_global"),
    }


def test_the_variant_uses_the_plant_recipe_unchanged() -> None:
    """Same recipe as the plants, no new tuning: if the plants' recipe moves, the
    variant must be re-declared on purpose, not drift under a locked log."""
    assert shadow.NE_BIAS == WIND_BIAS


def test_ne_level_is_the_pre_registered_calibrator_and_nothing_else() -> None:
    """Variant (a) of docs/results/conformal_level.md: floor 0.15, no ramp group, and
    every other constant of production's calibrator (window, alpha, ACI, sunrise)."""
    assert shadow.LEVEL_FLOOR == 0.15
    for tech in ("sol", "eol"):
        level = shadow.level_calibrator(tech)
        base = make_calibrator(CALIBRATOR[tech])
        assert type(level) is HeteroscedasticMedian and not level._ramp
        assert (level._window, level.miscoverage, level.gamma, level._normalised) == (
            base._window,
            base.miscoverage,
            base.gamma,
            base._normalised,
        )
        rows = pd.DataFrame({"q0.5": [0.0, 30.0, 60.0], "scale": 60.0})
        s = level._score_scale(rows)
        assert s == pytest.approx(
            [0.15, np.sqrt(0.5 * 0.5) + 0.15, 0.15]  # zero at 0 and at full output
        )


def _toml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "shadow.toml"
    path.write_text(body)
    return path


BASE = 'name = "v"\nscope = "ne"\ndescription = "d"\nstart = "2026-10-17"\n'


@pytest.mark.parametrize(
    "body",
    [
        "[[variant]]\n" + BASE + 'status = "weird"\n',  # unknown status
        "[[variant]]\n" + BASE.replace('scope = "ne"\n', "") + 'status = "active"\n',
        "[[variant]]\n"
        + BASE
        + 'status = "active"\n' * 1
        + "[[variant]]\n"
        + BASE
        + 'status = "active"\n',  # duplicate name
        "[[variant]]\n" + BASE.replace('"ne"', '"mars"') + 'status = "active"\n',
        "[[variant]]\n"
        + BASE
        + 'status = "active"\ntechs = ["wind"]\n',  # unknown tech
        "[[variant]]\n" + BASE + 'status = "active"\ntechs = []\n',
    ],
)
def test_a_malformed_registry_is_refused(tmp_path: Path, body: str) -> None:
    with pytest.raises(shadow.RegistryError):
        REAL_REGISTRY(_toml(tmp_path, body))


def test_only_started_active_variants_are_issued(tmp_path: Path) -> None:
    body = (
        "[[variant]]\n" + BASE + 'status = "active"\n'
        "[[variant]]\n" + BASE.replace('"v"', '"old"') + 'status = "retired"\n'
    )
    registry = REAL_REGISTRY(_toml(tmp_path, body))
    assert [v.name for v in shadow.active(registry, pd.Timestamp("2026-10-17"))] == [
        "v"
    ]
    assert shadow.active(registry, pd.Timestamp("2026-10-16")) == []


# --------------------------------------------------------------------------- #
# The correction itself (hand-checkable numbers)
# --------------------------------------------------------------------------- #


def _hand_world(days: int = 20) -> dict:
    """Median 10 MW below the truth, every hour, for ``days`` past issue days."""
    day = pd.Timestamp("2026-03-31")
    issue = pd.date_range(day - pd.Timedelta(days=days), periods=days)
    hours = np.arange(24)
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(hours, days),
        }
    )
    rows["target_time"] = pd.to_datetime(rows["issue_date"]).dt.tz_localize(
        FORTALEZA_TZ
    ) + pd.to_timedelta(24 + rows["hour"], unit="h")
    rows["q0.1"], rows["q0.5"], rows["q0.9"] = 40.0, 50.0, 60.0
    target = pd.date_range(
        rows["target_time"].min(),
        day.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=2),
        freq="1h",
    )
    gen = pd.Series(60.0, index=target)  # y = 60 everywhere: raw median is 10 low
    today_rows = pd.DataFrame(
        {
            "issue_date": day,
            "issued_at": pd.Timestamp("2026-03-31 16:00", tz="UTC"),
            "tech": "eol",
            "hour": hours,
            "target_time": day.tz_localize(FORTALEZA_TZ)
            + pd.to_timedelta(24 + hours, unit="h"),
            "q10": 0.0,
            "q50": 50.0,
            "q90": 0.0,
            "raw_q10": 40.0,
            "raw_q90": 60.0,
            "persistence": 1.0,
            "clearsky_ghi": 0.0,
            "calibrator": "mondrian_median_aci",
        }
    )
    raw = pd.DataFrame(
        {"q0.1": 40.0, "q0.5": 50.0, "q0.9": 60.0}, index=today_rows.index
    )
    return {"day": day, "history": rows, "gen": gen, "prod": today_rows, "raw": raw}


def test_issue_shifts_the_quantiles_by_beta_times_the_recent_error() -> None:
    w = _hand_world()
    out = shadow.issue_ne_bias(
        "eol",
        w["day"],
        w["prod"],
        w["raw"],
        w["gen"],
        1000.0,
        w["history"],
        pd.DataFrame(),
    )
    # error 10 MW in every observed day, beta 0.5 -> +5 MW on q10/q50/q90 (raw)
    assert out["q50"].to_numpy() == pytest.approx(55.0)
    assert out["raw_q10"].to_numpy() == pytest.approx(45.0)
    assert out["raw_q90"].to_numpy() == pytest.approx(65.0)
    assert (out["variant"] == NAME).all()
    assert list(out.columns) == [*w["prod"].columns, "variant"]
    assert np.isfinite(out[["q10", "q50", "q90"]].to_numpy()).all()
    assert (out["q10"] <= out["q50"]).all() and (out["q50"] <= out["q90"]).all()


def test_issue_with_no_recent_error_leaves_the_model_alone() -> None:
    w = _hand_world()
    truth = w["gen"] * 0 + 50.0  # the raw median was right every day
    out = shadow.issue_ne_bias(
        "eol",
        w["day"],
        w["prod"],
        w["raw"],
        truth,
        1000.0,
        w["history"],
        pd.DataFrame(),
    )
    assert out["q50"].to_numpy() == pytest.approx(50.0)
    assert out["raw_q10"].to_numpy() == pytest.approx(40.0)


def test_own_logs_replace_the_recomputed_history() -> None:
    """The shadow calibrates on what it emitted: a day it has a log for takes the log's
    pre-conformal quantiles, the other days the seed recomputed with the correction."""
    w = _hand_world()
    day = w["day"]
    d = day - pd.Timedelta(days=1)
    own = w["history"][w["history"]["issue_date"] == d].copy()
    own = own.rename(columns={"q0.1": "raw_q10", "q0.5": "q50", "q0.9": "raw_q90"})
    own[["raw_q10", "q50", "raw_q90"]] = (1.0, 2.0, 3.0)
    own["tech"] = "eol"
    hist = shadow.own_history("eol", day, w["history"], w["gen"], 1000.0, own)
    mine = hist[hist["issue_date"] == d]
    assert (mine["q0.5"] == 2.0).all() and (mine["q0.9"] == 3.0).all()
    other = hist[hist["issue_date"] == d - pd.Timedelta(days=5)]
    assert (other["q0.5"] > 50.0).all()  # corrected upward by the 10 MW error
    assert (hist["issue_date"] < day).all()
    assert hist["y"].notna().any()


def _level_world(today_q50: float) -> dict:
    """Constant truth 60 MW for 90 days (scale = 60 from day 30), raw median 50 every
    day: every past residual is +10 MW at level 50/60. Today's median: ``today_q50``."""
    w = _hand_world(days=20)
    day = w["day"]
    idx = pd.date_range(
        (day - pd.Timedelta(days=90)).tz_localize(FORTALEZA_TZ),
        day.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=2),
        freq="1h",
    )
    w["gen"] = pd.Series(60.0, index=idx)
    w["prod"] = w["prod"].assign(q50=today_q50)
    w["raw"] = w["raw"].assign(**{"q0.5": today_q50})
    return w


def _level(w: dict, own: pd.DataFrame | None = None) -> pd.DataFrame:
    return shadow.issue_ne_level(
        "eol",
        w["day"],
        w["prod"],
        w["raw"],
        w["gen"],
        1000.0,
        w["history"],
        pd.DataFrame() if own is None else own,
    )


def test_scale_is_the_trailing_peak_at_the_observation_cutoff() -> None:
    w = _level_world(50.0)
    day = w["day"]
    gen = w["gen"].copy()
    gen[day.tz_localize(FORTALEZA_TZ) - pd.Timedelta(hours=1)] = 90.0  # D-1 23:00
    gen[day.tz_localize(FORTALEZA_TZ)] = 500.0  # D 00:00: not observed at issue
    got = shadow._scale(gen, [day, day - pd.Timedelta(days=1)])
    assert got.tolist() == [90.0, 60.0]
    short = gen[gen.index >= day.tz_localize(FORTALEZA_TZ) - pd.Timedelta(days=10)]
    assert np.isnan(shadow._scale(short, [day])).all()  # < 30 days of history


def test_ne_level_widens_the_band_with_the_level_the_row_is_issued_at() -> None:
    """History: residual +10 MW at l = 50/60; today the median is 30 MW (l = 1/2).
    Scored residual 10 / s(5/6); the offset goes back out times s(1/2)."""
    out = _level(_level_world(30.0))
    s_hist = np.sqrt(5 / 6 * (1 / 6)) + 0.15
    s_today = 0.5 + 0.15
    assert out["q90"].to_numpy() == pytest.approx(30.0 + 10.0 * s_today / s_hist)
    assert out["q10"].to_numpy() == pytest.approx(
        30.0
    )  # one-signed residuals: lo = q50
    # same median and same raw quantiles as production, only the interval is new
    assert out["q50"].to_numpy() == pytest.approx(30.0)
    assert out["raw_q10"].to_numpy() == pytest.approx(40.0)
    assert (out["variant"] == LEVEL).all()
    assert list(out.columns) == [*_level_world(30.0)["prod"].columns, "variant"]


def test_ne_level_at_the_history_level_gives_the_plain_mondrian_offset() -> None:
    out = _level(_level_world(50.0))
    assert out["q90"].to_numpy() == pytest.approx(60.0)  # +10 MW, scale cancels


def test_ne_level_own_log_replaces_the_production_history() -> None:
    """The variant calibrates on what it emitted: days it has a log for take the log's
    pre-conformal quantiles instead of the production rows."""
    w = _level_world(50.0)
    own = w["history"].rename(
        columns={"q0.1": "raw_q10", "q0.5": "q50", "q0.9": "raw_q90"}
    )
    own = own.assign(q50=40.0, tech="eol")  # residual +20 MW instead of +10
    assert _level(w)["q90"].to_numpy() == pytest.approx(60.0)
    s_own, s_today = (np.sqrt(x * (1 - x)) + 0.15 for x in (40 / 60, 50 / 60))
    assert _level(w, own)["q90"].to_numpy() == pytest.approx(
        50.0 + 20.0 * s_today / s_own  # scored at the own log's level, 40 MW
    )


# --------------------------------------------------------------------------- #
# Emission next to production
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", NAMES)
def test_one_run_issues_production_and_the_shadow(workspace: dict, name: str) -> None:
    prod = _run(workspace)
    logged = pd.read_parquet(_shadow_file(workspace, name))
    assert list(logged.columns) == [*prod.columns, "variant"]
    assert (logged["variant"] == name).all()
    assert len(logged) == len(prod) == 48
    # same run, same snapshot, same artifact
    for col in (
        "issue_date",
        "tech",
        "hour",
        "inputs_sha256",
        "model_sha256",
        "issued_at",
    ):
        assert logged[col].equals(prod[col])
    if name == LEVEL:
        # only the calibrator changes: same median, same raw model output, new interval
        for col in ("q50", "raw_q10", "raw_q90"):
            assert logged[col].equals(prod[col])
        assert not logged[["q10", "q90"]].equals(prod[["q10", "q90"]])
    else:
        assert not logged["q50"].equals(prod["q50"])  # it is a different forecast
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()
    assert (logged["q10"] >= 0).all() and (
        logged["q90"] <= max(CAPACITY.values())
    ).all()


@pytest.mark.parametrize("name", NAMES)
def test_the_shadow_log_is_write_once(
    workspace: dict, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_write_once(
        monkeypatch,
        _shadow_file(workspace, name),
        name,
        lambda i: _run(workspace),
        lambda: drop_production_log(workspace),
    )


def test_production_is_bit_for_bit_the_same_with_and_without_the_shadow(
    workspace: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with_shadow = _run(workspace)
    shutil.rmtree(workspace["out"])
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    without = _run(workspace)
    assert not any(_shadow_file(workspace, n).exists() for n in NAMES)
    assert _same_bits(with_shadow, without)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("where", ["build", "registry", "write"])
def test_a_failing_shadow_never_touches_production(
    workspace: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
    name: str,
) -> None:
    reference = _run(workspace)
    shutil.rmtree(workspace["out"])

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("injected shadow failure")

    if where == "build":
        monkeypatch.setitem(shadow.BUILDERS, name, boom)
    elif where == "registry":
        monkeypatch.setattr(shadow, "load_registry", boom)
    else:
        monkeypatch.setattr(shadow, "write_parquet_once", boom)
    prod = _run(workspace)
    assert (workspace["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").exists()
    assert _same_bits(prod, reference)
    assert not _shadow_file(workspace, name).exists()
    assert "::warning::" in capsys.readouterr().out
    if where == "build":  # one variant failing does not take the other one down
        (other,) = set(NAMES) - {name}
        assert _shadow_file(workspace, other).exists()
    # the next day is not blocked either: nothing half-written is left behind
    assert not list((workspace["out"] / "shadow").rglob("*.tmp"))


def test_the_ne_emission_ignores_the_plants_variants(
    workspace: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A registry with a ``scope = "plants"`` variant: the NE run neither issues it nor
    warns about it (the plants run does)."""
    plants = shadow.Variant(
        "plants_cqr", "plants", "t", pd.Timestamp("2026-01-01"), "active", ("eol",)
    )
    started = [
        shadow.Variant(n, "ne", "test", pd.Timestamp("2026-01-01"), "active")
        for n in NAMES
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [*started, plants])
    _run(workspace)
    assert all(_shadow_file(workspace, n).exists() for n in NAMES)
    assert not _shadow_file(workspace, "plants_cqr").exists()
    assert "::warning::" not in capsys.readouterr().out


def test_a_shadow_that_is_slow_to_import_or_run_cannot_precede_production(
    workspace: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production is on disk before the shadow code runs."""
    seen = {}

    def spy(day, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        seen["prod_exists"] = (
            workspace["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet"
        ).exists()
        return {}

    monkeypatch.setattr(shadow, "emit", spy)
    _run(workspace)
    assert seen == {"prod_exists": True}


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #


def test_the_shadow_replays_bit_for_bit_from_the_snapshot(
    workspace: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run(workspace)
    logged = {n: pd.read_parquet(_shadow_file(workspace, n)) for n in NAMES}
    _revise_store(workspace)  # ONS revises history after the issue
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=workspace["out"],
        models_dir=workspace["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True
    assert exact == dict.fromkeys(NAMES, True)
    for n in NAMES:
        again = pd.read_parquet(
            tmp_path / "replay" / "shadow" / n / _shadow_file(workspace, n).name
        )
        pd.testing.assert_frame_equal(again, logged[n], check_exact=True)


@pytest.mark.parametrize("name", NAMES)
def test_a_tampered_shadow_log_makes_the_replay_fail(
    workspace: dict,
    tmp_path: Path,
    name: str,
) -> None:
    _run(workspace)
    path = _shadow_file(workspace, name)
    logged = pd.read_parquet(path)
    logged.loc[0, "q50"] += 1.0
    logged.to_parquet(path)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=workspace["out"],
        models_dir=workspace["models"],
        shadow_exact=exact,
    )
    assert exact == {n: n != name for n in NAMES}


def test_replay_without_a_shadow_log_just_skips_it(
    workspace: dict,
    tmp_path: Path,
) -> None:
    _run(workspace)
    for n in NAMES:
        _shadow_file(workspace, n).unlink()
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=workspace["out"],
        models_dir=workspace["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == {}
    assert not (tmp_path / "replay" / "shadow").exists()


def test_backfill_issues_only_for_days_with_a_snapshot(
    workspace: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A day without a snapshot is never invented; a day with one is rebuilt from it
    and stamped with the real time of the backfill, not the issue's."""
    real = shadow.load_registry
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    prod = _run(workspace)
    monkeypatch.setattr(shadow, "load_registry", real)
    # a later log with no snapshot recorded (an issue from before snapshots existed)
    old = prod.drop(columns=["inputs_sha256", "code_sha"]).copy()
    old["issue_date"] = old["issue_date"] + pd.Timedelta(days=1)
    old_path = workspace["out"] / f"D+1_{(DAY + pd.Timedelta(days=1)):%Y-%m-%d}.parquet"
    old.to_parquet(old_path)
    assert not any(_shadow_file(workspace, n).exists() for n in NAMES)
    done = shadow.backfill(
        workspace["out"],
        models_dir=workspace["models"],
        now=pd.Timestamp("2026-01-10 20:00", tz="UTC"),
    )
    assert done == [f"{DAY:%Y-%m-%d}"]
    for n in NAMES:
        logged = pd.read_parquet(_shadow_file(workspace, n))
        stamp = pd.Timestamp("2026-01-10 20:00", tz="UTC")
        assert (logged["issued_at"] == stamp).all()
        assert not (workspace["out"] / "shadow" / n / old_path.name).exists()
    assert (
        shadow.backfill(workspace["out"], models_dir=workspace["models"]) == []
    )  # idempotent


# --------------------------------------------------------------------------- #
# Manifest and the readers that must not see the shadow
# --------------------------------------------------------------------------- #

spec = importlib.util.spec_from_file_location(
    "update_manifest", REPO / "scripts" / "ops" / "update_manifest.py"
)
um = importlib.util.module_from_spec(spec)
spec.loader.exec_module(um)


def test_the_manifest_lists_and_guards_the_shadow_logs(tmp_path: Path) -> None:
    (tmp_path / "shadow" / NAME).mkdir(parents=True)
    pd.DataFrame({"x": [1.0]}).to_parquet(tmp_path / "D+1_2026-10-17.parquet")
    log = tmp_path / "shadow" / NAME / "D+1_2026-10-17.parquet"
    pd.DataFrame({"x": [2.0]}).to_parquet(log)
    added = um.update(tmp_path, lambda *_: None)
    assert f"shadow/{NAME}/D+1_2026-10-17.parquet" in added
    assert um.verify(tmp_path) == []
    pd.DataFrame({"x": [3.0]}).to_parquet(log)
    assert any("bytes changed" in p for p in um.verify(tmp_path))
    with pytest.raises(um.ManifestError):
        um.update(tmp_path, lambda *_: None)


def test_the_shadow_directory_is_invisible_to_the_flat_log_readers(
    workspace: dict,
) -> None:
    """Site, digest, watchdog, scoreboard and the calibration history all read
    ``data/forecasts/D+1_*.parquet`` (flat): a shadow file must not match."""
    _run(workspace)
    flat = {p.name for p in workspace["out"].glob("D+1_*.parquet")}
    assert flat == {f"D+1_{DAY:%Y-%m-%d}.parquet"}
    assert all(_shadow_file(workspace, n).exists() for n in NAMES)
    assert not list((workspace["out"] / "shadow").glob("D+1_*"))


PATTERN = (
    r"forecasts/shadow|import shadow|from shadow|SHADOW_SUBDIR|shadow\.toml"
    r"|models/shadow|eol_aifs|SHADOW_MODEL"
)


def test_nothing_that_serves_the_public_mentions_the_shadow() -> None:
    allowed = {
        "scripts/shadow.py",
        "scripts/forecast_daily.py",
        "scripts/forecast_plants.py",
        "scripts/ops/update_manifest.py",
        "scripts/train_shadow.py",
        # ne_chronos_c9's issuer (H126), imported only by shadow.py; serves nothing
        "scripts/shadow_chronos.py",
        # the night shadow NA's issuer (H128): reads the ne_points shadow log as its
        # input, writes night/shadow/h128_na only; imported by nothing that serves
        "scripts/forecast_night_shadow.py",
        # the sol_week shadow (H142): run only by its own forecast-daily steps, writes
        # data/forecasts/shadow/sol_week and its frozen artifacts; imported by nothing
        "scripts/shadow_week.py",
        "scripts/weekly_digest.py",  # a report of the abandonment rules; serves nothing
        "scripts/ops_watchdog.py",  # ops alert: a shadow log exists or not; no numbers
        # writes docs/results/probabilistic_eval.md only: P's rows come from
        # shadow/prod_legacy on days another recipe served (author's split decision,
        # 2026-11-03) and the served ne_points PIT row is labelled descriptive; the
        # site reads only the development coverage table (src/api/results_view.py)
        "scripts/eval_report.py",
        # config/serving.toml: the emission checks the served recipe against the
        # registry; the site reads it with check_registry=False (never the registry)
        "src/data/serving.py",
        # paper/portfolio number generators (docs/papers, docs/portfolio), at a pinned
        # commit: the registry's variant count and family flags, and from
        # shadow_scoreboard.md only the day counts (n) and Holm's m; no shadow forecast
        # or skill is read, and they serve nothing
        "scripts/paper_numbers.py",
        "scripts/portfolio_facts.py",
    }
    offenders = []
    for root in ("src", "scripts", "web"):
        for path in (REPO / root).rglob("*"):
            rel = path.relative_to(REPO).as_posix()
            if (
                not path.is_file()
                or path.suffix
                not in {".py", ".sh", ".js", ".mjs", ".ts", ".tsx", ".html"}
                or rel in allowed
                or "node_modules" in rel
                or "/experiments/" in rel
                or "/dist/" in rel
            ):
                continue
            if re.search(
                PATTERN,
                path.read_text(errors="ignore"),
            ):
                offenders.append(rel)
    assert offenders == [], f"shadow leaks into: {offenders}"




# --------------------------------------------------------------------------- #
# Scoreboard
# --------------------------------------------------------------------------- #

PRO_START = pd.Timestamp("2026-10-13")


def _world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    days: int,
    better: bool,
    names: tuple[str, ...] = (NAME,),
) -> dict:
    """Synthetic EOL world: seed up to 10-12, ``days`` prospective issue days. The
    production median is 8 MW low; the shadow log is centred (``better``) or equal."""
    rng = np.random.default_rng(7)
    seed_days = pd.date_range("2026-08-01", "2026-10-12")
    issue = pd.date_range(PRO_START, periods=days)

    def table(dates: pd.DatetimeIndex) -> pd.DataFrame:
        t = pd.DataFrame(
            {
                "issue_date": np.repeat(dates.to_numpy(), 24),
                "hour": np.tile(np.arange(24), len(dates)),
            }
        )
        t["target_time"] = pd.to_datetime(t["issue_date"]).dt.tz_localize(
            FORTALEZA_TZ
        ) + pd.to_timedelta(24 + t["hour"], unit="h")
        return t

    idx = pd.date_range(
        pd.Timestamp("2026-08-02", tz=FORTALEZA_TZ),
        (issue[-1] + pd.Timedelta(days=2)).tz_localize(FORTALEZA_TZ),
        freq="1h",
    )
    base = 50 + 20 * np.sin((idx.hour.to_numpy() - 6) / 24 * 2 * np.pi)
    gen = pd.Series(base + rng.normal(0, 5, len(idx)), index=idx)
    seed = table(seed_days)
    seed["q0.5"] = 50 + 20 * np.sin((seed["hour"] + 18 - 6) / 24 * 2 * np.pi) - 8
    seed["q0.1"], seed["q0.9"] = seed["q0.5"] - 10, seed["q0.5"] + 10
    seed_path = tmp_path / "seed_eol.parquet"
    seed[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]].to_parquet(
        seed_path
    )
    monkeypatch.setattr(forecast_daily, "calib_seed_path", lambda t: seed_path)

    root = tmp_path / "forecasts"
    for n in names:
        (root / "shadow" / n).mkdir(parents=True)
    for d in issue:
        t = table(pd.DatetimeIndex([d]))
        truth = gen.reindex(pd.DatetimeIndex(t["target_time"])).to_numpy()
        med = truth - 8 + rng.normal(0, 2, 24)
        t["issued_at"] = (d + pd.Timedelta(hours=16)).tz_localize("UTC")
        t["tech"] = "eol"
        t["horizon_h"] = 25 + t["hour"]
        t["persistence"] = truth + rng.normal(0, 10, 24)
        t["clearsky_ghi"] = 0.0
        t["calibrator"] = "mondrian_median_aci"
        prod = t.assign(
            q10=med - 12, q50=med, q90=med + 12, raw_q10=med - 10, raw_q90=med + 10
        )
        mid = (truth + rng.normal(0, 2, 24)) if better else med
        prod.to_parquet(root / f"D+1_{d:%Y-%m-%d}.parquet")
        for n in names:
            shad = t.assign(
                q10=mid - 12,
                q50=mid,
                q90=mid + 12,
                raw_q10=mid - 10,
                raw_q90=mid + 10,
                variant=n,
            )
            shad.to_parquet(root / "shadow" / n / f"D+1_{d:%Y-%m-%d}.parquet")
    models = tmp_path / "models"
    (models / "shadow").mkdir(parents=True)
    shutil.copyfile(seed_path, models / "shadow" / "eol_aifs_seed.parquet")
    return {
        "root": root,
        "models": models,
        "gen": {"eol": gen, "sol": gen},
        "registry": [_variant(n) for n in names],
    }


def _variant(name: str) -> shadow.Variant:
    techs = ("eol",) if name == AIFS else ("sol", "eol")
    return shadow.Variant(
        name, "ne", "test", pd.Timestamp("2026-01-01"), "active", techs
    )


def _score(w: dict, **kw) -> dict:  # noqa: ANN003
    kw.setdefault("techs", ("eol",))
    return shadow.scoreboard(
        w["root"],
        w["gen"],
        load_protocol(),
        w["registry"],
        {"sol": 9000.0, "eol": 25000.0},
        models_dir=w["models"],
        **kw,
    )


@pytest.mark.parametrize("name", ALL)
def test_scoreboard_is_not_significant_below_the_minimum_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    w = _world(tmp_path, monkeypatch, days=25, better=True, names=(name,))
    res = _score(w)
    cell = res["cells"][(name, "eol")]
    assert cell["n_days"] == 25
    assert cell["d_crps_pct"] < 0  # the centred shadow has the lower CRPS
    assert cell["verdict"] == "ainda não significativo (n=25)"
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "ainda não significativo (n=25)" in text
    assert "Holm" in text and name in text


@pytest.mark.parametrize("name", ALL)
def test_scoreboard_declares_a_clear_winner_after_ninety_days_with_holm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    w = _world(tmp_path, monkeypatch, days=95, better=True, names=(name,))
    cell = _score(w)["cells"][(name, "eol")]
    assert cell["n_days"] == 95
    assert cell["p_holm"] < 0.05 and cell["dm"]["mean_diff_cap"] < 0
    assert cell["verdict"] == "significativo: a variante é melhor"
    assert cell["rmse_d_pct"] < 0
    lo, hi = cell["rmse_ci"]
    assert lo <= cell["rmse_d_pct"] <= hi and hi < 0


def test_scoreboard_does_not_call_an_identical_shadow_significant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(shadow.NE_BIAS, "beta", 0.0)  # correction off: same history
    w = _world(tmp_path, monkeypatch, days=95, better=False)
    cell = _score(w)["cells"][(NAME, "eol")]
    assert cell["n_days"] == 95
    assert cell["dm"]["mean_diff_cap"] == pytest.approx(0.0, abs=1e-12)
    assert cell["verdict"] == "não significativo"


@pytest.mark.parametrize("name", ALL)
def test_scoreboard_counts_only_issues_locked_before_their_first_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    w = _world(tmp_path, monkeypatch, days=25, better=True, names=(name,))
    late = w["root"] / "shadow" / name / "D+1_2026-10-20.parquet"
    frame = pd.read_parquet(late)
    frame["issued_at"] = frame["target_time"].min() + pd.Timedelta(
        hours=3
    )  # backfilled
    late.unlink()
    frame.to_parquet(late)
    cell = _score(w)["cells"][(name, "eol")]
    assert cell["n_days"] == 24
    assert cell["n_late"] == 1


@pytest.mark.parametrize("name", ALL)
def test_scoreboard_with_no_shadow_log_reports_zero_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    w = _world(tmp_path, monkeypatch, days=5, better=True, names=(name,))
    shutil.rmtree(w["root"] / "shadow")
    res = _score(w)
    assert res["cells"][(name, "eol")]["n_days"] == 0
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "ainda não significativo (n=0)" in text


@pytest.mark.parametrize("name", ALL)
def test_scoreboard_conformal_replay_matches_the_logged_interval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """Built the way the emission builds it (history, correction, calibrator), the
    scoreboard's replayed interval is the delivered one when the log is the product of
    that construction. Here the logs are synthetic, so only the plumbing is checked:
    the diagnostic exists and is finite."""
    w = _world(tmp_path, monkeypatch, days=12, better=True, names=(name,))
    cell = _score(w)["cells"][(name, "eol")]
    assert np.isfinite(cell["check_var_mw"]) and np.isfinite(cell["check_prod_mw"])


def test_replay_check_does_not_flag_the_clip_to_the_reference_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The logs are clipped to the capacity of the issue, not to the board's reference
    one: a reference far below the logged values must not change the diagnostic (the
    old way, kept as ``_ref_mw``, did: up to 1858 MW of pure clipping on the NE
    solar)."""
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    low = shadow.scoreboard(
        w["root"],
        w["gen"],
        load_protocol(),
        w["registry"],
        {"sol": 9000.0, "eol": 1.0},  # far below the logged values
        models_dir=w["models"],
        techs=("eol",),
    )["cells"][(NAME, "eol")]
    ok = _score(w)["cells"][(NAME, "eol")]
    assert low["check_prod_mw"] == pytest.approx(ok["check_prod_mw"])
    assert low["check_prod_ref_mw"] > ok["check_prod_mw"] + 30.0


def _widen_served(directory: Path, mw: float) -> None:
    """Widen the q10/q90 written in the locked logs of ``directory`` by ``mw`` (the
    raw quantiles the replay calibrates on are left as they are)."""
    for f in sorted(directory.glob("D+1_*.parquet")):
        log = pd.read_parquet(f)
        log["q10"], log["q90"] = log["q10"] - mw, log["q90"] + mw
        f.unlink()
        log.to_parquet(f)


def test_the_scoreboard_scores_the_served_band_not_the_replayed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Since 2026-10-25 (the user's decision) the CRPS grid of each arm is re-aligned
    to the band served in its locked log: widening only the served band of production
    (the replay does not read it) must change production's CRPS and nothing of the
    variant's, and the replay check keeps comparing the replay with the served band."""
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    before = _score(w)["cells"][(NAME, "eol")]
    _widen_served(w["root"], 30.0)
    after = _score(w)["cells"][(NAME, "eol")]
    assert after["n_hours"] == before["n_hours"] > 0
    assert after["crps_prod"] > 1.2 * before["crps_prod"]  # scored on the wider band
    assert after["crps_var"] == pytest.approx(before["crps_var"], rel=1e-12)
    assert after["is_prod"] > before["is_prod"]
    # the replayed band did not move, so its gap to the served one grows
    assert after["check_prod_mw"] > before["check_prod_mw"] + 10.0
    assert after["check_var_mw"] == pytest.approx(before["check_var_mw"])
    text = shadow.render(_score(w), load_protocol(), today="2026-11-10")
    assert "Faixa pontuada = a servida no log travado" in text


def _gap_result(day: str, gap: float, snapshot: bool = True) -> dict:
    cell = {
        "check_cap": 100.0,
        "check_prod_by_day": {pd.Timestamp(day): (gap, snapshot)},
        "check_var_by_day": {},
    }
    return {"cells": {("v", "eol"): cell}}


def test_replay_gap_of_an_old_emission_is_a_visible_warning_not_a_failure() -> None:
    res = _gap_result("2026-10-14", 40.0, snapshot=False)  # 40 % of the capacity
    assert shadow.replay_failures(res) == []
    assert len(shadow.replay_gaps(res)) == 1
    text = shadow.render_replay_check(res)
    assert "**Aviso**" in text
    assert "1 sem snapshot" in text
    assert "0 com snapshot" in text
    assert "FALHA" not in text


def test_replay_gap_of_a_new_emission_fails_but_a_revision_sized_one_does_not() -> None:
    new = shadow.REPLAY_STRICT_FROM.strftime("%Y-%m-%d")
    assert shadow.replay_failures(_gap_result(new, 40.0))  # 40 % of the capacity
    assert shadow.replay_failures(_gap_result(new, 1.3)) == []  # ONS-revision sized
    assert "FALHA" in shadow.render_replay_check(_gap_result(new, 40.0))


EMITTED = pd.Timestamp("2026-10-24")  # the last issue day of a 12-day world


def _emit(
    w: dict,
    cap: float,
    day: pd.Timestamp = EMITTED,
    *,
    served: str | None = None,
    partial: pd.Timestamp | None = None,
) -> None:
    """Turn ``day``'s production log of the world into a real emission: its band is
    the conformal the issue builds (the history before ``day``, y from the ONS read at
    the issue) clipped to [0, cap], and its input snapshot is written next to it with
    the history hash and the capacity the issue recorded. ``served``: another recipe
    served the wind that day (``config/serving.toml``), its band 50 MW above P's in
    the locked log and P's rows in ``shadow/prod_legacy``. ``partial``: the ONS the
    issue read had that day at 4 % of its level (the 2026-11-13 partial file)."""
    root, gen = w["root"], w["gen"]["eol"]
    path = root / f"D+1_{day:%Y-%m-%d}.parquet"
    log = pd.read_parquet(path)
    hist = forecast_daily._calibration_history("eol", day, root)
    read = gen[gen.index <= obs_cutoff(day)].copy()
    if partial is not None:
        read[read.index.normalize() == partial.tz_localize(FORTALEZA_TZ)] *= 0.04
    h = hist.assign(y=read.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy())
    today = log.rename(columns={"raw_q10": "q0.1", "q50": "q0.5", "raw_q90": "q0.9"})
    conf = shadow.conformalize(
        pd.concat([h, today[forecast_daily.SEED_COLUMNS]], ignore_index=True),
        make_calibrator(CALIBRATOR["eol"]),
    )
    conf = conf[conf["issue_date"] == day]
    oni = pd.Series([0.1], pd.DatetimeIndex(["2026-09-01"], name="month"), name="oni")
    enc = ri.encode(
        ri.Inputs(
            pd.DataFrame({"x": [0.0]}),
            {},
            {"ne_eol": read, "ne_sol": read},
            oni,
            {
                "history_sha256": {"eol": ri.table_sha256(hist)},
                "capacity_mw": {"eol": cap},
            },
        )
    )
    (root / "inputs").mkdir(exist_ok=True)
    ri.publish(root / "inputs", ri.snapshot_path(root / "inputs", day, "ne"), enc)
    log = log.assign(
        q10=conf["conf_lo"].clip(0, cap).to_numpy(),
        q90=conf["conf_hi"].clip(0, cap).to_numpy(),
        served_by="primary",
        inputs_sha256=enc.sha256,
    )
    path.unlink()
    if served:
        serving.legacy_path(path).parent.mkdir(parents=True, exist_ok=True)
        log.to_parquet(serving.legacy_path(path))
        log = log.assign(recipe=served, q10=log["q10"] + 50.0, q90=log["q90"] + 50.0)
    log.to_parquet(path)


def _board(w: dict, gen: pd.Series, cap: float) -> dict:
    return shadow.scoreboard(
        w["root"],
        {"eol": gen, "sol": gen},
        load_protocol(),
        w["registry"],
        {"sol": 9000.0, "eol": cap},
        models_dir=w["models"],
        techs=("eol",),
    )


def _failed_on(res: dict, day: pd.Timestamp = EMITTED) -> list[str]:
    """Production's FALHA lines of ``day`` (the world's shadow bands are synthetic)."""
    return [
        m
        for m in shadow.replay_failures(res)
        if m.startswith("produção") and f"{day:%Y-%m-%d}" in m
    ]


def test_an_ons_revision_after_the_issue_is_not_a_failure_but_a_divergence_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The board replays every day with today's ONS. When the ONS revised the realized
    after an issue, today's replay misses the logged band although the emission is
    reproducible: rebuilt from its own snapshot (the ONS it read, the history whose
    hash it recorded) the gap is 0, so it is told as a revision, never as a FALHA
    (malhadinha 10-22..10-27). A band that does not come back from its own inputs
    still fails."""
    cap = 100.0  # tolerance 3 MW
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    _emit(w, cap)
    revised = w["gen"]["eol"].copy()
    late = (revised.index >= pd.Timestamp("2026-10-20", tz=FORTALEZA_TZ)) & (
        revised.index <= obs_cutoff(EMITTED)
    )
    revised[late] += 25.0  # the ONS re-published four days of the realized
    assert _failed_on(_board(w, w["gen"]["eol"], cap)) == []  # unrevised: no gap
    res = _board(w, revised, cap)
    gap = res["cells"][(NAME, "eol")]["check_prod_by_day"][EMITTED][0]
    assert gap > 0.03 * cap  # today's replay misses the band...
    assert _failed_on(res) == []  # ...but the emission's own inputs rebuild it
    text = shadow.render_replay_check(res)
    assert "revisou o gerado depois da emissão" in text
    assert f"produção / eol {EMITTED:%Y-%m-%d}" in text
    # a band that is not what its inputs give: a real divergence fails
    path = w["root"] / f"D+1_{EMITTED:%Y-%m-%d}.parquet"
    log = pd.read_parquet(path)
    log["q90"] = log["q90"] + 10.0
    path.unlink()
    log.to_parquet(path)
    assert _failed_on(_board(w, revised, cap))


def test_the_emission_replay_clips_to_the_capacity_the_emission_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The NE band is clipped to the SIGA capacity of the issue day (the snapshot's
    ``capacity_mw``), not to the board's reference capacity."""
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    _emit(w, 60.0)  # binds: the synthetic band reaches ~80 MW
    log = pd.read_parquet(w["root"] / f"D+1_{EMITTED:%Y-%m-%d}.parquet")
    assert log["q90"].max() == 60.0
    revised = w["gen"]["eol"] + 25.0
    res = _board(w, revised, 100.0)
    assert res["exact"][("produção", "eol", EMITTED)] == 0.0
    assert _failed_on(res) == []


def test_the_emission_replay_reads_the_seed_the_emission_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refit rewrites the seed on disk after the emission: the history no longer has
    the hash the emission recorded, so the board looks for the seed kept next to the
    snapshots; without it the emission cannot be rebuilt and its gap stays a FALHA."""
    cap = 100.0
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    seed_file = forecast_daily.calib_seed_path("eol")
    original = pd.read_parquet(seed_file)
    _emit(w, cap)
    revised = w["gen"]["eol"] + 25.0  # every hour revised: today's replay misses
    original.assign(**{"q0.9": original["q0.9"] + 1.0}).to_parquet(seed_file)  # refit
    res = _board(w, revised, cap)
    assert _failed_on(res)  # not rebuildable: a FALHA
    assert np.isnan(res["exact"][("produção", "eol", EMITTED)])
    text = shadow.render_replay_check(res)
    assert f"**Sem reconstrução**: produção / eol {EMITTED:%Y-%m-%d} (" in text
    ri.publish_seed(w["root"] / "inputs", "eol", original)
    assert _failed_on(_board(w, revised, cap)) == []


def test_a_band_its_own_inputs_do_not_rebuild_fails_even_within_the_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every production emission with a snapshot is rebuilt from its own inputs, not
    only the ones today's ONS puts above 3 % of the capacity: a band 1 MW off (inside
    the 30 MW tolerance of 1000 MW) is not what its emission built, and fails."""
    cap = 1000.0
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    _emit(w, cap)
    res = _board(w, w["gen"]["eol"], cap)
    assert res["exact"][("produção", "eol", EMITTED)] == 0.0
    assert _failed_on(res) == []
    path = w["root"] / f"D+1_{EMITTED:%Y-%m-%d}.parquet"
    log = pd.read_parquet(path)
    log["q90"] = log["q90"] - 1.0
    path.unlink()
    log.to_parquet(path)
    res = _board(w, w["gen"]["eol"], cap)
    assert res["cells"][(NAME, "eol")]["check_prod_by_day"][EMITTED][0] < 0.03 * cap
    assert res["exact"][("produção", "eol", EMITTED)] == pytest.approx(1.0)
    (line,) = _failed_on(res)
    assert line.endswith("(com as entradas da emissão: 1.000 MW)")


def test_an_emission_that_read_an_implausible_ons_fails_and_is_no_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 11-14..16 issues read a partial ONS file (wind at ~4 % of its level, solar
    0) and their bands come back exactly from their own snapshots, so the board told
    them as ONS revisions and nothing alerted. A day whose snapshot ONS fails
    ``forecast_daily.implausible_days`` is a FALHA naming the column, the day and the
    ratio, and is no revision (the plain revision: the test above)."""
    cap = 100.0
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    bad = pd.Timestamp("2026-10-22")
    _emit(w, cap, partial=bad)
    res = _board(w, w["gen"]["eol"] + 25.0, cap)  # today's ONS: the real day, revised
    assert res["exact"][("produção", "eol", EMITTED)] == 0.0  # it read what it logged
    assert _failed_on(res) == [
        f"produção / eol {EMITTED:%Y-%m-%d}: entrada implausível na emissão: "
        f"ne_eol {bad:%Y-%m-%d} a 4% da mediana dos 7 dias anteriores"
    ]
    text = shadow.render_replay_check(res)
    assert f"**FALHA**: {_failed_on(res)[0]}" in text.splitlines()
    assert "**Revisão do ONS**" not in text  # its only gap is this day: no revision


def test_a_shadow_that_read_the_same_implausible_snapshot_fails_with_that_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every NE shadow of 11-14..16 recorded production's snapshot hash (they read the
    same partial ONS), but only production's line named the cause: a shadow's failed
    as a bare "N MW" gap, and one within the tolerance passed. A shadow log that
    recorded a snapshot whose ONS fails ``forecast_daily.implausible_days`` is a FALHA
    with the same cause, whatever its gap."""
    cap = 100.0
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    bad = pd.Timestamp("2026-10-22")
    _emit(w, cap, partial=bad)
    day = f"{EMITTED:%Y-%m-%d}"
    sha = pd.read_parquet(w["root"] / f"D+1_{day}.parquet")["inputs_sha256"].iloc[0]
    var = w["root"] / "shadow" / NAME / f"D+1_{day}.parquet"
    log = pd.read_parquet(var).assign(inputs_sha256=sha)
    var.unlink()
    log.to_parquet(var)
    res = _board(w, w["gen"]["eol"] + 25.0, cap)  # today's ONS: the real day, revised
    mine = [
        m for m in shadow.replay_failures(res) if m.startswith(f"{NAME} / eol {day}")
    ]
    assert mine == [
        f"{NAME} / eol {day}: entrada implausível na emissão: "
        f"ne_eol {bad:%Y-%m-%d} a 4% da mediana dos 7 dias anteriores"
    ]


def test_the_emission_replay_reads_ps_rows_on_a_day_another_recipe_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a day ``ne_points`` served the wind (since 2026-11-04) the locked log holds
    the served band; production's band, the one rebuilt, is P's in prod_legacy."""
    cap = 100.0
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    _emit(w, cap, served="ne_points")
    res = _board(w, w["gen"]["eol"] + 25.0, cap)  # revised: the exact replay decides
    assert res["exact"][("produção", "eol", EMITTED)] == 0.0
    assert _failed_on(res) == []


def test_a_day_served_by_the_climatology_is_not_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tech that went out by the climatology (2026-10-25) issued no model and no
    conformal band: there is nothing to reproduce, so the day stays out of the check
    instead of failing it by the whole distance between the two (8074 MW on the NE
    wind)."""
    w = _world(tmp_path, monkeypatch, days=12, better=True)
    path = w["root"] / f"D+1_{EMITTED:%Y-%m-%d}.parquet"
    log = pd.read_parquet(path).assign(served_by=operational_d1.LAST_RESORT)
    log["q90"] = log["q90"] + 5000.0
    path.unlink()
    log.to_parquet(path)
    cell = _score(w)["cells"][(NAME, "eol")]
    assert EMITTED not in cell["check_prod_by_day"]
    assert EMITTED - pd.Timedelta(days=1) in cell["check_prod_by_day"]


@pytest.mark.parametrize("name", NAMES)
def test_scoreboard_rebuilds_exactly_what_the_emission_built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """Issue the variant day by day with the emission function (history, correction,
    own logs, calibrator); the scoreboard, which rebuilds the whole series at once,
    must reproduce every delivered interval of the shadow to the last digit."""
    w = _world(tmp_path, monkeypatch, days=12, better=False, names=(name,))
    root, gen = w["root"], w["gen"]["eol"]
    for path in sorted(root.glob("D+1_*.parquet")):
        day = pd.Timestamp(path.stem.removeprefix("D+1_"))
        prod = pd.read_parquet(path)
        raw = pd.DataFrame(
            {
                "q0.1": prod["raw_q10"],
                "q0.5": prod["q50"],
                "q0.9": prod["raw_q90"],
            }
        )
        rows = shadow.BUILDERS[name](
            "eol",
            day,
            prod,
            raw,
            gen,
            25000.0,
            forecast_daily._calibration_history("eol", day, root),
            shadow._own_logs(root / "shadow" / name, day),
            name=name,
        )
        target = shadow.shadow_path(day, name, root)
        target.unlink()
        rows.to_parquet(target)
    cell = _score(w)["cells"][(name, "eol")]
    assert cell["n_days"] == 12
    assert cell["check_var_mw"] < 1e-6


def test_scoreboard_shows_the_three_variants_with_holm_over_five_comparisons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ne_bias and ne_level x 2 series + ne_aifs x 1 (wind only) = the family m = 5."""
    w = _world(tmp_path, monkeypatch, days=12, better=True, names=ALL)
    res = _score(w, techs=("sol", "eol"))
    assert [k for k in res["cells"]] == [
        *[(n, t) for n in NAMES for t in ("sol", "eol")],
        (AIFS, "eol"),
    ]
    assert {c["family"] for c in res["cells"].values()} == {5}
    assert (AIFS, "sol") not in res["cells"]
    for n in ALL:
        assert res["cells"][(n, "eol")]["n_days"] == 12
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "p Holm (m=5)" in text and "5 comparações" in text
    for n in ALL:
        assert f"| `{n}` | NE eólica | 12 |" in text
    assert f"| `{AIFS}` | NE solar" not in text


def test_the_holm_family_is_the_declared_one_not_what_has_a_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A variant with no log yet still counts in m: it is declared, not observed."""
    w = _world(tmp_path, monkeypatch, days=12, better=True, names=NAMES)
    w["registry"] = [*w["registry"], _variant(AIFS)]  # no log for it
    res = _score(w, techs=("sol", "eol"))
    assert {c["family"] for c in res["cells"].values()} == {5}
    assert res["cells"][(AIFS, "eol")]["n_days"] == 0
    assert res["cells"][(AIFS, "eol")]["verdict"] == "ainda não significativo (n=0)"


# --------------------------------------------------------------------------- #
# ne_aifs: the AIFS as a 4th NWP, an artifact of its own, wind only
# --------------------------------------------------------------------------- #

COLS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]


@pytest.fixture(scope="module")
def trained_aifs(trained: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``eol_aifs`` (GFS + IFS + ICON + AIFS columns) and its seed."""
    root = tmp_path_factory.mktemp("aifs")
    extras = {m: _nwp(seed=10 + i) for i, m in enumerate(SHADOW_EXTRAS)}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
        frame, _, feats = operational_d1.build_frames(
            Settings(_env_file=None),
            "eol",
            trained["nwp"],
            gen=_gen("eol"),
            extra_nwp=extras,
        )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {
        "trained_through": str(obs_cutoff(DAY)),
        "tech": "eol",
        "nwp_extra": list(SHADOW_EXTRAS),
    }
    model.save(root / "eol_aifs.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[COLS].to_parquet(root / "eol_aifs_seed.parquet")
    return {"dir": root, "extras": extras}


@pytest.fixture()
def aifs_ws(
    workspace: dict, trained_aifs: dict, monkeypatch: pytest.MonkeyPatch
) -> dict:
    """The NE workspace with the three variants active and a live AIFS to fetch."""
    shutil.copytree(trained_aifs["dir"], workspace["models"] / "shadow")
    state: dict = {"calls": [], "frames": dict(trained_aifs["extras"])}

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        state["calls"].append((model, grouped, len(locations)))
        if model is None:
            return workspace["nwp"]
        frame = state["frames"][model]
        if isinstance(frame, Exception):
            raise frame
        return frame

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in ALL]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    return {**workspace, "state": state}


def _no_snapshot_hash(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Bit for bit but the wall clock and the hash of the snapshot (which now also
    holds the AIFS, so it is a different file by construction)."""
    drop = ["issued_at", "inputs_sha256"]
    return (
        list(a.columns) == list(b.columns)
        and ri.compare_exact(
            a.drop(columns=drop), b.drop(columns=drop), ["tech", "hour"]
        )
        == []
    )


def _production_without_aifs(ws: dict, monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """The same day issued with only the two older variants (no AIFS fetched)."""
    shutil.rmtree(ws["out"])
    started = [_variant(n) for n in NAMES]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    out = _run(ws)
    shutil.rmtree(ws["out"])
    return out


def _snapshot(ws: dict, prod: pd.DataFrame) -> ri.Inputs:
    sha = prod["inputs_sha256"].iloc[0]
    return ri.load(ri.snapshot_path(ws["out"] / "inputs", DAY, "ne"), sha)


def test_ne_aifs_is_issued_next_to_production_from_the_same_snapshot(
    aifs_ws: dict,
) -> None:
    prod = _run(aifs_ws)
    logged = pd.read_parquet(_shadow_file(aifs_ws, AIFS))
    assert list(logged.columns) == [*prod.columns, "variant"]
    assert (logged["variant"] == AIFS).all()
    assert (logged["tech"] == "eol").all() and len(logged) == 24  # wind only
    eol = prod[prod["tech"] == "eol"].reset_index(drop=True)
    for col in ("issue_date", "hour", "target_time", "inputs_sha256", "issued_at"):
        assert logged[col].equals(eol[col])
    # its own artifact, not production's
    mine = D1QuantileModel.load(aifs_ws["models"] / "shadow" / "eol_aifs.json.gz")
    assert (logged["model_sha256"] == mine.meta["sha256"]).all()
    assert mine.meta["sha256"] not in set(prod["model_sha256"])
    assert (logged["model_trained_through"] == mine.meta["trained_through"]).all()
    assert not logged["q50"].equals(eol["q50"])  # a different forecast
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()
    assert logged["q90"].max() <= CAPACITY["EOL"] and logged["q10"].min() >= 0
    assert all(_shadow_file(aifs_ws, n).exists() for n in ALL)  # all three shadows


def test_the_aifs_costs_one_grouped_request_set_and_lands_in_the_snapshot(
    aifs_ws: dict,
) -> None:
    prod = _run(aifs_ws)
    aifs_calls = [c for c in aifs_ws["state"]["calls"] if c[0] == AIFS_NWP]
    assert aifs_calls == [(AIFS_NWP, True, 5)]  # once, the five sites in one group
    snap = _snapshot(aifs_ws, prod)
    assert snap.extra[AIFS_NWP] is not None and len(snap.extra[AIFS_NWP])
    assert set(snap.extra[AIFS_NWP]["location_id"]) == set(snap.nwp["location_id"])
    # the shadow model's IFS/ICON are recorded too (production here is GFS-only)
    assert set(snap.extra) == set(SHADOW_EXTRAS)


def test_the_ne_aifs_log_is_write_once(
    aifs_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_write_once(
        monkeypatch,
        _shadow_file(aifs_ws, AIFS),
        AIFS,
        lambda i: _run(aifs_ws),
        lambda: drop_production_log(aifs_ws),
    )


def test_production_is_the_same_with_and_without_ne_aifs(
    aifs_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served rows are bit for bit the same; only ``inputs_sha256`` moves, because the
    snapshot now carries the AIFS."""
    with_aifs = _run(aifs_ws)
    without = _production_without_aifs(aifs_ws, monkeypatch)
    assert _no_snapshot_hash(with_aifs, without)
    assert with_aifs["inputs_sha256"].iloc[0] != without["inputs_sha256"].iloc[0]


@pytest.mark.parametrize("why", ["fetch_fails", "gap"])
def test_without_the_aifs_there_is_no_ne_aifs_and_production_is_intact(
    aifs_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    why: str,
) -> None:
    """Missing NWP is not invented: no AIFS (or a hole in it) at issue time means no
    shadow that day, only a ``::warning::``; production and the other shadows run."""
    frames = aifs_ws["state"]["frames"]
    if why == "fetch_fails":
        frames[AIFS_NWP] = SourceError("open-meteo down")
    else:
        gap = frames[AIFS_NWP].copy()
        for version in (1, 2):
            gap.loc[
                gap["timestamp"].dt.hour == 14, nwp_column("wind_speed_100m", version)
            ] = np.nan
        frames[AIFS_NWP] = gap
    prod = _run(aifs_ws)
    out = capsys.readouterr().out
    assert (aifs_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").exists()
    assert not _shadow_file(aifs_ws, AIFS).exists()
    assert "::warning::" in out and AIFS in out
    assert all(_shadow_file(aifs_ws, n).exists() for n in NAMES)
    if why == "fetch_fails":  # the snapshot says it was missing, not that it was zero
        assert _snapshot(aifs_ws, prod).extra[AIFS_NWP] is None
    assert _no_snapshot_hash(prod, _production_without_aifs(aifs_ws, monkeypatch))
    assert not list((aifs_ws["out"].parent / "out").rglob("*.tmp"))


def test_a_crash_in_the_aifs_fetch_cannot_stop_production(
    aifs_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    aifs_ws["state"]["frames"][AIFS_NWP] = RuntimeError("anything at all")
    prod = _run(aifs_ws)
    assert len(prod) == 48 and not _shadow_file(aifs_ws, AIFS).exists()
    assert _no_snapshot_hash(prod, _production_without_aifs(aifs_ws, monkeypatch))


def test_a_failing_ne_aifs_build_does_not_take_the_other_shadows_down(
    aifs_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("injected")

    monkeypatch.setitem(shadow.BUILDERS, AIFS, boom)
    _run(aifs_ws)
    assert not _shadow_file(aifs_ws, AIFS).exists()
    assert all(_shadow_file(aifs_ws, n).exists() for n in NAMES)


def test_ne_aifs_calibrates_on_its_own_seed_not_on_production_history(
    aifs_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = _run(aifs_ws)
    aifs_log = pd.read_parquet(_shadow_file(aifs_ws, AIFS))
    shutil.rmtree(aifs_ws["out"])
    # production's seed moves: production's interval moves, ne_aifs does not
    moved = {}
    for tech in ("sol", "eol"):
        seed = pd.read_parquet(forecast_daily.calib_seed_path(tech)).copy()
        seed[["q0.1", "q0.5", "q0.9"]] += 400.0
        moved[tech] = tmp_path / f"moved_{tech}.parquet"
        seed.to_parquet(moved[tech])
    monkeypatch.setattr(forecast_daily, "calib_seed_path", lambda t: moved[t])
    second = _run(aifs_ws)
    assert not _no_snapshot_hash(first, second)
    again = pd.read_parquet(_shadow_file(aifs_ws, AIFS))
    assert (
        ri.compare_exact(
            again.drop(columns=["issued_at", "inputs_sha256"]),
            aifs_log.drop(columns=["issued_at", "inputs_sha256"]),
            ["tech", "hour"],
        )
        == []
    )
    # ... and the shadow's own seed moves ne_aifs's interval (not its median)
    shutil.rmtree(aifs_ws["out"])
    path = aifs_ws["models"] / "shadow" / "eol_aifs_seed.parquet"
    seed = pd.read_parquet(path)
    seed[["q0.1", "q0.5", "q0.9"]] += 400.0
    seed.to_parquet(path)
    _run(aifs_ws)
    third = pd.read_parquet(_shadow_file(aifs_ws, AIFS))
    assert third["q50"].equals(aifs_log["q50"])
    assert not third[["q10", "q90"]].equals(aifs_log[["q10", "q90"]])


def test_ne_aifs_replays_bit_for_bit_from_the_snapshot(
    aifs_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(aifs_ws)
    logged = pd.read_parquet(_shadow_file(aifs_ws, AIFS))
    _revise_store(aifs_ws)
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=aifs_ws["out"],
        models_dir=aifs_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys(ALL, True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / AIFS / _shadow_file(aifs_ws, AIFS).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_the_replay_finds_the_shadow_artifact_by_the_sha_in_the_log(
    aifs_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retrained since the issue: the log's artifact is in the shadow archive."""
    _run(aifs_ws)
    active = aifs_ws["models"] / "shadow" / "eol_aifs.json.gz"
    sha = D1QuantileModel.load(active).meta["sha256"]
    archive = aifs_ws["models"] / "shadow" / "archive"
    archive.mkdir()
    shutil.move(active, archive / f"eol_aifs_{sha[:12]}.json.gz")
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=aifs_ws["out"],
        models_dir=aifs_ws["models"],
        shadow_exact=exact,
    )
    assert exact == dict.fromkeys(ALL, True)
    (archive / f"eol_aifs_{sha[:12]}.json.gz").unlink()  # gone: reported, not hidden
    exact.clear()
    forecast_daily.replay(
        DAY,
        tmp_path / "replay2",
        log_dir=aifs_ws["out"],
        models_dir=aifs_ws["models"],
        shadow_exact=exact,
    )
    assert exact == {NAME: True, LEVEL: True, AIFS: False}


def test_a_tampered_ne_aifs_log_makes_the_replay_fail(
    aifs_ws: dict, tmp_path: Path
) -> None:
    _run(aifs_ws)
    path = _shadow_file(aifs_ws, AIFS)
    logged = pd.read_parquet(path)
    logged.loc[0, "q50"] += 1.0
    logged.to_parquet(path)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=aifs_ws["out"],
        models_dir=aifs_ws["models"],
        shadow_exact=exact,
    )
    assert exact == {NAME: True, LEVEL: True, AIFS: False}


def test_old_emissions_without_the_aifs_in_the_snapshot_still_replay_exactly(
    aifs_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issued before ne_aifs existed: the snapshot has no AIFS key, there is no
    ne_aifs log; the replay of production and of the older shadows is untouched."""
    started = [_variant(n) for n in NAMES]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    _run(aifs_ws)
    assert (
        AIFS_NWP
        not in _snapshot(
            aifs_ws, pd.read_parquet(aifs_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet")
        ).extra
    )
    monkeypatch.setattr(
        shadow, "load_registry", lambda *a, **k: [_variant(n) for n in ALL]
    )
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=aifs_ws["out"],
        models_dir=aifs_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys(NAMES, True)
    assert not (tmp_path / "replay" / "shadow" / AIFS).exists()


def test_backfill_never_invents_an_aifs_for_a_snapshot_that_has_none(
    aifs_ws: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: [])
    _run(aifs_ws)
    monkeypatch.setattr(
        shadow, "load_registry", lambda *a, **k: [_variant(n) for n in ALL]
    )
    done = shadow.backfill(aifs_ws["out"], models_dir=aifs_ws["models"])
    assert done == [f"{DAY:%Y-%m-%d}"]
    assert all(_shadow_file(aifs_ws, n).exists() for n in NAMES)
    assert not _shadow_file(aifs_ws, AIFS).exists()
    assert "::warning::" in capsys.readouterr().out


def test_the_shadow_artifacts_are_invisible_to_the_production_model_readers() -> None:
    """Production reads ``data/operational/models/*.json.gz`` flat; the shadow
    artifact, its seed, archive and cards live one level down."""
    models = REPO / "data" / "operational" / "models"
    assert (models / "shadow" / "eol_aifs.json.gz").exists()
    assert (models / "shadow" / "eol_aifs_seed.parquet").exists()
    flat = {p.name for p in models.glob("*") if p.is_file()}
    assert not [n for n in flat if "aifs" in n]
    assert not list(models.glob("*.json.gz")) == []  # the production ones are there
    assert "eol_aifs.json.gz" not in {p.name for p in models.glob("*.json.gz")}
    assert not [p for p in (models / "archive").glob("*aifs*")]


def test_replay_check_clips_at_the_issue_capacity_not_at_the_logged_q90(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    # clipping at the issue's largest logged q90 would hide a replayed interval
    # above the logged one whenever the capacity clip does not bind
    from types import SimpleNamespace

    import data.sources.aneel_siga as siga

    days = [pd.Timestamp("2026-10-20"), pd.Timestamp("2026-10-21")]
    plant = shadow._Series(
        "cacimbas",
        "eol",
        pd.Series(dtype=float),
        999.0,
        SimpleNamespace(capacity_mw=176.0),
    )
    assert shadow._issue_caps(plant, days) == dict.fromkeys(days, 176.0)
    ne = shadow._Series("sol", "sol", pd.Series(dtype=float), 8000.0)
    monkeypatch.setattr(siga, "SIGA_CACHE", tmp_path / "none.parquet")
    assert shadow._issue_caps(ne, days) == dict.fromkeys(days, 8000.0)
    monkeypatch.setattr(siga, "SIGA_CACHE", tmp_path / "siga.parquet")
    (tmp_path / "siga.parquet").write_bytes(b"")
    monkeypatch.setattr(
        siga,
        "ne_capacity_mw",
        lambda d, today=None: {"SOL": 12000.0 + pd.Timestamp(d).day, "EOL": 1.0},
    )
    monkeypatch.setattr(
        pd, "read_parquet", lambda _p: pd.DataFrame({"snapshot": [days[1]]})
    )
    assert shadow._issue_caps(ne, days) == {days[0]: 12020.0, days[1]: 12021.0}


def test_a_retired_family_variant_keeps_its_cells_in_holm_as_p_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protocol v3: the family m is declared, a missing cell counts as p = 1
    (``holm_adjust(m=...)``). Retiring a family variant (an abandonment rule) must not
    make the correction of the survivors lighter; a retired descriptive one adds
    nothing."""
    name = NAMES[0]
    w = _world(tmp_path, monkeypatch, days=95, better=True, names=(name,))
    alone = _score(w)["cells"][(name, "eol")]
    retired = shadow.Variant(
        "gone", "ne", "test", pd.Timestamp("2026-01-01"), "retired", ("sol", "eol"),
        versus=name,
    )  # fmt: skip
    gone_desc = shadow.Variant(
        "gone_desc", "ne", "test", pd.Timestamp("2026-01-01"), "retired", ("eol",),
        family=False,
    )  # fmt: skip
    w["registry"] = [*w["registry"], retired, gone_desc]
    res = _score(w)  # techs = ("eol",): "gone" declared 2 cells (eol, eol vs name)
    cell = res["cells"][(name, "eol")]
    raw = alone["dm"]["p"]
    assert raw > 0 and alone["p_holm"] == pytest.approx(raw, rel=1e-9, abs=0)
    assert cell["p_holm"] == pytest.approx(min(1.0, 3 * raw), rel=1e-9, abs=0)
    assert ("gone", "eol") not in res["cells"]  # retired: not scored
    text = shadow.render(res, load_protocol(), today="2026-11-10")
    assert "p Holm (m=3)" in text
