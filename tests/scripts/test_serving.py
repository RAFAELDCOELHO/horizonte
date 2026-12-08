# ruff: noqa: F811
"""config/serving.toml (scripts/serving.py): a shadow recipe SERVED in place of the
production recipe P, by the user's decision of 2026-11-03 with retroactive proof
(docs/results/hypothesis_ledger.md, "Desvio da política: promoção por prova
retroativa").

The promises: from ``since`` on, the served rows of a tech are bit for bit the rows its
shadow log holds (same snapshot, artifact, seed, own log); P is still issued and kept
write-once in ``shadow/prod_legacy``; everything that is P's (its calibration history,
the shadows built on it, the night product, the scoreboard's incumbent) keeps reading
P; a recipe that cannot issue leaves the day to P; a served day replays bit for bit."""

from __future__ import annotations

import shutil
from pathlib import Path

import forecast_daily
import forecast_night as fn
import pandas as pd
import pytest
import replay_inputs as ri
import shadow
from test_forecast_daily import (  # noqa: F401 -- fixtures + helpers of the NE tests
    DAY,
    _forbid_network,
    _revise_store,
    trained,
    workspace,
)
from test_forecast_night import DAY as NIGHT_DAY
from test_forecast_night import SPECS, tree  # noqa: F401 -- the night tree fixture
from test_forecast_night import _emit as _night_emit
from test_shadow import (
    NAME,
    _run,
    _score,
    _shadow_file,
    _world,
    drop_production_log,
)
from test_shadow_per_nwp import PER, SOL, per_ws, trained_per  # noqa: F401
from test_shadow_points import ALL as POINTS_ALL
from test_shadow_points import (  # noqa: F401
    MODELS,
    POINTS,
    points_ws,
    trained_points,
)
from test_shadow_sol_points import trained_sol  # noqa: F401

from data import serving
from data.exceptions import SourceError
from evaluation.protocol import load_protocol
from models.d1 import D1QuantileModel

KEY = ["tech", "hour"]


def _serve(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    since: pd.Timestamp = DAY,
    **recipes: str,
) -> None:
    """A ``config/serving.toml`` with one block per ``tech=variant``."""
    path = tmp_path / "serving.toml"
    path.write_text(
        "".join(
            f'[{t}]\nvariant = "{v}"\nsince = "{since:%Y-%m-%d}"\n'
            for t, v in recipes.items()
        )
    )
    monkeypatch.setattr(serving, "SERVING_PATH", path)


def _no_serving(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(serving, "SERVING_PATH", tmp_path / "absent.toml")


def _log(ws: dict) -> Path:
    return forecast_daily.forecast_path(DAY, ws["out"])


def _bits(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Bit for bit, same columns, but the wall clock of each run (``issued_at``)."""
    a = a.drop(columns="issued_at").reset_index(drop=True)
    b = b.drop(columns="issued_at").reset_index(drop=True)
    return list(a.columns) == list(b.columns) and ri.compare_exact(a, b, KEY) == []


def _unserved(
    ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, names: tuple[str, ...]
) -> dict:
    """The world without serving: production's log, the shadows' logs and P's
    calibration history for the next day; then the outputs are removed."""
    _no_serving(monkeypatch, tmp_path)
    _run(ws)
    after = DAY + pd.Timedelta(days=1)
    world = {
        "log": pd.read_parquet(_log(ws)),
        "shadows": {n: pd.read_parquet(_shadow_file(ws, n)) for n in names},
        "history": {
            t: forecast_daily._calibration_history(t, after, ws["out"])
            for t in ("sol", "eol")
        },
    }
    shutil.rmtree(ws["out"])
    return world


# --------------------------------------------------------------------------- #
# The configuration
# --------------------------------------------------------------------------- #


def test_the_repo_serves_ne_points_in_the_wind_and_nothing_in_the_sun() -> None:
    """The decision of 2026-11-03 (the solar is NOT served: +1.3 % retroactive, a
    generic ensemble effect, H94; the prospective n = 6 pointed the other way), and the
    recipe is an active NE shadow of that tech (builder, artifact and seed exist)."""
    got = serving.load()
    assert {t: v for t, (v, _) in got.items()} == {"eol": "ne_points"}
    registry = {v.name: v for v in shadow.load_registry()}
    for tech, (name, since) in got.items():
        assert shadow.OWN_TECH[name] == tech and name in shadow.BUILDERS
        assert registry[name].status == "active" and tech in registry[name].techs
        assert registry[name].scope == "ne" and since >= registry[name].start
    assert serving.wanted(pd.Timestamp("2026-11-03")) == {}  # nothing before since


@pytest.mark.parametrize(
    "body",
    [
        '[wind]\nvariant = "ne_points"\nsince = "2026-11-04"\n',  # not a tech
        '[eol]\nvariant = "ne_points"\n',  # no since
        'eol = "ne_points"\n',  # not a block
    ],
)
def test_a_malformed_serving_file_is_refused(tmp_path: Path, body: str) -> None:
    path = tmp_path / "serving.toml"
    path.write_text(body)
    with pytest.raises(serving.ServingError):
        serving.load(path)


def test_without_the_file_everything_is_p(tmp_path: Path) -> None:
    assert serving.load(tmp_path / "absent.toml") == {}


def test_p_rows_keep_the_logs_tech_order_and_need_the_legacy_file(
    tmp_path: Path,
) -> None:
    log = pd.DataFrame(
        {"tech": ["sol", "sol", "eol", "eol"], "hour": [0, 1, 0, 1], "q50": 1.0}
    )
    path = tmp_path / "D+1_2026-11-04.parquet"
    assert serving.p_rows(log, path).equals(log)  # no recipe: the log is P's
    served = log.assign(recipe=["production"] * 2 + ["ne_points"] * 2)
    with pytest.raises(FileNotFoundError):
        serving.p_rows(served, path)
    legacy = serving.legacy_path(path)
    legacy.parent.mkdir(parents=True)
    log[log["tech"] == "eol"].assign(q50=2.0).to_parquet(legacy)
    got = serving.p_rows(served, path)
    assert list(got["tech"]) == ["sol", "sol", "eol", "eol"]
    assert list(got["q50"]) == [1.0, 1.0, 2.0, 2.0] and "recipe" not in got
    assert serving.p_source(served, path, "eol") == legacy
    assert serving.p_source(served, path, "sol") == path


# --------------------------------------------------------------------------- #
# The served day (T1) and the day before since
# --------------------------------------------------------------------------- #


def test_from_since_the_wind_is_the_ne_points_shadow_and_p_goes_to_prod_legacy(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _unserved(points_ws, monkeypatch, tmp_path, POINTS_ALL)
    _serve(monkeypatch, tmp_path, eol=POINTS)
    _run(points_ws)
    log = pd.read_parquet(_log(points_ws))
    assert list(log.columns) == [*world["log"].columns, "recipe"]
    eol = log[log["tech"] == "eol"]
    sol = log[log["tech"] == "sol"]
    assert (eol["recipe"] == POINTS).all() and (eol["served_by"] == "primary").all()
    assert (sol["recipe"] == "production").all()
    # the served wind is the shadow's own rows, bit for bit (same run, same clock)
    shadow_log = pd.read_parquet(_shadow_file(points_ws, POINTS))
    want = shadow_log.drop(columns=["variant", "served_by"])
    mine = eol.drop(columns=["recipe", "served_by"])
    assert list(mine.columns) == list(want.columns)
    assert ri.compare_exact(mine, want, KEY) == []
    assert (
        not eol["q50"]
        .reset_index(drop=True)
        .equals(world["log"].query("tech == 'eol'")["q50"].reset_index(drop=True))
    )  # and it is not P
    # the sun is P, and P's wind went write-once to prod_legacy
    assert _bits(sol.drop(columns="recipe"), world["log"].query("tech == 'sol'"))
    legacy = pd.read_parquet(serving.legacy_path(_log(points_ws)))
    assert _bits(legacy, world["log"].query("tech == 'eol'"))
    # every shadow (built on P) is what it is without serving
    for name, logged in world["shadows"].items():
        assert _bits(pd.read_parquet(_shadow_file(points_ws, name)), logged), name


def test_from_since_the_sun_is_the_sol_per_nwp_shadow(
    per_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _unserved(per_ws, monkeypatch, tmp_path, (SOL, PER))
    _serve(monkeypatch, tmp_path, sol=PER)
    _run(per_ws)
    log = pd.read_parquet(_log(per_ws))
    sol = log[log["tech"] == "sol"]
    assert (sol["recipe"] == PER).all()
    want = pd.read_parquet(_shadow_file(per_ws, PER)).drop(
        columns=["variant", "served_by"]
    )
    assert ri.compare_exact(sol.drop(columns=["recipe", "served_by"]), want, KEY) == []
    assert _bits(
        log[log["tech"] == "eol"].drop(columns="recipe"),
        world["log"].query("tech == 'eol'"),
    )
    legacy = pd.read_parquet(serving.legacy_path(_log(per_ws)))
    assert _bits(legacy, world["log"].query("tech == 'sol'"))
    for name, logged in world["shadows"].items():
        assert _bits(pd.read_parquet(_shadow_file(per_ws, name)), logged), name


def test_before_since_the_issue_is_exactly_the_one_without_serving(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _unserved(points_ws, monkeypatch, tmp_path, POINTS_ALL)
    _serve(monkeypatch, tmp_path, since=DAY + pd.Timedelta(days=1), eol=POINTS)
    _run(points_ws)
    log = pd.read_parquet(_log(points_ws))
    assert "recipe" not in log and _bits(log, world["log"])
    assert not serving.legacy_path(_log(points_ws)).exists()


# --------------------------------------------------------------------------- #
# A recipe that cannot issue (T2)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("why", ["points_missing", "artifact_stale"])
def test_a_served_recipe_that_cannot_issue_leaves_the_day_to_p(
    points_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    why: str,
) -> None:
    """A missing run of the points, or an artifact too old for ``check_model_age``:
    the day is P's, marked ``recipe = production``, with a warning; nothing invented."""
    if why == "points_missing":
        for m in MODELS:
            points_ws["state"]["frames"][f"points:{m}"] = SourceError("down")
    world = _unserved(points_ws, monkeypatch, tmp_path, ())
    if why == "artifact_stale":
        real = shadow.check_model_age

        def stale(name: str, through: str, day: pd.Timestamp) -> None:
            if name == "eol_points":
                raise RuntimeError("eol_points is too old to issue")
            real(name, through, day)

        monkeypatch.setattr(shadow, "check_model_age", stale)
    capsys.readouterr()
    _serve(monkeypatch, tmp_path, eol=POINTS)
    _run(points_ws)
    out = capsys.readouterr().out
    log = pd.read_parquet(_log(points_ws))
    assert (log.query("tech == 'eol'")["recipe"] == "production_fallback").all()
    assert (log.query("tech == 'sol'")["recipe"] == "production").all()
    assert _bits(log.drop(columns="recipe"), world["log"])
    assert not serving.legacy_path(_log(points_ws)).exists()
    assert "::warning::serving ne_points" in out and "P served" in out


# --------------------------------------------------------------------------- #
# What is P's stays P's (T3, T4, T8)
# --------------------------------------------------------------------------- #


def test_p_calibration_history_never_sees_the_served_rows(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The next day's P calibrates on P's rows, exactly as without serving: so P after
    a reversion is the P it would have been (the one-step revert, T7)."""
    world = _unserved(points_ws, monkeypatch, tmp_path, ())
    _serve(monkeypatch, tmp_path, eol=POINTS)
    _run(points_ws)
    after = DAY + pd.Timedelta(days=1)
    for tech in ("sol", "eol"):
        got = forecast_daily._calibration_history(tech, after, points_ws["out"])
        pd.testing.assert_frame_equal(got, world["history"][tech], check_exact=True)
    raw = pd.read_parquet(_log(points_ws)).query("tech == 'eol'")
    assert not raw["q50"].equals(world["log"].query("tech == 'eol'")["q50"])


def test_the_scoreboard_incumbent_stays_p_on_served_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every day's log becomes the shadow's rows (served), P moved to prod_legacy: the
    scoreboard is the same text, the cell still the shadow against P."""
    w = _world(tmp_path, monkeypatch, days=25, better=True, names=(NAME,))
    protocol = load_protocol()
    before = shadow.render(_score(w), protocol, today="2026-11-10")
    for path in sorted(w["root"].glob("D+1_*.parquet")):
        legacy = serving.legacy_path(path)
        legacy.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, legacy)
        served = pd.read_parquet(w["root"] / "shadow" / NAME / path.name)
        served.drop(columns="variant").assign(recipe=NAME).to_parquet(path)
    res = _score(w)
    # not the shadow against itself
    assert res["cells"][(NAME, "eol")]["d_crps_pct"] < 0
    assert shadow.render(res, protocol, today="2026-11-10") == before


def test_the_night_product_blends_p_on_a_served_day(tree: dict) -> None:
    """H68 blends P: with the NE log served by another recipe and P in prod_legacy, the
    night log is byte for byte the one of the P day (the provenance hash names the P
    file, whose bytes are the same)."""
    root = tree["root"]
    assert _night_emit(tree) == "written"
    night = root / "data/forecasts/night" / f"D+1_{NIGHT_DAY:%Y-%m-%d}.parquet"
    before = pd.read_parquet(night)
    night.unlink()
    log = root / "data/forecasts" / f"D+1_{NIGHT_DAY:%Y-%m-%d}.parquet"
    legacy = serving.legacy_path(log)
    legacy.parent.mkdir(parents=True)
    shutil.move(log, legacy)
    p = pd.read_parquet(legacy)
    p.assign(q50=p["q50"] + 7.0, recipe="ne_points").to_parquet(log)
    assert _night_emit(tree) == "written"
    pd.testing.assert_frame_equal(pd.read_parquet(night), before, check_exact=True)
    assert fn.replay(NIGHT_DAY, root, specs=SPECS) == 0.0


# --------------------------------------------------------------------------- #
# Replay (T5) and write-once (T6)
# --------------------------------------------------------------------------- #


def test_a_served_day_replays_bit_for_bit_with_the_artifact_archived(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _serve(monkeypatch, tmp_path, eol=POINTS)
    _run(points_ws)
    active = points_ws["models"] / "shadow" / "eol_points.json.gz"
    sha = D1QuantileModel.load(active).meta["sha256"]
    archive = points_ws["models"] / "shadow" / "archive"
    archive.mkdir(exist_ok=True)
    shutil.move(active, archive / f"eol_points_{sha[:12]}.json.gz")
    _revise_store(points_ws)
    _forbid_network(monkeypatch)
    _no_serving(monkeypatch, tmp_path)  # the log, not today's configuration, decides
    exact: dict = {}
    out = tmp_path / "replay"
    _, ok = forecast_daily.replay(
        DAY,
        out,
        log_dir=points_ws["out"],
        models_dir=points_ws["models"],
        shadow_exact=exact,
    )
    assert ok is True and exact == dict.fromkeys(POINTS_ALL, True)
    again = pd.read_parquet(forecast_daily.forecast_path(DAY, out))
    assert ri.compare_exact(again, pd.read_parquet(_log(points_ws)), KEY) == []
    legacy = serving.legacy_path(_log(points_ws))
    replayed = pd.read_parquet(
        serving.legacy_path(forecast_daily.forecast_path(DAY, out))
    )
    assert ri.compare_exact(replayed, pd.read_parquet(legacy), KEY) == []


@pytest.mark.parametrize("which", ["served", "legacy"])
def test_a_tampered_served_or_legacy_log_fails_the_replay(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, which: str
) -> None:
    _serve(monkeypatch, tmp_path, eol=POINTS)
    _run(points_ws)
    path = (
        _log(points_ws) if which == "served" else serving.legacy_path(_log(points_ws))
    )
    frame = pd.read_parquet(path)
    row = frame.index[frame["tech"] == "eol"][0]
    frame.loc[row, "q50"] += 1.0
    frame.to_parquet(path)
    _, ok = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=points_ws["out"],
        models_dir=points_ws["models"],
    )
    assert ok is False


def test_prod_legacy_is_write_once(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A second emission of the day (production's log gone, a later clock) finds P's
    file and leaves it byte for byte."""
    _serve(monkeypatch, tmp_path, eol=POINTS)
    _run(points_ws)
    legacy = serving.legacy_path(_log(points_ws))
    before = legacy.read_bytes()
    drop_production_log(points_ws)
    _run(points_ws)
    assert legacy.read_bytes() == before
    assert (
        pd.read_parquet(_log(points_ws))["issued_at"].iloc[0]
        != pd.read_parquet(legacy)["issued_at"].iloc[0]
    )  # the second run did issue, with its own clock


# --------------------------------------------------------------------------- #
# Robustness (review of 2026-11-03): a bad configuration, a mixed day, the registry
# --------------------------------------------------------------------------- #


def test_a_malformed_serving_file_still_issues_p(
    points_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """A broken config/serving.toml never stops the issue: the day is P's, warned."""
    world = _unserved(points_ws, monkeypatch, tmp_path, ())
    bad = tmp_path / "bad.toml"
    bad.write_text('[wind]\nvariant = "ne_points"\nsince = "2026-01-01"\n')
    monkeypatch.setattr(serving, "SERVING_PATH", bad)
    capsys.readouterr()
    _run(points_ws)
    out = capsys.readouterr().out
    assert _bits(pd.read_parquet(_log(points_ws)), world["log"])
    assert not serving.legacy_path(_log(points_ws)).exists()
    assert "::warning::serving" in out


def test_a_mixed_day_serves_p_for_every_tech(
    points_ws: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One tech by the climatology (no model ran, the shadows do not run): the served
    recipe of the other is not served either; that day is P's, said in the log."""
    real = forecast_daily.issue_tech

    def sol_fails(tech: str, *a: object, **k: object) -> pd.DataFrame:
        if tech == "sol":
            raise RuntimeError("the solar issue is down")
        return real(tech, *a, **k)

    monkeypatch.setattr(forecast_daily, "issue_tech", sol_fails)
    monkeypatch.setattr(forecast_daily, "alert_last_resort", lambda *a, **k: None)

    def issue() -> pd.DataFrame:
        return forecast_daily.run(
            DAY, points_ws["out"], models_dir=points_ws["models"], last_resort=True
        )

    _no_serving(monkeypatch, tmp_path)
    issue()
    p = pd.read_parquet(_log(points_ws))
    shutil.rmtree(points_ws["out"])
    _serve(monkeypatch, tmp_path, eol=POINTS)
    issue()
    log = pd.read_parquet(_log(points_ws))
    assert (log.query("tech == 'sol'")["served_by"] == "climatology").all()
    assert (log.query("tech == 'eol'")["recipe"] == "production_fallback").all()
    assert _bits(log.drop(columns="recipe"), p)
    assert not serving.legacy_path(_log(points_ws)).exists()


REGISTRY = (
    '[[variant]]\nname = "ne_points"\nscope = "ne"\ndescription = "d"\n'
    'start = "2026-10-18"\nstatus = "{status}"\ntechs = ["eol"]\n'
)


@pytest.mark.parametrize(
    ("variant", "status", "tech"),
    [
        ("ne_pointz", "active", "eol"),  # not declared
        ("ne_points", "retired", "eol"),  # not active
        ("ne_points", "active", "sol"),  # not a shadow of that tech
    ],
)
def test_serving_refuses_a_recipe_that_is_not_an_active_shadow_of_the_tech(
    tmp_path: Path, variant: str, status: str, tech: str
) -> None:
    registry = tmp_path / "shadow.toml"
    registry.write_text(REGISTRY.format(status=status))
    path = tmp_path / "serving.toml"
    path.write_text(f'[{tech}]\nvariant = "{variant}"\nsince = "2026-11-04"\n')
    with pytest.raises(serving.ServingError):
        serving.load(path, registry=registry)


def test_serving_accepts_an_active_shadow_of_the_tech(tmp_path: Path) -> None:
    registry = tmp_path / "shadow.toml"
    registry.write_text(REGISTRY.format(status="active"))
    path = tmp_path / "serving.toml"
    path.write_text('[eol]\nvariant = "ne_points"\nsince = "2026-11-04"\n')
    got = serving.load(path, registry=registry)
    assert got == {"eol": ("ne_points", pd.Timestamp("2026-11-04"))}


def test_a_fallback_day_is_p_and_needs_no_legacy_file(tmp_path: Path) -> None:
    log = pd.DataFrame({"tech": ["eol"], "hour": [0], "q50": 1.0})
    path = tmp_path / "D+1_2026-11-05.parquet"
    got = serving.p_rows(log.assign(recipe="production_fallback"), path)
    assert got.equals(log)
    assert (
        serving.p_source(log.assign(recipe="production_fallback"), path, "eol") == path
    )


def test_recipe_mix_counts_issue_days_per_recipe_and_the_first_served() -> None:
    days = pd.to_datetime(["2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"])
    frame = pd.DataFrame(
        {
            "issue_date": days.repeat(2),
            "tech": ["sol", "eol"] * 4,
            "recipe": [
                None,
                None,  # an old log: no column, P
                "production",
                "ne_points",
                "production",
                "production_fallback",
                "production",
                "ne_points",
            ],
        }
    )
    mix = serving.recipe_mix(frame)
    assert mix["eol"] == {
        "days": {"production": 1, "production_fallback": 1, "ne_points": 2},
        "first_served": pd.Timestamp("2026-11-04"),
    }
    assert mix["sol"] == {"days": {"production": 4}, "first_served": None}


def test_the_public_date_says_the_issue_and_the_first_target_day() -> None:
    assert (
        serving.issue_phrase(pd.Timestamp("2026-11-04"))
        == "a partir da previsão emitida em 04/11/2026 (dia 05/11 em diante)"
    )


def test_the_ens_rehearsal_copies_p_and_the_served_recipes_earlier_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rehearse_ens`` replays production in a scratch root: on a served day it needs
    P's file and the served recipe's earlier logs there, as the emission had."""
    day, root, out = pd.Timestamp("2026-11-06"), tmp_path / "root", tmp_path / "out"
    log = forecast_daily.forecast_path(day, root)
    log.parent.mkdir(parents=True)
    rows = pd.DataFrame({"issue_date": [day], "tech": ["eol"], "hour": [0]})
    rows.assign(recipe=POINTS).to_parquet(log)
    legacy = serving.legacy_path(log)
    legacy.parent.mkdir(parents=True)
    rows.to_parquet(legacy)
    own = root / "shadow" / POINTS
    own.mkdir(parents=True)
    for d in ("2026-11-05", "2026-11-06"):  # the day itself is not copied
        rows.to_parquet(own / f"D+1_{d}.parquet")
    seen: dict = {}

    def capture(d: pd.Timestamp, where: Path, **kwargs: object) -> dict:
        seen["files"] = sorted(
            p.relative_to(where).as_posix() for p in Path(where).rglob("*.parquet")
        )
        return {}

    monkeypatch.setattr(shadow, "emit_ens", capture)
    shadow.rehearse_ens(day, out, root, registry=[])
    assert seen["files"] == [
        "D+1_2026-11-06.parquet",
        "shadow/ne_points/D+1_2026-11-05.parquet",
        "shadow/prod_legacy/D+1_2026-11-06.parquet",
    ]
