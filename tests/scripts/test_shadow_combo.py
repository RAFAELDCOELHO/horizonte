# ruff: noqa: F811
"""ne_wind_combo (docs/results/ne_wind_combo.md, H82b): the NE wind shadow with the 12
IFS ENS columns of ``ne_ens`` and then the 4 plan columns of ``plan_cut_state`` (arm EV
of H82a), issued by ``ne_ens``' own step from the same single read of the run.

What the pre-registration and the declaration demand and these tests pin: the live data
is only the 00 UTC run of D (no complete run: no issue, never filled in) and the live
copy of the plan of D (absent: the 4 columns NaN, still issued, the day counted; never
another day, never D+1); poisoning the future changes nothing at tolerance zero and the
plan of D does; the shadow can fail without touching production or ``ne_ens``; the log
carries both sources and replays bit for bit; the artifact is arm EV; it stays out of
the Holm family (m = 15)."""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import forecast_daily
import numpy as np
import operational_d1
import pandas as pd
import pytest
import shadow
import shadow_ens as se
import train_shadow
from test_forecast_daily import (  # noqa: F401 -- fixtures + helpers of the NE tests
    DAY,
    _forbid_network,
    _gen,
    _nwp,
    _oni,
    _revise_store,
    trained,
    workspace,
)
from test_shadow import _run, _shadow_file, _variant, assert_write_once
from test_shadow_ens import (  # noqa: F401 -- the synthetic store and ne_ens' fixtures
    ENS,
    NOW,
    _fetcher,
    _live_columns,
    _store,
    _synthetic_columns,
    trained_ens,
)
from test_shadow_plan_cut import (
    AROUND,
    ONE,
    PLAN,
    _live,
    _scale_of_d,
    _synthetic_plan,
    _want_columns,
)

from data.config import Settings
from data.operational import obs_cutoff
from evaluation.protocol import load_protocol
from models import d1
from models.d1 import D1QuantileModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import plan_cut_state as pcs  # noqa: E402

NAME = "ne_wind_combo"
BASE = ("ne_bias", "ne_level")
EXTRAS = ("ecmwf_ifs025", "icon_global")
HIST = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]


@pytest.fixture(scope="module")
def trained_combo(trained_ens: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``eol_combo`` (production features + 12 + 4) and its seed, next to
    ``eol_ens``."""
    root = tmp_path_factory.mktemp("combo")
    shutil.copytree(trained_ens["dir"], root, dirs_exist_ok=True)
    frame = _synthetic_plan(trained_ens["frame"])
    feats = [*trained_ens["features"], *PLAN]
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {
        "trained_through": str(obs_cutoff(DAY)),
        "tech": "eol",
        "nwp_extra": list(EXTRAS),
    }
    model.save(root / "eol_combo.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[HIST].to_parquet(root / "eol_combo_seed.parquet")
    return {"dir": root, "frame": frame, "features": feats}


@pytest.fixture()
def combo_ws(
    workspace: dict,
    trained_ens: dict,
    trained_combo: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    shutil.copytree(trained_combo["dir"], workspace["models"] / "shadow")
    frames = dict(trained_ens["extras"])

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        return workspace["nwp"] if model is None else frames[model]

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in BASE] + [
        shadow.Variant(n, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("eol",))
        for n in ("ne_ens", NAME)
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    live_dir = _live(tmp_path / "ons_forecast", AROUND)
    monkeypatch.setattr(pcs, "LIVE_DIR", live_dir)
    return {**workspace, "registry": started, "live": live_dir}


def _emit(ws: dict, ds=None, **kw) -> dict:  # noqa: ANN001, ANN003
    ds = _store() if ds is None else ds
    return shadow.emit_ens(
        DAY,
        ws["out"],
        models_dir=ws["models"],
        now=kw.pop("now", NOW),
        fetch=kw.pop("fetch", _fetcher(ds)),
        **kw,
    )


def _log(ws: dict, name: str = NAME) -> pd.DataFrame:
    return pd.read_parquet(_shadow_file(ws, name))


# --------------------------------------------------------------------------- #
# The emission, with ne_ens, from one read
# --------------------------------------------------------------------------- #


def test_ne_wind_combo_is_issued_with_ne_ens_from_a_single_read(combo_ws: dict) -> None:
    prod = _run(combo_ws)
    assert not _shadow_file(
        combo_ws, NAME
    ).exists()  # production's step never issues it
    reads = []
    inner = _fetcher(_store())

    def counted(day):  # noqa: ANN001, ANN202
        reads.append(day)
        return inner(day)

    before = (combo_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").read_bytes()
    assert _emit(combo_ws, fetch=counted) == {"ne_ens": "written", NAME: "written"}
    assert reads == [DAY]  # one read of the run for both variants
    assert (combo_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").read_bytes() == before
    logged = _log(combo_ws)
    assert list(logged.columns) == [
        *prod.columns,
        "variant",
        *ENS,
        *se.LOG_COLS,
        *PLAN,
        *shadow.PLAN_LOG_COLS,
    ]
    assert len(logged) == 24 and (logged["variant"] == NAME).all()
    assert (logged["issued_at"] == NOW).all()
    # the 12 are ne_ens' own, from the same run; the 4 the study's, from the plan of D
    ens = _log(combo_ws, "ne_ens")
    pd.testing.assert_frame_equal(
        logged[[*ENS, *se.LOG_COLS]], ens[[*ENS, *se.LOG_COLS]], check_exact=True
    )
    want = _want_columns(_scale_of_d(combo_ws)).loc[logged["hour"]]
    pd.testing.assert_frame_equal(
        logged[PLAN], want.reset_index(drop=True), check_exact=True
    )
    assert (logged["plan_status"] == "ok").all()
    assert (logged["plan_day"] == f"{DAY:%Y-%m-%d}").all()
    mine = D1QuantileModel.load(combo_ws["models"] / "shadow" / "eol_combo.json.gz")
    assert (logged["model_sha256"] == mine.meta["sha256"]).all()
    assert not logged["q50"].equals(ens["q50"])


def test_the_log_is_write_once(combo_ws: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(combo_ws)
    assert_write_once(
        monkeypatch,
        _shadow_file(combo_ws, NAME),
        NAME,
        lambda i: _emit(combo_ws, now=NOW + pd.Timedelta(minutes=i)),
        None,  # the emission's own guard skips a log that exists: race it
    )


def _poison_later(ws: dict) -> object:
    """After the emission: every plan of programming day >= D+1 corrupted, the store
    holding other runs (D-1, D+1) with a gale, and the ONS history revised."""
    _live(ws["live"], [DAY + ONE, DAY + 2 * ONE], poison_from=DAY + ONE)
    _revise_store(ws)
    return _store(poison={DAY + ONE: 99.0, DAY - ONE: -9.0})


def test_poisoning_the_future_changes_nothing_and_the_plan_of_d_does(
    combo_ws: dict,
) -> None:
    _run(combo_ws)
    _emit(combo_ws)
    clean = _log(combo_ws)
    _shadow_file(combo_ws, NAME).unlink()
    _emit(combo_ws, _poison_later(combo_ws))
    pd.testing.assert_frame_equal(_log(combo_ws), clean, check_exact=True)
    # not empty for the plan: poisoning the plan of D moves the columns and quantiles
    _shadow_file(combo_ws, NAME).unlink()
    _live(combo_ws["live"], [DAY], poison_from=DAY)
    _emit(combo_ws)
    early = _log(combo_ws)
    assert not early[PLAN].equals(clean[PLAN]) and not early["q50"].equals(clean["q50"])


def test_red_control_a_reader_of_the_plan_of_d_plus_1_is_caught(
    combo_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = pcs.read_plan
    monkeypatch.setattr(
        pcs, "read_plan", lambda day, source="hist": real(day + ONE, source)
    )
    _run(combo_ws)
    _emit(combo_ws)
    clean = _log(combo_ws)
    _shadow_file(combo_ws, NAME).unlink()
    _emit(combo_ws, _poison_later(combo_ws))
    assert not _log(combo_ws)[PLAN].equals(clean[PLAN])


@pytest.mark.parametrize("why", ["absent", "incomplete", "store_down"])
def test_without_a_complete_run_there_is_no_issue_and_it_is_never_filled_in(
    combo_ws: dict, capsys: pytest.CaptureFixture[str], why: str
) -> None:
    prod = _run(combo_ws)
    if why == "store_down":

        def down(day):  # noqa: ANN001, ANN202
            raise ConnectionError("dynamical.org unreachable")

        status = _emit(combo_ws, fetch=down)
    else:
        ds = _store().isel(init_time=[0]) if why == "absent" else _store(nan_lead=33.0)
        status = _emit(combo_ws, ds)
    assert "::warning::" in capsys.readouterr().out
    assert not _shadow_file(combo_ws, NAME).exists()
    assert NAME not in status or status[NAME] == "no run"
    # a later slot with the run complete still issues
    later = NOW + pd.Timedelta(hours=1)
    assert _emit(combo_ws, now=later) == {"ne_ens": "written", NAME: "written"}
    assert (_log(combo_ws)["issued_at"] == later).all()
    assert pd.read_parquet(combo_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").equals(prod)


@pytest.mark.parametrize("why", ["missing", "other_day", "unreadable"])
def test_with_the_run_and_no_live_copy_of_d_it_is_issued_with_the_4_nan(
    combo_ws: dict, why: str
) -> None:
    """As in plan_cut_state (ne_wind_combo.md, "Dado ao vivo"): a copy of D that
    cannot be read is no copy of D, the 4 columns NaN and the day issued."""
    path = combo_ws["live"] / f"{DAY:%Y-%m-%d}.csv.xz"
    if why == "missing":
        path.unlink()  # D-1 and D+1 are there: neither is ever borrowed
    elif why == "unreadable":
        path.write_bytes(b"not an xz file")
    else:
        _live(combo_ws["live"], [DAY], header_day={DAY: DAY - ONE})
    _run(combo_ws)
    assert _emit(combo_ws) == {"ne_ens": "written", NAME: "written"}
    logged = _log(combo_ws)  # issued: the day counts
    assert len(logged) == 24 and logged[PLAN].isna().all().all()
    assert (logged["plan_status"] == why).all()
    assert np.isfinite(logged[ENS].to_numpy()).all()
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()


# --------------------------------------------------------------------------- #
# Isolation: the shadow can fail, production and ne_ens do not notice
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("where", ["fetch", "plan", "issuer", "replay"])
def test_an_exception_in_the_shadow_cannot_change_production_or_its_exit_code(
    combo_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    _run(combo_ws)
    log = combo_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet"
    before = log.read_bytes()

    def raises(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("anything at all")

    kw: dict = {}
    if where == "fetch":
        kw["fetch"] = raises
    elif where == "plan":
        monkeypatch.setattr(shadow, "plan_input", raises)
    elif where == "issuer":
        monkeypatch.setitem(shadow.BUILDERS, NAME, raises)
    else:
        monkeypatch.setattr(forecast_daily, "replay", raises)
    status = _emit(combo_ws, **kw)
    out = capsys.readouterr().out
    assert "::warning::" in out and "not issued" in out
    assert NAME not in status or str(status[NAME]).startswith(("failed", "no run"))
    assert log.read_bytes() == before  # production's log: byte for byte
    assert not _shadow_file(combo_ws, NAME).exists()
    if where in ("plan", "issuer"):  # the same read still gives ne_ens its log
        assert status["ne_ens"] == "written"
        ens = _log(combo_ws, "ne_ens")
        assert len(ens) == 24 and np.isfinite(ens[ENS].to_numpy()).all()


# --------------------------------------------------------------------------- #
# Replay, backfill
# --------------------------------------------------------------------------- #


def test_ne_wind_combo_replays_bit_for_bit_from_the_snapshot_and_its_log(
    combo_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(combo_ws)
    _emit(combo_ws)
    logged = _log(combo_ws)
    _revise_store(combo_ws)
    _live(combo_ws["live"], [DAY], poison_from=DAY)  # the file changes: the log is read
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=combo_ws["out"],
        models_dir=combo_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True
    assert exact == dict.fromkeys((*BASE, "ne_ens", NAME), True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / NAME / _shadow_file(combo_ws, NAME).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


@pytest.mark.parametrize("column", ["ens_mean_mossoro", "plan_sin_dia"])
def test_a_tampered_log_makes_the_replay_fail(
    combo_ws: dict, tmp_path: Path, column: str
) -> None:
    _run(combo_ws)
    _emit(combo_ws)
    path = _shadow_file(combo_ws, NAME)
    logged = pd.read_parquet(path)
    logged.loc[0, column] += 0.5  # an input the log claims it used, either source
    logged.to_parquet(path)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=combo_ws["out"],
        models_dir=combo_ws["models"],
        shadow_exact=exact,
    )
    assert exact[NAME] is False and exact["ne_ens"] is True


def test_ne_wind_combo_is_not_backfilled(combo_ws: dict) -> None:
    _run(combo_ws)
    assert shadow.backfill(combo_ws["out"], models_dir=combo_ws["models"]) == []
    assert not _shadow_file(combo_ws, NAME).exists()


# --------------------------------------------------------------------------- #
# The artifact: it is arm EV
# --------------------------------------------------------------------------- #

MONTH = pd.Timestamp("2026-01-01")


@pytest.fixture()
def light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)


def test_combo_window_frame_is_ne_ens_history_then_plan_history(
    trained: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extras = {m: _nwp(seed=20 + i) for i, m in enumerate(EXTRAS)}
    monkeypatch.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(
        train_shadow,
        "raw_or_fetched",
        lambda settings, model: (
            trained["nwp"] if model == "gfs_global" else extras[model]
        ),
    )
    monkeypatch.setattr(
        train_shadow, "drop_nwp_gaps", lambda f, feats, label="": (f, 0)
    )
    monkeypatch.setattr(train_shadow, "POINTS_TRAIN_START", pd.Timestamp("2025-04-01"))
    days = pd.date_range("2025-06-01", "2025-06-10")
    keys = pd.DataFrame(
        {
            "issue_date": np.repeat(days.to_numpy(), 24),
            "hour": np.tile(np.arange(24), len(days)),
        }
    )
    ens = _synthetic_columns(keys)
    ens_path = tmp_path / "features.parquet"
    ens.to_parquet(ens_path)
    # a combo log after the file: its 12 columns extend the history, as ne_ens' would
    logdir = tmp_path / "shadow" / NAME
    logdir.mkdir(parents=True)
    later = keys.assign(issue_date=pd.Timestamp("2025-06-11")).iloc[:24]
    later.assign(**dict.fromkeys(ENS, 4.0)).to_parquet(
        logdir / "D+1_2025-06-11.parquet"
    )
    plan_path = tmp_path / "ne_eol_cols.parquet"
    keys.assign(**dict.fromkeys(PLAN, 0.5)).to_parquet(plan_path)
    monkeypatch.setattr(pcs, "LIVE_DIR", _live(tmp_path / "live", []))
    frame, feats = train_shadow.combo_window_frame(
        Settings(_env_file=None), _gen("eol"), tmp_path, ens_path, plan_path
    )
    assert feats[-16:] == [*ENS, *PLAN]  # production's, then the 12, then the 4
    at = frame[frame["issue_date"].isin(days)].sort_values(["issue_date", "hour"])
    want = ens.sort_values(["issue_date", "hour"])
    assert np.array_equal(at[list(ENS)].to_numpy(), want[list(ENS)].to_numpy())
    assert at[PLAN].eq(0.5).all().all()
    log_day = frame[frame["issue_date"] == pd.Timestamp("2025-06-11")]
    assert log_day[list(ENS)].eq(4.0).all().all() and log_day[PLAN].isna().all().all()


def test_the_artifact_of_a_month_reproduces_arm_ev_of_that_month(
    trained_combo: dict, tmp_path: Path, light: None
) -> None:
    frame, feats = trained_combo["frame"], trained_combo["features"]
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(frame, feats, MONTH, tmp_path, seed=seed, variant=NAME)
    root = tmp_path / "shadow"
    art = D1QuantileModel.load(root / "eol_combo.json.gz")
    assert art.meta["sha256"] == sha and art.meta["variant"] == NAME
    assert art.meta["experiment"] == "docs/results/ne_wind_combo.md"
    assert art.meta["train_start"] == "2024-03-01"
    assert art.meta["ens_columns"] == list(ENS) and art.meta["plan_columns"] == PLAN
    assert art.features[-16:] == [*ENS, *PLAN]
    test = frame[frame["issue_date"].dt.to_period("M") == MONTH.to_period("M")]
    walk = operational_d1.fit_month_model(
        frame, feats, pd.Timestamp("2024-03-01"), MONTH
    ).predict(test)
    mine = art.predict(test)
    for q in ("q0.1", "q0.5", "q0.9"):
        assert np.abs(mine[q].to_numpy() - walk[q].to_numpy()).max() == 0.0
    assert (root / "archive" / f"eol_combo_{sha[:12]}.json.gz").exists()
    assert list(pd.read_parquet(root / "eol_combo_seed.parquet").columns) == HIST


def test_the_seed_is_arm_ev_cut_the_day_before_start() -> None:
    arm = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2026-11-24", "2026-11-25"]),
            "hour": 0,
            "target_time": pd.Timestamp("2026-11-26", tz="America/Fortaleza"),
            "q0.1": 1.0,
            "q0.5": 2.0,
            "q0.9": 3.0,
        }
    )
    got = train_shadow.cut_seed(arm, NAME)
    assert list(got.columns) == HIST and len(got) == 1


# --------------------------------------------------------------------------- #
# The registry, the Holm family, the workflow
# --------------------------------------------------------------------------- #


def test_the_variant_has_its_tables_and_is_a_late_one_with_the_plan() -> None:
    assert (
        shadow.SHADOW_ARTIFACT[NAME] == "eol_combo" and shadow.OWN_TECH[NAME] == "eol"
    )
    assert NAME in shadow.BUILDERS and shadow.RECIPES[NAME].own_seed
    assert NAME in shadow.LATE_NE_VARIANTS and NAME in shadow.PLAN_VARIANTS
    assert set(shadow.SHADOW_NWP[NAME]) == set(EXTRAS)
    assert NAME in train_shadow.VARIANTS


def test_the_registry_declares_ne_wind_combo_descriptive_from_11_25() -> None:
    variant = {v.name: v for v in shadow.load_registry()}[NAME]
    assert variant.scope == "ne" and variant.status == "active"
    assert variant.techs == ("eol",) and variant.primary == "crps"
    assert variant.family is False and variant.versus is None
    assert variant.start == pd.Timestamp("2026-11-25")
    assert "docs/results/ne_wind_combo.md" in variant.description


def test_it_is_scored_outside_the_family_and_m_stays_fifteen(tmp_path: Path) -> None:
    from test_shadow_plants import _plants

    registry = [v for v in shadow.load_registry() if v.status == "active"]
    (tmp_path / "forecasts").mkdir()
    res = shadow.scoreboard(
        tmp_path / "forecasts",
        {"sol": _gen("sol"), "eol": _gen("eol")},
        load_protocol(),
        registry,
        {"sol": 9000.0, "eol": 25000.0},
        models_dir=tmp_path,
        plants=_plants(),
    )
    cell = res["cells"][(NAME, "eol")]
    assert cell["in_family"] is False and cell["verdict"].startswith("descritiva")
    members = [k for k, c in res["cells"].items() if c["in_family"]]
    assert len(members) == 15 == cell["family"]


def _steps(name_of_workflow: str, job: str) -> list[str]:
    text = (ROOT / ".github/workflows" / name_of_workflow).read_text()
    body = text[text.index(f"\n  {job}:") :]
    return re.split(r"\n      - (?=name:|uses:|run:)", body)




