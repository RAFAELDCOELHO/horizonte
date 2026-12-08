# ruff: noqa: F811
"""ne_ens (docs/results/ne_ifs_ens.md, H76b): the NE wind shadow with the 12 columns of
the ECMWF IFS ENS 100 m wind of the dynamical.org, issued by its own step after the
production issue.

What the pre-registration demands and these tests pin: only the 00 UTC run of D, read
at the emission (an absent or incomplete run is no issue, never filled in, never
another run); poisoning what comes after the emission changes nothing; the shadow can
fail without touching production; the log carries the issue time, the source, the run
and the 12 columns, and replays bit for bit; the artifact reproduces arm E."""

from __future__ import annotations

import json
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

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from models import d1
from models.d1 import D1QuantileModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_ifs_ens as ex  # noqa: E402

NAME = "ne_ens"
BASE = ("ne_bias", "ne_level")
EXTRAS = ("ecmwf_ifs025", "icon_global")
COLS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
ENS = ex.ENS_COLS
NOW = pd.Timestamp(f"{DAY:%Y-%m-%d} 16:00", tz="UTC")  # 13:00 BRT of D
ROOT = Path(__file__).parents[2]


# --------------------------------------------------------------------------- #
# A synthetic store: the dynamical.org dataset in miniature (needs xarray)
# --------------------------------------------------------------------------- #

LATS = np.array(
    [-14.0, -5.25, -3.75]
)  # the nearest points of Caetite, Mossoro, Fortaleza
LONS = np.array([-42.5, -38.5, -37.25])


def _store(
    poison: dict | None = None, *, drop_member: bool = False, nan_lead=None
):  # noqa: ANN001, ANN202
    """Runs 00 UTC of D-1, D and D+1 (D = the NE test day); ``poison`` replaces the wind
    of the runs it names by a constant (a gale)."""
    xr = pytest.importorskip("xarray")
    inits = pd.DatetimeIndex(
        [DAY - pd.Timedelta(days=1), DAY, DAY + pd.Timedelta(days=1)]
    )
    leads = pd.to_timedelta(np.arange(0, 66, 3), unit="h")
    members = np.arange(51 - (1 if drop_member else 0))
    shape = (len(inits), len(leads), len(members), len(LATS), len(LONS))
    rng = np.random.default_rng(7)
    u = rng.normal(5.0, 2.0, shape).astype("float32")
    v = rng.normal(2.0, 1.0, shape).astype("float32")
    for day, value in (poison or {}).items():
        k = list(inits).index(pd.Timestamp(day))
        u[k], v[k] = value, value
    if nan_lead is not None:
        u[1, list(leads / pd.Timedelta(hours=1)).index(nan_lead)] = np.nan
    dims = ("init_time", "lead_time", "ensemble_member", "latitude", "longitude")
    return xr.Dataset(
        {"wind_u_100m": (dims, u), "wind_v_100m": (dims, v)},
        coords={
            "init_time": inits.to_numpy(),
            "lead_time": leads.to_numpy(),
            "ensemble_member": members,
            "latitude": LATS,
            "longitude": LONS,
        },
    )


def _fetcher(ds):  # noqa: ANN001, ANN202
    return lambda day: se.fetch_live(day, lambda: (ds, "SNAP"))


def _keys(day: pd.Timestamp = DAY) -> pd.DataFrame:
    return pd.DataFrame(
        [
            (day, h, (day + pd.Timedelta(days=1, hours=h)).tz_localize(FORTALEZA_TZ))
            for h in range(24)
        ],
        columns=["issue_date", "hour", "target_time"],
    )


def _live_columns(ds) -> pd.DataFrame:  # noqa: ANN001
    live = se.fetch_live(DAY, lambda: (ds, "SNAP"))
    assert live is not None
    return se.ens_input(live, _keys()).columns


# --------------------------------------------------------------------------- #
# The live read: the right run, complete, nothing else
# --------------------------------------------------------------------------- #


def test_only_the_00utc_run_of_d_is_read_whatever_else_the_store_holds() -> None:
    clean = _live_columns(_store())
    poisoned = _live_columns(
        _store(
            poison={DAY - pd.Timedelta(days=1): 99.0, DAY + pd.Timedelta(days=1): 99.0}
        )
    )
    assert clean.shape == (24, 13) and np.isfinite(clean[ENS].to_numpy()).all()
    pd.testing.assert_frame_equal(clean, poisoned, check_exact=True)  # zero tolerance


def test_a_reader_of_the_latest_run_is_caught_by_the_poison_test() -> None:
    """Permanent red control: the defect (the newest run of the store instead of the
    00 UTC run of D) moves the columns, so the test above is not empty."""

    def latest(ds, snapshot="SNAP"):  # noqa: ANN001, ANN202
        k = len(ds.init_time) - 1
        pts = ex.nearest_points(ds.latitude.values, ds.longitude.values)
        lead_h = ds.lead_time.values / np.timedelta64(1, "h")
        leads = np.flatnonzero((lead_h >= 24) & (lead_h <= 54))
        raw = ex._read_run(ds, k, pts, leads)
        raw.insert(0, "init_time", pd.Timestamp(DAY))  # relabelled: the lie
        return se.LiveRun(raw, pd.Timestamp(DAY), snapshot, {})

    ds = _store(poison={DAY + pd.Timedelta(days=1): 99.0})
    bad = se.ens_input(latest(ds), _keys()).columns
    assert not bad.equals(_live_columns(_store()))  # the poison reaches a bad reader
    assert (bad["ens_mean_fortaleza"] > 90).all()


def test_the_run_is_checked_against_the_issue_day() -> None:
    live = se.fetch_live(DAY, lambda: (_store(), "SNAP"))
    with pytest.raises(ValueError, match="not the 00 UTC run"):
        se.ens_input(live, _keys(DAY + pd.Timedelta(days=1)))


@pytest.mark.parametrize("why", ["absent", "member", "nan"])
def test_an_absent_or_incomplete_run_is_not_read_at_all(why: str) -> None:
    if why == "absent":  # the store does not list the run of D yet
        ds = _store().isel(init_time=[0])
    elif why == "member":
        ds = _store(drop_member=True)
    else:
        ds = _store(nan_lead=33.0)
    assert se.fetch_live(DAY, lambda: (ds, "SNAP")) is None


def test_the_columns_are_member_by_member_statistics_of_the_study() -> None:
    """The live path is the study's own ``member_speeds`` -> ``ens_features``."""
    ds = _store()
    live = se.fetch_live(DAY, lambda: (ds, "SNAP"))
    want = ex.ens_features(ex.member_speeds(live.raw), _keys())
    pd.testing.assert_frame_equal(
        se.ens_input(live, _keys()).columns, want[["hour", *ENS]], check_exact=True
    )
    assert live.snapshot == "SNAP" and set(live.points) == {
        "fortaleza",
        "mossoro",
        "caetite",
    }


# --------------------------------------------------------------------------- #
# The emission next to production
# --------------------------------------------------------------------------- #


def _synthetic_columns(frame: pd.DataFrame, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for c in ENS:
        out[c] = rng.normal(6.0, 2.0, len(out))
    return out


@pytest.fixture(scope="module")
def trained_ens(trained: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``eol_ens`` (production features + the 12 columns) and its seed."""
    root = tmp_path_factory.mktemp("ens")
    extras = {m: _nwp(seed=20 + i) for i, m in enumerate(EXTRAS)}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
        frame, _, feats = operational_d1.build_frames(
            Settings(_env_file=None),
            "eol",
            trained["nwp"],
            gen=_gen("eol"),
            extra_nwp=extras,
        )
    frame = _synthetic_columns(frame)
    feats = [*feats, *ENS]
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {
        "trained_through": str(obs_cutoff(DAY)),
        "tech": "eol",
        "nwp_extra": list(EXTRAS),
    }
    model.save(root / "eol_ens.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[COLS].to_parquet(root / "eol_ens_seed.parquet")
    return {"dir": root, "extras": extras, "frame": frame, "features": feats}


@pytest.fixture()
def ens_ws(workspace: dict, trained_ens: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The NE workspace with ne_ens active: production's step knows no ENS fetch."""
    shutil.copytree(trained_ens["dir"], workspace["models"] / "shadow")
    state: dict = {"frames": dict(trained_ens["extras"])}

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        return workspace["nwp"] if model is None else state["frames"][model]

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in BASE] + [
        shadow.Variant(
            NAME, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("eol",)
        )
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    return {**workspace, "state": state, "registry": started}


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


def test_ne_ens_is_issued_by_its_own_step_after_production(ens_ws: dict) -> None:
    prod = _run(ens_ws)
    assert not _shadow_file(ens_ws, NAME).exists()  # production's step never issues it
    before = (ens_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").read_bytes()
    assert _emit(ens_ws) == {NAME: "written"}
    assert (ens_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").read_bytes() == before
    logged = pd.read_parquet(_shadow_file(ens_ws, NAME))
    assert list(logged.columns) == [*prod.columns, "variant", *ENS, *se.LOG_COLS]
    assert (logged["variant"] == NAME).all() and (logged["tech"] == "eol").all()
    assert len(logged) == 24
    assert (logged["issued_at"] == NOW).all()  # the clock of the emission
    assert (logged["ens_run"] == f"{DAY:%Y-%m-%d}T00:00Z").all()
    assert (logged["ens_source"] == f"dynamical.org:{ex.DATASET}").all()
    assert (logged["ens_snapshot"] == "SNAP").all()
    assert set(json.loads(logged["ens_points"].iloc[0])) == {
        "fortaleza",
        "mossoro",
        "caetite",
    }
    assert np.isfinite(logged[ENS].to_numpy()).all()
    mine = D1QuantileModel.load(ens_ws["models"] / "shadow" / "eol_ens.json.gz")
    assert (logged["model_sha256"] == mine.meta["sha256"]).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()
    eol = prod[prod["tech"] == "eol"].reset_index(drop=True)
    assert not logged["q50"].equals(eol["q50"])
    assert logged[list(ENS)].equals(
        _live_columns(_store())
        .set_index("hour")
        .loc[logged["hour"], ENS]
        .reset_index(drop=True)
    )


def test_the_log_is_write_once(ens_ws: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(ens_ws)
    path = _shadow_file(ens_ws, NAME)
    assert_write_once(
        monkeypatch,
        path,
        NAME,
        lambda i: _emit(ens_ws, now=NOW + pd.Timedelta(minutes=i)),
        None,  # the emission's own guard skips a log that exists: race it
    )
    before = path.read_bytes()
    assert _emit(ens_ws) == {}  # exists: nothing to do
    assert path.read_bytes() == before


def test_poisoning_what_comes_after_the_emission_changes_nothing(
    ens_ws: dict,
) -> None:
    """The store later holds other runs and a revised D+1 run: the issue of D is the
    same (issued_at is the clock, equal by construction)."""
    _run(ens_ws)
    _emit(ens_ws)
    clean = pd.read_parquet(_shadow_file(ens_ws, NAME))
    _shadow_file(ens_ws, NAME).unlink()
    poisoned = _store(
        poison={DAY + pd.Timedelta(days=1): 99.0, DAY - pd.Timedelta(days=1): -9.0}
    )
    _emit(ens_ws, poisoned)
    pd.testing.assert_frame_equal(
        pd.read_parquet(_shadow_file(ens_ws, NAME)), clean, check_exact=True
    )


@pytest.mark.parametrize("why", ["absent", "incomplete", "store_down"])
def test_without_a_complete_run_there_is_no_issue_and_it_is_never_filled_in(
    ens_ws: dict, capsys: pytest.CaptureFixture[str], why: str
) -> None:
    prod = _run(ens_ws)
    if why == "store_down":

        def down(day):  # noqa: ANN001, ANN202
            raise ConnectionError("dynamical.org unreachable")

        status = _emit(ens_ws, fetch=down)
    else:
        ds = _store().isel(init_time=[0]) if why == "absent" else _store(nan_lead=33.0)
        status = _emit(ens_ws, ds)
    out = capsys.readouterr().out
    assert not _shadow_file(ens_ws, NAME).exists() and "::warning::" in out
    assert NAME not in status or status[NAME] == "no run"
    # a later slot with the run complete still issues (the emission time is that slot's)
    later = NOW + pd.Timedelta(hours=1)
    assert _emit(ens_ws, now=later) == {NAME: "written"}
    assert (pd.read_parquet(_shadow_file(ens_ws, NAME))["issued_at"] == later).all()
    assert pd.read_parquet(ens_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").equals(prod)


def test_nothing_is_issued_once_the_target_day_has_started(
    ens_ws: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(ens_ws)
    late = (DAY + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ).tz_convert("UTC")
    assert _emit(ens_ws, now=late) == {}
    assert not _shadow_file(ens_ws, NAME).exists()
    assert "target day has started" in capsys.readouterr().out


def test_no_production_log_no_issue(ens_ws: dict) -> None:
    assert _emit(ens_ws) == {}
    assert not _shadow_file(ens_ws, NAME).exists()


# --------------------------------------------------------------------------- #
# Isolation: the shadow can fail, production does not notice
# --------------------------------------------------------------------------- #


def test_production_does_not_import_the_shadow_input_and_ignores_ne_ens(
    ens_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production's step runs with the dynamical.org dependencies (and this module)
    unimportable: ne_ens is simply not its business; the served rows are the same as
    with no ne_ens in the registry."""
    monkeypatch.setitem(sys.modules, "shadow_ens", None)  # import raises ImportError
    with_ens = _run(ens_ws)
    assert not _shadow_file(ens_ws, NAME).exists()
    shutil.rmtree(ens_ws["out"])
    started = [_variant(n) for n in BASE]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    without = _run(ens_ws)
    cols = [c for c in without.columns if c not in ("issued_at", "inputs_sha256")]
    pd.testing.assert_frame_equal(with_ens[cols], without[cols], check_exact=True)


@pytest.mark.parametrize("where", ["fetch", "features", "issuer", "replay"])
def test_an_exception_in_the_shadow_cannot_change_production_or_its_exit_code(
    ens_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    _run(ens_ws)
    log = ens_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet"
    before = log.read_bytes()
    boom = RuntimeError("anything at all")

    def raises(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise boom

    kw: dict = {}
    if where == "fetch":
        kw["fetch"] = raises
    elif where == "features":
        monkeypatch.setattr(se, "ens_input", raises)
    elif where == "issuer":
        monkeypatch.setitem(shadow.BUILDERS, NAME, raises)
    else:
        monkeypatch.setattr(forecast_daily, "replay", raises)
    status = _emit(ens_ws, **kw)
    out = capsys.readouterr().out
    assert "::warning::" in out and "not issued" in out
    assert NAME not in status or str(status[NAME]).startswith("failed")
    assert log.read_bytes() == before  # production's log: byte for byte
    assert not _shadow_file(ens_ws, NAME).exists()
    # the command exits 0 whatever happened (the workflow step reads no exit code)
    monkeypatch.setattr(forecast_daily, "forecast_path", raises)
    assert (
        shadow.main(
            ["emit-ens", "--date", str(DAY.date()), "--root", str(ens_ws["out"])]
        )
        == 0
    )


# --------------------------------------------------------------------------- #
# Replay, history
# --------------------------------------------------------------------------- #


def test_ne_ens_replays_bit_for_bit_from_the_snapshot_and_its_log(
    ens_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(ens_ws)
    _emit(ens_ws)
    logged = pd.read_parquet(_shadow_file(ens_ws, NAME))
    _revise_store(ens_ws)
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=ens_ws["out"],
        models_dir=ens_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys((*BASE, NAME), True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / NAME / _shadow_file(ens_ws, NAME).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_a_tampered_ne_ens_log_makes_the_replay_fail(
    ens_ws: dict, tmp_path: Path
) -> None:
    _run(ens_ws)
    _emit(ens_ws)
    path = _shadow_file(ens_ws, NAME)
    logged = pd.read_parquet(path)
    logged.loc[0, "ens_mean_mossoro"] += 1.0  # the input the log claims it used
    logged.to_parquet(path)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=ens_ws["out"],
        models_dir=ens_ws["models"],
        shadow_exact=exact,
    )
    assert exact[NAME] is False and exact["ne_bias"] is True


def test_ne_ens_is_not_backfilled(ens_ws: dict) -> None:
    """A backfill is after the fact: ne_ens, whose input is the run read at the
    emission, is never made that way."""
    _run(ens_ws)
    assert shadow.backfill(ens_ws["out"], models_dir=ens_ws["models"]) == []
    assert not _shadow_file(ens_ws, NAME).exists()


def test_the_history_is_the_committed_file_then_the_shadows_own_logs(
    tmp_path: Path,
) -> None:
    old = _keys(DAY - pd.Timedelta(days=3))[["issue_date", "hour"]].copy()
    path = tmp_path / "features.parquet"
    base = old.assign(**dict.fromkeys(ENS, 1.0))
    base.to_parquet(path)
    logdir = tmp_path / "shadow" / NAME
    logdir.mkdir(parents=True)
    new = _keys(DAY)[["issue_date", "hour"]].assign(**dict.fromkeys(ENS, 2.0))
    new.to_parquet(logdir / f"D+1_{DAY:%Y-%m-%d}.parquet")
    dup = old.assign(**dict.fromkeys(ENS, 3.0))  # a log wins over the file
    dup.iloc[:1].to_parquet(
        logdir / f"D+1_{DAY - pd.Timedelta(days=3):%Y-%m-%d}.parquet"
    )
    got = se.history(tmp_path, path)
    assert len(got) == 48 and got.duplicated(["issue_date", "hour"]).sum() == 0
    assert got.loc[got["issue_date"] == DAY, ENS].eq(2.0).all().all()
    first = got[got["issue_date"] == DAY - pd.Timedelta(days=3)].sort_values("hour")
    assert first[ENS].iloc[0].eq(3.0).all() and first[ENS].iloc[1].eq(1.0).all()


def test_the_log_gives_back_the_input_it_recorded(ens_ws: dict) -> None:
    _run(ens_ws)
    _emit(ens_ws)
    logged = pd.read_parquet(_shadow_file(ens_ws, NAME))
    back = se.ens_from_log(logged)
    pd.testing.assert_frame_equal(
        back.columns, _live_columns(_store()), check_exact=True
    )
    assert back.log_values() == {c: str(logged[c].iloc[0]) for c in se.LOG_COLS}


# --------------------------------------------------------------------------- #
# The artifact: it is arm E
# --------------------------------------------------------------------------- #

MONTH = pd.Timestamp("2026-01-01")


@pytest.fixture()
def light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)


def test_ens_window_frame_attaches_the_history_and_leaves_missing_days_nan(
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
    hist = pd.concat(
        [_keys(d)[["issue_date", "hour"]] for d in days], ignore_index=True
    )
    hist = _synthetic_columns(hist)
    path = tmp_path / "features.parquet"
    hist.to_parquet(path)
    frame, feats = train_shadow.ens_window_frame(
        Settings(_env_file=None), _gen("eol"), tmp_path, path
    )
    assert feats[-12:] == list(ENS) and set(ENS) <= set(frame.columns)
    got = frame[frame["issue_date"].isin(days)].sort_values(["issue_date", "hour"])
    want = hist.sort_values(["issue_date", "hour"])
    assert np.array_equal(got[list(ENS)].to_numpy(), want[list(ENS)].to_numpy())
    other = frame[~frame["issue_date"].isin(days)]
    assert len(other) > 0 and other[list(ENS)].isna().all().all()  # a day without a run


def test_the_artifact_of_a_month_reproduces_arm_e_of_that_month(
    trained_ens: dict, tmp_path: Path, light: None
) -> None:
    """``publish`` fits the model the walk-forward fits for the month (arm E of H76a:
    ``fit_month_model`` over the same frame and features): same quantiles, difference 0.
    """
    frame, feats = trained_ens["frame"], trained_ens["features"]
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(frame, feats, MONTH, tmp_path, seed=seed, variant=NAME)
    root = tmp_path / "shadow"
    art = D1QuantileModel.load(root / "eol_ens.json.gz")
    assert art.meta["sha256"] == sha and art.meta["variant"] == NAME
    assert art.meta["nwp_extra"] == list(EXTRAS)
    assert art.meta["train_start"] == "2024-03-01"
    assert art.meta["experiment"] == "docs/results/ne_ifs_ens.md"
    assert art.meta["ens_columns"] == list(ENS) and set(ENS) <= set(art.features)
    test = frame[frame["issue_date"].dt.to_period("M") == MONTH.to_period("M")]
    walk = operational_d1.fit_month_model(
        frame, feats, pd.Timestamp("2024-03-01"), MONTH
    ).predict(test)
    mine = art.predict(test)
    for q in ("q0.1", "q0.5", "q0.9"):
        assert np.abs(mine[q].to_numpy() - walk[q].to_numpy()).max() == 0.0
    assert (root / "archive" / f"eol_ens_{sha[:12]}.json.gz").exists()
    assert (
        list(pd.read_parquet(root / "eol_ens_seed.parquet").columns)
        == shadow.HISTORY_COLS
    )
    assert not list(tmp_path.glob("*.json.gz"))  # nothing at the production level


# --------------------------------------------------------------------------- #
# The registry tables, the workflows
# --------------------------------------------------------------------------- #


def test_the_variant_has_its_tables_and_is_a_late_one() -> None:
    assert shadow.SHADOW_ARTIFACT[NAME] == "eol_ens" and shadow.OWN_TECH[NAME] == "eol"
    assert NAME in shadow.BUILDERS and NAME in shadow.RECIPES
    assert shadow.RECIPES[NAME].own_seed
    # ne_ens_mos (H90) and ne_wind_combo (H82b) are the other late ones:
    # tests/scripts/test_shadow_ens_mos.py, tests/scripts/test_shadow_combo.py
    assert shadow.LATE_NE_VARIANTS == {NAME, "ne_ens_mos", "ne_wind_combo"}
    assert set(shadow.SHADOW_NWP[NAME]) == {
        "ecmwf_ifs025",
        "icon_global",
    }  # production's


def _steps(name_of_workflow: str, job: str) -> list[str]:
    text = (ROOT / ".github/workflows" / name_of_workflow).read_text()
    body = text[text.index(f"\n  {job}:") :]
    return re.split(r"\n      - (?=name:|uses:|run:)", body)




def test_the_requirements_file_is_the_one_h76a_was_measured_with() -> None:
    text = (ROOT / "requirements-ens-shadow.txt").read_text()
    pins = dict(
        ln.split("==")
        for ln in text.splitlines()
        if ln and not ln.startswith("#") and "==" in ln
    )
    exp = (ROOT / "requirements-experiments.txt").read_text()
    for name, version in pins.items():
        assert f"{name}=={version}" in exp
    assert "torch" not in text




def test_the_registry_declares_ne_ens_descriptive_from_the_day_after_the_commit() -> (
    None
):
    variant = {v.name: v for v in shadow.load_registry()}[NAME]
    assert variant.scope == "ne" and variant.status == "active"
    assert variant.techs == ("eol",) and variant.primary == "crps"
    assert variant.family is False and variant.versus is None
    assert variant.start == pd.Timestamp("2026-10-23")
    assert "docs/results/ne_ifs_ens.md" in variant.description
