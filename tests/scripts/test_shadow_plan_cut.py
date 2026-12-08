# ruff: noqa: F811
"""plan_cut_state (docs/results/plan_cut_state.md, H81b): the NE wind shadow with the 4
columns of the ONS plan of D (``plan_ret_h``, ``plan_sin_h``, ``plan_sin_dia``,
``plan_ser_dia``), issued inline with production at 13:00.

What the pre-registration and the declaration demand and these tests pin: the live
data is ONLY the copy ``data/ons_forecast/<D>.csv.xz`` of day D as it is at the issue
(absent, or its ``source`` header not D's: the 4 columns NaN, the variant still issued
and the day counted; never another day, never D+1, never filled in later); poisoning
the future changes nothing at tolerance zero and poisoning the plan of D does; the log
is write-once, records the file's identification and the 4 columns, and replays bit
for bit from the snapshot and the log; a failure of the shadow never touches
production; the artifact is arm V of H81a; the Holm family is m = 15."""

from __future__ import annotations

import hashlib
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
from test_plan_cut_state import _poison, _write_hist, _write_live
from test_shadow import _run, _shadow_file, _variant, assert_write_once

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from evaluation.protocol import load_protocol
from models import d1
from models.d1 import D1QuantileModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import plan_cut_state as pcs  # noqa: E402

NAME = "plan_cut_state"
BASE = ("ne_bias", "ne_level")
EXTRAS = ("ecmwf_ifs025", "icon_global")
HIST = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
PLAN = list(pcs.COLS)
ONE = pd.Timedelta(days=1)
# three real NE wind points of the frozen mapping (the shadow reads it, sha checked) and
# one SIN point outside it; MW at 100 %
CODES = sorted(pcs.ne_codes("eol"))[:3]
POINTS = {CODES[0]: 900.0, CODES[1]: 600.0, CODES[2]: 400.0, "N1XXXX": 700.0}
# the production clock and the snapshot hash differ between two runs by construction
CLOCK = ["issued_at", "inputs_sha256"]


# --------------------------------------------------------------------------- #
# Synthetic plan files (the archive's live format)
# --------------------------------------------------------------------------- #


def _plan(day: pd.Timestamp) -> pd.DataFrame:
    """The plan of ``day``: 48 patamares per point, prog = prev x a retention of the
    day (the SIN point keeps a milder cut)."""
    r = 0.45 + 0.05 * (day.day % 9)
    shape = 1.0 + 0.3 * np.sin(2 * np.pi * np.arange(48) / 48)
    rows = []
    for cod, mw in POINTS.items():
        keep = min(1.0, r + 0.25) if cod.startswith("N1") else r
        prev = np.round(mw * shape, 2)
        rows.append(
            pd.DataFrame(
                {
                    "dat_programacao": int(f"{day:%Y%m%d}"),
                    "num_patamar": np.arange(1, 49),
                    "cod_usinapdp": cod,
                    "nom_usinapdp": cod,
                    "val_previsao": prev,
                    "val_programado": np.round(prev * keep, 2),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _live(root: Path, days, *, poison_from=None, header_day=None) -> Path:  # noqa: ANN001
    """The live copies of ``days`` under ``root``; plans of ``poison_from`` on are
    corrupted; ``header_day``: {day: the day its ``source`` header names}."""
    root.mkdir(parents=True, exist_ok=True)
    for day in days:
        plan = _plan(day)
        if poison_from is not None and day >= poison_from:
            plan = _poison(plan)
        named = (header_day or {}).get(day, day)
        path = root / f"{day:%Y-%m-%d}.csv.xz"
        path.unlink(missing_ok=True)  # the archive's writer is write-once
        _write_live(path, plan, named)
    return root


AROUND = [DAY - ONE, DAY, DAY + ONE, DAY + 2 * ONE]


# --------------------------------------------------------------------------- #
# The artifact and the workspace
# --------------------------------------------------------------------------- #


def _synthetic_plan(frame: pd.DataFrame, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for c in PLAN:
        out[c] = rng.uniform(0.0, 1.0, len(out))
    out.loc[out["issue_date"].dt.day == 5, PLAN] = np.nan  # days without a plan
    return out


@pytest.fixture(scope="module")
def trained_plan(trained: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``eol_plan`` (production features + the 4 columns) and its seed."""
    root = tmp_path_factory.mktemp("plan")
    extras = {m: _nwp(seed=30 + i) for i, m in enumerate(EXTRAS)}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
        frame, _, feats = operational_d1.build_frames(
            Settings(_env_file=None),
            "eol",
            trained["nwp"],
            gen=_gen("eol"),
            extra_nwp=extras,
        )
    frame = _synthetic_plan(frame)
    feats = [*feats, *PLAN]
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    meta = {
        "trained_through": str(obs_cutoff(DAY)),
        "tech": "eol",
        "nwp_extra": list(EXTRAS),
    }
    model.save(root / "eol_plan.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[HIST].to_parquet(root / "eol_plan_seed.parquet")
    return {"dir": root, "extras": extras, "frame": frame, "features": feats}


@pytest.fixture()
def plan_ws(
    workspace: dict,
    trained_plan: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """The NE workspace with plan_cut_state active and the live copies of D-1..D+2."""
    shutil.copytree(trained_plan["dir"], workspace["models"] / "shadow")
    state: dict = {"frames": dict(trained_plan["extras"]), "gfs": workspace["nwp"]}

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        return state["gfs"] if model is None else state["frames"][model]

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in BASE] + [
        shadow.Variant(
            NAME, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("eol",)
        )
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    live_dir = _live(tmp_path / "ons_forecast", AROUND)
    monkeypatch.setattr(pcs, "LIVE_DIR", live_dir)
    return {**workspace, "state": state, "registry": started, "live": live_dir}


def _log(ws: dict) -> pd.DataFrame:
    return pd.read_parquet(_shadow_file(ws, NAME))


def _scale_of_d(ws: dict) -> float:
    gen = ws["store"].set_index("timestamp")["ne_eol"]
    return float(shadow._scale(gen, [DAY])[0])  # noqa: SLF001


def _want_columns(scale: float) -> pd.DataFrame:
    """The 4 columns of D straight from the study's own ``plan_columns`` (live)."""
    serie = pcs.Serie("ne_eol", pcs.ne_codes("eol"), scale)
    got, _ = pcs.plan_columns([DAY], {"ne_eol": serie}, "live")
    return got["ne_eol"].set_index("hour")[PLAN]


# --------------------------------------------------------------------------- #
# The emission next to production
# --------------------------------------------------------------------------- #


def test_plan_cut_state_is_issued_inline_with_the_plan_of_d(plan_ws: dict) -> None:
    prod = _run(plan_ws)
    logged = _log(plan_ws)
    assert list(logged.columns) == [
        *prod.columns,
        "variant",
        *PLAN,
        *shadow.PLAN_LOG_COLS,
    ]
    assert len(logged) == 24 and (logged["tech"] == "eol").all()
    assert (logged["variant"] == NAME).all()
    eol = prod[prod["tech"] == "eol"].reset_index(drop=True)
    assert (logged["issued_at"] == eol["issued_at"]).all()  # production's clock
    assert (logged["plan_status"] == "ok").all()
    assert (logged["plan_day"] == f"{DAY:%Y-%m-%d}").all()
    assert (
        logged["plan_source"]
        .iloc[0]
        .endswith(f"PROGRAMACAO_X_PREVISAO_{DAY:%Y_%m_%d}.csv")
    )
    import hashlib

    path = plan_ws["live"] / f"{DAY:%Y-%m-%d}.csv.xz"
    assert (
        logged["plan_file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    ).all()
    assert (logged["plan_sha256"] == "x").all() and (
        logged["plan_last_modified"] == "x"
    ).all()
    # the 4 columns are the study's, from the plan of D, the scale of D as capacity
    want = (
        _want_columns(_scale_of_d(plan_ws)).loc[logged["hour"]].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(logged[PLAN], want, check_exact=True)
    assert np.isfinite(logged[PLAN].to_numpy()).all()
    mine = D1QuantileModel.load(plan_ws["models"] / "shadow" / "eol_plan.json.gz")
    assert (logged["model_sha256"] == mine.meta["sha256"]).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()
    assert not logged["q50"].equals(eol["q50"])


def test_the_log_is_write_once(plan_ws: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_shadow import drop_production_log

    assert_write_once(
        monkeypatch,
        _shadow_file(plan_ws, NAME),
        NAME,
        lambda i: _run(plan_ws),
        lambda: drop_production_log(plan_ws),
    )


def _poison_world(ws: dict) -> None:
    """After the cut-off: every plan of programming day >= D+1 corrupted, the realized
    series of D and D+1 (hours after the observation cut-off) added with absurd values,
    and every NWP valid after the last hour any D+1 feature reads (D+2 00:00, the next
    label of the target hour 23) multiplied."""
    _live(ws["live"], [DAY + ONE, DAY + 2 * ONE], poison_from=DAY + ONE)
    store = ws["store"]
    later = pd.date_range(
        store["timestamp"].max() + pd.Timedelta(hours=1), periods=48, freq="1h"
    )
    extra = pd.DataFrame({"timestamp": later, "ne_sol": 9e4, "ne_eol": 9e4})
    pd.concat([store, extra], ignore_index=True).to_parquet(ws["store_path"])
    end = (DAY + 2 * ONE).tz_localize(FORTALEZA_TZ) + pd.Timedelta(hours=1)

    def spoil(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        late = out["timestamp"] >= end
        num = [c for c in out.columns if c not in ("timestamp", "location_id")]
        out.loc[late, num] = out.loc[late, num] * 10 + 3
        return out

    ws["state"]["gfs"] = spoil(ws["state"]["gfs"])
    ws["state"]["frames"] = {m: spoil(f) for m, f in ws["state"]["frames"].items()}


def _fresh(ws: dict) -> None:
    shutil.rmtree(ws["out"])


def test_poisoning_the_future_changes_nothing_and_the_plan_of_d_does(
    plan_ws: dict,
) -> None:
    _run(plan_ws)
    clean = _log(plan_ws).drop(columns=CLOCK)
    _fresh(plan_ws)
    _poison_world(plan_ws)
    _run(plan_ws)
    pd.testing.assert_frame_equal(
        _log(plan_ws).drop(columns=CLOCK), clean, check_exact=True
    )  # zero tolerance
    # not empty: poisoning the plan of D itself moves the columns and the quantiles
    _fresh(plan_ws)
    _live(plan_ws["live"], [DAY], poison_from=DAY)
    _run(plan_ws)
    early = _log(plan_ws)
    assert not early[PLAN].equals(clean[PLAN])
    assert not early["q50"].equals(clean["q50"])


def test_red_control_a_reader_of_the_plan_of_d_plus_1_is_caught(
    plan_ws: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permanent red control: a reader that takes the plan of D+1 (dressed as D's)
    issues something that the poisoning of D+1 moves, so the test above is not empty
    for that defect."""
    real = pcs.read_plan

    def leaky(day, source="hist"):  # noqa: ANN001, ANN202
        return real(day + ONE, source)

    monkeypatch.setattr(pcs, "read_plan", leaky)
    _run(plan_ws)
    clean = _log(plan_ws).drop(columns=CLOCK)
    _fresh(plan_ws)
    _poison_world(plan_ws)
    _run(plan_ws)
    assert not _log(plan_ws).drop(columns=CLOCK)[PLAN].equals(clean[PLAN])


@pytest.mark.parametrize("why", ["missing", "other_day", "corrupt", "truncated"])
def test_without_the_live_copy_of_d_the_columns_are_nan_and_the_day_is_issued(
    plan_ws: dict, why: str
) -> None:
    """The pre-registration (plan_cut_state.md, "Dado ao vivo"): without the copy of D
    the columns are NaN that day and the day counts. A copy that exists but cannot be
    read (not xz, or cut short) is no copy of D: NaN, "unreadable", issued."""
    path = plan_ws["live"] / f"{DAY:%Y-%m-%d}.csv.xz"
    if why == "missing":
        path.unlink()  # D-1 and D+1 are there: neither is ever borrowed
    elif why == "corrupt":
        path.write_bytes(b"not an xz file")
    elif why == "truncated":
        path.write_bytes(path.read_bytes()[:200])  # a valid xz start, then nothing
    else:
        _live(plan_ws["live"], [DAY], header_day={DAY: DAY - ONE})
    blob = path.read_bytes() if path.exists() else b""
    prod = _run(plan_ws)
    logged = _log(plan_ws)  # issued: the day counts
    assert len(logged) == 24 and logged[PLAN].isna().all().all()
    status = "unreadable" if why in ("corrupt", "truncated") else why
    assert (logged["plan_status"] == status).all()
    if why == "missing":
        assert (
            (logged[["plan_day", "plan_source", "plan_file_sha256"]] == "").all().all()
        )
    elif status == "unreadable":  # the file that was there, identified, not read
        assert (logged[["plan_day", "plan_source"]] == "").all().all()
        assert (logged["plan_file_sha256"] == hashlib.sha256(blob).hexdigest()).all()
    else:
        assert (logged["plan_day"] == f"{DAY - ONE:%Y-%m-%d}").all()
        assert len(logged["plan_file_sha256"].iloc[0]) == 64
    assert np.isfinite(logged[["q10", "q50", "q90"]].to_numpy()).all()
    assert pd.read_parquet(plan_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").equals(prod)


def test_a_copy_that_arrives_after_the_issue_is_never_filled_in(
    plan_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing at the issue, written later: the log stays NaN and the replay, which
    reads the plan from the log, still reproduces it bit for bit."""
    path = plan_ws["live"] / f"{DAY:%Y-%m-%d}.csv.xz"
    path.unlink()
    _run(plan_ws)
    logged = _log(plan_ws)
    _live(plan_ws["live"], [DAY])  # the archive catches up after the issue
    _forbid_network(monkeypatch)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=plan_ws["out"],
        models_dir=plan_ws["models"],
        shadow_exact=exact,
    )
    assert exact[NAME] is True
    assert _log(plan_ws).equals(logged) and logged[PLAN].isna().all().all()


# --------------------------------------------------------------------------- #
# Isolation: the shadow can fail, production does not notice
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("where", ["plan", "issuer"])
def test_an_exception_in_the_shadow_cannot_change_production(
    plan_ws: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    def raises(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("anything at all")

    if where == "plan":
        monkeypatch.setattr(shadow, "plan_input", raises)
    else:
        monkeypatch.setitem(shadow.BUILDERS, NAME, raises)
    failing = _run(plan_ws)
    out = capsys.readouterr().out
    assert "::warning::" in out and f"shadow {NAME}" in out and "not issued" in out
    assert not _shadow_file(plan_ws, NAME).exists()
    assert (plan_ws["out"] / "shadow" / "ne_bias").exists()  # the others still issue
    # production is what it is without the variant in the registry at all
    shutil.rmtree(plan_ws["out"])
    started = [_variant(n) for n in BASE]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    without = _run(plan_ws)
    cols = [c for c in without.columns if c not in CLOCK]
    pd.testing.assert_frame_equal(failing[cols], without[cols], check_exact=True)


# --------------------------------------------------------------------------- #
# Replay, backfill
# --------------------------------------------------------------------------- #


def test_plan_cut_state_replays_bit_for_bit_from_the_snapshot_and_its_log(
    plan_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(plan_ws)
    logged = _log(plan_ws)
    _revise_store(plan_ws)
    _live(plan_ws["live"], [DAY], poison_from=DAY)  # the file changes: the log is read
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=plan_ws["out"],
        models_dir=plan_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys((*BASE, NAME), True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / NAME / _shadow_file(plan_ws, NAME).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)


def test_a_tampered_plan_cut_state_log_makes_the_replay_fail(
    plan_ws: dict, tmp_path: Path
) -> None:
    _run(plan_ws)
    path = _shadow_file(plan_ws, NAME)
    logged = pd.read_parquet(path)
    logged.loc[0, "plan_sin_h"] += 0.25  # the input the log claims it used
    logged.to_parquet(path)
    exact: dict = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=plan_ws["out"],
        models_dir=plan_ws["models"],
        shadow_exact=exact,
    )
    assert exact[NAME] is False and exact["ne_bias"] is True


def test_plan_cut_state_is_not_backfilled(plan_ws: dict) -> None:
    """A backfill is after the fact: the live copy it would read is not the one of the
    issue, so the variant is never made that way."""
    _run(plan_ws)
    _shadow_file(plan_ws, NAME).unlink()
    for name in BASE:
        _shadow_file(plan_ws, name).unlink()
    assert shadow.backfill(plan_ws["out"], models_dir=plan_ws["models"]) == [
        f"{DAY:%Y-%m-%d}"
    ]  # the others are backfilled
    assert not _shadow_file(plan_ws, NAME).exists()


def test_the_log_gives_back_the_input_it_recorded(plan_ws: dict) -> None:
    _run(plan_ws)
    logged = _log(plan_ws)
    back = shadow.plan_from_log(logged)
    want = _want_columns(_scale_of_d(plan_ws)).reset_index()
    pd.testing.assert_frame_equal(back.columns, want, check_exact=True)
    assert back.log_values() == {
        c: str(logged[c].iloc[0]) for c in shadow.PLAN_LOG_COLS
    }


# --------------------------------------------------------------------------- #
# The artifact: it is arm V; its history: the frozen file, then the live copies
# --------------------------------------------------------------------------- #

MONTH = pd.Timestamp("2026-01-01")


@pytest.fixture()
def light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)


def _serie(scale: pd.Series) -> dict[str, pcs.Serie]:
    return {"ne_eol": pcs.Serie("ne_eol", pcs.ne_codes("eol"), scale)}


def test_the_frozen_history_is_the_consolidated_plan_columns_written_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    days = pd.date_range(DAY - 6 * ONE, DAY - 2 * ONE)
    hist = tmp_path / "xprev"
    for day in days:
        if day != DAY - 4 * ONE:  # a day without a file: NaN, kept as a row
            _write_hist(hist / f"{day:%Y_%m_%d}.csv.gz", _plan(day))
    monkeypatch.setattr(pcs, "HIST_DIR", hist)
    gen = _gen("eol")
    out = tmp_path / "ne_eol_cols.parquet"
    got = train_shadow.build_plan_history(gen, out)
    scale = pd.Series(shadow._scale(gen, list(days)), index=days)  # noqa: SLF001
    want, _ = pcs.plan_columns(list(days), _serie(scale), "hist")
    pd.testing.assert_frame_equal(
        pd.read_parquet(out), want["ne_eol"], check_exact=True, check_dtype=False
    )
    assert got.equals(pd.read_parquet(out))
    gap = got[got["issue_date"] == DAY - 4 * ONE]
    assert len(gap) == 24 and gap[PLAN].isna().all().all()
    with pytest.raises(SystemExit, match="written once"):
        train_shadow.build_plan_history(gen, out)


def test_plan_window_frame_is_the_frozen_file_then_the_live_copies(
    trained: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extras = {m: _nwp(seed=30 + i) for i, m in enumerate(EXTRAS)}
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
    frozen_days = pd.date_range("2025-06-01", "2025-06-10")
    frozen = pd.DataFrame(
        {
            "issue_date": np.repeat(frozen_days.to_numpy(), 24),
            "hour": np.tile(np.arange(24), len(frozen_days)),
        }
    )
    frozen = frozen.assign(**dict.fromkeys(PLAN, 0.5))
    path = tmp_path / "ne_eol_cols.parquet"
    frozen.to_parquet(path)
    live_days = [pd.Timestamp("2025-06-11"), pd.Timestamp("2025-06-13")]
    live = _live(tmp_path / "live", [*live_days, pd.Timestamp("2025-06-01")])
    monkeypatch.setattr(pcs, "LIVE_DIR", live)
    frame, feats = train_shadow.plan_window_frame(
        Settings(_env_file=None), _gen("eol"), path
    )
    assert feats[-4:] == PLAN and set(PLAN) <= set(frame.columns)
    at = frame.set_index("issue_date")
    # the frozen file wins on its days, even where a live copy exists (2025-06-01)
    assert at.loc[frozen_days, PLAN].eq(0.5).all().all()
    # after it: the live copy through the study's own plan_columns(..., "live"), with
    # the frame's scale of the day as the capacity
    scale = frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    want, _ = pcs.plan_columns(live_days, _serie(scale), "live")
    got = frame[frame["issue_date"].isin(live_days)].sort_values(["issue_date", "hour"])
    assert np.array_equal(
        got[PLAN].to_numpy(), want["ne_eol"][PLAN].to_numpy(), equal_nan=True
    )
    assert np.isfinite(got[PLAN].to_numpy()).all()
    # a day after the file without a copy, and every day before it: NaN, never filled
    gap = frame[frame["issue_date"] == pd.Timestamp("2025-06-12")]
    early = frame[frame["issue_date"] < frozen_days[0]]
    assert len(gap) and gap[PLAN].isna().all().all()
    assert len(early) and early[PLAN].isna().all().all()


def test_the_artifact_of_a_month_reproduces_arm_v_of_that_month(
    trained_plan: dict, tmp_path: Path, light: None
) -> None:
    """``publish`` fits the model the walk-forward fits for the month (arm V of H81a:
    ``fit_month_model`` over the same frame and features): same quantiles, difference 0.
    """
    frame, feats = trained_plan["frame"], trained_plan["features"]
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(frame, feats, MONTH, tmp_path, seed=seed, variant=NAME)
    root = tmp_path / "shadow"
    art = D1QuantileModel.load(root / "eol_plan.json.gz")
    assert art.meta["sha256"] == sha and art.meta["variant"] == NAME
    assert art.meta["nwp_extra"] == list(EXTRAS)
    assert art.meta["train_start"] == "2024-03-01"
    assert art.meta["experiment"] == "docs/results/plan_cut_state.md"
    assert art.meta["plan_columns"] == PLAN and art.features[-4:] == PLAN
    test = frame[frame["issue_date"].dt.to_period("M") == MONTH.to_period("M")]
    walk = operational_d1.fit_month_model(
        frame, feats, pd.Timestamp("2024-03-01"), MONTH
    ).predict(test)
    mine = art.predict(test)
    for q in ("q0.1", "q0.5", "q0.9"):
        assert np.abs(mine[q].to_numpy() - walk[q].to_numpy()).max() == 0.0
    assert (root / "archive" / f"eol_plan_{sha[:12]}.json.gz").exists()
    assert list(pd.read_parquet(root / "eol_plan_seed.parquet").columns) == HIST
    assert not list(tmp_path.glob("*.json.gz"))  # nothing at the production level


def test_the_seed_is_arm_v_cut_the_day_before_start() -> None:
    arm = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2026-11-23", "2026-11-24", "2026-11-25"]),
            "hour": 0,
            "target_time": pd.Timestamp("2026-11-26", tz=FORTALEZA_TZ),
            "y": 1.0,
            "q0.1": 1.0,
            "q0.5": 2.0,
            "q0.9": 3.0,
            "conf_lo": 0.0,
            "conf_hi": 4.0,
        }
    )
    got = train_shadow.cut_seed(arm, NAME)
    assert list(got.columns) == HIST
    assert got["issue_date"].max() == pd.Timestamp("2026-11-24")


# --------------------------------------------------------------------------- #
# The registry, the Holm family, the workflow
# --------------------------------------------------------------------------- #


def test_the_variant_has_its_tables_and_is_inline() -> None:
    assert shadow.SHADOW_ARTIFACT[NAME] == "eol_plan" and shadow.OWN_TECH[NAME] == "eol"
    assert NAME in shadow.BUILDERS and shadow.RECIPES[NAME].own_seed
    assert NAME in shadow.PLAN_VARIANTS and NAME not in shadow.LATE_NE_VARIANTS
    assert set(shadow.SHADOW_NWP[NAME]) == set(EXTRAS)  # production's: no extra fetch
    assert NAME in train_shadow.VARIANTS


def test_the_registry_declares_plan_cut_state_in_the_family_from_11_25() -> None:
    variant = {v.name: v for v in shadow.load_registry()}[NAME]
    assert variant.scope == "ne" and variant.status == "active"
    assert variant.techs == ("eol",) and variant.primary == "crps"
    assert variant.family is True and variant.versus is None
    assert variant.start == pd.Timestamp("2026-11-25")
    assert "docs/results/plan_cut_state.md" in variant.description


def test_the_holm_family_computed_from_the_registry_is_fifteen(tmp_path: Path) -> None:
    """m from config/shadow.toml through the scoreboard itself (the cells of the
    variants with ``family = true``), never counted by hand: 14 before, plus the one
    NE wind cell of plan_cut_state (H81 rule; the author: "Confirmo m = 15")."""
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
    members = sorted(k for k, c in res["cells"].items() if c["in_family"])
    assert (NAME, "eol") in members
    assert len(members) == 15 == res["cells"][(NAME, "eol")]["family"], members


def _steps(name_of_workflow: str, job: str) -> list[str]:
    text = (ROOT / ".github/workflows" / name_of_workflow).read_text()
    body = text[text.index(f"\n  {job}:") :]
    return re.split(r"\n      - (?=name:|uses:|run:)", body)


