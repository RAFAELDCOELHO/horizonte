# ruff: noqa: F811
"""ne_ens_mos (docs/results/ne_ens_members.md, H90, arm EG): ``ne_ens`` plus the 5
``mos_*`` columns of the member-by-member power curve, issued by ``ne_ens``'s own step
from the same single read of the 00 UTC run of D.

What these tests pin: the live columns are the study's own (``member_winds``,
``curve_members``, ``mos_stats``; the curve of the month the study gives the issue
month), the artifact is H90's fit of the month, the live path on a stored run of a past
day reproduces H90's arm EG of that day with difference 0, no complete run means no
issue (never filled in), the log is write-once and replays bit for bit, the refit's
member winds are the committed history plus the shadow's logs, the registry declares
it descriptive, outside the Holm family (m stays 11: the user's decision after H97)."""

from __future__ import annotations

import json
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
    _revise_store,
    trained,
    workspace,
)
from test_shadow import _run, _shadow_file, _variant, assert_write_once
from test_shadow_ens import (  # noqa: F401 -- the synthetic store and ne_ens' fixtures
    BASE,
    ENS,
    MONTH,
    NOW,
    _fetcher,
    _keys,
    _steps,
    _store,
    light,
    trained_ens,
)

from models.d1 import D1QuantileModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_ens_members as mos  # noqa: E402
import ne_ifs_ens as ex  # noqa: E402

NAME = "ne_ens_mos"
MOS = mos.MOS_COLS
ROOT = Path(__file__).parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "ne_ens_mos"


@pytest.fixture()
def fast_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    """A smaller curve (the same code path): the tests compare paths, not skill."""
    monkeypatch.setitem(mos.CURVE_PARAMS, "n_estimators", 15)
    monkeypatch.setitem(mos.CURVE_PARAMS, "min_child_samples", 50)


def _winds(frame: pd.DataFrame, seed: int = 5) -> np.ndarray:
    """Synthetic member winds ``[row, site, member]`` tied to the target (so the curve
    has something to learn) with a few rows without a run."""
    rng = np.random.default_rng(seed)
    level = frame["y"].fillna(0.0) / frame["scale"].where(frame["scale"] > 0, 1.0)
    base = 4.0 + 8.0 * level.to_numpy(float)
    w = base[:, None, None] + rng.normal(0.0, 1.5, (len(frame), 3, 51))
    w[::97] = np.nan  # a day here and there without a run
    return np.abs(w)


# --------------------------------------------------------------------------- #
# The columns: the study's own, member by member
# --------------------------------------------------------------------------- #


def test_the_live_winds_and_columns_are_the_studys_member_by_member(
    fast_curve: None,
) -> None:
    live = se.fetch_live(DAY, lambda: (_store(), "SNAP"))
    ens = se.ens_input(live, _keys())
    want = mos.member_winds(ex.member_speeds(live.raw), _keys())
    assert ens.winds.shape == (24, 3, 51)
    assert np.array_equal(ens.winds, want)  # difference 0
    rng = np.random.default_rng(0)
    w = np.abs(rng.normal(7.0, 2.0, (800, 3, 51)))
    hour = np.arange(800) % 24
    curve = mos.fit_curve(w, hour, rng.uniform(0, 1, 800))
    got = se.mos_frame(curve, ens.winds, np.arange(24))
    stats = mos.mos_stats(mos.curve_members(curve, ens.winds, np.arange(24)))
    assert list(got.columns) == MOS and np.array_equal(got.to_numpy(), stats)


def test_the_curve_of_the_month_is_the_one_month_columns_gives_the_issue_month(
    trained_ens: dict, fast_curve: None
) -> None:
    """``fit_month_curve`` repeats the study's fit-row selection: the columns its curve
    gives the issue month's rows equal ``month_columns``' with difference 0."""
    frame = trained_ens["frame"]
    wind = _winds(frame)
    cols, diag = mos.month_columns(frame, wind, MONTH)
    test = (frame["issue_date"].dt.to_period("M") == MONTH.to_period("M")).to_numpy()
    sel = test & np.isfinite(wind).all(axis=(1, 2))
    assert sel.sum() > 24 and diag["fit_rows"] > 0
    curve = se.fit_month_curve(frame, wind, MONTH)
    got = se.mos_frame(curve, wind[sel], frame["hour"].to_numpy(int)[sel])
    assert np.abs(got.to_numpy() - cols[sel]).max() == 0.0


def test_a_curve_fitted_on_a_label_after_the_cutoff_would_be_caught(
    trained_ens: dict, fast_curve: None
) -> None:
    """Red control of the test above: poisoning a label after ``obs_cutoff(M)`` does
    not move the curve; poisoning one before it does (so the equality is not empty)."""
    frame = trained_ens["frame"]
    wind = _winds(frame)
    base = se.fit_month_curve(frame, wind, MONTH)
    probe = wind[:48], frame["hour"].to_numpy(int)[:48]
    ref = se.mos_frame(base, *probe).to_numpy()
    cutoff = operational_d1.obs_cutoff(MONTH)
    late = frame.copy()
    late.loc[late["target_time"] > cutoff, "y"] *= 50.0
    assert np.array_equal(
        se.mos_frame(se.fit_month_curve(late, wind, MONTH), *probe).to_numpy(), ref
    )
    early = frame.copy()
    early.loc[early["target_time"] <= cutoff, "y"] *= 0.1
    assert not np.array_equal(
        se.mos_frame(se.fit_month_curve(early, wind, MONTH), *probe).to_numpy(), ref
    )


# --------------------------------------------------------------------------- #
# The artifact: it is arm EG of the month
# --------------------------------------------------------------------------- #


def test_the_artifact_of_a_month_is_the_h90_fit_of_that_month(
    trained_ens: dict, tmp_path: Path, light: None, fast_curve: None
) -> None:
    frame, feats = trained_ens["frame"], trained_ens["features"]
    wind = _winds(frame)
    seed = frame.assign(**{"q0.1": 1.0, "q0.5": 2.0, "q0.9": 3.0})
    sha = train_shadow.publish(
        frame, feats, MONTH, tmp_path, seed=seed, variant=NAME, wind=wind
    )
    root = tmp_path / "shadow"
    art = D1QuantileModel.load(root / "eol_ens_mos.json.gz")
    assert art.meta["sha256"] == sha and art.meta["variant"] == NAME
    assert art.features == [*feats, *MOS]
    assert art.meta["experiment"] == "docs/results/ne_ens_members.md"
    assert art.meta["mos_columns"] == MOS and art.meta["ens_columns"] == list(ENS)
    assert art.meta["promotion"]["decision"] == "promoted"
    assert "[num_threads:" not in art.meta["mos_curve"]
    # the H90 walk-forward's fit of the month: month_columns, then fit_month_model
    cols, _ = mos.month_columns(frame, wind, MONTH)
    fm = frame.copy()
    fm[MOS] = cols
    walk = operational_d1.fit_month_model(
        fm, [*feats, *MOS], pd.Timestamp("2024-03-01"), MONTH
    )
    at = np.flatnonzero(
        (fm["issue_date"].dt.to_period("M") == MONTH.to_period("M")).to_numpy()
        & fm[MOS].notna().all(axis=1).to_numpy()
    )
    assert len(at) > 24
    test = fm.iloc[at]
    # the issue month's columns come from the artifact's own curve
    g = se.mos_frame(se.curve_of(art), wind[at], test["hour"].to_numpy(int))
    assert np.abs(g.to_numpy() - test[MOS].to_numpy()).max() == 0.0
    for q in ("q0.1", "q0.5", "q0.9"):
        d = art.predict(test)[q].to_numpy() - walk.predict(test)[q].to_numpy()
        assert np.abs(d).max() == 0.0
    assert (root / "archive" / f"eol_ens_mos_{sha[:12]}.json.gz").exists()
    assert (root / "cards" / f"eol_ens_mos_{sha[:12]}.md").exists()
    assert (
        list(pd.read_parquet(root / "eol_ens_mos_seed.parquet").columns)
        == shadow.HISTORY_COLS
    )
    with pytest.raises(ValueError, match="member winds"):
        train_shadow.publish(frame, feats, MONTH, tmp_path, variant=NAME)


def _fixture_meta() -> dict:
    return json.loads((FIXTURE / "meta.json").read_text())


def test_the_live_path_on_a_stored_run_reproduces_h90_arm_eg_of_that_day() -> None:
    """The committed artifact of 2026-10 (by its sha, from the archive), the stored run
    of a past day read as a live run, the production features of that day from H90's
    own frame: the 5 columns equal H90's and the raw quantiles equal H90's arm EG with
    difference 0 (tests/fixtures/ne_ens_mos/make_fixture.py)."""
    meta = _fixture_meta()
    day = pd.Timestamp(meta["day"])
    sha = meta["artifact_sha256"]
    archive = ROOT / "data/operational/models/shadow/archive"
    art = D1QuantileModel.load(archive / f"eol_ens_mos_{sha[:12]}.json.gz")
    assert art.meta["sha256"] == sha and art.meta["issue_month"] == "2026-10-01"
    rows = pd.read_parquet(FIXTURE / "frame.parquet")
    live = se.archived_run(FIXTURE / "run.parquet", day)
    assert live is not None and live.snapshot == meta["snapshot"]
    ens = se.ens_input(live, rows[["issue_date", "hour", "target_time"]])
    x = rows.copy()
    for c in ENS:
        x[c] = ens.columns[c].to_numpy()
    g = se.mos_frame(se.curve_of(art), ens.winds, x["hour"].to_numpy(int))
    for c in MOS:
        x[c] = g[c].to_numpy()
    ref = pd.read_parquet(FIXTURE / "arm_EG.parquet").set_index("hour").loc[x["hour"]]
    assert len(ref) == 24 and np.isfinite(ref[MOS].to_numpy()).all()
    assert np.abs(x[MOS].to_numpy() - ref[MOS].to_numpy()).max() == 0.0
    pred = art.predict(x)
    for q in ("q0.1", "q0.5", "q0.9"):
        assert np.abs(pred[q].to_numpy() - ref[q].to_numpy()).max() == 0.0


def test_the_fixture_replay_is_not_empty() -> None:
    """Red control of the test above: the same path with the run of another day (or
    with the members' winds averaged before the curve) moves the quantiles."""
    meta = _fixture_meta()
    day = pd.Timestamp(meta["day"])
    sha = meta["artifact_sha256"]
    archive = ROOT / "data/operational/models/shadow/archive"
    art = D1QuantileModel.load(archive / f"eol_ens_mos_{sha[:12]}.json.gz")
    rows = pd.read_parquet(FIXTURE / "frame.parquet")
    live = se.archived_run(FIXTURE / "run.parquet", day)
    ens = se.ens_input(live, rows[["issue_date", "hour", "target_time"]])
    ref = (
        pd.read_parquet(FIXTURE / "arm_EG.parquet").set_index("hour").loc[rows["hour"]]
    )
    mean = np.repeat(ens.winds.mean(axis=2, keepdims=True), 51, axis=2)
    g = se.mos_frame(se.curve_of(art), mean, rows["hour"].to_numpy(int))
    assert np.abs(g.to_numpy() - ref[MOS].to_numpy()).max() > 1e-3


def test_the_member_history_file_holds_the_stored_rows_h90_read() -> None:
    raw = pd.read_parquet(ROOT / se.MEMBERS_PATH)
    assert list(raw.columns) == ["init_time", "site", "lead_h", "member", "u", "v"]
    assert set(raw["lead_h"]) == set(ex.LEADS) and set(raw["site"]) == set(ex.SITES)
    assert raw["member"].nunique() == 51 and raw["init_time"].nunique() == 935
    assert str(raw["init_time"].min().date()) == "2024-04-01"
    assert str(raw["init_time"].max().date()) == "2026-10-22"


# --------------------------------------------------------------------------- #
# The emission, with ne_ens, from one read
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def trained_mos(trained_ens: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A synthetic ``eol_ens_mos`` (production features + 12 + 5) with a curve, and its
    seed, next to ``eol_ens``."""
    root = tmp_path_factory.mktemp("mos")
    shutil.copytree(trained_ens["dir"], root, dirs_exist_ok=True)
    frame = trained_ens["frame"].copy()
    rng = np.random.default_rng(11)
    for c in MOS:
        frame[c] = rng.uniform(0.0, 1.0, len(frame))
    feats = [*trained_ens["features"], *MOS]
    train = frame[frame["target_time"] <= operational_d1.obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
    w = np.abs(rng.normal(7.0, 2.0, (600, 3, 51)))
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(mos.CURVE_PARAMS, "n_estimators", 15)
        mp.setitem(mos.CURVE_PARAMS, "min_child_samples", 50)
        curve = mos.fit_curve(w, np.arange(600) % 24, w.mean(axis=(1, 2)) / 20.0)
    meta = {
        "trained_through": str(operational_d1.obs_cutoff(DAY)),
        "tech": "eol",
        "nwp_extra": ["ecmwf_ifs025", "icon_global"],
        "mos_curve": curve.booster_.model_to_string(),
    }
    model.save(root / "eol_ens_mos.json.gz", meta=meta)
    seed = pd.concat([train, model.predict(train)], axis=1)
    seed[shadow.HISTORY_COLS].to_parquet(root / "eol_ens_mos_seed.parquet")
    return {"dir": root}


@pytest.fixture()
def mos_ws(
    workspace: dict,
    trained_ens: dict,
    trained_mos: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    shutil.copytree(trained_mos["dir"], workspace["models"] / "shadow")
    frames = dict(trained_ens["extras"])

    def live(locations, issue, *, model=None, grouped=False):  # noqa: ANN001, ANN202
        return workspace["nwp"] if model is None else frames[model]

    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", live)
    started = [_variant(n) for n in BASE] + [
        shadow.Variant(n, "ne", "test", pd.Timestamp("2026-01-01"), "active", ("eol",))
        for n in ("ne_ens", NAME)
    ]
    monkeypatch.setattr(shadow, "load_registry", lambda *a, **k: started)
    return {**workspace, "registry": started}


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


def test_ne_ens_mos_is_issued_with_ne_ens_from_a_single_read(mos_ws: dict) -> None:
    prod = _run(mos_ws)
    assert not _shadow_file(mos_ws, NAME).exists()  # production's step never issues it
    reads = []
    inner = _fetcher(_store())

    def counted(day):  # noqa: ANN001, ANN202
        reads.append(day)
        return inner(day)

    assert _emit(mos_ws, fetch=counted) == {"ne_ens": "written", NAME: "written"}
    assert reads == [DAY]  # one read of the run for both variants
    logged = pd.read_parquet(_shadow_file(mos_ws, NAME))
    wc = se.wind_cols()
    assert list(logged.columns) == [
        *prod.columns,
        "variant",
        *ENS,
        *MOS,
        *wc,
        *se.LOG_COLS,
    ]
    assert len(wc) == 153 and len(logged) == 24 and (logged["variant"] == NAME).all()
    assert (logged["issued_at"] == NOW).all()
    assert (logged["ens_run"] == f"{DAY:%Y-%m-%d}T00:00Z").all()
    assert (logged["ens_snapshot"] == "SNAP").all()
    plain = pd.read_parquet(_shadow_file(mos_ws, "ne_ens"))
    assert logged[ENS].equals(plain[ENS])  # the same 12 columns of the same run
    live = se.fetch_live(DAY, lambda: (_store(), "SNAP"))
    want = se.ens_input(live, _keys())
    order = pd.Index(want.columns["hour"]).get_indexer(logged["hour"])
    winds = logged[wc].to_numpy(float).reshape(24, 3, 51)
    assert np.array_equal(winds, want.winds[order])
    art = D1QuantileModel.load(mos_ws["models"] / "shadow" / "eol_ens_mos.json.gz")
    g = se.mos_frame(se.curve_of(art), winds, logged["hour"].to_numpy(int))
    assert np.array_equal(logged[MOS].to_numpy(), g.to_numpy())
    assert (logged["model_sha256"] == art.meta["sha256"]).all()
    assert (logged["q10"] <= logged["q50"]).all() and (
        logged["q50"] <= logged["q90"]
    ).all()


def test_the_log_is_write_once(mos_ws: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(mos_ws)
    path = _shadow_file(mos_ws, NAME)
    assert_write_once(
        monkeypatch,
        path,
        NAME,
        lambda i: _emit(mos_ws, now=NOW + pd.Timedelta(minutes=i)),
        None,  # the emission's own guard skips a log that exists: race it
    )
    before = path.read_bytes()
    assert _emit(mos_ws) == {}
    assert path.read_bytes() == before


@pytest.mark.parametrize("why", ["absent", "incomplete", "store_down"])
def test_without_a_complete_run_ne_ens_mos_is_not_issued_nor_filled_in(
    mos_ws: dict, capsys: pytest.CaptureFixture[str], why: str
) -> None:
    prod = _run(mos_ws)
    if why == "store_down":

        def down(day):  # noqa: ANN001, ANN202
            raise ConnectionError("dynamical.org unreachable")

        status = _emit(mos_ws, fetch=down)
    else:
        ds = _store().isel(init_time=[0]) if why == "absent" else _store(nan_lead=33.0)
        status = _emit(mos_ws, ds)
    assert "::warning::" in capsys.readouterr().out
    assert not _shadow_file(mos_ws, NAME).exists()
    assert NAME not in status or status[NAME] == "no run"
    assert pd.read_parquet(mos_ws["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").equals(prod)


def test_a_run_without_member_winds_is_not_issued(mos_ws: dict) -> None:
    """``ne_ens_mos`` refuses an input that has the 12 columns but no member winds (a
    log of ``ne_ens``): raises, nothing is written."""
    _run(mos_ws)
    live = se.fetch_live(DAY, lambda: (_store(), "SNAP"))
    full = se.ens_input(live, _keys())
    bare = se.EnsInput(full.columns, full.source, full.run, full.snapshot, full.points)
    with pytest.raises(RuntimeError, match="no member winds"):
        shadow.issue_ne_ens_mos(
            "eol", DAY, pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), 1.0,
            pd.DataFrame(), pd.DataFrame(), inputs=se.WithEns(None, bare),
            models_dir=mos_ws["models"],
        )  # fmt: skip


def test_ne_ens_mos_replays_bit_for_bit_and_a_tampered_wind_fails(
    mos_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(mos_ws)
    _emit(mos_ws)
    logged = pd.read_parquet(_shadow_file(mos_ws, NAME))
    _revise_store(mos_ws)
    _forbid_network(monkeypatch)
    exact: dict = {}
    _, prod_exact = forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=mos_ws["out"],
        models_dir=mos_ws["models"],
        shadow_exact=exact,
    )
    assert prod_exact is True and exact == dict.fromkeys((*BASE, "ne_ens", NAME), True)
    again = pd.read_parquet(
        tmp_path / "replay" / "shadow" / NAME / _shadow_file(mos_ws, NAME).name
    )
    pd.testing.assert_frame_equal(again, logged, check_exact=True)
    tampered = logged.copy()
    tampered.loc[0, "w_mossoro_07"] += 3.0  # the member wind the log claims it used
    tampered.to_parquet(_shadow_file(mos_ws, NAME))
    exact = {}
    forecast_daily.replay(
        DAY,
        tmp_path / "replay2",
        log_dir=mos_ws["out"],
        models_dir=mos_ws["models"],
        shadow_exact=exact,
    )
    assert exact[NAME] is False and exact["ne_ens"] is True


def test_ne_ens_mos_is_not_backfilled(mos_ws: dict) -> None:
    _run(mos_ws)
    assert shadow.backfill(mos_ws["out"], models_dir=mos_ws["models"]) == []
    assert not _shadow_file(mos_ws, NAME).exists()


def test_a_rehearsal_writes_only_into_its_own_directory(
    mos_ws: dict, tmp_path: Path
) -> None:
    """``emit-ens --rehearse``: a past day, a stored run, a clock of that day; the
    locked logs are only read."""
    _run(mos_ws)
    before = sorted(p.name for p in mos_ws["out"].rglob("*.parquet"))
    run_file = tmp_path / "run.parquet"
    live = se.fetch_live(DAY, lambda: (_store(), "SNAP"))
    stored = live.raw.copy()
    stored.attrs = {"snapshot_id": "STORED", "points": live.points}
    stored.to_parquet(run_file)
    out = tmp_path / "rehearsal"
    status = shadow.rehearse_ens(
        DAY, out, mos_ws["out"], run_file, models_dir=mos_ws["models"]
    )
    assert status == {"ne_ens": "written", NAME: "written"}
    assert sorted(p.name for p in mos_ws["out"].rglob("*.parquet")) == before
    got = pd.read_parquet(out / "shadow" / NAME / f"D+1_{DAY:%Y-%m-%d}.parquet")
    assert (got["ens_snapshot"] == "STORED").all() and len(got) == 24
    noon = (DAY + pd.Timedelta(hours=13)).tz_localize("America/Fortaleza")
    assert (got["issued_at"] == noon.tz_convert("UTC")).all()
    with pytest.raises(SystemExit, match="never writes into the locked logs"):
        shadow.rehearse_ens(DAY, mos_ws["out"], mos_ws["out"], run_file)


def test_an_inexact_production_replay_stops_the_emission_not_a_rehearsal(
    mos_ws: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(mos_ws)
    real = forecast_daily.replay

    def inexact(*a, **k):  # noqa: ANN002, ANN003, ANN202
        out, _ = real(*a, **k)
        return out, False

    monkeypatch.setattr(forecast_daily, "replay", inexact)
    assert _emit(mos_ws) == {}
    assert not _shadow_file(mos_ws, NAME).exists()
    run_file = tmp_path / "run.parquet"
    live = se.fetch_live(DAY, lambda: (_store(), "SNAP"))
    live.raw.to_parquet(run_file)
    status = shadow.rehearse_ens(
        DAY,
        tmp_path / "rehearsal",
        mos_ws["out"],
        run_file,
        models_dir=mos_ws["models"],
    )
    assert status == {
        "production_replay": "not exact",
        "ne_ens": "written",
        NAME: "written",
    }
    assert not _shadow_file(mos_ws, NAME).exists()


# --------------------------------------------------------------------------- #
# The refit's member winds
# --------------------------------------------------------------------------- #


def test_the_wind_history_is_the_committed_file_then_the_shadows_logs(
    tmp_path: Path,
) -> None:
    live = se.fetch_live(DAY, lambda: (_store(), "SNAP"))
    path = tmp_path / "members.parquet"
    live.raw.to_parquet(path)
    old = DAY - pd.Timedelta(days=1)
    frame = pd.concat([_keys(old), _keys(DAY)], ignore_index=True)
    got = se.wind_history(frame, tmp_path, path)
    assert np.isnan(got[:24]).all()  # no run of D-1 in the file: NaN, never filled
    assert np.array_equal(got[24:], se.ens_input(live, _keys()).winds)
    logdir = tmp_path / "shadow" / NAME
    logdir.mkdir(parents=True)
    keys = _keys(old)[["issue_date", "hour"]]
    log = pd.concat(
        [keys, pd.DataFrame(9.0, index=keys.index, columns=se.wind_cols())], axis=1
    )
    log.iloc[:5].to_parquet(logdir / f"D+1_{old:%Y-%m-%d}.parquet")
    got = se.wind_history(frame, tmp_path, path)
    assert (got[:5] == 9.0).all() and np.isnan(got[5:24]).all()


# --------------------------------------------------------------------------- #
# The tables, the registry, the workflows
# --------------------------------------------------------------------------- #


def test_the_variant_has_its_tables_and_is_a_late_one() -> None:
    assert shadow.SHADOW_ARTIFACT[NAME] == "eol_ens_mos"
    assert shadow.OWN_TECH[NAME] == "eol"
    assert NAME in shadow.BUILDERS and shadow.RECIPES[NAME].own_seed
    assert shadow.LATE_NE_VARIANTS == {"ne_ens", NAME, "ne_wind_combo"}  # + H82b
    assert shadow.SHADOW_NWP[NAME] == shadow.SHADOW_NWP["ne_ens"]


def test_the_registry_declares_ne_ens_mos_descriptive_from_2026_10_25() -> None:
    """docs/results/ne_ens_members.md, "Declaração da sombra (2026-10-24)" and its
    "Desvio da declaração": G90 and the item 6 check held (family = true by the H90
    rule), but the user kept it descriptive after H97, before any prospective day:
    ``family = false``, m stays 11; primary CRPS; no versus."""
    variant = {v.name: v for v in shadow.load_registry()}[NAME]
    assert variant.scope == "ne" and variant.status == "active"
    assert variant.techs == ("eol",) and variant.primary == "crps"
    assert variant.family is False and variant.versus is None
    assert variant.start == pd.Timestamp("2026-10-25")
    assert "docs/results/ne_ens_members.md" in variant.description
    assert "H97" in variant.description and "m continua 11" in variant.description
    doc = (ROOT / "docs/results/ne_ens_members.md").read_text()
    section = doc[doc.index("## Declaração da sombra (2026-10-24)") :]
    assert '"show, então faz isso"' in section and 'start = "2026-10-25"' in section
    dev = section[section.index("### Desvio da declaração (2026-10-24, decisão") :]
    assert "`family = false`" in dev and "m continua 11" in dev and "H97" in dev
    assert "antes de qualquer dia prospectivo" in dev




