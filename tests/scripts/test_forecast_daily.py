"""NE daily emission guards, end to end on synthetic data (no network)."""

from __future__ import annotations

import gzip
import json
import logging
import shutil
from pathlib import Path

import forecast_daily
import numpy as np
import operational_d1
import pandas as pd
import pytest

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.locations import NE_LOCATIONS
from data.operational import obs_cutoff
from data.sources.open_meteo import NWP_VARIABLES, nwp_column
from models.d1 import D1QuantileModel

DAY = pd.Timestamp("2026-01-10")
HOURS = pd.date_range(
    pd.Timestamp("2025-04-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)
CAPACITY = {"SOL": 9000.0, "EOL": 25000.0}


def _gen(tech: str) -> pd.Series:
    hour = HOURS.hour.to_numpy()
    shape = np.where(hour >= 6, np.sin(np.pi * (hour - 6) / 12).clip(0), 0.0)
    noise = np.random.default_rng(0).uniform(0.9, 1.1, len(HOURS))
    top = 5000.0 if tech == "sol" else 12000.0
    return pd.Series(top * (shape if tech == "sol" else 0.5) * noise, index=HOURS)


def _store() -> pd.DataFrame:
    return pd.DataFrame(
        {"timestamp": HOURS, "ne_sol": _gen("sol").to_numpy(), "ne_eol": _gen("eol")}
    )


def _nwp(seed: int = 1) -> pd.DataFrame:
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=3), freq="1h"
    )
    rng = np.random.default_rng(seed)
    parts = []
    for loc in NE_LOCATIONS:
        part = pd.DataFrame({"timestamp": valid, "location_id": loc.location_id})
        for variable in NWP_VARIABLES:
            for version in (1, 2):
                part[nwp_column(variable, version)] = rng.uniform(0, 10, len(valid))
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _oni(last: str = "2026-01-31") -> pd.Series:
    months = pd.date_range("2023-01-31", last, freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Models + calibration seeds, fitted once per module (the slow part)."""
    root = tmp_path_factory.mktemp("trained")
    nwp = _nwp()
    seeds = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
        for tech in ("sol", "eol"):
            frame, _, feats = operational_d1.build_frames(
                Settings(_env_file=None), tech, nwp, gen=_gen(tech)
            )
            train = frame[frame["target_time"] <= obs_cutoff(DAY)]
            model = D1QuantileModel(feats, params={"n_estimators": 20}).fit(train)
            meta = {"trained_through": str(obs_cutoff(DAY)), "tech": tech}
            model.save(root / "models" / f"{tech}.json.gz", meta=meta)
            seed = pd.concat([train, model.predict(train)], axis=1)
            seeds[tech] = root / f"seed_{tech}.parquet"
            cols = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
            seed[cols].to_parquet(seeds[tech])
    return {"models": root / "models", "seeds": seeds, "nwp": nwp}


@pytest.fixture()
def workspace(trained: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    models = tmp_path / "models"
    shutil.copytree(trained["models"], models)  # tests rewrite model meta
    seeds, nwp = trained["seeds"], trained["nwp"]
    monkeypatch.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
    store = _store()
    store_path = tmp_path / "ons_hourly.parquet"
    store.to_parquet(store_path)
    monkeypatch.setattr(forecast_daily, "ONS_STORE", store_path)
    monkeypatch.setattr(forecast_daily, "FORECAST_DIR", tmp_path / "log")
    monkeypatch.setattr(forecast_daily, "calib_seed_path", lambda t: seeds[t])
    monkeypatch.setattr(forecast_daily, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", lambda locs, t: nwp)
    monkeypatch.setattr(forecast_daily, "ne_capacity_mw", lambda day: CAPACITY)
    return {
        "models": models,
        "store_path": store_path,
        "store": store,
        "nwp": nwp,
        "out": tmp_path / "out",
    }


def _run(ws: dict, **kwargs) -> pd.DataFrame:  # noqa: ANN003
    return forecast_daily.run(DAY, ws["out"], models_dir=ws["models"], **kwargs)


def _resave(ws: dict, tech: str, trained_through: pd.Timestamp) -> None:
    path = ws["models"] / f"{tech}.json.gz"
    payload = json.loads(gzip.decompress(path.read_bytes()))
    payload["meta"]["trained_through"] = str(trained_through)
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))


def test_run_issues_finite_intervals_within_capacity(workspace: dict) -> None:
    out = _run(workspace)
    assert len(out) == 48
    for tech, cap in (("sol", CAPACITY["SOL"]), ("eol", CAPACITY["EOL"])):
        rows = out[out["tech"] == tech]
        for col in ("q10", "q50", "q90"):
            assert np.isfinite(rows[col]).all()
            assert rows[col].between(0, cap).all()


def test_infinite_interval_is_clipped_to_capacity(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Unbounded:  # MondrianMedian answer when alpha < 2 / (n + 1)
        def update(self, rows: pd.DataFrame) -> None:
            pass

        def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            return np.zeros(len(rows)), np.full(len(rows), np.inf)

    monkeypatch.setattr(forecast_daily, "make_calibrator", lambda m: Unbounded())
    out = _run(workspace)
    sol = out[out["tech"] == "sol"]
    assert np.isfinite(out[["q10", "q50", "q90"]]).all().all()
    assert (sol["q90"] == CAPACITY["SOL"]).all()
    assert (out[out["tech"] == "eol"]["q90"] == CAPACITY["EOL"]).all()


def test_nan_interval_is_refused(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Unseen:
        def update(self, rows: pd.DataFrame) -> None:
            pass

        def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            return np.full(len(rows), np.nan), np.full(len(rows), np.nan)

    monkeypatch.setattr(forecast_daily, "make_calibrator", lambda m: Unseen())
    with pytest.raises(RuntimeError, match="non-finite"):
        _run(workspace)
    assert not list(workspace["out"].glob("*.parquet"))


def test_any_nan_model_feature_refuses_to_issue(workspace: dict) -> None:
    # A stale ONI cache leaves the ENSO lag features NaN (not an ``nwp_`` column).
    store, nwp = workspace["store"], workspace["nwp"]
    with pytest.raises(RuntimeError, match="NaN"):
        forecast_daily.issue_tech(
            "sol",
            DAY,
            store,
            nwp,
            _oni("2025-03-31"),
            capacity_mw=CAPACITY["SOL"],
            models_dir=workspace["models"],
        )


@pytest.fixture()
def ons_offline(monkeypatch: pytest.MonkeyPatch) -> dict:
    """ONS download stubbed: ``files`` is what the monthly CSV would contain."""
    state: dict = {"urls": [], "records": None, "downloads": 0}
    monkeypatch.setattr(forecast_daily, "ingest_gate_reference", lambda d: {})
    monkeypatch.setattr(forecast_daily, "ckan_resource_urls", lambda ds: state["urls"])

    def download(url: str, dest: Path) -> Path:
        state["downloads"] += 1
        return dest

    monkeypatch.setattr(forecast_daily, "download_ons_csv", download)
    monkeypatch.setattr(forecast_daily, "ingest_ons_path", lambda p, c: None)
    monkeypatch.setattr(forecast_daily, "records_to_frame", lambda _: state["records"])
    return state


def _break_store(ws: dict, column: str, hours_back: int, *, drop: bool = False) -> None:
    store = ws["store"].copy()
    hole = obs_cutoff(DAY) - pd.Timedelta(hours=hours_back)  # D-1 18:00 for 5
    if drop:
        store = store[store["timestamp"] != hole]
    else:
        store.loc[store["timestamp"] == hole, column] = np.nan
    store.to_parquet(ws["store_path"])


def test_incomplete_day_before_means_retry_later(
    workspace: dict, ons_offline: dict
) -> None:
    _break_store(workspace, "ne_eol", 5)  # D-1 18:00 published as null
    with pytest.raises(SystemExit, match="retry later"):
        forecast_daily.refresh_ons_store(DAY)
    with pytest.raises(SystemExit, match="retry later"):
        _run(workspace)
    assert not list(workspace["out"].glob("*.parquet"))


def test_missing_row_in_day_before_means_retry_later(
    workspace: dict, ons_offline: dict
) -> None:
    _break_store(workspace, "ne_eol", 10, drop=True)
    with pytest.raises(SystemExit, match="retry later"):
        forecast_daily.refresh_ons_store(DAY)


def test_a_hole_in_day_before_is_downloaded_again_not_final(
    workspace: dict, ons_offline: dict
) -> None:
    _break_store(workspace, "ne_sol", 5)
    ons_offline["urls"] = ["https://x/GERACAO_USINA-2_2026_01.csv"]
    full = workspace["store"]
    ons_offline["records"] = full.melt(
        id_vars="timestamp", var_name="location_id", value_name="generation_mw"
    )
    store = forecast_daily.refresh_ons_store(DAY)
    assert ons_offline["downloads"] == 1
    assert not store[["ne_sol", "ne_eol"]].isna().any().any()
    assert not pd.read_parquet(workspace["store_path"])["ne_sol"].isna().any()


def _drop_hours(ws: dict, start: str, end: str) -> pd.DataFrame:
    """The store without ``start``..``end`` (an old month nobody refetched)."""
    store = ws["store"]
    hole = (store["timestamp"] >= pd.Timestamp(start, tz=FORTALEZA_TZ)) & (
        store["timestamp"] <= pd.Timestamp(end, tz=FORTALEZA_TZ)
    )
    store[~hole].to_parquet(ws["store_path"])
    return store


def _index_gaps(path: Path) -> int:
    ts = pd.DatetimeIndex(pd.read_parquet(path)["timestamp"])
    return len(pd.date_range(ts.min(), ts.max(), freq="1h").difference(ts))


def _as_records(store: pd.DataFrame) -> pd.DataFrame:
    return store.melt(
        id_vars="timestamp", var_name="location_id", value_name="generation_mw"
    )


def test_a_hole_in_the_store_index_is_refetched_and_filled(
    workspace: dict, ons_offline: dict
) -> None:
    full = _drop_hours(workspace, "2025-12-10 00:00", "2025-12-12 23:00")
    assert _index_gaps(workspace["store_path"]) == 72
    ons_offline["urls"] = [
        f"https://x/GERACAO_USINA-2_{m}.csv" for m in ("2025_12", "2026_01")
    ]
    ons_offline["records"] = _as_records(full)
    forecast_daily.refresh_ons_store(DAY)
    assert ons_offline["downloads"] == 2  # December (the hole) and January
    assert _index_gaps(workspace["store_path"]) == 0


def test_a_month_ons_has_not_published_stays_a_hole_and_is_retried(
    workspace: dict, ons_offline: dict, caplog: pytest.LogCaptureFixture
) -> None:
    full = _drop_hours(workspace, "2025-12-10 00:00", "2025-12-12 23:00")
    ons_offline["records"] = _as_records(full)
    with caplog.at_level(logging.WARNING):
        forecast_daily.refresh_ons_store(DAY)  # no file for any month yet
    assert "no ONS file for 2025-12" in caplog.text
    assert _index_gaps(workspace["store_path"]) == 72  # still a hole, not final
    ons_offline["urls"] = ["https://x/GERACAO_USINA-2_2025_12.csv"]
    forecast_daily.refresh_ons_store(DAY)  # the next run looks again
    assert ons_offline["downloads"] == 1
    assert _index_gaps(workspace["store_path"]) == 0


def test_a_crash_while_saving_the_ons_store_keeps_the_old_store(
    workspace: dict, ons_offline: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _break_store(workspace, "ne_sol", 5)  # forces a download and a save
    ons_offline["urls"] = ["https://x/GERACAO_USINA-2_2026_01.csv"]
    ons_offline["records"] = _as_records(workspace["store"])
    before = workspace["store_path"].read_bytes()

    def half_written(self, path, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        Path(path).write_bytes(b"PAR1 half a file")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", half_written)
    with pytest.raises(OSError, match="disk full"):
        forecast_daily.refresh_ons_store(DAY)
    assert workspace["store_path"].read_bytes() == before
    leftovers = [
        p for p in workspace["store_path"].parent.iterdir() if p.name.endswith(".tmp")
    ]
    assert not leftovers


def test_complete_day_before_passes_the_store_gate(workspace: dict) -> None:
    store = forecast_daily.refresh_ons_store(DAY)
    assert store["timestamp"].max() == obs_cutoff(DAY)


def _snapshot_ons_tail(issue: str) -> pd.DataFrame:
    """The ONS series the ``issue`` emission read, from its recorded snapshot."""
    root = Path(__file__).resolve().parents[2]
    snap = pd.read_parquet(root / f"data/forecasts/inputs/{issue}_ne.parquet")
    blob = dict(zip(snap["name"], snap["payload"], strict=True))["ons_tail"]
    tail = pd.read_parquet(__import__("io").BytesIO(blob))
    return (
        tail.reset_index()
        .pivot_table(index="timestamp", columns="series", values="value")
        .reset_index()
    )


def test_the_partial_ons_files_of_november_13_and_15_are_implausible() -> None:
    # Oracle: what the ONS publishes now for those days (wind 2.9-19 GW, solar up to
    # 7.8 GW at noon), against ~500 MW and 0 MW in what the emissions read.
    bad = forecast_daily.implausible_days(
        _snapshot_ons_tail("2026-11-14"), pd.Timestamp("2026-11-14")
    )
    assert {(c, str(d.date())) for c, d, _ in bad} == {
        ("ne_sol", "2026-11-13"),
        ("ne_eol", "2026-11-13"),
    }
    bad = forecast_daily.implausible_days(
        _snapshot_ons_tail("2026-11-15"), pd.Timestamp("2026-11-15")
    )
    assert {str(d.date()) for _, d, _ in bad} == {"2026-11-13", "2026-11-14"}
    clean = _snapshot_ons_tail("2026-11-17")
    assert forecast_daily.implausible_days(clean, pd.Timestamp("2026-11-17")) == []


def _partial_day_before(store: pd.DataFrame) -> pd.DataFrame:
    """D-1 as on 2026-11-13: wind at 4 % of the days before (there ~500 MW against
    ~12 GW; here the synthetic wind is ~6 GW), solar 0 at noon."""
    out = store.copy()
    d1 = out["timestamp"] > obs_cutoff(DAY) - pd.Timedelta(hours=24)
    out.loc[d1, "ne_eol"] = 0.04 * out.loc[~d1, "ne_eol"].tail(24 * 7).median()
    out.loc[d1, "ne_sol"] = 0.0
    return out


def test_a_partial_ons_day_before_means_retry_later_and_issues_nothing(
    workspace: dict, ons_offline: dict
) -> None:
    partial = _partial_day_before(workspace["store"])
    partial.to_parquet(workspace["store_path"])
    ons_offline["urls"] = ["https://x/GERACAO_USINA-2_2026_01.csv"]
    ons_offline["records"] = _as_records(partial)  # the ONS still serves it
    with pytest.raises(SystemExit, match="implausible.*ne_eol 2026-01-09.*retry later"):
        forecast_daily.refresh_ons_store(DAY)
    assert ons_offline["downloads"] == 1  # a complete-looking store is refetched
    with pytest.raises(SystemExit, match="implausible"):
        _run(workspace)
    assert not list(workspace["out"].glob("*.parquet"))


def test_a_partial_day_before_the_ons_has_since_completed_passes(
    workspace: dict, ons_offline: dict
) -> None:
    _partial_day_before(workspace["store"]).to_parquet(workspace["store_path"])
    ons_offline["urls"] = ["https://x/GERACAO_USINA-2_2026_01.csv"]
    ons_offline["records"] = _as_records(workspace["store"])
    store = forecast_daily.refresh_ons_store(DAY)
    assert forecast_daily.implausible_days(store, DAY) == []
    assert (store.set_index("timestamp")["ne_eol"].iloc[-24:] > 1000).all()


def test_model_missing_a_refit_for_over_a_month_is_refused(workspace: dict) -> None:
    # January issue expects trained_through Dec-31; Nov-30 only warns, older refuses.
    _resave(
        workspace, "sol", obs_cutoff(pd.Timestamp("2025-12-01")) - pd.Timedelta("1D")
    )
    with pytest.raises(RuntimeError, match="refit"):
        _run(workspace)
    assert not list(workspace["out"].glob("*.parquet"))


def test_model_one_refit_behind_warns_but_issues(
    workspace: dict, caplog: pytest.LogCaptureFixture
) -> None:
    for tech in ("sol", "eol"):
        _resave(workspace, tech, obs_cutoff(pd.Timestamp("2025-12-01")))
    with caplog.at_level(logging.WARNING):
        out = _run(workspace)
    assert len(out) == 48
    assert "refit" in caplog.text and "2025-11-30" in caplog.text


def test_model_from_the_expected_month_is_silent(
    workspace: dict, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        _run(workspace)
    assert "refit" not in caplog.text


# --------------------------------------------------------------------------- #
# Multi-NWP (GFS + IFS + ICON) for a tech, with the GFS-only fallback
# --------------------------------------------------------------------------- #

IFS, ICON = "ecmwf_ifs025", "icon_global"
EXTRAS = {IFS: _nwp(2), ICON: _nwp(3)}


@pytest.fixture()
def multi(workspace: dict, monkeypatch: pytest.MonkeyPatch) -> dict:
    """``workspace`` with ne_eol on GFS+IFS+ICON (twin ``eol_gfs``); ne_sol on GFS."""
    models = workspace["models"]
    shutil.copy(models / "eol.json.gz", models / "eol_gfs.json.gz")  # the twin
    with monkeypatch.context() as mp:
        mp.setattr(operational_d1, "fetch_oni", lambda **k: _oni())
        frame, _, feats = operational_d1.build_frames(
            Settings(_env_file=None),
            "eol",
            workspace["nwp"],
            gen=_gen("eol"),
            extra_nwp=EXTRAS,
        )
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    D1QuantileModel(feats, params={"n_estimators": 20}).fit(train).save(
        models / "eol.json.gz",
        meta={
            "trained_through": str(obs_cutoff(DAY)),
            "tech": "eol",
            "nwp_extra": [IFS, ICON],
        },
    )
    live = {"extras": dict(EXTRAS)}
    monkeypatch.setattr(
        forecast_daily,
        "live_extra_nwp",
        lambda locs, issue, wanted: {m: live["extras"].get(m) for m in wanted},
    )
    workspace["live"] = live
    return workspace


def _sha(ws: dict, name: str) -> str:
    return D1QuantileModel.load(ws["models"] / f"{name}.json.gz").meta["sha256"]


def test_multi_nwp_tech_issues_with_the_primary_and_keeps_the_schema(
    multi: dict, workspace: dict
) -> None:
    out = _run(multi)
    assert (out[out["tech"] == "eol"]["model_sha256"] == _sha(multi, "eol")).all()
    assert (out[out["tech"] == "sol"]["model_sha256"] == _sha(multi, "sol")).all()
    assert len(out) == 48 and out[["q10", "q50", "q90"]].notna().all().all()
    assert "nwp_extra" not in out.columns  # the output schema did not grow
    assert (out["served_by"] == "primary").all()


@pytest.mark.parametrize("failed", [[IFS], [ICON], [IFS, ICON]])
def test_a_missing_extra_nwp_falls_back_that_tech_with_a_warning(
    multi: dict, failed: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    for model in failed:
        multi["live"]["extras"][model] = None
    with caplog.at_level(logging.WARNING):
        out = _run(multi)
    assert (out[out["tech"] == "eol"]["model_sha256"] == _sha(multi, "eol_gfs")).all()
    assert (out[out["tech"] == "sol"]["model_sha256"] == _sha(multi, "sol")).all()
    assert (out[out["tech"] == "eol"]["served_by"] == "gfs_twin").all()
    assert (out[out["tech"] == "sol"]["served_by"] == "primary").all()
    assert "GFS-only fallback" in caplog.text and failed[0] in caplog.text


def test_a_live_gap_in_an_extra_nwp_falls_back_instead_of_issuing_nan(
    multi: dict, caplog: pytest.LogCaptureFixture
) -> None:
    gappy = EXTRAS[IFS].copy()
    gappy.loc[gappy["timestamp"].dt.hour == 12, nwp_column("wind_speed_100m", 1)] = (
        np.nan
    )
    gappy.loc[gappy["timestamp"].dt.hour == 12, nwp_column("wind_speed_100m", 2)] = (
        np.nan
    )
    multi["live"]["extras"][IFS] = gappy
    with caplog.at_level(logging.WARNING):
        out = _run(multi)
    assert (out[out["tech"] == "eol"]["model_sha256"] == _sha(multi, "eol_gfs")).all()
    assert (out[out["tech"] == "eol"]["served_by"] == "gfs_twin").all()
    assert out[["q10", "q50", "q90"]].notna().all().all()
    assert "live NWP gaps" in caplog.text


def test_no_fallback_artifact_means_no_ne_issue(multi: dict) -> None:
    multi["live"]["extras"][ICON] = None
    (multi["models"] / "eol_gfs.json.gz").unlink()
    with pytest.raises(RuntimeError, match="no GFS-only fallback"):
        _run(multi)
    assert not list(multi["out"].glob("*.parquet"))


def test_a_gfs_only_artifact_never_asks_for_extra_nwp(
    workspace: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("a GFS-only artifact must not fetch IFS/ICON")

    monkeypatch.setattr(forecast_daily, "live_extra_nwp", boom)
    assert len(_run(workspace)) == 48


# --------------------------------------------------------------------------- #
# Input snapshot and replay
# --------------------------------------------------------------------------- #


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("a replay from a snapshot must not touch the network")

    for name in ("live_nwp_for_issue", "fetch_oni", "live_extra_nwp"):
        monkeypatch.setattr(forecast_daily, name, boom)


def _revise_store(ws: dict) -> None:
    """ONS revises history (and D-1) after the issue: the store file changes."""
    store = ws["store"].copy()
    store["ne_sol"] = store["ne_sol"] * 1.01 + 0.5
    store["ne_eol"] = store["ne_eol"] * 0.99
    store.to_parquet(ws["store_path"])


def _replay(ws: dict, tmp_path: Path, **kwargs) -> tuple[pd.DataFrame, bool | None]:  # noqa: ANN003
    return forecast_daily.replay(
        DAY,
        tmp_path / "replay",
        log_dir=ws["out"],
        models_dir=kwargs.pop("models_dir", ws["models"]),
        **kwargs,
    )


def test_emission_records_its_inputs_and_the_code(workspace: dict) -> None:
    import replay_inputs as ri

    out = _run(workspace)
    (sha,) = out["inputs_sha256"].unique()
    assert len(sha) == 64
    assert out["code_sha"].nunique() == 1
    snapshot = ri.locate(workspace["out"] / "inputs", DAY, sha)
    assert snapshot is not None
    inputs = ri.load(snapshot, sha)
    assert inputs.meta["capacity_mw"] == {"sol": 9000.0, "eol": 25000.0}
    assert set(inputs.series) == {"ne_sol", "ne_eol"}
    assert (inputs.series["ne_sol"].index <= obs_cutoff(DAY)).all()
    assert list((workspace["out"] / "inputs").glob("ons_base_*.parquet"))


def test_emission_snapshot_records_the_libraries_and_the_lock_hash(
    workspace: dict,
) -> None:
    import hashlib
    from importlib import metadata

    import replay_inputs as ri

    (sha,) = _run(workspace)["inputs_sha256"].unique()
    snapshot = ri.locate(workspace["out"] / "inputs", DAY, sha)
    assert snapshot is not None
    meta = ri.load(snapshot, sha).meta
    lock = Path(__file__).parents[2] / "constraints.txt"
    assert meta["lock_sha256"] == hashlib.sha256(lock.read_bytes()).hexdigest()
    for lib in ("lightgbm", "numpy", "pandas", "pyarrow"):
        assert meta["libs"][lib] == metadata.version(lib), lib


def test_every_stage_of_the_issue_logs_its_start_and_end(
    workspace: dict, caplog: pytest.LogCaptureFixture
) -> None:
    """A hung issue (2026-11-03, 61 min without a line) shows the stage it is in."""
    caplog.set_level("INFO", logger="forecast_daily")
    _run(workspace)
    for stage in ("ONS", "NWP GFS", "artefatos", "ONI", "issue sol", "issue eol"):
        assert f"stage {stage}: start" in caplog.messages, stage
        assert any(m.startswith(f"stage {stage}: done in ") for m in caplog.messages)


def test_replay_is_bit_for_bit_after_store_and_network_change(
    workspace: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged = _run(workspace)
    _revise_store(workspace)
    _forbid_network(monkeypatch)
    replayed, exact = _replay(workspace, tmp_path)
    assert exact is True
    pd.testing.assert_frame_equal(replayed, logged, check_exact=True)


def test_replay_of_a_new_snapshot_beats_the_revised_store_where_old_replay_cannot(
    workspace: dict, tmp_path: Path
) -> None:
    logged = _run(workspace)
    _revise_store(workspace)
    # the same replay without a snapshot reads the revised store: persistence moves
    no_snapshot = logged.drop(columns=["inputs_sha256", "code_sha"])
    no_snapshot.to_parquet(forecast_daily.forecast_path(DAY, workspace["out"]))
    replayed, exact = _replay(workspace, tmp_path)
    assert exact is None
    assert not np.array_equal(replayed["persistence"], logged["persistence"])


def test_replay_reports_when_the_code_would_change_the_numbers(
    workspace: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(workspace)
    real = D1QuantileModel.predict

    def drifted(self, frame):  # noqa: ANN001, ANN202
        return real(self, frame) * (1 + 1e-12)

    monkeypatch.setattr(D1QuantileModel, "predict", drifted)
    _, exact = _replay(workspace, tmp_path)
    assert exact is False


def test_replay_uses_the_archived_artifact_of_the_log_sha(
    workspace: dict, tmp_path: Path
) -> None:
    logged = _run(workspace)
    models = workspace["models"]
    archive = models / "archive"
    archive.mkdir()
    for tech in ("sol", "eol"):
        sha = logged.loc[logged["tech"] == tech, "model_sha256"].iloc[0]
        archived = archive / f"{tech}_{sha[:12]}.json.gz"
        shutil.copyfile(models / f"{tech}.json.gz", archived)
    _resave(workspace, "sol", obs_cutoff(DAY))  # a refit replaced the active sol
    _resave(workspace, "eol", obs_cutoff(DAY))
    path = models / "sol.json.gz"
    payload = json.loads(gzip.decompress(path.read_bytes()))
    payload["meta"]["note"] = "refit"
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    assert D1QuantileModel.load(path).meta["sha256"] != logged["model_sha256"].iloc[0]
    _, exact = _replay(workspace, tmp_path)
    assert exact is True


def test_replay_without_the_artifact_of_the_log_refuses(
    workspace: dict, tmp_path: Path
) -> None:
    import replay_inputs as ri

    _run(workspace)
    (workspace["models"] / "sol.json.gz").unlink()
    with pytest.raises(ri.SnapshotError, match="no artifact with sha256"):
        _replay(workspace, tmp_path)


def test_replay_of_an_old_log_without_snapshot_warns_it_is_approximate(
    workspace: dict, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logged = _run(workspace)
    old = logged.drop(columns=["inputs_sha256", "code_sha"])
    old.to_parquet(forecast_daily.forecast_path(DAY, workspace["out"]))
    with caplog.at_level(logging.WARNING):
        replayed, exact = _replay(workspace, tmp_path)
    assert exact is None
    assert "replay APPROXIMATE" in caplog.text
    assert (replayed["model_sha256"] == logged["model_sha256"]).all()


def test_replay_of_a_log_from_before_served_by_still_replays(
    workspace: dict, tmp_path: Path
) -> None:
    """Logs of 2026-10-13..16 have no served_by (it came with the last resort on 10-17):
    the approximate replay promised for old logs must not raise KeyError."""
    logged = _run(workspace)
    old = logged.drop(columns=["inputs_sha256", "code_sha", "served_by"])
    old.to_parquet(forecast_daily.forecast_path(DAY, workspace["out"]))
    replayed, exact = _replay(workspace, tmp_path)
    assert exact is None
    assert (replayed["model_sha256"] == logged["model_sha256"]).all()


def test_replay_refuses_a_snapshot_that_is_not_the_logged_one(
    workspace: dict, tmp_path: Path
) -> None:
    import replay_inputs as ri

    _run(workspace)
    snap = next((workspace["out"] / "inputs").glob("2026-*_ne.parquet"))
    blob = snap.read_bytes()
    snap.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ri.SnapshotError, match="missing or altered"):
        _replay(workspace, tmp_path)


def test_replay_never_writes_into_the_prospective_log(workspace: dict) -> None:
    _run(workspace)
    with pytest.raises(SystemExit, match="prospective log"):
        forecast_daily.replay(
            DAY,
            workspace["out"],
            log_dir=workspace["out"],
            models_dir=workspace["models"],
        )


def test_an_orphan_snapshot_with_other_inputs_blocks_the_emission(
    workspace: dict,
) -> None:
    import replay_inputs as ri

    inputs_dir = workspace["out"] / "inputs"
    inputs_dir.mkdir(parents=True)
    ri.snapshot_path(inputs_dir, DAY, "ne").write_bytes(b"left by a dead run")
    with pytest.raises(ri.SnapshotError, match="already exists with other inputs"):
        _run(workspace)
    assert not list(workspace["out"].glob("D+1_*.parquet"))


# --------------------------------------------------------------------------- #
# Last resort: the issue always goes out, flagged, and the replay reproduces it
# --------------------------------------------------------------------------- #

NUMBERS = ["q10", "q50", "q90", "raw_q10", "raw_q90", "persistence", "clearsky_ghi"]


@pytest.fixture()
def alerts(monkeypatch: pytest.MonkeyPatch) -> list:
    """Alert channels stubbed: every ``notify.send`` lands in the list."""
    import notify

    sent: list = []
    monkeypatch.setattr(
        notify,
        "send",
        lambda title, body, html=None: sent.append((title, body)) or ["x"],
    )
    return sent


def _everything_fails(ws: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """ONS download, GFS, ONI all down and the artifacts gone: only the local ONS
    store (git-tracked state) is left."""

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise ConnectionError("down")

    monkeypatch.setattr(forecast_daily, "refresh_ons_store", boom)
    monkeypatch.setattr(forecast_daily, "live_nwp_for_issue", boom)
    monkeypatch.setattr(forecast_daily, "fetch_oni", boom)
    for tech in ("sol", "eol"):
        (ws["models"] / f"{tech}.json.gz").unlink()


def test_all_sources_failing_still_issues_by_the_climatology_with_an_alert(
    workspace: dict, monkeypatch: pytest.MonkeyPatch, alerts: list
) -> None:
    normal = _run(workspace, last_resort=True)  # healthy day, for the schema
    shutil.rmtree(workspace["out"])
    _everything_fails(workspace, monkeypatch)
    out = _run(workspace, last_resort=True)
    assert len(out) == 48
    assert (out["served_by"] == "climatology").all()
    assert (out["model_sha256"] == "climatology").all()
    assert out[["q10", "q50", "q90"]].notna().all().all()
    assert (out["q10"] <= out["q50"]).all() and (out["q50"] <= out["q90"]).all()
    assert list(out.columns) == list(normal.columns)  # same schema, same dtypes
    assert out.dtypes.equals(normal.dtypes)
    pd.testing.assert_series_equal(
        out["target_time"],
        pd.concat([normal["target_time"]] * 1, ignore_index=True),
        check_names=False,
    )
    assert (workspace["out"] / f"D+1_{DAY:%Y-%m-%d}.parquet").exists()
    ((title, body),) = alerts
    assert "último recurso" in title and "climatologia" in body
    assert "sol" in body and "eol" in body


def test_without_the_last_slot_the_same_failure_raises_and_writes_nothing(
    workspace: dict, monkeypatch: pytest.MonkeyPatch, alerts: list
) -> None:
    _everything_fails(workspace, monkeypatch)
    with pytest.raises(ConnectionError):
        _run(workspace)
    assert not list(workspace["out"].glob("D+1_*.parquet"))
    assert not alerts


def test_only_the_failed_tech_falls_to_the_climatology(
    workspace: dict, alerts: list
) -> None:
    (workspace["models"] / "eol.json.gz").unlink()
    out = _run(workspace, last_resort=True)
    assert set(out[out["tech"] == "sol"]["served_by"]) == {"primary"}
    assert set(out[out["tech"] == "eol"]["served_by"]) == {"climatology"}
    assert len(alerts) == 1 and "eol" in alerts[0][1]


def test_a_partial_ons_day_in_the_last_slot_goes_out_by_the_climatology(
    workspace: dict, ons_offline: dict, alerts: list
) -> None:
    partial = _partial_day_before(workspace["store"])
    partial.to_parquet(workspace["store_path"])
    ons_offline["urls"] = ["https://x/GERACAO_USINA-2_2026_01.csv"]
    ons_offline["records"] = _as_records(partial)  # still partial at 18:00
    out = _run(workspace, last_resort=True)
    # Neither tech is forecast from the partial file: both by the climatology.
    assert set(out["served_by"]) == {"climatology"}
    assert len(alerts) == 1 and "implausible" in alerts[0][1]


def test_the_last_slot_changes_nothing_when_everything_works(
    workspace: dict, tmp_path: Path, alerts: list
) -> None:
    plain = _run(workspace)
    shutil.rmtree(workspace["out"])
    with_slot = _run(workspace, last_resort=True)
    pd.testing.assert_frame_equal(
        plain.drop(columns="issued_at"),
        with_slot.drop(columns="issued_at"),
        check_exact=True,
    )
    assert set(with_slot["served_by"]) == {"primary"}
    assert not alerts


def test_replay_reproduces_the_last_resort_bit_for_bit_offline(
    workspace: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alerts: list
) -> None:
    _everything_fails(workspace, monkeypatch)
    logged = _run(workspace, last_resort=True)
    _revise_store(workspace)
    _forbid_network(monkeypatch)
    replayed, exact = _replay(workspace, tmp_path)
    assert exact is True
    pd.testing.assert_frame_equal(replayed, logged, check_exact=True)


def test_last_resort_uses_only_the_last_year_of_the_same_hour_and_nearby_months() -> (
    None
):
    cutoff = pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ)
    idx = pd.date_range(cutoff - pd.Timedelta(days=800), cutoff, freq="1h")
    gen = pd.Series(1000.0, index=idx)  # an old, larger fleet is out of the window
    gen[idx <= cutoff - pd.Timedelta(days=365)] = 9999.0
    gen[(idx.hour == 12) & (idx.month == 7)] = 7.0  # July is not a neighbour of Jan
    target = pd.date_range("2026-01-10", periods=24, freq="1h", tz=FORTALEZA_TZ)
    q = operational_d1.last_resort_quantiles(gen, target, cutoff)
    assert (q.to_numpy() == 1000.0).all()
    with pytest.raises(RuntimeError, match="no ONS history"):
        operational_d1.last_resort_quantiles(gen.iloc[:0], target, cutoff)


def test_last_resort_is_allowed_only_in_the_last_slot() -> None:
    brt = lambda h: pd.Timestamp(f"2026-10-18 {h}:15", tz=FORTALEZA_TZ)  # noqa: E731
    assert not operational_d1.last_resort_allowed(brt(17))
    assert operational_d1.last_resort_allowed(brt(18))


# --- regime_flag ---------------------------------------------------------------


def _reference(*, shift: float) -> dict:
    """A reference whose bins sit ``shift`` away from the test NWP (uniform 0..10)."""
    from evaluation import input_monitor as im

    edges = [(k + 1) * 10 / im.N_BINS + shift for k in range(im.N_BINS - 1)]
    ref = {"edges": edges, "p": [1 / im.N_BINS] * im.N_BINS, "n": 1000}
    refs = {
        f"{loc.location_id}|{variable}|{month}": ref
        for loc in NE_LOCATIONS
        for variable in NWP_VARIABLES
        for month in range(1, 13)
    }
    return {"refs": refs, "n_bins": im.N_BINS, "built_through": "2026-01-01"}


def _use_reference(monkeypatch, tmp_path: Path, reference: dict | None) -> None:  # noqa: ANN001
    path = tmp_path / "ref.json"
    if reference is not None:
        path.write_text(json.dumps(reference))
    monkeypatch.setattr(forecast_daily, "REGIME_REFERENCE", path)


def test_regime_flag_is_written_and_changes_no_number(
    workspace: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_reference(monkeypatch, tmp_path, None)
    plain = _run(workspace)
    assert set(plain["regime_flag"]) == {"sem_referencia"}
    shutil.rmtree(workspace["out"])
    _use_reference(monkeypatch, tmp_path, _reference(shift=100.0))  # far outside
    flagged = _run(workspace)
    assert flagged[flagged["tech"] == "sol"]["regime_flag"].iloc[0].startswith("psi:")
    assert flagged["regime_flag"].str.startswith("psi:").all()
    pd.testing.assert_frame_equal(
        plain.drop(columns=["issued_at", "regime_flag"]),
        flagged.drop(columns=["issued_at", "regime_flag"]),
        check_exact=True,
    )


def test_regime_flag_ok_inside_the_support_and_replay_keeps_it(
    workspace: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_reference(monkeypatch, tmp_path, _reference(shift=0.0))
    logged = _run(workspace)
    assert set(logged["regime_flag"]) == {"ok"}
    _use_reference(monkeypatch, tmp_path, _reference(shift=100.0))  # file moved since
    replayed, exact = _replay(workspace, tmp_path)
    assert exact is True
    pd.testing.assert_frame_equal(replayed, logged, check_exact=True)
