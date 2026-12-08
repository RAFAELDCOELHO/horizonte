"""scripts/forecast_night.py: the night update (H68), on a synthetic tree.

Write-once, exact replay, nothing invented (no ONS file, rewritten file, day before the
start, after the deadline), the 13:00 logs untouched, patamares aligned."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import archive_ons_forecast as ao
import forecast_night as fn
import numpy as np
import pandas as pd
import pytest
import replay_inputs as ri

TZ = "America/Fortaleza"
DAY = pd.Timestamp("2026-10-20")
NOW = pd.Timestamp("2026-10-20T23:30:00+00:00")  # 20:30 BRT
LAST_MODIFIED = "Tue, 20 Oct 2026 22:10:00 GMT"  # 19:10 BRT
CAP = 100.0
SPECS = [
    fn.SeriesSpec("cacimbas", "eol", 86.1, frozenset({"PL"}), "cacimbas"),
    fn.SeriesSpec("ne_eol", "eol", CAP, frozenset({"NX", "NY"})),
]


def _toml(
    root: Path,
    w_cacimbas=(1.0, 0.0, 0.0),
    w_ne=(0.0, 1.0, 0.0),
    start="2026-10-20",
    stop: str | None = None,
) -> None:
    lines = ["[emission]", f'start = "{start}"']
    lines += [f'stop = "{stop}"'] if stop else []
    lines += ["", "[family]", 'members = ["ne_eol"]']
    for sid, w in (("cacimbas", w_cacimbas), ("ne_eol", w_ne)):
        lines += ["", f"[weights.{sid}]"] + [f"b{b} = {list(w)}" for b in range(4)]
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config/night_blend.toml").write_text("\n".join(lines) + "\n")
    (root / "config/ons_ne_mapping.csv").write_text(
        "pdp,exib,sub,tip,method\nNX,x,NE,eol,f\n"
    )


def _p_rows(day: pd.Timestamp, base: float, **extra) -> pd.DataFrame:
    hour = np.arange(24)
    out = pd.DataFrame(
        {
            "issue_date": day,
            "issued_at": pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=16),
            "hour": hour,
            "target_time": (
                day + pd.Timedelta(days=1) + pd.to_timedelta(hour, "h")
            ).tz_localize(TZ),
            "q10": base - 5,
            "q50": base,
            "q90": base + 5,
            "raw_q10": base - 6,
            "raw_q90": base + 6,
        }
    )
    for k, v in extra.items():
        out[k] = v
    return out


def _seed(sid: str, days: int = 93) -> pd.DataFrame:
    # ends 2026-10-10: obs_cutoff() caches by day, and a cached midnight of another
    # resolution would leak into the replay tests of the real 10-17 / 10-18 logs
    issue = pd.date_range("2026-07-10", periods=days)
    f = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    f["target_time"] = (
        f["issue_date"] + pd.Timedelta(days=1) + pd.to_timedelta(f["hour"], "h")
    ).dt.tz_localize(TZ)
    f["q0.5"] = 50.0 + 5 * np.sin(f["hour"] / 4)
    f["q0.1"], f["q0.9"] = f["q0.5"] - 10, f["q0.5"] + 10
    return f


def _gen(seed: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(1)
    return pd.Series(
        seed["q0.5"].to_numpy() + rng.normal(0, 2, len(seed)),
        index=pd.DatetimeIndex(seed["target_time"]),
    )


def _ons(
    root: Path, *, modified: str = LAST_MODIFIED, day: date = date(2026, 10, 21)
) -> Path:
    cols = {"cod_usinapdp": ["PL", "NX", "NY", "ZZ"]}
    for k in range(1, 49):
        cols[f"prev_{k:02d}"] = [float(k), float(k), 2.0 * k, 1.0]
        cols[f"prog_{k:02d}"] = [k + 1.0, 10.0, 20.0, 1.0]
    wide = pd.DataFrame(cols)
    meta = {
        "source": "x",
        "last_modified": modified,
        "etag": "e",
        "sha256": "ab" * 32,
        "bytes": "1",
        "fetched_utc": "2026-10-20T23:00:00+00:00",
    }
    path = root / "data/ons_forecast" / f"{day.isoformat()}.csv.xz"
    path.parent.mkdir(parents=True, exist_ok=True)
    assert ao.write_day(path, wide, meta)
    return path


@pytest.fixture
def tree(tmp_path: Path) -> dict:
    root = tmp_path
    _toml(root)
    gens, seeds = {}, {}
    for spec in SPECS:
        seeds[spec.id] = _seed(spec.id)
        gens[spec.id] = _gen(seeds[spec.id])
        d = root / "data/operational/night"
        d.mkdir(parents=True, exist_ok=True)
        seeds[spec.id].to_parquet(d / f"seed_{spec.id}.parquet")
    fc = root / "data/forecasts"
    (fc / "plants").mkdir(parents=True)
    _p_rows(DAY, 50.0, tech="eol").to_parquet(fc / f"D+1_{DAY:%Y-%m-%d}.parquet")
    _p_rows(DAY, 40.0, plant_id="cacimbas", tech="eol", capacity_mw=86.1).to_parquet(
        fc / "plants" / f"D+1_{DAY:%Y-%m-%d}.parquet"
    )
    _ons(root)
    return {"root": root, "gens": gens}


def _emit(tree: dict, **kw):
    return fn.emit(
        DAY, tree["root"], now=kw.pop("now", NOW), specs=SPECS, gens=tree["gens"], **kw
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_emits_the_log_write_once_and_aligns_the_patamares(tree: dict) -> None:
    root = tree["root"]
    assert _emit(tree) == "written"
    path = root / "data/forecasts/night" / f"D+1_{DAY:%Y-%m-%d}.parquet"
    log = pd.read_parquet(path)
    assert set(log["series"]) == {"cacimbas", "ne_eol"} and len(log) == 48
    ne = log[log["series"] == "ne_eol"].reset_index(drop=True)
    # NE: O = sum of the mapped points (NX, NY); hour 0 = mean(patamar 1, 2)
    assert ne["o_mw"].iloc[0] == pytest.approx(3 * 1.5) and ne["o_mw"].iloc[
        23
    ] == pytest.approx(3 * 47.5)
    assert ne["g_mw"].iloc[0] == pytest.approx(30.0)
    assert ne["q50"].iloc[0] == pytest.approx(min(ne["o_mw"].iloc[0], CAP))
    assert ne["q50"].iloc[23] == CAP  # clipped to the capacity
    ca = log[log["series"] == "cacimbas"]
    assert (
        ca["o_mw"].iloc[0] == pytest.approx(1.5) and (ca["q50"] == ca["p_q50"]).all()
    )  # P only
    # provenance
    assert (log["ons_sha256"] == "ab" * 32).all() and (
        log["ons_last_modified"] == LAST_MODIFIED
    ).all()
    assert (log["issued_at"] == NOW).all() and np.isfinite(
        log[["q10", "q50", "q90"]].to_numpy()
    ).all()
    assert (log["q10"] <= log["q50"]).all() and (log["q50"] <= log["q90"]).all()
    before = path.read_bytes()
    assert _emit(tree, now=NOW + pd.Timedelta(minutes=5)) == "exists"  # write-once
    assert path.read_bytes() == before


def test_replay_reproduces_the_log_exactly(tree: dict) -> None:
    assert _emit(tree) == "written"
    gap = fn.replay(DAY, tree["root"], specs=SPECS)
    assert gap == 0.0


def _obs_path(root: Path, log: pd.DataFrame) -> Path:
    (sha,) = set(log["obs_sha256"])
    return root / "data/forecasts/inputs/night" / f"{sha}.parquet"


def test_the_log_names_the_observations_snapshot_and_it_matches(tree: dict) -> None:
    root = tree["root"]
    assert _emit(tree) == "written"
    log = pd.read_parquet(root / "data/forecasts/night" / f"D+1_{DAY:%Y-%m-%d}.parquet")
    path = _obs_path(root, log)  # one sha for the whole log, the file is named by it
    snap = pd.read_parquet(path)
    assert ri.table_sha256(snap) == log["obs_sha256"].iloc[0]
    assert set(snap["series"]) == {"cacimbas", "ne_eol"} and snap["y"].notna().all()
    before = path.read_bytes()
    assert _emit(tree, now=NOW + pd.Timedelta(minutes=5)) == "exists"
    assert path.read_bytes() == before  # write-once


def test_replay_uses_the_snapshot_not_the_live_observations(
    tree: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tree["root"]
    assert _emit(tree) == "written"
    out = root / "data/forecasts/night"
    log = pd.read_parquet(out / f"D+1_{DAY:%Y-%m-%d}.parquet")
    revised = {k: v + 100.0 for k, v in tree["gens"].items()}  # revised store
    other, _ = fn.build_rows(DAY, root, out, NOW, specs=SPECS, gens=revised)
    assert (other["q90"] != log["q90"]).any()  # the test is sensitive to the history

    def live(*_a, **_k):
        raise AssertionError("replay read the live observations")

    monkeypatch.setattr(fn, "realized", live)
    assert fn.replay(DAY, root, specs=SPECS) == 0.0


def test_replay_fails_on_a_tampered_or_missing_snapshot(tree: dict) -> None:
    root = tree["root"]
    assert _emit(tree) == "written"
    log = pd.read_parquet(root / "data/forecasts/night" / f"D+1_{DAY:%Y-%m-%d}.parquet")
    path = _obs_path(root, log)
    good = path.read_bytes()
    snap = pd.read_parquet(path)
    snap.loc[0, "y"] += 1.0
    path.unlink()
    snap.to_parquet(path)
    with pytest.raises(ri.SnapshotError, match="obs_sha256"):
        fn.replay(DAY, root, specs=SPECS)
    assert fn.main(["--date", "2026-10-20", "--root", str(root), "--replay"]) == 1
    path.unlink()
    with pytest.raises(ri.SnapshotError, match="missing"):
        fn.replay(DAY, root, specs=SPECS)
    path.write_bytes(good)
    assert fn.replay(DAY, root, specs=SPECS) == 0.0


def test_the_next_day_calibrates_on_the_earlier_night_log(tree: dict) -> None:
    assert _emit(tree) == "written"
    out = tree["root"] / "data/forecasts/night"
    hist = fn.own_history(out, SPECS[1], DAY + pd.Timedelta(days=1))
    assert len(hist) == 24 and list(hist.columns) == fn.SEED_COLUMNS
    assert fn.own_history(out, SPECS[1], DAY).empty  # not its own day, not later ones


def test_no_ons_file_writes_nothing(tree: dict) -> None:
    (tree["root"] / "data/ons_forecast/2026-10-21.csv.xz").unlink()
    assert _emit(tree) == "ons_missing"
    assert not (tree["root"] / "data/forecasts/night").exists()


def test_a_rewritten_ons_file_is_not_used(tree: dict) -> None:
    root = tree["root"]
    (root / "data/ons_forecast/2026-10-21.csv.xz").unlink()
    _ons(root, modified="Tue, 20 Oct 2026 23:50:00 GMT")  # after the issue clock
    assert _emit(tree) == "ons_invalid"
    assert not (root / "data/forecasts/night").exists()


def test_a_day_before_the_start_writes_nothing(tree: dict) -> None:
    _toml(tree["root"], start="2026-10-21")
    assert _emit(tree) == "before_start"
    assert not (tree["root"] / "data/forecasts/night").exists()


def test_from_the_stop_on_nothing_is_written_and_the_exit_is_0(
    tree: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    # H68 abandon rule 1 (docs/results/ons_night_blend.md): the re-issue stops whole,
    # the logs stay; a day before the stop still issues.
    _toml(tree["root"], stop=f"{DAY:%Y-%m-%d}")
    assert _emit(tree) == "stopped"
    assert _emit(tree, start=date(2000, 1, 1)) == "stopped"  # --ignore-start too
    assert not (tree["root"] / "data/forecasts/night").exists()
    _toml(tree["root"], stop=f"{DAY + pd.Timedelta(days=1):%Y-%m-%d}")
    assert _emit(tree) == "written"
    monkeypatch.setattr(fn, "emit", lambda *a, **k: "stopped")
    assert fn.main(["--date", f"{DAY:%Y-%m-%d}"]) == 0  # no failure, no alert


def test_after_23h_brt_the_day_has_no_night_update(tree: dict) -> None:
    assert (
        _emit(tree, now=pd.Timestamp("2026-10-21T02:30:00+00:00")) == "late"
    )  # 23:30 BRT
    assert not (tree["root"] / "data/forecasts/night").exists()


def test_the_13h_logs_and_the_manifest_stay_byte_identical(tree: dict) -> None:
    root = tree["root"]
    manifest = root / "data/forecasts/MANIFEST.sha256"
    manifest.write_text("untouched\n")
    paths = [
        root / f"data/forecasts/D+1_{DAY:%Y-%m-%d}.parquet",
        root / f"data/forecasts/plants/D+1_{DAY:%Y-%m-%d}.parquet",
        manifest,
    ]
    before = [_sha(p) for p in paths]
    assert _emit(tree) == "written"
    assert fn.replay(DAY, root, specs=SPECS) == 0.0
    assert [_sha(p) for p in paths] == before
    log = pd.read_parquet(root / "data/forecasts/night" / f"D+1_{DAY:%Y-%m-%d}.parquet")
    assert set(log["p_log_sha256"]) == {
        before[0],
        before[1],
    }  # each series names the log it read


def test_a_series_without_its_13h_rows_is_skipped_not_invented(tree: dict) -> None:
    (tree["root"] / f"data/forecasts/plants/D+1_{DAY:%Y-%m-%d}.parquet").unlink()
    assert _emit(tree) == "written"
    log = pd.read_parquet(
        tree["root"] / "data/forecasts/night" / f"D+1_{DAY:%Y-%m-%d}.parquet"
    )
    assert set(log["series"]) == {"ne_eol"}


def test_an_hour_the_ons_lacks_skips_the_series(tree: dict) -> None:
    root = tree["root"]
    path = root / "data/ons_forecast/2026-10-21.csv.xz"
    meta, wide = ao.read_day(path)
    wide.loc[wide["cod_usinapdp"] == "PL", "prev_02"] = np.nan
    path.unlink()
    assert ao.write_day(path, wide, meta)
    assert _emit(tree) == "written"
    log = pd.read_parquet(root / "data/forecasts/night" / f"D+1_{DAY:%Y-%m-%d}.parquet")
    assert set(log["series"]) == {
        "ne_eol"
    }  # Cacimbas lacks hour 0, so it has no row at all


def test_nothing_to_issue_writes_no_file(tree: dict) -> None:
    for p in ("D+1_", "plants/D+1_"):
        (tree["root"] / f"data/forecasts/{p}{DAY:%Y-%m-%d}.parquet").unlink()
    assert _emit(tree) == "no_series"
    assert not (tree["root"] / "data/forecasts/night").exists()


def test_the_issue_day_is_today_from_noon_brt_and_yesterday_before() -> None:
    assert fn.target_day(pd.Timestamp("2026-10-20T23:30:00+00:00")) == pd.Timestamp(
        "2026-10-20"
    )
    assert fn.target_day(pd.Timestamp("2026-10-21T01:30:00+00:00")) == pd.Timestamp(
        "2026-10-20"
    )  # 22:30 BRT
    assert fn.target_day(pd.Timestamp("2026-10-21T05:00:00+00:00")) == pd.Timestamp(
        "2026-10-20"
    )  # 02:00 BRT


def test_exit_codes(tree: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tree["root"]
    monkeypatch.setattr(fn, "series_specs", lambda _r: SPECS)
    monkeypatch.setattr(fn, "realized", lambda _s, _r: tree["gens"])
    args = ["--date", "2026-10-20", "--root", str(root), "--now", NOW.isoformat()]
    assert fn.main(args) == 0  # written
    assert fn.main(args) == 0  # exists
    assert fn.main([*args, "--replay"]) == 0
    (root / "data/ons_forecast/2026-10-21.csv.xz").unlink()
    (root / f"data/forecasts/night/D+1_{DAY:%Y-%m-%d}.parquet").unlink()
    assert fn.main(args) == 1  # the ONS file is missing: the workflow must alert


def _seed_path(root: Path, log: pd.DataFrame, sid: str) -> Path:
    (sha,) = set(log.loc[log["series"] == sid, "seed_sha256"])
    return root / "data/forecasts/inputs/night" / f"seed_{sha}.parquet"


def test_the_log_names_each_seed_snapshot_and_it_matches(tree: dict) -> None:
    root = tree["root"]
    assert _emit(tree) == "written"
    log = pd.read_parquet(root / "data/forecasts/night" / f"D+1_{DAY:%Y-%m-%d}.parquet")
    for sid in ("cacimbas", "ne_eol"):
        disk = pd.read_parquet(root / f"data/operational/night/seed_{sid}.parquet")
        path = _seed_path(root, log, sid)  # one sha per series
        assert ri.table_sha256(pd.read_parquet(path)) == ri.table_sha256(disk)
    before = _seed_path(root, log, "ne_eol").read_bytes()
    assert _emit(tree, now=NOW + pd.Timedelta(minutes=5)) == "exists"
    assert _seed_path(root, log, "ne_eol").read_bytes() == before  # write-once


def test_replay_uses_the_seed_snapshot_not_the_seed_on_disk(tree: dict) -> None:
    root = tree["root"]
    assert _emit(tree) == "written"
    out = root / "data/forecasts/night"
    log = pd.read_parquet(out / f"D+1_{DAY:%Y-%m-%d}.parquet")
    for sid in ("cacimbas", "ne_eol"):  # a refit rewrites the seeds
        path = root / f"data/operational/night/seed_{sid}.parquet"
        seed = pd.read_parquet(path)
        seed["q0.5"] += 30.0
        seed.to_parquet(path)
    other, _ = fn.build_rows(DAY, root, out, NOW, specs=SPECS, gens=tree["gens"])
    assert (other["q90"] != log["q90"]).any()  # the test is sensitive to the seed
    assert fn.replay(DAY, root, specs=SPECS) == 0.0


def test_replay_fails_on_a_tampered_or_missing_seed_snapshot(tree: dict) -> None:
    root = tree["root"]
    assert _emit(tree) == "written"
    log = pd.read_parquet(root / "data/forecasts/night" / f"D+1_{DAY:%Y-%m-%d}.parquet")
    path = _seed_path(root, log, "cacimbas")
    good = path.read_bytes()
    snap = pd.read_parquet(path)
    snap.loc[0, "q0.5"] += 1.0
    path.unlink()
    snap.to_parquet(path)
    with pytest.raises(ri.SnapshotError, match="seed_sha256"):
        fn.replay(DAY, root, specs=SPECS)
    assert fn.main(["--date", "2026-10-20", "--root", str(root), "--replay"]) == 1
    path.unlink()
    with pytest.raises(ri.SnapshotError, match="missing"):
        fn.replay(DAY, root, specs=SPECS)
    path.write_bytes(good)
    assert fn.replay(DAY, root, specs=SPECS) == 0.0
