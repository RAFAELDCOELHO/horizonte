"""The monthly fits of the morning backtest and refit run in spawn workers; what comes
out must be the serial loop's, bit for bit (same frames, same cache, same artifacts)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import operational_d1
import pandas as pd
import plants_morning as pm
import pytest

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.plants import Plant
from models.d1 import D1QuantileModel

FEATS = ["f1", "f2"]
PLANT = Plant(
    id="eol_p", name="eol_p", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=86.1, ons_names=["EOL_P"],
)  # fmt: skip


def _frame(last: str = "2024-12-20", seed: int = 0) -> pd.DataFrame:
    """Three months of 24 hourly rows per issue day, with a target and a scale."""
    days = pd.date_range("2024-09-01", last, freq="D")
    rng = np.random.default_rng(seed)
    issue = np.repeat(days.to_numpy(), 24)
    hour = np.tile(np.arange(24), len(days))
    target = (
        pd.DatetimeIndex(issue).tz_localize(FORTALEZA_TZ)
        + pd.Timedelta(days=1)
        + pd.to_timedelta(hour, unit="h")
    )
    f1, f2 = rng.normal(size=(2, len(issue)))
    return pd.DataFrame(
        {
            "issue_date": issue,
            "hour": hour,
            "target_time": target,
            "f1": f1,
            "f2": f2,
            "scale": 100.0,
            "y": 50 + 10 * f1 - 5 * f2 + rng.normal(size=len(issue)),
        }
    )


def _settings(root: Path) -> Settings:
    (root / "processed").mkdir(parents=True, exist_ok=True)
    return Settings(data_root=root)


def test_fit_workers_is_capped_by_the_jobs_and_forced_by_the_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MORNING_WORKERS", raising=False)
    assert pm.fit_workers(1) == 1
    assert 1 <= pm.fit_workers(10_000) <= pm.MAX_FIT_WORKERS
    monkeypatch.setenv("MORNING_WORKERS", "3")
    assert pm.fit_workers(10_000) == 3 and pm.fit_workers(2) == 2
    monkeypatch.setenv("MORNING_WORKERS", "1")
    assert pm.fit_workers(10_000) == 1


def test_a_pool_walk_forward_is_the_serial_one_and_writes_the_same_cache(
    tmp_path: Path,
) -> None:
    frame = _frame()
    serial_cfg, pool_cfg = _settings(tmp_path / "s"), _settings(tmp_path / "p")
    serial = operational_d1.cached_walk_forward(
        serial_cfg, "w", frame, FEATS, pm.NWP_TRAIN_START, recompute=False
    )
    with pm.FitPool(2) as pool:
        collect = pm._walk(pool, pool_cfg, "w", frame, FEATS, False)
        got = collect()
    pd.testing.assert_frame_equal(got, serial, check_exact=True)
    name = "operational_d1_preds_w.parquet"
    a = pd.read_parquet(serial_cfg.processed_dir / name)
    b = pd.read_parquet(pool_cfg.processed_dir / name)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert a.attrs == b.attrs and "features_sha" in b.attrs
    # the serial code accepts the pool's cache as its own (no walk-forward recomputed)
    again = operational_d1.cached_walk_forward(
        pool_cfg, "w", frame, FEATS, pm.NWP_TRAIN_START, recompute=False
    )
    pd.testing.assert_frame_equal(again, serial, check_exact=True)


def test_a_valid_cache_starts_no_fit_and_recompute_ignores_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame, cfg = _frame("2024-11-20"), _settings(tmp_path)
    operational_d1.cached_walk_forward(
        cfg, "w", frame, FEATS, pm.NWP_TRAIN_START, recompute=False
    )
    submitted: list[object] = []
    with pm.FitPool(2) as pool:
        monkeypatch.setattr(
            pool, "submit", lambda *a: submitted.append(a) or (lambda: None)
        )
        hit = pm._walk(pool, cfg, "w", frame, FEATS, False)()
        assert not submitted and len(hit) == (frame["issue_date"] >= "2024-10-01").sum()
        pm._walk(pool, cfg, "w", frame, FEATS, True)  # recompute: the jobs start
        assert len(submitted) == 2  # October and November
        pm._walk(pool, cfg, "w", frame, ["f1"], False)  # another feature list
        assert len(submitted) == 4


def test_one_worker_is_the_serial_loop_and_never_pickles_a_frame(
    tmp_path: Path,
) -> None:
    frame, cfg = _frame("2024-11-20"), _settings(tmp_path)
    with pm.FitPool(1) as pool:
        raw = pm._walk(pool, cfg, "w", frame, FEATS, False)()
        assert pool._pool is None
        assert not list(Path(pool._tmp.name).iterdir())
    expected = operational_d1.walk_forward(frame, FEATS, pm.NWP_TRAIN_START)
    pd.testing.assert_frame_equal(raw, expected, check_exact=True)


def test_a_dead_worker_runs_the_job_here_with_the_same_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures.process import BrokenProcessPool

    frame = _frame("2024-11-20")
    with pm.FitPool(2) as pool:
        ref = pool.put(frame, FEATS)

        class Dead:
            def submit(self, *a: object) -> None:
                raise BrokenProcessPool("gone")

            def shutdown(self, **k: object) -> None: ...

        real, pool._pool = pool._pool, Dead()  # type: ignore[assignment]
        real.shutdown()  # type: ignore[union-attr]
        got = pool.submit(pm._month_preds, ref, pd.Timestamp("2024-10-01"))()
    month = frame[frame["issue_date"].dt.month == 10]
    model = pm.fit_month_model(
        frame, FEATS, pm.NWP_TRAIN_START, pd.Timestamp("2024-10-01")
    )
    expected = pd.concat([month, model.predict(month)], axis=1)
    pd.testing.assert_frame_equal(got, expected, check_exact=True)


# --------------------------------------------------------------------------- #
# evaluate: the walks of a plant
# --------------------------------------------------------------------------- #


@pytest.fixture
def walks_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    last = "2024-11-20"
    week, today, tomorrow = (_frame(last, seed=n) for n in (1, 2, 3))
    by_horizon = {"today": today, "tomorrow": tomorrow}
    seed = pd.DataFrame({"issue_date": [], "hour": [], "target_time": [], "q0.5": []})
    monkeypatch.setattr(pm, "load_plant_series", lambda *a, **k: None)
    monkeypatch.setattr(pm, "previous_d1", lambda *a, **k: seed)
    monkeypatch.setattr(pm, "week_extras", lambda *a: ())
    monkeypatch.setattr(pm, "morning_extras", lambda *a: ())
    monkeypatch.setattr(pm, "week_frame", lambda *a, **k: (week, FEATS, 7))
    monkeypatch.setattr(
        pm, "morning_frame", lambda p, g, n, o, h, **k: (by_horizon[h], FEATS, 3)
    )
    return {"frames": {"week": week, **by_horizon}, "root": tmp_path}


def test_the_walks_started_in_a_pool_are_the_serial_ones(walks_env: dict) -> None:
    root = walks_env["root"]
    args = (PLANT, None, None, None)
    serial = pm.start_walks(None, _settings(root / "s"), *args)
    with pm.FitPool(2) as pool:
        pooled = pm.start_walks(pool, _settings(root / "p"), *args)
        assert pooled.eve_d1 is not None
        pd.testing.assert_frame_equal(pooled.week(), serial.week(), check_exact=True)
        for horizon in pm.HORIZONS:
            raw, dropped = pooled.morning[horizon]
            want, want_dropped = serial.morning[horizon]
            assert dropped == want_dropped == 3
            pd.testing.assert_frame_equal(raw(), want(), check_exact=True)
    # the three caches carry the names plants_week and the morning always used
    names = sorted(p.name for p in (root / "p" / "processed").iterdir())
    assert names == [
        f"operational_d1_preds_plant_{PLANT.id}_{tag}.parquet"
        for tag in ("morning_today", "morning_tomorrow", "week_d2")
    ]


# --------------------------------------------------------------------------- #
# refit
# --------------------------------------------------------------------------- #


def _strip(o: object) -> object:
    """A decision without the shas of artifacts (they embed the time they were made)."""
    if isinstance(o, dict):
        return {
            k: _strip(v) for k, v in o.items() if k not in {"active_sha256", "sha256"}
        }
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _artifact(path: Path) -> dict:
    payload = json.loads(gzip.decompress(path.read_bytes()))
    for key in ("created_at", "git_sha"):
        payload["meta"].pop(key, None)
    payload["meta"].pop("promotion", None)  # compared on its own below
    return payload


def _refit_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    frames = {"today": _frame("2024-12-20", 4), "tomorrow": _frame("2024-12-20", 5)}
    monkeypatch.setattr(pm, "d1_nwp", lambda s, p: None)
    monkeypatch.setattr(pm, "d1_nwp_extra", lambda s, p, m: {})
    monkeypatch.setattr(pm, "fetch_oni", lambda **k: None)
    monkeypatch.setattr(pm, "load_plant_series", lambda p: None)
    monkeypatch.setattr(pm, "morning_extras", lambda *a: ())
    monkeypatch.setattr(
        pm, "morning_frame", lambda p, g, n, o, h, **k: (frames[h], FEATS, 0)
    )
    monkeypatch.setattr(pm, "seed_path", lambda *a: tmp_path / "no_seed.parquet")


def test_a_refit_in_a_pool_writes_the_serial_artifacts_and_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refit_env(monkeypatch, tmp_path)
    decisions: dict[str, list[dict]] = {}
    for workers in ("1", "2"):
        monkeypatch.setenv("MORNING_WORKERS", workers)
        models, archive = tmp_path / f"m{workers}", tmp_path / f"a{workers}"
        # Nov trains through Oct 31, Dec through Nov 30: the second refit has an
        # active artifact to judge against, so its gate trains a shadow
        for month in ("2024-11-01", "2024-12-01"):
            pm.stage_refit(
                None, [PLANT], month=pd.Timestamp(month),
                models_dir=models, archive_dir=archive,
            )  # fmt: skip
        decisions[workers] = [
            json.loads(
                gzip.decompress(pm.model_path(PLANT.id, h, models).read_bytes())
            )["meta"]["promotion"]
            for h in pm.HORIZONS
        ]
    for horizon in pm.HORIZONS:
        a = _artifact(pm.model_path(PLANT.id, horizon, tmp_path / "m1"))
        b = _artifact(pm.model_path(PLANT.id, horizon, tmp_path / "m2"))
        assert a == b and a["boosters"]
    assert _strip(decisions["1"]) == _strip(decisions["2"])
    assert decisions["1"][0]["evaluated"]  # the shadow fit was in the decision


def test_the_shadow_is_started_for_the_actives_cutoff_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _frame()
    active = D1QuantileModel(FEATS, params={"n_estimators": 5}).fit(frame)
    path = tmp_path / "a.json.gz"
    active.save(path, meta={"trained_through": "2024-10-31 23:00:00-03:00"})
    started: list[tuple] = []

    class Pool:
        workers = 2

        def submit(self, fn: object, *args: object) -> str:
            started.append(args)
            return "job"

    month = pd.Timestamp("2024-12-01")
    got = pm._start_shadow(Pool(), "ref", path, month)  # type: ignore[arg-type]
    day = pd.Timestamp("2024-10-31 23:00:00-03:00") + pd.Timedelta(hours=1)
    assert got == {day: "job"} and started == [("ref", day)]
    # nothing to compare: first artifact, or an active trained through the same cutoff
    assert pm._start_shadow(Pool(), "ref", tmp_path / "none.json.gz", month) == {}  # type: ignore[arg-type]
    assert pm._start_shadow(Pool(), "ref", path, pd.Timestamp("2024-11-01")) == {}  # type: ignore[arg-type]
    pool = Pool()
    pool.workers = 1  # the serial loop fits the shadow when the gate asks
    assert pm._start_shadow(pool, "ref", path, month) == {}  # type: ignore[arg-type]
