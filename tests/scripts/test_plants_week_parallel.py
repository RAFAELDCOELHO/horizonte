"""The week's walk-forward and refit run in spawn workers; the numbers must equal the
in-process run (bit for bit), and the refit must find the gate's shadow fits ready."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plants_week
import pytest

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.plants import Plant
from data.sources.open_meteo import NWP_VARIABLES, WEEK_VERSIONS, nwp_column

PLANT = Plant(
    id="eol_y", name="eol_y", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=86.1, ons_names=["EOL_Y"],
)  # fmt: skip
DAY = pd.Timestamp("2025-01-10")
HOURS = pd.date_range(
    pd.Timestamp("2024-08-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2025-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)  # months of history before the first walk-forward month (2024-10)


def _gen() -> pd.Series:
    noise = np.random.default_rng(0).uniform(0.4, 0.6, len(HOURS))
    return pd.Series(PLANT.capacity_mw * noise, index=HOURS)


def _nwp() -> pd.DataFrame:
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=9), freq="1h"
    )
    frame = pd.DataFrame({"timestamp": valid, "location_id": PLANT.id})
    rng = np.random.default_rng(1)
    for variable in NWP_VARIABLES:
        for version in WEEK_VERSIONS:
            frame[nwp_column(variable, version)] = rng.uniform(0, 10, len(valid))
    return frame


def _oni() -> pd.Series:
    months = pd.date_range("2023-01-31", "2025-01-31", freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


# ---------------------------------------------------------------------------- #
# the pool
# ---------------------------------------------------------------------------- #


def test_workers_return_the_results_in_task_order(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PLANTS_WEEK_WORKERS", "2")
    assert plants_week._run_tasks(pow, [(2, 3), (3, 2), (2, 10)]) == [8, 9, 1024]


def test_a_task_error_propagates_and_is_not_retried_in_series(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("PLANTS_WEEK_WORKERS", "2")
    with pytest.raises(ValueError, match="invalid literal"):
        plants_week._run_tasks(int, [("x",), ("1",)])


def test_a_pool_that_cannot_start_falls_back_to_the_loop(
    monkeypatch: pytest.MonkeyPatch,
):
    def broken(*a: object, **k: object) -> None:
        raise OSError("no processes here")

    monkeypatch.setenv("PLANTS_WEEK_WORKERS", "2")
    monkeypatch.setattr(plants_week, "ProcessPoolExecutor", broken)
    assert plants_week._run_tasks(pow, [(2, 3), (3, 2)]) == [8, 9]


def test_one_worker_or_one_task_stays_in_process(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PLANTS_WEEK_WORKERS", "8")
    assert plants_week._workers(1) == 1
    monkeypatch.setenv("PLANTS_WEEK_WORKERS", "1")
    assert plants_week._workers(10) == 1


def test_the_pool_is_capped_at_four_workers(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PLANTS_WEEK_WORKERS", raising=False)
    monkeypatch.setattr(plants_week.os, "cpu_count", lambda: 12)
    assert plants_week._workers(40) == plants_week.MAX_WORKERS == 4
    assert plants_week._workers(3) == 3


# ---------------------------------------------------------------------------- #
# evaluate: walk-forward
# ---------------------------------------------------------------------------- #


def test_walk_forwards_in_workers_equal_the_in_process_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache = tmp_path / "cache"
    cache.mkdir()
    (tmp_path / "data" / "processed").mkdir(parents=True)
    _gen().rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / f"{PLANT.id}.parquet", index=False
    )
    settings = Settings(_env_file=None, data_root=tmp_path / "data")
    monkeypatch.setattr(plants_week, "LEADS", range(2, 4))
    got = {}
    for workers in ("1", "2"):
        monkeypatch.setenv("PLANTS_WEEK_WORKERS", workers)
        got[workers] = plants_week.walk_forwards(
            settings, [PLANT], _nwp(), _oni(), {}, recompute=True, cache_dir=cache
        )
    assert set(got["1"]) == set(got["2"]) == {(PLANT.id, 2), (PLANT.id, 3)}
    for key, (frame, raw, dropped) in got["1"].items():
        frame2, raw2, dropped2 = got["2"][key]
        assert dropped == dropped2
        pd.testing.assert_frame_equal(frame, frame2, check_exact=True)
        pd.testing.assert_frame_equal(raw, raw2, check_exact=True)
        assert {"q0.1", "q0.5", "q0.9"} <= set(raw.columns) and len(raw) > 0


# ---------------------------------------------------------------------------- #
# refit: frames, fits and shadow fits in workers, artifacts written in order
# ---------------------------------------------------------------------------- #

TIMES = {"created_at", "git_sha", "sha256", "active_sha256"}


def _clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if k not in TIMES}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def _artifacts(directory: Path) -> dict[str, object]:
    return {
        p.name: _clean(json.loads(gzip.decompress(p.read_bytes())))
        for p in sorted(directory.glob("*.json.gz"))
    }


def test_refit_in_workers_writes_the_same_artifacts_and_leaves_no_shadow_to_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(plants_week, "stage_nwp", lambda s, p: _nwp())
    monkeypatch.setattr(plants_week, "stage_nwp_extra", lambda s, p, m: {})
    monkeypatch.setattr(plants_week, "fetch_oni", lambda **k: _oni())
    monkeypatch.setattr(plants_week, "load_plant_series", lambda p: _gen())
    monkeypatch.setattr(plants_week, "ISSUE_LEADS", range(2, 4))
    real_fit = plants_week.fit_month_model
    parent_fits: list[pd.Timestamp] = []

    def counting_fit(frame, feats, start, month):
        parent_fits.append(month)
        return real_fit(frame, feats, start, month)

    out = {}
    for workers in ("1", "2"):
        monkeypatch.setenv("PLANTS_WEEK_WORKERS", workers)
        models, archive = tmp_path / f"m{workers}", tmp_path / f"a{workers}"
        # December first (nothing to compare), then January: the gate compares the
        # December artifact with a shadow fit on the same window
        for month in ("2024-12-01", "2025-01-01"):
            parent_fits.clear()
            monkeypatch.setattr(plants_week, "fit_month_model", counting_fit)
            plants_week.stage_refit(
                None,
                [PLANT],
                month=pd.Timestamp(month),
                models_dir=models,
                archive_dir=archive,
            )
        out[workers] = (_artifacts(models), list(parent_fits))
    serial, in_workers = out["1"], out["2"]
    assert serial[0].keys() == in_workers[0].keys()
    assert len(serial[0]) == len(plants_week.ISSUE_LEADS)
    assert serial[0] == in_workers[0]  # every tree, feature, number and gate verdict
    promotion = next(iter(serial[0].values()))["meta"]["promotion"]  # type: ignore[index]
    assert promotion["evaluated"] is True  # the January gate did fit shadows
    assert len(serial[1]) > len(plants_week.ISSUE_LEADS)  # in process: model + shadows
    assert in_workers[1] == []  # in workers the parent fitted nothing
