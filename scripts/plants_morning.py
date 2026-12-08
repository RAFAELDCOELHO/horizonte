#!/usr/bin/env python
"""Atualizacao da manha por usina: o resto de hoje (D+0, 07-23 h) e amanha (D+1).

Emissao as ~06:30 BRT do dia D. O que ja existe nesse horario:

* **Observacoes ONS**: so ate D-2 23:00 (o dia D-1 sai ~12:07 BRT; Last-Modified
  do S3, ver ``ons_curtailment.py``). E o mesmo corte da emissao das 13 h da
  vespera, entao a manha NAO tem observacao nova.
* **NWP**: a rodada GFS 00z de D chega ~05:00 BRT (init + 8 h, a mesma regra do
  D+1); a 06z so as 11:00 BRT. O Open-Meteo previous-runs so entrega, para a hora
  V, a rodada ``floor_6h(V) - N dias`` (mesmo ciclo do dia), entao a manha usa a
  versao mais fresca disponivel de ``(1, 2)``: ``select_version(V, 06:30, 1)``.
  Ganho real sobre a emissao da vespera: horas com V >= 12z (09 h BRT em diante)
  de hoje e 00-02 h/09-23 h de amanha trocam uma rodada de 24 h antes por uma
  mais nova. O mapeamento e o MESMO no backtest e na emissao
  (``live_nwp_for_issue(..., versions=(1, 2))``) e passa por
  ``assert_point_in_time`` com o corte das 06:30.

Para nao duplicar o pipeline, o quadro da manha e o da vespera (emissao E = D-1,
corte de observacao D-2 23:00) com o NWP refeito: ``issue_date`` interno = E.

Estagios (``--stage``; ``--plant ID`` restringe, repetivel):

1. ``nwp``      -- cache NWP (o mesmo do D+1 e da semana).
2. ``evaluate`` -- walk-forward mensal por usina x horizonte (hoje, amanha), sem
                   ajuste no teste (hiperparametros do D+1); compara com a emissao
                   anterior; escreve ``data/operational/plants/morning_backtest.json``
                   e ``docs/results/plants_morning.md``.
                   Com ``--plant`` so essas usinas mudam no JSON (as outras ficam
                   byte a byte; arquivo incompativel e recusado) e o relatorio sai
                   com todas.
3. ``refit``    -- ``data/operational/models/plants/<id>_m0|m1.json.gz``.
4. ``issue``    -- ``data/forecasts/plants/morning/morning_<D>.parquet`` (write-once)
                   e ``latest.json``. Se o backtest nao mostra ganho, o status e
                   ``sem_ganho`` e o site nao mostra.

CRITERIO (declarado antes de olhar o resultado): por usina e horizonte, a
atualizacao e util se o limite inferior do IC 95% (bootstrap por dia) do ganho em
RMSE horario sobre a emissao anterior for > 0 E o do skill vs persistencia tambem.
Emissao anterior: hoje = D+1 travado da vespera (13 h de D-1); amanha = semana
travada da vespera (lead 2). Referencia extra (so informativa): a emissao das
13 h de D para amanha, que e POSTERIOR a manha (mais observacao e rodada 06z).

    PYTHONPATH=src:scripts python scripts/plants_morning.py --stage evaluate

``evaluate`` and ``refit`` train their monthly LightGBM fits in spawn workers (one per
CPU up to 8, one thread each); ``MORNING_WORKERS=1`` runs the serial loop, with the
same output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing
import os
import pickle
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import replay_inputs as ri
from forecast_plants import FORECAST_DIR, forecast_path
from operational_d1 import (
    ARCHIVE_DIR,
    BASE_FEATURES,
    CALIBRATOR,
    MAX_DROPPED_SHARE,
    NWP_TRAIN_START,
    ONI_CACHE,
    TEST_START,
    WARMUP_START,
    assert_fresh_run_share,
    assert_publishable,
    cached_walk_forward,
    check_model_age,
    fit_month_model,
    frame_or_fallback,
    make_calibrator,
    nwp_extra_models,
    refit_artifact,
)
from plants_d1 import (
    EXTRA_NWP_MODELS,
    PLANT_MODELS_DIR,
    SEED_COLUMNS,
    load_backtest_plants,
    merge_plants,
    plant_frame,
)
from plants_d1 import seed_path as d1_seed_path
from plants_d1 import stage_nwp as d1_nwp
from plants_d1 import stage_nwp_extra as d1_nwp_extra
from plants_week import (
    MORNING_DIR,
    WEEK_DIR,
    band_window,
    drop_unready,
    nwp_label,
    refresh_outages_json,
    week_extras,
    week_frame,
    week_path,
)
from plants_week import needed_models as week_needed
from plants_week import stage_nwp as week_nwp
from plants_week import stage_nwp_extra as week_nwp_extra

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.io import write_parquet_atomic, write_parquet_once, write_text_atomic
from data.operational import (
    ISSUE_HOUR,
    NWP_FEATURE_PREFIX,
    _map_days,
    effective_nwp_version,
    issue_time,
    obs_cutoff,
)
from data.outages import OUTAGES_CONFIG, apply_outages, load_outages
from data.plants import (
    PLANT_CACHE_DIR,
    Plant,
    load_plant_series,
    load_plants,
    refresh_plant_cache,
)
from data.sources.enso import fetch_oni
from data.sources.open_meteo import live_nwp_for_issue, select_version
from evaluation.metrics import rmse
from models import d1 as d1_models
from models.d1 import D1QuantileModel, block_bootstrap_skill, conformalize

logger = logging.getLogger("plants_morning")


class LiveGapError(RuntimeError):
    """A plant's live inputs have holes this morning: skip it, issue the others."""


MORNING_OFFSET = pd.Timedelta(days=1, hours=6, minutes=30)  # from the eve's midnight
DEADLINE_HOUR = 11  # after 11:00 BRT the morning window is over (13 h takes over)
FIRST_HOUR = 7  # first hour of "the rest of today"
VERSIONS = (1, 2)
# horizon -> lead_days of the eve (E) frame: target day = E + lead
HORIZONS = {"today": 1, "tomorrow": 2}
HOURS = {"today": 24 - FIRST_HOUR, "tomorrow": 24}
BAND_WINDOW_DAYS = 90
BACKTEST_JSON = Path("data/operational/plants/morning_backtest.json")
MORNING_DOC = Path("docs/results/plants_morning.md")
SCHEMA_VERSION = 1
CRITERION = (
    "util = limite inferior do IC 95% (bootstrap por dia) do ganho em RMSE sobre "
    "a emissao anterior > 0 E do skill vs persistencia > 0"
)

# Verdict of the morning against the D+1 BEFORE the production recipe (multi-NWP
# LightGBM, cache ``plant_<id>_b_mnwp``; commit a79bd18, 2026-10-14), kept for the
# before/after table: (plant, horizon) -> (RMSE prev MW, gain, CI low, CI high, useful).
# "tomorrow" compares with the week lead 2, which did not change.
LEGACY_REFERENCE: dict[tuple[str, str], tuple[float, float, float, float, bool]] = {
    ("cacimbas", "today"): (17.578, 0.0048, -0.0070, 0.0167, False),
    ("cacimbas", "tomorrow"): (18.917, 0.0072, -0.0026, 0.0164, False),
    ("malhadinha", "today"): (5.071, 0.0165, 0.0035, 0.0295, True),
    ("malhadinha", "tomorrow"): (5.557, 0.0419, 0.0317, 0.0531, True),
}


def morning_time(eve: pd.Timestamp) -> pd.Timestamp:
    """06:30 BRT of the day after the eve ``eve`` (the instant the NWP is cut)."""
    return issue_time(eve) - pd.Timedelta(hours=ISSUE_HOUR) + MORNING_OFFSET


def _nwp_issue(issue_date: pd.Series) -> pd.Series:
    return _map_days(issue_date, morning_time)  # once per issue day, not per row


def model_path(
    plant_id: str,
    horizon: str,
    models_dir: Path | None = None,
    *,
    fallback: bool = False,
) -> Path:
    """Artifact of a plant x horizon; ``fallback`` = the GFS-only twin (``_m0_gfs``)."""
    tag = ("m0" if horizon == "today" else "m1") + ("_gfs" if fallback else "")
    return (models_dir or PLANT_MODELS_DIR) / f"{plant_id}_{tag}.json.gz"


def morning_extras(plant_id: str, horizon: str) -> tuple[str, ...]:
    """NWPs beyond GFS of the production morning model (``nwp_variants.json``)."""
    return nwp_extra_models("morning", plant_id, horizon)


def seed_path(plant_id: str, horizon: str, cache_dir: Path | None = None) -> Path:
    return (
        cache_dir or PLANT_CACHE_DIR
    ) / f"calib_seed_morning_{plant_id}_{horizon}.parquet"


def morning_path(day: pd.Timestamp, directory: Path = MORNING_DIR) -> Path:
    return directory / f"morning_{day:%Y-%m-%d}.parquet"


# --------------------------------------------------------------------------- #
# Dataset (backtest, refit and issue share it)
# --------------------------------------------------------------------------- #


def morning_frame(
    plant: Plant,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    horizon: str,
    *,
    issue_dates: pd.DatetimeIndex | None = None,
    drop_holes: bool = True,
    extra_nwp: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    """Rows of ``horizon`` for the morning of D = ``issue_date`` + 1 day.

    ``issue_date`` is the EVE E = D-1 (obs cutoff D-2 23:00, the newest ONS hour at
    06:30); the NWP is cut at ``morning_time(E)`` with versions (1, 2). "today"
    keeps hours >= 07 BRT. ``drop_holes`` drops the history rows the NWP archive has
    holes in (counted); a live issue never drops (``drop_holes=False``).

    ``frame["older_run_used"]`` marks the rows whose fresh run had a hole and took the
    older one (no NaN left). Training (``drop_holes``) refuses them above
    ``MAX_DROPPED_SHARE`` like surviving holes (a cache truncated only in the fresh
    run); a live issue only logs a WARNING: a one-off hole at the source must not
    block the emission.
    """
    frame, feats = plant_frame(
        plant,
        gen,
        nwp,
        oni,
        issue_dates=issue_dates,
        lead_days=HORIZONS[horizon],
        nwp_issue=_nwp_issue,
        nwp_versions=VERSIONS,
        extra_nwp=extra_nwp or None,
    )
    if horizon == "today":
        frame = frame[frame["target_time"].dt.hour >= FIRST_HOUR]
    dropped = 0
    if drop_holes:
        cols = [c for c in feats if c.startswith(NWP_FEATURE_PREFIX)]
        hole = ~frame[cols].notna().all(axis=1) & (
            frame["issue_date"] >= NWP_TRAIN_START
        )
        dropped = int(hole.sum())
        share = dropped / max(int((frame["issue_date"] >= NWP_TRAIN_START).sum()), 1)
        if share > MAX_DROPPED_SHARE:  # a stale or truncated cache
            raise RuntimeError(
                f"{plant.id} {horizon}: NWP archive gaps in {share:.1%} of the rows "
                f"(> {MAX_DROPPED_SHARE:.0%}); reload the NWP caches (--stage nwp)"
            )
        recent = frame["issue_date"] >= NWP_TRAIN_START
        assert_fresh_run_share(frame, recent, f"{plant.id} {horizon}")
        frame = frame[~hole]
    elif frame["older_run_used"].any():
        logger.warning(
            "%s %s: %d live rows took the older NWP run",
            plant.id,
            horizon,
            int(frame["older_run_used"].sum()),
        )
    return frame, feats, dropped


# --------------------------------------------------------------------------- #
# Metrics (pure)
# --------------------------------------------------------------------------- #


def _gain(y: np.ndarray, new: np.ndarray, old: np.ndarray, blocks: np.ndarray) -> dict:
    point, lo, hi = block_bootstrap_skill(y, new, old, blocks)
    return {"gain": float(point), "gain_ci": [float(lo), float(hi)]}


def horizon_metrics(df: pd.DataFrame, capacity: float, hours: int) -> dict:
    """Backtest block of one plant x horizon on test rows.

    ``df``: ``issue_date``, ``y``, ``q50`` (morning), ``prev`` (previous emission),
    ``persist``, ``lo``/``hi`` (calibrated 80%) and optionally ``later`` (the 13 h
    emission of D for tomorrow). Rows with any NaN are dropped first, so every
    comparison is on the same hours.
    """
    need = ["y", "q50", "prev", "persist", "lo", "hi"] + (
        ["later"] if "later" in df else []
    )
    d = df.dropna(subset=need)
    y, q, prev, per = (d[c].to_numpy(float) for c in ("y", "q50", "prev", "persist"))
    days = d["issue_date"].to_numpy()
    g = _gain(y, q, prev, days)
    sp, sp_lo, sp_hi = block_bootstrap_skill(y, q, per, days)
    sp_prev, _, _ = block_bootstrap_skill(y, prev, per, days)
    inside = (y >= d["lo"].to_numpy(float)) & (y <= d["hi"].to_numpy(float))
    # Sensitivity (not the criterion): weeks as blocks, wind is autocorrelated.
    weeks = (pd.to_datetime(days).astype("int64") // (7 * 86_400 * 10**9)).to_numpy()
    block = {
        "n_days": int(d["issue_date"].nunique()),
        "n_hours": int(len(d)),
        "rmse_mw": float(rmse(y, q)),
        "rmse_prev_mw": float(rmse(y, prev)),
        **g,
        "gain_ci_week": _gain(y, q, prev, weeks)["gain_ci"],
        "skill_persist": float(sp),
        "skill_persist_ci": [float(sp_lo), float(sp_hi)],
        "skill_persist_prev": float(sp_prev),
        "cover": float(inside.mean()),
        "width_cap": float(np.mean(d["hi"] - d["lo"]) / capacity),
    }
    # Energy of the whole window per day (complete days only).
    sums = d.groupby("issue_date")[["y", "q50", "prev"]].agg(["sum", "count"])
    full = sums[sums[("y", "count")] == hours]
    if len(full) >= 10:
        yd, qd, pd_ = (full[(c, "sum")].to_numpy(float) for c in ("y", "q50", "prev"))
        gd = _gain(yd, qd, pd_, np.arange(len(full)))
        block["daily"] = {
            "n_days": int(len(full)),
            "rmse_mwh": float(rmse(yd, qd)),
            "rmse_prev_mwh": float(rmse(yd, pd_)),
            **gd,
        }
    if "later" in d:
        block["vs_later_13h"] = _gain(y, q, d["later"].to_numpy(float), days)
    block["useful"] = bool(g["gain_ci"][0] > 0 and sp_lo > 0)
    return block


def energy_band(raw: pd.DataFrame, hours: int) -> list[float] | None:
    """10/90 quantiles (MWh) of the daily residual sum(y) - sum(q50) over the last
    90 known target days (``plants_week.band_window``); ``raw``: ``issue_date``,
    ``target_time``, ``y``, ``q0.5``. ``None`` with fewer than 30 days."""
    g = raw.groupby("issue_date")
    daily = g[["y", "q0.5"]].sum(min_count=hours)
    daily["n"] = g["y"].count()
    daily["target_date"] = g["target_time"].first().dt.tz_localize(None).dt.normalize()
    daily = daily[(daily["n"] == hours) & daily["q0.5"].notna()]
    if daily.empty:
        return None
    resid = (daily["y"] - daily["q0.5"]).set_axis(
        pd.DatetimeIndex(daily["target_date"])
    )
    band = band_window(resid, resid.index.max() + pd.Timedelta(days=1))
    return None if band is None else [float(band[0]), float(band[1])]


# --------------------------------------------------------------------------- #
# Parallel monthly fits (backtest and refit)
# --------------------------------------------------------------------------- #
# The walk-forwards and the refit are dozens of monthly fits that do not depend on
# each other. They run in spawn workers (LightGBM's OpenMP is not fork-safe). Every
# booster trains with ``deterministic=True``, so the trees do not depend on the
# threads a worker has: the results are the serial loop's, bit for bit.


MAX_FIT_WORKERS = 8  # ~330 MB each; 8 was as fast as 12 on 12 CPUs (3 threads per fit)


def fit_workers(jobs: int) -> int:
    """min(jobs, cpus, 8); ``MORNING_WORKERS`` forces a count (1 = the serial loop)."""
    want = os.environ.get("MORNING_WORKERS")
    cpus = min(os.cpu_count() or 1, MAX_FIT_WORKERS)
    return max(1, min(jobs, int(want) if want else cpus))


_FRAMES: dict[str, tuple[pd.DataFrame, list[str]]] = {}  # per process, by reference


def _init_worker(n_jobs: int) -> None:
    d1_models._PARAMS["n_jobs"] = n_jobs  # this worker's share of the CPUs


def _frame_of(ref: str) -> tuple[pd.DataFrame, list[str]]:
    if ref not in _FRAMES:
        with open(ref, "rb") as fh:
            _FRAMES[ref] = pickle.load(fh)  # our own file, written by FitPool.put
    return _FRAMES[ref]


def _month_model(ref: str, month: pd.Timestamp) -> D1QuantileModel:
    frame, feats = _frame_of(ref)
    return fit_month_model(frame, feats, NWP_TRAIN_START, month)


def _month_preds(ref: str, month: pd.Timestamp) -> pd.DataFrame:
    """One step of ``operational_d1.walk_forward``: the month's rows + raw quantiles."""
    frame, _ = _frame_of(ref)
    test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
    return pd.concat([test, _month_model(ref, month).predict(test)], axis=1)


class FitPool:
    """Spawn workers for the monthly fits; with one worker the jobs run inline (the
    serial loop). A frame travels once, as a pickle in a temporary directory."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self._pool: ProcessPoolExecutor | None = None
        self._tmp = tempfile.TemporaryDirectory(prefix="morning_fit_")
        self._refs: list[str] = []

    def __enter__(self) -> FitPool:
        if self.workers > 1:
            threads = int(os.environ.get("MORNING_FIT_THREADS", 1))
            self._pool = ProcessPoolExecutor(
                self.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(threads,),
            )
        return self

    def __exit__(self, *exc: object) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
        for ref in self._refs:
            _FRAMES.pop(ref, None)
        self._tmp.cleanup()

    def put(self, frame: pd.DataFrame, feats: list[str]) -> str:
        ref = str(Path(self._tmp.name) / f"{len(self._refs)}.pkl")
        self._refs.append(ref)
        if self._pool is not None:  # the workers read it from here
            with open(ref, "wb") as fh:
                pickle.dump((frame, feats), fh, protocol=pickle.HIGHEST_PROTOCOL)
        _FRAMES[ref] = (frame, feats)  # this process, for the inline run and fallback
        return ref

    def submit(self, fn: Callable[..., Any], *args: Any) -> Callable[[], Any]:
        """Start ``fn(*args)``; calling the result waits for it. A pool that cannot run
        (a worker died) runs the job here instead: the result is the same."""
        if self._pool is None:
            value = fn(*args)
            return lambda: value
        try:
            fut: Future = self._pool.submit(fn, *args)
        except BrokenProcessPool:
            value = fn(*args)
            return lambda: value

        def get() -> Any:
            try:
                return fut.result()
            except BrokenProcessPool as exc:
                logger.warning("fit worker failed (%r); running the job here", exc)
                return fn(*args)

        return get


def _walk(
    pool: FitPool | None,
    settings: Settings,
    name: str,
    frame: pd.DataFrame,
    feats: list[str],
    recompute: bool,
) -> Callable[[], pd.DataFrame]:
    """``cached_walk_forward`` with the monthly fits started now and collected when
    the result is called: the same cache (name, feature key, last issue date) and the
    same frame ``operational_d1.walk_forward`` returns. The cache check below repeats
    ``cached_walk_forward``'s; tests/scripts/test_plants_morning_parallel.py holds the
    two together (each accepts the other's file)."""
    if pool is None or pool.workers == 1:
        raw = cached_walk_forward(
            settings, name, frame, feats, NWP_TRAIN_START, recompute=recompute
        )
        return lambda: raw
    path = settings.processed_dir / f"operational_d1_preds_{name}.parquet"
    key = hashlib.sha256(json.dumps(list(feats)).encode()).hexdigest()[:16]
    if path.exists() and not recompute:
        cached = pd.read_parquet(path)
        stamp, cached.attrs = cached.attrs.get("features_sha"), {}
        if stamp == key and cached["issue_date"].max() == frame["issue_date"].max():
            return lambda: cached
    ref = pool.put(frame, feats)
    months = frame["issue_date"].dt.to_period("M")
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    jobs = [
        pool.submit(_month_preds, ref, month)
        for month in pd.date_range(WARMUP_START, last, freq="MS")
        if (months == month.to_period("M")).any()
    ]

    def collect() -> pd.DataFrame:
        preds = pd.concat([job() for job in jobs])
        stamped = preds.copy()
        stamped.attrs = {"features_sha": key}
        write_parquet_atomic(stamped, path, index=None)
        return preds

    return collect


# --------------------------------------------------------------------------- #
# Stages: nwp / evaluate / refit
# --------------------------------------------------------------------------- #


def previous_d1(plant: Plant, cache_dir: Path | None = None) -> pd.DataFrame:
    """Walk-forward q50 of the PRODUCTION D+1 of one plant, the emission the morning
    is compared to: the seed ``calib_seed_<id>.parquet`` that ``plants_d1 evaluate``
    writes from the final model (regularized LightGBM + recent bias, and for wind the
    0.2 LightGBM + 0.8 mean(AE, N-HiTS, TFT) ensemble). Not recomputed here, and never
    the old multi-NWP cache ``plant_<id>_b_mnwp`` (the D+1 before the recipe)."""
    path = d1_seed_path(plant.id, cache_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path}: run `plants_d1.py --stage evaluate` first (production D+1 seed)"
        )
    return pd.read_parquet(path)[["issue_date", "hour", "target_time", "q0.5"]]


def start_morning_walk(
    pool: FitPool | None,
    settings: Settings,
    plant: Plant,
    gen: pd.Series,
    nwp_d1: pd.DataFrame,
    oni: pd.Series,
    horizon: str,
    *,
    extra_d1: Mapping[str, pd.DataFrame] | None = None,
    recompute: bool = False,
) -> tuple[Callable[[], pd.DataFrame], int]:
    """``(wait for the raw walk-forward preds, rows dropped)``: the monthly fits start
    in ``pool`` now (``None``: the serial loop) and the result is collected on call."""
    used = morning_extras(plant.id, horizon)
    missing = [m for m in used if m not in (extra_d1 or {})]
    if missing:
        raise KeyError(f"{plant.id} {horizon} needs the NWP caches of {missing}")
    frame, feats, dropped = morning_frame(
        plant,
        gen,
        nwp_d1,
        oni,
        horizon,
        extra_nwp={m: (extra_d1 or {})[m] for m in used},
    )
    name = f"plant_{plant.id}_morning_{horizon}"
    return _walk(pool, settings, name, frame, feats, recompute), dropped


def morning_walk_forward(
    settings: Settings,
    plant: Plant,
    gen: pd.Series,
    nwp_d1: pd.DataFrame,
    oni: pd.Series,
    horizon: str,
    *,
    extra_d1: Mapping[str, pd.DataFrame] | None = None,
    recompute: bool = False,
) -> tuple[pd.DataFrame, int]:
    """``(raw walk-forward preds, rows dropped)`` of the PRODUCTION morning model of
    one plant x horizon (GFS, plus ``morning_extras``); cache name is the same
    whatever the variant, a changed feature list recomputes it."""
    raw, dropped = start_morning_walk(
        None, settings, plant, gen, nwp_d1, oni, horizon,
        extra_d1=extra_d1, recompute=recompute,
    )  # fmt: skip
    return raw(), dropped


class Walks(NamedTuple):
    """What ``evaluate_plant`` compares with, started together so one pool fills."""

    eve_d1: pd.DataFrame
    week: Callable[[], pd.DataFrame]  # week lead 2 of the eve
    # horizon -> (wait for the raw preds, rows dropped)
    morning: dict[str, tuple[Callable[[], pd.DataFrame], int]]


def start_walks(
    pool: FitPool | None,
    settings: Settings,
    plant: Plant,
    nwp_d1: pd.DataFrame,
    nwp_week: pd.DataFrame,
    oni: pd.Series,
    *,
    extra_d1: Mapping[str, pd.DataFrame] | None = None,
    extra_week: Mapping[str, pd.DataFrame] | None = None,
    recompute: bool = False,
    cache_dir: Path | None = None,
) -> Walks:
    """Previous emissions of ``plant`` and the three walk-forwards ``evaluate_plant``
    needs (week lead 2, morning today and tomorrow), the monthly fits started in
    ``pool``. The week one is ``plants_week.week_walk_forward`` (same frame, same
    ``plant_<id>_week_d2`` cache)."""
    cache = cache_dir or PLANT_CACHE_DIR
    gen = load_plant_series(plant, cache)
    eve_d1 = previous_d1(plant, cache)  # first: a missing seed refuses before any fit
    used = week_extras(plant.id, 2)
    missing = [m for m in used if m not in (extra_week or {})]
    if missing:
        raise KeyError(f"{plant.id} D+2 needs the NWP caches of {missing}")
    frame, feats, _ = week_frame(
        plant, gen, nwp_week, oni, 2, {m: (extra_week or {})[m] for m in used}
    )
    week = _walk(pool, settings, f"plant_{plant.id}_week_d2", frame, feats, recompute)
    morning = {
        horizon: start_morning_walk(
            pool,
            settings,
            plant,
            gen,
            nwp_d1,
            oni,
            horizon,
            extra_d1=extra_d1,
            recompute=recompute,
        )
        for horizon in HORIZONS
    }
    return Walks(eve_d1, week, morning)


def evaluate_plant(
    settings: Settings,
    plant: Plant,
    nwp_d1: pd.DataFrame,
    nwp_week: pd.DataFrame,
    oni: pd.Series,
    *,
    extra_d1: Mapping[str, pd.DataFrame] | None = None,
    extra_week: Mapping[str, pd.DataFrame] | None = None,
    recompute: bool = False,
    cache_dir: Path | None = None,
    walks: Walks | None = None,
) -> dict:
    cache = cache_dir or PLANT_CACHE_DIR
    # Previous emissions, exactly as plants_d1 / plants_week evaluate them (cached):
    # the PRODUCTION models, which are multi-NWP where the experiment promoted them.
    # ``walks``: already started in a pool (``stage_evaluate``); else the serial loop.
    if walks is None:
        walks = start_walks(
            None, settings, plant, nwp_d1, nwp_week, oni,
            extra_d1=extra_d1, extra_week=extra_week, recompute=recompute,
            cache_dir=cache,
        )  # fmt: skip
    eve_d1, eve_wk = walks.eve_d1, walks.week()
    out: dict[str, Any] = {}
    for horizon in HORIZONS:
        raw_of, dropped = walks.morning[horizon]
        raw = raw_of()
        seed = seed_path(plant.id, horizon, cache)
        seed.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(raw[SEED_COLUMNS].reset_index(drop=True), seed, index=None)
        cal = conformalize(raw, make_calibrator(CALIBRATOR[plant.tech]))
        keys = cal[["issue_date", "hour", "target_time"]].assign(
            y=cal["y"],
            q50=cal["q0.5"],
            persist=cal["same_hour_d1"],
            lo=cal["conf_lo"],
            hi=cal["conf_hi"],
        )
        if horizon == "today":  # D+1 official of the eve, same issue day, same hours
            prev = eve_d1[["issue_date", "hour", "q0.5"]].rename(
                columns={"q0.5": "prev"}
            )
            keys = keys.merge(prev, on=["issue_date", "hour"], how="left")
        else:  # week lead 2 of the eve; and the 13 h of D (issue E+1) for tomorrow
            prev = eve_wk[["issue_date", "hour", "q0.5"]].rename(
                columns={"q0.5": "prev"}
            )
            keys = keys.merge(prev, on=["issue_date", "hour"], how="left")
            later = eve_d1[["target_time", "q0.5"]].rename(columns={"q0.5": "later"})
            keys = keys.merge(later, on="target_time", how="left")
        test = keys[keys["issue_date"] >= TEST_START]
        block = horizon_metrics(test, plant.capacity_mw, HOURS[horizon])
        block["band_mwh"] = energy_band(raw, HOURS[horizon])
        block["nwp_rows_dropped"] = dropped
        block["nwp"] = nwp_label(morning_extras(plant.id, horizon))
        block["from"] = f"{test['target_time'].min():%Y-%m-%d}"
        block["to"] = f"{test['target_time'].max():%Y-%m-%d}"
        out[horizon] = block
    return out


def needed_models(plants: list[Plant]) -> tuple[str, ...]:
    used = {m for p in plants for h in HORIZONS for m in morning_extras(p.id, h)}
    return tuple(m for m in EXTRA_NWP_MODELS if m in used)


def stage_evaluate(
    settings: Settings,
    plants: list[Plant],
    *,
    recompute: bool = False,
    catalog: Sequence[Plant] | None = None,
) -> str:
    """``catalog`` (every configured plant) = a ``--plant`` run: only ``plants`` change
    in ``morning_backtest.json`` and the report is rendered with all of them.
    ``None``: both hold exactly ``plants``."""
    header = {
        "schema_version": SCHEMA_VERSION,
        "criterion": CRITERION,
        "first_hour": FIRST_HOUR,
    }
    old = (  # checked first: a refusal must not cost a backtest
        load_backtest_plants(BACKTEST_JSON, header, tuple(HORIZONS))
        if catalog is not None
        else {}
    )
    nwp_d1 = d1_nwp(settings, plants)
    nwp_week = week_nwp(settings, plants)
    # D+1 (production = multi-NWP) is the "today" reference; the week lead 2 the
    # "tomorrow" one (multi-NWP where promoted): load what they need.
    extra_d1 = d1_nwp_extra(settings, plants)
    extra_week = week_nwp_extra(settings, plants, week_needed(plants))
    oni = fetch_oni(cache_path=ONI_CACHE)
    results = {}
    # Six walk-forwards of ~25 monthly fits per plant: all the fits go to one pool.
    with FitPool(fit_workers(len(plants) * 3 * 25)) as pool:
        walks = {
            p.id: start_walks(
                pool,
                settings,
                p,
                nwp_d1,
                nwp_week,
                oni,
                extra_d1=extra_d1,
                extra_week=extra_week,
                recompute=recompute,
            )
            if pool.workers > 1
            else None
            for p in plants
        }
        for plant in plants:
            logger.info("backtest %s", plant.id)
            results[plant.id] = evaluate_plant(
                settings,
                plant,
                nwp_d1,
                nwp_week,
                oni,
                extra_d1=extra_d1,
                extra_week=extra_week,
                recompute=recompute,
                walks=walks[plant.id],
            )
    shown = list(plants)
    if catalog is not None:
        results = merge_plants(old, results, [p.id for p in catalog])
        shown = [p for p in catalog if p.id in results]
    BACKTEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        BACKTEST_JSON, json.dumps({**header, "plants": results}, indent=1) + "\n"
    )
    text = render(shown, results)
    MORNING_DOC.parent.mkdir(parents=True, exist_ok=True)
    MORNING_DOC.write_text(text)
    return text


def stage_refit(
    settings: Settings,
    plants: list[Plant],
    *,
    month: pd.Timestamp | None = None,
    models_dir: Path | None = None,
    archive_dir: Path | None = None,
    force_promote: bool = False,
) -> None:
    """Monthly refit of the morning models (data through the previous month).

    Each artifact passes the promotion gate (``operational_d1.refit_artifact``);
    ``force_promote`` overrides a rejection.

    A multi-NWP horizon also gets its GFS-only twin (``<id>_m0_gfs`` / ``_m1_gfs``),
    the fallback the issue uses when a live IFS/ICON run is missing or has a gap.
    """
    if month is None:
        today = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None)
        month = today.normalize().replace(day=1)
    nwp = d1_nwp(settings, plants)
    extra = d1_nwp_extra(settings, plants, needed_models(plants))
    oni = fetch_oni(cache_path=ONI_CACHE)
    archive = archive_dir or ARCHIVE_DIR
    # Every artifact is one monthly fit, plus the gate's shadow fit: they go to a pool
    # while the main process builds the next frame (one worker: the serial loop).
    with FitPool(fit_workers(2 * len(plants) * len(HORIZONS) * 2)) as pool:
        jobs = []
        for plant in plants:
            gen = load_plant_series(plant)
            for horizon in HORIZONS:
                used = morning_extras(plant.id, horizon)
                for fallback, models in [
                    (False, used),
                    *([(True, ())] if used else []),
                ]:
                    frame, feats, _ = morning_frame(
                        plant,
                        gen,
                        nwp,
                        oni,
                        horizon,
                        extra_nwp={m: extra[m] for m in models},
                    )
                    ref = pool.put(frame, feats)
                    path = model_path(plant.id, horizon, models_dir, fallback=fallback)
                    shadow = _start_shadow(pool, ref, path, month)
                    fit = pool.submit(_month_model, ref, month)
                    jobs.append((plant, horizon, models, path, frame, ref, shadow, fit))
        for plant, horizon, models, path, frame, ref, shadow, fit in jobs:
            model = fit()
            meta = {
                "plant_id": plant.id,
                "tech": plant.tech,
                "capacity_mw": plant.capacity_mw,
                "horizon": horizon,
                "model": f"morning {horizon} (LGBM quantile + "
                f"{nwp_label(models)} previous-runs v1/v2)",
                "nwp_extra": list(models),
                "issue_month": str(month.date()),
                "trained_through": str(obs_cutoff(month)),
                "train_start": str(NWP_TRAIN_START.date()),
                "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
            }
            refit_artifact(
                model,
                meta,
                path,
                archive,
                path.name.removesuffix(".json.gz"),
                frame=frame,
                fit_shadow=lambda day, r=ref, s=shadow: (
                    s[day]() if day in s else _month_model(r, day)
                ),
                month=month,
                tech=plant.tech,
                seed_path=seed_path(plant.id, horizon),
                force=force_promote,
            )


def _start_shadow(
    pool: FitPool, ref: str, path: Path, month: pd.Timestamp
) -> dict[pd.Timestamp, Callable[[], D1QuantileModel]]:
    """The gate's shadow fit against the active artifact (the recipe retrained with the
    active's training cutoff), started before the gate asks for it: ``{day: wait}``.
    Empty when there is nothing to compare, or when the pool is the serial loop (the
    gate fits it on demand). A day nobody asks for is a wasted fit, never a wrong one;
    a day the gate asks for and is not here is fitted by the gate as before."""
    if pool.workers == 1 or not path.exists():
        return {}
    try:
        active = D1QuantileModel.load(path)
        trained_through = pd.Timestamp(active.meta["trained_through"])
    except (OSError, ValueError, KeyError):
        return {}
    if trained_through >= obs_cutoff(month):  # same cutoff: no window to judge
        return {}
    day = trained_through + pd.Timedelta(hours=1)
    return {day: pool.submit(_month_model, ref, day)}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _f(value: float | None, digits: int = 3) -> str:
    return "—" if value is None or np.isnan(value) else f"{value:.{digits}f}"


def _ci(block: dict, key: str, digits: int = 3) -> str:
    lo, hi = block[key]
    return f"{_f(lo, digits)}, {_f(hi, digits)}"


CAVEATS = """## Ressalvas

- **Sem observacao nova.** As 06:30 o ONS so tem ate D-2 23:00; o que a manha
  traz sobre a vespera e **so a rodada de NWP mais nova**. Como o previous-runs
  entrega apenas a rodada do mesmo ciclo do dia, o ganho se limita as horas em
  que a versao 1 (rodada de 24 h depois) substitui a 2: hoje a partir de 09 h BRT
  (V >= 12z) e amanha 00-02 h e 09-23 h.
- **Rodada 00z de D (05:00 BRT) so entra onde o ciclo casa.** A rodada mais
  fresca de verdade nao e acessivel pelo arquivo para todas as horas; a emissao
  ao vivo usa o mesmo mapeamento, entao nao ha diferenca treino x servico.
- **Sem ajuste no teste.** Hiperparametros e criterio sao os do D+1/semana,
  fixados antes; `util = false` fica como esta.
- **IC otimista.** Bootstrap por dia trata os dias como independentes; vento e
  autocorrelacionado, o IC real e mais largo. As duas usinas do Ibiapaba
  (Bons Ventos da Serra) sao a mesma meteorologia: nao sao evidencia
  independente uma da outra.
- **Veredito por usina, evidencia unica.** Cacimbas e Malhadinha ficam no mesmo
  complexo e veem o mesmo vento: um ganho pequeno que passa o criterio numa e
  nao na outra deve ser lido como o mesmo efeito (de ~0 a ~2 %), nao como duas
  descobertas. A coluna "IC por semana" e uma sensibilidade (blocos de 7 dias),
  nao muda o criterio.
- **Paradas.** O backtest nao desconta paradas (nao ha historico); a previsao ao
  vivo desconta as de `config/outages.toml`.
- **Referencia "13 h de D para amanha".** E posterior a manha (mais 6,5 h de
  rodada e o dia D-1 da ONS), entao nao e adversaria justa: mostra quanto a
  previa da manha perde para a emissao das 13 h, nao e criterio de publicacao.
- **NWP de arquivo.** Treino e backtest usam "previous runs" (GFS, e IFS/ICON onde
  promovido); a emissao usa a Single Runs API com a mesma regra de disponibilidade
  (init + 8 h, valida para os tres modelos: a rodada 00z de D do IFS fica
  disponivel ~04:30 BRT, folga de ~2 h ate as 06:30). Horas com buracos no arquivo
  saem do treino e do teste. Na emissao, se uma rodada IFS/ICON falta ou tem buraco,
  o horizonte sai com o modelo so-GFS (gemeo `_m0_gfs`/`_m1_gfs`) e um WARNING; buraco
  no GFS recusa emitir.
"""


def render(plants: list[Plant], results: dict[str, dict]) -> str:
    useful = [
        f"{p.id}/{'hoje' if h == 'today' else 'amanha'}"
        for p in plants
        for h in HORIZONS
        if results[p.id][h]["useful"]
    ]
    verdict = (
        "**Veredito: publica** para " + ", ".join(useful) + "."
        if useful
        else "**Veredito: sem ganho. O produto nao e publicado** (o issue sai com "
        "status `sem_ganho` e o site nao mostra)."
    )
    gains = [results[p.id][h]["gain"] for p in plants for h in HORIZONS]
    magnitude = (
        f"Magnitude: o ganho em RMSE horario fica entre {100 * min(gains):.1f}% e "
        f"{100 * max(gains):.1f}%, mesmo onde e `util` (negativo: a manha perde para a "
        "emissao anterior); e um refinamento, nao uma mudanca de patamar (so a rodada "
        "de NWP muda, sem observacao nova)."
    )
    lines = [
        "# Atualizacao da manha por usina — walk-forward honesto",
        "",
        verdict,
        "",
        magnitude,
        "",
        "Emissao as 06:30 BRT de D: resto de hoje (07-23 h) e amanha (00-23 h). Corte",
        "de observacao D-2 23:00; NWP = versao mais fresca de (1, 2) disponivel as",
        "06:30 (init + 8 h). LightGBM quantil + NWP no ponto da usina (GFS, mais IFS e",
        "ICON onde `docs/results/multi_nwp_extend.md` os promoveu: coluna NWP), um",
        "modelo por horizonte, treino desde 2024-03, refit mensal, teste com dia de",
        "emissao (vespera) >= 2025-01-01. Nada foi ajustado no teste.",
        "",
        f"**Criterio (fixado antes):** {CRITERION}.",
        "Emissao anterior: hoje = D+1 de producao da vespera (receita + conjunto",
        "eolico); amanha = semana travada da vespera (lead 2, multi-NWP onde",
        "promovido). Ganho =",
        "1 − RMSE(manha)/RMSE(anterior) nas mesmas horas;",
        "persistencia = mesma hora de D-2 (ultimo dia completo conhecido as 06:30).",
        "",
        "| usina | horizonte | NWP | dias | horas | RMSE manha (MW) | "
        "RMSE anterior (MW) | "
        "ganho (IC 95%) | ganho, IC por semana | skill vs persist. (IC 95%) | "
        "skill persist. da anterior | "
        "cobertura 80% | util |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in plants:
        for h in HORIZONS:
            b = results[p.id][h]
            lines.append(
                f"| {p.id} | {'hoje 07-23 h' if h == 'today' else 'amanha'} | "
                f"{b['nwp']} | {b['n_days']} | {b['n_hours']} | "
                f"{_f(b['rmse_mw'], 2)} | "
                f"{_f(b['rmse_prev_mw'], 2)} | {_f(b['gain'])} ({_ci(b, 'gain_ci')}) | "
                f"({_ci(b, 'gain_ci_week')}) | "
                f"{_f(b['skill_persist'])} ({_ci(b, 'skill_persist_ci')}) | "
                f"{_f(b['skill_persist_prev'])} | {_f(b['cover'])} | "
                f"{'sim' if b['useful'] else 'nao'} |"
            )
    lines += [
        "",
        "## Energia diaria (soma das horas do horizonte)",
        "",
        "| usina | horizonte | dias | RMSE manha (MWh) | RMSE anterior (MWh) | "
        "ganho (IC 95%) | banda 10/90 do residuo (MWh) |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in plants:
        for h in HORIZONS:
            b = results[p.id][h]
            d = b.get("daily")
            band = b.get("band_mwh")
            lines.append(
                f"| {p.id} | {'hoje' if h == 'today' else 'amanha'} | "
                f"{d['n_days'] if d else '—'} | "
                f"{_f(d['rmse_mwh'], 1) if d else '—'} | "
                f"{_f(d['rmse_prev_mwh'], 1) if d else '—'} | "
                f"{(_f(d['gain']) + ' (' + _ci(d, 'gain_ci') + ')') if d else '—'} | "
                f"{(_f(band[0], 0) + ' / ' + _f(band[1], 0)) if band else '—'} |"
            )
    lines += [
        "",
        "## Amanha contra a emissao das 13 h de D (referencia, posterior a manha)",
        "",
        "| usina | ganho da manha sobre a emissao das 13 h (IC 95%) |",
        "|---|---|",
    ]
    for p in plants:
        b = results[p.id]["tomorrow"].get("vs_later_13h")
        lines.append(
            f"| {p.id} | {_f(b['gain'])} ({_ci(b, 'gain_ci')}) |"
            if b
            else f"| {p.id} | — |"
        )
    lines += [
        "",
        "## Antes e depois da troca da emissao anterior (D+1 de producao)",
        "",
        "Antes: D+1 multi-NWP sem a receita (cache `plant_<id>_b_mnwp`). Depois: o D+1",
        "de producao (LightGBM regularizado + vies recente; no eolico, 0,2 LightGBM +",
        "0,8 media de AE, N-HiTS e TFT), lido de `calib_seed_<id>.parquet`. Em",
        '"amanha" a referencia (semana, lead 2) nao mudou.',
        "",
        "| usina | horizonte | RMSE anterior antes (MW) | ganho antes (IC 95%) | "
        "util antes | "
        "RMSE anterior depois (MW) | ganho depois (IC 95%) | util depois |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in plants:
        for h in HORIZONS:
            b = results[p.id][h]
            old = LEGACY_REFERENCE.get((p.id, h))
            before = (
                f"{old[0]:.2f} | {old[1]:.3f} ({old[2]:.3f}, {old[3]:.3f}) | "
                f"{'sim' if old[4] else 'nao'}"
                if old
                else "— | — | —"
            )
            lines.append(
                f"| {p.id} | {'hoje 07-23 h' if h == 'today' else 'amanha'} | "
                f"{before} | {_f(b['rmse_prev_mw'], 2)} | "
                f"{_f(b['gain'])} ({_ci(b, 'gain_ci')}) | "
                f"{'sim' if b['useful'] else 'nao'} |"
            )
    return "\n".join(lines) + "\n\n" + CAVEATS


# --------------------------------------------------------------------------- #
# Payload for the site (pure)
# --------------------------------------------------------------------------- #


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def _clip(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def _horizon_payload(rows: pd.DataFrame, plant: Plant, bt: dict) -> dict:
    rows = rows.sort_values("hour")
    q50 = float(rows["q50"].sum())
    room = float(rows["available_mw"].sum())
    share = room / (len(rows) * plant.capacity_mw)
    band = bt.get("band_mwh")
    energy = {
        "q50": round(q50, 1),
        "q10": None
        if band is None
        else round(_clip(q50 + band[0] * share, 0, room), 1),
        "q90": None
        if band is None
        else round(_clip(q50 + band[1] * share, 0, room), 1),
    }
    prev = rows["prev_q50"]
    complete = bool(prev.notna().all())
    prev_total = round(float(prev.sum()), 1) if complete else None
    # every change is the difference of the two numbers the site prints (0.1), so
    # "17,2 -> 20,4 MW (+3,2)" always subtracts right (29/10: raw 3.28 printed +3,3)
    diff = None if prev_total is None else round(energy["q50"] - prev_total, 1)
    pct = None if not prev_total else round(100 * diff / prev_total, 1)
    changed = []
    if complete:
        new_mw, prev_mw = rows["q50"].round(1), prev.round(1)
        delta = (new_mw - prev_mw).abs().sort_values(ascending=False, kind="stable")
        for idx in delta.head(3).index:
            changed.append(
                {
                    "hour": int(rows.at[idx, "hour"]),
                    "prev_mw": float(prev_mw[idx]),
                    "new_mw": float(new_mw[idx]),
                    "diff_mw": round(float(new_mw[idx] - prev_mw[idx]), 1),
                }
            )
    lost = float((rows["raw_q50"] - rows["q50"]).sum())
    return {
        "target_date": f"{pd.Timestamp(rows['target_date'].iloc[0]):%Y-%m-%d}",
        "hours": [int(rows["hour"].min()), int(rows["hour"].max())],
        "energy_mwh": energy,
        "prev_energy_mwh": prev_total,
        "prev_source": None if not complete else str(rows["prev_source"].iloc[0]),
        "diff_mwh": diff,
        "diff_pct": pct,
        "top_changed_hours": changed,
        "outage_mwh_lost": round(lost, 1),
        "hourly": [
            {
                "hour": int(r.hour),
                "q10": round(float(r.q10), 1),
                "q50": round(float(r.q50), 1),
                "q90": round(float(r.q90), 1),
                "prev_q50": None
                if pd.isna(r.prev_q50)
                else round(float(r.prev_q50), 1),
                "outage_mw": round(float(r.outage_mw), 1),
            }
            for r in rows.itertuples()
        ],
        "backtest": {
            k: _round(bt.get(k))
            for k in (
                "n_days",
                "from",
                "to",
                "gain",
                "gain_ci",
                "skill_persist",
                "skill_persist_ci",
                "cover",
                "rmse_mw",
                "rmse_prev_mw",
            )
        },
        "useful": bool(bt.get("useful")),
        "show": bool(bt.get("useful")),
    }


def morning_payload(
    forecast: pd.DataFrame, backtest: dict | None, plants: list[Plant]
) -> dict:
    """``latest.json``: per plant, energy left today / tomorrow with band, difference
    against the previous emission, hours that changed most, backtest and whether it
    is useful. ``status``: ``ok`` (some horizon useful), ``sem_ganho`` (site hides
    it), ``no_morning`` (nothing issued) or ``no_backtest``."""
    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "no_morning",
        "issue_date": None,
        "issued_at": None,
        "criterion": CRITERION,
        "plants": {},
    }
    if forecast is None or forecast.empty:
        return out
    out["issue_date"] = f"{pd.Timestamp(forecast['issue_date'].iloc[0]):%Y-%m-%d}"
    out["issued_at"] = pd.Timestamp(forecast["issued_at"].iloc[0]).isoformat()
    if not backtest:
        out["status"] = "no_backtest"
        return out
    bts = backtest.get("plants", {})
    for plant in plants:
        mine = forecast[forecast["plant_id"] == plant.id]
        if mine.empty or plant.id not in bts:
            continue
        block: dict[str, Any] = {"name": plant.name, "capacity_mw": plant.capacity_mw}
        for horizon in HORIZONS:
            rows = mine[mine["horizon"] == horizon]
            if not rows.empty:
                block[horizon] = _horizon_payload(rows, plant, bts[plant.id][horizon])
        block["useful"] = any(block.get(h, {}).get("useful") for h in HORIZONS)
        out["plants"][plant.id] = block
    out["status"] = (
        "ok" if any(p["useful"] for p in out["plants"].values()) else "sem_ganho"
    )
    return out


# --------------------------------------------------------------------------- #
# Issue
# --------------------------------------------------------------------------- #


def _load_model(
    plant: Plant,
    horizon: str,
    eve: pd.Timestamp,
    models_dir: Path,
    *,
    fallback: bool = False,
) -> D1QuantileModel:
    model = D1QuantileModel.load(
        model_path(plant.id, horizon, models_dir, fallback=fallback)
    )
    trained = pd.Timestamp(model.meta["trained_through"])
    if trained > obs_cutoff(eve):  # a replay with this artifact would be hindsight
        raise RuntimeError(
            f"{plant.id} {horizon}: artifact trained through {trained} is newer than "
            f"the cutoff {obs_cutoff(eve)} of {eve.date()}; refit for that month first"
        )
    check_model_age(f"{plant.id} {horizon}", model.meta["trained_through"], eve)
    return model


def _load_fallback(
    plant: Plant, horizon: str, eve: pd.Timestamp, models_dir: Path
) -> D1QuantileModel | None:
    """The GFS-only twin, or ``None`` (logged): only needed if an extra NWP fails."""
    try:
        return _load_model(plant, horizon, eve, models_dir, fallback=True)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("%s %s: no usable GFS-only fallback: %s", plant.id, horizon, exc)
        return None


def live_morning_extra(
    locations: list, issue: pd.Timestamp, models: Sequence[str]
) -> dict[str, pd.DataFrame | None]:
    """Live runs (00z of D, versions 1/2) of the extra NWPs; ``None`` for a model that
    failed (logged): the horizon then falls back to GFS only."""
    out: dict[str, pd.DataFrame | None] = {}
    for model in models:
        try:
            out[model] = live_nwp_for_issue(
                locations, issue, lead_days=(0, 1), versions=VERSIONS, model=model
            )
        except (SourceError, ValueError) as exc:  # ValueError: schema/range check
            logger.warning("live %s unavailable: %s", model, exc)
            out[model] = None
    return out


def _history(
    plant: Plant,
    horizon: str,
    eve: pd.Timestamp,
    cache_dir: Path,
    morning_dir: Path,
) -> pd.DataFrame:
    """Out-of-sample raw quantiles before ``eve``: backtest seed + live morning log
    (hours without a stop only), issue dates on the eve's clock."""
    path = seed_path(plant.id, horizon, cache_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing; run plants_morning.py --stage evaluate"
        )
    parts = [pd.read_parquet(path)[SEED_COLUMNS]]
    lead = HORIZONS[horizon] - 1
    for logged in sorted(morning_dir.glob("morning_*.parquet")):
        issued = pd.read_parquet(logged)
        issued = issued[
            (issued["plant_id"] == plant.id)
            & (issued["lead_days"] == lead)
            & (issued["outage_mw"].fillna(0) == 0)
        ].rename(columns={"raw_q10": "q0.1", "raw_q50": "q0.5", "raw_q90": "q0.9"})
        issued = issued.assign(issue_date=issued["issue_date"] - pd.Timedelta(days=1))
        parts.append(issued[SEED_COLUMNS])
    history = pd.concat(parts, ignore_index=True)
    history = history.drop_duplicates(["issue_date", "hour"], keep="last")
    return history[history["issue_date"] < eve]


def issue_plant(
    plant: Plant,
    day: pd.Timestamp,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    models: dict[str, D1QuantileModel],
    history: dict[str, pd.DataFrame],
    previous: pd.DataFrame,
    outages: Any = (),
    *,
    extra_nwp: Mapping[str, pd.DataFrame | None] | None = None,
    fallbacks: Mapping[str, D1QuantileModel | None] | None = None,
) -> pd.DataFrame:
    """Both horizons of ``plant`` for the morning of ``day`` (D).

    ``extra_nwp``: live runs of the extra NWPs of the multi-NWP horizons (``None`` =
    the fetch failed); ``fallbacks``: horizon -> GFS-only twin, used for a horizon
    whose extra run is missing or has gaps (WARNING; the other is unaffected).
    """
    eve = day - pd.Timedelta(days=1)
    gen = gen[gen.index <= obs_cutoff(eve)].dropna()  # nothing after D-2 23:00
    issued_at = pd.Timestamp.now(tz="UTC")
    blocks, gaps = [], []
    for horizon, primary in models.items():
        model, frame = frame_or_fallback(
            f"{plant.id} {horizon}",
            primary,
            (fallbacks or {}).get(horizon),
            extra_nwp,
            lambda got, horizon=horizon: morning_frame(
                plant,
                gen,
                nwp,
                oni,
                horizon,
                issue_dates=pd.DatetimeIndex([eve]),
                drop_holes=False,
                extra_nwp=got,
            )[0],  # runs assert_point_in_time with the 06:30 bound
        )
        missing = [f for f in model.features if f not in frame.columns]
        if missing:
            raise RuntimeError(
                f"{plant.id}: artifact expects missing features {missing}"
            )
        nwp_cols = [f for f in model.features if f not in BASE_FEATURES]
        gap = None
        if frame[nwp_cols].isna().any().any():
            gap = f"{plant.id} {horizon}: live NWP has gaps -- refusing"
        elif frame[model.features].isna().any().any():
            gap = f"{plant.id} {horizon}: NaN features (short ONS history?)"
        if gap:  # this horizon only; the other may still be whole
            logger.warning("skipping %s", gap)
            gaps.append(gap)
            continue
        raw = model.predict(frame)
        hist = history[horizon].copy()
        hist["y"] = gen.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy()
        calibrated = conformalize(
            pd.concat([hist, pd.concat([frame, raw], axis=1)], ignore_index=True),
            make_calibrator(CALIBRATOR[plant.tech]),
        )
        interval = calibrated[calibrated["issue_date"] == eve]
        cap = plant.capacity_mw
        q50 = raw["q0.5"].clip(0, cap).to_numpy()
        hours = frame["hour"].to_numpy()
        target_time = frame["target_time"].to_numpy()
        block = pd.DataFrame(
            {
                "issue_date": day,
                "issued_at": issued_at,
                "plant_id": plant.id,
                "tech": plant.tech,
                "capacity_mw": cap,
                "horizon": horizon,
                "lead_days": HORIZONS[horizon] - 1,
                "hour": hours,
                "target_time": target_time,
                "target_date": day + pd.Timedelta(days=HORIZONS[horizon] - 1),
                "q10": interval["conf_lo"].clip(0, cap).to_numpy(),
                "q50": q50,
                "q90": interval["conf_hi"].clip(0, cap).to_numpy(),
                "raw_q10": raw["q0.1"].to_numpy(),
                "raw_q50": q50,
                "raw_q90": raw["q0.9"].to_numpy(),
                "persistence": frame["same_hour_d1"].to_numpy(),
                "nwp_version": effective_nwp_version(
                    select_version(
                        frame["target_time"], morning_time(eve), VERSIONS[0]
                    ).to_numpy(),
                    frame["older_run_used"].to_numpy(),
                    np.maximum(VERSIONS[1], frame["older_run_version"].to_numpy()),
                ),
                "model_sha256": model.meta["sha256"],
                "model_trained_through": model.meta["trained_through"],
                "calibrator": CALIBRATOR[plant.tech],
            }
        )
        prev = previous[previous["plant_id"] == plant.id].drop_duplicates("target_time")
        block = block.merge(
            prev[["target_time", "q50", "source"]].rename(
                columns={"q50": "prev_q50", "source": "prev_source"}
            ),
            on="target_time",
            how="left",
        )
        block["prev_q50"] = block["prev_q50"].astype(float)
        block["prev_source"] = block["prev_source"].fillna("").astype(str)
        blocks.append(block)
    if not blocks:
        raise LiveGapError("; ".join(gaps))
    issued = apply_outages(
        pd.concat(blocks, ignore_index=True), outages, plant, always=True
    )
    assert_publishable(plant.id, issued)
    return issued


def _previous(
    day: pd.Timestamp, plants: list[Plant], official_dir: Path, week_dir: Path
):
    """Previous emission per target hour: D+1 of the eve (today) and its week lead 2."""
    eve = day - pd.Timedelta(days=1)
    parts = []
    official = forecast_path(eve, official_dir)
    if official.exists():
        parts.append(pd.read_parquet(official).assign(source="d1_eve"))
    week = week_path(eve, week_dir)
    if week.exists():
        w = pd.read_parquet(week)
        parts.append(w[w["lead_days"] == 2].assign(source="week_d2"))
    if not parts:
        logger.warning(
            "no previous emission for %s: diff vs previous will be empty", eve.date()
        )
        return pd.DataFrame(columns=["plant_id", "target_time", "q50", "source"])
    cols = ["plant_id", "target_time", "q50", "source"]
    return pd.concat([p[cols] for p in parts], ignore_index=True)


def _morning_problems(
    plants: list[Plant], models_dir: Path, cache_dir: Path
) -> dict[str, str]:
    problems: dict[str, str] = {}
    for p in plants:
        missing = [
            f"no {h} model"
            for h in HORIZONS
            if not model_path(p.id, h, models_dir).exists()
        ] + [
            f"no {h} seed"
            for h in HORIZONS
            if not seed_path(p.id, h, cache_dir).exists()
        ]
        if missing:
            problems[p.id] = "; ".join(missing)
    return problems


def run(
    day: pd.Timestamp,
    plants: list[Plant],
    directory: Path = MORNING_DIR,
    *,
    cache_dir: Path = PLANT_CACHE_DIR,
    models_dir: Path = PLANT_MODELS_DIR,
    official_dir: Path = FORECAST_DIR,
    week_dir: Path = WEEK_DIR,
    outages_path: Path = OUTAGES_CONFIG,
) -> pd.DataFrame:
    path = morning_path(day, directory)
    if path.exists():  # locked: never re-issued
        logger.info("%s already issued — not re-issuing", path)
        return pd.read_parquet(path)
    eve = day - pd.Timedelta(days=1)
    plants = drop_unready(
        plants,
        _morning_problems(plants, models_dir, cache_dir),
        "morning",
        "To add the plant: `python scripts/plants_morning.py --stage evaluate` (all "
        "plants; rewrites morning_backtest.json) then `--stage refit --plant <id>`; "
        "see \"ADD A PLANT\" in config/plants.toml.",
    )
    refresh_plant_cache(plants, obs_cutoff(eve), cache_dir=cache_dir)
    series = {p.id: load_plant_series(p, cache_dir) for p in plants}
    stale = {
        i: s.index.max() for i, s in series.items() if s.index.max() < obs_cutoff(eve)
    }
    if stale:
        raise SystemExit(
            f"ONS published less than {obs_cutoff(eve)} for {stale} — retry later"
        )
    outages = load_outages(plants, outages_path)  # a bad schedule refuses to issue
    models = {
        p.id: {h: _load_model(p, h, eve, models_dir) for h in HORIZONS} for p in plants
    }
    fallbacks = {
        p.id: {
            h: _load_fallback(p, h, eve, models_dir)
            for h in HORIZONS
            if models[p.id][h].meta.get("nwp_extra")
        }
        for p in plants
    }
    history = {
        p.id: {h: _history(p, h, eve, cache_dir, directory) for h in HORIZONS}
        for p in plants
    }
    nwp = live_nwp_for_issue(
        [p.location for p in plants],
        morning_time(eve),
        lead_days=(0, 1),
        versions=VERSIONS,
    )
    wanted = sorted(
        {
            m
            for per_plant in models.values()
            for mod in per_plant.values()
            for m in mod.meta.get("nwp_extra", [])
        }
    )
    extra = (
        live_morning_extra([p.location for p in plants], morning_time(eve), wanted)
        if wanted
        else {}
    )
    oni = fetch_oni(cache_path=ONI_CACHE, refresh=True)
    previous = _previous(day, plants, official_dir, week_dir)
    forecast = issue_each(
        plants,
        lambda p: issue_plant(
            p,
            day,
            series[p.id],
            nwp,
            oni,
            models[p.id],
            history[p.id],
            previous,
            outages,
            extra_nwp=extra,
            fallbacks=fallbacks[p.id],
        ),
    )
    directory.mkdir(parents=True, exist_ok=True)
    if not write_parquet_once(forecast, path):  # lost a race with another run
        return pd.read_parquet(path)
    logger.info("issued %s (%d rows)", path, len(forecast))
    return forecast


def issue_each(
    plants: Sequence[Plant], issue: Callable[[Plant], pd.DataFrame]
) -> pd.DataFrame:
    """``issue(p)`` for every plant; a plant with a live gap is skipped (WARNING,
    its evening D+1 stands) so one bad grid point does not cost the others their
    morning. The write-once log then lacks that plant for the day."""
    blocks, skipped = [], []
    for plant in plants:
        try:
            blocks.append(issue(plant))
        except LiveGapError as exc:
            logger.warning("skipping %s: %s", plant.id, exc)
            skipped.append(str(exc))
    if not blocks:
        raise LiveGapError(f"no plant could be issued: {skipped}")
    return pd.concat(blocks, ignore_index=True)


def render_issue(payload: dict) -> str:
    lines = [
        f"Atualizacao da manha {payload['issue_date']}: status {payload['status']}"
    ]
    for pid, p in payload["plants"].items():
        for horizon in HORIZONS:
            h = p.get(horizon)
            if not h:
                continue
            e = h["energy_mwh"]
            lines.append(
                f"  {pid} {horizon}: {e['q50']} MWh (10/90: {e['q10']} / {e['q90']}), "
                f"vs anterior {h['diff_mwh']} MWh ({h['diff_pct']}%), "
                f"util={h['useful']}"
            )
    return "\n".join(lines)


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=FORTALEZA_TZ)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("nwp", "evaluate", "refit", "issue"), required=True
    )
    parser.add_argument("--config", type=Path, default=Path("config/plants.toml"))
    parser.add_argument("--plant", action="append", help="plant id (repeatable)")
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="--stage refit: promote the candidates even if the gate rejects them",
    )
    parser.add_argument("--date", help="replay a past morning D (needs --out)")
    parser.add_argument("--out", type=Path, help="replay directory (never the log)")
    parser.add_argument(
        "--recompute", action="store_true", help="ignore cached walk-forward preds"
    )
    args = parser.parse_args(argv)
    if args.date and (
        args.out is None
        or args.out.resolve() == MORNING_DIR.resolve()
        or ri.inside_log_tree(args.out)
    ):
        # A forecast written after its issue time is not prospective evidence.
        parser.error(
            "--date replays must go to --out, not data/forecasts/plants/morning"
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    plants = load_plants(args.config, args.plant)
    catalog = load_plants(args.config) if args.plant else None  # --plant: merge
    if args.stage == "nwp":
        nulls = d1_nwp(settings, plants).isna().mean().round(3)
        logger.info("NWP null share:\n%s", nulls)
    elif args.stage == "evaluate":
        print(
            stage_evaluate(settings, plants, recompute=args.recompute, catalog=catalog)
        )
    elif args.stage == "refit":
        stage_refit(settings, plants, force_promote=args.force_promote)
    else:
        now = _now()
        if args.date:
            day = pd.Timestamp(args.date)
        else:
            day = now.tz_localize(None).normalize()
            if now.hour >= DEADLINE_HOUR:
                # GitHub cron can fire hours late: an already issued morning is success
                if morning_path(day, MORNING_DIR).exists():
                    logger.info("%s: morning %s already issued", now, day.date())
                    return 0
                raise SystemExit(f"{now}: after {DEADLINE_HOUR}:00 BRT, window is over")
        if morning_time(day - pd.Timedelta(days=1)) > now:
            raise SystemExit(f"morning issue time is in the future ({now})")
        directory = args.out or MORNING_DIR
        forecast = run(day, plants, directory)
        backtest = (
            json.loads(BACKTEST_JSON.read_text()) if BACKTEST_JSON.exists() else None
        )
        payload = morning_payload(forecast, backtest, plants)
        write_text_atomic(
            directory / "latest.json",
            json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
        )
        print(render_issue(payload))
        if not args.out:  # replays never touch the published files
            refresh_outages_json(plants)
    return 0


if __name__ == "__main__":
    sys.exit(main())
