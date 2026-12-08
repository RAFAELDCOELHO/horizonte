#!/usr/bin/env python
"""Per-plant D+1: ONS plant series -> NWP -> walk-forward backtest -> artifacts.

Same protocol as the NE aggregate model (b) (``operational_d1.py``): issue at
D 13:00 BRT, target D+1 00-23 h, observations <= D-1 23:00, LightGBM quantile
model on GFS previous-runs NWP at the plant's own coordinates, trained from
2024-03, monthly refit from 2024-10, scored from 2025-01, production
calibrator per tech (``operational_d1.CALIBRATOR``). The plants come from
``config/plants.toml`` (add a plant = add a block there).

Stages (``--stage all`` runs them in order; ``--plant ID`` restricts, repeatable):

1. ``ons``      -- fill ``data/operational/plants/<id>.parquet`` from the ONS
                   monthly CSVs (a new plant backfills from 2024-01; ~70 MB per
                   month downloaded and discarded).
2. ``nwp``      -- Open-Meteo previous-runs cache at each plant's coordinates
                   (GFS + ECMWF IFS + ICON global, one folder per model).
3. ``evaluate`` -- walk-forward backtest; prints the per-plant table and writes
                   the out-of-sample seed that calibrates the live intervals.
                   With ``--plant`` only those plants change in ``backtest.json``
                   (the others stay byte for byte; an incompatible file is refused).
4. ``refit``    -- ``data/operational/models/plants/<id>.json.gz`` (this month),
                   plus ``<id>_gfs.json.gz``, the GFS-only fallback the daily issue
                   uses when IFS or ICON is missing for the day. Wind plants also get
                   the ensemble (``<id>_ensemble.json`` + ``<id>_ens_<member>.npz``,
                   needs torch), which passes the same promotion gate as the LightGBM
                   (``refit_ensemble``); ``refit-ensemble`` does only that.

The production model (b) is GFS + IFS + ICON since 2026-10-14
(``docs/results/multi_nwp.md``). ``plant_frame`` without ``extra_nwp`` stays GFS-only
(week, morning and the experiments).

Wind plants (``tech = "eol"``) use the recipe of ``docs/results/advanced_d1.md``:
4-leaf regularised trees with temporal early stopping (``models.d1.WIND_PARAMS``)
and a 14-day same-hour correction of the median (``recent_bias_correct``), selected
on 2024 and tested once on 2025-26. Solar keeps the default model. The correction
reads the model's uncorrected median of past days from
``data/operational/plants/raw_q50_<id>.parquet`` (backtest + one row per live issue).

Since 2026-10-14 the wind plants issue the mixture of tournament A
(``docs/results/sota_tournament_a.md``): 0.2 x that LightGBM + 0.8 x the mean of Analog
Ensemble, N-HiTS and TFT (``models.d1_ensemble``), each member corrected by its own
history ``raw_q50_<id>_<member>.parquet``. ``evaluate`` walks the members forward month
by month (``--workers N`` processes, cached in ``data/processed``; ``--no-ensemble``
= LightGBM only) and writes the mixture into the calibration seed and
``backtest.json``; ``refit`` trains them and writes the artifacts.

    PYTHONPATH=src:scripts python scripts/plants_d1.py --stage all
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from operational_d1 import (
    ARCHIVE_DIR,
    BASE_FEATURES,
    CALIBRATOR,
    MODELS_DIR,
    NWP_TRAIN_START,
    ONI_CACHE,
    TEST_START,
    WARMUP_START,
    assert_fresh_run_share,
    assert_nwp_complete,
    cached_walk_forward,
    fit_month_model,
    make_calibrator,
    nwp_root,
    prune_archive,
    refit_artifact,
    score,
)

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.io import write_parquet_atomic, write_text_atomic
from data.operational import (
    NWP_FEATURE_PREFIX,
    NwpSpec,
    assert_point_in_time,
    build_d1_frame,
    issue_time,
    obs_cutoff,
)
from data.plants import (
    PLANT_CACHE_DIR,
    Plant,
    load_plant_series,
    load_plants,
    plant_clearsky,
    refresh_plant_cache,
)
from data.sources.enso import fetch_oni
from data.sources.open_meteo import live_nwp_for_issue, load_nwp
from evaluation.promotion import gate_ensemble, summary_line, write_card
from evaluation.shadow_reuse import member_data_sha256, why_not_reusable
from models import d1_ensemble as de
from models.d1 import (
    WIND_BIAS,
    WIND_EARLY_STOPPING,
    WIND_PARAMS,
    D1QuantileModel,
    conformalize,
    git_sha,
    recent_bias_correct,
    skew_guard,
)

logger = logging.getLogger("plants_d1")

PLANT_MODELS_DIR = MODELS_DIR / "plants"
NWP_FIRST_YEAR = 2024
# Production NWP: GFS (``plant_frame``'s ``nwp``) + these (``extra_nwp``).
EXTRA_NWP_MODELS: tuple[str, ...] = ("ecmwf_ifs025", "icon_global")
# Archive gaps (IFS wind starts 2024-03-07, a few ICON hours are null) are dropped
# from training/backtest; more than this share means a stale cache, not a gap.
MAX_DROPPED_SHARE = 0.03
SEED_COLUMNS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]


def model_path(
    plant_id: str, models_dir: Path | None = None, *, fallback: bool = False
) -> Path:
    """Artifact of a plant; ``fallback`` = the GFS-only twin (``<id>_gfs``)."""
    stem = f"{plant_id}_gfs" if fallback else plant_id
    return (models_dir or PLANT_MODELS_DIR) / f"{stem}.json.gz"


def seed_path(plant_id: str, cache_dir: Path | None = None) -> Path:
    """Backtest out-of-sample quantiles that seed the live calibrator."""
    return (cache_dir or PLANT_CACHE_DIR) / f"calib_seed_{plant_id}.parquet"


RAW_Q50_COLUMNS = ["issue_date", "hour", "target_time", "q0.5"]


def raw_q50_path(
    plant_id: str, cache_dir: Path | None = None, member: str | None = None
) -> Path:
    """The model's uncorrected median per (issue day, hour): backtest + live issues.

    The daily issue publishes the *corrected* median, so the correction's own input
    (the model's error of past days) is kept here, apart from the locked log.
    ``member``: the ensemble member's own history (``raw_q50_<id>_<member>.parquet``);
    each member is corrected by its own past errors, not the LightGBM's."""
    stem = f"raw_q50_{plant_id}" + (f"_{member}" if member else "")
    return (cache_dir or PLANT_CACHE_DIR) / f"{stem}.parquet"


def recipe(plant: Plant) -> dict | None:
    """Training/correction recipe of a plant: wind = ``docs/results/advanced_d1.md``;
    ``None`` (solar: never validated) = the default model, no correction."""
    if plant.tech != "eol":
        return None
    return {
        "params": WIND_PARAMS,
        "early_stopping": WIND_EARLY_STOPPING,
        "bias": WIND_BIAS,
    }


def apply_bias(plant: Plant, preds: pd.DataFrame, bias: dict | None) -> pd.DataFrame:
    """``recent_bias_correct`` with the recipe's settings (no-op for ``None``)."""
    if not bias:
        return preds
    return recent_bias_correct(
        preds, plant.capacity_mw, k=bias["k"], beta=bias["beta"], mode=bias["mode"]
    )


# --------------------------------------------------------------------------- #
# Dataset (shared by backtest, refit and the daily issue)
# --------------------------------------------------------------------------- #


def plant_frame(
    plant: Plant,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    *,
    issue_dates: pd.DatetimeIndex | None = None,
    lead_days: int = 1,
    nwp_issue: Callable[[pd.Series], pd.Series] | None = None,
    nwp_versions: tuple[int, int] | None = None,
    extra_nwp: Mapping[str, pd.DataFrame] | None = None,
    nwp_specs: Sequence[NwpSpec] = (),
) -> tuple[pd.DataFrame, list[str]]:
    """D+``lead_days`` rows of ``plant`` (all history, or just ``issue_dates``).

    ``nwp_issue``/``nwp_versions``: see ``build_d1_frame`` (morning update).
    ``extra_nwp``: other NWPs ({model: frame}); their columns join the feature list.

    Passes the point-in-time gate before returning: nothing downstream (training,
    backtest, issue) can see a frame whose provenance leaks past D-1 23:00.
    """
    gen = gen.dropna()
    if issue_dates is None:
        first = gen.index.min().tz_localize(None).normalize() + pd.Timedelta(days=8)
        last = gen.index.max().tz_localize(None).normalize() - pd.Timedelta(
            days=lead_days
        )
        issue_dates = pd.date_range(first, last, freq="D")
    end = max(gen.index.max(), issue_time(issue_dates.max())) + pd.Timedelta(
        days=lead_days + 1
    )
    grid = pd.date_range(gen.index.min(), end, freq="1h")
    frame, prov = build_d1_frame(
        gen,
        issue_dates,
        clearsky=plant_clearsky(plant, grid),
        oni=oni,
        nwp=nwp,
        nwp_sites=[plant.id],
        lead_days=lead_days,
        nwp_issue=nwp_issue,
        nwp_versions=nwp_versions,
        extra_nwp=extra_nwp,
        nwp_specs=nwp_specs,
    )
    if nwp_issue is None:
        assert_point_in_time(frame, prov)
    else:  # morning update: the NWP bound is 06:30, not 13:00
        assert_point_in_time(frame, prov, nwp_bound=nwp_issue)
    nwp_cols = [c for c in frame.columns if c.startswith(NWP_FEATURE_PREFIX)]
    return frame, [*BASE_FEATURES, *nwp_cols]


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #


def today_cutoff() -> pd.Timestamp:
    now = pd.Timestamp.now(tz=FORTALEZA_TZ)
    return obs_cutoff(now.tz_localize(None).normalize())


def stage_ons(plants: list[Plant], local_dir: Path | None = None) -> None:
    refresh_plant_cache(plants, today_cutoff(), local_dir=local_dir)


def stage_nwp(settings: Settings, plants: list[Plant]) -> pd.DataFrame:
    years = range(NWP_FIRST_YEAR, pd.Timestamp.now().year + 1)
    return load_nwp([p.location for p in plants], list(years), root=nwp_root(settings))


def stage_nwp_extra(
    settings: Settings,
    plants: list[Plant],
    models: tuple[str, ...] = EXTRA_NWP_MODELS,
) -> dict[str, pd.DataFrame]:
    """Previous-runs cache of the extra NWPs, ``data/raw/open_meteo/<model>/``."""
    years = list(range(NWP_FIRST_YEAR, pd.Timestamp.now().year + 1))
    locations = [p.location for p in plants]
    return {
        model: load_nwp(
            locations,
            years,
            root=settings.raw_dir / "open_meteo" / model,
            model=model,
        )
        for model in models
    }


def live_extra_nwp(
    locations: list,
    issue: pd.Timestamp,
    models: Sequence[str],
) -> dict[str, pd.DataFrame | None]:
    """Live runs of the extra NWPs; ``None`` for a model that failed (logged).

    The caller decides what a missing model means (the daily issue falls back to
    the GFS-only artifact); nothing here swallows a failure silently.
    """
    out: dict[str, pd.DataFrame | None] = {}
    for model in models:
        try:
            out[model] = live_nwp_for_issue(locations, issue, model=model)
        except (SourceError, ValueError) as exc:  # ValueError: schema/range check
            logger.warning("live %s unavailable: %s", model, exc)
            out[model] = None
    return out


def complete_rows(frame: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Drop observed rows (from ``NWP_TRAIN_START``) with an NWP archive gap (logged).

    Raises when the dropped share exceeds ``MAX_DROPPED_SHARE``: a whole stale or
    truncated cache must not pass for "a few gaps". Same limit for the rows the older
    run rescued (``assert_fresh_run_share``).
    """
    cols = [f for f in feats if f.startswith(NWP_FEATURE_PREFIX)]
    # Rows before NWP_TRAIN_START are never trained on (the archives start later).
    observed = frame["y"].notna() & (frame["issue_date"] >= NWP_TRAIN_START)
    gaps = observed & frame[cols].isna().any(axis=1)
    share = gaps.sum() / max(observed.sum(), 1)
    if share > MAX_DROPPED_SHARE:
        raise RuntimeError(
            f"NWP archive gaps in {share:.1%} of the observed rows "
            f"(> {MAX_DROPPED_SHARE:.0%}); reload the NWP caches (--stage nwp)"
        )
    assert_fresh_run_share(frame, observed, "NWP")
    if gaps.any():
        logger.info("dropping %d observed rows with NWP archive gaps", gaps.sum())
    return frame[~gaps]


def fit_plant_model(
    frame: pd.DataFrame, features: list[str], month: pd.Timestamp, plant: Plant
) -> D1QuantileModel:
    """The model of ``month`` for ``plant``: same training rows as
    ``operational_d1.fit_month_model`` (targets <= D-1 23:00 of the month's first
    issue day), with the plant's recipe (default model for solar)."""
    rec = recipe(plant)
    if rec is None:
        return fit_month_model(frame, features, NWP_TRAIN_START, month)
    train = frame[
        (frame["issue_date"] >= NWP_TRAIN_START)
        & (frame["target_time"] <= obs_cutoff(month))
    ]
    logger.info("  fit for %s: %d rows", month.date(), len(train))
    assert_nwp_complete(train, features)
    return D1QuantileModel(features, params=rec["params"]).fit(
        train, early_stopping=rec["early_stopping"]
    )


def plant_walk_forward(
    frame: pd.DataFrame, features: list[str], plant: Plant
) -> pd.DataFrame:
    """Monthly-refit test rows with the model's raw q0.1/q0.5/q0.9 (no correction,
    no calibration), from the conformal warm-up month on."""
    out = []
    last_month = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        model = fit_plant_model(frame, features, month, plant)
        out.append(pd.concat([test, model.predict(test)], axis=1))
    return pd.concat(out)


def cached_plant_walk_forward(
    settings: Settings,
    name: str,
    frame: pd.DataFrame,
    features: list[str],
    plant: Plant,
    *,
    recompute: bool,
) -> pd.DataFrame:
    """``plant_walk_forward`` cached like ``operational_d1.cached_walk_forward``; the
    key covers the features AND the recipe (a changed recipe recomputes)."""
    path = settings.processed_dir / f"operational_d1_preds_{name}.parquet"
    blob = json.dumps([list(features), recipe(plant)], sort_keys=True)
    key = hashlib.sha256(blob.encode()).hexdigest()[:16]
    if path.exists() and not recompute:
        cached = pd.read_parquet(path)
        stamp, cached.attrs = cached.attrs.get("features_sha"), {}
        if stamp == key and cached["issue_date"].max() == frame["issue_date"].max():
            return cached
    preds = plant_walk_forward(frame, features, plant)
    stamped = preds.copy()
    stamped.attrs = {"features_sha": key}
    write_parquet_atomic(stamped, path, index=None)
    return preds


def write_raw_q50(
    plant_id: str,
    raw: pd.DataFrame,
    cache_dir: Path | None,
    member: str | None = None,
) -> None:
    """Backtest medians of the model into ``raw_q50_<id>.parquet``; live rows issued
    after the backtest's last issue day (appended by ``forecast_plants``) are kept."""
    path = raw_q50_path(plant_id, cache_dir, member)
    fresh = raw[RAW_Q50_COLUMNS].reset_index(drop=True)
    if path.exists():
        old = pd.read_parquet(path)
        fresh = pd.concat(
            [fresh, old[old["issue_date"] > fresh["issue_date"].max()]],
            ignore_index=True,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(fresh, path, index=None)


# --------------------------------------------------------------------------- #
# Wind ensemble (docs/results/sota_tournament_a.md, section "promovido")
# --------------------------------------------------------------------------- #

FORECAST_DIR = Path(
    "data/forecasts/plants"
)  # locked logs (forecast_plants.FORECAST_DIR)


def ensemble_plant(plant: Plant) -> bool:
    """Wind plants run the ensemble (the tournament's recipe); solar never did."""
    return recipe(plant) is not None


def _month_task(args: tuple) -> tuple[pd.Timestamp, dict[str, pd.DataFrame]]:
    month, payload = args[0], args[1:]
    return month, de.fit_predict_month(*payload)


def ensemble_walk_forward(
    settings: Settings,
    plant: Plant,
    frame: pd.DataFrame,
    features: list[str],
    gen: pd.Series,
    *,
    workers: int = 1,
    recompute: bool = False,
) -> dict[str, pd.DataFrame]:
    """Raw q0.1/q0.5/q0.9 of every member over the walk-forward months, indexed like
    ``frame``. Each month is fitted exactly as the monthly refit does and predicted with
    the function the daily issue uses (one code path, so the backtest is the serve).

    Cached per (plant, month) in ``data/processed``; a month is recomputed only when the
    cache lacks any of its rows (a month in progress grows, the others never do).
    The tournament saved only the final bias-corrected blend, not the members' raw
    medians (which the bias history needs), so these are recomputed once and checked
    against ``data/processed/sota_a/final_mix_*`` (see the report)."""
    path = (
        settings.processed_dir
        / f"operational_d1_preds_plant_{plant.id}_ensemble.parquet"
    )
    key = hashlib.sha256(
        json.dumps([features, de.CONFIGS, de.SCHEMA], sort_keys=True).encode()
    ).hexdigest()[:16]
    cache = pd.DataFrame()
    if path.exists() and not recompute:
        cache = pd.read_parquet(path)
        cache = cache[
            cache["key"] == key
        ]  # a changed config or feature list recomputes
    cols = list(dict.fromkeys([*de.required_columns(plant.id), *features]))
    tasks, last_month = [], frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        have = (
            cache.loc[cache["row"].isin(test.index), "row"].nunique()
            if len(cache)
            else 0
        )
        if have == len(test):
            continue
        cutoff = obs_cutoff(month)
        train = frame[
            (frame["issue_date"] >= NWP_TRAIN_START) & (frame["target_time"] <= cutoff)
        ]
        tasks.append(
            (
                month,
                train[cols],
                test[cols],
                gen,
                plant.id,
                plant.capacity_mw,
                cutoff,
                features,
            )
        )
    logger.info(
        "%s: ensemble walk-forward, %d month(s) to compute", plant.id, len(tasks)
    )
    fresh = []
    if tasks:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_month_task, tasks))
        else:
            results = [_month_task(t) for t in tasks]
        for month, preds in results:
            test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
            wide = pd.concat(
                {n: preds[n].set_axis(test.index) for n in de.MEMBERS}, axis=1
            )
            wide.columns = [f"{n}:{q}" for n, q in wide.columns]
            wide.insert(0, "row", test.index)
            wide.insert(1, "key", key)
            fresh.append(wide.reset_index(drop=True))
        stale = cache["row"].isin(pd.concat(fresh)["row"]) if len(cache) else None
        merged = pd.concat(
            [cache[~stale] if stale is not None else cache, *fresh], ignore_index=True
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(merged, path, index=None)
        cache = merged
    cache = cache.drop_duplicates("row", keep="last").set_index("row")
    return {
        n: cache.loc[:, [f"{n}:{q}" for q in de.Q3]]
        .set_axis(de.Q3, axis=1)
        .reindex(frame.index)
        for n in de.MEMBERS
    }


def mix_with_members(
    plant: Plant,
    prod: pd.DataFrame,
    members_raw: Mapping[str, pd.DataFrame],
    bias: dict | None,
    cache_dir: Path | None,
    *,
    write_history: bool,
) -> pd.DataFrame:
    """``prod`` (LightGBM, bias-corrected, with ``y``) mixed with the members: each
    member gets its own history of uncorrected medians and the same correction.

    Rows are mixed with the members that exist there (row without any = LightGBM)."""
    meta = prod[["issue_date", "hour", "target_time", "y"]]
    corrected = {}
    for name, raw in members_raw.items():
        full = pd.concat([meta, raw.reindex(prod.index)], axis=1)
        if write_history:
            write_raw_q50(plant.id, full, cache_dir, member=name)
        corrected[name] = apply_bias(plant, full, bias).reindex(prod.index)
    mixed = prod.copy()
    mixed[de.Q3] = de.mix_rows(
        prod[de.Q3].to_numpy(float),
        {n: c[de.Q3].to_numpy(float) for n, c in corrected.items()},
    )
    return mixed


def evaluate_plant(
    settings: Settings,
    plant: Plant,
    nwp: pd.DataFrame,
    oni: pd.Series,
    *,
    recompute: bool = False,
    cache_dir: Path | None = None,
    extra_nwp: Mapping[str, pd.DataFrame] | None = None,
    write_seed: bool = True,
    previous: bool = False,
    ensemble: bool = False,
    workers: int = 1,
) -> dict:
    """Backtest of one plant. ``extra_nwp``: production (GFS + extras) with the plant's
    recipe, cached as ``plant_<id>_b_adv``; without it the GFS-only default model,
    cached as ``plant_<id>_b`` (also read by ``plants_morning``). ``previous`` +
    ``extra_nwp``: the model before the recipe (default params, no correction),
    cached as ``plant_<id>_b_mnwp`` -- the reference row of the report.
    ``ensemble`` (wind, with ``extra_nwp``): the production mixture of
    ``docs/results/sota_tournament_a.md`` (0.2 LightGBM + 0.8 mean of Analog Ensemble,
    N-HiTS, TFT, each bias-corrected); ``rmse_mw`` of its median joins the result."""
    gen = load_plant_series(plant, cache_dir or PLANT_CACHE_DIR)
    frame, feats = plant_frame(plant, gen, nwp, oni, extra_nwp=extra_nwp)
    if extra_nwp:
        frame = complete_rows(frame, feats)
    advanced = bool(extra_nwp) and not previous
    if advanced:
        raw = cached_plant_walk_forward(
            settings,
            f"plant_{plant.id}_b_adv",
            frame,
            feats,
            plant,
            recompute=recompute,
        )
        if write_seed:
            write_raw_q50(plant.id, raw, cache_dir)
        bias = (recipe(plant) or {}).get("bias")
        raw = apply_bias(plant, raw, bias)
        if ensemble and ensemble_plant(plant):
            members = ensemble_walk_forward(
                settings, plant, frame, feats, gen, workers=workers, recompute=recompute
            )
            raw = mix_with_members(
                plant, raw, members, bias, cache_dir, write_history=write_seed
            )
    else:
        raw = cached_walk_forward(
            settings,
            f"plant_{plant.id}_b_mnwp" if extra_nwp else f"plant_{plant.id}_b",
            frame,
            feats,
            NWP_TRAIN_START,
            recompute=recompute,
        )
    if write_seed:
        seed = seed_path(plant.id, cache_dir)
        seed.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(raw[SEED_COLUMNS].reset_index(drop=True), seed, index=None)
    preds = {"model_b": conformalize(raw, make_calibrator(CALIBRATOR[plant.tech]))}
    result = score(plant.tech, frame, preds, capacity=plant.capacity_mw)
    scored = raw[
        (raw["issue_date"] >= TEST_START) & raw["y"].notna() & raw["q0.5"].notna()
    ]
    result["rmse_mw"] = float(np.sqrt(((scored["y"] - scored["q0.5"]) ** 2).mean()))
    return result


def _f(value: float | None, digits: int = 3) -> str:
    return "—" if value is None or np.isnan(value) else f"{value:.{digits}f}"


def render(
    plants: list[Plant],
    results: dict[str, dict],
    baseline: dict[str, dict] | None = None,
    previous: dict[str, dict] | None = None,
) -> str:
    """Production table; ``baseline`` (GFS-only default model) and ``previous`` (before
    the wind recipe) add a reference row per plant."""
    what = "GFS + IFS + ICON" if baseline else "GFS"
    lines = [
        f"# Per-plant D+1 walk-forward (model b: LGBM quantile + {what} NWP)",
        "",
        "Issue D 13:00 BRT, target D+1 00-23 h, obs <= D-1 23:00; scored on issue",
        "days >= 2025-01-01. Skill = 1 - RMSE/RMSE(persistence = same hour D-1), 95%",
        "day-block bootstrap CI. CRPS is divided by the plant's capacity (MW in",
        "config); persistence CRPS is the same-function reference. Coverage = 80%",
        "central interval after online conformal calibration (solar: daytime only).",
        "",
        "| plant | tech | MW | days | skill vs persist. (95% CI) | "
        "clim. skill vs persist. | "
        "CRPS/cap | persist. CRPS/cap | CRPSS | cover 80% (raw) | width/cap |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for plant in plants:
        for label, source in (
            ("", results),
            (" (previous model)", previous or {}),
            (" (GFS only)", baseline or {}),
        ):
            if plant.id not in source:
                continue
            res = source[plant.id]
            b, clim, pers = (
                res["rows"]["model_b"],
                res["rows"]["climatology"],
                res["rows"]["persistence"],
            )
            lo, hi = b["skill_ci"]
            lines.append(
                f"| {plant.id}{label} | {plant.tech} | {plant.capacity_mw:g} | "
                f"{res['n_days']} | "
                f"{_f(b['skill'])} ({_f(lo)}, {_f(hi)}) | {_f(clim['skill'])} | "
                f"{_f(b['crps'], 4)} | {_f(pers['crps'], 4)} | {_f(b['crpss'])} | "
                f"{_f(b['cover'])} ({_f(b['cover_raw'])}) | {_f(b['width'], 3)} |"
            )
    return "\n".join(lines) + "\n"


BACKTEST_JSON = Path("data/operational/plants/backtest.json")  # read by build_site


def backtest_summary(results: dict[str, dict]) -> dict:
    """Per-plant model (b) backtest, in the shape the site's plant cards read."""
    out = {}
    for plant_id, r in results.items():
        b = r["rows"]["model_b"]
        out[plant_id] = {
            "n_days": int(r["n_days"]),
            "from": f"{r['range'][0]:%Y-%m-%d}",
            "to": f"{r['range'][1]:%Y-%m-%d}",
            "skill": float(b["skill"]),
            "skill_ci": [float(b["skill_ci"][0]), float(b["skill_ci"][1])],
            "coverage": float(b["cover"]),
            "crpss": float(b["crpss"]),
            **({"rmse_mw": float(r["rmse_mw"])} if "rmse_mw" in r else {}),
        }
    return {"plants": out}


def load_backtest_plants(
    path: Path, header: Mapping, required: Collection[str]
) -> dict[str, dict]:
    """Plants already in a per-plant backtest file (``{}`` if it does not exist).

    ``header`` is the file's payload without ``plants`` (versions, parameters) and
    ``required`` the keys every plant entry carries. Anything else is refused: a
    partial ``--plant`` run must never mix its plant into a file written by another
    version or with other parameters."""
    if not path.exists():
        return {}
    why, want = None, json.loads(json.dumps(dict(header)))
    try:
        old = json.loads(path.read_text())
    except ValueError as exc:
        why = f"it is not valid JSON ({exc})"
    else:
        if not isinstance(old, dict) or not isinstance(old.get("plants"), dict):
            why = "it has no `plants` mapping"
        elif {k: v for k, v in old.items() if k != "plants"} != want:
            why = f"its header differs from the current one {want}"
        elif any(
            not isinstance(v, dict) or not set(required) <= set(v)
            for v in old["plants"].values()
        ):
            why = f"a plant entry lacks some of {sorted(required)}"
    if why:
        raise SystemExit(
            f"{path}: {why}; refusing to mix a single plant into it. Run "
            "--stage evaluate without --plant to rewrite the whole file."
        )
    return old["plants"]


def merge_plants(
    old: Mapping[str, dict], fresh: Mapping[str, dict], order: Sequence[str]
) -> dict[str, dict]:
    """``old`` with ``fresh`` plants replaced or added; other entries untouched.
    ``order`` (config order) comes first, as a full run would write it."""
    both = {**old, **fresh}
    ids = [i for i in order if i in both] + [i for i in both if i not in order]
    return {i: both[i] for i in ids}


BACKTEST_REQUIRED = ("n_days", "from", "to", "skill", "skill_ci", "coverage", "crpss")


def stage_evaluate(
    settings: Settings,
    plants: list[Plant],
    *,
    recompute: bool = False,
    ensemble: bool = False,
    workers: int = 1,
    catalog: Sequence[Plant] | None = None,
) -> str:
    """``catalog`` (every configured plant) = a ``--plant`` run: only ``plants``
    change in ``backtest.json``, the rest stays as it is. ``None``: the file holds
    exactly ``plants``."""
    old = (  # checked first: a refusal must not cost a backtest
        load_backtest_plants(BACKTEST_JSON, {}, BACKTEST_REQUIRED)
        if catalog is not None
        else {}
    )
    nwp = stage_nwp(settings, plants)
    extra = stage_nwp_extra(settings, plants)
    oni = fetch_oni(cache_path=ONI_CACHE)
    results, baseline, previous = {}, {}, {}
    for plant in plants:
        logger.info("backtest %s", plant.id)
        results[plant.id] = evaluate_plant(
            settings,
            plant,
            nwp,
            oni,
            recompute=recompute,
            extra_nwp=extra,
            ensemble=ensemble,
            workers=workers,
        )
        if recipe(plant):  # the multi-NWP default model, for reference
            previous[plant.id] = evaluate_plant(
                settings,
                plant,
                nwp,
                oni,
                recompute=recompute,
                extra_nwp=extra,
                write_seed=False,
                previous=True,
            )
        # GFS-only: the reference row, and the cache plants_morning reads.
        baseline[plant.id] = evaluate_plant(
            settings, plant, nwp, oni, recompute=recompute, write_seed=False
        )
    summary = backtest_summary(results)
    if catalog is not None:
        summary = {
            "plants": merge_plants(old, summary["plants"], [p.id for p in catalog])
        }
    BACKTEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(BACKTEST_JSON, json.dumps(summary, indent=1) + "\n")
    return render(plants, results, baseline, previous)


def emitted_shas(plant_id: str, log_dir: Path) -> set[str]:
    """Every ``model_sha256`` a locked forecast of ``plant_id`` was issued with."""
    out: set[str] = set()
    for logged in Path(log_dir).glob("D+1_*.parquet"):
        df = pd.read_parquet(logged, columns=["plant_id", "model_sha256"])
        out |= set(df.loc[df["plant_id"] == plant_id, "model_sha256"])
    return out


def archive_outgoing_ensemble(
    plant_id: str, models_dir: Path, archive_dir: Path, log_dir: Path
) -> list[Path]:
    """Before a refit overwrites the members, copy the outgoing ones to ``archive_dir``
    by sha256 *only if they issued a locked log* (any subset of the three counts: a
    degraded day logs the sha of the members it used). Weights cost 3-4 MB per plant
    per month; a set that never issued anything is not evidence worth keeping.

    The archive is bounded by :func:`prune_ensemble_archive` (the refit calls it once
    the new manifest is written)."""
    path = de.manifest_path(models_dir, plant_id)
    if not path.exists():
        return []
    old = json.loads(path.read_text())
    shas = {n: e["sha256"] for n, e in old["members"].items()}
    # a kept ensemble (rejected refit) was mixed with more than one LightGBM over time
    prods = [old.get("prod_sha256", ""), *old.get("prod_sha256_before", [])]
    emitted = emitted_shas(plant_id, log_dir)
    subsets = [
        c
        for r in range(1, len(shas) + 1)
        for c in itertools.combinations(sorted(shas), r)
    ]
    if not any(
        de.ensemble_sha256(prod, {n: shas[n] for n in c}) in emitted
        for prod in prods
        for c in subsets
    ):
        logger.info(
            "%s: outgoing ensemble never issued a log -- not archived", plant_id
        )
        return []
    copied = []
    for name, entry in old["members"].items():
        src = Path(models_dir) / entry["file"]
        dest = Path(archive_dir) / f"{plant_id}_ens_{name}_{entry['sha256'][:12]}.npz"
        if src.exists() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            copied.append(dest)
    tag = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    manifest_copy = Path(archive_dir) / f"{plant_id}_ensemble_{tag}.json"
    if not manifest_copy.exists():
        shutil.copyfile(path, manifest_copy)
        copied.append(manifest_copy)
    return copied


def prune_ensemble_archive(
    plant_id: str, models_dir: Path, archive_dir: Path, *, dry_run: bool = False
) -> list[Path]:
    """Keep the newest ``ARCHIVE_KEEP`` archived npz per member and manifest copies per
    plant; never a sha the *current* manifest of ``plant_id`` references (members,
    LightGBM, the manifest itself). Returns what was (``dry_run``: would be) deleted."""
    path = de.manifest_path(models_dir, plant_id)
    keep = [hashlib.sha256(path.read_bytes()).hexdigest()] if path.exists() else []
    if path.exists():
        cur = json.loads(path.read_text())
        keep += [e["sha256"] for e in cur["members"].values()]
        keep.append(cur.get("prod_sha256", ""))
    names = {f"{plant_id}_ens_{n}" for n in de.MEMBERS} | {f"{plant_id}_ensemble"}
    return prune_archive(archive_dir, names=names, protect=keep, dry_run=dry_run)


def _ensemble_pair(
    plant: Plant,
    rows: pd.DataFrame,
    features: list[str],
    gen: pd.Series,
    active: Mapping[str, de.Member],
    trained_through: pd.Timestamp,
    libs: Mapping[str, str] | None = None,
    report: dict[str, str] | None = None,
):
    """``score_pair`` for :func:`promotion.gate_ensemble`: the served mixture
    (``mix_with_members``) of the candidate's *shadow* and of the active members on the
    same out-of-sample rows. The shadow is the refit's recipe retrained with the cutoff
    at the active's ``trained_through`` (the same rows); both mixtures share one
    LightGBM component, a shadow trained at that cutoff too, so only the members
    differ. Bias corrections use the history inside the window, for both alike.

    A shadow member that would be the active one (``shadow_reuse``: same training
    rows, cfg, cutoff and library versions) is the active member, not retrained;
    ``report`` gets ``{member: "reaproveitado" | "retreinado: why"}``."""
    bias = (recipe(plant) or {})["bias"]

    def score(seg: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        train = rows[
            (rows["issue_date"] >= NWP_TRAIN_START)
            & (rows["target_time"] <= trained_through)
        ]
        data_sha = member_data_sha256(train, gen, plant.id, trained_through, features)
        shadow = {}
        for n in de.MEMBERS:
            why = (
                why_not_reusable(
                    active[n], libs, data_sha256=data_sha, cutoff=trained_through
                )
                if n in active
                else "membro ativo ausente"
            )
            if why is None:
                shadow[n] = active[n]
                logger.info("  shadow %s %s: o próprio artefato ativo", plant.id, n)
            else:
                logger.info("  shadow %s %s: retreinado (%s)", plant.id, n, why)
                shadow[n] = de.fit_member(
                    n, train, gen, plant.id, trained_through, features=features
                )
            if report is not None:
                report[n] = "reaproveitado" if why is None else f"retreinado: {why}"
        lgbm = fit_plant_model(
            rows, features, trained_through + pd.Timedelta(hours=1), plant
        )
        base = seg[["issue_date", "hour", "target_time", "y"]].join(lgbm.predict(seg))
        prod = apply_bias(plant, base, bias)
        out = []
        for members in (shadow, active):
            raw = {
                n: de.predict_member(m, seg, gen, plant.id, plant.capacity_mw)
                for n, m in members.items()
            }
            mixed = mix_with_members(plant, prod, raw, bias, None, write_history=False)
            out.append(mixed.loc[seg.index, de.Q3].to_numpy(float))
        return out[0], out[1]

    return score


def gate_ensemble_refit(
    plant: Plant,
    rows: pd.DataFrame,
    features: list[str],
    gen: pd.Series,
    cutoff: pd.Timestamp,
    models_dir: Path,
    *,
    seed: pd.DataFrame | None = None,
    force: bool = False,
) -> dict:
    """Promotion gate of the ensemble of ``plant`` (``promotion.gate_ensemble``) against
    the one in ``models_dir``. Path chosen: a real shadow, i.e. one more fit of the
    three members per wind plant (the refit's cost again, ~2 min each here; a member
    that would be the active one is reused, see ``_ensemble_pair``), not the
    walk-forward predictions of ``--stage evaluate``: the refit produces no
    out-of-sample predictions of its own and the monthly job does not run that stage
    for the D+1 plants. The active ensemble is not retrained: its members are loaded
    and predict the window."""
    kw = {
        "frame": rows,
        "cutoff": cutoff,
        "make_calibrator": lambda: make_calibrator(CALIBRATOR[plant.tech]),
        "seed": seed,
        "force": force,
    }
    path = de.manifest_path(models_dir, plant.id)
    if not path.exists():
        return gate_ensemble(active_tt=None, score_pair=None, **kw)
    active, skipped = de.load_ensemble(models_dir, plant.id)
    manifest = json.loads(path.read_text()) if not skipped else {}
    tt = pd.Timestamp(manifest.get("trained_through", cutoff))
    report: dict[str, str] = {}
    decision = gate_ensemble(
        active_tt=tt,
        active_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        unusable="; ".join(f"{n}: {why}" for n, why in skipped.items()) or None,
        score_pair=_ensemble_pair(
            plant, rows, features, gen, active, tt, manifest.get("libs"), report
        ),
        **kw,
    )
    if report:  # the shadow was scored: the gate's reader must know what it was
        decision["shadow"] = report
    return decision


def _ensemble_meta(
    plant: Plant,
    train: pd.DataFrame,
    members: Mapping[str, de.Member],
    month: pd.Timestamp,
    prod_sha: str,
    decision: dict,
) -> dict:
    """Manifest of the ensemble: how it is mixed, what it was trained on (the model
    card's facts, as ``D1QuantileModel.save`` records them) and the gate's decision."""
    cutoff = obs_cutoff(month)
    used = train[train["y"].notna() & (train["scale"] > 0)]
    cols = de.nn_cov_cols(plant.id)
    return {
        "issue_month": str(month.date()),
        "trained_through": str(cutoff),
        "prod_sha256": prod_sha,
        "w": de.BLEND_W,
        "bias": WIND_BIAS,
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "train_start": str(NWP_TRAIN_START.date()),
        "train_target_start": str(used["target_time"].min()),
        "train_target_end": str(used["target_time"].max()),
        "n_rows": members[de.MEMBERS[0]].meta["n_train_rows"],
        "features_sha256": hashlib.sha256(json.dumps(cols).encode()).hexdigest(),
        "train_data_sha256": members[de.MEMBERS[0]].meta["train_data_sha256"],
        "hyperparameters": {
            "blend_w": de.BLEND_W,
            **{f"cfg_{n}": de.CONFIGS[n] for n in de.MEMBERS},
        },
        "git_sha": git_sha(),
        "skew_guard": skew_guard(),
        "libs": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "torch": members["nhits"].meta.get("torch", "n/d"),
        },
        "promotion": decision,
    }


def _keep_active_ensemble(
    plant_id: str,
    models_dir: Path,
    archive_dir: Path,
    members: Mapping[str, de.Member],
    candidate: dict,
    prod_sha: str,
    decision: dict,
) -> str:
    """Rejected: the candidate goes to ``archive_dir`` only (members by sha, manifest
    copy with the decision) and the active members and manifest stay. The manifest
    follows the LightGBM now in place (``prod_sha256``, the old one kept in
    ``prod_sha256_before``) because the logs from now on carry the sha of that mix, and
    notes the gate. Returns the sha256 of the candidate's manifest."""
    with tempfile.TemporaryDirectory() as tmp:
        manifest = de.save_ensemble(members, Path(tmp), plant_id, candidate)
        raw = de.manifest_path(Path(tmp), plant_id).read_bytes()
        archive_dir.mkdir(parents=True, exist_ok=True)
        for name, entry in manifest["members"].items():
            dest = archive_dir / f"{plant_id}_ens_{name}_{entry['sha256'][:12]}.npz"
            if not dest.exists():
                shutil.copyfile(Path(tmp) / entry["file"], dest)
    digest = hashlib.sha256(raw).hexdigest()
    copy = archive_dir / f"{plant_id}_ensemble_{digest[:12]}.json"
    if not copy.exists():
        copy.write_bytes(raw)
    path = de.manifest_path(models_dir, plant_id)
    kept = json.loads(path.read_text())
    before = list(kept.get("prod_sha256_before", []))
    if kept.get("prod_sha256") not in (prod_sha, "", None) and (
        kept["prod_sha256"] not in before
    ):
        before.append(kept["prod_sha256"])
    kept["prod_sha256"] = prod_sha
    if before:
        kept["prod_sha256_before"] = before
    kept["last_gate"] = {
        "issue_month": candidate["issue_month"],
        "decision": decision["decision"],
        "reason": decision["reason"],
        "candidate_manifest_sha256": digest,
        "created_at": candidate["created_at"],
    }
    write_text_atomic(path, json.dumps(kept, indent=1, sort_keys=True) + "\n")
    return digest


def refit_ensemble(
    plant: Plant,
    rows: pd.DataFrame,
    features: list[str],
    gen: pd.Series,
    month: pd.Timestamp,
    prod_sha: str,
    models_dir: Path,
    archive_dir: Path,
    log_dir: Path,
    *,
    seed: pd.DataFrame | None = None,
    force: bool = False,
) -> dict:
    """Train the three members on the targets <= D-1 23:00 of ``month``'s first issue
    day (the LightGBM's rows), pass them through the promotion gate and write the
    artifacts; returns the gate's decision.

    Promoted: the artifacts replace the active ones (the outgoing set is archived if it
    issued a log). Rejected (``promotion.gate_ensemble``: the candidate recipe is
    significantly worse than the active ensemble out of sample): the active members
    stay in place, the candidate is only archived, and a ``::warning::`` is printed.
    Either way the decision is in the manifest and a model card
    ``<archive_dir>/../cards/<id>_ensemble_<sha12>.md`` is written.
    ``force``: promote regardless (and record it)."""
    cutoff = obs_cutoff(month)
    train = rows[
        (rows["issue_date"] >= NWP_TRAIN_START) & (rows["target_time"] <= cutoff)
    ]
    members = {}
    for name in de.MEMBERS:
        t0 = pd.Timestamp.now()
        members[name] = de.fit_member(
            name, train, gen, plant.id, cutoff, features=features
        )
        logger.info(
            "  ensemble member %s %s: %.0fs",
            plant.id,
            name,
            (pd.Timestamp.now() - t0).total_seconds(),
        )
    decision = gate_ensemble_refit(
        plant, rows, features, gen, cutoff, models_dir, seed=seed, force=force
    )
    meta = _ensemble_meta(plant, train, members, month, prod_sha, decision)
    name = f"{plant.id}_ensemble"
    if decision["decision"] == "promoted":
        archive_outgoing_ensemble(plant.id, models_dir, archive_dir, log_dir)
        manifest = de.save_ensemble(members, models_dir, plant.id, meta)
        digest = hashlib.sha256(
            de.manifest_path(models_dir, plant.id).read_bytes()
        ).hexdigest()
        logger.info(
            "refit %s ensemble -> %s",
            plant.id,
            {n: e["sha256"][:12] for n, e in manifest["members"].items()},
        )
    else:
        digest = _keep_active_ensemble(
            plant.id, models_dir, archive_dir, members, meta, prod_sha, decision
        )
    prune_ensemble_archive(plant.id, models_dir, archive_dir)
    write_card(
        Path(archive_dir).parent / "cards", name, digest, de.nn_cov_cols(plant.id), meta
    )
    line = summary_line(month, name, decision)
    if decision["decision"] == "rejected":
        print(f"::warning::{line}: {decision['reason']}", flush=True)
    else:
        logger.info(line)
    if summary := os.environ.get("REFIT_SUMMARY_FILE"):
        with open(summary, "a") as f:
            f.write(line + "\n")
    return decision


def stage_refit(
    settings: Settings,
    plants: list[Plant],
    *,
    month: pd.Timestamp | None = None,
    models_dir: Path | None = None,
    archive_dir: Path | None = None,
    ensemble: bool = False,
    log_dir: Path | None = None,
    ensemble_only: bool = False,
    force_promote: bool = False,
) -> None:
    """Monthly production refit of every plant's model (b) on data up to last month.

    Each LightGBM artifact passes the promotion gate (``refit_artifact``);
    ``force_promote`` overrides a rejection. The wind ensemble is gated the same way
    (``refit_ensemble``): a rejected candidate leaves the active members in place.

    ``ensemble_only``: keep the LightGBM artifacts as they are (their sha256 is already
    in the locked logs) and train only the members against them.

    ``ensemble``: also train the wind plants' three members and write
    ``<id>_ensemble.json`` + ``<id>_ens_<member>.npz`` (needs torch; checked up front,
    before any artifact is touched)."""
    ensemble = ensemble or ensemble_only
    if ensemble and not de.torch_available() and any(map(ensemble_plant, plants)):
        raise RuntimeError(
            "the ensemble refit needs torch (CPU wheel: pip install torch "
            "--index-url https://download.pytorch.org/whl/cpu); refusing to refit "
            "half of the artifacts"
        )
    if month is None:
        today = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None)
        month = today.normalize().replace(day=1)
    nwp = stage_nwp(settings, plants)
    extra = stage_nwp_extra(settings, plants)
    oni = fetch_oni(cache_path=ONI_CACHE)
    for plant in plants:
        gen = load_plant_series(plant)
        frame, feats = plant_frame(plant, gen, nwp, oni, extra_nwp=extra)
        base_meta = {
            "plant_id": plant.id,
            "tech": plant.tech,
            "capacity_mw": plant.capacity_mw,
            "issue_month": str(month.date()),
            "trained_through": str(obs_cutoff(month)),
            "train_start": str(NWP_TRAIN_START.date()),
            "calibrator": CALIBRATOR[plant.tech],
            "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        }
        # Primary: GFS + the extras; the GFS-only twin is what the daily issue falls
        # back to when a live extra run is missing (forecast_plants.issue_plant).
        # It trains too, so it passes the same stale-cache guard as the primary.
        gfs_frame, gfs_feats = plant_frame(plant, gen, nwp, oni)
        variants = (
            (
                False,
                complete_rows(frame, feats),
                feats,
                "b (LGBM quantile + GFS + IFS + ICON previous-runs NWP at the plant)",
                list(extra),
            ),
            (
                True,
                complete_rows(gfs_frame, gfs_feats),
                gfs_feats,
                "b fallback (LGBM quantile + GFS previous-runs NWP at the plant)",
                [],
            ),
        )
        rec = recipe(plant)
        for fallback, rows, columns, label, extras in () if ensemble_only else variants:
            model = fit_plant_model(rows, columns, month, plant)
            meta = {**base_meta, "model": label, "nwp_extra": extras}
            if rec:  # the issue applies the same correction with either artifact
                meta["bias"] = rec["bias"]
                meta["recipe"] = {
                    "params": rec["params"],
                    "early_stopping": rec["early_stopping"],
                }
            path = model_path(plant.id, models_dir, fallback=fallback)
            name = f"{plant.id}_gfs" if fallback else plant.id
            digest = refit_artifact(  # sha256 of what is in place (gate may keep it)
                model,
                meta,
                path,
                archive_dir or ARCHIVE_DIR,
                name,
                frame=rows,
                fit_shadow=lambda day, r=rows, c=columns, p=plant: fit_plant_model(
                    r, c, day, p
                ),
                month=month,
                tech=plant.tech,
                seed_path=seed_path(plant.id),
                force=force_promote,
            )
            if not fallback:
                prod_sha = digest
        if ensemble_only:
            prod_sha = D1QuantileModel.load(model_path(plant.id, models_dir)).meta[
                "sha256"
            ]
        if ensemble and ensemble_plant(plant):
            seed_file = seed_path(plant.id)
            refit_ensemble(
                plant,
                complete_rows(frame, feats),
                feats,
                gen,
                month,
                prod_sha,
                models_dir or PLANT_MODELS_DIR,
                archive_dir or ARCHIVE_DIR,
                log_dir or FORECAST_DIR,
                seed=pd.read_parquet(seed_file) if seed_file.exists() else None,
                force=force_promote,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("ons", "nwp", "evaluate", "refit", "refit-ensemble", "all"),
        default="all",
    )
    parser.add_argument("--config", type=Path, default=Path("config/plants.toml"))
    parser.add_argument("--plant", action="append", help="plant id (repeatable)")
    parser.add_argument(
        "--ons-dir",
        type=Path,
        help="folder with already downloaded GERACAO_USINA-2_YYYY_MM.csv files",
    )
    parser.add_argument(
        "--recompute", action="store_true", help="ignore cached walk-forward preds"
    )
    parser.add_argument(
        "--no-ensemble",
        action="store_true",
        help="wind plants: LightGBM only (skip the members; torch not needed)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes for the ensemble walk-forward (1 torch thread each)",
    )
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="--stage refit: promote the candidates even if the gate rejects them",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    plants = load_plants(args.config, args.plant)
    catalog = load_plants(args.config) if args.plant else None  # --plant: merge
    if args.stage in ("ons", "all"):
        stage_ons(plants, args.ons_dir)
    if args.stage in ("nwp", "all"):
        nulls = stage_nwp(settings, plants).isna().mean().round(3)
        logger.info("NWP null share:\n%s", nulls)
    if args.stage in ("evaluate", "all"):
        print(
            stage_evaluate(
                settings,
                plants,
                recompute=args.recompute,
                ensemble=not args.no_ensemble,
                workers=args.workers,
                catalog=catalog,
            )
        )
    if args.stage in ("refit", "all"):
        stage_refit(
            settings,
            plants,
            ensemble=not args.no_ensemble,
            force_promote=args.force_promote,
        )
    if args.stage == "refit-ensemble":  # members only, LightGBM artifacts untouched
        stage_refit(settings, plants, ensemble_only=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
