#!/usr/bin/env python
"""Per-plant weekly forecast (D+1..D+6): backtest, monthly refit, daily issue.

Same pipeline as the per-plant D+1 (``plants_d1.py``), one model per lead day k:
issue at D 13:00 BRT, target day D+k (hours 00-23), observations <= D-1 23:00,
LightGBM quantile on GFS previous-runs NWP at the plant's own coordinates. The
NWP version of target hour V is the freshest of ``(k, k+1)`` whose run was
available (init + 8 h) at the issue (``open_meteo.select_version(lead_days=k)``:
version k for 00-08 BRT, k+1 for 09-23 BRT). Max lead is 6 because the archive has
``_previous_day1..7``. Training starts 2024-03, monthly refit from 2024-10 (targets
observed by the month's first cutoff), scored from 2025-01 -- nothing is tuned on
the test period (hyper-parameters are the D+1 ones).

The weekly NWP cache is SEPARATE from the D+1 one
(``<raw>/open_meteo/<model>_week``, versions 1..7, plant sites only; GFS, plus ECMWF
IFS and ICON for the leads where the experiment ``experiments/multi_nwp_extend.py``
promoted them: ``data/operational/nwp_variants.json``,
``docs/results/multi_nwp_extend.md``). Lead 1 is the official D+1: GFS + IFS + ICON.

Multi-NWP leads write two artifacts, ``<id>_d<k>.json.gz`` (``meta["nwp_extra"]``) and
the GFS-only twin ``<id>_d<k>_gfs.json.gz``: if a live IFS/ICON run is missing or has
a gap the lead is issued with the twin and a WARNING is logged (same as the D+1).

Stages (``--stage``; ``--plant ID`` restricts, repeatable):

1. ``nwp``      -- fill the weekly NWP caches (GFS, IFS, ICON).
2. ``evaluate`` -- walk-forward per plant x lead k=1..6; DAILY energy metrics on
                   test days (issue day >= 2025-01-01) and the maintenance-window
                   metric; writes ``data/operational/plants/week_backtest.json``
                   and ``docs/results/plants_week.md``.
                   With ``--plant`` only those plants change in both (the others'
                   entries and rows stay as they are; an incompatible file is
                   refused).

   Daily energy = sum of the 24 hourly q0.5 (days with 24 h of y and of q0.5
   only). Skill vs climatology = 1 - RMSE/RMSE(clim) of the daily energy
   (climatology fitted on targets < 2025-01-01, summed per day), 95% bootstrap CI
   over target days; skill vs persistence uses the D-1 energy (sum of
   ``same_hour_d1``). Daily band: residuals r = sum(y) - sum(q50); for issue month
   M the 10/90 quantiles of r over the 90 days before M's first day (target day
   ended before M -- nothing from the future); its coverage is measured on the
   test days. The band published for a live issue is the same quantiles over the
   last 90 known days. Maintenance: for every issue day with all six target days
   complete, the day with the least predicted energy in WORK_HOURS (sum q0.5,
   07-17 h) is the pick; compared with the realised energy of that window.
3. ``refit``    -- ``data/operational/models/plants/<id>_d<k>.json.gz`` for
                   k=2..6 (k=1 is the official D+1 artifact; not refitted here).
4. ``issue``    -- day D >= 13:00 BRT: needs the official
                   ``data/forecasts/plants/D+1_<D>.parquet`` of the plant (lead 1 is
                   copied from it, already calibrated) and ONS through D-1 23:00;
                   writes ``data/forecasts/plants/week/week_<D>.parquet`` once
                   (never re-issued). ``--date D --out DIR`` replays a past day
                   (never into the log).

The walk-forward of each plant x lead (evaluate) and the frame + fits of each artifact
(refit) run in spawn worker processes, ``min(tasks, cpus)`` of them, one LightGBM thread
per booster; the numbers and the artifacts are bit-identical to the in-process run
(``PLANTS_WEEK_WORKERS=1``). Artifacts are still published one at a time, in order.

    PYTHONPATH=src:scripts python scripts/plants_week.py --stage evaluate
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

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
    load_backtest_plants,
    merge_plants,
    plant_frame,
)

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.io import write_parquet_once, write_text_atomic
from data.operational import ISSUE_HOUR, NWP_FEATURE_PREFIX, issue_time, obs_cutoff
from data.outages import (
    OUTAGES_CONFIG,
    OUTAGES_JSON,
    Outage,
    apply_outages,
    fill_outage_defaults,
    load_outages,
    outages_payload,
)
from data.plants import (
    PLANT_CACHE_DIR,
    Plant,
    load_plant_series,
    load_plants,
    refresh_plant_cache,
)
from data.sources.enso import fetch_oni
from data.sources.open_meteo import (
    NWP_MODEL,
    NWP_VARIABLES,
    WEEK_VERSIONS,
    live_nwp_for_issue,
    load_nwp,
    nwp_column,
)
from evaluation.metrics import rmse, skill_score
from evaluation.promotion import gate_candidate
from models.d1 import ClimatologyD1, D1QuantileModel, block_bootstrap_skill

logger = logging.getLogger("plants_week")

LEADS = range(1, 7)
ISSUE_LEADS = range(2, 7)  # lead 1 is the official D+1 product
WORK_HOURS = range(7, 17)  # 07-17 h team work window
BAND_WINDOW_DAYS = 90
BAND_MIN_DAYS = 30  # fewer known residuals than this: no band (never a guess)
NWP_FIRST_YEAR = 2024

WEEK_BACKTEST_JSON = Path("data/operational/plants/week_backtest.json")
WEEK_DOC = Path("docs/results/plants_week.md")
WEEK_REQUIRED = ("from", "to", "leads", "maintenance")  # per plant, backtest JSON
WEEK_DIR = FORECAST_DIR / "week"
MORNING_DIR = FORECAST_DIR / "morning"  # written by plants_morning.py


def week_model_path(
    plant_id: str,
    lead: int,
    models_dir: Path | None = None,
    *,
    fallback: bool = False,
) -> Path:
    """Artifact of a plant x lead; ``fallback`` = the GFS-only twin (``_d<k>_gfs``)."""
    stem = f"{plant_id}_d{lead}" + ("_gfs" if fallback else "")
    return (models_dir or PLANT_MODELS_DIR) / f"{stem}.json.gz"


def week_path(day: pd.Timestamp, directory: Path = WEEK_DIR) -> Path:
    return directory / f"week_{day:%Y-%m-%d}.parquet"


def week_nwp_root(settings: Settings, model: str = NWP_MODEL) -> Path:
    return settings.raw_dir / "open_meteo" / f"{model}_week"


def week_extras(plant_id: str, lead: int) -> tuple[str, ...]:
    """NWPs beyond GFS of the production model of ``plant_id`` at lead ``lead``.

    Lead 1 is the official D+1 (GFS + IFS + ICON). Leads 2..6 follow the verdict of
    ``experiments/multi_nwp_extend.py`` (``nwp_variants.json``); none = GFS only.
    """
    if lead == 1:
        return tuple(EXTRA_NWP_MODELS)
    return nwp_extra_models("week", plant_id, str(lead))


# --------------------------------------------------------------------------- #
# Daily aggregation and metrics (pure functions)
# --------------------------------------------------------------------------- #


def daily_table(raw: pd.DataFrame, clim: pd.Series) -> pd.DataFrame:
    """One row per issue day: daily and work-window energy (MWh), complete days only.

    ``raw`` holds the hourly walk-forward rows (``y``, ``q0.5``, ``same_hour_d1``,
    ``target_time``, ``hour``); ``clim`` the climatology at the same index. A day
    needs all 24 hours of ``y`` and of ``q0.5`` (the work window all its hours).
    """
    hours = raw[["issue_date", "hour"]].assign(
        y=raw["y"],
        q50=raw["q0.5"],
        persist=raw["same_hour_d1"],
        clim=clim.reindex(raw.index),
    )
    daily = hours.groupby("issue_date")[["y", "q50", "persist", "clim"]].sum(
        min_count=24
    )
    work = hours[hours["hour"].isin(list(WORK_HOURS))]
    work = work.groupby("issue_date")[["y", "q50", "clim"]].sum(
        min_count=len(WORK_HOURS)
    )
    daily = daily.join(work.add_prefix("work_"))
    target = pd.DatetimeIndex(raw["target_time"]).tz_localize(None).normalize()
    daily["target_date"] = (
        pd.Series(target, index=raw.index).groupby(raw["issue_date"]).first()
    )
    return daily.dropna(subset=["y", "q50"])


def band_window(
    resid: pd.Series,
    start: pd.Timestamp,
    *,
    window: int = BAND_WINDOW_DAYS,
    min_days: int = BAND_MIN_DAYS,
) -> tuple[float, float] | None:
    """10/90 quantiles of the residuals of target days in the ``window`` days
    before ``start``; ``resid`` is indexed by target date. A day that ends after
    ``start`` is never used (target_date < start). ``None`` if too few days."""
    known = resid[
        (resid.index < start) & (resid.index >= start - pd.Timedelta(days=window))
    ]
    if len(known) < min_days:
        return None
    return float(known.quantile(0.1)), float(known.quantile(0.9))


def band_coverage(daily: pd.DataFrame, test_start: pd.Timestamp) -> float:
    """Share of test days inside the band their issue month would have used."""
    resid = (daily["y"] - daily["q50"]).set_axis(pd.DatetimeIndex(daily["target_date"]))
    test = daily[daily.index >= test_start]
    hits, total = 0, 0
    for month, rows in test.groupby(test.index.to_period("M")):
        band = band_window(resid, month.to_timestamp())
        if band is None:
            continue
        r = (rows["y"] - rows["q50"]).to_numpy()
        hits += int(((r >= band[0]) & (r <= band[1])).sum())
        total += len(rows)
    return hits / total if total else float("nan")


def production_band(daily: pd.DataFrame) -> tuple[float, float]:
    """Band for a live issue: quantiles of the last 90 known days of residuals."""
    resid = (daily["y"] - daily["q50"]).set_axis(pd.DatetimeIndex(daily["target_date"]))
    band = band_window(resid, resid.index.max() + pd.Timedelta(days=1))
    if band is None:
        raise RuntimeError("fewer than BAND_MIN_DAYS residual days for the band")
    return band


def lead_metrics(daily: pd.DataFrame) -> tuple[dict, dict]:
    """(json block, extras for the report) of one plant x lead, on test days."""
    test = daily[daily.index >= TEST_START].dropna(subset=["clim"])
    y, q50, clim = (test[c].to_numpy() for c in ("y", "q50", "clim"))
    point, low, high = block_bootstrap_skill(
        y, q50, clim, test["target_date"].to_numpy()
    )
    kept = test.dropna(subset=["persist"])
    skill_persist = skill_score(
        rmse(kept["y"].to_numpy(), kept["q50"].to_numpy()),
        rmse(kept["y"].to_numpy(), kept["persist"].to_numpy()),
    )
    lo, hi = production_band(daily)
    block = {
        "n_days": int(len(test)),
        "skill_clim": float(point),
        "skill_clim_ci": [float(low), float(high)],
        "skill_persist": float(skill_persist),
        "band_mwh": [lo, hi],
        "band_cover": float(band_coverage(daily, TEST_START)),
        "useful": bool(low > 0),
    }
    extra = {
        "mean_day_mwh": float(y.mean()),
        "rmse_mwh": float(rmse(y, q50)),
        "target_from": test["target_date"].min(),
        "target_to": test["target_date"].max(),
    }
    return block, extra


def maintenance_metrics(
    pred_work: np.ndarray, real_work: np.ndarray, clim_work: np.ndarray
) -> dict:
    """Pick the lowest-predicted work-window day of each week (rows = weeks,
    columns = lead 1..6) and score it against the realised energy."""
    pred, real, clim = (
        np.asarray(a, dtype=float) for a in (pred_work, real_work, clim_work)
    )
    rows = np.arange(len(real))
    pick, clim_pick = pred.argmin(axis=1), clim.argmin(axis=1)
    rank = real.argsort(axis=1).argsort(axis=1)  # 0 = least realised energy
    mean_real = real.mean(axis=1)
    return {
        "n_weeks": int(len(real)),
        "hit_best": float(np.mean(pick == real.argmin(axis=1))),
        "hit_bottom2": float(np.mean(rank[rows, pick] < 2)),
        "saved_mwh_vs_random": float(np.mean(mean_real - real[rows, pick])),
        "clim_saved_mwh_vs_random": float(np.mean(mean_real - real[rows, clim_pick])),
        "max_saved_mwh": float(np.mean(mean_real - real.min(axis=1))),
        "mean_work_mwh": float(np.mean(mean_real)),  # turns the savings into %
        "clim_hit_best": float(np.mean(clim_pick == real.argmin(axis=1))),
        "clim_hit_bottom2": float(np.mean(rank[rows, clim_pick] < 2)),
    }


def weekly_arrays(dailies: dict[int, pd.DataFrame]) -> tuple[np.ndarray, ...]:
    """(pred, real, clim) work-window energy, one row per test issue day whose six
    target days are all complete, columns = lead 1..6."""
    cols = ["work_q50", "work_y", "work_clim"]
    wide = pd.concat(
        {k: d[d.index >= TEST_START][cols] for k, d in dailies.items()}, axis=1
    ).dropna()
    wide = wide.sort_index()
    return tuple(wide.xs(col, axis=1, level=1)[list(LEADS)].to_numpy() for col in cols)


# --------------------------------------------------------------------------- #
# Stages: nwp / evaluate / refit
# --------------------------------------------------------------------------- #


def stage_nwp(settings: Settings, plants: list[Plant]) -> pd.DataFrame:
    years = range(NWP_FIRST_YEAR, pd.Timestamp.now().year + 1)
    return load_nwp(
        [p.location for p in plants],
        list(years),
        root=week_nwp_root(settings),
        versions=WEEK_VERSIONS,
        ahead_days=max(LEADS) + 1,
    )


def stage_nwp_extra(
    settings: Settings,
    plants: list[Plant],
    models: Sequence[str] = EXTRA_NWP_MODELS,
) -> dict[str, pd.DataFrame]:
    """Weekly previous-runs cache (versions 1..7) of the extra NWPs, one folder each."""
    years = list(range(NWP_FIRST_YEAR, pd.Timestamp.now().year + 1))
    return {
        model: load_nwp(
            [p.location for p in plants],
            years,
            root=week_nwp_root(settings, model),
            versions=WEEK_VERSIONS,
            ahead_days=max(LEADS) + 1,
            model=model,
        )
        for model in models
    }


def week_frame(
    plant: Plant,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    lead: int,
    extra_nwp: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    """History frame of lead ``lead`` without the rows the NWP archive has holes in
    (issue days from ``NWP_TRAIN_START``). ``extra_nwp``: the other NWPs ({model:
    frame}) of a multi-NWP lead; a hole in any of them drops the row.

    The previous-runs archive has occasional upstream gaps (e.g. 2026-04-18
    13-23 UTC of ``cloud_cover_previous_day3`` is null). Training must not run on
    NaN NWP (``assert_nwp_complete`` refuses), so those hours are dropped -- from
    training and from scoring alike -- and counted. The live issue never drops:
    a gap there refuses to issue.
    """
    frame, feats = plant_frame(
        plant, gen, nwp, oni, lead_days=lead, extra_nwp=extra_nwp or None
    )
    cols = [c for c in feats if c.startswith(NWP_FEATURE_PREFIX)]
    complete = frame[cols].notna().all(axis=1)
    # Before NWP_TRAIN_START the archive does not exist (and nothing trains on it).
    hole = ~complete & (frame["issue_date"] >= NWP_TRAIN_START)
    observed = frame["y"].notna() & (frame["issue_date"] >= NWP_TRAIN_START)
    share = (hole & observed).sum() / max(observed.sum(), 1)
    if share > MAX_DROPPED_SHARE:  # a stale or truncated cache, not "a few gaps"
        raise RuntimeError(
            f"{plant.id} D+{lead}: NWP archive gaps in {share:.1%} of the observed "
            f"rows (> {MAX_DROPPED_SHARE:.0%}); reload the NWP caches (--stage nwp)"
        )
    assert_fresh_run_share(frame, observed, f"{plant.id} D+{lead}")
    return frame[~hole], feats, int(hole.sum())


def week_walk_forward(
    settings: Settings,
    plant: Plant,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    lead: int,
    *,
    extra_nwp: Mapping[str, pd.DataFrame] | None = None,
    recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """``(frame, raw walk-forward preds, rows dropped)`` of the PRODUCTION model of
    one plant x lead (GFS, plus the extras ``week_extras`` says). The cache is
    ``plant_<id>_week_d<k>`` whatever the variant (``wind_events`` and the morning
    update read it); a changed feature list recomputes it."""
    used = week_extras(plant.id, lead)
    missing = [m for m in used if m not in (extra_nwp or {})]
    if missing:
        raise KeyError(f"{plant.id} D+{lead} needs the NWP caches of {missing}")
    frame, feats, dropped = week_frame(
        plant, gen, nwp, oni, lead, {m: (extra_nwp or {})[m] for m in used}
    )
    raw = cached_walk_forward(
        settings,
        f"plant_{plant.id}_week_d{lead}",
        frame,
        feats,
        NWP_TRAIN_START,
        recompute=recompute,
    )
    return frame, raw, dropped


# --------------------------------------------------------------------------- #
# Independent fits in worker processes
# --------------------------------------------------------------------------- #
# The walk-forward of a (plant, lead) and the refit of an artifact share nothing
# with the other ones, and their LightGBM fits are tiny (10-25k rows), so one process
# each beats the 12 threads of a single fit by far. The trees do not change: the
# boosters are ``deterministic`` (same trees whatever the threads) and the artifact
# bytes leave ``n_jobs`` out.

WalkForward = tuple[pd.DataFrame, pd.DataFrame, int]


# The runners' Docker VM (12 CPUs, 8.3 GB) is shared by two runners. 4 workers are as
# fast as 8 here (12 CPUs, warm cache: evaluate 65-70 s either way, refit 30 vs 31 s)
# at ~2.2 GB peak RSS for the whole tree instead of ~3.8 GB.
MAX_WORKERS = 4


def _workers(n_tasks: int) -> int:
    """min(tasks, cpus, 4); ``PLANTS_WEEK_WORKERS`` forces a count (1 = in-process)."""
    want = os.environ.get("PLANTS_WEEK_WORKERS")
    cpus = min(os.cpu_count() or 1, MAX_WORKERS)
    return max(1, min(n_tasks, int(want) if want else cpus))


def _worker_init() -> None:
    """One LightGBM thread per booster: the workers already fill the CPUs."""
    from models import d1

    d1._PARAMS["n_jobs"] = 1


def _run_tasks(fn: Callable[..., Any], tasks: Sequence[tuple]) -> list[Any]:
    """``[fn(*t) for t in tasks]`` in spawn workers (LightGBM's OpenMP is not
    fork-safe), results in task order. A task's own error propagates; only a pool
    that cannot run (no multiprocessing, a dead worker) falls back to the loop."""
    workers = _workers(len(tasks))
    if workers > 1:
        try:
            with ProcessPoolExecutor(
                workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
            ) as pool:
                futures = [pool.submit(fn, *task) for task in tasks]
                try:
                    return [f.result() for f in futures]
                except BaseException:
                    for f in futures:
                        f.cancel()
                    raise
        except (BrokenProcessPool, OSError) as exc:
            logger.warning("task workers failed (%r); running in series", exc)
    return [fn(*task) for task in tasks]


def _site(frame: pd.DataFrame, plant: Plant) -> pd.DataFrame:
    """The rows of ``plant``'s site: all a task reads (and all it has to receive)."""
    return frame[frame["location_id"] == plant.id]


def _walk_task(
    settings: Settings,
    plant: Plant,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    lead: int,
    extra_nwp: Mapping[str, pd.DataFrame],
    recompute: bool,
) -> WalkForward:
    return week_walk_forward(
        settings, plant, gen, nwp, oni, lead, extra_nwp=extra_nwp, recompute=recompute
    )


def walk_forwards(
    settings: Settings,
    plants: Sequence[Plant],
    nwp: pd.DataFrame,
    oni: pd.Series,
    extra_nwp: Mapping[str, pd.DataFrame],
    *,
    recompute: bool = False,
    cache_dir: Path | None = None,
) -> dict[tuple[str, int], WalkForward]:
    """``week_walk_forward`` of every plant x lead, ``{(plant id, lead): result}``."""
    tasks, keys = [], []
    for plant in plants:
        gen = load_plant_series(plant, cache_dir or PLANT_CACHE_DIR)
        site = _site(nwp, plant)
        for lead in LEADS:
            used = {
                m: _site(extra_nwp[m], plant)
                for m in week_extras(plant.id, lead)
                if m in extra_nwp
            }
            tasks.append((settings, plant, gen, site, oni, lead, used, recompute))
            keys.append((plant.id, lead))
    logger.info(
        "walk-forward: %d plant x lead fits, %d workers",
        len(tasks),
        _workers(len(tasks)),
    )
    return dict(zip(keys, _run_tasks(_walk_task, tasks), strict=True))


def evaluate_plant(
    settings: Settings,
    plant: Plant,
    nwp: pd.DataFrame,
    oni: pd.Series,
    *,
    extra_nwp: Mapping[str, pd.DataFrame] | None = None,
    recompute: bool = False,
    cache_dir: Path | None = None,
    walks: Mapping[int, WalkForward] | None = None,
) -> dict:
    """``walks``: the walk-forward of each lead if already computed (``walk_forwards``);
    otherwise it runs here, lead after lead."""
    gen = None if walks else load_plant_series(plant, cache_dir or PLANT_CACHE_DIR)
    dailies: dict[int, pd.DataFrame] = {}
    leads: dict[str, dict] = {}
    extras: dict[int, dict] = {}
    for lead in LEADS:
        logger.info("backtest %s lead D+%d", plant.id, lead)
        frame, raw, dropped = (
            walks[lead]
            if walks
            else week_walk_forward(
                settings,
                plant,
                gen,
                nwp,
                oni,
                lead,
                extra_nwp=extra_nwp,
                recompute=recompute,
            )
        )
        tz = frame["target_time"].dt.tz
        clim = ClimatologyD1().fit(
            frame[frame["target_time"] < pd.Timestamp(TEST_START).tz_localize(tz)]
        )
        dailies[lead] = daily_table(raw, clim.predict(raw))
        leads[str(lead)], extras[lead] = lead_metrics(dailies[lead])
        extras[lead]["nwp_rows_dropped"] = dropped
        extras[lead]["nwp"] = nwp_label(week_extras(plant.id, lead))
    maintenance = maintenance_metrics(*weekly_arrays(dailies))
    return {
        "from": f"{min(e['target_from'] for e in extras.values()):%Y-%m-%d}",
        "to": f"{max(e['target_to'] for e in extras.values()):%Y-%m-%d}",
        "leads": leads,
        "maintenance": maintenance,
        "extras": extras,
    }


def backtest_json(results: dict[str, dict]) -> dict:
    """The ``week_backtest.json`` payload (no report-only extras)."""
    plants = {}
    for plant_id, r in results.items():
        keep = (
            "n_weeks",
            "hit_best",
            "hit_bottom2",
            "saved_mwh_vs_random",
            "clim_saved_mwh_vs_random",
            "max_saved_mwh",
            "mean_work_mwh",
        )
        plants[plant_id] = {
            "from": r["from"],
            "to": r["to"],
            "leads": r["leads"],
            "maintenance": {k: r["maintenance"][k] for k in keep},
        }
    return {
        "work_hours": [WORK_HOURS.start, WORK_HOURS.stop],
        "band_window_days": BAND_WINDOW_DAYS,
        "plants": plants,
    }


def nwp_label(extras: Sequence[str]) -> str:
    """``GFS`` / ``GFS+IFS+ICON``: the NWPs of a production model, for the report."""
    tags = {"ecmwf_ifs025": "IFS", "icon_global": "ICON"}
    return "+".join(["GFS", *(tags.get(m, m) for m in extras)])


def _f(value: float, digits: int = 2) -> str:
    return "—" if value is None or np.isnan(value) else f"{value:.{digits}f}"


def _pct(value: float) -> str:
    return "—" if value is None or np.isnan(value) else f"{100 * value:.0f}%"


CAVEATS = """## Ressalvas

- **Sem ajuste no teste.** Hiperparâmetros, features e janela da banda são os do
  D+1, fixados a priori; o período de teste (alvos a partir de 2025-01-01) não
  escolheu nada. Um skill negativo ou `useful = false` fica como está.
- **IC otimista.** O bootstrap trata os dias-alvo como independentes; energia
  diária de vento é autocorrelacionada, então o IC real é mais largo. As
  "semanas" da manutenção são janelas diárias sobrepostas: o `n_weeks` não é
  amostra independente (a amostra efetiva é da ordem de `n_weeks / 6`).
- **Duas usinas do mesmo complexo** (Bons Ventos da Serra, Ibiapaba-CE): mesma
  meteorologia, não são evidência independente uma da outra.
- **Só eólica.** O cálculo vale para o regime de vento do Ibiapaba; nenhuma usina
  solar está no escopo.
- **Banda diária, não horária.** Para k >= 2 os q10/q90 horários são os quantis
  brutos do LightGBM (sem conformal); a incerteza do produto é a banda diária
  (resíduos dos últimos 90 dias), cuja cobertura está na tabela. O D+1 (k = 1)
  mantém no log os quantis horários calibrados oficiais.
- **Persistência em k grande.** A referência é a energia de D-1, que fica cada
  vez mais velha: o skill vs persistência cresce com k por defasagem da
  referência, não só por mérito do modelo.
- **Climatologia na manutenção.** Dentro de um mesmo mês a climatologia não tem
  informação dia a dia (valores idênticos): sua escolha cai no primeiro empate
  (D+1) e serve como referência ~ aleatória, não como concorrente forte.
- **Escolha livre.** A métrica de manutenção supõe que qualquer um dos 6 dias
  pode ser escolhido; restrições operacionais (feriados, equipe, licenças) não
  entram. O ganho é MWh de geração evitada que *não* se perde, em média, ao
  parar no dia previsto como o de menor energia na janela 07-17 h.
- **NWP de arquivo.** Treino e backtest usam o GFS "previous runs" do
  Open-Meteo (rodadas arquivadas, regra de disponibilidade init + 8 h); a emissão
  usa a Single Runs API com a mesma regra. Nos leads >= 4 as horas além de 120 h
  do GFS (3-horário, interpolado) diferem do arquivo em até 0,5 W/m2 e 0,2 km/h
  (medido; `tests/data/test_train_serve_skew.py` cobre os leads 2-6). O arquivo
  tem buracos (ex.: `cloud_cover_previous_day3` nulo em 2026-04-18 13-23 UTC):
  essas horas saem do treino e do teste; na emissão, um buraco recusa emitir.
"""


def render(plants: list[Plant], results: dict[str, dict]) -> str:
    lines = [
        "# Previsão semanal por usina (D+1..D+6) — walk-forward honesto",
        "",
        "Emissão em D às 13:00 BRT, alvo D+k (k = 1..6), observações até D-1 23:00,",
        "LightGBM quantil + NWP (Open-Meteo previous runs: GFS, mais ECMWF IFS e ICON",
        "nos leads onde `docs/results/multi_nwp_extend.md` os promoveu; a coluna NWP",
        "diz quais) no ponto da usina, uma",
        "máquina por k; treino a partir de 2024-03, refit mensal, teste a partir de",
        "2025-01-01 (dia de emissão). Energia diária = soma das 24 h de q0.5 (só dias",
        "com 24 h de y e de q0.5).",
        "",
        "Skill = 1 − RMSE/RMSE(referência) da energia diária; IC 95% por bootstrap",
        "dos dias-alvo. `útil` = limite inferior do IC do skill vs climatologia > 0.",
        "Banda = quantis 10/90 do resíduo diário (MWh) dos últimos 90 dias; cobertura",
        "medida nos dias de teste, com a banda de cada mês usando só dias que",
        "terminaram antes dele (nominal 80%).",
        "",
        "## Skill e banda diários por usina × lead",
        "",
        "| usina | lead | NWP | dias | energia média (MWh/dia) | RMSE (MWh) | "
        "skill vs clim. (IC 95%) | skill vs persist. | banda 10/90 (MWh) | "
        "cobertura | útil |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for plant in plants:
        r = results[plant.id]
        for k in LEADS:
            b, e = r["leads"][str(k)], r["extras"][k]
            lo, hi = b["skill_clim_ci"]
            lines.append(
                f"| {plant.id} | D+{k} | {e['nwp']} | {b['n_days']} | "
                f"{_f(e['mean_day_mwh'], 0)} | "
                f"{_f(e['rmse_mwh'], 0)} | {_f(b['skill_clim'])} "
                f"({_f(lo)}, {_f(hi)}) | {_f(b['skill_persist'])} | "
                f"{_f(b['band_mwh'][0], 0)} / {_f(b['band_mwh'][1], 0)} | "
                f"{_pct(b['band_cover'])} | {'sim' if b['useful'] else 'não'} |"
            )
    dropped = {
        p.id: sum(e["nwp_rows_dropped"] for e in results[p.id]["extras"].values())
        for p in plants
    }
    lines += [
        "",
        "Horas descartadas por buracos do arquivo NWP (treino e teste): "
        + ", ".join(f"{pid} {n}" for pid, n in dropped.items())
        + " (somando os 6 leads).",
        "",
        f"## Manutenção: qual dos 6 dias tem menos energia na janela "
        f"{WORK_HOURS.start:02d}-{WORK_HOURS.stop:02d} h?",
        "",
        "Em cada dia de emissão de teste com os 6 dias-alvo completos, o dia escolhido",
        "é o de menor Σq50 na janela de trabalho. Referência aleatória: acerta o",
        "melhor dia em 16,7% e cai entre os 2 menores em 33,3%. Economia = energia",
        "média realizada na janela dos 6 dias − energia realizada no dia escolhido",
        "(MWh por parada). 'Máximo' = escolher sempre o melhor dia (oráculo).",
        "",
        "| usina | semanas | acerta o menor | entre os 2 menores | "
        "economia (MWh) | clim.: acerta / 2 menores | clim.: economia (MWh) | "
        "máximo possível (MWh) | % do máximo |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for plant in plants:
        m = results[plant.id]["maintenance"]
        share = (
            m["saved_mwh_vs_random"] / m["max_saved_mwh"]
            if m["max_saved_mwh"]
            else np.nan
        )
        lines.append(
            f"| {plant.id} | {m['n_weeks']} | {_pct(m['hit_best'])} | "
            f"{_pct(m['hit_bottom2'])} | {_f(m['saved_mwh_vs_random'], 1)} | "
            f"{_pct(m['clim_hit_best'])} / {_pct(m['clim_hit_bottom2'])} | "
            f"{_f(m['clim_saved_mwh_vs_random'], 1)} | {_f(m['max_saved_mwh'], 1)} | "
            f"{_pct(share)} |"
        )
    return "\n".join(lines) + "\n\n" + CAVEATS


def needed_models(plants: list[Plant]) -> tuple[str, ...]:
    """The extra NWP caches the production models of ``plants`` (leads 1..6) use."""
    used = {m for p in plants for k in LEADS for m in week_extras(p.id, k)}
    return tuple(m for m in EXTRA_NWP_MODELS if m in used)


_DROPPED = re.compile(r"^(Horas descartadas .*?: )(.*?)( \(somando .*)$")


def _tables(lines: list[str]) -> list[tuple[int, int]]:
    """``(start, end)`` of each run of consecutive ``|`` lines (a markdown table)."""
    out: list[tuple[int, int]] = []
    for i, line in enumerate(lines):
        if line.startswith("|"):
            if out and out[-1][1] == i:
                out[-1] = (out[-1][0], i + 1)
            else:
                out.append((i, i + 1))
    return out


def merge_doc(new: str, old: str, order: Sequence[str]) -> str:
    """``new`` (the report of the plants just evaluated) with the table rows and the
    dropped-hours entries of the other plants copied from ``old`` -- the same text a
    full run with the same numbers renders, in ``order`` (config order). The layout
    must match (same tables, same headers) or the merge is refused."""
    fail = SystemExit(
        f"{WEEK_DOC}: its layout is not the current one; refusing to mix a single "
        "plant into it. Run --stage evaluate without --plant to rewrite it."
    )
    n_lines, o_lines = new.split("\n"), old.split("\n")
    n_tabs, o_tabs = _tables(n_lines), _tables(o_lines)
    if len(n_tabs) != len(o_tabs) or any(
        n_lines[a : a + 2] != o_lines[c : c + 2]
        for (a, _), (c, _) in zip(n_tabs, o_tabs, strict=True)
    ):
        raise fail

    def by_plant(lines: list[str]) -> dict[str, list[str]]:
        rows: dict[str, list[str]] = {}
        for line in lines:
            rows.setdefault(line.split("|")[1].strip(), []).append(line)
        return rows

    def ranked(ids: Sequence[str]) -> list[str]:
        return [i for i in order if i in ids] + [i for i in ids if i not in order]

    for (a, b), (c, d) in reversed(list(zip(n_tabs, o_tabs, strict=True))):
        rows = by_plant(o_lines[c + 2 : d]) | by_plant(n_lines[a + 2 : b])
        n_lines[a + 2 : b] = [row for i in ranked(list(rows)) for row in rows[i]]
    n_at = [i for i, x in enumerate(n_lines) if _DROPPED.match(x)]
    o_hit = [m for x in o_lines if (m := _DROPPED.match(x))]
    if len(n_at) != 1 or len(o_hit) != 1:
        raise fail
    m_new = _DROPPED.match(n_lines[n_at[0]])
    assert m_new
    items = {
        k: f"{k} {v}"
        for m in (o_hit[0], m_new)
        for k, v in (it.rsplit(" ", 1) for it in m[2].split(", "))
    }
    kept = ", ".join(items[k] for k in ranked(list(items)))
    n_lines[n_at[0]] = m_new[1] + kept + m_new[3]
    return "\n".join(n_lines)


def stage_evaluate(
    settings: Settings,
    plants: list[Plant],
    *,
    recompute: bool = False,
    catalog: Sequence[Plant] | None = None,
) -> str:
    """``catalog`` (every configured plant) = a ``--plant`` run: only ``plants`` change
    in ``week_backtest.json`` and in the report; the others stay as they are.
    ``None``: both hold exactly ``plants``."""
    header = {k: v for k, v in backtest_json({}).items() if k != "plants"}
    old, old_doc = {}, ""
    if catalog is not None:  # checked first: a refusal must not cost a backtest
        old = load_backtest_plants(WEEK_BACKTEST_JSON, header, WEEK_REQUIRED)
        if set(old) - {p.id for p in plants}:  # others to keep: the report too
            if not WEEK_DOC.exists():
                raise SystemExit(
                    f"{WEEK_DOC} is missing; refusing to mix a single plant into the "
                    "backtest. Run --stage evaluate without --plant to rewrite both."
                )
            old_doc = WEEK_DOC.read_text()
    nwp = stage_nwp(settings, plants)
    extra = stage_nwp_extra(settings, plants, needed_models(plants))
    oni = fetch_oni(cache_path=ONI_CACHE)
    walks = walk_forwards(settings, plants, nwp, oni, extra, recompute=recompute)
    results = {
        p.id: evaluate_plant(
            settings,
            p,
            nwp,
            oni,
            extra_nwp=extra,
            recompute=recompute,
            walks={lead: walks[(p.id, lead)] for lead in LEADS},
        )
        for p in plants
    }
    payload, text = backtest_json(results), render(plants, results)
    if catalog is not None:
        order = [p.id for p in catalog]
        payload["plants"] = merge_plants(old, payload["plants"], order)
        if old_doc:
            text = merge_doc(text, old_doc, order)
    WEEK_BACKTEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(WEEK_BACKTEST_JSON, json.dumps(payload, indent=1) + "\n")
    WEEK_DOC.parent.mkdir(parents=True, exist_ok=True)
    WEEK_DOC.write_text(text)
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
    """Monthly production refit of the lead 2..6 models (data up to last month).

    Each artifact passes the promotion gate (``operational_d1.refit_artifact``);
    ``force_promote`` overrides a rejection.

    A multi-NWP lead also gets its GFS-only twin (``<id>_d<k>_gfs``), the fallback the
    daily issue uses when a live IFS/ICON run is missing or has a gap.
    """
    if month is None:
        today = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None)
        month = today.normalize().replace(day=1)
    nwp = stage_nwp(settings, plants)
    extra = stage_nwp_extra(settings, plants, needed_models(plants))
    oni = fetch_oni(cache_path=ONI_CACHE)
    archive = archive_dir or ARCHIVE_DIR
    plan, tasks = [], []
    for plant in plants:
        gen = load_plant_series(plant)
        for lead in ISSUE_LEADS:
            used = week_extras(plant.id, lead)
            for fallback, models in [(False, used), *([(True, ())] if used else [])]:
                path = week_model_path(plant.id, lead, models_dir, fallback=fallback)
                name = path.name.removesuffix(".json.gz")
                plan.append((plant, lead, models, path, name))
                tasks.append(
                    (
                        plant,
                        gen,
                        _site(nwp, plant),
                        oni,
                        {m: _site(extra[m], plant) for m in models},
                        lead,
                        models,
                        month,
                        path,
                        archive,
                        name,
                    )
                )
    # The fits (and the frames they need) run in parallel; the artifacts are then
    # published one after the other, in the order of the plan, as they always were.
    prepared = _run_tasks(_refit_task, tasks)
    for (plant, lead, models, path, name), (frame, feats, model, shadows) in zip(
        plan, prepared, strict=True
    ):
        meta = {
            "plant_id": plant.id,
            "tech": plant.tech,
            "capacity_mw": plant.capacity_mw,
            "lead_days": lead,
            "model": f"week D+{lead} (LGBM quantile + "
            f"{nwp_label(models)} previous-runs NWP)",
            "nwp_extra": list(models),
            "issue_month": str(month.date()),
            "trained_through": str(obs_cutoff(month)),
            "train_start": str(NWP_TRAIN_START.date()),
            "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        }

        def fit_shadow(
            day: pd.Timestamp,
            f: pd.DataFrame = frame,
            c: list[str] = feats,
            done: Mapping[pd.Timestamp, D1QuantileModel] = shadows,
        ) -> D1QuantileModel:
            return (
                done[day]
                if day in done
                else fit_month_model(f, c, NWP_TRAIN_START, day)
            )

        refit_artifact(
            model,
            meta,
            path,
            archive,
            name,
            frame=frame,
            fit_shadow=fit_shadow,
            month=month,
            tech=plant.tech,
            force=force_promote,
        )


def _refit_task(
    plant: Plant,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    extra: Mapping[str, pd.DataFrame],
    lead: int,
    models: tuple[str, ...],
    month: pd.Timestamp,
    path: Path,
    archive_dir: Path,
    name: str,
) -> tuple[
    pd.DataFrame, list[str], D1QuantileModel, dict[pd.Timestamp, D1QuantileModel]
]:
    """What an artifact's refit computes before anything is written: its frame, its
    model, and the shadow fits the promotion gate will ask for (the gate runs here
    once, read-only, only to learn which; ``refit_artifact`` then runs it for real
    and finds them ready -- a shadow it did not foresee is simply fitted there)."""
    frame, feats, _ = week_frame(
        plant, gen, nwp, oni, lead, {m: extra[m] for m in models}
    )
    model = fit_month_model(frame, feats, NWP_TRAIN_START, month)
    shadows: dict[pd.Timestamp, D1QuantileModel] = {}

    def fit_shadow(day: pd.Timestamp) -> D1QuantileModel:
        shadows[day] = fit_month_model(frame, feats, NWP_TRAIN_START, day)
        return shadows[day]

    gate_candidate(
        active_path=path,
        frame=frame,
        fit_shadow=fit_shadow,
        cutoff=obs_cutoff(month),
        make_calibrator=lambda: make_calibrator(CALIBRATOR[plant.tech]),
        solar=plant.tech == "sol",
        archive_dir=archive_dir,
        name=name,
    )
    return frame, feats, model, shadows


# --------------------------------------------------------------------------- #
# Daily issue
# --------------------------------------------------------------------------- #


def _load_week_model(
    plant: Plant,
    lead: int,
    day: pd.Timestamp,
    models_dir: Path,
    *,
    fallback: bool = False,
) -> D1QuantileModel:
    model = D1QuantileModel.load(
        week_model_path(plant.id, lead, models_dir, fallback=fallback)
    )
    trained = pd.Timestamp(model.meta["trained_through"])
    if trained > obs_cutoff(day):  # a replay with this artifact would be hindsight
        raise RuntimeError(
            f"{plant.id} D+{lead}: artifact trained through {trained} is newer than "
            f"the cutoff {obs_cutoff(day)} of {day.date()}; refit for that month first"
        )
    check_model_age(f"{plant.id} D+{lead}", model.meta["trained_through"], day)
    return model


def _load_week_fallback(
    plant: Plant, lead: int, day: pd.Timestamp, models_dir: Path
) -> D1QuantileModel | None:
    """The GFS-only twin, or ``None`` (logged): only needed if an extra NWP fails."""
    try:
        return _load_week_model(plant, lead, day, models_dir, fallback=True)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("%s D+%d: no usable GFS-only fallback: %s", plant.id, lead, exc)
        return None


def live_week_extra(
    locations: list, issue: pd.Timestamp, leads_by_model: Mapping[str, Sequence[int]]
) -> dict[str, pd.DataFrame | None]:
    """Live runs of the extra NWPs, each for the leads that use it (D+2..D+4 for IFS,
    D+2..D+3 for ICON today); ``None`` for a model that failed (logged). The caller
    decides what that means (the lead falls back to GFS only)."""
    out: dict[str, pd.DataFrame | None] = {}
    for model, leads in leads_by_model.items():
        try:
            out[model] = live_nwp_for_issue(
                locations, issue, lead_days=tuple(sorted(leads)), model=model
            )
        except (SourceError, ValueError) as exc:  # ValueError: schema/range check
            logger.warning("live %s unavailable: %s", model, exc)
            out[model] = None
    return out


INPUTS_DIR = FORECAST_DIR / "inputs"
SNAPSHOT_RUNS = 3  # runs kept per lead: the one the model takes and two older ones


def weather_snapshot(
    day: pd.Timestamp,
    plants: Sequence[Plant],
    models: Mapping[str, Mapping[int, D1QuantileModel]],
    nwp: pd.DataFrame,
    extra_nwp: Mapping[str, pd.DataFrame | None],
) -> pd.DataFrame:
    """The weather the week was issued from, small, for ``src/api/changes.py``.

    One row per (model, plant, hour) of each issue lead's own day, only the models
    that lead of that plant takes (GFS, plus the extras of ``meta["nwp_extra"]`` that
    were fetched). The four variables the "forecast changed" reason compares, each as
    ``<var>_run0/1/2`` = the Open-Meteo ``previous_day{lead}``/``{lead+1}``/``{lead+2}``
    runs: run0 is the one the model takes, run1 the one a day older (what the previous
    emission saw for that same day), run2 the fallback of run1. float32, no ONS data.
    """
    one_day = pd.Timedelta(days=1)
    parts = []
    for plant in plants:
        for lead in ISSUE_LEADS:
            used = [NWP_MODEL, *models[plant.id][lead].meta.get("nwp_extra", [])]
            for model in used:
                src = nwp if model == NWP_MODEL else extra_nwp.get(model)
                if src is None:
                    continue
                rows = src[src["location_id"] == plant.id]
                local = pd.DatetimeIndex(rows["timestamp"]).tz_localize(None)
                rows = rows[local.normalize() == day + lead * one_day]
                out = rows[["timestamp"]].reset_index(drop=True)
                out.insert(0, "model", model)
                out.insert(1, "location_id", plant.id)
                out.insert(2, "lead", np.int8(lead))
                for var in NWP_VARIABLES:
                    for run in range(SNAPSHOT_RUNS):
                        col = nwp_column(var, lead + run)
                        values = rows[col].to_numpy() if col in rows else np.nan
                        out[f"{var}_run{run}"] = np.asarray(values, dtype="float32")
                parts.append(out)
    return pd.concat(parts, ignore_index=True)


def write_weather_snapshot(path: Path, snapshot: Callable[[], pd.DataFrame]) -> None:
    """Write-once ``week_<D>.parquet``; a failure is a warning, never the week's."""
    try:
        if write_parquet_once(snapshot(), path):
            logger.info("weather snapshot %s", path)
    except Exception as exc:  # noqa: BLE001 -- the emission is already issued
        print(f"::warning::week weather snapshot not written ({exc!r})", flush=True)


def _day_block(plant: Plant, rows: pd.DataFrame, band: list[float]) -> pd.DataFrame:
    """Add the daily columns to the 24 hourly rows of one (plant, lead).

    With scheduled stops (``outage_mw`` in ``rows``) the day energy is the
    discounted one, the band shrinks with the available share of the day, and
    ``work_q50_mwh`` -- the number the maintenance-day rule ranks -- stays the
    energy WITHOUT the stop (what a new stop would cost); ``work_q50_net_mwh`` is
    the discounted one and ``scheduled_stop`` flags a stop inside the work window.
    """
    cap = plant.capacity_mw
    day_q50 = float(rows["q50"].sum())
    work = rows["hour"].isin(list(WORK_HOURS))
    if "available_mw" not in rows.columns:
        return rows.assign(
            day_q10_mwh=float(np.clip(day_q50 + band[0], 0, 24 * cap)),
            day_q50_mwh=day_q50,
            day_q90_mwh=float(np.clip(day_q50 + band[1], 0, 24 * cap)),
            work_q50_mwh=float(rows.loc[work, "q50"].sum()),
        )
    room = float(rows["available_mw"].sum())
    share = room / (24 * cap)
    return rows.assign(
        day_q10_mwh=float(np.clip(day_q50 + band[0] * share, 0, room)),
        day_q50_mwh=day_q50,
        day_q90_mwh=float(np.clip(day_q50 + band[1] * share, 0, room)),
        work_q50_mwh=float(rows.loc[work, "raw_q50"].sum()),
        work_q50_net_mwh=float(rows.loc[work, "q50"].sum()),
        scheduled_stop=bool((rows.loc[work, "outage_mw"] > 0).any()),
    )


def maintenance_pick(days: pd.DataFrame) -> dict | None:
    """Best maintenance day among the days WITHOUT a scheduled stop in the work window.

    ``days``: one row per target day with ``target_date``, ``work_q50_mwh`` and,
    when the file has stops, ``scheduled_stop``. The rule is the one the backtest
    scored (least predicted work-window energy); days that already have a stop
    are not candidates, they are listed in ``scheduled``. Needs >= 2 free days
    (as the site's rule), else ``best_day`` is ``None``.
    """
    days = days.dropna(subset=["work_q50_mwh"])
    stopped = (
        days["scheduled_stop"].fillna(False).astype(bool)
        if "scheduled_stop" in days.columns
        else pd.Series(False, index=days.index)
    )
    free = days[~stopped]
    best = None
    if len(free) >= 2:
        pick = free.loc[free["work_q50_mwh"].idxmin(), "target_date"]
        best = f"{pd.Timestamp(pick):%Y-%m-%d}"
    return {
        "best_day": best,
        "scheduled": [
            f"{pd.Timestamp(d):%Y-%m-%d}" for d in days.loc[stopped, "target_date"]
        ],
        "rule": "least predicted energy in the work window among days without a stop",
    }


def issue_plant(
    plant: Plant,
    day: pd.Timestamp,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    models: dict[int, D1QuantileModel],
    official: pd.DataFrame,
    bands: dict[str, dict],
    outages: Sequence[Outage] = (),
    *,
    extra_nwp: Mapping[str, pd.DataFrame | None] | None = None,
    fallbacks: Mapping[int, D1QuantileModel | None] | None = None,
) -> pd.DataFrame:
    """The six day-blocks (24 h each) of ``plant`` for issue day ``day``.

    ``extra_nwp``: live runs of the extra NWPs of the multi-NWP leads (``None`` = the
    fetch failed); ``fallbacks``: lead -> GFS-only twin, used for a lead whose extra
    run is missing or has gaps (WARNING; the other leads are unaffected).
    """
    gen = gen[gen.index <= obs_cutoff(day)].dropna()  # nothing after D-1 23:00
    issued_at = pd.Timestamp.now(tz="UTC")
    blocks = []
    for lead in LEADS:
        if lead == 1:
            rows = official[official["plant_id"] == plant.id].sort_values("hour")
            if len(rows) != 24:
                raise RuntimeError(f"{plant.id}: official D+1 has {len(rows)} rows")
            keep = ["hour", "target_time", "q10", "q50", "q90"]
            # The official file is already discounted (columns present then).
            keep += [c for c in ("raw_q50", "outage_mw", "available_mw") if c in rows]
            hourly = rows[keep].copy()
            hourly["source"] = "d1_official"
            hourly["model_sha256"] = rows["model_sha256"].to_numpy()
            hourly["model_trained_through"] = rows["model_trained_through"].to_numpy()
        else:
            model, frame = frame_or_fallback(
                f"{plant.id} D+{lead}",
                models[lead],
                (fallbacks or {}).get(lead),
                extra_nwp,
                lambda got, lead=lead: plant_frame(
                    plant,
                    gen,
                    nwp,
                    oni,
                    issue_dates=pd.DatetimeIndex([day]),
                    lead_days=lead,
                    extra_nwp=got,
                )[0],  # runs assert_point_in_time
            )
            missing = [f for f in model.features if f not in frame.columns]
            if missing:
                raise RuntimeError(f"{plant.id} D+{lead}: missing features {missing}")
            nwp_cols = [f for f in model.features if f not in BASE_FEATURES]
            if frame[nwp_cols].isna().any().any():
                raise RuntimeError(f"{plant.id} D+{lead}: live NWP has gaps")
            if frame[model.features].isna().any().any():
                raise RuntimeError(f"{plant.id} D+{lead}: NaN features")
            raw = model.predict(frame)
            hourly = pd.DataFrame(
                {
                    "hour": frame["hour"].to_numpy(),
                    "target_time": frame["target_time"].to_numpy(),
                    "q10": raw["q0.1"].clip(0, plant.capacity_mw).to_numpy(),
                    "q50": raw["q0.5"].clip(0, plant.capacity_mw).to_numpy(),
                    "q90": raw["q0.9"].clip(0, plant.capacity_mw).to_numpy(),
                    "source": "week_model",
                    "model_sha256": model.meta["sha256"],
                    "model_trained_through": model.meta["trained_through"],
                }
            )
        hourly = apply_outages(hourly.reset_index(drop=True), outages, plant)
        target_time = pd.DatetimeIndex(hourly["target_time"])
        if not (
            target_time.tz_localize(None).normalize() == day + pd.Timedelta(days=lead)
        ).all():
            raise RuntimeError(f"{plant.id} D+{lead}: target day is not D+{lead}")
        hourly.insert(0, "issue_date", day)
        hourly.insert(1, "issued_at", issued_at)
        hourly.insert(2, "plant_id", plant.id)
        hourly.insert(3, "tech", plant.tech)
        hourly.insert(4, "capacity_mw", plant.capacity_mw)
        hourly.insert(5, "lead_days", lead)
        hourly.insert(6, "target_date", day + pd.Timedelta(days=lead))
        blocks.append(_day_block(plant, hourly, bands[str(lead)]["band_mwh"]))
    issued = pd.concat(blocks, ignore_index=True)
    assert_publishable(plant.id, issued)
    day_cols = ["day_q10_mwh", "day_q50_mwh", "day_q90_mwh", "work_q50_mwh"]
    if not np.isfinite(issued[day_cols].to_numpy(float)).all():
        raise RuntimeError(f"{plant.id}: non-finite daily energy -- refusing")
    return issued


def _fill_stop_defaults(forecast: pd.DataFrame) -> pd.DataFrame:
    """Plants without a stop in a file where another has one: neutral values."""
    if "outage_mw" not in forecast.columns:
        return forecast
    out = fill_outage_defaults(forecast)
    out["work_q50_net_mwh"] = out["work_q50_net_mwh"].fillna(out["work_q50_mwh"])
    out["scheduled_stop"] = out["scheduled_stop"].fillna(False).astype(bool)
    return out


def _official(day: pd.Timestamp, directory: Path) -> pd.DataFrame:
    path = forecast_path(day, directory)
    if not path.exists():
        raise SystemExit(f"{path} missing: issue the official D+1 first")
    return pd.read_parquet(path)


def drop_unready(
    plants: list[Plant], problems: Mapping[str, str], product: str, how: str
) -> list[Plant]:
    """``plants`` without those in ``problems`` (id -> what is missing).

    A plant added to the config without its artifacts must not cost the others their
    emission: it is skipped with a loud ``::warning::`` saying how to generate what
    is missing. Nothing left to issue is a refusal (never an empty log)."""
    ready = [p for p in plants if p.id not in problems]
    for plant_id, why in problems.items():
        print(f"::warning::{product}: {plant_id} skipped, {why}. {how}", flush=True)
    if not ready:
        raise SystemExit(f"{product}: no plant ready to issue: {dict(problems)}")
    return ready


def _week_problems(
    plants: list[Plant],
    official: pd.DataFrame,
    bands: Mapping[str, Any],
    models_dir: Path,
) -> dict[str, str]:
    problems: dict[str, str] = {}
    for p in plants:
        missing = []
        if p.id not in set(official["plant_id"]):
            missing.append("no official D+1 today")
        if p.id not in bands:
            missing.append("not in the week backtest")
        lacks = [
            k for k in ISSUE_LEADS if not week_model_path(p.id, k, models_dir).exists()
        ]
        if lacks:
            missing.append(f"no week model for D+{lacks}")
        if missing:
            problems[p.id] = "; ".join(missing)
    return problems


def run(
    day: pd.Timestamp,
    plants: list[Plant],
    directory: Path = WEEK_DIR,
    *,
    cache_dir: Path = PLANT_CACHE_DIR,
    models_dir: Path = PLANT_MODELS_DIR,
    official_dir: Path = FORECAST_DIR,
    backtest_path: Path = WEEK_BACKTEST_JSON,
    outages_path: Path = OUTAGES_CONFIG,
    inputs_dir: Path | None = None,
) -> pd.DataFrame:
    """Issue (and lock) the week of ``day``. ``inputs_dir``: where the write-once
    weather snapshot ``week_<D>.parquet`` goes (``None``: none, e.g. a replay)."""
    path = week_path(day, directory)
    if path.exists():  # locked: never re-issued
        logger.info("%s already issued — not re-issuing", path)
        return pd.read_parquet(path)
    official = _official(day, official_dir)
    if not backtest_path.exists():
        raise SystemExit(f"{backtest_path} missing: run --stage evaluate first")
    bands = json.loads(backtest_path.read_text())["plants"]
    plants = drop_unready(
        plants,
        _week_problems(plants, official, bands, models_dir),
        "week",
        "To add the plant: `python scripts/plants_week.py --stage evaluate` (all "
        "plants; rewrites week_backtest.json) then `--stage refit --plant <id>`; "
        "see \"ADD A PLANT\" in config/plants.toml.",
    )
    refresh_plant_cache(plants, obs_cutoff(day), cache_dir=cache_dir)
    series = {p.id: load_plant_series(p, cache_dir) for p in plants}
    stale = {
        i: s.index.max() for i, s in series.items() if s.index.max() < obs_cutoff(day)
    }
    if stale:
        raise SystemExit(
            f"ONS published less than {obs_cutoff(day)} for {stale} — retry later"
        )
    outages = load_outages(plants, outages_path)  # a bad schedule refuses to issue
    models = {
        p.id: {k: _load_week_model(p, k, day, models_dir) for k in ISSUE_LEADS}
        for p in plants
    }
    fallbacks = {
        p.id: {
            k: _load_week_fallback(p, k, day, models_dir)
            for k in ISSUE_LEADS
            if models[p.id][k].meta.get("nwp_extra")
        }
        for p in plants
    }
    nwp = live_nwp_for_issue(
        [p.location for p in plants], issue_time(day), lead_days=tuple(ISSUE_LEADS)
    )
    wanted: dict[str, set[int]] = {}
    for per_plant in models.values():
        for lead, mod in per_plant.items():
            for m in mod.meta.get("nwp_extra", []):
                wanted.setdefault(m, set()).add(lead)
    extra = (
        live_week_extra([p.location for p in plants], issue_time(day), wanted)
        if wanted
        else {}
    )
    oni = fetch_oni(cache_path=ONI_CACHE, refresh=True)
    forecast = pd.concat(
        [
            issue_plant(
                p,
                day,
                series[p.id],
                nwp,
                oni,
                models[p.id],
                official,
                bands[p.id]["leads"],
                outages,
                extra_nwp=extra,
                fallbacks=fallbacks[p.id],
            )
            for p in plants
        ],
        ignore_index=True,
    )
    forecast = _fill_stop_defaults(forecast)
    if not write_parquet_once(forecast, path):  # lost a race with another run
        return pd.read_parquet(path)
    logger.info("issued %s (%d rows)", path, len(forecast))
    if inputs_dir is not None:
        write_weather_snapshot(
            Path(inputs_dir) / f"week_{day:%Y-%m-%d}.parquet",
            lambda: weather_snapshot(day, plants, models, nwp, extra),
        )
        # The full week NWP as fetched (H142, docs/results/ne_week_shadow.md: read by
        # the shadow sol_week after this step). Write-once; a failure is a warning.
        write_weather_snapshot(
            Path(inputs_dir) / f"week_nwp_{day:%Y-%m-%d}.parquet",
            lambda: week_nwp_table(nwp, extra),
        )
    return forecast


def week_nwp_table(
    nwp: pd.DataFrame, extra: Mapping[str, pd.DataFrame | None]
) -> pd.DataFrame:
    """The week NWP of the issue as fetched (GFS plus every extra model that came),
    one table with a ``model`` column; full precision, nothing selected."""
    parts = [nwp.assign(model=NWP_MODEL)]
    parts += [f.assign(model=m) for m, f in extra.items() if f is not None]
    return pd.concat(parts, ignore_index=True)


def _newest(directory: Path, pattern: str) -> pd.DataFrame:
    files = sorted(directory.glob(pattern)) if directory.is_dir() else []
    return pd.read_parquet(files[-1]) if files else pd.DataFrame()


def refresh_outages_json(
    plants: list[Plant],
    *,
    outages_path: Path = OUTAGES_CONFIG,
    out_path: Path = OUTAGES_JSON,
    week_dir: Path = WEEK_DIR,
    morning_dir: Path = MORNING_DIR,
    now: pd.Timestamp | None = None,
) -> dict:
    """Write ``outages.json`` (active/upcoming stops, MWh lost, maintenance day).

    The hourly forecast behind the MWh is the newest week file, with the newest
    morning update laid over the hours it covers (fresher). Runs after every
    issue attempt, so an edit of ``config/outages.toml`` shows up on the next one.
    """
    now = now or pd.Timestamp.now(tz=FORTALEZA_TZ)
    week = _newest(week_dir, "week_*.parquet")
    morning = _newest(morning_dir, "morning_*.parquet")
    cols = ["plant_id", "target_time", "q50", "raw_q50"]
    parts = [f[[c for c in cols if c in f.columns]] for f in (week, morning) if len(f)]
    hourly = (
        pd.concat(parts, ignore_index=True).drop_duplicates(
            ["plant_id", "target_time"], keep="last"
        )
        if parts
        else None
    )
    if hourly is not None and "raw_q50" in hourly.columns:
        hourly["raw_q50"] = hourly["raw_q50"].fillna(hourly["q50"])
    maintenance = {}
    if len(week):
        days = week.drop_duplicates(["plant_id", "lead_days"])
        for pid, rows in days.groupby("plant_id"):
            maintenance[str(pid)] = maintenance_pick(rows)
    payload = outages_payload(
        load_outages(plants, outages_path), plants, hourly, now, maintenance=maintenance
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        out_path, json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    )
    return payload


def render_issue(forecast: pd.DataFrame) -> str:
    days = forecast.drop_duplicates(["plant_id", "lead_days"])[
        [
            "plant_id",
            "lead_days",
            "target_date",
            "day_q10_mwh",
            "day_q50_mwh",
            "day_q90_mwh",
            "work_q50_mwh",
            "source",
        ]
    ]
    return days.round(1).to_string(index=False)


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
    parser.add_argument("--date", help="replay a past issue date D (needs --out)")
    parser.add_argument("--out", type=Path, help="replay directory (never the log)")
    parser.add_argument(
        "--recompute", action="store_true", help="ignore cached walk-forward preds"
    )
    args = parser.parse_args(argv)
    if args.date and (
        args.out is None
        or args.out.resolve() == WEEK_DIR.resolve()
        or ri.inside_log_tree(args.out)
    ):
        # A forecast written after its issue time is not prospective evidence.
        parser.error("--date replays must go to --out, not data/forecasts/plants/week")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    plants = load_plants(args.config, args.plant)
    catalog = load_plants(args.config) if args.plant else None  # --plant: merge
    if args.stage == "nwp":
        nulls = stage_nwp(settings, plants).isna().mean().round(3)
        logger.info("NWP null share:\n%s", nulls)
        for model, frame in stage_nwp_extra(
            settings, plants, needed_models(plants)
        ).items():
            logger.info("%s null share:\n%s", model, frame.isna().mean().round(3))
    elif args.stage == "evaluate":
        print(
            stage_evaluate(settings, plants, recompute=args.recompute, catalog=catalog)
        )
    elif args.stage == "refit":
        stage_refit(settings, plants, force_promote=args.force_promote)
    else:
        now = pd.Timestamp.now(tz=FORTALEZA_TZ)
        if args.date:
            day = pd.Timestamp(args.date)
        else:
            day = now.tz_localize(None).normalize()
            if now.hour < ISSUE_HOUR:
                raise SystemExit(f"{now}: before {ISSUE_HOUR}:00 BRT, nothing to issue")
        if issue_time(day) > now:
            raise SystemExit(f"issue time {issue_time(day)} is in the future")
        issued = run(
            day,
            plants,
            args.out or WEEK_DIR,
            inputs_dir=None if args.out else INPUTS_DIR,  # replays leave no snapshot
        )
        print(render_issue(issued))
        if not args.out:  # replays never touch the published files
            refresh_outages_json(plants)
    return 0


if __name__ == "__main__":
    sys.exit(main())
