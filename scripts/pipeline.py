#!/usr/bin/env python
"""Real-data pipeline: backfill (ONS + NASA POWER) → materialize → walk-forward.

Stages (``--stage``, default ``all``), all idempotent/resumable — existing
outputs are skipped so a re-run after an interruption picks up where it stopped:

1. ``backfill`` — NASA POWER hourly (5 sites) and ONS ``geracao-usina-2`` (NE
   solar/wind, centralized), one canonical parquet per source/id/year under
   ``data/raw/``. Large ONS CSVs are streamed to a scratch file and deleted after
   ingestion, so only the small canonical parquets persist.
2. ``materialize`` — site-matched feature frame per tech → ``data/processed/``
   (plus the regional-mean ablation).
3. ``evaluate`` — expanding-window walk-forward, skill vs persistence per horizon
   for every model; prints the tables and writes ``docs/results/phase9_real_data.md``.

Usage::

    PYTHONPATH=src python scripts/pipeline.py --stage all
    PYTHONPATH=src python scripts/pipeline.py --stage evaluate
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.config import Settings
from data.exceptions import SourceError
from data.features import (
    ENSO_LAG_MONTHS,
    TARGET_LAG_HOURS,
    enso_lag_column,
    target_lag_column,
)
from data.io import records_to_frame, write_parquet
from data.locations import NE_LOCATIONS
from data.merge import TECH_SITES, load_and_build
from data.sources.enso import fetch_oni
from data.sources.nasa_power import fetch_nasa_power
from data.sources.ons import (
    ckan_resource_urls,
    download_ons_csv,
    ingest_ons_path,
    load_capacity_reference,
    ons_year_resource_urls,
)
from evaluation.backtesting import (
    expanding_window_splits,
    walk_forward_evaluate,
    walk_forward_predictions,
)
from evaluation.conformal import EnbPIConformal
from evaluation.metrics import mae, rmse, skill_score
from evaluation.probabilistic import coverage_rate, crps_quantile, interval_width
from models.forecasting import (
    ClimatologyForecaster,
    LightGBMPerHorizon,
    PersistenceForecaster,
    prediction_time_feature_columns,
)
from models.quantile_forecaster import QuantileLGBMForecaster

logger = logging.getLogger("pipeline")

BACKFILL_YEARS = tuple(range(2019, 2025))  # 2019-01-01 .. 2024-12-31
HORIZONS = (1, 6, 12, 24, 48, 72)
ONS_DATASET = "geracao-usina-2"
TEST_YEAR = 2024  # walk-forward test period (train on everything before)

# Ablation row order (paper Table 1). The three LightGBM rows share the same
# learner and differ only in the feature set, isolating what each family buys:
#   lgbm_weather  — weather + calendar only (the misspecified static regression)
#   lgbm_ar       — + autoregressive target lags (recovers short-horizon skill)
#   lgbm_ar_enso  — + ENSO lags (the ENSO teleconnection contribution)
MODEL_ORDER: tuple[str, ...] = (
    "persistence",
    "climatology",
    "lgbm_weather",
    "lgbm_ar",
    "lgbm_ar_enso",
    "lgbm_ar_enso_wide",  # Option-1 ablation: AR+ENSO features over all 5 sites
)
TECH_TITLES = {"sol": "NE Solar Generation", "eol": "NE Wind Generation"}


def _lag_columns(frame: pd.DataFrame) -> list[str]:
    return [
        target_lag_column(lag)
        for lag in TARGET_LAG_HOURS
        if target_lag_column(lag) in frame.columns
    ]


def _enso_columns(frame: pd.DataFrame) -> list[str]:
    return [
        enso_lag_column(lag)
        for lag in ENSO_LAG_MONTHS
        if enso_lag_column(lag) in frame.columns
    ]


def _weather_calendar_columns(frame: pd.DataFrame) -> list[str]:
    """Prediction-time features minus the autoregressive-lag and ENSO groups."""
    drop = {*_lag_columns(frame), *_enso_columns(frame)}
    return [c for c in prediction_time_feature_columns(frame.columns) if c not in drop]


def _build_models(frame: pd.DataFrame) -> dict[str, Callable[[], Any]]:
    """Fresh-forecaster factories for ``frame``; LightGBM rows capture their group."""
    weather = _weather_calendar_columns(frame)
    autoregressive = [*weather, *_lag_columns(frame)]
    ar_enso = [*autoregressive, *_enso_columns(frame)]
    return {
        "persistence": PersistenceForecaster,
        "climatology": ClimatologyForecaster,
        "lgbm_weather": lambda: LightGBMPerHorizon(HORIZONS, feature_columns=weather),
        "lgbm_ar": lambda: LightGBMPerHorizon(HORIZONS, feature_columns=autoregressive),
        "lgbm_ar_enso": lambda: LightGBMPerHorizon(HORIZONS, feature_columns=ar_enso),
    }


# --------------------------------------------------------------------------- #
# Stage 1 — backfill
# --------------------------------------------------------------------------- #


def backfill_nasa(settings: Settings, years: tuple[int, ...]) -> None:
    root = settings.raw_dir / "nasa_power"
    for location in NE_LOCATIONS:
        for year in years:
            out = root / location.location_id / f"{year}.parquet"
            if out.exists():
                logger.info("skip NASA %s %d (exists)", location.location_id, year)
                continue
            logger.info("fetch NASA %s %d", location.location_id, year)
            records = fetch_nasa_power(
                location, date(year, 1, 1), date(year, 12, 31), settings=settings
            )
            write_parquet(records_to_frame(records), out)


def backfill_ons(
    settings: Settings,
    years: tuple[int, ...],
    *,
    capacity_ref: dict[str, Any] | None = None,
) -> None:
    root = settings.raw_dir / "ons"
    targets = ("ne_sol", "ne_eol")
    capacity_ref = capacity_ref or load_capacity_reference(settings=settings)
    all_urls: list[str] | None = None
    scratch = Path(tempfile.gettempdir())

    for year in years:
        outs = {t: root / t / f"{year}.parquet" for t in targets}
        if all(path.exists() for path in outs.values()):
            logger.info("skip ONS %d (exists)", year)
            continue
        if all_urls is None:
            all_urls = ckan_resource_urls(ONS_DATASET, settings=settings)
        year_urls = ons_year_resource_urls(all_urls, year)
        if not year_urls:
            logger.warning("no ONS resources for %d; skipping", year)
            continue

        records = []
        for url in year_urls:
            tmp = scratch / Path(url).name
            for attempt in range(1, 4):  # transient S3/network timeouts happen
                try:
                    logger.info("stream ONS %s (attempt %d)", url, attempt)
                    download_ons_csv(url, tmp)
                    records.extend(ingest_ons_path(tmp, capacity_ref))
                    break
                except SourceError as exc:
                    logger.warning("ONS %s attempt %d failed: %s", url, attempt, exc)
                    if attempt == 3:
                        raise
                    time.sleep(5 * attempt)
                finally:
                    tmp.unlink(missing_ok=True)

        frame = records_to_frame(records)
        for tech_id, path in outs.items():
            subset = frame[frame["location_id"] == tech_id].reset_index(drop=True)
            write_parquet(subset, path)
            logger.info("wrote %s (%d rows)", path, len(subset))


# --------------------------------------------------------------------------- #
# Stage 2 — materialize
# --------------------------------------------------------------------------- #


def materialize(settings: Settings, years: tuple[int, ...]) -> None:
    for tech in ("sol", "eol"):
        for regional_mean, suffix in ((False, ""), (True, "_regional_mean")):
            frame = load_and_build(
                tech, years, settings=settings, regional_mean=regional_mean
            )
            out = settings.processed_dir / f"features_{tech}{suffix}.parquet"
            write_parquet(frame, out)
            logger.info("wrote %s (%d rows, %d cols)", out, len(frame), frame.shape[1])
        # Option-1 per-site-wide ablation: all five NE sites widened.
        wide = load_and_build(tech, years, settings=settings, style="per_site_wide")
        out = settings.processed_dir / f"features_{tech}_wide.parquet"
        write_parquet(wide, out)
        logger.info("wrote %s (%d rows, %d cols)", out, len(wide), wide.shape[1])


# --------------------------------------------------------------------------- #
# Stage 3 — evaluate + report
# --------------------------------------------------------------------------- #


def _initial_train_days(frame: pd.DataFrame) -> int:
    """Days from the first timestamp to ``TEST_YEAR``-01-01 (test == TEST_YEAR)."""
    start = pd.Timestamp(frame["timestamp"].min())
    boundary = pd.Timestamp(f"{TEST_YEAR}-01-01", tz=start.tz)
    return int((boundary - start).days)


def _skill_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows = models, cols = horizons, values = skill vs persistence."""
    train_days = _initial_train_days(frame)
    rows: dict[str, dict[int, float]] = {}
    for label, factory in _build_models(frame).items():
        result = walk_forward_evaluate(
            frame,
            factory,
            horizons=HORIZONS,
            initial_train_days=train_days,
        )
        rows[label] = {h: float(result.loc[h, "skill_rmse"]) for h in result.index}
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.reindex(columns=list(HORIZONS))


def _wide_skill_row(frame: pd.DataFrame) -> dict[int, float]:
    """Skill vs persistence for lgbm_ar_enso on the per-site-wide (5-site) frame."""
    features = [
        *_weather_calendar_columns(frame),
        *_lag_columns(frame),
        *_enso_columns(frame),
    ]
    result = walk_forward_evaluate(
        frame,
        lambda: LightGBMPerHorizon(HORIZONS, feature_columns=features),
        horizons=HORIZONS,
        initial_train_days=_initial_train_days(frame),
    )
    return {h: float(result.loc[h, "skill_rmse"]) for h in result.index}


def _format_table(tech: str, table: pd.DataFrame) -> str:
    header = f"{'model':<18}" + "".join(f"h{h:<6}" for h in HORIZONS)
    lines = [f"=== ne_{tech} — {TECH_TITLES[tech]} ===", header]
    for label in MODEL_ORDER:
        values = "".join(f"{table.loc[label, h]:<7.2f}" for h in HORIZONS)
        lines.append(f"{label:<18}{values}")
    return "\n".join(lines)


def _coverage(frame: pd.DataFrame) -> dict[str, object]:
    ts = pd.DatetimeIndex(frame["timestamp"]).sort_values()
    span_hours = int((ts.max() - ts.min()) / pd.Timedelta(hours=1)) + 1
    dropped = 100.0 * (1.0 - len(frame) / span_hours) if span_hours else 0.0
    return {
        "start": ts.min(),
        "end": ts.max(),
        "n_hours": len(frame),
        "span_hours": span_hours,
        "dropped_pct": dropped,
    }


def _enso_context(settings: Settings) -> str:
    """ONI state for each month of the test year (El Niño ≥ 0.5, La Niña ≤ −0.5)."""
    try:
        oni = fetch_oni(settings=settings)
    except SourceError:
        return (
            "ONI unavailable (NOAA CPC unreachable in this environment); ENSO lags "
            "were omitted from the feature set. Climatology: 2024 opened in El Niño "
            "and relaxed toward neutral. Seed data/reference/enso_oni_cache.parquet "
            "where NOAA CPC is reachable, then re-run materialize + evaluate."
        )
    year = oni[(oni.index.year == TEST_YEAR)]
    parts = []
    for month_end, value in year.items():
        state = "El Niño" if value >= 0.5 else "La Niña" if value <= -0.5 else "neutral"
        parts.append(f"{month_end.strftime('%Y-%m')}: {value:+.2f} ({state})")
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Table 2 — ENSO regime split (does the ENSO signal pay off by regime?)
# --------------------------------------------------------------------------- #

# Skip h1: autoregressive lags dominate one-hour-ahead, so the ENSO signal is
# irrelevant there. The regime split is where the ENSO-lag features should earn
# their place, so it runs the ENSO model over a test span covering both regimes.
REGIME_HORIZONS: tuple[int, ...] = (6, 12, 24, 48, 72)
REGIME_ORDER: tuple[str, ...] = ("la_nina", "neutral", "el_nino")
# Train on 2019 only, so the walk-forward test spans 2020–2024 — long enough to
# cover the 2020–2022 La Niña and the 2023–2024 El Niño.
REGIME_TRAIN_DAYS = 365


def _oni_regime(value: float) -> str | None:
    """ONI -> regime label: La Niña <= -0.5, El Niño >= +0.5, else neutral."""
    if pd.isna(value):
        return None
    if value <= -0.5:
        return "la_nina"
    if value >= 0.5:
        return "el_nino"
    return "neutral"


def _regime_of_target(target_times: pd.Series, oni: pd.Series) -> pd.Series:
    """Regime of each target_time, by the ONI of its (UTC-3 wall-clock) month."""
    oni_by_period = oni.copy()
    oni_by_period.index = oni.index.to_period("M")
    tt = pd.to_datetime(pd.Series(target_times).reset_index(drop=True))
    if tt.dt.tz is not None:
        tt = tt.dt.tz_localize(None)
    return tt.dt.to_period("M").map(oni_by_period).map(_oni_regime)


def _regime_skill_table(frame: pd.DataFrame, oni: pd.Series) -> pd.DataFrame:
    """Skill vs persistence per (regime, horizon) for the lgbm_ar_enso model."""
    ar_enso = [
        *_weather_calendar_columns(frame),
        *_lag_columns(frame),
        *_enso_columns(frame),
    ]
    model_all, reference_all = walk_forward_predictions(
        frame,
        lambda: LightGBMPerHorizon(REGIME_HORIZONS, feature_columns=ar_enso),
        horizons=REGIME_HORIZONS,
        initial_train_days=REGIME_TRAIN_DAYS,
    )
    model_all = model_all.assign(
        regime=_regime_of_target(model_all["target_time"], oni).to_numpy()
    )
    reference_all = reference_all.assign(
        regime=_regime_of_target(reference_all["target_time"], oni).to_numpy()
    )

    rows: dict[str, dict[int, float]] = {}
    for regime in REGIME_ORDER:
        m_r = model_all[model_all["regime"] == regime]
        r_r = reference_all[reference_all["regime"] == regime]
        rows[regime] = {}
        for horizon in REGIME_HORIZONS:
            m_h = m_r[m_r["horizon"] == horizon]
            r_h = r_r[r_r["horizon"] == horizon]
            rows[regime][horizon] = (
                skill_score(
                    rmse(m_h["y_true"], m_h["y_pred"]),
                    rmse(r_h["y_true"], r_h["y_pred"]),
                )
                if len(m_h) and len(r_h)
                else float("nan")
            )
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.reindex(index=list(REGIME_ORDER), columns=list(REGIME_HORIZONS))


def _format_table2(tech: str, table: pd.DataFrame) -> str:
    header = "regime        " + "".join(f"h{h:<6}" for h in REGIME_HORIZONS)
    lines = [f"=== Table 2 — ENSO Regime Split (lgbm_ar_enso, ne_{tech}) ===", header]
    for regime in REGIME_ORDER:
        values = "".join(f"{table.loc[regime, h]:<7.2f}" for h in REGIME_HORIZONS)
        lines.append(f"{regime:<14}{values}")
    return "\n".join(lines)


def _regime_counts(frame: pd.DataFrame, oni: pd.Series) -> str:
    """One line: how many test target-hours fall in each regime (>= 2020)."""
    ts = pd.DatetimeIndex(frame["timestamp"])
    test = frame[ts >= pd.Timestamp("2020-01-01", tz=ts.tz)]
    regimes = _regime_of_target(test["timestamp"], oni)
    counts = regimes.value_counts()
    return ", ".join(f"{r}={int(counts.get(r, 0))}h" for r in REGIME_ORDER)


# --------------------------------------------------------------------------- #
# Table 3 — probabilistic (CRPS + coverage + width) & Table 4 — quantile regime
# --------------------------------------------------------------------------- #

QUANTILES: list[float] = [0.1, 0.5, 0.9]
# Quarterly refit: the quantile model fits 15 sub-models per fold (5 horizons ×
# 3 quantiles), so a 90-day test block keeps the 2020–2024 walk-forward tractable
# without collapsing the out-of-sample discipline.
PROB_TEST_DAYS = 90


def _ar_enso_features(frame: pd.DataFrame) -> list[str]:
    return [
        *_weather_calendar_columns(frame),
        *_lag_columns(frame),
        *_enso_columns(frame),
    ]


def _quantile_walk_forward(frame: pd.DataFrame) -> pd.DataFrame:
    """Long quantile predictions over the 2020–2024 walk-forward.

    Columns: origin, horizon, target_time, quantile, y_pred, y_true. Feeds both
    Table 3 (aggregate) and Table 4 (regime split), so it runs once per tech.
    """
    model_all, _ = walk_forward_predictions(
        frame,
        lambda: QuantileLGBMForecaster(
            REGIME_HORIZONS,
            quantiles=QUANTILES,
            feature_columns=_ar_enso_features(frame),
        ),
        horizons=REGIME_HORIZONS,
        initial_train_days=REGIME_TRAIN_DAYS,
        test_days=PROB_TEST_DAYS,
    )
    return model_all


def _pivot_quantiles(long_preds: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(y_true, quantile matrix aligned to QUANTILES) for one horizon's long preds."""
    wide = long_preds.pivot_table(
        index=["origin", "target_time"], columns="quantile", values="y_pred"
    )
    truth = (
        long_preds.drop_duplicates(["origin", "target_time"])
        .set_index(["origin", "target_time"])["y_true"]
        .reindex(wide.index)
    )
    return truth.to_numpy(), wide[QUANTILES].to_numpy()


def _quantile_prob_metrics(
    preds: pd.DataFrame,
) -> dict[int, tuple[float, float, float]]:
    """Per horizon: (CRPS, coverage of the 10/90 interval, interval width)."""
    out: dict[int, tuple[float, float, float]] = {}
    for horizon in REGIME_HORIZONS:
        y, qmat = _pivot_quantiles(preds[preds["horizon"] == horizon])
        out[horizon] = (
            crps_quantile(y, qmat, QUANTILES),
            coverage_rate(y, qmat[:, 0], qmat[:, -1]),
            interval_width(qmat[:, 0], qmat[:, -1]),
        )
    return out


def _point_crps(frame: pd.DataFrame) -> dict[int, float]:
    """Per horizon CRPS of the lgbm_ar_enso point forecast (CRPS of a point == MAE)."""
    model_all, _ = walk_forward_predictions(
        frame,
        lambda: LightGBMPerHorizon(
            REGIME_HORIZONS, feature_columns=_ar_enso_features(frame)
        ),
        horizons=REGIME_HORIZONS,
        initial_train_days=REGIME_TRAIN_DAYS,
        test_days=PROB_TEST_DAYS,
    )
    return {
        horizon: mae(
            model_all[model_all["horizon"] == horizon]["y_true"],
            model_all[model_all["horizon"] == horizon]["y_pred"],
        )
        for horizon in REGIME_HORIZONS
    }


def _climatology_prob(frame: pd.DataFrame) -> dict[int, tuple[float, float, float]]:
    """Per horizon (distributional CRPS, coverage, width) for climatology.

    Scores each test target against the fold's empirical per-(hour, month) sample:
    CRPS by the ensemble estimator, coverage/width from the sample's 10th/90th
    percentiles — the distributional baseline the quantile model must beat.
    """
    truth = frame.set_index("timestamp")["y"]
    acc: dict[int, dict[str, list[float]]] = {
        h: {"crps": [], "cov": [], "wid": []} for h in REGIME_HORIZONS
    }
    for train_index, test_index in expanding_window_splits(
        pd.DatetimeIndex(frame["timestamp"]),
        initial_train_days=REGIME_TRAIN_DAYS,
        test_days=PROB_TEST_DAYS,
    ):
        clim = ClimatologyForecaster().fit(frame[frame["timestamp"].isin(train_index)])
        for horizon in REGIME_HORIZONS:
            target_times = pd.DatetimeIndex(test_index) + pd.Timedelta(hours=horizon)
            y_true = truth.reindex(target_times).to_numpy()
            members_list = clim.predict_members(target_times)
            for observed, members in zip(y_true, members_list, strict=True):
                if np.isnan(observed):
                    continue
                sample = np.asarray(members, dtype=float)
                crps_i = np.mean(np.abs(sample - observed)) - 0.5 * np.mean(
                    np.abs(sample[:, None] - sample[None, :])
                )
                low, high = np.percentile(sample, 10.0), np.percentile(sample, 90.0)
                acc[horizon]["crps"].append(float(crps_i))
                acc[horizon]["cov"].append(float(low <= observed <= high))
                acc[horizon]["wid"].append(float(high - low))
    return {
        h: (
            float(np.mean(a["crps"])),
            float(np.mean(a["cov"])),
            float(np.mean(a["wid"])),
        )
        for h, a in acc.items()
    }


def _fmt_metric(value: float | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return f"{'—':<7}"
    return f"{value:<7.3f}"


def _format_table3(
    tech: str,
    clim: dict[int, tuple[float, float, float]],
    point: dict[int, float],
    quant: dict[int, tuple[float, float, float]],
) -> str:
    header = f"{'metric':<7}{'model':<15}" + "".join(
        f"h{h:<6}" for h in REGIME_HORIZONS
    )
    lines = [f"=== Table 3 — Probabilistic (ne_{tech}) ===", header]

    def add(metric: str, label: str, values: list[float | None]) -> None:
        lines.append(
            f"{metric:<7}{label:<15}" + "".join(_fmt_metric(v) for v in values)
        )

    na: list[float | None] = [None] * len(REGIME_HORIZONS)
    add("CRPS", "climatology", [clim[h][0] for h in REGIME_HORIZONS])
    add("CRPS", "lgbm_ar_enso", [point[h] for h in REGIME_HORIZONS])
    add("CRPS", "quantile_lgbm", [quant[h][0] for h in REGIME_HORIZONS])
    add("cover", "climatology", [clim[h][1] for h in REGIME_HORIZONS])
    add("cover", "lgbm_ar_enso", na)  # point forecast has no interval
    add("cover", "quantile_lgbm", [quant[h][1] for h in REGIME_HORIZONS])
    add("width", "climatology", [clim[h][2] for h in REGIME_HORIZONS])
    add("width", "lgbm_ar_enso", na)
    add("width", "quantile_lgbm", [quant[h][2] for h in REGIME_HORIZONS])
    return "\n".join(lines)


def _quantile_regime_crps(preds: pd.DataFrame, oni: pd.Series) -> pd.DataFrame:
    """CRPS per (regime, horizon) for the quantile model (Table 4)."""
    preds = preds.assign(regime=_regime_of_target(preds["target_time"], oni).to_numpy())
    rows: dict[str, dict[int, float]] = {}
    for regime in REGIME_ORDER:
        regime_preds = preds[preds["regime"] == regime]
        rows[regime] = {}
        for horizon in REGIME_HORIZONS:
            horizon_preds = regime_preds[regime_preds["horizon"] == horizon]
            if horizon_preds.empty:
                rows[regime][horizon] = float("nan")
                continue
            y, qmat = _pivot_quantiles(horizon_preds)
            rows[regime][horizon] = crps_quantile(y, qmat, QUANTILES)
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.reindex(index=list(REGIME_ORDER), columns=list(REGIME_HORIZONS))


def _format_table4(tech: str, table: pd.DataFrame) -> str:
    header = "regime        " + "".join(f"h{h:<6}" for h in REGIME_HORIZONS)
    lines = [
        f"=== Table 4 — ENSO Regime Split · CRPS (quantile_lgbm, ne_{tech}) ===",
        header,
    ]
    for regime in REGIME_ORDER:
        values = "".join(f"{table.loc[regime, h]:<7.4f}" for h in REGIME_HORIZONS)
        lines.append(f"{regime:<14}{values}")
    return "\n".join(lines)


def _climatology_regime_crps(
    frame: pd.DataFrame, oni: pd.Series
) -> dict[tuple[str, int], float]:
    """Distributional climatology CRPS per (regime, horizon).

    The regime-difficulty baseline for Table 4b: the same expanding-window folds as
    the quantile model, per-target climatology CRPS bucketed by the target's ENSO
    regime. Both models train on the full window and are scored on the identical
    per-regime targets, so the skill score isolates the model's within-regime value.
    """
    truth = frame.set_index("timestamp")["y"]
    acc: dict[tuple[str, int], list[float]] = {
        (r, h): [] for r in REGIME_ORDER for h in REGIME_HORIZONS
    }
    for train_index, test_index in expanding_window_splits(
        pd.DatetimeIndex(frame["timestamp"]),
        initial_train_days=REGIME_TRAIN_DAYS,
        test_days=PROB_TEST_DAYS,
    ):
        clim = ClimatologyForecaster().fit(frame[frame["timestamp"].isin(train_index)])
        for horizon in REGIME_HORIZONS:
            target_times = pd.DatetimeIndex(test_index) + pd.Timedelta(hours=horizon)
            y_true = truth.reindex(target_times).to_numpy()
            regimes = _regime_of_target(pd.Series(target_times), oni).to_numpy()
            members_list = clim.predict_members(target_times)
            for observed, members, regime in zip(
                y_true, members_list, regimes, strict=True
            ):
                if np.isnan(observed) or regime is None:
                    continue
                sample = np.asarray(members, dtype=float)
                crps_i = np.mean(np.abs(sample - observed)) - 0.5 * np.mean(
                    np.abs(sample[:, None] - sample[None, :])
                )
                acc[(regime, horizon)].append(float(crps_i))
    return {
        key: (float(np.mean(values)) if values else float("nan"))
        for key, values in acc.items()
    }


def _regime_crps_skill(
    qpreds: pd.DataFrame, frame: pd.DataFrame, oni: pd.Series
) -> pd.DataFrame:
    """CRPS skill vs intra-regime climatology per (regime, horizon) — Table 4b."""
    quantile = _quantile_regime_crps(qpreds, oni)
    climatology = _climatology_regime_crps(frame, oni)
    rows: dict[str, dict[int, float]] = {}
    for regime in REGIME_ORDER:
        rows[regime] = {
            horizon: skill_score(
                quantile.loc[regime, horizon], climatology[(regime, horizon)]
            )
            for horizon in REGIME_HORIZONS
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.reindex(index=list(REGIME_ORDER), columns=list(REGIME_HORIZONS))


def _format_table4b(tech: str, table: pd.DataFrame) -> str:
    header = "regime        " + "".join(f"h{h:<6}" for h in REGIME_HORIZONS)
    lines = [
        f"=== Table 4b — ENSO Regime Split · CRPS skill vs climatology "
        f"(quantile_lgbm, ne_{tech}) ===",
        header,
    ]
    for regime in REGIME_ORDER:
        values = "".join(f"{table.loc[regime, h]:<7.3f}" for h in REGIME_HORIZONS)
        lines.append(f"{regime:<14}{values}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Table 5 — conformal calibration coverage (raw quantiles vs EnbPI conformal)
# --------------------------------------------------------------------------- #

CAL_YEAR = 2023  # held out from training as the conformal calibration block


# Online EnbPI residual window (~90 days of hourly residuals), so the interval
# tracks 2024 drift instead of being frozen at the 2023 calibration scale.
CONFORMAL_WINDOW = 2160


def _online_coverage_for_horizon(
    frame: pd.DataFrame,
    model: QuantileLGBMForecaster,
    cal: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    truth: pd.Series,
    *,
    alpha: float = 0.10,
) -> float:
    """EnbPI online coverage: seed on 2023, update with each realized 2024 residual.

    Causal by construction: at origin ``i`` only the residual from origin ``i-h``
    (whose target time is now) has been observed, so it is the one added before the
    interval for origin ``i`` is formed.
    """
    h = int(horizon)
    cal_origins = pd.DatetimeIndex(cal["timestamp"]).sort_values()
    cal_resid = (
        truth.reindex(cal_origins + pd.Timedelta(hours=h)).to_numpy()
        - model._median_predict(frame, cal_origins, h).to_numpy()
    )
    conformal = EnbPIConformal(window=CONFORMAL_WINDOW).fit(cal_resid)

    test_origins = pd.DatetimeIndex(test["timestamp"]).sort_values()
    median = model._median_predict(frame, test_origins, h).to_numpy()
    actual = truth.reindex(test_origins + pd.Timedelta(hours=h)).to_numpy()
    residual = actual - median

    covered: list[bool] = []
    for i in range(len(test_origins)):
        if i - h >= 0 and not np.isnan(residual[i - h]):
            conformal.update(residual[i - h])
        if np.isnan(actual[i]):
            continue
        low, high = conformal.predict(np.array([median[i]]), alpha=alpha)
        covered.append(bool(low[0] <= actual[i] <= high[0]))
    return float(np.mean(covered)) if covered else float("nan")


def _conformal_coverage(frame: pd.DataFrame) -> dict[int, tuple[float, float, float]]:
    """Per horizon (raw 10/90, static-conformal, online-EnbPI) coverage on 2024.

    Single temporal split: train < 2023, calibrate on 2023 (held out), test 2024.
    No walk-forward and no random split — conformal on a time series demands a
    temporally held-out calibration block. The online row updates the residual
    window as 2024 unfolds, tracking the year-over-year drift the static block
    cannot see.
    """
    ts = pd.DatetimeIndex(frame["timestamp"])
    tz = ts.tz
    cal_start = pd.Timestamp(f"{CAL_YEAR}-01-01", tz=tz)
    test_start = pd.Timestamp(f"{TEST_YEAR}-01-01", tz=tz)
    train = frame[ts < cal_start]
    cal = frame[(ts >= cal_start) & (ts < test_start)]
    test = frame[ts >= test_start]

    model = QuantileLGBMForecaster(
        REGIME_HORIZONS, quantiles=QUANTILES, feature_columns=_ar_enso_features(frame)
    ).fit(train)
    model.calibrate(cal)

    truth = frame.set_index("timestamp")["y"]
    test_origins = pd.DatetimeIndex(test["timestamp"])
    raw = model.predict(frame, test_origins, REGIME_HORIZONS)
    intervals = model.predict_interval(frame, test_origins, REGIME_HORIZONS, alpha=0.10)

    out: dict[int, tuple[float, float, float]] = {}
    for horizon in REGIME_HORIZONS:
        raw_h = raw[raw["horizon"] == horizon].copy()
        raw_h["y_true"] = raw_h["target_time"].map(truth)
        raw_h = raw_h.dropna(subset=["y_true"])
        y, qmat = _pivot_quantiles(raw_h)
        raw_cov = coverage_rate(y, qmat[:, 0], qmat[:, -1])

        int_h = intervals[intervals["horizon"] == horizon].copy()
        int_h["y_true"] = int_h["target_time"].map(truth)
        int_h = int_h.dropna(subset=["y_true"])
        static_cov = coverage_rate(int_h["y_true"], int_h["lower"], int_h["upper"])

        online_cov = _online_coverage_for_horizon(
            frame, model, cal, test, horizon, truth
        )
        out[horizon] = (raw_cov, static_cov, online_cov)
    return out


def _format_table5(tech: str, coverage: dict[int, tuple[float, float, float]]) -> str:
    header = f"{'interval':<18}" + "".join(f"h{h:<6}" for h in REGIME_HORIZONS)
    lines = [
        f"=== Table 5 — Coverage (ne_{tech}; train<{CAL_YEAR}, cal {CAL_YEAR}, "
        f"test {TEST_YEAR}; target 0.80) ===",
        header,
    ]
    labels = ("raw 10/90", "conformal static", "conformal online")
    for idx, label in enumerate(labels):
        values = "".join(f"{coverage[h][idx]:<7.3f}" for h in REGIME_HORIZONS)
        lines.append(f"{label:<18}{values}")
    return "\n".join(lines)


def evaluate(settings: Settings) -> str:
    blocks: list[str] = []
    for tech in ("sol", "eol"):  # solar first, then wind (user order)
        path = settings.processed_dir / f"features_{tech}.parquet"
        frame = pd.read_parquet(path)
        table = _skill_table(frame)
        wide_frame = pd.read_parquet(
            settings.processed_dir / f"features_{tech}_wide.parquet"
        )
        table.loc["lgbm_ar_enso_wide"] = pd.Series(_wide_skill_row(wide_frame))
        cov = _coverage(frame)
        block = (
            f"{_format_table(tech, table)}\n"
            f"  sites: {', '.join(TECH_SITES[tech])}\n"
            f"  range: {cov['start']} .. {cov['end']}\n"
            f"  n_hours: {cov['n_hours']} of {cov['span_hours']} hourly steps "
            f"({cov['dropped_pct']:.1f}% dropped by inner join)\n"
        )
        blocks.append(block)
        print(block)

    # Table 2 — ENSO regime split (ne_eol first, then ne_sol, per user format).
    oni = fetch_oni(settings=settings)
    table2_blocks: list[str] = []
    for tech in ("eol", "sol"):
        frame = pd.read_parquet(settings.processed_dir / f"features_{tech}.parquet")
        table2 = _regime_skill_table(frame, oni)
        block = (
            f"{_format_table2(tech, table2)}\n"
            f"  test target-hours per regime (>= 2020): "
            f"{_regime_counts(frame, oni)}\n"
        )
        table2_blocks.append(block)
        print(block)

    # Tables 3 & 4 — probabilistic. The quantile walk-forward is the expensive
    # step, so it runs once per tech and feeds both tables.
    table3_blocks: list[str] = []
    table4_blocks: list[str] = []
    table4b_blocks: list[str] = []
    table5_blocks: list[str] = []
    for tech in ("sol", "eol"):
        frame = pd.read_parquet(settings.processed_dir / f"features_{tech}.parquet")
        qpreds = _quantile_walk_forward(frame)
        t3 = (
            _format_table3(
                tech,
                _climatology_prob(frame),
                _point_crps(frame),
                _quantile_prob_metrics(qpreds),
            )
            + "\n"
        )
        table3_blocks.append(t3)
        print(t3)
        t4 = _format_table4(tech, _quantile_regime_crps(qpreds, oni)) + "\n"
        table4_blocks.append(t4)
        print(t4)
        t4b = _format_table4b(tech, _regime_crps_skill(qpreds, frame, oni)) + "\n"
        table4b_blocks.append(t4b)
        print(t4b)
        t5 = _format_table5(tech, _conformal_coverage(frame)) + "\n"
        table5_blocks.append(t5)
        print(t5)

    enso = _enso_context(settings)
    print(f"=== ENSO context — {TEST_YEAR} test period ===\n{enso}\n")
    report = _render_report(
        blocks,
        table2_blocks,
        table3_blocks,
        table4_blocks,
        table4b_blocks,
        table5_blocks,
        enso,
    )
    out = Path("docs/results/phase9_real_data.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    logger.info("wrote %s", out)
    return report


def _render_report(
    blocks: list[str],
    table2_blocks: list[str],
    table3_blocks: list[str],
    table4_blocks: list[str],
    table4b_blocks: list[str],
    table5_blocks: list[str],
    enso: str,
) -> str:
    return (
        "# Phase 9 — real-data walk-forward skill scores (feature ablation)\n\n"
        "Expanding-window walk-forward backtest on the real ONS + NASA POWER\n"
        f"backfill (2019–2024; test period = {TEST_YEAR}). Values are **skill score\n"
        "vs persistence** per horizon (higher is better; persistence is 0 by\n"
        "definition; negative = worse than persistence). ERA5 analysis-only fields\n"
        "are excluded throughout (leakage gate).\n\n"
        "The LightGBM rows share one learner and differ only in features, so\n"
        "each row isolates what a feature family buys:\n\n"
        "- `lgbm_weather` — site-matched NASA POWER weather + calendar only. A static\n"
        "  weather→power regression with no memory of recent output; it cannot see\n"
        "  the current generation persistence trivially uses, so it loses at short\n"
        "  horizons. This is *why* the first cut scored below persistence.\n"
        "- `lgbm_ar` — adds autoregressive target lags "
        f"({', '.join(f'{h}h' for h in TARGET_LAG_HOURS)}),\n"
        "  each strictly in the past (leakage-gated). Recovers short-horizon skill.\n"
        "- `lgbm_ar_enso` — adds the ENSO/ONI teleconnection lags (3–6 months); the\n"
        "  incremental contribution shows mainly at the longer horizons.\n"
        "- `lgbm_ar_enso_wide` — same AR+ENSO features but over **all five** NE sites\n"
        "  (Option-1 ablation), not just the tech-matched three. Tests whether the\n"
        "  extra spatial structure helps or just adds noise.\n\n"
        "```\n" + "\n".join(blocks) + "```\n\n"
        "## Table 2 — ENSO regime split\n\n"
        "`lgbm_ar_enso` only, skill vs persistence per ENSO regime (h1 dropped —\n"
        "autoregressive lags dominate one-hour-ahead, so ENSO is irrelevant there).\n"
        "Regimes are assigned by the ONI of each forecast target's month: La Niña\n"
        "(ONI <= -0.5), neutral (-0.5 < ONI < +0.5), El Niño (ONI >= +0.5). The\n"
        "walk-forward trains on 2019 and tests 2020–2024, spanning the 2020–2022 La\n"
        "Niña and the 2023–2024 El Niño, so all three regimes are populated.\n\n"
        "```\n" + "\n".join(table2_blocks) + "```\n\n"
        "## Table 3 — probabilistic scores (CRPS, coverage, interval width)\n\n"
        "Distributional skill over the 2020–2024 walk-forward (quarterly refit),\n"
        "h1 dropped. `CRPS` is lower-is-better (a point forecast's CRPS equals its\n"
        "MAE); `cover` is the empirical coverage of the central 10/90 interval\n"
        "(calibrated ≈ 0.80); `width` is that interval's mean width (sharpness,\n"
        "lower is better at equal coverage). The point model `lgbm_ar_enso` emits no\n"
        "interval, so its coverage/width are `—`.\n\n"
        "```\n" + "\n".join(table3_blocks) + "```\n\n"
        "## Table 4 — probabilistic ENSO regime split\n\n"
        "`quantile_lgbm` CRPS per ENSO regime (same regimes and walk-forward as\n"
        "Table 2). The question: does the predictive distribution sharpen more in\n"
        "El Niño than La Niña — i.e. does the ENSO signal help probabilistically?\n\n"
        "```\n" + "\n".join(table4_blocks) + "```\n\n"
        "## Table 4b — probabilistic ENSO regime split, CRPS *skill*\n\n"
        "The raw Table 4 CRPS conflates model skill with regime difficulty (a noisier\n"
        "regime has higher CRPS for everyone). Table 4b normalizes it into a skill\n"
        "score `1 - CRPS_model / CRPS_climatology`, where the climatology baseline is\n"
        "scored on the **same** per-regime targets (both models train on the full\n"
        "window). Positive = the quantile model beats the regime's climatology; higher\n"
        "in El Niño than La Niña would mean the ENSO features earn their keep in the\n"
        "anomalous regime.\n\n"
        "```\n" + "\n".join(table4b_blocks) + "```\n\n"
        "## Table 5 — conformal calibration coverage\n\n"
        "The raw 10/90 quantile interval under-covers badly (target 0.80). EnbPI\n"
        f"conformal (Xu & Xie 2021) re-widens it from residuals on a **temporally\n"
        f"held-out** calibration block: train < {CAL_YEAR}, calibrate on {CAL_YEAR}, "
        f"test {TEST_YEAR}\n(single split, not walk-forward — a random split would leak "
        "future information\nand void the guarantee). `conformal static` freezes the "
        f"interval at the {CAL_YEAR}\nresidual scale; `conformal online` updates the "
        "residual window as 2024 unfolds,\ntracking the year-over-year drift "
        "(capacity growth + ENSO regime shift) that\nleaves the static band still "
        "under-covering. Online lands ≈ 0.80.\n\n"
        "```\n" + "\n".join(table5_blocks) + "```\n\n"
        f"## ENSO context ({TEST_YEAR} test period)\n\n"
        "La Niña transitioned to El Niño in mid-2023, so the test year opens in\n"
        "El Niño conditions and relaxes toward neutral — material for interpreting\n"
        "the ENSO-lag features.\n\n```\n" + enso + "\n```\n"
    )


# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["backfill", "materialize", "evaluate", "all"],
        default="all",
    )
    args = parser.parse_args(argv)
    settings = Settings()
    years = BACKFILL_YEARS

    if args.stage in ("backfill", "all"):
        backfill_nasa(settings, years)
        backfill_ons(settings, years)
    if args.stage in ("materialize", "all"):
        materialize(settings, years)
    if args.stage in ("evaluate", "all"):
        evaluate(settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
