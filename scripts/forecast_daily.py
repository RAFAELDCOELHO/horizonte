#!/usr/bin/env python
"""Daily D+1 issue: run on day D after 13:00 BRT (UTC-3, no DST).

1. Refresh the ONS store (``geracao-usina-2`` monthly CSVs) up to D-1 23:00;
   abort if ONS has not published that hour yet (the workflow retries later).
2. Fetch live GFS from the Open-Meteo Single Runs API with the *training* run
   rule (``live_nwp_for_issue``: day1 → 00–08 h, day2 → 09–23 h; parity is
   guarded by ``tests/data/test_train_serve_skew.py``). A tech whose artifact
   lists ``meta["nwp_extra"]`` (ECMWF IFS, ICON: ``docs/results/multi_nwp_extend.md``)
   also gets those models' live runs at the five sites.
3. Build the D+1 rows with the backtest builder, pass the point-in-time gate,
   predict with the monthly artifact, calibrate with ``mondrian_median_aci``
   replayed over all out-of-sample history (backtest seed + past issues). If a
   live extra model is missing or has gaps, the tech is issued with its GFS-only
   twin ``<tech>_gfs.json.gz`` and a WARNING is logged (no twin: the issue fails).
4. Write ``data/forecasts/inputs/<D>_ne.parquet`` (the NWP, ONS series, ONI and
   capacities the issue consumed; ``replay_inputs.py``) and then
   ``data/forecasts/D+1_<D>.parquet``, each exactly once (idempotent: a rerun for the
   same D is a no-op). These files are the locked prospective log; its rows carry
   ``inputs_sha256`` and ``code_sha``. The issue runs *from* the decoded snapshot.
5. Shadow variants (``config/shadow.toml``, ``scripts/shadow.py``): after production
   is on disk, each active variant is issued from the same snapshot and the same raw
   model output into ``data/forecasts/shadow/<variant>/D+1_<D>.parquet`` (same schema
   plus ``variant``). They are never served; a failure there is a ``::warning::`` and
   cannot touch the production issue. A replay also replays the shadow logs of that day.
   ``ne_points`` needs the live runs of the 18 wind-farm points of
   docs/results/ne_nwp_points.md (GFS, IFS, ICON; one grouped request set per model),
   recorded in the snapshot as ``points:<model>``; with one missing or with a hole the
   variant is not issued and nothing else changes. ``sol_points`` (docs/results/
   ne_solar_points.md, H55) does the same with the 12 UFV points
   (``sol_points:<model>``, 30 requests, ~360 weighted calls).
   ``ne_aifs`` needs the ECMWF AIFS: fetched once more per emission (the five sites in
   one grouped request set), recorded in the snapshot, and the variant is simply not
   issued that day if it is missing or has a hole (production never reads it).
6. Served recipe (``config/serving.toml``, ``src/data/serving.py``; the user's
   decision of 2026-11-03, retroactive proof): a tech configured to be served by a
   shadow recipe (the NE wind by ``ne_points``; the solar is not served) is locked
   with that recipe's rows, the ones its shadow log holds, and the log's ``recipe``
   column says so (``production_fallback``: P served because the recipe could not).
   P is still issued from the same snapshot: on those days its rows go write-once to
   ``shadow/prod_legacy/`` (before the log), and P's calibration history, the
   shadows, the night product and the shadow scoreboard read P from there. A recipe
   that cannot issue leaves the day to P, with a warning. Revert = delete the block.

    PYTHONPATH=src:scripts python scripts/forecast_daily.py [--date D --out DIR]

``--date`` replays a past issue into ``--out``. The artifact is the one whose sha256
the log recorded (the active file if it matches, else the archive
``<name>_<sha12>.json.gz``). When the log has ``inputs_sha256`` the inputs come from
that snapshot (no network, no store) and the output equals the log bit for bit, or
the command exits 2. An old log without a snapshot is replayed from the current store
and live NWP and is *approximate*.
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

import numpy as np
import pandas as pd
import replay_inputs as ri
import shadow
from operational_d1 import (
    CALIBRATOR,
    LAST_RESORT,
    MODELS_DIR,
    ONI_CACHE,
    ONS_STORE,
    alert_last_resort,
    assert_publishable,
    calib_seed_path,
    check_model_age,
    empty_nwp,
    frame_or_fallback,
    ingest_gate_reference,
    last_resort_allowed,
    last_resort_frame,
    make_calibrator,
    regime_flag,
)
from operational_d1 import (
    guarded as _guarded,
)
from pipeline import ONS_DATASET
from plants_d1 import live_extra_nwp

from data import serving
from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.io import records_to_frame, write_parquet_atomic, write_parquet_once
from data.locations import NE_LOCATIONS
from data.merge import TECH_SITES
from data.operational import (
    ISSUE_HOUR,
    NwpSpec,
    assert_point_in_time,
    build_d1_frame,
    clearsky_ghi,
    effective_nwp_version,
    issue_time,
    merge_hourly,
    obs_cutoff,
)
from data.sources.aneel_siga import ne_capacity_mw
from data.sources.enso import fetch_oni
from data.sources.ons import (
    ckan_resource_urls,
    download_ons_csv,
    ingest_ons_path,
)
from data.sources.open_meteo import live_nwp_for_issue, select_version
from evaluation import input_monitor as im
from models.d1 import D1QuantileModel, conformalize, lock_sha256, runtime_libs

logger = logging.getLogger("forecast_daily")


@contextmanager
def _stage(what: str) -> Iterator[None]:
    """INFO lines (timestamped by the log format) at the start and the end of a stage
    of the issue, with its duration. Logging only: a run that hangs (2026-11-03, 61 min
    without a line after the artifact check) then shows the stage it is stuck in."""
    start = time.monotonic()
    logger.info("stage %s: start", what)
    try:
        yield
    except BaseException:
        logger.info("stage %s: failed in %.1f s", what, time.monotonic() - start)
        raise
    logger.info("stage %s: done in %.1f s", what, time.monotonic() - start)


FORECAST_DIR = Path("data/forecasts")
TECHS = ("sol", "eol")
HOLE_WINDOW = pd.Timedelta(days=366)  # older holes are history, not refetched daily
REGIME_REFERENCE = Path(im.REFERENCE_PATH)  # the training-support reference (PSI)
T = TypeVar("T")


def forecast_path(day: pd.Timestamp, directory: Path = FORECAST_DIR) -> Path:
    return directory / f"D+1_{day:%Y-%m-%d}.parquet"


# --------------------------------------------------------------------------- #
# ONS store
# --------------------------------------------------------------------------- #


def _month_url(urls: list[str], month: pd.Timestamp) -> str | None:
    name = f"GERACAO_USINA-2_{month:%Y_%m}.csv"
    return next((u for u in urls if u.endswith(name)), None)


def _day_before_gaps(store: pd.DataFrame, day: pd.Timestamp) -> pd.DatetimeIndex:
    """Hours of D-1 that are absent or null in ``ne_sol`` / ``ne_eol``."""
    cutoff = obs_cutoff(day)
    hours = pd.date_range(cutoff - pd.Timedelta(hours=23), cutoff, freq="1h")
    got = store.drop_duplicates("timestamp").set_index("timestamp")
    got = got.reindex(hours)[["ne_sol", "ne_eol"]]
    return got.index[got.isna().any(axis=1)]


def assert_day_before_complete(store: pd.DataFrame, day: pd.Timestamp) -> None:
    """All 24 hours of D-1 present and non-null for both techs, else retry later.

    ``timestamp.max() >= cutoff`` is not enough: ONS publishes the CSV with the
    last hours still empty, and ``merge_hourly`` lets a NaN overwrite a stored
    value, so D-1 can end at 23:00 with holes that would become NaN features.
    """
    gaps = _day_before_gaps(store, day)
    if len(gaps):
        raise SystemExit(
            f"ONS D-1 ({obs_cutoff(day).date()}) incomplete: {len(gaps)} of 24 hours "
            f"missing or null (first {gaps[0]}) -- retry later"
        )
    bad = implausible_days(store, day)
    if bad:
        raise SystemExit(
            "ONS implausible (a partial publication, not a real day): "
            + "; ".join(f"{col} {d.date()} at {r:.0%}" for col, d, r in bad)
            + " of the median of the 7 days before -- retry later"
        )


# A day of the last week far below the 7 days before it is a partial ONS file, not
# weather: on 2026-11-13..15 the ONS served NE wind at ~500 MW and solar at 0 all day
# (ratios 0.04 and 0.0) and the 11-14..16 issues read them as features and conformal
# y. Real minima 2019-01..2026-11 of the same ratios: solar 0.41 (2025-05-04), wind
# 0.137 (2024-03-01, 2020-05-26); no real day falls under either bound.
PLAUSIBLE_LOOKBACK_DAYS = 7  # same_hour_d7 is the oldest lag the models read
PLAUSIBLE_MIN_RATIO = {"ne_sol": 0.2, "ne_eol": 0.07}


def implausible_days(
    store: pd.DataFrame, day: pd.Timestamp
) -> list[tuple[str, pd.Timestamp, float]]:
    """``(column, day, ratio)`` for each of the last 7 days to D-1 whose level is
    under ``PLAUSIBLE_MIN_RATIO`` of the median of the 7 days before it. Level: solar
    the 08-15h max, wind the daily mean."""
    s = store.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    s = s[s.index <= obs_cutoff(day)]
    days = s.index.normalize()
    lit = (s.index.hour >= 8) & (s.index.hour <= 15)
    levels = {
        "ne_sol": s.loc[lit, "ne_sol"].groupby(days[lit]).max(),
        "ne_eol": s["ne_eol"].groupby(days).mean(),
    }
    bad = []
    for col, level in levels.items():
        ratio = level / level.rolling(7, min_periods=5).median().shift(1)
        recent = ratio.iloc[-PLAUSIBLE_LOOKBACK_DAYS:]
        bad += [
            (col, d, float(r))
            for d, r in recent[recent < PLAUSIBLE_MIN_RATIO[col]].items()
        ]
    return sorted(bad, key=lambda b: (b[1], b[0]))


def blank_implausible(store: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """``store`` with the implausible days' values set to NaN, for the last slot: a
    NaN feature sends that tech to the climatology instead of a forecast built on a
    partial ONS file."""
    out = store.copy()
    stamp = pd.DatetimeIndex(out["timestamp"]).normalize()
    for col, d, _ in implausible_days(store, day):
        out.loc[stamp == d, col] = np.nan
    return out


def _first_hole(store: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Timestamp | None:
    """First hour missing from the store's hourly index in the last year (a month
    ONS had not published when a later one was fetched leaves such a hole)."""
    seen = pd.DatetimeIndex(store["timestamp"])
    want = pd.date_range(max(seen.min(), cutoff - HOLE_WINDOW), seen.max(), freq="1h")
    missing = want.difference(seen)
    return missing[0] if len(missing) else None


def _fresh_store(day: pd.Timestamp) -> pd.DataFrame:
    """The ONS store refreshed through D-1 23:00, else ``SystemExit`` (retry later)."""
    store = refresh_ons_store(day)
    last = store["timestamp"].max()
    if last < obs_cutoff(day):
        raise SystemExit(
            f"ONS published only through {last}; need {obs_cutoff(day)} — retry later"
        )
    return store


def refresh_ons_store(day: pd.Timestamp) -> pd.DataFrame:
    """Download every month from the store's first hole (or last hour) to D-1;
    merge; save atomically."""
    store = pd.read_parquet(ONS_STORE)
    cutoff = obs_cutoff(day)
    hole = _first_hole(store, cutoff)
    bad = implausible_days(store, day)
    if (
        store["timestamp"].max() >= cutoff
        and not len(_day_before_gaps(store, day))
        and hole is None
        and not bad
    ):
        return store
    capacity = ingest_gate_reference(day)
    urls = ckan_resource_urls(ONS_DATASET)
    # A store that reaches the cutoff but has holes in D-1 is downloaded again
    # (otherwise the holes would be final and every retry would fail).
    first = min(store["timestamp"].max(), cutoff - pd.Timedelta(hours=23))
    if hole is not None:  # an unpublished month is retried until it is filled
        first = min(first, hole)
    if bad:  # a partial file is downloaded again until the ONS completes it
        first = min(first, min(d for _, d, _ in bad))
    months = pd.period_range(
        first.tz_localize(None), cutoff.tz_localize(None), freq="M"
    )
    for period in months:
        url = _month_url(urls, period.to_timestamp())
        if url is None:
            logger.warning("no ONS file for %s yet", period)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            logger.info("download %s", url)
            path = download_ons_csv(url, Path(tmp) / Path(url).name)
            records = records_to_frame(ingest_ons_path(path, capacity))
        fresh = records.pivot_table(
            index="timestamp", columns="location_id", values="generation_mw"
        ).reset_index()
        store = merge_hourly(store, fresh[["timestamp", "ne_sol", "ne_eol"]])
    write_parquet_atomic(store, ONS_STORE)
    still = _first_hole(store, cutoff)
    if still is not None:
        logger.warning("ONS store still has a hole from %s; retried next run", still)
    assert_day_before_complete(store, day)
    return store


# --------------------------------------------------------------------------- #
# Issue
# --------------------------------------------------------------------------- #


SEED_COLUMNS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]


def _seed_frame(tech: str) -> pd.DataFrame:
    """The backtest seed on disk today (a refit rewrites it)."""
    return pd.read_parquet(calib_seed_path(tech))[SEED_COLUMNS]


def _calibration_history(
    tech: str,
    day: pd.Timestamp,
    log_dir: Path | None = None,
    seed: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Out-of-sample quantiles issued before ``day``: backtest seed + live log.
    ``seed``: the seed of a past emission (default: the one on disk)."""
    cols = SEED_COLUMNS
    parts = [_seed_frame(tech) if seed is None else seed]
    for path in sorted((log_dir or FORECAST_DIR).glob("D+1_*.parquet")):
        # P's rows: on a day another recipe served (config/serving.toml) they are in
        # shadow/prod_legacy, and P's calibrator never sees the served recipe's rows
        issued = serving.p_rows(pd.read_parquet(path), path)
        issued = issued[issued["tech"] == tech].rename(
            columns={"raw_q10": "q0.1", "q50": "q0.5", "raw_q90": "q0.9"}
        )
        parts.append(issued[cols])
    history = pd.concat(parts, ignore_index=True)
    history = history.drop_duplicates(["issue_date", "hour"], keep="last")
    return history[history["issue_date"] < day]


def issue_frame(
    tech: str,
    day: pd.Timestamp,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    extra: Mapping[str, pd.DataFrame] | None = None,
    *,
    clearsky: pd.Series | None = None,
    specs: Sequence[NwpSpec] = (),
) -> pd.DataFrame:
    """The one-day feature frame of ``tech`` at issue (``gen``: ONS series; nothing
    after D-1 23:00 is read) with the point-in-time gate. ``extra``: live runs of the
    other NWPs (``None`` = GFS only); ``specs``: further NWP blocks (the regional
    indices of ``ne_points``). Shared by the production issue and the shadows."""
    gen = gen[gen.index <= obs_cutoff(day)]
    sites = TECH_SITES[tech]
    if clearsky is None:
        grid = pd.date_range(
            gen.index.min(), issue_time(day) + pd.Timedelta(days=2), freq="1h"
        )
        clearsky = clearsky_ghi(sites, grid)
    frame, prov = build_d1_frame(
        gen,
        pd.DatetimeIndex([day]),
        clearsky=clearsky,
        oni=oni,
        nwp=nwp,
        nwp_sites=sites,
        extra_nwp=extra,
        nwp_specs=specs,
    )
    assert_point_in_time(frame, prov)
    return frame


def nwp_version_of(frame: pd.DataFrame) -> np.ndarray:
    """The ``nwp_version`` column of the log: the run version each row really used."""
    return effective_nwp_version(
        select_version(
            frame["target_time"], frame["issue_date"].map(issue_time)
        ).to_numpy(),
        frame["older_run_used"].to_numpy(),
        np.maximum(2, frame["older_run_version"].to_numpy()),
    )


def issue_tech(
    tech: str,
    day: pd.Timestamp,
    store: pd.DataFrame,
    nwp: pd.DataFrame,
    oni: pd.Series,
    *,
    capacity_mw: float,
    models_dir: Path = MODELS_DIR,
    extra_nwp: Mapping[str, pd.DataFrame | None] | None = None,
    history: pd.DataFrame | None = None,
    issued_at: pd.Timestamp | None = None,
    primary: D1QuantileModel | None = None,
    served_by: str | None = None,
    raw_sink: dict | None = None,
) -> pd.DataFrame:
    """One tech's D+1 rows. ``extra_nwp``: live runs of the models in the artifact's
    ``meta["nwp_extra"]`` (``None`` = fetch failed); the GFS-only twin is used when
    one is missing or has gaps.

    ``history``: the calibration history (default: :func:`_calibration_history`);
    ``issued_at``, ``primary`` and ``served_by`` (default: now, the active artifact,
    primary-or-twin by which model ran) are what a replay takes from the log.
    ``raw_sink[tech]`` receives the model output before any calibration (the shadow
    variants start from it); nothing is read back from it."""
    gen = store.set_index("timestamp")[f"ne_{tech}"].dropna()
    gen = gen[gen.index <= obs_cutoff(day)]  # nothing after D-1 23:00, ever
    sites = TECH_SITES[tech]
    grid = pd.date_range(
        gen.index.min(), issue_time(day) + pd.Timedelta(days=2), freq="1h"
    )
    clearsky = clearsky_ghi(sites, grid)

    def build(extra: Mapping[str, pd.DataFrame] | None) -> pd.DataFrame:
        return issue_frame(tech, day, gen, nwp, oni, extra, clearsky=clearsky)

    if primary is None:
        primary = _load_model(models_dir, tech, day)
    model, frame = frame_or_fallback(
        tech,
        primary,
        _load_fallback(models_dir, tech, day)
        if primary.meta.get("nwp_extra")
        else None,
        extra_nwp,
        build,
    )
    missing = [f for f in model.features if f not in frame.columns]
    if missing:
        raise RuntimeError(f"{tech}: artifact expects missing features {missing}")
    nan_features = frame[model.features].isna().any()
    if nan_features.any():
        raise RuntimeError(
            f"{tech}: NaN features {list(nan_features[nan_features].index)} "
            "(live NWP gap, stale ONI or short ONS history) — refusing to issue"
        )
    raw = model.predict(frame)
    if raw_sink is not None:
        raw_sink[tech] = raw

    today = pd.concat([frame, raw], axis=1)
    history = _calibration_history(tech, day) if history is None else history.copy()
    history["y"] = gen.reindex(pd.DatetimeIndex(history["target_time"])).to_numpy()
    calibrated = conformalize(
        pd.concat([history, today], ignore_index=True),
        make_calibrator(CALIBRATOR[tech]),
    )
    interval = calibrated[calibrated["issue_date"] == day]

    # The interval can be unbounded (Mondrian rank beyond the window): publish
    # only [0, SIGA capacity at D], as the per-plant issue does.
    clip = {"lower": 0.0, "upper": capacity_mw}
    issued = pd.DataFrame(
        {
            "issue_date": day,
            "issued_at": pd.Timestamp.now(tz="UTC") if issued_at is None else issued_at,
            "tech": tech,
            "hour": frame["hour"].to_numpy(),
            "target_time": frame["target_time"].to_numpy(),
            "horizon_h": 25 + frame["hour"].to_numpy(),  # from D-1 23:00
            "q10": interval["conf_lo"].clip(**clip).to_numpy(),
            "q50": raw["q0.5"].clip(**clip).to_numpy(),
            "q90": interval["conf_hi"].clip(**clip).to_numpy(),
            "raw_q10": raw["q0.1"].to_numpy(),
            "raw_q90": raw["q0.9"].to_numpy(),
            "persistence": frame["same_hour_d1"].to_numpy(),
            "clearsky_ghi": frame["clearsky_ghi"].to_numpy(),
            "nwp_version": nwp_version_of(frame),
            "model_sha256": model.meta["sha256"],
            "model_trained_through": model.meta["trained_through"],
            "calibrator": CALIBRATOR[tech],
            # primary = the artifact asked for; gfs_twin = its GFS-only twin
            "served_by": served_by or ("primary" if model is primary else "gfs_twin"),
        }
    )
    assert_publishable(tech, issued)
    return issued


def _load_model(
    models_dir: Path, tech: str, day: pd.Timestamp, *, fallback: bool = False
) -> D1QuantileModel:
    name = f"{tech}_gfs" if fallback else tech
    model = D1QuantileModel.load(models_dir / f"{name}.json.gz")
    check_model_age(name, model.meta["trained_through"], day)
    return model


def _load_fallback(
    models_dir: Path, tech: str, day: pd.Timestamp
) -> D1QuantileModel | None:
    """The GFS-only twin, or ``None`` (logged): only needed if an extra NWP fails."""
    try:
        return _load_model(models_dir, tech, day, fallback=True)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("%s: no usable GFS-only fallback artifact: %s", tech, exc)
        return None


NE_SITES = tuple(sorted({site for sites in TECH_SITES.values() for site in sites}))


def _store_frame(series: Mapping[str, pd.Series]) -> pd.DataFrame:
    """The ``timestamp, ne_sol, ne_eol`` frame ``issue_tech`` reads, from the series."""
    return pd.concat(series.values(), axis=1).rename_axis("timestamp").reset_index()


def collect_inputs(
    day: pd.Timestamp,
    store: pd.DataFrame,
    nwp: pd.DataFrame,
    extra: Mapping[str, pd.DataFrame | None],
    oni: pd.Series,
    capacity: Mapping[str, float],
    histories: Mapping[str, pd.DataFrame],
) -> ri.Inputs:
    """What the issue of ``day`` reads, cut to what it reads: the ONS series of each
    tech up to D-1 23:00, the NWP rows of the sites a tech uses, the ONI, the SIGA
    capacities, and the hash of each calibration history (seed + earlier logs)."""
    series = {}
    for tech in TECHS:
        gen = store.set_index("timestamp")[f"ne_{tech}"].dropna().astype(float)
        series[f"ne_{tech}"] = gen[gen.index <= obs_cutoff(day)]

    def sites(frame: pd.DataFrame, model: str = "") -> pd.DataFrame:
        # the points of a shadow (``points:<model>``, ``sol_points:<model>``) are no NE
        # site: all kept
        keep = (
            tuple(frame["location_id"].unique())
            if model.startswith((shadow.POINTS_PREFIX, shadow.SOLAR_POINTS_PREFIX))
            else NE_SITES
        )
        return ri.nwp_rows(frame, keep, day)

    return ri.Inputs(
        nwp=sites(nwp),
        extra={m: None if f is None else sites(f, m) for m, f in extra.items()},
        series=series,
        oni=oni,
        meta={
            "scope": "ne",
            "capacity_mw": {t: float(capacity[t.upper()]) for t in TECHS},
            "history_sha256": {t: ri.table_sha256(h) for t, h in histories.items()},
            # the environment that issued it (not an input: replay never reads it)
            "libs": runtime_libs(),
            "lock_sha256": lock_sha256(),
        },
    )


def _issue_all(
    day: pd.Timestamp,
    inputs: ri.Inputs,
    histories: Mapping[str, pd.DataFrame],
    *,
    models_dir: Path,
    resolved: Mapping[str, tuple[D1QuantileModel, str]] | None = None,
    issued_at: Mapping[str, pd.Timestamp] | None = None,
    raw_sink: dict | None = None,
    last_resort: bool = False,
    forced: Collection[str] = (),
    fallen: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Both techs' rows from ``inputs`` alone (``resolved``/``issued_at``: the replay's
    artifacts and clock, taken from the log; ``raw_sink``: see :func:`issue_tech`).

    ``last_resort``: a tech whose normal issue raises is issued by the climatology
    (``served_by = "climatology"``) and its error goes into ``fallen``; without it the
    error propagates, as it always did. ``forced``: the techs a replay re-issues by
    the climatology because the log did."""
    store = _store_frame(inputs.series)
    rows = []
    for tech in TECHS:
        stamp = (issued_at or {}).get(tech)
        if tech not in forced:
            kwargs: dict = {}
            if resolved:
                model, name = resolved[tech]
                kwargs = {
                    "primary": model,
                    "served_by": "gfs_twin" if name.endswith("_gfs") else "primary",
                }
            try:
                with _stage(f"issue {tech}"):
                    issued = issue_tech(
                        tech,
                        day,
                        store,
                        inputs.nwp,
                        inputs.oni,
                        capacity_mw=inputs.meta["capacity_mw"][tech],
                        models_dir=models_dir,
                        extra_nwp=inputs.extra,
                        history=histories[tech],
                        issued_at=stamp,
                        raw_sink=raw_sink,
                        **kwargs,
                    )
                rows.append(issued)
                continue
            except Exception as exc:  # noqa: BLE001 -- the last slot always issues
                if not last_resort:
                    raise
                if fallen is not None:
                    fallen[tech] = repr(exc)
        rows.append(_last_resort_tech(tech, day, store, stamp))
    return pd.concat(rows, ignore_index=True)


def _last_resort_tech(
    tech: str, day: pd.Timestamp, store: pd.DataFrame, issued_at: pd.Timestamp | None
) -> pd.DataFrame:
    """One tech's D+1 rows from the ONS series alone (:func:`last_resort_frame`)."""
    grid = pd.date_range(
        pd.Timestamp(day).tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=1),
        periods=24,
        freq="1h",
    )
    rows = last_resort_frame(
        day,
        store.set_index("timestamp")[f"ne_{tech}"],
        clearsky_ghi(TECH_SITES[tech], grid),
        issued_at,
    )
    rows.insert(2, "tech", tech)
    return rows


def _add_regime(forecast: pd.DataFrame, nwp: pd.DataFrame, day: pd.Timestamp) -> None:
    """``regime_flag`` column: per tech, whether the NWP of D+1 left the training
    support (:func:`regime_flag`). A field of the log; nothing else reads it."""
    reference = im.load_reference(REGIME_REFERENCE)
    flags = {
        t: regime_flag(reference, nwp, TECH_SITES[t], im.TECH_VARS[t], day)
        for t in TECHS
    }
    forecast["regime_flag"] = forecast["tech"].map(flags)


def _wanted_extra(day: pd.Timestamp, models_dir: Path) -> list[str]:
    return sorted(
        {
            m
            for tech in TECHS
            for m in _load_model(models_dir, tech, day).meta.get("nwp_extra", [])
        }
    )


def _shadow_only_nwp(
    day: pd.Timestamp, already: list[str]
) -> dict[str, pd.DataFrame | None]:
    """Live runs of the NWPs only a shadow variant reads (``shadow.SHADOW_NWP``), the
    five sites in one grouped request set per model. ``None`` = the fetch failed: the
    snapshot records the absence, the variant is not issued, production is untouched.
    Models production already fetches (``already``) are not fetched twice."""
    out: dict[str, pd.DataFrame | None] = {}
    for model in shadow.wanted_nwp(day):
        if model in already:
            continue
        try:
            out[model] = live_nwp_for_issue(
                NE_LOCATIONS, issue_time(day), model=model, grouped=True
            )
        except Exception as exc:  # noqa: BLE001 -- never stops the production issue
            shadow.warn(f"shadow NWP {model} {day:%Y-%m-%d} unavailable: {exc!r}")
            out[model] = None
    return out


def _shadow_points_nwp(day: pd.Timestamp) -> dict[str, pd.DataFrame | None]:
    """Live runs of the points of the shadows that read them (the 18 wind farms of
    ``ne_points``, docs/results/ne_nwp_points.md; the 12 UFV of ``sol_points``,
    docs/results/ne_solar_points.md), ONE grouped request set per model
    (``extra["points:<model>"]``, ``extra["sol_points:<model>"]``). ``None`` = the fetch
    failed: the snapshot records the absence, the variant is not issued, production is
    untouched."""
    out: dict[str, pd.DataFrame | None] = {}
    for table, prefix, points_of in shadow.POINT_SETS:
        models = shadow.wanted_points(day, table=table)
        if not models:
            continue
        for model in models:
            try:
                out[f"{prefix}{model}"] = live_nwp_for_issue(
                    points_of(), issue_time(day), model=model, grouped=True
                )
            except Exception as exc:  # noqa: BLE001 -- never stops the production issue
                shadow.warn(
                    f"shadow points {prefix}{model} {day:%Y-%m-%d} unavailable: {exc!r}"
                )
                out[f"{prefix}{model}"] = None
    return out


def serve(  # noqa: PLR0913
    day: pd.Timestamp,
    inputs: ri.Inputs,
    forecast: pd.DataFrame,
    raw_sink: Mapping[str, pd.DataFrame],
    histories: Mapping[str, pd.DataFrame],
    root: Path,
    *,
    models_dir: Path,
    wanted: Mapping[str, str] | None = None,
    model_sha256: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The frame locked as production (``config/serving.toml``, :mod:`data.serving`),
    and P's rows it replaced (``None``: none).

    ``forecast`` holds P's rows. A tech whose configured recipe issues today gets that
    recipe's rows instead: the shadow's own issue (:func:`shadow.build_rows`) from the
    same snapshot, with its artifact, seed and own log, so the served rows are the ones
    its shadow log holds. ``recipe`` names what served each tech: the recipe, P
    (``production``) or P because the configured recipe could not issue
    (``production_fallback``: an input absent or with a hole, a stale or broken
    artifact, a day another tech went out by the climatology). Nothing here can stop
    the issue: a broken configuration is a warning and the day is P's.
    ``wanted``/``model_sha256``: a replay's, from the log."""
    try:
        wanted = serving.wanted(day) if wanted is None else dict(wanted)
    except Exception as exc:  # noqa: BLE001 -- a bad config/serving.toml: P serves
        shadow.warn(f"serving {day:%Y-%m-%d}: config unusable, P served: {exc!r}")
        return forecast, None
    if not wanted:
        return forecast, None
    mark = {t: serving.FALLBACK for t in wanted}  # until its recipe issues
    rows_of: dict[str, pd.DataFrame] = {}
    if (forecast["served_by"] == LAST_RESORT).any():  # no shadow runs that day
        shadow.warn(f"serving {day:%Y-%m-%d}: a tech went out by climatology; P served")
        wanted = {}
    for tech, name in wanted.items():
        mine = forecast[forecast["tech"] == tech]
        try:
            gens, caps = shadow._gen_and_capacity(inputs)  # noqa: SLF001
            if shadow.OWN_TECH.get(name) != tech:
                raise ValueError(f"{name!r} is not a {tech} recipe")
            variant = shadow.Variant(name, "ne", "served", day, "active", (tech,))
            rows = shadow.build_rows(
                variant,
                day,
                mine,
                raw_sink,
                gens,
                caps,
                histories,
                shadow.shadow_path(day, name, root).parent,
                inputs=inputs,
                models_dir=models_dir,
                model_sha256=model_sha256,
            )
        except Exception as exc:  # noqa: BLE001 -- the day is then served by P
            shadow.warn(f"serving {name} {day:%Y-%m-%d} failed, P served: {exc!r}")
            continue
        rows_of[tech] = rows.drop(columns="variant").assign(served_by="primary")
        mark[tech] = name
    parts, replaced = [], []
    for tech in forecast["tech"].unique():
        mine = forecast[forecast["tech"] == tech]
        recipe = mark.get(tech, serving.PRODUCTION)
        if tech in rows_of:
            parts.append(rows_of[tech].assign(**{serving.RECIPE: recipe}))
            replaced.append(mine)
        else:
            parts.append(mine.assign(**{serving.RECIPE: recipe}))
    served = pd.concat(parts, ignore_index=True)
    return served, pd.concat(replaced, ignore_index=True) if replaced else None


def run(
    day: pd.Timestamp,
    directory: Path = FORECAST_DIR,
    *,
    models_dir: Path = MODELS_DIR,
    inputs_dir: Path | None = None,
    last_resort: bool = False,
) -> pd.DataFrame:
    """Issue ``day`` into ``directory``. ``last_resort=True`` (the last slot of the
    day, see ``LAST_RESORT_HOUR``): whatever fails (ONS late, NWP down, artifact
    missing or stale) the day still goes out, each failed tech by the climatology with
    ``served_by = "climatology"`` and an alert. Otherwise a failure raises and the
    next slot tries again."""
    path = forecast_path(day, directory)
    if path.exists():
        logger.info("%s already issued — not re-issuing", path)
        return pd.read_parquet(path)
    fallen: dict[str, str] = {}

    def guarded(what: str, fn: Callable[[], T], default: Callable[[], T]) -> T:
        with _stage(what):
            return _guarded(last_resort, what, fn, default, fallen)

    store = guarded(
        "ONS",
        lambda: _fresh_store(day),
        lambda: blank_implausible(pd.read_parquet(ONS_STORE), day),
    )
    nwp = guarded(
        "NWP GFS",
        lambda: live_nwp_for_issue(NE_LOCATIONS, issue_time(day)),
        empty_nwp,
    )
    wanted = guarded("artefatos", lambda: _wanted_extra(day, models_dir), list)
    extra = (
        guarded(
            "NWP extra",
            lambda: live_extra_nwp(list(NE_LOCATIONS), issue_time(day), wanted),
            lambda: dict.fromkeys(wanted),
        )
        if wanted
        else {}
    )
    # NWPs only a shadow reads (the AIFS of ne_aifs): recorded, never used by production
    with _stage("NWP shadow only"):
        extra.update(_shadow_only_nwp(day, wanted))
    with _stage("NWP shadow points"):
        extra.update(_shadow_points_nwp(day))
    oni = guarded(
        "ONI",
        lambda: fetch_oni(cache_path=ONI_CACHE, refresh=True),
        lambda: pd.Series(
            [], dtype="float64", name="oni_anom", index=pd.DatetimeIndex([])
        ),
    )
    capacity = ne_capacity_mw(day)
    histories = {tech: _calibration_history(tech, day) for tech in TECHS}
    live = collect_inputs(day, store, nwp, extra, oni, capacity, histories)
    # Month start of D-1: the older ONS hours go to a base file shared by the month.
    month = obs_cutoff(day).replace(day=1, hour=0)
    enc = ri.encode(live, month)
    # The issue runs from what is recorded, not from the live objects.
    inputs = ri.decode(enc.blob, enc.bases.__getitem__)
    raw_sink: dict = {}
    forecast = _issue_all(
        day,
        inputs,
        histories,
        models_dir=models_dir,
        raw_sink=raw_sink,
        last_resort=last_resort,
        fallen=fallen,
    )
    _add_regime(forecast, inputs.nwp, day)
    forecast["inputs_sha256"] = enc.sha256
    forecast["code_sha"] = ri.code_sha()
    inputs_dir = inputs_dir or directory / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    for tech in TECHS:  # the seed a refit will rewrite: kept for the replay
        ri.publish_seed(inputs_dir, tech, _seed_frame(tech))
    ri.publish(inputs_dir, ri.snapshot_path(inputs_dir, day, "ne"), enc)
    # The recipe served per tech (config/serving.toml); P's rows it replaced are kept
    # write-once in shadow/prod_legacy, before the log, which is what makes them P's.
    with _stage("serve"):
        served, legacy = serve(
            day, inputs, forecast, raw_sink, histories, directory, models_dir=models_dir
        )
    if legacy is not None:
        legacy_file = serving.legacy_path(path)
        legacy_file.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_once(legacy, legacy_file)
    if not write_parquet_once(served, path):  # lost a race with another run
        return pd.read_parquet(path)
    logger.info("issued %s (%d rows, inputs %s)", path, len(served), enc.sha256[:12])
    if (forecast["served_by"] == LAST_RESORT).any():
        alert_last_resort(day, "NE", fallen)
        return served  # no model ran: the shadow variants have nothing to start from
    # Shadow variants: after production is on disk; they catch everything themselves.
    # They start from P (its rows, raw output and history), whatever was served.
    with _stage("shadows"):
        shadow.emit(
            day, inputs, forecast, raw_sink, histories, directory, models_dir=models_dir
        )
    return served


def replay(
    day: pd.Timestamp,
    out: Path,
    *,
    log_dir: Path = FORECAST_DIR,
    inputs_dir: Path | None = None,
    models_dir: Path = MODELS_DIR,
    archive_dir: Path | None = None,
    sink: dict | None = None,
    shadow_exact: dict | None = None,
    shadows: bool = True,
) -> tuple[pd.DataFrame, bool | None]:
    """Re-issue ``day`` into ``out`` and compare it with the log.

    Artifact: each tech's ``model_sha256`` from the log (active file, else the
    archive). Inputs: the snapshot whose hash the log recorded; without one (old
    issues) the current ONS store and live NWP are used and the result is
    *approximate*. The calibration seed is the one the emission read (kept next to the
    snapshot, ``inputs/calib_seed_*``) when a refit has rewritten the one on disk.
    Returns the frame and ``True``/``False`` (bit for bit or not) with a
    snapshot, ``None`` without.

    Shadow variants with a log for ``day`` are replayed too (into ``out/shadow``) when
    there is a snapshot; ``shadow_exact`` receives ``{variant: bit_for_bit}``. ``sink``
    receives what the shadow replay and the backfill reuse (``inputs``, ``forecast``,
    ``raw``, ``histories``). ``shadows=False``: production only, for a caller that only
    wants the sink (``shadow.emit_ens``, the backfill): re-issuing every shadow there
    would rerun the ``ne_chronos_c9`` model inside the ne_ens step's time limit."""
    if Path(out).resolve() == Path(log_dir).resolve() or ri.inside_log_tree(out):
        raise SystemExit("a replay must not be written into the prospective log")
    path = forecast_path(day, log_dir)
    if not path.exists():
        raise SystemExit(f"{path} does not exist: nothing to replay (issue it first)")
    served_log = pd.read_parquet(path)
    # P's rows (shadow/prod_legacy on a tech another recipe served): P is replayed
    # first, from them; the served recipe is then rebuilt by ``serve`` and compared with
    # the locked log itself
    logged = serving.p_rows(served_log, path)
    archive = archive_dir or models_dir / "archive"
    resolved, clocks, forced = {}, {}, set()
    for tech in TECHS:
        rows = logged[logged["tech"] == tech]
        clocks[tech] = rows["issued_at"].iloc[0]
        # no artifact ran: none to find (logs before 2026-10-17 have no served_by)
        if "served_by" in rows and (rows["served_by"] == LAST_RESORT).all():
            forced.add(tech)
            continue
        resolved[tech] = ri.load_by_sha(
            models_dir, archive, (tech, f"{tech}_gfs"), rows["model_sha256"].iloc[0]
        )
    recorded = (
        logged["inputs_sha256"].dropna().unique() if "inputs_sha256" in logged else []
    )
    snapshot = None
    if len(recorded) == 1:
        where = inputs_dir or log_dir / "inputs"
        snapshot = ri.locate(where, day, recorded[0])
        if snapshot is None:  # the log promises exact inputs: do not fake them
            raise ri.SnapshotError(
                f"{path.name} records inputs_sha256 {recorded[0][:12]} but no file "
                f"in {where} has that hash (missing or altered); restore it from git"
            )
    histories = {t: _calibration_history(t, day, log_dir) for t in TECHS}
    if snapshot is not None:
        inputs = ri.load(snapshot, recorded[0])
        for t in TECHS:  # a refit rewrote the seed: take the one the emission read
            want = inputs.meta["history_sha256"][t]
            if ri.table_sha256(histories[t]) == want:
                continue
            for seed in ri.stored_seeds(where, t):
                h = _calibration_history(t, day, log_dir, seed)
                if ri.table_sha256(h) == want:
                    histories[t] = h
                    break
        moved = [
            t
            for t, h in histories.items()
            if ri.table_sha256(h) != inputs.meta["history_sha256"][t]
        ]
        if moved:
            logger.warning(
                "replay APPROXIMATE: calibration history of %s differs from the "
                "emission (backtest seed refit or log changed)",
                moved,
            )
    else:
        logger.warning(
            "replay APPROXIMATE: %s has no input snapshot (issued before snapshots); "
            "ONS store, NWP and ONI are the current ones, not the ones of the issue",
            path.name,
        )
        store = pd.read_parquet(ONS_STORE)
        if store["timestamp"].max() < obs_cutoff(day):
            raise SystemExit(f"ONS store ends {store['timestamp'].max()}: too old")
        nwp = live_nwp_for_issue(NE_LOCATIONS, issue_time(day))
        wanted = sorted(
            {
                m
                for model, _ in resolved.values()
                for m in model.meta.get("nwp_extra", [])
            }
        )
        extra = (
            live_extra_nwp(list(NE_LOCATIONS), issue_time(day), wanted)
            if wanted
            else {}
        )
        oni = fetch_oni(cache_path=ONI_CACHE)
        inputs = collect_inputs(
            day, store, nwp, extra, oni, ne_capacity_mw(day), histories
        )
    raw_sink: dict = {}
    forecast = _issue_all(
        day,
        inputs,
        histories,
        models_dir=models_dir,
        resolved=resolved,
        issued_at=clocks,
        raw_sink=raw_sink,
        forced=forced,
    )
    if "regime_flag" in logged:  # recorded, not recomputed: the reference file moves
        flags = logged.groupby("tech")["regime_flag"].first()
        forecast["regime_flag"] = forecast["tech"].map(flags)
    if sink is not None:
        sink.update(inputs=inputs, forecast=forecast, raw=raw_sink, histories=histories)
    if snapshot is not None:
        forecast["inputs_sha256"] = recorded[0]
    forecast["code_sha"] = ri.code_sha()
    differs = ri.compare_exact(forecast, logged, ["tech", "hour"])
    served, legacy = forecast, None
    if serving.RECIPE in served_log:  # a recipe was configured that day
        techs = serving.served_techs(served_log)
        recipes = served_log.groupby("tech")[serving.RECIPE].first()
        shas = served_log.groupby("tech")["model_sha256"].first()
        served, legacy = serve(
            day,
            inputs,
            forecast,
            raw_sink,
            histories,
            log_dir,
            models_dir=models_dir,
            wanted={t: recipes[t] for t in techs},
            model_sha256={t: shas[t] for t in techs},
        )
        if serving.RECIPE not in served:  # P served every tech that day
            served = served.assign(**{serving.RECIPE: serving.PRODUCTION})
        fell = served_log.loc[
            served_log[serving.RECIPE] == serving.FALLBACK, "tech"
        ].unique()  # P served them as the fallback: that is what the log says
        served.loc[served["tech"].isin(fell), serving.RECIPE] = serving.FALLBACK
        bad = ri.compare_exact(served, served_log, ["tech", "hour"])
        differs = sorted({*differs, *(f"served:{c}" for c in bad)})
    Path(out).mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(served, forecast_path(day, Path(out)))
    if legacy is not None:
        legacy_file = serving.legacy_path(forecast_path(day, Path(out)))
        legacy_file.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(legacy, legacy_file)
    if snapshot is not None and shadows:
        verdicts = shadow.replay_all(
            day,
            Path(out),
            inputs,
            forecast,
            raw_sink,
            histories,
            log_dir,
            models_dir=models_dir,
        )
        if shadow_exact is not None:
            shadow_exact.update(verdicts)
    if snapshot is None:
        logger.warning(
            "approximate replay differs from the log in %s", differs or "nothing"
        )
        return served, None
    if differs:
        logger.error("replay is NOT bit for bit: %s differ from the log", differs)
        return served, False
    logged_code = logged["code_sha"].iloc[0] if "code_sha" in logged else None
    logger.info("replay is bit for bit equal to the log (code %s)", logged_code)
    return served, True


def render(forecast: pd.DataFrame) -> str:
    wide = forecast.pivot_table(
        index="hour", columns="tech", values=["q10", "q50", "q90"]
    ).round(0)
    wide = wide.reindex(columns=[(q, t) for t in TECHS for q in ("q10", "q50", "q90")])
    wide.columns = [f"{t}_{q}" for q, t in wide.columns]
    target_day = forecast["target_time"].min().date()
    head = (
        f"D+1 forecast for {target_day} (issued {forecast['issue_date'].iloc[0].date()}"
        f" at {forecast['issued_at'].iloc[0]}, MW; q10/q90 = calibrated 80% interval)"
    )
    return head + "\n" + wide.astype(int).to_string()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="replay a past issue date D (needs --out)")
    parser.add_argument(
        "--out", type=Path, help="replay directory (never the prospective log)"
    )
    parser.add_argument(
        "--last-resort",
        action="store_true",
        help="issue by the climatology whatever fails (default: only from "
        "18:00 BRT, the last slot of the day)",
    )
    args = parser.parse_args(argv)
    if args.date and (
        args.out is None
        or args.out.resolve() == FORECAST_DIR.resolve()
        or ri.inside_log_tree(args.out)
    ):
        # A forecast written after its issue time is not prospective evidence.
        parser.error("--date replays must go to --out, not data/forecasts")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    Settings()  # fail fast on bad NE_* env config
    now = pd.Timestamp.now(tz=FORTALEZA_TZ)
    if args.date:
        day = pd.Timestamp(args.date)
    else:
        day = now.tz_localize(None).normalize()
        if now.hour < ISSUE_HOUR:
            raise SystemExit(f"{now}: before {ISSUE_HOUR}:00 BRT, nothing to issue")
    if issue_time(day) > now:
        raise SystemExit(f"issue time {issue_time(day)} is in the future")
    if args.date:
        shadow_exact: dict = {}
        forecast, exact = replay(day, args.out, shadow_exact=shadow_exact)
        print(render(forecast))
        return 2 if exact is False or False in shadow_exact.values() else 0
    allowed = args.last_resort or last_resort_allowed(now)
    print(render(run(day, FORECAST_DIR, last_resort=allowed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
