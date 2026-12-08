#!/usr/bin/env python
"""Daily per-plant D+1 issue: run on day D after 13:00 BRT (UTC-3, no DST).

Mirror of ``forecast_daily.py`` for the plants in ``config/plants.toml``:

1. Refresh each plant's ONS cache up to D-1 23:00; abort (retry later) if ONS has
   not published that hour for every plant.
2. Live GFS, ECMWF IFS and ICON (Open-Meteo Single Runs) at each plant's
   coordinates, same per-model run rule as training. The artifact's
   ``meta["nwp_extra"]`` names the extra models it was trained on.
3. Build the D+1 rows, pass the point-in-time gate (``plant_frame``), predict with
   the plant's artifact, apply the artifact's recent-bias correction (wind: 14-day
   same-hour error of the model's median, read from ``raw_q50_<id>.parquet`` and the
   ONS series), calibrate with the tech's production calibrator replayed over the
   backtest seed + past issues. If a live extra model is missing or has
   gaps for the day, the plant is issued with the GFS-only twin artifact
   (``<id>_gfs.json.gz``) and a WARNING is logged; if that twin is missing too, the
   issue fails. Features are never filled in silently.
   Wind plants then mix the LightGBM with the ensemble members (Analog Ensemble,
   N-HiTS, TFT; ``models.d1_ensemble``, ``docs/results/sota_tournament_a.md``) before
   the calibrator. Fallbacks, in layers, each logged with a fixed phrase: L1 a member is
   unavailable (torch missing, artifact missing / invalid / newer than a replay's cut,
   no own bias history, failed) -> mixture of the members that remain; L2 none left ->
   the LightGBM alone (the output of before the ensemble); L3 no multi-model NWP ->
   the GFS-only twin. The output schema is the same in every path; ``model_sha256`` is
   the identity of what ran (``ensemble_sha256``).
4. Discount the scheduled stops of ``config/outages.toml`` (q10/q50/q90 x
   available share, capped at the available MW; new columns ``outage_mw``,
   ``available_mw``, ``raw_q50`` only when a stop touches these 24 h).
5. Write ``data/forecasts/inputs/<D>_plants.parquet`` (NWP, ONS series, ONI, plant
   config, outages and artifact shas the issue consumed; ``replay_inputs.py``), then
   ``data/forecasts/plants/D+1_<D>.parquet`` exactly once (idempotent). New rows carry
   ``inputs_sha256`` and ``code_sha``; the issue runs *from* the decoded snapshot. A
   plant appended later in the day gets its own snapshot ``<D>_plants+<ids>.parquet``.
6. Shadow variants of scope ``plants`` (``config/shadow.toml``, ``scripts/shadow.py``):
   after the production log is on disk, from the same decoded snapshot and the same
   calibrator input, into ``data/forecasts/shadow/<variant>/D+1_<D>.parquet``
   (write-once, never served). A failure there is a ``::warning::`` and cannot touch the
   production issue; a replay also replays the shadow logs of that day.

    PYTHONPATH=src:scripts python scripts/forecast_plants.py [--date D --out DIR]

A replay (``--date``) must go to ``--out``. Rows that have a snapshot are re-issued from
it with the artifacts whose sha256 it recorded (the active file, else the archive) and
must equal the log bit for bit (exit 2 if not). Rows from before snapshots are issued
again from the current cache and live NWP with the active artifact, which needs one
trained no later than that day's cutoff: that replay is *approximate*.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

import numpy as np
import pandas as pd
import replay_inputs as ri
import shadow
from operational_d1 import (
    BASE_FEATURES,
    CALIBRATOR,
    LAST_RESORT,
    ONI_CACHE,
    alert_last_resort,
    assert_publishable,
    check_model_age,
    empty_nwp,
    last_resort_allowed,
    last_resort_frame,
    make_calibrator,
    regime_flag,
    warn_older_run_used,
)
from operational_d1 import guarded as _guarded
from plants_d1 import (
    PLANT_MODELS_DIR,
    RAW_Q50_COLUMNS,
    apply_bias,
    live_extra_nwp,
    model_path,
    plant_frame,
    raw_q50_path,
    seed_path,
)

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.io import write_parquet_atomic, write_parquet_once
from data.operational import ISSUE_HOUR, effective_nwp_version, issue_time, obs_cutoff
from data.outages import (
    OUTAGES_CONFIG,
    Outage,
    apply_outages,
    fill_outage_defaults,
    load_outages,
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
from data.sources.open_meteo import live_nwp_for_issue, select_version
from evaluation import input_monitor as im
from models import d1_ensemble as de
from models.d1 import D1QuantileModel, conformalize, lock_sha256, runtime_libs

logger = logging.getLogger("forecast_plants")

FORECAST_DIR = Path("data/forecasts/plants")
REGIME_REFERENCE = Path(im.REFERENCE_PATH)  # the training-support reference (PSI)
T = TypeVar("T")
# Fixed, greppable phrases of the fallback layers (the watchdog / a human greps these).
FALLBACK_MEMBERS = "ENSEMBLE-FALLBACK L1 members-degraded"
FALLBACK_LGBM = "ENSEMBLE-FALLBACK L2 lightgbm-only"
FALLBACK_GFS = "ENSEMBLE-FALLBACK L3 gfs-only"
ONE_DAY = pd.Timedelta(days=1)
HISTORY_COLUMNS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
# ``served_by`` of the log, new rows only: which path produced the row.
SERVED_PRIMARY = "primary"  # the multi-NWP artifact, with every ensemble member
SERVED_TWIN = "gfs_twin"  # L3: GFS-only twin artifact
SERVED_L1 = "fallback_l1"  # ensemble ran with fewer members than the manifest
SERVED_L2 = "fallback_l2"  # no member ran: the LightGBM alone


def forecast_path(day: pd.Timestamp, directory: Path = FORECAST_DIR) -> Path:
    return directory / f"D+1_{day:%Y-%m-%d}.parquet"


def logged_history(issued: pd.DataFrame, plant_id: str) -> pd.DataFrame:
    """``plant_id``'s rows of a forecast log as calibration-history rows (the
    pre-conformal quantiles): the same reading for the production log and for a
    shadow's, so both calibrate on the same kind of row."""
    issued = issued[issued["plant_id"] == plant_id]
    if "outage_mw" in issued.columns:
        # A stopped machine breaks "model vs realised": keep those hours out
        # of the calibration, and read the undiscounted median.
        issued = issued[issued["outage_mw"].fillna(0) == 0]
        if "raw_q50" in issued.columns:
            issued = issued.assign(q50=issued["raw_q50"].fillna(issued["q50"]))
    issued = issued.rename(
        columns={"raw_q10": "q0.1", "q50": "q0.5", "raw_q90": "q0.9"}
    )
    return issued[HISTORY_COLUMNS]


def _calibration_history(
    plant: Plant, day: pd.Timestamp, cache_dir: Path, history_dir: Path
) -> pd.DataFrame:
    """Out-of-sample quantiles issued before ``day``: backtest seed + live log."""
    path = seed_path(plant.id, cache_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run plants_d1.py --stage evaluate")
    parts = [pd.read_parquet(path)[HISTORY_COLUMNS]]
    for logged in sorted(history_dir.glob("D+1_*.parquet")):
        parts.append(logged_history(pd.read_parquet(logged), plant.id))
    history = pd.concat(parts, ignore_index=True)
    history = history.drop_duplicates(["issue_date", "hour"], keep="last")
    return history[history["issue_date"] < day]


def _bias_history(
    plant: Plant,
    day: pd.Timestamp,
    gen: pd.Series,
    cache_dir: Path,
    history_dir: Path,
    member: str | None = None,
) -> pd.DataFrame:
    """The model's uncorrected medians of past issue days with what happened.

    Rows for issue days before ``day`` (target <= D-1 23:00, so ``y`` is observed);
    hours of a scheduled stop are left unobserved, as in the calibration history."""
    path = raw_q50_path(plant.id, cache_dir, member)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run plants_d1.py --stage evaluate")
    gen = gen[gen.index <= obs_cutoff(day)]  # a replay must not see D-1's targets
    hist = pd.read_parquet(path)[RAW_Q50_COLUMNS]
    hist = hist[hist["issue_date"] < day].drop_duplicates(
        ["issue_date", "hour"], keep="last"
    )
    hist = hist.assign(y=gen.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy())
    for logged in sorted(history_dir.glob("D+1_*.parquet")):
        issued = pd.read_parquet(logged)
        if "outage_mw" not in issued.columns:
            continue
        stopped = issued[(issued["plant_id"] == plant.id) & (issued["outage_mw"] > 0)]
        keys = pd.MultiIndex.from_frame(stopped[["issue_date", "hour"]])
        mine = pd.MultiIndex.from_frame(hist[["issue_date", "hour"]])
        hist.loc[mine.isin(keys), "y"] = np.nan
    newest = hist["issue_date"].max() if len(hist) else None
    if newest is None or newest < day - pd.Timedelta(days=3):
        logger.warning(
            "%s: bias history ends at %s for issue %s -- the correction has "
            "little to go on",
            plant.id,
            None if newest is None else newest.date(),
            day.date(),
        )
    return hist


def _bias_correct_issue(
    plant: Plant,
    day: pd.Timestamp,
    frame: pd.DataFrame,
    raw: pd.DataFrame,
    bias: dict,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """``raw`` (model quantiles of today's rows) with the artifact's recent-bias
    correction; the same ``recent_bias_correct`` as the backtest, on history + today."""
    seen = history.loc[history["y"].notna(), "target_time"]
    if len(seen) and seen.max() > obs_cutoff(day):  # fail closed, also on a replay
        raise RuntimeError(f"{plant.id}: bias history observed after {obs_cutoff(day)}")
    past = history.assign(**{"q0.1": history["q0.5"], "q0.9": history["q0.5"]})
    today = pd.DataFrame(
        {
            "issue_date": day,
            "hour": frame["hour"].to_numpy(),
            "target_time": frame["target_time"].to_numpy(),
            "y": np.nan,
            **{c: raw[c].to_numpy() for c in ("q0.1", "q0.5", "q0.9")},
        }
    )
    fixed = apply_bias(plant, pd.concat([past, today], ignore_index=True), bias)
    fixed = fixed[fixed["issue_date"] == day].set_index("hour").loc[frame["hour"]]
    return pd.DataFrame(
        fixed[["q0.1", "q0.5", "q0.9"]].to_numpy(), index=raw.index, columns=raw.columns
    )


def _mix_members_served(
    plant: Plant,
    day: pd.Timestamp,
    frame: pd.DataFrame,
    gen: pd.Series,
    prod: pd.DataFrame,
    bias: dict,
    members: Mapping[str, de.Member],
    histories: Mapping[str, pd.DataFrame],
    raw_sink: dict[str, pd.DataFrame] | None,
    prod_sha: str,
) -> tuple[pd.DataFrame, str, str]:
    """``prod`` (LightGBM, corrected) mixed with the members that can run today, each
    corrected by its own history; returns the mixture, the sha256 of what ran and the
    ``served_by`` tag. Never raises: a member that fails is dropped (L1), none left =
    ``prod`` (L2)."""
    if not de.complete_rows(frame, plant.id).all():
        logger.warning(
            "%s %s: live NWP window incomplete for the members -- LightGBM alone",
            FALLBACK_LGBM,
            plant.id,
        )
        return prod, prod_sha, SERVED_L2
    quantiles: dict[str, np.ndarray] = {}
    for name, member in members.items():
        try:
            if name not in histories:
                raise RuntimeError("no bias history")
            raw = de.predict_member(member, frame, gen, plant.id, plant.capacity_mw)
            if not np.isfinite(raw.to_numpy()).all():
                raise RuntimeError("non-finite output")
            if raw_sink is not None:
                raw_sink[f"{plant.id}/{name}"] = pd.DataFrame(
                    {
                        "issue_date": day,
                        "hour": frame["hour"].to_numpy(),
                        "target_time": frame["target_time"].to_numpy(),
                        "q0.5": raw["q0.5"].to_numpy(),
                    }
                )
            fixed = _bias_correct_issue(plant, day, frame, raw, bias, histories[name])
            quantiles[name] = fixed[de.Q3].to_numpy()
        except Exception as exc:  # noqa: BLE001 -- the ensemble must never stop the issue
            logger.warning(
                "%s %s: member %s failed: %s", FALLBACK_MEMBERS, plant.id, name, exc
            )
    if not quantiles:
        logger.warning(
            "%s %s: no member could run -- LightGBM alone", FALLBACK_LGBM, plant.id
        )
        return prod, prod_sha, SERVED_L2
    mixed = prod.copy()
    mixed[de.Q3] = de.mix_rows(prod[de.Q3].to_numpy(float), quantiles)
    shas = {n: members[n].meta["sha256"] for n in quantiles}
    served = SERVED_PRIMARY if len(quantiles) == len(de.MEMBERS) else SERVED_L1
    return mixed, de.ensemble_sha256(prod_sha, shas), served


def _mix_members(*args, **kwargs) -> tuple[pd.DataFrame, str]:  # noqa: ANN002, ANN003
    """:func:`_mix_members_served` without the tag (``forecast_explain`` uses this)."""
    mixed, sha, _ = _mix_members_served(*args, **kwargs)
    return mixed, sha


def issue_plant(
    plant: Plant,
    day: pd.Timestamp,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    model: D1QuantileModel,
    history: pd.DataFrame,
    outages: Sequence[Outage] = (),
    *,
    extra_nwp: Mapping[str, pd.DataFrame | None] | None = None,
    fallback: D1QuantileModel | None = None,
    bias_history: pd.DataFrame | None = None,
    raw_sink: dict[str, pd.DataFrame] | None = None,
    members: Mapping[str, de.Member] | None = None,
    member_histories: Mapping[str, pd.DataFrame] | None = None,
    issued_at: pd.Timestamp | None = None,
    pre_sink: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """One plant's D+1 rows (``issued_at``: now; a replay passes the log's).

    ``extra_nwp``: live runs of the models in
    ``model.meta["nwp_extra"]`` (``None`` = fetch failed); ``fallback``: the
    GFS-only twin used when one of them is missing or has gaps. ``bias_history``:
    see :func:`_bias_history` (required when the artifact carries ``meta["bias"]``);
    ``raw_sink[plant.id]`` receives the uncorrected median of this issue.
    ``pre_sink[plant.id]`` receives what the calibrator is fed (the model quantiles
    after the bias correction and the ensemble mix, before any conformal): the shadow
    variants (``scripts/shadow.py``) calibrate that same input differently.
    ``members`` / ``member_histories``: ensemble members (loaded, valid) and each one's
    own history of uncorrected medians; used only with the multi-NWP artifact (the
    GFS-only twin has no members). ``raw_sink["<id>/<member>"]`` as above."""
    gen = gen[gen.index <= obs_cutoff(day)].dropna()  # nothing after D-1 23:00
    days = pd.DatetimeIndex([day])
    served = SERVED_PRIMARY
    wanted = list(model.meta.get("nwp_extra", []))
    frame = None
    if wanted:
        got = {m: (extra_nwp or {}).get(m) for m in wanted}
        absent = [m for m, live in got.items() if live is None]
        reason = f"live {absent} unavailable" if absent else ""
        if not absent:
            frame, _ = plant_frame(
                plant, gen, nwp, oni, issue_dates=days, extra_nwp=got
            )  # runs assert_point_in_time
            gaps = frame[model.features].isna().any()
            if gaps.any():
                reason = f"live NWP gaps in {list(gaps[gaps].index)[:4]}"
        if reason:
            if fallback is None:
                raise RuntimeError(
                    f"{plant.id}: {reason} and there is no GFS-only fallback "
                    "artifact — refusing to issue"
                )
            logger.warning(
                "%s %s: %s -- issuing with the GFS-only fallback model",
                FALLBACK_GFS,
                plant.id,
                reason,
            )
            model, frame, served = fallback, None, SERVED_TWIN
    if frame is None:
        frame, _ = plant_frame(
            plant, gen, nwp, oni, issue_dates=days
        )  # runs assert_point_in_time
    warn_older_run_used(plant.id, frame)
    missing = [f for f in model.features if f not in frame.columns]
    if missing:
        raise RuntimeError(f"{plant.id}: artifact expects missing features {missing}")
    nwp_cols = [f for f in model.features if f not in BASE_FEATURES]
    if frame[nwp_cols].isna().any().any():
        raise RuntimeError(f"{plant.id}: live NWP has gaps — refusing to issue")
    if frame[model.features].isna().any().any():
        raise RuntimeError(f"{plant.id}: NaN features (short ONS history?)")
    raw = model.predict(frame)
    model_sha = model.meta["sha256"]
    bias = model.meta.get("bias")
    if bias:
        if bias_history is None:
            raise RuntimeError(f"{plant.id}: artifact needs a bias history")
        if raw_sink is not None:
            raw_sink[plant.id] = pd.DataFrame(
                {
                    "issue_date": day,
                    "hour": frame["hour"].to_numpy(),
                    "target_time": frame["target_time"].to_numpy(),
                    "q0.5": raw["q0.5"].to_numpy(),
                }
            )
        raw = _bias_correct_issue(plant, day, frame, raw, bias, bias_history)
        if members is not None and not members and model.meta.get("nwp_extra"):
            served = SERVED_L2  # no member loaded (logged by _load_members)
        elif members and model.meta.get("nwp_extra"):
            raw, model_sha, served = _mix_members_served(
                plant,
                day,
                frame,
                gen,
                raw,
                bias,
                members,
                member_histories or {},
                raw_sink,
                model.meta["sha256"],
            )

    if pre_sink is not None:
        pre_sink[plant.id] = pd.DataFrame(
            {
                "hour": frame["hour"].to_numpy(),
                "target_time": frame["target_time"].to_numpy(),
                **{c: raw[c].to_numpy() for c in ("q0.1", "q0.5", "q0.9")},
            }
        )
    history = history.copy()
    history["y"] = gen.reindex(pd.DatetimeIndex(history["target_time"])).to_numpy()
    calibrated = conformalize(
        pd.concat([history, pd.concat([frame, raw], axis=1)], ignore_index=True),
        make_calibrator(CALIBRATOR[plant.tech]),
    )
    interval = calibrated[calibrated["issue_date"] == day]
    hours = frame["hour"].to_numpy()
    issued = pd.DataFrame(
        {
            "issue_date": day,
            "issued_at": pd.Timestamp.now(tz="UTC") if issued_at is None else issued_at,
            "plant_id": plant.id,
            "tech": plant.tech,
            "capacity_mw": plant.capacity_mw,
            "hour": hours,
            "target_time": frame["target_time"].to_numpy(),
            "horizon_h": 25 + hours,  # from D-1 23:00
            "q10": interval["conf_lo"].clip(0, plant.capacity_mw).to_numpy(),
            "q50": raw["q0.5"].clip(0, plant.capacity_mw).to_numpy(),
            "q90": interval["conf_hi"].clip(0, plant.capacity_mw).to_numpy(),
            "raw_q10": raw["q0.1"].to_numpy(),
            "raw_q90": raw["q0.9"].to_numpy(),
            "persistence": frame["same_hour_d1"].to_numpy(),
            "clearsky_ghi": frame["clearsky_ghi"].to_numpy(),
            "nwp_version": effective_nwp_version(
                select_version(
                    frame["target_time"], frame["issue_date"].map(issue_time)
                ).to_numpy(),
                frame["older_run_used"].to_numpy(),
                np.maximum(2, frame["older_run_version"].to_numpy()),
            ),
            "model_sha256": model_sha,
            "model_trained_through": model.meta["trained_through"],
            "calibrator": CALIBRATOR[plant.tech],
            "served_by": served,
        }
    )
    # Scheduled stops (config/outages.toml): the locked forecast is already
    # discounted, so the live scoreboard compares what was promised to what the
    # plant could really deliver. No stop in these 24 h = the frame as before.
    issued = apply_outages(issued, outages, plant)
    assert_publishable(plant.id, issued)
    return issued


def _load_model(
    plant: Plant, day: pd.Timestamp, models_dir: Path, *, fallback: bool = False
) -> D1QuantileModel:
    model = D1QuantileModel.load(model_path(plant.id, models_dir, fallback=fallback))
    trained = pd.Timestamp(model.meta["trained_through"])
    if trained > obs_cutoff(day):  # a replay with this artifact would be hindsight
        raise RuntimeError(
            f"{plant.id}: artifact trained through {trained} is newer than the "
            f"cutoff {obs_cutoff(day)} of {day.date()}; refit for that month first"
        )
    check_model_age(plant.id, model.meta["trained_through"], day)
    return model


def _load_fallback(
    plant: Plant, day: pd.Timestamp, models_dir: Path
) -> D1QuantileModel | None:
    """The GFS-only twin, or ``None`` (logged): only needed if an extra NWP fails."""
    try:
        return _load_model(plant, day, models_dir, fallback=True)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("%s: no usable GFS-only fallback artifact: %s", plant.id, exc)
        return None


def _load_members(
    plant: Plant, day: pd.Timestamp, models_dir: Path
) -> dict[str, de.Member]:
    """The ensemble members of ``plant`` that are valid for issue day ``day`` (sha256 of
    the manifest, trained no later than the day's cut, not older than the LightGBM's
    refit rule, torch present for the networks). Each reason for a missing member is
    logged with the L1 phrase; no member at all is L2."""
    members, skipped = de.load_ensemble(models_dir, plant.id)
    for name, member in list(members.items()):
        try:
            if not de.ensemble_cutoff_ok(member, day):
                raise RuntimeError(
                    f"trained through {member.trained_through}, newer than the cut "
                    f"{obs_cutoff(day)} of {day.date()}"
                )
            check_model_age(f"{plant.id}/{name}", member.trained_through, day)
        except RuntimeError as exc:
            skipped[name] = str(exc)
            del members[name]
    for name, why in skipped.items():
        logger.warning(
            "%s %s: member %s unavailable (%s)",
            FALLBACK_MEMBERS if members else FALLBACK_LGBM,
            plant.id,
            name,
            why,
        )
    return members


def _member_histories(
    plant: Plant,
    day: pd.Timestamp,
    gen: pd.Series,
    members: dict[str, de.Member],
    cache_dir: Path,
    history_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Each member's own history of uncorrected medians; a member without one is
    dropped from ``members`` (L1) -- its correction would have nothing to go on."""
    out = {}
    for name in list(members):
        try:
            out[name] = _bias_history(plant, day, gen, cache_dir, history_dir, name)
        except FileNotFoundError as exc:
            logger.warning(
                "%s %s: member %s unavailable (%s)",
                FALLBACK_MEMBERS,
                plant.id,
                name,
                exc,
            )
            del members[name]
    return out


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=FORTALEZA_TZ)


def inputs_dir_of(directory: Path) -> Path:
    """Where the snapshots of a log directory live: ``data/forecasts/inputs`` for the
    real log, ``<directory>/inputs`` for any other (a replay, a test)."""
    if Path(directory).resolve() == FORECAST_DIR.resolve():
        return FORECAST_DIR.parent / "inputs"
    return Path(directory) / "inputs"


def _consumed(gen: pd.Series, day: pd.Timestamp) -> pd.Series:
    """The ONS series as the issue reads it: nothing after D-1 23:00, no holes."""
    gen = gen.astype(float).dropna()
    return gen[gen.index <= obs_cutoff(day)]


def _hashes(
    cal: Mapping[str, pd.DataFrame],
    bias: Mapping[str, pd.DataFrame | None],
    member_hist: Mapping[str, Mapping[str, pd.DataFrame]],
) -> dict[str, dict]:
    """Per plant, the hash of each history the issue reads (pinned, not stored)."""
    return {
        pid: {
            "cal": ri.table_sha256(cal[pid]),
            "bias": None if bias[pid] is None else ri.table_sha256(bias[pid]),
            "members": {
                n: ri.table_sha256(h) for n, h in member_hist.get(pid, {}).items()
            },
        }
        for pid in cal
    }


def collect_inputs(
    day: pd.Timestamp,
    plants: Sequence[Plant],
    gens: Mapping[str, pd.Series],
    nwp: pd.DataFrame,
    extra: Mapping[str, pd.DataFrame | None],
    oni: pd.Series,
    outages: Sequence[Outage],
    artifacts: Mapping[str, dict],
    histories: Mapping[str, dict],
) -> ri.Inputs:
    """What the issue of ``day`` reads for ``plants``: ONS series, NWP rows of their
    sites, ONI, the plants' config and the stops that touch them on the target day (an
    edit of the schedule elsewhere changes nothing), and the sha256 of
    every artifact and history (the artifacts and histories themselves are kept by
    ``models/archive`` and git)."""
    ids = tuple(p.id for p in plants)
    first = (pd.Timestamp(day) + ONE_DAY).tz_localize(FORTALEZA_TZ)  # target day

    def rows(frame: pd.DataFrame) -> pd.DataFrame:
        return ri.nwp_rows(frame, ids, day)

    return ri.Inputs(
        nwp=rows(nwp),
        extra={m: None if f is None else rows(f) for m, f in extra.items()},
        series={pid: gens[pid] for pid in ids},
        oni=oni,
        meta={
            "scope": "plants",
            "plants": {p.id: p.model_dump(mode="json") for p in plants},
            "outages": [
                o.model_dump(mode="json")
                for o in outages
                if o.usina in ids and o.end > first and o.start < first + ONE_DAY
            ],
            "artifacts": {pid: artifacts[pid] for pid in ids},
            "history_sha256": {pid: histories[pid] for pid in ids},
            # the environment that issued it (not an input: replay never reads it)
            "libs": runtime_libs(),
            "lock_sha256": lock_sha256(),
        },
    )


def _issue_plants(
    day: pd.Timestamp,
    inputs: ri.Inputs,
    *,
    models: Mapping[str, D1QuantileModel],
    fallbacks: Mapping[str, D1QuantileModel | None],
    ensembles: Mapping[str, dict[str, de.Member]],
    cal: Mapping[str, pd.DataFrame],
    bias: Mapping[str, pd.DataFrame | None],
    member_hist: Mapping[str, Mapping[str, pd.DataFrame]],
    sink: dict[str, pd.DataFrame] | None = None,
    issued_at: Mapping[str, pd.Timestamp] | None = None,
    pre_sink: dict[str, pd.DataFrame] | None = None,
    last_resort: bool = False,
    forced: Collection[str] = (),
    fallen: dict[str, str] | None = None,
) -> pd.DataFrame:
    """The plants' rows from ``inputs`` alone (plants and stops come from it too).

    ``last_resort``: a plant whose normal issue raises is issued by the climatology
    (``served_by = "climatology"``), its error going into ``fallen``; without it the
    error propagates, as it always did. ``forced``: the plants that go straight to the
    climatology (a live run whose inputs or artifacts are unusable; a replay of a row
    the log has from the climatology)."""
    plants = [Plant.model_validate(d) for d in inputs.meta["plants"].values()]
    outages = [Outage.model_validate(d) for d in inputs.meta["outages"]]

    def one(p: Plant) -> pd.DataFrame:
        stamp = (issued_at or {}).get(p.id)
        if p.id not in forced:
            try:
                return issue_plant(
                    p,
                    day,
                    inputs.series[p.id],
                    inputs.nwp,
                    inputs.oni,
                    models[p.id],
                    cal[p.id],
                    outages,
                    extra_nwp=inputs.extra,
                    fallback=fallbacks.get(p.id),
                    bias_history=bias[p.id],
                    raw_sink=sink,
                    members=ensembles.get(p.id),
                    member_histories=member_hist.get(p.id),
                    issued_at=stamp,
                    pre_sink=pre_sink,
                )
            except Exception as exc:  # noqa: BLE001 -- the last slot always issues
                if not last_resort:
                    raise
                if fallen is not None:
                    fallen[p.id] = repr(exc)
        return _last_resort_plant(p, day, inputs.series[p.id], outages, stamp)

    forecast = pd.concat([one(p) for p in plants], ignore_index=True)
    return fill_outage_defaults(forecast)  # no-op unless some plant is stopped


def _last_resort_plant(
    plant: Plant,
    day: pd.Timestamp,
    gen: pd.Series,
    outages: Sequence[Outage],
    issued_at: pd.Timestamp | None,
) -> pd.DataFrame:
    """One plant's D+1 rows from its ONS series alone (:func:`last_resort_frame`),
    with the scheduled stops applied as in a normal issue."""
    grid = pd.date_range(
        pd.Timestamp(day).tz_localize(FORTALEZA_TZ) + ONE_DAY, periods=24, freq="1h"
    )
    rows = last_resort_frame(day, gen, plant_clearsky(plant, grid), issued_at)
    rows.insert(2, "plant_id", plant.id)
    rows.insert(3, "tech", plant.tech)
    rows.insert(4, "capacity_mw", plant.capacity_mw)
    qs = ["q10", "q50", "q90"]
    rows[qs] = rows[qs].clip(0, plant.capacity_mw)
    rows = apply_outages(rows, outages, plant)
    assert_publishable(plant.id, rows)
    return rows


def _add_regime(
    forecast: pd.DataFrame,
    nwp: pd.DataFrame,
    plants: Sequence[Plant],
    day: pd.Timestamp,
) -> None:
    """``regime_flag`` column: per plant, whether the NWP of D+1 at its site left the
    training support (:func:`regime_flag`). A field of the log; nothing reads it."""
    reference = im.load_reference(REGIME_REFERENCE)
    flags = {
        p.id: regime_flag(reference, nwp, (p.id,), im.TECH_VARS[p.tech], day)
        for p in plants
    }
    forecast["regime_flag"] = forecast["plant_id"].map(flags)


def run(
    day: pd.Timestamp,
    plants: list[Plant],
    directory: Path = FORECAST_DIR,
    *,
    cache_dir: Path = PLANT_CACHE_DIR,
    models_dir: Path = PLANT_MODELS_DIR,
    history_dir: Path = FORECAST_DIR,
    outages_path: Path = OUTAGES_CONFIG,
    inputs_dir: Path | None = None,
    record_inputs: bool = True,
    last_resort: bool = False,
) -> pd.DataFrame:
    """Issue ``day`` for ``plants`` into ``directory``. ``record_inputs=False`` is the
    approximate replay of a log from before snapshots: nothing is recorded.

    ``last_resort=True`` (the last slot of the day, see ``LAST_RESORT_HOUR``): a plant
    whose inputs or artifacts fail still goes out, by the climatology with
    ``served_by = "climatology"``, and an alert is sent. Otherwise a failure raises and
    the next slot tries again."""
    path = forecast_path(day, directory)
    locked = pd.read_parquet(path) if path.exists() else None
    if locked is not None:
        # Locked rows are never re-issued. A plant added to the config after
        # today's issue is appended (its own issued_at), but only while the
        # target day has not started, so it is still a prospective forecast.
        issued = set(locked["plant_id"])
        plants = [p for p in plants if p.id not in issued]
        if not plants:
            logger.info("%s already issued — not re-issuing", path)
            return locked
        target_start = (day + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ)
        if directory.resolve() == FORECAST_DIR.resolve() and _now() >= target_start:
            raise SystemExit(
                f"{[p.id for p in plants]} missing from {path}, but the target day "
                "has started: a late forecast is not prospective — skipping"
            )
        logger.info("appending %s to %s", [p.id for p in plants], path)
    fallen: dict[str, str] = {}

    def guarded(what: str, fn: Callable[[], T], default: Callable[[], T]) -> T:
        return _guarded(last_resort, what, fn, default, fallen)

    guarded(
        "ONS",
        lambda: refresh_plant_cache(plants, obs_cutoff(day), cache_dir=cache_dir),
        lambda: None,
    )
    series = {p.id: load_plant_series(p, cache_dir) for p in plants}
    stale = {
        i: s.index.max() for i, s in series.items() if s.index.max() < obs_cutoff(day)
    }
    dead: dict[str, str] = {}  # plants that go straight to the climatology, and why
    if stale and not last_resort:
        raise SystemExit(
            f"ONS published less than {obs_cutoff(day)} for {stale} — retry later"
        )
    dead |= {i: f"ONS only through {last}" for i, last in stale.items()}
    gens = {pid: _consumed(s, day) for pid, s in series.items()}
    outages = load_outages(plants, outages_path)  # a bad schedule refuses to issue
    models, fallbacks, ensembles, member_hist = {}, {}, {}, {}
    cal, bias = {}, {}
    for p in plants:
        if p.id in dead:
            continue
        try:  # one plant's unusable artifact or history must not take the others down
            model = _load_model(p, day, models_dir)
            extra_nwp = model.meta.get("nwp_extra")
            members = (
                _load_members(p, day, models_dir)
                if model.meta.get("bias") and extra_nwp
                else None
            )
            hist = (
                _member_histories(p, day, gens[p.id], members, cache_dir, history_dir)
                if members is not None
                else None
            )
            cal[p.id] = _calibration_history(p, day, cache_dir, history_dir)
            bias[p.id] = (
                _bias_history(p, day, gens[p.id], cache_dir, history_dir)
                if model.meta.get("bias")
                else None
            )
            if extra_nwp:
                fallbacks[p.id] = _load_fallback(p, day, models_dir)
            if members is not None:
                ensembles[p.id], member_hist[p.id] = members, hist
            models[p.id] = model
        except Exception as exc:  # noqa: BLE001 -- see above
            if not last_resort:
                raise
            for part in (cal, bias, fallbacks):
                part.pop(p.id, None)
            dead[p.id] = repr(exc)
    nwp = guarded(
        "NWP GFS",
        lambda: live_nwp_for_issue([p.location for p in plants], issue_time(day)),
        empty_nwp,
    )
    wanted = sorted(
        {m for mod in models.values() for m in mod.meta.get("nwp_extra", [])}
    )
    extra = (
        guarded(
            "NWP extra",
            lambda: live_extra_nwp(
                [p.location for p in plants], issue_time(day), wanted
            ),
            lambda: dict.fromkeys(wanted),
        )
        if wanted
        else {}
    )
    oni = guarded(
        "ONI",
        lambda: fetch_oni(cache_path=ONI_CACHE, refresh=True),
        lambda: pd.Series(
            [], dtype="float64", name="oni_anom", index=pd.DatetimeIndex([])
        ),
    )
    artifacts = {
        p.id: {
            "prod": models[p.id].meta["sha256"],
            "twin": fallbacks[p.id].meta["sha256"] if fallbacks.get(p.id) else None,
            "members": {
                n: m.meta["sha256"] for n, m in ensembles.get(p.id, {}).items()
            },
        }
        if p.id in models
        else {"prod": None, "twin": None, "members": {}}  # climatology: no artifact
        for p in plants
    }
    histories = _hashes(cal, bias, member_hist) | dict.fromkeys(dead)
    live = collect_inputs(
        day, plants, gens, nwp, extra, oni, outages, artifacts, histories
    )
    # Month start of D-1: the older ONS hours go to a base file shared by the month.
    enc = ri.encode(live, obs_cutoff(day).replace(day=1, hour=0))
    inputs = ri.decode(enc.blob, enc.bases.__getitem__)  # the issue reads this
    fallen |= dead  # the reasons of the plants that skip the normal path
    sink: dict[str, pd.DataFrame] = {}
    pre: dict[str, pd.DataFrame] = {}
    forecast = _issue_plants(
        day,
        inputs,
        models=models,
        fallbacks=fallbacks,
        ensembles=ensembles,
        cal=cal,
        bias=bias,
        member_hist=member_hist,
        sink=sink,
        pre_sink=pre,
        last_resort=last_resort,
        forced=set(dead),
        fallen=fallen,
    )
    _add_regime(forecast, inputs.nwp, plants, day)
    issued_now = forecast  # this run's plants (the locked ones are not re-issued)
    if record_inputs:
        forecast["inputs_sha256"] = enc.sha256
        forecast["code_sha"] = ri.code_sha()
        inputs_dir = inputs_dir or inputs_dir_of(directory)
        scope = "plants"
        if ri.snapshot_path(inputs_dir, day, scope).exists():  # appended plants
            scope += "+" + "+".join(sorted(p.id for p in plants))
        ri.publish(inputs_dir, ri.snapshot_path(inputs_dir, day, scope), enc)
    directory.mkdir(parents=True, exist_ok=True)
    if locked is not None:
        forecast = pd.concat([locked, forecast], ignore_index=True)
        # A run that finished meanwhile may have appended too; the last writer would
        # erase its rows. Re-read the disk and refuse unless every row on it is in
        # ``forecast`` unchanged. ponytail: the check-then-replace window is a few ms
        # (not zero); a lock file would close it if two runs ever start together.
        _assert_locked_rows_kept(path, forecast)
        write_parquet_atomic(forecast, path)  # the locked rows are copied unchanged
    elif not write_parquet_once(forecast, path):  # lost a race with another run
        return pd.read_parquet(path)
    logger.info("issued %s (%d rows)", path, len(forecast))
    if (issued_now["served_by"] == LAST_RESORT).any():
        alert_last_resort(day, "por usina", fallen)
        return forecast  # no model ran for some plant: the shadows skip the day
    if record_inputs:  # shadow variants: after production is on disk; they catch all
        shadow.emit_plants(day, inputs, issued_now, pre, cal, directory)
    if directory.resolve() == FORECAST_DIR.resolve():  # never from a replay
        append_raw_q50(sink, cache_dir)
    return forecast


def _member_by_sha(
    models_dir: Path, archive_dir: Path, plant_id: str, name: str, sha: str
) -> de.Member:
    """Member ``name`` whose sha256 is ``sha``: the active file if it is that one,
    else ``<archive>/<plant>_ens_<name>_<sha12>.npz``."""
    for path in (
        de.member_path(models_dir, plant_id, name),
        Path(archive_dir) / f"{plant_id}_ens_{name}_{sha[:12]}.npz",
    ):
        try:
            return de.load_member(path, sha)
        except de.MemberError:
            continue
    raise ri.SnapshotError(
        f"{plant_id}: no ensemble member {name} with sha256 {sha[:12]} "
        "(not active, not archived)"
    )


def replay(
    day: pd.Timestamp,
    out: Path,
    *,
    log_dir: Path = FORECAST_DIR,
    inputs_dir: Path | None = None,
    cache_dir: Path = PLANT_CACHE_DIR,
    models_dir: Path = PLANT_MODELS_DIR,
    archive_dir: Path | None = None,
    sink: dict | None = None,
    shadow_exact: dict | None = None,
) -> tuple[pd.DataFrame, bool | None]:
    """Re-issue the rows of ``day`` that have a snapshot into ``out`` and compare them
    with the log: ``True`` if every one is bit for bit equal, ``False`` if not.
    ``None`` when the log has no snapshot (the caller then issues approximately).

    Shadow variants with a log for ``day`` are replayed too (into ``out/shadow``);
    ``shadow_exact`` receives ``{variant: bit_for_bit}``. ``sink["groups"]`` receives,
    per snapshot, what the shadow replay and the backfill reuse."""
    if Path(out).resolve() == Path(log_dir).resolve() or ri.inside_log_tree(out):
        raise SystemExit("a replay must not be written into the prospective log")
    path = forecast_path(day, log_dir)
    if not path.exists():
        raise SystemExit(f"{path} does not exist: nothing to replay (issue it first)")
    logged = pd.read_parquet(path)
    if "inputs_sha256" not in logged or logged["inputs_sha256"].isna().all():
        return logged.iloc[0:0], None
    archive = archive_dir or Path(models_dir).parent / "archive"
    where = inputs_dir or inputs_dir_of(log_dir)
    parts, bad, groups = [], [], []
    for sha, _ in logged.dropna(subset=["inputs_sha256"]).groupby("inputs_sha256"):
        snapshot = ri.locate(where, day, sha)
        if snapshot is None:
            raise ri.SnapshotError(
                f"{path.name} records inputs_sha256 {sha[:12]} but no file in {where} "
                "has that hash (missing or altered); restore it from git"
            )
        inputs = ri.load(snapshot, sha)
        plants = [Plant.model_validate(d) for d in inputs.meta["plants"].values()]
        gens = {p.id: _consumed(inputs.series[p.id], day) for p in plants}
        models, fallbacks, ensembles, cal, bias, member_hist = {}, {}, {}, {}, {}, {}
        mine = logged[logged["plant_id"].isin(inputs.series)]
        forced = set(mine.loc[mine["served_by"] == LAST_RESORT, "plant_id"])
        for p in plants:
            if p.id in forced:  # the log has it from the climatology: no artifact
                continue
            art = inputs.meta["artifacts"][p.id]
            models[p.id], _ = ri.load_by_sha(models_dir, archive, (p.id,), art["prod"])
            if art["twin"]:
                fallbacks[p.id], _ = ri.load_by_sha(
                    models_dir, archive, (f"{p.id}_gfs",), art["twin"]
                )
            if models[p.id].meta.get("bias") and models[p.id].meta.get("nwp_extra"):
                ensembles[p.id] = {
                    n: _member_by_sha(models_dir, archive, p.id, n, m_sha)
                    for n, m_sha in art["members"].items()
                }
                member_hist[p.id] = {
                    n: _bias_history(p, day, gens[p.id], cache_dir, log_dir, n)
                    for n in ensembles[p.id]
                }
            cal[p.id] = _calibration_history(p, day, cache_dir, log_dir)
            bias[p.id] = (
                _bias_history(p, day, gens[p.id], cache_dir, log_dir)
                if models[p.id].meta.get("bias")
                else None
            )
        moved = [
            pid
            for pid, h in _hashes(cal, bias, member_hist).items()
            if h != inputs.meta["history_sha256"][pid]
        ]
        if moved:
            logger.warning(
                "replay APPROXIMATE: calibration/bias history of %s differs from the "
                "emission (seed refit, raw_q50 or log changed)",
                moved,
            )
        pre: dict[str, pd.DataFrame] = {}
        clocks = mine.groupby("plant_id")["issued_at"].first().to_dict()
        replayed = _issue_plants(
            day,
            inputs,
            models=models,
            fallbacks=fallbacks,
            ensembles=ensembles,
            cal=cal,
            bias=bias,
            member_hist=member_hist,
            issued_at=clocks,
            pre_sink=pre,
            forced=forced,
        )
        if "regime_flag" in mine:  # recorded, not recomputed: the reference moves
            flags = mine.groupby("plant_id")["regime_flag"].first()
            replayed["regime_flag"] = replayed["plant_id"].map(flags)
        replayed["inputs_sha256"] = sha
        replayed["code_sha"] = ri.code_sha()
        parts.append(replayed)
        groups.append({"inputs": inputs, "forecast": replayed, "pre": pre, "cal": cal})
        bad += ri.compare_exact(replayed, mine, ["plant_id", "hour"])
    forecast = pd.concat(parts, ignore_index=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(forecast, forecast_path(day, Path(out)))
    if sink is not None:
        sink["groups"] = groups
    for group in groups:
        verdicts = shadow.replay_plants(day, Path(out), log_dir=log_dir, **group)
        if shadow_exact is not None:
            for name, ok in verdicts.items():
                shadow_exact[name] = shadow_exact.get(name, True) and ok
    if bad:
        logger.error(
            "replay is NOT bit for bit: %s differ from the log", sorted(set(bad))
        )
        return forecast, False
    logger.info("replay is bit for bit equal to the log (%d rows)", len(forecast))
    return forecast, True


def _assert_locked_rows_kept(path: Path, new: pd.DataFrame) -> None:
    """Every row now on disk at ``path`` is in ``new`` with identical values (a
    locked forecast never changes); else exit without writing."""
    key = ["plant_id", "hour"]
    disk = pd.read_parquet(path).set_index(key)
    try:
        mine = new.set_index(key).loc[disk.index, disk.columns]
        pd.testing.assert_frame_equal(mine, disk, check_dtype=False, check_exact=True)
    except (KeyError, AssertionError) as exc:
        raise SystemExit(
            f"::error::{path} on disk has locked rows that the new frame lacks or "
            "would change (another run wrote meanwhile?) -- nothing written; "
            f"run again. ({str(exc).splitlines()[0]})"
        ) from exc


def _read_history(path: Path) -> pd.DataFrame:
    """The raw_q50 history; an unreadable file is set aside as ``<name>.bad-<ts>``
    (kept for recovery, out of every glob) and the error says so."""
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001 -- any unreadable file is quarantined
        aside = path.with_name(f"{path.name}.bad-{_now():%Y%m%dT%H%M%S}")
        os.replace(path, aside)
        raise RuntimeError(
            f"{path.name} unreadable ({exc}); set aside as {aside.name}. Restore it "
            "from git history or rebuild it with plants_d1.py --stage evaluate"
        ) from exc


def append_raw_q50(sink: Mapping[str, pd.DataFrame], cache_dir: Path) -> None:
    """Keep today's uncorrected medians for the next days' correction (first write
    of an (issue day, hour) wins), atomically. The forecast is already locked, but
    a history that was not updated degrades every later correction, so any failure
    is collected and ends the run with exit != 0 (``::error::``) after all plants
    were tried; an unreadable file is set aside (see :func:`_read_history`)."""
    failed = []
    for key, rows in sink.items():
        plant_id, _, member = key.partition("/")  # "<id>" or "<id>/<member>"
        path = raw_q50_path(plant_id, cache_dir, member or None)
        try:
            old = _read_history(path) if path.exists() else rows.iloc[0:0]
            merged = pd.concat([old, rows], ignore_index=True).drop_duplicates(
                ["issue_date", "hour"], keep="first"
            )
            write_parquet_atomic(merged, path)
        except Exception as exc:  # noqa: BLE001 -- collected, raised below
            logger.exception("%s: could not append to %s", plant_id, path)
            failed.append(f"{key}: {exc}")
    if failed:
        raise SystemExit(
            "::error::forecast locked, but raw_q50 history not updated for "
            + "; ".join(failed)
        )


def render(forecast: pd.DataFrame) -> str:
    wide = forecast.pivot_table(
        index="hour", columns="plant_id", values=["q10", "q50", "q90"]
    ).round(1)
    wide.columns = [f"{p}_{q}" for q, p in wide.columns]
    target_day = forecast["target_time"].min().date()
    head = (
        f"D+1 per-plant forecast for {target_day} (issued "
        f"{forecast['issue_date'].iloc[0].date()}, MW; q10/q90 = calibrated 80%)"
    )
    return head + "\n" + wide.to_string()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="replay a past issue date D (needs --out)")
    parser.add_argument("--out", type=Path, help="replay directory (never the log)")
    parser.add_argument("--config", type=Path, default=Path("config/plants.toml"))
    parser.add_argument("--plant", action="append", help="plant id (repeatable)")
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
        # A forecast written after its issue time is not prospective evidence; and the
        # NE log (data/forecasts/D+1_<D>.parquet) has the same file name as this one.
        parser.error("--date replays must go to --out, outside data/forecasts")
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
    plants = load_plants(args.config, args.plant)
    if args.date:
        shadow_exact: dict = {}
        issued, exact = replay(day, args.out, shadow_exact=shadow_exact)
        if exact is not None:
            print(render(issued))
            return 2 if exact is False or False in shadow_exact.values() else 0
        logger.warning(
            "replay APPROXIMATE: %s has no input snapshot (issued before snapshots); "
            "ONS cache, NWP and ONI are the current ones, the artifact the active one",
            forecast_path(day).name,
        )
        issued = run(day, plants, args.out, record_inputs=False)
        print(render(issued[issued["plant_id"].isin([p.id for p in plants])]))
        return 0
    allowed = args.last_resort or last_resort_allowed(now)
    issued = run(day, plants, FORECAST_DIR, last_resort=allowed)
    # the locked file keeps plants since removed from the config: not printed
    print(render(issued[issued["plant_id"].isin([p.id for p in plants])]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
