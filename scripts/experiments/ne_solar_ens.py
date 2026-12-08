#!/usr/bin/env python
"""H87a: the ECMWF IFS ENS shortwave distribution as features of the NE solar.

Pre-registered in ``docs/results/ne_solar_ens.md`` (section "Pré-registro", sha256
``3ac04ac8eddb...f3103f``, commit aa925be, before any code). Development data only: the
gate G87 decides whether the variant becomes a candidate shadow, never a promotion.

* features: for issue day D, the 00 UTC run of D (dynamical.org reconstruction),
  ``downward_short_wave_radiation_flux_surface`` = the mean flux over (L - 3 h, L]. The
  target hour [t, t + 1 h) of D+1, lead l = t - 00 UTC of D (27..50 h), takes the 3 h
  block that contains it, stored at lead ``3 * (l // 3) + 3`` (30..51 h), no time
  interpolation; mean / p10 / p90 / sd (ddof 0) over the members and the clear-sky index
  of the mean (production Haurwitz clear sky averaged over the block's 3 hours at the
  point's sites, NaN where 0, clipped to [0, 1.2]) at the two distinct grid points of the
  solar sites (Juazeiro and Petrolina share one; Caetite): 10 columns;
* arms: P = production NE solar (``operational_d1.walk_forward``, checked bit for bit
  against ``operational_d1_preds_sol_b_mnwp``), E = P + the 10 columns, Em = P + means
  and clear-sky indices, Ep = E with the 10 columns shuffled between issue days within
  each calendar month; the production calibrator and the [0, SIGA capacity] clip on all.

    PYTHONPATH=src:scripts python scripts/experiments/ne_solar_ens.py --stage fetch
    PYTHONPATH=src:scripts python scripts/experiments/ne_solar_ens.py --stage describe

``fetch`` needs the research-only extra (``dynamical-catalog``); nothing in ``src/``
imports it. Only local caches otherwise (never Open-Meteo).
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from algo_gate import (
    COVER,
    GAIN_MIN,
    WINDOW,
    block_skill_ci,
    jsonable,
    num,
    pct,
    prereg_sha,
    write_result,
    yes,
)
from ne_ifs_ens import load_raw, member_stats, parity_keys, run_for
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward
from pit_recal import compare, describe_arm, scored_rows
from recency_weights import deliver_ne, equality_ne
from sol_twostage import placebo_days

from data.features import CLEARSKY_INDEX_CLIP
from data.locations import CAETITE, JUAZEIRO, PETROLINA
from data.operational import clearsky_ghi
from models.forecasting import LeakageError

logger = logging.getLogger("ne_solar_ens")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_solar_ens.md"
RAW_DIR = ROOT / "data" / "raw" / "ifs_ens_sw"
RUNS_DIR = RAW_DIR / "runs"
OUT_DIR = ROOT / "data" / "processed" / "ne_solar_ens"
DATASET = "ecmwf-ifs-ens-forecast-15-day-0-25-degree"
VARIABLE = "downward_short_wave_radiation_flux_surface"
PREREG_SHA = "3ac04ac8eddb"

# distinct grid point -> the production solar sites it stands for (TECH_SITES["sol"])
POINTS: dict[str, tuple[Any, ...]] = {
    "juazeiro": (JUAZEIRO, PETROLINA),
    "caetite": (CAETITE,),
}
FETCH_LEADS_H = (24, 54)  # stored leads (inclusive); the features read 30..51 h
FETCH_FROM = pd.Timestamp("2024-04-01")
FETCH_UNTIL = pd.Timestamp("2026-10-16")
LEADS = np.arange(30, 52, 3)  # block-end leads the features read
STATS = ("sw_mean", "sw_p10", "sw_p90", "sw_sd", "kc")
ENS_COLS = [f"ens_{st}_{p}" for p in POINTS for st in STATS]
LEVEL_COLS = [f"ens_{st}_{p}" for p in POINTS for st in ("sw_mean", "kc")]
KC_COLS = [f"ens_kc_{p}" for p in POINTS]
SD_COLS = [f"ens_sw_sd_{p}" for p in POINTS]
CS_COLS = [f"cs_block_{p}" for p in POINTS]
ARMS = ("P", "E", "Em", "Ep")
ARM_COLS = {"E": ENS_COLS, "Em": LEVEL_COLS, "Ep": ENS_COLS}
LIVE_DAYS = [pd.Timestamp(f"2026-10-{d}") for d in (13, 14, 15, 16)]  # H64 emissions
LIVE_CORE = range(8, 16)  # central hours 8..15
LIVE_COVER = 0.519  # H64 live coverage
WINDOW_EMISSIONS = 4


@dataclass
class World:
    """Everything the study reads. ``frame``: the production ne_sol D+1 frame (archive-gap
    rows dropped), ``feats`` its feature list; ``raw``: the stored ensemble (``init_time``
    naive UTC, ``point``, ``lead_h``, ``member``, ``sw`` W/m2); ``capacity``: SIGA NE solar
    MW by issue day (the issue's clip)."""

    frame: pd.DataFrame
    feats: list[str]
    raw: pd.DataFrame
    capacity: pd.Series


# --------------------------------------------------------------------------- #
# Fetch (dynamical.org Icechunk, research-only dependency)
# --------------------------------------------------------------------------- #


def nearest_points(lat: np.ndarray, lon: np.ndarray) -> dict[str, dict[str, Any]]:
    """The 0.25 deg grid point of each point id (the nearest of each of its sites, which
    must coincide), with each site's distance in km."""
    out: dict[str, dict[str, Any]] = {}
    for pid, sites in POINTS.items():
        ij = {
            (
                int(np.abs(lat - s.latitude).argmin()),
                int(np.abs(lon - s.longitude).argmin()),
            )
            for s in sites
        }
        if len(ij) != 1:
            raise SystemExit(f"the sites of {pid} fall on different grid points: {ij}")
        i, j = ij.pop()
        km = {
            s.location_id: round(
                float(
                    6371.0
                    * np.hypot(
                        np.radians(lat[i] - s.latitude),
                        np.radians(lon[j] - s.longitude) * np.cos(np.radians(lat[i])),
                    )
                ),
                1,
            )
            for s in sites
        }
        out[pid] = {
            "i": i,
            "j": j,
            "grid_lat": float(lat[i]),
            "grid_lon": float(lon[j]),
            "km": km,
        }
    return out


def _read_run(
    ds: Any, k: int, pts: dict[str, dict[str, Any]], leads: Any
) -> pd.DataFrame:
    frames = []
    for pid, p in pts.items():
        sub = ds[VARIABLE].isel(
            init_time=k, lead_time=leads, latitude=p["i"], longitude=p["j"]
        )
        vals = sub.load()
        lead_h = (vals.lead_time.values / np.timedelta64(1, "h")).astype(int)
        members = vals.ensemble_member.values.astype(int)
        arr = vals.transpose("lead_time", "ensemble_member").values
        frames.append(
            pd.DataFrame(
                {
                    "point": pid,
                    "lead_h": np.repeat(lead_h, len(members)),
                    "member": np.tile(members, len(lead_h)),
                    "sw": arr.ravel().astype("float32"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def fetch(workers: int = 6, until: pd.Timestamp = FETCH_UNTIL) -> None:
    """Download every 00 UTC run (one parquet per run, resumable, never re-read)."""
    import dynamical_catalog as dc
    import xarray as xr

    repo = dc.get_repository(DATASET)
    session = repo.readonly_session(branch="main")
    snapshot = str(session.snapshot_id)
    ds = xr.open_zarr(session.store, chunks=None, consolidated=False)
    attrs = dict(ds[VARIABLE].attrs)
    pts = nearest_points(ds.latitude.values, ds.longitude.values)
    for pid, p in pts.items():
        logger.info(
            "point %s: grid (%.2f, %.2f), %s km",
            pid,
            p["grid_lat"],
            p["grid_lon"],
            p["km"],
        )
    lead_h = ds.lead_time.values / np.timedelta64(1, "h")
    leads = np.flatnonzero((lead_h >= FETCH_LEADS_H[0]) & (lead_h <= FETCH_LEADS_H[1]))
    inits = pd.DatetimeIndex(ds.init_time.values)
    public = {
        s: {k: v for k, v in p.items() if k not in ("i", "j")} for s, p in pts.items()
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "listing.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "variable": VARIABLE,
                "attrs": attrs,
                "snapshot_id": snapshot,
                "listed_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "inits": [str(t.date()) for t in inits],
                "points": public,
            },
            indent=1,
            default=str,
        )
    )
    todo = [
        (k, t)
        for k, t in enumerate(inits)
        if FETCH_FROM <= t <= until
        and not (RUNS_DIR / f"{t:%Y-%m-%d}.parquet").exists()
    ]
    logger.info(
        "snapshot %s: %d runs listed, %d to fetch", snapshot, len(inits), len(todo)
    )
    read_at = pd.Timestamp.now(tz="UTC").isoformat()

    def one(k: int, t: pd.Timestamp) -> str:
        for attempt in range(4):
            try:
                df = _read_run(ds, k, pts, leads)
                break
            except Exception as exc:  # network; retried, then left for the next run
                logger.warning("run %s attempt %d: %s", t.date(), attempt + 1, exc)
                time.sleep(5 * (attempt + 1))
        else:
            return f"{t.date()} FAILED"
        df.insert(0, "init_time", t)
        df.attrs = {
            "dataset": DATASET,
            "variable": VARIABLE,
            "snapshot_id": snapshot,
            "read_at": read_at,
            "points": public,
        }
        tmp = RUNS_DIR / f".{t:%Y-%m-%d}.tmp"
        df.to_parquet(tmp, index=False)
        tmp.rename(RUNS_DIR / f"{t:%Y-%m-%d}.parquet")
        return f"{t.date()} nan={float(df['sw'].isna().mean()):.3f}"

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, k, t) for k, t in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            msg = fut.result()
            if n % 20 == 0 or "FAILED" in msg or n == len(futs):
                logger.info(
                    "%d/%d %s (%.1f s/run)", n, len(futs), msg, (time.time() - t0) / n
                )


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #


def member_values(raw: pd.DataFrame) -> dict[pd.Timestamp, np.ndarray]:
    """``{init: sw[point, block, member]}`` at the block-end leads 30..51 h (``LEADS``);
    absent values stay NaN."""
    r = raw[raw["lead_h"].isin(LEADS) & raw["point"].isin(list(POINTS))]
    inits = pd.DatetimeIndex(sorted(r["init_time"].unique()))
    members = np.sort(r["member"].unique())
    idx = pd.MultiIndex.from_product(
        [inits, list(POINTS), LEADS, members],
        names=["init_time", "point", "lead_h", "member"],
    )
    s = pd.Series(
        r["sw"].to_numpy(float),
        index=pd.MultiIndex.from_arrays(
            [r["init_time"], r["point"], r["lead_h"], r["member"]], names=idx.names
        ),
    )
    arr = s.reindex(idx).to_numpy().reshape(len(inits), len(POINTS), len(LEADS), -1)
    return {t: arr[i] for i, t in enumerate(inits)}


def block_lead(lead: int) -> int:
    """The stored lead of the 3 h block (3b, 3b + 3] that holds the hour [lead, lead + 1)."""
    return 3 * (lead // 3) + 3


def block_clearsky(target_time: pd.Series, lead: np.ndarray) -> np.ndarray:
    """``[row, point]``: the production clear sky (``data.operational.clearsky_ghi``, mean
    over the point's sites) averaged over the three hours of the row's block."""
    tt = pd.DatetimeIndex(target_time)
    start = tt - pd.to_timedelta(lead - (block_lead_arr(lead) - 3), unit="h")
    grid = pd.date_range(
        start.min().floor("h"),
        start.max().floor("h") + pd.Timedelta(hours=3),
        freq="1h",
    )
    out = np.empty((len(tt), len(POINTS)))
    for j, sites in enumerate(POINTS.values()):
        cs = clearsky_ghi([s.location_id for s in sites], grid)
        out[:, j] = np.mean(
            [
                cs.reindex(start + pd.Timedelta(hours=k)).to_numpy(float)
                for k in range(3)
            ],
            axis=0,
        )
    return out


def block_lead_arr(lead: np.ndarray) -> np.ndarray:
    return 3 * (np.asarray(lead, int) // 3) + 3


def clearsky_index(sw: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """``sw / cs`` where ``cs > 0`` (NaN otherwise), clipped to ``CLEARSKY_INDEX_CLIP``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        kc = np.where(cs > 0, sw / cs, np.nan)
    return np.clip(kc, *CLEARSKY_INDEX_CLIP)


def ens_features(
    values: dict[pd.Timestamp, np.ndarray], keys: pd.DataFrame
) -> pd.DataFrame:
    """The 10 columns (and the block clear sky ``cs_block_*``) for every (``issue_date``,
    ``hour``) of ``keys`` (with its ``target_time``, tz-aware): the run of ``run_for(D)``,
    the block of the target hour's lead. An absent run, member or lead leaves that point
    NaN; a run after 00 UTC of D or a lead outside 27..50 h raises."""
    k = keys[["issue_date", "hour", "target_time"]].reset_index(drop=True)
    tt = pd.DatetimeIndex(k["target_time"]).tz_convert("UTC").tz_localize(None)
    days = pd.DatetimeIndex(k["issue_date"])
    run_of = {d: run_for(d) for d in days.unique()}
    if any(r > d.normalize() for d, r in run_of.items()):
        raise LeakageError("an issue day reads a run after 00 UTC of D")
    init = pd.DatetimeIndex(days.map(run_of))
    lead = np.asarray((tt - init) / pd.Timedelta(hours=1), float)
    if np.any((lead < 27) | (lead > 50)) or np.any(lead != np.round(lead)):
        raise LeakageError("a target hour outside leads 27..50 h")
    lead = lead.astype(int)
    cs = block_clearsky(k["target_time"], lead)
    out = np.full((len(k), len(ENS_COLS)), np.nan)
    pos = (block_lead_arr(lead) - LEADS[0]) // 3
    for t, rows in (
        pd.Series(np.arange(len(k))).groupby(np.asarray(init)).groups.items()
    ):
        arr = values.get(pd.Timestamp(t))
        if arr is None:
            continue
        for i in rows:
            # [point, member] -> mean, p10, p90, sd; a NaN member propagates to every
            # statistic of its point (no partial statistics)
            st = member_stats(arr[:, pos[i], :])
            out[i] = np.column_stack([st, clearsky_index(st[:, 0], cs[i])]).ravel()
    res = pd.DataFrame(out, columns=ENS_COLS)
    res[CS_COLS] = cs
    res.insert(0, "issue_date", k["issue_date"].to_numpy())
    res.insert(1, "hour", k["hour"].to_numpy())
    return res


def attach(frame: pd.DataFrame, ens: pd.DataFrame) -> pd.DataFrame:
    """The frame with the 10 columns joined by (issue day, hour); index kept."""
    got = frame[["issue_date", "hour"]].merge(
        ens, on=["issue_date", "hour"], how="left"
    )
    out = frame.copy()
    out[ENS_COLS] = got[ENS_COLS].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def run(world: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Raw and delivered arms and the feature frame."""
    ens = ens_features(member_values(world.raw), world.frame)
    fe = attach(world.frame, ens)
    frames = {"E": fe, "Em": fe}
    if "Ep" in arms:
        frames["Ep"] = placebo_days(fe, ENS_COLS)
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    for a in ("E", "Em", "Ep"):
        if a in arms:
            logger.info("arm %s", a)
            raws[a] = walk_forward(
                frames[a], [*world.feats, *ARM_COLS[a]], NWP_TRAIN_START
            )
    return {
        "ens": ens,
        "fe": fe,
        "raw": raws,
        "arms": {a: deliver_ne(r, world.capacity, "sol") for a, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def score(out: dict[str, Any], spec: Any) -> dict[str, Any]:
    """Arm descriptions on the scored rows (development window, sun hours, finite in
    every arm) and the registered comparisons."""
    delivered = out["arms"]
    rows = delivered["P"][["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    for v in delivered.values():
        assert v.index.equals(rows.index)
    world = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    ok = scored_rows(world, grids)
    d = {k: describe_arm(k, world, grids[k], ok) for k in delivered}
    pairs = {
        "E vs P": ("E", "P"),
        "E vs Ep": ("E", "Ep"),
        "Em vs P": ("Em", "P"),
        "Em vs Ep": ("Em", "Ep"),
        "Ep vs P": ("Ep", "P"),
    }
    cmp = {n: compare(d[a], d[b]) for n, (a, b) in pairs.items() if a in d and b in d}
    return {"ok": ok, "d": d, "cmp": cmp}


def _items(d: dict[str, Any], cmp: dict[str, Any], arm: str) -> dict[str, bool]:
    g = cmp[f"{arm} vs P"]
    a, p = d[arm], d["P"]
    return {
        "1_crps": bool(g["crps95"][0] >= GAIN_MIN and g["crps95"][1] > 0),
        "2_placebo": bool(cmp[f"{arm} vs Ep"]["crps95"][1] > 0),
        "3_years": bool(g["crps95_2025"][0] > 0 and g["crps95_2026"][0] >= 0),
        "4_rmse": bool(g["rmse"][0] >= 0),
        "5_calib": bool(
            COVER[0] <= a["cover"] <= COVER[1]
            and abs(a["cover_grid"] - 0.8) <= abs(p["cover_grid"] - 0.8) + 0.01
            and a["pit_dev"] <= p["pit_dev"] + 0.01
        ),
    }


def gate(d: dict[str, Any], cmp: dict[str, Any], eq_ok: bool) -> dict[str, Any]:
    """G87 items 1-6 for E; items 1-5 for Em (the 'only the level' rule); the family
    check of the policy's item 6 (2026 slice, CRPS and RMSE CIs > 0)."""
    e = {**_items(d, cmp, "E"), "6_equality": bool(eq_ok)}
    em = _items(d, cmp, "Em")
    holds = all(e.values())
    g = cmp["E vs P"]
    return {
        "items": e,
        "holds": holds,
        "em_items": em,
        "em_alone": (not holds) and all(em.values()),
        "family": bool(holds and g["crps95_2026"][1] > 0 and g["rmse_2026"][1] > 0),
    }


def _group(
    d: dict[str, Any], sel: np.ndarray, arms: Sequence[str] = ("P", "E")
) -> dict[str, Any]:
    p, e = d["P"], d["E"]
    out: dict[str, Any] = {
        "days": int(len(np.unique(p["days"][sel]))),
        "hours": int(sel.sum()),
        "crps_E_vs_P": list(
            block_skill_ci(e["crps_row"][sel], p["crps_row"][sel], p["days"][sel])
        ),
    }
    y = p["y"][sel]
    for k in arms:
        lo, hi, q50 = d[k]["lo"][sel], d[k]["hi"][sel], d[k]["q50"][sel]
        out[k] = {
            "cover": float(np.mean((y >= lo) & (y <= hi))),
            "above": float(np.mean(y > hi)),
            "below": float(np.mean(y < lo)),
            "bias_pct": float(np.mean(y - q50) / np.mean(y)),
        }
    return out


def terciles(
    values: np.ndarray, days: np.ndarray
) -> tuple[list[float], dict[str, np.ndarray]]:
    """Cut points of the day means' terciles and the row selections (low, mid, high)."""
    s = pd.Series(values).groupby(days).mean()
    t1, t2 = np.quantile(s.dropna().to_numpy(), [1 / 3, 2 / 3])
    v = s.reindex(days).to_numpy(float)
    return [float(t1), float(t2)], {
        "baixo": v <= t1,
        "médio": (v > t1) & (v <= t2),
        "alto": v > t2,
    }


def windows(d: dict[str, Any], arm: str, n: int = WINDOW_EMISSIONS) -> dict[str, float]:
    """Coverage of the delivered interval over windows of ``n`` consecutive emissions
    (the scored issue days, in order): share <= the H64 live 0.519, mean of the 5 %
    worst windows."""
    a = d[arm]
    hit = (a["y"] >= a["lo"]) & (a["y"] <= a["hi"])
    by = (
        pd.DataFrame({"day": d["P"]["days"], "hit": hit})
        .groupby("day")["hit"]
        .agg(["sum", "count"])
    )
    s, c = by["sum"].to_numpy(float), by["count"].to_numpy(float)
    cs = np.convolve(s, np.ones(n), "valid") / np.convolve(c, np.ones(n), "valid")
    worst = np.sort(cs)[: max(1, int(np.ceil(0.05 * len(cs))))]
    return {
        "n": int(len(cs)),
        "share_le_live": float(np.mean(cs <= LIVE_COVER)),
        "worst5_mean": float(worst.mean()),
        "median": float(np.median(cs)),
    }


def describe_more(out: dict[str, Any], sc: dict[str, Any]) -> dict[str, Any]:
    """The descriptives of the registration that need the ensemble columns."""
    ok, d = sc["ok"], sc["d"]
    rows = out["arms"]["P"]
    for k, a in out[
        "arms"
    ].items():  # delivered interval of each arm on the scored rows
        d[k]["lo"] = a["conf_lo"].to_numpy(float)[ok]
        d[k]["hi"] = a["conf_hi"].to_numpy(float)[ok]
    fe = out["fe"].reindex(rows.index)
    days = d["P"]["days"]
    res: dict[str, Any] = {}
    for name, cols in (("kc", KC_COLS), ("spread", SD_COLS)):
        v = fe[cols].to_numpy(float)[ok].mean(axis=1)
        cuts, sel = terciles(v, days)
        res[f"by_{name}"] = {"cuts": cuts, **{g: _group(d, s) for g, s in sel.items()}}
    res["windows"] = {k: windows(d, k) for k in ("P", "E")}
    all_nan = out["fe"][ENS_COLS].isna().all(axis=1)
    day_nan = all_nan.groupby(out["fe"]["issue_date"]).all()
    dd = pd.DatetimeIndex(day_nan.index)
    res["no_run"] = {
        "window_days": int(day_nan[(dd >= WINDOW[0]) & (dd <= WINDOW[1])].sum()),
        "train_days_from_2024_04": int(
            day_nan[(dd >= FETCH_FROM) & (dd < WINDOW[0])].sum()
        ),
        "scored_rows_without": int(
            fe[ENS_COLS].isna().all(axis=1).to_numpy()[ok].sum()
        ),
        "partial_rows": int((out["fe"][ENS_COLS].isna().any(axis=1) & ~all_nan).sum()),
        "days": [str(x.date()) for x in day_nan[day_nan].index if x >= FETCH_FROM],
    }
    return res


def importance(world: World, fe: pd.DataFrame) -> dict[str, Any]:
    """Gain share of the 10 columns in E's last monthly fit (the three quantile boosters
    summed); the fit is ``fit_month_model`` of the last month, as in ``walk_forward``."""
    last = fe["issue_date"].max().to_period("M").to_timestamp()
    feats = [*world.feats, *ENS_COLS]
    model = fit_month_model(fe, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for m in model._models.values():
        gain += m.booster_.feature_importance("gain")
    share = gain / (gain.sum() or 1.0)
    by = dict(zip(feats, share.tolist(), strict=True))
    ranked = sorted(by.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "month": str(last.date()),
        "ens_total": float(sum(by[c] for c in ENS_COLS)),
        "ens": {c: by[c] for c in ENS_COLS},
        "top": ranked[:8],
        "rank_of_best_ens": 1 + [c for c, _ in ranked].index(max(ENS_COLS, key=by.get)),
        "n": len(feats),
    }


def live(values: dict[pd.Timestamp, np.ndarray]) -> list[dict[str, Any]]:
    """The H64 live emissions: per day and point, the mean over the central hours of the
    clear-sky index of the ensemble mean, p10 and p90 (no model is fitted)."""
    ens = ens_features(values, parity_keys(LIVE_DAYS))
    ens = ens[ens["hour"].isin(list(LIVE_CORE))]
    out = []
    for day, g in ens.groupby("issue_date"):
        row: dict[str, Any] = {"issue": str(pd.Timestamp(day).date())}
        for p in POINTS:
            cs = g[f"cs_block_{p}"].to_numpy(float)
            row[p] = {
                "kc_mean": float(np.nanmean(g[f"ens_kc_{p}"])),
                "kc_p10": float(
                    np.nanmean(clearsky_index(g[f"ens_sw_p10_{p}"].to_numpy(float), cs))
                ),
                "kc_p90": float(
                    np.nanmean(clearsky_index(g[f"ens_sw_p90_{p}"].to_numpy(float), cs))
                ),
            }
        out.append(row)
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


NAMES = {
    "1_crps": "1 (CRPS de E contra P ≥ 1,0 % e IC > 0)",
    "2_placebo": "2 (E contra Ep com IC > 0)",
    "3_years": "3 (pontual > 0 em 2025 e ≥ 0 em 2026)",
    "4_rmse": "4 (RMSE do q50 pontual ≥ 0)",
    "5_calib": "5 (cobertura entregue 0,80 ± 0,03, q10–q90 e PIT sem piora)",
    "6_equality": "6 (igualdade)",
}


def _arm_row(n: str, a: dict[str, Any]) -> str:
    return (
        f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | "
        f"{num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
    )


def render(res: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    d, cmp, v, eq, more = (
        res["arms"],
        res["cmp"],
        res["verdict"],
        res["equality"],
        res["more"],
    )
    info, imp = res["info"], res["importance"]
    e = cmp["E vs P"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_solar_ens.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata "
        "a sombra (portão G87), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes "
        "de vazamento do pré-registro (`tests/experiments/test_ne_solar_ens.py`) passaram, vistos vermelhos com defeito "
        "injetado e depois verdes, antes de qualquer número.",
        "",
        f"Insumos: o quadro de produção da solar do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP "
        f"descartadas), o realizado de `data/raw/ons/ne_sol`, o IFS ENS da dynamical.org (`{DATASET}`, `{VARIABLE}`, "
        f"snapshot(s) {', '.join(info['snapshots'])}, lido em {', '.join(info['read_dates'])}; {info['runs']} corridas "
        f"00 UTC de {info['first_run']} a {info['last_run']}, {info['members']} membros), pontos de grade {info['points']}, "
        "a capacidade SIGA do dia de emissão para o recorte e o calibrador de produção (`mondrian_median_aci_sunrise`, "
        "aquecimento 2024-10..12, não pontuado).",
        "",
        "### Verificações",
        "",
        f"- **Igualdade (item 6):** P recalculado contra `operational_d1_preds_sol_b_mnwp.parquet`: {eq['rows']} linhas, "
        f"{eq['missing']} faltantes, maior |Δ| (q0.1, q0.5, q0.9) = {eq['max_abs']:.2e} MW → "
        f"{'reproduz' if eq['ok'] else '**defeito**'}.",
        f"- **Sem corrida** (as 10 colunas NaN): {more['no_run']['window_days']} dias de emissão na janela, "
        f"{more['no_run']['train_days_from_2024_04']} no treino desde 2024-04-01 ({', '.join(more['no_run']['days']) or 'nenhum'}); "
        f"horas pontuadas sem as colunas: {more['no_run']['scored_rows_without']}; linhas com só parte das colunas NaN: "
        f"{more['no_run']['partial_rows']} (horas com céu claro do bloco nulo deixam só `ens_kc` NaN). As linhas de 2024-03 "
        "ficam NaN (o dataset começa em 2024-04-01).",
        f"- Horas pontuadas: {res['n_rows']} em {res['n_days']} dias de emissão (`clearsky_ghi` > 0; realizado, q50, "
        "intervalo e grade densa finitos nos quatro braços).",
        "",
        "### Portão G87",
        "",
        "CRPS completo (99 níveis, alinhado e recortado) e RMSE do q50 em MW; cobertura do intervalo entregue (calibrado e "
        "recortado) e da grade (q10–q90); P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10).",
        "",
        "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura q10–q90 | largura | PIT desvio máx. |",
        "|---|---|---|---|---|---|---|---|",
        *[_arm_row(n, d[n]) for n in ARMS],
        "",
        "Ganho = 1 − braço / referência, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0):",
        "",
        "| comparação | CRPS completo | RMSE do q50 | CRPS 2025 | CRPS 2026 | RMSE 2026 |",
        "|---|---|---|---|---|---|",
    ]
    for n, c in cmp.items():
        lines.append(
            f"| {n} | {pct(c['crps95'])} | {pct(c['rmse'])} | {pct(c['crps95_2025'])} | {pct(c['crps95_2026'])} | {pct(c['rmse_2026'])} |"
        )
    lines += [
        "",
        "Itens de E: "
        + "; ".join(f"{NAMES[k]} {yes(ok)}" for k, ok in v["items"].items())
        + ".",
        "",
        'Itens de Em (regra "só o nível", Em contra Ep no item 2): '
        + "; ".join(
            f"{NAMES[k].split(' ')[0]} {yes(ok)}" for k, ok in v["em_items"].items()
        )
        + ".",
        "",
        "**Resultado de G87:** "
        + (
            "**vale**: a variante é **candidata a sombra** `ne_sol_ens` (rótulo máximo; declarar é decisão do Tier 1, por "
            "commit à parte, com a fonte ao vivo e o seu próprio registro prospectivo)."
            if v["holds"]
            else "**não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada."
        )
        + (
            " O Em passaria sozinho nos itens 1 a 5: pelo pré-registro isso é outro nome e outro registro, não vale para E."
            if v["em_alone"]
            else ""
        ),
        "",
        f"<!-- G87 {json.dumps({'holds': v['holds'], 'items': v['items'], 'em_alone': v['em_alone'], 'family': v['family']})} -->",
        "",
        "### Checagem do item 6 da política (família de Holm)",
        "",
        f"Recorte 2026-01-01..2026-10-12, E contra P: CRPS {pct(e['crps95_2026'])}, RMSE do q50 {pct(e['rmse_2026'])}. "
        + (
            "G87 vale e os dois IC ficam acima de 0: a variante entraria na família (m = 11 → 12) se fosse declarada."
            if v["family"]
            else "A entrada pede G87 e os dois IC > 0; não se cumpre: seria descritiva (`family = false`); m continua 11."
        ),
        "",
        "### Descritivas (não decidem)",
        "",
    ]
    for name, label, unit in (
        (
            "kc",
            "do índice de céu claro previsto do dia (média de `ens_kc` dos dois pontos nas horas pontuadas)",
            "",
        ),
        (
            "spread",
            "da dispersão prevista do dia (média de `ens_sw_sd` dos dois pontos nas horas pontuadas)",
            " W/m²",
        ),
    ):
        b = more[f"by_{name}"]
        lines += [
            f"Por tercil {label}; cortes {num(b['cuts'][0], 2)} e {num(b['cuts'][1], 2)}{unit}. Cobertura, parcela acima "
            "do q90, abaixo do q10 e viés `y − q50` (% da média de y) do intervalo entregue:",
            "",
            "| tercil | dias | ganho CRPS E vs P | cobertura P / E | acima P / E | abaixo P / E | viés P / E |",
            "|---|---|---|---|---|---|---|",
        ]
        for g in ("baixo", "médio", "alto"):
            x = b[g]
            lines.append(
                f"| {g} | {x['days']} | {pct(x['crps_E_vs_P'])} | {num(x['P']['cover'])} / {num(x['E']['cover'])} | "
                f"{num(x['P']['above'])} / {num(x['E']['above'])} | {num(x['P']['below'])} / {num(x['E']['below'])} | "
                f"{100 * x['P']['bias_pct']:+.1f} % / {100 * x['E']['bias_pct']:+.1f} % |".replace(
                    ".", ","
                )
            )
        lines.append("")
    w = more["windows"]
    lines += [
        f"**Ponte com a cobertura ao vivo (H64), (i).** Janelas de {WINDOW_EMISSIONS} emissões consecutivas do período "
        f"({w['P']['n']} janelas): parcela com cobertura ≤ {num(LIVE_COVER)} — P {pt_share(w['P']['share_le_live'])}, "
        f"E {pt_share(w['E']['share_le_live'])}; cobertura média das 5 % piores — P {num(w['P']['worst5_mean'])}, "
        f"E {num(w['E']['worst5_mean'])}; mediana — P {num(w['P']['median'])}, E {num(w['E']['median'])}.",
        "",
        "**(ii)** As emissões ao vivo da H64 (alvos de 14 a 17/10), horas centrais 8 a 15 h, índice de céu claro do ensemble "
        "(média; p10; p90), sem modelo ajustado; compare com a tabela M3 da H64 (`kt_real` 1,051; 1,074; 0,988; 0,552 e "
        "`kt_nwp` 0,954; 0,914; 0,869; 0,865):",
        "",
        "| emissão | " + " | ".join(f"`{p}` (média; p10; p90)" for p in POINTS) + " |",
        "|---|" + "---|" * len(POINTS),
    ]
    for r in res["live"]:
        lines.append(
            f"| {r['issue']} | "
            + " | ".join(
                f"{num(r[p]['kc_mean'], 2)}; {num(r[p]['kc_p10'], 2)}; {num(r[p]['kc_p90'], 2)}"
                for p in POINTS
            )
            + " |"
        )
    lines += [
        "",
        f"Importância (ganho, somado nos três quantis) no último ajuste de E (mês {imp['month']}, {imp['n']} colunas): "
        f"as 10 colunas somam {100 * imp['ens_total']:.1f} %; a melhor delas é a {imp['rank_of_best_ens']}ª; por coluna: "
        + ", ".join(f"`{c}` {100 * x:.1f} %" for c, x in imp["ens"].items())
        + "; as oito maiores: "
        + ", ".join(f"`{c}` {100 * x:.1f} %" for c, x in imp["top"])
        + ".",
        "",
        "Contra a referência forte R da H57: não há R da solar do NE em cache (`data/processed/strong_baseline/` só tem as "
        "usinas), então esta descritiva fica sem número (o pré-registro a pede só se R estiver em cache).",
        "",
    ]
    return "\n".join(lines)


def pt_share(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def offline() -> None:
    """Read the NWP caches as they are (``open_meteo.load_or_fetch_year`` refetches the
    current year from Open-Meteo otherwise, which this machine must never do) and
    refuse every network connection: fail loud (the pattern of ``leaf_cdf.offline``)."""
    import socket

    from data.sources import open_meteo as om

    def cache_only(location: Any, year: int, *, root: Path, **_: Any) -> pd.DataFrame:
        path = Path(root) / location.location_id / f"{year}.parquet"
        if not path.exists():
            raise SystemExit(f"no local NWP cache {path}: refusing to fetch")
        return om.read_parquet(path)

    om.load_or_fetch_year = cache_only

    def refuse(self: socket.socket, address: Any) -> None:
        raise SystemExit(f"network access refused (offline study): {address}")

    socket.socket.connect = refuse  # type: ignore[method-assign]


def real_world() -> tuple[World, dict[str, Any]]:
    from recency_weights import ne_world

    offline()
    w = ne_world("sol")
    raw, meta = load_raw(RUNS_DIR)
    listing = json.loads((RAW_DIR / "listing.json").read_text())
    inits = pd.DatetimeIndex(sorted(raw["init_time"].unique()))
    info = {
        **meta,
        "runs": len(inits),
        "first_run": str(inits.min().date()),
        "last_run": str(inits.max().date()),
        "members": int(raw["member"].nunique()),
        "points": "; ".join(
            f"{p} ({q['grid_lat']:.2f}, {q['grid_lon']:.2f}; "
            + ", ".join(f"{s} a {km:.1f} km" for s, km in q["km"].items())
            + ")"
            for p, q in listing["points"].items()
        ),
    }
    return World(
        frame=w["frame"], feats=w["feats"], raw=raw, capacity=w["capacity"]
    ), info


def describe() -> int:
    from eval_report import specs

    world, info = real_world()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_raw = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    eq = equality_ne(p_raw, "sol")
    logger.info("equality %s", eq)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(eq, indent=1))
        raise SystemExit(
            f"P does not reproduce the production cache: {eq} -- the study stops"
        )
    out = run(world)
    pd.testing.assert_frame_equal(out["raw"]["P"], p_raw, check_exact=True)
    spec = next(s for s in specs() if s.id == "ne_sol")
    sc = score(out, spec)
    verdict = gate(sc["d"], sc["cmp"], eq["ok"])
    more = describe_more(out, sc)
    d = sc["d"]
    res = {
        "n_rows": int(sc["ok"].sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "equality": eq,
        "arms": {
            n: {
                k: a[k]
                for k in (
                    "crps",
                    "rmse",
                    "p_le",
                    "cover",
                    "cover_grid",
                    "width",
                    "pit_dev",
                )
            }
            for n, a in d.items()
        },
        "cmp": sc["cmp"],
        "verdict": verdict,
        "more": more,
        "importance": importance(world, out["fe"]),
        "live": live(member_values(world.raw)),
        "info": info,
    }
    out["ens"].to_parquet(OUT_DIR / "ens_features.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(jsonable(res), indent=1, default=float)
    )
    write_result(
        DOC, PREREG_SHA, render(res, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G87: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("fetch", "describe"), required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--until", default=str(FETCH_UNTIL.date()), help="last init date to fetch"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.stage == "fetch":
        fetch(args.workers, pd.Timestamp(args.until))
        return 0
    if not prereg_sha(DOC.read_text()).startswith(PREREG_SHA):
        raise SystemExit("the pre-registration text changed: refusing to run")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
