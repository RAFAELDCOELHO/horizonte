#!/usr/bin/env python
"""H76a: the ECMWF IFS ENS 100 m wind distribution as features of the NE wind (``ne_ens``).

Pre-registered in ``docs/results/ne_ifs_ens.md`` (section "Pré-registro", sha256
``3e2f42926eed...db458``, commit 65563bd, before any code); the readings the text left
to the code are in its "Desvio do pré-registro" section, committed before any number.
Development data only: the gate G76 decides whether the variant becomes a shadow, never
a promotion.

* features: for issue day D, the 00 UTC run of D (dynamical.org reconstruction), the
  100 m wind of each member ``sqrt(u^2 + v^2)`` at the dataset's 3-hourly leads 27..51 h,
  linearly interpolated in time member by member to the target hours of D+1 (leads
  27..50 h), then mean / p10 / p90 / sd (ddof 0) over the members, at the nearest grid
  point of Fortaleza, Mossoro and Caetite: 12 columns ``ens_{stat}_{site}``;
* arms: P = production NE wind (``operational_d1``: model b, GFS + IFS + ICON,
  ``walk_forward``, checked against ``operational_d1_preds_eol_b_mnwp``), E = P + the
  12 columns, Em = P + the 3 means, Ep = E with the 12 columns shuffled between issue
  days within each calendar month (seed 0); the production calibrator
  (``mondrian_median_aci``) and the [0, SIGA capacity of D] clip on all of them.

    PYTHONPATH=src:scripts python scripts/experiments/ne_ifs_ens.py --stage fetch
    PYTHONPATH=src:scripts python scripts/experiments/ne_ifs_ens.py --stage describe

``fetch`` needs the research-only extra (``requirements-experiments.txt``:
``dynamical-catalog``); nothing in ``src/`` or the daily pipeline imports it.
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
from night_blend import crps_block_skill
from operational_d1 import (
    CALIBRATOR,
    NWP_TRAIN_START,
    WARMUP_START,
    fit_month_model,
    make_calibrator,
    walk_forward,
)
from sol_twostage import equality, placebo_days, prereg_sha

from data.contracts import FORTALEZA_TZ
from data.locations import CAETITE, FORTALEZA, MOSSORO
from evaluation.probabilistic import crps_dense_per_obs, dense_walk_forward
from models.d1 import QUANTILES, block_bootstrap_skill
from models.forecasting import LeakageError

logger = logging.getLogger("ne_ifs_ens")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_ifs_ens.md"
RAW_DIR = ROOT / "data" / "raw" / "ifs_ens"
RUNS_DIR = RAW_DIR / "runs"
OUT_DIR = ROOT / "data" / "processed" / "ne_ifs_ens"
CACHE_P = ROOT / "data" / "processed" / "operational_d1_preds_eol_b_mnwp.parquet"
OM_DIR = ROOT / "data" / "nwp_ensembles"
DATASET = "ecmwf-ifs-ens-forecast-15-day-0-25-degree"
PREREG_SHA = "3e2f42926eed"
HEADER = "## Resultado"
DEVIATION = "## Desvio do pré-registro"

SITES = {loc.location_id: loc for loc in (FORTALEZA, MOSSORO, CAETITE)}
FETCH_LEADS_H = (24, 54)  # stored leads (inclusive); the features read 27..51 h
FETCH_FROM = pd.Timestamp("2024-04-01")
LEADS = np.arange(27, 52, 3)  # the grid leads the features read (27..51 h)
STATS = ("mean", "p10", "p90", "sd")
ENS_COLS = [f"ens_{st}_{s}" for s in SITES for st in STATS]
MEAN_COLS = [f"ens_mean_{s}" for s in SITES]
SD_COLS = [f"ens_sd_{s}" for s in SITES]

WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
ITEM6 = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-12"))
GAIN_MIN = 0.02
COVER = (0.77, 0.83)
PARITY_FROM = pd.Timestamp("2026-10-12")
PARITY_MAE = 0.5  # m/s
PARITY_CORR = 0.95
PARITY_DAYS = 7
KMH = 3.6  # Open-Meteo serves km/h
Q = [f"q{q}" for q in QUANTILES]
ARMS = ("P", "E", "Em", "Ep")
VS_P = ("E", "Em", "Ep")
ARM_COLS = {"E": ENS_COLS, "Em": MEAN_COLS, "Ep": ENS_COLS}


@dataclass
class World:
    """Everything the study reads. ``frame``: the production ne_eol D+1 frame (archive-gap
    rows dropped), ``feats`` its feature list; ``raw``: the stored ensemble (``init_time``
    naive UTC, ``site``, ``lead_h``, ``member``, ``u``, ``v``); ``capacity``: SIGA NE wind
    MW by issue day (the issue's clip)."""

    frame: pd.DataFrame
    feats: list[str]
    raw: pd.DataFrame
    capacity: pd.Series


# --------------------------------------------------------------------------- #
# Fetch (dynamical.org Icechunk, research-only dependency)
# --------------------------------------------------------------------------- #


def nearest_points(lat: np.ndarray, lon: np.ndarray) -> dict[str, dict[str, Any]]:
    """The nearest 0.25 deg grid point of each wind site, with its distance in km."""
    out: dict[str, dict[str, Any]] = {}
    for sid, loc in SITES.items():
        i = int(np.abs(lat - loc.latitude).argmin())
        j = int(np.abs(lon - loc.longitude).argmin())
        dlat = np.radians(lat[i] - loc.latitude)
        dlon = np.radians(lon[j] - loc.longitude)
        a = (
            np.sin(dlat / 2) ** 2
            + np.cos(np.radians(loc.latitude))
            * np.cos(np.radians(lat[i]))
            * np.sin(dlon / 2) ** 2
        )
        km = float(2 * 6371.0 * np.arcsin(np.sqrt(a)))
        out[sid] = {
            "i": i,
            "j": j,
            "grid_lat": float(lat[i]),
            "grid_lon": float(lon[j]),
            "km": round(km, 2),
        }
    return out


def _read_run(
    ds: Any, k: int, pts: dict[str, dict[str, Any]], leads: Any
) -> pd.DataFrame:
    """u and v at 100 m of every member at the three points, stored leads only."""
    ii = sorted({p["i"] for p in pts.values()})
    jj = sorted({p["j"] for p in pts.values()})
    sub = (
        ds[["wind_u_100m", "wind_v_100m"]]
        .isel(init_time=k, lead_time=leads, latitude=ii, longitude=jj)
        .load()
    )
    lead_h = (sub.lead_time.values / np.timedelta64(1, "h")).astype(int)
    members = sub.ensemble_member.values.astype(int)
    frames = []
    for sid, p in pts.items():
        u = sub.wind_u_100m.values[:, :, ii.index(p["i"]), jj.index(p["j"])]
        v = sub.wind_v_100m.values[:, :, ii.index(p["i"]), jj.index(p["j"])]
        frames.append(
            pd.DataFrame(
                {
                    "site": sid,
                    "lead_h": np.repeat(lead_h, len(members)),
                    "member": np.tile(members, len(lead_h)),
                    "u": u.ravel().astype("float32"),
                    "v": v.ravel().astype("float32"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def fetch(workers: int = 8, until: pd.Timestamp | None = None) -> None:
    """Download every 00 UTC run (one parquet per run, resumable, never re-read)."""
    import dynamical_catalog as dc
    import xarray as xr

    repo = dc.get_repository(DATASET)
    session = repo.readonly_session(branch="main")
    snapshot = str(session.snapshot_id)
    ds = xr.open_zarr(session.store, chunks=None, consolidated=False)
    pts = nearest_points(ds.latitude.values, ds.longitude.values)
    for sid, p in pts.items():
        logger.info(
            "point %s: grid (%.2f, %.2f), %.1f km",
            sid,
            p["grid_lat"],
            p["grid_lon"],
            p["km"],
        )
    lead_h = ds.lead_time.values / np.timedelta64(1, "h")
    leads = np.flatnonzero((lead_h >= FETCH_LEADS_H[0]) & (lead_h <= FETCH_LEADS_H[1]))
    inits = pd.DatetimeIndex(ds.init_time.values)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "listing.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "snapshot_id": snapshot,
                "listed_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "inits": [str(t.date()) for t in inits],
                "points": {
                    s: {k: v for k, v in p.items() if k not in ("i", "j")}
                    for s, p in pts.items()
                },
            },
            indent=1,
        )
    )
    todo = [
        (k, t)
        for k, t in enumerate(inits)
        if t >= FETCH_FROM
        and (until is None or t <= until)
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
            "snapshot_id": snapshot,
            "read_at": read_at,
            "points": {
                s: {k2: v for k2, v in p.items() if k2 not in ("i", "j")}
                for s, p in pts.items()
            },
        }
        tmp = RUNS_DIR / f".{t:%Y-%m-%d}.tmp"
        df.to_parquet(tmp, index=False)
        tmp.rename(RUNS_DIR / f"{t:%Y-%m-%d}.parquet")
        return f"{t.date()} nan={float(df['u'].isna().mean()):.3f}"

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, k, t) for k, t in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            msg = fut.result()
            if n % 10 == 0 or "FAILED" in msg or n == len(futs):
                el = time.time() - t0
                logger.info("%d/%d %s (%.1f s/run)", n, len(futs), msg, el / n)


def load_raw(runs_dir: Path = RUNS_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Every stored run, concatenated; plus the snapshot ids and read dates seen."""
    frames, snaps, reads = [], set(), set()
    for f in sorted(runs_dir.glob("*.parquet")):
        df = pd.read_parquet(f)
        snaps.add(df.attrs.get("snapshot_id"))
        reads.add(str(df.attrs.get("read_at", ""))[:10])
        df.attrs = {}
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    meta = {
        "files": len(frames),
        "snapshots": sorted(s for s in snaps if s),
        "read_dates": sorted(r for r in reads if r),
    }
    return raw, meta


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #


def member_speeds(raw: pd.DataFrame) -> dict[pd.Timestamp, np.ndarray]:
    """``{init: speed[site, lead, member]}``: ``sqrt(u^2 + v^2)`` of each member at the
    grid leads 27..51 h (``LEADS``), before any statistic; absent values stay NaN."""
    r = raw[raw["lead_h"].isin(LEADS) & raw["site"].isin(list(SITES))]
    speed = np.hypot(r["u"].to_numpy(float), r["v"].to_numpy(float))
    inits = pd.DatetimeIndex(sorted(r["init_time"].unique()))
    members = np.sort(r["member"].unique())
    idx = pd.MultiIndex.from_product(
        [inits, list(SITES), LEADS, members],
        names=["init_time", "site", "lead_h", "member"],
    )
    s = pd.Series(
        speed,
        index=pd.MultiIndex.from_arrays(
            [r["init_time"], r["site"], r["lead_h"], r["member"]], names=idx.names
        ),
    )
    arr = s.reindex(idx).to_numpy().reshape(len(inits), len(SITES), len(LEADS), -1)
    return {t: arr[i] for i, t in enumerate(inits)}


def run_for(day: pd.Timestamp) -> pd.Timestamp:
    """The run an issue day reads: the 00 UTC run of D (naive UTC)."""
    return pd.Timestamp(day).normalize()


def interpolate(arr: np.ndarray, lead: float) -> np.ndarray:
    """``arr[site, lead, member]`` at ``lead`` hours, linear in time member by member
    between the two neighbouring grid leads -> ``[site, member]``."""
    pos = (lead - LEADS[0]) / 3.0
    lo = int(np.floor(pos))
    frac = pos - lo
    if frac == 0.0:
        return arr[:, lo, :]
    return arr[:, lo, :] * (1.0 - frac) + arr[:, lo + 1, :] * frac


def member_stats(w: np.ndarray) -> np.ndarray:
    """``w[site, member]`` -> ``[site, stat]`` in ``STATS`` order."""
    return np.stack(
        [
            w.mean(axis=1),
            np.quantile(w, 0.1, axis=1),
            np.quantile(w, 0.9, axis=1),
            w.std(axis=1, ddof=0),
        ],
        axis=1,
    )


def ens_features(
    speeds: dict[pd.Timestamp, np.ndarray], keys: pd.DataFrame
) -> pd.DataFrame:
    """The 12 columns for every (``issue_date``, ``hour``) of ``keys`` (with its
    ``target_time``, tz-aware): the run of ``run_for(D)``, the target hour's lead from
    that run's init. An absent run leaves the row NaN; a run after 00 UTC of D or a lead
    outside 27..51 h raises."""
    k = keys[["issue_date", "hour", "target_time"]].reset_index(drop=True)
    out = np.full((len(k), len(ENS_COLS)), np.nan)
    tt = pd.DatetimeIndex(k["target_time"]).tz_convert("UTC").tz_localize(None)
    for day, rows in k.groupby("issue_date", sort=True).groups.items():
        init = run_for(pd.Timestamp(day))
        if init > pd.Timestamp(day).normalize():
            raise LeakageError(f"issue day {day:%Y-%m-%d} reads the run of {init}")
        arr = speeds.get(init)
        if arr is None:
            continue
        for i in rows:
            lead = (tt[i] - init) / pd.Timedelta(hours=1)
            if not LEADS[0] <= lead <= LEADS[-1]:
                raise LeakageError(f"lead {lead} h outside 27..51 h on {day:%Y-%m-%d}")
            out[i] = member_stats(interpolate(arr, lead)).ravel()
    res = pd.DataFrame(out, columns=ENS_COLS)
    res.insert(0, "issue_date", k["issue_date"].to_numpy())
    res.insert(1, "hour", k["hour"].to_numpy())
    return res


def attach(frame: pd.DataFrame, ens: pd.DataFrame) -> pd.DataFrame:
    """The frame with the 12 columns joined by (issue day, hour); index kept."""
    got = frame[["issue_date", "hour"]].merge(
        ens, on=["issue_date", "hour"], how="left"
    )
    out = frame.copy()
    out[ENS_COLS] = got[ENS_COLS].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def deliver(raw: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """Production post-processing: ``mondrian_median_aci`` over the arm's own residuals
    (dense 99-level aligned grid), then q50 / interval / grid clipped to
    [0, SIGA capacity of D]."""
    conf, dense, _ = dense_walk_forward(raw, make_calibrator(CALIBRATOR["eol"]))
    cap = raw["issue_date"].map(capacity).to_numpy(float)
    out = raw[["issue_date", "hour", "target_time", "y", *Q]].copy()
    out["q0.5"] = np.clip(raw["q0.5"].to_numpy(float), 0.0, cap)
    out["conf_lo"] = np.clip(conf["conf_lo"].to_numpy(float), 0.0, cap)
    out["conf_hi"] = np.clip(conf["conf_hi"].to_numpy(float), 0.0, cap)
    out.attrs["dense"] = np.clip(dense.to_numpy(float), 0.0, cap[:, None])
    return out


def run(world: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Raw and delivered arms, the feature frame and the last E fit."""
    ens = ens_features(member_speeds(world.raw), world.frame)
    fe = attach(world.frame, ens)
    frames = {"E": fe, "Em": fe}
    if "Ep" in arms:
        frames["Ep"] = placebo_days(fe, ENS_COLS)
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    for k in VS_P:
        if k in arms:
            raws[k] = walk_forward(
                frames[k], [*world.feats, *ARM_COLS[k]], NWP_TRAIN_START
            )
    return {
        "ens": ens,
        "fe": fe,
        "raw": raws,
        "arms": {k: deliver(r, world.capacity) for k, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    return {
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
        "crps": list(crps_block_skill(crps[a][s], crps[ref][s], days[s])),
    }


def evaluate(out: dict[str, Any], world: World) -> dict[str, Any]:
    arms = out["arms"]
    p = arms["P"]
    ok = (
        (p["issue_date"] >= WINDOW[0]) & (p["issue_date"] <= WINDOW[1])
    ).to_numpy() & p["y"].notna().to_numpy()
    for a in arms.values():
        assert a.index.equals(p.index)
        ok &= np.isfinite(a["q0.5"].to_numpy(float))
        ok &= np.isfinite(a.attrs["dense"]).all(axis=1)
    y = p["y"].to_numpy(float)[ok]
    days = p["issue_date"].to_numpy()[ok]
    q50 = {k: a["q0.5"].to_numpy(float)[ok] for k, a in arms.items()}
    crps = {k: crps_dense_per_obs(y, a.attrs["dense"][ok]) for k, a in arms.items()}
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(ok.sum()),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "vs_P": {k: _gains(y, days, q50, crps, k, "P") for k in VS_P},
        "E_Ep": _gains(y, days, q50, crps, "E", "Ep"),
        "Em_Ep": _gains(y, days, q50, crps, "Em", "Ep"),
    }
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            "days": int(len(np.unique(days[d.year == yr]))),
            **{k: _gains(y, days, q50, crps, k, "P", d.year == yr) for k in VS_P},
        }
        for yr in (2025, 2026)
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "hours": int(s6.sum()),
        **_gains(y, days, q50, crps, "E", "P", s6),
    }
    blk = p["hour"].to_numpy(int)[ok] // 6
    res["coverage"], res["below"], res["width"] = {}, {}, {}
    for k, a in arms.items():
        lo, hi = a["conf_lo"].to_numpy(float)[ok], a["conf_hi"].to_numpy(float)[ok]
        per = {
            "coverage": (y >= lo) & (y <= hi),
            "below": y <= q50[k],
            "width": hi - lo,
        }
        for name, v in per.items():
            res[name][k] = [float(v.mean())] + [
                float(v[blk == b].mean()) if (blk == b).any() else float("nan")
                for b in range(4)
            ]
    # by tercile of the forecast spread (mean ens_sd of the three sites over the day)
    fe = out["fe"].reindex(p.index)
    spread = fe.groupby("issue_date")[SD_COLS].mean().mean(axis=1)
    sp_days = spread.reindex(pd.DatetimeIndex(np.unique(days))).dropna()
    t1, t2 = np.quantile(sp_days.to_numpy(), [1 / 3, 2 / 3])
    sp = spread.reindex(d).to_numpy(float)
    res["by_spread"] = {"cuts": [float(t1), float(t2)]}
    for name, s in (
        ("baixa", sp <= t1),
        ("média", (sp > t1) & (sp <= t2)),
        ("alta", sp > t2),
        ("sem corrida", ~np.isfinite(sp)),
    ):
        if s.sum() > 0:
            res["by_spread"][name] = {
                "days": int(len(np.unique(days[s]))),
                **_gains(y, days, q50, crps, "E", "P", s),
            }
    # issue days without the run
    no_run = (
        out["fe"][ENS_COLS].isna().all(axis=1).groupby(out["fe"]["issue_date"]).all()
    )
    all_days = pd.DatetimeIndex(no_run.index)
    res["no_run"] = {
        "window": int(no_run[(all_days >= WINDOW[0]) & (all_days <= WINDOW[1])].sum()),
        "train_from_2024_04": int(
            no_run[
                (all_days >= pd.Timestamp("2024-04-01")) & (all_days < WINDOW[0])
            ].sum()
        ),
        "scored_hours_without": int((~np.isfinite(sp)).sum()),
        "partial_rows": int(
            (
                out["fe"][ENS_COLS].isna().any(axis=1)
                & ~out["fe"][ENS_COLS].isna().all(axis=1)
            ).sum()
        ),
        "days": [
            str(x.date())
            for x in no_run[no_run].index
            if x >= pd.Timestamp("2024-04-01")
        ],
    }
    res["importance"] = importance(world, out["fe"])
    return res


def importance(world: World, fe: pd.DataFrame) -> dict[str, Any]:
    """Gain share of the 12 columns in E's last monthly fit (the three quantile boosters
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


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    """G76 items 1-6 for E; items 1-5 for Em (the 'only the mean' rule)."""

    def items(arm: str) -> dict[str, bool]:
        g, by = res["vs_P"][arm], res["by_year"]
        plc = res["E_Ep"] if arm == "E" else res["Em_Ep"]
        lo, hi = COVER
        return {
            "1_crps": g["crps"][0] >= GAIN_MIN and g["crps"][1] > 0,
            "2_rmse": g["rmse"][0] >= 0,
            "3_years": all(by[k][arm]["crps"][0] > 0 for k in ("2025", "2026")),
            "4_placebo": plc["crps"][1] > 0,
            "5_cover": lo <= res["coverage"][arm][0] <= hi,
        }

    e = {**items("E"), "6_equality": bool(eq["ok"])}
    em = items("Em")
    holds = all(e.values())
    i6 = res["item6"]
    return {
        "items": e,
        "holds": holds,
        "em_items": em,
        "em_alone": (not holds) and all(em.values()),
        "family": holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0,
    }


# --------------------------------------------------------------------------- #
# Parity with the live source (Open-Meteo archive)
# --------------------------------------------------------------------------- #


def om_features(om_dir: Path = OM_DIR) -> pd.DataFrame:
    """The 12 columns from the Open-Meteo ``ecmwf_ifs025`` members archived as
    ``kind = "forecast"`` (km/h -> m/s), per issue day and target hour of D+1, with the
    run the archive used (``run_init``, naive UTC). ``stitched_history`` is never read."""
    rows = []
    for f in sorted(om_dir.glob("*.parquet")):
        d = pd.read_parquet(f)
        d = d[
            (d["kind"] == "forecast")
            & (d["model"] == "ecmwf_ifs025")
            & (d["variable"] == "wind_speed_100m")
            & d["location_id"].isin(list(SITES))
        ]
        if d.empty:
            continue
        day = pd.Timestamp(d["issue_date"].iloc[0])
        init = pd.Timestamp(d["run_init"].iloc[0]).tz_convert("UTC").tz_localize(None)
        local = pd.DatetimeIndex(d["target_time"]).tz_convert(FORTALEZA_TZ)
        d = d[(local.tz_localize(None).normalize() == day + pd.Timedelta(days=1))]
        hour = pd.DatetimeIndex(d["target_time"]).tz_convert(FORTALEZA_TZ).hour
        cube = (
            d.assign(hour=hour, value=d["value"].astype(float) / KMH)
            .pivot_table(
                index=["hour", "location_id"],
                columns="member",
                values="value",
                observed=True,
            )
            .sort_index()
        )
        for h in range(24):
            w = np.vstack([cube.loc[(h, s)].to_numpy(float) for s in SITES])
            rows.append([day, h, init, *member_stats(w).ravel().tolist(), w.shape[1]])
    return pd.DataFrame(
        rows, columns=["issue_date", "hour", "run_init", *ENS_COLS, "members"]
    )


def parity_keys(days: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """(issue day, hour, target_time) of the 24 target hours of D+1, UTC-3."""
    d = pd.DatetimeIndex(days).repeat(24)
    hour = np.tile(np.arange(24), len(days))
    tt = (d + pd.Timedelta(days=1) + pd.to_timedelta(hour, "h")).tz_localize(
        FORTALEZA_TZ
    )
    return pd.DataFrame({"issue_date": d, "hour": hour, "target_time": tt})


def parity(speeds: dict[pd.Timestamp, np.ndarray], om: pd.DataFrame) -> dict[str, Any]:
    """MAE and correlation per column between the two sources, on the issue days both
    have; the rule (``ens_mean_*`` MAE <= 0.5 m/s and r >= 0.95, >= 7 days) is read on
    the days the archive used the 00 UTC run of D. Days with another run are reported
    apart (descriptive, not the registered parity)."""
    if om.empty:
        return {"same": {"days": 0}, "other": {"days": 0}, "holds": False}
    days = sorted(om["issue_date"].unique())
    dyn = ens_features(speeds, parity_keys(days))
    m = om.merge(dyn, on=["issue_date", "hour"], suffixes=("_om", "_dyn"))
    m = m[m[[f"{c}_dyn" for c in ENS_COLS]].notna().all(axis=1)]
    same_run = m["run_init"] == m["issue_date"]

    def stats(sel: pd.Series) -> dict[str, Any]:
        g = m[sel]
        out: dict[str, Any] = {
            "days": int(g["issue_date"].nunique()),
            "dates": [
                str(pd.Timestamp(x).date()) for x in sorted(g["issue_date"].unique())
            ],
            "runs": sorted({str(x) for x in g["run_init"]}),
        }
        for c in ENS_COLS:
            a, b = g[f"{c}_om"].to_numpy(float), g[f"{c}_dyn"].to_numpy(float)
            out[c] = {
                "mae": float(np.mean(np.abs(a - b))) if len(g) else float("nan"),
                "bias": float(np.mean(a - b)) if len(g) else float("nan"),
                "corr": float(np.corrcoef(a, b)[0, 1]) if len(g) > 2 else float("nan"),
            }
        return out

    same, other = stats(same_run), stats(~same_run)
    holds = same["days"] >= PARITY_DAYS and all(
        same[c]["mae"] <= PARITY_MAE and same[c]["corr"] >= PARITY_CORR
        for c in MEAN_COLS
    )
    return {"same": same, "other": other, "holds": bool(holds)}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


def _blocks(v: Sequence[float], fmt: str = "{:.3f}") -> str:
    return fmt.format(v[0]) + "; " + " / ".join(fmt.format(x) for x in v[1:])


def _parity_lines(par: dict[str, Any]) -> list[str]:
    lines = []
    for key, label in (
        ("same", "mesma corrida (00 UTC de D)"),
        ("other", "outra corrida"),
    ):
        s = par[key]
        if not s.get("days"):
            lines.append(f"- {label}: nenhum dia de emissão em comum.")
            continue
        cols = "; ".join(
            f"`{c}` |Δ| {s[c]['mae']:.2f} m/s, viés {s[c]['bias']:+.2f}, r {s[c]['corr']:.3f}"
            for c in ENS_COLS
        )
        lines.append(
            f"- {label}: {s['days']} dia(s) ({', '.join(s['dates'])}; corrida(s) do arquivo {', '.join(s['runs'])} UTC). {cols}."
        )
    return lines


def render(
    res: dict, verdict: dict, eq: dict, par: dict, info: dict, today: str
) -> str:  # noqa: PLR0915
    it, em = verdict["items"], verdict["em_items"]
    g, by = res["vs_P"], res["by_year"]
    nr, imp = res["no_run"], res["importance"]
    lines = [
        HEADER,
        "",
        f"Gerado por `scripts/experiments/ne_ifs_ens.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira sombra "
        "(portão G76), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.",
        "",
        f"Insumos: o quadro de produção da eólica do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP "
        f"descartadas), o realizado de `data/raw/ons/ne_eol` (até {info['y_last']}), o IFS ENS da dynamical.org "
        f"(`{DATASET}`, snapshot(s) {', '.join(info['snapshots'])}, lido em {', '.join(info['read_dates'])}; "
        f"{info['runs']} corridas 00 UTC de {info['first_run']} a {info['last_run']}, prazos 24..54 h, "
        f"{info['members']} membros), pontos de grade {info['points']}, a capacidade SIGA do dia de emissão para o "
        "recorte e o calibrador `mondrian_median_aci` (aquecimento 2024-10..12, não pontuado). As leituras que o texto "
        'deixou ao código estão em "Desvio do pré-registro", gravado antes de qualquer número. Os testes de vazamento do '
        "pré-registro (`tests/experiments/test_ne_ifs_ens.py`: corrida certa, envenenamento com tolerância zero, controle "
        "vermelho permanente, membro a membro, modelos sem o mês pontuado e produção intacta) passaram, vistos vermelhos "
        "antes e verdes depois, antes deste número.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade (item 6):** P recalculado contra `operational_d1_preds_eol_b_mnwp.parquet` ({eq['first']}..{eq['last']}): "
        f"{eq['rows']} linhas, {eq['missing']} faltantes, maior |Δq50| = {eq['max_abs']:.2e} MW → "
        f"{'reproduz' if eq['ok'] else '**defeito**'}.",
        f"- **Dias sem corrida** (as 12 colunas NaN): {nr['window']} dias de emissão na janela, {nr['train_from_2024_04']} "
        f"no treino desde 2024-04-01 ({', '.join(nr['days']) or 'nenhum'}); horas pontuadas sem corrida: {nr['scored_hours_without']}; "
        f"linhas com só parte das colunas NaN: {nr['partial_rows']}. As linhas de 2024-03 ficam NaN (o dataset começa em 2024-04-01).",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias de emissão ({res['first_day']}..{res['last_day']}), "
        "as mesmas nos quatro braços (realizado, q50 e grade densa finitos em todos).",
        "",
        "### Portão G76",
        "",
        "Ganho = 1 − CRPS_braço / CRPS_P (CRPS completo, 99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_P do "
        "q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura, largura e P(y ≤ q50) do intervalo "
        "de 80 % calibrado e recortado.",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | CRPS 2025 | CRPS 2026 | cobertura 80 % | largura (MW) | P(y ≤ q50) |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| P | {res['crps']['P']:.1f} | {res['rmse']['P']:.1f} | — | — | — | — | {res['coverage']['P'][0]:.3f} | {res['width']['P'][0]:.0f} | {res['below']['P'][0]:.3f} |",
    ]
    for k in VS_P:
        lines.append(
            f"| {k} | {res['crps'][k]:.1f} | {res['rmse'][k]:.1f} | {_pct(g[k]['crps'])} | {_pct(g[k]['rmse'])} | "
            f"{_pct(by['2025'][k]['crps'])} | {_pct(by['2026'][k]['crps'])} | {res['coverage'][k][0]:.3f} | "
            f"{res['width'][k][0]:.0f} | {res['below'][k][0]:.3f} |"
        )
    lines += [
        "",
        f"E contra o placebo Ep: CRPS {_pct(res['E_Ep']['crps'])}, RMSE {_pct(res['E_Ep']['rmse'])}. "
        f"Em contra Ep: CRPS {_pct(res['Em_Ep']['crps'])}.",
        "",
        f"RMSE do q50 por ano, E contra P: 2025 {_pct(by['2025']['E']['rmse'])}, 2026 {_pct(by['2026']['E']['rmse'])} "
        f"({by['2025']['days']} e {by['2026']['days']} dias).",
        "",
        f"Itens de E: 1 (CRPS ≥ 2 % e IC > 0) {_yes(it['1_crps'])}; 2 (RMSE do q50 pontual ≥ 0) {_yes(it['2_rmse'])}; "
        f"3 (CRPS pontual > 0 em 2025 e em 2026) {_yes(it['3_years'])}; 4 (E sobre Ep com IC > 0) {_yes(it['4_placebo'])}; "
        f"5 (cobertura em 0,80 ± 0,03) {_yes(it['5_cover'])}; 6 (igualdade) {_yes(it['6_equality'])}.",
        "",
        f'Itens de Em (regra "só a média"): 1 {_yes(em["1_crps"])}; 2 {_yes(em["2_rmse"])}; 3 {_yes(em["3_years"])}; '
        f"4 (Em sobre Ep) {_yes(em['4_placebo'])}; 5 {_yes(em['5_cover'])}.",
        "",
        "**Resultado de G76:** "
        + (
            "**vale**: `ne_ens` pode ser declarada em `config/shadow.toml` (H76b), por commit à parte, se a fonte ao vivo "
            "cumprir a condição da H76b (paridade abaixo, ou a pontualidade da dynamical.org)."
            if verdict["holds"]
            else "**não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada, e o rótulo "
            'máximo é "candidata a sombra" não exercida.'
        )
        + (
            " O Em passaria sozinho nos itens 1 a 5: pelo pré-registro isso é outro nome e outro registro, não vale para E."
            if verdict["em_alone"]
            else ""
        ),
        "",
        f"<!-- G76 {json.dumps({'holds': verdict['holds'], 'items': verdict['items'], 'em_alone': verdict['em_alone'], 'family': verdict['family'], 'parity': par['holds']})} -->",
        "",
        "### Checagem do item 6 da política (família de Holm)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({res['item6']['days']} dias, {res['item6']['hours']} horas), E contra P: "
        f"CRPS {_pct(res['item6']['crps'])}, RMSE do q50 {_pct(res['item6']['rmse'])}. "
        + (
            "Os dois IC ficam acima de 0 e G76 vale: `ne_ens` entraria na família (m = 11 → 12)."
            if verdict["family"]
            else (
                "A entrada pede G76 e os dois IC > 0"
                + ("; G76 vale, mas " if verdict["holds"] else "; ")
                + "falta "
                + " e ".join(
                    n
                    for n, ok in (
                        ("G76", verdict["holds"]),
                        ("o IC do CRPS > 0", res["item6"]["crps"][1] > 0),
                        ("o IC do RMSE > 0", res["item6"]["rmse"][1] > 0),
                    )
                    if not ok
                )
                + ": `ne_ens` não entra na família de promoção (seria descritiva, `family = false`); m continua 11."
            )
        ),
        "",
        "### Paridade com a fonte ao vivo (descritiva; condição da H76b)",
        "",
        "As 12 colunas pelas duas fontes nos dias de emissão em que existem as duas: o arquivo `data/nwp_ensembles/` "
        "(`kind = forecast`, modelo `ecmwf_ifs025`, km/h → m/s; os arquivos `stitched_history` de 2026-10-12..15 não são "
        "previsões e não entram) e a dynamical.org, nos mesmos sítios e horas-alvo:",
        "",
        *_parity_lines(par),
        "",
        f"**Paridade:** {_yes(par['holds'])} (regra: `ens_mean_*` com |Δ| médio ≤ 0,5 m/s e r ≥ 0,95 em ≥ 7 dias de emissão "
        f"com a mesma corrida; há {par['same'].get('days', 0)})."
        + (
            ""
            if par["holds"]
            else " Pela H76b, sem paridade a fonte ao vivo só pode ser a dynamical.org, e só se ela publicar a corrida de "
            "D antes das 12:45 BRT em pelo menos 13 de 14 dias medidos antes do `start`; sem isso a H76b não existe. Esta "
            "medição não foi feita aqui."
        ),
        "",
        "### Descritivas (não decidem)",
        "",
        "Cobertura do intervalo de 80 %, largura média (MW) e P(y ≤ q50), total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):",
        "",
        "| braço | cobertura (total; blocos) | largura (total; blocos) | P(y ≤ q50) (total; blocos) |",
        "|---|---|---|---|",
    ]
    for k in ARMS:
        lines.append(
            f"| {k} | {_blocks(res['coverage'][k])} | {_blocks(res['width'][k], '{:.0f}')} | {_blocks(res['below'][k])} |"
        )
    lines += ["", "Ganhos por ano (CRPS; RMSE do q50), contra P:", ""]
    for k in VS_P:
        lines.append(
            f"- {k}: 2025 {_pct(by['2025'][k]['crps'])}; {_pct(by['2025'][k]['rmse'])} — "
            f"2026 {_pct(by['2026'][k]['crps'])}; {_pct(by['2026'][k]['rmse'])}."
        )
    bs = res["by_spread"]
    lines += [
        "",
        f"Ganho de E contra P por tercil da dispersão prevista (`ens_sd` médio dos três sítios no dia; cortes "
        f"{bs['cuts'][0]:.2f} e {bs['cuts'][1]:.2f} m/s):",
        "",
    ]
    for name, v in bs.items():
        if name == "cuts":
            continue
        lines.append(
            f"- {name} ({v['days']} dias): CRPS {_pct(v['crps'])}, RMSE {_pct(v['rmse'])}."
        )
    lines += [
        "",
        f"Importância (ganho, somado nos três quantis) no último ajuste de E (mês {imp['month']}, {imp['n']} colunas): "
        f"as 12 colunas somam {100 * imp['ens_total']:.1f} %; a melhor delas é a {imp['rank_of_best_ens']}ª; por coluna: "
        + ", ".join(f"`{c}` {100 * v:.1f} %" for c, v in imp["ens"].items())
        + "; as oito maiores: "
        + ", ".join(f"`{c}` {100 * v:.1f} %" for c, v in imp["top"])
        + ".",
        "",
        "Contra a referência forte R da H57: não há R da eólica do NE em cache (`data/processed/strong_baseline/` só tem as "
        "usinas), então esta descritiva fica sem número (o pré-registro a pede só se R estiver em cache).",
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    """Replace the "## Resultado" section; the pre-registration (sha checked first) and
    the "## Desvio do pré-registro" section after it stay as they are."""
    doc = DOC.read_text()
    if not prereg_sha(doc).startswith(PREREG_SHA):
        raise SystemExit("the pre-registration text changed: refusing to write")
    start = doc.index("\n" + HEADER) + 1
    tail = doc[doc.index(DEVIATION) :] if DEVIATION in doc else ""
    DOC.write_text(
        doc[:start] + text.rstrip("\n") + "\n" + ("\n" + tail if tail else "")
    )


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def real_world() -> tuple[World, dict[str, Any]]:
    from operational_d1 import (
        _multi_frames,
        load_generation,
        nwp_extra_models,
        stage_nwp,
        stage_nwp_extra,
    )

    from data.config import Settings
    from data.sources.aneel_siga import SIGA_CACHE, ne_capacity_mw

    settings = Settings()
    nwp = stage_nwp(settings)
    models = nwp_extra_models("ne", "eol")
    extra = stage_nwp_extra(settings, sorted(models))
    frame, feats = _multi_frames(settings, "eol", nwp, extra, models)
    y = load_generation(settings, "eol")
    raw, meta = load_raw()
    snapshot = pd.read_parquet(SIGA_CACHE)["snapshot"].iloc[0]
    days = pd.DatetimeIndex(
        frame.loc[frame["issue_date"] >= WARMUP_START, "issue_date"].unique()
    )
    capacity = pd.Series(
        [ne_capacity_mw(d, today=snapshot)["EOL"] for d in days], index=days
    )
    listing = json.loads((RAW_DIR / "listing.json").read_text())
    inits = pd.DatetimeIndex(sorted(raw["init_time"].unique()))
    info = {
        "y_last": str(y.index.max()),
        **meta,
        "runs": len(inits),
        "first_run": str(inits.min().date()),
        "last_run": str(inits.max().date()),
        "members": int(raw["member"].nunique()),
        "points": "; ".join(
            f"{s} ({p['grid_lat']:.2f}, {p['grid_lon']:.2f}; {p['km']:.1f} km)"
            for s, p in listing["points"].items()
        ),
        "listed": len(listing["inits"]),
    }
    return World(frame=frame, feats=list(feats), raw=raw, capacity=capacity), info


def describe() -> int:
    world, info = real_world()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_raw = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    eq = equality(p_raw, pd.read_parquet(CACHE_P))
    logger.info("equality %s", eq)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(eq, indent=1))
        raise SystemExit(
            f"P does not reproduce the production cache: {eq} -- the study stops"
        )
    out = run(world)
    pd.testing.assert_frame_equal(out["raw"]["P"], p_raw, check_exact=True)
    res = evaluate(out, world)
    verdict = gate(res, eq)
    par = parity(member_speeds(world.raw), om_features())
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    out["ens"].to_parquet(OUT_DIR / "ens_features.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            {
                "results": res,
                "equality": eq,
                "verdict": verdict,
                "parity": par,
                "info": info,
            },
            indent=1,
            default=float,
        )
    )
    write_result(
        render(
            res,
            verdict,
            eq,
            par,
            info,
            pd.Timestamp.now("UTC-03:00").date().isoformat(),
        )
    )
    logger.info("G76: %s; parity %s", verdict, par["holds"])
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("fetch", "describe"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--until", default=None, help="last init date to fetch")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.stage == "fetch":
        fetch(args.workers, pd.Timestamp(args.until) if args.until else None)
        return 0
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
