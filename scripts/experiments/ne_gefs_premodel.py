#!/usr/bin/env python
"""H105a: a frozen pre-model on the long NOAA GEFS history as stacked columns of the NE D+1.

Pre-registered in ``docs/results/ne_gefs_premodel.md`` (section "Pré-registro", commit
39959eb, before any code). Development data only: the gate G105 decides whether G
becomes a candidate shadow in a series, never a promotion.

* ``--stage fetch``: every 00 UTC run of ``noaa-gefs-forecast-35-day`` (dynamical.org
  Icechunk) from 2021-01-01, leads 27..51 h, the 31 members, u/v at 100 m and the
  downward short wave at the four grid points, one parquet per run into
  ``data/raw/gefs/runs/`` (resumable); the Open-Meteo hosts are refused.
* ``--stage describe``: per series (``ne_eol``, ``ne_sol``) the GEFS columns (member
  mean), the pre-model fitted once on the ONS of 2021-01..2023-12, the arms P
  (production, bit for bit against the cache), G = P + the three pre-model columns,
  Gp (the columns of a donor day of the same month) and G0 (the pre-model alone); gate
  G105 (Holm m = 2), the descriptives and the standard metrics against the ONS. No
  network.

    PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python \\
        scripts/experiments/ne_gefs_premodel.py --stage fetch
    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 .venv/bin/python scripts/experiments/ne_gefs_premodel.py --stage describe

Nothing in ``src/`` changes.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import subprocess
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.locations import CAETITE, FORTALEZA, JUAZEIRO, MOSSORO, PETROLINA
from models.forecasting import LeakageError

logger = logging.getLogger("ne_gefs_premodel")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_gefs_premodel.md"
RAW_DIR = ROOT / "data" / "raw" / "gefs"
RUNS_DIR = RAW_DIR / "runs"
OUT_DIR = ROOT / "data" / "processed" / "ne_gefs_premodel"
DATASET = "noaa-gefs-forecast-35-day"
PREREG_SHA = "a55c1dfce279"
VARS = {
    "u": "wind_u_100m",
    "v": "wind_v_100m",
    "sw": "downward_short_wave_radiation_flux_surface",
}
POINTS: dict[str, tuple[Any, ...]] = {
    "fortaleza": (FORTALEZA,),
    "mossoro": (MOSSORO,),
    "caetite": (CAETITE,),
    "juazeiro": (JUAZEIRO, PETROLINA),  # one 0.25 deg point for both sites
}
WIND_SITES = ("fortaleza", "mossoro", "caetite")  # TECH_SITES["eol"], ne_ifs_ens.SITES
SOL_POINTS = ("juazeiro", "caetite")  # TECH_SITES["sol"] as H87's points
FETCH_FROM = pd.Timestamp("2021-01-01")
FETCH_LEADS_H = (27, 51)
LEADS = np.arange(27, 52, 3)  # stored grid leads
BLOCKS = np.arange(30, 52, 3)  # block-end leads of the short wave
MIN_MEMBERS = 16  # of 31
WS_COLS = [f"gefs_ws_{s}" for s in WIND_SITES]
SW_COLS = [f"gefs_sw_{p}" for p in SOL_POINTS]
GEFS_COLS = {"eol": WS_COLS, "sol": SW_COLS}
PRE_FEATS = {
    "eol": ["hour", "doy_sin", "doy_cos", *WS_COLS],
    "sol": ["hour", "clearsky_ghi", "doy_sin", "doy_cos", *SW_COLS],
}
PRE_COLS = ["gefs_pre_q10", "gefs_pre_q50", "gefs_pre_q90"]
TRAIN_FIRST_ISSUE = pd.Timestamp("2021-01-01")
TRAIN_LAST_TARGET = pd.Timestamp("2023-12-31 23:00", tz=FORTALEZA_TZ)
OPEN_METEO = "open-meteo"


# --------------------------------------------------------------------------- #
# Network guards
# --------------------------------------------------------------------------- #


def refuse_open_meteo() -> None:
    """Any Python lookup of an Open-Meteo host raises (the Icechunk reads are Rust)."""
    real_gai = socket.getaddrinfo

    def gai(host: Any, *a: Any, **k: Any) -> Any:
        if isinstance(host, (str, bytes)) and OPEN_METEO in str(host):
            raise RuntimeError(f"ne_gefs_premodel: host {host!r} refused (Open-Meteo)")
        return real_gai(host, *a, **k)

    socket.getaddrinfo = gai  # type: ignore[assignment]


def guard(stage: str) -> None:
    """``fetch``: the Open-Meteo hosts refused; every other stage: no connection."""
    if stage in ("fetch", "volume"):
        refuse_open_meteo()
    else:
        import standard_metrics as sm

        sm._forbid_network()


# --------------------------------------------------------------------------- #
# Fetch (dynamical.org Icechunk, research-only dependency)
# --------------------------------------------------------------------------- #


def nearest_points(lat: np.ndarray, lon: np.ndarray) -> dict[str, dict[str, Any]]:
    """The nearest 0.25 deg grid point of each point (mean of its sites), with the
    distance in km to the point's centre."""
    out: dict[str, dict[str, Any]] = {}
    for name, locs in POINTS.items():
        la = float(np.mean([x.latitude for x in locs]))
        lo = float(np.mean([x.longitude for x in locs]))
        i, j = int(np.abs(lat - la).argmin()), int(np.abs(lon - lo).argmin())
        dlat, dlon = np.radians(lat[i] - la), np.radians(lon[j] - lo)
        a = (
            np.sin(dlat / 2) ** 2
            + np.cos(np.radians(la))
            * np.cos(np.radians(lat[i]))
            * np.sin(dlon / 2) ** 2
        )
        out[name] = {
            "i": i,
            "j": j,
            "grid_lat": float(lat[i]),
            "grid_lon": float(lon[j]),
            "km": round(float(2 * 6371.0 * np.arcsin(np.sqrt(a))), 2),
        }
    return out


def _read_run(
    ds: Any, k: int, pts: dict[str, dict[str, Any]], leads: Any
) -> pd.DataFrame:
    """u, v (100 m) and the short wave of every member at the points, stored leads."""
    import xarray as xr

    names = list(pts)
    sub = (
        ds[list(VARS.values())]
        .isel(
            init_time=k,
            lead_time=leads,
            latitude=xr.DataArray([pts[n]["i"] for n in names], dims="point"),
            longitude=xr.DataArray([pts[n]["j"] for n in names], dims="point"),
        )
        .transpose("point", "lead_time", "ensemble_member")
        .load()
    )
    lead_h = (sub.lead_time.values / np.timedelta64(1, "h")).astype(int)
    members = sub.ensemble_member.values.astype(int)
    n_l, n_m = len(lead_h), len(members)
    out = {
        "site": np.repeat(names, n_l * n_m),
        "lead_h": np.tile(np.repeat(lead_h, n_m), len(names)),
        "member": np.tile(members, len(names) * n_l),
    }
    for col, var in VARS.items():
        out[col] = sub[var].values.ravel().astype("float32")
    return pd.DataFrame(out)


def fetch(workers: int = 8) -> dict[str, Any]:
    """Download every 00 UTC run from 2021-01-01 (one parquet per run, resumable);
    the session's wall time, runs and bytes (system-wide counter) go to a log."""
    import dynamical_catalog as dc
    import psutil
    import xarray as xr

    t0, net0 = time.time(), psutil.net_io_counters().bytes_recv
    repo = dc.get_repository(DATASET)
    session = repo.readonly_session(branch="main")
    snapshot = str(session.snapshot_id)
    ds = xr.open_zarr(session.store, chunks=None, consolidated=False)
    pts = nearest_points(ds.latitude.values, ds.longitude.values)
    lead_h = ds.lead_time.values / np.timedelta64(1, "h")
    leads = np.flatnonzero((lead_h >= FETCH_LEADS_H[0]) & (lead_h <= FETCH_LEADS_H[1]))
    if not np.array_equal(lead_h[leads], LEADS):
        raise RuntimeError(f"unexpected leads {lead_h[leads]}")
    inits = pd.DatetimeIndex(ds.init_time.values)
    if (inits.hour != 0).any():
        raise RuntimeError("a run that is not 00 UTC is listed")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    points = {
        s: {k: v for k, v in p.items() if k not in ("i", "j")} for s, p in pts.items()
    }
    (RAW_DIR / "listing.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "dataset_version": ds.attrs.get("dataset_version"),
                "snapshot_id": snapshot,
                "listed_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "n_inits": len(inits),
                "first_init": str(inits.min().date()),
                "last_init": str(inits.max().date()),
                "variables": VARS,
                "attrs": {c: dict(ds[v].attrs) for c, v in VARS.items()},
                "points": points,
            },
            indent=1,
            default=str,
        )
    )
    todo = [
        (k, t)
        for k, t in enumerate(inits)
        if t >= FETCH_FROM and not (RUNS_DIR / f"{t:%Y-%m-%d}.parquet").exists()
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
            "points": points,
        }
        tmp = RUNS_DIR / f".{t:%Y-%m-%d}.tmp"
        df.to_parquet(tmp, index=False)
        tmp.rename(RUNS_DIR / f"{t:%Y-%m-%d}.parquet")
        return f"{t.date()} nan_u={float(df['u'].isna().mean()):.3f} nan_sw={float(df['sw'].isna().mean()):.3f}"

    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, k, t) for k, t in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            msg = fut.result()
            failed += "FAILED" in msg
            if n % 50 == 0 or "FAILED" in msg or n == len(futs):
                logger.info(
                    "%d/%d %s (%.2f s/run)", n, len(futs), msg, (time.time() - t0) / n
                )
    entry = {
        "snapshot_id": snapshot,
        "started_utc": pd.Timestamp(t0, unit="s", tz="UTC").isoformat(),
        "wall_s": round(time.time() - t0, 1),
        "runs_fetched": len(todo) - failed,
        "runs_failed": failed,
        "bytes_recv_system": int(psutil.net_io_counters().bytes_recv - net0),
        "workers": workers,
    }
    log_path = RAW_DIR / "fetch_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    log.append(entry)
    log_path.write_text(json.dumps(log, indent=1))
    logger.info("fetch: %s", entry)
    return entry


def netstat_in() -> int:
    """Bytes received by the link-level ``en*`` / ``utun*`` interfaces (``netstat -ib``,
    64-bit; the ``psutil`` counter of macOS wraps at 4 GiB)."""
    out = subprocess.run(["netstat", "-ib"], capture_output=True, text=True, check=True)
    lines = out.stdout.splitlines()
    k = lines[0].split().index("Ibytes")
    seen, total = set(), 0
    for ln in lines[1:]:
        f = ln.split()
        if "<Link#" in ln and f[0].startswith(("en", "utun")) and f[0] not in seen:
            seen.add(f[0])
            total += int(f[k - 1] if len(f) < len(lines[0].split()) else f[k])
    return total


def volume(n_runs: int = 20, idle_s: float = 20.0) -> dict[str, Any]:
    """Bytes per run: re-read ``n_runs`` spread runs in series and diff ``netstat_in``,
    minus the idle rate measured just before (other traffic of the machine)."""
    import dynamical_catalog as dc
    import xarray as xr

    session = dc.get_repository(DATASET).readonly_session(branch="main")
    ds = xr.open_zarr(session.store, chunks=None, consolidated=False)
    pts = nearest_points(ds.latitude.values, ds.longitude.values)
    lead_h = ds.lead_time.values / np.timedelta64(1, "h")
    leads = np.flatnonzero((lead_h >= FETCH_LEADS_H[0]) & (lead_h <= FETCH_LEADS_H[1]))
    a0 = netstat_in()
    time.sleep(idle_s)
    a1 = netstat_in()
    ks = np.linspace(100, len(ds.init_time) - 1, n_runs).astype(int)
    t = time.time()
    for k in ks:
        _read_run(ds, int(k), pts, leads)
    wall = time.time() - t
    a2 = netstat_in()
    idle_rate = (a1 - a0) / idle_s
    per_run = ((a2 - a1) - idle_rate * wall) / n_runs
    out = {
        "measured_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "snapshot_id": str(session.snapshot_id),
        "runs": n_runs,
        "wall_s": round(wall, 1),
        "idle_bytes_per_s": idle_rate,
        "bytes_per_run": per_run,
    }
    (RAW_DIR / "volume.json").write_text(json.dumps(out, indent=1))
    logger.info("volume: %s", out)
    return out


# --------------------------------------------------------------------------- #
# GEFS columns (pure; tested)
# --------------------------------------------------------------------------- #


def member_array(
    raw: pd.DataFrame, col: str, sites: Sequence[str]
) -> dict[pd.Timestamp, np.ndarray]:
    """``{init: col[site, lead, member]}`` at the stored leads 27..51 h; absent values
    stay NaN (the layout of ``ne_ifs_ens.member_speeds``)."""
    r = raw[raw["lead_h"].isin(LEADS) & raw["site"].isin(list(sites))]
    inits = pd.DatetimeIndex(sorted(r["init_time"].unique()))
    members = np.sort(r["member"].unique())
    idx = pd.MultiIndex.from_product(
        [inits, list(sites), LEADS, members],
        names=["init_time", "site", "lead_h", "member"],
    )
    s = pd.Series(
        r[col].to_numpy(float),
        index=pd.MultiIndex.from_arrays(
            [r["init_time"], r["site"], r["lead_h"], r["member"]], names=idx.names
        ),
    )
    arr = s.reindex(idx).to_numpy().reshape(len(inits), len(sites), len(LEADS), -1)
    return {t: arr[i] for i, t in enumerate(inits)}


def sw_blocks(v: np.ndarray) -> np.ndarray:
    """``v[..., lead 27..51, member]`` as stored (the mean of the last 6 h at 00/06/12/18
    UTC, of the last 3 h at 03/09/15/21 UTC; 00 UTC runs) -> the 3 h block means
    ``[..., block end 30..51, member]``, clipped at 0."""
    out = []
    for b in BLOCKS:
        i = int((b - LEADS[0]) // 3)
        x = v[..., i, :]
        if b % 6 == 0:
            x = 2.0 * x - v[..., i - 1, :]
        out.append(np.clip(x, 0.0, None))
    return np.stack(out, axis=-2)


def member_mean(w: np.ndarray) -> np.ndarray:
    """Mean over the last axis (members) of the finite members; NaN with fewer than 16."""
    n = np.isfinite(w).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nansum(w, axis=-1) / n
    return np.where(n >= MIN_MEMBERS, m, np.nan)


def gefs_features(raw: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """The five GEFS columns (member mean) for every row of ``keys`` (``issue_date``,
    ``hour``, ``target_time`` tz-aware), positionally: the 00 UTC run of D only, the
    wind interpolated in time member by member, the short wave of the 3 h block of the
    target hour. An absent run leaves the row NaN; a later run or a lead outside 27..50 h
    raises."""
    from ne_ifs_ens import interpolate, member_speeds, run_for
    from ne_solar_ens import block_lead_arr

    k = keys[["issue_date", "hour", "target_time"]].reset_index(drop=True)
    tt = pd.DatetimeIndex(k["target_time"]).tz_convert("UTC").tz_localize(None)
    days = pd.DatetimeIndex(k["issue_date"])
    run_of = {d: run_for(d) for d in days.unique()}
    if any(r > d.normalize() for d, r in run_of.items()):
        raise LeakageError("H105: an issue day reads a run after 00 UTC of D")
    init = pd.DatetimeIndex(days.map(run_of))
    lead = np.asarray((tt - init) / pd.Timedelta(hours=1), float)
    if np.any((lead < 27) | (lead > 50)) or np.any(lead != np.round(lead)):
        raise LeakageError("H105: a target hour outside leads 27..50 h")
    speeds = member_speeds(raw)
    blocks = {t: sw_blocks(a) for t, a in member_array(raw, "sw", SOL_POINTS).items()}
    pos = (block_lead_arr(lead.astype(int)) - BLOCKS[0]) // 3
    ws = np.full((len(k), len(WS_COLS)), np.nan)
    sw = np.full((len(k), len(SW_COLS)), np.nan)
    for t, rows in (
        pd.Series(np.arange(len(k))).groupby(np.asarray(init)).groups.items()
    ):
        rows = np.asarray(rows)
        a = speeds.get(pd.Timestamp(t))
        if a is not None:
            for i in rows:
                ws[i] = member_mean(interpolate(a, lead[i]))
        b = blocks.get(pd.Timestamp(t))
        if b is not None:
            sw[rows] = member_mean(b[:, pos[rows], :]).T
    out = pd.DataFrame(np.column_stack([ws, sw]), columns=[*WS_COLS, *SW_COLS])
    out.insert(0, "issue_date", k["issue_date"].to_numpy())
    out.insert(1, "hour", k["hour"].to_numpy())
    return out


# --------------------------------------------------------------------------- #
# The pre-model (fitted once on 2021-01..2023-12, frozen)
# --------------------------------------------------------------------------- #


def premodel_rows(frame: pd.DataFrame, tech: str) -> pd.DataFrame:
    """Training rows: issues from 2021-01-01, targets up to 2023-12-31 23:00 BRT, y
    finite, scale > 0 and every GEFS column of the pre-model finite."""
    ok = (
        (frame["issue_date"] >= TRAIN_FIRST_ISSUE)
        & (frame["target_time"] <= TRAIN_LAST_TARGET)
        & frame["y"].notna()
        & (frame["scale"] > 0)
        & frame[GEFS_COLS[tech]].notna().all(axis=1)
    )
    return frame[ok]


def fit_premodel(frame: pd.DataFrame, tech: str) -> Any:
    from models.d1 import D1QuantileModel

    return D1QuantileModel(PRE_FEATS[tech]).fit(premodel_rows(frame, tech))


def pre_columns(model: Any, frame: pd.DataFrame, tech: str) -> pd.DataFrame:
    """``gefs_pre_q10/q50/q90``: the pre-model's sorted quantiles over ``scale`` (the
    unit of the production target); NaN where a GEFS column or the scale is missing."""
    out = pd.DataFrame(np.nan, index=frame.index, columns=PRE_COLS)
    ok = frame[GEFS_COLS[tech]].notna().all(axis=1) & (frame["scale"] > 0)
    if ok.any():
        mw = model.predict(frame[ok]).to_numpy(float)
        out.loc[ok, PRE_COLS] = mw / frame.loc[ok, "scale"].to_numpy(float)[:, None]
    return out


def with_columns(frame: pd.DataFrame, cols: pd.DataFrame) -> pd.DataFrame:
    """A copy of ``frame`` with ``cols`` (same index) set."""
    out = frame.copy()
    out[list(cols.columns)] = cols.loc[frame.index].to_numpy(float)
    return out


def placebo(fs: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Gp: the three columns of a donor issue day of the same month (H90's rule)."""
    from sol_twostage import placebo_days

    return placebo_days(fs, PRE_COLS, seed)


def g0_raw(raw_p: pd.DataFrame, fs: pd.DataFrame) -> pd.DataFrame:
    """G0: P's rows with the pre-model's own quantiles (x scale) as the raw quantiles."""
    from ne_solar_kt import Q

    out = raw_p.copy()
    out[Q] = (
        fs.loc[out.index, PRE_COLS].to_numpy(float)
        * out["scale"].to_numpy(float)[:, None]
    )
    return out


# --------------------------------------------------------------------------- #
# The arms (real data)
# --------------------------------------------------------------------------- #

ARMS = ("P", "G", "Gp", "G0")
PAIRS = {
    "G vs P": ("G", "P"),
    "G vs Gp": ("G", "Gp"),
    "Gp vs P": ("Gp", "P"),
    "G0 vs P": ("G0", "P"),
}
COVER = (0.78, 0.82)  # 0.80 +- 0.02
PIT_SLACK = 0.01
SERIES = {"eol": "ne_eol", "sol": "ne_sol"}


def provenance() -> dict[str, Any]:
    import lightgbm

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    script = str(Path(__file__).resolve().relative_to(ROOT))
    return {
        "git_head": git("rev-parse", "HEAD"),
        "script_dirty": bool(git("status", "--porcelain", "--", script)),
        "lightgbm": lightgbm.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def standard(rows: pd.DataFrame, q50: dict[str, np.ndarray], tech: str) -> dict:
    """NMAE / NRMSE % of the SIGA capacity at the time, the arms and the ONS on the
    scored rows (``standard_metrics``), all, with cut and without cut."""
    import standard_metrics as sm

    ons, cut, info = sm.ne_ons(tech)
    tt = pd.DatetimeIndex(rows["target_time"])
    df = pd.DataFrame(
        {
            "day": rows["issue_date"].to_numpy(),
            "y": rows["y"].to_numpy(float),
            "cap": sm.siga_capacity(rows["target_time"], tech),
            **q50,
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*ARMS, "prev", "prog"]
    pairs = [("G", "P"), ("G", "prog"), ("P", "prog"), ("Gp", "P"), ("G0", "P")]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, np.nan, pairs=pairs)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, np.nan, pairs=pairs)
    out["horas"] = {
        k: int((df["cut_state"] == k).sum()) for k in ("com", "sem", "desconhecido")
    }
    return out


def importance(fs: pd.DataFrame, feats: list[str]) -> dict[str, Any]:
    """Gain share of the three columns in G's last monthly fit (the three quantiles)."""
    from operational_d1 import NWP_TRAIN_START

    from data.operational import obs_cutoff
    from models.d1 import D1QuantileModel

    last = fs["issue_date"].max().to_period("M").to_timestamp()
    train = fs[
        (fs["issue_date"] >= NWP_TRAIN_START) & (fs["target_time"] <= obs_cutoff(last))
    ]
    model = D1QuantileModel(feats).fit(train)
    gain = np.zeros(len(feats))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    return {
        "month": str(last.date()),
        "n": len(feats),
        "share": {c: share[c] for c in PRE_COLS},
        "rank": {c: 1 + ranked.index(c) for c in PRE_COLS},
        "top": [(c, share[c]) for c in ranked[:8]],
        "train_rows": len(train),
        "nan_train": {c: int(train[c].isna().sum()) for c in PRE_COLS},
    }


def run_series(tech: str, raw: pd.DataFrame) -> dict[str, Any]:  # noqa: PLR0915
    import ne_solar_kt as kt
    from eval_report import specs
    from pit_recal import describe_arm, scored_rows
    from recency_weights import deliver_ne, equality_ne, ne_world

    world = ne_world(tech)
    frame, feats = world["frame"], world["feats"]
    snapshot = frame.copy()
    g = gefs_features(raw, frame)
    fg = with_columns(frame, g[GEFS_COLS[tech]].set_axis(frame.index))
    train = premodel_rows(fg, tech)
    pre = fit_premodel(fg, tech)
    cols = pre_columns(pre, fg, tech)
    fs = with_columns(frame, cols)
    fsp = placebo(fs)
    feats_g = [*feats, *PRE_COLS]
    load = {"start": os.getloadavg()}
    logger.info("%s: arm P", tech)
    raws = {"P": kt.walk_forward_arm(frame, feats)}
    logger.info("%s: arm G", tech)
    raws["G"] = kt.walk_forward_arm(fs, feats_g)
    logger.info("%s: arm Gp", tech)
    raws["Gp"] = kt.walk_forward_arm(fsp, feats_g)
    raws["G0"] = g0_raw(raws["P"], fs)
    load["end"] = os.getloadavg()
    if not frame.equals(snapshot):
        raise RuntimeError("the production frame changed during the study")
    keys = raws["P"][["issue_date", "hour"]].to_numpy()
    for k, r in raws.items():
        assert (r[["issue_date", "hour"]].to_numpy() == keys).all(), k
        assert r["y"].equals(raws["P"]["y"]), k
    test_nan = int(raws["G0"][kt.Q].isna().any(axis=1).sum())
    if test_nan:
        raise RuntimeError(
            f"{tech}: {test_nan} walk-forward rows without the pre-model columns"
        )
    delivered = {k: deliver_ne(raws[k], world["capacity"], tech) for k in ARMS}
    spec = next(s for s in specs() if s.id == SERIES[tech])
    rows = delivered["P"][["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    w = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    ok = scored_rows(w, grids)
    d = {k: describe_arm(k, w, grids[k], ok) for k in ARMS}
    cmp = {k: kt.compare(d[a], d[b]) for k, (a, b) in PAIRS.items()}
    window = fs[
        (fs["issue_date"] >= pd.Timestamp("2025-01-01"))
        & (fs["issue_date"] <= pd.Timestamp("2026-10-12"))
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, r in raws.items():
        r[["issue_date", "hour", *kt.Q]].to_parquet(OUT_DIR / f"raw_{tech}_{k}.parquet")
    fs[["issue_date", "hour", *PRE_COLS]].to_parquet(OUT_DIR / f"pre_{tech}.parquet")
    return {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "n_feats": len(feats),
        "equality": equality_ne(raws["P"], tech),
        "arms": {
            n: {
                k: v
                for k, v in a.items()
                if k
                in ("crps", "rmse", "p_le", "cover", "cover_grid", "width", "pit_dev")
            }
            for n, a in d.items()
        },
        "cmp": cmp,
        "premodel": {
            "feats": PRE_FEATS[tech],
            "train_rows": len(train),
            "train_days": int(train["issue_date"].nunique()),
            "train_first_target": str(train["target_time"].min()),
            "train_last_target": str(train["target_time"].max()),
            "gefs_nan_2021_2023": float(
                fg.loc[
                    (fg["issue_date"] >= TRAIN_FIRST_ISSUE)
                    & (fg["target_time"] <= TRAIN_LAST_TARGET),
                    GEFS_COLS[tech],
                ]
                .isna()
                .any(axis=1)
                .mean()
            ),
        },
        "nan_window": {c: float(window[c].isna().mean()) for c in PRE_COLS},
        "importance": importance(fs, feats_g),
        "load": load,
        "standard": standard(rows[ok], {k: d[k]["q50"] for k in ARMS}, tech),
    }


def gate(res: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """G105 per series; item 1 by Holm (m = 2): the 97.5 % CI, or the 95 % CI when the
    other series holds at 97.5 %. ``family``: it holds and G beats P in the 2026 cut
    with CI > 0 in CRPS and RMSE."""
    lo975 = {t: bool(r["cmp"]["G vs P"]["crps_2"][1] > 0) for t, r in res.items()}
    lo95 = {t: bool(r["cmp"]["G vs P"]["crps_1"][1] > 0) for t, r in res.items()}
    cells = {}
    for t, r in res.items():
        c, a = r["cmp"]["G vs P"], r["arms"]
        others = [o for o in res if o != t]
        items = {
            "1_vs_P": lo975[t] or (lo95[t] and any(lo975[o] for o in others)),
            "2_placebo": bool(r["cmp"]["G vs Gp"]["crps_1"][1] > 0),
            "3_item6": bool(c["crps95_2026"][0] >= 0),
            "4_rmse": bool(c["rmse"][0] >= 0),
            "5_calib": bool(
                COVER[0] <= a["G"]["cover"] <= COVER[1]
                and a["G"]["pit_dev"] <= a["P"]["pit_dev"] + PIT_SLACK
            ),
            "6_equality": bool(r["equality"]["ok"]),
        }
        holds = all(items.values())
        cells[t] = {
            "items": items,
            "holds": holds,
            "family": bool(holds and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0),
            "label": "candidata" if holds else "descritiva",
        }
    return {"cells": cells, "holds": any(c["holds"] for c in cells.values())}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_vs_P": "1 G contra P com IC > 0 (Holm m = 2: 97,5 %, ou 95 % se a outra série vale a 97,5 %)",
    "2_placebo": "2 G contra Gp com IC 95 % > 0",
    "3_item6": "3 item 6: ganho de G contra P em 2026 ≥ 0",
    "4_rmse": "4 RMSE do q50 de G contra P ≥ 0",
    "5_calib": "5 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01",
    "6_equality": "6 P bit a bit com o cache",
}
TITLE = {"eol": "NE eólica", "sol": "NE solar"}


def _n(v: int) -> str:
    """Thousands with a space (a bare 7+ digit run reads as a commit hash)."""
    return f"{v:,}".replace(",", " ")


def _pp(block: dict | None, m: str, k: str) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][m][k]
    return f"{100 * v[0]:.2f} [{100 * v[1]:.2f}; {100 * v[2]:.2f}]".replace(".", ",")


def _dpp(block: dict | None, pair: str, k: str) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][pair][k]
    return f"{100 * v[0]:+.2f} [{100 * v[1]:+.2f}; {100 * v[2]:+.2f}]".replace(".", ",")


def download_info() -> dict[str, Any]:
    listing = json.loads((RAW_DIR / "listing.json").read_text())
    log = json.loads((RAW_DIR / "fetch_log.json").read_text())
    files = sorted(RUNS_DIR.glob("*.parquet"))
    return {
        "listing": {k: v for k, v in listing.items() if k != "attrs"},
        "log": log,
        "volume": json.loads((RAW_DIR / "volume.json").read_text()),
        "files": len(files),
        "bytes_on_disk": int(sum(f.stat().st_size for f in files)),
        "first_run": files[0].stem if files else None,
        "last_run": files[-1].stem if files else None,
    }


def render(
    res: dict[str, Any], g: dict[str, Any], prov: dict, dl: dict, meta: dict, today: str
) -> str:  # noqa: PLR0915
    from algo_gate import jsonable, num, pct, pt, yes

    lst = dl["listing"]
    wall = sum(e["wall_s"] for e in dl["log"])
    vol = dl["volume"]
    fetched = sum(e["runs_fetched"] for e in dl["log"])
    out = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_gefs_premodel.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se G vira candidata a sombra em cada série "
        "(portão G105), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_ne_gefs_premodel.py`) passaram, vistos vermelhos com defeito injetado e "
        "depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão "
        "de rede recusada no `describe`.",
        "",
        "### Download do GEFS (dynamical.org)",
        "",
        f"- Conjunto `{lst['dataset']}` (versão {lst.get('dataset_version')}), snapshot Icechunk `{lst['snapshot_id']}` (listado em {lst['listed_at'][:19]} UTC): {lst['n_inits']} corridas de 00 UTC, {lst['first_init']}..{lst['last_init']}. Snapshots gravados nos arquivos lidos: {', '.join(f'`{s}`' for s in meta['snapshots'])}; datas de leitura {', '.join(meta['read_dates'])}.",
        "- Pontos de grade (0,25°): "
        + "; ".join(
            f"{s} ({p['grid_lat']:.2f}; {p['grid_lon']:.2f}), {p['km']:.1f} km"
            for s, p in lst["points"].items()
        )
        + ".",
        f"- {dl['files']} corridas armazenadas ({dl['first_run']}..{dl['last_run']}), {dl['bytes_on_disk'] / 1e6:.1f} MB em disco (parquet, só os 4 pontos, prazos 27..51 h, 31 membros, 3 campos). Download: {fetched} corridas em {len(dl['log'])} sessão(ões), {wall / 60:.1f} min de parede com {dl['log'][-1]['workers']} leituras em paralelo, {sum(e['runs_failed'] for e in dl['log'])} falhas. Volume: {vol['bytes_per_run'] / 1e6:.2f} MB por corrida (`--stage volume`: {vol['runs']} corridas relidas em série em {vol['wall_s']:.0f} s, diferença do contador de 64 bits das interfaces, `netstat -ib`, menos a taxa ociosa medida antes, {vol['idle_bytes_per_s'] / 1e3:.1f} kB/s), isto é, cerca de **{vol['bytes_per_run'] * fetched / 1e9:.1f} GB** para as {fetched} corridas (estimativa; o contador do `psutil` gravado no `fetch_log.json` não serve: o do macOS dá a volta em 4 GiB)",
        "",
    ]
    for tech, r in res.items():
        e, imp, pm = r["equality"], r["importance"], r["premodel"]
        out += [
            f"### {TITLE[tech]}",
            "",
            f"- Pré-modelo: features {', '.join(f'`{c}`' for c in pm['feats'])}; {_n(pm['train_rows'])} linhas de treino em {pm['train_days']} dias de emissão, alvos {pm['train_first_target'][:16]}..{pm['train_last_target'][:16]}; linhas de 2021–2023 sem GEFS completo: {100 * pm['gefs_nan_2021_2023']:.2f} %.",
            f"- P contra o cache de produção: {_n(e['rows'])} linhas, {e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e} → {'reproduz' if e['ok'] else 'NÃO reproduz'}.",
            f"- {_n(r['n_rows'])} horas pontuadas em {r['n_days']} dias de emissão; {r['n_feats']} features em P e {r['n_feats'] + len(PRE_COLS)} em G e Gp. Fração NaN das colunas na janela: "
            + ", ".join(f"`{c}` {100 * v:.2f} %" for c, v in r["nan_window"].items())
            + f"; no treino do último ajuste de G ({_n(imp['train_rows'])} linhas): "
            + ", ".join(f"`{c}` {v}" for c, v in imp["nan_train"].items())
            + ".",
            f"- Carga média (1, 5, 15 min) no início {', '.join(f'{x:.1f}' for x in r['load']['start'])} e no fim {', '.join(f'{x:.1f}' for x in r['load']['end'])}.",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n in ARMS:
            a = r["arms"][n]
            out.append(
                f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
            )
        out += [
            "",
            "| comparação | CRPS (IC 97,5 %) | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, c in r["cmp"].items():
            out.append(
                f"| {label} | {pct(c['crps_2'])} | {pct(c['crps_1'])} | {pct(c['rmse'])} | {pt(c['crps95_2025'][0])} | {pct(c['crps95_2026'])} | {pct(c['rmse_2026'])} |"
            )
        cell = g["cells"][tech]
        out += ["", f"Portão G105 em `{SERIES[tech]}`:", ""]
        out += [f"- {label}: {yes(cell['items'][k])}" for k, label in NAMES.items()]
        out += [
            "",
            f"**{TITLE[tech]}: G105 {yes(cell['holds'])}** → {'candidata a sombra `ne_gefs_premodel` (rótulo máximo; nada declarado)' if cell['holds'] else 'descritiva'}. Item 6 da política (recorte 2026, contra P): CRPS {pct(r['cmp']['G vs P']['crps95_2026'])}, RMSE {pct(r['cmp']['G vs P']['rmse_2026'])}; entraria na família: {'sim' if cell['family'] else 'não'}.",
            "",
            "Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, horas pontuadas): NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.",
            "",
            "| horas | dias | métrica | P | G | Gp | G0 | ONS prev | ONS prog | G − P | G − prog | P − prog |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        st = r["standard"]
        for state, name in (
            ("todas", "todas"),
            ("com", "com corte"),
            ("sem", "sem corte"),
        ):
            b = st[state]
            if not b:
                continue
            for k, kn in (("nmae", "NMAE"), ("nrmse", "NRMSE")):
                cells = [_pp(b, m, k) for m in ("P", "G", "Gp", "G0", "prev", "prog")]
                diffs = [_dpp(b, p, k) for p in ("G-P", "G-prog", "P-prog")]
                out.append(
                    f"| {name} | {b['n_days']} | {kn} | "
                    + " | ".join(cells + diffs)
                    + " |"
                )
        hs = st["horas"]
        top = ", ".join(f"`{c}` {100 * s:.1f} %" for c, s in imp["top"])
        colimp = ", ".join(
            f"`{c}` {100 * imp['share'][c]:.1f} % (posição {imp['rank'][c]})"
            for c in PRE_COLS
        )
        out += [
            "",
            f"Horas por estado de corte: com {hs['com']}, sem {hs['sem']}, sem dado {hs['desconhecido']}. Importância (ganho, três quantis) no último ajuste de G (mês {imp['month']}, {imp['n']} colunas): {colimp}; as oito maiores: {top}.",
            "",
        ]
    out += [
        "### Portão G105",
        "",
        "| item | " + " | ".join(TITLE[t] for t in res) + " |",
        "|---|" + "---|" * len(res),
    ]
    for k, label in NAMES.items():
        out.append(
            f"| {label} | "
            + " | ".join(yes(g["cells"][t]["items"][k]) for t in res)
            + " |"
        )
    out += [
        "",
        "**Resultado de G105:** "
        + "; ".join(
            f"{TITLE[t]} **{yes(g['cells'][t]['holds'])}** ({g['cells'][t]['label']})"
            for t in res
        )
        + ". Nada é declarado por este estudo; nenhuma sombra antes de medir a pontualidade da corrida de 00 UTC do GEFS na dynamical.org antes das 13:00 BRT.",
        "",
        f"<!-- G105 {json.dumps(jsonable(g), sort_keys=True)} -->",
        "",
        "- O braço opcional (as três colunas sobre o braço A da H50, `ne_points`) **não rodou**.",
        f"- Proveniência: código `{prov['git_head'][:12]}` (script sem alteração local: {yes(not prov['script_dirty'])}), lightgbm {prov['lightgbm']}, pandas {prov['pandas']}, numpy {prov['numpy']}, `OMP_NUM_THREADS` = {prov['omp_threads']}.",
        "",
    ]
    return "\n".join(out)


def describe() -> int:
    from algo_gate import jsonable, write_result
    from ne_ifs_ens import load_raw

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    prov = provenance()
    dl = download_info()
    raw, meta = load_raw(RUNS_DIR)
    res = {tech: run_series(tech, raw) for tech in ("eol", "sol")}
    g = gate(res)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {
                    "results": res,
                    "gate": g,
                    "provenance": prov,
                    "download": dl,
                    "raw_meta": meta,
                }
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(
            res, g, prov, dl, meta, pd.Timestamp.now(FORTALEZA_TZ).date().isoformat()
        ),
    )
    logger.info("G105: %s", g)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--stage", choices=("fetch", "volume", "describe"), required=True
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    guard(args.stage)
    if args.stage == "fetch":
        fetch(args.workers)
        return 0
    if args.stage == "volume":
        volume()
        return 0
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
