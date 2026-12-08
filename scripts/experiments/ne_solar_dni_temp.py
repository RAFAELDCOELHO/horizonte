#!/usr/bin/env python
"""H127: do capacity-weighted regional DNI and cell-temperature indices at the 12 UFV
points of H53 improve the NE solar D+1? Pre-registration (written before any fetch,
code or number): ``docs/results/ne_solar_dni_temp.md``.

This part is the one-off fetch, run ONLY on a GitHub-hosted runner by
``.github/workflows/fetch-solar-points.yml`` (approved once by the author): a probe of
3 requests, then the previous-runs of DNI, temperature_2m and wind_speed_10m at the 12
points x 3 NWPs, packed into one parquet per model plus a sha256 manifest under
``data/operational/solar_points_h127`` (committed; the Mac only reads it, offline).

    export PYTHONPATH=src:scripts:scripts/experiments
    python scripts/experiments/ne_solar_dni_temp.py --stage count  # no network
    python scripts/experiments/ne_solar_dni_temp.py --stage fetch  # the runner only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import ne_solar_points as sp
import numpy as np
import nwp_cache
import pandas as pd
from aifs_d1 import gain_draws
from multi_nwp_extend import read_cache
from ne_nwp_points import EXTRA_MODELS, arm_metrics, dense_of, gain_vs, scored
from operational_d1 import NWP_TRAIN_START, drop_nwp_gaps, load_generation, walk_forward

from data.config import Settings
from data.locations import NE_LOCATIONS
from data.sources import open_meteo
from evaluation.probabilistic import crps_dense_per_obs

logger = logging.getLogger("ne_solar_dni_temp")

VARS = ("direct_normal_irradiance", "temperature_2m", "wind_speed_10m")
# src/data/sources/open_meteo.py has no range for DNI (not ours to edit): declared
# here, inclusive, W/m2 hourly mean (the same ceiling as shortwave_radiation).
open_meteo.VARIABLE_RANGES.setdefault("direct_normal_irradiance", (0.0, 1500.0))
OUT = Path("data/operational/solar_points_h127")
BUDGET_CALLS = 3000.0  # the fetch is ~2 520 weighted calls (pre-registration)
PROBE = (pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-03"))


def on_github_hosted_runner(env: Mapping[str, str] = os.environ) -> bool:
    """Live Open-Meteo calls never leave the Mac (shared IP and quota with the
    production runners): only a GitHub-hosted Actions runner may fetch."""
    return (
        env.get("GITHUB_ACTIONS") == "true"
        and env.get("RUNNER_ENVIRONMENT") == "github-hosted"
        and not env.get("OPEN_METEO_API_KEY")  # free tier, as pre-registered
        and env.get("NEML_NWP_OFFLINE") != "1"
    )


def empty_columns(frame: pd.DataFrame, variables: Sequence[str] = VARS) -> list[str]:
    """The ``<variable>_previous_day<v>`` columns that are missing or entirely null."""
    cols = [
        open_meteo.nwp_column(v, n) for v in variables for n in open_meteo.NWP_VERSIONS
    ]
    return [c for c in cols if c not in frame or frame[c].isna().all()]


def probe(client: httpx.Client) -> dict[str, list[str]]:
    """One 3-day request per model at the first point; ``{model: empty columns}``."""
    loc = sp.locations()[0]
    return {
        m: empty_columns(
            open_meteo.fetch_previous_runs(
                loc, *PROBE, client=client, model=m, variables=VARS
            )
        )
        for m in sp.MODELS
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _head() -> str | None:
    """The commit of the code that fetched (checkout of ``main`` at step time)."""
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def pack(raw: Path, out: Path, cost: Mapping, run_id: str | None) -> dict:
    """One parquet per model (the 12 points, every hour, sorted) and ``manifest.json``
    with sha256, rows, time span and the null share of every column."""
    out.mkdir(parents=True, exist_ok=True)
    cols = [open_meteo.nwp_column(v, n) for v in VARS for n in open_meteo.NWP_VERSIONS]
    files = {}
    for m in sp.MODELS:
        f = nwp_cache.read(raw, m, sp.locations())
        missing = sorted(
            {p.location_id for p in sp.locations()} - set(f["location_id"])
        )
        if missing:
            raise RuntimeError(f"{m}: no rows for {missing}")
        f = f[["location_id", "timestamp", *cols]].sort_values(
            ["location_id", "timestamp"], ignore_index=True
        )
        path = out / f"{m}.parquet"
        f.to_parquet(path, index=False)
        files[path.name] = {
            "sha256": _sha256(path),
            "rows": len(f),
            "first": str(f["timestamp"].min()),
            "last": str(f["timestamp"].max()),
            "null_share": {c: round(float(f[c].isna().mean()), 6) for c in cols},
        }
    manifest = {
        "hypothesis": "H127",
        "doc": "docs/results/ne_solar_dni_temp.md",
        "variables": list(VARS),
        "models": list(sp.MODELS),
        "points": [p.location_id for p in sp.locations()],
        "first": str(sp.FIRST),
        "requested_end": str(datetime.now(sp.FORTALEZA_TZ).date() + timedelta(days=2)),
        "dni_range": list(open_meteo.VARIABLE_RANGES["direct_normal_irradiance"]),
        "probe": [str(PROBE[0].date()), str(PROBE[1].date()), "sp01"],
        "code_sha": _head(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "github_run_id": run_id,
        "cost": dict(cost),
        "cost_note": "published-weight formula, completed pairs; retries not counted",
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def fetch_all(out: Path = OUT) -> dict:
    if not on_github_hosted_runner():
        raise SystemExit("H127 fetch runs only on a GitHub-hosted runner, keyless")
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already fetched: a one-off, never re-run")
    with httpx.Client(timeout=180.0) as client:
        empty = probe(client)
    if any(empty.values()):
        raise SystemExit(f"probe: empty columns, nothing fetched: {empty}")
    logger.info("probe ok (3 requests): %s", empty)
    with tempfile.TemporaryDirectory() as tmp:
        cost = sp.fetch("h127", Path(tmp), sp.locations(), VARS, budget=BUDGET_CALLS)
        if cost.get("pending_after"):
            raise SystemExit(f"fetch incomplete: {cost}")
        cost = {**cost, "probe_requests": len(sp.MODELS)}
        return pack(Path(tmp), out, cost, os.environ.get("GITHUB_RUN_ID"))


# --------------------------------------------------------------------------- #
# Offline evaluation (pre-registered: features, arms, metrics, gate G127)
# --------------------------------------------------------------------------- #

U0, U1 = 25.0, 6.84  # Faiman, the pvlib defaults: W/(m2 K), W s/(m3 K)
DNI, TCELL = "direct_normal_irradiance", "tcell"
LOOKUPS = ((DNI, "", 0), (DNI, "_next", 1), (TCELL, "", 0))
LAST_ISSUE = pd.Timestamp("2026-10-12")
ROTATION = {"n": "s", "c": "n", "s": "c"}  # placebo: region k gets ROTATION[k]
COVER_BAND = (0.78, 0.82)
RESULTS = Path("data/processed/ne_solar_dni_temp/results.json")
H53_P = "operational_d1_preds_solpts_h53_P.parquet"  # in processed_dir


def read_fetched(out: Path = OUT) -> dict[str, pd.DataFrame]:
    """The committed parquets, each checked against the manifest's sha256 first."""
    man = json.loads((out / "manifest.json").read_text())
    for name, meta in man["files"].items():
        if _sha256(out / name) != meta["sha256"]:
            raise RuntimeError(f"{name}: sha256 differs from the manifest")
    return {m: pd.read_parquet(out / f"{m}.parquet") for m in sp.MODELS}


def point_features(new: pd.DataFrame, ghi: pd.DataFrame) -> pd.DataFrame:
    """Per point and version: DNI and the Faiman cell temperature
    ``T2m + GHI / (u0 + u1 * ws)``, ws = wind_speed_10m / 3.6 (km/h -> m/s); GHI of
    the same point, model, version and hour (the H53 raw cache). No filling."""
    f = new.merge(ghi, on=["location_id", "timestamp"], how="left")
    out = f[["location_id", "timestamp"]].copy()
    for n in open_meteo.NWP_VERSIONS:
        dni, t2m, ws, ghi, tcell = (
            open_meteo.nwp_column(v, n)
            for v in (
                DNI,
                "temperature_2m",
                "wind_speed_10m",
                "shortwave_radiation",
                TCELL,
            )
        )
        out[dni] = f[dni]
        out[tcell] = f[t2m] + f[ghi] / (U0 + U1 * f[ws] / 3.6)
    return out


def regional(frame: pd.DataFrame, variables: Sequence[str]) -> pd.DataFrame:
    """``sp.regional_index`` for any variables (that one is pinned to the H53 ones):
    capacity-weighted mean per region, version by version, NaN if any point is NaN."""
    parts = []
    for region in sp.REGIONS:
        pts = [p for p in sp.POINTS if p.region == region]
        ids, w = [p.id for p in pts], np.array([p.mw for p in pts], dtype=float)
        sub = frame[frame["location_id"].isin(ids)]
        cols = {}
        for v in variables:
            for n in open_meteo.NWP_VERSIONS:
                c = open_meteo.nwp_column(v, n)
                wide = sub.pivot(index="timestamp", columns="location_id", values=c)
                wide = wide.reindex(columns=ids)
                cols[c] = pd.Series(wide.to_numpy(float) @ w / w.sum(), wide.index)
        out = pd.DataFrame(cols).rename_axis("timestamp").reset_index()
        out.insert(1, "location_id", sp.index_site(region))
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def new_index(out: Path = OUT, raw: Path = sp.RAW) -> dict[str, pd.DataFrame]:
    fetched = read_fetched(out)
    return {
        m: regional(
            point_features(fetched[m], nwp_cache.read(raw, m, sp.locations())),
            (DNI, TCELL),
        )
        for m in sp.MODELS
    }


def new_specs(idx: Mapping[str, pd.DataFrame]) -> list[sp.NwpSpec]:
    sites = tuple(sp.index_site(r) for r in sp.REGIONS)
    return [sp.NwpSpec(idx[m], sites, LOOKUPS, m) for m in sp.MODELS]


def new_features() -> list[str]:
    return [
        name
        for m in sp.MODELS
        for r in sp.REGIONS
        for name in sp.nwp_feature_names(sp.index_site(r), m, LOOKUPS)
    ]


def rotated(window: pd.DataFrame) -> pd.DataFrame:
    """Placebo Dp: the column of region k takes the index of ``ROTATION[k]``, the
    same rotation in every NWP and variable; renamed ``<column>_rot``."""
    out = {}
    for m in sp.MODELS:
        for r in sp.REGIONS:
            dst = sp.nwp_feature_names(sp.index_site(r), m, LOOKUPS)
            src = sp.nwp_feature_names(sp.index_site(ROTATION[r]), m, LOOKUPS)
            for d, s in zip(dst, src, strict=True):
                out[f"{d}_rot"] = window[s].to_numpy()
    return pd.DataFrame(out, index=window.index)


def _timed(window: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    raw = walk_forward(window, feats, NWP_TRAIN_START)
    wall = time.perf_counter() - t0
    fits = int(raw["issue_date"].dt.to_period("M").nunique())
    return raw, {
        "wall_s": round(wall, 1),
        "fits": fits,
        "per_fit_s": round(wall / fits, 2),
        "n_feats": len(feats),
        "load": [round(x, 2) for x in os.getloadavg()],
    }


def same_quantiles(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Rows, keys and raw q0.1/q0.5/q0.9 of two walk-forwards, bit for bit."""
    key = ["issue_date", "hour"]
    a, b = a.sort_values(key, ignore_index=True), b.sort_values(key, ignore_index=True)
    q = ["q0.1", "q0.5", "q0.9"]
    if len(a) != len(b) or not a[key].equals(b[key]):
        return {"rows": [len(a), len(b)], "same_keys": False, "max_abs": None}
    d = np.abs(a[q].to_numpy(float) - b[q].to_numpy(float))
    return {"rows": [len(a), len(b)], "same_keys": True, "max_abs": float(np.nanmax(d))}


def crps_by_year(rows: Mapping[str, pd.DataFrame], arm: str, ref: str) -> dict:
    a, r = rows[arm], rows[ref]
    y, days = a["y"].to_numpy(), a.index.get_level_values(0).to_numpy()
    ca, cr = crps_dense_per_obs(y, dense_of(a)), crps_dense_per_obs(y, dense_of(r))
    out = {}
    split = np.datetime64("2026-01-01")
    for label, m in (("2025", days < split), ("2026", days >= split)):
        draws = gain_draws(days[m], ca[m], cr[m], root=False, n_boot=1000)
        out[label] = [
            float(1 - ca[m].mean() / cr[m].mean()),
            *[float(v) for v in np.percentile(draws, [2.5, 97.5])],
        ]
    return out


ARMS = ("P", "D", "Dp", "A", "DA")


def standard(rows: Mapping[str, pd.DataFrame]) -> dict:
    """``ne_per_nwp.standard`` with these arms: NMAE / NRMSE % of the SIGA capacity
    at the time, every arm and the ONS on the same scored rows, all, with and without
    cut (``standard_metrics``), 7-day block CIs."""
    import standard_metrics as sm

    p = rows["P"].reset_index()
    ons, cut, info = sm.ne_ons("sol")
    tt = pd.DatetimeIndex(p["target_time"])
    df = pd.DataFrame(
        {
            "day": p["issue_date"].to_numpy(),
            "y": p["y"].to_numpy(float),
            "cap": sm.siga_capacity(p["target_time"], "sol"),
            **{k: rows[k]["q0.5"].to_numpy(float) for k in ARMS},
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*ARMS, "prev", "prog"]
    pairs = [("D", "P"), ("D", "prev"), ("D", "prog"), ("P", "prev")]
    none = np.empty((len(df), 0))
    cap_ref = float(np.nanmax(df["cap"]))
    out = {"info": info, "todas": sm.score(df, none, methods, cap_ref, pairs=pairs)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, cap_ref, pairs=pairs)
    out["desconhecido"] = int((df["cut_state"] == "desconhecido").sum())
    return out


def evaluate(settings: Settings) -> dict:
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("H127 evaluation runs offline only: NEML_NWP_OFFLINE=1")
    import standard_metrics as sm

    sm._forbid_network()  # every socket connection raises from here on
    gen = load_generation(settings, "sol")
    nwp = read_cache(settings, open_meteo.NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_MODELS}
    h53_cols, new_cols = sp.index_features(), new_features()
    specs = [*sp.index_specs(sp.read_index()), *new_specs(new_index())]
    frame, feats_p, _ = sp.build_frame(gen, nwp, extra, specs, [*h53_cols, *new_cols])
    start = frame["issue_date"] >= NWP_TRAIN_START

    # Item 5a: P on the rows of H53 (gaps of P + the H53 columns) against its cache.
    w53, _ = drop_nwp_gaps(frame, [*feats_p, *h53_cols], label="ne_sol_h127_h53rows")
    w53 = w53[w53["issue_date"] >= NWP_TRAIN_START].reset_index(drop=True)
    p53, cost53 = _timed(w53, feats_p)
    vs_cache = same_quantiles(p53, pd.read_parquet(settings.processed_dir / H53_P))

    # The study rows: complete in the features of DA, issue days up to LAST_ISSUE.
    n_obs = int((frame["y"].notna() & start).sum())
    window, dropped = drop_nwp_gaps(
        frame, [*feats_p, *h53_cols, *new_cols], label="ne_sol_h127"
    )
    window = window[
        (window["issue_date"] >= NWP_TRAIN_START) & (window["issue_date"] <= LAST_ISSUE)
    ].reset_index(drop=True)
    plc = rotated(window)
    window = pd.concat([window, plc], axis=1)
    feats = {
        "P": feats_p,
        "D": [*feats_p, *new_cols],
        "Dp": [*feats_p, *plc.columns],
        "A": [*feats_p, *h53_cols],
        "DA": [*feats_p, *h53_cols, *new_cols],
    }
    raws, cost = {}, {"P_h53_rows": cost53}
    for arm in ARMS:
        raws[arm], cost[arm] = _timed(window, feats[arm])
    d_again, cost["D_again"] = _timed(window, feats["D"])
    all_hours = scored({k: sp.finish(r) for k, r in raws.items()})
    rows = sp.daytime(all_hours)
    days = rows["P"].index.get_level_values(0)
    return {
        "hyp": "H127",
        "scoring": "daytime (clearsky_ghi > 0), issue days 2025-01-01..2026-10-12",
        "rows_observed": n_obs, "rows_dropped": dropped, "rows_window": len(window),
        "n_hours": int(len(rows["P"])), "n_days": int(days.nunique()),
        "first_day": str(days.min().date()), "last_day": str(days.max().date()),
        "n_features": {k: len(v) for k, v in feats.items()},
        "arms": {k: arm_metrics(v) for k, v in rows.items()},
        "vs_P": {k: gain_vs(rows, k, "P") for k in ARMS if k != "P"},
        "D_vs_Dp": gain_vs(rows, "D", "Dp"),
        "DA_vs_A": gain_vs(rows, "DA", "A"),
        "crps_by_year": {
            "D_vs_P": crps_by_year(rows, "D", "P"),
            "DA_vs_A": crps_by_year(rows, "DA", "A"),
        },
        "integrity": {
            "P_vs_h53_cache": vs_cache,
            "D_twice": same_quantiles(raws["D"], d_again),
        },
        "standard": standard(rows),  # daytime rows, as ne_per_nwp
        "standard_all_hours": standard(all_hours),  # the 24 h of every scored day
        "cost": cost,
        "code_sha": _head(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }  # fmt: skip


def gate(res: Mapping) -> dict:
    """G127, applied mechanically (m = 1)."""
    g, dp, integ = res["vs_P"]["D"], res["D_vs_Dp"], res["integrity"]
    checks = {
        "1_crps_D_vs_P_ci_gt_0": bool(g["crps_ci"][0] > 0),
        "2_crps_D_vs_Dp_ci_gt_0": bool(dp["crps_ci"][0] > 0),
        "3_rmse_D_vs_P_ge_0": bool(g["gain"] >= 0),
        "4_cover_D_in_band": bool(
            COVER_BAND[0] <= res["arms"]["D"]["cover"] <= COVER_BAND[1]
        ),
        "5_integrity": bool(
            all(
                integ[k]["same_keys"] and integ[k]["max_abs"] == 0
                for k in ("P_vs_h53_cache", "D_twice")
            )
        ),
        "6_crps_2026_ge_0": bool(res["crps_by_year"]["D_vs_P"]["2026"][0] >= 0),
    }
    if all(checks.values()):
        label = "candidata a sombra"
    elif g["crps_ci"][1] < 0:
        label = "rejeitada"
    else:
        label = "inconclusiva"
    return {"label": label, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("fetch", "count", "evaluate"), required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    if args.stage == "evaluate":
        res = evaluate(Settings())
        res["gate"] = gate(res)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(res, indent=1, default=str) + "\n")
        print(json.dumps({k: res[k] for k in ("gate", "vs_P", "D_vs_Dp")}, indent=1))
        return 0
    if args.stage == "count":  # no network: the pre-registered cost estimate
        today = date.today()
        per = sp.estimated_calls(today, len(VARS))
        n = len(sp.MODELS) * len(sp.locations())
        req = n * (today.year - sp.FIRST.year + 1)  # one request per calendar year
        print(f"{n} pairs x {per:.2f} = {n * per:.1f} weighted calls, {req} requests")
        return 0
    print(json.dumps(fetch_all()["files"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
