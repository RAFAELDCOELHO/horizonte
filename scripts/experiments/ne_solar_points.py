#!/usr/bin/env python
"""Do capacity-weighted regional NWP GHI/cloud indices (H53), or precipitation and dew
point (H54), improve the NE solar D+1?

The hypotheses, the 12 points and their weights, the features, arms, windows,
calibration, metrics, the Holm family and the acceptance rule were written BEFORE any
data of the new points/variables was fetched or run: ``docs/results/ne_solar_points.md``
(H53) and ``docs/results/solar_precip_dew.md`` (H54), section "Pre-registro".
This script only applies them; the result is development evidence (2025-01..2026-10-12
was seen by many studies), promotion needs the prospective shadow (>= 90 days).

Same harness as ``ne_nwp_points.py`` (H50), for the solar: the production recipe
(``operational_d1`` frame pieces, NE walk-forward from 2024-03-01, warm-up 2024-10,
scored from 2025-01-01), the production solar calibrator
(``mondrian_median_aci_sunrise``) through ``dense_walk_forward``, 7-day block bootstrap.
New here: UFV points, GHI/cloud indices, the extra variables, daytime scoring, the
verdict (6 criteria, Holm m = 2).

    export PYTHONPATH=src:scripts
    S=scripts/experiments/ne_solar_points.py
    python $S --stage points            # audits POINTS against data/raw/aneel_siga
    python $S --stage fetch-h53         # resumable, quota-guarded
    python $S --stage evaluate --hyp h53
    python $S --stage fetch-h54
    python $S --stage evaluate --hyp h54
    python $S --stage report            # verdicts with the Holm family m = 2
    python $S --stage index             # H55: the committed index cache, from the raw

H55 (``docs/results/ne_solar_points.md``, section "H55 (prospectiva)"): the prospective
shadow ``sol_points`` reuses ``POINTS``, ``regional_index`` and ``index_specs`` as they
are; the monthly refit brings the committed index cache up to date with ``sync_index``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import nwp_cache
import pandas as pd
from aifs_d1 import holm
from multi_nwp import shuffle_days
from multi_nwp_extend import read_cache
from ne_nwp_points import (
    CELL_DEG,
    ENTRY_MAX,
    EXTRA_MODELS,
    FIRST,
    GAIN_MIN,
    MODELS,
    NE_UFS,
    PLACEBO_MAX,
    REGIONS,
    Point,
    arm_metrics,
    gain_vs,
    region_of,
    scored,
    write_index,
)
from operational_d1 import (
    BASE_FEATURES,
    CALIBRATOR,
    NWP_TRAIN_START,
    ONI_CACHE,
    cached_walk_forward,
    drop_nwp_gaps,
    load_generation,
    make_calibrator,
)

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.locations import NE_BBOX, NE_LOCATIONS, Location
from data.merge import TECH_SITES
from data.operational import (
    NWP_FEATURE_PREFIX,
    NwpSpec,
    assert_point_in_time,
    build_d1_frame,
    clearsky_ghi,
    nwp_feature_names,
)
from data.sources import open_meteo
from data.sources.enso import fetch_oni
from data.sources.open_meteo import NWP_MODEL, NWP_VERSIONS, nwp_column
from evaluation.probabilistic import dense_walk_forward

logger = logging.getLogger("ne_solar_points")

# H53 variables and lookups: what the production solar block carries per site, minus
# temperature and wind (GHI at the target hour, GHI of the next label, cloud cover).
VARS = ("shortwave_radiation", "cloud_cover")
LOOKUPS = (
    ("shortwave_radiation", "", 0),
    ("shortwave_radiation", "_next", 1),
    ("cloud_cover", "", 0),
)
# H54: extra raw columns at the production sites.
EXTRA_VARIABLES = ("precipitation", "dew_point_2m")
EXTRA_LOOKUPS = tuple((v, "", 0) for v in EXTRA_VARIABLES)
# The validator of src/data/sources/open_meteo.py has no range for these two (that file
# is not ours to edit): declared here, inclusive, hourly values.
open_meteo.VARIABLE_RANGES.setdefault("precipitation", (0.0, 300.0))  # mm
open_meteo.VARIABLE_RANGES.setdefault("dew_point_2m", (-40.0, 40.0))  # degC

SITE_PREFIX = "sidx_"
N_POINTS = 12
SIGA_CSV = Path("data/raw/aneel_siga/siga-empreendimentos-geracao.csv")
RAW = Path("data/raw/open_meteo_points")  # H53: <model>/spNN/<YYYY-MM>.parquet
EXTRA_RAW = Path("data/raw/open_meteo_extra")  # H54: <model>/<site>/<YYYY-MM>.parquet
OUT_DIR = Path("data/processed/ne_solar_points")
COST_FILE = OUT_DIR / "fetch_cost.json"
CACHE = Path("data/operational/nwp_cache")  # H55 index: <model>/sidx_<r>/<YYYY-MM>
BUDGET_CALLS = 4000.0  # weighted calls allowed today (all stages together)

# Pre-registered (docs/results/ne_solar_points.md, solar_precip_dew.md). Do not change
# after seeing a result.
ALPHA_HOLM = 0.025  # one-sided == two-sided 95 %; Holm family m = 2 (H53, H54)
COVER_BAND = (0.77, 0.83)  # 0.80 +- 0.03, daytime, calibrated interval of arm A
HYPOTHESES = ("h53", "h54")


def index_site(region: str) -> str:
    return f"{SITE_PREFIX}{region}"


# --------------------------------------------------------------------------- #
# Points (the pre-registered rule, re-derivable from the ANEEL SIGA csv)
# --------------------------------------------------------------------------- #


def select_points(siga: pd.DataFrame) -> list[Point]:
    """The pre-registered rule applied to the SIGA ``empreendimentos`` table (raw
    columns, strings): operating UFV in the NE with fiscalized power > 0 inside
    ``NE_BBOX`` and entry <= 2024-03-01, 0.5-degree cells, the 12 largest,
    capacity-weighted centroids (the rule of H50, for solar)."""
    e = siga[
        (siga["SigTipoGeracao"] == "UFV") & (siga["DscFaseUsina"] == "Operação")
    ].copy()
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "."), errors="coerce")  # noqa: E731
    e["kw"] = num(e["MdaPotenciaFiscalizadaKw"])
    e["lat"] = num(e["NumCoordNEmpreendimento"])
    e["lon"] = num(e["NumCoordEEmpreendimento"])
    e["entry"] = pd.to_datetime(e["DatEntradaOperacao"], errors="coerce")
    e = e[(e["kw"] > 0) & e["SigUFPrincipal"].isin(NE_UFS)]
    e = e[e["lat"].between(NE_BBOX.lat_min, NE_BBOX.lat_max)]
    e = e[e["lon"].between(NE_BBOX.lon_min, NE_BBOX.lon_max)]
    e = e[e["entry"] <= pd.Timestamp(ENTRY_MAX)]
    e["ci"] = np.round(e["lat"] / CELL_DEG).astype(int)
    e["cj"] = np.round(e["lon"] / CELL_DEG).astype(int)
    cells = []
    for (ci, cj), x in e.groupby(["ci", "cj"]):
        town = x["DscMuninicpios"].mode().iloc[0].split(" - ")[0]
        cells.append(
            {
                "ci": ci, "cj": cj, "mw": x["kw"].sum() / 1e3,
                "lat": np.average(x["lat"], weights=x["kw"]),
                "lon": np.average(x["lon"], weights=x["kw"]),
                "uf": x["SigUFPrincipal"].mode().iloc[0], "name": town,
            }
        )  # fmt: skip
    top = pd.DataFrame(cells).sort_values(
        ["mw", "ci", "cj"], ascending=[False, True, True]
    )
    top = top.head(N_POINTS)
    top["lat"], top["lon"], top["mw"] = (
        top["lat"].round(2),
        top["lon"].round(2),
        top["mw"].round(1),
    )
    top["region"] = top["lat"].map(region_of)
    top["order"] = top["region"].map({r: i for i, r in enumerate(REGIONS)})
    top = top.sort_values(["order", "mw"], ascending=[True, False]).reset_index(
        drop=True
    )
    return [
        Point(f"sp{i + 1:02d}", r.region, r.uf, r.name, r.lat, r.lon, r.mw)
        for i, r in enumerate(top.itertuples())
    ]  # fmt: skip


# fmt: off
POINTS: tuple[Point, ...] = (
    Point("sp01", "n", "RN", "Açu", -5.52, -37.07, 649.6),
    Point("sp02", "n", "RN", "Areia Branca", -5.08, -37.00, 326.6),
    Point("sp03", "n", "CE", "Limoeiro do Norte", -5.15, -37.89, 286.7),
    Point("sp04", "n", "CE", "Jaguaretama", -5.34, -38.81, 230.0),
    Point("sp05", "n", "PB", "Coremas", -6.95, -38.00, 216.0),
    Point("sp06", "c", "PE", "São José do Belmonte", -7.86, -38.83, 455.0),
    Point("sp07", "c", "PE", "São José do Belmonte", -7.93, -38.65, 408.0),
    Point("sp08", "c", "PI", "Caldeirão Grande do Piauí", -7.37, -40.57, 213.1),
    Point("sp09", "s", "BA", "Juazeiro", -9.64, -40.62, 971.6),
    Point("sp10", "s", "BA", "Oliveira dos Brejinhos", -12.32, -42.62, 415.0),
    Point("sp11", "s", "BA", "Tabocas do Brejo Velho", -12.60, -44.10, 275.8),
    Point("sp12", "s", "BA", "Bom Jesus da Lapa", -13.32, -43.33, 214.0),
)
# fmt: on


def locations(points: Sequence[Point] = POINTS) -> list[Location]:
    return [p.location for p in points]


# --------------------------------------------------------------------------- #
# Regional indices (H53)
# --------------------------------------------------------------------------- #


def regional_index(
    frame: pd.DataFrame, points: Sequence[Point] = POINTS
) -> pd.DataFrame:
    """Capacity-weighted mean of the points' ``<var>_previous_dayN`` per region,
    variable by variable and N by N (the run version is chosen later, per hour, by the
    production rule). ``frame``: previous-runs cache of the points of ONE NWP model.
    A NaN in any point of a region/hour/column makes that index NaN: nothing is
    filled or renormalised. Shaped like a cache frame, ``location_id`` is
    ``sidx_<region>``. The one-day-older run (``_previous_day3``) of each variable is
    kept when the frame has it (the live fetch does): the production rule takes it, per
    hour, where the scheduled run has a hole (``ne_points`` was not issued on 2026-10-18
    for lack of it). Training caches have no such column: same shape."""
    older = max(NWP_VERSIONS) + 1
    cols = [
        nwp_column(v, n)
        for v in VARS
        for n in (*NWP_VERSIONS, older)
        if n != older or nwp_column(v, n) in frame
    ]
    parts = []
    for region in REGIONS:
        pts = [p for p in points if p.region == region]
        ids = [p.id for p in pts]
        weights = np.array([p.mw for p in pts], dtype=float)
        sub = frame[frame["location_id"].isin(ids)]
        out = None
        for col in cols:
            wide = sub.pivot(index="timestamp", columns="location_id", values=col)
            wide = wide.reindex(columns=ids)  # a point missing altogether = all NaN
            value = pd.Series(
                wide.to_numpy(dtype=float) @ weights / weights.sum(), index=wide.index
            )
            out = value.to_frame(col) if out is None else out.join(value.rename(col))
        out = out.rename_axis("timestamp").reset_index()
        out.insert(1, "location_id", index_site(region))
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def index_specs(idx: Mapping[str, pd.DataFrame]) -> list[NwpSpec]:
    """One block per NWP: GHI, next-label GHI and cloud of the 3 regional indices."""
    sites = tuple(index_site(r) for r in REGIONS)
    return [NwpSpec(idx[m], sites, LOOKUPS, m) for m in MODELS]


def index_features() -> list[str]:
    sites = [index_site(r) for r in REGIONS]
    return [
        name for m in MODELS for s in sites for name in nwp_feature_names(s, m, LOOKUPS)
    ]


def extra_specs(extra: Mapping[str, pd.DataFrame]) -> list[NwpSpec]:
    """H54: precipitation and dew point of each NWP at the production solar sites."""
    return [NwpSpec(extra[m], TECH_SITES["sol"], EXTRA_LOOKUPS, m) for m in MODELS]


def extra_features() -> list[str]:
    return [
        name
        for m in MODELS
        for s in TECH_SITES["sol"]
        for name in nwp_feature_names(s, m, EXTRA_LOOKUPS)
    ]


# --------------------------------------------------------------------------- #
# Fetch (resumable, quota-guarded)
# --------------------------------------------------------------------------- #


class BudgetExceededError(RuntimeError):
    """The weighted-call budget of the day would be exceeded by the next site."""


def estimated_calls(today: date, n_variables: int, first: date = FIRST) -> float:
    """Published weight of one location-model fetch from ``first`` to today + 2 days:
    one request per calendar year, each max(1, columns/10) * max(1, days/14)."""
    end = today + timedelta(days=2)
    columns = n_variables * len(NWP_VERSIONS)
    total = 0.0
    for year in range(first.year, end.year + 1):
        lo, hi = max(first, date(year, 1, 1)), min(end, date(year, 12, 31))
        total += max(1, columns / 10) * max(1, ((hi - lo).days + 1) / 14)
    return total


def pending_sites(
    root: Path,
    models: Sequence[str],
    locs: Sequence[Location],
    *,
    today: date | None = None,
    first: date = FIRST,
) -> list[tuple[str, Location]]:
    """``(model, location)`` pairs not yet complete. A pair is complete when the file of
    its last month exists: ``nwp_cache.sync`` writes a site's files only after all its
    year requests succeeded, so an interrupted site has no last month."""
    today = today or datetime.now(FORTALEZA_TZ).date()
    last = nwp_cache._months(first, today + timedelta(days=2))[-1]
    return [
        (m, loc)
        for m in models
        for loc in locs
        if not (Path(root) / m / loc.location_id / f"{last:%Y-%m}.parquet").exists()
    ]


def spent_calls() -> float:
    if not COST_FILE.exists():
        return 0.0
    return float(sum(s["calls"] for s in json.loads(COST_FILE.read_text())["stages"]))


def fetch(
    stage: str,
    root: Path,
    locs: Sequence[Location],
    variables: Sequence[str],
    *,
    budget: float = BUDGET_CALLS,
    wait_s: int = 70,
    attempts: int = 4,
) -> dict:
    """Fetch every pending (model, site), one site at a time, resumable. Stops with
    ``BudgetExceeded`` before the site that would cross ``budget`` (weighted calls,
    summed over every stage in ``fetch_cost.json``). A 429 is retried ``attempts`` times
    ``wait_s`` apart, then the stage stops: a daily limit does not clear by waiting."""
    today = datetime.now(FORTALEZA_TZ).date()
    todo = pending_sites(root, MODELS, locs, today=today)
    per_site = estimated_calls(today, len(variables))
    cost = {"stage": stage, "requests": 0, "days": 0, "calls": 0.0, "sites": 0}
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    run = (
        f"{stage}@{int(started)}"  # one entry per run: a resume adds, never overwrites
    )

    def save() -> None:
        data = (
            json.loads(COST_FILE.read_text()) if COST_FILE.exists() else {"stages": []}
        )
        data["stages"] = [s for s in data["stages"] if s["run"] != run] + [
            {**cost, "run": run, "elapsed_s": round(time.time() - started)}
        ]
        COST_FILE.write_text(json.dumps(data, indent=1))

    try:
        with httpx.Client(timeout=180.0) as client:
            for model, loc in todo:
                if (
                    spent_calls() + per_site > budget
                ):  # includes this run, saved per site
                    raise BudgetExceededError(
                        f"{stage}: next site {model}/{loc.location_id} would pass "
                        f"{budget:.0f} weighted calls; {len(todo)} pairs pending"
                    )
                for attempt in range(1, attempts + 1):
                    try:
                        c = nwp_cache.sync(
                            root, model, [loc], first=FIRST, client=client,
                            variables=tuple(variables),
                        )  # fmt: skip
                        break
                    except SourceError as exc:
                        logger.warning(
                            "%s/%s attempt %d: %s", model, loc.location_id, attempt, exc
                        )
                        if attempt == attempts:
                            raise
                        time.sleep(wait_s)
                for k in ("requests", "days", "calls"):
                    cost[k] += c[k]
                cost["sites"] += 1
                save()
    finally:
        save()
    cost["pending_after"] = len(pending_sites(root, MODELS, locs, today=today))
    return cost


def read_index(root: Path = RAW) -> dict[str, pd.DataFrame]:
    """``{model: regional index frame}`` from the raw cache of the 12 points."""
    out = {}
    for m in MODELS:
        idx = regional_index(nwp_cache.read(root, m, locations()))
        out[m] = idx
    return out


def index_locations(points: Sequence[Point] = POINTS) -> list[Location]:
    """One ``Location`` per regional index (``sidx_<region>``), at the weighted centroid
    of its points: the sites of the committed cache (H55)."""
    out = []
    for region in REGIONS:
        pts = [p for p in points if p.region == region]
        w = np.array([p.mw for p in pts])
        lat = float(np.average([p.lat for p in pts], weights=w))
        lon = float(np.average([p.lon for p in pts], weights=w))
        out.append(
            Location(
                index_site(region), f"índice {region}", pts[0].uf, lat, lon, NE_BBOX
            )
        )
    return out


def build_index(cache: Path = CACHE, raw: Path = RAW) -> int:
    """Write the committed index cache from the raw cache of the 12 points (the very
    data H53 evaluated; no request). Returns the files written."""
    return sum(
        write_index(cache, m, regional_index(nwp_cache.read(raw, m, locations())))
        for m in MODELS
    )


def sync_index(
    cache: Path = CACHE,
    *,
    first: date = FIRST,
    today: date | None = None,
    client: httpx.Client | None = None,
) -> dict[str, dict]:
    """Bring the committed index cache up to date; returns the cost per model
    (``requests``, ``days``, ``calls`` = published-weight estimate). Same rule as
    ``ne_nwp_points.sync_index``: a month is rewritten while it is open (the previous
    and the current one) or missing, older months are never touched; the 12 points are
    fetched into a scratch folder, reduced to the 3 regional indices, and only the index
    files are kept."""
    today = today or datetime.now(FORTALEZA_TZ).date()
    open_from = (today.replace(day=1) - timedelta(days=1)).replace(day=1)
    end = today + timedelta(days=2)
    cost: dict[str, dict] = {}
    for model in MODELS:
        need = [
            m
            for m in nwp_cache._months(first, end)
            if m >= open_from
            or not all(
                (Path(cache) / model / index_site(r) / f"{m:%Y-%m}.parquet").exists()
                for r in REGIONS
            )
        ]
        if not need:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            cost[model] = nwp_cache.sync(
                Path(tmp), model, locations(), first=need[0], today=today,
                client=client, variables=VARS,
            )  # fmt: skip
            part = nwp_cache.read(Path(tmp), model, locations())
        write_index(cache, model, regional_index(part), {f"{m:%Y-%m}" for m in need})
    return cost


def read_extra(root: Path = EXTRA_RAW) -> dict[str, pd.DataFrame]:
    sites = [loc for loc in NE_LOCATIONS if loc.location_id in TECH_SITES["sol"]]
    return {m: nwp_cache.read(root, m, sites) for m in MODELS}


def archive_report(frames: Mapping[str, pd.DataFrame], cols: Sequence[str]) -> dict:
    """Non-null share of ``cols`` per model since the training start."""
    out = {}
    for model, frame in frames.items():
        ts = pd.to_datetime(frame["timestamp"], utc=True)
        keep = ts >= NWP_TRAIN_START.tz_localize("America/Fortaleza")
        sub = frame.loc[keep.to_numpy(), list(cols)]
        out[model] = {c: float(sub[c].notna().mean()) for c in cols}
    return out


# --------------------------------------------------------------------------- #
# Walk-forward arms and scoring
# --------------------------------------------------------------------------- #


def build_frame(
    gen: pd.Series,
    nwp: pd.DataFrame,
    extra: Mapping[str, pd.DataFrame],
    specs: Sequence[NwpSpec],
    new_cols: Sequence[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """``(frame, features P, features A)`` of the NE solar: what
    ``operational_d1.build_frames`` builds (production sites, GFS + IFS + ICON) plus the
    new blocks, behind the same point-in-time gate."""
    oni = fetch_oni(cache_path=ONI_CACHE)
    sites = TECH_SITES["sol"]
    first_day = gen.index.min().tz_localize(None).normalize() + pd.Timedelta(days=8)
    last_day = gen.index.max().tz_localize(None).normalize() - pd.Timedelta(days=1)
    days = pd.date_range(first_day, last_day, freq="D")
    grid = pd.date_range(
        gen.index.min(), gen.index.max() + pd.Timedelta(days=2), freq="1h"
    )
    frame, prov = build_d1_frame(
        gen, days, clearsky=clearsky_ghi(sites, grid), oni=oni, nwp=nwp,
        nwp_sites=sites, extra_nwp=dict(extra), nwp_specs=list(specs),
    )  # fmt: skip
    assert_point_in_time(frame, prov)
    nwp_cols = [c for c in frame.columns if c.startswith(NWP_FEATURE_PREFIX)]
    assert set(new_cols) <= set(nwp_cols), "new columns missing from the frame"
    feats_p = [*BASE_FEATURES, *[c for c in nwp_cols if c not in new_cols]]
    return frame, feats_p, [*feats_p, *new_cols]


def finish(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Production solar calibrator over a raw walk-forward; also the 99-level grid."""
    out, aligned, _ = dense_walk_forward(raw, make_calibrator(CALIBRATOR["sol"]))
    return out, aligned


def daytime(rows: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Daylight hours only (``clearsky_ghi > 0``, ``metric.solar_mask``)."""
    return {k: a[a["clearsky_ghi"] > 0] for k, a in rows.items()}


def evaluate(settings: Settings, hyp: str, *, recompute: bool) -> dict:
    gen = load_generation(settings, "sol")
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_MODELS}
    if hyp == "h53":
        raw_frames = read_index()
        specs, new_cols = index_specs(raw_frames), index_features()
        cols = [nwp_column(v, n) for v in VARS for n in NWP_VERSIONS]
    else:
        raw_frames = read_extra()
        specs, new_cols = extra_specs(raw_frames), extra_features()
        cols = [nwp_column(v, n) for v in EXTRA_VARIABLES for n in NWP_VERSIONS]
    frame, feats_p, feats_a = build_frame(gen, nwp, extra, specs, new_cols)
    n_before = int(frame["issue_date"].ge(NWP_TRAIN_START).sum())
    window, dropped = drop_nwp_gaps(frame, feats_a, label=f"ne_sol_{hyp}")
    # Rows before the archive start have no NWP at all: they never train and must not be
    # shuffled into the placebo (a NaN day swapped into 2024+ would break it).
    window = window[window["issue_date"] >= NWP_TRAIN_START].reset_index(drop=True)
    placebo = shuffle_days(window, new_cols)  # the same permutation in every new column
    window = pd.concat([window, placebo], axis=1)
    feats_plc = [*feats_p, *placebo.columns]
    raws = {
        name: cached_walk_forward(
            settings,
            f"solpts_{hyp}_{name}",
            window,
            feats,
            NWP_TRAIN_START,
            recompute=recompute,
        )  # fmt: skip
        for name, feats in (("P", feats_p), ("A", feats_a), ("placebo", feats_plc))
    }
    all_hours = scored({k: finish(r) for k, r in raws.items()})
    rows = daytime(all_hours)
    days = rows["P"].index.get_level_values(0)
    rmse_all = {
        k: float(np.sqrt(((a["y"] - a["q0.5"]) ** 2).mean()))
        for k, a in all_hours.items()
    }
    return {
        "hyp": hyp, "scoring": "daytime (clearsky_ghi > 0)",
        "rows_window": len(window), "rows_dropped": dropped, "rows_before": n_before,
        "n_hours": int(len(rows["P"])), "n_hours_all": int(len(all_hours["P"])),
        "n_days": int(days.nunique()),
        "first_day": str(days.min().date()), "last_day": str(days.max().date()),
        "n_features": {"P": len(feats_p), "A": len(feats_a), "new": len(new_cols)},
        "arms": {k: arm_metrics(v) for k, v in rows.items()},
        "rmse_all_hours": rmse_all,
        "vs_P": {
            "A": gain_vs(rows, "A", "P", with_p=True),
            "placebo": gain_vs(rows, "placebo", "P"),
        },
        "archive": archive_report(raw_frames, cols),
    }  # fmt: skip


# --------------------------------------------------------------------------- #
# Verdict and report
# --------------------------------------------------------------------------- #


def verdict(res: Mapping, p_other: float = 1.0) -> dict:
    """The pre-registered rule, applied mechanically. ``p_other``: one-sided p of the
    other hypothesis of the Holm family (H53, H54); 1.0 while it has no result."""
    g, plc = res["vs_P"]["A"], res["vs_P"]["placebo"]
    p_holm = holm({"self": g["p_one_sided"], "other": p_other})["self"]  # family m = 2
    halves = g["halves"]
    checks = {
        "gain_ge_1_5pct": bool(g["gain"] >= GAIN_MIN),
        "ci_excludes_0_and_p_holm": bool(g["ci"][0] > 0 and p_holm <= ALPHA_HOLM),
        "placebo_approx_0": bool(
            abs(plc["gain"]) < PLACEBO_MAX and plc["ci"][0] <= 0 <= plc["ci"][1]
        ),
        "crps_full_not_worse": bool(g["crps_gain"] >= 0),
        "coverage_in_band": bool(
            COVER_BAND[0] <= res["arms"]["A"]["cover"] <= COVER_BAND[1]
        ),
        "both_years_positive": bool(
            all(k in halves and halves[k][0] > 0 for k in ("2025", "2026"))
        ),
    }
    if all(checks.values()):
        label = "candidato a sombra prospectiva"
    elif g["ci"][1] < GAIN_MIN:
        label = "rejeitado"
    else:
        label = "inconclusivo"
    return {"verdict": label, "checks": checks, "p_holm": p_holm}


def render(res: Mapping, dec: Mapping, title: str, new_label: str) -> str:
    labels = {
        "P": "P, produção (GFS+IFS+ICON, 3 sítios)",
        "A": f"A, P + {new_label}",
        "placebo": "placebo (colunas novas com dias embaralhados)",
    }
    lines = [
        f"# {title}",
        "",
        f"{res['n_days']} dias ({res['first_day']} a {res['last_day']}), "
        f"{res['n_hours']} horas de dia (de {res['n_hours_all']}); linhas da janela "
        f"{res['rows_window']}, fora por buraco {res['rows_dropped']}; features P "
        f"{res['n_features']['P']}, A {res['n_features']['A']}.",
        "",
        "| braço | RMSE q50 de dia (MW) | ganho de RMSE vs P (IC 95 %) | "
        "CRPS completo (MW) | ganho CRPS completo vs P (IC 95 %) | "
        "cobertura 80 % (bruta) | largura (MW) | RMSE 24 h (MW) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, m in res["arms"].items():
        g = res["vs_P"].get(arm)
        gain = crps = "—"
        if g:
            gain = (
                f"{100 * g['gain']:+.2f} % ({100 * g['ci'][0]:+.2f}, "
                f"{100 * g['ci'][1]:+.2f})"
            )
            crps = (
                f"{100 * g['crps_gain']:+.2f} % ({100 * g['crps_ci'][0]:+.2f}, "
                f"{100 * g['crps_ci'][1]:+.2f})"
            )
        lines.append(
            f"| {labels[arm]} | {m['rmse']:.3f} | {gain} | {m['crps_full']:.3f} | "
            f"{crps} | "
            f"{m['cover']:.3f} ({m['cover_raw']:.3f}) | {m['width']:.1f} | "
            f"{res['rmse_all_hours'][arm]:.3f} |"
        )
    a = res["vs_P"]["A"]
    halves = "; ".join(
        f"{k}: {100 * h[0]:+.2f} % ({100 * h[1]:+.2f}, {100 * h[2]:+.2f})"
        for k, h in a["halves"].items()
    )
    lines += [
        "",
        f"A vs P: p unilateral {a['p_one_sided']:.4f}, Holm (m = 2) "
        f"{dec['p_holm']:.4f}; "
        f"CRPS de 3 pontos {100 * a['crps3_gain']:+.2f} %; por ano: {halves}.",
        "",
        "## Veredito",
        "",
        "```json",
        json.dumps(dict(dec), indent=1),
        "```",
        "",
    ]
    return "\n".join(lines)


TITLES = {
    "h53": (
        "NE solar: índices regionais de GHI e nuvem (experimento H53)",
        "27 índices regionais",
    ),
    "h54": (
        "NE solar: precipitação e ponto de orvalho (experimento H54)",
        "18 colunas (precipitação e orvalho)",
    ),
}


def results_path(hyp: str) -> Path:
    return OUT_DIR / f"{hyp}_results.json"


def report() -> dict:
    """Applies the verdict of each hypothesis that has a result, with the Holm family
    (a missing result counts p = 1), and writes the markdown of each."""
    res = {
        h: json.loads(results_path(h).read_text())
        for h in HYPOTHESES
        if results_path(h).exists()
    }
    out = {}
    for h, r in res.items():
        other = next((o for o in res if o != h), None)
        p_other = res[other]["vs_P"]["A"]["p_one_sided"] if other else 1.0
        dec = verdict(r, p_other)
        title, new_label = TITLES[h]
        text = render(r, dec, title, new_label)
        (OUT_DIR / f"{h}_report.md").write_text(text)
        out[h] = dec
        print(text)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("points", "fetch-h53", "fetch-h54", "evaluate", "report", "index"),
        required=True,
    )
    parser.add_argument("--hyp", choices=HYPOTHESES)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--siga-csv", type=Path, default=SIGA_CSV)
    parser.add_argument("--budget", type=float, default=BUDGET_CALLS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.stage == "points":
        siga = pd.read_csv(args.siga_csv, sep=";", dtype=str, encoding="utf-8")
        derived = select_points(siga)
        for p in derived:
            print(p)
        print("matches the pinned POINTS:", derived == list(POINTS))
        return 0
    if args.stage == "index":
        print("index files written:", build_index())
        return 0
    if args.stage == "fetch-h53":
        print(
            json.dumps(
                fetch("h53", RAW, locations(), VARS, budget=args.budget), indent=1
            )
        )
        return 0
    if args.stage == "fetch-h54":
        sites = [loc for loc in NE_LOCATIONS if loc.location_id in TECH_SITES["sol"]]
        print(
            json.dumps(
                fetch("h54", EXTRA_RAW, sites, EXTRA_VARIABLES, budget=args.budget),
                indent=1,
            )
        )
        return 0
    if args.stage == "evaluate":
        if not args.hyp:
            parser.error("--stage evaluate needs --hyp h53|h54")
        res = evaluate(Settings(), args.hyp, recompute=args.recompute)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        results_path(args.hyp).write_text(json.dumps(res, indent=1))
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
