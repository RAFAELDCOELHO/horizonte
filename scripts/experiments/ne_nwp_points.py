#!/usr/bin/env python
"""Do capacity-weighted regional NWP wind indices improve the NE wind D+1?

The hypothesis, the 18 points and their weights, the features, arms, windows,
calibration, metrics and the acceptance rule were committed BEFORE any data of the new
points was fetched or run: ``docs/results/ne_nwp_points.md``, section "Pre-registro"
(H50).
This script only applies them; the result is development evidence (2025-01..2026-10-12
was seen by many studies), promotion needs the prospective shadow (>= 90 days).

Harness reused as it is: ``operational_d1.build_d1_frame`` pieces (point-in-time gate),
``operational_d1.walk_forward`` / ``fit_month_model`` (NE recipe, train from 2024-03-01,
warm-up 2024-10, scored from 2025-01-01), the production calibrator through
``evaluation.probabilistic.dense_walk_forward`` (also the full CRPS grid), 7-day block
bootstrap. New here: the points, the regional indices (a ``NwpSpec`` per NWP model), the
placebo, the verdict.

    PYTHONPATH=src:scripts python scripts/experiments/ne_nwp_points.py --stage fetch
    PYTHONPATH=src:scripts python scripts/experiments/ne_nwp_points.py \
        --stage evaluate [--recompute]
    PYTHONPATH=src:scripts python scripts/experiments/ne_nwp_points.py \
        --stage points --siga-csv siga-empreendimentos-geracao.csv   # audits POINTS
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import nwp_cache
import pandas as pd
from aifs_d1 import crps_rows, gain_draws, holm, one_sided_p
from multi_nwp import shuffle_days
from multi_nwp_extend import read_cache
from operational_d1 import (
    BASE_FEATURES,
    CALIBRATOR,
    NWP_TRAIN_START,
    ONI_CACHE,
    TEST_START,
    cached_walk_forward,
    drop_nwp_gaps,
    load_generation,
    make_calibrator,
)

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.io import write_parquet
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
from data.sources.enso import fetch_oni
from data.sources.open_meteo import NWP_MODEL, NWP_VERSIONS, nwp_column
from evaluation.metrics import rmse
from evaluation.probabilistic import (
    DENSE_LEVELS,
    coverage_rate,
    crps_dense_per_obs,
    crps_quantile,
    dense_walk_forward,
)
from models.d1 import QUANTILES, block_bootstrap_skill

logger = logging.getLogger("ne_nwp_points")

VAR = "wind_speed_100m"
MODELS = (
    NWP_MODEL,
    "ecmwf_ifs025",
    "icon_global",
)  # production NE wind: GFS + IFS + ICON
EXTRA_MODELS = MODELS[1:]
CACHE = Path("data/operational/nwp_cache")
FIRST = date(2024, 3, 1)  # NWP_TRAIN_START: the wind_speed_100m archive start
REGIONS = ("n", "c", "s")
SITE_PREFIX = "idx_"

# Pre-registered (docs/results/ne_nwp_points.md). Do not change after seeing a result.
GAIN_MIN = 0.015
PLACEBO_MAX = 0.005
ALPHA_ONE_SIDED = 0.025  # == a two-sided 95 % interval excluding 0; Holm family m = 1
N_P = 10_000
CELL_DEG = 0.5
N_POINTS = 18
ENTRY_MAX = "2024-03-01"
NE_UFS = ("MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE", "BA")
OUT_DIR = Path("data/processed/ne_nwp_points")
RESULTS = Path("data/processed/ne_nwp_points_results.json")
REPORT = Path("data/processed/ne_nwp_points_report.md")


@dataclass(frozen=True, slots=True)
class Point:
    id: str
    region: str  # n: lat > -7.0 | c: -9.5 <= lat <= -7.0 | s: lat < -9.5
    uf: str
    name: str
    lat: float
    lon: float
    mw: float  # weight: fiscalized MW of the 0.5-degree cell (SIGA 2026-10-01)

    @property
    def location(self) -> Location:
        return Location(self.id, self.name, self.uf, self.lat, self.lon, NE_BBOX)


# fmt: off
POINTS: tuple[Point, ...] = (
    Point("wp01", "n", "RN", "João Câmara", -5.43, -36.01, 2843.0),
    Point("wp02", "n", "RN", "São Bento do Norte", -5.14, -35.93, 1510.3),
    Point("wp03", "n", "RN", "Serra do Mel", -5.09, -37.03, 1275.9),
    Point("wp04", "n", "RN", "Lajes", -5.82, -36.05, 1092.8),
    Point("wp05", "n", "PB", "Santa Luzia", -6.96, -36.84, 894.9),
    Point("wp06", "n", "RN", "Bodó", -5.99, -36.46, 843.3),
    Point("wp07", "n", "RN", "Pedro Avelino", -5.56, -36.33, 613.4),
    Point("wp08", "c", "PI", "Dom Inocêncio", -8.92, -41.63, 1195.2),
    Point("wp09", "c", "PI", "Caldeirão Grande do Piauí", -7.50, -40.67, 982.9),
    Point("wp10", "c", "PI", "Lagoa do Barro do Piauí", -8.64, -41.53, 897.0),
    Point("wp11", "c", "PI", "Curral Novo do Piauí", -7.97, -40.63, 711.6),
    Point("wp12", "s", "BA", "Gentio do Ouro", -11.05, -42.62, 1142.6),
    Point("wp13", "s", "BA", "Morro do Chapéu", -11.01, -41.36, 1090.6),
    Point("wp14", "s", "BA", "Sento Sé", -10.53, -41.51, 1047.9),
    Point("wp15", "s", "BA", "Caetité", -14.05, -42.63, 1026.5),
    Point("wp16", "s", "BA", "Sento Sé", -9.89, -41.02, 662.8),
    Point("wp17", "s", "BA", "Pindaí", -14.40, -42.60, 639.4),
    Point("wp18", "s", "BA", "Campo Formoso", -10.43, -40.51, 633.6),
)
# fmt: on


def region_of(lat: float) -> str:
    return "n" if lat > -7.0 else ("c" if lat >= -9.5 else "s")


def locations(points: Sequence[Point] = POINTS) -> list[Location]:
    return [p.location for p in points]


def index_site(region: str) -> str:
    return f"{SITE_PREFIX}{region}"


# --------------------------------------------------------------------------- #
# Points (the pre-registered rule, re-derivable from an ANEEL SIGA csv)
# --------------------------------------------------------------------------- #


def select_points(siga: pd.DataFrame) -> list[Point]:
    """The pre-registered rule applied to the SIGA ``empreendimentos`` table (raw
    columns, strings): operating wind in the NE with fiscalized power > 0 and entry
    <= 2024-03-01, 0.5-degree cells, the 18 largest, capacity-weighted centroids."""
    e = siga[
        (siga["SigTipoGeracao"] == "EOL") & (siga["DscFaseUsina"] == "Operação")
    ].copy()
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "."), errors="coerce")  # noqa: E731
    e["kw"] = num(e["MdaPotenciaFiscalizadaKw"])
    e["lat"] = num(e["NumCoordNEmpreendimento"])
    e["lon"] = num(e["NumCoordEEmpreendimento"])
    e["entry"] = pd.to_datetime(e["DatEntradaOperacao"], errors="coerce")
    e = e[(e["kw"] > 0) & e["SigUFPrincipal"].isin(NE_UFS)]
    e = e[(e["lat"].between(NE_BBOX.lat_min, NE_BBOX.lat_max))]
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
        Point(f"wp{i + 1:02d}", r.region, r.uf, r.name, r.lat, r.lon, r.mw)
        for i, r in enumerate(top.itertuples())
    ]  # fmt: skip


# --------------------------------------------------------------------------- #
# Regional indices
# --------------------------------------------------------------------------- #


def regional_index(
    frame: pd.DataFrame,
    points: Sequence[Point] = POINTS,
    versions: Sequence[int] = NWP_VERSIONS,
) -> pd.DataFrame:
    """Capacity-weighted mean of the points' ``wind_speed_100m_previous_dayN`` per
    region, N by N (the run version is chosen later, per hour, by the production
    rule). ``frame``: previous-runs cache of the points of ONE NWP model. A NaN in
    any point of a region/hour/version makes that index NaN: nothing is filled or
    renormalised. Shaped like a cache frame, ``location_id`` = ``idx_<region>``.
    The one-day-older run is kept when the frame has it (the live fetch does): the
    production rule takes it, per hour, where the scheduled run has a hole."""
    older = nwp_column(VAR, max(versions) + 1)  # versions: the week passes 1..7 (H139)
    cols = [nwp_column(VAR, n) for n in versions] + ([older] if older in frame else [])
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
    """One block per NWP: wind at the target hour for the three regional indices."""
    sites = tuple(index_site(r) for r in REGIONS)
    return [NwpSpec(idx[m], sites, ((VAR, "", 0),), m) for m in MODELS]


def index_features() -> list[str]:
    sites = [index_site(r) for r in REGIONS]
    return [
        name
        for m in MODELS
        for s in sites
        for name in nwp_feature_names(s, m, ((VAR, "", 0),))
    ]


def build_points_frame(
    settings: Settings,
    gen: pd.Series,
    nwp: pd.DataFrame,
    extra: Mapping[str, pd.DataFrame],
    idx: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """``(frame, features P, features A)`` of the NE wind: what
    ``operational_d1.build_frames`` builds plus the index blocks, behind the same
    point-in-time gate."""
    oni = fetch_oni(cache_path=ONI_CACHE)
    sites = TECH_SITES["eol"]
    first_day = gen.index.min().tz_localize(None).normalize() + pd.Timedelta(days=8)
    last_day = gen.index.max().tz_localize(None).normalize() - pd.Timedelta(days=1)
    days = pd.date_range(first_day, last_day, freq="D")
    grid = pd.date_range(
        gen.index.min(), gen.index.max() + pd.Timedelta(days=2), freq="1h"
    )
    frame, prov = build_d1_frame(
        gen, days, clearsky=clearsky_ghi(sites, grid), oni=oni, nwp=nwp,
        nwp_sites=sites, extra_nwp=dict(extra), nwp_specs=index_specs(idx),
    )  # fmt: skip
    assert_point_in_time(frame, prov)
    idx_cols = index_features()
    nwp_cols = [c for c in frame.columns if c.startswith(NWP_FEATURE_PREFIX)]
    assert set(idx_cols) <= set(nwp_cols), "index columns missing from the frame"
    feats_p = [*BASE_FEATURES, *[c for c in nwp_cols if c not in idx_cols]]
    return frame, feats_p, [*feats_p, *idx_cols]


# --------------------------------------------------------------------------- #
# Fetch (incremental cache, nwp_cache.sync) and quota
# --------------------------------------------------------------------------- #


def index_locations(points: Sequence[Point] = POINTS) -> list[Location]:
    """One ``Location`` per regional index (``idx_<region>``), at the weighted
    centroid of its points: the sites of the committed cache."""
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


def write_index(
    cache: Path, model: str, idx: pd.DataFrame, months: set[str] | None = None
) -> int:
    """``cache/<model>/idx_<r>/<YYYY-MM>.parquet`` (the layout of ``nwp_cache``);
    ``months``: only these (``YYYY-MM``), default all. Returns the files written."""
    label = pd.to_datetime(idx["timestamp"], utc=True).dt.strftime("%Y-%m")
    n = 0
    for (site, month), part in idx.groupby([idx["location_id"], label], sort=True):
        if months is None or month in months:
            write_parquet(part, Path(cache) / model / str(site) / f"{month}.parquet")
            n += 1
    return n


def sync_index(
    cache: Path = CACHE,
    *,
    first: date = FIRST,
    today: date | None = None,
    client: httpx.Client | None = None,
) -> dict[str, dict]:
    """Bring the committed index cache up to date; returns the cost per model
    (``requests``, ``days`` = location-days, ``calls`` = published-weight estimate).

    Same rule as ``nwp_cache.sync``: a month is rewritten while it is open (the previous
    and the current one) or missing; older months are never touched. The 18 points are
    fetched (``nwp_cache.sync`` into a scratch folder, from the first month needed on),
    reduced to the three regional indices, and only the index files are kept: the raw
    points (12 KB a month each) would be 26 MB in git, the indices 3 MB."""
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
                client=client, variables=(VAR,),
            )  # fmt: skip
            raw = nwp_cache.read(Path(tmp), model, locations())
        write_index(cache, model, regional_index(raw), {f"{m:%Y-%m}" for m in need})
    return cost


def fetch(*, cache: Path = CACHE, wait_s: int = 70, attempts: int = 12) -> dict:
    """``sync_index`` that waits out a rate-limit answer (the API's free tier) and
    retries; a month written is not fetched again."""
    started = time.time()
    with httpx.Client(timeout=180.0) as client:
        for attempt in range(1, attempts + 1):
            try:
                cost = sync_index(cache, client=client)
                break
            except SourceError as exc:
                logger.warning("attempt %d: %s -- wait %ds", attempt, exc, wait_s)
                time.sleep(wait_s)
        else:
            raise RuntimeError(f"still failing after {attempts} attempts")
    cost["_elapsed_s"] = round(time.time() - started)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fetch_cost.json").write_text(json.dumps(cost, indent=1))
    return cost


def read_index(cache: Path = CACHE) -> dict[str, pd.DataFrame]:
    """``{model: index frame}`` from the committed cache."""
    return {m: nwp_cache.read(cache, m, index_locations()) for m in MODELS}


def archive_report(idx: Mapping[str, pd.DataFrame]) -> dict:
    """Non-null share of the index columns per model since the training start."""
    out = {}
    for model, frame in idx.items():
        ts = pd.to_datetime(frame["timestamp"], utc=True)
        keep = ts >= NWP_TRAIN_START.tz_localize("America/Fortaleza")
        cols = [nwp_column(VAR, n) for n in NWP_VERSIONS]
        sub = frame.loc[keep.to_numpy(), cols]
        last = sub.notna().any(axis=1)[::-1].idxmax()
        out[model] = {
            "last_non_null": str(ts[last]),
            **{c: float(sub.loc[:last, c].notna().mean()) for c in cols},
        }
    return out


# --------------------------------------------------------------------------- #
# Walk-forward arms and scoring
# --------------------------------------------------------------------------- #


def finish(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Production calibrator over a raw walk-forward; also the aligned 99-level grid."""
    out, aligned, _ = dense_walk_forward(raw, make_calibrator(CALIBRATOR["eol"]))
    return out, aligned


def scored(
    arms: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> dict[str, pd.DataFrame]:
    """The same (issue day, hour) rows for every arm: scored period, observed target,
    an issued interval and a full grid in every arm. Dense levels sit in columns."""
    keyed = {}
    for name, (conf, aligned) in arms.items():
        a = conf.join(aligned.add_prefix("d"))
        ok = (a["issue_date"] >= TEST_START) & a["y"].notna() & a["conf_lo"].notna()
        ok &= aligned.notna().all(axis=1)
        keyed[name] = a[ok].set_index(["issue_date", "hour"])
    common = keyed["P"].index
    for a in keyed.values():
        common = common.intersection(a.index)
    return {k: a.loc[common].sort_index() for k, a in keyed.items()}


def dense_of(a: pd.DataFrame) -> np.ndarray:
    return a[[f"d{lv}" for lv in DENSE_LEVELS]].to_numpy(dtype=float)


def arm_metrics(a: pd.DataFrame) -> dict:
    y = a["y"].to_numpy()
    q = a[["q0.1", "q0.5", "q0.9"]].to_numpy()
    lo, hi = a["conf_lo"].to_numpy(), a["conf_hi"].to_numpy()
    return {
        "rmse": float(rmse(y, q[:, 1])),
        "crps_full": float(crps_dense_per_obs(y, dense_of(a)).mean()),
        "crps3": float(crps_quantile(y, q, QUANTILES)),
        "cover": float(coverage_rate(y, lo, hi)),
        "cover_raw": float(coverage_rate(y, q[:, 0], q[:, 2])),
        "width": float(np.mean(hi - lo)),
    }


def gain_vs(
    rows: Mapping[str, pd.DataFrame], arm: str, ref: str, *, with_p: bool = False
) -> dict:
    a, r = rows[arm], rows[ref]
    y = a["y"].to_numpy()
    days = a.index.get_level_values(0).to_numpy()
    point, lo, hi = block_bootstrap_skill(
        y, a["q0.5"].to_numpy(), r["q0.5"].to_numpy(), days
    )
    out = {"gain": float(point), "ci": [float(lo), float(hi)]}
    ca, cr = crps_dense_per_obs(y, dense_of(a)), crps_dense_per_obs(y, dense_of(r))
    out["crps_gain"] = float(1 - ca.mean() / cr.mean())
    cd = gain_draws(days, ca, cr, root=False, n_boot=1000)
    out["crps_ci"] = [float(v) for v in np.percentile(cd, [2.5, 97.5])]
    q = ["q0.1", "q0.5", "q0.9"]
    c3a, c3r = crps_rows(y, a[q].to_numpy()), crps_rows(y, r[q].to_numpy())
    out["crps3_gain"] = float(1 - c3a.mean() / c3r.mean())
    if with_p:
        sq_a, sq_r = (y - a["q0.5"].to_numpy()) ** 2, (y - r["q0.5"].to_numpy()) ** 2
        out["p_one_sided"] = one_sided_p(
            gain_draws(days, sq_a, sq_r, root=True, n_boot=N_P)
        )
    halves = {}
    split = np.datetime64("2026-01-01")
    for label, m in (("2025", days < split), ("2026", days >= split)):
        if m.sum() > 24 * 30:
            p2, lo2, hi2 = block_bootstrap_skill(
                y[m], a["q0.5"].to_numpy()[m], r["q0.5"].to_numpy()[m], days[m]
            )
            halves[label] = [float(p2), float(lo2), float(hi2)]
    out["halves"] = halves
    return out


def verdict(res: Mapping) -> dict:
    """The pre-registered rule, applied mechanically."""
    g, plc = res["vs_P"]["A"], res["vs_P"]["placebo"]
    p_holm = holm({"ne_eol": g["p_one_sided"]})["ne_eol"]  # family m = 1
    checks = {
        "gain_ge_1_5pct": bool(g["gain"] >= GAIN_MIN),
        "ci_excludes_0_and_p_holm": bool(g["ci"][0] > 0 and p_holm <= ALPHA_ONE_SIDED),
        "placebo_approx_0": bool(
            abs(plc["gain"]) < PLACEBO_MAX and plc["ci"][0] <= 0 <= plc["ci"][1]
        ),
        "crps_full_not_worse": bool(g["crps_gain"] >= 0),
    }
    if all(checks.values()):
        label = "candidato a sombra prospectiva"
    elif g["ci"][1] < GAIN_MIN:
        label = "rejeitado"
    else:
        label = "inconclusivo"
    return {"verdict": label, "checks": checks, "p_holm": p_holm}


def evaluate(settings: Settings, *, recompute: bool) -> dict:
    gen = load_generation(settings, "eol")
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_MODELS}
    idx = read_index()
    frame, feats_p, feats_a = build_points_frame(settings, gen, nwp, extra, idx)
    n_before = int(frame["issue_date"].ge(NWP_TRAIN_START).sum())
    window, dropped = drop_nwp_gaps(frame, feats_a, label="ne_eol_points")
    # Rows before the archive start have no NWP at all: they never train and must not
    # be shuffled into the placebo (a NaN day swapped into 2024+ would break it).
    window = window[window["issue_date"] >= NWP_TRAIN_START].reset_index(drop=True)
    cols = index_features()
    placebo = shuffle_days(window, cols)  # the same permutation in the 9 columns
    window = pd.concat([window, placebo], axis=1)
    feats_plc = [*feats_p, *placebo.columns]
    raws = {
        name: cached_walk_forward(
            settings,
            f"points_{name}",
            window,
            feats,
            NWP_TRAIN_START,
            recompute=recompute,
        )
        for name, feats in (("P", feats_p), ("A", feats_a), ("placebo", feats_plc))
    }
    rows = scored({k: finish(r) for k, r in raws.items()})
    days = rows["P"].index.get_level_values(0)
    res = {
        "rows_window": len(window), "rows_dropped": dropped, "rows_before": n_before,
        "n_hours": int(len(rows["P"])), "n_days": int(days.nunique()),
        "first_day": str(days.min().date()), "last_day": str(days.max().date()),
        "n_features": {"P": len(feats_p), "A": len(feats_a)},
        "arms": {k: arm_metrics(v) for k, v in rows.items()},
        "vs_P": {
            "A": gain_vs(rows, "A", "P", with_p=True),
            "placebo": gain_vs(rows, "placebo", "P"),
        },
        "archive": archive_report(idx),
    }  # fmt: skip
    res["decision"] = verdict(res)
    return res


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def render(res: Mapping) -> str:
    labels = {
        "P": "P, produção (GFS+IFS+ICON, 3 sítios)",
        "A": "A, P + 9 índices regionais",
        "placebo": "placebo (índices com dias embaralhados)",
    }
    lines = [
        "# NE eólica: índices regionais de NWP (experimento)",
        "",
        f"{res['n_days']} dias ({res['first_day']} a {res['last_day']}), "
        f"{res['n_hours']} horas; linhas da janela {res['rows_window']}, fora por "
        f"buraco {res['rows_dropped']}; features P {res['n_features']['P']}, "
        f"A {res['n_features']['A']}.",
        "",
        "| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS completo (MW) | "
        "ganho CRPS completo vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |",
        "|---|---|---|---|---|---|---|",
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
            f"{crps} | {m['cover']:.3f} ({m['cover_raw']:.3f}) | {m['width']:.1f} |"
        )
    a, d = res["vs_P"]["A"], res["decision"]
    halves = "; ".join(
        f"{k}: {100 * h[0]:+.2f} % ({100 * h[1]:+.2f}, {100 * h[2]:+.2f})"
        for k, h in a["halves"].items()
    )
    lines += [
        "",
        f"A vs P: p unilateral {a['p_one_sided']:.4f}, Holm (m = 1) {d['p_holm']:.4f}; "
        f"CRPS de 3 pontos {100 * a['crps3_gain']:+.2f} %; por ano: {halves}.",
        "",
        "## Veredito",
        "",
        "```json",
        json.dumps(d, indent=1),
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("fetch", "evaluate", "points"), required=True
    )
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--siga-csv", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.stage == "points":
        if not args.siga_csv:
            parser.error("--stage points needs --siga-csv")
        siga = pd.read_csv(args.siga_csv, sep=";", dtype=str, encoding="utf-8")
        derived = select_points(siga)
        for p in derived:
            print(p)
        print("matches the pinned POINTS:", derived == list(POINTS))
        return 0
    if args.stage == "fetch":
        print(
            json.dumps(
                {"cost": fetch(), "archive": archive_report(read_index())}, indent=1
            )
        )
        return 0
    res = evaluate(Settings(), recompute=args.recompute)
    text = render(res)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    RESULTS.write_text(json.dumps(res, indent=1))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
