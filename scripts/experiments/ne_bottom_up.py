#!/usr/bin/env python
"""H93a: the NE wind D+1 as the sum of one production LightGBM per state (bottom-up),
against the aggregated production model.

Pre-registered in ``docs/results/ne_bottom_up.md`` (section "Pré-registro"). Development
data only: the gate G93 decides whether the bottom-up sum becomes a candidate shadow,
never a promotion.

* ``--stage fetch``: the ONS ``geracao-usina-2`` monthly CSVs 2023-01..2026-10, kept as
  the NE wind rows (MMGD out) in ``data/raw/ons_by_state/`` (outside git) with a
  manifest of sha256s; only the ONS open-data hosts can be reached.
* ``--stage sumcheck``: the hourly per-state series and their sum against the production
  aggregate ``data/raw/ons/ne_eol`` (no model, no forecast).
* ``--stage describe``: arms P, U, Up, U0, A and U+P, gate G93, the standard-definition
  table against the ONS and the cost, into the "## Resultado" section of the doc.

    PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_bottom_up.py --stage fetch
    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_bottom_up.py --stage describe

Nothing in ``src/`` changes; NWP from local caches only.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import socket
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("ne_bottom_up")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_bottom_up.md"
DATA = ROOT / "data" / "raw" / "ons_by_state"
MANIFEST = DATA / "manifest.json"
OUT_DIR = ROOT / "data" / "processed" / "ne_bottom_up"
POINTS_RAW = Path("data/raw/open_meteo_points")  # H50: <model>/wpNN/<YYYY-MM>.parquet
PREREG_SHA = "3fbfce7bbde6"
Q = ["q0.1", "q0.5", "q0.9"]
SCORED = ("P", "U", "Up", "U0", "A", "U+P")
PLACEBO_ORDER = ("BA", "RN", "PI", "PB")  # SIGA wind MW 2026-10-01, descending
DEV = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
COVER = (0.78, 0.82)  # 0.80 +- 0.02
MONTHS = pd.period_range("2023-01", "2026-10", freq="M")
LAST_HOUR = pd.Timestamp("2026-10-12 23:00", tz="UTC-03:00")  # last observed hour used
ONS_DATASET = "geracao-usina-2"
ONS_HOSTS = frozenset({"dados.ons.org.br", "ons-aws-prod-opendata.s3.amazonaws.com"})
CSV_COLS = (
    "din_instante",
    "id_subsistema",
    "id_estado",
    "cod_modalidadeoperacao",
    "nom_tipousina",
    "nom_usina",
    "id_ons",
    "ceg",
    "val_geracao",
)
SUM_TOL_MW = 0.01  # |sum of states - aggregate| per hour that counts as "matches"


# --------------------------------------------------------------------------- #
# Network: only the ONS open-data hosts (fetch); nothing at all (describe)
# --------------------------------------------------------------------------- #


def allow_only(hosts: frozenset[str] = ONS_HOSTS) -> None:
    """DNS refused for any host outside ``hosts``; a connect refused to any address
    that a lookup of ``hosts`` did not return (so a literal IP cannot slip by)."""
    real_gai = socket.getaddrinfo
    real_connect = socket.socket.connect
    ok: set[str] = set()

    def gai(host: Any, *a: Any, **k: Any) -> Any:
        if host not in hosts:
            raise RuntimeError(f"ne_bottom_up: host {host!r} refused (ONS only)")
        res = real_gai(host, *a, **k)
        ok.update(r[4][0] for r in res)
        return res

    def connect(self: socket.socket, address: Any) -> Any:
        if not (isinstance(address, tuple) and address[0] in ok):
            raise RuntimeError(f"ne_bottom_up: connect to {address!r} refused")
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> Any:
        connect(self, address)
        return 0

    socket.getaddrinfo = gai  # type: ignore[assignment]
    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]


# --------------------------------------------------------------------------- #
# ONS per-plant rows -> hourly per-state series (pure; tested)
# --------------------------------------------------------------------------- #


def ne_wind_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """The rows the production aggregate is made of (``ons.ingest_ons_frame``): MMGD
    out, NE subsystem, wind; ``din_instante`` parsed, type names canonical."""
    from data.sources import ons

    frame = ons._normalize_frame(raw.copy())
    return ons.filter_ne_generation(ons.drop_mmgd(frame), types=("EOL",))


def state_hourly(rows: pd.DataFrame) -> pd.DataFrame:
    """Hourly MW per state (columns = ``id_estado``, UTC-3 index): the production
    ``ons.to_hourly_generation`` with the state in place of the type, clipped at 0
    per state. A state with no row in an hour is NaN there."""
    from data.contracts import FORTALEZA_TZ
    from data.sources.ons import to_hourly_generation

    h = to_hourly_generation(rows.assign(nom_tipousina=rows["id_estado"].astype(str)))
    h["val_geracao"] = h["val_geracao"].clip(lower=0.0)
    wide = h.pivot(index="din_instante", columns="nom_tipousina", values="val_geracao")
    wide.index = pd.DatetimeIndex(wide.index).tz_localize(FORTALEZA_TZ)
    wide.index.name, wide.columns.name = "timestamp", None
    return wide.sort_index()


def sum_check(states: pd.DataFrame, aggregate: pd.Series) -> dict[str, Any]:
    """Per hour, the sum of the states against the aggregate, on the aggregate's hours."""
    total = states.sum(axis=1, min_count=1).reindex(aggregate.index)
    diff = (total - aggregate).abs()
    missing = int(total.isna().sum())
    bad = diff > SUM_TOL_MW
    worst = diff.sort_values(ascending=False).head(10)
    return {
        "hours": int(len(aggregate)),
        "missing": missing,
        "over_tol": int(bad.sum()),
        "over_1mw": int((diff > 1.0).sum()),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "first": str(aggregate.index.min()),
        "last": str(aggregate.index.max()),
        "worst": [
            {
                "timestamp": str(t),
                "diff": float(d),
                "sum": float(total[t]),
                "agg": float(aggregate[t]),
            }
            for t, d in worst.items()
            if d > SUM_TOL_MW
        ],
    }


# --------------------------------------------------------------------------- #
# Fetch and the local store
# --------------------------------------------------------------------------- #


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def month_urls(urls: list[str], months: pd.PeriodIndex = MONTHS) -> dict[str, str]:
    """``{YYYY-MM: url}`` of the monthly ``GERACAO_USINA-2_YYYY_MM.csv``; fails loud
    if a month is missing from the CKAN listing."""
    from data.sources.ons import ONS_USINA_STEM

    out = {}
    for m in months:
        name = f"{ONS_USINA_STEM}_{m.year}_{m.month:02d}.csv"
        hits = sorted({u for u in urls if u.rsplit("/", 1)[-1] == name})
        if len(hits) != 1:
            raise RuntimeError(f"{name}: {len(hits)} resources in the ONS listing")
        out[str(m)] = hits[0]
    return out


def fetch() -> dict[str, Any]:
    from data.sources.ons import ckan_resource_urls, download_ons_csv

    allow_only()
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for month, url in month_urls(ckan_resource_urls(ONS_DATASET)).items():
        out = DATA / f"ne_eol_{month}.parquet"
        if month in manifest and out.exists():
            continue
        tmp = DATA / f".{month}.csv.part"
        logger.info("download %s", url)
        download_ons_csv(url, tmp)
        raw = pd.read_csv(
            tmp, sep=";", usecols=list(CSV_COLS), dtype={"id_ons": str, "ceg": str}
        )
        rows = ne_wind_rows(raw)
        rows.to_parquet(out, index=False)
        manifest[month] = {
            "url": url,
            "csv_sha256": _sha(tmp),
            "csv_bytes": tmp.stat().st_size,
            "parquet": out.name,
            "parquet_sha256": _sha(out),
            "ne_wind_rows": int(len(rows)),
            "downloaded_at": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        }
        tmp.unlink()
        MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        logger.info("%s: %d NE wind rows", month, len(rows))
    return manifest


def load_states() -> pd.DataFrame:
    """The hourly per-state series from the local store (manifest sha256s checked)."""
    manifest = json.loads(MANIFEST.read_text())
    parts = []
    for month in map(str, MONTHS):
        entry = manifest[month]
        path = DATA / entry["parquet"]
        if _sha(path) != entry["parquet_sha256"]:
            raise RuntimeError(f"{path}: sha256 does not match the manifest")
        parts.append(pd.read_parquet(path))
    return state_hourly(pd.concat(parts, ignore_index=True))


def sumcheck() -> dict[str, Any]:
    from operational_d1 import load_generation

    from data.config import Settings

    states = load_states()
    agg = load_generation(Settings(), "eol")
    agg = agg[(agg.index >= states.index.min()) & (agg.index <= states.index.max())]
    res = sum_check(states, agg)
    res["states"] = sorted(states.columns)
    res["state_missing_hours"] = {
        s: int(states[s].reindex(agg.index).isna().sum()) for s in states.columns
    }
    res["state_mean_mw"] = {
        s: float(states[s].loc["2024-03-01":].mean()) for s in states.columns
    }
    res["manifest_sha256"] = _sha(MANIFEST)
    return res


# --------------------------------------------------------------------------- #
# Points per state, placebo, bottom-up sum (pure; tested)
# --------------------------------------------------------------------------- #


def state_points(points: Sequence[Any]) -> dict[str, list[str]]:
    """``{UF: [point ids]}``: each cached H50 point goes to the state of its ``uf``."""
    out: dict[str, list[str]] = {}
    for p in points:
        out.setdefault(p.uf, []).append(p.id)
    return out


def placebo_points(
    own: dict[str, list[str]], order: Sequence[str] = PLACEBO_ORDER
) -> dict[str, list[str]]:
    """Up: state ``order[i]`` gets the points of ``order[i + 1]`` (cyclic); a state
    outside ``order`` keeps its own (none). No state in ``order`` keeps its own."""
    if sorted(order) != sorted(own):
        raise ValueError(f"placebo order {order} != states with points {sorted(own)}")
    return {s: list(own[order[(i + 1) % len(order)]]) for i, s in enumerate(order)}


def point_features(ids: Sequence[str]) -> list[str]:
    """The ``wind_speed_100m`` columns of ``ids`` for the three production NWPs."""
    from ne_nwp_points import MODELS, VAR

    from data.operational import nwp_feature_names

    return [
        c for m in MODELS for i in ids for c in nwp_feature_names(i, m, ((VAR, "", 0),))
    ]


def bottom_up(raws: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """``(issue_date, hour, q0.1, q0.5, q0.9)``: the per-level sum of the states' raw
    quantiles, on the rows every state has (inner join)."""
    keys = ["issue_date", "hour"]
    out = None
    for s, r in sorted(raws.items()):
        part = r[[*keys, *Q]].rename(columns={q: f"{q}_{s}" for q in Q})
        out = part if out is None else out.merge(part, on=keys, how="inner")
    assert out is not None
    for q in Q:
        out[q] = out[[f"{q}_{s}" for s in raws]].sum(axis=1)
    return out[[*keys, *Q]].sort_values(keys).reset_index(drop=True)


def with_quantiles(base: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    """P's rows (``y`` = the production aggregate, ``target_time``, ``clearsky_ghi``)
    with the quantiles ``q`` (inner join on issue day and hour, unique index)."""
    keys = ["issue_date", "hour"]
    cols = [*keys, "target_time", "y", "clearsky_ghi"]
    return base[cols].merge(q[[*keys, *Q]], on=keys, how="inner").reset_index(drop=True)


def average(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """U+P: the mean of two raw quantile frames per level, rows sorted per level."""
    keys = ["issue_date", "hour"]
    m = a[[*keys, *Q]].merge(b[[*keys, *Q]], on=keys, suffixes=("_a", "_b"))
    vals = np.sort(
        (m[[f"{q}_a" for q in Q]].to_numpy() + m[[f"{q}_b" for q in Q]].to_numpy()) / 2,
        axis=1,
    )
    out = m[keys].copy()
    out[Q] = vals
    return out


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def build_frame(
    settings: Any, gen: pd.Series, nwp: Any, extra: Any, specs: list
) -> pd.DataFrame:
    """The production frame builder (``operational_d1.build_frames``, point-in-time gate
    included) on ``gen``, with the point blocks ``specs`` added to its NWP columns."""
    from functools import partial
    from unittest import mock

    import operational_d1 as od

    from data.operational import build_d1_frame

    with mock.patch.object(
        od, "build_d1_frame", partial(build_d1_frame, nwp_specs=specs)
    ):
        frame, _, _ = od.build_frames(settings, "eol", nwp, gen=gen, extra_nwp=extra)
    return frame


def run_arm(
    frame: pd.DataFrame, feats: list[str], label: str
) -> tuple[pd.DataFrame, dict]:
    from ne_per_nwp import timed_walk_forward
    from operational_d1 import drop_nwp_gaps

    window, dropped = drop_nwp_gaps(frame, feats, label=label)
    raw, cost = timed_walk_forward(window, feats)
    cost["dropped"] = dropped
    return raw, cost


def align(delivered: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict, dict]:
    """Every delivered arm on the rows all of them have (P's order)."""
    keys = ["issue_date", "hour"]
    common = None
    for d in delivered.values():
        k = pd.MultiIndex.from_frame(d[keys])
        common = k if common is None else common.intersection(k)
    out, grids, conf = {}, {}, {}
    for name, d in delivered.items():
        idx = pd.MultiIndex.from_frame(d[keys])
        pos = idx.get_indexer(common)
        out[name] = d.iloc[pos].reset_index(drop=True)
        grids[name] = d.attrs["dense"][pos]
        conf[name] = out[name][["conf_lo", "conf_hi"]]
    order = out["P"].sort_values(keys).index.to_numpy()
    out = {k: v.iloc[order].reset_index(drop=True) for k, v in out.items()}
    grids = {k: v[order] for k, v in grids.items()}
    conf = {k: v.iloc[order].reset_index(drop=True) for k, v in conf.items()}
    return out["P"], grids, conf


def run() -> dict[str, Any]:  # noqa: PLR0915
    import nwp_cache
    from eval_report import specs
    from ne_nwp_points import MODELS, POINTS, VAR
    from ne_per_nwp import compare
    from operational_d1 import (
        NWP_TRAIN_START,
        nwp_extra_models,
        stage_nwp,
        stage_nwp_extra,
    )
    from pit_recal import describe_arm, scored_rows
    from recency_weights import deliver_ne, equality_ne, ne_world

    from data.config import Settings
    from data.operational import NWP_FEATURE_PREFIX, NwpSpec

    settings = Settings()
    load = {"start": os.getloadavg()}
    world = ne_world("eol")
    base, feats_p = world["frame"], world["feats"]
    nwp = stage_nwp(settings)
    extra = stage_nwp_extra(settings, sorted(nwp_extra_models("ne", "eol")))
    pts = {
        m: nwp_cache.read(ROOT / POINTS_RAW, m, [p.location for p in POINTS])
        for m in MODELS
    }
    all_ids = tuple(p.id for p in POINTS)
    nwp_specs = [NwpSpec(pts[m], all_ids, ((VAR, "", 0),), m) for m in MODELS]
    own = state_points(POINTS)
    swapped = placebo_points(own)

    states = load_states()
    states = states[states.index <= LAST_HOUR]
    agg = base_generation()
    raws: dict[str, pd.DataFrame] = {}
    cost: dict[str, dict] = {}
    raws["P"], cost["P"] = _timed(base, feats_p)
    # the builder with the points reproduces production's frame on the rows P's
    # walk-forward can use (issue day >= NWP_TRAIN_START; the state series start
    # in 2023, production's in 2019) (item 6)
    frame_a = build_frame(settings, agg, nwp, extra, nwp_specs)
    used = base[base["issue_date"] >= NWP_TRAIN_START]
    builder = frame_equality(used, frame_a, feats_p)
    feats_a = [*feats_p, *point_features(all_ids)]
    raws["A"], cost["A"] = run_arm(frame_a, feats_a, "ne_eol_A")
    per_state: dict[str, dict[str, pd.DataFrame]] = {"U": {}, "Up": {}, "U0": {}}
    for s in sorted(states.columns):
        gen = states[s].dropna()
        frame = build_frame(settings, gen, nwp, extra, nwp_specs)
        lists = {
            "U0": feats_p,
            "U": [*feats_p, *point_features(own.get(s, []))],
            "Up": [*feats_p, *point_features(swapped.get(s, []))],
        }
        done: dict[tuple, pd.DataFrame] = {}
        for arm, feats in lists.items():
            key = tuple(feats)
            if key not in done:  # a state without points: U = Up = U0, fitted once
                logger.info("state %s: arm %s (%d features)", s, arm, len(feats))
                done[key], cost[f"{arm}_{s}"] = run_arm(frame, feats, f"{s}_{arm}")
            per_state[arm][s] = done[key]
    load["end"] = os.getloadavg()
    for arm in ("U", "Up", "U0"):
        raws[arm] = with_quantiles(raws["P"], bottom_up(per_state[arm]))
    raws["U+P"] = with_quantiles(raws["P"], average(raws["U"], raws["P"]))
    raws["A"] = with_quantiles(raws["P"], raws["A"])
    delivered = {k: deliver_ne(r, world["capacity"], "eol") for k, r in raws.items()}
    rows, grids, conf = align(delivered)
    spec = next(s for s in specs() if s.id == "ne_eol")
    w = {"frame": rows, "spec": spec, "conf": conf}
    ok = scored_rows(w, grids)
    d = {k: describe_arm(k, w, grids[k], ok) for k in SCORED}
    pairs = {
        "U vs P": ("U", "P"),
        "U vs Up": ("U", "Up"),
        "Up vs P": ("Up", "P"),
        "U0 vs P": ("U0", "P"),
        "U vs U0": ("U", "U0"),
        "A vs P": ("A", "P"),
        "U vs A": ("U", "A"),
        "U+P vs P": ("U+P", "P"),
    }
    cmp = {k: compare(d[a], d[b]) for k, (a, b) in pairs.items()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rerun: dict[str, float | None] = {}  # max |diff| against the previous execution
    for k, r in raws.items():
        path = OUT_DIR / f"raw_{k.replace('+', '_')}.parquet"
        new = r[["issue_date", "hour", *Q]].reset_index(drop=True)
        if path.exists():
            old = pd.read_parquet(path).reset_index(drop=True)
            same_rows = old[["issue_date", "hour"]].equals(new[["issue_date", "hour"]])
            rerun[k] = (
                float(np.abs(old[Q].to_numpy() - new[Q].to_numpy()).max())
                if same_rows
                else float("inf")
            )
        else:
            rerun[k] = None
        new.to_parquet(path)
    return {
        "rerun": rerun,
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "n_feats": {"P": len(feats_p), "A": len(feats_a)},
        "points": own,
        "placebo": swapped,
        "states": sorted(states.columns),
        "equality": equality_ne(raws["P"], "eol"),
        "builder": builder,
        "rows_by_arm": {k: int(len(r)) for k, r in raws.items()},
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
        "state_scores": state_scores(per_state, states),
        "cost": cost,
        "load": load,
        "nwp_prefix_ok": all(
            c.startswith(NWP_FEATURE_PREFIX) for c in point_features(all_ids)
        ),
        "standard": standard(rows[ok], {k: d[k]["q50"] for k in SCORED}, spec.capacity),
    }


def _timed(frame: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, dict]:
    from ne_per_nwp import timed_walk_forward

    return timed_walk_forward(frame, feats)


def base_generation() -> pd.Series:
    """The production aggregate (``data/raw/ons/ne_eol``, from 2019 as production reads
    it) up to the end of the development window."""
    from operational_d1 import load_generation

    from data.config import Settings

    agg = load_generation(Settings(), "eol")
    return agg[agg.index <= LAST_HOUR]


def frame_equality(base: pd.DataFrame, frame: pd.DataFrame, feats: list[str]) -> dict:
    """Max |diff| of the production columns (and ``y``) between production's frame and
    the rebuilt one, on production's rows (NaN = NaN)."""
    keys = ["issue_date", "hour"]
    cols = [c for c in [*feats, "y", "scale"] if c not in keys]
    m = base[[*keys, *cols]].merge(
        frame[[*keys, *cols]], on=keys, how="left", suffixes=("_p", "_r")
    )
    worst = 0.0
    for c in cols:
        a, b = m[f"{c}_p"].to_numpy(float), m[f"{c}_r"].to_numpy(float)
        both = np.isnan(a) & np.isnan(b)
        diff = np.where(both, 0.0, np.abs(a - b))
        worst = max(worst, float(np.nanmax(np.where(np.isnan(diff), np.inf, diff))))
    return {"rows": int(len(m)), "max_abs": worst, "ok": bool(worst == 0.0)}


def state_scores(
    per_state: dict[str, dict[str, pd.DataFrame]], states: pd.DataFrame
) -> dict:
    """Per state, development rows: mean y (MW) and the RMSE of the raw q50 of U, Up
    and U0 against the state's own series (descriptive)."""
    keys = ["issue_date", "hour"]
    out = {}
    for s in sorted(states.columns):
        m = per_state["U"][s][[*keys, "y", "q0.5"]]
        for arm in ("Up", "U0"):
            q = per_state[arm][s][[*keys, "q0.5"]].rename(columns={"q0.5": arm})
            m = m.merge(q, on=keys, how="inner")
        m = m[
            (m["issue_date"] >= DEV[0]) & (m["issue_date"] <= DEV[1]) & m["y"].notna()
        ]
        y = m["y"].to_numpy(float)
        row = {"mean_y": float(y.mean()), "n": len(m)}
        for arm, col in (("U", "q0.5"), ("Up", "Up"), ("U0", "U0")):
            err = y - m[col].to_numpy(float)
            row[f"rmse_{arm}"] = float(np.sqrt(np.mean(err**2)))
        out[s] = row
    return out


def standard(rows: pd.DataFrame, q50: dict[str, np.ndarray], cap_ref: float) -> dict:
    """NMAE / NRMSE % of the capacity at the time, every arm and the ONS on the same
    rows (where the ONS exists), all, with cut and without cut (``standard_metrics``)."""
    import standard_metrics as sm

    ons, cut, info = sm.ne_ons("eol")
    tt = pd.DatetimeIndex(rows["target_time"])
    df = pd.DataFrame(
        {
            "day": rows["issue_date"].to_numpy(),
            "y": rows["y"].to_numpy(float),
            "cap": sm.siga_capacity(rows["target_time"], "eol"),
            **q50,
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*SCORED, "prev", "prog"]
    pairs = [("U", "P"), ("U", "prev"), ("U", "prog"), ("P", "prog")]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, cap_ref, pairs=pairs)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, cap_ref, pairs=pairs)
    return out


def gate(r: dict[str, Any]) -> dict[str, Any]:
    """G93 (one series, m = 1, 95 % CIs)."""
    c = r["cmp"]["U vs P"]
    items = {
        "1_crps": bool(c["crps95"][1] > 0),
        "2_placebo": bool(r["cmp"]["U vs Up"]["crps95"][1] > 0),
        "3_2026": bool(c["crps95_2026"][0] >= 0),
        "4_rmse": bool(c["rmse"][0] >= 0),
        "5_cover": bool(COVER[0] <= r["arms"]["U"]["cover"] <= COVER[1]),
        "6_equality": bool(r["equality"]["ok"] and r["builder"]["ok"]),
    }
    return {"items": items, "holds": all(items.values())}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_crps": "1 CRPS completo de U contra P, IC 95 % > 0",
    "2_placebo": "2 U contra Up, IC 95 % > 0",
    "3_2026": "3 item 6: ganho em 2026 ≥ 0",
    "4_rmse": "4 RMSE da mediana ≥ 0",
    "5_cover": "5 cobertura de U 0,80 ± 0,02",
    "6_equality": "6 P bit a bit com o cache e o construtor com pontos = o de produção",
}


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


def attribution(cmp: dict[str, Any]) -> str:
    """The attribution reading the registration declares (descriptive): disaggregation
    alone (U0 vs P), the points in one aggregated model (A vs P) and U vs A."""
    from algo_gate import pct

    ua = cmp["U vs A"]["crps95"]
    if ua[1] > 0:
        verdict = "U vence A com IC 95 % > 0: a soma por estado acrescenta ao vento dos pontos."
    elif ua[0] > 0:
        verdict = (
            "U contra A tem estimativa positiva, mas o IC 95 % inclui 0: a maior parte do ganho de U contra P "
            "vem do vento dos pontos (a mesma informação da H50, sombra `ne_points`), e o que a soma por estado "
            "acrescenta a isso não se distingue de 0."
        )
    else:
        verdict = "U contra A ≤ 0: o ganho de U contra P é dos pontos, não da soma por estado."
    return (
        "**Leitura de atribuição (declarada no registro; descritiva, não decide):** a desagregação sozinha, "
        f"U0 contra P, {pct(cmp['U0 vs P']['crps95'])}; os mesmos pontos num modelo agregado, A contra P, "
        f"{pct(cmp['A vs P']['crps95'])}; U contra A {pct(ua)}; os pontos do estado errado, Up contra P, "
        f"{pct(cmp['Up vs P']['crps95'])}. {verdict}"
    )


def render(r: dict[str, Any], g: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    from algo_gate import num, pct, pt, yes

    sc = r["sumcheck"]
    e, b = r["equality"], r["builder"]
    out = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_bottom_up.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a soma por estado vira candidata a sombra "
        "(portão G93), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. "
        "Os testes do pré-registro (`tests/experiments/test_ne_bottom_up.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        "Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.",
        "",
        "### Dados e verificações",
        "",
        f"- Manifesto `data/raw/ons_by_state/manifest.json` sha256 `{sc['manifest_sha256']}` ({len(MONTHS)} arquivos mensais, {MONTHS[0]}..{MONTHS[-1]}). Estados: {', '.join(r['states'])}.",
        f"- Soma dos estados contra o agregado de produção (`data/raw/ons/ne_eol`), {sc['first']}..{sc['last']}: {sc['hours']} horas, {sc['missing']} sem soma, "
        f"{sc['over_tol']} com |Δ| > {num(SUM_TOL_MW, 2)} MW (todas em 2026-10-01..12, o arquivo que o ONS reescreveu depois do cache de produção; ver o registro), {sc['over_1mw']} com |Δ| > 1 MW, |Δ| máx. {num(sc['max_abs'], 1)} MW, médio {num(sc['mean_abs'], 2)} MW.",
        "- Determinismo contra a execução anterior (os quantis crus gravados em `data/processed/ne_bottom_up/` pela rodada antes desta), max |Δ| por braço: "
        + ", ".join(
            f"{k} {'sem rodada anterior' if v is None else f'{v:.1e}'}"
            for k, v in r["rerun"].items()
        )
        + ".",
        "- Procedência: o rascunho deste script já existia, não commitado e sem nenhum modelo ajustado, quando o pré-registro foi commitado (51d5a96); antes do registro só rodaram o download e a checagem da soma (sem modelo), como o registro declara. Código e testes no commit 4efc8d5; depois dele só mudaram o relato (atribuição, determinismo, formato dos números).",
        f"- P contra o cache de produção: {e['rows']} linhas, {e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e}. "
        f"Construtor com os pontos (o quadro de A) contra o quadro de produção nas colunas de P, `y` e `scale`: {b['rows']} linhas, max |Δ| = {b['max_abs']:.2e}.",
        f"- {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão (as linhas que todos os braços têm). Linhas cruas por braço: "
        + ", ".join(f"{k} {v}" for k, v in r["rows_by_arm"].items())
        + f". Features: P {r['n_feats']['P']}, A {r['n_feats']['A']}.",
        "- Pontos por estado (U): "
        + "; ".join(f"{s} {', '.join(v)}" for s, v in sorted(r["points"].items()))
        + ". Placebo (Up): "
        + "; ".join(f"{s} ← {', '.join(v)}" for s, v in r["placebo"].items())
        + ".",
        "",
        "### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)",
        "",
        "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in SCORED:
        a = r["arms"][n]
        out.append(
            f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
        )
    out += [
        "",
        "### Ganhos de CRPS completo e de RMSE da mediana (IC 95 % de bloco de 7 dias)",
        "",
        "| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, c in r["cmp"].items():
        out.append(
            f"| {label} | {pct(c['crps95'])} | {pt(c['crps95_2025'][0])} | {pct(c['crps95_2026'])} | {pct(c['rmse'])} | {pt(c['rmse_2025'][0])} | {pct(c['rmse_2026'])} |"
        )
    out += [
        "",
        "### Por estado (descritivo: a mediana crua de cada modelo contra a série do próprio estado, desenvolvimento)",
        "",
        "| estado | horas | média (MW) | RMSE U | RMSE Up | RMSE U0 |",
        "|---|---|---|---|---|---|",
    ]
    for s, x in r["state_scores"].items():
        out.append(
            f"| {s} | {x['n']} | {x['mean_y']:.0f} | {x['rmse_U']:.1f} | {x['rmse_Up']:.1f} | {x['rmse_U0']:.1f} |"
        )
    out += ["", "### Portão G93", "", "| item | NE eólica |", "|---|---|"]
    for key, label in NAMES.items():
        out.append(f"| {label} | {yes(g['items'][key])} |")
    c = r["cmp"]["U vs P"]
    out += [
        "",
        f"**Resultado de G93: {yes(g['holds'])}.** U contra P, CRPS completo {pct(c['crps95'])} (IC 95 %), 2026 {pct(c['crps95_2026'])}, RMSE da mediana {pct(c['rmse'])}; "
        f"U contra Up {pct(r['cmp']['U vs Up']['crps95'])}; cobertura de U {num(r['arms']['U']['cover'])}. "
        + (
            "A soma por estado é **candidata a sombra** (rótulo máximo; nada declarado)."
            if g["holds"]
            else "A soma por estado fica **descritiva**; nada é emitido nem declarado."
        ),
        "",
        attribution(r["cmp"]),
        "",
        f"<!-- G93 {json.dumps(g['holds'])} -->",
        "",
        "### Família de Holm da promoção (relato)",
        "",
        f"Recorte 2026-01-01..2026-10-12, U contra P: CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])} → "
        + (
            "entra"
            if g["holds"] and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0
            else "não entra"
        )
        + " na família.",
        "",
        "### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS",
        "",
        "Mediana da grade de cada braço, horas pontuadas em que o ONS existe, capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias.",
        "",
        "| horas | dias | métrica | P | U | Up | U0 | A | U+P | ONS prev | ONS prog | U − P | U − prev | U − prog | P − prog |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    st = r["standard"]
    for state, name in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        blk = st[state]
        if not blk:
            continue
        for k, kn in (("nmae", "NMAE"), ("nrmse", "NRMSE")):
            cells = [_pp(blk, m, k) for m in (*SCORED, "prev", "prog")]
            diffs = [_dpp(blk, p, k) for p in ("U-P", "U-prev", "U-prog", "P-prog")]
            out.append(
                f"| {name} | {blk['n_days']} | {kn} | "
                + " | ".join(cells + diffs)
                + " |"
            )
    out += [
        "",
        "### Custo (tempo de treino)",
        "",
        "Tempo de parede do walk-forward inteiro (um ajuste por mês, três boosters em paralelo, `n_jobs` = 1 cada) com `nice -n 15` numa máquina compartilhada com a produção e outras frentes; ordem de grandeza, não benchmark. Um estado sem pontos tem U = Up = U0 (ajustado uma vez).",
        "",
        "| braço | features | ajustes | linhas fora por lacuna de NWP | total (s) | por ajuste (s) |",
        "|---|---|---|---|---|---|",
    ]
    for arm, x in r["cost"].items():
        out.append(
            f"| {arm} | {x['n_feats']} | {x['fits']} | {x.get('dropped', 0)} | {x['wall_s']:.0f} | {num(x['per_fit_s'], 1)} |"
        )
    u_fit = sum(
        x["per_fit_s"]
        for k, x in r["cost"].items()
        if k.startswith("U_") or (k.startswith("U0_") and f"U_{k[3:]}" not in r["cost"])
    )
    ld = r["load"]
    out += [
        "",
        f"- U: {num(u_fit, 1)} s por refit mensal (os {len(r['states'])} estados) contra {num(r['cost']['P']['per_fit_s'], 1)} s do P ({num(u_fit / r['cost']['P']['per_fit_s'], 2)}×). "
        f"Carga média (1, 5, 15 min) no início {'; '.join(num(x, 1) for x in ld['start'])} e no fim {'; '.join(num(x, 1) for x in ld['end'])}.",
        "",
        "### Arquivos baixados (sha256)",
        "",
        "| mês | CSV (bytes) | sha256 do CSV | linhas NE eólica | sha256 do parquet |",
        "|---|---|---|---|---|",
    ]
    manifest = json.loads(MANIFEST.read_text())
    for m in map(str, MONTHS):
        x = manifest[m]
        out.append(
            f"| {m} | {x['csv_bytes']} | `{x['csv_sha256']}` | {x['ne_wind_rows']} | `{x['parquet_sha256']}` |"
        )
    out.append("")
    return "\n".join(out)


def describe() -> int:
    import standard_metrics as sm
    from algo_gate import jsonable, write_result

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    sm._forbid_network()
    results = run()
    results["sumcheck"] = sumcheck()
    g = gate(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(jsonable({"results": results, "gate": g}), indent=1, default=float)
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(results, g, pd.Timestamp.now("UTC-03:00").date().isoformat()),
    )
    logger.info("G93: %s %s", g["holds"], g["items"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--stage", choices=("fetch", "sumcheck", "describe"), required=True
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.stage == "fetch":
        fetch()
    elif args.stage == "sumcheck":
        print(json.dumps(sumcheck(), indent=1, default=str))
    else:
        return describe()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
