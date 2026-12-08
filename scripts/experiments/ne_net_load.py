#!/usr/bin/env python
"""H102a: the NE wind with the ONS scheduled load of D+1 and our net load (load minus
our NE wind and solar q50 of the issue of D), on top of H50's points recipe A.

Pre-registered in ``docs/results/ne_net_load.md`` (section "Pré-registro", sha256
``19b8a159efeb...23f54a9``, commit 9569584, before any code). Development data only:
the gate G102 decides whether AL becomes a shadow candidate.

* stages: ``fetch`` (the only one with network, ONS hosts only: the API history, the
  DESSEM balance files after the local copy, the S3 listing), ``parity`` (the daily
  archive and the DESSEM balance against the API, the publication times; offline) and
  ``describe`` (the arms and the gate; offline);
* arms: A = P + H50's 9 indices (bit for bit with H50's stored A); AL = A + the 5 load
  columns; ALp = AL with the load of a donor day of the same month (seed 0), the net
  columns recomputed with our own q50 of the day; every arm delivered by
  ``ne_ifs_ens.deliver``.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_net_load.py --stage fetch|parity|describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import ne_ifs_ens as ens
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import block_skill_ci, jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward
from sol_twostage import placebo_days

from data.contracts import FORTALEZA_TZ
from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("ne_net_load")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_net_load.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_net_load"
RAW_DIR = ROOT / "data" / "raw" / "ons_load"
API_DIR = RAW_DIR / "api"
DESSEM_DIR = RAW_DIR / "dessem"
PIT_DIR = RAW_DIR / "pit"
MANIFEST = RAW_DIR / "manifest.json"
OLD_DESSEM = ROOT / "data" / "raw" / "ons_programacao" / "dessem"
CACHES = {
    t: ROOT / "data" / "processed" / f"operational_d1_preds_{t}_b_mnwp.parquet"
    for t in ("eol", "sol")
}
PREREG_SHA = "19b8a159efeb"

HOSTS = frozenset(
    {
        "apicarga.ons.org.br",
        "dados.ons.org.br",
        "ons-aws-prod-opendata.s3.amazonaws.com",
    }
)
S3 = "https://ons-aws-prod-opendata.s3.amazonaws.com"
FETCH_SPAN = (date(2024, 3, 1), date(2026, 10, 25))
CHUNK_DAYS = 243  # the API cut a 306-day request at 288 days
NEW_DESSEM = (date(2026, 10, 20), date(2026, 10, 25))
AREAS = ("NE", "SECO", "S", "N")  # SIN = their sum (the API answers [] for SIN)
DESSEM_AREA = {"NE": "NE", "SE": "SECO", "S": "S", "N": "N"}
SLOTS = 48

DAY = pd.Timedelta(days=1)
AVAILABLE_LAG = pd.Timedelta(hours=14)  # target day T available from T-1 10:00 BRT
CUTOFF = pd.Timedelta(hours=13)  # issue D at 13:00 BRT

WINDOW = union.WINDOW
ITEM6 = union.ITEM6
YEARS = (2025, 2026)
COVER = union.COVER  # 0.80 +- 0.02
Q = union.Q
KEYS = union.KEYS
RAW_LOAD = ["load_ne", "load_sin"]
LOAD_COLS = [*RAW_LOAD, "net_ne", "net_ne_min", "net_sin"]
Q50_COLS = ["_q50_eol", "_q50_sol"]  # helpers, never features
ARMS = ("A", "AL", "ALp")
PAIRS = (("AL", "A"), ("AL", "ALp"), ("ALp", "A"))
STD_METHODS = ("A", "AL", "ALp")
STD_PAIRS = [("AL", "A"), ("AL", "prog"), ("A", "prog"), ("ALp", "A")]


@dataclass
class World:
    """``frame_a``/``feats_a``: H50's points frame and A's features; ``capacity``: SIGA
    MW by issue day; ``half``: the API rows (``area``, ``din_instante`` = naive BRT END
    label of the half hour, ``value``); ``q50``: our raw q50 by (issue_date, hour),
    ``q50_eol`` and ``q50_sol``."""

    frame_a: pd.DataFrame
    feats_a: list[str]
    capacity: pd.Series
    half: pd.DataFrame
    q50: pd.DataFrame


# --------------------------------------------------------------------------- #
# Load: API rows -> hourly -> the 5 columns (pure; tested)
# --------------------------------------------------------------------------- #


def parse_api(raw: bytes, area: str) -> pd.DataFrame:
    """One API response -> ``area``, ``din_instante`` (naive BRT END label), ``value``;
    SystemExit on another area, a duplicate instant or a malformed row."""
    rows = json.loads(raw)
    keys = {
        "cod_areacarga",
        "dat_referencia",
        "din_referenciautc",
        "val_cargaglobalprogramada",
    }
    if not isinstance(rows, list) or any(set(r) != keys for r in rows):
        raise SystemExit(f"{area}: unexpected response shape")
    f = pd.DataFrame(rows, columns=sorted(keys))
    if len(f) and set(f["cod_areacarga"]) != {area}:
        raise SystemExit(f"{area}: other areas in the response")
    utc = pd.to_datetime(f["din_referenciautc"], utc=True)
    out = pd.DataFrame(
        {
            "area": area,
            "din_instante": utc.dt.tz_convert(FORTALEZA_TZ).dt.tz_localize(None),
            "value": f["val_cargaglobalprogramada"].astype(float),
        }
    )
    if out["din_instante"].duplicated().any():
        raise SystemExit(f"{area}: duplicate instants")
    return out


def day_counts(half: pd.DataFrame) -> pd.Series:
    """Half hours per (area, day), the day of the half hour's START."""
    day = (half["din_instante"] - pd.Timedelta(minutes=30)).dt.normalize()
    return half.groupby([half["area"], day]).size()


def hourly_load(half: pd.DataFrame) -> pd.DataFrame:
    """Hour h (start label, naive BRT) = mean of the half hours labelled h:30 and
    h+1:00; an hour missing either is NaN. One column per area of ``AREAS``."""
    start = half["din_instante"] - pd.Timedelta(minutes=30)
    h = half.assign(hour=start.dt.floor("h"))
    g = h.groupby(["area", "hour"])["value"]
    mean = g.mean().where(g.count() == 2)
    return mean.unstack("area").reindex(columns=list(AREAS))


def available_at(target_day: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The declared rule: the load of target day T is published at T-1 10:00 BRT."""
    return target_day - AVAILABLE_LAG


def derive(f: pd.DataFrame) -> pd.DataFrame:
    """The 3 net columns from ``load_ne``/``load_sin`` and our q50 (in place)."""
    renew = f[Q50_COLS[0]] + f[Q50_COLS[1]]
    f["net_ne"] = f["load_ne"] - renew
    f["net_ne_min"] = f.groupby("issue_date")["net_ne"].transform("min")
    f["net_sin"] = f["load_sin"] - renew
    return f


def load_frame(w: World) -> pd.DataFrame:
    """The points frame with the 5 columns (and the 2 q50 helpers): for issue D, only
    the load of target day D+1 that was available by D 13:00; rows, order and index are
    the points frame's."""
    f = w.frame_a
    hl = hourly_load(w.half)
    tt = pd.DatetimeIndex(f["target_time"]).tz_convert(FORTALEZA_TZ).tz_localize(None)
    issue = pd.DatetimeIndex(f["issue_date"])
    target_day = tt.normalize()
    ok = np.asarray(
        (target_day == issue + DAY) & (available_at(target_day) <= issue + CUTOFF)
    )
    vals = hl.reindex(tt)
    out = f.copy()
    out["load_ne"] = np.where(ok, vals["NE"].to_numpy(float), np.nan)
    sin = vals[list(AREAS)].sum(axis=1, skipna=False).to_numpy(float)
    out["load_sin"] = np.where(ok, sin, np.nan)
    if w.q50.duplicated(KEYS).any():
        raise ValueError("duplicate (issue_date, hour) in the q50 caches")
    q = f[KEYS].merge(w.q50, on=KEYS, how="left")
    out[Q50_COLS] = q[["q50_eol", "q50_sol"]].to_numpy(float)
    derive(out)
    if len(out) != len(f) or not out.index.equals(f.index):
        raise ValueError("the join changed the rows of the points frame")
    return out


def placebo(fal: pd.DataFrame) -> pd.DataFrame:
    """ALp: the load of a donor issue day of the same month (H90's rule, seed 0, the 24
    hours together); the net columns recomputed with our own q50 of the day."""
    return derive(placebo_days(fal, RAW_LOAD))


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def run(w: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    fal = load_frame(w)
    feats_l = [*w.feats_a, *LOAD_COLS]
    raws: dict[str, pd.DataFrame] = {}
    if "A" in arms:
        raws["A"] = walk_forward(w.frame_a, w.feats_a, NWP_TRAIN_START)
    if "AL" in arms:
        raws["AL"] = walk_forward(fal, feats_l, NWP_TRAIN_START)
    if "ALp" in arms:
        raws["ALp"] = walk_forward(placebo(fal), feats_l, NWP_TRAIN_START)
    return {
        "fal": fal,
        "raw": raws,
        "arms": {k: ens.deliver(r, w.capacity) for k, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    return {
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
        "crps": list(block_skill_ci(crps[a][s], crps[ref][s], days[s])),
    }


def evaluate(out: dict[str, Any], ons: Any = None) -> dict[str, Any]:
    arms = out["arms"]
    rows = union.align({"P": arms["A"], **arms})  # align keys on "P": A stands in
    keys = rows.pop("_keys")
    rows.pop("P")
    days, y = keys["day"], rows["A"]["y"]
    q50 = {k: v["q50"] for k, v in rows.items()}
    crps = {k: crps_dense_per_obs(y, v["dense"]) for k, v in rows.items()}
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(len(y)),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "raw_rows": {k: int(len(r)) for k, r in out["raw"].items()},
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "pairs": {f"{a}_{r}": _gains(y, days, q50, crps, a, r) for a, r in PAIRS},
    }
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            "days": int(len(np.unique(days[d.year == yr]))),
            **{
                f"{a}_{r}": _gains(y, days, q50, crps, a, r, np.asarray(d.year == yr))
                for a, r in PAIRS
            },
        }
        for yr in YEARS
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "hours": int(s6.sum()),
        "AL_A": _gains(y, days, q50, crps, "AL", "A", s6),
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, v in rows.items():
        res["coverage"][k] = float(((y >= v["lo"]) & (y <= v["hi"])).mean())
        res["below"][k] = float((y <= v["q50"]).mean())
        res["width"][k] = float((v["hi"] - v["lo"]).mean())
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, v["dense"])))
    # AL vs A by tercile of net_ne_min (the scored hours)
    look = out["fal"].set_index(KEYS)["net_ne_min"]
    nm = look.reindex(pd.MultiIndex.from_arrays([days, keys["hour"]])).to_numpy(float)
    fin = np.isfinite(nm)
    c1, c2 = np.quantile(nm[fin], [1 / 3, 2 / 3])
    res["by_net"] = {"cuts": [float(c1), float(c2)]}
    for name, s in (
        ("baixo", nm <= c1),
        ("médio", (nm > c1) & (nm <= c2)),
        ("alto", nm > c2),
        ("sem valor", ~fin),
    ):
        if s.sum() > 1:
            res["by_net"][name] = {
                "days": int(len(np.unique(days[s]))),
                **_gains(y, days, q50, crps, "AL", "A", s),
            }
    fal = out["fal"]
    win = (fal["issue_date"] >= WINDOW[0]) & (fal["issue_date"] <= WINDOW[1])
    res["nan_share"] = {c: float(fal.loc[win, c].isna().mean()) for c in LOAD_COLS}
    res["standard"] = standard(rows, days, ons) if ons is not None else None
    return res


def standard(
    rows: dict[str, dict[str, np.ndarray]], days: np.ndarray, ons: Any
) -> dict:
    """NMAE / NRMSE % of the SIGA capacity of the target date, the arms and the ONS
    ``val_programado`` on the scored rows: all hours, with cut, without cut
    (``standard_metrics``' own functions). ``ons`` = (prog series, cut series)."""
    import standard_metrics as sm

    prog, cut = ons
    tt = rows["A"]["target_time"]
    df = pd.DataFrame(
        {
            "day": days,
            "y": rows["A"]["y"],
            "cap": sm.siga_capacity(pd.Series(tt), "eol"),
            **{k: rows[k]["q50"] for k in STD_METHODS},
            "prog": prog.reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*STD_METHODS, "prog"]
    none = np.empty((len(df), 0))
    out: dict[str, Any] = {
        "todas": sm.score(df, none, methods, np.nan, pairs=STD_PAIRS)
    }
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, np.nan, pairs=STD_PAIRS)
    out["horas"] = {
        k: int((df["cut_state"] == k).sum()) for k in ("com", "sem", "desconhecido")
    }
    return out


def importance(w: World, fal: pd.DataFrame) -> dict[str, Any]:
    """Gain share of the 5 load columns in AL's last monthly fit."""
    last = fal["issue_date"].max().to_period("M").to_timestamp()
    feats = [*w.feats_a, *LOAD_COLS]
    model = fit_month_model(fal, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    return {
        "month": str(last.date()),
        "n": len(feats),
        "load": {c: share[c] for c in LOAD_COLS},
        "rank": {c: 1 + ranked.index(c) for c in LOAD_COLS},
        "idx_total": float(sum(share[c] for c in union.IDX_COLS if c in share)),
        "top": [(c, share[c]) for c in ranked[:8]],
    }


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    """G102, one cell; ``family``: it holds and beats A in the 2026 cut with CI > 0 in
    CRPS and RMSE."""
    pr, i6 = res["pairs"], res["item6"]
    lo, hi = COVER
    cov, pit = res["coverage"], res["pit_dev"]
    g = {
        "1_vs_A": pr["AL_A"]["crps"][1] > 0,
        "2_placebo": pr["AL_ALp"]["crps"][1] > 0,
        "3_item6": i6["AL_A"]["crps"][0] >= 0,
        "4_rmse": pr["AL_A"]["rmse"][0] >= 0,
        "5_calib": lo <= cov["AL"] <= hi and pit["AL"] <= pit["A"] + 0.01,
        "6_equality": bool(eq["ok"]),
    }
    g = {k: bool(x) for k, x in g.items()}
    holds = all(g.values())
    fam = holds and all(i6["AL_A"][m][1] > 0 for m in ("crps", "rmse"))
    return {
        "items": g,
        "holds": holds,
        "label": "ne_net_load (AL)" if holds else "descritiva",
        "family": bool(fam),
    }


def equality(out: dict[str, Any]) -> dict[str, Any]:
    """A (raw) against H50's stored arm A."""
    res = {"A": union.match(out["raw"]["A"], pd.read_parquet(union.POINTS_A), Q)}
    res["ok"] = res["A"]["ok"]
    return res


# --------------------------------------------------------------------------- #
# Network guard, fetch
# --------------------------------------------------------------------------- #


def guard(stage: str) -> None:
    """``fetch``: only the three ONS hosts resolve; any other stage: no network."""
    if stage == "fetch":
        from ne_bottom_up import allow_only

        allow_only(HOSTS)
        return
    import standard_metrics as sm
    from ne_solar_ens import offline

    offline()
    sm._forbid_network()


def chunks(first: date, last: date, n: int = CHUNK_DAYS) -> list[tuple[date, date]]:
    out, a = [], first
    while a <= last:
        b = min(a + timedelta(days=n - 1), last)
        out.append((a, b))
        a = b + timedelta(days=1)
    return out


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch() -> int:
    from archive_ons_detail import _get
    from archive_ons_load import fetch_area, make_client

    guard("fetch")
    files: dict[str, Any] = {}

    def keep(path: Path, raw: bytes, url: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        files[str(path.relative_to(RAW_DIR))] = {
            "sha256": _sha(raw),
            "bytes": len(raw),
            "url": url,
            "fetched_at": pd.Timestamp.now("UTC").floor("s").isoformat(),
        }

    pub: dict[str, Any] = {}
    incomplete: dict[str, dict[str, int]] = {}  # recorded, never filled (deviation 1)
    with make_client() as client:
        for area in AREAS:
            for a, b in chunks(*FETCH_SPAN):
                raw = fetch_area(client, area, a, b)
                counts = day_counts(parse_api(raw, area)).droplevel(0)
                counts = counts.reindex(pd.date_range(a, b)).fillna(0)
                for d, n in counts[counts != SLOTS].items():
                    incomplete.setdefault(area, {})[str(d.date())] = int(n)
                keep(
                    API_DIR / f"{area}_{a}_{b}.json",
                    raw,
                    f"cargaprogramada {area} {a} {b}",
                )
        today = pd.Timestamp.now(FORTALEZA_TZ).date()
        raw = fetch_area(
            client, "NE", today + timedelta(days=1), today + timedelta(days=2)
        )
        c = day_counts(parse_api(raw, "NE")).droplevel(0)
        pub = {
            "asked_at": pd.Timestamp.now("UTC").floor("s").isoformat(),
            "today": str(today),
            "d1_slots": int(c.get(pd.Timestamp(today + timedelta(days=1)), 0)),
            "d2_slots": int(c.get(pd.Timestamp(today + timedelta(days=2)), 0)),
        }
        for day in pd.date_range(*NEW_DESSEM):
            name = f"BALANCO_DESSEM_DETALHE_{day:%Y_%m_%d}.csv"
            url = f"{S3}/dataset/balanco_dessem_detalhe/{name}"
            r = _get(client, url)
            if r.status_code == 200:
                keep(DESSEM_DIR / f"{day:%Y_%m_%d}.csv", r.content, url)
            else:
                files[f"dessem/{day:%Y_%m_%d}.csv"] = {"missing": r.status_code}
        for year in (2025, 2026):
            prefix = f"dataset/balanco_dessem_detalhe/BALANCO_DESSEM_DETALHE_{year}"
            r = _get(client, f"{S3}/?list-type=2&prefix={prefix}")
            r.raise_for_status()
            if "<IsTruncated>false</IsTruncated>" not in r.text:
                raise SystemExit(f"S3 listing {year} truncated")
            keep(RAW_DIR / f"s3_dessem_{year}.xml", r.content, f"{S3}/?prefix={prefix}")
    MANIFEST.write_text(
        json.dumps(
            {"files": files, "publication": pub, "incomplete": incomplete}, indent=1
        )
    )
    logger.info("fetch: %d files, publication %s", len(files), pub)
    return 0


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def read_half() -> pd.DataFrame:
    """Every API response of the manifest, sha-checked, concatenated."""
    files = json.loads(MANIFEST.read_text())["files"]
    parts = []
    for rel, meta in sorted(files.items()):
        if not rel.startswith("api/"):
            continue
        raw = (RAW_DIR / rel).read_bytes()
        if _sha(raw) != meta["sha256"]:
            raise SystemExit(f"{rel}: sha256 differs from the manifest")
        parts.append(parse_api(raw, rel.split("/")[1].split("_")[0]))
    half = pd.concat(parts, ignore_index=True)
    if half.duplicated(["area", "din_instante"]).any():
        raise SystemExit("overlapping API responses")
    return half


def read_q50() -> pd.DataFrame:
    parts = []
    for t, path in CACHES.items():
        c = pd.read_parquet(path)[[*KEYS, "q0.5"]].rename(columns={"q0.5": f"q50_{t}"})
        parts.append(c.set_index(KEYS))
    return parts[0].join(parts[1], how="outer").reset_index()


def real_world() -> tuple[World, dict[str, Any]]:
    from operational_d1 import load_generation
    from recency_weights import ne_world

    from data.config import Settings

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    guard("describe")
    w = ne_world("eol")
    window, _, feats_a, dropped = union.points_frame()
    y = load_generation(Settings(), "eol")
    half = read_half()
    info = {
        "y_last": str(y.index.max()),
        "rows_points": int(len(window)),
        "dropped": int(dropped),
        "half_rows": int(len(half)),
        "half_span": [str(half["din_instante"].min()), str(half["din_instante"].max())],
    }
    world = World(
        frame_a=window,
        feats_a=list(feats_a),
        capacity=w["capacity"],
        half=half,
        q50=read_q50(),
    )
    return world, info


# --------------------------------------------------------------------------- #
# Parity and publication (offline)
# --------------------------------------------------------------------------- #


def read_dessem(paths: Sequence[Path]) -> pd.DataFrame:
    """``val_demanda`` per subsystem -> ``area`` (API names), ``din_instante`` (END
    label: patamar p of day d ends at d + 30 p minutes), ``value``."""
    parts = []
    for p in paths:
        f = pd.read_csv(
            p,
            sep=";",
            usecols=[
                "din_programacaodia",
                "num_patamar",
                "cod_subsistema",
                "val_demanda",
            ],
        )
        f = f[f["cod_subsistema"].isin(list(DESSEM_AREA))]
        if f.duplicated(["num_patamar", "cod_subsistema"]).any():
            raise SystemExit(f"{p}: duplicate patamar")
        day = pd.to_datetime(f["din_programacaodia"])
        parts.append(
            pd.DataFrame(
                {
                    "area": f["cod_subsistema"].map(DESSEM_AREA),
                    "din_instante": day + pd.to_timedelta(f["num_patamar"] * 30, "min"),
                    "value": f["val_demanda"].astype(float),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def compare(other: pd.DataFrame, half: pd.DataFrame) -> pd.DataFrame:
    """Per (area, day of the half hour's start): n, max |diff| and mean |diff| (MW),
    mean load, on the half hours both sides have."""
    m = other.merge(half, on=["area", "din_instante"], suffixes=("_o", "_api"))
    m["d"] = (m["value_o"] - m["value_api"]).abs()
    m["day"] = (m["din_instante"] - pd.Timedelta(minutes=30)).dt.normalize()
    g = m.groupby(["area", "day"])
    return pd.DataFrame(
        {
            "n": g.size(),
            "n_diff": g["d"].apply(lambda s: int((s > 1e-9).sum())),
            "max": g["d"].max(),
            "mean": g["d"].mean(),
            "load": g["value_api"].mean(),
        }
    ).reset_index()


def s3_times(xml: str) -> pd.DataFrame:
    """``BALANCO_DESSEM_DETALHE_<day>.csv`` -> target day and LastModified (BRT)."""
    pat = r"<Key>[^<]*BALANCO_DESSEM_DETALHE_(\d{4}_\d{2}_\d{2})\.csv</Key><LastModified>([^<]+)</LastModified>"
    rows = re.findall(pat, xml)
    f = pd.DataFrame(rows, columns=["day", "modified"])
    f["day"] = pd.to_datetime(f["day"], format="%Y_%m_%d")
    f["modified"] = (
        pd.to_datetime(f["modified"], utc=True)
        .dt.tz_convert(FORTALEZA_TZ)
        .dt.tz_localize(None)
    )
    f["lead_h"] = (f["day"] - f["modified"]).dt.total_seconds() / 3600
    return f


def _by_area(c: pd.DataFrame) -> dict[str, Any]:
    return {
        a: {
            "days": int(len(g)),
            "full_days": int((g["n"] == SLOTS).sum()),
            "max_med": float(g["max"].median()),
            "max_p95": float(g["max"].quantile(0.95)),
            "max_max": float(g["max"].max()),
            "mean_med": float(g["mean"].median()),
            "rel_med": float(g["rel"].median()),
            "rel_p95": float(g["rel"].quantile(0.95)),
            "rel_max": float(g["rel"].max()),
            "days_over_1pct": int((g["rel"] > 0.01).sum()),
            "worst_day": str(g.loc[g["rel"].idxmax(), "day"].date()),
        }
        for a, g in c.groupby("area")
    }


def parity() -> dict[str, Any]:
    import archive_ons_load as aol

    guard("parity")
    half = read_half()
    man = json.loads(MANIFEST.read_text())
    res: dict[str, Any] = {
        "publication": man["publication"],
        "incomplete": man.get("incomplete", {}),
        "pit": [],
        "files": {},
    }
    for k, v in sorted(man["files"].items()):
        res["files"][k] = v.get("sha256", f"ausente ({v.get('missing')})")
    for p in sorted(PIT_DIR.glob("*/*/*.parquet")):
        meta = aol.read_meta(p)
        t = pd.read_parquet(p)
        other = pd.DataFrame(
            {
                "area": t["cod_areacarga"],
                "din_instante": t["din_instante"],
                "value": t["val_cargaglobalprogramada"],
            }
        )
        c = compare(other, half)
        res["files"][str(p.relative_to(RAW_DIR))] = _sha(p.read_bytes())
        for _, r in c.iterrows():
            res["pit"].append(
                {
                    "file": str(p.relative_to(PIT_DIR)),
                    "fetched_at": meta["fetched_at"],
                    "target": meta["target_day"],
                    "area": r["area"],
                    "n": int(r["n"]),
                    "n_diff": int(r["n_diff"]),
                    "max": float(r["max"]),
                }
            )
    paths = sorted(OLD_DESSEM.glob("*.csv")) + sorted(DESSEM_DIR.glob("*.csv"))
    c = compare(read_dessem(paths), half)
    c["rel"] = c["max"] / c["load"]
    times = pd.concat(
        [s3_times((RAW_DIR / f"s3_dessem_{y}.xml").read_text()) for y in (2025, 2026)],
        ignore_index=True,
    )
    dated = set(times.loc[times["lead_h"] > 0, "day"])  # not rewritten after T began
    res["dessem"] = {
        "files": len(paths),
        "first": str(c["day"].min().date()),
        "last": str(c["day"].max().date()),
        "by_area": _by_area(c),
        "by_area_dated": _by_area(c[c["day"].isin(dated)]),
    }
    lead = times["lead_h"]
    res["s3"] = {
        "files": int(len(times)),
        "first": str(times["day"].min().date()),
        "last": str(times["day"].max().date()),
        "lead_med": float(lead.median()),
        "lead_p05": float(lead.quantile(0.05)),
        "lead_min": float(lead.min()),
        "lead_max": float(lead.max()),
        "after_d13": int((lead < 11).sum()),  # after D 13:00 = less than 11 h before T
        "after_target_start": int((lead <= 0).sum()),
        "median_clock": str(
            (times["day"] - pd.to_timedelta(lead.median(), "h")).iloc[0].time()
        ),
    }
    return res


def _f(x: float, n: int = 1) -> str:
    return f"{x:.{n}f}"


def render_parity(p: dict[str, Any]) -> list[str]:
    pub, s3, de = p["publication"], p["s3"], p["dessem"]
    lines = [
        "### Paridade e hora de publicação (medidas antes de qualquer número do portão)",
        "",
        "Gerado por `--stage parity` (sem rede) a partir do que `--stage fetch` baixou (só hosts do ONS).",
        "",
        "**1. Arquivo diário contra a API.** A única coleta que existe (o arquivo diário não é guardado; ver o pré-registro), contra a API baixada pelo `fetch`:",
        "",
        "| arquivo | coletado (UTC) | alvo | área | meias horas | diferentes | \\|Δ\\| máx. (MW) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in p["pit"]:
        lines.append(
            f"| `{r['file']}` | {r['fetched_at']} | {r['target']} | {r['area']} | {r['n']} | {r['n_diff']} | {r['max']:.3f} |"
        )
    lines += [
        "",
        f"**2. Balanço DESSEM contra a API.** `val_demanda` de {de['files']} arquivos (dias {de['first']}..{de['last']}) contra a API, por meia hora; por dia, o |Δ| máximo em MW e em % da carga média do dia:",
        "",
        "| dias | área | dias (completos) | \\|Δ\\| máx. mediana (MW) | p95 (MW) | máx. (MW) | \\|Δ\\| médio mediana (MW) | máx. em % mediana | p95 | máx. | dias > 1 % | pior dia |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("by_area", "todos"), ("by_area_dated", "não regravados")):
        for a in AREAS:
            b = de[key].get(a)
            if b:
                lines.append(
                    f"| {label} | {a} | {b['days']} ({b['full_days']}) | {_f(b['max_med'], 2)} | {_f(b['max_p95'], 2)} | {_f(b['max_max'], 2)} | {_f(b['mean_med'], 2)} | "
                    f"{100 * b['rel_med']:.3f} % | {100 * b['rel_p95']:.3f} % | {100 * b['rel_max']:.3f} % | {b['days_over_1pct']} | {b['worst_day']} |"
                )
    lines += [
        "",
        '"Não regravados": só os dias-alvo cujo `BALANCO_DESSEM_DETALHE_<alvo>.csv` tem `LastModified` antes do início do dia-alvo (a cópia datada de D); '
        '"dias (completos)": dias com alguma meia hora nos dois lados (com as 48).',
        "",
        f"**3. Hora de publicação.** DESSEM no S3 ({s3['files']} arquivos, alvos {s3['first']}..{s3['last']}): `LastModified` em mediana {_f(s3['lead_med'])} h antes do início do dia-alvo "
        f"(~{s3['median_clock'][:5]} BRT de D), p5 {_f(s3['lead_p05'])} h, mínimo {_f(s3['lead_min'])} h, máximo {_f(s3['lead_max'])} h; gravados depois das 13:00 de D: {s3['after_d13']}; "
        f"depois do início do alvo: {s3['after_target_start']}. API na hora do `fetch` ({pub['asked_at']}, hoje {pub['today']} BRT): D+1 com {pub['d1_slots']} meias horas, D+2 com "
        f"{pub['d2_slots']}. Observações anteriores: D+1 completo às 09:54 de 2026-10-22 (`curtailment_signals_research.md`) e às ~13:25 de 2026-10-22, 23 e 24 (logs do arquivo).",
        "",
        "Dias que a API devolveu sem as 48 meias horas (gravados, nunca preenchidos; as horas sem as duas meias horas ficam NaN): "
        + (
            "; ".join(
                f"{a}: " + ", ".join(f"{k} ({n})" for k, n in v.items())
                for a, v in p["incomplete"].items()
            )
            or "nenhum"
        )
        + ".",
        "",
        "sha256 dos arquivos lidos (em `data/raw/ons_load/` do checkout principal, fora do git):",
        "",
        "| arquivo | sha256 |",
        "|---|---|",
        *[f"| `{k}` | `{v}` |" for k, v in p["files"].items()],
    ]
    return lines


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _pp(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} pp [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


G_TEXT = {
    "1_vs_A": "1 AL contra A com IC 95 % > 0",
    "2_placebo": "2 AL contra ALp com IC 95 % > 0",
    "3_item6": "3 contra A ≥ 0 em 2026",
    "4_rmse": "4 RMSE do q50 contra A ≥ 0",
    "5_calib": "5 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01",
    "6_equality": "6 igualdade de A",
}


def _std_lines(s: dict | None) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    lines = [
        "| horas | n horas (dias) | NMAE A | NMAE AL | NMAE ALp | NMAE ONS prog | AL − A | AL − ONS | A − ONS | NRMSE AL | NRMSE ONS |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        b = s.get(key)
        if not b:
            continue
        pt, ci = b["point"], b["ci"] or {}

        def diff(name: str, ci=ci) -> str:  # noqa: ANN001
            return _pp(ci[name]["nmae"]) if name in ci else "—"

        lines.append(
            f"| {label} | {b['n_hours']} ({b['n_days']}) | "
            + " | ".join(
                f"{100 * pt[m]['nmae_cap']:.2f} %" for m in (*STD_METHODS, "prog")
            )
            + f" | {diff('AL-A')} | {diff('AL-prog')} | {diff('A-prog')} | "
            f"{100 * pt['AL']['nrmse_cap']:.2f} % | {100 * pt['prog']['nrmse_cap']:.2f} % |"
        )
    h = s["horas"]
    lines += [
        "",
        f"Horas por estado de corte: com {h['com']}, sem {h['sem']}, sem dado {h['desconhecido']}.",
    ]
    return lines


def render(
    res: dict, verdict: dict, eq: dict, imp: dict, info: dict, par: dict, today: str
) -> str:
    pr, by, i6 = res["pairs"], res["by_year"], res["item6"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_net_load.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se AL vira candidata a sombra "
        "(portão G102), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_ne_net_load.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número; a paridade abaixo foi gravada por commit antes do portão.",
        "",
        *render_parity(par),
        "",
        "### Insumos e verificações",
        "",
        f"- O quadro dos pontos da H50 ({info['rows_points']} linhas, {info['dropped']} descartadas por lacuna de NWP), o realizado até "
        f"{info['y_last']}, a carga programada da API ({info['half_rows']} meias horas, {info['half_span'][0]}..{info['half_span'][1]} BRT), "
        "as q50 cruas dos caches de produção, a capacidade SIGA e o calibrador de produção. Load médio de 1 / 5 / 15 min no início e no fim: "
        f"{info.get('load_start')} / {info.get('load_end')}.",
        f"- **Igualdade:** A contra `operational_d1_preds_points_A.parquet` {eq['A']['rows']} linhas, {eq['A']['missing']} faltantes, |Δ| máx. "
        f"{eq['A']['max_abs']:.2e} → {'reproduz' if eq['ok'] else '**defeito**'}.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias ({res['first_day']}..{res['last_day']}), as mesmas nos três braços "
        f"(linhas brutas: {res['raw_rows']}). Fração NaN das colunas na janela: "
        + ", ".join(f"`{c}` {100 * v:.2f} %" for c, v in res["nan_share"].items())
        + ".",
        "",
        "### Braços",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in ARMS:
        lines.append(
            f"| {k} | {res['crps'][k]:.1f} | {res['rmse'][k]:.1f} | {res['coverage'][k]:.3f} | "
            f"{res['width'][k]:.0f} | {res['below'][k]:.3f} | {res['pit_dev'][k]:.4f} |"
        )
    lines += [
        "",
        "| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |",
        "|---|---|---|---|---|",
    ]
    for a, r in PAIRS:
        k = f"{a}_{r}"
        lines.append(
            f"| {a} vs {r} | {_pct(pr[k]['crps'])} | {_pct(pr[k]['rmse'])} | {_pct(by['2025'][k]['crps'])} | {_pct(by['2026'][k]['crps'])} |"
        )
    lines += [
        "",
        "### Portão G102",
        "",
        "; ".join(f"{G_TEXT[k]} {_yes(x)}" for k, x in verdict["items"].items()) + ".",
        "",
        f"**Resultado de G102:** {_yes(verdict['holds'])} → {verdict['label']}. Nada é declarado por este estudo; com a carga, "
        "nenhuma sombra antes de o arquivo diário existir de fato e de ≥ 30 dias de paridade com a API.",
        "",
        f"<!-- G102 {json.dumps(jsonable(verdict), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a `ne_points`, A)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias): AL contra A CRPS {_pct(i6['AL_A']['crps'])}, RMSE "
        f"{_pct(i6['AL_A']['rmse'])}. Entraria na família: {'sim' if verdict['family'] else 'não'}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos "
        "percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão.",
        "",
        *_std_lines(res["standard"]),
        "",
        "### Descritivas (não decidem)",
        "",
        f"AL contra A por tercil de `net_ne_min` (cortes {res['by_net']['cuts'][0]:.0f} e {res['by_net']['cuts'][1]:.0f} MW):",
        "",
    ]
    for name, x in res["by_net"].items():
        if name != "cuts":
            lines.append(
                f"- {name} ({x['days']} dias): CRPS {_pct(x['crps'])}, RMSE {_pct(x['rmse'])}."
            )
    lines += [
        "",
        f"Importância no último ajuste de AL (mês {imp['month']}, {imp['n']} colunas): os 9 índices somam {100 * imp['idx_total']:.1f} %; "
        + ", ".join(
            f"`{c}` {100 * imp['load'][c]:.1f} % (posição {imp['rank'][c]})"
            for c in LOAD_COLS
        )
        + "; as oito maiores: "
        + ", ".join(f"`{c}` {100 * x:.1f} %" for c, x in imp["top"])
        + ".",
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    gate_write_result(DOC, PREREG_SHA, text)


def run_parity() -> int:
    par = parity()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "parity.json").write_text(json.dumps(jsonable(par), indent=1))
    write_result("\n".join(["## Resultado", "", *render_parity(par), ""]))
    logger.info("parity written")
    return 0


def describe() -> int:
    import standard_metrics as sm

    par = json.loads((OUT_DIR / "parity.json").read_text())
    w, info = real_world()
    info["load_start"] = [round(x, 2) for x in os.getloadavg()]
    pre = run(w, arms=("A",))
    eq = equality(pre)
    logger.info("equality %s", eq)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(jsonable(eq), indent=1))
        raise SystemExit(f"A does not reproduce its recording: {eq}")
    out = run(w)
    pd.testing.assert_frame_equal(out["raw"]["A"], pre["raw"]["A"], check_exact=True)
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(out, (series["prog"], cut))
    verdict = gate(res, eq)
    imp = importance(w, out["fal"])
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {
                    "results": res,
                    "equality": eq,
                    "verdict": verdict,
                    "importance": imp,
                    "info": info,
                }
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        render(
            res,
            verdict,
            eq,
            imp,
            info,
            par,
            pd.Timestamp.now("UTC-03:00").date().isoformat(),
        )
    )
    logger.info("G102: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("fetch", "parity", "describe"), required=True)
    stage = ap.parse_args(argv).stage
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1")
    return {"fetch": fetch, "parity": run_parity, "describe": describe}[stage]()


if __name__ == "__main__":
    raise SystemExit(main())
