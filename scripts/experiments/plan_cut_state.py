#!/usr/bin/env python
"""H81a: the ONS planned cut of day D as the cut state of D+1 (shadow ``plan_cut_state``).

Pre-registered in ``docs/results/plan_cut_state.md`` (section "Pré-registro", sha256
``8d996c125715...720d0``, commit bd5f80b, before any code); the readings the text left
to the code are in its "Desvio do pré-registro" section, committed before any number.
Development data only: the gate G81 decides whether the variant becomes a shadow, never
a promotion.

* plan of D: ``PROGRAMACAO_X_PREVISAO`` of programming day D (``val_previsao`` = prev,
  ``val_programado`` = prog, 48 half-hour patamares, ~550 SIN wind and solar points),
  from the consolidated history ``data/raw/ons_programacao/xprev/`` (``hist``) or the
  live copy ``data/ons_forecast/<D>.csv.xz`` (``live``); the file read for issue day D
  has ``dat_programacao`` = D in its content, else the day is NaN, never another day;
* four columns for the target hour h of D+1, all from the plan of D: ``plan_ret_h``
  (planned retention of the series at hour h), ``plan_sin_h`` (SIN planned-cut fraction
  at hour h), ``plan_sin_dia`` (its mean over hours 06..17) and ``plan_ser_dia`` (the
  series' planned-cut fraction of the day); the positive part ``(prev - prog)+`` is
  taken per point and per patamar, a pair with a missing side leaves both sums;
* arms: P = the production recipe of each series (NE: ``operational_d1.walk_forward`` +
  the production calibrator; plants: ``plants_d1.plant_walk_forward`` + bias + members +
  calibrator), V = P + the four columns among the LightGBM features only, Vp = V with the
  columns permuted between issue days within each calendar month (seed 0).

    PYTHONPATH=src:scripts python scripts/experiments/plan_cut_state.py --stage describe
    PYTHONPATH=src:scripts python scripts/experiments/plan_cut_state.py --stage parity
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plants_d1
import plants_obs_wind as ow
from archive_ons_forecast import read_day
from ne_ifs_ens import deliver as deliver_eol
from night_blend import crps_block_skill
from operational_d1 import (
    CALIBRATOR,
    NWP_TRAIN_START,
    ONI_CACHE,
    WARMUP_START,
    fit_month_model,
    make_calibrator,
    walk_forward,
)
from sol_twostage import deliver as deliver_sol
from sol_twostage import equality, placebo_days, prereg_sha

from data.plants import Plant
from evaluation.probabilistic import crps_dense_per_obs, dense_walk_forward
from models.d1 import QUANTILES, block_bootstrap_skill

logger = logging.getLogger("plan_cut_state")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plan_cut_state.md"
OUT_DIR = ROOT / "data" / "processed" / "plan_cut_state"
HIST_DIR = ROOT / "data" / "raw" / "ons_programacao" / "xprev"
LIVE_DIR = ROOT / "data" / "ons_forecast"
MAPPING = ROOT / "config" / "ons_ne_mapping.csv"
MAPPING_SHA = "0bfa84f8f48efc26f0015722ff9c81e3172858cd25087ba52b10bed83622c6f3"
CACHE_NE = {
    "eol": ROOT / "data" / "processed" / "operational_d1_preds_eol_b_mnwp.parquet",
    "sol": ROOT / "data" / "processed" / "operational_d1_preds_sol_b_mnwp.parquet",
}
PREREG_SHA = "8d996c125715"
HEADER = "## Resultado"
DEVIATION = "## Desvio do pré-registro"

COLS = ["plan_ret_h", "plan_sin_h", "plan_sin_dia", "plan_ser_dia"]
PATAMARES = 48
DAY_HOURS = slice(6, 18)  # hours 06..17 of plan_sin_dia
CAP_FLOOR = 0.01  # of capacity: the sum of prev of the hour under it = NaN
WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
ITEM6 = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-12"))
GAIN_MIN = 0.02
COVER = (0.77, 0.83)
EQ_TOL = 0.0  # registered: max |dq50| 0
PARITY_DAYS = 30
PARITY_HEADER = "## Paridade: consolidado contra cópia ao vivo"
PARITY_JSON = ROOT / "docs" / "results" / "plan_cut_state_parity.json"
# Issue days that read the partial ONS realized file of 2026-11-13..15 (fix c35f50b4).
# The plan file is another file: leaving them out is a sensitivity asked on 2026-11-23,
# not a registered reading.
PARTIAL_ONS_ISSUES = tuple(
    pd.Timestamp(d) for d in ("2026-11-14", "2026-11-15", "2026-11-16")
)
Q = [f"q{q}" for q in QUANTILES]
ARMS = ("P", "V", "Vp")
SERIES = ("cacimbas", "malhadinha", "ne_eol", "ne_sol")  # priority, control, NE
LABELS = {
    "cacimbas": "Cacimbas",
    "malhadinha": "Malhadinha",
    "ne_eol": "NE eólica",
    "ne_sol": "NE solar",
}


@dataclass(frozen=True)
class Serie:
    """``codes``: the ``cod_usinapdp`` of the series (the plant's, or the mapped NE points
    of the tech); ``capacity``: MW by issue day (the NE ``scale``) or one number."""

    id: str
    codes: frozenset[str]
    capacity: float | pd.Series

    def cap_on(self, day: pd.Timestamp) -> float:
        if isinstance(self.capacity, pd.Series):
            return float(self.capacity.get(day, np.nan))
        return float(self.capacity)


@dataclass
class World:
    """Everything one series reads. ``frame``/``feats``: the production D+1 frame (gap
    rows dropped) and feature list; ``capacity``: SIGA NE MW by issue day (the NE clip);
    ``plant``/``members``: the plant and production's cached members (plants only)."""

    series: Serie
    tech: str
    frame: pd.DataFrame
    feats: list[str]
    capacity: pd.Series | None = None
    plant: Plant | None = None
    members: dict[str, pd.DataFrame] | None = None


# --------------------------------------------------------------------------- #
# The plan of day D: file -> canonical long table
# --------------------------------------------------------------------------- #


def hist_path(day: pd.Timestamp) -> Path:
    return HIST_DIR / f"{day:%Y_%m_%d}.csv.gz"


def live_path(day: pd.Timestamp) -> Path:
    return LIVE_DIR / f"{day:%Y-%m-%d}.csv.xz"


def _clean(cod: pd.Series, patamar: Any, prev: Any, prog: Any) -> pd.DataFrame:
    """Canonical rows ``cod, patamar, prev, prog``; a row whose patamar is NaN or outside
    1..48 cannot be placed and is dropped."""
    out = pd.DataFrame(
        {
            "cod": cod.astype(str).str.strip().to_numpy(),
            "patamar": np.asarray(patamar, float),
            "prev": np.asarray(prev, float),
            "prog": np.asarray(prog, float),
        }
    )
    keep = out["patamar"].between(1, PATAMARES)
    out = out[keep].copy()
    out["patamar"] = out["patamar"].astype(int)
    return out.reset_index(drop=True)


def read_plan(day: pd.Timestamp, source: str = "hist") -> pd.DataFrame | None:
    """The plan of programming day ``day`` as ``cod, patamar, prev, prog``, or ``None``
    when there is no file or its CONTENT is not of ``day`` (``hist``: every
    ``dat_programacao`` equals the day; ``live``: the ``source`` header names the file of
    the day, the archive having checked ``dat_programacao`` when it wrote it). Never
    another day's file."""
    stamp = f"{day:%Y%m%d}"
    if source == "hist":
        path = hist_path(day)
        if not path.exists():
            return None
        f = pd.read_csv(path, sep=";", dtype={"cod_usinapdp": str})
        if f.empty or not (f["dat_programacao"] == int(stamp)).all():
            return None
        return _clean(
            f["cod_usinapdp"], f["num_patamar"], f["val_previsao"], f["val_programado"]
        )
    path = live_path(day)
    if not path.exists():
        return None
    meta, wide = read_day(path)
    if not meta.get("source", "").endswith(
        f"PROGRAMACAO_X_PREVISAO_{day:%Y_%m_%d}.csv"
    ):
        return None
    ks = range(1, PATAMARES + 1)
    prev = wide[[f"prev_{k:02d}" for k in ks]].to_numpy(float)
    prog = wide[[f"prog_{k:02d}" for k in ks]].to_numpy(float)
    return _clean(
        pd.Series(np.repeat(wide["cod_usinapdp"].to_numpy(), PATAMARES)),
        np.tile(np.arange(1, PATAMARES + 1), len(wide)),
        prev.ravel(),
        prog.ravel(),
    )


# --------------------------------------------------------------------------- #
# The four columns
# --------------------------------------------------------------------------- #


def patamar_sums(plan: pd.DataFrame, codes: frozenset[str] | None) -> np.ndarray:
    """``(4, 48)``: per patamar the sum of prev, of prog, of ``(prev - prog)+`` taken
    point by point, and the number of valid pairs; over ``codes`` (``None`` = every
    point). A pair with a missing side is in none of the sums."""
    ok = plan["prev"].notna().to_numpy() & plan["prog"].notna().to_numpy()
    if codes is not None:
        ok &= plan["cod"].isin(codes).to_numpy()
    idx = plan["patamar"].to_numpy()[ok] - 1
    prev, prog = plan["prev"].to_numpy()[ok], plan["prog"].to_numpy()[ok]
    pos = np.maximum(prev - prog, 0.0)
    return np.vstack(
        [
            np.bincount(idx, weights=w, minlength=PATAMARES)
            for w in (prev, prog, pos, np.ones(len(idx)))
        ]
    )


def day_columns(plan: pd.DataFrame, codes: frozenset[str], cap: float) -> np.ndarray:
    """``(24, 4)``: the columns of the target hours 0..23 of D+1 from the plan of D."""
    ser, sin = patamar_sums(plan, codes), patamar_sums(plan, None)
    hours = lambda a: a.reshape(4, 24, 2)  # noqa: E731 -- patamares 2h+1, 2h+2 of hour h
    s, g = hours(ser), hours(sin)
    out = np.full((24, 4), np.nan)
    prev_h = s[0].sum(axis=1)
    both = (s[3] > 0).all(axis=1)
    floor_ok = prev_h >= CAP_FLOOR * cap  # NaN capacity -> False -> NaN
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:, 0] = np.where(both & floor_ok, s[1].sum(axis=1) / prev_h, np.nan)
        sin_prev = g[0].sum(axis=1)
        sin_ok = (g[3] > 0).all(axis=1) & (sin_prev > 0)
        plan_sin_h = np.where(sin_ok, g[2].sum(axis=1) / sin_prev, np.nan)
        out[:, 1] = plan_sin_h
        window = plan_sin_h[DAY_HOURS]
        out[:, 2] = np.nan if np.isnan(window).any() else window.mean()
        total = ser[0].sum()
        out[:, 3] = ser[2].sum() / total if total > 0 else np.nan
    return out


def plan_columns(
    days: Sequence[pd.Timestamp], series: Mapping[str, Serie], source: str = "hist"
) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """``{series id: frame(issue_date, hour, COLS)}`` for every issue day, from the plan of
    that same day (``read_plan``), and ``has_plan``: whether the day had a valid file.
    A day without a valid file has the four columns NaN."""
    rows: dict[str, list[np.ndarray]] = {k: [] for k in series}
    has: dict[pd.Timestamp, bool] = {}
    for day in days:
        plan = read_plan(day, source)
        has[day] = plan is not None
        for k, s in series.items():
            rows[k].append(
                np.full((24, 4), np.nan)
                if plan is None
                else day_columns(plan, s.codes, s.cap_on(day))
            )
    keys = pd.DataFrame(
        {
            "issue_date": np.repeat(pd.DatetimeIndex(days).to_numpy(), 24),
            "hour": np.tile(np.arange(24), len(days)),
        }
    )
    out = {
        k: keys.assign(**dict(zip(COLS, np.vstack(v).T, strict=True)))
        for k, v in rows.items()
    }
    return out, pd.Series(has)


def attach(frame: pd.DataFrame, cols: pd.DataFrame) -> pd.DataFrame:
    """The frame with the four columns joined by (issue day, hour); index kept."""
    got = frame[["issue_date", "hour"]].merge(
        cols, on=["issue_date", "hour"], how="left"
    )
    out = frame.copy()
    out[COLS] = got[COLS].to_numpy(float)
    return out


def ne_codes(tip: str, path: Path = MAPPING) -> frozenset[str]:
    """The NE points of one tech in the frozen mapping (sha256 checked)."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != MAPPING_SHA:
        raise SystemExit("config/ons_ne_mapping.csv is not the frozen mapping")
    m = pd.read_csv(path, dtype=str)
    sel = (m["sub"] == "NE") & (m["tip"] == tip)
    return frozenset(m.loc[sel, "pdp"].str.strip())


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def _delivered_plant(
    final: pd.DataFrame, plant: Plant, raw: pd.DataFrame
) -> pd.DataFrame:
    out, grid, _ = dense_walk_forward(final, make_calibrator(CALIBRATOR[plant.tech]))
    cap = plant.capacity_mw
    res = final[["issue_date", "hour", "target_time", "y", *Q]].copy()
    res["conf_lo"] = out["conf_lo"].reindex(res.index).clip(0, cap).to_numpy()
    res["conf_hi"] = out["conf_hi"].reindex(res.index).clip(0, cap).to_numpy()
    res.attrs = {"dense": grid.reindex(res.index).to_numpy(), "raw": raw}
    return res


def arm_plant(
    world: World, kind: str, cols: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One arm of a plant as production delivers it: ``plant_walk_forward`` (LightGBM,
    the plant's recipe) -> 14-day bias -> mixture with the unchanged members ->
    ``mondrian_median_aci``; V/Vp add the four columns to the LightGBM features only."""
    plant = world.plant
    assert plant is not None
    data, feats = world.frame, list(world.feats)
    if kind != "P":
        assert cols is not None
        data = attach(world.frame, cols)
        if kind == "Vp":
            data = placebo_days(data, COLS)
        feats = [*feats, *COLS]
    raw = plants_d1.plant_walk_forward(data, feats, plant)
    bias = (plants_d1.recipe(plant) or {}).get("bias")
    final = plants_d1.apply_bias(plant, raw, bias)
    if world.members is not None:
        final = plants_d1.mix_with_members(
            plant, final, world.members, bias, None, write_history=False
        )
    return _delivered_plant(final, plant, raw)


def arm_ne(world: World, kind: str, cols: pd.DataFrame | None = None) -> pd.DataFrame:
    """One NE arm: ``operational_d1.walk_forward`` on the production frame (V/Vp with the
    four columns added to the features) and the production delivery of the tech."""
    assert world.capacity is not None
    data, feats = world.frame, list(world.feats)
    if kind != "P":
        assert cols is not None
        data = attach(world.frame, cols)
        if kind == "Vp":
            data = placebo_days(data, COLS)
        feats = [*feats, *COLS]
    raw = walk_forward(data, feats, NWP_TRAIN_START)
    deliver = deliver_eol if world.tech == "eol" else deliver_sol
    out = deliver(raw, world.capacity)
    out.attrs["raw"] = raw
    return out


def run(
    world: World,
    arms: Sequence[str] = ARMS,
    cols: pd.DataFrame | None = None,
    source: str = "hist",
) -> dict[str, Any]:
    """The columns (read from the plan of each issue day unless given), then the arms."""
    days = list(pd.DatetimeIndex(sorted(world.frame["issue_date"].unique())))
    has = None
    if cols is None:
        got, has = plan_columns(days, {world.series.id: world.series}, source)
        cols = got[world.series.id]
    arm = arm_plant if world.plant is not None else arm_ne
    return {
        "cols": cols,
        "has_plan": has,
        "arms": {k: arm(world, k, cols) for k in arms},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    if len(y[s]) < 2:
        return {"rmse": [float("nan")] * 3, "crps": [float("nan")] * 3}
    return {
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
        "crps": list(crps_block_skill(crps[a][s], crps[ref][s], days[s])),
    }


def importance(world: World, data: pd.DataFrame) -> dict[str, Any]:
    """Gain share of the four columns in V's last monthly fit (quantile boosters
    summed); the fit is the production one of that month."""
    last = data["issue_date"].max().to_period("M").to_timestamp()
    feats = [*world.feats, *COLS]
    if world.plant is not None:
        model = plants_d1.fit_plant_model(data, feats, last, world.plant)
    else:
        model = fit_month_model(data, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for m in model._models.values():
        gain += m.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=lambda c: share[c], reverse=True)
    return {
        "month": str(last.date()),
        "total": float(sum(share[c] for c in COLS)),
        "cols": {c: share[c] for c in COLS},
        "rank": {c: 1 + ranked.index(c) for c in COLS},
        "n": len(feats),
    }


def evaluate(
    out: dict[str, Any], extra_ok: np.ndarray, imp: dict[str, Any] | None = None
) -> dict[str, Any]:  # noqa: PLR0915
    arms = out["arms"]
    p = arms["P"]
    ok = (
        ((p["issue_date"] >= WINDOW[0]) & (p["issue_date"] <= WINDOW[1])).to_numpy()
        & p["y"].notna().to_numpy()
        & extra_ok
    )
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
        "first_day": str(pd.Timestamp(days.min()).date()) if len(days) else "",
        "last_day": str(pd.Timestamp(days.max()).date()) if len(days) else "",
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "vs_P": {k: _gains(y, days, q50, crps, k, "P") for k in ("V", "Vp")},
        "V_Vp": _gains(y, days, q50, crps, "V", "Vp"),
    }
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            "days": int(len(np.unique(days[d.year == yr]))),
            **{
                k: _gains(y, days, q50, crps, k, "P", d.year == yr) for k in ("V", "Vp")
            },
        }
        for yr in (2025, 2026)
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "hours": int(s6.sum()),
        **_gains(y, days, q50, crps, "V", "P", s6),
    }
    blk = p["hour"].to_numpy(int)[ok] // 6
    res["by_block"] = {
        f"{6 * b:02d}-{6 * b + 5:02d}": _gains(y, days, q50, crps, "V", "P", blk == b)
        for b in range(4)
    }
    weekend = np.asarray(pd.DatetimeIndex(p["target_time"])[ok].dayofweek >= 5)
    res["by_daytype"] = {
        name: _gains(y, days, q50, crps, "V", "P", s)
        for name, s in (("dia útil", ~weekend), ("fim de semana", weekend))
    }
    keyed = out["cols"].set_index(["issue_date", "hour"])["plan_sin_dia"]
    sd = keyed.reindex(
        pd.MultiIndex.from_arrays(
            [p["issue_date"].to_numpy()[ok], p["hour"].to_numpy()[ok]]
        )
    ).to_numpy(float)
    by_t: dict[str, Any] = {}
    if np.isfinite(sd).any():
        t1, t2 = np.quantile(sd[np.isfinite(sd)], [1 / 3, 2 / 3])
        by_t["cuts"] = [float(t1), float(t2)]
        for name, s in (
            ("baixo", sd <= t1),
            ("médio", (sd > t1) & (sd <= t2)),
            ("alto", sd > t2),
        ):
            by_t[name] = {
                "days": int(len(np.unique(days[s]))),
                **_gains(y, days, q50, crps, "V", "P", s),
            }
    if (~np.isfinite(sd)).any():
        s = ~np.isfinite(sd)
        by_t["sem plano"] = {
            "days": int(len(np.unique(days[s]))),
            **_gains(y, days, q50, crps, "V", "P", s),
        }
    res["by_tercile"] = by_t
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
    has = out["has_plan"]
    if has is not None:
        idx = pd.DatetimeIndex(has.index)
        inwin = (idx >= WINDOW[0]) & (idx <= WINDOW[1])
        res["no_plan"] = {
            "window": int((~has[inwin]).sum()),
            "window_days": int(inwin.sum()),
            "train_before_first_file": int(
                (
                    ~has[(idx >= NWP_TRAIN_START) & (idx < pd.Timestamp("2024-10-01"))]
                ).sum()
            ),
            "train_with_file_range": int(
                (~has[(idx >= pd.Timestamp("2024-10-01")) & (idx < WINDOW[0])]).sum()
            ),
            "days_in_window": [str(x.date()) for x in idx[inwin & ~has.to_numpy()]],
        }
    miss = out["cols"][
        (out["cols"]["issue_date"] >= WINDOW[0])
        & (out["cols"]["issue_date"] <= WINDOW[1])
    ]
    res["col_missing"] = {c: float(miss[c].isna().mean()) for c in COLS}
    res["importance"] = imp
    if out.get("ref") is not None:
        res["vs_R"] = out["ref"]
    return res


def gate(res: dict[str, Any], eq: dict[str, Any], sid: str) -> dict[str, Any]:
    """G81 items 1-6 for V on one series; the Malhadinha control is also rejected when V
    is worse than P with the upper limit of the CRPS gain CI below 0."""
    g, by = res["vs_P"]["V"], res["by_year"]
    lo, hi = COVER
    items = {
        "1_crps": bool(g["crps"][0] >= GAIN_MIN and g["crps"][1] > 0),
        "2_rmse": bool(g["rmse"][1] > 0),
        "3_years": bool(all(by[k]["V"]["crps"][0] > 0 for k in ("2025", "2026"))),
        "4_placebo": bool(res["V_Vp"]["crps"][1] > 0),
        "5_cover": bool(lo <= res["coverage"]["V"][0] <= hi),
        "6_equality": bool(eq["ok"]),
    }
    holds = all(items.values())
    i6 = res["item6"]
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0),
        "rejected": bool(sid == "malhadinha" and g["crps"][2] < 0),
    }


def equality_with_tol(p_raw: pd.DataFrame, cache: pd.DataFrame) -> dict[str, Any]:
    """``sol_twostage.equality`` with the registered tolerance (max |dq50| 0)."""
    eq = equality(p_raw, cache)
    eq["ok"] = bool(eq["missing"] == 0 and eq["max_abs"] <= EQ_TOL)
    return eq


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "sim" if b else "não"


def render(
    results: dict[str, dict],
    eqs: dict[str, dict],
    verdicts: dict[str, dict],
    today: str,
) -> str:  # noqa: PLR0915
    lines = [
        HEADER,
        "",
        f"Gerado por `scripts/experiments/plan_cut_state.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira sombra "
        "(portão G81), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. As leituras que o "
        'texto deixou ao código estão em "Desvio do pré-registro", gravado antes de qualquer número; os testes de vazamento '
        "(`tests/scripts/test_plan_cut_state.py`) passaram, vistos vermelhos antes e verdes depois.",
        "",
        "Ganho = 1 − CRPS_braço / CRPS_P (CRPS completo, 99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_P do q50, "
        "IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura e P(y ≤ q50) do intervalo de 80 % calibrado e recortado.",
        "",
        "### Portão G81 por série",
        "",
        "| série | CRPS P | CRPS V | ganho CRPS V vs P | ganho RMSE V vs P | 2025 | 2026 | V vs Vp (CRPS) | cobertura V | igualdade | G81 | família |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sid in SERIES:
        if sid not in results:
            continue
        r, v = results[sid], verdicts[sid]
        g, by = r["vs_P"]["V"], r["by_year"]
        lines.append(
            f"| {LABELS[sid]} | {r['crps']['P']:.3f} | {r['crps']['V']:.3f} | {_pct(g['crps'])} | {_pct(g['rmse'])} | "
            f"{100 * by['2025']['V']['crps'][0]:+.2f} % | {100 * by['2026']['V']['crps'][0]:+.2f} % | {_pct(r['V_Vp']['crps'])} | "
            f"{r['coverage']['V'][0]:.3f} | {_yes(eqs[sid]['ok'])} | **{_yes(v['holds'])}**{' (rejeitada)' if v['rejected'] else ''} | {_yes(v['family'])} |"
        )
    for sid in SERIES:
        if sid not in results:
            continue
        r, v, eq = results[sid], verdicts[sid], eqs[sid]
        lines += [
            "",
            f"### {LABELS[sid]}",
            "",
            f"- Itens do G81: {', '.join(f'{k} {_yes(x)}' for k, x in v['items'].items())}. "
            f"Horas pontuadas {r['n_hours']} em {r['n_days']} dias ({r['first_day']}..{r['last_day']}), as mesmas nos três braços.",
            f"- Igualdade: maior |Δq50| de P contra o cache = {eq.get('max_abs', float('nan')):.2e} ({eq.get('missing', 0)} linhas faltantes).",
            f"- Recorte 2026-01-01..2026-10-12 (item 6): CRPS {_pct(r['item6']['crps'])}, RMSE {_pct(r['item6']['rmse'])} ({r['item6']['days']} dias).",
            f"- Placebo Vp contra P: CRPS {_pct(r['vs_P']['Vp']['crps'])}, RMSE {_pct(r['vs_P']['Vp']['rmse'])}. V contra Vp: RMSE {_pct(r['V_Vp']['rmse'])}.",
            "- Ganho de CRPS de V contra P por bloco de 6 h-alvo: "
            + "; ".join(f"{k} {_pct(x['crps'])}" for k, x in r["by_block"].items())
            + ".",
            "- Por tipo de dia do alvo: "
            + "; ".join(f"{k} {_pct(x['crps'])}" for k, x in r["by_daytype"].items())
            + ".",
            "- Por tercil de `plan_sin_dia`: "
            + "; ".join(
                f"{k} {_pct(x['crps'])} ({x['days']} d)"
                for k, x in r["by_tercile"].items()
                if k != "cuts"
            )
            + ".",
            f"- Cobertura do intervalo de 80 % (geral e por bloco de 6 h): P {[round(x, 3) for x in r['coverage']['P']]}, V {[round(x, 3) for x in r['coverage']['V']]}; "
            f"P(y ≤ q50): P {[round(x, 3) for x in r['below']['P']]}, V {[round(x, 3) for x in r['below']['V']]}; "
            f"largura média: P {r['width']['P'][0]:.2f}, V {r['width']['V'][0]:.2f}.",
        ]
        if r.get("importance"):
            im = r["importance"]
            lines.append(
                f"- Importância (ganho) das 4 colunas no último ajuste ({im['month']}, {im['n']} features): total {100 * im['total']:.1f} %; "
                + ", ".join(
                    f"{c} {100 * x:.1f} % (posição {im['rank'][c]})"
                    for c, x in im["cols"].items()
                )
                + "."
            )
        if r.get("no_plan"):
            n = r["no_plan"]
            lines.append(
                f"- Dias sem plano de D: {n['window']} de {n['window_days']} na janela ({', '.join(n['days_in_window']) or 'nenhum'}); "
                f"no treino, {n['train_before_first_file']} antes do primeiro arquivo do consolidado (2024-10-01) e {n['train_with_file_range']} depois dele. "
                f"Fração de linhas da janela com cada coluna NaN: {', '.join(f'{c} {100 * x:.1f} %' for c, x in r['col_missing'].items())}."
            )
        if r.get("vs_R"):
            lines.append(
                "- Contra a referência forte R (H57): "
                + "; ".join(
                    f"{k} CRPS {_pct(x['crps'])}, RMSE {_pct(x['rmse'])}"
                    for k, x in r["vs_R"].items()
                )
                + "."
            )
        else:
            lines.append(
                "- Contra a referência forte R (H57): não há R em cache desta série; fica sem número."
            )
    lines += [
        "",
        "### O que isto decide",
        "",
        "Só se a sombra `plan_cut_state` é declarada (H81b) nas séries em que o G81 vale; a Malhadinha é controle e a sua rejeição retira só ela. "
        "A medida de paridade entre o consolidado e a cópia ao vivo (`--stage parity`) é gravada à parte e lida junto com o veredito. "
        "Nada aqui promove, e nenhuma declaração foi feita.",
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


def real_ne_worlds() -> dict[str, World]:
    """The production NE frames (wind and solar) with the SIGA capacity of each issue day."""
    from operational_d1 import (
        _multi_frames,
        nwp_extra_models,
        stage_nwp,
        stage_nwp_extra,
    )

    from data.config import Settings
    from data.sources.aneel_siga import SIGA_CACHE, ne_capacity_mw

    settings = Settings()
    nwp = stage_nwp(settings)
    models = {t: nwp_extra_models("ne", t) for t in ("sol", "eol")}
    extra = stage_nwp_extra(settings, sorted({m for v in models.values() for m in v}))
    snapshot = pd.read_parquet(SIGA_CACHE)["snapshot"].iloc[0]
    worlds = {}
    for tech in ("eol", "sol"):
        frame, feats = _multi_frames(settings, tech, nwp, extra, models[tech])
        days = pd.DatetimeIndex(
            frame.loc[frame["issue_date"] >= WARMUP_START, "issue_date"].unique()
        )
        capacity = pd.Series(
            [ne_capacity_mw(d, today=snapshot)[tech.upper()] for d in days], index=days
        )
        scale = frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
        worlds[f"ne_{tech}"] = World(
            series=Serie(f"ne_{tech}", ne_codes(tech), scale),
            tech=tech,
            frame=frame,
            feats=list(feats),
            capacity=capacity,
        )
    return worlds


def real_plant_worlds() -> dict[str, World]:
    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    chosen = [plants[pid] for pid in ("cacimbas", "malhadinha")]
    nwp = plants_d1.stage_nwp(settings, chosen)
    extra = plants_d1.stage_nwp_extra(settings, chosen)
    oni = fetch_oni(cache_path=ONI_CACHE)
    worlds = {}
    for plant in chosen:
        code = getattr(plant, "ons_pdp_code", None)
        if not code:
            raise SystemExit(f"{plant.id}: no ons_pdp_code in config/plants.toml")
        frame, feats, gen = ow.production_frame(plant, settings, nwp, extra, oni)
        members = ow.cached_members(settings, plant, frame, feats, gen)
        worlds[plant.id] = World(
            series=Serie(plant.id, frozenset({code.strip()}), plant.capacity_mw),
            tech=plant.tech,
            frame=frame,
            feats=list(feats),
            plant=plant,
            members=members,
        )
    return worlds


def _extra_ok(world: World, p: pd.DataFrame) -> np.ndarray:
    if world.plant is not None:
        return ow.outage_free(world.plant, p)
    if world.tech == "sol":
        return (p["clearsky_ghi"] > 0).to_numpy()
    return np.ones(len(p), bool)


def _equality(world: World, out: dict[str, Any]) -> dict[str, Any]:
    p = out["arms"]["P"]
    if world.plant is None:
        return equality_with_tol(p.attrs["raw"], pd.read_parquet(CACHE_NE[world.tech]))
    eq = ow.reproduces_caches(world.plant, p)
    for part in ("lgbm", "seed"):
        eq[part]["ok"] = bool(
            eq[part]["missing"] == 0 and eq[part]["max_abs"] <= EQ_TOL
        )
    eq["ok"] = all(eq[part]["ok"] for part in ("lgbm", "seed"))
    eq["max_abs"] = max(eq[part]["max_abs"] for part in ("lgbm", "seed"))
    eq["missing"] = sum(eq[part]["missing"] for part in ("lgbm", "seed"))
    return eq


def describe(only: Sequence[str] | None = None) -> int:
    worlds = {**real_plant_worlds(), **real_ne_worlds()}
    chosen = [s for s in SERIES if only is None or s in only]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    days = sorted({d for s in chosen for d in worlds[s].frame["issue_date"].unique()})
    cols, has = plan_columns(days, {s: worlds[s].series for s in chosen})
    results, eqs, verdicts = {}, {}, {}
    for sid in chosen:
        world = worlds[sid]
        logger.info("%s: arms", sid)
        own = cols[sid][
            cols[sid]["issue_date"].isin(world.frame["issue_date"].unique())
        ]
        out = run(world, ARMS, cols=own)
        out["has_plan"] = has.reindex(
            pd.DatetimeIndex(sorted(world.frame["issue_date"].unique()))
        )
        eqs[sid] = _equality(world, out)
        logger.info("%s: equality %s", sid, eqs[sid])
        if not eqs[sid]["ok"]:
            (OUT_DIR / f"equality_{sid}.json").write_text(
                json.dumps(eqs[sid], indent=1, default=float)
            )
            raise SystemExit(
                f"{sid}: P does not reproduce the production cache: {eqs[sid]} -- the study stops"
            )
        if world.plant is None:
            pd.testing.assert_frame_equal(
                out["arms"]["P"].attrs["raw"],
                walk_forward(world.frame, world.feats, NWP_TRAIN_START),
                check_exact=True,
            )
        else:
            pd.testing.assert_frame_equal(
                out["arms"]["P"].attrs["raw"],
                plants_d1.plant_walk_forward(world.frame, world.feats, world.plant),
                check_exact=True,
            )
        if world.plant is not None:
            ref = ow.strong_reference(world.plant)
            out["ref"] = _vs_ref(world, out, ref) if ref is not None else None
        imp = importance(world, attach(world.frame, own))
        res = evaluate(out, _extra_ok(world, out["arms"]["P"]), imp)
        results[sid], verdicts[sid] = res, gate(res, eqs[sid], sid)
        for k, a in out["arms"].items():
            np.save(OUT_DIR / f"dense_{sid}_{k}.npy", a.attrs["dense"])
            rows = a.copy()
            rows.attrs = {}
            rows.to_parquet(OUT_DIR / f"arm_{sid}_{k}.parquet")
        own.to_parquet(OUT_DIR / f"cols_{sid}.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            {"results": results, "equality": eqs, "verdicts": verdicts},
            indent=1,
            default=float,
        )
    )
    write_result(
        render(results, eqs, verdicts, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G81: %s", {k: v["holds"] for k, v in verdicts.items()})
    return 0


def _vs_ref(
    world: World, out: dict[str, Any], ref: pd.DataFrame
) -> dict[str, Any] | None:
    """H57's R from its cache, scored like the arms (descriptive); ``None`` if it does
    not cover the scored rows."""
    plant = world.plant
    assert plant is not None
    p = out["arms"]["P"]
    keyed = p[["issue_date", "hour", "target_time", "y"]].merge(
        ref[["issue_date", "hour", "q0.1", "q0.5", "q0.9"]],
        on=["issue_date", "hour"],
        how="left",
    )
    keyed.index = p.index
    ok = (
        ((p["issue_date"] >= WINDOW[0]) & (p["issue_date"] <= WINDOW[1])).to_numpy()
        & p["y"].notna().to_numpy()
        & _extra_ok(world, p)
    )
    if not keyed[["q0.1", "q0.5", "q0.9"]].notna().all(axis=1)[ok].all():
        return None
    _, grid, _ = dense_walk_forward(keyed, make_calibrator(CALIBRATOR[plant.tech]))
    g = grid.reindex(p.index).to_numpy()[ok]
    if not np.isfinite(g).all():
        return None
    y, days = p["y"].to_numpy(float)[ok], p["issue_date"].to_numpy()[ok]
    cr = crps_dense_per_obs(y, g)
    rq = keyed["q0.5"].to_numpy(float)[ok]
    return {
        k: {
            "rmse": list(
                block_bootstrap_skill(
                    y, out["arms"][k]["q0.5"].to_numpy(float)[ok], rq, days
                )
            ),
            "crps": list(
                crps_block_skill(
                    crps_dense_per_obs(y, out["arms"][k].attrs["dense"][ok]), cr, days
                )
            ),
        }
        for k in ("P", "V")
    }


# --------------------------------------------------------------------------- #
# Parity: consolidated history against the live copy (descriptive, no threshold)
# --------------------------------------------------------------------------- #


def live_days() -> list[pd.Timestamp]:
    return sorted(pd.Timestamp(f.name[:10]) for f in LIVE_DIR.glob("*.csv.xz"))


def parity_columns(
    days: Sequence[pd.Timestamp], series: Mapping[str, Serie]
) -> dict[str, Any]:
    """For each series, over the days with a live copy: the four columns read from the
    consolidated file and from the live copy; per column the mean absolute difference, the
    largest deviation and the share of days with any difference (a column NaN on one side
    only counts as a difference)."""
    hist, has_hist = plan_columns(days, series, "hist")
    live, has_live = plan_columns(days, series, "live")
    out: dict[str, Any] = {
        "days": len(days),
        "enough": len(days) >= PARITY_DAYS,
        "valid_days": {"hist": int(has_hist.sum()), "live": int(has_live.sum())},
        "series": list(series),
    }
    for k in series:
        a, b = (
            hist[k].set_index(["issue_date", "hour"]),
            live[k].set_index(["issue_date", "hour"]),
        )
        per = {}
        for c in COLS:
            d = (a[c] - b[c]).abs()
            odd = a[c].isna() != b[c].isna()
            day_diff = (d.fillna(0) > 1e-9) | odd
            per[c] = {
                "mean_abs": float(d.mean()) if d.notna().any() else float("nan"),
                "max_abs": float(d.max()) if d.notna().any() else float("nan"),
                "share_days_differ": float(day_diff.groupby(level=0).any().mean()),
                "nan_one_side": int(odd.sum()),
            }
        out[k] = per
    return out


def parity_plants_hourly(
    days: Sequence[pd.Timestamp], plants: Sequence[Plant]
) -> dict[str, Any]:
    """Hourly prev/prog of the live copy against ``load_forecast_cache`` (the hour is the
    mean of its two patamares; an hour missing one is dropped)."""
    from data.sources.ons import load_forecast_cache

    out: dict[str, Any] = {}
    for plant in plants:
        code = plant.ons_pdp_code
        cache = load_forecast_cache(plant.id)
        diffs: dict[str, list[float]] = {"prev": [], "prog": []}
        for day in days:
            plan = read_plan(day, "live")
            if plan is None:
                continue
            rows = plan[plan["cod"] == code]
            hour = (rows["patamar"] - 1) // 2
            g = rows.assign(h=hour).groupby("h")[["prev", "prog"]]
            mean, n = g.mean(), g.size()
            mean = mean[n == 2]
            idx = pd.DatetimeIndex(day + pd.to_timedelta(mean.index, "h")).tz_localize(
                "America/Fortaleza"
            )
            for src, dst in (("prev", "prev_mw"), ("prog", "prog_mw")):
                both = pd.concat(
                    [mean[src].set_axis(idx), cache[dst]], axis=1, join="inner"
                )
                diffs[src] += (both.iloc[:, 0] - both.iloc[:, 1]).abs().tolist()
        out[plant.id] = {
            k: {
                "hours": len(v),
                "mean_abs": float(np.mean(v)) if v else float("nan"),
                "max_abs": float(np.max(v)) if v else float("nan"),
                "share_hours_differ": float(np.mean(np.asarray(v) > 1e-6))
                if v
                else float("nan"),
            }
            for k, v in diffs.items()
        }
    return out


def parity() -> int:
    days = live_days()
    if not days:
        raise SystemExit(f"no live copy in {LIVE_DIR}")
    worlds = {**real_plant_worlds(), **real_ne_worlds()}
    series = {}
    for sid, w in worlds.items():
        s = w.series
        if isinstance(
            s.capacity, pd.Series
        ):  # NE: the last known scale for days past the frame
            s = Serie(
                s.id,
                s.codes,
                s.capacity.reindex(sorted(set(s.capacity.index) | set(days))).ffill(),
            )
        series[sid] = s
    plants = [worlds[p].plant for p in ("cacimbas", "malhadinha") if worlds[p].plant]
    res = parity_report(days, series, plants)
    res["generated"] = f"{pd.Timestamp.now(tz='America/Fortaleza'):%Y-%m-%d %H:%M} BRT"
    blob = json.dumps(res, indent=1, default=float)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "parity.json").write_text(blob)
    PARITY_JSON.write_text(blob + "\n")
    write_parity(render_parity(res))
    logger.info("parity: %s days of overlap (enough: %s)", res["days"], res["enough"])
    return 0


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def parity_report(
    days: Sequence[pd.Timestamp], series: Mapping[str, Serie], plants: Sequence[Plant]
) -> dict[str, Any]:
    """The registered parity over ``days``, the same without ``PARTIAL_ONS_ISSUES``, and
    the sha256 of every file read (both sides' plan files, this code, the mapping, the
    plants' forecast caches)."""
    from data.sources.ons import FORECAST_CACHE_DIR

    res = parity_columns(days, series)
    res["plants_hourly"] = parity_plants_hourly(days, plants)
    kept = [d for d in days if d not in PARTIAL_ONS_ISSUES]
    res["without_partial_ons_issues"] = {
        "excluded": [f"{d:%Y-%m-%d}" for d in days if d in PARTIAL_ONS_ISSUES],
        **parity_columns(kept, series),
        "plants_hourly": parity_plants_hourly(kept, plants),
    }
    res["inputs"] = {
        "hist": {f"{d:%Y-%m-%d}": _sha256(hist_path(d)) for d in days},
        "live": {f"{d:%Y-%m-%d}": _sha256(live_path(d)) for d in days},
        "code": _sha256(Path(__file__)),
        "mapping": _sha256(MAPPING),
        "forecast_cache": {
            p.id: _sha256(Path(FORECAST_CACHE_DIR) / f"{p.id}.parquet") for p in plants
        },
    }
    return res


def _g(x: float) -> str:
    return "—" if x != x else f"{x:.4g}"


def _share(x: float) -> str:
    return "—" if x != x else f"{100 * x:.1f} %"


def render_parity(res: dict[str, Any]) -> str:
    w = res["without_partial_ons_issues"]
    days = sorted(res["inputs"]["live"])
    span = f"{days[0]}..{days[-1]}" if days else "nenhum"
    lines = [
        PARITY_HEADER,
        "",
        f"Gerado por `scripts/experiments/plan_cut_state.py --stage parity` em {res.get('generated', '?')}. "
        "Descritiva e sem limiar (item 12 do desvio): não decide nada e é lida junto com o veredito. "
        f"{res['days']} dias de sobreposição ({span}); chega a {PARITY_DAYS}: {_yes(res['enough'])}. "
        f"Arquivos válidos: consolidado {res['valid_days']['hist']}, cópia ao vivo {res['valid_days']['live']}. "
        f"O sha256 de cada insumo (os arquivos do plano dos dois lados, o código, o mapeamento e os caches das usinas) está em `docs/results/{PARITY_JSON.name}`.",
        "",
        f'Sensibilidade fora do registro, pedida em 2026-11-23: as colunas "sem" ({w["days"]} dias) tiram os dias de emissão {", ".join(w["excluded"]) or "nenhum"}, '
        "que leram o realizado parcial do ONS de 2026-11-13..15 (correção c35f50b4). O arquivo do plano é outro arquivo; elas só mostram se a paridade depende desses dias.",
        "",
        "Consolidado contra cópia ao vivo, por série e coluna. Dias com diferença: fração dos dias com alguma hora diferente ou com NaN de um lado só.",
        "",
        "| série | coluna | dif. média abs. | desvio máx. | dias com diferença | horas NaN de um lado | sem: dif. média abs. | sem: desvio máx. | sem: dias com diferença |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k in res["series"]:
        for c in COLS:
            a, b = res[k][c], w[k][c]
            lines.append(
                f"| {LABELS.get(k, k)} | {c} | {_g(a['mean_abs'])} | {_g(a['max_abs'])} | {_share(a['share_days_differ'])} | {a['nan_one_side']} "
                f"| {_g(b['mean_abs'])} | {_g(b['max_abs'])} | {_share(b['share_days_differ'])} |"
            )
    lines += [
        "",
        "Plano horário das usinas: cópia ao vivo contra `load_forecast_cache` (a hora é a média dos dois patamares), em MW.",
        "",
        "| usina | plano | horas | dif. média abs. | desvio máx. | horas com diferença | sem: horas | sem: dif. média abs. | sem: desvio máx. |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pid, per in res["plants_hourly"].items():
        for k, a in per.items():
            b = w["plants_hourly"][pid][k]
            lines.append(
                f"| {LABELS.get(pid, pid)} | {k} | {a['hours']} | {_g(a['mean_abs'])} | {_g(a['max_abs'])} | {_share(a['share_hours_differ'])} "
                f"| {b['hours']} | {_g(b['mean_abs'])} | {_g(b['max_abs'])} |"
            )
    return "\n".join(lines) + "\n"


def write_parity(text: str) -> None:
    """Write the parity section, replacing an earlier one in place or appending it at
    the end; every other section stays as it is (the pre-registration sha checked
    first)."""
    doc = DOC.read_text()
    if not prereg_sha(doc).startswith(PREREG_SHA):
        raise SystemExit("the pre-registration text changed: refusing to write")
    if PARITY_HEADER not in doc:
        DOC.write_text(doc.rstrip("\n") + "\n\n" + text.rstrip("\n") + "\n")
        return
    i = doc.index(PARITY_HEADER)
    j = doc.find("\n## ", i)
    DOC.write_text(doc[:i] + text.rstrip("\n") + "\n" + (doc[j:] if j >= 0 else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe", "parity"), required=True)
    ap.add_argument("--series", nargs="*", choices=SERIES, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return parity() if args.stage == "parity" else describe(args.series)


if __name__ == "__main__":
    raise SystemExit(main())
