#!/usr/bin/env python
"""H90a: the IFS ENS member-by-member power curve as features of the NE wind.

Pre-registered in ``docs/results/ne_ens_members.md`` (section "Pré-registro", sha256
``c6a1309d924f...135a01``, commit ddec50a, before any code). Development data only: the
gate G90 decides whether the variant becomes a shadow candidate, never a promotion.

* member winds: H76's reading (``ne_ifs_ens.member_speeds`` / ``interpolate``: the 00
  UTC run of D, leads 27..51 h, linear in time member by member), the three sites of
  the *same* member kept together;
* power curve ``f(w_fortaleza, w_mossoro, w_caetite, hour) -> y / scale``: a fixed
  monotone LightGBM fitted, for each month M, on M's production training rows (one row
  per member); the training rows get their columns cross-fitted over 5 contiguous
  blocks of issue days, the scored month the curve of all the rows;
* columns: mean / p10 / p50 / p90 / sd of the 51 ``g_m`` (``mos_*``, in ``y / scale``);
* arms: P = production, E = P + H76's 12 columns, G = P + the 5, EG = P + 12 + 5 (the
  primary), EGp = EG with the 5 shuffled between issue days within the month (seed 0);
  production calibrator and the [0, SIGA capacity of D] clip on all of them.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts nice -n 15 \\
        python scripts/experiments/ne_ens_members.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from algo_gate import pit_max_dev
from algo_gate import write_result as gate_write_result
from ne_ifs_ens import (
    CACHE_P,
    ENS_COLS,
    LEADS,
    RAW_DIR,
    SITES,
    World,
    attach,
    deliver,
    ens_features,
    interpolate,
    load_raw,
    member_speeds,
    run_for,
)
from night_blend import crps_block_skill
from operational_d1 import NWP_TRAIN_START, WARMUP_START, fit_month_model, walk_forward
from sol_twostage import placebo_days

from data.operational import obs_cutoff
from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import QUANTILES, block_bootstrap_skill
from models.forecasting import LeakageError

logger = logging.getLogger("ne_ens_members")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_ens_members.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_ens_members"
H76_ARM_E = ROOT / "data" / "processed" / "ne_ifs_ens" / "arm_E.parquet"
PREREG_SHA = "c6a1309d924f"
HEADER = "## Resultado"

MOS_STATS = ("mean", "p10", "p50", "p90", "sd")
MOS_COLS = [f"mos_{s}" for s in MOS_STATS]
K_FOLDS = 5
CURVE_PARAMS: dict[str, Any] = {
    "objective": "l2",
    "n_estimators": 200,
    "num_leaves": 15,
    "learning_rate": 0.05,
    "min_child_samples": 500,
    "monotone_constraints": [1, 1, 1, 0],
    "random_state": 0,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 3,
    "verbose": -1,
}

WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
ITEM6 = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-12"))
GAIN_MIN = 0.02
COVER = (0.77, 0.83)
Q = [f"q{q}" for q in QUANTILES]
ARMS = ("P", "E", "G", "EG", "EGp")
MOS_ARMS = ("G", "EG", "EGp")
ARM_COLS = {"E": ENS_COLS, "G": MOS_COLS, "EG": [*ENS_COLS, *MOS_COLS]}
ARM_COLS["EGp"] = ARM_COLS["EG"]
PAIRS = (  # (candidate, reference) reported with CIs
    ("E", "P"),
    ("G", "P"),
    ("EG", "P"),
    ("EGp", "P"),
    ("EG", "E"),
    ("EG", "EGp"),
    ("G", "E"),
)


# --------------------------------------------------------------------------- #
# Member winds and the power curve
# --------------------------------------------------------------------------- #


def member_winds(
    speeds: dict[pd.Timestamp, np.ndarray], keys: pd.DataFrame
) -> np.ndarray:
    """``[row, site, member]`` winds of every (``issue_date``, ``hour``) of ``keys`` (its
    ``target_time``, tz-aware): the run of ``run_for(D)``, interpolated member by member
    at the target hour's lead. An absent run leaves the row NaN; a run after 00 UTC of D
    or a lead outside 27..51 h raises."""
    k = keys[["issue_date", "target_time"]].reset_index(drop=True)
    members = max((a.shape[2] for a in speeds.values()), default=0)
    out = np.full((len(k), len(SITES), members), np.nan)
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
            out[i] = interpolate(arr, lead)
    return out


def _design(w: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """One row per (row, member): the member's three site winds and the target hour."""
    n, s, m = w.shape
    x = np.empty((n * m, s + 1))
    x[:, :s] = w.transpose(0, 2, 1).reshape(n * m, s)
    x[:, s] = np.repeat(hour.astype(float), m)
    return x


def fit_curve(w: np.ndarray, hour: np.ndarray, target: np.ndarray) -> lgb.LGBMRegressor:
    """The power curve on rows ``w[row, site, member]`` (all finite), each row repeated
    by its members with the same ``y / scale`` label."""
    model = lgb.LGBMRegressor(**CURVE_PARAMS)
    model.fit(_design(w, hour), np.repeat(target, w.shape[2]))
    return model


def curve_members(
    model: lgb.LGBMRegressor, w: np.ndarray, hour: np.ndarray
) -> np.ndarray:
    """``g[row, member]``: the curve applied to each member (sites together)."""
    if len(w) == 0:
        return np.empty((0, w.shape[2]))
    return model.predict(_design(w, hour)).reshape(len(w), w.shape[2])


def mos_stats(g: np.ndarray) -> np.ndarray:
    """``g[row, member]`` -> ``[row, stat]`` in ``MOS_STATS`` order."""
    return np.stack(
        [
            g.mean(axis=1),
            np.quantile(g, 0.1, axis=1),
            np.quantile(g, 0.5, axis=1),
            np.quantile(g, 0.9, axis=1),
            g.std(axis=1, ddof=0),
        ],
        axis=1,
    )


def month_columns(
    frame: pd.DataFrame, wind: np.ndarray, month: pd.Timestamp
) -> tuple[np.ndarray, dict[str, Any]]:
    """The 5 columns month M's model sees, ``[row of frame, stat]``: its training rows
    (``fit_month_model``'s: issue day >= ``NWP_TRAIN_START``, target <= ``obs_cutoff(M)``)
    cross-fitted over ``K_FOLDS`` contiguous blocks of issue days, M's rows from the curve
    of all the fit rows; every other row NaN. Plus the curve's in-sample / out-of-fold
    RMSE of ``mos_mean`` against ``y / scale`` on the fit rows (diagnostic)."""
    out = np.full((len(frame), len(MOS_COLS)), np.nan)
    cutoff = obs_cutoff(month)
    issue = frame["issue_date"]
    train = ((issue >= NWP_TRAIN_START) & (frame["target_time"] <= cutoff)).to_numpy()
    test = (issue.dt.to_period("M") == month.to_period("M")).to_numpy()
    has_w = np.isfinite(wind).all(axis=(1, 2))
    y = frame["y"].to_numpy(float)
    scale = frame["scale"].to_numpy(float)
    fit = train & has_w & np.isfinite(y) & (scale > 0)
    diag: dict[str, Any] = {"month": str(month.date()), "fit_rows": int(fit.sum())}
    if not fit.any():
        return out, diag
    hour = frame["hour"].to_numpy(int)
    target = np.where(fit, y / np.where(scale > 0, scale, 1.0), np.nan)
    days = np.sort(issue[fit].unique())
    starts = [b[0] for b in np.array_split(days, K_FOLDS) if len(b)]
    block = np.searchsorted(np.asarray(starts), issue.to_numpy(), side="right") - 1
    oof = np.full(len(frame), np.nan)
    for b in range(len(starts)):
        sel_fit = fit & (block != b)
        sel_out = train & has_w & (block == b)
        if not sel_fit.any() or not sel_out.any():
            continue
        curve = fit_curve(wind[sel_fit], hour[sel_fit], target[sel_fit])
        out[sel_out] = mos_stats(curve_members(curve, wind[sel_out], hour[sel_out]))
        oof[sel_out] = out[sel_out, 0]
    full = fit_curve(wind[fit], hour[fit], target[fit])
    sel = test & has_w
    out[sel] = mos_stats(curve_members(full, wind[sel], hour[sel]))
    insample = mos_stats(curve_members(full, wind[fit], hour[fit]))[:, 0]
    diag["rmse_in"] = float(np.sqrt(np.mean((insample - target[fit]) ** 2)))
    ok = fit & np.isfinite(oof)
    diag["rmse_oof"] = float(np.sqrt(np.mean((oof[ok] - target[ok]) ** 2)))
    return out, diag


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def mos_walk_forward(
    fe: pd.DataFrame, feats: list[str], wind: np.ndarray, arms: Sequence[str]
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[dict[str, Any]]]:
    """``walk_forward`` for the arms that carry the month-specific ``mos_*`` columns:
    each month's frame gets ``month_columns`` (EGp: shuffled by ``placebo_days``), then
    ``fit_month_model`` and its predictions. Returns the raw arms, the scored-month
    columns of every row, and the curve diagnostics per month."""
    out: dict[str, list[pd.DataFrame]] = {a: [] for a in arms}
    scored = pd.DataFrame(np.nan, index=fe.index, columns=MOS_COLS)
    diags = []
    last_month = fe["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        is_test = fe["issue_date"].dt.to_period("M") == month.to_period("M")
        if not is_test.any():
            continue
        cols, diag = month_columns(fe, wind, month)
        diags.append(diag)
        fm = fe.copy()
        fm[MOS_COLS] = cols
        scored.loc[is_test] = cols[is_test.to_numpy()]
        for a in arms:
            frame_a = placebo_days(fm, MOS_COLS) if a == "EGp" else fm
            model = fit_month_model(
                frame_a, [*feats, *ARM_COLS[a]], NWP_TRAIN_START, month
            )
            test = frame_a[is_test]
            out[a].append(pd.concat([test, model.predict(test)], axis=1))
        logger.info("  %s: test %d, curve %s", month.date(), int(is_test.sum()), diag)
    return {a: pd.concat(v) for a, v in out.items()}, scored, diags


def run(world: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Raw and delivered arms, the feature frame (E's 12 columns plus the scored-month
    ``mos_*``) and the curve diagnostics."""
    speeds = member_speeds(world.raw)
    fe = attach(world.frame, ens_features(speeds, world.frame))
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    if "E" in arms:
        raws["E"] = walk_forward(fe, [*world.feats, *ENS_COLS], NWP_TRAIN_START)
    wanted = [a for a in MOS_ARMS if a in arms]
    scored = pd.DataFrame(np.nan, index=fe.index, columns=MOS_COLS)
    diags: list[dict[str, Any]] = []
    if wanted:
        wind = member_winds(speeds, world.frame)
        mos, scored, diags = mos_walk_forward(fe, world.feats, wind, wanted)
        raws.update(mos)
    return {
        "fe": pd.concat([fe, scored], axis=1),
        "raw": raws,
        "diags": diags,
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


def evaluate(out: dict[str, Any], world: World) -> dict[str, Any]:  # noqa: PLR0915
    arms = out["arms"]
    p = arms["P"]
    ok = (
        (p["issue_date"] >= WINDOW[0]) & (p["issue_date"] <= WINDOW[1])
    ).to_numpy() & p["y"].notna().to_numpy()
    for a in arms.values():
        assert a.index.equals(p.index)
        ok &= np.isfinite(a["q0.5"].to_numpy(float))
        ok &= np.isfinite(a["conf_lo"].to_numpy(float))
        ok &= np.isfinite(a["conf_hi"].to_numpy(float))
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
        for yr in (2025, 2026)
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "hours": int(s6.sum()),
        "EG_E": _gains(y, days, q50, crps, "EG", "E", s6),
        "EG_P": _gains(y, days, q50, crps, "EG", "P", s6),
    }
    blk = p["hour"].to_numpy(int)[ok] // 6
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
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
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, a.attrs["dense"][ok])))
    # by tercile of the forecast generation spread (mean mos_sd over the day)
    fe = out["fe"].reindex(p.index)
    spread = fe.groupby("issue_date")["mos_sd"].mean()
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
                **_gains(y, days, q50, crps, "EG", "E", s),
            }
    # the curve's mean against the realised, on the scored rows (MW)
    mean_mw = (fe["mos_mean"] * fe["scale"]).to_numpy(float)[ok]
    fin = np.isfinite(mean_mw)
    res["curve_rmse_mw"] = float(np.sqrt(np.mean((mean_mw[fin] - y[fin]) ** 2)))
    res["curve_last"] = out["diags"][-1] if out["diags"] else {}
    no_run = fe[MOS_COLS].isna().all(axis=1).groupby(fe["issue_date"]).all()
    all_days = pd.DatetimeIndex(no_run.index)
    res["no_run"] = {
        "window": int(no_run[(all_days >= WINDOW[0]) & (all_days <= WINDOW[1])].sum()),
        "scored_hours_without": int((~fin).sum()),
        "days": [
            str(x.date()) for x in no_run[no_run].index if WINDOW[0] <= x <= WINDOW[1]
        ],
    }
    res["importance"] = importance(world, out)
    return res


def importance(world: World, out: dict[str, Any]) -> dict[str, Any]:
    """Gain share of the 17 columns in EG's last monthly fit (the three quantile boosters
    summed), refitted on that month's frame exactly as ``mos_walk_forward`` fits it."""
    fe = out["fe"].drop(columns=MOS_COLS)
    last = fe["issue_date"].max().to_period("M").to_timestamp()
    speeds = member_speeds(world.raw)
    cols, _ = month_columns(fe, member_winds(speeds, world.frame), last)
    fm = fe.copy()
    fm[MOS_COLS] = cols
    feats = [*world.feats, *ARM_COLS["EG"]]
    model = fit_month_model(fm, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for m in model._models.values():
        gain += m.booster_.feature_importance("gain")
    share = gain / (gain.sum() or 1.0)
    by = dict(zip(feats, share.tolist(), strict=True))
    ranked = sorted(by.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "month": str(last.date()),
        "ens_total": float(sum(by[c] for c in ENS_COLS)),
        "mos_total": float(sum(by[c] for c in MOS_COLS)),
        "mos": {c: by[c] for c in MOS_COLS},
        "top": ranked[:8],
        "n": len(feats),
    }


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    """G90 items 1-7 for EG; items 1, 2, 4, 5, 6 for G (the 'only the curve' rule)."""
    pr, by = res["pairs"], res["by_year"]
    lo, hi = COVER

    def items(arm: str) -> dict[str, bool]:
        vs_p, vs_e = pr[f"{arm}_P"], pr[f"{arm}_E"]
        return {
            "1_crps": vs_p["crps"][0] >= GAIN_MIN and vs_p["crps"][1] > 0,
            "2_over_E": vs_e["crps"][1] > 0,
            "4_years": by["2025"][f"{arm}_P"]["crps"][0] > 0
            and by["2026"][f"{arm}_P"]["crps"][0] >= 0
            and all(by[k][f"{arm}_E"]["crps"][0] >= 0 for k in ("2025", "2026")),
            "5_rmse": vs_p["rmse"][0] >= 0 and vs_e["rmse"][0] >= 0,
            "6_calib": lo <= res["coverage"][arm][0] <= hi
            and res["pit_dev"][arm] <= res["pit_dev"]["P"] + 0.01,
        }

    eg = items("EG")
    eg["3_placebo"] = pr["EG_EGp"]["crps"][1] > 0
    eg["7_equality"] = bool(eq["ok"])
    eg = dict(sorted(eg.items()))
    g = items("G")
    holds = all(eg.values())
    i6 = res["item6"]["EG_E"]
    return {
        "items": eg,
        "holds": holds,
        "g_items": g,
        "g_alone": (not holds) and all(g.values()),
        "family": holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0,
    }


# --------------------------------------------------------------------------- #
# Equality
# --------------------------------------------------------------------------- #


def equality(raw_p: pd.DataFrame, arm_e: pd.DataFrame) -> dict[str, Any]:
    """P's raw q0.1/q0.5/q0.9 against the production cache (bit for bit, no row
    missing either way) and the delivered E's q0.5 against H76a's arm E (common rows)."""
    keys = ["issue_date", "hour"]
    cache = pd.read_parquet(CACHE_P)
    m = cache[[*keys, *Q]].merge(
        raw_p[[*keys, *Q]], on=keys, how="outer", suffixes=("_c", "_p")
    )
    diffs = [(m[f"{q}_c"] - m[f"{q}_p"]).abs() for q in Q]
    p_worst = float(max(x.max() for x in diffs))
    p_missing = int(max(x.isna().sum() for x in diffs))
    h76 = pd.read_parquet(H76_ARM_E)
    e = h76[[*keys, "q0.5"]].merge(
        arm_e[[*keys, "q0.5"]], on=keys, how="inner", suffixes=("_h76", "_e")
    )
    e_diff = (e["q0.5_h76"] - e["q0.5_e"]).abs()
    e_worst = float(e_diff.max()) if len(e) else float("nan")
    return {
        "p_rows": int(len(m)),
        "p_missing": p_missing,
        "p_max_abs": p_worst,
        "p_first": str(cache["issue_date"].min().date()),
        "p_last": str(cache["issue_date"].max().date()),
        "e_rows": int(len(e)),
        "e_h76_rows": int(len(h76)),
        "e_max_abs": e_worst,
        "ok": bool(p_missing == 0 and p_worst == 0.0 and len(e) and e_worst == 0.0),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


def _blocks(v: Sequence[float], fmt: str = "{:.3f}") -> str:
    return fmt.format(v[0]) + "; " + " / ".join(fmt.format(x) for x in v[1:])


ITEM_TEXT = {
    "1_crps": "1 (CRPS contra P ≥ 2 % e IC > 0)",
    "2_over_E": "2 (contra E com IC > 0)",
    "3_placebo": "3 (contra EGp com IC > 0)",
    "4_years": "4 (contra P > 0 em 2025 e ≥ 0 em 2026; contra E ≥ 0 nos dois)",
    "5_rmse": "5 (RMSE do q50 contra P e contra E ≥ 0)",
    "6_calib": "6 (cobertura 0,80 ± 0,03 e PIT ≤ P + 0,01)",
    "7_equality": "7 (igualdade)",
}


def render(res: dict, verdict: dict, eq: dict, info: dict, today: str) -> str:  # noqa: PLR0915
    pr, by, i6 = res["pairs"], res["by_year"], res["item6"]
    imp, cl, nr = res["importance"], res["curve_last"], res["no_run"]
    lines = [
        HEADER,
        "",
        f"Gerado por `scripts/experiments/ne_ens_members.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G90), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.",
        "",
        f"Insumos: o quadro de produção da eólica do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP "
        f"descartadas, caches de NWP lidos offline), o realizado de `data/raw/ons/ne_eol` (até {info['y_last']}), o IFS ENS "
        f"já gravado pela H76 em `data/raw/ifs_ens/runs/` (snapshot(s) {', '.join(info['snapshots'])}, lido em "
        f"{', '.join(info['read_dates'])}; {info['runs']} corridas 00 UTC de {info['first_run']} a {info['last_run']}, "
        f"{info['members']} membros), a capacidade SIGA do dia de emissão para o recorte e o calibrador `mondrian_median_aci`. "
        "Os testes de vazamento do pré-registro (`tests/experiments/test_ne_ens_members.py`) passaram, vistos vermelhos "
        "antes e verdes depois, antes deste número.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade (item 7):** P contra `operational_d1_preds_eol_b_mnwp.parquet` ({eq['p_first']}..{eq['p_last']}): "
        f"{eq['p_rows']} linhas, {eq['p_missing']} faltantes, maior |Δ| de q0.1/q0.5/q0.9 = {eq['p_max_abs']:.2e} MW; "
        f"E contra o braço E da H76a: {eq['e_rows']} linhas em comum (de {eq['e_h76_rows']}), maior |Δq50| = "
        f"{eq['e_max_abs']:.2e} MW → {'reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- **Dias sem corrida** na janela (as 5 colunas NaN): {nr['window']} ({', '.join(nr['days']) or 'nenhum'}); "
        f"horas pontuadas sem as colunas: {nr['scored_hours_without']}.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias de emissão ({res['first_day']}..{res['last_day']}), "
        "as mesmas nos cinco braços (realizado, q50, intervalo e grade densa finitos em todos).",
        "",
        "### Portão G90",
        "",
        "Ganho = 1 − CRPS_braço / CRPS_ref (CRPS completo, 99 níveis, distribuição alinhada e recortada) ou 1 − RMSE_braço / "
        "RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura, largura e P(y ≤ q50) do "
        "intervalo de 80 % entregue; PIT = desvio máximo do histograma de 10 classes para 0,10.",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | CRPS 2025 vs P | CRPS 2026 vs P | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        f"| P | {res['crps']['P']:.1f} | {res['rmse']['P']:.1f} | — | — | — | — | {res['coverage']['P'][0]:.3f} | "
        f"{res['width']['P'][0]:.0f} | {res['below']['P'][0]:.3f} | {res['pit_dev']['P']:.4f} |",
    ]
    for k in ("E", "G", "EG", "EGp"):
        lines.append(
            f"| {k} | {res['crps'][k]:.1f} | {res['rmse'][k]:.1f} | {_pct(pr[f'{k}_P']['crps'])} | {_pct(pr[f'{k}_P']['rmse'])} | "
            f"{_pct(by['2025'][f'{k}_P']['crps'])} | {_pct(by['2026'][f'{k}_P']['crps'])} | {res['coverage'][k][0]:.3f} | "
            f"{res['width'][k][0]:.0f} | {res['below'][k][0]:.3f} | {res['pit_dev'][k]:.4f} |"
        )
    lines += [
        "",
        f"EG contra E: CRPS {_pct(pr['EG_E']['crps'])}, RMSE {_pct(pr['EG_E']['rmse'])}; 2025 CRPS "
        f"{_pct(by['2025']['EG_E']['crps'])}, 2026 {_pct(by['2026']['EG_E']['crps'])}.",
        f"EG contra o placebo EGp: CRPS {_pct(pr['EG_EGp']['crps'])}, RMSE {_pct(pr['EG_EGp']['rmse'])}.",
        f"G contra E (descritivo): CRPS {_pct(pr['G_E']['crps'])}, RMSE {_pct(pr['G_E']['rmse'])}.",
        "",
        "Itens de EG: "
        + "; ".join(f"{ITEM_TEXT[k]} {_yes(v)}" for k, v in verdict["items"].items())
        + ".",
        "",
        'Itens de G (regra "só a curva"): '
        + "; ".join(f"{ITEM_TEXT[k]} {_yes(v)}" for k, v in verdict["g_items"].items())
        + ".",
        "",
        "**Resultado de G90:** "
        + (
            "**vale**: a variante EG é **candidata a sombra** `ne_ens_mos` (declarar é decisão do Tier 1, por commit à "
            "parte, com o seu próprio registro prospectivo)."
            if verdict["holds"]
            else "**não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada."
        )
        + (
            " O G passaria sozinho: pelo pré-registro isso é outro nome e outro registro."
            if verdict["g_alone"]
            else ""
        ),
        "",
        f"<!-- G90 {json.dumps({'holds': verdict['holds'], 'items': verdict['items'], 'g_alone': verdict['g_alone'], 'family': verdict['family']})} -->",
        "",
        "### Checagem do item 6 da política (família de Holm)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias, {i6['hours']} horas), EG contra E (a `ne_ens`, "
        f"incumbente equivalente): CRPS {_pct(i6['EG_E']['crps'])}, RMSE do q50 {_pct(i6['EG_E']['rmse'])}; EG contra P "
        f"(descritivo): CRPS {_pct(i6['EG_P']['crps'])}, RMSE {_pct(i6['EG_P']['rmse'])}. "
        + (
            "G90 vale e os dois IC contra E ficam acima de 0: entraria na família (m = 11 → 12)."
            if verdict["family"]
            else "A entrada pede G90 e os dois IC contra E > 0; não se cumpre: seria descritiva (`family = false`), m continua 11."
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
    bs = res["by_spread"]
    lines += [
        "",
        f"Ganho de EG contra E por tercil de `mos_sd` do dia (cortes {bs['cuts'][0]:.4f} e {bs['cuts'][1]:.4f}, em y/scale):",
        "",
    ]
    for name, v in bs.items():
        if name != "cuts":
            lines.append(
                f"- {name} ({v['days']} dias): CRPS {_pct(v['crps'])}, RMSE {_pct(v['rmse'])}."
            )
    lines += [
        "",
        f"A curva sozinha: RMSE de `mos_mean × scale` contra o realizado nas horas pontuadas {res['curve_rmse_mw']:.0f} MW "
        f"(RMSE do q50 de P {res['rmse']['P']:.0f} MW). No último mês ({cl.get('month', '—')}, {cl.get('fit_rows', 0)} linhas "
        f"de ajuste), RMSE de `mos_mean` contra `y / scale` dentro da amostra {cl.get('rmse_in', float('nan')):.4f} e fora da "
        f"dobra {cl.get('rmse_oof', float('nan')):.4f}.",
        "",
        f"Importância (ganho, somado nos três quantis) no último ajuste de EG (mês {imp['month']}, {imp['n']} colunas): as 12 "
        f"colunas da H76 somam {100 * imp['ens_total']:.1f} %, as 5 `mos_*` {100 * imp['mos_total']:.1f} % ("
        + ", ".join(f"`{c}` {100 * v:.1f} %" for c, v in imp["mos"].items())
        + "); as oito maiores: "
        + ", ".join(f"`{c}` {100 * v:.1f} %" for c, v in imp["top"])
        + ".",
        "",
        "Contra a referência forte R da H57: não há R da eólica do NE em cache (`data/processed/strong_baseline/` só tem as "
        "usinas), então esta descritiva fica sem número (o pré-registro a pede só se R estiver em cache).",
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    """``algo_gate.write_result`` on this doc (sha of the pre-registration checked)."""
    gate_write_result(DOC, PREREG_SHA, text)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def real_world() -> tuple[World, dict[str, Any]]:
    from ne_solar_ens import offline
    from operational_d1 import load_generation
    from recency_weights import ne_world

    from data.config import Settings

    offline()
    w = ne_world("eol")
    raw, meta = load_raw()
    y = load_generation(Settings(), "eol")
    inits = pd.DatetimeIndex(sorted(raw["init_time"].unique()))
    info = {
        "y_last": str(y.index.max()),
        **meta,
        "runs": len(inits),
        "first_run": str(inits.min().date()),
        "last_run": str(inits.max().date()),
        "members": int(raw["member"].nunique()),
        "listing": json.loads((RAW_DIR / "listing.json").read_text())["points"],
    }
    world = World(frame=w["frame"], feats=w["feats"], raw=raw, capacity=w["capacity"])
    return world, info


def describe() -> int:
    world, info = real_world()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_raw = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    pe = run(world, arms=("E",))
    eq = equality(p_raw, pe["arms"]["E"])
    logger.info("equality %s", eq)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(eq, indent=1))
        raise SystemExit(
            f"P or E does not reproduce its cache: {eq} -- the study stops"
        )
    out = run(world)
    pd.testing.assert_frame_equal(out["raw"]["P"], p_raw, check_exact=True)
    pd.testing.assert_frame_equal(out["raw"]["E"], pe["raw"]["E"], check_exact=True)
    res = evaluate(out, world)
    verdict = gate(res, eq)
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    out["fe"][["issue_date", "hour", *MOS_COLS]].to_parquet(OUT_DIR / "mos.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            {
                "results": res,
                "equality": eq,
                "verdict": verdict,
                "diags": out["diags"],
                "info": info,
                "curve_params": CURVE_PARAMS,
            },
            indent=1,
            default=float,
        )
    )
    write_result(
        render(res, verdict, eq, info, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G90: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
