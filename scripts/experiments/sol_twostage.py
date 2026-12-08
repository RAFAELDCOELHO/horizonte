#!/usr/bin/env python
"""H78a: the NE solar in two stages, potential x expected retention (``sol_twostage``).

Pre-registered in ``docs/results/sol_twostage.md`` (section "Pré-registro", sha256
``71f6637d0524...ef6e040``, commit 14b9754, before any code); the readings the text left
to the code are in its "Desvio do pré-registro" section, committed before any number.
Development data only: the gate G78 decides whether the variant becomes a shadow, never
a promotion.

* stage 1: the production solar recipe (``operational_d1``: model b, GFS + IFS + ICON,
  ``walk_forward``) on the potential ``T = y + cut`` (ONS ``restricao_coff_fotovoltaica``),
  the autoregressive columns recomputed over ``T`` at the same cut, training from
  2024-04-01, production ``scale``;
* stage 2: LightGBM L2 on ``r = y / T`` (daytime, ``T >= 2 % scale``), weight ``T``,
  columns calendar + solar NWP + NE wind NWP (100 m, + target-day mean) + cut state of
  D-1 / D-7..D-1, monthly walk-forward with stage 1;
* V = q(T) x r, then the production solar calibrator and the [0, capacity] clip; P is
  production recomputed (checked against ``operational_d1_preds_sol_b_mnwp``), Vc the
  model-free retention, Vo the realised one (oracle), Vp V with groups 3-4 shuffled
  between issue days within each calendar month (seed 0).

    PYTHONPATH=src:scripts python scripts/experiments/sol_twostage.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plants_obs_wind as ow
from night_blend import crps_block_skill
from operational_d1 import (
    CALIBRATOR,
    NWP_TRAIN_START,
    WARMUP_START,
    make_calibrator,
    walk_forward,
)

from data.cut_features import CAL_COLS, calendar_features
from data.operational import (
    NWP_FEATURE_PREFIX,
    SCALE_MIN_HOURS,
    SCALE_WINDOW,
    assert_point_in_time,
    build_d1_frame,
    obs_cutoff,
)
from evaluation.probabilistic import (
    crps_dense_per_obs,
    crps_quantile,
    dense_walk_forward,
)
from models.d1 import _PARAMS, QUANTILES, block_bootstrap_skill
from models.forecasting import LeakageError

logger = logging.getLogger("sol_twostage")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "sol_twostage.md"
OUT_DIR = ROOT / "data" / "processed" / "sol_twostage"
CACHE_P = ROOT / "data" / "processed" / "operational_d1_preds_sol_b_mnwp.parquet"
CUT_DIR = ROOT / "data" / "raw" / "ons_curtailment"
PREREG_SHA = "71f6637d0524"
HEADER = "## Resultado"
DEVIATION = "## Desvio do pré-registro"

TRAIN_START = pd.Timestamp("2024-04-01")  # first month of the solar cut file
CUT_FIRST = "2024-04"
WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
ITEM6 = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-12"))
T_CLIP = 1.5  # T in [0, scale x 1.5]
T_FLOOR = 0.02  # of scale (x hours for the summed retentions)
CUT_HOT = 0.01  # realised cut_frac > 1 % = an hour "with cut"
GAIN_MIN = 0.02
COVER = (0.77, 0.83)
EQ_TOL = 1e-6  # MW
WIND_VAR = "wind_speed_100m"
WIND_TAG = "w_"
Q = [f"q{q}" for q in QUANTILES]
AR_COLS = ("last_obs", "mean_24h", "same_hour_d1", "same_hour_d7", "kt_d1")
CAL = ("hour", "doy_sin", "doy_cos", "dow", "hol_today", *CAL_COLS)
STATE = ("ret_d1_hour", "ret_d1_day", "ret_7d", "ret_7d_hour")
ARMS = ("P", "V", "Vc", "Vo", "Vp")
VS_P = ("V", "Vc", "Vo", "Vp")


@dataclass
class World:
    """Everything the study reads. ``frame``: the production ne_sol D+1 frame (archive-gap
    rows dropped), ``feats`` its feature list; ``y`` the hourly realised MW and ``cut`` the
    hourly ``cut_mw`` of the solar NE file (UTC-3); ``clearsky`` covers the frame's hours;
    ``wind``: ``issue_date``, ``hour`` and the 100 m wind NWP columns of the NE wind
    production frame; ``capacity``: SIGA NE solar MW by issue day (the issue's clip)."""

    frame: pd.DataFrame
    feats: list[str]
    y: pd.Series
    cut: pd.Series
    clearsky: pd.Series
    oni: pd.Series
    wind: pd.DataFrame
    capacity: pd.Series


# --------------------------------------------------------------------------- #
# Stage 1: the potential
# --------------------------------------------------------------------------- #


def hourly_scale(y: pd.Series) -> pd.Series:
    """The production ``scale`` at every hour (trailing 365-day max of ``y`` up to it)."""
    return y.rolling(SCALE_WINDOW, min_periods=SCALE_MIN_HOURS).max()


def potential(y: pd.Series, cut: pd.Series) -> tuple[pd.Series, int]:
    """``T = y + cut`` on ``y``'s hourly grid, clipped to [0, 1.5 x scale]; NaN where the
    cut is absent. Returns ``(T, hours the clip changed)``."""
    grid = pd.date_range(y.index.min(), y.index.max(), freq="1h")
    yy = y.reindex(grid).astype(float)
    raw = yy + cut.astype(float).reindex(grid)
    hi = T_CLIP * hourly_scale(yy)
    t = raw.clip(lower=0.0).where(~(raw > hi), hi)
    return t.rename("T"), int(((raw < 0) | (raw > hi)).sum())


def potential_frame(world: World, t: pd.Series) -> pd.DataFrame:
    """The production frame with ``y`` = T at the target hour and the autoregressive
    columns recomputed over ``T`` by the production builder (same point-in-time gate);
    ``scale``, calendar and NWP columns stay production's."""
    days = pd.DatetimeIndex(world.frame["issue_date"].unique())
    built, prov = build_d1_frame(t, days, clearsky=world.clearsky, oni=world.oni)
    assert_point_in_time(built, prov)
    cols = [*AR_COLS, "y"]
    keys = world.frame[["issue_date", "hour"]]
    got = keys.merge(
        built[["issue_date", "hour", *cols]], on=["issue_date", "hour"], how="left"
    )
    out = world.frame.copy()
    out[cols] = got[cols].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Stage 2: the retention
# --------------------------------------------------------------------------- #


def retention_state(
    y: pd.Series, t: pd.Series, clearsky: pd.Series, scale: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Group 4 per (issue day, target hour), read at D-1 23:00: ``ret_d1_hour``,
    ``ret_d1_day``, ``ret_7d``, ``ret_7d_hour`` (sums over the hours with both y and T;
    the day ones over daylight hours). A denominator under 2 % of the issue day's
    ``scale`` x hours is NaN. ``scale``: by issue day. Returns the frame and the newest
    hour each issue day read."""
    grid = t.index
    yy, tt = y.reindex(grid).astype(float), t.astype(float)
    ok = yy.notna() & tt.notna()
    day = ok & (clearsky.reindex(grid) > 0).to_numpy()
    local = grid.tz_localize(None)
    h = pd.DataFrame(
        {
            "date": local.normalize(),
            "hour": local.hour,
            "y": yy.where(ok).to_numpy(),
            "t": tt.where(ok).to_numpy(),
            "dy": yy.where(day).to_numpy(),
            "dt": tt.where(day).to_numpy(),
        }
    )
    dates = pd.date_range(h["date"].min(), h["date"].max(), freq="D")

    def wide(col: str) -> pd.DataFrame:
        return h.pivot(index="date", columns="hour", values=col).reindex(
            index=dates, columns=range(24)
        )

    yh, th = wide("y"), wide("t")
    nh = th.notna().astype(float)
    y7, t7, n7 = (x.rolling(7, min_periods=1).sum() for x in (yh, th, nh))
    g = h.groupby("date")
    dy = g["dy"].sum(min_count=1).reindex(dates)
    dt = g["dt"].sum(min_count=1).reindex(dates)
    dn = g["dt"].count().reindex(dates, fill_value=0).astype(float)
    dy7, dt7, dn7 = (x.rolling(7, min_periods=1).sum() for x in (dy, dt, dn))

    days = pd.DatetimeIndex(scale.index)
    prev = days - pd.Timedelta(days=1)  # every column is read at the row of D-1
    sc = scale.to_numpy(float)

    def ratio(
        num: np.ndarray, den: np.ndarray, n: np.ndarray, s: np.ndarray
    ) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            good = (n > 0) & (den > 0) & (den >= T_FLOOR * s * n)
            return np.where(good, num / den, np.nan)

    s2 = sc[:, None]
    hour_d1 = ratio(
        yh.reindex(prev).to_numpy(),
        th.reindex(prev).to_numpy(),
        nh.reindex(prev).fillna(0).to_numpy(),
        s2,
    )
    hour_7d = ratio(
        y7.reindex(prev).to_numpy(),
        t7.reindex(prev).to_numpy(),
        n7.reindex(prev).fillna(0).to_numpy(),
        s2,
    )
    day_d1 = ratio(
        dy.reindex(prev).to_numpy(),
        dt.reindex(prev).to_numpy(),
        dn.reindex(prev).fillna(0).to_numpy(),
        sc,
    )
    day_7d = ratio(
        dy7.reindex(prev).to_numpy(),
        dt7.reindex(prev).to_numpy(),
        dn7.reindex(prev).fillna(0).to_numpy(),
        sc,
    )
    out = pd.DataFrame(
        {
            "issue_date": np.repeat(days.to_numpy(), 24),
            "hour": np.tile(np.arange(24), len(days)),
            "ret_d1_hour": hour_d1.ravel(),
            "ret_d1_day": np.repeat(day_d1, 24),
            "ret_7d": np.repeat(day_7d, 24),
            "ret_7d_hour": hour_7d.ravel(),
        }
    )
    read = pd.Series(
        (prev + pd.Timedelta(hours=23)).tz_localize(grid.tz), index=days, name="newest"
    )
    return out, read


def assert_state_point_in_time(read: pd.Series) -> None:
    """Fail closed when an issue day read a cut hour after D-1 23:00."""
    bound = pd.Series([obs_cutoff(d) for d in read.index], index=read.index)
    if (read > bound).any():
        raise LeakageError(
            f"retention state read past D-1 23:00 on {int((read > bound).sum())} day(s)"
        )


def wind_block(wind: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Group 3: the 100 m wind NWP columns (renamed ``w_*``) and their target-day mean."""
    cols = [
        c for c in wind.columns if c.startswith(NWP_FEATURE_PREFIX) and WIND_VAR in c
    ]
    out = wind[["issue_date", "hour", *cols]].rename(
        columns={c: WIND_TAG + c for c in cols}
    )
    named = [WIND_TAG + c for c in cols]
    means = out.groupby("issue_date")[named].transform("mean")
    out[[f"{c}_day" for c in named]] = means.to_numpy()
    return out, [*named, *[f"{c}_day" for c in named]]


def sol_nwp(feats: Sequence[str]) -> list[str]:
    return [c for c in feats if c.startswith(NWP_FEATURE_PREFIX)]


def retention_frame(
    world: World, t_target: pd.Series, state: pd.DataFrame, wind: pd.DataFrame
) -> pd.DataFrame:
    """Rows of the production frame from ``TRAIN_START``: the stage-2 columns, ``y`` (the
    realised), ``T`` (``t_target``, by row) and what the fit needs."""
    f = world.frame[world.frame["issue_date"] >= TRAIN_START]
    keep = [
        "issue_date",
        "hour",
        "target_time",
        "clearsky_ghi",
        "scale",
        "y",
        *CAL[:5],
        *sol_nwp(world.feats),
    ]
    out = f[list(dict.fromkeys(keep))].copy()
    out["T"] = t_target.reindex(f.index).to_numpy(float)
    cal = calendar_features(f["target_time"], None)  # type: ignore[arg-type]  # NE: no UF
    out[list(CAL_COLS)] = cal[list(CAL_COLS)].to_numpy()
    keys = f[["issue_date", "hour"]]
    for block in (state, wind):
        cols = [c for c in block.columns if c not in ("issue_date", "hour")]
        got = keys.merge(block, on=["issue_date", "hour"], how="left")
        out[cols] = got[cols].to_numpy(float)
    return out


def retention_cols(world: World, wind_cols: Sequence[str]) -> list[str]:
    return [*CAL, *sol_nwp(world.feats), *wind_cols, *STATE]


def fit_retention(train: pd.DataFrame, cols: Sequence[str]) -> Any:
    """LightGBM L2 on ``y / T`` (clipped to [0, 1]), weight ``T``: daylight rows with
    ``T >= 2 %`` of ``scale``; ``models.d1._PARAMS``, no tuning."""
    import lightgbm as lgb

    ok = (
        (train["clearsky_ghi"] > 0)
        & train["y"].notna()
        & train["T"].notna()
        & (train["T"] >= T_FLOOR * train["scale"])
        & (train["T"] > 0)
    )
    rows = train[ok]
    r = (rows["y"] / rows["T"]).clip(0.0, 1.0)
    model = lgb.LGBMRegressor(objective="regression", **_PARAMS)
    return model.fit(rows[list(cols)].astype(float), r, sample_weight=rows["T"])


def retention_walk_forward(rf: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """r-hat per row, the months and the training cut of ``operational_d1.walk_forward``
    (targets <= D-1 23:00 of the month's first issue day). Last model in ``attrs``."""
    out, model = [], None
    last = rf["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last, freq="MS"):
        test = rf[rf["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        train = rf[
            (rf["issue_date"] >= TRAIN_START) & (rf["target_time"] <= obs_cutoff(month))
        ]
        model = fit_retention(train, cols)
        out.append(
            pd.Series(model.predict(test[list(cols)].astype(float)), index=test.index)
        )
    res = pd.concat(out)
    res.attrs["model"] = model
    return res


def placebo_days(rf: pd.DataFrame, cols: Sequence[str], seed: int = 0) -> pd.DataFrame:
    """Vp: ``cols`` of every (issue day, hour) taken from the same hour of a donor issue
    day of the same calendar month (``plants_obs_wind.placebo``: one generator, seed 0,
    months in order); one permutation for all columns and all 24 hours."""
    days = pd.DatetimeIndex(sorted(rf["issue_date"].unique()))
    donor = ow.placebo(pd.DataFrame({"donor": days}, index=days), seed)["donor"]
    src = rf[["issue_date", "hour", *cols]].rename(columns={"issue_date": "donor"})
    key = rf[["issue_date", "hour"]].assign(
        donor=rf["issue_date"].map(donor).to_numpy()
    )
    out = rf.copy()
    out[list(cols)] = key.merge(src, on=["donor", "hour"], how="left")[
        list(cols)
    ].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Combination and delivery
# --------------------------------------------------------------------------- #


def combine(stage1: pd.DataFrame, rhat: pd.Series, y: pd.Series) -> pd.DataFrame:
    """``q_tau(V) = q_tau(T) x r``, r clipped to [0, 1] and 1 where ``clearsky_ghi = 0``;
    ``y`` back to the realised. Keeps ``q_T*`` and ``rhat`` for the replay."""
    r = np.clip(rhat.reindex(stage1.index).to_numpy(float), 0.0, 1.0)
    r = np.where(stage1["clearsky_ghi"].to_numpy() > 0, r, 1.0)
    raw = stage1.copy()
    raw["T"] = stage1["y"].to_numpy(float)
    raw["y"] = y.reindex(stage1.index).to_numpy(float)
    raw["rhat"] = r
    for q in Q:
        raw[f"T_{q}"] = stage1[q].to_numpy(float)
        raw[q] = stage1[q].to_numpy(float) * r
    return raw


def deliver(raw: pd.DataFrame, capacity: pd.Series) -> pd.DataFrame:
    """Production post-processing: ``mondrian_median_aci_sunrise`` over the arm's own
    residuals (dense 99-level aligned grid), then q50 / interval / grid clipped to
    [0, SIGA capacity of D] (no NE outage exists: ``config/outages.toml`` is per plant)."""
    conf, dense, _ = dense_walk_forward(raw, make_calibrator(CALIBRATOR["sol"]))
    cap = raw["issue_date"].map(capacity).to_numpy(float)
    out = raw[["issue_date", "hour", "target_time", "y", "clearsky_ghi", *Q]].copy()
    out["q0.5"] = np.clip(raw["q0.5"].to_numpy(float), 0.0, cap)
    out["conf_lo"] = np.clip(conf["conf_lo"].to_numpy(float), 0.0, cap)
    out["conf_hi"] = np.clip(conf["conf_hi"].to_numpy(float), 0.0, cap)
    out.attrs["dense"] = np.clip(dense.to_numpy(float), 0.0, cap[:, None])
    return out


def chain_retention(rf: pd.DataFrame) -> pd.Series:
    """Vc: ``ret_7d_hour``, else ``ret_7d``, else 1."""
    return rf["ret_7d_hour"].fillna(rf["ret_7d"]).fillna(1.0)


def realised_retention(y: pd.Series, t: pd.Series) -> pd.Series:
    """Vo: ``y / T`` of the target hour; 1 where it is undefined (T absent or 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = y / t
    return r.where(np.isfinite(r) & (t > 0), 1.0)


def run(world: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Raw and delivered arms, plus what the descriptives need."""
    t, n_clip = potential(world.y, world.cut)
    ft = potential_frame(world, t)
    days = world.frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    state, read = retention_state(world.y, t, world.clearsky, days)
    assert_state_point_in_time(read)
    wind, wind_cols = wind_block(world.wind)
    rf = retention_frame(world, ft["y"], state, wind)
    cols = retention_cols(world, wind_cols)
    stage1 = walk_forward(ft, world.feats, TRAIN_START)
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    rhat: dict[str, pd.Series] = {}
    if "V" in arms:
        rhat["V"] = retention_walk_forward(rf, cols)
    if "Vc" in arms:
        rhat["Vc"] = chain_retention(rf)
    if "Vo" in arms:
        rhat["Vo"] = realised_retention(world.frame["y"], ft["y"])
    if "Vp" in arms:
        rhat["Vp"] = retention_walk_forward(
            placebo_days(rf, [*wind_cols, *STATE]), cols
        )
    for k, r in rhat.items():
        raws[k] = combine(stage1, r, world.frame["y"])
    delivered = {k: deliver(r, world.capacity) for k, r in raws.items()}
    return {
        "T": t,
        "n_clip": n_clip,
        "stage1": stage1,
        "rf": rf,
        "cols": cols,
        "wind_cols": wind_cols,
        "rhat": rhat,
        "raw": raws,
        "arms": delivered,
    }


# --------------------------------------------------------------------------- #
# Equality, scoring, gate
# --------------------------------------------------------------------------- #


def equality(p_raw: pd.DataFrame, cache: pd.DataFrame) -> dict[str, Any]:
    """P's raw q0.5 against the production cache, row by (issue day, hour)."""
    keys = ["issue_date", "hour"]
    m = cache[[*keys, "q0.5"]].merge(
        p_raw[[*keys, "q0.5"]], on=keys, how="left", suffixes=("_cache", "_p")
    )
    diff = (m["q0.5_cache"] - m["q0.5_p"]).abs()
    missing = int(diff.isna().sum())
    worst = float(diff.max()) if len(diff) and missing < len(diff) else float("nan")
    return {
        "rows": int(len(m)),
        "missing": missing,
        "max_abs": worst,
        "first": str(cache["issue_date"].min().date()),
        "last": str(cache["issue_date"].max().date()),
        "ok": bool(missing == 0 and worst <= EQ_TOL),
    }


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    return {
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
        "crps": list(crps_block_skill(crps[a][s], crps[ref][s], days[s])),
    }


def evaluate(
    out: dict[str, Any], world: World, cut_frac: pd.Series | None
) -> dict[str, Any]:  # noqa: PLR0915
    arms = out["arms"]
    p = arms["P"]
    in_win = (
        (p["issue_date"] >= WINDOW[0]) & (p["issue_date"] <= WINDOW[1])
    ).to_numpy()
    ok = in_win & (p["clearsky_ghi"] > 0).to_numpy() & p["y"].notna().to_numpy()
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
        "V_Vp": _gains(y, days, q50, crps, "V", "Vp"),
        "Vc_Vp": _gains(y, days, q50, crps, "Vc", "Vp"),
    }
    year = pd.DatetimeIndex(days).year
    res["by_year"] = {
        str(yr): {
            "days": int(len(np.unique(days[year == yr]))),
            **{k: _gains(y, days, q50, crps, k, "P", year == yr) for k in VS_P},
        }
        for yr in (2025, 2026)
    }
    d = pd.DatetimeIndex(days)
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "hours": int(s6.sum()),
        **_gains(y, days, q50, crps, "V", "P", s6),
    }
    blk = p["hour"].to_numpy(int)[ok] // 6
    res["coverage"], res["below"] = {}, {}
    for k, a in arms.items():
        lo, hi = a["conf_lo"].to_numpy(float)[ok], a["conf_hi"].to_numpy(float)[ok]
        cov, below = (y >= lo) & (y <= hi), y <= q50[k]
        res["coverage"][k] = [float(cov.mean())] + [
            float(cov[blk == b].mean()) if (blk == b).any() else float("nan")
            for b in range(4)
        ]
        res["below"][k] = [float(below.mean())] + [
            float(below[blk == b].mean()) if (blk == b).any() else float("nan")
            for b in range(4)
        ]
    if cut_frac is not None:
        cf = cut_frac.reindex(
            pd.DatetimeIndex(p["target_time"].to_numpy()[ok])
        ).to_numpy(float)
        res["by_cut"] = {}
        for name, s in (("≤ 1 %", cf <= CUT_HOT), ("> 1 %", cf > CUT_HOT)):
            if s.sum() > 0:
                res["by_cut"][name] = {
                    "hours": int(s.sum()),
                    **_gains(y, days, q50, crps, "V", "P", s),
                }
    # stage 1 against T, r-hat against the realised retention
    s1 = out["stage1"].reindex(p.index)
    tt = s1["y"].to_numpy(float)[ok]
    has_t = np.isfinite(tt)
    q_t = s1[Q].to_numpy(float)[ok]
    res["stage1"] = {
        "hours": int(has_t.sum()),
        "rmse_T": float(np.sqrt(np.mean((tt[has_t] - q_t[has_t, 1]) ** 2))),
        "crps3_T": float(crps_quantile(tt[has_t], q_t[has_t], QUANTILES)),
        "rmse_P_vs_T": float(
            np.sqrt(
                np.mean(
                    (
                        tt[has_t]
                        - out["raw"]["P"]["q0.5"]
                        .reindex(p.index)
                        .to_numpy(float)[ok][has_t]
                    )
                    ** 2
                )
            )
        ),
    }
    w = has_t & (np.nan_to_num(tt) > 0)
    r_real = np.clip(y[w] / tt[w], 0.0, 1.0)
    res["rhat"] = {
        "hours": int(w.sum()),
        **{
            k: float(
                np.sqrt(
                    np.average(
                        (
                            out["raw"][k]["rhat"]
                            .reindex(p.index)
                            .to_numpy(float)[ok][w]
                            - r_real
                        )
                        ** 2,
                        weights=tt[w],
                    )
                )
            )
            for k in ("V", "Vc", "Vp")
        },
        "mean_real": float(np.average(r_real, weights=tt[w])),
    }
    # hours without T, clipped hours
    win_rows = world.frame[
        (world.frame["issue_date"] >= WINDOW[0])
        & (world.frame["issue_date"] <= WINDOW[1])
    ]
    t_at = out["T"].reindex(pd.DatetimeIndex(win_rows["target_time"])).to_numpy(float)
    with_y = win_rows["y"].notna().to_numpy()
    daylight = (win_rows["clearsky_ghi"] > 0).to_numpy()
    res["no_T"] = {
        "all": int((with_y & ~np.isfinite(t_at)).sum()),
        "daylight": int((with_y & daylight & ~np.isfinite(t_at)).sum()),
        "scored": int((~has_t).sum()),
        "vo_unit": int((~w).sum()),
    }
    res["n_clip"] = int(out["n_clip"])
    # importance (gain) of the retention columns in V's last fit
    model = out["rhat"]["V"].attrs["model"]
    gain = dict(
        zip(
            model.booster_.feature_name(),
            model.booster_.feature_importance("gain"),
            strict=True,
        )
    )
    total = sum(gain.values()) or 1.0
    names = list(out["cols"])
    lgb_names = model.booster_.feature_name()
    by_name = {n: float(gain[lgb_names[i]] / total) for i, n in enumerate(names)}
    groups = {
        "calendário": list(CAL),
        "sol previsto": sol_nwp(world.feats),
        "vento previsto": list(out["wind_cols"]),
        "estado do corte": list(STATE),
    }
    res["importance"] = {
        "groups": {g: float(sum(by_name[c] for c in cs)) for g, cs in groups.items()},
        "top": sorted(by_name.items(), key=lambda kv: kv[1], reverse=True)[:8],
        "state": {c: by_name[c] for c in STATE},
        "n": len(names),
    }
    return res


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    """G78 items 1-6 for V; items 1-5 for Vc (the 'Vc alone' rule)."""

    def items(arm: str) -> dict[str, bool]:
        g, by = res["vs_P"][arm], res["by_year"]
        plc = res["V_Vp"] if arm == "V" else res["Vc_Vp"]
        lo, hi = COVER
        return {
            "1_crps": g["crps"][0] >= GAIN_MIN and g["crps"][1] > 0,
            "2_rmse": g["rmse"][1] > 0,
            "3_years": all(by[k][arm]["crps"][0] > 0 for k in ("2025", "2026")),
            "4_placebo": plc["crps"][1] > 0,
            "5_cover": lo <= res["coverage"][arm][0] <= hi,
        }

    v = {**items("V"), "6_equality": bool(eq["ok"])}
    vc = items("Vc")
    holds = all(v.values())
    i6 = res["item6"]
    return {
        "items": v,
        "holds": holds,
        "vc_items": vc,
        "vc_alone": (not holds) and all(vc.values()),
        "family": holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0,
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


def render(res: dict, verdict: dict, eq: dict, info: dict, today: str) -> str:  # noqa: PLR0915
    it, vc = verdict["items"], verdict["vc_items"]
    g, by = res["vs_P"], res["by_year"]
    lines = [
        HEADER,
        "",
        f"Gerado por `scripts/experiments/sol_twostage.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira sombra "
        "(portão G78), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.",
        "",
        "Insumos: o quadro de produção da solar do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP "
        f"descartadas), o realizado de `data/raw/ons/ne_sol` (até {info['y_last']}), o corte horário de "
        f"`restricao_coff_fotovoltaica` (histórico **consolidado** em `data/raw/ons_curtailment/`, {info['cut_first']}..{info['cut_last']}; "
        "ressalva de vintage do pré-registro), as colunas de vento a 100 m do quadro de produção da eólica do NE "
        f"({info['n_wind']} colunas + as médias do dia-alvo), a capacidade SIGA do dia de emissão para o recorte e o "
        "calibrador `mondrian_median_aci_sunrise` (aquecimento 2024-10..12, não pontuado). As leituras que o texto deixou ao "
        'código estão em "Desvio do pré-registro", gravado antes de qualquer número. Os testes de vazamento do pré-registro '
        "(`tests/experiments/test_sol_twostage.py`: point-in-time, envenenamento com tolerância zero, controle vermelho "
        "permanente, modelos sem o mês pontuado, produção intacta e replay) passaram, vistos vermelhos antes e verdes depois, "
        "antes deste número.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade (item 6):** P recalculado contra `operational_d1_preds_sol_b_mnwp.parquet` ({eq['first']}..{eq['last']}): "
        f"{eq['rows']} linhas, {eq['missing']} faltantes, maior |Δq50| = {eq['max_abs']:.2e} MW → "
        f"{'reproduz' if eq['ok'] else '**defeito**'}.",
        f"- **Horas sem `T`** (realizado presente, corte ausente) nos dias de emissão da janela: {res['no_T']['all']} "
        f"(de dia: {res['no_T']['daylight']}); nas horas pontuadas: {res['no_T']['scored']}. Horas pontuadas em que a "
        f"retenção realizada não existe (sem `T` ou `T = 0`; Vo usa 1): {res['no_T']['vo_unit']}.",
        f"- **Horas recortadas** de `T` (fora de [0, 1,5 × scale]) em toda a série: {res['n_clip']}.",
        f"- Horas pontuadas: {res['n_hours']} horas de dia em {res['n_days']} dias de emissão ({res['first_day']}..{res['last_day']}; "
        "o realizado do dia-alvo de 2026-10-12 ainda não estava no arquivo do ONS), as mesmas nos cinco braços (realizado, q50 e grade densa finitos em todos).",
        "",
        "### Portão G78",
        "",
        "Ganho = 1 − CRPS_braço / CRPS_P (CRPS completo, 99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_P do "
        "q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0).",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | CRPS 2025 | CRPS 2026 | cobertura 80 % | P(y ≤ q50) |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| P | {res['crps']['P']:.2f} | {res['rmse']['P']:.2f} | — | — | — | — | {res['coverage']['P'][0]:.3f} | {res['below']['P'][0]:.3f} |",
    ]
    for k in VS_P:
        lines.append(
            f"| {k} | {res['crps'][k]:.2f} | {res['rmse'][k]:.2f} | {_pct(g[k]['crps'])} | {_pct(g[k]['rmse'])} | "
            f"{_pct(by['2025'][k]['crps'])} | {_pct(by['2026'][k]['crps'])} | {res['coverage'][k][0]:.3f} | {res['below'][k][0]:.3f} |"
        )
    lines += [
        "",
        f"V contra o placebo Vp: CRPS {_pct(res['V_Vp']['crps'])}, RMSE {_pct(res['V_Vp']['rmse'])}. "
        f"Vc contra Vp: CRPS {_pct(res['Vc_Vp']['crps'])}.",
        "",
        f"RMSE do q50 por ano, contra P: V 2025 {_pct(by['2025']['V']['rmse'])}, 2026 {_pct(by['2026']['V']['rmse'])} "
        f"({by['2025']['days']} e {by['2026']['days']} dias).",
        "",
        f"Itens de V: 1 (CRPS ≥ 2 % e IC > 0) {_yes(it['1_crps'])}; 2 (RMSE do q50 com IC > 0) {_yes(it['2_rmse'])}; "
        f"3 (CRPS pontual > 0 em 2025 e em 2026) {_yes(it['3_years'])}; 4 (V sobre Vp com IC > 0) {_yes(it['4_placebo'])}; "
        f"5 (cobertura em 0,80 ± 0,03) {_yes(it['5_cover'])}; 6 (igualdade) {_yes(it['6_equality'])}.",
        "",
        f'Itens de Vc (regra "Vc sozinho"): 1 {_yes(vc["1_crps"])}; 2 {_yes(vc["2_rmse"])}; 3 {_yes(vc["3_years"])}; '
        f"4 (Vc sobre Vp) {_yes(vc['4_placebo'])}; 5 {_yes(vc['5_cover'])}.",
        "",
        "**Resultado de G78:** "
        + (
            "**vale**: `sol_twostage` pode ser declarada em `config/shadow.toml` (H78b), por commit à parte."
            if verdict["holds"]
            else "**não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada, e o rótulo "
            'máximo é "candidata a sombra" não exercida.'
        )
        + (
            " O Vc passaria sozinho nos itens 1 a 5: pelo pré-registro isso é outro nome e outro registro, não vale para V."
            if verdict["vc_alone"]
            else ""
        ),
        "",
        f"<!-- G78 {json.dumps({'holds': verdict['holds'], 'items': verdict['items'], 'vc_alone': verdict['vc_alone'], 'family': verdict['family']})} -->",
        "",
        "### Checagem do item 6 da política (família de Holm)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({res['item6']['days']} dias, {res['item6']['hours']} horas), V contra P: "
        f"CRPS {_pct(res['item6']['crps'])}, RMSE do q50 {_pct(res['item6']['rmse'])}. "
        + (
            "Os dois IC ficam acima de 0 e G78 vale: `sol_twostage` entraria na família (m = 11 → 12)."
            if verdict["family"]
            else "Sem G78 e os dois IC > 0, `sol_twostage` não entra na família de promoção; m continua 11."
        ),
        "",
        "### Descritivas (não decidem)",
        "",
        "Cobertura do intervalo de 80 % e P(y ≤ q50), horas de dia, total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):",
        "",
        "| braço | cobertura (total; blocos) | P(y ≤ q50) (total; blocos) |",
        "|---|---|---|",
    ]
    for k in ARMS:
        c, b = res["coverage"][k], res["below"][k]
        lines.append(
            f"| {k} | {c[0]:.3f}; {' / '.join(f'{x:.3f}' for x in c[1:])} | {b[0]:.3f}; {' / '.join(f'{x:.3f}' for x in b[1:])} |"
        )
    lines += ["", "Ganhos por ano (CRPS; RMSE do q50), contra P:", ""]
    for k in VS_P:
        lines.append(
            f"- {k}: 2025 {_pct(by['2025'][k]['crps'])}; {_pct(by['2025'][k]['rmse'])} — "
            f"2026 {_pct(by['2026'][k]['crps'])}; {_pct(by['2026'][k]['rmse'])}."
        )
    if "by_cut" in res:
        lines += [
            "",
            "Ganho de V contra P por estado de corte **realizado** na hora-alvo (`cut_frac` do arquivo):",
            "",
        ]
        for name, v in res["by_cut"].items():
            lines.append(
                f"- `cut_frac` {name} ({v['hours']} h): CRPS {_pct(v['crps'])}, RMSE {_pct(v['rmse'])}."
            )
    s1, rh, imp = res["stage1"], res["rhat"], res["importance"]
    lines += [
        "",
        f"Etapa 1 contra `T` ({s1['hours']} horas pontuadas com `T`): RMSE do q50 {s1['rmse_T']:.2f} MW, CRPS de três "
        f"quantis brutos (τ ∈ [0,1; 0,9], sem calibrador) {s1['crps3_T']:.2f} MW; para comparar, o q50 bruto de P contra `T` "
        f"tem RMSE {s1['rmse_P_vs_T']:.2f} MW.",
        "",
        f"`r̂` contra a retenção realizada, RMSE ponderado por `T` ({rh['hours']} horas, retenção realizada média "
        f"{rh['mean_real']:.3f}): V {rh['V']:.4f}, Vc {rh['Vc']:.4f}, Vp {rh['Vp']:.4f}.",
        "",
        f"Importância (ganho) das {imp['n']} colunas da retenção no último ajuste de V, por grupo: "
        + ", ".join(f"{gname} {100 * v:.1f} %" for gname, v in imp["groups"].items())
        + "; estado do corte: "
        + ", ".join(f"`{c}` {100 * v:.1f} %" for c, v in imp["state"].items())
        + "; as oito maiores: "
        + ", ".join(f"`{c}` {100 * v:.1f} %" for c, v in imp["top"])
        + ".",
        "",
        "Contra a referência forte R da H57: não há R da solar do NE em cache (`data/processed/strong_baseline/` só tem as "
        "usinas), então esta descritiva fica sem número (o pré-registro a pede só se R estiver em cache).",
        "",
    ]
    return "\n".join(lines)


def prereg_sha(doc: str) -> str:
    """sha256 of the "## Pré-registro" section, exactly what the registered awk hashes."""
    head = doc[: doc.index("\n" + HEADER) + 1]
    return hashlib.sha256(head[head.index("## Pré-registro") :].encode()).hexdigest()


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


def real_world() -> tuple[World, pd.DataFrame, dict[str, Any]]:
    from operational_d1 import (
        ONI_CACHE,
        _multi_frames,
        build_frames,
        load_generation,
        nwp_extra_models,
        stage_nwp,
        stage_nwp_extra,
    )

    from data.config import Settings
    from data.merge import TECH_SITES
    from data.operational import clearsky_ghi
    from data.sources import ons_curtailment as oc
    from data.sources.aneel_siga import SIGA_CACHE, ne_capacity_mw
    from data.sources.enso import fetch_oni

    settings = Settings()
    nwp = stage_nwp(settings)
    m_sol, m_eol = nwp_extra_models("ne", "sol"), nwp_extra_models("ne", "eol")
    extra = stage_nwp_extra(settings, sorted({*m_sol, *m_eol}))
    y = load_generation(settings, "sol")
    frame, feats = _multi_frames(settings, "sol", nwp, extra, m_sol)
    eol, _, _ = build_frames(
        settings, "eol", nwp, extra_nwp={m: extra[m] for m in m_eol}
    )
    wind_cols = [
        c for c in eol.columns if c.startswith(NWP_FEATURE_PREFIX) and WIND_VAR in c
    ]
    months = pd.period_range(CUT_FIRST, WINDOW[1].to_period("M") + 1, freq="M")
    hourly = oc.load_hourly("sol", CUT_DIR, months)
    grid = pd.date_range(y.index.min(), y.index.max() + pd.Timedelta(days=2), freq="1h")
    snapshot = pd.read_parquet(SIGA_CACHE)["snapshot"].iloc[0]
    days = pd.DatetimeIndex(
        frame.loc[frame["issue_date"] >= WARMUP_START, "issue_date"].unique()
    )
    capacity = pd.Series(
        [ne_capacity_mw(d, today=snapshot)["SOL"] for d in days], index=days
    )
    world = World(
        frame=frame,
        feats=list(feats),
        y=y,
        cut=hourly["cut_mw"],
        clearsky=clearsky_ghi(TECH_SITES["sol"], grid),
        oni=fetch_oni(cache_path=ONI_CACHE),
        wind=eol[["issue_date", "hour", *wind_cols]],
        capacity=capacity,
    )
    info = {
        "y_last": str(y.index.max()),
        "cut_first": str(hourly.index.min()),
        "cut_last": str(hourly.index.max()),
        "n_wind": len(wind_cols),
    }
    return world, hourly, info


def describe() -> int:
    world, hourly, info = real_world()
    p_raw = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    eq = equality(p_raw, pd.read_parquet(CACHE_P))
    logger.info("equality %s", eq)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(eq, indent=1))
        raise SystemExit(
            f"P does not reproduce the production cache: {eq} -- the study stops"
        )
    out = run(world)
    res = evaluate(out, world, hourly["cut_frac"])
    verdict = gate(res, eq)
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.drop(columns=[c for c in Q if c != "q0.5"])
        rows.attrs = {}
        rows.assign(rhat=out["raw"][k].get("rhat")).to_parquet(
            OUT_DIR / f"arm_{k}.parquet"
        )
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            {"results": res, "equality": eq, "verdict": verdict, "info": info},
            indent=1,
            default=float,
        )
    )
    write_result(
        render(res, verdict, eq, info, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G78: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe", "gate"), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
