#!/usr/bin/env python
"""Predict the *possible* generation and the cut apart, then combine?

Question: is the D+1 realized generation of a wind plant better forecast by
(possible = realized + ONS curtailment) x (1 - predicted cut share) than by the
production model, which learns the already-curtailed realized series directly?

Same protocol as ``scripts/plants_d1.py`` (issue D 13:00 BRT, target D+1 00-23 h,
observations <= D-1 23:00, monthly-refit LightGBM quantile on GFS NWP at the
plant, production calibrator, scored on issue days >= 2025-01-01) and the same
meteorological features. Variants (all scored against the REALIZED series):

- ``a``  production: target = realized.
- ``b``  possible alone (target = clip(realized + cut, 0, capacity); its
         autoregressive columns are those of the possible series). Scored
         against realized (shows how much the cut weighs) and against possible.
- ``c``  possible x retention: quantile model of the possible plus a quantile
         model of the retention r = realized / possible (weighted by possible,
         features = calendar + cut state + NWP, no generation columns); the two
         predictive distributions are combined by Monte Carlo (independent draws,
         11 knots, latin hypercube) and the q10/q50/q90 of the product are
         calibrated on the realized series like the others.
- ``d``  production + cut state (hourly/daily lagged cut, calendar of the risk
         model incl. the plant's state holidays). ``d_placebo`` shuffles those
         columns across days (control for the cost of extra noisy columns).

CRITERION, DECLARED BEFORE SEEING THE TEST (Tier-1 brief): promote the best
variant if the RMSE gain over ``a`` has a 95 % day-block-bootstrap CI entirely
above 0 in BOTH plants AND the calibrated 80 % interval covers 0.75-0.85 in both.
Extra rule for ``d``: its gain over ``d_placebo`` must also have CI above 0.
No hyper-parameter was tuned: LightGBM parameters are ``models.d1._PARAMS``,
quantile knots, thresholds and MC size are fixed below.

Point-in-time: cut hours are published with the same lag as generation (ONS
rewrites the monthly constrained-off CSV ~12:07 BRT with D-1 complete, see
``data.sources.ons_curtailment.PUBLICATION_LAG_DAYS``), so every cut feature
reads timestamps <= D-1 23:00; ``tests/scripts/test_potential_target.py`` poisons
all later hours and requires identical features.

    PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/potential_target.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import operational_d1 as od
import pandas as pd
import plants_d1 as pd1

from data.config import Settings
from data.holidays_br import holiday_features
from data.operational import obs_cutoff
from data.plants import Plant, load_plant_series, load_plants
from data.sources import ons_curtailment as oc
from data.sources.enso import fetch_oni
from evaluation.metrics import rmse
from evaluation.probabilistic import crps_quantile
from models.d1 import _PARAMS, QUANTILES, D1QuantileModel, block_bootstrap_skill

logger = logging.getLogger("potential_target")

RAW_CUT_DIR = Path("data/raw/ons_curtailment")
PLANTS_CONFIG = Path("config/plants.toml")
ONS_FORECAST_DIR = Path("data/operational/ons_forecast")
CUT_START = "2024-02"  # first month of the constrained-off CSVs we hold
TEST_START = od.TEST_START
CUT_HOT = 0.01  # an hour "with cut": cut > 1 % of capacity (as in ons_compare)
POT_FLOOR = 0.02  # retention is trained where the possible is >= 2 % of capacity
# Knots of the two predictive distributions (fixed a priori, not tuned).
MC_TAUS = (0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95)
MC_DRAWS = 1000
N_BOOT = 1000
CRITERION_COVER = (0.75, 0.85)
VARIANTS = ("a", "b", "c", "d", "d_placebo", "d_lag2", "c_bounds")
CUT_COLS = (
    "cut_last",
    "cut_mean_24h",
    "cut_mean_7d",
    "cut_hot_7d",
    "cut_d1_hour",
    "cut_d7_hour",
    "cut_hour_mean7",
)
CAL_COLS = ("is_sat", "is_sun", "hol_eve", "hol_after", "hol_bridge", "hol_uf")
Q3 = [f"q{q}" for q in QUANTILES]


# --------------------------------------------------------------------------- #
# Target: possible generation = realized + cut
# --------------------------------------------------------------------------- #


def load_cut_hourly(plant: Plant, root: Path = RAW_CUT_DIR) -> pd.Series:
    """Hourly mean curtailed MW (all ONS reasons) from the half-hourly CSVs."""
    months = pd.period_range(CUT_START, pd.Timestamp.now(), freq="M")
    half = oc.load_plant_halfhourly([plant], root, months)
    if half.empty:
        raise SystemExit(f"no curtailment CSV for {plant.id} under {root}")
    cols = [c for c in half.columns if c.startswith("cut_")]
    slot = half.set_index("timestamp")[cols].sum(axis=1)
    return slot.groupby(slot.index.floor("h")).mean().rename("cut_mw")


def potential_series(gen: pd.Series, cut: pd.Series, capacity: float) -> pd.Series:
    """possible = realized + cut, clipped to [0, capacity]; NaN where cut is unknown."""
    cut = cut.reindex(gen.index)
    pot = (gen + cut.clip(lower=0.0)).clip(lower=0.0, upper=capacity)
    return pot.where(cut.notna()).rename("potential_mw")


def target_quality(plant: Plant, gen: pd.Series, cut: pd.Series) -> dict:
    """Checks on the possible-generation target (hours, holes, over-capacity)."""
    cap = plant.capacity_mw
    cut_a = cut.reindex(gen.index)
    window = gen.index >= cut.index.min()
    raw = gen + cut_a.clip(lower=0.0)
    known = cut_a.notna() & window
    grid = pd.date_range(cut.index.min(), cut.index.max(), freq="1h")
    quality = {
        "hours_realized_in_cut_window": int(window.sum()),
        "hours_cut_known": int(known.sum()),
        "hours_cut_missing": int((window & cut_a.isna()).sum()),
        "holes_in_cut_grid": int(len(grid.difference(cut.index))),
        "hours_cut_gt_1pct_cap": int((cut_a[known] > CUT_HOT * cap).sum()),
        "share_cut_gt_1pct_cap": float((cut_a[known] > CUT_HOT * cap).mean()),
        "mean_cut_mw": float(cut_a[known].mean()),
        "mean_realized_mw": float(gen[known].mean()),
        "hours_over_capacity": int((raw[known] > cap).sum()),
        "hours_over_105pct": int((raw[known] > 1.05 * cap).sum()),
        "max_realized_plus_cut_mw": float(raw[known].max()),
        "hours_cut_gt_capacity": int((cut_a[known] > cap).sum()),
    }
    try:  # sanity: ONS own forecast is said to be the potential (ons_compare.md)
        ons = pd.read_parquet(ONS_FORECAST_DIR / f"{plant.id}.parquet")
        ons = ons.set_index("timestamp")["prev_mw"]
        pot = potential_series(gen, cut, cap)
        both = pd.concat([ons, gen, pot], axis=1, keys=["prev", "y", "pot"]).dropna()
        quality["ons_prev_bias_vs_realized_mw"] = float((both.prev - both.y).mean())
        quality["ons_prev_bias_vs_possible_mw"] = float((both.prev - both.pot).mean())
        quality["ons_prev_rmse_vs_realized"] = rmse(both.y, both.prev)
        quality["ons_prev_rmse_vs_possible"] = rmse(both.pot, both.prev)
    except (FileNotFoundError, KeyError):
        pass
    return quality


# --------------------------------------------------------------------------- #
# Features known at D 13:00: lagged cut state + calendar of the risk model
# --------------------------------------------------------------------------- #


def _at(series: pd.Series, when: pd.DatetimeIndex) -> np.ndarray:
    return series.reindex(pd.DatetimeIndex(when)).to_numpy(dtype=float)


def cut_state_features(
    cut: pd.Series,
    capacity: float,
    issue_dates: pd.DatetimeIndex,
    lag_days: int = 1,
) -> pd.DataFrame:
    """One row per (issue day, target hour) with the cut state at the cutoff.

    Everything is a fraction of capacity and reads timestamps <= D-1 23:00 only
    (``obs_cutoff``): the newest hour (``cut_last``), D-1 (``cut_mean_24h``), the
    last 7 days (mean and share of hours with cut > 1 % of capacity), and the cut
    at the target's clock hour on D-1, D-7 and averaged over D-7..D-1.
    ``lag_days=2`` is the conservative sensitivity: everything shifts one day back
    (newest cut hour D-2 23:00), as if the ONS file of D-1 were not out at 13:00.
    """
    share = cut.astype(float) / capacity
    grid = pd.date_range(share.index.min(), share.index.max(), freq="1h")
    share = share.reindex(grid)
    hot = (share > CUT_HOT).astype(float).where(share.notna())
    days = pd.DatetimeIndex(issue_dates).normalize()
    shift = pd.Timedelta(days=lag_days - 1)
    cutoff = pd.DatetimeIndex([obs_cutoff(d) for d in days]) - shift
    daily = pd.DataFrame(
        {
            "issue_date": days,
            "cut_last": _at(share, cutoff),
            "cut_mean_24h": _at(share.rolling(24, min_periods=24).mean(), cutoff),
            "cut_mean_7d": _at(share.rolling(168, min_periods=168).mean(), cutoff),
            "cut_hot_7d": _at(hot.rolling(168, min_periods=168).mean(), cutoff),
        }
    )
    out = daily.merge(pd.DataFrame({"hour": range(24)}), how="cross")
    midnight = pd.DatetimeIndex(out["issue_date"].map(lambda d: obs_cutoff(d))) + (
        pd.Timedelta(hours=1)
    )
    offset = pd.TimedeltaIndex(pd.to_timedelta(out["hour"], unit="h"))
    d1 = midnight - pd.Timedelta(days=lag_days) + offset
    out["cut_d1_hour"] = _at(share, d1)
    out["cut_d7_hour"] = _at(share, d1 - pd.Timedelta(days=6))
    stack = np.stack([_at(share, d1 - pd.Timedelta(days=k)) for k in range(7)])
    count = np.isfinite(stack).sum(axis=0)
    mean7 = np.where(
        count >= 4, np.nansum(stack, axis=0) / np.maximum(count, 1), np.nan
    )
    out["cut_hour_mean7"] = mean7
    return out


def calendar_features(target_time: pd.Series, uf: str) -> pd.DataFrame:
    """Calendar of the target day known in advance (risk-model flags, UF-aware)."""
    day = target_time.dt.tz_localize(None).dt.normalize()
    hol = holiday_features(pd.DatetimeIndex(day.unique()), uf=uf).reindex(day)
    return pd.DataFrame(
        {
            "is_sat": (day.dt.dayofweek == 5).astype(int).to_numpy(),
            "is_sun": (day.dt.dayofweek == 6).astype(int).to_numpy(),
            "hol_eve": hol["hol_eve"].to_numpy(),
            "hol_after": hol["hol_after"].to_numpy(),
            "hol_bridge": hol["hol_bridge"].to_numpy(),
            "hol_uf": hol["hol_today"].to_numpy(),
        }
    )


def shuffle_days(block: pd.DataFrame, issue_date: pd.Series, seed: int) -> pd.DataFrame:
    """Placebo: every issue day receives the 24 rows of another random day."""
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex(sorted(issue_date.unique()))
    donor = dict(zip(days, days[rng.permutation(len(days))], strict=True))
    work = block.assign(_day=issue_date.to_numpy(), _row=np.arange(len(block)) % 24)
    keyed = work.set_index(["_day", "_row"])
    idx = pd.MultiIndex.from_arrays(
        [issue_date.map(donor).to_numpy(), work["_row"].to_numpy()]
    )
    return keyed.reindex(idx).reset_index(drop=True)[list(block.columns)]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def fit_month(
    frame: pd.DataFrame,
    feats: list[str],
    month: pd.Timestamp,
    quantiles: tuple[float, ...],
) -> D1QuantileModel:
    """Same cut as ``operational_d1.fit_month_model``, any quantile set."""
    cutoff = obs_cutoff(month)
    train = frame[
        (frame["issue_date"] >= od.NWP_TRAIN_START) & (frame["target_time"] <= cutoff)
    ]
    od.assert_nwp_complete(train, feats)
    return D1QuantileModel(feats, quantiles=quantiles).fit(train)


def walk_forward_q(
    frame: pd.DataFrame, feats: list[str], quantiles: tuple[float, ...]
) -> pd.DataFrame:
    """Monthly refit from the conformal warm-up; raw quantile columns ``q<tau>``."""
    out = []
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(od.WARMUP_START, last, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        model = fit_month(frame, feats, month, quantiles)
        out.append(model.predict(test))
    return pd.concat(out)


def walk_forward_retention(
    frame: pd.DataFrame,
    feats: list[str],
    retention: pd.Series,
    weight: pd.Series,
    quantiles: tuple[float, ...],
) -> pd.DataFrame:
    """Weighted quantile LightGBM of r = realized / possible, monthly refit.

    Rows with retention NaN (possible below the floor or cut unknown) are not
    trained on; the model predicts every row. Output clipped to [0, 1], sorted.
    """
    out = []
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    design = frame[feats].astype(float)
    for month in pd.date_range(od.WARMUP_START, last, freq="MS"):
        sel = frame["issue_date"].dt.to_period("M") == month.to_period("M")
        if not sel.any():
            continue
        cutoff = obs_cutoff(month)
        train = (
            (frame["issue_date"] >= od.NWP_TRAIN_START)
            & (frame["target_time"] <= cutoff)
            & retention.notna()
        )
        cols = {}
        for q in quantiles:
            model = lgb.LGBMRegressor(objective="quantile", alpha=q, **_PARAMS)
            model.fit(design[train], retention[train], sample_weight=weight[train])
            cols[f"q{q}"] = model.predict(design[sel])
        raw = np.sort(np.column_stack(list(cols.values())), axis=1)
        out.append(
            pd.DataFrame(np.clip(raw, 0, 1), index=frame.index[sel], columns=cols)
        )
    return pd.concat(out)


def _interp_rows(knots: np.ndarray, values: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Row-wise piecewise-linear inverse CDF: ``values`` (m, K) at ``knots`` (K,)."""
    idx = np.clip(np.searchsorted(knots, u, side="right"), 1, len(knots) - 1)
    w = (u - knots[idx - 1]) / (knots[idx] - knots[idx - 1])
    return values[:, idx - 1] * (1 - w) + values[:, idx] * w


def _knots(q: np.ndarray, lo: float, hi: float, *, flat: bool) -> np.ndarray:
    """Knot values at tau = 0, the model taus, 1 (``flat``: repeat the end values)."""
    k = len(q)
    left = q[:, 0] if flat else np.full(k, lo)
    right = q[:, -1] if flat else np.full(k, hi)
    full = np.column_stack([left, q, right])
    full = np.clip(full, lo, hi)
    return np.maximum.accumulate(full, axis=1)


def mc_product(
    pot_q: np.ndarray,
    ret_q: np.ndarray,
    taus: tuple[float, ...],
    capacity: float,
    *,
    draws: int = MC_DRAWS,
    seed: int = 0,
    out_q: tuple[float, ...] = QUANTILES,
    chunk: int = 2000,
    flat_tails: bool = True,
) -> np.ndarray:
    """Quantiles ``out_q`` of possible x retention, independent latin-hypercube draws.

    ``pot_q`` (m, K) MW and ``ret_q`` (m, K) in [0, 1] are quantiles at ``taus``;
    each distribution is a piecewise-linear inverse CDF. Beyond the extreme taus
    the tail is flat (no extrapolation: if q05 of the retention is 1, nothing
    below 1 is invented); ``flat_tails=False`` instead runs the tails to the
    bounds (0 and capacity | 1). Independence between the two errors is an
    assumption (the conformal step absorbs the resulting mis-calibration).
    """
    rng = np.random.default_rng(seed)
    u1 = (rng.permutation(draws) + 0.5) / draws
    u2 = (rng.permutation(draws) + 0.5) / draws
    knots = np.array([0.0, *taus, 1.0])
    kp = _knots(pot_q, 0.0, capacity, flat=flat_tails)
    kr = _knots(ret_q, 0.0, 1.0, flat=flat_tails)
    out = np.empty((len(pot_q), len(out_q)))
    for lo in range(0, len(pot_q), chunk):
        sl = slice(lo, lo + chunk)
        prod = _interp_rows(knots, kp[sl], u1) * _interp_rows(knots, kr[sl], u2)
        out[sl] = np.quantile(prod, out_q, axis=1).T
    return out


# --------------------------------------------------------------------------- #
# Per-plant experiment
# --------------------------------------------------------------------------- #


def _key(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def cached(path: Path, key: str, compute, *, recompute: bool) -> pd.DataFrame:  # noqa: ANN001
    meta = path.with_suffix(".key")
    if path.exists() and meta.exists() and meta.read_text() == key and not recompute:
        return pd.read_parquet(path)
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    value.to_parquet(path)
    meta.write_text(key)
    return value


def calibrate(preds: pd.DataFrame, tech: str) -> pd.DataFrame:
    """Production conformal calibration (``conformalize``) of raw q10/q50/q90."""
    from models.d1 import conformalize

    return conformalize(preds, od.make_calibrator(od.CALIBRATOR[tech]))


def cut_variant_frames(
    frame_a: pd.DataFrame, feats: list[str], cut: pd.Series, cap: float, uf: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Frames of (d), its placebo and its lag-2 twin, with the features of (d)."""
    days = pd.DatetimeIndex(frame_a["issue_date"].unique())
    keys = frame_a[["issue_date", "hour"]]
    cutf = keys.merge(cut_state_features(cut, cap, days), on=list(keys), how="left")
    extra = pd.concat(
        [cutf[list(CUT_COLS)], calendar_features(frame_a["target_time"], uf)], axis=1
    )
    placebo = shuffle_days(extra, frame_a["issue_date"], seed=0)
    lag2 = keys.merge(
        cut_state_features(cut, cap, days, lag_days=2), on=list(keys), how="left"
    )
    extra2 = pd.concat([lag2[list(CUT_COLS)], extra[list(CAL_COLS)]], axis=1)
    extra_cols = list(extra.columns)
    return (
        pd.concat([frame_a, extra], axis=1),
        pd.concat([frame_a, placebo], axis=1),
        pd.concat([frame_a, extra2], axis=1),
        [*feats, *extra_cols],
        extra_cols,
    )


def run_plant(
    settings: Settings,
    plant: Plant,
    nwp: pd.DataFrame,
    oni: pd.Series,
    *,
    recompute: bool,
) -> dict:
    t0 = time.time()
    gen = load_plant_series(plant)
    cut = load_cut_hourly(plant)
    cap = plant.capacity_mw
    pot = potential_series(gen, cut, cap)
    quality = target_quality(plant, gen, cut)

    frame_a, feats = pd1.plant_frame(plant, gen, nwp, oni)
    frame_p, feats_p = pd1.plant_frame(
        plant,
        pot,
        nwp,
        oni,
        issue_dates=pd.DatetimeIndex(frame_a["issue_date"].unique()),
    )
    keys = ["issue_date", "hour", "target_time"]
    if not frame_a[keys].equals(frame_p[keys]) or feats != feats_p:
        raise RuntimeError("realized and possible frames are misaligned")

    frame_d, frame_x, frame_l, feats_d, extra_cols = cut_variant_frames(
        frame_a, feats, cut, cap, plant.uf
    )

    tag = _key(
        feats,
        extra_cols,
        str(frame_a["issue_date"].max()),
        float(gen.sum()),
        float(cut.sum()),
    )
    base = settings.processed_dir / f"potential_target_{plant.id}"

    def path(name: str) -> Path:
        return Path(f"{base}_{name}.parquet")

    walks = {  # name -> (frame, features, quantile knots)
        "a": (frame_a, feats, QUANTILES),
        "d": (frame_d, feats_d, QUANTILES),
        "dx": (frame_x, feats_d, QUANTILES),
        "dl2": (frame_l, feats_d, QUANTILES),
        "pot": (frame_p, feats_p, MC_TAUS),
    }
    raw = {
        name: cached(
            path(name),
            tag,
            lambda f=f, ft=ft, q=q: walk_forward_q(f, ft, q),
            recompute=recompute,
        )
        for name, (f, ft, q) in walks.items()
    }
    raw_a, raw_d, raw_x = raw["a"], raw["d"], raw["dx"]
    raw_l, raw_p = raw["dl2"], raw["pot"]

    pot_hour = frame_p["y"]
    ret = (frame_a["y"] / pot_hour).clip(0, 1).where(pot_hour >= POT_FLOOR * cap)
    weight = (pot_hour / cap).fillna(0.0)
    ret_feats = [
        "hour", "dow", "doy_sin", "doy_cos", "hol_today", *CUT_COLS, *CAL_COLS,
        *[c for c in feats if c.startswith("nwp_")],
    ]  # fmt: skip
    raw_r = cached(
        path("ret"),
        tag,
        lambda: walk_forward_retention(frame_d, ret_feats, ret, weight, MC_TAUS),
        recompute=recompute,
    )
    logger.info("%s: walk-forwards done in %.0fs", plant.id, time.time() - t0)

    rows = frame_a.loc[raw_a.index]
    pot_q = raw_p.loc[raw_a.index].to_numpy()
    ret_q = raw_r.loc[raw_a.index].to_numpy()
    mc = mc_product(pot_q, ret_q, MC_TAUS, cap)
    mc_wide = mc_product(pot_q, ret_q, MC_TAUS, cap, flat_tails=False)

    preds = {
        "a": raw_a.loc[raw_a.index, Q3],
        "b": raw_p.loc[raw_a.index, Q3],  # the 9-knot set contains q0.1/q0.5/q0.9
        "c": pd.DataFrame(mc, index=raw_a.index, columns=Q3),
        "c_bounds": pd.DataFrame(mc_wide, index=raw_a.index, columns=Q3),
        "d": raw_d.loc[raw_a.index, Q3],
        "d_placebo": raw_x.loc[raw_a.index, Q3],
        "d_lag2": raw_l.loc[raw_a.index, Q3],
    }
    meta = rows[["issue_date", "hour", "target_time", "y", "same_hour_d1"]].copy()
    cut_h = cut.reindex(pd.DatetimeIndex(meta["target_time"])).to_numpy()
    meta["cut_mw"] = cut_h
    meta["pot"] = pot_hour.loc[raw_a.index].to_numpy()
    out = {
        "plant": plant,
        "quality": quality,
        "meta": meta,
        "preds": {},
        "features": {"base": feats, "cut_added": extra_cols, "retention": ret_feats},
    }
    for name, q in preds.items():
        out["preds"][name] = calibrate(meta.join(q), plant.tech)
    # (b) calibrated on the possible itself, for the "vs possible" table
    pot_meta = meta.assign(y=meta["pot"]).dropna(subset=["y"])
    out["preds"]["b_on_pot"] = calibrate(pot_meta.join(preds["b"]), plant.tech)
    out["seconds"] = time.time() - t0
    return out


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    d = y - q
    return float(np.mean(np.where(d >= 0, tau * d, (tau - 1) * d)))


def scored_rows(result: dict, names: tuple[str, ...] = VARIANTS) -> pd.DataFrame:
    """Test rows every variant scores: observed y, persistence and an interval."""
    meta = result["meta"]
    ok = (meta["issue_date"] >= TEST_START) & meta["y"].notna()
    ok &= meta["same_hour_d1"].notna()
    for name in names:
        p = result["preds"][name].reindex(meta.index)
        ok &= p["q0.5"].notna() & p["conf_lo"].notna()
    return meta[ok]


def variant_metrics(
    result: dict, name: str, rows: pd.DataFrame, cap: float, *, target: str = "y"
) -> dict:
    p = result["preds"][name].loc[rows.index]
    y = rows[target].to_numpy()
    q = p[Q3].to_numpy()
    cut_known = rows["cut_mw"].notna().to_numpy()
    hot = (rows["cut_mw"] > CUT_HOT * cap).to_numpy()
    err = q[:, 1] - y
    days = rows["issue_date"].to_numpy()
    skill, lo, hi = block_bootstrap_skill(
        y,
        q[:, 1],
        rows["same_hour_d1"].to_numpy(),
        days,
        n_boot=N_BOOT,
        block_days=1,  # frozen experiment: the 1-day blocks it was published with
    )
    inside = (y >= p["conf_lo"].to_numpy()) & (y <= p["conf_hi"].to_numpy())
    raw_in = (y >= q[:, 0]) & (y <= q[:, 2])
    return {
        "n": len(rows),
        "rmse": rmse(y, q[:, 1]),
        "mae": float(np.mean(np.abs(err))),
        "skill": skill,
        "skill_ci": (lo, hi),
        "pin10": pinball(y, q[:, 0], 0.1),
        "pin50": pinball(y, q[:, 1], 0.5),
        "pin90": pinball(y, q[:, 2], 0.9),
        "crps_cap": crps_quantile(y, q, QUANTILES) / cap,
        "cover": float(inside.mean()),
        "cover_raw": float(raw_in.mean()),
        "width": float(np.mean(p["conf_hi"] - p["conf_lo"])),
        "bias_cut": float(err[cut_known & hot].mean()),
        "bias_nocut": float(err[cut_known & ~hot].mean()),
        "rmse_cut": rmse(y[cut_known & hot], q[cut_known & hot, 1]),
        "rmse_nocut": rmse(y[cut_known & ~hot], q[cut_known & ~hot, 1]),
        "n_cut": int((cut_known & hot).sum()),
        "n_nocut": int((cut_known & ~hot).sum()),
    }


def paired_gain(
    y: np.ndarray, new: np.ndarray, old: np.ndarray, days: np.ndarray
) -> tuple[float, float, float]:
    """1 - RMSE(new)/RMSE(old) with a day-block bootstrap 95 % CI."""
    return block_bootstrap_skill(y, new, old, days, n_boot=N_BOOT, block_days=1)


def evaluate(result: dict) -> dict:
    plant = result["plant"]
    cap = plant.capacity_mw
    rows = scored_rows(result)
    res = {
        "n_hours": len(rows),
        "n_days": int(rows["issue_date"].nunique()),
        "variants": {},
    }
    for name in VARIANTS:
        res["variants"][name] = variant_metrics(result, name, rows, cap)
    y = rows["y"].to_numpy()
    days = rows["issue_date"].to_numpy()
    q50 = {n: result["preds"][n].loc[rows.index, "q0.5"].to_numpy() for n in VARIANTS}
    for name in ("b", "c", "d", "d_placebo", "d_lag2", "c_bounds"):
        res["variants"][name]["gain"] = paired_gain(y, q50[name], q50["a"], days)
    res["variants"]["d"]["gain_vs_placebo"] = paired_gain(
        y, q50["d"], q50["d_placebo"], days
    )
    # robustness by calendar year of the issue day
    by_year = {}
    for year in (2025, 2026):
        sel = (rows["issue_date"].dt.year == year).to_numpy()
        by_year[year] = {
            name: paired_gain(y[sel], q50[name][sel], q50["a"][sel], days[sel])
            for name in ("b", "c", "d")
        }
    res["by_year"] = by_year
    # (b) against the possible itself (own calibration, rows where possible known)
    pot_rows = rows[rows["pot"].notna()]
    pb = result["preds"]["b_on_pot"].reindex(pot_rows.index)
    ok = pb["q0.5"].notna() & pb["conf_lo"].notna()
    pot_rows = pot_rows[ok.to_numpy()]
    shadow = {"preds": {"b": result["preds"]["b_on_pot"], "a": result["preds"]["a"]}}
    res["b_vs_pot"] = {
        "n": len(pot_rows),
        "b": variant_metrics(shadow, "b", pot_rows, cap, target="pot"),
        "a_as_forecast_of_pot": variant_metrics(
            shadow, "a", pot_rows, cap, target="pot"
        ),
    }
    return res


def verdict(
    per_plant: dict[str, dict], names: tuple[str, ...] = ("b", "c", "d")
) -> dict[str, dict]:
    """Apply the declared criterion to each variant in ``names`` for all plants.

    Every ``d*`` variant must also beat the placebo (its ``gain_vs_placebo``).
    """
    out = {}
    for name in names:
        gains = {p: r["variants"][name]["gain"] for p, r in per_plant.items()}
        covers = {p: r["variants"][name]["cover"] for p, r in per_plant.items()}
        gain_ok = all(g[1] > 0 for g in gains.values())
        cover_ok = all(
            CRITERION_COVER[0] <= c <= CRITERION_COVER[1] for c in covers.values()
        )
        placebo_ok = True
        if name.startswith("d"):
            placebo_ok = all(
                r["variants"][name]["gain_vs_placebo"][1] > 0
                for r in per_plant.values()
            )
        out[name] = {
            "gain_ci_above_0_all_plants": gain_ok,
            "cover_in_band_all_plants": cover_ok,
            "beats_placebo": placebo_ok,
            "promote": gain_ok and cover_ok and placebo_ok,
        }
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _n(x: float, d: int = 3) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}".replace(".", ",")


def _ci(t: tuple[float, float, float], d: int = 3) -> str:
    return f"{t[0]:+.{d}f} ({t[1]:+.{d}f}; {t[2]:+.{d}f})".replace(".", ",")


def render(per_plant: dict[str, dict], results: dict[str, dict], verd: dict) -> str:
    names = {
        "a": "(a) atual",
        "b": "(b) possível",
        "c": "(c) possível×retenção",
        "c_bounds": "(c) caudas até os limites (sensib.)",
        "d": "(d) atual+corte",
        "d_placebo": "(d) placebo",
        "d_lag2": "(d) corte com defasagem 2 d",
    }
    lines = ["## Tabela principal (contra o REALIZADO)", ""]
    lines += [
        "| usina | variante | RMSE q50 (MW) | skill vs persist. (IC 95 %) "
        "| ganho RMSE vs (a) (IC 95 %) | pinball q10 / q50 / q90 (MW) "
        "| cobertura 80 % (bruta) | viés com corte (MW) | viés sem corte (MW) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pid, r in per_plant.items():
        for name in VARIANTS:
            m = r["variants"][name]
            gain = _ci(m["gain"]) if "gain" in m else "—"
            sk = _ci((m["skill"], *m["skill_ci"]))
            lines.append(
                f"| {pid} | {names[name]} | {_n(m['rmse'], 2)} | {sk} | {gain} | "
                f"{_n(m['pin10'], 2)} / {_n(m['pin50'], 2)} / {_n(m['pin90'], 2)} | "
                f"{_n(m['cover'])} ({_n(m['cover_raw'])}) | "
                f"{_n(m['bias_cut'], 2)} | {_n(m['bias_nocut'], 2)} |"
            )
    lines += ["", "## RMSE por tipo de hora (MW)", ""]
    lines += [
        "| usina | variante | com corte (n) | sem corte (n) |",
        "|---|---|---|---|",
    ]
    for pid, r in per_plant.items():
        for name in VARIANTS:
            m = r["variants"][name]
            lines.append(
                f"| {pid} | {names[name]} | {_n(m['rmse_cut'], 2)} ({m['n_cut']}) | "
                f"{_n(m['rmse_nocut'], 2)} ({m['n_nocut']}) |"
            )
    lines += ["", "## (b) contra o POSSÍVEL (alvo = realizado + corte)", ""]
    lines += [
        "| usina | modelo | RMSE (MW) | pinball q10 / q50 / q90 "
        "| cobertura 80 % (calibrada no possível) | n |",
        "|---|---|---|---|---|---|",
    ]
    for pid, r in per_plant.items():
        v = r["b_vs_pot"]
        for key, label in (
            ("b", "(b) possível"),
            ("a_as_forecast_of_pot", "(a) atual, q do realizado"),
        ):
            m = v[key]
            cover = _n(m["cover"]) if key == "b" else "—"
            lines.append(
                f"| {pid} | {label} | {_n(m['rmse'], 2)} | {_n(m['pin10'], 2)} / "
                f"{_n(m['pin50'], 2)} / {_n(m['pin90'], 2)} | {cover} | {v['n']} |"
            )
    lines += ["", "## Robustez: ganho de RMSE vs (a) por ano do dia de emissão", ""]
    lines += ["| usina | ano | (b) | (c) | (d) |", "|---|---|---|---|---|"]
    for pid, r in per_plant.items():
        for year, g in r["by_year"].items():
            lines.append(
                f"| {pid} | {year} | {_ci(g['b'])} | {_ci(g['c'])} | {_ci(g['d'])} |"
            )
    lines += ["", "## (d) contra o placebo (mesmas colunas, dias embaralhados)", ""]
    lines += ["| usina | ganho de (d) sobre o placebo (IC 95 %) |", "|---|---|"]
    for pid, r in per_plant.items():
        lines.append(f"| {pid} | {_ci(r['variants']['d']['gain_vs_placebo'])} |")
    lines += ["", "## Critério declarado", ""]
    lines += [
        "| variante | IC>0 nas 2 usinas | cobertura 0,75–0,85 nas 2 "
        "| bate o placebo | promover |",
        "|---|---|---|---|---|",
    ]
    for name, v in verd.items():
        lines.append(
            f"| {names[name]} | {v['gain_ci_above_0_all_plants']} | "
            f"{v['cover_in_band_all_plants']} | {v['beats_placebo']} | "
            f"**{v['promote']}** |"
        )
    lines += ["", "## Qualidade do alvo (possível = realizado + corte)", ""]
    keys = list(next(iter(results.values()))["quality"])
    lines += [
        "| métrica | " + " | ".join(results) + " |",
        "|---|" + "---|" * len(results),
    ]
    for k in keys:
        cells = [
            (
                _n(res["quality"].get(k), 3)
                if isinstance(res["quality"].get(k), float)
                else str(res["quality"].get(k))
            )
            for res in results.values()
        ]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def to_jsonable(obj):  # noqa: ANN001, ANN201
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# --------------------------------------------------------------------------- #
# Re-test on the production frame (GFS + ECMWF IFS + ICON), variants a and d only
# --------------------------------------------------------------------------- #

MULTI_VARIANTS = ("a", "d", "d_placebo", "d_lag2")
MULTI_PREFIX = "potential_target_mnwp"


def run_plant_multi(
    settings: Settings,
    plant: Plant,
    nwp: pd.DataFrame,
    extra_nwp: dict[str, pd.DataFrame],
    oni: pd.Series,
    *,
    recompute: bool,
) -> dict:
    """(a), (d), placebo and lag-2 on ``plant_frame(..., extra_nwp=...)``.

    Rows with an NWP archive gap are dropped exactly as the production backtest
    does (``plants_d1.complete_rows``), so (a) is the production model.
    """
    t0 = time.time()
    gen = load_plant_series(plant)
    cut = load_cut_hourly(plant)
    cap = plant.capacity_mw
    frame_a, feats = pd1.plant_frame(plant, gen, nwp, oni, extra_nwp=extra_nwp)
    frame_d, frame_x, frame_l, feats_d, extra_cols = cut_variant_frames(
        frame_a, feats, cut, cap, plant.uf
    )
    keep = pd1.complete_rows(frame_a, feats).index
    frames = {
        "a": (frame_a, feats),
        "d": (frame_d, feats_d),
        "dx": (frame_x, feats_d),
        "dl2": (frame_l, feats_d),
    }
    tag = _key(
        feats,
        extra_cols,
        str(frame_a["issue_date"].max()),
        float(gen.sum()),
        float(cut.sum()),
    )
    raw = {
        name: cached(
            Path(f"{settings.processed_dir}/{MULTI_PREFIX}_{plant.id}_{name}.parquet"),
            tag,
            lambda f=f, ft=ft: walk_forward_q(f.loc[keep], ft, QUANTILES),
            recompute=recompute,
        )
        for name, (f, ft) in frames.items()
    }
    idx = raw["a"].index
    meta = frame_a.loc[idx, ["issue_date", "hour", "target_time", "y"]].copy()
    meta["same_hour_d1"] = frame_a.loc[idx, "same_hour_d1"]
    meta["cut_mw"] = cut.reindex(pd.DatetimeIndex(meta["target_time"])).to_numpy()
    meta["pot"] = np.nan
    names = {"a": "a", "d": "d", "dx": "d_placebo", "dl2": "d_lag2"}
    out = {
        "plant": plant,
        "meta": meta,
        "preds": {
            names[k]: calibrate(meta.join(raw[k].loc[idx, Q3]), plant.tech) for k in raw
        },
        "features": {"base": feats, "cut_added": extra_cols},
        "seconds": time.time() - t0,
    }
    return out


def evaluate_multi(result: dict) -> dict:
    cap = result["plant"].capacity_mw
    rows = scored_rows(result, MULTI_VARIANTS)
    res = {
        "n_hours": len(rows),
        "n_days": int(rows["issue_date"].nunique()),
        "variants": {n: variant_metrics(result, n, rows, cap) for n in MULTI_VARIANTS},
    }
    y = rows["y"].to_numpy()
    days = rows["issue_date"].to_numpy()
    q50 = {
        n: result["preds"][n].loc[rows.index, "q0.5"].to_numpy() for n in MULTI_VARIANTS
    }
    for name in MULTI_VARIANTS[1:]:
        res["variants"][name]["gain"] = paired_gain(y, q50[name], q50["a"], days)
    for name in ("d", "d_lag2"):
        res["variants"][name]["gain_vs_placebo"] = paired_gain(
            y, q50[name], q50["d_placebo"], days
        )
    year = rows["issue_date"].dt.year.to_numpy()
    res["by_year"] = {
        yr: {
            name: paired_gain(
                y[year == yr],
                q50[name][year == yr],
                q50["a"][year == yr],
                days[year == yr],
            )
            for name in MULTI_VARIANTS[1:]
        }
        for yr in (2025, 2026)
    }
    return res


def render_multi(per_plant: dict, verd: dict) -> str:
    names = {
        "a": "(a) produção GFS+IFS+ICON",
        "d": "(d) + corte",
        "d_placebo": "(d) placebo",
        "d_lag2": "(d) corte defasagem 2 d",
    }
    lines = [
        "| usina | variante | RMSE (MW) | skill vs persist. (IC 95 %) "
        "| ganho vs (a) (IC 95 %) "
        "| pinball q10 / q50 / q90 | cobertura 80 % | viés com / sem corte (MW) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pid, r in per_plant.items():
        for n in MULTI_VARIANTS:
            m = r["variants"][n]
            gain = _ci(m["gain"]) if "gain" in m else "—"
            lines.append(
                f"| {pid} | {names[n]} | {_n(m['rmse'], 2)} | "
                f"{_ci((m['skill'], *m['skill_ci']))} | {gain} | "
                f"{_n(m['pin10'], 2)} / {_n(m['pin50'], 2)} / {_n(m['pin90'], 2)} | "
                f"{_n(m['cover'])} | "
                f"{_n(m['bias_cut'], 2)} / {_n(m['bias_nocut'], 2)} |"
            )
    lines += ["", "Ganho vs (a) por ano do dia de emissão:", ""]
    lines += [
        "| usina | ano | (d) | placebo | (d) defasagem 2 |",
        "|---|---|---|---|---|",
    ]
    for pid, r in per_plant.items():
        for yr, g in r["by_year"].items():
            lines.append(
                f"| {pid} | {yr} | {_ci(g['d'])} | {_ci(g['d_placebo'])} | "
                f"{_ci(g['d_lag2'])} |"
            )
    lines += ["", "Ganho sobre o placebo:", ""]
    lines += ["| usina | (d) | (d) defasagem 2 |", "|---|---|---|"]
    for pid, r in per_plant.items():
        v = r["variants"]
        lines.append(
            f"| {pid} | {_ci(v['d']['gain_vs_placebo'])} | "
            f"{_ci(v['d_lag2']['gain_vs_placebo'])} |"
        )
    lines += [
        "",
        "| variante | IC > 0 nas duas | cobertura 0,75–0,85 "
        "| bate o placebo | promover |",
    ]
    lines += ["|---|---|---|---|---|"]
    for n, v in verd.items():
        lines.append(
            f"| {names[n]} | {v['gain_ci_above_0_all_plants']} | "
            f"{v['cover_in_band_all_plants']} | {v['beats_placebo']} | "
            f"**{v['promote']}** |"
        )
    return "\n".join(lines) + "\n"


def main_multi(plants: list[Plant], recompute: bool) -> int:
    settings = Settings()
    nwp = pd1.stage_nwp(settings, plants)
    extra = pd1.stage_nwp_extra(settings, plants)
    oni = fetch_oni(cache_path=od.ONI_CACHE)
    results, per_plant = {}, {}
    for plant in plants:
        results[plant.id] = run_plant_multi(
            settings, plant, nwp, extra, oni, recompute=recompute
        )
        per_plant[plant.id] = evaluate_multi(results[plant.id])
        logger.info("%s: %.0fs", plant.id, results[plant.id]["seconds"])
    verd = verdict(per_plant, ("d", "d_lag2"))
    text = render_multi(per_plant, verd)
    (settings.processed_dir / f"{MULTI_PREFIX}_tables.md").write_text(text)
    payload = {
        "per_plant": per_plant,
        "verdict": verd,
        "features": {k: v["features"] for k, v in results.items()},
    }
    (settings.processed_dir / f"{MULTI_PREFIX}_results.json").write_text(
        json.dumps(to_jsonable(payload), indent=1)
    )
    print(text)
    print(json.dumps(verd, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plant", action="append", help="plant id (repeatable)")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument(
        "--multi-nwp",
        action="store_true",
        help="re-test a/d/placebo/lag-2 on the production GFS+IFS+ICON frame",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    warnings.filterwarnings("ignore")
    plants = load_plants(PLANTS_CONFIG, args.plant)
    if args.multi_nwp:
        return main_multi(plants, args.recompute)
    settings = Settings()
    nwp = pd1.stage_nwp(settings, plants)
    oni = fetch_oni(cache_path=od.ONI_CACHE)
    results, per_plant = {}, {}
    for plant in plants:
        results[plant.id] = run_plant(
            settings, plant, nwp, oni, recompute=args.recompute
        )
        per_plant[plant.id] = evaluate(results[plant.id])
        logger.info("%s: %.0fs", plant.id, results[plant.id]["seconds"])
    verd = verdict(per_plant)
    text = render(per_plant, results, verd)
    out = settings.processed_dir / "potential_target_tables.md"
    out.write_text(text)
    (settings.processed_dir / "potential_target_results.json").write_text(
        json.dumps(
            to_jsonable(
                {
                    "per_plant": per_plant,
                    "verdict": verd,
                    "quality": {k: v["quality"] for k, v in results.items()},
                    "features": {k: v["features"] for k, v in results.items()},
                }
            ),
            indent=1,
        )
    )
    print(text)
    print(json.dumps(verd, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
