#!/usr/bin/env python
# ruff: noqa: E501  -- the report prose lives in long string literals
"""SOTA tournament B: statistical post-processing, adaptive calibration and
hierarchical / transfer models against the production wind D+1 (Cacimbas, Malhadinha).

Candidates (docs/results/sota_tournament_b.md):
1. EMOS / NGR (Gneiting 2005) on the power-curve-mapped NWP wind, censored or truncated
   normal, fitted by minimum CRPS (closed form).
2. Physical / empirical power curve + LightGBM on the residual (offset and/or feature).
3. Online adaptive calibration over the production quantiles: ACI variants, AgACI,
   conformal PID. Own criterion: mean absolute deviation of the 30-day rolling coverage
   from 0.80 and interval score not worse. The q50 never changes.
4. Pooled two-plant model with plant features, plus the "new plant" study.

PROTOCOL (inherited from advanced_d1.py)
----------------------------------------
Selection and tuning ONLY on the validation targets 2024-03-06..2024-12-31, walk-forward
exactly like production (monthly refit, training = targets <= D-1 23:00 of the month's
first issue day, expanding from 2024-03-01). Issue days 2024-06-01..2024-12-29 are
scored (2024-04/05 warm up the conformal calibrator). Reference = the production chain:
tuned LightGBM (WIND_PARAMS + early stopping) -> recent_bias_correct(hour, 14, 0.5) ->
conformal (mondrian_median_aci). Every candidate that replaces the base model goes
through the SAME bias correction + conformal chain. At most 2 finalists (ACI family
excluded, own criterion) go once to the final test 2025-01-01..2026-10-12, with
Bonferroni on the finalists in the CI. Everything is logged in
docs/results/sota_tournament_b_log.md (stage ``log``).

    PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_b.py --stage ...
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import advanced_d1 as ad  # noqa: E402
from operational_d1 import make_calibrator  # noqa: E402

from data.config import Settings  # noqa: E402
from data.operational import obs_cutoff  # noqa: E402
from data.plants import Plant, load_plants  # noqa: E402
from models.d1 import (  # noqa: E402
    QUANTILES,
    WIND_BIAS,
    D1QuantileModel,
    conformalize,
    recent_bias_correct,
)

logger = logging.getLogger("sota_b")

OUT = Path("data/processed/sota_b")
PREDS = OUT / "preds"
LOG = OUT / "log.jsonl"
PLANT_IDS = ad.PLANT_IDS
Q3 = ad.Q3
TAUS = ad.TAUS
TRAIN_START = ad.TRAIN_START
SCORE_START = ad.SCORE_START
VAL_MONTHS = ad.WARMUP_MONTHS  # 2024-04 .. 2024-12
FINAL_FIRST_MONTH = pd.Timestamp("2024-10-01")  # as plants_d1 / advanced_d1 final
TEST_START = pd.Timestamp("2025-01-01")
REF_CFG = {"params": ad.TUNED_CFG["params"], "es": ad.TUNED_CFG["es"]}
CALIB = "mondrian_median_aci"
COVER_TARGET = 0.80
ALPHA_IS = 0.2  # interval score level of the 80 % interval
N_BOOT = 2000
WIND_COLS = (
    "nwp_wind_speed_100m",
    "nwp_ifs_wind_speed_100m",
    "nwp_icon_wind_speed_100m",
)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def rows_path(plant_id: str, tag: str) -> Path:
    return OUT / f"rows_{tag}_{plant_id}.parquet"


def load_rows(plant_id: str, tag: str) -> tuple[pd.DataFrame, list[str]]:
    """``val`` (<= 2024-12-31, from the advanced_d1 cache) or ``final`` rows + the
    production feature list. Rows hold only the base columns."""
    path = rows_path(plant_id, tag)
    feats = json.loads(ad.groups_path(plant_id, "val").read_text())["base"]
    if tag == "val" and not path.exists():
        rows = pd.read_parquet(ad.rows_path(plant_id, "val"))
        keep = [c for c in rows.columns if c in feats or c in _KEEP]
        OUT.mkdir(parents=True, exist_ok=True)
        rows[list(dict.fromkeys(keep))].to_parquet(path)
    return pd.read_parquet(path), feats


_KEEP = ["issue_date", "hour", "target_time", "y", "scale", "same_hour_d1"]


def cache_only_nwp(locations, years, *, root, **_kwargs):  # noqa: ANN001, ANN201
    """``load_nwp`` that only reads the parquet caches (never the network): the stock
    loader refetches the current year, which is rate-limited and moves under us."""
    frames = [
        pd.read_parquet(Path(root) / loc.location_id / f"{y}.parquet")
        for loc in locations
        for y in years
    ]
    return pd.concat(frames, ignore_index=True)


def stage_data(settings: Settings, plants: list[Plant]) -> None:
    """Build and cache the final-test rows (no extra feature group)."""
    OUT.mkdir(parents=True, exist_ok=True)
    ad.load_nwp = cache_only_nwp
    for plant in plants:
        load_rows(plant.id, "val")
        if rows_path(plant.id, "final").exists():
            continue
        rows, cols = ad.build_rows(
            settings,
            plant,
            [2024, 2025, 2026],
            until=None,
            cut_until=None,
            last_issue=None,
            groups=[],
        )
        assert (
            cols["base"]
            == json.loads(ad.groups_path(plant.id, "val").read_text())["base"]
        )
        keep = [c for c in rows.columns if c in cols["base"] or c in _KEEP]
        rows[list(dict.fromkeys(keep))].to_parquet(rows_path(plant.id, "final"))
        logger.info("%s final rows: %s", plant.id, rows.shape)


def months_of(tag: str, rows: pd.DataFrame) -> pd.DatetimeIndex:
    if tag == "val":
        return VAL_MONTHS
    last = rows["issue_date"].max().to_period("M").to_timestamp()
    return pd.date_range(FINAL_FIRST_MONTH, last, freq="MS")


def train_test(
    rows: pd.DataFrame, month: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = obs_cutoff(month)
    train = rows[(rows["issue_date"] >= TRAIN_START) & (rows["target_time"] <= cutoff)]
    test = rows[rows["issue_date"].dt.to_period("M") == month.to_period("M")]
    return train, test


FitPredict = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


def walk_forward(
    rows: pd.DataFrame, months: Sequence[pd.Timestamp], fit_predict: FitPredict
) -> pd.DataFrame:
    """Monthly refit; ``fit_predict(train, test)`` -> raw q0.1/q0.5/q0.9 (MW)."""
    out = []
    for month in months:
        train, test = train_test(rows, month)
        if test.empty or train.empty:
            continue
        pred = fit_predict(train, test)
        pred = pred.set_axis(Q3, axis=1).set_axis(test.index, axis=0)
        out.append(pd.concat([test[_KEEP], pred], axis=1))
    return pd.concat(out, ignore_index=True)


def lgb_predict_ref(feats: list[str]) -> FitPredict:
    """Production base model: tuned D1QuantileModel with early stopping."""

    def run(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        return ad._fit_predict(train, test, feats, REF_CFG)

    return run


def bias_chain(preds: pd.DataFrame, capacity: float) -> pd.DataFrame:
    """Production recent-bias correction (hour, k=14, beta=0.5)."""
    return recent_bias_correct(preds, capacity, **WIND_BIAS)


def calibrate(preds: pd.DataFrame, method: str = CALIB) -> pd.DataFrame:
    return conformalize(preds, make_calibrator(method))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def pinball(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    return ad.pinball(y, q)


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Winkler / interval score of the central 80 % interval (Gneiting & Raftery)."""
    return (hi - lo) + (2 / ALPHA_IS) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def scored(preds: pd.DataFrame, start: pd.Timestamp = SCORE_START) -> pd.DataFrame:
    return preds[(preds["issue_date"] >= start) & preds["y"].notna()]


def basic_metrics(
    preds: pd.DataFrame, start: pd.Timestamp = SCORE_START
) -> dict[str, float]:
    s = scored(preds, start)
    y, q = s["y"].to_numpy(), s[Q3].to_numpy()
    out = {
        "n_hours": len(s),
        "rmse": float(np.sqrt(np.mean((y - q[:, 1]) ** 2))),
        "mae": float(np.mean(np.abs(y - q[:, 1]))),
        "pinball": float(pinball(y, q).mean()),
        "cover_raw": float(np.mean((y >= q[:, 0]) & (y <= q[:, 2]))),
    }
    if "conf_lo" in s:
        lo, hi = s["conf_lo"].to_numpy(), s["conf_hi"].to_numpy()
        ok = ~np.isnan(lo)
        out["cover"] = float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])))
        out["interval_score"] = float(interval_score(y[ok], lo[ok], hi[ok]).mean())
        out["width"] = float(np.mean(hi[ok] - lo[ok]))
    return out


# --------------------------------------------------------------------------- #
# Paired comparison (same blocks / bootstrap as advanced_d1.compare)
# --------------------------------------------------------------------------- #

BLOCK_DAYS = 7


def compare_frames(
    ref: dict[str, pd.DataFrame], var: dict[str, pd.DataFrame], level: float = 0.99
) -> dict[str, Any]:
    """Pooled and per-plant relative RMSE / pinball gains of ``var`` over ``ref`` with a
    paired 7-day-block bootstrap CI (``level``), as ``advanced_d1.compare``."""
    plants = list(ref)
    stats = {p: ad._daily_stats(ref[p], var[p]) for p in plants}
    days = sorted(set().union(*(s.index for s in stats.values())))
    block = np.array([(d - days[0]).days // BLOCK_DAYS for d in days])
    n_blocks = block.max() + 1
    cols = ["n", "se_ref", "se_var", "pin_ref", "pin_var"]
    agg = np.zeros((len(plants), n_blocks, len(cols)))
    for i, p in enumerate(plants):
        re = stats[p].reindex(days).fillna(0.0)
        for j, c in enumerate(cols):
            agg[i, :, j] = np.bincount(block, re[c].to_numpy(), n_blocks)

    def gains(a: np.ndarray) -> np.ndarray:
        n, se_r, se_v, p_r, p_v = (a[..., j] for j in range(5))
        return np.stack([1 - np.sqrt(se_v / n) / np.sqrt(se_r / n), 1 - p_v / p_r])

    point = gains(agg.sum(axis=1))
    draws = np.random.default_rng(0).integers(0, n_blocks, (ad.N_BOOT, n_blocks))
    boot = gains(agg[:, draws, :].sum(axis=2))
    pooled = boot.mean(axis=1)
    lo, hi = np.percentile(
        pooled, [(1 - level) / 2 * 100, (1 + level) / 2 * 100], axis=1
    )
    return {
        "rmse_gain_rel": {p: float(point[0, i]) for i, p in enumerate(plants)},
        "pinball_gain_rel": {p: float(point[1, i]) for i, p in enumerate(plants)},
        "pooled_rmse_gain": float(point[0].mean()),
        "pooled_rmse_ci": [float(lo[0]), float(hi[0])],
        "pooled_pinball_gain": float(point[1].mean()),
        "pooled_pinball_ci": [float(lo[1]), float(hi[1])],
        "ci_level": level,
    }


def eligible(cmp: dict[str, Any]) -> bool:
    """Same rule as advanced_d1: RMSE gain > 0 in both plants, pooled CI > 0 and
    pooled pinball gain >= 0."""
    return (
        all(g > 0 for g in cmp["rmse_gain_rel"].values())
        and cmp["pooled_rmse_ci"][0] > 0
        and cmp["pooled_pinball_gain"] >= 0
    )


def log_record(rec: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {**rec, "logged_at": pd.Timestamp.now("UTC").isoformat()}
    with LOG.open("a") as handle:
        handle.write(json.dumps(rec, default=float) + "\n")


def save_preds(vid: str, plant_id: str, tag: str, preds: pd.DataFrame) -> None:
    PREDS.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(PREDS / f"{tag}_{vid}_{plant_id}.parquet")


def load_preds(vid: str, plant_id: str, tag: str) -> pd.DataFrame:
    return pd.read_parquet(PREDS / f"{tag}_{vid}_{plant_id}.parquet")


# --------------------------------------------------------------------------- #
# Reference = production chain
# --------------------------------------------------------------------------- #


def run_reference(plant: Plant, tag: str) -> pd.DataFrame:
    """Production walk-forward (tuned LightGBM) -> raw preds, cached."""
    path = PREDS / f"{tag}_ref_raw_{plant.id}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows, feats = load_rows(plant.id, tag)
    t0 = time.time()
    raw = walk_forward(rows, months_of(tag, rows), lgb_predict_ref(feats))
    logger.info("%s %s reference walk-forward: %.0fs", plant.id, tag, time.time() - t0)
    PREDS.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(path)
    return raw


def check_reference(plants: list[Plant]) -> dict[str, Any]:
    """Max |q| difference of the reproduced production against the logged one:
    validation (``advanced_d1`` preds, bias_hour_k14_b0.5) and final test
    (``final_cand_*.parquet``)."""
    out: dict[str, Any] = {}
    for p in plants:
        rec: dict[str, float] = {}
        for tag, logged in (
            ("val", ad.OUT / "preds" / f"bias_hour_k14_b0.5_{p.id}.parquet"),
            ("final", ad.OUT / f"final_cand_{p.id}.parquet"),
        ):
            if tag == "final" and not rows_path(p.id, "final").exists():
                continue
            mine = bias_chain(run_reference(p, tag), p.capacity_mw)
            a = mine.set_index(["issue_date", "hour"]).sort_index()
            b = pd.read_parquet(logged).set_index(["issue_date", "hour"]).sort_index()
            assert a.index.equals(b.index), (tag, len(a), len(b))
            rec[f"{tag}_max_abs_q50_diff"] = float(np.abs(a["q0.5"] - b["q0.5"]).max())
            rec[f"{tag}_max_abs_all_q_diff"] = float(
                np.abs(a[Q3].to_numpy() - b[Q3].to_numpy()).max()
            )
            rec[f"{tag}_rows"] = len(a)
        out[p.id] = rec
    return out


# --------------------------------------------------------------------------- #
# Candidate 1: EMOS / NGR on the power-curve-mapped wind (censored / truncated normal)
# --------------------------------------------------------------------------- #

SQRT_PI = float(np.sqrt(np.pi))


def _int_phi2(a: np.ndarray) -> np.ndarray:
    """Integral of Phi(u)^2 from -inf to a (closed form)."""
    from scipy.stats import norm

    return (
        a * norm.cdf(a) ** 2
        + 2 * norm.cdf(a) * norm.pdf(a)
        - norm.cdf(np.sqrt(2) * a) / SQRT_PI
    )


def crps_censored_normal(
    y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, lo: float = 0.0, hi: float = 1.0
) -> np.ndarray:
    """CRPS of N(mu, sigma^2) censored to [lo, hi] (point masses at the bounds), for
    lo <= y <= hi: the normal CRPS minus the two tails the censoring collapses."""
    from scipy.stats import norm

    z = (y - mu) / sigma
    base = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / SQRT_PI)
    return (
        base
        - sigma * _int_phi2((lo - mu) / sigma)
        - sigma * _int_phi2(-(hi - mu) / sigma)
    )


def crps_truncated_normal(
    y: np.ndarray, mu: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    """CRPS of N(mu, sigma^2) truncated at 0 (Thorarinsdottir & Gneiting 2010), y >= 0."""
    from scipy.stats import norm

    z = (y - mu) / sigma
    p = np.maximum(norm.cdf(mu / sigma), 1e-9)
    return (
        sigma
        / p**2
        * (
            z * p * (2 * norm.cdf(z) + p - 2)
            + 2 * norm.pdf(z) * p
            - norm.cdf(np.sqrt(2) * mu / sigma) / SQRT_PI
        )
    )


def _curve_iso(x: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(
        y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
    ).fit(x, y)
    return iso.predict


def _curve_phys(x: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Generic turbine: p = clip((v^3 - vi^3) / (vr^3 - vi^3), 0, 1), cut-in ``vi`` and
    rated ``vr`` fitted by least squares on (wind, normalised power)."""
    from scipy.optimize import least_squares

    def curve(v: np.ndarray, vi: float, vr: float) -> np.ndarray:
        return np.clip((v**3 - vi**3) / (vr**3 - vi**3), 0.0, 1.0)

    fit = least_squares(
        lambda t: curve(x, *t) - y,
        x0=[3.0, 11.0],
        bounds=([0.5, 5.0], [8.0, 25.0]),
    )
    vi, vr = fit.x
    return lambda v: curve(np.asarray(v, float), vi, vr)


CURVES = {"iso": _curve_iso, "phys": _curve_phys}


def oof_curve(
    x: np.ndarray, y: np.ndarray, order: np.ndarray, kind: str, k: int = 5
) -> np.ndarray:
    """Cross-fitted power curve for the training rows: contiguous time folds, each one
    predicted by the curve fitted on the others, so the second stage never sees an
    in-sample (too good) curve. ``order`` = row positions sorted by target time."""
    out = np.empty(len(x))
    for fold in np.array_split(order, k):
        keep = np.ones(len(x), bool)
        keep[fold] = False
        out[fold] = CURVES[kind](x[keep], y[keep])(x[fold])
    return out


def wind_cols(pid: str) -> list[str]:
    return [f"{c}_{pid}" for c in WIND_COLS]


def _harmonics(hour: np.ndarray) -> np.ndarray:
    h = 2 * np.pi * np.asarray(hour, float) / 24
    return np.column_stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)])


def emos_design(
    f: np.ndarray, hour: np.ndarray, form: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X_mu, X_sigma, spread). ``a``: mean of the 3 mapped forecasts; ``b``: one weight
    per model; ``c``: ``b`` plus hour harmonics in location and log-variance."""
    one = np.ones((len(f), 1))
    spread = f.std(axis=1)
    if form == "a":
        return np.hstack([one, f.mean(axis=1, keepdims=True)]), one, spread
    if form == "b":
        return np.hstack([one, f]), one, spread
    if form == "c":
        h = _harmonics(hour)
        return np.hstack([one, f, h]), np.hstack([one, h]), spread
    if form == "d":  # c + the mean forecast times the harmonics (hour-varying slope)
        h = _harmonics(hour)
        fm = f.mean(axis=1, keepdims=True)
        return np.hstack([one, f, h, fm * h]), np.hstack([one, h]), spread
    raise ValueError(form)


class Emos:
    """NGR: Y ~ N(X_mu b, exp(X_s g) + exp(d) S^2) censored to [0, 1] (``cn``) or
    truncated at 0 (``tn``); min-CRPS fit (L-BFGS-B), predicts q10/q50/q90."""

    def __init__(self, kind: str, form: str) -> None:
        self.kind, self.form = kind, form

    def _params(self, theta: np.ndarray, xm, xs, spread):  # noqa: ANN001, ANN202
        km, ks = xm.shape[1], xs.shape[1]
        mu = xm @ theta[:km]
        var = np.exp(xs @ theta[km : km + ks]) + np.exp(theta[-1]) * spread**2
        return mu, np.sqrt(var) + 1e-4

    def fit(self, f: np.ndarray, hour: np.ndarray, y: np.ndarray) -> Emos:
        from scipy.optimize import minimize

        xm, xs, spread = emos_design(f, hour, self.form)
        y = np.clip(y, 0.0, 1.0)
        beta = np.linalg.lstsq(xm, y, rcond=None)[0]
        res = y - xm @ beta
        g0 = np.zeros(xs.shape[1])
        g0[0] = np.log(max(res.var(), 1e-4))
        theta0 = np.concatenate([beta, g0, [np.log(0.5)]])
        crps = crps_censored_normal if self.kind == "cn" else crps_truncated_normal

        def loss(theta: np.ndarray) -> float:
            mu, sd = self._params(theta, xm, xs, spread)
            return float(np.mean(crps(y, mu, sd)))

        self.theta = minimize(loss, theta0, method="L-BFGS-B").x
        return self

    def quantiles(self, f: np.ndarray, hour: np.ndarray) -> np.ndarray:
        from scipy.stats import norm

        xm, xs, spread = emos_design(f, hour, self.form)
        mu, sd = self._params(self.theta, xm, xs, spread)
        taus = np.asarray(QUANTILES)[None, :]
        if self.kind == "cn":
            q = mu[:, None] + sd[:, None] * norm.ppf(taus)
        else:
            p0 = norm.cdf(-mu / sd)[:, None]
            q = mu[:, None] + sd[:, None] * norm.ppf(p0 + taus * (1 - p0))
        return np.clip(q, 0.0, 1.0)


def emos_fit_predict(spec: dict[str, Any], pid: str) -> FitPredict:
    cols = wind_cols(pid)

    def run(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        yn = np.clip(train["y"].to_numpy() / train["scale"].to_numpy(), 0, 1)
        order = np.argsort(train["target_time"].to_numpy(), kind="stable")
        f_tr = np.column_stack(
            [
                oof_curve(train[c].to_numpy(float), yn, order, spec["curve"])
                for c in cols
            ]
        )
        f_te = np.column_stack(
            [
                CURVES[spec["curve"]](train[c].to_numpy(float), yn)(
                    test[c].to_numpy(float)
                )
                for c in cols
            ]
        )
        model = Emos(spec["dist"], spec["form"]).fit(f_tr, train["hour"].to_numpy(), yn)
        q = model.quantiles(f_te, test["hour"].to_numpy())
        return pd.DataFrame(q * test["scale"].to_numpy()[:, None], columns=Q3)

    return run


# --------------------------------------------------------------------------- #
# Candidate 2: power curve + LightGBM on the residual
# --------------------------------------------------------------------------- #


def hybrid_fit_predict(spec: dict[str, Any], pid: str, feats: list[str]) -> FitPredict:
    """``offset``: LightGBM learns y/scale - curve(ensemble-mean wind) and the curve is
    added back to the quantiles; ``feature``: the curve is also a feature. The curve
    is cross-fitted on the training rows (``oof_curve``)."""
    from models.d1 import _design

    cols = wind_cols(pid)
    params = ad.lgb_params(REF_CFG["params"])

    def run(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
        kind = spec["curve"]
        w_tr = train[cols].mean(axis=1).to_numpy(float)
        w_te = test[cols].mean(axis=1).to_numpy(float)
        yn = train["y"].to_numpy() / train["scale"].to_numpy()
        order = np.argsort(train["target_time"].to_numpy(), kind="stable")
        pc_tr = oof_curve(w_tr, np.clip(yn, 0, 1), order, kind)
        pc_te = CURVES[kind](w_tr, np.clip(yn, 0, 1))(w_te)
        tr, te = train.assign(pc_base=pc_tr), test.assign(pc_base=pc_te)
        names = [*feats, "pc_base"] if spec["feature"] else list(feats)
        if spec["offset"]:
            tr["y"] = (yn - pc_tr) * train["scale"].to_numpy()
        model = D1QuantileModel(names, params=params).fit(
            tr, early_stopping=REF_CFG["es"]
        )
        design = _design(te, names)
        raw = np.column_stack(
            [model._models[q].predict(design) for q in model.quantiles]
        )
        if spec["offset"]:
            raw = raw + pc_te[:, None]
        mw = np.clip(np.sort(raw, axis=1) * te["scale"].to_numpy()[:, None], 0.0, None)
        return pd.DataFrame(mw, columns=Q3)

    return run


# --------------------------------------------------------------------------- #
# Candidate 4: one pooled model for both plants (plant features) + new-plant study
# --------------------------------------------------------------------------- #

PLANT_FEATS = ["cap_mw", "lat", "lon", "pid_num"]


def pooled_rows(
    plants: list[Plant], tag: str, *, plant_feats: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """Both plants stacked with plant-agnostic feature names (``..._cacimbas`` ->
    ``...``) and, optionally, the plant features (capacity, position, id)."""
    frames, generic = [], None
    for k, p in enumerate(plants):
        rows, feats = load_rows(p.id, tag)
        ren = {f: f.removesuffix(f"_{p.id}") for f in feats}
        names = [ren[f] for f in feats]
        assert generic in (None, names), "plants disagree on the feature set"
        generic = names
        frames.append(
            rows.rename(columns=ren).assign(
                plant=p.id, pid_num=float(k), cap_mw=p.capacity_mw, lat=p.lat, lon=p.lon
            )
        )
    out = pd.concat(frames, ignore_index=True)
    return out, [*generic, *PLANT_FEATS] if plant_feats else list(generic)


def pooled_walk_forward(
    allrows: pd.DataFrame, feats: list[str], months: Sequence[pd.Timestamp]
) -> dict[str, pd.DataFrame]:
    """One monthly-refit model on the stacked rows; predictions split by plant."""
    parts = []
    for month in months:
        train, test = train_test(allrows, month)
        if test.empty or train.empty:
            continue
        pred = ad._fit_predict(train, test, feats, REF_CFG).set_axis(Q3, axis=1)
        parts.append(pd.concat([test[[*_KEEP, "plant"]], pred], axis=1))
    res = pd.concat(parts, ignore_index=True)
    return {
        pid: g.drop(columns="plant").reset_index(drop=True)
        for pid, g in res.groupby("plant")
    }


# --------------------------------------------------------------------------- #
# Candidate 3: online calibrators over the production quantiles
# --------------------------------------------------------------------------- #

from models.d1 import MondrianMedian  # noqa: E402


def _rank_offsets(ranked: np.ndarray, a: float) -> tuple[float, float]:
    """Two-sided finite-sample rank offsets of sorted residuals at miscoverage ``a``;
    out-of-range ranks are clamped to the extreme residual (finite "widest")."""
    n = len(ranked)
    k_lo = int(np.floor((n + 1) * a / 2))
    k_hi = int(np.ceil((n + 1) * (1 - a / 2)))
    return float(ranked[max(k_lo, 1) - 1]), float(ranked[min(k_hi, n) - 1])


class _Online(MondrianMedian):
    """MondrianMedian plumbing (windows of signed median residuals per target hour) with
    the offsets issued per (issue day, hour) remembered, so late feedback can score
    exactly what was issued. Subclasses implement ``_issue`` and ``_feedback``."""

    def __init__(self, window: int, *, miscoverage: float = 0.2) -> None:
        super().__init__(window, miscoverage=miscoverage, gamma=0.0)
        self._issued: dict[tuple[Any, int], Any] = {}

    def _issue(self, hour: int, ranked: np.ndarray) -> tuple[float, float, Any]:
        raise NotImplementedError

    def _feedback(self, hour: int, r: float, memo: Any) -> None:
        raise NotImplementedError

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        med = rows["q0.5"].to_numpy(float)
        lo, hi = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        for j, (day, hour) in enumerate(
            zip(rows["issue_date"], rows["hour"].to_numpy(int), strict=True)
        ):
            window = self._residuals.get(int(hour))
            if not window:
                continue
            off_lo, off_hi, memo = self._issue(
                int(hour), np.sort(np.fromiter(window, float))
            )
            self._issued[(day, int(hour))] = memo
            lo[j], hi[j] = min(med[j] + off_lo, med[j]), max(med[j] + off_hi, med[j])
        lo = np.where(np.isnan(lo), np.nan, np.clip(lo, 0.0, None))
        return lo, np.fmax(hi, lo)

    def update(self, rows: pd.DataFrame) -> None:
        y, med = rows["y"].to_numpy(float), rows["q0.5"].to_numpy(float)
        for day, hour, value, m in zip(
            rows["issue_date"], rows["hour"].to_numpy(int), y, med, strict=True
        ):
            if np.isnan(value):
                continue
            memo = self._issued.pop((day, int(hour)), None)
            r = float(value - m)
            if memo is not None:
                self._feedback(int(hour), r, memo)
            self._residuals.setdefault(int(hour), deque(maxlen=self._window)).append(r)


from collections import deque  # noqa: E402


class AgACI(_Online):
    """AgACI (Zaffran et al. 2022): ACI experts with different step sizes, their lower
    and upper offsets averaged with exponentially weighted weights from the (discounted)
    pinball loss each expert's bound incurred. EWA stands in for BOA."""

    def __init__(
        self,
        window: int,
        *,
        gammas: Sequence[float] = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1),
        eta: float = 1.0,
        discount: float = 0.9995,
        miscoverage: float = 0.2,
    ) -> None:
        super().__init__(window, miscoverage=miscoverage)
        self._g = np.asarray(gammas, float)
        self._eta, self._disc = eta, discount
        self._alpha: dict[int, np.ndarray] = {}
        self._loss = np.zeros(len(self._g))

    def _issue(self, hour: int, ranked: np.ndarray) -> tuple[float, float, Any]:
        alphas = self._alpha.get(hour, np.full(len(self._g), self.miscoverage))
        offs = np.array(
            [_rank_offsets(ranked, float(np.clip(a, 1e-9, 1.0))) for a in alphas]
        )
        w = np.exp(-self._eta * (self._loss - self._loss.min()))
        w /= w.sum()
        scale = max(float(np.mean(np.abs(ranked))), 0.5)
        return float(w @ offs[:, 0]), float(w @ offs[:, 1]), (offs, scale)

    def _feedback(self, hour: int, r: float, memo: Any) -> None:
        offs, scale = memo
        miss = (r < offs[:, 0]) | (r > offs[:, 1])
        alphas = self._alpha.get(hour, np.full(len(self._g), self.miscoverage))
        self._alpha[hour] = alphas + self._g * (self.miscoverage - miss)
        tau = self.miscoverage / 2

        def pin(t: float, off: np.ndarray) -> np.ndarray:
            d = r - off
            return np.where(d >= 0, t * d, (t - 1) * d)

        step = (pin(tau, offs[:, 0]) + pin(1 - tau, offs[:, 1])) / scale
        self._loss = self._disc * self._loss + step


class PidConformal(_Online):
    """Conformal PID (Angelopoulos, Candes & Tibshirani 2023), simplified: the base
    offsets are the trailing-window finite-sample ranks at the nominal level (the
    "scorecaster"); each tail then gets a quantile tracker (P, step ``eta`` x residual
    scale) and optionally a saturated error integrator (``ki``, tanh instead of tan)."""

    def __init__(
        self,
        window: int,
        *,
        eta: float,
        ki: float = 0.0,
        memory: int = 30,
        miscoverage: float = 0.2,
    ) -> None:
        super().__init__(window, miscoverage=miscoverage)
        self._eta, self._ki, self._mem = eta, ki, memory
        self._p = {h: np.zeros(2) for h in range(24)}  # tracker correction (lo, hi)
        self._e: dict[int, deque[np.ndarray]] = {
            h: deque(maxlen=memory) for h in range(24)
        }

    def _issue(self, hour: int, ranked: np.ndarray) -> tuple[float, float, Any]:
        base = np.array(_rank_offsets(ranked, self.miscoverage))
        scale = max(float(ranked.std()), 0.5)
        errs = self._e[hour]
        integ = np.tanh(np.sum(errs, axis=0) / 3.0) if errs else np.zeros(2)
        corr = self._p[hour] + self._ki * scale * integ * np.array([-1.0, 1.0])
        off = base + corr
        return float(off[0]), float(off[1]), (off, scale)

    def _feedback(self, hour: int, r: float, memo: Any) -> None:
        off, scale = memo
        a2 = self.miscoverage / 2
        err = np.array([float(r < off[0]) - a2, float(r > off[1]) - a2])
        self._p[hour] = self._p[hour] + self._eta * scale * err * np.array([-1.0, 1.0])
        self._e[hour].append(err)


def aci_calibrators() -> dict[str, tuple[str, Callable[[], Any]]]:
    """id -> (description, factory). ``prod`` is make_calibrator('mondrian_median_aci')."""
    c: dict[str, tuple[str, Callable[[], Any]]] = {
        "prod": (
            "production: ACI gamma 0.005, 60 scores/hour",
            lambda: make_calibrator(CALIB),
        ),
        "static": (
            "no ACI (gamma 0), 60 scores/hour",
            lambda: MondrianMedian(60, miscoverage=0.2),
        ),
    }
    for g in (0.002, 0.01, 0.02, 0.05):
        c[f"aci_g{g}"] = (
            f"ACI gamma {g}, 60 scores/hour",
            lambda g=g: MondrianMedian(60, miscoverage=0.2, gamma=g),
        )
    for w in (30, 120):
        c[f"aci_w{w}"] = (
            f"ACI gamma 0.005, {w} scores/hour",
            lambda w=w: MondrianMedian(w, miscoverage=0.2, gamma=0.005),
        )
    c["agaci"] = (
        "AgACI: 7 ACI experts (gamma 0.001..0.1), EWA-aggregated offsets, 60 scores/hour",
        lambda: AgACI(60),
    )
    for eta in (0.02, 0.05, 0.1, 0.2):
        c[f"pid_p{eta}"] = (
            f"conformal PID, quantile tracker eta {eta}",
            lambda eta=eta: PidConformal(60, eta=eta),
        )
    for ki in (0.5, 1.0):
        c[f"pid_pi{ki}"] = (
            f"conformal PID, tracker eta 0.05 + saturated integrator K_I {ki}",
            lambda ki=ki: PidConformal(60, eta=0.05, ki=ki),
        )
    return c


def daily_cover(cal: pd.DataFrame, start: pd.Timestamp = SCORE_START) -> pd.Series:
    s = cal[(cal["issue_date"] >= start) & cal["y"].notna() & cal["conf_lo"].notna()]
    hit = (s["y"] >= s["conf_lo"]) & (s["y"] <= s["conf_hi"])
    return hit.groupby(s["issue_date"]).mean()


def rolling_dev(
    cal: pd.DataFrame, start: pd.Timestamp = SCORE_START, window: int = 30
) -> pd.Series:
    """|30-day rolling coverage - 0.80| for the windows entirely inside the scored span."""
    return (
        daily_cover(cal, start).rolling(window).mean().dropna() - COVER_TARGET
    ).abs()


def block_diff_ci(
    d: np.ndarray, block: int, level: float, n_boot: int = N_BOOT
) -> tuple[float, float, float]:
    """Mean of ``d`` with a moving-block bootstrap CI (block in days)."""
    n = len(d)
    starts = np.random.default_rng(0).integers(
        0, max(n - block + 1, 1), (n_boot, int(np.ceil(n / block)))
    )
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[
        :, :n
    ]
    means = d[np.minimum(idx, n - 1)].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(d.mean()), float(lo), float(hi)


def aci_metrics(
    ref: pd.DataFrame,
    var: pd.DataFrame,
    level: float = 0.95,
    start: pd.Timestamp = SCORE_START,
) -> dict[str, Any]:
    """Own criterion of candidate 3 for one plant: mean |rolling-30d coverage - 0.80|
    (and its paired moving-block CI of ref - var), mean interval score and the paired
    7-day-block CI of its relative change, overall coverage and width."""
    m = {k: basic_metrics(v, start) for k, v in (("ref", ref), ("var", var))}
    d_ref, d_var = rolling_dev(ref, start), rolling_dev(var, start)
    idx = d_ref.index.intersection(d_var.index)
    mad_gain = block_diff_ci((d_ref.loc[idx] - d_var.loc[idx]).to_numpy(), 30, level)
    keys = ["issue_date", "hour"]
    a = scored(ref, start).set_index(keys)
    b = scored(var, start).set_index(keys)
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    ok = a["conf_lo"].notna().to_numpy() & b["conf_lo"].notna().to_numpy()
    y = a["y"].to_numpy()
    is_a = interval_score(y, a["conf_lo"].to_numpy(), a["conf_hi"].to_numpy())
    is_b = interval_score(y, b["conf_lo"].to_numpy(), b["conf_hi"].to_numpy())
    day = common.get_level_values("issue_date")
    blk = np.asarray((day - day.min()).days // BLOCK_DAYS)
    nb = blk.max() + 1
    sa = np.bincount(blk[ok], is_a[ok], nb)
    sb = np.bincount(blk[ok], is_b[ok], nb)
    cnt = np.bincount(blk[ok], minlength=nb)
    draws = np.random.default_rng(0).integers(0, nb, (N_BOOT, nb))
    rel = (sb[draws].sum(1) / cnt[draws].sum(1)) / (
        sa[draws].sum(1) / cnt[draws].sum(1)
    ) - 1
    lo, hi = np.percentile(rel, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return {
        "mad_ref": float(d_ref.mean()),
        "mad_var": float(d_var.mean()),
        "mad_max_ref": float(d_ref.max()),
        "mad_max_var": float(d_var.max()),
        "mad_gain": mad_gain,
        "is_ref": m["ref"]["interval_score"],
        "is_var": m["var"]["interval_score"],
        "is_rel_change": float(sb.sum() / cnt.sum() / (sa.sum() / cnt.sum()) - 1),
        "is_rel_ci": [float(lo), float(hi)],
        "cover_ref": m["ref"]["cover"],
        "cover_var": m["var"]["cover"],
        "width_ref": m["ref"]["width"],
        "width_var": m["var"]["width"],
        "n_windows": int(len(idx)),
    }


def aci_win(per_plant: dict[str, dict[str, Any]]) -> bool:
    """Candidate-3 rule: smaller MAD in both plants and interval score not
    significantly worse (lower CI bound of the relative change <= 0) in both."""
    return all(
        r["mad_var"] < r["mad_ref"] and r["is_rel_ci"][0] <= 0
        for r in per_plant.values()
    )


def stage_aci(
    plants: list[Plant], tag: str = "val", only: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    cals = aci_calibrators()
    ids = [i for i in cals if i != "prod" and (only is None or i in only)]
    chain = {p.id: chain_preds(run_reference(p, tag), p) for p in plants}
    ref = {p.id: calibrate(chain[p.id]) for p in plants}
    recs = []
    for vid in ids:
        t0 = time.time()
        per = {}
        for p in plants:
            var = conformalize(chain[p.id], cals[vid][1]())
            PREDS.mkdir(parents=True, exist_ok=True)
            var.to_parquet(PREDS / f"{tag}_aci_{vid}_{p.id}.parquet")
            per[p.id] = aci_metrics(ref[p.id], var)
        rec = {
            "wave": "w3_aci" if tag == "val" else "final_aci",
            "id": f"aci:{vid}",
            "family": "aci",
            "desc": cals[vid][0],
            "metrics": per,
            "win": aci_win(per),
            "seconds": round(time.time() - t0, 1),
        }
        log_record(rec)
        recs.append(rec)
    return recs


def show_aci(recs: list[dict[str, Any]]) -> None:
    for r in recs:
        cells = []
        for p in PLANT_IDS:
            m = r["metrics"][p]
            cells.append(
                f"{p[:4]} MAD {100 * m['mad_var']:.2f} vs {100 * m['mad_ref']:.2f} "
                f"cov {m['cover_var']:.3f} IS {m['is_var']:.3f} ({100 * m['is_rel_change']:+.2f}%)"
            )
        print(
            f"{r['id']:<16} " + " | ".join(cells) + (" WIN" if r["win"] else ""),
            flush=True,
        )


# --------------------------------------------------------------------------- #
# New-plant study: the target plant keeps only its last N months, the other all
# --------------------------------------------------------------------------- #

NEW_VARIANTS = ("tonly", "pool_pf", "pool_nopf", "pool_pf_w3", "zeroshot")
NEW_N = (3, 6)


def new_plant_task(task: dict[str, Any]) -> dict[str, Any]:
    """One (target plant, N months, variant): monthly refit over the whole history.
    At the refit of ``month`` the target plant contributes only its rows from
    ``month - N`` months on (and targets <= the production cutoff); the other plant
    contributes its whole history up to the same cutoff."""
    target, n_months, variant = task["target"], task["n"], task["variant"]
    path = PREDS / f"new_{target}_N{n_months}_{variant}.parquet"
    t0 = time.time()
    if path.exists():
        return {**task, "seconds": 0.0}
    plants = load_plants(Path("config/plants.toml"), list(PLANT_IDS))
    allrows, feats_pf = pooled_rows(plants, "final")
    feats = [f for f in feats_pf if f not in PLANT_FEATS]
    tr_all = allrows[allrows["plant"] == target]
    ot_all = allrows[allrows["plant"] != target]
    data_start = tr_all["issue_date"].min().normalize()
    first = (data_start + pd.DateOffset(months=n_months)).to_period("M").to_timestamp()
    if first < data_start + pd.DateOffset(months=n_months):
        first = first + pd.DateOffset(months=1)
    last = tr_all["issue_date"].max().to_period("M").to_timestamp()
    out = []
    for month in pd.date_range(first, last, freq="MS"):
        cutoff = obs_cutoff(month)
        test = tr_all[tr_all["issue_date"].dt.to_period("M") == month.to_period("M")]
        mine = tr_all[
            (tr_all["issue_date"] >= month - pd.DateOffset(months=n_months))
            & (tr_all["target_time"] <= cutoff)
        ]
        other = ot_all[
            (ot_all["issue_date"] >= TRAIN_START) & (ot_all["target_time"] <= cutoff)
        ]
        if test.empty:
            continue
        if variant == "tonly":
            train, f = mine, feats
        elif variant == "zeroshot":
            train, f = other, feats
        elif variant == "pool_nopf":
            train, f = pd.concat([mine, other]), feats
        elif variant == "pool_pf":
            train, f = pd.concat([mine, other]), feats_pf
        else:  # pool_pf_w3: the target rows three times (crude weighting)
            train, f = pd.concat([mine, mine, mine, other]), feats_pf
        pred = ad._fit_predict(train, test, f, REF_CFG).set_axis(Q3, axis=1)
        out.append(pd.concat([test[_KEEP], pred], axis=1))
    res = pd.concat(out, ignore_index=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    res.to_parquet(path)
    return {**task, "seconds": round(time.time() - t0, 1)}


def stage_newplant(plants: list[Plant], workers: int) -> dict[str, Any]:
    tasks = [
        {"target": p.id, "n": n, "variant": v}
        for p in plants
        for n in NEW_N
        for v in NEW_VARIANTS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        secs = list(pool.map(new_plant_task, tasks))
    caps = {p.id: p.capacity_mw for p in plants}
    result: dict[str, Any] = {
        "seconds": {
            f"{t['target']}_N{t['n']}_{t['variant']}": t["seconds"] for t in secs
        }
    }
    for p in plants:
        # production reference over the whole span: validation walk-forward up to
        # 2024-09 then the final one (same recipe, same refits)
        v_raw, f_raw = run_reference(p, "val"), run_reference(p, "final")
        full = bias_chain(
            pd.concat(
                [v_raw[v_raw["issue_date"] < FINAL_FIRST_MONTH], f_raw],
                ignore_index=True,
            ),
            caps[p.id],
        )
        for n in NEW_N:
            chains = {
                v: bias_chain(
                    pd.read_parquet(PREDS / f"new_{p.id}_N{n}_{v}.parquet"), caps[p.id]
                )
                for v in NEW_VARIANTS
            }
            chains["full_history"] = full
            keys = chains["tonly"][["issue_date", "hour"]]
            chains = {
                v: c.merge(keys, on=["issue_date", "hour"]).sort_values(
                    ["issue_date", "hour"], ignore_index=True
                )
                for v, c in chains.items()
            }
            blocks: dict[str, Any] = {}
            for v, c in chains.items():
                for label, hi_ in (("all", None), ("2024", pd.Timestamp("2024-12-31"))):
                    sel = (
                        np.ones(len(c), bool)
                        if hi_ is None
                        else (c["issue_date"] <= hi_).to_numpy()
                    )
                    ct, tt = c[sel], chains["tonly"][sel]
                    if ct.empty:
                        continue
                    y = ct["y"].to_numpy()
                    err = np.sqrt(np.mean((y - ct["q0.5"]) ** 2))
                    ent = {
                        "n_hours": len(ct),
                        "rmse": float(err),
                        "pinball": float(pinball(y, ct[Q3].to_numpy()).mean()),
                        "skill": float(
                            1 - err / np.sqrt(np.mean((y - ct["same_hour_d1"]) ** 2))
                        ),
                    }
                    if v != "tonly":
                        ent["vs_tonly"] = _compare_one(tt, ct)
                    blocks.setdefault(v, {})[label] = ent
            result[f"{p.id}_N{n}"] = blocks
    log_record(
        {"wave": "newplant", "id": "newplant", "family": "pooled", "result": result}
    )
    return result


def _compare_one(ref: pd.DataFrame, var: pd.DataFrame) -> dict[str, Any]:
    """Relative RMSE / pinball gain of ``var`` over ``ref`` (same rows), 95 % CI from the
    paired 7-day-block bootstrap."""
    key = ["issue_date", "hour"]
    a = ref.merge(var[key], on=key)
    b = var.merge(ref[key], on=key)
    c = compare_frames({"x": a}, {"x": b}, level=0.95)
    return {
        "rmse_gain": c["pooled_rmse_gain"],
        "rmse_gain_ci": c["pooled_rmse_ci"],
        "pinball_gain": c["pooled_pinball_gain"],
        "pinball_gain_ci": c["pooled_pinball_ci"],
    }


# --------------------------------------------------------------------------- #
# Variant registry (candidates 1 and 2, one model per plant) and runner
# --------------------------------------------------------------------------- #


def variant_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for dist in ("cn", "tn"):
        for form in ("a", "b", "c", "d") if dist == "cn" else ("a", "b", "c"):
            specs.append(
                {
                    "id": f"emos_{dist}_{form}_iso",
                    "family": "emos",
                    "dist": dist,
                    "form": form,
                    "curve": "iso",
                    "desc": f"EMOS/NGR {'censored' if dist == 'cn' else 'truncated'} normal, "
                    f"form {form}, isotonic power curve per NWP",
                }
            )
    specs.append(
        {
            "id": "emos_cn_b_phys",
            "family": "emos",
            "dist": "cn",
            "form": "b",
            "curve": "phys",
            "desc": "EMOS/NGR censored normal, form b, generic cubic turbine curve per NWP",
        }
    )
    for curve in ("iso", "phys"):
        for mode, offset, feature in (
            ("off_feat", True, True),
            ("off", True, False),
            ("feat", False, True),
        ):
            specs.append(
                {
                    "id": f"hyb_{curve}_{mode}",
                    "family": "hybrid",
                    "curve": curve,
                    "offset": offset,
                    "feature": feature,
                    "desc": f"{'isotonic' if curve == 'iso' else 'cubic physical'} power curve of "
                    f"the mean wind; LightGBM on the {'residual' if offset else 'target'}"
                    f"{' + curve as feature' if feature else ''}",
                }
            )
    for plant_feats in (True, False):
        specs.append(
            {
                "id": "pool_pf" if plant_feats else "pool_nopf",
                "family": "pooled",
                "plant_feats": plant_feats,
                "desc": "one LightGBM for both plants, production recipe, "
                + (
                    "with plant features (capacity, lat, lon, id)"
                    if plant_feats
                    else "no plant features"
                ),
            }
        )
    for part in ("emos_cn_c_iso", "emos_cn_d_iso"):
        for w in (0.25, 0.5):
            specs.append(
                {
                    "id": f"blend_{part[5:]}_w{w}",
                    "family": "blend",
                    "part": part,
                    "w": w,
                    "desc": f"quantile average: {1 - w} production LightGBM + {w} {part}",
                }
            )
    return specs


def spec_by_id(vid: str) -> dict[str, Any]:
    return {s["id"]: s for s in variant_specs()}[vid]


def build_fit_predict(spec: dict[str, Any], pid: str, feats: list[str]) -> FitPredict:
    if spec["family"] == "emos":
        return emos_fit_predict(spec, pid)
    if spec["family"] == "hybrid":
        return hybrid_fit_predict(spec, pid, feats)
    raise KeyError(spec["family"])


def run_task(task: dict[str, Any]) -> dict[str, Any]:
    """One (variant, plant, tag): raw walk-forward, cached on disk. Pooled variants
    run once for both plants (task plant = ``all``)."""
    vid, pid, tag = task["id"], task["plant"], task["tag"]
    path = PREDS / f"{tag}_{vid}_raw_{pid}.parquet"
    t0 = time.time()
    spec = spec_by_id(vid)
    if spec["family"] == "pooled":
        plants = load_plants(Path("config/plants.toml"), list(PLANT_IDS))
        if not all(
            (PREDS / f"{tag}_{vid}_raw_{p.id}.parquet").exists() for p in plants
        ):
            allrows, feats = pooled_rows(plants, tag, plant_feats=spec["plant_feats"])
            out = pooled_walk_forward(allrows, feats, months_of(tag, allrows))
            PREDS.mkdir(parents=True, exist_ok=True)
            for pid2, df in out.items():
                df.to_parquet(PREDS / f"{tag}_{vid}_raw_{pid2}.parquet")
        return {"id": vid, "plant": "all", "seconds": round(time.time() - t0, 1)}
    if not path.exists() and spec["family"] == "blend":
        run_task({**task, "id": spec["part"]})
        plant = next(p for p in load_plants(Path("config/plants.toml"), [pid]))
        ref = run_reference(plant, tag)
        part = pd.read_parquet(PREDS / f"{tag}_{spec['part']}_raw_{pid}.parquet")
        assert (
            ref[["issue_date", "hour"]].to_numpy()
            == part[["issue_date", "hour"]].to_numpy()
        ).all()
        mix = (1 - spec["w"]) * ref[Q3].to_numpy() + spec["w"] * part[Q3].to_numpy()
        PREDS.mkdir(parents=True, exist_ok=True)
        ref.assign(**dict(zip(Q3, np.sort(mix, axis=1).T, strict=True))).to_parquet(
            path
        )
    elif not path.exists():
        rows, feats = load_rows(pid, tag)
        fit_predict = build_fit_predict(spec, pid, feats)
        raw = walk_forward(rows, months_of(tag, rows), fit_predict)
        PREDS.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(path)
    return {"id": vid, "plant": pid, "seconds": round(time.time() - t0, 1)}


def chain_preds(raw: pd.DataFrame, plant: Plant) -> pd.DataFrame:
    return bias_chain(raw, plant.capacity_mw)


def hi_wind_mask(
    rows: pd.DataFrame, pid: str, preds: pd.DataFrame, q: float = 0.9
) -> np.ndarray:
    """Hours (of ``preds``) whose mean forecast wind is in the top decile of ``rows``."""
    w = rows.set_index(["issue_date", "hour"])[wind_cols(pid)].mean(axis=1)
    thr = float(w.quantile(q))
    key = pd.MultiIndex.from_frame(preds[["issue_date", "hour"]])
    return (w.reindex(key).to_numpy() >= thr) & preds["y"].notna().to_numpy()


def rmse_subset(preds: pd.DataFrame, mask: np.ndarray) -> float:
    s = preds[mask & (preds["issue_date"] >= SCORE_START).to_numpy()]
    return float(np.sqrt(np.mean((s["y"] - s["q0.5"]) ** 2)))


def evaluate_variants(
    vids: Sequence[str], plants: list[Plant], workers: int, wave: str
) -> list[dict[str, Any]]:
    tasks = [
        {
            "id": v,
            "plant": "all" if spec_by_id(v)["family"] == "pooled" else p.id,
            "tag": "val",
        }
        for v in vids
        for p in plants
    ]
    tasks = list({(t["id"], t["plant"]): t for t in tasks}.values())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        got = {(r["id"], r["plant"]): r["seconds"] for r in pool.map(run_task, tasks)}
    secs = {
        (v, p.id): got.get((v, p.id), got.get((v, "all"))) for v in vids for p in plants
    }
    ref_raw = {p.id: run_reference(p, "val") for p in plants}
    ref_chain = {p.id: chain_preds(ref_raw[p.id], p) for p in plants}
    recs = []
    for vid in vids:
        spec = spec_by_id(vid)
        raw = {
            p.id: pd.read_parquet(PREDS / f"val_{vid}_raw_{p.id}.parquet")
            for p in plants
        }
        chain = {p.id: chain_preds(raw[p.id], p) for p in plants}
        for p in plants:
            save_preds(vid, p.id, "val_chain", chain[p.id])
        rec = {
            "wave": wave,
            "id": vid,
            "family": spec["family"],
            "desc": spec["desc"],
            "seconds": {p.id: secs[(vid, p.id)] for p in plants},
            "metrics_raw": {p.id: basic_metrics(raw[p.id]) for p in plants},
            "metrics_chain": {p.id: basic_metrics(chain[p.id]) for p in plants},
            "vs_ref_raw": compare_frames(ref_raw, raw),
            "vs_ref_chain": compare_frames(ref_chain, chain),
        }
        rec["eligible"] = eligible(rec["vs_ref_chain"])
        rec["hi_wind_rmse"] = {}
        for p in plants:
            rows, _ = load_rows(p.id, "val")
            rr = rows.set_index(["issue_date", "hour"])
            m_ref = hi_wind_mask(rows, p.id, ref_chain[p.id])
            m_var = hi_wind_mask(rows, p.id, chain[p.id])
            rec["hi_wind_rmse"][p.id] = {
                "ref": rmse_subset(ref_chain[p.id], m_ref),
                "var": rmse_subset(chain[p.id], m_var),
                "n": int(
                    (
                        m_ref
                        & (ref_chain[p.id]["issue_date"] >= SCORE_START).to_numpy()
                    ).sum()
                ),
            }
            del rr
        log_record(rec)
        recs.append(rec)
    return recs


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:+.{d}f}"


def show(recs: list[dict[str, Any]]) -> None:
    for r in recs:
        mc, v = r["metrics_chain"], r["vs_ref_chain"]
        per = "/".join(pct(v["rmse_gain_rel"][p], 1) for p in PLANT_IDS)
        hw = "/".join(
            f"{r['hi_wind_rmse'][p]['var']:.2f}v{r['hi_wind_rmse'][p]['ref']:.2f}"
            for p in PLANT_IDS
        )
        print(
            f"{r['id']:<22} rmse {mc['cacimbas']['rmse']:.3f}/{mc['malhadinha']['rmse']:.3f} "
            f"pin {mc['cacimbas']['pinball']:.3f}/{mc['malhadinha']['pinball']:.3f} "
            f"| vs prod {pct(v['pooled_rmse_gain'])}% [{pct(v['pooled_rmse_ci'][0])},"
            f"{pct(v['pooled_rmse_ci'][1])}] pin {pct(v['pooled_pinball_gain'])}% ({per}) "
            f"hiwind {hw} {'ELIG' if r['eligible'] else ''} "
            f"{max(r['seconds'].values()):.0f}s",
            flush=True,
        )


def stage_declare() -> None:
    """Log the protocol before any candidate is run (kept in the log with its date)."""
    for line in LOG.read_text().splitlines() if LOG.exists() else []:
        if json.loads(line).get("wave") == "declare":
            return
    log_record(
        {
            "wave": "declare",
            "protocol": {
                "selection": "validation targets 2024-03-06..2024-12-31; issue days "
                "2024-06-01..2024-12-29 scored; candidates share the production "
                "bias correction (hour,14,0.5) and conformal chain",
                "eligible": "RMSE gain > 0 in both plants, pooled 99 % CI (7-day blocks) "
                "> 0, pooled pinball gain >= 0 (advanced_d1 rule), measured on the chain",
                "finalists": "at most 2 eligible non-ACI candidates by pooled gain; "
                "Bonferroni 1-0.05/m on the finalist family; none eligible -> none run",
                "aci": "own criterion: mean absolute deviation of the 30-day rolling "
                "coverage from 0.80 smaller in both plants and interval score not "
                "significantly worse (paired 7-day-block CI)",
                "win": "per plant: RMSE gain CI > 0 (corrected), raw pinball not worse "
                "(CI upper >= 0), calibrated coverage in (0.75, 0.85)",
            },
        }
    )


# --------------------------------------------------------------------------- #
# Final test (runs once; ``--dry`` rehearses the code on the validation data)
# --------------------------------------------------------------------------- #

FINAL_JSON = Path("docs/results/sota_tournament_b_final.json")
COVER_RANGE = (0.75, 0.85)


def paired_gain(
    blocks: np.ndarray,
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    root: bool,
    level: float,
) -> tuple[float, float, float]:
    """Gain of b over a (loss_a - loss_b) with a paired day-block bootstrap CI at
    ``level`` (2000 draws, seed 0, as ``multi_nwp.paired``)."""
    unique, inverse = np.unique(blocks, return_inverse=True)
    n = np.bincount(inverse)
    sa, sb = np.bincount(inverse, loss_a), np.bincount(inverse, loss_b)
    agg = np.sqrt if root else (lambda x: x)
    point = agg(sa.sum() / n.sum()) - agg(sb.sum() / n.sum())
    draws = np.random.default_rng(0).integers(0, len(unique), (N_BOOT, len(unique)))
    boot = agg(sa[draws].sum(1) / n[draws].sum(1)) - agg(
        sb[draws].sum(1) / n[draws].sum(1)
    )
    lo, hi = np.percentile(boot, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(point), float(lo), float(hi)


def final_model_eval(
    plant: Plant,
    ref_chain: pd.DataFrame,
    var_chain: pd.DataFrame,
    rows: pd.DataFrame,
    *,
    start: pd.Timestamp,
    level: float,
) -> dict[str, Any]:
    """Production vs candidate on the scored span: the advanced_d1 final metrics."""
    from evaluation.metrics import rmse as rmse_fn
    from evaluation.probabilistic import coverage_rate, crps_quantile
    from models.d1 import block_bootstrap_skill

    cal = {"ref": calibrate(ref_chain), "var": calibrate(var_chain)}
    keys = [c.set_index(["issue_date", "hour"]).index for c in cal.values()]
    common = keys[0].intersection(keys[1])
    fr = {
        n: c.set_index(["issue_date", "hour"]).loc[common].reset_index()
        for n, c in cal.items()
    }
    fr = {n: f[(f["issue_date"] >= start) & f["y"].notna()] for n, f in fr.items()}
    a = fr["ref"]
    y, blocks = a["y"].to_numpy(), a["issue_date"].to_numpy()
    persistence = a["same_hour_d1"].to_numpy()
    qa = a[Q3].to_numpy()
    out: dict[str, Any] = {
        "n_hours": len(a),
        "n_days": int(a["issue_date"].nunique()),
        "variants": {},
    }
    for name, f in fr.items():
        q = f[Q3].to_numpy()
        skill, slo, shi = block_bootstrap_skill(y, q[:, 1], persistence, blocks)
        out["variants"][name] = {
            "rmse": rmse_fn(y, q[:, 1]),
            "skill": skill,
            "skill_ci": [slo, shi],
            "pinball": float(pinball(y, q).mean()),
            "crps_mw": float(crps_quantile(y, q, QUANTILES)),
            "cover": coverage_rate(y, f["conf_lo"].to_numpy(), f["conf_hi"].to_numpy()),
            "cover_raw": coverage_rate(y, q[:, 0], q[:, 2]),
            "width_mw": float(np.mean(f["conf_hi"] - f["conf_lo"])),
            "interval_score": float(
                interval_score(
                    y, f["conf_lo"].to_numpy(), f["conf_hi"].to_numpy()
                ).mean()
            ),
        }
    q = fr["var"][Q3].to_numpy()
    out["gain_rmse"] = paired_gain(
        blocks, (y - qa[:, 1]) ** 2, (y - q[:, 1]) ** 2, root=True, level=level
    )
    out["gain_rmse_rel"] = [100 * g / rmse_fn(y, qa[:, 1]) for g in out["gain_rmse"]]
    out["gain_pinball"] = paired_gain(
        blocks, pinball(y, qa), pinball(y, q), root=False, level=level
    )
    years = a["issue_date"].dt.year.to_numpy()
    out["gain_rmse_by_year"] = {
        int(yr): float(rmse_fn(y[m], qa[m, 1]) - rmse_fn(y[m], q[m, 1]))
        for yr in sorted(set(years))
        if (m := years == yr).any()
    }
    # top decile of the mean forecast wind (threshold from all rows of the plant)
    w = rows.set_index(["issue_date", "hour"])[wind_cols(plant.id)].mean(axis=1)
    thr = float(w.quantile(0.9))
    wk = w.reindex(pd.MultiIndex.from_frame(a[["issue_date", "hour"]])).to_numpy()
    top = wk >= thr
    out["hi_wind"] = {
        "n": int(top.sum()),
        "rmse_ref": rmse_fn(y[top], qa[top, 1]),
        "rmse_var": rmse_fn(y[top], q[top, 1]),
        "gain": paired_gain(
            blocks[top],
            (y[top] - qa[top, 1]) ** 2,
            (y[top] - q[top, 1]) ** 2,
            root=True,
            level=level,
        ),
    }
    out["checks"] = {
        "rmse_gain_ci_gt0": out["gain_rmse"][1] > 0,
        "pinball_not_worse": out["gain_pinball"][2] >= 0,
        "cover_in_range": COVER_RANGE[0]
        <= out["variants"]["var"]["cover"]
        <= COVER_RANGE[1],
    }
    out["win"] = all(out["checks"].values())
    return out


def final_aci_eval(
    ref_cal: pd.DataFrame, var_cal: pd.DataFrame, start: pd.Timestamp, level: float
) -> dict[str, Any]:
    """Candidate-3 metrics on the final span (rolling windows start at ``start``)."""
    return aci_metrics(ref_cal, var_cal, level=level, start=start)


def stage_final(
    plants: list[Plant], finalists: list[str], acis: list[str], *, dry: bool
) -> dict[str, Any]:
    if not dry and FINAL_JSON.exists():
        raise SystemExit(f"{FINAL_JSON} exists: the final test runs once and was run")
    tag = "val" if dry else "final"
    start = SCORE_START if dry else TEST_START
    m_models = max(len(finalists), 1)
    m_aci = max(len(acis), 1)
    lvl_models, lvl_aci = 1 - 0.05 / m_models, 1 - 0.05 / m_aci
    payload: dict[str, Any] = {
        "dry": dry,
        "tag": tag,
        "finalists": finalists,
        "aci_finalists": acis,
        "ci_level_models": lvl_models,
        "ci_level_aci": lvl_aci,
        "models": {},
        "aci": {},
    }
    ref = {p.id: run_reference(p, tag) for p in plants}
    ref_chain = {p.id: chain_preds(ref[p.id], p) for p in plants}
    if finalists:
        tasks = [
            {"id": v, "plant": p.id, "tag": tag} for v in finalists for p in plants
        ]
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            list(pool.map(run_task, tasks))
    for vid in finalists:
        payload["models"][vid] = {}
        for p in plants:
            raw = pd.read_parquet(PREDS / f"{tag}_{vid}_raw_{p.id}.parquet")
            var_chain = chain_preds(raw, p)
            rows, _ = load_rows(p.id, tag)
            res = final_model_eval(
                p, ref_chain[p.id], var_chain, rows, start=start, level=lvl_models
            )
            res["gain_rmse_95"] = final_model_eval(
                p, ref_chain[p.id], var_chain, rows, start=start, level=0.95
            )["gain_rmse"]
            payload["models"][vid][p.id] = res
    if acis:
        cals = aci_calibrators()
        for vid in acis:
            payload["aci"][vid] = {}
            for p in plants:
                cal_ref = calibrate(ref_chain[p.id])
                var = conformalize(ref_chain[p.id], cals[vid][1]())
                payload["aci"][vid][p.id] = final_aci_eval(cal_ref, var, start, lvl_aci)
    payload["run_at"] = pd.Timestamp.now("UTC").isoformat()
    target = OUT / "final_dry.json" if dry else FINAL_JSON
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1, default=float))
    if not dry:
        log_record(
            {"wave": "final", "id": "final", "family": "final", "payload": payload}
        )
    return payload


FINAL_POST_JSON = Path("docs/results/sota_tournament_b_final_post.json")


def stage_final_post(
    plants: list[Plant], finalists: list[str], acis: list[str]
) -> None:
    """Correction of the ACI block of the final test plus CI robustness of the model
    finalist. The first ``stage_final`` run evaluated the ACI finalists over a span that
    still included the 2024-10..12 warm-up (default argument bound at definition: a
    bug, found from infinite intervals in the production calibrator's warm-up); the
    finalists were already fixed in ``selected.json`` and nothing was re-selected."""
    sel = json.loads((OUT / "selected.json").read_text())
    assert finalists == sel["finalists"] and acis == sel["aci"], "finalists changed"
    ref_chain = {p.id: chain_preds(run_reference(p, "final"), p) for p in plants}
    cals = aci_calibrators()
    out: dict[str, Any] = {"aci": {}, "model_levels": {}, "aci_levels": [0.95]}
    lvl_aci = 1 - 0.05 / max(len(acis), 1)
    out["aci_levels"].append(lvl_aci)
    for vid in acis:
        out["aci"][vid] = {}
        for p in plants:
            cal_ref = calibrate(ref_chain[p.id])
            var = conformalize(ref_chain[p.id], cals[vid][1]())
            out["aci"][vid][p.id] = {
                str(lv): aci_metrics(cal_ref, var, level=lv, start=TEST_START)
                for lv in out["aci_levels"]
            }
    for vid in finalists:
        out["model_levels"][vid] = {}
        for p in plants:
            raw = pd.read_parquet(PREDS / f"final_{vid}_raw_{p.id}.parquet")
            rows, _ = load_rows(p.id, "final")
            out["model_levels"][vid][p.id] = {
                str(lv): final_model_eval(
                    p,
                    ref_chain[p.id],
                    chain_preds(raw, p),
                    rows,
                    start=TEST_START,
                    level=lv,
                )["gain_rmse"]
                for lv in (0.95, 0.975, 0.99)
            }
    out["run_at"] = pd.Timestamp.now("UTC").isoformat()
    FINAL_POST_JSON.write_text(json.dumps(out, indent=1, default=float))
    log_record(
        {"wave": "final_post", "id": "final_post", "family": "final", "payload": out}
    )


def read_log() -> list[dict[str, Any]]:
    return [json.loads(line) for line in LOG.read_text().splitlines()]


def last_by_id(
    recs: list[dict[str, Any]], wave_prefix: str | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in recs:
        if (
            "id" in r
            and "family" in r
            and r["family"] != "final"
            and r["id"] != "newplant"
        ):
            if wave_prefix is None or r["wave"].startswith(wave_prefix):
                out[r["id"]] = r
    return out


def stage_select() -> dict[str, Any]:
    """Finalists from the validation log, by the rules of ``stage_declare`` (written to
    ``selected.json`` before the final test runs)."""
    latest = last_by_id(read_log())
    models = [r for r in latest.values() if r["family"] != "aci" and r.get("eligible")]
    best_by_family: dict[str, dict[str, Any]] = {}
    for r in sorted(models, key=lambda r: -r["vs_ref_chain"]["pooled_rmse_gain"]):
        best_by_family.setdefault(r["family"], r)
    finalists = sorted(
        best_by_family.values(), key=lambda r: -r["vs_ref_chain"]["pooled_rmse_gain"]
    )[:2]
    acis = [
        r
        for r in latest.values()
        if r["family"] == "aci"
        and r["win"]
        and all(np.isfinite(m["is_var"]) for m in r["metrics"].values())
    ]
    acis.sort(key=lambda r: np.mean([m["mad_var"] for m in r["metrics"].values()]))
    best_aci: dict[str, dict[str, Any]] = {}
    for r in acis:
        best_aci.setdefault(r["id"].split(":")[1].split("_")[0], r)
    chosen_aci = sorted(
        best_aci.values(),
        key=lambda r: np.mean([m["mad_var"] for m in r["metrics"].values()]),
    )[:2]
    sel = {
        "finalists": [r["id"] for r in finalists],
        "aci": [r["id"].split(":")[1] for r in chosen_aci],
        "eligible_models": [r["id"] for r in models],
        "selected_at": pd.Timestamp.now("UTC").isoformat(),
    }
    (OUT / "selected.json").write_text(json.dumps(sel, indent=1))
    return sel


LOG_MD = Path("docs/results/sota_tournament_b_log.md")


def stage_log() -> None:
    """Render every logged record (winners and losers) to ``LOG_MD``."""
    recs = read_log()
    models = [r for r in recs if "vs_ref_chain" in r]
    acis = [r for r in recs if r.get("family") == "aci"]
    decl = next(r for r in recs if r["wave"] == "declare")
    lines = [
        "# Log de validação do torneio B: todas as variantes",
        "",
        f"Gerado por `scripts/experiments/sota_b.py --stage log` a partir de `{LOG}` "
        f"({len(recs)} registros: {len(models)} de modelos, {len(acis)} de calibração, "
        "nenhum omitido; um id repetido é uma reexecução idêntica). Validação: dias de "
        "emissão 2024-06-01..2024-12-29, walk-forward igual ao de produção. Todo "
        "candidato passa pela MESMA correção de viés (hora, k=14, beta=0,5) e pelo "
        "mesmo calibrador conformal da produção; `vs prod` compara com a cadeia de "
        "produção (LightGBM regularizado + viés), ganhos relativos, IC 99 % em blocos "
        "de 7 dias, `elegível` = regra do protocolo.",
        "",
        "## Protocolo declarado antes de rodar qualquer candidato",
        "",
    ]
    lines += [f"- **{k}**: {v}" for k, v in decl["protocol"].items()]
    lines += [
        "",
        "## Candidatos 1, 2 e 4 (e mistura): modelos de q10/q50/q90",
        "",
        "RMSE e pinball (MW) são da cadeia (com viés). `topo 10 %` = RMSE do q50 nas "
        "horas com vento previsto médio no decil superior (candidato v produção), "
        "Cacimbas / Malhadinha.",
        "",
        "| onda | id | família | descrição | RMSE caci / malh | pinball caci / malh | "
        "ganho RMSE agregado [IC 99 %] | ganho pinball | por usina (RMSE) | "
        "topo 10 % (cand v prod) | elegível | s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in models:
        mc, v = r["metrics_chain"], r["vs_ref_chain"]
        hw = " / ".join(
            f"{r['hi_wind_rmse'][p]['var']:.2f} v {r['hi_wind_rmse'][p]['ref']:.2f}"
            for p in PLANT_IDS
        )
        lo, hi = (pct(x) for x in v["pooled_rmse_ci"])
        lines.append(
            f"| {r['wave']} | {r['id']} | {r['family']} | {r['desc'][:80]} | "
            f"{mc['cacimbas']['rmse']:.3f} / {mc['malhadinha']['rmse']:.3f} | "
            f"{mc['cacimbas']['pinball']:.3f} / {mc['malhadinha']['pinball']:.3f} | "
            f"{pct(v['pooled_rmse_gain'])} % [{lo}, {hi}] | "
            f"{pct(v['pooled_pinball_gain'])} % | "
            f"{' / '.join(pct(v['rmse_gain_rel'][p], 1) for p in PLANT_IDS)} | {hw} | "
            f"{'sim' if r['eligible'] else 'não'} | "
            f"{max(r['seconds'].values()):.0f} |"
        )
    lines += [
        "",
        "Sem o viés (modelo cru contra o modelo cru de produção), mesmos candidatos:",
        "",
        "| id | ganho RMSE agregado [IC 99 %] | ganho pinball | por usina (RMSE) |",
        "|---|---|---|---|",
    ]
    for r in models:
        v = r["vs_ref_raw"]
        lo, hi = (pct(x) for x in v["pooled_rmse_ci"])
        lines.append(
            f"| {r['id']} | {pct(v['pooled_rmse_gain'])} % [{lo}, {hi}] | "
            f"{pct(v['pooled_pinball_gain'])} % | "
            f"{' / '.join(pct(v['rmse_gain_rel'][p], 1) for p in PLANT_IDS)} |"
        )
    lines += [
        "",
        "## Candidato 3: calibradores online sobre a cadeia de produção (q50 intacto)",
        "",
        "MAD = média de |cobertura móvel de 30 dias − 0,80| (janelas inteiramente no "
        "período avaliado); IS = interval score do intervalo de 80 % (Winkler, MW); "
        "`IC IS` = IC 95 % da variação relativa do IS (blocos de 7 dias); "
        "`ganho MAD` = MAD(prod) − MAD(cand) com IC 95 % (bloco móvel de 30 dias); "
        "`inf` = o calibrador emitiu intervalo ilimitado (alfa de ACI ≤ 0).",
        "",
        "| id | descrição | usina | MAD cand / prod (pp) | ganho MAD [IC 95 %] (pp) | "
        "cobertura | IS cand (var.) | IC IS | vitória |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in acis:
        for p in PLANT_IDS:
            m = r["metrics"][p]
            g = m["mad_gain"]
            lines.append(
                f"| {r['id'].split(':')[1]} | {r['desc'][:70]} | {p} | "
                f"{100 * m['mad_var']:.2f} / {100 * m['mad_ref']:.2f} | "
                f"{100 * g[0]:+.2f} [{100 * g[1]:+.2f}, {100 * g[2]:+.2f}] | "
                f"{m['cover_var']:.3f} | {m['is_var']:.2f} "
                f"({100 * m['is_rel_change']:+.2f} %) | "
                f"[{100 * m['is_rel_ci'][0]:+.2f}, {100 * m['is_rel_ci'][1]:+.2f}] | "
                f"{'sim' if r['win'] else 'não'} |"
            )
    notes = [r for r in recs if r["wave"] == "note"]
    if notes:
        lines += ["", "## Notas (esclarecimentos datados, depois do protocolo)", ""]
        lines += [f"- {r['logged_at'][:19]}Z: {r['text']}" for r in notes]
    finals = [r for r in recs if r["wave"] in ("final", "final_post")]
    if finals:
        lines += [
            "",
            "## Teste final",
            "",
            "Registrado em `docs/results/sota_tournament_b_final.json` e "
            "`docs/results/sota_tournament_b_final_post.json` (correção do bloco de ACI); "
            "resumo e tabelas em `docs/results/sota_tournament_b.md`.",
        ]
    new = [r for r in recs if r["wave"] == "newplant"]
    if new:
        lines += ["", "## Estudo de usina nova (último registro)", ""]
        lines += [
            "Ver `docs/results/sota_tournament_b.md`; o bruto está em `"
            f"{LOG}` (registro `newplant`).",
        ]
    LOG_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {LOG_MD} ({len(recs)} records)")


REPORT_MD = Path("docs/results/sota_tournament_b.md")


def _f(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _g(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f}".replace(".", ",")


def report_text() -> str:
    recs = read_log()
    latest = last_by_id(recs)
    final = json.loads(FINAL_JSON.read_text())
    post = json.loads(FINAL_POST_JSON.read_text())
    sel = json.loads((OUT / "selected.json").read_text())
    newp = [r for r in recs if r["wave"] == "newplant"][-1]["result"]
    fid = sel["finalists"][0]
    md: list[str] = []

    # ---------------- validation table ---------------- #
    md += [
        "## 2. Validação de 2024: todos os candidatos de modelo",
        "",
        "Cadeia de produção = LightGBM regularizado + viés (hora, 14 d, 0,5): RMSE "
        f"{_f(latest[fid]['hi_wind_rmse']['cacimbas']['ref'] * 0 + load_ref_rmse('cacimbas'))} / "
        f"{_f(load_ref_rmse('malhadinha'))} MW (Cacimbas / Malhadinha). Ganhos relativos "
        "agregados, IC 99 % por blocos de 7 dias; `topo 10 %` = RMSE do q50 nas horas com "
        "vento previsto médio no decil superior (candidato v produção, Cacimbas / "
        "Malhadinha). Linhas completas, também sem o viés: "
        "`docs/results/sota_tournament_b_log.md`.",
        "",
        "| id | descrição | RMSE caci / malh | ganho RMSE [IC 99 %] | ganho pinball | por usina | topo 10 % | elegível |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in latest.values():
        if "vs_ref_chain" not in r:
            continue
        mc, v = r["metrics_chain"], r["vs_ref_chain"]
        hw = " / ".join(
            f"{r['hi_wind_rmse'][p]['var']:.2f} v {r['hi_wind_rmse'][p]['ref']:.2f}"
            for p in PLANT_IDS
        )
        lo, hi = (pct(x) for x in v["pooled_rmse_ci"])
        md.append(
            f"| {r['id']} | {r['desc'][:70]} | {_f(mc['cacimbas']['rmse'])} / "
            f"{_f(mc['malhadinha']['rmse'])} | {pct(v['pooled_rmse_gain'])} % [{lo}; {hi}] | "
            f"{pct(v['pooled_pinball_gain'])} % | "
            f"{' / '.join(pct(v['rmse_gain_rel'][p], 1) for p in PLANT_IDS)} | {hw} | "
            f"{'**sim**' if r['eligible'] else 'não'} |"
        )
    md += [
        "",
        "### Candidato 3: calibradores online (validação)",
        "",
        "Sobre os mesmos quantis da produção (o q50 não muda). MAD = média de "
        "|cobertura móvel de 30 dias − 0,80|, em pontos percentuais; IS = interval score "
        "(Winkler) do intervalo de 80 %, variação relativa sobre a produção (ACI γ=0,005, "
        "60 escores por hora). `inf`: o calibrador emitiu intervalos ilimitados.",
        "",
        "| calibrador | MAD caci (prod 2,08) | MAD malh (prod 3,54) | cobertura caci / malh | IS caci / malh | vitória (regra) |",
        "|---|---|---|---|---|---|",
    ]
    for r in latest.values():
        if r.get("family") != "aci" or r["wave"] != "w3_aci":
            continue
        m = r["metrics"]
        isv = " / ".join(
            "inf"
            if not np.isfinite(m[p]["is_var"])
            else f"{m[p]['is_rel_change'] * 100:+.2f} %"
            for p in PLANT_IDS
        )
        md.append(
            f"| {r['id'].split(':')[1]} | {100 * m['cacimbas']['mad_var']:.2f} | "
            f"{100 * m['malhadinha']['mad_var']:.2f} | "
            f"{m['cacimbas']['cover_var']:.3f} / {m['malhadinha']['cover_var']:.3f} | {isv} | "
            f"{'sim' if r['win'] else 'não'} |"
        )

    # ---------------- final ---------------- #
    md += [
        "",
        "## 3. Teste final do finalista de modelo",
        "",
        f"Finalista: `{fid}` (a mistura 50 % LightGBM de produção + 50 % EMOS/NGR "
        "normal censurada, forma d, curva de potência isotônica por NWP). Teste "
        "2025-01-01..2026-10-12, 647 dias, 15.438 horas por usina. Um finalista, "
        "então Bonferroni com m=1 (IC 95 %); a tabela de robustez abaixo dá 97,5 % "
        "(m=2) e 99 %. A referência reproduz a produção: q50 idêntico (diferença "
        "máxima 0) e RMSE 18,007 / 5,014.",
        "",
        "| | Cacimbas produção | Cacimbas mistura | Malhadinha produção | Malhadinha mistura |",
        "|---|---|---|---|---|",
    ]
    c, m_ = final["models"][fid]["cacimbas"], final["models"][fid]["malhadinha"]

    def row(name: str, key: str, d: int = 3) -> str:
        return (
            f"| {name} | {_f(c['variants']['ref'][key], d)} | {_f(c['variants']['var'][key], d)} "
            f"| {_f(m_['variants']['ref'][key], d)} | {_f(m_['variants']['var'][key], d)} |"
        )

    md += [
        row("RMSE q50 (MW)", "rmse"),
        row("skill vs persistência", "skill"),
        row("pinball bruto médio", "pinball"),
        row("CRPS (MW)", "crps_mw"),
        row("cobertura 80 % calibrada", "cover"),
        row("cobertura 80 % bruta", "cover_raw"),
        row("largura do intervalo (MW)", "width_mw", 2),
        row("interval score (MW)", "interval_score", 2),
    ]
    gc, gm = c["gain_rmse"], m_["gain_rmse"]
    pc_, pm = c["gain_pinball"], m_["gain_pinball"]
    md += [
        f"| ganho de RMSE, IC 95 % (MW) | | {_g(gc[0], 3)} ({_g(gc[1], 3)}; {_g(gc[2], 3)}), "
        f"{_g(c['gain_rmse_rel'][0], 1)} % | | {_g(gm[0], 3)} ({_g(gm[1], 3)}; {_g(gm[2], 3)}), "
        f"{_g(m_['gain_rmse_rel'][0], 1)} % |",
        f"| ganho de pinball, IC 95 % | | {_g(pc_[0], 3)} ({_g(pc_[1], 3)}; {_g(pc_[2], 3)}) | "
        f"| {_g(pm[0], 3)} ({_g(pm[1], 3)}; {_g(pm[2], 3)}) |",
        f"| ganho de RMSE 2025 / 2026 (MW) | | {_g(c['gain_rmse_by_year']['2025'], 3)} / "
        f"{_g(c['gain_rmse_by_year']['2026'], 3)} | | {_g(m_['gain_rmse_by_year']['2025'], 3)} / "
        f"{_g(m_['gain_rmse_by_year']['2026'], 3)} |",
        f"| decil superior de vento previsto: RMSE (MW), n | {_f(c['hi_wind']['rmse_ref'])} | "
        f"{_f(c['hi_wind']['rmse_var'])} (n={c['hi_wind']['n']}) | {_f(m_['hi_wind']['rmse_ref'])} | "
        f"{_f(m_['hi_wind']['rmse_var'])} (n={m_['hi_wind']['n']}) |",
        f"| decil superior: ganho de RMSE, IC 95 % (MW) | | {_g(c['hi_wind']['gain'][0], 3)} "
        f"({_g(c['hi_wind']['gain'][1], 3)}; {_g(c['hi_wind']['gain'][2], 3)}) | | "
        f"{_g(m_['hi_wind']['gain'][0], 3)} ({_g(m_['hi_wind']['gain'][1], 3)}; "
        f"{_g(m_['hi_wind']['gain'][2], 3)}) |",
        "",
        "Critério por usina: "
        + "; ".join(
            f"{p}: RMSE IC>0 {'sim' if r['checks']['rmse_gain_ci_gt0'] else 'não'}, "
            f"pinball não pior {'sim' if r['checks']['pinball_not_worse'] else 'não'}, "
            f"cobertura em (0,75; 0,85) {'sim' if r['checks']['cover_in_range'] else 'não'}"
            for p, r in final["models"][fid].items()
        )
        + f". **Veredito: {'VENCE' if all(r['win'] for r in final['models'][fid].values()) else 'não vence'} nas duas usinas.**",
        "",
        "Robustez do IC do ganho de RMSE (MW): "
        + "; ".join(
            f"{p} "
            + ", ".join(
                f"{int(float(lv) * 1000) / 10:g} %: ({_g(g[1], 3)}; {_g(g[2], 3)})"
                for lv, g in post["model_levels"][fid][p].items()
            )
            for p in PLANT_IDS
        )
        + ".",
        "",
        "### Candidato 3 no teste final (critério próprio)",
        "",
        "Finalistas de calibração (escolhidos na validação, `selected.json`): "
        + ", ".join(f"`{a}`" for a in sel["aci"])
        + f". IC a {post['aci_levels'][1] * 100:g} % (m=2). MAD sobre as janelas móveis de "
        "30 dias de 2025-01-30 a 2026-10-12 (618 janelas por usina).",
        "",
        "| calibrador | usina | MAD cand / prod (pp) | ganho MAD [IC] (pp) | cobertura cand / prod | largura cand / prod (MW) | variação do IS [IC] | vitória |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for vid, pl in post["aci"].items():
        for p, lv in pl.items():
            m = lv[str(post["aci_levels"][1])]
            g = m["mad_gain"]
            ok = m["mad_var"] < m["mad_ref"] and m["is_rel_ci"][0] <= 0
            md.append(
                f"| {vid} | {p} | {100 * m['mad_var']:.2f} / {100 * m['mad_ref']:.2f} | "
                f"{100 * g[0]:+.2f} [{100 * g[1]:+.2f}; {100 * g[2]:+.2f}] | "
                f"{m['cover_var']:.3f} / {m['cover_ref']:.3f} | "
                f"{m['width_var']:.2f} / {m['width_ref']:.2f} | "
                f"{100 * m['is_rel_change']:+.2f} % [{100 * m['is_rel_ci'][0]:+.2f}; {100 * m['is_rel_ci'][1]:+.2f}] | "
                f"{'sim' if ok else 'não'} |"
            )

    # ---------------- new plant ---------------- #
    md += [
        "",
        "## 4. Usina nova: pouco histórico próprio + o histórico completo da outra",
        "",
        "Desenho: a usina-alvo mantém só os últimos N meses de histórico próprio (N=3 e 6; "
        "alvos até D-1 23:00 do refit mensal) e a outra usina entra com todo o histórico até "
        "o mesmo corte; mesma receita de produção (4 folhas, parada antecipada, viés 14 d). "
        "Variantes: `tonly` (só os N meses da usina-alvo), `pool_pf` (agrupado com "
        "capacidade, lat, lon e id), `pool_nopf` (agrupado sem features da usina), "
        "`pool_pf_w3` (linhas da alvo triplicadas) e `zeroshot` (só a outra usina, "
        "sem dado próprio). `full_history` = a produção com todo o histórico da alvo "
        "(referência do que se tem depois de 2,5 anos). Janela avaliada: a partir do "
        "primeiro mês com N meses completos (2024-07 para N=3, 2024-10 para N=6) até "
        "2026-10-12, e o recorte só de 2024. **Estudo descritivo, nada foi ajustado nele, "
        "mas o período avaliado inclui 2025-26.** RMSE da cadeia com viés (MW); ganho sobre "
        "`tonly` com IC 95 % em blocos de 7 dias.",
        "",
        "| usina | N | variante | RMSE todo o período | ganho vs tonly [IC 95 %] | RMSE só 2024 | ganho 2024 [IC 95 %] | skill |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in PLANT_IDS:
        for n in NEW_N:
            blk = newp[f"{p}_N{n}"]
            for v in (
                "tonly",
                "pool_pf",
                "pool_nopf",
                "pool_pf_w3",
                "zeroshot",
                "full_history",
            ):
                a, b = blk[v]["all"], blk[v].get("2024")

                def cell(e: dict[str, Any] | None) -> str:
                    if e is None or "vs_tonly" not in e:
                        return "—"
                    g = e["vs_tonly"]
                    return (
                        f"{100 * g['rmse_gain']:+.1f} % [{100 * g['rmse_gain_ci'][0]:+.1f}; "
                        f"{100 * g['rmse_gain_ci'][1]:+.1f}]"
                    )

                md.append(
                    f"| {p} | {n} | {v} | {_f(a['rmse'])} | {cell(a)} | "
                    f"{_f(b['rmse']) if b else '—'} | {cell(b)} | {_f(a['skill'])} |"
                )
    return "\n".join(md)


HEADER_MD = """# Torneio B: pós-processamento estatístico, calibração adaptativa e modelos hierárquicos contra o D+1 de produção das eólicas

Data: 2026-10-14. Usinas: Cacimbas (86,1 MW) e Malhadinha (23,1 MW), CE.
Script: `scripts/experiments/sota_b.py` (testes: `tests/experiments/test_sota_b.py`). Log de todas as variantes: `docs/results/sota_tournament_b_log.md` (bruto em `data/processed/sota_b/log.jsonl`). Teste final: `docs/results/sota_tournament_b_final.json` e correção do bloco de ACI em `docs/results/sota_tournament_b_final_post.json`.

## Resumo

Referência: produção atual (LightGBM regularizado de 4 folhas com parada antecipada, correção de viés por hora de 14 dias x 0,5, calibrador conformal ACI), reproduzida dentro do script com **diferença máxima de q50 igual a 0** contra o log (validação e teste final, as duas usinas, os três quantis).

| candidato | resultado | veredito |
|---|---|---|
| 1. EMOS/NGR (normal censurada ou truncada, curva de potência isotônica por NWP) | Sozinho perde na validação (melhor forma: −0,58 % [−3,47; +1,67]); sem harmônicas da hora perde 5 a 6 %. **Misturado 50/50 (por quantil) ao LightGBM de produção vence**: validação +1,28 % [+0,14; +2,36], teste final ganho de RMSE do q50 de **+0,204 MW em Cacimbas (+1,1 %, IC 95 % +0,128 a +0,284)** e **+0,063 MW em Malhadinha (+1,3 %, +0,036 a +0,091)**, pinball não pior, cobertura 0,804 / 0,806 | **VENCE a regra declarada** (a mistura, não o EMOS isolado); ganho pequeno, ver ressalvas |
| 2. Híbrido curva de potência + LightGBM no resíduo | Melhor variante +0,20 % [−1,31; +1,55] na validação; as físicas pioram 0,2 a 5 %. No decil superior de vento previsto fica pior que a produção (24,92 contra 24,40 MW em Cacimbas), então a hipótese de robustez em vento extremo não se sustenta | **PERDE** (não foi ao teste) |
| 3. Calibração adaptativa (ACI γ, AgACI, conformal PID) | A produção já é ACI γ=0,005. Na validação 4 de 14 variantes passam a regra; no teste final os dois finalistas (`aci_g0.02`, `pid_p0.05`) reduzem o desvio da cobertura móvel em 0,25 a 0,9 pp, mas o IC desse ganho inclui o zero, o interval score piora 0,6 a 0,8 % com significância em Cacimbas (e em Malhadinha para o PID) e o PID cai para cobertura 0,794 / 0,789 | **PERDE** (empate prático com a produção) |
| 4. Modelo agrupado das duas usinas | Validação: −0,16 % [−1,11; +0,87], empate; features da usina (capacidade, id, posição) não mudam nada. **Usina nova**: com 3 meses próprios + o histórico da outra, Malhadinha vai de 5,160 para 4,932 MW (+4,4 % [+2,1; +7,3]), igual ao modelo com histórico completo (4,946); Cacimbas de 19,040 para 18,612 (+2,2 % [+0,4; +4,0]) | **PERDE como substituto da produção; útil para onboarding de usina com pouco dado** |

Ressalvas que importam (detalhe nas seções 5 e 7): o ganho da mistura em Cacimbas está todo em 2025 (+0,350 MW; 2026: −0,010 MW), padrão igual ao da promoção anterior; o teste 2025-26 já foi consultado uma vez; o ganho de 1 % é do tamanho do ruído de seleção da validação de 2024 (mas se manteve no teste e sobrevive a Bonferroni m=2 e ao IC 99 %).

## 1. Protocolo

Herdado de `scripts/experiments/advanced_d1.py` e declarado no log (`declare`) antes de rodar qualquer candidato.

- **Seleção** só nos alvos de validação 2024-03-06..2024-12-31, walk-forward idêntico ao de produção (refit mensal; treino só com alvos até D-1 23:00 do primeiro dia do mês; janela expansiva desde 2024-03-01). Avaliados os dias de emissão 2024-06-01..2024-12-29 (abril e maio aquecem o calibrador). Nenhum dado de 2025 em diante é lido antes do estágio `final`.
- **Cadeia comum**: todo candidato que substitui o modelo-base passa pela MESMA correção de viés (`recent_bias_correct`, hora, k=14, beta=0,5) e pelo MESMO calibrador conformal (`mondrian_median_aci`). A comparação é cadeia contra cadeia. Sem o viés (modelo cru contra modelo cru) os resultados também estão no log.
- **Elegível** (regra de `advanced_d1`): ganho de RMSE > 0 nas duas usinas, IC 99 % do ganho agregado (blocos de 7 dias, 1000 sorteios) inteiro > 0 e pinball agregado não pior.
- **Finalistas**: no máximo 2 candidatos de modelo elegíveis (ACI à parte, critério próprio), Bonferroni 1−0,05/m no IC final. **Vitória por usina**: IC do ganho de RMSE do q50 > 0, pinball bruto não pior (limite superior do IC ≥ 0), cobertura calibrada em (0,75; 0,85).
- **Critério do ACI**: média de |cobertura móvel de 30 dias − 0,80| menor nas duas usinas e interval score (Winkler, 80 %) sem piora significativa (IC 95 % em blocos de 7 dias da variação relativa).
- **Teste final**: 2025-01-01..2026-10-12 (647 dias, 15.438 horas por usina), refit mensal desde 2024-10, calibrador de produção, bootstrap pareado em blocos de dias (2000 sorteios, semente 0).

Desvios e esclarecimentos (todos também no log):

1. **O EMOS é ajustado no espaço da potência, não do vento.** Não existe vento observado no sítio (o ONS publica só geração), então "calibrar o vento antes de converter" não é identificável. Cada NWP é convertido por uma curva de potência isotônica (validação cruzada em 5 blocos de tempo no treino, para a segunda etapa não ver uma curva ajustada em amostra) e o NGR (média linear dos três valores convertidos; variância = exp(a + harmônicas) + exp(d)·spread²) é ajustado por CRPS mínimo em forma fechada, verificada contra integração numérica nos testes. Formas: a (média dos 3), b (um peso por NWP), c (b + harmônicas da hora na média e na variância), d (c + média x harmônicas).
2. **Um finalista por família** (regra embutida em `stage_select` depois de ver que as quatro misturas eram elegíveis e antes de rodar o teste; só foi registrada como nota no log depois dele): com uma única família elegível não teve efeito, e só uma mistura foi ao teste.
3. **Bug no bloco de ACI do teste final, corrigido sem reselecionar.** A primeira execução do estágio `final` avaliou os dois finalistas de calibração sobre um período que ainda incluía o aquecimento (2024-10..12; o `start` era argumento padrão avaliado na definição). Percebi pelos intervalos ilimitados no aquecimento da própria produção (interval score infinito). Os finalistas já estavam gravados em `selected.json`; só a avaliação foi refeita (`--stage final_post`) com o período certo, e o bloco de modelo (que usa `start` explícito) não foi afetado. O bloco `aci` de `sota_tournament_b_final.json` é inválido; vale `sota_tournament_b_final_post.json`.
4. Os NWP são lidos só dos parquets em cache (`cache_only_nwp`), sem rede: o carregador padrão rebaixa o ano corrente e a API limita o ritmo.

"""

FOOTER_MD = """
## 5. Vereditos por candidato

**1. EMOS/NGR.** Sozinho não bate a produção: um modelo de 14 parâmetros com harmônicas da hora (forma d, normal censurada) fica a −0,58 % [−3,47; +1,67] do LightGBM com 30 features, e sem as harmônicas fica 5 a 6 % pior (o vento previsto isolado não carrega o ciclo diurno do erro). A normal censurada em [0, 1] é melhor que a truncada em 0 nas formas a e b e empata na c; a curva cúbica genérica piora a forma b de −5,7 % para −10,2 % em relação à isotônica. O valor do EMOS está em ser um modelo de outra família: a média por quantil com o LightGBM (pesos 0,25 e 0,5, formas c e d) dá +0,94 % a +1,28 % na validação (4 de 4 misturas elegíveis) e se confirma no teste. O que a mistura traz: o decil superior de vento melhora mais que o resto em Cacimbas (+0,537 MW [+0,222; +0,862] contra +0,204 geral) e fica neutro em Malhadinha (+0,067 [−0,037; +0,172]). **Veredito: vence pela regra, com ganho de 1 a 1,3 %.** Ressalvas: (a) em 2026 o ganho de Cacimbas é −0,010 MW (o de Malhadinha se mantém: +0,055); (b) o pinball de Malhadinha melhora só +0,004 [−0,003; +0,012], ou seja, empata; (c) o ganho de RMSE sobrevive a Bonferroni m=2 e a IC 99 % (tabela da seção 3), mas o período de teste é o mesmo que a promoção anterior já consultou.

**2. Híbrido físico + ML.** Perde. A curva de potência como feature (`hyb_iso_feat`, `hyb_phys_feat`) é neutra (−0,56 %, −0,15 %), como offset do resíduo com a curva também como feature (`hyb_iso_off_feat`) dá +0,20 % [−1,31; +1,55] (não elegível) e as curvas físicas como offset pioram 3,5 a 5,3 %. A hipótese de robustez em vento fora da distribuição não se sustenta: no decil superior de vento previsto todas as variantes ficam piores que a produção em Cacimbas (24,54 a 25,16 contra 24,40 MW; a melhor é `hyb_phys_feat`) e 5 de 6 em Malhadinha (5,95 a 6,03 contra 5,90 MW; `hyb_phys_feat` dá 5,86, dentro do ruído). O LightGBM já aprende a curva de potência; um offset isotônico só adiciona a variância de ajustá-la.

**3. ACI e variantes.** Perde (empate prático). A produção já é ACI com γ=0,005; na validação o desvio absoluto médio da cobertura móvel de 30 dias é 2,08 pp (Cacimbas) e 3,54 pp (Malhadinha) e γ=0,02 o reduz para 1,62 e 2,55 (também `aci_g0.01`, `pid_p0.02`, `pid_p0.05` passam a regra). γ=0,05 reduz mais (1,29 / 2,39) mas emite intervalos ilimitados (alfa de ACI ≤ 0 no calibrador de produção), então é inutilizável sem uma trava. O AgACI (EWA no lugar do BOA) não melhora: converge para especialistas largos (cobertura 0,824 / 0,830, MAD 2,58 / 3,80). No teste final, `aci_g0.02`: MAD de 3,73 para 3,38 pp (Cacimbas) e de 4,95 para 4,05 (Malhadinha), mas o IC do ganho inclui o zero em Cacimbas (−0,14 a +0,72) e raspa o zero em Malhadinha (−0,00 a +1,59, IC 97,5 %), e o interval score piora +0,60 % [+0,23; +0,98] em Cacimbas. O PID piora o interval score nas duas usinas (+0,74 % e +0,82 %, significativos) e tira a cobertura de 0,804 para 0,794 / 0,789. A cobertura móvel da produção em 2025-26 oscila mais que na validação (MAD 3,7 e 5,0 pp), mas nenhuma das variantes testadas resolve isso de forma que o IC separe do zero.

**4. Modelo agrupado.** Perde como substituto: −0,16 % [−1,11; +0,87] na validação (+0,5 em Cacimbas, −0,9 em Malhadinha), e as features da usina (capacidade, lat, lon, id) não mudam nada (−0,23 sem elas). Para usina nova a conclusão é outra (seção 4): com 3 meses próprios o agrupado ganha +2,2 % (Cacimbas) e +4,4 % (Malhadinha) sobre o modelo só da usina, e em Malhadinha iguala o modelo com todo o histórico; com 6 meses o ganho em Cacimbas some (+0,5 % [−1,2; +2,3]) e em Malhadinha fica (+4,2 %). Sem nenhum dado próprio (`zeroshot`) o resultado é igual ao de ter 3 a 6 meses em Cacimbas (−0,7 a +1,1 %) e pior em Malhadinha em 2024 (−5 %). Triplicar as linhas da alvo não ajuda. Limites: são duas usinas irmãs a ~10 km, no mesmo complexo e regime de vento; a transferência entre sítios de climas diferentes não foi testada; e a "escala" (máximo móvel de 365 dias) de uma usina realmente nova teria de vir da capacidade instalada.

## 6. Plano de promoção do vencedor (mistura 50/50 LightGBM de produção + EMOS/NGR forma d)

Nada abaixo foi implementado (fora do escopo; `src/`, `scripts/` fora de `experiments/`, `.github/` e `data/operational/` intactos). Decisão de promover é do Tier 1: o ganho é +0,2 MW sobre 18,0 MW em Cacimbas e +0,06 MW sobre 5,0 MW em Malhadinha.

- **Arquivos**:
  - `src/models/emos.py` (novo): `EmosQuantileModel` com `fit(frame)`, `predict(frame)`, `save`/`load` no mesmo padrão gzip-JSON de `D1QuantileModel`. Portar de `sota_b.py` as peças `Emos`, `emos_design`, `oof_curve`, `crps_censored_normal`; a curva isotônica vira os nós (`X_thresholds_`, `y_thresholds_`).
  - `src/models/d1.py`: `blend_quantiles(a, b, w)` (média por quantil, ordenada, cortada em [0, capacidade]).
  - `scripts/plants_d1.py`: `recipe(plant)` ganha `{"blend": {"model": "emos_cn_d_iso", "w": 0.5}}` para `tech == "eol"`; `fit_plant_model` ajusta os dois; `plant_walk_forward` devolve os quantis crus **já misturados** (a correção de viés e o calibrador vêm depois, como no teste); `refit` grava o artefato extra e `meta["blend"]`.
  - `scripts/forecast_plants.py`: carrega o artefato do EMOS, mistura os quantis crus do LightGBM e do EMOS e só então chama `apply_bias`.
  - `data/operational/plants/raw_q50_<id>.parquet` (histórico de mediana não corrigida que alimenta o viés): **tem de ser regerado com a mediana misturada** a partir do walk-forward novo, senão a correção de viés compara o realizado com um q50 de outro modelo. O mesmo vale para `calib_seed_<id>.parquet` e `backtest.json`.
  - Testes: `tests/models/test_emos.py` (novo) e extensão de `tests/scripts/test_plants_d1_wind.py`.
- **Artefato**: `data/operational/models/plants/<id>_emos.json.gz` (+ cópia por sha em `archive/`), medido em ~10 KB por usina (88 + 122 + 78 nós de curva em Cacimbas e 75 + 115 + 72 em Malhadinha, mais o vetor de parâmetros). Meta: `trained_through`, forma, distribuição, sha256, nomes das colunas usadas (`nwp_wind_speed_100m`, `nwp_ifs_...`, `nwp_icon_...` do sítio e a hora).
- **Fallback**: se o artefato do EMOS não existir ou qualquer um dos três ventos vier ausente/NaN no dia, a emissão usa só o LightGBM (que é exatamente a produção atual), com WARNING e uma marca `model = lgb_only` no log; o gêmeo só-GFS (`<id>_gfs.json.gz`) continua só LightGBM. Remover o artefato `_emos` desfaz a promoção. Ponto fraco: no dia de fallback o `raw_q50` gravado é o do LightGBM, enquanto o histórico passa a ser da mistura (inconsistência de um dia na janela de viés de 14 dias, de efeito pequeno).
- **CPU no Actions** (medido aqui, um núcleo, treino de 22.343 linhas = refit de 2026-10): ajuste EMOS + predição 9,4 s em Cacimbas e 24,3 s em Malhadinha (LightGBM com parada antecipada: 3,0 e 3,4 s). Refit mensal: +34 s no total; emissão diária: +0,3 ms (3 interpolações e um quantil normal), irrelevante frente ao orçamento de ~5 min. **Risco real**: o walk-forward de 25 meses do backtest custa até ~14 min só do EMOS (25 x 33,7 s no tamanho de treino de hoje; os meses antigos são mais baratos) e hoje é recalculado como um todo; para caber no orçamento diário o cache do walk-forward tem de ser incremental por mês (só o mês novo é ajustado) ou o backtest passa a rodar mensalmente. O gradiente numérico do L-BFGS é o gargalo; gradiente analítico daria um fator 3 a 5, não feito. O estágio `final` deste torneio (2 usinas em paralelo, 25 refits cada, mais avaliações) levou 5 min 12 s de relógio.
- **Teste de skew**: não há fonte nova (o EMOS lê os mesmos três ventos de 100 m e a hora que já estão no quadro vivo), então o teste de rede `tests/data/test_train_serve_skew.py` não precisa ser estendido. Precisam existir, offline: (1) ida e volta `save`/`load` com quantis idênticos e sha; (2) entradas do EMOS no quadro vivo == quadro do backtest para um dia de emissão passado; (3) a mistura da emissão == a do walk-forward no replay de um dia; (4) alterar o realizado depois do corte não muda a emissão; (5) fallback com um vento NaN devolve exatamente a saída só-LightGBM e registra o WARNING.
- **Aceite**: `plants_d1.py --stage evaluate` deve reproduzir RMSE 17,802 / 4,951, skill 0,314 / 0,293, CRPS 7,908 / 2,205 e cobertura 0,804 / 0,806; manter por ~30 dias o `raw_q50` do LightGBM sozinho no log para comparar ao vivo (`score_realized`).

**Usina nova (não é promoção, é receita)**: para onboarding de uma usina com <6 meses, `plants_d1.py --plant <id>` poderia treinar o modelo agrupado (`pool_nopf`: mesma receita, linhas das duas usinas, sem features da usina) e trocar para o modelo só da usina quando houver ~6 meses próprios. Só vale entre usinas vizinhas; não validado entre climas diferentes.

## 7. Não verificado e limites

- A validação (7 meses do semestre ventoso) tem poder baixo: ±1 % é ruído (lição de `advanced_d1`). Foram comparados 20 modelos e 14 calibradores na validação; o IC 99 % e o teste final únicos para o finalista limitam o risco, mas o período 2025-26 foi consultado antes (promoção anterior) e aqui Bonferroni usa m=1 conforme o protocolo.
- Não se otimizou o EMOS (janela móvel, número de dobras da curva, distribuição gama, vento observado do ERA5 como pseudo-observação). Não se testou mistura com pesos além de 0,25 e 0,5 nem com outros modelos.
- AgACI usa EWA e não BOA; o PID é simplificado (tracker + integrador saturado por tanh, sem scorecaster aprendido).
- O estudo de usina nova cobre o período 2024-07..2026-10 (inclui o período de teste); é descritivo, nada foi ajustado nele.
- A reprodução com diferença 0 vale para o código e os caches de hoje; `scripts/operational_d1.py` está modificado por outra frente e é importado (`make_calibrator`, constantes); se mudar, rodar `--stage repro` antes de confiar.
"""


def stage_report() -> None:
    import re

    text = HEADER_MD + report_text() + "\n" + FOOTER_MD
    # decimal comma in prose and tables, leaving ids such as aci_g0.02 / w0.5 alone
    text = re.sub(r"(?<![A-Za-z_])(\d+)\.(\d+)", r"\1,\2", text)
    text = text.replace("15,438", "15.438").replace("22,343", "22.343")
    REPORT_MD.write_text(text)
    print(f"wrote {REPORT_MD}")


def load_ref_rmse(pid: str) -> float:
    p = next(x for x in load_plants(Path("config/plants.toml"), [pid]))
    c = scored(bias_chain(run_reference(p, "val"), p.capacity_mw))
    return float(np.sqrt(np.mean((c["y"] - c["q0.5"]) ** 2)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--wave", default="w1")
    parser.add_argument("--family", default="emos")
    parser.add_argument("--ids")
    parser.add_argument("--aci")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    plants = load_plants(Path("config/plants.toml"), list(PLANT_IDS))
    if args.stage == "data":
        stage_data(settings, plants)
    elif args.stage == "repro":
        print(json.dumps(check_reference(plants), indent=1))
    elif args.stage == "declare":
        stage_declare()
    elif args.stage == "final_post":
        sel = json.loads((OUT / "selected.json").read_text())
        stage_final_post(plants, sel["finalists"], sel["aci"])
    elif args.stage == "note":
        log_record({"wave": "note", "text": args.ids})
    elif args.stage == "report":
        stage_report()
    elif args.stage == "report_tables":
        Path(OUT / "report_tables.md").write_text(report_text())
        print(f"wrote {OUT / 'report_tables.md'}")
    elif args.stage == "log":
        stage_log()
    elif args.stage == "select":
        print(json.dumps(stage_select(), indent=1))
    elif args.stage in ("final", "final_dry"):
        stage_declare()
        pl = stage_final(
            plants,
            args.ids.split(",") if args.ids else [],
            args.aci.split(",") if args.aci else [],
            dry=args.stage == "final_dry",
        )
        print(
            json.dumps(
                {
                    k: v
                    for k, v in pl.items()
                    if k in ("finalists", "aci_finalists", "ci_level_models")
                }
            )
        )
    elif args.stage == "newplant":
        stage_declare()
        print(
            json.dumps(stage_newplant(plants, args.workers)["seconds"], indent=0)[:600]
        )
    elif args.stage == "aci":
        stage_declare()
        show_aci(stage_aci(plants, "val", args.ids.split(",") if args.ids else None))
    elif args.stage == "wave":
        stage_declare()
        ids = (
            args.ids.split(",")
            if args.ids
            else [x["id"] for x in variant_specs() if x["family"] == args.family]
        )
        show(evaluate_variants(ids, plants, args.workers, args.wave))
    return 0


if __name__ == "__main__":
    sys.exit(main())
