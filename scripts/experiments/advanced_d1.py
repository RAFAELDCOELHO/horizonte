#!/usr/bin/env python
"""State of the art for the per-plant D+1 with public data: select on 2024, test once.

Question: how far can the per-plant D+1 (LightGBM quantile q10/q50/q90 + conformal
calibration, GFS + ECMWF IFS + ICON at the plant) go with public data, without
overfitting the 2025-01..2026-10 period that earlier studies already looked at?

PROTOCOL (declared 2026-10-14, before any variant was run)
----------------------------------------------------------
Selection set ("validation"): targets 2024-03-06 .. 2024-12-31 only. Nothing dated
2025 or later is loaded in any stage but ``final`` (NWP caches are read for 2024
alone; the plant series is cut at 2024-12-31 23:00). Walk-forward exactly like
production (monthly refit, training = targets <= D-1 23:00 of the month's first issue
day, expanding window from 2024-03-01). Months 2024-04..2024-12 are predicted; the
months 2024-04 and 2024-05 (<= 2 months of training) are warm-up for the conformal
calibrator and are NOT used for selection. Selection metrics: issue days
2024-06-01..2024-12-29 (7 months, ~210 days per plant), raw q50 RMSE and mean raw
pinball (q10/q50/q90). Caveat: 7 months from the windy second half of the year; the
low-wind season (Feb-May) is barely represented. When a choice is not clearly
supported, the more conservative option (fewer features, smaller model) is taken.

Candidate list (all logged, winners and losers, in
``data/processed/advanced_d1/validation_log.jsonl`` -> ``docs/results/advanced_d1.md``):
1 spatial neighbourhood (3x3 NWP cells, 0.25 deg step); 2 physical/temporal
features (direction sin/cos, shear, veer, air density, capped-cube power proxy, +-1..3 h
phase shifts, trend, multi-model disagreement); 3 LightGBM hyper-parameters (random
search, shared by both plants); 4 seed/bagging ensemble and LightGBM + linear
quantile blend; 5 more quantiles (q05..q95) and CRPS; 6 adaptive recent-bias
correction; 7 ONS curtailment state of the recent days + calendar flags.

SELECTION RULES (fixed here, before running):
- Feature groups: greedy forward selection from the production feature set. In each
  round, a candidate group is eligible iff (i) its RMSE gain over the current
  configuration is > 0 in BOTH plants, (ii) the pooled (mean of the two plants'
  relative gains) gain has a 99 % CI entirely > 0 (paired 7-day-block bootstrap
  over days, 1000 draws; 99 % because ~15 comparisons are made per round), and
  (iii) the pooled mean pinball gain is not negative. The eligible candidate with
  the largest pooled gain is added; stop when none is eligible.
- Hyper-parameters: ~48 random configurations + the default; score = pooled mean
  relative pinball; one-standard-error rule (bootstrap SE of the best): take the
  simplest configuration (fewest leaves x trees) whose score is within 1 SE of the
  best. Shared by both plants.
- Ensemble / linear blend / bias correction: adopted iff eligible by the same
  pooled-99 % rule against the configuration without them.
- More quantiles: do not change the published q10/q50/q90; adopted only if they
  improve CRPS on validation AND are used by something published (otherwise
  reported, not adopted).

FINAL TEST (``--stage final``, runs ONCE, refuses a second run): the selected
configuration vs the current production model (GFS+IFS+ICON, default parameters),
issue days 2025-01-01..last available, same protocol as ``multi_nwp.md`` (monthly
refit from 2024-03, production conformal calibrator, paired day-block bootstrap, 2000
draws, seed 0). PASS iff, in BOTH plants: (1) the 95 % CI of the q50 RMSE gain is
entirely > 0; (2) the mean raw pinball gain has CI not entirely < 0 (not worse);
(3) the calibrated 80 % coverage is within 0.75-0.85. Otherwise nothing changes in
the pipeline.

    PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python \
        scripts/experiments/advanced_d1.py --stage data|rows|wave|bias|final
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from operational_d1 import (
    BASE_FEATURES,
    CALIBRATOR,
    ONI_CACHE,
    make_calibrator,
)
from plants_d1 import EXTRA_NWP_MODELS, plant_frame

from data import nwp_derived as nd
from data.config import Settings
from data.cut_features import CAL_COLS, CUT_COLS, add_cut_features, load_cut_hourly
from data.exceptions import SourceError
from data.io import read_parquet
from data.locations import BRAZIL_BBOX, Location
from data.operational import (
    NwpSpec,
    hour_shift_lookup,
    nwp_feature_names,
    obs_cutoff,
)
from data.plants import PLANT_CACHE_DIR, Plant, load_plant_series, load_plants
from data.sources.enso import fetch_oni
from data.sources.open_meteo import NWP_MODEL, load_nwp, load_or_fetch_year
from evaluation.metrics import rmse
from evaluation.probabilistic import coverage_rate, crps_quantile
from models.d1 import (
    QUANTILES,
    D1QuantileModel,
    block_bootstrap_skill,
    conformalize,
    recent_bias_correct,
)

logger = logging.getLogger("advanced_d1")

MODELS: tuple[str, ...] = (NWP_MODEL, *EXTRA_NWP_MODELS)
EXT_VARS: tuple[str, ...] = (
    nd.WIND10,
    nd.DIR100,
    nd.DIR10,
    nd.PRESSURE,
    nd.HUMIDITY,
)
OUT = Path("data/processed/advanced_d1")
LOG = OUT / "validation_log.jsonl"
FINAL_JSON = Path("docs/results/advanced_d1_final.json")
VAL_END = pd.Timestamp("2024-12-31 23:00", tz="America/Fortaleza")
VAL_LAST_ISSUE = pd.Timestamp("2024-12-29")  # target D+1 and +3 h shifts inside 2024
TRAIN_START = pd.Timestamp("2024-03-01")
WARMUP_MONTHS = pd.date_range("2024-04-01", "2024-12-01", freq="MS")
SCORE_START = pd.Timestamp("2024-06-01")
N_BOOT = 1000
BLOCK_DAYS = 7
CI_LEVEL = 0.99
PLANT_IDS = ("cacimbas", "malhadinha")
# Selected on validation (waves w2/w2b: 1-SE rule + early-stopping preference)
TUNED_CFG: dict[str, Any] = {
    "params": {
        "num_leaves": 4,
        "learning_rate": 0.05,
        "min_child_samples": 150,
        "reg_lambda": 0.0,
        "colsample_bytree": 1.0,
        "subsample": 0.7,
        "subsample_freq": 1,
    },
    "es": {"days": 28, "rounds": 50, "max": 1000},
}


def raw_root(settings: Settings, model: str, kind: str) -> Path:
    """Cache folder of the extra variables (``ext``) or the neighbour cells (``nb``)."""
    return settings.raw_dir / "open_meteo" / f"{model}_{kind}"


def neighbour_locations(plant: Plant) -> list[Location]:
    out = []
    for tag in nd.NEIGHBOUR_TAGS:
        lat, lon = nd.neighbour_coords(plant.lat, plant.lon, tag)
        out.append(
            Location(
                nd.neighbour_site(plant.id, tag),
                f"{plant.name} {tag}",
                plant.uf,
                lat,
                lon,
                bbox=BRAZIL_BBOX,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Stage data: Open-Meteo caches of the extra variables / neighbour cells
# --------------------------------------------------------------------------- #


def _fetch_patient(location: Location, year: int, **kwargs: Any) -> None:
    """``load_or_fetch_year`` with a long back-off: the free API limits by minute."""
    for attempt in range(8):
        try:
            load_or_fetch_year(location, year, **kwargs)
            return
        except SourceError as exc:
            wait = 20 * (attempt + 1)
            logger.warning(
                "%s %s: %s -- waiting %ds", location.location_id, year, exc, wait
            )
            time.sleep(wait)
    raise SystemExit(f"giving up on {location.location_id} {year}")


def stage_data(
    settings: Settings, plants: list[Plant], years: Sequence[int], *, neighbours: bool
) -> None:
    for model in MODELS:
        for plant in plants:
            _fetch = {
                "root": raw_root(settings, model, "ext"),
                "model": model,
                "variables": EXT_VARS,
            }
            for year in years:
                if not (_fetch["root"] / plant.id / f"{year}.parquet").exists():
                    _fetch_patient(plant.location, year, **_fetch)
                    time.sleep(2)
            if not neighbours:
                continue
            nb = {
                "root": raw_root(settings, model, "nb"),
                "model": model,
                "variables": (nd.WIND,),
            }
            for loc in neighbour_locations(plant):
                for year in years:
                    if not (nb["root"] / loc.location_id / f"{year}.parquet").exists():
                        _fetch_patient(loc, year, **nb)
                        time.sleep(2)
        logger.info("model %s done", model)


def read_cache(root: Path, ids: Sequence[str], years: Sequence[int]) -> pd.DataFrame:
    frames = [read_parquet(root / i / f"{y}.parquet") for i in ids for y in years]
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Stage rows: the superset frame (production features + every candidate column)
# --------------------------------------------------------------------------- #


def rows_path(plant_id: str, tag: str) -> Path:
    return OUT / f"rows_{tag}_{plant_id}.parquet"


def groups_path(plant_id: str, tag: str) -> Path:
    return OUT / f"groups_{tag}_{plant_id}.json"


def build_rows(
    settings: Settings,
    plant: Plant,
    years: Sequence[int],
    *,
    until: pd.Timestamp | None,
    cut_until: pd.Timestamp | None,
    last_issue: pd.Timestamp | None,
    groups: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Frame of ``plant`` with the production columns and every candidate group.

    ``until`` cuts the plant series (validation: 2024-12-31 23:00). Rows incomplete in
    ANY candidate column are dropped so every variant is scored on the same rows.
    """
    gen = load_plant_series(plant, PLANT_CACHE_DIR)
    if until is not None:
        gen = gen[gen.index <= until]
    oni = fetch_oni(cache_path=ONI_CACHE)
    core = {
        m: load_nwp(
            [plant.location],
            list(years),
            root=settings.raw_dir / "open_meteo" / m,
            model=m,
        )
        for m in MODELS
    }
    nb_sites = tuple(nd.neighbour_site(plant.id, t) for t in nd.NEIGHBOUR_TAGS)
    specs: list[NwpSpec] = []
    for m in MODELS if groups else ():
        ext = read_cache(raw_root(settings, m, "ext"), [plant.id], years)
        nb = read_cache(raw_root(settings, m, "nb"), nb_sites, years)
        specs += [
            NwpSpec(ext, (plant.id,), tuple((v, "", 0) for v in EXT_VARS), m),
            NwpSpec(
                core[m],
                (plant.id,),
                tuple(hour_shift_lookup(nd.WIND, sh) for sh in (*nd.LAG_SHIFTS, -24)),
                m,
            ),
            NwpSpec(nb, nb_sites, ((nd.WIND, "", 0),), m),
        ]
    frame, _ = plant_frame(
        plant,
        gen,
        core[NWP_MODEL],
        oni,
        extra_nwp={m: core[m] for m in MODELS if m != NWP_MODEL},
        nwp_specs=specs,
    )
    base_nwp = [c for m in MODELS for c in nwp_feature_names(plant.id, m)]
    cols: dict[str, list[str]] = (
        {"ext_raw": [nd.col(m, v, plant.id) for m in MODELS for v in EXT_VARS]}
        if groups
        else {}
    )
    for group in groups:
        if group == "cut":
            cut = load_cut_hourly(plant, until=cut_until)
            cols["cut"] = add_cut_features(frame, cut, plant)
            cols["cut_state"], cols["cut_cal"] = list(CUT_COLS), list(CAL_COLS)
        else:
            cols[group] = nd.add_group(frame, group, plant.id, MODELS)
    needed = sorted({*BASE_FEATURES, *base_nwp, *(c for v in cols.values() for c in v)})
    keep = frame["y"].notna() & frame[needed].notna().all(axis=1)
    if last_issue is not None:
        keep &= frame["issue_date"] <= last_issue
    logger.info("%s: %d of %d rows complete", plant.id, keep.sum(), len(frame))
    keep_cols = [
        "issue_date",
        "hour",
        "target_time",
        "y",
        "scale",
        "same_hour_d1",
        "clearsky_ghi",
        *needed,
    ]
    out = frame.loc[keep, list(dict.fromkeys(keep_cols))].reset_index(drop=True)
    cols["base"] = [*BASE_FEATURES, *base_nwp]
    return out, cols


VAL_GROUPS = (
    "dir shear veer rho pw v3 dis lag1 lag3 trend d1ws nb_raw_gfs nb_raw nb_agg cut"
).split()


def wave_specs(name: str, base: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Variants of a wave. ``base`` = the configuration chosen so far (greedy)."""
    base = base or {"groups": [], "cfg": {}}
    if name == "w0":
        return [
            {
                "id": "v0_prod",
                "groups": [],
                "cfg": {},
                "desc": "production: GFS+IFS+ICON, default LightGBM",
            }
        ]
    if name == "w1":  # one candidate group at a time over production
        desc = {
            "ext_raw": "raw extra variables (ws10, wd100, wd10, p, RH) x 3 models",
            "dir": "sin/cos wind direction 100 m x 3 models",
            "shear": "10-100 m shear exponent x 3 models",
            "veer": "veer 10-100 m (sin of direction change) x 3 models",
            "rho": "air density from T,p,RH x 3 models",
            "pw": "density-scaled capped cube of wind (power proxy) x 3 + mean",
            "v3": "capped cube of wind, no density, x 3 + mean",
            "dis": "multi-model wind mean/std/min/max",
            "lag1": "wind 100 m at +-1 h x 3 models",
            "lag3": "wind 100 m at +-1,2,3 h x 3 models",
            "trend": "wind slope/curvature/window mean+max x 3 models",
            "d1ws": "NWP wind 100 m at the same hour of D-1 (-24 h) x 3 models",
            "nb_raw_gfs": "8 neighbour cells (0.25 deg) wind 100 m, GFS raw",
            "nb_raw": "8 neighbour cells wind 100 m, 3 models raw",
            "nb_agg": "3x3 mean/std/max/min + E-W/N-S gradient, 3 models",
            "cut": "ONS cut state (7) + calendar flags (6), lag 1 d",
            "cut_state": "ONS cut state only (7), lag 1 d",
            "cut_cal": "calendar flags only (6)",
        }
        return [
            {
                "id": f"{base.get('prefix', '')}g_{g}",
                "groups": [*base["groups"], g],
                "cfg": base["cfg"],
                "desc": d,
            }
            for g, d in desc.items()
            if g not in base["groups"]
        ]
    if name == "w3":  # seed / bagging ensembles (mean of N models)
        return [
            {
                "id": "ens5_tuned",
                "groups": base["groups"],
                "cfg": {**base["cfg"], "seeds": 5},
                "desc": "tuned config, mean of 5 bagged seeds",
            },
            {
                "id": "ens5_default",
                "groups": base["groups"],
                "cfg": {"seeds": 5},
                "desc": "default LightGBM params, mean of 5 bagged seeds",
            },
            {
                "id": "ens3_tuned",
                "groups": base["groups"],
                "cfg": {**base["cfg"], "seeds": 3},
                "desc": "tuned config, mean of 3 bagged seeds",
            },
        ]
    if name == "w3b":  # linear quantile blend on the tuned LightGBM
        return [
            {
                "id": f"lin_w{w}",
                "groups": base["groups"],
                "cfg": {**base["cfg"], "lin": {"w": w, "alpha": 1e-3}},
                "desc": f"(1-{w}) tuned LightGBM + {w} L1 linear quantile regression",
            }
            for w in (0.15, 0.3, 0.5, 1.0)
        ]
    if name == "w2b":  # temporal early stopping on the winner's neighbourhood
        out = []
        for leaves in (4, 7):
            for lr in (0.05, 0.1):
                over = {
                    "num_leaves": leaves,
                    "learning_rate": lr,
                    "min_child_samples": 150,
                    "reg_lambda": 0.0,
                    "colsample_bytree": 1.0,
                    "subsample": 0.7,
                    "subsample_freq": 1,
                }
                out.append(
                    {
                        "id": f"es_l{leaves}_lr{lr}",
                        "groups": base["groups"],
                        "cfg": {
                            **base["cfg"],
                            "params": over,
                            "es": {"days": 28, "rounds": 50, "max": 1000},
                        },
                        "desc": f"early stopping (last 28 d), leaves {leaves}, lr {lr}",
                    }
                )
        return out
    if name == "w2":  # random hyper-parameter search over the production features
        return hp_specs(base, n=48, seed=0, prefix="hp")
    raise KeyError(name)


HP_SPACE: dict[str, list[Any]] = {
    "num_leaves": [4, 7, 15, 31, 63],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "n_estimators": [100, 200, 300, 500, 800],
    "min_child_samples": [10, 20, 40, 80, 150],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
    "colsample_bytree": [0.5, 0.7, 0.9, 1.0],
    "subsample": [0.7, 0.85, 1.0],
}


def hp_specs(
    base: dict[str, Any], *, n: int, seed: int, prefix: str
) -> list[dict[str, Any]]:
    """``n`` random configurations of ``HP_SPACE`` (bagging on when subsample < 1)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        over = {k: v[int(rng.integers(len(v)))] for k, v in HP_SPACE.items()}
        if over["subsample"] < 1.0:
            over["subsample_freq"] = 1
        out.append(
            {
                "id": f"{prefix}{i:02d}",
                "groups": base["groups"],
                "cfg": {**base["cfg"], "params": over},
                "desc": "random search " + json.dumps(over),
            }
        )
    return out


def stage_rows_val(settings: Settings, plants: list[Plant]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for plant in plants:
        rows, cols = build_rows(
            settings,
            plant,
            [2024],
            until=VAL_END,
            cut_until=VAL_END,
            last_issue=VAL_LAST_ISSUE,
            groups=VAL_GROUPS,
        )
        assert rows["target_time"].max() <= VAL_END, "validation rows past 2024"
        rows.to_parquet(rows_path(plant.id, "val"))
        groups_path(plant.id, "val").write_text(json.dumps(cols, indent=1))
        logger.info(
            "%s: rows %s..%s, %d columns",
            plant.id,
            rows["issue_date"].min().date(),
            rows["issue_date"].max().date(),
            rows.shape[1],
        )


# --------------------------------------------------------------------------- #
# Engine: walk-forward fits, metrics, paired block bootstrap
# --------------------------------------------------------------------------- #

Q3 = [f"q{q}" for q in QUANTILES]
TAUS = np.asarray(QUANTILES)


def lgb_params(over: dict[str, Any] | None = None) -> dict[str, Any]:
    from models.d1 import _PARAMS

    return {**_PARAMS, "n_jobs": 1, **(over or {})}


def _fit_predict(
    train: pd.DataFrame, test: pd.DataFrame, feats: list[str], cfg: dict[str, Any]
) -> pd.DataFrame:
    """Raw q10/q50/q90 (MW) for ``test``: LightGBM, optional early stopping / seeds."""
    base = lgb_params(cfg.get("params"))
    preds = []
    for seed in range(cfg.get("seeds", 1)):
        params = {**base, "random_state": base["random_state"] + seed}
        if cfg.get("seeds", 1) > 1:  # bagging needs row/column subsampling to differ
            params = {
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                **params,
            }
        model = D1QuantileModel(feats, params=params)
        model.fit(train, early_stopping=cfg.get("es"))
        preds.append(model.predict(test).to_numpy())
    mean = np.mean(preds, axis=0)
    if cfg.get("lin"):
        w = cfg["lin"]["w"]
        mean = (1 - w) * mean + w * _linear_predict(train, test, feats, cfg["lin"])
    return pd.DataFrame(np.sort(mean, axis=1), index=test.index, columns=Q3)


def _linear_predict(
    train: pd.DataFrame, test: pd.DataFrame, feats: list[str], lin: dict[str, Any]
) -> np.ndarray:
    """Regularised linear quantile regression (L1) on the scaled features + a spline
    of each model's 100 m wind + hour harmonics; q10/q50/q90 in MW, clipped at 0."""
    from sklearn.linear_model import QuantileRegressor
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    from models.d1 import _design

    usable = train[train["y"].notna() & (train["scale"] > 0)]
    wind = [c for c in feats if "wind_speed_100m" in c and "next" not in c]

    def design(frame: pd.DataFrame, fitted: dict[str, Any] | None = None):
        x = _design(frame, feats)
        harmonics = np.stack(
            [
                f(2 * np.pi * k * frame["hour"] / 24)
                for k in (1, 2, 3)
                for f in (np.sin, np.cos)
            ],
            axis=1,
        )
        parts = [x.drop(columns=["hour"]).to_numpy(), harmonics]
        if fitted is None:
            fitted = {
                "spl": SplineTransformer(
                    n_knots=6, degree=3, extrapolation="constant"
                ).fit(x[wind])
            }
        parts.append(fitted["spl"].transform(x[wind]))
        m = np.hstack(parts)
        if "sc" not in fitted:
            fitted["sc"] = StandardScaler().fit(m)
        return fitted["sc"].transform(m), fitted

    m_train, fitted = design(usable)
    m_test, _ = design(test, fitted)
    target = (usable["y"] / usable["scale"]).to_numpy()
    out = []
    for q in QUANTILES:
        reg = QuantileRegressor(
            quantile=q, alpha=lin.get("alpha", 1e-3), solver="highs"
        )
        out.append(reg.fit(m_train, target).predict(m_test))
    mw = np.sort(np.column_stack(out), axis=1) * test["scale"].to_numpy()[:, None]
    return np.clip(mw, 0.0, None)


def walk_forward_val(
    rows: pd.DataFrame,
    feats: list[str],
    cfg: dict[str, Any],
    months: pd.DatetimeIndex = WARMUP_MONTHS,
) -> pd.DataFrame:
    out = []
    for month in months:
        cutoff = obs_cutoff(month)
        train = rows[
            (rows["issue_date"] >= TRAIN_START) & (rows["target_time"] <= cutoff)
        ]
        test = rows[rows["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty or train.empty:
            continue
        pred = _fit_predict(train, test, feats, cfg)
        out.append(
            pd.concat(
                [
                    test[
                        [
                            "issue_date",
                            "hour",
                            "target_time",
                            "y",
                            "scale",
                            "same_hour_d1",
                        ]
                    ],
                    pred,
                ],
                axis=1,
            )
        )
    return pd.concat(out, ignore_index=True)


def spec_key(feats: list[str], cfg: dict[str, Any], rows: pd.DataFrame) -> str:
    sig = [len(rows), float(rows["y"].sum()), str(rows["issue_date"].max())]
    blob = json.dumps([sorted(feats), cfg, sig], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def pinball(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    diff = y[:, None] - q
    return np.where(diff >= 0, diff * TAUS, -diff * (1 - TAUS)).mean(axis=1)


def scored(preds: pd.DataFrame) -> pd.DataFrame:
    return preds[preds["issue_date"] >= SCORE_START]


def metrics(preds: pd.DataFrame) -> dict[str, float]:
    s = scored(preds)
    y, q = s["y"].to_numpy(), s[Q3].to_numpy()
    return {
        "n_hours": len(s),
        "n_days": int(s["issue_date"].nunique()),
        "rmse": float(np.sqrt(np.mean((y - q[:, 1]) ** 2))),
        "mae": float(np.mean(np.abs(y - q[:, 1]))),
        "pinball": float(pinball(y, q).mean()),
        "cover_raw": float(np.mean((y >= q[:, 0]) & (y <= q[:, 2]))),
    }


def run_task(task: dict[str, Any]) -> dict[str, Any]:
    """One (variant, plant): features from the groups json, cached walk-forward."""
    plant_id, vid = task["plant"], task["id"]
    rows = pd.read_parquet(rows_path(plant_id, "val"))
    cols = json.loads(groups_path(plant_id, "val").read_text())
    feats = list(cols["base"])
    for group in task["groups"]:
        feats += [c for c in cols[group] if c not in feats]
    if task.get("drop"):
        feats = [f for f in feats if not any(f.startswith(p) for p in task["drop"])]
    cfg = task["cfg"]
    path = OUT / "preds" / f"{vid}_{plant_id}.parquet"
    key = spec_key(feats, cfg, rows)
    t0 = time.time()
    if path.exists() and pd.read_parquet(path, columns=["key"])["key"].iloc[0] == key:
        preds = pd.read_parquet(path)
    else:
        preds = walk_forward_val(rows, feats, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        preds.assign(key=key).to_parquet(path)
    return {
        "id": vid,
        "plant": plant_id,
        "n_features": len(feats),
        "rows_n": len(rows),
        "seconds": round(time.time() - t0, 1),
        "metrics": metrics(preds),
    }


def bias_correct(
    preds: pd.DataFrame,
    k: int,
    beta: float,
    mode: str,
    capacity: float,
    offset: int = 0,
) -> pd.DataFrame:
    """``models.d1.recent_bias_correct`` (the production function, item 6)."""
    return recent_bias_correct(
        preds, capacity, k=k, beta=beta, mode=mode, offset=offset
    )


def stage_bias(
    base_id: str,
    plants: list[Plant],
    *,
    only: tuple[str, int, float] | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Recent-bias correction variants of a stored walk-forward (item 6).

    ``only=(mode, k, beta)``: just that variant (ablations); ``offset`` > 0: placebo
    that uses errors ``offset`` days older than the real ones."""
    prefix = "" if base_id == "es_l4_lr0.05" else f"{base_id}__"
    prefix += f"plc{offset}_" if offset else ""
    specs = []
    grid = (
        [only]
        if only
        else [
            (m, k, b)
            for m in ("hour", "day")
            for k in (3, 7, 14, 21, 30)
            for b in (0.35, 0.5, 0.7, 1.0)
        ]
    )
    for mode, k, beta in grid:
        vid = f"{prefix}bias_{mode}_k{k}_b{beta}"
        for plant in plants:
            fixed = bias_correct(
                load_preds(base_id, plant.id), k, beta, mode, plant.capacity_mw, offset
            )
            fixed.assign(key=vid).to_parquet(
                OUT / "preds" / f"{vid}_{plant.id}.parquet"
            )
        specs.append((vid, mode, k, beta))
    recs = []
    for vid, mode, k, beta in specs:
        rec = {
            "wave": "w4_bias",
            "id": vid,
            "desc": (
                f"recent q50 error of the {mode}, mean of last {k} days, "
                f"x{beta}, on {base_id}"
            ),
            "groups": [],
            "cfg": {"bias": {"mode": mode, "k": k, "beta": beta, "base": base_id}},
            "metrics": {p: metrics(load_preds(vid, p)) for p in PLANT_IDS},
            "vs": compare(base_id, vid),
            "logged_at": pd.Timestamp.now("UTC").isoformat(),
        }
        rec["eligible"] = eligible(rec["vs"])
        log_record(rec)
        recs.append(rec)
    return recs


QS11 = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def stage_quantiles(plants: list[Plant]) -> list[dict[str, Any]]:
    """Item 5: 11 quantiles (q05..q95). Reports CRPS over [0.05, 0.95], the share of
    rows where the independent quantile fits cross (before sorting), and checks that
    the published q10/q50/q90 do not move."""
    from evaluation.probabilistic import crps_quantile
    from models.d1 import _design

    out = []
    for name, cfg in (
        ("default", {}),
        (
            "tuned",
            wave_specs("w3", {"groups": [], "cfg": TUNED_CFG})[0]["cfg"] | {"seeds": 1},
        ),
    ):
        rec: dict[str, Any] = {
            "wave": "w5_quantiles",
            "id": f"q11_{name}",
            "metrics": {},
        }
        for plant in plants:
            rows = pd.read_parquet(rows_path(plant.id, "val"))
            feats = json.loads(groups_path(plant.id, "val").read_text())["base"]
            parts = []
            crossing = 0
            for month in WARMUP_MONTHS:
                cutoff = obs_cutoff(month)
                train = rows[
                    (rows["issue_date"] >= TRAIN_START)
                    & (rows["target_time"] <= cutoff)
                ]
                test = rows[
                    rows["issue_date"].dt.to_period("M") == month.to_period("M")
                ]
                model = D1QuantileModel(
                    feats, quantiles=QS11, params=lgb_params(cfg.get("params"))
                )
                model.fit(train, early_stopping=cfg.get("es"))
                design = _design(test, feats)
                raw = np.column_stack([model._models[q].predict(design) for q in QS11])
                crossing += int((np.diff(raw, axis=1) < 0).any(axis=1).sum())
                parts.append(
                    pd.concat([test[["issue_date", "y"]], model.predict(test)], axis=1)
                )
            full = pd.concat(parts)
            sc = full[full["issue_date"] >= SCORE_START]
            q = sc[[f"q{x}" for x in QS11]].to_numpy()
            y = sc["y"].to_numpy()
            rec["metrics"][plant.id] = {
                "crps_q05_q95_mw": float(crps_quantile(y, q, QS11)),
                "rmse": float(np.sqrt(np.mean((y - sc["q0.5"]) ** 2))),
                "pinball3": float(pinball(y, sc[Q3].to_numpy()).mean()),
                "cross_rows_before_sort": crossing,
                "rows_total": len(full),
            }
        log_record(rec)
        out.append(rec)
        print(json.dumps(rec["metrics"], indent=1), flush=True)
    return out


def load_preds(vid: str, plant_id: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / "preds" / f"{vid}_{plant_id}.parquet")


def _daily_stats(ref: pd.DataFrame, var: pd.DataFrame) -> pd.DataFrame:
    keys = ["issue_date", "hour"]
    a = scored(ref).set_index(keys)
    b = scored(var).set_index(keys)
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx], b.loc[idx]
    y = a["y"].to_numpy()
    frame = pd.DataFrame(
        {
            "day": idx.get_level_values("issue_date"),
            "n": 1.0,
            "se_ref": (y - a["q0.5"].to_numpy()) ** 2,
            "se_var": (y - b["q0.5"].to_numpy()) ** 2,
            "pin_ref": pinball(y, a[Q3].to_numpy()),
            "pin_var": pinball(y, b[Q3].to_numpy()),
        }
    )
    return frame.groupby("day").sum()


def compare(
    ref_id: str, var_id: str, plants: Sequence[str] = PLANT_IDS
) -> dict[str, Any]:
    """Pooled and per-plant relative gains of ``var_id`` over ``ref_id`` + block CI."""
    stats = {
        p: _daily_stats(load_preds(ref_id, p), load_preds(var_id, p)) for p in plants
    }
    days = sorted(set().union(*(s.index for s in stats.values())))
    block = np.array([(d - days[0]).days // BLOCK_DAYS for d in days])
    n_blocks = block.max() + 1
    cols = ["n", "se_ref", "se_var", "pin_ref", "pin_var"]
    agg = np.zeros((len(plants), n_blocks, len(cols)))
    for i, p in enumerate(plants):
        reindexed = stats[p].reindex(days).fillna(0.0)
        for j, c in enumerate(cols):
            agg[i, :, j] = np.bincount(block, reindexed[c].to_numpy(), n_blocks)

    def gains(
        a: np.ndarray,
    ) -> np.ndarray:  # a: (plants, ..., cols) sums -> (2, plants)
        n, se_r, se_v, p_r, p_v = (a[..., j] for j in range(5))
        rmse_gain = 1 - np.sqrt(se_v / n) / np.sqrt(se_r / n)
        pin_gain = 1 - p_v / p_r
        return np.stack([rmse_gain, pin_gain])

    point = gains(agg.sum(axis=1))
    draws = np.random.default_rng(0).integers(0, n_blocks, (N_BOOT, n_blocks))
    boot = gains(agg[:, draws, :].sum(axis=2))  # (2, plants, N_BOOT)
    pooled = boot.mean(axis=1)  # (2, N_BOOT)
    lo, hi = np.percentile(
        pooled, [(1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100], axis=1
    )
    return {
        "ref": ref_id,
        "var": var_id,
        "rmse_gain_rel": {p: float(point[0, i]) for i, p in enumerate(plants)},
        "pinball_gain_rel": {p: float(point[1, i]) for i, p in enumerate(plants)},
        "pooled_rmse_gain": float(point[0].mean()),
        "pooled_rmse_ci": [float(lo[0]), float(hi[0])],
        "pooled_pinball_gain": float(point[1].mean()),
        "pooled_pinball_ci": [float(lo[1]), float(hi[1])],
        "pooled_rmse_se": float(pooled[0].std()),
        "pooled_pinball_se": float(pooled[1].std()),
    }


def eligible(cmp: dict[str, Any]) -> bool:
    """Selection rule (module docstring): both plants > 0, pooled 99 % CI > 0 and
    pooled pinball gain >= 0."""
    return (
        all(g > 0 for g in cmp["rmse_gain_rel"].values())
        and cmp["pooled_rmse_ci"][0] > 0
        and cmp["pooled_pinball_gain"] >= 0
    )


def log_record(rec: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as handle:
        handle.write(json.dumps(rec, default=str) + "\n")


def run_batch(
    specs: list[dict[str, Any]], ref_id: str | None, wave: str, workers: int = 10
) -> list[dict[str, Any]]:
    """Run variants x plants in parallel; log each (including the losers)."""
    tasks = [{**s, "plant": p} for s in specs for p in PLANT_IDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_task, tasks))
    by_id: dict[str, dict[str, Any]] = {}
    for r in results:
        by_id.setdefault(r["id"], {})[r["plant"]] = r
    out = []
    for spec in specs:
        res = by_id[spec["id"]]
        rec = {
            "wave": wave,
            "id": spec["id"],
            "desc": spec.get("desc", ""),
            "groups": spec["groups"],
            "cfg": spec["cfg"],
            "drop": spec.get("drop"),
            "rows_n": {p: res[p]["rows_n"] for p in PLANT_IDS},
            "n_features": {p: res[p]["n_features"] for p in PLANT_IDS},
            "seconds": {p: res[p]["seconds"] for p in PLANT_IDS},
            "metrics": {p: res[p]["metrics"] for p in PLANT_IDS},
            "logged_at": pd.Timestamp.now("UTC").isoformat(),
        }
        if ref_id and ref_id != spec["id"]:
            rec["vs"] = compare(ref_id, spec["id"])
            rec["eligible"] = eligible(rec["vs"])
        log_record(rec)
        out.append(rec)
    return out


def _pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:+.{digits}f}"


def show(recs: list[dict[str, Any]]) -> None:
    for r in recs:
        m = r["metrics"]
        line = f"{r['id']:<24} " + " ".join(
            f"{p[:4]} rmse={m[p]['rmse']:.3f} pin={m[p]['pinball']:.3f}"
            f" cov={m[p]['cover_raw']:.2f}"
            for p in PLANT_IDS
        )
        if "vs" in r:
            v = r["vs"]
            per = "/".join(_pct(v["rmse_gain_rel"][p], 1) for p in PLANT_IDS)
            line += (
                f" | pooled rmse {_pct(v['pooled_rmse_gain'])}% "
                f"[{_pct(v['pooled_rmse_ci'][0])},{_pct(v['pooled_rmse_ci'][1])}] "
                f"pin {_pct(v['pooled_pinball_gain'])}% ({per}) "
                f"{'ELIG' if r['eligible'] else ''}"
            )
        print(line, flush=True)


# --------------------------------------------------------------------------- #
# Stage final: the one test of the selected configuration against production
# --------------------------------------------------------------------------- #

COVER_RANGE = (0.75, 0.85)
FINAL_WARMUP = pd.Timestamp("2024-10-01")  # as plants_d1 / walk_forward


def final_plant(
    plant: Plant,
    rows: pd.DataFrame,
    feats: list[str],
    months: pd.DatetimeIndex,
    selected: dict[str, Any],
    *,
    reference: str,
) -> dict[str, pd.DataFrame]:
    """Raw walk-forwards of production ('prod') and of the selected config ('cand')."""
    if reference == "production":  # the exact production routine
        from operational_d1 import walk_forward

        prod = walk_forward(rows, feats, TRAIN_START)
    else:  # dry run: same loop, default params
        prod = walk_forward_val(rows, feats, {"params": {"n_jobs": 4}}, months)
    cfg = {k: selected["lgb"][k] for k in ("params", "es")}
    cand = walk_forward_val(rows, feats, cfg, months)
    b = selected["bias"]
    cand = bias_correct(cand, b["k"], b["beta"], b["mode"], plant.capacity_mw)
    return {"prod": prod, "cand": cand}


def evaluate_pair(plant: Plant, raws: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """``multi_nwp.evaluate`` (same metrics, calibration and paired day-block
    bootstrap) with the by-year split taken from the data instead of 2025/2026."""
    import multi_nwp as mn

    names = list(raws)
    cal = {
        n: conformalize(r, make_calibrator(CALIBRATOR[plant.tech]))
        for n, r in raws.items()
    }
    keys = [c.set_index(["issue_date", "hour"]).index for c in cal.values()]
    common = keys[0].intersection(keys[1])
    frames = {
        n: mn.scored(c.set_index(["issue_date", "hour"]).loc[common].reset_index())
        for n, c in cal.items()
    }
    ref = frames[names[0]]
    blocks, y = ref["issue_date"].to_numpy(), ref["y"].to_numpy()
    persistence = ref["same_hour_d1"].to_numpy()
    out: dict[str, Any] = {
        "n_hours": len(ref),
        "n_days": int(ref["issue_date"].nunique()),
        "variants": {},
    }
    qa = ref[Q3].to_numpy()
    for name in names:
        f = frames[name]
        q = f[Q3].to_numpy()
        skill, slo, shi = block_bootstrap_skill(y, q[:, 1], persistence, blocks)
        entry: dict[str, Any] = {
            "rmse": rmse(y, q[:, 1]),
            "skill": skill,
            "skill_ci": [slo, shi],
            "pinball": float(mn.pinball(y, q).mean()),
            "crps_mw": crps_quantile(y, q, QUANTILES),
            "cover": coverage_rate(y, f["conf_lo"].to_numpy(), f["conf_hi"].to_numpy()),
            "cover_raw": coverage_rate(y, q[:, 0], q[:, 2]),
            "width_mw": float(np.mean(f["conf_hi"] - f["conf_lo"])),
        }
        if name != names[0]:
            d_rmse = mn.paired(
                blocks, (y - qa[:, 1]) ** 2, (y - q[:, 1]) ** 2, root=True
            )
            d_pin = mn.paired(blocks, mn.pinball(y, qa), mn.pinball(y, q), root=False)
            entry["gain_rmse"] = d_rmse
            entry["gain_rmse_rel"] = [100 * g / rmse(y, qa[:, 1]) for g in d_rmse]
            entry["gain_pinball"] = d_pin
            entry["gain_rmse_by_year"] = {
                int(yr): float(rmse(y[m], qa[m, 1]) - rmse(y[m], q[m, 1]))
                for yr in sorted(ref["issue_date"].dt.year.unique())
                if (m := (ref["issue_date"].dt.year == yr).to_numpy()).any()
            }
        out["variants"][name] = entry
    return out


def final_verdict(per_plant: dict[str, dict]) -> dict[str, Any]:
    checks = {}
    for pid, res in per_plant.items():
        v = res["variants"]["cand"]
        checks[pid] = {
            "rmse_gain_ci_gt0": v["gain_rmse"][1] > 0,
            "pinball_not_worse": v["gain_pinball"][2] >= 0,
            "cover_in_range": COVER_RANGE[0] <= v["cover"] <= COVER_RANGE[1],
        }
    return {"pass": all(all(c.values()) for c in checks.values()), "plants": checks}


def stage_final(settings: Settings, plants: list[Plant], *, dry: bool) -> None:
    import multi_nwp

    selected = json.loads((OUT / "selected.json").read_text())
    if not dry and FINAL_JSON.exists():
        raise SystemExit(f"{FINAL_JSON} exists: the final test runs once and was run")
    oni_unused = None  # noqa: F841 -- rows already hold every feature
    per_plant, raws = {}, {}
    for plant in plants:
        if dry:
            rows = pd.read_parquet(rows_path(plant.id, "val"))
            feats = json.loads(groups_path(plant.id, "val").read_text())["base"]
            months = WARMUP_MONTHS
            multi_nwp.TEST_START = pd.Timestamp("2024-07-01")
        else:
            rows, cols = build_rows(
                settings,
                plant,
                [2024, 2025, 2026],
                until=None,
                cut_until=None,
                last_issue=None,
                groups=[],
            )
            feats = cols["base"]
            last = rows["issue_date"].max().to_period("M").to_timestamp()
            months = pd.date_range(FINAL_WARMUP, last, freq="MS")
        t0 = time.time()
        raws[plant.id] = final_plant(
            plant,
            rows,
            feats,
            months,
            selected,
            reference="dry" if dry else "production",
        )
        per_plant[plant.id] = evaluate_pair(plant, raws[plant.id])
        logger.info("%s final: %.0fs", plant.id, time.time() - t0)
    verdict = final_verdict(per_plant)
    payload = {
        "dry": dry,
        "selected": selected,
        "criterion": "RMSE gain CI95 > 0, pinball gain CI upper >= 0, coverage in "
        f"{COVER_RANGE}, in both plants",
        "results": per_plant,
        "verdict": verdict,
        "run_at": pd.Timestamp.now("UTC").isoformat(),
    }
    target = OUT / "final_dry.json" if dry else FINAL_JSON
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1, default=float))
    if not dry:
        for pid, pair in raws.items():
            for name, df in pair.items():
                df.drop(
                    columns=[c for c in df.columns if c.startswith("nwp_")],
                    errors="ignore",
                ).to_parquet(OUT / f"final_{name}_{pid}.parquet")
    print(json.dumps(verdict, indent=1))
    for pid, res in per_plant.items():
        for name, v in res["variants"].items():
            print(
                pid,
                name,
                {
                    k: v[k]
                    for k in ("rmse", "skill", "pinball", "cover", "width_mw")
                    if k in v
                },
            )
        print(
            pid,
            "gain_rmse",
            res["variants"]["cand"]["gain_rmse"],
            "rel%",
            res["variants"]["cand"]["gain_rmse_rel"],
        )


LOG_MD = Path("docs/results/advanced_d1_validation_log.md")


def stage_log() -> None:
    """Render every logged variant (winners and losers) to ``LOG_MD``."""
    recs = [json.loads(line) for line in LOG.read_text().splitlines()]
    lines = [
        "# Log de validação (2024) do D+1 por usina: todas as variantes",
        "",
        f"Gerado por `scripts/experiments/advanced_d1.py --stage log` a partir de "
        f"`{LOG}` ({len(recs)} registros, nenhum omitido). Seleção: dias de "
        "emissão 2024-06-01..2024-12-29, RMSE do q50 e pinball bruto médio "
        "(q10/q50/q90); ganhos relativos sobre a referência da linha (`vs`); IC 99 % "
        "por bootstrap em blocos de 7 dias; `elegível` = regra do docstring.",
        "Registros sem `linhas` são da 1ª passada (quadro de 7164 linhas por usina), "
        "refeita com 7158 linhas depois de incluir o candidato `d1ws` (6 linhas a "
        "menos); os dois conjuntos ficam no log.",
        "",
        "| onda | id | descrição | vs | RMSE caci / malh | pinball caci / malh | "
        "ganho RMSE agregado [IC 99 %] | ganho pinball | por usina (RMSE) | "
        "elegível | linhas |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in recs:
        m = r.get("metrics", {})
        if r["wave"] == "w5_quantiles" or "cacimbas" not in m:
            continue
        v = r.get("vs")
        rows = r.get("rows_n", {}).get("cacimbas", "")
        gain = pin = per = ref = elig = "—"
        if v:
            ref = v["ref"]
            lo, hi = (_pct(x) for x in v["pooled_rmse_ci"])
            gain = f"{_pct(v['pooled_rmse_gain'])} % [{lo}, {hi}]"
            pin = f"{100 * v['pooled_pinball_gain']:+.2f} %"
            per = " / ".join(f"{100 * v['rmse_gain_rel'][p]:+.1f}" for p in PLANT_IDS)
            elig = "sim" if r.get("eligible") else "não"
        lines.append(
            f"| {r['wave']} | {r['id']} | {r.get('desc', '')[:90]} | {ref} | "
            f"{m['cacimbas']['rmse']:.3f} / {m['malhadinha']['rmse']:.3f} | "
            f"{m['cacimbas']['pinball']:.3f} / {m['malhadinha']['pinball']:.3f} | "
            f"{gain} | {pin} | {per} | {elig} | {rows} |"
        )
    q = [r for r in recs if r["wave"] == "w5_quantiles"]
    if q:
        lines += ["", "## Item 5: 11 quantis (q05..q95), CRPS e cruzamento", ""]
        lines += [
            "| modelo | usina | CRPS q05-q95 (MW) | RMSE | pinball3 | "
            "linhas com cruzamento antes de ordenar |",
            "|---|---|---|---|---|---|",
        ]
        for r in q:
            for pid, mm in r["metrics"].items():
                crossed = f"{mm['cross_rows_before_sort']} de {mm['rows_total']}"
                lines.append(
                    f"| {r['id']} | {pid} | {mm['crps_q05_q95_mw']:.3f} | "
                    f"{mm['rmse']:.3f} | {mm['pinball3']:.3f} | {crossed} |"
                )
    LOG_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {LOG_MD} ({len(recs)} records)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--years", type=int, nargs="+", default=[2024])
    parser.add_argument("--no-neighbours", action="store_true")
    parser.add_argument("--wave")
    parser.add_argument("--only", help="bias: mode,k,beta")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--base", help="json with the current groups/cfg (greedy)")
    parser.add_argument("--ref", help="id of the reference variant")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    plants = load_plants(Path("config/plants.toml"), list(PLANT_IDS))
    if args.stage == "data":
        stage_data(settings, plants, args.years, neighbours=not args.no_neighbours)
    elif args.stage == "rows":
        stage_rows_val(settings, plants)
    elif args.stage in ("final", "final_dry"):
        stage_final(settings, plants, dry=args.stage == "final_dry")
    elif args.stage == "log":
        stage_log()
    elif args.stage == "quantiles":
        stage_quantiles(plants)
    elif args.stage == "bias":
        only = tuple(args.only.split(",")) if args.only else None
        if only:
            only = (only[0], int(only[1]), float(only[2]))
        show(stage_bias(args.ref, plants, only=only, offset=args.offset))
    elif args.stage == "wave":
        base = json.loads(Path(args.base).read_text()) if args.base else None
        ref = args.ref
        show(run_batch(wave_specs(args.wave, base), ref, args.wave, args.workers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
