#!/usr/bin/env python
"""State-of-the-art tournament A: do TFT, N-HiTS and Analog Ensemble beat the D+1
production of the Cacimbas / Malhadinha wind plants?

Production = LightGBM q10/q50/q90 (GFS + ECMWF IFS + ICON at the plant, WIND_PARAMS,
28-day early stopping) + recent-bias correction (hour, k=14, beta=0.5) + production
conformal calibrator (``docs/results/advanced_d1.md``).

PROTOCOL (declared 2026-10-14, BEFORE any candidate was run)
------------------------------------------------------------
Selection / tuning only on the issue days of ``advanced_d1`` validation (targets
2024-03-06..2024-12-31, walk-forward with a monthly refit, training = targets <= D-1
23:00 of the month's first issue day). Scored issue days 2024-06-01..2024-12-29;
April-May are warm-up (not scored, but their errors feed the bias correction exactly
as in production). No stage but ``final`` touches 2025+.

Candidates (every variant is logged, winners and losers, to
``data/processed/sota_a/validation_log.jsonl`` ->
``docs/results/sota_tournament_a_log.md``):
1. N-HiTS and TFT, multi-horizon (24 hourly steps of D+1), future covariates = the
   production NWP columns (3 models) + clear-sky GHI + calendar, past = generation up
   to the cut D-1 23:00 only, scaled by the row's ``scale``; pinball loss on
   q10/q50/q90;
   average of 3 seeds; epoch count by early stopping on the last 28 days, then refit.
   Own PyTorch implementations (neuralforecast / pytorch-forecasting were NOT used: the
   point-in-time alignment of the 13h BRT cut is controlled window by window).
2. Analog Ensemble (Delle Monache 2013): k nearest historical rows in the NWP vector
   (100 m wind of the 3 models, +-1 h window, optional direction), per-variable weights
   by random search on validation; quantiles from the analog observations.
3. Mixtures: (1-w) production + w candidate, w from a grid on validation.

Metric on validation = raw q50 RMSE and mean raw pinball (q10/q50/q90), paired 7-day
block bootstrap (1000 draws, seed 0). Hyper-parameter choice inside a family: lowest
pooled (mean of the two plants) relative pinball w.r.t. production, same configuration
for both plants. Lesson of the previous front: +-1 % on 2024 is noise.

FINALISTS (rule fixed here): at most 2, the best by pooled validation RMSE gain over
production, distinct families, each with RMSE gain > 0 in BOTH plants and pooled pinball
gain >= 0. Fewer than 2 qualify -> fewer finalists (possibly none: then the final is not
run and every candidate is a validation loser).

FINAL (``--stage final``, once): 2025-01-01..last issue day, same walk-forward /
production calibrator as ``advanced_d1.py --stage final``. Win, per plant: RMSE gain
of q50 with the CI > 0 (paired 7-day-block bootstrap, 2000 draws; Bonferroni over
the number of finalists m: two-sided level 1-0.05/m), mean raw pinball gain CI not
entirely < 0, calibrated 80 % coverage in (0.75, 0.85). CRPS, skill and the
2025 / 2026 split are reported.

    PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/sota_a.py --stage ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import advanced_d1 as ad  # noqa: E402
from operational_d1 import (  # noqa: E402
    BASE_FEATURES,
    CALIBRATOR,
    ONI_CACHE,
    make_calibrator,
)
from plants_d1 import plant_frame  # noqa: E402

from data import nwp_derived as nd  # noqa: E402
from data.config import Settings  # noqa: E402
from data.io import read_parquet  # noqa: E402
from data.operational import NwpSpec, nwp_feature_names, obs_cutoff  # noqa: E402
from data.plants import (  # noqa: E402
    PLANT_CACHE_DIR,
    Plant,
    load_plant_series,
    load_plants,
)
from data.sources.enso import fetch_oni  # noqa: E402
from data.sources.open_meteo import NWP_MODEL  # noqa: E402
from evaluation.metrics import rmse  # noqa: E402
from evaluation.probabilistic import coverage_rate, crps_quantile  # noqa: E402
from models.d1 import (  # noqa: E402
    QUANTILES,
    WIND_BIAS,
    WIND_EARLY_STOPPING,
    WIND_PARAMS,
    block_bootstrap_skill,
    conformalize,
)

logger = logging.getLogger("sota_a")

OUT = Path("data/processed/sota_a")
PREDS = OUT / "preds"
LOG = OUT / "validation_log.jsonl"
FINAL_JSON = OUT / "final.json"
PLANT_IDS = ad.PLANT_IDS
Q3 = ad.Q3
TAUS = np.asarray(QUANTILES)
PROD_CFG: dict[str, Any] = {
    "params": dict(WIND_PARAMS),
    "es": dict(WIND_EARLY_STOPPING),
}
COVER_RANGE = (0.75, 0.85)
META = ["issue_date", "hour", "target_time", "y", "scale", "same_hour_d1"]
N_FINAL_BOOT = 2000
FINAL_BLOCK_DAYS = 7
DIR_COLS = lambda pid: [nd.col(m, nd.DIR100, pid) for m in ad.MODELS]  # noqa: E731
WS_COLS = lambda pid: [nd.col(m, nd.WIND, pid) for m in ad.MODELS]  # noqa: E731


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def val_rows(pid: str) -> tuple[pd.DataFrame, list[str]]:
    """Validation frame of ``advanced_d1`` (7158 rows) and the production features."""
    rows = pd.read_parquet(ad.rows_path(pid, "val"))
    feats = json.loads(ad.groups_path(pid, "val").read_text())["base"]
    return rows, feats


def full_path(pid: str) -> Path:
    return OUT / f"rows_full_{pid}.parquet"


def build_full(settings: Settings, plant: Plant, *, with_ext: bool) -> pd.DataFrame:
    """Production rows 2024-03..last (``advanced_d1.build_rows(groups=[])``) plus, when
    the extra-variable cache exists, the raw ext columns (direction) which may be NaN
    (the production row filter looks at the production columns only)."""
    years = [2024, 2025, 2026]
    gen = load_plant_series(plant, PLANT_CACHE_DIR)
    oni = fetch_oni(cache_path=ONI_CACHE)
    # cached files only: ``load_nwp`` refetches the current year from the API
    core = {
        m: pd.concat(
            [
                read_parquet(
                    settings.raw_dir / "open_meteo" / m / plant.id / f"{y}.parquet"
                )
                for y in years
            ],
            ignore_index=True,
        )
        for m in ad.MODELS
    }
    specs = []
    if with_ext:
        for m in ad.MODELS:
            ext = ad.read_cache(ad.raw_root(settings, m, "ext"), [plant.id], years)
            specs.append(
                NwpSpec(ext, (plant.id,), tuple((v, "", 0) for v in ad.EXT_VARS), m)
            )
    frame, _ = plant_frame(
        plant,
        gen,
        core[NWP_MODEL],
        oni,
        extra_nwp={m: core[m] for m in ad.MODELS if m != NWP_MODEL},
        nwp_specs=specs,
    )
    base_nwp = [c for m in ad.MODELS for c in nwp_feature_names(plant.id, m)]
    needed = sorted({*BASE_FEATURES, *base_nwp})
    keep = frame["y"].notna() & frame[needed].notna().all(axis=1)
    ext_cols = [c for c in DIR_COLS(plant.id) if c in frame.columns] if with_ext else []
    cols = list(
        dict.fromkeys(
            [
                "issue_date",
                "hour",
                "target_time",
                "y",
                "scale",
                "same_hour_d1",
                "clearsky_ghi",
                *needed,
                *ext_cols,
            ]
        )
    )
    return frame.loc[keep, cols].reset_index(drop=True)


def full_rows(pid: str) -> tuple[pd.DataFrame, list[str]]:
    rows = pd.read_parquet(full_path(pid))
    feats = json.loads(ad.groups_path(pid, "val").read_text())["base"]
    return rows, feats


def stage_data_full(settings: Settings, plants: list[Plant]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for plant in plants:
        ext_ready = all(
            (ad.raw_root(settings, m, "ext") / plant.id / f"{y}.parquet").exists()
            for m in ad.MODELS
            for y in (2024, 2025, 2026)
        )
        rows = build_full(settings, plant, with_ext=ext_ready)
        rows.to_parquet(full_path(plant.id))
        logger.info(
            "%s: %d rows %s..%s, ext=%s",
            plant.id,
            len(rows),
            rows["issue_date"].min().date(),
            rows["issue_date"].max().date(),
            ext_ready,
        )


def capacity_of(pid: str) -> float:
    return load_plants(Path("config/plants.toml"), [pid])[0].capacity_mw


# --------------------------------------------------------------------------- #
# Walk-forward plumbing, metrics, comparison, log
# --------------------------------------------------------------------------- #


def month_train_test(
    rows: pd.DataFrame, month: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = obs_cutoff(month)
    train = rows[
        (rows["issue_date"] >= ad.TRAIN_START) & (rows["target_time"] <= cutoff)
    ]
    test = rows[rows["issue_date"].dt.to_period("M") == month.to_period("M")]
    return train, test


def with_meta(test: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([test[META], pred.set_axis(Q3, axis=1)], axis=1)


def finish(q: np.ndarray, scale: np.ndarray, capacity: float) -> np.ndarray:
    """Sort quantiles, back to MW, clip to [0, capacity] (domain rules)."""
    return np.clip(np.sort(q, axis=1) * scale[:, None], 0.0, capacity)


def bias(preds: pd.DataFrame, capacity: float) -> pd.DataFrame:
    return ad.bias_correct(
        preds, WIND_BIAS["k"], WIND_BIAS["beta"], WIND_BIAS["mode"], capacity
    )


def pred_path(vid: str, pid: str) -> Path:
    return PREDS / f"{vid}_{pid}.parquet"


def load_pred(vid: str, pid: str) -> pd.DataFrame:
    return pd.read_parquet(pred_path(vid, pid))


def save_pred(vid: str, pid: str, df: pd.DataFrame) -> None:
    PREDS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pred_path(vid, pid))


def compare_frames(
    ref: dict[str, pd.DataFrame], var: dict[str, pd.DataFrame], level: float = 0.99
) -> dict[str, Any]:
    """``advanced_d1.compare`` on frames: pooled / per-plant relative gains of ``var``
    over ``ref`` (RMSE of q50, mean pinball) with a paired 7-day-block bootstrap."""
    plants = list(ref)
    stats = {p: ad._daily_stats(ref[p], var[p]) for p in plants}
    days = sorted(set().union(*(s.index for s in stats.values())))
    block = np.array([(d - days[0]).days // ad.BLOCK_DAYS for d in days])
    n_blocks = block.max() + 1
    cols = ["n", "se_ref", "se_var", "pin_ref", "pin_var"]
    agg = np.zeros((len(plants), n_blocks, len(cols)))
    for i, p in enumerate(plants):
        reindexed = stats[p].reindex(days).fillna(0.0)
        for j, c in enumerate(cols):
            agg[i, :, j] = np.bincount(block, reindexed[c].to_numpy(), n_blocks)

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


def log_record(rec: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {**rec, "logged_at": pd.Timestamp.now("UTC").isoformat()}
    with LOG.open("a") as handle:
        handle.write(json.dumps(rec, default=float) + "\n")


def record(
    vid: str, family: str, desc: str, cfg: dict[str, Any], seconds: dict[str, float]
) -> dict[str, Any]:
    """Score ``vid`` (stored preds) on validation, compare with production, log."""
    ref = {p: load_pred("prod_bias", p) for p in PLANT_IDS}
    var = {p: load_pred(vid, p) for p in PLANT_IDS}
    rec = {
        "id": vid,
        "family": family,
        "desc": desc,
        "cfg": cfg,
        "seconds": seconds,
        "metrics": {p: ad.metrics(var[p]) for p in PLANT_IDS},
        "vs": compare_frames(ref, var) if vid != "prod_bias" else None,
    }
    log_record(rec)
    return rec


def show(rec: dict[str, Any]) -> None:
    m = rec["metrics"]
    line = f"{rec['id']:<34} " + " ".join(
        f"{p[:4]} rmse={m[p]['rmse']:.3f} pin={m[p]['pinball']:.3f}" for p in PLANT_IDS
    )
    v = rec.get("vs")
    if v:
        per = "/".join(f"{100 * v['rmse_gain_rel'][p]:+.1f}" for p in PLANT_IDS)
        line += (
            f" | rmse {100 * v['pooled_rmse_gain']:+.2f}% "
            f"[{100 * v['pooled_rmse_ci'][0]:+.2f},"
            f"{100 * v['pooled_rmse_ci'][1]:+.2f}] "
            f"pin {100 * v['pooled_pinball_gain']:+.2f}% ({per})"
        )
    print(line, flush=True)


# --------------------------------------------------------------------------- #
# Production reference (exact reproduction)
# --------------------------------------------------------------------------- #


def prod_raw_val(pid: str) -> pd.DataFrame:
    rows, feats = val_rows(pid)
    return ad.walk_forward_val(rows, feats, PROD_CFG)


def stage_prod_val(plants: list[Plant]) -> None:
    """Production on validation (raw + bias). Check against the stored
    ``advanced_d1`` run of the same configuration (max q50 difference must be 0)."""
    for plant in plants:
        t0 = time.time()
        raw = prod_raw_val(plant.id)
        fixed = bias(raw, plant.capacity_mw)
        save_pred("prod_raw", plant.id, raw)
        save_pred("prod_bias", plant.id, fixed)
        old = ad.load_preds("bias_hour_k14_b0.5", plant.id)
        a = fixed.set_index(["issue_date", "hour"]).sort_index()
        b = old.set_index(["issue_date", "hour"]).sort_index()
        diff = float((a["q0.5"] - b.loc[a.index, "q0.5"]).abs().max())
        logger.info(
            "%s validation production: %.0fs, max |q50 - advanced_d1 log| = %g",
            plant.id,
            time.time() - t0,
            diff,
        )
        assert diff == 0.0, f"validation reproduction differs by {diff}"
    rec = record("prod_bias", "production", "production + bias (reference)", {}, {})
    show(rec)


# --------------------------------------------------------------------------- #
# Analog Ensemble
# --------------------------------------------------------------------------- #


def _grid(rows: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(day, hour, var) cube of ``cols`` and each row's day index."""
    di = pd.factorize(rows["issue_date"], sort=True)[0]
    cube = np.full((di.max() + 1, 24, len(cols)), np.nan)
    cube[di, rows["hour"].to_numpy()] = rows[cols].to_numpy(float)
    return cube, di


def ae_matrix(rows: pd.DataFrame, pid: str, *, use_dir: bool) -> dict[str, np.ndarray]:
    """Analog descriptors: wind 100 m of each model at h-1, h, h+1 (edge replicated
    from the centre where the neighbour row does not exist) and the direction unit
    vector at h. Everything is read from the row's own D+1 NWP vintage."""
    cube, di = _grid(rows, WS_COLS(pid))
    hour = rows["hour"].to_numpy()
    centre = cube[di, hour]
    prev = cube[di, np.clip(hour - 1, 0, 23)]
    nxt = cube[di, np.clip(hour + 1, 0, 23)]
    prev = np.where(np.isnan(prev) | (hour == 0)[:, None], centre, prev)
    nxt = np.where(np.isnan(nxt) | (hour == 23)[:, None], centre, nxt)
    out = {"ws": np.stack([prev, centre, nxt], axis=2), "hour": hour}
    if use_dir:
        ang = np.deg2rad(rows[DIR_COLS(pid)].to_numpy(float))
        out["dir"] = np.stack([np.sin(ang), np.cos(ang)], axis=2)
    return out


def ae_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    pid: str,
    cfg: dict[str, Any],
    capacity: float,
    tr_mat: dict[str, np.ndarray] | None = None,
    te_mat: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Raw q10/q50/q90 (MW) of the Analog Ensemble for ``test``.

    ``cfg``: ``w`` (3 model weights), ``w_win`` (weight of the +-1 h window relative to
    the hour itself), ``w_dir`` (0 = no direction), ``k``, ``hw`` (hours of day allowed
    around the target hour; 12 = unrestricted), ``center`` ('median' | 'mean')."""
    use_dir = cfg.get("w_dir", 0.0) > 0
    usable = train[train["y"].notna() & (train["scale"] > 0)]
    a = tr_mat if tr_mat is not None else ae_matrix(usable, pid, use_dir=use_dir)
    b = te_mat if te_mat is not None else ae_matrix(test, pid, use_dir=use_dir)
    sd = a["ws"][:, :, 1].std(axis=0)  # per model, from the pool (training only)
    w = np.asarray(cfg["w"], float)[:, None]  # (M, 1)
    win = np.sqrt(cfg["w_win"] / 2.0)
    coef = np.sqrt(w[:, 0]) / sd  # (M,)

    def phi(m: dict[str, np.ndarray]) -> np.ndarray:
        ws = m["ws"] * coef[None, :, None]
        ws = np.stack([ws[:, :, 0] * win, ws[:, :, 1], ws[:, :, 2] * win], axis=2)
        parts = [ws.reshape(len(ws), -1)]
        if use_dir:
            d = m["dir"] * (np.sqrt(w[:, 0] * cfg["w_dir"] / 2.0))[None, :, None]
            parts.append(d.reshape(len(d), -1))
        return np.hstack(parts)

    pa, pb = phi(a), phi(b)
    ytr = (usable["y"] / usable["scale"]).to_numpy()
    d2 = (pb**2).sum(1)[:, None] + (pa**2).sum(1)[None, :] - 2.0 * pb @ pa.T
    hdiff = np.abs(b["hour"][:, None] - a["hour"][None, :])
    hdiff = np.minimum(hdiff, 24 - hdiff)
    d2 = np.where(hdiff <= cfg["hw"], d2, np.inf)
    k = min(cfg["k"], len(ytr))
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    analogs = ytr[idx]
    q = np.quantile(analogs, TAUS, axis=1).T
    if cfg.get("center") == "mean":
        q[:, 1] = analogs.mean(axis=1)
    return pd.DataFrame(
        finish(q, test["scale"].to_numpy(), capacity), index=test.index, columns=Q3
    )


def ae_walk(
    rows: pd.DataFrame,
    pid: str,
    cfg: dict[str, Any],
    capacity: float,
    months: pd.DatetimeIndex,
) -> pd.DataFrame:
    out = []
    for month in months:
        train, test = month_train_test(rows, month)
        if test.empty or train.empty:
            continue
        out.append(with_meta(test, ae_predict(train, test, pid, cfg, capacity)))
    return pd.concat(out, ignore_index=True)


def _ae_task(task: dict[str, Any]) -> tuple[str, str, pd.DataFrame, float]:
    t0 = time.time()
    rows, _ = val_rows(task["plant"])
    cap = capacity_of(task["plant"])
    raw = ae_walk(rows, task["plant"], task["cfg"], cap, ad.WARMUP_MONTHS)
    return task["id"], task["plant"], raw, time.time() - t0


def ae_specs(n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Random search space of the Analog Ensemble (declared before running)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        w = rng.dirichlet(np.ones(3) * 2.0)
        cfg = {
            "w": [round(float(x) * 3, 3) for x in w],
            "w_win": float(rng.choice([0.0, 0.5, 1.0])),
            "w_dir": float(rng.choice([0.0, 0.0, 0.5, 1.0, 2.0])),
            "k": int(rng.choice([10, 20, 40, 80, 150])),
            "hw": int(rng.choice([0, 1, 2, 12])),
            "center": str(rng.choice(["median", "mean"])),
        }
        out.append(
            {
                "id": f"ae{i:03d}",
                "cfg": cfg,
                "desc": "analog ensemble " + json.dumps(cfg),
            }
        )
    return out


def run_ae(specs: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    tasks = [{**s, "plant": p} for s in specs for p in PLANT_IDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_ae_task, tasks))
    secs: dict[str, dict[str, float]] = {}
    for vid, pid, raw, sec in results:
        save_pred(f"{vid}_raw", pid, raw)
        save_pred(vid, pid, bias(raw, capacity_of(pid)))
        secs.setdefault(vid, {})[pid] = round(sec, 1)
    recs = []
    for s in specs:
        for suffix, label in (("_raw", "raw"), ("", "+bias")):
            recs.append(
                record(
                    s["id"] + suffix,
                    "ae",
                    f"{s['desc']} [{label}]",
                    s["cfg"],
                    secs[s["id"]],
                )
            )
    return recs


# --------------------------------------------------------------------------- #
# Deep models (PyTorch): shared data pipeline
# --------------------------------------------------------------------------- #

HOR = 24
GAP = 25  # first target hour: 25 h after the last observed hour (D-1 23:00)
PAD = 200  # hours of past kept before the first target (>= max input length + GAP)
NN_COV = [
    "nwp_shortwave_radiation",
    "nwp_wind_speed_100m",
    "nwp_cloud_cover",
    "nwp_temperature_2m",
    "nwp_shortwave_radiation_next",
]


def nn_cov_cols(pid: str) -> list[str]:
    """Future covariates: 5 NWP variables x 3 models + clear-sky GHI + calendar."""
    cols = []
    for tag in ("", "ifs_", "icon_"):
        for base in NN_COV:
            cols.append(base.replace("nwp_", f"nwp_{tag}", 1) + f"_{pid}")
    return cols + ["clearsky_ghi", "doy_sin", "doy_cos", "dow", "hol_today"]


class Timeline:
    """Hourly arrays of covariates / targets / generation of one plant, indexed by time,
    from which any 24 h target window and its past (cut = first target - 25 h) is
    cut."""

    def __init__(self, rows: pd.DataFrame, gen: pd.Series, pid: str, cutoff_end=None):
        cov = nn_cov_cols(pid)
        t = pd.DatetimeIndex(rows["target_time"])
        start, end = t.min() - pd.Timedelta(hours=PAD), t.max()
        self.idx = pd.date_range(start, end, freq="1h")
        self.pos = pd.Series(np.arange(len(self.idx)), index=self.idx)
        p = self.pos.reindex(t).to_numpy()
        n, f = len(self.idx), len(cov) + 2
        self.F = np.full((n, f), np.nan)
        self.F[p, : len(cov)] = rows[cov].to_numpy(float)
        hour = rows["hour"].to_numpy()
        self.F[p, len(cov)] = np.sin(2 * np.pi * hour / 24)
        self.F[p, len(cov) + 1] = np.cos(2 * np.pi * hour / 24)
        self.Y = np.full(n, np.nan)
        self.Y[p] = rows["y"].to_numpy(float)
        self.S = np.full(n, np.nan)
        self.S[p] = rows["scale"].to_numpy(float)
        g = gen.reindex(self.idx)
        self.G = g.fillna(0.0).to_numpy(float)
        hod = self.idx.hour.to_numpy()
        self.tod = np.stack(
            [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], 1
        )
        self.hod = hod
        self.n_cov = f

    def windows(self, starts: np.ndarray, length: int) -> dict[str, np.ndarray]:
        """Samples starting at integer positions ``starts`` (first target hour)."""
        ar = np.arange(HOR)
        w = starts[:, None] + ar[None, :]
        y, s = self.Y[w], self.S[w]
        scale = np.nanmedian(np.where(np.isfinite(s), s, np.nan), axis=1)
        last = starts - GAP
        pw = last[:, None] - np.arange(length - 1, -1, -1)[None, :]
        return {
            "fut": self.F[w],  # (n, 24, F) raw, NaN where missing
            "y": y / scale[:, None],
            "ym": np.isfinite(y) & np.isfinite(self.F[w]).all(axis=2),
            "past": self.G[pw] / scale[:, None],
            "ptod": self.tod[pw],
            "scale": scale,
            "last_obs_pos": last,
        }


def train_starts(
    tl: Timeline, rows: pd.DataFrame, cutoff: pd.Timestamp, stride: int
) -> np.ndarray:
    """Window starts with 24 targets all <= ``cutoff`` and >= 12 valid hours."""
    first = tl.pos[pd.DatetimeIndex(rows["target_time"]).min()]
    last = tl.pos[min(cutoff, tl.idx[-1])] - HOR + 1
    cand = np.arange(first, last + 1)
    cand = cand[(tl.hod[cand] % stride) == 0]
    ok = tl.windows(cand, 1)["ym"].sum(axis=1) >= 12
    return cand[ok]


def eval_starts(tl: Timeline, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """One window per issue day D (first target D+1 00:00); returns starts and each
    test row's window index."""
    days = pd.DatetimeIndex(sorted(test["issue_date"].unique()))
    tz = tl.idx.tz
    first_t = (days + pd.Timedelta(days=1)).tz_localize(tz)
    starts = tl.pos.reindex(first_t).to_numpy()
    keep = np.isfinite(starts)
    di = (
        pd.Series(np.arange(len(days)), index=days)
        .reindex(test["issue_date"])
        .to_numpy()
    )
    return starts[keep].astype(int), di


# --------------------------------------------------------------------------- #
# Deep models: architectures
# --------------------------------------------------------------------------- #


def _torch():
    import torch

    return torch


def build_net(kind: str, hp: dict[str, Any], n_fut: int):
    torch = _torch()
    nn, fn = torch.nn, torch.nn.functional

    class NHiTSBlock(nn.Module):
        def __init__(self, length: int, pool: int, freq: int) -> None:
            super().__init__()
            self.length, self.freq = length, freq
            self.pool = nn.MaxPool1d(pool, pool, ceil_mode=True)
            n_in = -(-length // pool) + HOR * n_fut
            self.n_back = max(length // freq, 2)
            self.n_fore = -(-HOR // freq)
            h, drop = hp["hidden"], hp["dropout"]
            layers: list[Any] = []
            for i in range(hp["layers"]):
                layers += [
                    nn.Linear(n_in if i == 0 else h, h),
                    nn.ReLU(),
                    nn.Dropout(drop),
                ]
            self.mlp = nn.Sequential(*layers)
            self.back = nn.Linear(h, self.n_back)
            self.fore = nn.Linear(h, self.n_fore * 3)

        def forward(self, resid, fut):
            z = self.pool(resid.unsqueeze(1)).squeeze(1)
            h = self.mlp(torch.cat([z, fut.flatten(1)], dim=1))
            back = fn.interpolate(
                self.back(h).unsqueeze(1), size=self.length, mode="linear"
            ).squeeze(1)
            fore = self.fore(h).view(-1, self.n_fore, 3).transpose(1, 2)
            fore = fn.interpolate(fore, size=HOR, mode="linear").transpose(1, 2)
            return back, fore

    class NHiTS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                NHiTSBlock(hp["length"], pl, fr)
                for pl, fr in zip(hp["pools"], hp["freqs"], strict=True)
            )

        def forward(self, past, ptod, fut):
            resid, out = past, 0.0
            for blk in self.blocks:
                back, fore = blk(resid, fut)
                resid = resid - back
                out = out + fore
            return out

    class GRN(nn.Module):
        def __init__(self, d_in: int, d_hid: int, d_out: int, drop: float) -> None:
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(d_in, d_hid), nn.Linear(d_hid, d_hid)
            self.glu = nn.Linear(d_hid, 2 * d_out)
            self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
            self.norm, self.drop = nn.LayerNorm(d_out), nn.Dropout(drop)

        def forward(self, x):
            h = self.fc2(fn.elu(self.fc1(x)))
            return self.norm(self.skip(x) + fn.glu(self.glu(self.drop(h)), dim=-1))

    class VSN(nn.Module):
        """Variable selection: scalar inputs -> d-dim embeddings, softmax weights from a
        GRN on the flattened embeddings, one GRN shared by the variables."""

        def __init__(self, n_vars: int, d: int, drop: float) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(n_vars, d) * 0.5)
            self.b = nn.Parameter(torch.zeros(n_vars, d))
            self.sel = GRN(n_vars * d, d, n_vars, drop)
            self.var = GRN(d, d, d, drop)

        def forward(self, x):  # (B, T, n)
            e = x.unsqueeze(-1) * self.w + self.b
            wt = torch.softmax(self.sel(e.flatten(2)), dim=-1)
            return (self.var(e) * wt.unsqueeze(-1)).sum(dim=2)

    class Gate(nn.Module):
        def __init__(self, d: int, drop: float) -> None:
            super().__init__()
            self.glu, self.norm, self.drop = (
                nn.Linear(d, 2 * d),
                nn.LayerNorm(d),
                nn.Dropout(drop),
            )

        def forward(self, x, skip):
            return self.norm(skip + fn.glu(self.glu(self.drop(x)), dim=-1))

    class TFT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d, drop = hp["d"], hp["dropout"]
            self.vsn_p, self.vsn_f = VSN(3, d, drop), VSN(n_fut, d, drop)
            self.enc, self.dec = (
                nn.LSTM(d, d, batch_first=True),
                nn.LSTM(d, d, batch_first=True),
            )
            self.g1, self.enrich = Gate(d, drop), GRN(d, d, d, drop)
            self.attn = nn.MultiheadAttention(
                d, hp["heads"], dropout=drop, batch_first=True
            )
            self.g2, self.ff, self.g3 = Gate(d, drop), GRN(d, d, d, drop), Gate(d, drop)
            self.out = nn.Linear(d, 3)

        def forward(self, past, ptod, fut):
            pe = self.vsn_p(torch.cat([past.unsqueeze(-1), ptod], dim=-1))
            fe = self.vsn_f(fut)
            he, state = self.enc(pe)
            hd, _ = self.dec(fe, state)
            seq_in, seq_out = torch.cat([pe, fe], 1), torch.cat([he, hd], 1)
            x = self.enrich(self.g1(seq_out, seq_in))
            n = x.shape[1]
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            a, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
            x = self.ff(self.g2(a, x))
            x = self.g3(x, seq_in)
            return self.out(x[:, -HOR:])

    return NHiTS() if kind == "nhits" else TFT()


def pinball_t(pred, y, mask):
    torch = _torch()
    e = y.unsqueeze(-1) - pred
    taus = torch.tensor(QUANTILES, dtype=pred.dtype)
    loss = torch.maximum(taus * e, (taus - 1.0) * e).mean(-1)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def to_tensors(
    w: dict[str, np.ndarray], mu: np.ndarray, sd: np.ndarray
) -> dict[str, Any]:
    torch = _torch()
    fut = np.where(np.isfinite(w["fut"]), (w["fut"] - mu) / sd, 0.0)
    return {
        "past": torch.tensor(w["past"], dtype=torch.float32),
        "ptod": torch.tensor(w["ptod"], dtype=torch.float32),
        "fut": torch.tensor(fut, dtype=torch.float32),
        "y": torch.tensor(np.nan_to_num(w["y"]), dtype=torch.float32),
        "m": torch.tensor(w["ym"], dtype=torch.float32),
    }


def fit_net(
    kind: str,
    hp: dict[str, Any],
    tr: dict[str, Any],
    va: dict[str, Any] | None,
    *,
    seed: int,
    epochs: int | None,
) -> tuple[Any, int]:
    """Train; with ``va`` returns the best epoch (early stopping), else ``epochs``."""
    torch = _torch()
    torch.manual_seed(seed)
    net = build_net(kind, hp, tr["fut"].shape[2])
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    n = len(tr["y"])
    gen = torch.Generator().manual_seed(seed)
    best, best_ep, bad = float("inf"), 0, 0
    max_ep = epochs if epochs else hp["max_epochs"]
    for ep in range(1, max_ep + 1):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, hp["batch"]):
            b = perm[i : i + hp["batch"]]
            if len(b) < 2:
                continue
            opt.zero_grad()
            pred = net(tr["past"][b], tr["ptod"][b], tr["fut"][b])
            loss = pinball_t(pred, tr["y"][b], tr["m"][b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if va is not None and epochs is None:
            net.eval()
            with torch.no_grad():
                v = float(
                    pinball_t(net(va["past"], va["ptod"], va["fut"]), va["y"], va["m"])
                )
            if v < best - 1e-6:
                best, best_ep, bad = v, ep, 0
            else:
                bad += 1
                if bad >= hp["patience"]:
                    break
    return net, (best_ep or max_ep)


def predict_net(net, te: dict[str, Any]) -> np.ndarray:
    torch = _torch()
    net.eval()
    with torch.no_grad():
        return net(te["past"], te["ptod"], te["fut"]).numpy()


_STATE: dict[tuple[str, str], tuple[pd.DataFrame, Timeline, float]] = {}


def nn_state(pid: str, split: str, length: int):
    key = (pid, split)
    if key not in _STATE:
        rows, _ = val_rows(pid) if split == "val" else full_rows(pid)
        gen = load_plant_series(
            next(iter(load_plants(Path("config/plants.toml"), [pid]))), PLANT_CACHE_DIR
        )
        if split == "val":
            gen = gen[gen.index <= ad.VAL_END]
        _STATE[key] = (rows, Timeline(rows, gen, pid), capacity_of(pid))
    return _STATE[key]


def _prep(pid: str, split: str, month: pd.Timestamp, hp: dict[str, Any]):
    """Tensors of one plant for the month's refit: windows ending at the cut, a
    fit / early-stopping split (last 28 days), and the aligned evaluation windows."""
    rows, tl, cap = nn_state(pid, split, hp["length"])
    train, test = month_train_test(rows, month)
    cutoff = obs_cutoff(month)
    starts = train_starts(tl, train, cutoff, hp["stride"])
    span = (train["target_time"].max() - train["target_time"].min()).days
    hold = max(5, min(28, span // 4))
    cut = cutoff - pd.Timedelta(days=hold)
    s_fit = starts[tl.idx[starts + HOR - 1] <= cut]
    s_val = starts[tl.idx[starts] > cut]
    wf, wv, wa = (tl.windows(s, hp["length"]) for s in (s_fit, s_val, starts))
    used = np.unique((starts[:, None] + np.arange(HOR))[wa["ym"]])
    mu, sd = np.nanmean(tl.F[used], axis=0), np.nanstd(tl.F[used], axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    ev, di = eval_starts(tl, test)
    return {
        "fit": to_tensors(wf, mu, sd),
        "val": to_tensors(wv, mu, sd),
        "all": to_tensors(wa, mu, sd),
        "te": to_tensors(tl.windows(ev, hp["length"]), mu, sd),
        "di": di,
        "test": test,
        "cap": cap,
    }


def _flagged(t: dict[str, Any], flag: float) -> dict[str, Any]:
    """Plant indicator as one more known-future channel (pooled models)."""
    torch = _torch()
    col = torch.full((*t["fut"].shape[:2], 1), flag)
    return {**t, "fut": torch.cat([t["fut"], col], dim=2)}


def _stack(parts: list[dict[str, Any]]) -> dict[str, Any]:
    torch = _torch()
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def nn_month(
    pids: list[str], split: str, month: pd.Timestamp, kind: str, hp: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """Raw q10/q50/q90 for the issue days of ``month``. Probe (seed 0, last 28 days as
    early-stopping set) for the epoch count, then ``seeds`` refits on the whole window.
    ``hp['pooled']``: one model trained on the windows of all ``pids`` (plant flag as an
    extra covariate; each plant standardised with its own training statistics)."""
    _torch().set_num_threads(1)
    prep = {pid: _prep(pid, split, month, hp) for pid in pids}
    pooled = bool(hp.get("pooled")) and len(pids) > 1
    if pooled:
        for i, pid in enumerate(pids):
            prep[pid] = {
                k: (_flagged(v, float(i)) if k in ("fit", "val", "all", "te") else v)
                for k, v in prep[pid].items()
            }
    out = {}
    for group in [pids] if pooled else [[p] for p in pids]:
        t_fit, t_val, t_all = (
            _stack([prep[p][k] for p in group]) for k in ("fit", "val", "all")
        )
        _, best = fit_net(kind, hp, t_fit, t_val, seed=0, epochs=None)
        epochs = max(5, int(round(best * 1.1)))
        nets = [
            fit_net(kind, hp, t_all, None, seed=1 + s, epochs=epochs)[0]
            for s in range(hp["seeds"])
        ]
        for pid in group:
            q = np.mean([predict_net(n, prep[pid]["te"]) for n in nets], axis=0)
            test = prep[pid]["test"]
            qrow = q[prep[pid]["di"], test["hour"].to_numpy()]
            res = finish(qrow, test["scale"].to_numpy(), prep[pid]["cap"])
            df = with_meta(test, pd.DataFrame(res, index=test.index))
            df.attrs["epochs"] = epochs
            out[pid] = df
    return out


def _nn_task(task: dict[str, Any]):
    t0 = time.time()
    dfs = nn_month(
        task["plants"],
        task["split"],
        pd.Timestamp(task["month"]),
        task["kind"],
        task["hp"],
    )
    return task["id"], task["month"], dfs, time.time() - t0


def nn_tasks(
    sid: str, kind: str, hp: dict[str, Any], pids: list[str], split: str, months
) -> list[dict[str, Any]]:
    groups = [pids] if hp.get("pooled") else [[p] for p in pids]
    return [
        {
            "id": sid,
            "plants": g,
            "split": split,
            "month": str(m.date()),
            "kind": kind,
            "hp": hp,
        }
        for g in groups
        for m in months
    ]


def nn_hp_specs(
    kind: str, n: int, seed: int, pooled: bool = False
) -> list[dict[str, Any]]:
    """Random search space (declared before running); same config for both plants."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        hp: dict[str, Any] = {
            "length": int(rng.choice([72, 168] if kind == "nhits" else [48, 96])),
            "stride": int(rng.choice([3, 24])),
            "lr": float(rng.choice([1e-3, 3e-3])),
            "wd": float(rng.choice([1e-4, 1e-2])),
            "dropout": float(rng.choice([0.1, 0.3])),
            "batch": 64,
            "max_epochs": 60,
            "patience": 10,
            "seeds": 3,
            **({"pooled": True} if pooled else {}),
        }
        if kind == "nhits":
            hp |= {
                "hidden": int(rng.choice([64, 128])),
                "layers": 2,
                "pools": [int(x) for x in rng.choice([[12, 4, 1], [24, 6, 1]])],
                "freqs": [8, 4, 1],
            }
        else:
            hp |= {"d": int(rng.choice([16, 32])), "heads": int(rng.choice([2, 4]))}
        out.append(
            {
                "id": f"{kind}{i:02d}{'p' if pooled else ''}",
                "kind": kind,
                "cfg": hp,
                "desc": f"{kind} " + json.dumps(hp),
            }
        )
    return out


def run_nn(specs: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    tasks = [
        t
        for s in specs
        for t in nn_tasks(
            s["id"], s["kind"], s["cfg"], list(PLANT_IDS), "val", ad.WARMUP_MONTHS
        )
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_nn_task, tasks))
    parts: dict[tuple[str, str], list[pd.DataFrame]] = {}
    secs: dict[tuple[str, str], float] = {}
    for vid, _, dfs, sec in results:
        for pid, df in dfs.items():
            parts.setdefault((vid, pid), []).append(df)
            secs[(vid, pid)] = secs.get((vid, pid), 0.0) + sec / len(dfs)
    recs = []
    for s in specs:
        for pid in PLANT_IDS:
            raw = pd.concat(parts[(s["id"], pid)], ignore_index=True)
            save_pred(f"{s['id']}_raw", pid, raw)
            save_pred(s["id"], pid, bias(raw, capacity_of(pid)))
        sec = {p: round(secs[(s["id"], p)], 1) for p in PLANT_IDS}
        for suffix, label in (("_raw", "raw"), ("", "+bias")):
            recs.append(
                record(
                    s["id"] + suffix, s["kind"], f"{s['desc']} [{label}]", s["cfg"], sec
                )
            )
    return recs


# --------------------------------------------------------------------------- #
# Mixtures
# --------------------------------------------------------------------------- #


def blend(prod: pd.DataFrame, cand: pd.DataFrame, w: float) -> pd.DataFrame:
    """(1-w) production + w candidate, quantile by quantile (rows of both)."""
    keys = ["issue_date", "hour"]
    a, b = prod.set_index(keys).sort_index(), cand.set_index(keys).sort_index()
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx], b.loc[idx]
    out = a.copy()
    q = (1 - w) * a[Q3].to_numpy() + w * b[Q3].to_numpy()
    out[Q3] = np.sort(q, axis=1)
    return out.reset_index()


BLEND_W = (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)


def mean_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Quantile-wise mean of several predictions (equal weights)."""
    out = frames[0]
    for i, f in enumerate(frames[1:], start=1):
        out = blend(out, f, 1.0 / (i + 1))
    return out


def stage_blend(cands: list[str]) -> list[dict[str, Any]]:
    """Mixtures ``(1-w) production + w candidate``; a candidate ``a+b`` is the mean of
    ``a`` and ``b``."""
    recs = []
    for cid in cands:
        ids = cid.split("+")
        for w in BLEND_W:
            vid = f"mix_{cid}_w{w}"
            for p in PLANT_IDS:
                cand = mean_frames([load_pred(i, p) for i in ids])
                save_pred(vid, p, blend(load_pred("prod_bias", p), cand, w))
            rec = record(
                vid,
                "mix",
                f"(1-{w}) production + {w} x mean({', '.join(ids)})",
                {"cand": ids, "w": w},
                {},
            )
            show(rec)
            recs.append(rec)
    return recs


# --------------------------------------------------------------------------- #
# Final test
# --------------------------------------------------------------------------- #


def paired_ci(
    blocks: np.ndarray, la: np.ndarray, lb: np.ndarray, *, root: bool, level: float
) -> tuple[float, float, float]:
    """Gain of b over a (mean loss_a - loss_b, or in RMSE units), paired block bootstrap
    at two-sided ``level`` (2000 draws, seed 0)."""
    unique, inv = np.unique(blocks, return_inverse=True)
    n = np.bincount(inv)
    sa, sb = np.bincount(inv, la), np.bincount(inv, lb)
    agg = np.sqrt if root else (lambda x: x)
    point = agg(sa.sum() / n.sum()) - agg(sb.sum() / n.sum())
    draws = np.random.default_rng(0).integers(
        0, len(unique), (N_FINAL_BOOT, len(unique))
    )
    boot = agg(sa[draws].sum(1) / n[draws].sum(1)) - agg(
        sb[draws].sum(1) / n[draws].sum(1)
    )
    lo, hi = np.percentile(boot, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(point), float(lo), float(hi)


def pin_rows(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    return ad.pinball(y, q)


def evaluate_final(
    plant: Plant, raws: dict[str, pd.DataFrame], n_finalists: int
) -> dict[str, Any]:
    """Metrics per variant (first = production) with paired gains over production.
    CI levels: ``ci95`` (single comparison) and ``ci_bonf`` (95 % / n_finalists)."""
    import multi_nwp as mn

    names = list(raws)
    cal = {
        n: conformalize(r, make_calibrator(CALIBRATOR[plant.tech]))
        for n, r in raws.items()
    }
    keys = [c.set_index(["issue_date", "hour"]).index for c in cal.values()]
    common = keys[0]
    for k in keys[1:]:
        common = common.intersection(k)
    frames = {
        n: mn.scored(c.set_index(["issue_date", "hour"]).loc[common].reset_index())
        for n, c in cal.items()
    }
    ref = frames[names[0]]
    y = ref["y"].to_numpy()
    days = ref["issue_date"].to_numpy()
    blocks7 = (
        (ref["issue_date"] - ref["issue_date"].min()).dt.days // FINAL_BLOCK_DAYS
    ).to_numpy()
    persistence = ref["same_hour_d1"].to_numpy()
    qa = ref[Q3].to_numpy()
    level_b = 1 - 0.05 / n_finalists
    out: dict[str, Any] = {
        "n_hours": len(ref),
        "n_days": int(ref["issue_date"].nunique()),
        "variants": {},
    }
    for name in names:
        f = frames[name]
        q = f[Q3].to_numpy()
        skill, slo, shi = block_bootstrap_skill(y, q[:, 1], persistence, days)
        entry: dict[str, Any] = {
            "rmse": rmse(y, q[:, 1]),
            "mae": float(np.mean(np.abs(y - q[:, 1]))),
            "skill": skill,
            "skill_ci": [slo, shi],
            "pinball": float(pin_rows(y, q).mean()),
            "crps_mw": crps_quantile(y, q, QUANTILES),
            "cover": coverage_rate(y, f["conf_lo"].to_numpy(), f["conf_hi"].to_numpy()),
            "cover_raw": coverage_rate(y, q[:, 0], q[:, 2]),
            "width_mw": float(np.mean(f["conf_hi"] - f["conf_lo"])),
        }
        if name != names[0]:
            se_a, se_b = (y - qa[:, 1]) ** 2, (y - q[:, 1]) ** 2
            pa, pb = pin_rows(y, qa), pin_rows(y, q)
            for tag, lvl in (("ci95", 0.95), ("ci_bonf", level_b)):
                entry[f"gain_rmse_{tag}"] = paired_ci(
                    blocks7, se_a, se_b, root=True, level=lvl
                )
                entry[f"gain_pinball_{tag}"] = paired_ci(
                    blocks7, pa, pb, root=False, level=lvl
                )
            entry["gain_rmse_dayblocks_bonf"] = paired_ci(
                days, se_a, se_b, root=True, level=level_b
            )
            entry["gain_rmse_rel_pct"] = [
                100 * g / rmse(y, qa[:, 1]) for g in entry["gain_rmse_ci_bonf"]
            ]
            entry["gain_rmse_by_year"] = {
                int(yr): float(rmse(y[m], qa[m, 1]) - rmse(y[m], q[m, 1]))
                for yr in sorted(ref["issue_date"].dt.year.unique())
                if (m := (ref["issue_date"].dt.year == yr).to_numpy()).any()
            }
            entry["gain_pinball_by_year"] = {
                int(yr): float(pa[m].mean() - pb[m].mean())
                for yr in sorted(ref["issue_date"].dt.year.unique())
                if (m := (ref["issue_date"].dt.year == yr).to_numpy()).any()
            }
        out["variants"][name] = entry
    return out


def final_verdict(per_plant: dict[str, dict], names: list[str]) -> dict[str, Any]:
    out = {}
    for name in names[1:]:
        checks = {}
        for pid, res in per_plant.items():
            v = res["variants"][name]
            checks[pid] = {
                "rmse_gain_ci_gt0": v["gain_rmse_ci_bonf"][1] > 0,
                "pinball_not_worse": v["gain_pinball_ci_bonf"][2] >= 0,
                "cover_in_range": COVER_RANGE[0] < v["cover"] < COVER_RANGE[1],
            }
        out[name] = {
            "pass": all(all(c.values()) for c in checks.values()),
            "plants": checks,
        }
    return out


def month_range(rows: pd.DataFrame) -> pd.DatetimeIndex:
    last = rows["issue_date"].max().to_period("M").to_timestamp()
    return pd.date_range(ad.FINAL_WARMUP, last, freq="MS")


def final_nn(
    spec: dict[str, Any], pids: list[str], months, workers: int
) -> dict[str, pd.DataFrame]:
    """Raw walk-forward of a deep finalist over the final period, for all plants."""
    tasks = nn_tasks(spec["id"], spec["family"], spec["cfg"], pids, "full", months)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_nn_task, tasks))
    return {
        pid: pd.concat([r[2][pid] for r in results if pid in r[2]], ignore_index=True)
        for pid in pids
    }


def prod_full(
    plant: Plant, rows: pd.DataFrame, feats: list[str], months: pd.DatetimeIndex
) -> pd.DataFrame:
    """Production (raw + bias) over the final period, checked against the log of the
    promoted model (``advanced_d1`` final_cand): max |q50 difference| must be 0."""
    path = OUT / f"prod_full_{plant.id}.parquet"
    if path.exists():
        prod = pd.read_parquet(path)
    else:
        prod = bias(
            ad.walk_forward_val(rows, feats, PROD_CFG, months), plant.capacity_mw
        )
        prod.to_parquet(path)
    log = pd.read_parquet(ad.OUT / f"final_cand_{plant.id}.parquet")
    a = prod.set_index(["issue_date", "hour"]).sort_index()
    b = log.set_index(["issue_date", "hour"]).sort_index()
    diff = float((a["q0.5"] - b.loc[a.index, "q0.5"]).abs().max())
    logger.info(
        "%s production reproduction: %d rows vs %d in the log, max |q50 - log| = %g",
        plant.id,
        len(a),
        len(b),
        diff,
    )
    assert diff == 0.0 and len(a) == len(b), f"reproduction differs by {diff}"
    return prod


def stage_repro(plants: list[Plant]) -> None:
    for plant in plants:
        rows, feats = full_rows(plant.id)
        t0 = time.time()
        prod_full(plant, rows, feats, month_range(rows))
        logger.info("%s: %.0fs", plant.id, time.time() - t0)


def stage_final(plants: list[Plant], workers: int, dry: bool) -> None:
    sel = json.loads((OUT / "finalists.json").read_text())
    finalists = sel["finalists"]  # [{id, family, cfg, bias, blend_with?, w?}]
    if not dry and FINAL_JSON.exists():
        raise SystemExit(f"{FINAL_JSON} exists: the final test runs once and was run")
    names = ["prod", *[f["id"] for f in finalists]]
    pids = [p.id for p in plants]
    nn_raw: dict[str, dict[str, pd.DataFrame]] = {}
    for f in finalists:  # deep bases are trained once for all plants (pooled models)
        for base in f["bases"]:
            if base["family"] != "ae" and base["id"] not in nn_raw:
                t1 = time.time()
                months = month_range(full_rows(pids[0])[0])
                nn_raw[base["id"]] = final_nn(base, pids, months, workers)
                logger.info("%s: %.0fs", base["id"], time.time() - t1)
    per_plant: dict[str, Any] = {}
    seconds: dict[str, Any] = {}
    for plant in plants:
        rows, feats = full_rows(plant.id)
        months = month_range(rows)
        t0 = time.time()
        prod = prod_full(plant, rows, feats, months)
        seconds[plant.id] = {"prod": round(time.time() - t0, 1)}
        raws = {"prod": prod}
        bases: dict[str, pd.DataFrame] = {}
        for f in finalists:
            t1 = time.time()
            for base in f["bases"]:
                if base["id"] not in bases:
                    raw = (
                        ae_walk(rows, plant.id, base["cfg"], plant.capacity_mw, months)
                        if base["family"] == "ae"
                        else nn_raw[base["id"]][plant.id]
                    )
                    bases[base["id"]] = (
                        bias(raw, plant.capacity_mw) if base["bias"] else raw
                    )
            cand = mean_frames([bases[b["id"]] for b in f["bases"]])
            raws[f["id"]] = blend(prod, cand, f["w"])
            seconds[plant.id][f["id"]] = round(time.time() - t1, 1)
        per_plant[plant.id] = evaluate_final(plant, raws, len(finalists))
        for n, df in raws.items():
            df.drop(
                columns=[c for c in df.columns if c.startswith("nwp_")], errors="ignore"
            ).to_parquet(OUT / f"final_{n}_{plant.id}.parquet")
    verdict = final_verdict(per_plant, names)
    payload = {
        "dry": dry,
        "finalists": finalists,
        "n_finalists": len(finalists),
        "criterion": "RMSE gain CI (Bonferroni over finalists) > 0, pinball gain CI "
        "upper >= 0, "
        f"calibrated 80% coverage in {COVER_RANGE}, in both plants",
        "results": per_plant,
        "seconds": seconds,
        "verdict": verdict,
        "run_at": pd.Timestamp.now("UTC").isoformat(),
    }
    (OUT / ("final_dry.json" if dry else "final.json")).write_text(
        json.dumps(payload, indent=1, default=float)
    )
    print(json.dumps(verdict, indent=1))


# --------------------------------------------------------------------------- #
# Selection of the finalists and the log
# --------------------------------------------------------------------------- #

LOG_MD = Path("docs/results/sota_tournament_a_log.md")


def read_log() -> dict[str, dict[str, Any]]:
    """Latest record of every variant id (re-runs of an id overwrite, same numbers)."""
    out: dict[str, dict[str, Any]] = {}
    for line in LOG.read_text().splitlines():
        rec = json.loads(line)
        out[rec["id"]] = rec
    return out


def family_tag(rec: dict[str, Any]) -> str:
    if rec["family"] == "ae":
        return "ae_dir" if rec["cfg"].get("w_dir", 0) > 0 else "ae_ws"
    return rec["family"]


def best_by_family(log: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per family (ae_ws, ae_dir, nhits, tft) the bias-corrected variant with the best
    pooled relative pinball gain over production (the declared in-family rule)."""
    best: dict[str, dict[str, Any]] = {}
    for rec in log.values():
        if rec["family"] not in ("ae", "nhits", "tft") or rec["id"].endswith("_raw"):
            continue
        tag = family_tag(rec)
        if tag not in best or (
            rec["vs"]["pooled_pinball_gain"] > best[tag]["vs"]["pooled_pinball_gain"]
        ):
            best[tag] = rec
    return best


def qualifies(rec: dict[str, Any]) -> bool:
    v = rec["vs"]
    return all(g > 0 for g in v["rmse_gain_rel"].values()) and (
        v["pooled_pinball_gain"] >= 0
    )


def stage_select(final_dir_ok: bool) -> None:
    """Write ``finalists.json``: up to 2, best pooled validation RMSE gain, one per
    category (standalone | mix with production | production-free ensemble), RMSE
    gain > 0 in both plants and pooled pinball gain >= 0. ``ae_dir`` keys are skipped
    unless ``final_dir_ok`` (parsimony: needs the extra direction data)."""
    log = read_log()
    fam = best_by_family(log)
    mixes = [r for r in log.values() if r["family"] == "mix"]
    pool: list[tuple[str, dict[str, Any], list[str]]] = []
    for tag, rec in fam.items():
        pool.append((tag, rec, [rec["id"]]))
    for rec in mixes:
        ids = rec["cfg"]["cand"]
        tags = sorted({family_tag(log[i]) for i in ids})
        key = "mix:" + "+".join(tags) + ("|pure" if rec["cfg"]["w"] >= 1.0 else "")
        pool.append((key, rec, ids))
    # best weight per mixture family (pooled pinball), standalone as they are
    best: dict[str, tuple[dict[str, Any], list[str]]] = {}
    for key, rec, ids in pool:
        cur = best.get(key)
        if cur is None or (
            rec["vs"]["pooled_pinball_gain"] > cur[0]["vs"]["pooled_pinball_gain"]
        ):
            best[key] = (rec, ids)
    ranked = sorted(
        best.items(), key=lambda kv: kv[1][0]["vs"]["pooled_rmse_gain"], reverse=True
    )
    finalists: list[dict[str, Any]] = []
    seen: set[str] = set()
    table = []
    for key, (rec, ids) in ranked:
        bases_tags = set(key.removeprefix("mix:").removesuffix("|pure").split("+"))
        cat = "pure" if key.endswith("|pure") else key.split(":")[0]
        ok = qualifies(rec) and cat not in seen
        if "ae_dir" in bases_tags and not final_dir_ok:
            ok = False
        table.append((key, rec["id"], rec["vs"]["pooled_rmse_gain"], ok))
        if ok and len(finalists) < 2:
            seen.add(cat)
            w = rec["cfg"]["w"] if rec["family"] == "mix" else 1.0
            finalists.append(
                {
                    "id": rec["id"],
                    "family": key,
                    "w": w,
                    "bases": [
                        {
                            "id": i,
                            "family": log[i]["family"],
                            "cfg": log[i]["cfg"],
                            "bias": True,
                        }
                        for i in ids
                    ],
                    "validation": rec["vs"],
                }
            )
    payload = {
        "rule": "top-2 by pooled validation RMSE gain over production, distinct base "
        "families, RMSE gain > 0 in both plants and pooled pinball gain >= 0",
        "ranking": table,
        "finalists": finalists,
        "selected_at": pd.Timestamp.now("UTC").isoformat(),
    }
    (OUT / "finalists.json").write_text(json.dumps(payload, indent=1, default=float))
    for row in table:
        print(row)
    print("finalists:", [f["id"] for f in finalists])


def stage_log() -> None:
    log = read_log()
    n_total = sum(1 for _ in LOG.read_text().splitlines())
    lines = [
        "# Torneio A (D+1 eólico): log de validação 2024 de todas as variantes",
        "",
        f"Gerado por `scripts/experiments/sota_a.py --stage log` a partir de `{LOG}` "
        f"({len(log)} variantes distintas, {n_total} registros; nenhuma omitida, as "
        "perdedoras incluídas). Protocolo no docstring do script. Seleção: dias de "
        "emissão 2024-06-01..2024-12-29, RMSE do q50 e pinball bruto médio "
        "(q10/q50/q90); ganhos relativos sobre a **produção + correção de viés** "
        "(`prod_bias`); IC 99 % por bootstrap em blocos de 7 dias (1000 sorteios). "
        "Ganho positivo = melhor que a produção. Sufixo `_raw` = sem correção de viés.",
        "",
        "**Ordem real dos passos (tudo na validação 2024, antes de qualquer dado de "
        "2025+):** (1) produção reproduzida com diferença máxima de q50 igual a 0; "
        "(2) Analog Ensemble: busca aleatória de 300 configurações (`ae000`-`ae299`, "
        "pesos Dirichlet por modelo, janela ±1 h, direção, k, janela de horas, "
        "mediana/média); (3) N-HiTS e TFT, 40 configurações cada (`nhits00`-`nhits39`, "
        "`tft00`-`tft39`; comprimento de entrada, passo das janelas de treino 3 h ou "
        "24 h, lr, decaimento, dropout, tamanho); (4) **extensão declarada depois de "
        "ver (3), ainda só na validação:** treino conjunto das duas usinas "
        "(`*p`: `nhits00p`-`nhits39p`, `tft00p`-`tft23p`, indicador da usina como "
        "covariável), que não ajudou; (5) misturas `mix_*` com pesos 0,2-0,8 e, "
        "depois de ver que a faixa 0,8 já era a melhor, também 1,0 (conjunto sem a "
        "produção); (6) regra de finalistas refinada antes do teste: no máximo um por "
        "categoria (sozinho | mistura com produção | conjunto sem produção), "
        "`ae_dir` fora por parcimônia. Os dois finalistas e a data de declaração "
        "estão em `data/processed/sota_a/finalists_declared.json`.",
        "",
        "| família | id | descrição | RMSE caci / malh | pinball caci / malh | "
        "ganho RMSE agregado [IC 99 %] | ganho pinball | por usina (RMSE) | "
        "s (caci / malh) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    order = {"production": 0, "ae": 1, "nhits": 2, "tft": 3, "mix": 4}
    for rec in sorted(log.values(), key=lambda r: (order[r["family"]], r["id"])):
        m, v = rec["metrics"], rec.get("vs")
        gain = pin = per = "—"
        if v:
            lo, hi = (f"{100 * x:+.2f}" for x in v["pooled_rmse_ci"])
            gain = f"{100 * v['pooled_rmse_gain']:+.2f} % [{lo}, {hi}]"
            pin = f"{100 * v['pooled_pinball_gain']:+.2f} %"
            per = " / ".join(f"{100 * v['rmse_gain_rel'][p]:+.1f}" for p in PLANT_IDS)
        sec = rec.get("seconds") or {}
        secs = " / ".join(str(sec.get(p, "")) for p in PLANT_IDS) if sec else ""
        lines.append(
            f"| {rec['family']} | {rec['id']} | {rec['desc'][:120]} | "
            f"{m['cacimbas']['rmse']:.3f} / {m['malhadinha']['rmse']:.3f} | "
            f"{m['cacimbas']['pinball']:.3f} / {m['malhadinha']['pinball']:.3f} | "
            f"{gain} | {pin} | {per} | {secs} |"
        )
    LOG_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {LOG_MD} ({len(log)} variants)")


def _pc(x: float, d: int = 2) -> str:
    return f"{100 * x:+.{d}f}"


def stage_tables() -> None:
    """Markdown tables of ``docs/results/sota_tournament_a.md`` (validation + final)."""
    log = read_log()
    fam = best_by_family(log)
    sel = json.loads((OUT / "finalists.json").read_text())
    fin_ids = {f["id"] for f in sel["finalists"]}
    rows = [log["prod_bias"]] + [log[f"{r['id']}_raw"] for r in fam.values()]
    rows += list(fam.values())
    best_mix: dict[str, dict[str, Any]] = {}
    for r in log.values():
        if r["family"] == "mix":
            key = "+".join(sorted({family_tag(log[i]) for i in r["cfg"]["cand"]}))
            pin = r["vs"]["pooled_pinball_gain"]
            if key not in best_mix or pin > best_mix[key]["vs"]["pooled_pinball_gain"]:
                best_mix[key] = r
    rows += list(best_mix.values())
    out = [
        "| candidato | id | RMSE caci / malh | pinball caci / malh | "
        "RMSE agregado [IC 99 %] | pinball agregado | por usina (RMSE) | finalista |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        m, v = r["metrics"], r.get("vs")
        gain = pin = per = "—"
        if v:
            gain = (
                f"{_pc(v['pooled_rmse_gain'])} % "
                f"[{_pc(v['pooled_rmse_ci'][0])}, {_pc(v['pooled_rmse_ci'][1])}]"
            )
            pin = f"{_pc(v['pooled_pinball_gain'])} %"
            per = " / ".join(_pc(v["rmse_gain_rel"][p], 1) for p in PLANT_IDS)
        out.append(
            f"| {r['desc'][:60]} | {r['id']} | "
            f"{m['cacimbas']['rmse']:.3f} / {m['malhadinha']['rmse']:.3f} | "
            f"{m['cacimbas']['pinball']:.3f} / {m['malhadinha']['pinball']:.3f} | "
            f"{gain} | {pin} | {per} | {'sim' if r['id'] in fin_ids else ''} |"
        )
    print("\n".join(out))
    if FINAL_JSON.exists():
        fin = json.loads(FINAL_JSON.read_text())
        print()
        hdr = (
            "| usina | modelo | RMSE (MW) | ganho RMSE [IC 95 %] | "
            "ganho RMSE [IC Bonferroni] | ganho 2025 / 2026 (MW) | pinball | "
            "ganho pinball [IC Bonferroni] | CRPS | skill | cobertura 80 % |"
        )
        print(hdr)
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for pid, res in fin["results"].items():
            for name, v in res["variants"].items():
                if name == "prod":
                    g95 = gb = gy = gp = "—"
                else:
                    g95 = "{:+.3f} [{:+.3f}, {:+.3f}]".format(*v["gain_rmse_ci95"])
                    gb = "{:+.3f} [{:+.3f}, {:+.3f}]".format(*v["gain_rmse_ci_bonf"])
                    gy = " / ".join(
                        f"{x:+.3f}" for x in v["gain_rmse_by_year"].values()
                    )
                    gp = "{:+.3f} [{:+.3f}, {:+.3f}]".format(*v["gain_pinball_ci_bonf"])
                print(
                    f"| {pid} | {name} | {v['rmse']:.3f} | {g95} | {gb} | {gy} | "
                    f"{v['pinball']:.3f} | {gp} | {v['crps_mw']:.3f} | "
                    f"{v['skill']:.3f} | {v['cover']:.3f} |"
                )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def spec_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--kind", choices=["nhits", "tft"])
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument(
        "--pooled", action="store_true", help="nn: one model for both plants"
    )
    parser.add_argument("--cands", nargs="*", default=[])
    parser.add_argument(
        "--dir-ok", action="store_true", help="direction data for the final exists"
    )
    parser.add_argument(
        "--only", nargs="*", default=None, help="run just these spec ids"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    plants = load_plants(Path("config/plants.toml"), list(PLANT_IDS))
    if args.stage == "data":
        stage_data_full(Settings(), plants)
    elif args.stage == "repro":
        stage_repro(plants)
    elif args.stage == "prod_val":
        stage_prod_val(plants)
    elif args.stage in ("ae", "nn"):
        specs = (
            ae_specs(args.n, args.seed)
            if args.stage == "ae"
            else nn_hp_specs(args.kind, args.n, args.seed, args.pooled)
        )
        if args.only:
            specs = [s for s in specs if s["id"] in args.only]
        recs = (
            run_ae(specs, args.workers)
            if args.stage == "ae"
            else run_nn(specs, args.workers)
        )
        for r in recs:
            show(r)
    elif args.stage == "select":
        stage_select(final_dir_ok=args.dir_ok)
    elif args.stage == "tables":
        stage_tables()
    elif args.stage == "log":
        stage_log()
    elif args.stage == "blend":
        stage_blend(args.cands)
    elif args.stage in ("final", "final_dry"):
        stage_final(plants, args.workers, dry=args.stage == "final_dry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
