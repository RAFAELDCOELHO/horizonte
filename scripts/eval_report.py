#!/usr/bin/env python
"""Probabilistic evaluation report: full CRPS, PIT, reliability, coverage, DM.

Writes ``docs/results/probabilistic_eval.md`` for NE solar, NE wind, Cacimbas and
Malhadinha under the frozen protocol ``config/eval_protocol.toml`` (its sha256 is
printed in the report):

* **development holdout** (issue days 2025-01-01 .. 2026-10-12, "already seen"):
  descriptive only, never evidence for a promotion;
* **prospective holdout** (issue days from 2026-10-13, locked forecast files): the
  only valid scoreboard; "ainda nao significativo" below ``promotion.min_days``.

The predictive distribution is the delivered median plus the empirical quantiles of
the SAME residual window the production conformal calibrator uses
(``evaluation.probabilistic.dense_walk_forward``), 99 levels; the CRPS integrates
the pinball loss over the whole of tau in (0, 1). The old 3-point central CRPS is
reproduced next to it for comparison.

    PYTHONPATH=src:scripts python scripts/eval_report.py
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from operational_d1 import CALIBRATOR, make_calibrator

from data import serving
from data.plants import PLANT_CACHE_DIR, load_plants
from evaluation.baselines import expanding_isotonic, nwp_feature
from evaluation.probabilistic import (
    conditional_coverage,
    crps_by_lead,
    crps_dense_per_obs,
    crps_quantile,
    dense_walk_forward,
    interval_score,
    pit_histogram,
    pit_uniformity,
    pit_values,
    ramp_mask,
    realign_to_served,
    reliability,
)
from evaluation.prospective import reference_capacity
from evaluation.protocol import PROTOCOL_PATH, load_protocol, sha256_of
from evaluation.significance import block_bootstrap_skill, dm_test_by_day, holm_adjust

logger = logging.getLogger("eval_report")

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "results" / "probabilistic_eval.md"
TZ = "UTC-03:00"
FORECASTS = ROOT / "data" / "forecasts"
LABELS = {
    "ne_sol": "NE solar",
    "ne_eol": "NE eólica",
    "cacimbas": "Cacimbas",
    "malhadinha": "Malhadinha",
    "ne_points": "NE eólica, ne_points",
    "ne_points_served": "NE eólica, ne_points servida",
}
BASELINES = {
    "persistence_d1": "persistence",
    "climatology_hour_month": "clim",
    "nwp_raw_isotonic": "nwp_iso",
}
BASELINE_LABEL = {
    "persistence_d1": "repetir o dia anterior",
    "climatology_hour_month": "climatologia hora×mês",
    "nwp_raw_isotonic": "NWP cru (isotônica expansiva)",
}
# NWP variable that drives each technology's raw-NWP baseline
NWP_VARIABLE = {"eol": "wind_speed_100m", "sol": "shortwave_radiation"}
RELIABILITY_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# Fewest scored days for which a DM statistic is printed at all (below this the
# HAC variance has no support); promotion needs ``promotion.min_days`` anyway.
MIN_DAYS_FOR_DM = 10
# Fewest scored days for the PIT block bootstrap, in blocks: with 2-3 blocks the
# moving-block resamples are a handful and the percentile CI sits on the estimate.
MIN_BLOCKS_PIT = 4
HOUR_FLAG_COVERAGE = 0.70  # a per-hour coverage below this is reported as a finding
HOUR_FLAG_MIN_N = 30  # ... if the cell has at least this many hours


@dataclass(frozen=True)
class Spec:
    id: str
    tech: str  # "sol" | "eol"
    capacity: float  # MW, normalises CRPS / width
    scaled_climatology: bool  # NE: ratio to the trailing-365d peak; plants: MW
    # a descriptive extra series scored on the truth of ``id`` (the served ne_points):
    # its backtest frame ``operational_d1_preds_<dev_preds>.parquet`` and the folder
    # of its locked logs; default = the production frame and data/forecasts
    dev_preds: str | None = None
    forecasts: Path | None = None
    # NE locked logs: None = P's rows on every day (``serving.p_rows``: the log, or
    # shadow/prod_legacy where another recipe served); a name = only the days whose
    # ``recipe`` column says that recipe was served
    recipe: str | None = None


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _series_for(spec: Spec) -> pd.Series:
    """Realized generation (MW), hourly, UTC-3 index."""
    if spec.id.startswith("ne_"):
        ons = pd.read_parquet(ROOT / "data" / "operational" / "ons_hourly.parquet")
        return ons.set_index("timestamp")[spec.id].astype(float)
    gen = pd.read_parquet(ROOT / PLANT_CACHE_DIR / f"{spec.id}.parquet")
    return gen.set_index("timestamp")["generation_mw"].astype(float)


def _dev_rows(spec: Spec, gen: pd.Series) -> pd.DataFrame:
    """Backtest raw quantiles (warm-up included) with y and the D-1 persistence."""
    if spec.id.startswith("ne_"):
        path = (
            ROOT
            / "data"
            / "processed"
            / f"operational_d1_preds_{spec.dev_preds or f'mnx_{spec.id}_multi'}.parquet"
        )
        raw = pd.read_parquet(path)
        keep = [
            "issue_date",
            "hour",
            "target_time",
            "q0.1",
            "q0.5",
            "q0.9",
            "y",
            "same_hour_d1",
            "clearsky_ghi",
        ]
        out = raw[keep].rename(columns={"same_hour_d1": "persistence"})
    else:
        seed = pd.read_parquet(ROOT / PLANT_CACHE_DIR / f"calib_seed_{spec.id}.parquet")
        out = seed.copy()
        out["y"] = gen.reindex(pd.DatetimeIndex(out["target_time"])).to_numpy()
        out["persistence"] = gen.reindex(
            pd.DatetimeIndex(out["target_time"]) - pd.Timedelta(hours=48)
        ).to_numpy()
        out["clearsky_ghi"] = np.nan
    out["issue_date"] = pd.to_datetime(out["issue_date"]).astype("datetime64[ns]")
    return out.reset_index(drop=True)


def _prospective_rows(spec: Spec, gen: pd.Series, start: pd.Timestamp) -> pd.DataFrame:
    """Locked D+1 files (issue >= start, written before their first target hour)."""
    if spec.id.startswith("ne_"):
        files = sorted((spec.forecasts or FORECASTS).glob("D+1_*.parquet"))
        key, value = "tech", spec.tech
    else:
        files = sorted((FORECASTS / "plants").glob("D+1_*.parquet"))
        key, value = "plant_id", spec.id
    if spec.id.startswith("ne_"):
        parts = [_ne_log(f, spec.recipe) for f in files]
    else:
        parts = [pd.read_parquet(f) for f in files]
    if not parts:
        return pd.DataFrame()
    log = pd.concat(parts, ignore_index=True)
    log = log[(log[key] == value) & (pd.to_datetime(log["issue_date"]) >= start)]
    first = log.groupby("issue_date")["target_time"].transform("min")
    log = log[log["issued_at"] < first]  # locked before the outcome
    out = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(log["issue_date"]).astype("datetime64[ns]"),
            "hour": log["hour"].astype(int),
            "target_time": log["target_time"],
            "q0.1": log["raw_q10"],
            "q0.5": log["q50"],
            "q0.9": log["raw_q90"],
            "persistence": log["persistence"],
            "clearsky_ghi": log["clearsky_ghi"],
            "file_q10": log["q10"],
            "file_q90": log["q90"],
        }
    )
    out["y"] = gen.reindex(pd.DatetimeIndex(out["target_time"])).to_numpy()
    return out.reset_index(drop=True)


def _ne_log(path: Path, recipe: str | None) -> pd.DataFrame:
    """One NE locked log, never mixing recipes: P's rows (``recipe`` None; fails if
    a served day lacks them) or the rows served by ``recipe``."""
    log = pd.read_parquet(path)
    if recipe is None:
        return serving.p_rows(log, path)
    if serving.RECIPE not in log:
        return log.iloc[0:0]
    return log[log[serving.RECIPE] == recipe]


def climatology(
    gen: pd.Series,
    target_time: pd.Series,
    issue_date: pd.Series,
    *,
    cutoff: pd.Timestamp,
    scaled: bool,
) -> np.ndarray:
    """Hour x month mean of the history strictly before ``cutoff`` (MW).

    ``scaled`` (the NE aggregates, whose installed base keeps growing): the mean of
    ``y / trailing-365d peak`` times the peak at the issue's observation cutoff
    (D-1 23:00), the same construction as ``models.d1.ClimatologyD1``.
    """
    hist = gen[gen.index < cutoff].dropna()
    peak = gen.rolling("365D").max()
    if scaled:
        hist = hist / peak.reindex(hist.index)
    table = hist.groupby([hist.index.hour, hist.index.month]).mean()
    key = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex(target_time).hour, pd.DatetimeIndex(target_time).month]
    )
    pred = table.reindex(key).to_numpy()
    if scaled:
        at = pd.DatetimeIndex(issue_date).tz_localize(TZ) - pd.Timedelta(hours=1)
        pred = pred * peak.reindex(at).to_numpy()
    return pred


def nwp_baseline(spec: Spec, start: pd.Timestamp) -> pd.DataFrame | None:
    """Raw-NWP power (MW) per (issue_date, hour) from ``start`` on, or ``None``.

    The NWP and the truth come from the backtest frame of the series (NE: the
    ``mnx`` multi-NWP frame; plants: the ``mnwp`` frame at the plant); the curve is
    the monthly expanding isotonic of :mod:`evaluation.baselines`, trained only on
    targets realized before each month. The locked prospective files do not store
    the NWP, so those rows have no baseline.
    """
    name = f"mnx_{spec.id}_multi" if spec.id.startswith("ne_") else f"mnwp_{spec.id}_b"
    path = ROOT / "data" / "processed" / f"operational_d1_preds_{name}.parquet"
    if not path.exists():
        return None
    nwp = pd.read_parquet(path)
    nwp["issue_date"] = pd.to_datetime(nwp["issue_date"]).astype("datetime64[ns]")
    nwp["x"] = nwp_feature(nwp, NWP_VARIABLE[spec.tech])
    nwp["nwp_iso"] = expanding_isotonic(nwp, "x", start=start)
    return nwp[["issue_date", "hour", "nwp_iso"]].drop_duplicates(
        ["issue_date", "hour"]
    )


def build_series_frame(spec: Spec, protocol: Mapping) -> pd.DataFrame:
    """Dev + prospective rows with replayed conformal intervals and dense quantiles."""
    dev = protocol["holdout"]["development"]
    pro = protocol["holdout"]["prospective"]
    dev_start, dev_end = pd.Timestamp(dev["start"]), pd.Timestamp(dev["end"])
    pro_start = pd.Timestamp(pro["start"])
    gen = _series_for(spec)
    rows = _dev_rows(spec, gen)
    rows = rows[rows["issue_date"] <= dev_end]
    rows["phase"] = np.where(rows["issue_date"] < dev_start, "warmup", "dev")
    live = _prospective_rows(spec, gen, pro_start)
    if len(live):
        live["phase"] = "prospective"
        rows = pd.concat([rows, live], ignore_index=True)
    rows = rows.sort_values(["issue_date", "target_time"]).reset_index(drop=True)
    rows["clim"] = np.nan
    for phase, cutoff in (("dev", dev_start), ("prospective", pro_start)):
        sel = rows["phase"] == phase
        if sel.any():
            rows.loc[sel, "clim"] = climatology(
                gen,
                rows.loc[sel, "target_time"],
                rows.loc[sel, "issue_date"],
                cutoff=cutoff.tz_localize(TZ),
                scaled=spec.scaled_climatology,
            )
    iso = nwp_baseline(spec, dev_start)
    rows["nwp_iso"] = np.nan
    if iso is not None:
        rows = rows.drop(columns="nwp_iso").merge(
            iso, on=["issue_date", "hour"], how="left"
        )
    cal = make_calibrator(CALIBRATOR[spec.tech])
    conformal, aligned, window = dense_walk_forward(rows, cal)
    rows["conf_lo"], rows["conf_hi"] = conformal["conf_lo"], conformal["conf_hi"]
    rows.attrs["dense"] = aligned.to_numpy()  # primary: aligned to the delivered
    rows.attrs["window"] = window.to_numpy()  # diagnostic: raw window quantiles
    return serve_prospective(rows)


def serve_prospective(rows: pd.DataFrame) -> pd.DataFrame:
    """Prospective rows are scored on the interval that was SERVED (the locked
    file's q10/q90), not on the one replayed today: a refit rewrites the calibration
    seed and the ONS revises the realized, so the replay can move the band (H112).
    The dense grid of those rows is re-aligned to the served interval with the same
    window shape; the replayed bounds stay in ``replay_lo``/``replay_hi`` for
    :func:`replay_check`. Development rows are untouched."""
    out = rows.copy()
    out.attrs = dict(rows.attrs)
    out["replay_lo"], out["replay_hi"] = out["conf_lo"], out["conf_hi"]
    if "file_q10" not in out:
        return out
    live = (
        (out["phase"] == "prospective")
        & np.isfinite(out["file_q10"])
        & np.isfinite(out["file_q90"])
    ).to_numpy()
    if not live.any():
        return out
    out.loc[live, "conf_lo"] = out.loc[live, "file_q10"]
    out.loc[live, "conf_hi"] = out.loc[live, "file_q90"]
    q50 = out["q0.5"].to_numpy(float)
    out.attrs["dense"], _ = realign_to_served(
        out.attrs["dense"],
        q50,
        np.asarray(out.attrs["window"], dtype=float) - q50[:, None],
        np.where(live, out["conf_lo"], np.nan),
        np.where(live, out["conf_hi"], np.nan),
    )
    return out


# --------------------------------------------------------------------------
# Scoring (pure on a frame)
# --------------------------------------------------------------------------


def eligible(frame: pd.DataFrame, phase: str, spec: Spec) -> pd.Series:
    """Scored rows of a phase: realized y, finite dense quantiles, solar by day.

    The prospective holdout keeps only issue days with all 24 targets realized.
    """
    ok = (frame["phase"] == phase) & frame["y"].notna()
    ok &= np.isfinite(frame.attrs["dense"]).all(axis=1)
    ok &= np.isfinite(frame["conf_lo"]) & np.isfinite(frame["conf_hi"])
    if phase == "prospective":
        full = ok.groupby(frame["issue_date"]).transform("sum") == 24
        ok &= full
    if spec.tech == "sol":
        ok &= frame["clearsky_ghi"] > 0
    return ok


def score_phase(
    frame: pd.DataFrame, phase: str, spec: Spec, protocol: Mapping
) -> dict | None:
    """All metrics of one series on one phase, or ``None`` if nothing is scored."""
    metric = protocol["metric"]
    ok = eligible(frame, phase, spec)
    if not ok.any():
        return None
    cap = spec.capacity
    dense_all = frame.attrs["dense"]
    sub = frame[ok]
    dense = dense_all[ok.to_numpy()]
    window = frame.attrs["window"][ok.to_numpy()]
    y = sub["y"].to_numpy(float)
    q50 = sub["q0.5"].to_numpy(float)
    lo, hi = sub["conf_lo"].to_numpy(float), sub["conf_hi"].to_numpy(float)
    crps_row = crps_dense_per_obs(y, dense)
    alpha = float(metric["interval_alpha"])
    raw = np.sort(sub[["q0.1", "q0.9"]].to_numpy(float), axis=1)
    issue_lead = 24 - int(metric["issue_hour"])  # lead of target hour 0, in hours
    by_lead = crps_by_lead(
        crps_row,
        issue_lead + sub["hour"].to_numpy(int),
        block=int(metric["lead_block_hours"]),
        origin=issue_lead,
    )
    by_lead["crps"] /= cap
    pit = pit_values(y, dense)
    pit_window = pit_values(y, window)
    i10, i90 = int(round(0.1 * 100)) - 1, int(round(0.9 * 100)) - 1
    # --- the old, 3-point central CRPS (raw q10/q50/q90, ALL hours of the phase)
    every = (frame["phase"] == phase) & frame["y"].notna()
    if phase == "prospective":
        every &= ok.groupby(frame["issue_date"]).transform("any")
    allh = frame[every]
    q3_raw = allh[["q0.1", "q0.5", "q0.9"]].to_numpy(float)
    crps3_old = crps_quantile(allh["y"].to_numpy(float), q3_raw, [0.1, 0.5, 0.9])
    q3_del = np.sort(np.c_[lo, q50, hi], axis=1)
    crps3_del = crps_quantile(y, q3_del, [0.1, 0.5, 0.9])
    # all-hours full CRPS (solar: includes the night, for comparison with the old)
    ok_all = every & np.isfinite(dense_all).all(axis=1)
    ok_all &= np.isfinite(frame["conf_lo"]) & np.isfinite(frame["conf_hi"])
    crps_allh = float(
        np.nanmean(
            crps_dense_per_obs(frame.loc[ok_all, "y"], dense_all[ok_all.to_numpy()])
        )
    )
    out: dict = {
        "n_days": int(sub["issue_date"].nunique()),
        "n_hours": int(len(sub)),
        "crps_full": float(np.mean(crps_row)) / cap,
        "crps_full_allhours": crps_allh / cap,
        "crps3_old": crps3_old / cap,
        "crps3_delivered": crps3_del / cap,
        "mae_persistence": _mae(y, sub["persistence"]) / cap,
        "mae_climatology": _mae(y, sub["clim"]) / cap,
        "mae_nwp": _mae(y, sub["nwp_iso"]) / cap,
        "interval_alpha": alpha,
        "interval_score": float(np.mean(interval_score(y, lo, hi, alpha))) / cap,
        "interval_score_raw": float(
            np.mean(interval_score(y, raw[:, 0], raw[:, 1], alpha))
        )
        / cap,
        "by_lead": by_lead,
        "coverage_conformal": float(np.mean((y >= lo) & (y <= hi))),
        "coverage_aligned": float(np.mean((y >= dense[:, i10]) & (y <= dense[:, i90]))),
        "crps_window": float(np.mean(crps_dense_per_obs(y, window))) / cap,
        "coverage_window": float(
            np.mean((y >= window[:, i10]) & (y <= window[:, i90]))
        ),
        "pit_window": pit_histogram(pit_window, bins=int(metric["pit_bins"])),
        "width_mw": float(np.mean(hi - lo)),
        "width_window_mw": float(np.mean(window[:, i90] - window[:, i10])),
        "width_cap": float(np.mean(hi - lo)) / cap,
        "pit": pit_histogram(pit, bins=int(metric["pit_bins"])),
        "reliability": reliability(pit, RELIABILITY_LEVELS),
        "capacity": cap,
    }
    # --- formal PIT uniformity test and reliability CIs (day-block bootstrap, the
    # block of the skill CI); None below MIN_BLOCKS_PIT blocks of days
    block = int(metric["dm_hac_lag_days"]) + 1
    out["pit_test"] = (
        pit_uniformity(
            pit,
            sub["issue_date"].to_numpy(),
            levels=RELIABILITY_LEVELS,
            bins=int(metric["pit_bins"]),
            block=block,
        )
        if out["n_days"] >= MIN_BLOCKS_PIT * block
        else None
    )
    # --- conditional coverage of the delivered interval
    month = pd.DatetimeIndex(sub["target_time"]).strftime("%Y-%m")
    out["by_month"] = conditional_coverage(y, lo, hi, month)
    quint = pd.qcut(
        pd.Series(q50).rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)]
    ).to_numpy()
    out["by_level"] = conditional_coverage(y, lo, hi, quint)
    ramp = ramp_mask(
        y,
        sub["issue_date"].to_numpy(),
        sub["hour"].to_numpy(),
        quantile=float(metric["ramp_quantile"]),
        horizon=int(metric["ramp_horizon_hours"]),
    )
    has_change = _has_change(sub, int(metric["ramp_horizon_hours"]))
    labels = np.where(ramp, "rampa (decil superior)", "demais horas")
    out["by_ramp"] = conditional_coverage(
        y[has_change], lo[has_change], hi[has_change], labels[has_change]
    )
    # the same, but the ramp is the PREDICTED one (q50), as in H59/H69: ranking by the
    # realised y selects the hours where the error was large, so the conditional
    # coverage of ``by_ramp`` is biased (it is kept, labelled as such)
    ramp_fc = ramp_mask(
        q50,
        sub["issue_date"].to_numpy(),
        sub["hour"].to_numpy(),
        quantile=float(metric["ramp_quantile"]),
        horizon=int(metric["ramp_horizon_hours"]),
    )
    labels_fc = np.where(
        ramp_fc, "rampa prevista (decil superior)", "sem rampa prevista"
    )
    out["by_ramp_forecast"] = conditional_coverage(
        y[has_change], lo[has_change], hi[has_change], labels_fc[has_change]
    )
    out["by_hour"] = _by_hour(sub["hour"].to_numpy(int), y, lo, hi, alpha, cap)
    # --- Diebold-Mariano and skill vs the declared baselines (loss = CRPS; a point
    # reference scores |y - x|)
    out["dm"] = {}
    days = sub["issue_date"].to_numpy()
    for name, col in BASELINES.items():
        base = sub[col].to_numpy(float)
        good = np.isfinite(base)
        if good.sum() == 0 or len(np.unique(days[good])) < MIN_DAYS_FOR_DM:
            out["dm"][name] = None
            continue
        loss_base = np.abs(y[good] - base[good])
        res = dm_test_by_day(
            crps_row[good],
            loss_base,
            days[good],
            lag=int(metric["dm_hac_lag_days"]),
            horizon=int(metric["dm_horizon"]),
        )
        skill, skill_lo, skill_hi = block_bootstrap_skill(
            crps_row[good],
            loss_base,
            days[good],
            block=int(metric["dm_hac_lag_days"]) + 1,
        )
        out["dm"][name] = {
            "n": res.n,
            "mean_diff_cap": res.mean_diff / cap,
            "stat": res.stat,
            "p": res.p_value,
            "skill": skill,
            "skill_lo": skill_lo,
            "skill_hi": skill_hi,
            "rmse_model": float(np.sqrt(np.mean((y[good] - q50[good]) ** 2))),
            "rmse_base": float(np.sqrt(np.mean((y[good] - base[good]) ** 2))),
        }
    return out


def _by_hour(
    hour: np.ndarray,
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float,
    cap: float,
) -> pd.DataFrame:
    """Delivered-interval coverage and interval score (/cap) per target hour of day."""
    cells = pd.DataFrame(
        {
            "hour": hour,
            "hit": ((y >= lo) & (y <= hi)).astype(float),
            "iscore": interval_score(y, lo, hi, alpha) / cap,
        }
    )
    out = cells.groupby("hour").agg(
        n=("hit", "count"), coverage=("hit", "mean"), interval_score=("iscore", "mean")
    )
    out.index.name = None
    return out


def _mae(y: np.ndarray, pred: pd.Series) -> float:
    p = pred.to_numpy(float)
    good = np.isfinite(p)
    return float(np.mean(np.abs(y[good] - p[good]))) if good.any() else float("nan")


def _has_change(sub: pd.DataFrame, horizon: int) -> np.ndarray:
    """Rows that have a ``horizon``-hour change inside their target day."""
    order = sub.assign(_pos=np.arange(len(sub))).sort_values(["issue_date", "hour"])
    has = order.groupby("issue_date")["_pos"].transform(
        lambda s: pd.Series(np.arange(len(s)) >= horizon, index=s.index)
    )
    out = np.zeros(len(sub), dtype=bool)
    out[order["_pos"].to_numpy()] = has.to_numpy(bool)
    return out


def add_holm(results: Mapping[str, dict | None], protocol: Mapping) -> None:
    """Holm over the DESCRIPTIVE family: model vs baselines, m declared by the protocol.

    ``m = len(series.ids) x len(report.baselines)``; a cell with no data counts as
    p = 1. This family never promotes (``[holm.descriptive]``); the promotion
    family is applied by ``scripts/shadow.py`` with its own m.
    """
    m = descriptive_m(protocol)
    cells = [
        (sid, name)
        for sid, res in results.items()
        if res
        for name, dm in res["dm"].items()
        if dm
    ]
    adjusted = holm_adjust([results[s]["dm"][n]["p"] for s, n in cells], m=m)
    for (sid, name), p_adj in zip(cells, adjusted, strict=True):
        results[sid]["dm"][name]["p_holm"] = float(p_adj)
        results[sid]["dm"][name]["family"] = m


def descriptive_m(protocol: Mapping) -> int:
    return len(protocol["series"]["ids"]) * len(protocol["report"]["baselines"])


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def _f(x: float | None, d: int = 4) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _phase_section(
    results: Mapping[str, dict | None], protocol: Mapping, *, title: str, banner: str
) -> str:
    min_days = int(protocol["promotion"]["min_days"])
    present = {k: v for k, v in results.items() if v}
    out = [f"## {title}", "", banner, ""]
    if not present:
        out += ["Nenhuma série com dias completos neste holdout ainda.", ""]
        return "\n".join(out)
    ids = list(present)
    crps_rows, cov_rows = [], []
    for sid in ids:
        r = present[sid]
        flag = "" if r["n_days"] >= min_days else " (ainda não significativo)"
        days = f"{r['n_days']}{flag}"
        crps_rows.append(
            [
                LABELS[sid],
                days,
                _f(r["crps_full"]),
                _f(r["crps_window"]),
                _f(r["crps_full_allhours"]),
                _f(r["crps3_old"]),
                _f(r["crps3_delivered"]),
                _f(r["mae_persistence"]),
                _f(r["mae_climatology"]),
                _f(r["mae_nwp"]),
            ]
        )
        cov_rows.append(
            [
                LABELS[sid],
                days,
                _f(r["coverage_conformal"], 3),
                _f(r["coverage_aligned"], 3),
                _f(r["coverage_window"], 3),
                _f(r["width_cap"], 3),
            ]
        )
    out += [
        "### Resumo: CRPS como fração da capacidade (menor é melhor)",
        "",
        _table(
            [
                "série",
                "dias",
                "**completo, grade alinhada** (avaliado)",
                "completo, grade bruta da janela (diagnóstico)",
                "completo alinhado (todas as horas)",
                "3 pts antigo (q brutos, todas as horas)",
                "3 pts do entregue (avaliado)",
                "persistência (=MAE)",
                "climatologia (=MAE)",
                "NWP cru (=MAE)",
            ],
            crps_rows,
        ),
        "",
        "Avaliado = só horas de dia (`clearsky_ghi > 0`) na solar, todas as horas na "
        "eólica. Persistência e climatologia são previsões pontuais: seu CRPS é o "
        'erro absoluto médio, nas mesmas horas do CRPS completo (avaliado). "3 pts '
        'antigo" reproduz o número dos relatórios anteriores.',
        "",
        "### Resumo: cobertura e nitidez do intervalo de 80 % (alvo 0,80)",
        "",
        _table(
            [
                "série",
                "dias",
                "cobertura do entregue (conformal)",
                "cobertura 10–90 da grade alinhada",
                "cobertura 10–90 da grade bruta",
                "largura do entregue /cap",
            ],
            cov_rows,
        ),
        "",
    ]
    alpha = float(protocol["metric"]["interval_alpha"])
    out += [
        f"### Interval score (Winkler), α = {alpha:g}, como fração da capacidade "
        "(menor é melhor)",
        "",
        _table(
            ["série", "dias", "**intervalo entregue**", "intervalo bruto q10–q90"],
            [
                [
                    LABELS[s],
                    str(present[s]["n_days"]),
                    _f(present[s]["interval_score"]),
                    _f(present[s]["interval_score_raw"]),
                ]
                for s in ids
            ],
        ),
        "",
        "Interval score (Gneiting & Raftery 2007): largura + (2/α) × quanto o "
        "intervalo erra o alvo, pelas mesmas horas do CRPS completo. Com α = "
        f"{alpha:g} o intervalo é o central de {100 * (1 - alpha):.0f} %. "
        "Reúne nitidez e cobertura num só número, então o intervalo bruto (mais "
        "estreito, cobertura menor) e o entregue se comparam diretamente.",
        "",
        _lead_table(present, protocol),
        "",
    ]
    nb = int(protocol["metric"]["pit_bins"])
    out += [
        f"### PIT da grade alinhada ({nb} bins; uniforme = {1 / nb:.2f})",
        "",
        _table(
            ["série"] + [f"{i / nb:.1f}–{(i + 1) / nb:.1f}" for i in range(nb)],
            [[LABELS[s]] + [_f(v, 3) for v in present[s]["pit"]] for s in ids],
        ),
        "",
        "PIT da grade bruta da janela (diagnóstico):",
        "",
        _table(
            ["série"] + [f"{i / nb:.1f}–{(i + 1) / nb:.1f}" for i in range(nb)],
            [[LABELS[s]] + [_f(v, 3) for v in present[s]["pit_window"]] for s in ids],
        ),
        "",
        "### Reliability da grade alinhada: P(y ≤ q_τ) por nível τ (ideal = τ)",
        "",
        _table(
            ["série"] + [f"{t:.1f}" for t in RELIABILITY_LEVELS],
            [[LABELS[s]] + [_f(v, 3) for v in present[s]["reliability"]] for s in ids],
        ),
        "",
        "### Cobertura condicional do intervalo entregue (alvo 0,80)",
        "",
        "Por quintil do nível de geração previsto (Q1 menor):",
        "",
        _cond_table(present, "by_level", ["Q1", "Q2", "Q3", "Q4", "Q5"]),
        "",
        "Por rampa realizada (viesada: o decil superior de |Δy em 3 h| escolhe as "
        "horas em que o erro foi grande) contra as demais:",
        "",
        _cond_table(present, "by_ramp", ["rampa (decil superior)", "demais horas"]),
        "",
        "Por rampa prevista (decil superior de |Δq50 em 3 h|, a definição da H59 e "
        "da H69; não depende do y):",
        "",
        _cond_table(
            present,
            "by_ramp_forecast",
            ["rampa prevista (decil superior)", "sem rampa prevista"],
        ),
        "",
        "Por mês do alvo (n horas entre parênteses):",
        "",
        _cond_table(
            present,
            "by_month",
            sorted({m for r in present.values() for m in r["by_month"].index}),
            with_n=True,
        ),
        "",
        _hour_section(present, alpha),
        "",
        "### Nitidez (largura média do intervalo de 80 %)",
        "",
        _table(
            [
                "série",
                "largura do entregue = grade alinhada (MW)",
                "largura da grade bruta (MW)",
                "/capacidade",
            ],
            [
                [
                    LABELS[s],
                    _f(present[s]["width_mw"], 1),
                    _f(present[s]["width_window_mw"], 1),
                    _f(present[s]["width_cap"], 3),
                ]
                for s in ids
            ],
        ),
        "",
        "### Skill contra as referências (família descritiva)",
        "",
        _skill_table(present),
        "",
        "### Diebold-Mariano (HAC, HLN) do modelo contra as referências "
        "(família descritiva)",
        "",
        _dm_table(present, protocol, min_days),
        "",
    ]
    return "\n".join(out)


def _lead_table(present: Mapping[str, dict], protocol: Mapping) -> str:
    """CRPS / capacity by lead-time block (hours from the issue to the target)."""
    metric = protocol["metric"]
    first = 24 - int(metric["issue_hour"])
    labels = sorted(
        {b for r in present.values() for b in r["by_lead"].index},
        key=lambda b: int(b.split("–")[0]),
    )
    body = []
    for lab in labels:
        line = [lab]
        for r in present.values():
            tab = r["by_lead"]
            line.append(
                f"{tab.loc[lab, 'crps']:.4f} ({int(tab.loc[lab, 'n'])})"
                if lab in tab.index
                else "—"
            )
        body.append(line)
    return (
        f"### CRPS completo por antecedência (blocos de {metric['lead_block_hours']} h)"
        "\n\n"
        + _table(["antecedência"] + [LABELS[s] for s in present], body)
        + f"\n\nAntecedência = horas entre a emissão (às {metric['issue_hour']} h "
        f"UTC-3 do dia de emissão) e a hora-alvo do dia seguinte: a hora 0 do alvo "
        f"tem {first} h, a hora 23 tem {first + 23} h. CRPS/capacidade, n horas "
        "entre parênteses; a solar só tem horas de dia."
    )


def _skill_table(present: Mapping[str, dict]) -> str:
    body = []
    for sid, r in present.items():
        for name in BASELINES:
            cell = r["dm"][name]
            if cell is None:
                body.append(
                    [LABELS[sid], BASELINE_LABEL[name], "—", "—", "—", "sem dados"]
                )
                continue
            body.append(
                [
                    LABELS[sid],
                    BASELINE_LABEL[name],
                    f"{100 * cell['skill']:+.1f} %",
                    f"[{100 * cell['skill_lo']:+.1f}; {100 * cell['skill_hi']:+.1f}]",
                    f"{cell['rmse_model']:.4g} / {cell['rmse_base']:.4g}",
                    "",
                ]
            )
    return (
        _table(
            [
                "série",
                "referência",
                "skill CRPS",
                "IC 95 % (bootstrap em blocos)",
                "RMSE MW: q50 / ref.",
                "obs.",
            ],
            body,
        )
        + "\n\nSkill = 1 − CRPS do modelo / CRPS da referência (pontual: |y − x|), "
        "nas mesmas horas; positivo = o modelo é melhor. IC: reamostragem de blocos "
        "de 7 dias sobre a perda média diária (1000 réplicas, semente fixa). A "
        "referência NWP cru é a isotônica mensal expansiva do GFS/IFS/ICON médio dos "
        "sítios, treinada só com alvos anteriores ao mês, sem ajuste; os arquivos "
        "travados do holdout prospectivo não gravam o NWP, então ali ela fica sem "
        "dados."
    )


def _cond_table(
    present: Mapping[str, dict], key: str, rows: list[str], *, with_n: bool = False
) -> str:
    body = []
    for label in rows:
        line = [label]
        for r in present.values():
            tab = r[key]
            if label in tab.index:
                cov, n = tab.loc[label, "coverage"], int(tab.loc[label, "n"])
                line.append(f"{cov:.3f} ({n})" if with_n else f"{cov:.3f}")
            else:
                line.append("—")
        body.append(line)
    return _table([""] + [LABELS[s] for s in present], body)


def _hour_section(present: Mapping[str, dict], alpha: float) -> str:
    """Per hour of the target day: coverage and interval score of the delivered band.

    Diagnostic only (nothing here feeds the calibrator). The solar series has only
    its daylight hours. A cell with at least ``HOUR_FLAG_MIN_N`` hours and coverage
    below ``HOUR_FLAG_COVERAGE`` becomes one "achado" line.
    """
    hours = sorted({h for r in present.values() for h in r["by_hour"].index})
    header = ["hora"]
    for s in present:
        header += [f"{LABELS[s]} cobertura", f"{LABELS[s]} IS/cap"]
    rows, flags = [], []
    for h in hours:
        row = [f"{h:02d}"]
        for s, r in present.items():
            tab = r["by_hour"]
            if h in tab.index:
                cov = float(tab.loc[h, "coverage"])
                row += [f"{cov:.3f}", _f(tab.loc[h, "interval_score"])]
                if cov < HOUR_FLAG_COVERAGE and tab.loc[h, "n"] >= HOUR_FLAG_MIN_N:
                    flags.append(
                        f"{LABELS[s]} {h:02d} h ({f'{cov:.2f}'.replace('.', ',')}, "
                        f"n = {int(tab.loc[h, 'n'])})"
                    )
            else:
                row += ["—", "—"]
        rows.append(row)
    limit = f"{HOUR_FLAG_COVERAGE:.2f}".replace(".", ",")
    verdict = (
        f"**Achado:** cobertura do entregue abaixo de {limit} em " + "; ".join(flags)
        if flags
        else f"Nenhuma hora com cobertura abaixo de {limit} "
        f"(células com n ≥ {HOUR_FLAG_MIN_N})."
    )
    return "\n".join(
        [
            f"Por hora do dia do alvo (cobertura do intervalo entregue, alvo 0,80, "
            f"e interval score α = {alpha:g} /capacidade; solar só nas horas de dia):",
            "",
            _table(header, rows),
            "",
            verdict + " Só diagnóstico: o calibrador não muda.",
        ]
    )


def _dm_table(present: Mapping[str, dict], protocol: Mapping, min_days: int) -> str:
    lag = protocol["metric"]["dm_hac_lag_days"]
    body = []
    family = descriptive_m(protocol)
    for sid, r in present.items():
        for name in BASELINES:
            dm = r["dm"][name]
            if dm is None:
                body.append(
                    [
                        LABELS[sid],
                        BASELINE_LABEL[name],
                        str(r["n_days"]),
                        "—",
                        "—",
                        "—",
                        "—",
                        "sem dados ou n insuficiente",
                    ]
                )
                continue
            if dm.get("p_holm") is None:  # a descriptive extra row (served recipe)
                sig = "fora da família (descritiva)"
            else:
                sig = "sim" if dm["p_holm"] < protocol["promotion"]["alpha"] else "não"
            if r["n_days"] < min_days:
                sig = f"{sig} (ainda não significativo: n < {min_days})"
            body.append(
                [
                    LABELS[sid],
                    BASELINE_LABEL[name],
                    str(dm["n"]),
                    _f(dm["mean_diff_cap"], 4),
                    _f(dm["stat"], 2),
                    _f(dm["p"], 4),
                    _f(dm.get("p_holm"), 4),
                    sig,
                ]
            )
    head = [
        "série",
        "referência",
        "dias",
        "Δ CRPS/cap (modelo − ref.)",
        "DM-HLN",
        "p",
        f"p Holm (descritiva, m={family})",
        f"significativo (α={protocol['promotion']['alpha']})",
    ]
    note = (
        f"\nPerda = CRPS completo por hora (ref. pontual: |y − x|), média por dia "
        f"de emissão; variância de Newey-West (Bartlett) com lag {lag} dias, correção "
        "de Harvey-Leybourne-Newbold (h = 1), t de Student com n − 1 gl, bicaudal. "
        "Δ negativo = o modelo tem CRPS menor. Família descritiva: só informa, "
        "nunca promove."
    )
    return _table(head, body) + "\n" + note


PIT_ORDER = ["ne_points", "ne_eol", "ne_sol", "cacimbas", "malhadinha"]
PIT_LABELS = {
    "ne_points": "NE eólica, ne_points (servida)",
    "ne_eol": "NE eólica, P",
    "ne_sol": "NE solar, P",
}


def _pit_test_table(results: Mapping[str, dict | None]) -> list[str]:
    tests = {
        s: results[s]["pit_test"]
        for s in PIT_ORDER
        if (results.get(s) or {}).get("pit_test")
    }
    if not tests:
        return [
            "Nenhuma série com dias suficientes para o bootstrap em bloco (mínimo "
            f"{MIN_BLOCKS_PIT} blocos de dias).",
            "",
        ]
    name = {s: PIT_LABELS.get(s, LABELS[s]) for s in tests}
    out = [
        _table(
            [
                "série",
                "dias",
                "horas",
                "KS",
                "p iid",
                "p bloco",
                "χ²",
                "p iid",
                "p bloco",
                "faixa ±",
            ],
            [
                [
                    name[s],
                    str(t["n_days"]),
                    str(t["n"]),
                    _f(t["ks"], 4),
                    _p(t["ks_p_iid"]),
                    _p(t["ks_p_block"]),
                    _f(t["chi2"], 1),
                    _p(t["chi2_p_iid"]),
                    _p(t["chi2_p_block"]),
                    _f(t["band"], 3),
                ]
                for s, t in tests.items()
            ],
        ),
        "",
        "Reliability P(y ≤ q_τ) com IC 95 % pontual do bootstrap em bloco; * = o IC "
        "não contém τ:",
        "",
    ]
    rows = []
    for s, t in tests.items():
        cells = [
            f"{v:.3f} [{lo:.3f}; {hi:.3f}]" + ("*" if not lo <= tau <= hi else "")
            for tau, v, lo, hi in zip(
                t["levels"], t["reliability"], t["rel_lo"], t["rel_hi"], strict=True
            )
        ]
        rows.append([name[s], *cells])
    out += [_table(["série"] + [f"{t:.1f}" for t in RELIABILITY_LEVELS], rows), ""]
    return out


def _p(x: float) -> str:
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def _pit_test_section(
    dev: Mapping[str, dict | None], pro: Mapping[str, dict | None], protocol: Mapping
) -> str:
    metric = protocol["metric"]
    block = int(metric["dm_hac_lag_days"]) + 1
    out = [
        "## Teste formal de uniformidade do PIT e reliability com IC",
        "",
        "Diagnóstico descritivo (fora das duas famílias de Holm; nenhum p abaixo "
        "promove ou rebaixa nada). PIT aleatorizado da grade alinhada, as mesmas horas "
        "do CRPS completo. **KS** = sup_t |F(t) − t| e **χ²** de Pearson em "
        f"{metric['pit_bins']} bins ({int(metric['pit_bins']) - 1} gl). As horas de "
        "um dia de emissão dividem o tempo, então o **p iid** (scipy, horas como "
        "independentes) é otimista; o **p bloco** vem do bootstrap circular em blocos "
        f"móveis de {block} dias de emissão inteiros (o mesmo bloco do IC do skill), "
        "centrado: a lei nula do desvio é a da curva reamostrada em volta da observada "
        "(1000 réplicas, semente 0; o KS do bootstrap usa uma grade de 999 pontos). "
        "**faixa ±** = meia largura da faixa simultânea de 95 % em volta da ECDF "
        "inteira. **Os dois são aproximados e tendem a otimistas** quando a "
        "persistência entre dias passa do bloco: num Monte Carlo sob H0 com AR(1) "
        "entre dias, a rejeição a 5 % ficou perto do nominal em 300 dias com "
        "φ = 0,7, mas uma revisão independente mediu 10 % (φ = 0,4) e 18 % "
        "(φ = 0,7) em 646 dias. Leia como rejeição firme só p bloco < 0,001 com o "
        "KS várias vezes a faixa; p bloco "
        "entre 0,001 e 0,05 é limítrofe. Com milhares de horas, um desvio pequeno já "
        "rejeita: leia o tamanho na reliability.",
        "",
        "Séries: **ne_points (servida)** é a receita da NE eólica servida desde "
        "2026-11-04 (`config/serving.toml`): no desenvolvimento, o backtest do braço "
        "A da H50 (`operational_d1_preds_points_A.parquet`, a semente do calibrador "
        "dela) com o calibrador de produção refeito; no prospectivo, os logs "
        "travados da sombra (`data/forecasts/shadow/ne_points/`). **P** é a produção "
        "(no prospectivo, o arquivo travado servido; a eólica dele passa a ser a "
        "ne_points a partir de 2026-11-04). Usinas: sempre a produção.",
        "",
        "### Desenvolvimento (já visto)",
        "",
        *_pit_test_table(dev),
        "### Prospectivo (travado)",
        "",
        *_pit_test_table(pro),
    ]
    return "\n".join(out)


def _families(protocol: Mapping) -> str:
    """The two Holm families the protocol declares, each with its own m."""
    hp, hd = protocol["holm"]["promotion"], protocol["holm"]["descriptive"]
    m_desc = descriptive_m(protocol)
    n_series, n_base = (
        len(protocol["series"]["ids"]),
        len(protocol["report"]["baselines"]),
    )
    rows = [
        [
            "(i) **família de promoção**",
            "candidato contra incumbente, por série, só no holdout prospectivo",
            "declarado a cada rodada: séries pontuadas × candidatos da rodada",
            "sim" if hp["promotes"] else "nunca promove",
            "`scripts/shadow.py scoreboard` (não calculada neste relatório)",
        ],
        [
            "(ii) **família descritiva**",
            "modelo entregue contra as referências: "
            + ", ".join(BASELINE_LABEL[b] for b in protocol["report"]["baselines"]),
            f"m = {m_desc} ({n_series} séries × {n_base} referências)",
            "sim" if hd["promotes"] else "nunca promove",
            "este relatório (ambos os holdouts, p-valores exploratórios)",
        ],
    ]
    return (
        "## Famílias de comparações múltiplas (Holm)\n\n"
        "Duas famílias, nunca misturadas: cada p-valor pertence a uma só e é "
        "ajustado com o m dela (célula sem dados conta como p = 1).\n\n"
        + _table(["família", "comparação", "m", "promove?", "onde"], rows)
        + "\n"
    )


def render(
    dev: Mapping[str, dict | None],
    pro: Mapping[str, dict | None],
    protocol: Mapping,
    checks: Mapping[str, str],
    *,
    sha: str,
    today: str,
    extra: Mapping[str, Mapping[str, dict | None]] | None = None,
) -> str:
    """``extra``: per phase ("dev", "prospective"), descriptive series that only
    enter the PIT-test section (the served ne_points)."""
    dv, pr = protocol["holdout"]["development"], protocol["holdout"]["prospective"]
    head = f"""# Avaliação probabilística: distribuição completa, PIT, DM

Gerado em {today} por `scripts/eval_report.py`. Protocolo congelado:
`config/eval_protocol.toml` (v{protocol["protocol"]["version"]}), **sha256 `{sha}`**.

**O que mudou na medição.** O CRPS que os relatórios traziam sai dos quantis BRUTOS
q10/q50/q90 do modelo (cobertura 0,61 na eólica NE), integrado só em τ ∈ [0,1; 0,9] por
3 pontos e, na solar, dividido também pelas horas de noite. Aqui a distribuição
preditiva é a do que é ENTREGUE: os quantis empíricos dos resíduos da MESMA janela que o
conformal de produção usa (60 resíduos por hora-alvo, só alvos já observados na emissão,
normalização no nascer do sol da solar), em 99 níveis τ = i/100, **deformados por um
warp linear por partes** para que o nível 0,1 caia exatamente em `conf_lo`, o 0,5 na
mediana entregue e o 0,9 em `conf_hi` (a metade inferior e a superior são escalonadas
separadamente; corte em 0 MW; monotônica). Assim a cobertura 10–90 da grade é a do
intervalo entregue. O CRPS completo integra a perda pinball em τ ∈ (0, 1) (N(0,1):
0,5641 contra 1/√π = 0,5642). A coluna "3 pts antigo" reproduz o número dos relatórios
anteriores.

A grade BRUTA da janela (sem o warp) fica como diagnóstico secundário: seu 10–90 cobre
menos que o intervalo entregue, porque o conformal usa ranks de amostra finita e o ACI,
que alargam o intervalo. Limites: as caudas além de τ = 0,01/0,99 repetem o último
quantil; a forma entre e além das âncoras é a da janela; a climatologia usa a história
anterior ao início de cada holdout. Ancorar o nível 0,5 no q50 entregue expõe o
viés do q50 em relação à mediana dos resíduos recentes: veja a reliability em
τ = 0,5 (ideal 0,5).

Comparação: perda diária = média do CRPS das horas avaliadas do dia de emissão; o
teste usa essa série (uma observação por dia), não as 24 horas.

**Desvio de método (2026-10-25, antes de qualquer veredito prospectivo).** O holdout
prospectivo passa a ser pontuado na faixa de 80 % SERVIDA, o q10/q90 gravado no
arquivo travado, com a grade densa realinhada a ela pela forma da janela; antes, na
faixa refeita no dia do relatório. Motivo: um refit reescreve a semente do calibrador
e o ONS revisa o realizado, então o refeito se afasta do servido (H112,
`live_coverage_diag.md`). Vale para este relatório (commit a04a275) e, por decisão do
usuário, para o placar das sombras (`shadow_scoreboard.md`, produção e cada variante).
Nenhuma célula tinha veredito (n < 90 dias em todas); o refeito fica só na verificação
da reprodução. O protocolo (v3) não muda: a métrica primária já é o CRPS da
distribuição entregue.
"""
    dev_sec = _phase_section(
        dev,
        protocol,
        title=f"Holdout de desenvolvimento ({dv['start']} a {dv['end']}): JÁ VISTO",
        banner=(
            "> **Já visto.** Esta janela foi reusada em 6-7 estudos de promoção. Serve "
            "para descrever, não para promover (`usable_for_promotion = false`). Os "
            "p-valores "
            "abaixo são exploratórios."
        ),
    )
    pro_sec = _phase_section(
        pro,
        protocol,
        title=f"Holdout prospectivo (a partir de {pr['start']}): placar travado",
        banner=(
            f"> **Único válido para promoção**, e só com n ≥ "
            f"{protocol['promotion']['min_days']} "
            "dias. Abaixo disso: ainda não significativo. Entram só emissões gravadas "
            "antes da "
            "primeira hora-alvo e com as 24 horas publicadas.\n>\n"
            "> **Separado por receita (decisão do usuário, 2026-11-03).** NE eólica = "
            "P em todos os dias: a partir de 2026-11-04 as linhas de P vêm de "
            "`data/forecasts/shadow/prod_legacy/` nos dias em que outra receita foi "
            "servida. NE eólica, ne_points servida = só os dias em que a coluna "
            "`recipe` do log travado diz `ne_points` (calibrada sobre o backtest do "
            "braço A da "
            "H50): descritiva, fora da família de Holm (m não muda)."
        ),
    )
    chk = [
        "## Verificações da reprodução",
        "",
        "O calibrador de produção é refeito sobre a semente do backtest mais as "
        "emissões travadas e comparado com o intervalo gravado em cada arquivo. "
        "Diferença de poucos MW = reprodução (arredondamento e revisões do ONS); "
        "diferença de centenas de MW em uma emissão = o arquivo foi gerado por outro "
        "artefato que o de hoje. Causa provável das emissões de 2026-10-13 e 10-14: "
        "outra crítica mediu que o `model_sha256` delas difere do artefato atual "
        "(houve refit depois) e que o ONS foi revisado desde então; não "
        "investigado mais aqui.",
        "",
    ]
    chk += [f"- {k}: {v}" for k, v in checks.items()]
    rules = protocol["promotion"]
    tail = f"""

## Regra de promoção (do protocolo)

n ≥ {rules["min_days"]} dias do holdout prospectivo; métrica primária
`{rules["primary_metric"]}`;
Diebold-Mariano-HLN com correção de Holm da **família de promoção**
({", ".join(rules["comparisons"])} por série, m declarado a cada rodada) e
α = {rules["alpha"]}; o candidato precisa de perda menor e diferença significativa.
Os testes contra as referências deste relatório pertencem à família descritiva e
não promovem nada.
"""
    extra = extra or {}
    pit_sec = _pit_test_section(
        {**dev, **extra.get("dev", {})},
        {**pro, **extra.get("prospective", {})},
        protocol,
    )
    return "\n".join(
        [head, _families(protocol), dev_sec, pro_sec, pit_sec, "\n".join(chk), tail]
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def replay_check(frame: pd.DataFrame) -> str:
    """Replayed conformal interval vs the interval written in the locked files."""
    if "file_q10" not in frame:
        return "sem emissões prospectivas"
    lo, hi = (
        ("replay_lo", "replay_hi") if "replay_lo" in frame else ("conf_lo", "conf_hi")
    )
    live = frame[(frame["phase"] == "prospective") & frame["file_q10"].notna()]
    live = live[live[lo].notna()]
    if live.empty:
        return "sem emissões prospectivas"
    gap = np.maximum(
        (live[lo] - live["file_q10"]).abs(),
        (live[hi] - live["file_q90"]).abs(),
    )
    per_day = gap.groupby(live["issue_date"]).max()
    return "; ".join(f"{d:%m-%d} {v:.3g} MW" for d, v in per_day.items())


def specs() -> list[Spec]:
    cap = reference_capacity()
    out = [
        Spec("ne_sol", "sol", cap["sol"], True),
        Spec("ne_eol", "eol", cap["eol"], True),
    ]
    out += [Spec(p.id, p.tech, p.capacity_mw, False) for p in load_plants()]
    return out


def ne_points_spec() -> Spec:
    """The served NE wind recipe (config/serving.toml) as a descriptive series."""
    return Spec(
        "ne_eol",
        "eol",
        reference_capacity()["eol"],
        True,
        dev_preds="points_A",
        forecasts=FORECASTS / "shadow" / "ne_points",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    protocol = load_protocol()
    dev: dict[str, dict | None] = {}
    pro: dict[str, dict | None] = {}
    checks: dict[str, str] = {}
    wanted = set(protocol["series"]["ids"])
    for spec in (s for s in specs() if s.id in wanted):
        logger.info("%s ...", spec.id)
        frame = build_series_frame(spec, protocol)
        dev[spec.id] = score_phase(frame, "dev", spec, protocol)
        pro[spec.id] = score_phase(frame, "prospective", spec, protocol)
        checks[
            f"{LABELS[spec.id]}: maior diferença, por emissão, entre o intervalo "
            "conformal reproduzido e o gravado no arquivo travado"
        ] = replay_check(frame)
    add_holm(dev, protocol)
    add_holm(pro, protocol)
    extra: dict[str, dict[str, dict | None]] = {"dev": {}, "prospective": {}}
    if "ne_eol" in wanted:
        logger.info("ne_points (served NE wind, PIT test only) ...")
        points = ne_points_spec()
        frame = build_series_frame(points, protocol)
        extra["dev"]["ne_points"] = score_phase(frame, "dev", points, protocol)
        extra["prospective"]["ne_points"] = score_phase(
            frame, "prospective", points, protocol
        )
    if "ne_eol" in wanted:  # after Holm: the served recipe never enters the family
        served = replace(ne_points_spec(), forecasts=None, recipe="ne_points")
        frame = build_series_frame(served, protocol)
        pro["ne_points_served"] = score_phase(frame, "prospective", served, protocol)
    text = render(
        dev,
        pro,
        protocol,
        checks,
        sha=sha256_of(PROTOCOL_PATH),
        today=pd.Timestamp.now(TZ).date().isoformat(),
        extra=extra,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
