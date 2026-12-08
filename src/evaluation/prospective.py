"""Prospective scoreboard: locked D+1 forecasts vs what actually happened.

Forecast files (``data/forecasts/D+1_<issue>.parquet``) are written once at
issue time and never modified; this module only *reads* them, joins the ONS
realized generation for targets that have already been published, and
computes cumulative skill vs operational persistence, CRPS and q10–q90
coverage. Solar coverage and median reliability count daytime hours only
(clear-sky GHI > 0), as in the backtest. CRPS uses the published (calibrated)
q10/q50/q90 over τ ∈ [0.1, 0.9]; persistence is scored by the same function, so CRPSS is
like-for-like.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from data.sources.ons import load_capacity_reference
from evaluation.metrics import rmse, skill_score
from evaluation.probabilistic import coverage_rate, crps_quantile

QUANTILE_COLUMNS = ("q10", "q50", "q90")
TAUS = (0.1, 0.5, 0.9)
# A first honest number needs ~30 independent issue days (one D+1 day each).
MIN_ISSUES = 30
# Below ~90 scored days a window is dominated by weather luck, not model skill.
STABLE_DAYS = 90
# one resampling for window rows and history: the last history point equals the window
N_BOOT = 1000


def reference_capacity() -> dict[str, float]:
    """CRPS / width normalization (MW, keys ``sol``/``eol``).

    The fixed NE reference of the backtest (``operational_d1.py``), so a scoreboard
    number and the backtest report are the same unit. ANEEL SIGA stays only in the
    ingestion gate: it moves with new plants and made the same error 34 % smaller.
    """
    ref = load_capacity_reference()["NE"]
    return {"sol": float(ref["SOL"]), "eol": float(ref["EOL"])}


def normalization_note(capacity: Mapping[str, float] | None = None) -> str:
    cap = capacity or reference_capacity()
    return (
        f"mesma normalização do backtest (referência fixa do NE: SOL "
        f"{cap['sol']:.0f} MW, EOL {cap['eol']:.0f} MW)"
    )


NORMALIZATION_NOTE = normalization_note()


def join_realized(
    forecasts: pd.DataFrame, realized: Mapping[str, pd.Series], *, key: str = "tech"
) -> pd.DataFrame:
    """Rows of fully published D+1 days, with realized ``y`` (MW) joined.

    ``key`` is the column that names a series: ``tech`` for the NE aggregate
    (``sol``/``eol``), ``plant_id`` for one plant. ``realized`` is keyed by it.
    """
    parts = []
    for tech, rows in forecasts.groupby(key):
        series = realized.get(str(tech))
        if series is None or series.empty:
            continue
        y = series.reindex(pd.DatetimeIndex(rows["target_time"])).to_numpy()
        parts.append(rows.assign(y=y))
    if not parts:
        return forecasts.iloc[0:0].assign(y=[])
    joined = pd.concat(parts, ignore_index=True)
    if "issued_at" in joined.columns:
        # Prospective means locked before the outcome: drop any issue written
        # after its first target hour began (e.g. a backfilled replay).
        first_target = joined.groupby([key, "issue_date"])["target_time"].transform(
            "min"
        )
        joined = joined[joined["issued_at"] < first_target]
    # Score a D+1 only once all of its hours are published (no partial days).
    complete = joined.groupby([key, "issue_date"])["y"].transform(
        lambda y: y.notna().all()
    )
    return joined[complete].reset_index(drop=True)


def _scorable(part: pd.DataFrame) -> pd.DataFrame:
    """Hours with a realized value, all three quantiles and a persistence value.

    A single missing hour (no forecast, or no D-1 observation) is skipped
    instead of turning the whole window's RMSE/CRPS into NaN.
    """
    return part.dropna(subset=["y", *QUANTILE_COLUMNS, "persistence"])


def rolling_scoreboard(
    joined: pd.DataFrame,
    capacity: Mapping[str, float],
    *,
    key: str = "tech",
    windows: tuple[int, ...] = (30, 90),
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> pd.DataFrame:
    """Skill over the last ``w`` days of scored targets, with a 95 % CI.

    The CI is a moving-block bootstrap over issue days (7-day blocks, like the
    backtest; weather errors are autocorrelated across days), so it reflects the
    weather luck a short window is exposed to.
    ``stable`` is False below ``STABLE_DAYS`` scored days: in the backtest a
    single 30-day window ranged from ~0.0 to ~0.5 skill for the same model.
    """
    from models.d1 import block_bootstrap_skill

    rows = []
    for tech, part in joined.groupby(key):
        part = _scorable(part)
        target_day = pd.DatetimeIndex(part["target_time"]).tz_localize(None).normalize()
        last = target_day.max()
        for window in windows:
            sel = part[target_day > last - pd.Timedelta(days=window)]
            y = sel["y"].to_numpy(float)
            q50 = sel["q50"].to_numpy(float)
            ref = sel["persistence"].to_numpy(float)
            days = sel["issue_date"].to_numpy()
            n_days = int(sel["issue_date"].nunique())
            if n_days >= 2:
                skill, low, high = block_bootstrap_skill(
                    y, q50, ref, days, n_boot=n_boot, seed=seed
                )
            else:
                skill, low, high = (
                    skill_score(rmse(y, q50), rmse(y, ref)),
                    np.nan,
                    np.nan,
                )
            metrics = _probabilistic(sel, float(capacity[str(tech)]))
            rows.append(
                {
                    key: tech,
                    "window_days": window,
                    "n_days": n_days,
                    "window_end": last.date().isoformat(),
                    "skill": skill,
                    "skill_ci_low": low,
                    "skill_ci_high": high,
                    **metrics,
                    "stable": n_days >= STABLE_DAYS,
                }
            )
    return pd.DataFrame(rows)


def rolling_history(
    joined: pd.DataFrame,
    *,
    key: str = "tech",
    window: int = 30,
    min_days: int = 7,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> pd.DataFrame:
    """Trailing-``window`` skill (95 % CI) at every scored target day.

    The series starts once ``min_days`` days are in the window, so readers see
    how much the number moves before it settles instead of one headline value.
    """
    from models.d1 import block_bootstrap_skill

    rows = []
    for tech, part in joined.groupby(key):
        part = _scorable(part)
        target_day = pd.DatetimeIndex(part["target_time"]).tz_localize(None).normalize()
        for day in sorted(target_day.unique()):
            sel = part[
                (target_day <= day) & (target_day > day - pd.Timedelta(days=window))
            ]
            n_days = int(sel["issue_date"].nunique())
            if n_days < min_days:
                continue
            skill, low, high = block_bootstrap_skill(
                sel["y"],
                sel["q50"],
                sel["persistence"],
                sel["issue_date"].to_numpy(),
                n_boot=n_boot,
                seed=seed,
            )
            rows.append(
                {
                    key: tech,
                    "date": pd.Timestamp(day).date().isoformat(),
                    "n_days": n_days,
                    "skill": skill,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    columns = [key, "date", "n_days", "skill", "ci_low", "ci_high"]
    return pd.DataFrame(rows, columns=columns)


def _daytime(part: pd.DataFrame) -> np.ndarray:
    """Hours that count for the solar (clear-sky GHI > 0, the protocol's solar_mask).

    Every hour counts for any other series. A solar night realizes 0 MW, so counting
    it would read as covered and as at-or-below the median whatever was forecast.
    """
    if "tech" in part.columns and (part["tech"] == "sol").all():
        return (part["clearsky_ghi"] > 0).to_numpy()
    return np.ones(len(part), dtype=bool)


def _probabilistic(part: pd.DataFrame, cap: float) -> dict[str, float]:
    y = part["y"].to_numpy(float)
    q = part[list(QUANTILE_COLUMNS)].to_numpy(float)
    ref = part["persistence"].to_numpy(float)
    crps = crps_quantile(y, q, TAUS) / cap
    crps_ref = crps_quantile(y, np.repeat(ref[:, None], 3, axis=1), TAUS) / cap
    mask = _daytime(part)
    return {
        "mae_mw": float(np.mean(np.abs(y - q[:, 1]))),
        "crps": crps,
        "crpss_vs_persistence": skill_score(crps, crps_ref),
        "coverage_q10_q90": coverage_rate(y[mask], q[mask, 0], q[mask, 2]),
        "width": float(np.mean(q[mask, 2] - q[mask, 0]) / cap),
    }


def scoreboard(
    joined: pd.DataFrame, capacity: Mapping[str, float], *, key: str = "tech"
) -> pd.DataFrame:
    """Cumulative metrics per series (``capacity`` normalizes CRPS/width, MW)."""
    rows = {}
    for tech, part in joined.groupby(key):
        part = _scorable(part)
        y = part["y"].to_numpy(float)
        ref = part["persistence"].to_numpy(float)
        rows[tech] = {
            "n_issues": part["issue_date"].nunique(),
            "n_hours": len(part),
            "first_issue": part["issue_date"].min(),
            "last_issue": part["issue_date"].max(),
            "skill_vs_persistence": skill_score(
                rmse(y, part["q50"].to_numpy(float)), rmse(y, ref)
            ),
            **_probabilistic(part, float(capacity[str(tech)])),
            "enough_issues": part["issue_date"].nunique() >= MIN_ISSUES,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def median_reliability(
    joined: pd.DataFrame, *, key: str = "tech", min_issues: int = MIN_ISSUES
) -> pd.Series:
    """P(y <= q50) per series, the reliability of the published median (ideal 0.5).

    Solar counts daytime hours only, as its coverage does (``_daytime``).

    Withheld (NaN) below ``min_issues`` scored issue days, the same gate as the
    scoreboard's ``enough_issues``: a few days of weather say nothing about the median
    (4 live days of the NE wind read 0.77 while the 2026 backtest reads 0.65).
    """
    out = {}
    for tech, part in joined.groupby(key):
        part = _scorable(part)
        enough = part["issue_date"].nunique() >= min_issues
        part = part[_daytime(part)]
        out[tech] = (
            float(np.mean(part["y"].to_numpy(float) <= part["q50"].to_numpy(float)))
            if enough
            else np.nan
        )
    return pd.Series(out, dtype=float)


__all__ = [
    "MIN_ISSUES",
    "STABLE_DAYS",
    "join_realized",
    "median_reliability",
    "rolling_history",
    "rolling_scoreboard",
    "scoreboard",
]
