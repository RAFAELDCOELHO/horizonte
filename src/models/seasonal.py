"""Seasonal (1-3 month) capacity-factor outlook for NE wind and solar, ENSO-conditioned.

Deliberately tiny, because the record is short (2019+, ~7 samples per calendar
month) and the fleet grew a lot:

* target: monthly **capacity factor** = generation / dated ANEEL capacity, which
  strips the fleet-growth trend;
* ``climatology``: mean CF of the target calendar month;
* ``enso``: climatology + OLS slope on the latest **published** ONI (anomaly
  ``y - clim`` regressed on ONI);
* Gaussian predictive distribution (sigma from in-sample residuals, degrees of
  freedom corrected), so MAE / RMSE / CRPS / 10-90 % band all come from one fit;
* validation: leave-one-year-out (LOYO), ENSO vs climatology, with the spread
  of the per-year loss difference as the honest uncertainty.

Point-in-time rule: an outlook issued on ``issue`` may only use ONI whose
``oni_publication_date`` (15th of month m+2) is <= ``issue``. The ONI is taken as
of the **first day of the issue month**, the same convention as the backtest, so
the lag to the target month is ``horizon + 3`` months (4-6 for horizons 1-3).

LOYO is not causal (it trains on later years too); with ~7 years it is the only
split that keeps every calendar month represented. Timestamps are UTC-3.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from data.contracts import FORTALEZA_TZ
from data.operational import LeakageError, oni_publication_date

TECHS = ("sol", "eol")
HORIZONS = (1, 2, 3)
MIN_COVERAGE = 0.9  # drop months with <90 % of their hours observed
Z90 = float(stats.norm.ppf(0.9))  # 10-90 % band half-width in sigmas
_SQRT_PI = float(np.sqrt(np.pi))

CapacityFn = Callable[[Any], dict[str, float]]


# --------------------------------------------------------------------------- data


def monthly_cf(hourly: pd.DataFrame, capacity: CapacityFn) -> pd.DataFrame:
    """Monthly capacity factor ``sol``/``eol`` (+ ``coverage``), PeriodIndex("M").

    ``hourly`` has ``timestamp`` (tz-aware, UTC-3), ``ne_sol``, ``ne_eol`` in MW.
    ``capacity(day)`` returns ``{"SOL": MW, "EOL": MW}`` in operation that day.
    CF = sum(generation) / sum(capacity) over observed hours.
    """
    frame = hourly.copy()
    ts = pd.DatetimeIndex(frame["timestamp"])
    local = ts.tz_convert(FORTALEZA_TZ) if ts.tz is not None else ts
    frame["day"] = local.tz_localize(None).normalize()
    frame["month"] = local.tz_localize(None).to_period("M")
    caps = {d: capacity(d) for d in frame["day"].unique()}
    # capacity only counts in hours whose generation was observed
    frame["cap_sol"] = (
        frame["day"].map(lambda d: caps[d]["SOL"]).where(frame["ne_sol"].notna(), 0.0)
    )
    frame["cap_eol"] = (
        frame["day"].map(lambda d: caps[d]["EOL"]).where(frame["ne_eol"].notna(), 0.0)
    )
    grouped = frame.groupby("month")
    out = pd.DataFrame(
        {
            "sol": grouped["ne_sol"].sum() / grouped["cap_sol"].sum(),
            "eol": grouped["ne_eol"].sum() / grouped["cap_eol"].sum(),
            "coverage": grouped.size() / (grouped.size().index.days_in_month * 24),
        }
    )
    return out[out["coverage"] >= MIN_COVERAGE]


def _issue_ts(issue: Any) -> pd.Timestamp:
    ts = pd.Timestamp(issue)
    return (
        ts.tz_localize(FORTALEZA_TZ) if ts.tz is None else ts.tz_convert(FORTALEZA_TZ)
    )


def latest_published_oni(
    oni: pd.Series, issue: Any
) -> tuple[pd.Timestamp, float, pd.Timestamp]:
    """(center month-end, value, publication) of the newest ONI published by issue."""
    when = _issue_ts(issue)
    for center in sorted(oni.index, reverse=True):
        published = oni_publication_date(center)
        if published <= when:
            return pd.Timestamp(center), float(oni.loc[center]), published
    raise LeakageError(f"no ONI published on or before {when.date()}")


def assert_oni_published(published: pd.Timestamp, issue: Any) -> None:
    if published > _issue_ts(issue):
        raise LeakageError(
            f"ONI published {published.date()} used for an outlook issued "
            f"{_issue_ts(issue).date()}"
        )


def _month_start(month: pd.Period) -> pd.Timestamp:
    return month.to_timestamp()


def build_frame(cf: pd.DataFrame, oni: pd.Series, horizon: int) -> pd.DataFrame:
    """One row per target month: CFs plus the ONI available ``horizon`` months ahead.

    The issue date is the first day of ``target - horizon``; the ONI is the latest
    published by then. Months without a published ONI are dropped.
    """
    rows = []
    for target, row in cf.iterrows():
        issue = _month_start(target - horizon)  # type: ignore[operator]
        try:
            center, value, published = latest_published_oni(oni, issue)
        except LeakageError:
            continue
        assert_oni_published(published, issue)
        rows.append(
            {
                "month": target,
                "year": target.year,
                "moy": target.month,
                "sol": row["sol"],
                "eol": row["eol"],
                "issue": _issue_ts(issue),
                "oni": value,
                "oni_center": center,
                "oni_pub": published,
            }
        )
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------- model


@dataclass(frozen=True)
class Fit:
    clim: pd.Series  # index 1..12
    intercept: float
    slope: float
    sigma_clim: float
    sigma_enso: float

    def predict(self, moy: int, oni: float) -> tuple[float, float]:
        """(climatology, ENSO) point forecasts for one target month."""
        base = float(self.clim.get(moy, np.nan))
        return base, base + self.intercept + self.slope * oni


def fit(train: pd.DataFrame, tech: str) -> Fit:
    clim = train.groupby("moy")[tech].mean()
    anom = train[tech] - train["moy"].map(clim)
    n = len(train)
    slope, intercept = np.polyfit(train["oni"], anom, 1) if n > 2 else (0.0, 0.0)
    resid_c = anom
    resid_e = anom - (intercept + slope * train["oni"])
    df_c = max(n - len(clim), 1)
    df_e = max(n - len(clim) - 2, 1)
    return Fit(
        clim=clim,
        intercept=float(intercept),
        slope=float(slope),
        sigma_clim=float(np.sqrt((resid_c**2).sum() / df_c)),
        sigma_enso=float(np.sqrt((resid_e**2).sum() / df_e)),
    )


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (y - mu) / sigma
    return sigma * (
        z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / _SQRT_PI
    )


def loyo(frame: pd.DataFrame, tech: str) -> pd.DataFrame:
    """Out-of-sample predictions, holding out each calendar year in turn."""
    out = []
    for year in sorted(frame["year"].unique()):
        train, test = frame[frame["year"] != year], frame[frame["year"] == year]
        model = fit(train, tech)
        for _, r in test.iterrows():
            pc, pe = model.predict(int(r["moy"]), float(r["oni"]))
            out.append(
                {
                    "year": year,
                    "y": r[tech],
                    "p_clim": pc,
                    "p_enso": pe,
                    "s_clim": model.sigma_clim,
                    "s_enso": model.sigma_enso,
                }
            )
    return pd.DataFrame(out).dropna()


def skill_row(pred: pd.DataFrame) -> dict[str, float | int | bool]:
    """MAE/RMSE/CRPS climatology vs ENSO, plus the year-to-year spread of the gain."""
    y = pred["y"].to_numpy()
    res: dict[str, float | int | bool] = {"n": len(pred)}
    for name in ("clim", "enso"):
        mu, s = pred[f"p_{name}"].to_numpy(), pred[f"s_{name}"].to_numpy()
        res[f"mae_{name}"] = float(np.mean(np.abs(y - mu)))
        res[f"rmse_{name}"] = float(np.sqrt(np.mean((y - mu) ** 2)))
        res[f"crps_{name}"] = float(np.mean(crps_gaussian(y, mu, s)))
        res[f"cover80_{name}"] = float(np.mean(np.abs(y - mu) <= Z90 * s))
    res["mae_skill"] = 1 - res["mae_enso"] / res["mae_clim"]
    res["crpss"] = 1 - res["crps_enso"] / res["crps_clim"]
    # per-year CRPS difference (enso - clim): negative = ENSO better
    by_year = (
        pd.DataFrame(
            {
                "year": pred["year"],
                "d": crps_gaussian(
                    y, pred["p_enso"].to_numpy(), pred["s_enso"].to_numpy()
                )
                - crps_gaussian(
                    y, pred["p_clim"].to_numpy(), pred["s_clim"].to_numpy()
                ),
            }
        )
        .groupby("year")["d"]
        .mean()
    )
    k = len(by_year)
    mean_d = float(by_year.mean())
    half = (
        float(stats.t.ppf(0.975, k - 1) * by_year.std(ddof=1) / np.sqrt(k))
        if k > 1
        else np.nan
    )
    res.update(
        years=k,
        crps_diff_mean=mean_d,
        crps_diff_lo=mean_d - half,
        crps_diff_hi=mean_d + half,
        years_enso_better=int((by_year < 0).sum()),
        # pre-registered rule: ENSO is used only if the whole 95 % CI is below 0
        enso_significant=bool(mean_d + half < 0),
    )
    return res


def skill_table(cf: pd.DataFrame, oni: pd.Series) -> pd.DataFrame:
    rows = []
    for tech in TECHS:
        for h in HORIZONS:
            frame = build_frame(cf, oni, h)
            row: dict[str, Any] = dict(skill_row(loyo(frame, tech)))
            row.update(tech=tech, horizon=h, slope=fit(frame, tech).slope)
            rows.append(row)
    return pd.DataFrame(rows).set_index(["tech", "horizon"])


# ------------------------------------------------------------------------ outlook


def outlook(
    cf: pd.DataFrame,
    oni: pd.Series,
    issue: Any,
    capacity: CapacityFn,
    skill: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Outlook for the three months after ``issue`` (JSON-ready, deterministic)."""
    when = _issue_ts(issue)
    issue_month = pd.Period(when.tz_localize(None), "M")
    center, value, published = latest_published_oni(oni, _month_start(issue_month))
    assert_oni_published(published, when)
    skill = skill if skill is not None else skill_table(cf, oni)
    cap = capacity(when.tz_localize(None).normalize())
    oni_used = {
        "center_month": str(center.to_period("M")),
        "value": round(value, 2),
        "published": str(published.date()),
    }
    result: dict[str, Any] = {
        "issue": str(issue_month),
        "issue_date": str(when.date()),
        "oni_used": oni_used,
        "capacity_mw": {t: cap[t.upper()] for t in TECHS},
        "outlook": {},
    }
    for tech in TECHS:
        months: dict[str, Any] = {}
        for h in HORIZONS:
            frame = build_frame(cf, oni, h)
            model = fit(frame, tech)
            target = issue_month + h
            normal, with_enso = model.predict(target.month, value)
            use_enso = bool(skill.loc[(tech, h), "enso_significant"])
            mu, sigma = (
                (with_enso, model.sigma_enso)
                if use_enso
                else (normal, model.sigma_clim)
            )
            months[str(target)] = _entry(
                h, use_enso, mu, sigma, normal, with_enso, oni_used, cap[tech.upper()]
            )
        months["quarter"] = _quarter(months)
        result["outlook"][tech] = months
    return result


def _entry(
    h: int,
    use_enso: bool,
    mu: float,
    sigma: float,
    normal: float,
    with_enso: float,
    oni_used: dict[str, Any],
    capacity_mw: float,
) -> dict[str, Any]:
    lo, hi = mu - Z90 * sigma, mu + Z90 * sigma
    pct = lambda v: round(100 * (v / normal - 1), 1)  # noqa: E731
    return {
        "horizon": h,
        "method": "enso" if use_enso else "climatology",
        "cf_expected": round(mu, 4),
        "cf_p10": round(lo, 4),
        "cf_p90": round(hi, 4),
        "cf_normal": round(normal, 4),
        "anomaly_pct": pct(mu),
        "anomaly_pct_p10": pct(lo),
        "anomaly_pct_p90": pct(hi),
        "cf_enso": round(with_enso, 4),
        "enso_anomaly_pct": pct(with_enso),
        "mw_expected": round(mu * capacity_mw, 0),
        "oni_used": oni_used,
    }


def _quarter(months: dict[str, Any]) -> dict[str, Any]:
    ents = list(months.values())
    mean = lambda k: float(np.mean([e[k] for e in ents]))  # noqa: E731
    normal, mu = mean("cf_normal"), mean("cf_expected")
    # ponytail: band = mean of monthly bands (assumes monthly errors fully
    # correlated, i.e. conservative); true quarter band is narrower.
    lo, hi = mean("cf_p10"), mean("cf_p90")
    return {
        "months": [k for k in months if k != "quarter"],
        "method": "enso" if all(e["method"] == "enso" for e in ents) else "climatology",
        "cf_expected": round(mu, 4),
        "cf_p10": round(lo, 4),
        "cf_p90": round(hi, 4),
        "cf_normal": round(normal, 4),
        "anomaly_pct": round(100 * (mu / normal - 1), 1),
        "anomaly_pct_p10": round(100 * (lo / normal - 1), 1),
        "anomaly_pct_p90": round(100 * (hi / normal - 1), 1),
        "cf_enso": round(mean("cf_enso"), 4),
        "enso_anomaly_pct": round(100 * (mean("cf_enso") / normal - 1), 1),
        "mw_expected": round(mean("mw_expected"), 0),
    }
