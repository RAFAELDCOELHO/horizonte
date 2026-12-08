"""Input monitoring for the operational forecast: NWP drift, NWP staleness, ONS gaps.

Three independent questions about what the D+1 issue *reads*, answered per series
(NE solar, NE wind, each plant) and alerted by ``scripts/ops_watchdog.py``:

1. **Drift** of the NWP features (shortwave radiation, 100 m wind, cloud cover; the
   pair that matters for the series' technology). The D+1 hours an emission read are
   compared, by PSI, with the same variable at the same site in the *same calendar
   month* of the training history (seasonality is not drift). PSI on ~24 values is
   dominated by weather, so its scale is empirical: the threshold is a quantile of the
   daily PSI the history itself produces (leave-one-year-out), and an alarm needs
   ``STREAK`` emissions in a row above it. ``python -m evaluation.input_monitor``
   re-measures the numbers declared below.
2. **NWP run age / holes**: the run behind each D+1 hour is at most
   ``NWP_MAX_RUN_AGE_H`` old at the 13:00 BRT issue by construction of
   ``select_version`` (6 h cycles, 8 h availability); older means the scheduled run
   had a hole and the issue fell back to an older one (``operational._add_nwp``).
3. **ONS**: last valid hour older than the model tolerates (``LAST_OBS_MAX_AGE``), or
   a gap in the recent store longer than any gap in the history (24 h).

Pure functions; the only I/O is ``load_reference`` / ``save_reference`` / ``load_raw``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.io import write_text_atomic
from data.merge import TECH_SITES
from data.operational import ISSUE_HOUR, LAST_OBS_MAX_AGE
from data.sources.open_meteo import nwp_column, select_version

VARIABLES = ("shortwave_radiation", "wind_speed_100m", "cloud_cover")
TECH_VARS = {
    "sol": ("shortwave_radiation", "cloud_cover"),
    "eol": ("wind_speed_100m", "cloud_cover"),
}
REFERENCE_PATH = "data/operational/nwp_drift_reference.json"
RAW_NWP = "data/raw/open_meteo/gfs_global"  # the training cache (git-ignored)

# --- drift ---------------------------------------------------------------------
# Bin edges as quantiles of the reference. The tails get their own thin bins on
# purpose: with plain quintiles a day wholly in the top quintile (common for wind)
# already saturates the PSI, so a real break cannot be told from weather.
BIN_QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
N_BINS = len(BIN_QUANTILES) + 1
MIN_REF = 200  # hours of reference needed to define the bins
MIN_DAY = 8  # values a day needs to have a PSI
STREAK = 3  # emissions in a row above the threshold
DAYLIGHT = range(6, 18)  # BRT hours kept for shortwave (night is a constant 0)
# Measured by ``python -m evaluation.input_monitor`` on data/raw (2024-01 .. 2026-10,
# 4 series, 4008 series-days): the p99.5 of the daily PSI per variable, leave-one-year-
# out. A single day exceeds it 0.4-0.5 % of the time; three in a row never happened
# (0 alarms; fitted on 2024-25 the same rule also gave 0 on 2026). With 0 events in
# 4008 days the 95 % upper bound is ~0.075 %; 0.1 % is declared.
THRESHOLD_QUANTILE = 0.995
DRIFT_THRESHOLD: dict[str, float] = {
    "shortwave_radiation": 1.7,
    "wind_speed_100m": 3.7,
    "cloud_cover": 2.8,
}
DECLARED_ALARM_RATE = 0.001  # share of series-days the history may alarm on

# --- NWP staleness ---------------------------------------------------------------
NWP_MAX_RUN_AGE_H = 28  # scheduled runs at the 13:00 BRT issue; tight, see the test

# --- ONS -------------------------------------------------------------------------
ONS_MAX_LAG_H = LAST_OBS_MAX_AGE / pd.Timedelta(hours=1)  # 48: last_obs is NaN beyond
ONS_MAX_GAP_H = 24  # the largest gap in the ONS history (operational.py, LAST_OBS)
ONS_GAP_WINDOW = pd.Timedelta(days=7)

ACCUMULATING, OK = "acumulando", "ok"
DRIFT = "alerta_deriva_entrada"
NWP_OLD, NWP_MISSING = "alerta_nwp_velho", "alerta_nwp_faltando"
ONS_LATE, ONS_GAP = "alerta_ons_atrasado", "alerta_ons_buraco"


# --------------------------------------------------------------------------- #
# Which run an hour used
# --------------------------------------------------------------------------- #


def effective(
    frame: pd.DataFrame, variable: str, issue: pd.Timestamp | None = None
) -> pd.DataFrame:
    """The value of ``variable`` the D+1 issue reads at each row of an NWP frame
    (previous-runs layout), the run version it came from and that run's age (h).

    The scheduled version is ``select_version`` at ``issue`` (default: each row is read
    by the 13:00 BRT issue of the day before, as in training); a hole in it takes the
    next older run, exactly as ``operational._add_nwp`` does. A hole in every run stays
    NaN. Index of ``frame`` kept.
    """
    valid = pd.Series(pd.DatetimeIndex(frame["timestamp"]), index=frame.index)
    if issue is None:
        day = valid.dt.tz_convert(FORTALEZA_TZ).dt.normalize()
        issue = day - pd.Timedelta(days=1) + pd.Timedelta(hours=ISSUE_HOUR)
    else:
        issue = pd.Series(pd.Timestamp(issue), index=frame.index)
    version = select_version(valid, issue).to_numpy()
    values = {
        n: frame[nwp_column(variable, n)].to_numpy("float64")
        for n in (1, 2, 3)
        if nwp_column(variable, n) in frame
    }
    for n in (1, 2):
        if n + 1 in values:
            version = np.where((version == n) & np.isnan(values[n]), n + 1, version)
    value = np.select([version == n for n in values], list(values.values()), np.nan)
    utc = valid.dt.tz_convert("UTC")
    init = utc.dt.floor("6h") - pd.to_timedelta(version, unit="D")
    age = (issue.dt.tz_convert("UTC") - init) / pd.Timedelta(hours=1)
    return pd.DataFrame(
        {
            "timestamp": valid,
            "location_id": frame["location_id"],
            "value": value,
            "version": version,
            "age_h": age.to_numpy(),
        },
        index=frame.index,
    )


def site_values(frame: pd.DataFrame, variable: str) -> pd.DataFrame:
    """``effective`` values with their BRT day / month / year (shortwave: daylight)."""
    eff = effective(frame, variable)
    local = pd.DatetimeIndex(eff["timestamp"]).tz_convert(FORTALEZA_TZ)
    eff = eff.assign(day=local.normalize().tz_localize(None), month=local.month)
    eff["year"] = local.year
    if variable == "shortwave_radiation":
        eff = eff[local.hour.isin(DAYLIGHT)]
    return eff.dropna(subset=["value"])


# --------------------------------------------------------------------------- #
# PSI
# --------------------------------------------------------------------------- #


def make_ref(values: np.ndarray) -> dict[str, Any] | None:
    """Bins (``BIN_QUANTILES``, ties merged) and their mass; None if undefined."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    if len(v) < MIN_REF:
        return None
    edges = np.unique(np.quantile(v, BIN_QUANTILES))
    if not len(edges):
        return None
    counts = np.bincount(
        np.searchsorted(edges, v, side="left"), minlength=len(edges) + 1
    )
    return {
        "edges": edges.tolist(),
        "p": (counts / len(v)).tolist(),
        "n": int(len(v)),
    }


def psi(ref: Mapping[str, Any], values: np.ndarray) -> float:
    """Population stability index of ``values`` against ``ref``; NaN if too few.

    The day's mass is smoothed (+0.5 per bin): with ~24 values an empty bin would
    otherwise add a huge, meaningless term."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    if len(v) < MIN_DAY:
        return float("nan")
    edges, p = np.asarray(ref["edges"]), np.clip(ref["p"], 1e-3, None)
    counts = np.bincount(np.searchsorted(edges, v, side="left"), minlength=len(p))
    cur = (counts + 0.5) / (len(v) + 0.5 * len(p))
    return float(np.sum((cur - p) * np.log(cur / p)))


def make_reference(frames: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Reference per ``site|variable|calendar month`` from the training history
    (``{site: previous-runs frame}``)."""
    refs: dict[str, Any] = {}
    last = []
    for site, frame in frames.items():
        last.append(str(pd.DatetimeIndex(frame["timestamp"]).max()))
        for variable in VARIABLES:
            sv = site_values(frame, variable)
            for month, sub in sv.groupby("month"):
                ref = make_ref(sub["value"].to_numpy())
                if ref is not None:
                    refs[f"{site}|{variable}|{month}"] = ref
    return {"n_bins": N_BINS, "built_through": max(last), "refs": refs}


def save_reference(reference: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(reference, separators=(",", ":"), sort_keys=True)
    write_text_atomic(path, text + "\n")


def load_reference(path: Path) -> dict[str, Any] | None:
    try:
        ref = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return ref if ref.get("n_bins") == N_BINS else None  # bins changed: rebuild


def load_raw(root: Path = Path()) -> dict[str, pd.DataFrame]:
    """The training NWP cache, ``{site: all years}``."""
    base = root / RAW_NWP
    return {
        d.name: pd.concat(
            (pd.read_parquet(f) for f in sorted(d.glob("*.parquet"))), ignore_index=True
        )
        for d in sorted(base.iterdir())
        if d.is_dir()
    }


# --------------------------------------------------------------------------- #
# History: threshold and alarm rate
# --------------------------------------------------------------------------- #

SeriesDefs = Mapping[str, tuple[Sequence[str], Sequence[str]]]  # name -> sites, vars


def series_defs(
    plants: Iterable[Any] = (),
) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """NE solar / wind (the sites their models read) and each plant (its own site)."""
    defs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
        f"ne_{tech}": (tuple(TECH_SITES[tech]), TECH_VARS[tech]) for tech in TECH_VARS
    }
    for p in plants:
        defs[p.id] = ((p.id,), TECH_VARS[p.tech])
    return defs


def history_psi(
    frames: Mapping[str, pd.DataFrame], series: SeriesDefs | None = None
) -> pd.DataFrame:
    """Daily PSI of every series x variable over the history (columns ``series``,
    ``variable``, ``day``, ``psi``). Each day is compared with the same calendar month
    of the *other* years (leave-one-year-out): the day is never in its own reference.
    A series' PSI is the mean over its sites."""
    series = series or {s: ((s,), VARIABLES) for s in frames}
    wanted = {s for sites, _ in series.values() for s in sites}
    rows = []
    for site in sorted(wanted & set(frames)):
        for variable in VARIABLES:
            sv = site_values(frames[site], variable)
            for _, sub in sv.groupby("month"):
                for year in sub["year"].unique():
                    ref = make_ref(sub.loc[sub["year"] != year, "value"].to_numpy())
                    if ref is None:
                        continue
                    for day, g in sub[sub["year"] == year].groupby("day"):
                        rows.append(
                            (site, variable, day, psi(ref, g["value"].to_numpy()))
                        )
    cols = ["site", "variable", "day", "psi"]
    by_site = pd.DataFrame(rows, columns=cols).dropna()
    parts = [
        by_site[by_site["site"].isin(sites) & by_site["variable"].isin(variables)]
        .groupby(["variable", "day"], as_index=False)["psi"]
        .mean()
        .assign(series=name)
        for name, (sites, variables) in series.items()
    ]
    return pd.concat(parts, ignore_index=True)[["series", "variable", "day", "psi"]]


def fit_thresholds(
    psi_table: pd.DataFrame, q: float = THRESHOLD_QUANTILE
) -> dict[str, float]:
    """Per variable, the ``q`` quantile of the daily PSI (all series pooled)."""
    return {
        str(v): float(x)
        for v, x in psi_table.groupby("variable")["psi"].quantile(q).items()
    }


def alarm_days(
    psi_table: pd.DataFrame, thresholds: Mapping[str, float], streak: int = STREAK
) -> pd.DataFrame:
    """(series, variable, day) where PSI was above the threshold on this and the
    ``streak - 1`` previous calendar days."""
    out = []
    for (name, variable), g in psi_table.groupby(["series", "variable"]):
        daily = g.set_index("day")["psi"].sort_index()
        daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()))
        above = (daily > thresholds[variable]).astype(int)  # NaN > x is False
        run = above.rolling(streak).sum() == streak
        out.append(
            pd.DataFrame({"series": name, "variable": variable, "day": run[run].index})
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def alarm_rate(psi_table: pd.DataFrame, thresholds: Mapping[str, float]) -> float:
    """Share of evaluable series-days on which any variable is in alarm."""
    flagged = alarm_days(psi_table, thresholds)
    hit = flagged.drop_duplicates(["series", "day"]).shape[0] if len(flagged) else 0
    total = psi_table.drop_duplicates(["series", "day"]).shape[0]
    return hit / total if total else 0.0


def judge_drift(history: Sequence[Mapping[str, float]] | None) -> str:
    """State of one series from its last PSI per emission (oldest first, one dict
    ``variable -> PSI`` each): alert when one variable is above its threshold in the
    last ``STREAK`` emissions."""
    if not history or len(history) < STREAK:
        return ACCUMULATING
    last = history[-STREAK:]
    for variable in last[-1]:
        vals = [h.get(variable, float("nan")) for h in last]
        if all(v > DRIFT_THRESHOLD[variable] for v in vals):  # NaN > x is False
            return DRIFT
    return OK


# --------------------------------------------------------------------------- #
# Staleness
# --------------------------------------------------------------------------- #


def target_effective(
    frame: pd.DataFrame, site: str, variable: str, day: pd.Timestamp
) -> pd.DataFrame | None:
    """``effective`` rows of ``site`` over the 24 hours of D+1 as the issue of ``day``
    read them (None if the frame has no row of the site there)."""
    first = (pd.Timestamp(day).normalize() + pd.Timedelta(days=1)).tz_localize(
        FORTALEZA_TZ
    )
    issue = first - pd.Timedelta(hours=24 - ISSUE_HOUR)
    rows = frame[
        (frame["location_id"] == site)
        & frame["timestamp"].between(first, first + pd.Timedelta(hours=23))
    ]
    return None if rows.empty else effective(rows, variable, issue)


def nwp_findings(
    frame: pd.DataFrame,
    sites: Sequence[str],
    variables: Sequence[str],
    day: pd.Timestamp,
) -> dict[str, float] | None:
    """Oldest run (h) the issue of ``day`` read for these sites x variables over the
    24 hours of D+1, and how many of those site-variable-hours have no value at all."""
    ages, missing = [], 0
    for site in sites:
        for variable in variables:
            eff = target_effective(frame, site, variable, day)
            if eff is None:
                return None
            missing += 24 - int(eff["value"].notna().sum())
            ages.append(eff.loc[eff["value"].notna(), "age_h"])
    age = pd.concat(ages)
    return {
        "max_age_h": float(age.max()) if len(age) else float("nan"),
        "missing": missing,
    }


def emission_psi(
    reference: Mapping[str, Any],
    frame: pd.DataFrame,
    sites: Sequence[str],
    variables: Sequence[str],
    day: pd.Timestamp,
) -> dict[str, float]:
    """PSI per variable of the D+1 the issue of ``day`` read against the reference of
    the target month, averaged over ``sites`` (NaN: no reference or no values)."""
    month = (pd.Timestamp(day) + pd.Timedelta(days=1)).month
    out = {}
    for variable in variables:
        per_site = []
        for site in sites:
            eff = target_effective(frame, site, variable, day)
            ref = reference["refs"].get(f"{site}|{variable}|{month}")
            if eff is None or ref is None:
                continue
            if variable == "shortwave_radiation":
                hours = pd.DatetimeIndex(eff["timestamp"]).tz_convert(FORTALEZA_TZ).hour
                eff = eff[hours.isin(DAYLIGHT)]
            per_site.append(psi(ref, eff["value"].to_numpy()))
        good = [x for x in per_site if x == x]  # noqa: PLR0124 - drop NaN
        out[variable] = float(np.mean(good)) if good else float("nan")
    return out


def judge_nwp(found: Mapping[str, float] | None) -> str:
    if found is None:
        return ACCUMULATING
    if found["missing"] > 0:
        return NWP_MISSING
    if found["max_age_h"] > NWP_MAX_RUN_AGE_H:
        return NWP_OLD
    return OK


def ons_findings(gen: pd.Series, cutoff: pd.Timestamp) -> dict[str, float]:
    """Hours the last valid ONS hour is behind ``cutoff`` (D-1 23:00), and the longest
    run of missing / NaN hours in the last 7 days before that hour."""
    gen = gen[~gen.index.duplicated(keep="last")].sort_index()
    valid = gen.dropna()
    if valid.empty:
        return {"lag_h": float("inf"), "gap_h": 0.0}
    last = valid.index.max()
    lag = max(0.0, (cutoff - last) / pd.Timedelta(hours=1))
    window = pd.date_range(
        max(last - ONS_GAP_WINDOW, valid.index.min()), last, freq="h"
    )
    hole = gen.reindex(window).isna().to_numpy()
    runs = np.diff(np.flatnonzero(np.r_[True, ~hole, True])) - 1
    return {"lag_h": float(lag), "gap_h": float(runs.max())}


def judge_ons(found: Mapping[str, float] | None) -> str:
    if found is None:
        return ACCUMULATING
    if found["lag_h"] > ONS_MAX_LAG_H:
        return ONS_LATE
    if found["gap_h"] > ONS_MAX_GAP_H:
        return ONS_GAP
    return OK


# --------------------------------------------------------------------------- #
# Measure the numbers declared above
# --------------------------------------------------------------------------- #


def main(root: Path = Path()) -> None:
    from data.plants import load_plants

    series = series_defs(load_plants(root / "config/plants.toml"))
    table = history_psi(load_raw(root), series)
    table["day"] = pd.to_datetime(table["day"])
    days = table.drop_duplicates(["series", "day"]).shape[0]
    print(f"{days} series-days, {table['day'].min():%F} .. {table['day'].max():%F}")
    early, late = (
        table[table["day"] < "2026-01-01"],
        table[table["day"] >= "2026-01-01"],
    )
    for q in (0.95, 0.98, 0.99, THRESHOLD_QUANTILE, 0.999):
        thr = fit_thresholds(table, q)
        flagged = alarm_days(table, thr)
        starts = 0
        if len(flagged):
            f = flagged.sort_values("day").groupby(["series", "variable"])["day"]
            starts = int((f.diff().dt.days.fillna(9) > 1).sum())
        oos = alarm_rate(late, fit_thresholds(early, q))  # fitted before 2026
        print(
            f"q={q}: thr={ {k: round(v, 2) for k, v in thr.items()} } "
            f"alarm rate={alarm_rate(table, thr):.3%} episodes={starts} "
            f"| fit<2026, test 2026: {oos:.3%}"
        )
    print("declared:", DRIFT_THRESHOLD, f"rate<={DECLARED_ALARM_RATE:.2%}")
    print(f"at declared: {alarm_rate(table, DRIFT_THRESHOLD):.3%}")


if __name__ == "__main__":
    main()
