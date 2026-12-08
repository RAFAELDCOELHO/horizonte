"""D+1 operational dataset anchored at the issue time (D 13:00 BRT).

Measured latency (2026-10): at ~12:40 BRT on day D the newest ONS
``geracao-usina-2`` hour is D-1 23:00. So a forecast issued at D 13:00 for
D+1 00:00–23:00 (target ages 25–48 h after the last observation) may only use:

- **observations** with timestamp ``<= obs_cutoff(D) = D-1 23:00``:
  ``last_obs``, ``mean_24h`` (D-1 00–23), ``same_hour_d1`` (D-1 HH, 48 h before
  the target), ``same_hour_d7`` (D-7 HH), ``kt_d1`` (daily clear-sky index of
  D-1) and ``scale`` (trailing 365-day max — a capacity proxy that tracks the
  fast NE build-out without peeking ahead);
- **deterministic** target-hour terms: clear-sky GHI and calendar;
- **ENSO** ONI lags, only if *published* by the cutoff. ONI for the season
  centred on month m needs month m+1 SST and appeared on 2026-10-03 for m=Aug;
  we assume publication on the 15th of m+2 (conservative). With lags >= 3 months
  on the target month this always holds (>= 16 days of margin);
- **NWP** (optional): Open-Meteo previous-runs, version picked per valid hour by
  :func:`data.sources.open_meteo.select_version` (run available by D 13:00).

:func:`build_d1_frame` returns the dataset plus a provenance frame holding, for
every time-dependent feature, the newest source timestamp it used (or, for ENSO
and NWP, when that source became available). :func:`assert_point_in_time` is the
fail-closed gate over that provenance.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache

import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.features import ENSO_LAG_MONTHS, add_enso_lags, enso_lag_column
from data.holidays_br import holiday_features
from data.locations import NE_LOCATIONS
from data.sources.open_meteo import (
    NWP_MODEL,
    NWP_MODELS,
    NWP_VARIABLES,
    nwp_column,
    run_available_at,
    select_version,
)
from models.forecasting import LeakageError, cyclic_encode

ISSUE_HOUR = 13
ONI_PUBLICATION_DAY = 15
SCALE_WINDOW = "365D"
SCALE_MIN_HOURS = 24 * 30
# ``last_obs`` older than this at the cutoff is NaN. Checked on every plant series and
# on ne_sol / ne_eol: the largest gap in the history is 24 h, so 48 h changes nothing.
LAST_OBS_MAX_AGE = pd.Timedelta(hours=48)
NWP_FEATURE_PREFIX = "nwp_"
_Y_LAG = re.compile(r"y_lag_(\d+)h")  # data.features.target_lag_column

# Observation-derived features; provenance must be <= D-1 23:00.
OBS_FEATURES: tuple[str, ...] = (
    "last_obs",
    "mean_24h",
    "same_hour_d1",
    "same_hour_d7",
    "kt_d1",
    "scale",
)


# Both are mapped row by row over hourly frames but only ever see a few
# distinct days/months: caching makes frame building ~10x faster.
def _midnight(day: pd.Timestamp) -> pd.Timestamp:
    # Timestamps of equal value but different unit (ns vs us) hash alike, so the cache
    # would hand back the first caller's unit; restore this caller's own.
    day = pd.Timestamp(day)
    return _midnight_cached(day).as_unit(day.unit)


@cache
def _midnight_cached(day: pd.Timestamp) -> pd.Timestamp:
    return day.normalize().tz_localize(None).tz_localize(FORTALEZA_TZ)


def issue_time(day: pd.Timestamp) -> pd.Timestamp:
    """Issue instant for issue day D: D 13:00 UTC-3."""
    return _midnight(day) + pd.Timedelta(hours=ISSUE_HOUR)


def obs_cutoff(day: pd.Timestamp) -> pd.Timestamp:
    """Newest observation usable for issue day D: D-1 23:00 UTC-3."""
    return _midnight(day) - pd.Timedelta(hours=1)


def _map_days(days: pd.Series, fn: Callable[[pd.Timestamp], pd.Timestamp]) -> pd.Series:
    """``days.map(fn)`` calling ``fn`` once per distinct day instead of once per row.

    Same values, dtype, index and name as ``Series.map``; a series with missing
    values (``fn`` would see them) is left to ``Series.map``.
    """
    if days.empty or days.isna().any():
        return days.map(fn)
    codes, uniques = pd.factorize(days)
    mapped = pd.Series([fn(day) for day in uniques]).take(codes).set_axis(days.index)
    mapped.name = days.name
    return mapped


@cache
def oni_publication_date(center_month_end: pd.Timestamp) -> pd.Timestamp:
    """Assumed publication of the ONI centred on that month: 15th of month m+2."""
    first = pd.Timestamp(center_month_end).to_period("M").to_timestamp()
    published = first + pd.DateOffset(months=2, days=ONI_PUBLICATION_DAY - 1)
    return published.tz_localize(FORTALEZA_TZ)


class _Grid:
    """A ``DatetimeIndex`` hashable by unit, zone and instants, to key ``lru_cache``."""

    def __init__(self, index: pd.DatetimeIndex) -> None:
        self.index = index
        self._key = (index.unit, str(index.tz), index.asi8.tobytes())

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Grid) and self._key == other._key


@lru_cache(maxsize=8)
def _clearsky_mean(location_ids: tuple[str, ...], grid: _Grid) -> np.ndarray:
    import pvlib

    sites = {loc.location_id: loc for loc in NE_LOCATIONS}
    mid = grid.index + pd.Timedelta(minutes=30)
    total = np.zeros(len(grid.index))
    for location_id in location_ids:
        site = sites[location_id]
        place = pvlib.location.Location(site.latitude, site.longitude)
        total += place.get_clearsky(mid, model="haurwitz")["ghi"].to_numpy()
    mean = total / len(location_ids)
    mean.setflags(write=False)
    return mean


def clearsky_ghi(location_ids: Sequence[str], index: pd.DatetimeIndex) -> pd.Series:
    """Mean Haurwitz clear-sky GHI (W/m²) over the sites, at each hour's midpoint.

    A daily emission asks for the same sites and grid several times (the frame, its
    fallback, the shadow variants): the values are memoised per (sites, grid) and
    every call returns its own copy.
    """
    mean = _clearsky_mean(tuple(location_ids), _Grid(index))
    return pd.Series(mean.copy(), index=index, name="clearsky_ghi")


def _check_tz(series: pd.Series, when: pd.DatetimeIndex) -> None:
    """Naive vs aware silently reindexes to all-NaN: refuse it instead."""
    if isinstance(series.index, pd.DatetimeIndex) and (
        (series.index.tz is None) != (when.tz is None)
    ):
        raise ValueError(
            f"timezone mismatch: series index tz={series.index.tz}, lookup tz={when.tz}"
            " (both must be UTC-3 aware or both naive)"
        )


def _at(series: pd.Series, when: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    when = pd.DatetimeIndex(when)
    _check_tz(series, when)
    return series.reindex(when).to_numpy(dtype=float)


def _last_valid(
    series: pd.Series,
    cutoff: pd.DatetimeIndex,
    max_age: pd.Timedelta | None = None,
) -> tuple[np.ndarray, pd.Series]:
    """Newest non-NaN value at or before each cutoff (+ its timestamp).

    With ``max_age`` a value older than that at the cutoff is refused (NaN, no
    timestamp): a long gap must not pass an old reading off as the latest one.
    """
    _check_tz(series, cutoff)
    valid = series.dropna()
    pos = valid.index.searchsorted(cutoff, side="right") - 1
    ok = pos >= 0
    safe = np.clip(pos, 0, None)
    if max_age is not None:
        ok &= np.asarray(cutoff - valid.index[safe] <= max_age)
    values = np.where(ok, valid.to_numpy()[safe], np.nan)
    stamps = pd.Series(valid.index[safe]).where(ok)
    return values, stamps


def _daily_features(
    gen: pd.Series, clearsky: pd.Series, days: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = pd.DatetimeIndex([obs_cutoff(d) for d in days])
    last, last_ts = _last_valid(gen, cutoff, LAST_OBS_MAX_AGE)
    day_sum = gen.rolling(24, min_periods=24).sum()  # partial days bias low
    cs_sum = clearsky.reindex(gen.index).rolling(24, min_periods=24).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = _at(day_sum, cutoff) / _at(cs_sum, cutoff)
    daily = pd.DataFrame(
        {
            "issue_date": days,
            "last_obs": last,
            "mean_24h": _at(gen.rolling(24, min_periods=24).mean(), cutoff),
            "kt_d1": np.where(np.isfinite(kt), kt, np.nan),
            "scale": _at(
                gen.rolling(SCALE_WINDOW, min_periods=SCALE_MIN_HOURS).max(), cutoff
            ),
        }
    )
    prov = pd.DataFrame(
        {
            "issue_date": days,
            "last_obs": last_ts.to_numpy(),
            "mean_24h": cutoff,
            "kt_d1": cutoff,
            "scale": cutoff,
        }
    )
    return daily, prov


# Shortwave is a mean over the hour *ending* at its label; carry the next label too
# so the model can align it to the ONS hour convention itself.
_NWP_LOOKUPS: tuple[tuple[str, str, int], ...] = (
    *((v, "", 0) for v in NWP_VARIABLES),
    ("shortwave_radiation", "_next", 1),
)


def hour_shift_lookup(variable: str, shift: int) -> tuple[str, str, int]:
    """Lookup of ``variable`` ``shift`` hours after the target (negative: before)."""
    suffix = "" if shift == 0 else (f"_p{shift}" if shift > 0 else f"_m{-shift}")
    return (variable, suffix, shift)


@dataclass(frozen=True)
class NwpSpec:
    """One more block of NWP columns for :func:`build_d1_frame`.

    ``frame``: Open-Meteo previous-runs frame of ``model`` holding ``sites`` (extra
    variables, or neighbouring grid points as pseudo-sites); ``lookups``: the
    ``(variable, suffix, hour shift)`` columns to write per site. Each goes through
    the same per-model version rule and provenance as the production NWP columns.
    """

    frame: pd.DataFrame
    sites: tuple[str, ...]
    lookups: tuple[tuple[str, str, int], ...]
    model: str = NWP_MODEL


def nwp_feature_names(
    site: str,
    model: str = NWP_MODEL,
    lookups: Sequence[tuple[str, str, int]] = _NWP_LOOKUPS,
) -> list[str]:
    """The feature columns ``_add_nwp`` writes for ``model`` at ``site``."""
    tag = f"{NWP_MODELS[model]}_" if NWP_MODELS[model] else ""
    return [
        f"{NWP_FEATURE_PREFIX}{tag}{variable}{suffix}_{site}"
        for variable, suffix, _ in lookups
    ]


def effective_nwp_version(
    scheduled: np.ndarray, fallback: np.ndarray, older: int
) -> np.ndarray:
    """The run version a row really used: ``older`` where ``older_run_used`` is set.

    ``scheduled`` is what ``select_version`` says; a forecast log records this
    instead (lead in days, so the site label stays right). A row counts as fallen
    back if ANY of its NWP features took the older run.
    """
    return np.where(fallback, np.maximum(scheduled, older), scheduled)


def _add_nwp(
    frame: pd.DataFrame,
    prov: pd.DataFrame,
    nwp: pd.DataFrame,
    sites: Sequence[str],
    lead_days: int = 1,
    *,
    nwp_issue: pd.Series | None = None,
    versions: tuple[int, int] | None = None,
    model: str = NWP_MODEL,
    lookups: Sequence[tuple[str, str, int]] = _NWP_LOOKUPS,
) -> None:
    """Add ``nwp_[<tag>_]<var>[<suffix>]_<site>`` for one NWP ``model`` (GFS: no tag).

    Each model has its own run clock (``select_version``/``run_available_at`` take
    ``model``), so the version picked per hour and the provenance are per model.
    ``frame["older_run_used"]``: rows where any feature took an older run;
    ``frame["older_run_version"]``: the oldest version such a row used (0 = none).
    """
    if "older_run_used" not in frame:
        frame["older_run_used"] = False
    if "older_run_version" not in frame:
        frame["older_run_version"] = 0
    issue = (
        _map_days(frame["issue_date"], issue_time) if nwp_issue is None else nwp_issue
    )
    fresh, older = versions or (lead_days, lead_days + 1)
    for site in sites:
        by_time = nwp[nwp["location_id"] == site].set_index("timestamp")
        names = nwp_feature_names(site, model, lookups)
        for name, (variable, _, shift) in zip(names, lookups, strict=True):
            valid = frame["target_time"] + pd.Timedelta(hours=shift)
            scheduled = select_version(valid, issue, fresh, model).to_numpy()
            # runs to fall back on: the pair, then one more day back if it was fetched
            chain = [fresh, older] + [
                n for n in (older + 1,) if nwp_column(variable, n) in by_time
            ]
            values = {n: _at(by_time[nwp_column(variable, n)], valid) for n in chain}
            # A hole in the scheduled run (Open-Meteo archive, e.g. GFS 100 m wind
            # 09-14h of 2026-10-16 and 2026-10-17) takes the next older run of the
            # same hour: a real forecast, published earlier, so point-in-time holds.
            # Never a fill: a hole in every run stays NaN.
            version = scheduled.copy()
            for n, nxt in itertools.pairwise(chain):
                version = np.where((version == n) & np.isnan(values[n]), nxt, version)
            hole = version != scheduled
            frame["older_run_used"] = frame["older_run_used"].to_numpy() | hole
            frame["older_run_version"] = np.maximum(
                frame["older_run_version"].to_numpy(), np.where(hole, version, 0)
            )
            frame[name] = np.select(
                [version == n for n in chain], [values[n] for n in chain], np.nan
            )
            available = run_available_at(valid, fresh, model)
            for n in chain[1:]:
                available = available.where(
                    version != n, run_available_at(valid, n, model)
                )
            prov[name] = available.dt.tz_convert(FORTALEZA_TZ)


def build_d1_frame(
    gen: pd.Series,
    issue_dates: pd.DatetimeIndex,
    *,
    clearsky: pd.Series,
    oni: pd.Series,
    nwp: pd.DataFrame | None = None,
    nwp_sites: Sequence[str] = (),
    enso_lags: tuple[int, ...] = ENSO_LAG_MONTHS,
    lead_days: int = 1,
    nwp_issue: Callable[[pd.Series], pd.Series] | None = None,
    nwp_versions: tuple[int, int] | None = None,
    extra_nwp: Mapping[str, pd.DataFrame] | None = None,
    nwp_specs: Sequence[NwpSpec] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per (issue day D, target hour of D+``lead_days``) + a provenance frame.

    ``extra_nwp`` ({Open-Meteo model: frame}) adds the other NWPs' features next to
    the GFS ones (``nwp`` stays the GFS frame): see ``docs/results/multi_nwp.md``.
    ``nwp_specs``: further blocks (extra variables, neighbouring grid points, hour
    shifts), see :class:`NwpSpec` and ``docs/results/advanced_d1.md``.

    ``nwp_issue`` (issue_date -> instant the NWP is cut) and ``nwp_versions`` let
    the morning update (06:30 BRT, versions 1/2) reuse the whole builder; the
    defaults are the 13:00 D+``lead_days`` product.

    ``lead_days=1`` is the D+1 product; the weekly one uses 2..6 with the same
    gate (obs <= D-1 23:00, NWP available <= D 13:00).

    ``gen`` is hourly generation (MW) on a UTC-3 index; ``clearsky`` is the
    regional clear-sky GHI on a covering hourly index. Rows keep ``y`` (NaN when
    the target is not observed yet) so the same frame serves training and issue.
    """
    grid = pd.date_range(gen.index.min(), gen.index.max(), freq="1h")
    gen = gen.reindex(grid).astype(float)
    days = pd.DatetimeIndex(issue_dates).normalize()

    daily, daily_prov = _daily_features(gen, clearsky, days)
    hours = pd.DataFrame({"hour": range(24)})
    frame = daily.merge(hours, how="cross")
    prov = daily_prov.merge(hours, how="cross")

    midnight = frame["issue_date"].map(_midnight)
    offset = pd.to_timedelta(frame["hour"], unit="h")
    frame["target_time"] = midnight + pd.Timedelta(days=lead_days) + offset
    d1_time = midnight - pd.Timedelta(days=1) + offset
    d7_time = midnight - pd.Timedelta(days=7) + offset
    frame["same_hour_d1"] = _at(gen, d1_time)
    frame["same_hour_d7"] = _at(gen, d7_time)
    prov["same_hour_d1"] = d1_time
    prov["same_hour_d7"] = d7_time
    frame["y"] = _at(gen, frame["target_time"])

    frame["clearsky_ghi"] = _at(clearsky, frame["target_time"])
    local = frame["target_time"].dt.tz_localize(None)
    frame["doy_sin"], frame["doy_cos"] = cyclic_encode(
        local.dt.dayofyear.to_numpy(), 365.25
    )
    frame["dow"] = local.dt.dayofweek
    # Calendar, known in advance: like ``dow`` it has no provenance column.
    target_day = local.dt.normalize()
    frame["hol_today"] = (
        holiday_features(pd.DatetimeIndex(target_day.unique()))["hol_today"]
        .reindex(target_day)
        .to_numpy()
    )

    enso = add_enso_lags(
        frame[["target_time"]].rename(columns={"target_time": "timestamp"}),
        oni,
        lags=enso_lags,
    )
    target_month = local.dt.to_period("M")
    for lag in enso_lags:
        column = enso_lag_column(lag)
        frame[column] = enso[column].to_numpy()
        center = (target_month - lag).dt.to_timestamp(how="end")
        prov[column] = center.map(oni_publication_date)

    frame["older_run_used"] = False  # set by ``_add_nwp``; always present
    frame["older_run_version"] = 0
    if nwp is not None:
        issue = None if nwp_issue is None else nwp_issue(frame["issue_date"])
        _add_nwp(
            frame,
            prov,
            nwp,
            nwp_sites,
            lead_days,
            nwp_issue=issue,
            versions=nwp_versions,
        )
        for model, other in (extra_nwp or {}).items():
            _add_nwp(
                frame,
                prov,
                other,
                nwp_sites,
                lead_days,
                nwp_issue=issue,
                versions=nwp_versions,
                model=model,
            )
        for spec in nwp_specs:
            _add_nwp(
                frame,
                prov,
                spec.frame,
                spec.sites,
                lead_days,
                nwp_issue=issue,
                versions=nwp_versions,
                model=spec.model,
                lookups=spec.lookups,
            )
    return frame, prov.drop(columns=["issue_date", "hour"])


def merge_hourly(store: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Union of two hourly frames keyed by ``timestamp``; ``fresh`` wins.

    ONS revises recent hours, so a newer download overrides the stored value.
    """
    merged = pd.concat([store, fresh], ignore_index=True)
    merged = merged.drop_duplicates("timestamp", keep="last")
    return merged.sort_values("timestamp").reset_index(drop=True)


def assert_point_in_time(
    frame: pd.DataFrame,
    provenance: pd.DataFrame,
    *,
    nwp_bound: Callable[[pd.Series], pd.Series] | None = None,
) -> None:
    """Raise :class:`LeakageError` if any feature used data unavailable at issue.

    Observation and ENSO features must be ``<= D-1 23:00``; NWP features must
    have been available ``<= D 13:00`` (or ``nwp_bound(issue_date)``). The
    autoregressive ``y_lag_{L}h`` columns (no provenance of their own) are dated
    ``target_time - L h`` and held to the same observation bound.
    """
    obs_bound = _map_days(frame["issue_date"], obs_cutoff)
    issue_bound = (
        _map_days(frame["issue_date"], issue_time)
        if nwp_bound is None
        else nwp_bound(frame["issue_date"])
    )
    leaked = []
    for column in provenance.columns:
        bound = issue_bound if column.startswith(NWP_FEATURE_PREFIX) else obs_bound
        if (provenance[column] > bound).any():
            leaked.append(column)
    for (
        column
    ) in frame.columns:  # ``y_lag_{L}h`` has no provenance: it is target_time - L
        lag = _Y_LAG.fullmatch(column)
        if lag is None or column in provenance.columns:
            continue
        if "target_time" not in frame:  # fail closed: nothing to date the lag from
            raise LeakageError(f"{column}: no target_time to date the lag from")
        if (frame["target_time"] - pd.Timedelta(hours=int(lag[1])) > obs_bound).any():
            leaked.append(column)
    if leaked:
        raise LeakageError(f"features use data unavailable at issue time: {leaked}")


__all__ = [
    "ISSUE_HOUR",
    "ONI_PUBLICATION_DAY",
    "NWP_FEATURE_PREFIX",
    "OBS_FEATURES",
    "LeakageError",
    "issue_time",
    "obs_cutoff",
    "oni_publication_date",
    "clearsky_ghi",
    "build_d1_frame",
    "NwpSpec",
    "hour_shift_lookup",
    "nwp_feature_names",
    "assert_point_in_time",
    "merge_hourly",
]
