"""Train/serve skew guard: live NWP features == backtest NWP features.

Training reads Open-Meteo *previous-runs* (``_previous_day1/2``); the daily
issue reads the exact runs from the *single-runs* API. For an issue date that
has already passed, both paths must give the same model inputs, value for
value. Hits the live API (``-m network``); the daily workflow runs it before
issuing, so a silent product change upstream fails the job instead of
degrading the forecast.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import threading
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.locations import NE_LOCATIONS
from data.operational import (
    NWP_FEATURE_PREFIX,
    build_d1_frame,
    issue_time,
    nwp_feature_names,
)
from data.plants import load_plants
from data.sources import open_meteo
from data.sources.open_meteo import (
    WEEK_VERSIONS,
    fetch_previous_runs,
    live_nwp_for_issue,
)

# --------------------------------------------------------------------------- #
# Wall time. The guard is network-bound (CPU is ~1 % of it): ~0.2 s per request
# (median), strictly one after another, and several cases ask for the very same URL
# (the morning case re-reads the D+1 runs). Two in-process measures, no change to what
# is asked or checked:
# 1. every request goes through a memo (same URL + params -> one download; threads
#    asking for one in flight wait for it), and
# 2. a module fixture warms that memo ahead of the run: it calls the not-yet-run
#    case bodies in a small pool, so their downloads overlap. At most
#    ``MAX_IN_FLIGHT`` requests are open at once (the API is public and free).
# The case itself then runs as before, on memo hits; a failed download is not
# memoized, so each case still fails (or retries) on its own.
# --------------------------------------------------------------------------- #

MAX_IN_FLIGHT = 4
# The client's 180 s read timeout is what made the guard slow in the wild: a request
# that hangs server-side (1-2 of ~240 in a sequential local run, always timing out
# at 180.2 s, answered in <1 s on the retry; slowest normal answer 5.9 s, 12.5 s in
# a busy run) held the whole job for 3 minutes each. 30 s is >2x the slowest normal
# one; the retry layer (3-5 attempts) is unchanged.
REQUEST_TIMEOUT_S = 30.0


class _RequestMemo:
    """``open_meteo._get_json`` that downloads each (url, params) once."""

    def __init__(self, real: Any) -> None:
        self._real = real
        self._lock = threading.Lock()
        self._futures: dict[tuple, Future] = {}
        self._slots = threading.BoundedSemaphore(MAX_IN_FLIGHT)
        functools.update_wrapper(self, real)  # keeps ``.retry`` (the sleep fixture)

    def __call__(self, client: Any, params: dict, url: str) -> Any:
        key = (url, tuple(sorted(params.items())))
        with self._lock:
            future = self._futures.get(key)
            owner = future is None
            if future is None:
                future = self._futures[key] = Future()
        if owner:
            try:
                with self._slots:
                    client.timeout = httpx.Timeout(REQUEST_TIMEOUT_S)
                    future.set_result(self._real(client, params, url))
            except BaseException as exc:
                with self._lock:
                    del self._futures[key]  # the next case asks again
                future.set_exception(exc)
        return future.result()


def _warm(func: Any, params: dict) -> None:
    try:
        func(**params)
    except Exception:  # noqa: BLE001, S110 - the case reports it when it runs
        pass


@pytest.fixture(scope="module", autouse=True)
def _warm_request_memo(request: pytest.FixtureRequest):  # type: ignore[no-untyped-def]
    pool = ThreadPoolExecutor(MAX_IN_FLIGHT)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(open_meteo, "_get_json", _RequestMemo(open_meteo._get_json))
        for item in request.session.items:
            if (
                item.module is not request.module  # type: ignore[attr-defined]
                or not item.get_closest_marker("network")
                or item.get_closest_marker("skip")  # NETWORK_TESTS unset
            ):
                continue
            params = item.callspec.params  # type: ignore[attr-defined]
            # the requests are one per site: warm each site on its own
            sites = (
                [[loc] for loc in params["locations"]]
                if "locations" in params
                else [None]
            )
            for only in sites:
                pool.submit(
                    _warm,
                    item.obj,  # type: ignore[attr-defined]
                    params if only is None else {**params, "locations": only},
                )
        yield
        pool.shutdown(wait=False, cancel_futures=True)


def test_the_request_memo_downloads_once_and_forgets_failures() -> None:
    calls: list[str] = []

    def real(client: Any, params: dict, url: str) -> str:
        calls.append(url)
        if params.get("boom") and len(calls) == 1:
            raise ValueError("flaky")
        return url

    real.retry = object()  # type: ignore[attr-defined]
    memo = _RequestMemo(real)
    client = httpx.Client(timeout=180.0)
    assert memo(client, {"a": 1, "b": 2}, "u") == memo(client, {"b": 2, "a": 1}, "u")
    assert calls == ["u"]  # same URL + params: one download
    assert memo(client, {"a": 2}, "u") == "u"
    assert len(calls) == 2  # other params: another one
    calls.clear()
    with pytest.raises(ValueError):
        memo(client, {"boom": 1}, "x")
    assert memo(client, {"boom": 1}, "x") == "x"  # a failure is not remembered
    assert client.timeout == httpx.Timeout(REQUEST_TIMEOUT_S)  # a hang is cut early
    assert memo.retry is real.retry  # type: ignore[attr-defined]


# Days back to the issue date checked (both archives populated). The daily guard
# re-checks with SKEW_PAST_DAYS=8 when D-7 diverges: an upstream glitch in one
# day's archive is day-specific, a skew in our code is not.
PAST_DAYS = int(os.environ.get("SKEW_PAST_DAYS", "7"))

# The NE aggregate (5 sites) and every plant of config/plants.toml (its own point).
CASES = {"ne": list(NE_LOCATIONS), **{p.id: [p.location] for p in load_plants()}}
PLANT_CASES = {p.id: [p.location] for p in load_plants()}

# Weekly leads (D+2..D+6). Leads 2-3 match the Single Runs API exactly. From lead 4
# the hours of version k+1 are beyond GFS' 120 h (3-hourly output interpolated
# differently by the two products): measured max |diff| 0.5 W/m2, 0.2 km/h,
# 0.1 degC, 0 % (values are rounded to 0.1) -> atol 1.0 (twice the worst seen).
WEEK_LEADS = range(2, 7)
WEEK_FAR_LEAD = 4
WEEK_FAR_ATOL = 1.0


# The live issue falls back one run older (version k+2, ``operational._add_nwp``) where
# the scheduled single run has a hole: GFS 100 m wind 09-14h of the D-1 12z run (issue
# days 10-16, 10-18, 10-24), the GFS 18z of 10-21 never published (issue 10-22). The
# previous-runs archive has no hole there, so a backtest of versions (1, 2) compared two
# different runs (|v3 - v2| = 13.0 km/h at Caetite, issue 10-18; blocked the issue
# 10-24..10-25). The backtest now reads one version more and takes the live holes, so
# both sides fall back to the same run and must still match exactly. A hole in every
# run still fails ("backtest NWP has gaps"); a hole of our own making shows in the
# issue's ``nwp_version`` / ``older_run_used``.
FALLBACK_VERSIONS = (*open_meteo.NWP_VERSIONS, open_meteo.NWP_VERSIONS[-1] + 1)


def _with_live_holes(backtest: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """``backtest`` with NaN wherever ``live`` has NaN at the same site, hour and
    column (a hole in that single run, or a version not yet out at the issue, which
    the version selection skips on both sides anyway)."""
    key = ["timestamp", "location_id"]
    backtest = backtest.reset_index(drop=True)
    merged = backtest.merge(
        live[key + [c for c in live.columns if c not in key and c in backtest.columns]],
        on=key,
        how="left",
        suffixes=("", "__live"),
        indicator=True,
        validate="many_to_one",
    )
    for column in [c for c in live.columns if c not in key and c in backtest.columns]:
        hole = (merged["_merge"] == "both") & merged[f"{column}__live"].isna()
        backtest.loc[hole.to_numpy(), column] = np.nan
    return backtest


def _warn(message: str) -> None:
    """A divergence that does not block the issue: a pytest warning, plus a GitHub
    annotation on the run (the captured test output would hide a print)."""
    warnings.warn(message, stacklevel=2)
    if os.environ.get("GITHUB_ACTIONS"):
        sys.__stdout__.write(f"::warning::{message}\n")


def _nwp_features(
    nwp: pd.DataFrame,
    day: pd.Timestamp,
    sites: tuple[str, ...],
    lead_days: int = 1,
    model: str | None = None,
) -> pd.DataFrame:
    hours = pd.date_range(
        (day - pd.Timedelta(days=10)).tz_localize(FORTALEZA_TZ),
        (day + pd.Timedelta(days=lead_days + 2)).tz_localize(FORTALEZA_TZ),
        freq="1h",
    )
    flat = pd.Series(1.0, index=hours)
    frame, _ = build_d1_frame(
        flat,
        pd.DatetimeIndex([day]),
        clearsky=flat,
        oni=pd.Series(dtype=float, index=pd.DatetimeIndex([])),
        nwp=nwp,
        nwp_sites=sites,
        enso_lags=(),
        lead_days=lead_days,
        # a non-GFS model: the same frame is read under that model's run clock
        extra_nwp=None if model is None else {model: nwp},
    )
    if model is not None:
        return frame[[c for s in sites for c in nwp_feature_names(s, model)]]
    cols = sorted(c for c in frame.columns if c.startswith(NWP_FEATURE_PREFIX))
    return frame[cols]


@pytest.mark.network
@pytest.mark.parametrize("locations", CASES.values(), ids=CASES.keys())
def test_live_single_runs_match_backtest_previous_runs(locations: list) -> None:
    sites = tuple(loc.location_id for loc in locations)
    day = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None).normalize()
    day -= pd.Timedelta(days=PAST_DAYS)  # a past issue date, both archives populated
    backtest = pd.concat(
        fetch_previous_runs(
            loc, day, day + pd.Timedelta(days=3), versions=FALLBACK_VERSIONS
        )
        for loc in locations
    )
    live = live_nwp_for_issue(locations, issue_time(day))
    backtest = _with_live_holes(backtest, live)
    expected = _nwp_features(backtest, day, sites)
    actual = _nwp_features(live, day, sites)
    assert expected.shape == (24, len(sites) * 5)  # sites × (4 vars + sw_next)
    assert not expected.isna().any().any(), "backtest NWP has gaps"
    diff = (actual - expected).abs().max()
    assert np.allclose(actual, expected, atol=1e-6), f"skew:\n{diff[diff > 1e-6]}"


@pytest.mark.network
@pytest.mark.parametrize("locations", PLANT_CASES.values(), ids=PLANT_CASES.keys())
def test_live_single_runs_match_backtest_previous_runs_for_the_week(
    locations: list,
) -> None:
    sites = tuple(loc.location_id for loc in locations)
    day = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None).normalize()
    day -= pd.Timedelta(days=PAST_DAYS)  # a past issue date, both archives populated
    backtest = pd.concat(
        fetch_previous_runs(
            loc, day, day + pd.Timedelta(days=7), versions=WEEK_VERSIONS
        )
        for loc in locations
    )
    live = live_nwp_for_issue(locations, issue_time(day), lead_days=WEEK_LEADS)
    skew = {}
    for lead in WEEK_LEADS:
        expected = _nwp_features(backtest, day, sites, lead)
        actual = _nwp_features(live, day, sites, lead)
        assert expected.shape == (24, len(sites) * 5)
        assert not expected.isna().any().any(), f"D+{lead}: backtest NWP has gaps"
        assert not actual.isna().any().any(), f"D+{lead}: live NWP has gaps"
        atol = WEEK_FAR_ATOL if lead >= WEEK_FAR_LEAD else 1e-6
        diff = (actual - expected).abs().max()
        if not np.allclose(actual, expected, atol=atol):
            skew[lead] = diff[diff > atol].to_dict()
    assert not skew, f"skew by lead:\n{skew}"


@pytest.mark.network
@pytest.mark.parametrize("locations", PLANT_CASES.values(), ids=PLANT_CASES.keys())
def test_live_single_runs_match_backtest_previous_runs_for_the_morning(
    locations: list,
) -> None:
    """06:30 update: versions (1, 2) cut at 06:30 of D, for today (lead 1 of the
    eve E = D-1) and tomorrow (lead 2). Same exact-equality contract as the D+1."""
    import plants_morning as pm

    sites = tuple(loc.location_id for loc in locations)
    eve = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None).normalize()
    # morning of a past day, both archives populated; moves with the D-8 re-check
    eve -= pd.Timedelta(days=PAST_DAYS + 1)
    backtest = pd.concat(
        fetch_previous_runs(loc, eve, eve + pd.Timedelta(days=4)) for loc in locations
    )
    live = live_nwp_for_issue(
        locations, pm.morning_time(eve), lead_days=(0, 1), versions=pm.VERSIONS
    )
    hours = pd.date_range(
        (eve - pd.Timedelta(days=10)).tz_localize(FORTALEZA_TZ),
        (eve + pd.Timedelta(days=5)).tz_localize(FORTALEZA_TZ),
        freq="1h",
    )
    flat = pd.Series(1.0, index=hours)
    for lead in pm.HORIZONS.values():
        feats = {}
        for name, nwp in (("backtest", backtest), ("live", live)):
            frame, _ = build_d1_frame(
                flat,
                pd.DatetimeIndex([eve]),
                clearsky=flat,
                oni=pd.Series(dtype=float, index=pd.DatetimeIndex([])),
                nwp=nwp,
                nwp_sites=sites,
                enso_lags=(),
                lead_days=lead,
                nwp_issue=lambda s: s.map(pm.morning_time),
                nwp_versions=pm.VERSIONS,
            )
            cols = sorted(c for c in frame.columns if c.startswith(NWP_FEATURE_PREFIX))
            feats[name] = frame[cols]
        assert not feats["backtest"].isna().any().any(), "backtest NWP has gaps"
        assert not feats["live"].isna().any().any(), "live NWP has gaps"
        diff = (feats["live"] - feats["backtest"]).abs().max()
        assert np.allclose(feats["live"], feats["backtest"], atol=1e-6), (
            f"morning skew (lead {lead}):\n{diff[diff > 1e-6]}"
        )


# Extra NWPs of the production D+1 model (docs/results/multi_nwp.md). Measured
# 2026-10-14 over 7 days x versions 1/2 against the Single Runs API:
# - icon_global: identical to the previous-runs value (max |diff| 0).
# - ecmwf_ifs025 is 3-hourly. At the native steps (UTC hour % 3 == 0) wind,
#   temperature and cloud are identical, shortwave differs <= 9 W/m2 (hour-mean
#   convention). At the interpolated hours the two products interpolate the SAME
#   run differently: mean |diff| 0.41 km/h wind, 0.08 degC, 2.9 W/m2 (max 4.7 km/h,
#   0.9 degC, 76 W/m2, 50 % cloud). So IFS is exact where it is native and bounded
#   by a mean tolerance (2x the measured mean) elsewhere.
# Re-measured 2026-10-18 over 8 issue days (10-04..10-11, NE sites): the native-step
# shortwave diff reaches 19 W/m2 at ~950 W/m2 (2 % of the value; q99 12, median 0),
# so a fixed 12 W/m2 failed a whole issue day (10-11: 15 W/m2). The bound is 12 W/m2
# plus 3 % of the value: >= 1.5x every measured diff, still far below the hundreds
# of W/m2 a one-hour misalignment of the ramp would give.
IFS = "ecmwf_ifs025"
IFS_NATIVE_ATOL = {"wind_speed_100m": 1e-6, "temperature_2m": 1e-6, "cloud_cover": 1e-6}
IFS_NATIVE_SHORTWAVE_ATOL = 12.0
IFS_NATIVE_SHORTWAVE_RTOL = 0.03
# Interpolated-hour means re-measured 2026-10-18 (8 issue days 10-04..10-11, NE + both
# plants, 56 columns per variable): max 1.23 km/h, 0.16 degC, 13.3 W/m2, 7.6 % -- the
# 7-day bounds below 2x their mean were exceeded on 3 of the 8 days. Now ~1.5x the
# measured max.
# Temperature re-measured 2026-10-22 over 15 issue days (10-04..10-18, the 5 NE
# sites): native steps still identical (max |diff| 0.0, same run, no shift), but the
# interpolated-hour mean rose from 10-15 at the inland sites as the dry-season
# diurnal curve steepened (Caetite 0.55, 0.49; Juazeiro and Petrolina 0.38), with the
# coast <= 0.15. Bound ~1.5x that max; the native-step check stays exact.
IFS_INTERP_MEAN_TOL = {
    "wind_speed_100m": 2.0,  # km/h
    "temperature_2m": 0.8,  # degC
    "shortwave_radiation": 20.0,  # W/m2
    "cloud_cover": 12.0,  # %
}
EXTRA_CASES = [
    (pid, locs, model)
    for pid, locs in CASES.items()  # the NE aggregate (5 sites) and every plant
    for model in ("icon_global", IFS)
]


@pytest.mark.network
@pytest.mark.parametrize(
    ("locations", "model"),
    [(locs, model) for _, locs, model in EXTRA_CASES],
    ids=[f"{pid}-{model}" for pid, _, model in EXTRA_CASES],
)
def test_live_single_runs_match_backtest_previous_runs_for_extra_models(
    locations: list, model: str
) -> None:
    sites = tuple(loc.location_id for loc in locations)
    day = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None).normalize()
    day -= pd.Timedelta(days=PAST_DAYS)  # a past issue date, both archives populated
    backtest = pd.concat(
        fetch_previous_runs(
            loc,
            day,
            day + pd.Timedelta(days=3),
            model=model,
            versions=FALLBACK_VERSIONS,
        )
        for loc in locations
    )
    live = live_nwp_for_issue(locations, issue_time(day), model=model)
    backtest = _with_live_holes(backtest, live)
    expected = _nwp_features(backtest, day, sites, model=model)
    actual = _nwp_features(live, day, sites, model=model)
    assert expected.shape == (24, len(sites) * 5)
    assert not expected.isna().any().any(), f"{model}: backtest NWP has gaps"
    assert not actual.isna().any().any(), f"{model}: live NWP has gaps"
    diff = (actual - expected).abs()
    if model != IFS:
        assert np.allclose(actual, expected, atol=1e-6), (
            f"{model} skew:\n{diff.max()[diff.max() > 1e-6]}"
        )
        return
    _keep_ifs_stats(day, expected, diff)  # before the verdict: a blocked day counts too
    blocking, warned = _ifs_skew(expected, diff)
    if warned:
        _warn(f"{IFS} live != archive beyond the measured bounds: " + "; ".join(warned))
    assert not blocking, f"{IFS} skew: " + "; ".join(blocking)


# The guard's three IFS statistics per column, recorded on every daily run (H141,
# docs/results/skew_season_tolerance.md: one dry season is all the history holds, so
# per-season bounds cannot be set yet; author's OK 2026-11-06, "Sim, só gravar"). Only
# when SKEW_STATS_FILE is set (forecast-daily.yml); one JSON line per pytest run and
# issue date, appended at the module's end. Recording never changes a verdict: any
# failure in it is a warning, the case goes on.
_IFS_STATS: dict[str, dict[str, list]] = {}  # issue date -> column -> the 3 stats
_IFS_STATS_LOCK = threading.Lock()  # the warm-up runs case bodies in threads


def _ifs_stats(expected: pd.DataFrame, diff: pd.DataFrame) -> dict[str, list]:
    """column -> [native-step max |diff|, native-step max of |diff| - RTOL x value,
    interpolated-hour mean |diff|], the quantities ``_ifs_skew`` compares."""
    hours = np.arange(24)
    out = {}
    for column in expected.columns:
        native = (hours + ("_next_" in column)) % 3 == 0
        d = diff.loc[native, column]
        rel = d - IFS_NATIVE_SHORTWAVE_RTOL * expected.loc[native, column].abs()
        values = (d.max(), rel.max(), diff.loc[~native, column].mean())
        out[column] = [None if np.isnan(v) else round(float(v), 3) for v in values]
    return out


def _keep_ifs_stats(
    day: pd.Timestamp, expected: pd.DataFrame, diff: pd.DataFrame
) -> None:
    if not os.environ.get("SKEW_STATS_FILE"):
        return
    try:
        stats = _ifs_stats(expected, diff)
        with _IFS_STATS_LOCK:
            _IFS_STATS.setdefault(str(day.date()), {}).update(stats)
    except Exception as exc:  # noqa: BLE001 - never changes the verdict
        _warn(f"skew stats not kept: {exc!r}")


def _write_ifs_stats(path: str) -> None:
    try:
        with _IFS_STATS_LOCK:
            kept = {day: dict(sorted(s.items())) for day, s in _IFS_STATS.items()}
            _IFS_STATS.clear()
        now = pd.Timestamp.now(tz=FORTALEZA_TZ).isoformat(timespec="seconds")
        bounds = {
            "native_sw_atol": IFS_NATIVE_SHORTWAVE_ATOL,
            "native_sw_rtol": IFS_NATIVE_SHORTWAVE_RTOL,
            "interp_mean": IFS_INTERP_MEAN_TOL,
        }
        lines = [
            json.dumps(
                {
                    "recorded_at": now,
                    "issue": day,
                    "past_days": PAST_DAYS,
                    "bounds": bounds,
                    "stats": stats,
                }
            )  # fmt: skip
            for day, stats in sorted(kept.items())
        ]
        if lines:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with Path(path).open("a") as fh:
                fh.write("".join(f"{line}\n" for line in lines))
    except Exception as exc:  # noqa: BLE001 - never fails the guard
        _warn(f"skew stats not recorded: {exc!r}")


@pytest.fixture(scope="module", autouse=True)
def _record_ifs_stats():  # type: ignore[no-untyped-def]
    yield
    if os.environ.get("SKEW_STATS_FILE"):
        _write_ifs_stats(os.environ["SKEW_STATS_FILE"])


def _ifs_skew(expected: pd.DataFrame, diff: pd.DataFrame) -> tuple[list, list]:
    """(blocking, warned) IFS divergences, every column listed (not the first only).
    Blocking: wind, temperature or cloud off at a native step, where the two products
    hold the very same run value (a different run, or a shifted hour). Warned only (the
    user's decision of 2026-10-25): the native-step shortwave and the interpolated-hour
    means, where the products treat the same run differently. From 10-15 that grew
    with the dry season at the inland sites (10-17..10-24, 50 site-days: native
    shortwave up to 9 % of the value, means up to 2.6 km/h, 28.9 W/m2, 12.5 %),
    blocking the NE issue 10-24..10-26 with the run itself identical."""
    blocking, warned = [], []
    hours = np.arange(24)  # the 24 target hours, in order (UTC-3 == UTC mod 3)
    for column in expected.columns:
        shift = 1 if "_next_" in column else 0  # the next-label shortwave
        native = (hours + shift) % 3 == 0
        variable = next(v for v in IFS_INTERP_MEAN_TOL if f"_{v}_" in column)
        worst = diff.loc[native, column].max()
        if variable == "shortwave_radiation":
            atol = (
                IFS_NATIVE_SHORTWAVE_ATOL
                + IFS_NATIVE_SHORTWAVE_RTOL * expected.loc[native, column].abs()
            )
            if (diff.loc[native, column] > atol).any():
                warned.append(f"{column}: native-step {worst:.1f}")
        elif (diff.loc[native, column] > IFS_NATIVE_ATOL[variable]).any():
            blocking.append(f"{column}: native-step {worst:.3g}")
        mean = diff.loc[~native, column].mean()
        if mean > IFS_INTERP_MEAN_TOL[variable]:
            warned.append(f"{column}: mean {mean:.2f}")
    return blocking, warned


# --------------------------------------------------------------------------- #
# Extra NWPs beyond D+1: the week, the morning update and the five NE sites
# (docs/results/multi_nwp_extend.md). The archive has a value for every version up
# to day 7, but the 06z/18z runs of ICON (120 h) and IFS (144 h) are short, so the
# Single Runs API has none past those horizons: the live issue can only reproduce the
# training feature up to ICON version 4 and IFS version 5. Week lead k uses versions
# (k, k+1): ICON up to D+3, IFS up to D+4 (the production leads follow
# ``MAPPED_UP_TO`` of the experiment; this test pins the archive facts).
# --------------------------------------------------------------------------- #

WEEK_EXTRA_LEADS = {"icon_global": (2, 3), IFS: (2, 3, 4)}
WEEK_EXTRA_CASES = [
    (pid, locs, model)
    for pid, locs in PLANT_CASES.items()
    for model in WEEK_EXTRA_LEADS
]
# Tolerances on the 24 target hours (wind km/h, temperature degC, shortwave W/m2, cloud
# %), (mean |diff|, max |diff|). Measured 2026-10-14 over three past issue dates, leads
# 2-4 (docs/results/multi_nwp_extend.md): ICON mean <= 0.04 / 0.01 / 0.15 / 0.00, max
# 0.2 / 0.1 / 0.7 / 0 (3-hourly output past 78 h, interpolated differently by the two
# products); IFS mean <= 0.70 / 0.09 / 8.2 / 9.7, max 4.7 / 0.6 / 107 / 66 (the same
# run interpolated differently at the non-native hours; exact at the native steps).
# Allowed: about twice the worst mean, 1.5x the worst max.
WEEK_EXTRA_TOL = {
    "icon_global": {
        "wind_speed_100m": (0.1, 0.5),
        "temperature_2m": (0.05, 0.3),
        "shortwave_radiation": (0.5, 2.0),
        "cloud_cover": (0.5, 2.0),
    },
    IFS: {
        "wind_speed_100m": (1.5, 7.0),
        "temperature_2m": (0.2, 1.0),
        "shortwave_radiation": (17.0, 160.0),
        "cloud_cover": (20.0, 100.0),
    },
}


def _variable(column: str) -> str:
    return next(v for v in WEEK_EXTRA_TOL[IFS] if f"_{v}_" in column)


def _extra_skew(model: str, diff: pd.DataFrame) -> tuple[dict, dict]:
    """(blocking, warned) {column: (mean, max)} of the week and morning extra NWPs on
    the 24 target hours. A mean past the bound blocks, and so does a max at an IFS
    native step (the same run must match there). The IFS max at an interpolated hour
    only warns, the user's rule of 2026-10-25 for the D+1 (``_ifs_skew``): the two
    products interpolate the same run differently, and that grew with the dry season
    past the 10-14 bounds (temperature max 1.2 degC at both plants on the morning of
    10-26, mean 0.146 within its 0.2; blocked the plants refit of 11-03). ICON
    blocks on any hour."""
    assert len(diff) == 24, "the 24 target hours, in order"
    hours = np.arange(24)  # UTC-3 == UTC mod 3
    blocking, warned = {}, {}
    for column in diff.columns:
        native = (hours + (1 if "_next_" in column else 0)) % 3 == 0
        mean_tol, max_tol = WEEK_EXTRA_TOL[model][_variable(column)]
        mean, worst = round(diff[column].mean(), 3), round(diff[column].max(), 3)
        if mean > mean_tol or (
            model == IFS and diff.loc[native, column].max() > max_tol
        ):
            blocking[column] = (mean, worst)
        elif worst > max_tol:
            (warned if model == IFS else blocking)[column] = (mean, worst)
    return blocking, warned


@pytest.mark.network
@pytest.mark.parametrize(
    ("locations", "model"),
    [(locs, model) for _, locs, model in WEEK_EXTRA_CASES],
    ids=[f"{pid}-{model}" for pid, _, model in WEEK_EXTRA_CASES],
)
def test_live_single_runs_match_backtest_previous_runs_for_extra_models_in_the_week(
    locations: list, model: str
) -> None:
    sites = tuple(loc.location_id for loc in locations)
    leads = WEEK_EXTRA_LEADS[model]
    day = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None).normalize()
    day -= pd.Timedelta(days=PAST_DAYS)  # a past issue date, both archives populated
    backtest = pd.concat(
        fetch_previous_runs(
            loc, day, day + pd.Timedelta(days=7), versions=WEEK_VERSIONS, model=model
        )
        for loc in locations
    )
    live = live_nwp_for_issue(locations, issue_time(day), lead_days=leads, model=model)
    bad = {}
    for lead in leads:
        expected = _nwp_features(backtest, day, sites, lead, model=model)
        actual = _nwp_features(live, day, sites, lead, model=model)
        assert expected.shape == (24, len(sites) * 5)
        assert not expected.isna().any().any(), f"{model} D+{lead}: backtest has gaps"
        assert not actual.isna().any().any(), f"{model} D+{lead}: live has gaps"
        diff = (actual - expected).abs()
        blocking, warned = _extra_skew(model, diff)
        bad.update({(lead, c): v for c, v in blocking.items()})
        if warned:
            _warn(f"{model} week D+{lead} interpolated-hour max off: {warned}")
    assert not bad, f"{model} week skew {{(lead, column): (mean, max)}}:\n{bad}"


@pytest.mark.network
@pytest.mark.parametrize("model", ["icon_global", IFS])
def test_the_archive_values_the_week_cannot_reproduce_live_are_the_known_ones(
    model: str,
) -> None:
    """The reason the week stops at ICON D+3 / IFS D+4: one version past the limit the
    previous-runs archive still answers but the short 06z/18z runs do not exist in the
    Single Runs API. If this starts to pass, the limit (``MAPPED_UP_TO``) can move."""
    day = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None).normalize()
    day -= pd.Timedelta(days=PAST_DAYS)
    location = next(iter(PLANT_CASES.values()))[0]
    first_bad = {"icon_global": 5, IFS: 6}[model]
    lead = first_bad - 1  # versions (lead, lead + 1) = (first_bad - 1, first_bad)
    live = live_nwp_for_issue(
        [location], issue_time(day), lead_days=(lead,), model=model
    )
    column = f"wind_speed_100m_previous_day{first_bad}"
    assert live[column].isna().any(), (
        f"{model} v{first_bad} is now live: widen the week"
    )


@pytest.mark.network
@pytest.mark.parametrize("model", ["icon_global", IFS])
@pytest.mark.parametrize("locations", PLANT_CASES.values(), ids=PLANT_CASES.keys())
def test_live_single_runs_match_backtest_previous_runs_for_the_morning_extra_models(
    locations: list, model: str
) -> None:
    """06:30 update with an extra NWP: versions (1, 2) cut at 06:30 of D, today (lead 1
    of the eve) and tomorrow (lead 2). The 00z run of D must already be out (IFS
    ~04:30 BRT); same tolerances as the D+1 of that model."""
    import plants_morning as pm

    sites = tuple(loc.location_id for loc in locations)
    eve = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None).normalize()
    # morning of a past day, both archives populated; moves with the D-8 re-check
    eve -= pd.Timedelta(days=PAST_DAYS + 1)
    backtest = pd.concat(
        fetch_previous_runs(loc, eve, eve + pd.Timedelta(days=4), model=model)
        for loc in locations
    )
    live = live_nwp_for_issue(
        locations,
        pm.morning_time(eve),
        lead_days=(0, 1),
        versions=pm.VERSIONS,
        model=model,
    )
    hours = pd.date_range(
        (eve - pd.Timedelta(days=10)).tz_localize(FORTALEZA_TZ),
        (eve + pd.Timedelta(days=5)).tz_localize(FORTALEZA_TZ),
        freq="1h",
    )
    flat = pd.Series(1.0, index=hours)
    for lead in pm.HORIZONS.values():
        feats = {}
        for name, nwp in (("backtest", backtest), ("live", live)):
            frame, _ = build_d1_frame(
                flat,
                pd.DatetimeIndex([eve]),
                clearsky=flat,
                oni=pd.Series(dtype=float, index=pd.DatetimeIndex([])),
                nwp=nwp,
                nwp_sites=sites,
                enso_lags=(),
                lead_days=lead,
                nwp_issue=lambda s: s.map(pm.morning_time),
                nwp_versions=pm.VERSIONS,
                extra_nwp={model: nwp},
            )
            cols = [c for s_ in sites for c in nwp_feature_names(s_, model)]
            feats[name] = frame[cols]
        assert not feats["backtest"].isna().any().any(), "backtest NWP has gaps"
        assert not feats["live"].isna().any().any(), "live NWP has gaps"
        diff = (feats["live"] - feats["backtest"]).abs()
        bad, warned = _extra_skew(model, diff)
        if warned:
            _warn(f"{model} morning lead {lead} interpolated-hour max off: {warned}")
        assert not bad, f"{model} morning skew (lead {lead}) (mean, max):\n{bad}"


# --------------------------------------------------------------------------- #
# Wind ensemble (docs/results/sota_tournament_a.md, section 3 "Covariáveis futuras"):
# N-HiTS / TFT read 5 NWP variables x 3 models + clear-sky GHI + calendar, the Analog
# Ensemble the 100 m wind of the 3 models. None of them is a new live feature: every NWP
# column is one the tests above already compare live vs previous-runs (5 per model and
# site). This offline check keeps the lists in step: a covariate added to the ensemble
# without a skew test fails here instead of degrading the forecast quietly.
# --------------------------------------------------------------------------- #


def test_the_ensemble_reads_only_nwp_columns_the_skew_tests_cover() -> None:
    from models import d1_ensemble as de

    for pid in PLANT_CASES:
        covered = {
            c
            for model in (None, "ecmwf_ifs025", "icon_global")
            for c in nwp_feature_names(pid, model or "gfs_global")
        }
        nwp_inputs = {
            c for c in de.nn_cov_cols(pid) if c.startswith(NWP_FEATURE_PREFIX)
        }
        assert len(nwp_inputs) == 15 and nwp_inputs <= covered
        assert set(de.ws_cols(pid)) <= covered
        # the non-NWP inputs come from the clock and the plant (no live feed)
        assert set(de.nn_cov_cols(pid)) - nwp_inputs == {
            "clearsky_ghi", "doy_sin", "doy_cos", "dow", "hol_today"
        }  # fmt: skip


# --------------------------------------------------------------------------- #
# Offline checks of the guard's own logic (no network).
# --------------------------------------------------------------------------- #


def _synthetic_runs(day: pd.Timestamp, site: str) -> pd.DataFrame:
    """Previous-runs-shaped frame: version N of every variable = hour index + 100 N,
    so any two versions differ everywhere."""
    hours = pd.date_range(
        (day - pd.Timedelta(days=11)).tz_localize(FORTALEZA_TZ),
        (day + pd.Timedelta(days=4)).tz_localize(FORTALEZA_TZ),
        freq="1h",
    )
    frame = pd.DataFrame({"timestamp": hours, "location_id": site})
    for variable in open_meteo.NWP_VARIABLES:
        for version in FALLBACK_VERSIONS:
            column = open_meteo.nwp_column(variable, version)
            frame[column] = np.arange(len(hours), dtype=float) + 100.0 * version
    return frame


def test_a_live_hole_makes_both_sides_take_the_same_older_run() -> None:
    day, site = pd.Timestamp("2026-10-18"), "cacimbas"
    backtest = _synthetic_runs(day, site)
    live = backtest.copy()
    # the 10-18 hole: GFS 100 m wind of the scheduled runs, 09-14h of D+1
    target = live["timestamp"].dt.tz_localize(None)
    hole = (target >= day + pd.Timedelta(hours=33)) & (
        target <= day + pd.Timedelta(hours=38)
    )
    for version in open_meteo.NWP_VERSIONS:
        live.loc[hole, open_meteo.nwp_column("wind_speed_100m", version)] = np.nan
    actual = _nwp_features(live, day, (site,))
    old_way = _nwp_features(
        backtest.drop(columns=[c for c in backtest if c.endswith("_previous_day3")]),
        day,
        (site,),
    )
    assert not np.allclose(actual, old_way)  # the guard compared v3 with v2 (red)
    expected = _nwp_features(_with_live_holes(backtest, live), day, (site,))
    assert not expected.isna().any().any()
    assert np.allclose(actual, expected, atol=1e-6)  # same run on both sides
    wind = f"{NWP_FEATURE_PREFIX}wind_speed_100m_{site}"
    assert (actual[wind] != old_way[wind]).sum() == 6  # exactly the 6 hole hours


def test_a_hole_in_every_run_still_leaves_the_backtest_with_gaps() -> None:
    day, site = pd.Timestamp("2026-10-18"), "cacimbas"
    backtest = _synthetic_runs(day, site)
    live = backtest.copy()
    target = live["timestamp"].dt.tz_localize(None)
    hole = target == day + pd.Timedelta(hours=34)
    for version in FALLBACK_VERSIONS:
        live.loc[hole, open_meteo.nwp_column("wind_speed_100m", version)] = np.nan
    expected = _nwp_features(_with_live_holes(backtest, live), day, (site,))
    assert expected.isna().any().any()  # -> "backtest NWP has gaps" fails the guard


def test_the_week_and_morning_ifs_max_warns_only_off_the_native_steps() -> None:
    cols = [f"nwp_ifs_{v}_cacimbas" for v in WEEK_EXTRA_TOL[IFS]]
    temp = cols[1]
    diff = pd.DataFrame(0.0, index=np.arange(24), columns=cols)
    assert _extra_skew(IFS, diff) == ({}, {})
    diff.loc[1, temp] = 1.2  # the 10-26 morning max, were it off a native step
    blocking, warned = _extra_skew(IFS, diff)
    assert blocking == {} and list(warned) == [temp]
    diff.loc[1, temp], diff.loc[3, temp] = 0.0, 1.2  # the same at a native step
    assert list(_extra_skew(IFS, diff)[0]) == [temp]
    diff.loc[3, temp] = 0.0
    diff[temp] = 0.25  # mean past its 0.2: blocks on any hour
    assert list(_extra_skew(IFS, diff)[0]) == [temp]
    icon = pd.DataFrame(0.0, index=np.arange(24), columns=["nwp_icon_temperature_2m_x"])
    icon.loc[1] = 0.5  # ICON: past its 0.3 max at any hour blocks
    assert _extra_skew("icon_global", icon) == ({icon.columns[0]: (0.021, 0.5)}, {})


def test_ifs_blocks_on_a_native_run_value_and_only_warns_on_the_rest() -> None:
    hours = np.arange(24)
    native = hours % 3 == 0
    cols = [f"nwp_ifs_{v}_x" for v in IFS_INTERP_MEAN_TOL]
    expected = pd.DataFrame(500.0, index=hours, columns=cols)
    diff = pd.DataFrame(0.0, index=hours, columns=cols)
    assert _ifs_skew(expected, diff) == ([], [])
    sw, wind, cloud = cols[2], cols[0], cols[3]
    diff.loc[native, sw] = 76.0  # 10-18 Caetite: past 12 + 3 % of 500
    diff.loc[~native, cloud] = 12.5  # 10-24 Cacimbas mean
    blocking, warned = _ifs_skew(expected, diff)
    assert blocking == []  # the same run, treated differently: warned, issue goes on
    assert [w.split(":")[0] for w in warned] == [sw, cloud]
    diff.loc[0, wind] = 0.1  # a native-step run value off: another run, or a shift
    diff.loc[3, cloud] = 1.0
    blocking, _ = _ifs_skew(expected, diff)
    assert [b.split(":")[0] for b in blocking] == [wind, cloud]  # every column listed


@pytest.mark.parametrize("change", ["none", "warned", "blocked"])
def test_recording_the_ifs_stats_never_changes_the_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: str
) -> None:
    """The IFS D+1 case on synthetic archives, recording off, on and broken: the same
    verdict each time, and a blocked day is still recorded."""
    module = sys.modules[__name__]
    site = "cacimbas"
    day = pd.Timestamp.now(tz=FORTALEZA_TZ).tz_localize(None).normalize()
    day -= pd.Timedelta(days=PAST_DAYS)
    backtest = _synthetic_runs(day, site)
    live = backtest.copy()
    if change == "warned":  # 50 W/m2 > 12 + 3 % of the <= 400 W/m2 values, and > 20
        live[[c for c in live if "shortwave" in c]] += 50.0
    if change == "blocked":  # a native-step wind value off
        live[[c for c in live if "wind_speed_100m" in c]] += 1.0
    monkeypatch.setattr(module, "fetch_previous_runs", lambda *a, **k: backtest)
    monkeypatch.setattr(module, "live_nwp_for_issue", lambda *a, **k: live)
    case = test_live_single_runs_match_backtest_previous_runs_for_extra_models
    path = tmp_path / "skew_stats.jsonl"

    def verdict() -> str:
        try:
            case(CASES[site], IFS)
        except AssertionError as exc:
            return str(exc)
        return "passed"

    monkeypatch.delenv("SKEW_STATS_FILE", raising=False)
    off = verdict()
    assert not _IFS_STATS  # off: nothing kept
    monkeypatch.setenv("SKEW_STATS_FILE", str(path))
    on = verdict()
    _write_ifs_stats(str(path))
    (row,) = [json.loads(line) for line in path.read_text().splitlines()]
    with monkeypatch.context() as broken:
        broken.setattr(module, "_ifs_stats", lambda *a: 1 / 0)
        with pytest.warns(UserWarning, match="skew stats not kept"):
            failed = verdict()
    assert off == on == failed
    assert (off == "passed") is (change != "blocked")
    assert row["issue"] == str(day.date()) and row["past_days"] == PAST_DAYS
    wind = row["stats"][f"nwp_ifs_wind_speed_100m_{site}"]
    sw = row["stats"][f"nwp_ifs_shortwave_radiation_{site}"]
    assert wind[0] == (1.0 if change == "blocked" else 0.0)  # native max, by hand
    assert sw[2] == (50.0 if change == "warned" else 0.0)  # interpolated mean
    assert row["bounds"]["native_sw_atol"] == IFS_NATIVE_SHORTWAVE_ATOL


def test_a_failed_stats_write_is_a_warning_only(tmp_path: Path) -> None:
    _IFS_STATS["2026-11-01"] = {"nwp_ifs_cloud_cover_x": [0.0, 0.0, 1.0]}
    with pytest.warns(UserWarning, match="skew stats not recorded"):
        _write_ifs_stats(str(tmp_path))  # a directory: the open fails
    assert not _IFS_STATS
