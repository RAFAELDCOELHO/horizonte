"""Open-Meteo Previous Runs API client — archived NWP forecasts at fixed lead days.

``{var}_previous_day{N}`` is the value a past model run predicted for a valid time.
Which run, exactly, is not spelled out in the docs ("predicted N×24 h before valid
time"), so it was measured: on 2026-10-13 every ``gfs_global`` value of
``_previous_day1/2`` for 4 variables × 2 sites × 4 days (1524 values) matched the
Single Runs API (``&run=``) **exactly** for the run initialized at

    init(V, N) = floor_6h(V_utc) − N × 24 h        (lead time 24–29 h / 48–53 h)

ASSUMPTION (anti-leakage, D+1 issued at D 13:00 BRT = 16:00 UTC): a GFS cycle
reaches Open-Meteo within ``NWP_AVAILABILITY_DELAY`` = 8 h of its init time (NOMADS
posts ~3.5–5 h after init). A version is usable only if ``init + 8 h <= issue``.
For every D+1 target hour the selection is the same for any delay in (4 h, 10 h]:
``_previous_day1`` for 00–08 BRT (runs D 00z/06z), ``_previous_day2`` for 09–23 BRT
(runs D-1 12z/18z, D 00z). When even day2 is too new, :func:`select_version`
raises rather than guess.

Weekly generalisation (target D+k, ``lead_days=k``): the same rule with versions
``(k, k+1)`` -- version k for 00-08 BRT, k+1 for 09-23 BRT. ``_previous_day2..7``
is the run ``floor_6h(V_utc) - N days`` too (checked against the Single Runs API:
0.00-0.06 km/h; 1-2 km/h against the neighbouring runs), so k <= 6 (day 8 is null).
Beyond 120 h GFS is 3-hourly and the two products interpolate it differently
(<= 0.5 W/m2, 0.2 km/h measured).

Model is ``gfs_global`` by default (not ``best_match``, which mixes models and so
has no single run clock); every function takes ``model=`` for the extra NWPs of
``docs/results/multi_nwp.md`` (``NWP_MODELS``). Archive coverage of GFS:
radiation/cloud/temperature from ~2024-01-20, ``wind_speed_100m`` from ~2024-03-01
(nulls before).

Run mapping per model (measured 2026-10-14 against the Single Runs API, 7 days x 2
versions x 4 variables, exact to 0.05): ``gfs_global`` and ``icon_global`` follow the
GFS rule above in 100 % of the values. ``ecmwf_ifs025`` is 3-hourly: at the native
steps (UTC hour % 3 == 0) it follows the rule in 100 % of the values; at the
interpolated hours it is the *same* run, interpolated differently by the two
products (mean |diff| 0.24-0.65 km/h in wind). The earlier "01 UTC matched a
lead-19 h run" was not reproduced.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import re
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from functools import cache
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationInfo, model_validator
from tenacity import (
    RetryCallState,
    retry,
    wait_exponential,
)

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.io import read_parquet, write_bytes_atomic, write_parquet, write_text_atomic
from data.locations import Location

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
# Live issue path: one explicit run per request (``&run=YYYY-MM-DDTHH:MM``, UTC).
SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
NWP_MODEL = "gfs_global"
NWP_VARIABLES: tuple[str, ...] = (
    "shortwave_radiation",
    "wind_speed_100m",
    "cloud_cover",
    "temperature_2m",
)
# Open-Meteo model -> feature tag. GFS keeps the historical, tag-less feature names
# (``nwp_<var>_<site>``); the others are ``nwp_<tag>_<var>_<site>``.
NWP_MODELS: dict[str, str] = {
    "gfs_global": "",
    "ecmwf_ifs025": "ifs",
    "icon_global": "icon",
    "ecmwf_aifs025_single": "aifs",
}
NWP_VERSIONS: tuple[int, ...] = (1, 2)
# Weekly (D+1..D+6) cache: ``_previous_day1..7`` exist (day 8 is all null). Lead k
# of the week uses versions (k, k+1), so k <= 6.
WEEK_VERSIONS: tuple[int, ...] = tuple(range(1, 8))
RUN_CYCLE_HOURS = 6
NWP_AVAILABILITY_DELAY = pd.Timedelta(hours=8)
# Init -> usable at Open-Meteo, per model. Measured 2026-10-14 (06z run, the tightest
# one for a 16:00 UTC issue; ``api.open-meteo.com/data/<m>/static/meta.json``):
# ncep_gfs025 6.0 h, ecmwf_ifs025 7.4 h, dwd_icon 4.7 h, ecmwf_aifs025_single 5.8 h.
# 8 h holds for all of them: D 06z is then usable from 14:00 UTC, the 12z only from
# 20:00 UTC, and the selection is the same for any delay in (4 h, 10 h].
MODEL_AVAILABILITY_DELAY: dict[str, pd.Timedelta] = {
    model: NWP_AVAILABILITY_DELAY for model in NWP_MODELS
}
NWP_ARCHIVE_START = date(2024, 1, 1)

# Physical sanity ranges (inclusive) checked at the trust boundary. cloud_cover
# tolerates ±1 (the live GFS archive has ~0.05% of values at 101 / -1, a rounding
# artifact); values are then clipped to PHYSICAL_CLIP in the tidy frame.
VARIABLE_RANGES: dict[str, tuple[float, float]] = {
    "shortwave_radiation": (0.0, 1500.0),  # W/m², hourly mean
    "wind_speed_100m": (0.0, 150.0),  # km/h (Open-Meteo default unit)
    "cloud_cover": (-1.0, 101.0),  # %
    "temperature_2m": (-30.0, 60.0),  # °C
    # Extra variables (docs/results/advanced_d1.md); only fetched on request.
    "wind_speed_10m": (0.0, 150.0),  # km/h
    "wind_direction_10m": (0.0, 360.0),  # degrees
    "wind_direction_100m": (0.0, 360.0),  # degrees
    "surface_pressure": (400.0, 1100.0),  # hPa
    "relative_humidity_2m": (-1.0, 101.0),  # %
}
PHYSICAL_CLIP: dict[str, tuple[float, float]] = {
    "cloud_cover": (0.0, 100.0),
    "relative_humidity_2m": (0.0, 100.0),
}


def nwp_column(variable: str, version: int) -> str:
    """API/cache column for ``variable`` at lead-day ``version``."""
    return f"{variable}_previous_day{version}"


# --------------------------------------------------------------------------- #
# Run-version rule
# --------------------------------------------------------------------------- #


def _to_utc(values: Any) -> Any:
    if isinstance(values, pd.Series):
        return pd.to_datetime(values).dt.tz_convert("UTC")
    return pd.Timestamp(values).tz_convert("UTC")


def run_init_utc(valid: Any, version: int) -> Any:
    """Init time (UTC) of the run behind ``_previous_day{version}`` at ``valid``."""
    utc = _to_utc(valid)
    cycle = f"{RUN_CYCLE_HOURS}h"
    floor = utc.dt.floor(cycle) if isinstance(utc, pd.Series) else utc.floor(cycle)
    return floor - pd.Timedelta(days=version)


def run_available_at(valid: Any, version: int, model: str = NWP_MODEL) -> Any:
    """Earliest time the run behind ``_previous_day{version}`` can be used."""
    return run_init_utc(valid, version) + MODEL_AVAILABILITY_DELAY[model]


def select_version(
    valid: Any, issue: Any, lead_days: int = 1, model: str = NWP_MODEL
) -> Any:
    """Freshest version of ``(lead_days, lead_days + 1)`` available at ``issue``.

    ``lead_days`` is the target day offset (D+k): hours 00-08 BRT of D+k take
    version k, hours 09-23 take k+1 (same 8 h availability rule, any k).
    Scalar or Series (element-wise). Raises ``ValueError`` if no version is.
    """
    issue_utc = _to_utc(issue)
    fresh_ok = run_available_at(valid, lead_days, model) <= issue_utc
    older_ok = run_available_at(valid, lead_days + 1, model) <= issue_utc
    if not np.all(fresh_ok | older_ok):
        raise ValueError(f"no NWP version available before issue for {valid}")
    if isinstance(fresh_ok, pd.Series):
        return pd.Series(
            np.where(fresh_ok, lead_days, lead_days + 1), index=fresh_ok.index
        )
    return lead_days if fresh_ok else lead_days + 1


# --------------------------------------------------------------------------- #
# Schema (pydantic v2) — validated at the network trust boundary
# --------------------------------------------------------------------------- #


def _check_hourly(extra: dict[str, Any], n: int, columns: dict[str, str]) -> None:
    """Every ``column`` present, ``n`` long, inside its variable's range."""
    for column, variable in columns.items():
        low, high = VARIABLE_RANGES[variable]
        if column not in extra:
            raise ValueError(f"missing hourly column {column}")
        values = extra[column]
        if len(values) != n:
            raise ValueError(f"{column} length {len(values)} != time length {n}")
        bad = [v for v in values if v is not None and not low <= v <= high]
        if bad:
            raise ValueError(f"{column} out of range [{low}, {high}]: {bad[:3]}")


class PreviousRunsHourly(BaseModel):
    """``hourly`` block: ``time`` plus one list per requested variable/version."""

    model_config = ConfigDict(extra="allow", frozen=True)

    time: list[str]

    @model_validator(mode="after")
    def _check_columns(self, info: ValidationInfo) -> PreviousRunsHourly:
        # Versions to expect: ``model_validate(..., context={"versions": (...)})``.
        context = info.context or {}
        versions = context.get("versions", NWP_VERSIONS)
        columns = {
            nwp_column(var, version): var
            for var in context.get("variables", NWP_VARIABLES)
            for version in versions
        }
        _check_hourly(self.model_extra or {}, len(self.time), columns)
        return self

    def column(self, name: str) -> list[float | None]:
        values: list[float | None] = (self.model_extra or {})[name]
        return values


class SingleRunHourly(PreviousRunsHourly):
    """``hourly`` block of one explicit run: plain ``{var}`` columns."""

    @model_validator(mode="after")
    def _check_columns(self) -> SingleRunHourly:
        columns = {var: var for var in NWP_VARIABLES}
        _check_hourly(self.model_extra or {}, len(self.time), columns)
        return self


class SingleRunResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    latitude: float
    longitude: float
    hourly: SingleRunHourly


class PreviousRunsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    latitude: float
    longitude: float
    hourly: PreviousRunsHourly


def response_to_frame(
    response: PreviousRunsResponse,
    location_id: str,
    versions: Sequence[int] = NWP_VERSIONS,
    variables: Sequence[str] = NWP_VARIABLES,
) -> pd.DataFrame:
    """Tidy frame ``[timestamp (UTC-3), location_id, {var}_previous_day{N}...]``."""
    timestamps = pd.to_datetime(response.hourly.time).tz_localize("UTC")
    frame = pd.DataFrame(
        {"timestamp": timestamps.tz_convert(FORTALEZA_TZ), "location_id": location_id}
    )
    for variable in variables:
        for version in versions:
            column = nwp_column(variable, version)
            values = response.hourly.column(column)
            array = np.array([np.nan if v is None else v for v in values], dtype=float)
            if variable in PHYSICAL_CLIP:
                array = np.clip(array, *PHYSICAL_CLIP[variable])
            frame[column] = array
    return frame


# --------------------------------------------------------------------------- #
# Fetch + yearly parquet cache
# --------------------------------------------------------------------------- #


# The commercial key travels in the query string and httpx logs the full URL at INFO
# (seen in the Actions logs), so the logger is silenced here, at import, for every
# script that uses this client; error messages are masked in ``_get_json``.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
_APIKEY = re.compile(r"(apikey=)[^&\s'\"]+", re.IGNORECASE)

# 429 / 5xx: the server is throttling or overloaded, so retrying within milliseconds
# is useless. Wait at least 10 s (or the Retry-After it asks for), at most 60 s per
# wait; 3 attempts = 2 waits <= 2 min per call (forecast-daily has a time budget).
THROTTLE_MIN_WAIT_S = 10.0
THROTTLE_MAX_WAIT_S = 60.0
# Single runs get 5 attempts (4 waits: 10+20+40+60 = 130 s, 240 s at the very worst
# when Retry-After asks for the max each time): a minutely 429 or a run still being
# published no longer costs the day's shadow. Production already left before them.
SINGLE_RUN_ATTEMPTS = 5
SINGLE_RUN_MAX_TOTAL_WAIT_S = THROTTLE_MAX_WAIT_S * (SINGLE_RUN_ATTEMPTS - 1)
_FAST_WAIT = wait_exponential(multiplier=0.01, max=2.0)  # other errors, as before
# Previous runs keep 3 attempts (forecast-daily's budget). The monthly refit has no
# deadline and once died on three 120 s ReadTimeouts in a row (run 41685165562,
# 2026-11-03): it sets this variable to more attempts, and a transport error then
# waits like a throttle (10, 20, 40, 60 s...). Still fails loud when they run out.
PREVIOUS_RUNS_ATTEMPTS_ENV = "NEML_PREVIOUS_RUNS_ATTEMPTS"
PREVIOUS_RUNS_ATTEMPTS = 3


def _mask_key(text: str) -> str:
    return _APIKEY.sub(r"\1***", text)


def _call(retry_state: RetryCallState) -> str:
    """URL, model and run (or dates) of a ``_get_json`` call, for the log (masked: the
    key is added inside the call, never in its arguments, but masked all the same)."""
    args = retry_state.args
    params = args[1] if len(args) > 1 and isinstance(args[1], dict) else {}
    url = args[2] if len(args) > 2 else "?"
    when = params.get("run") or f"{params.get('start_date')}..{params.get('end_date')}"
    return _mask_key(f"{url} model={params.get('models')} run={when}")


def _log_attempt(retry_state: RetryCallState) -> None:
    logger.info("GET %s attempt %d", _call(retry_state), retry_state.attempt_number)


def _log_retry(retry_state: RetryCallState) -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    wait = retry_state.next_action.sleep if retry_state.next_action else 0.0
    logger.warning(
        "GET %s attempt %d failed (%s); retrying in %.0f s",
        _call(retry_state),
        retry_state.attempt_number,
        _mask_key(repr(exc)),
        wait,
    )


@contextmanager
def _timed(what: str) -> Iterator[None]:
    """INFO lines at the start and the end (or failure) of ``what``, with the duration:
    a hung issue then shows which request it was in."""
    start = time.monotonic()
    logger.info("%s: start", what)
    try:
        yield
    except BaseException:
        logger.info("%s: failed in %.1f s", what, time.monotonic() - start)
        raise
    logger.info("%s: done in %.1f s", what, time.monotonic() - start)


def _retry_after(response: httpx.Response) -> float:
    """Seconds asked for by ``Retry-After`` (delta or HTTP date); 0 when absent/bad."""
    raw = response.headers.get("Retry-After", "").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        return max(
            0.0, (parsedate_to_datetime(raw) - datetime.now(UTC)).total_seconds()
        )
    except (TypeError, ValueError):
        return 0.0


def _single_run(retry_state: RetryCallState) -> bool:
    """The call is a Single Runs one (``_get_json(client, params, url)``)."""
    return len(retry_state.args) > 2 and retry_state.args[2] == SINGLE_RUNS_URL


def _previous_runs_attempts() -> int:
    """Attempt budget for Previous Runs calls (``PREVIOUS_RUNS_ATTEMPTS_ENV`` or 3)."""
    raw = os.environ.get(PREVIOUS_RUNS_ATTEMPTS_ENV, "").strip()
    if not raw:
        return PREVIOUS_RUNS_ATTEMPTS
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{PREVIOUS_RUNS_ATTEMPTS_ENV}={raw!r}: expected an int >= 1")
    return int(raw)


def _previous_runs(retry_state: RetryCallState) -> bool:
    """The call is a Previous Runs one (``_get_json(client, params, url)``)."""
    return len(retry_state.args) > 2 and retry_state.args[2] == PREVIOUS_RUNS_URL


def _patient(retry_state: RetryCallState) -> bool:
    """A Previous Runs or Single Runs call with a raised budget (the refit and its skew
    guard, no deadline). The guard's Single Runs retried a handshake ConnectTimeout
    with 0 s waits on 2026-11-04 (run 41838207190) while Previous Runs waited."""
    return (
        _previous_runs(retry_state) or _single_run(retry_state)
    ) and _previous_runs_attempts() > PREVIOUS_RUNS_ATTEMPTS


def _run_unavailable(exc: BaseException | None) -> bool:
    """400 "The requested model run is not available. Model: ..., run: ...": the run
    is not published yet (live text, 2026-10-20), so it can succeed minutes later.
    Any other 400 (invalid parameter) is a bug and does not retry."""
    return (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code == 400
        and "model run is not available" in exc.response.text
    )


def _wait(retry_state: RetryCallState) -> float:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    n = retry_state.attempt_number
    if _run_unavailable(exc) or (
        isinstance(exc, httpx.HTTPStatusError)
        and (exc.response.status_code == 429 or exc.response.status_code >= 500)
    ):
        assert isinstance(exc, httpx.HTTPStatusError)
        # Single runs: the minutely 429 window is 60 s, so 10 s flat waits all land
        # inside it (2026-10-20): double 10, 20, 40, 60.
        floor = THROTTLE_MIN_WAIT_S * 2 ** (n - 1) if _single_run(retry_state) else 0
        hinted = _retry_after(exc.response)
        return min(max(hinted, THROTTLE_MIN_WAIT_S, floor), THROTTLE_MAX_WAIT_S)
    # an empty/garbled 200: the server is busy (~30 s); a timeout in the refit likewise
    if isinstance(exc, ValueError) or (
        isinstance(exc, httpx.TransportError) and _patient(retry_state)
    ):
        return float(min(THROTTLE_MIN_WAIT_S * 2 ** (n - 1), THROTTLE_MAX_WAIT_S))
    return float(_FAST_WAIT(retry_state))


def _stop(retry_state: RetryCallState) -> bool:
    if _single_run(retry_state):
        # the refit's raised budget when above its own 5; the daily issue keeps 5
        attempts = max(SINGLE_RUN_ATTEMPTS, _previous_runs_attempts())
    elif _previous_runs(retry_state):
        attempts = _previous_runs_attempts()
    else:
        attempts = 3  # ensemble and other callers of _get_json, as before
    return retry_state.attempt_number >= attempts


def _retryable(retry_state: RetryCallState) -> bool:
    """Transport/HTTP errors and empty bodies retry, except a 429 for an exhausted
    daily or hourly quota: waiting minutes cannot help it (open_meteo_ensemble rule).
    A Single Runs 400 retries only when the run is not published yet."""
    if not retry_state.outcome or not retry_state.outcome.failed:
        return False
    exc = retry_state.outcome.exception()
    if exc is None:
        return False
    if (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code == 429
        and any(cap in exc.response.text for cap in ("Daily", "Hourly"))
    ):
        return False
    if (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code == 400
        and _single_run(retry_state)
    ):
        return _run_unavailable(exc)
    return isinstance(exc, (httpx.HTTPError, ValueError))


@retry(
    reraise=True,
    stop=_stop,
    wait=_wait,
    retry=_retryable,
    before=_log_attempt,  # logging only: the waits and attempts are unchanged
    before_sleep=_log_retry,
)
def _get_json(client: httpx.Client, params: dict[str, Any], url: str) -> Any:
    # A 200 with an empty body was observed live while the server took ~30 s;
    # json() then raises ValueError, which is retried like a transport error.
    # Commercial plan: OPEN_METEO_API_KEY (a repository secret in Actions)
    # moves every call to the customer- host; same product, same responses.
    key = os.environ.get("OPEN_METEO_API_KEY")
    if key:
        url = url.replace("https://", "https://customer-", 1)
        params = {**params, "apikey": key}
    try:
        response = client.get(url, params=params)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        # httpx puts the full URL (with the key) in the message of HTTPStatusError.
        exc.args = tuple(_mask_key(a) if isinstance(a, str) else a for a in exc.args)
        raise


def fetch_previous_runs(
    location: Location,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    client: httpx.Client | None = None,
    versions: Sequence[int] = NWP_VERSIONS,
    model: str = NWP_MODEL,
    variables: Sequence[str] = NWP_VARIABLES,
) -> pd.DataFrame:
    """Download ``[start, end]`` (dates, GMT) of ``variables`` × versions."""
    hourly = ",".join(nwp_column(v, n) for v in variables for n in versions)
    params: dict[str, Any] = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "hourly": hourly,
        "start_date": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(end).strftime("%Y-%m-%d"),
        "timezone": "GMT",
        "models": model,
    }
    owns = client is None
    client = client or httpx.Client(timeout=180.0)
    what = f"previous runs {location.location_id} {model} {params['start_date']}"
    try:
        with _timed(f"{what}..{params['end_date']}"):
            payload = _get_json(client, params, PREVIOUS_RUNS_URL)
    except (httpx.HTTPError, ValueError) as exc:
        raise SourceError(f"Open-Meteo previous-runs request failed: {exc}") from exc
    finally:
        if owns:
            client.close()
    parsed = PreviousRunsResponse.model_validate(
        payload, context={"versions": tuple(versions), "variables": tuple(variables)}
    )
    return response_to_frame(parsed, location.location_id, versions, variables)


def _single_run_frame(parsed: SingleRunResponse, location_id: str) -> pd.DataFrame:
    timestamps = pd.to_datetime(parsed.hourly.time).tz_localize("UTC")
    frame = pd.DataFrame(
        {
            "timestamp": timestamps.tz_convert(FORTALEZA_TZ),
            "location_id": location_id,
        }
    )
    for variable in NWP_VARIABLES:
        array = np.array(
            [np.nan if v is None else v for v in parsed.hourly.column(variable)],
            dtype=float,
        )
        if variable in PHYSICAL_CLIP:
            array = np.clip(array, *PHYSICAL_CLIP[variable])
        frame[variable] = array
    return frame


def _single_run_params(
    latitude: Any,
    longitude: Any,
    init_utc: pd.Timestamp,
    forecast_days: int,
    model: str,
) -> dict[str, Any]:
    return {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(NWP_VARIABLES),
        "run": pd.Timestamp(init_utc).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M"),
        "forecast_days": forecast_days,
        "timezone": "GMT",
        "models": model,
    }


def fetch_single_run(
    location: Location,
    init_utc: pd.Timestamp,
    *,
    client: httpx.Client | None = None,
    forecast_days: int = 4,
    model: str = NWP_MODEL,
) -> pd.DataFrame:
    """All variables of the run initialized at ``init_utc`` (default 4 days of
    output, counted from the init hour)."""
    params = _single_run_params(
        location.latitude, location.longitude, init_utc, forecast_days, model
    )
    owns = client is None
    client = client or httpx.Client(timeout=180.0)
    try:
        with _timed(f"single run {location.location_id} {model} {params['run']}"):
            payload = _get_json(client, params, SINGLE_RUNS_URL)
    except (httpx.HTTPError, ValueError) as exc:
        raise SourceError(f"Open-Meteo single-run request failed: {exc}") from exc
    finally:
        if owns:
            client.close()
    return _single_run_frame(
        SingleRunResponse.model_validate(payload), location.location_id
    )


def fetch_single_run_group(
    locations: Sequence[Location],
    init_utc: pd.Timestamp,
    *,
    client: httpx.Client | None = None,
    forecast_days: int = 4,
    model: str = NWP_MODEL,
) -> dict[str, pd.DataFrame]:
    """:func:`fetch_single_run` for several sites in ONE request (comma-separated
    coordinates; the API answers a list in the same order). ``{location_id: frame}``.
    An answer that does not match the sites asked is refused, never re-ordered."""
    params = _single_run_params(
        ",".join(str(loc.latitude) for loc in locations),
        ",".join(str(loc.longitude) for loc in locations),
        init_utc,
        forecast_days,
        model,
    )
    owns = client is None
    client = client or httpx.Client(timeout=180.0)
    try:
        with _timed(
            f"single run group ({len(locations)} sites) {model} {params['run']}"
        ):
            payload = _get_json(client, params, SINGLE_RUNS_URL)
    except (httpx.HTTPError, ValueError) as exc:
        raise SourceError(f"Open-Meteo single-run request failed: {exc}") from exc
    finally:
        if owns:
            client.close()
    answers = payload if isinstance(payload, list) else [payload]
    if len(answers) != len(locations):
        raise SourceError(
            f"Open-Meteo answered {len(answers)} sites for {len(locations)} asked"
        )
    out: dict[str, pd.DataFrame] = {}
    for location, answer in zip(locations, answers, strict=True):
        parsed = SingleRunResponse.model_validate(answer)
        if abs(parsed.latitude - location.latitude) > 0.5:  # grid snap is < 0.25
            raise SourceError(
                f"Open-Meteo site order mismatch at {location.location_id}: "
                f"asked {location.latitude}, got {parsed.latitude}"
            )
        out[location.location_id] = _single_run_frame(parsed, location.location_id)
    return out


def live_nwp_for_issue(
    locations: Sequence[Location],
    issue: pd.Timestamp,
    *,
    lead_days: Sequence[int] = (1,),
    client: httpx.Client | None = None,
    versions: tuple[int, int] | None = None,
    model: str = NWP_MODEL,
    grouped: bool = False,
) -> pd.DataFrame:
    """NWP for a live issue at ``lead_days`` (D+k), shaped like the previous-runs cache.

    ``grouped``: ask all ``locations`` in one request per run
    (``fetch_single_run_group``) instead of one per site: same frame, fewer requests.

    ``versions`` overrides the pair ``(k, k+1)`` for every lead (the morning
    update uses ``(1, 2)`` for D+0 and D+1: see ``scripts/plants_morning.py``).

    For every valid hour of D+k (plus D+k+1 00:00 for the shortwave "next" label)
    and each version N in ``(k, k+1)``, the run ``init = floor_6h(V) - N days`` is
    fetched from the Single Runs API **only if** it was available at ``issue``
    (same :func:`run_available_at` rule as training); its value lands in
    ``{var}_previous_day{N}``. Unavailable versions stay NaN, so the downstream
    :func:`select_version` picks the same run as in the backtest. This is the
    train/serve parity contract checked by ``tests/data/test_train_serve_skew.py``.
    """
    issue = pd.Timestamp(issue)
    day = issue.tz_convert(FORTALEZA_TZ).normalize()
    one_day = pd.Timedelta(days=1)
    leads = sorted(set(lead_days))
    plan: dict[tuple[int, pd.Timestamp], list[pd.Timestamp]] = {}
    for lead in leads:
        hours = pd.date_range(
            day + lead * one_day, day + (lead + 1) * one_day, freq="1h"
        )
        for when in hours:
            pair = versions or (lead, lead + 1)
            # one more day back: only read when the scheduled run has a hole (_add_nwp)
            for version in (*pair, max(pair) + 1):
                if run_available_at(when, version, model) <= issue:
                    key = (version, run_init_utc(when, version))
                    plan.setdefault(key, []).append(when)
    valid = pd.DatetimeIndex(sorted({w for times in plan.values() for w in times}))
    run_versions = sorted({version for version, _ in plan})
    inits = sorted({init for _, init in plan})
    # A single-run output starts at its init hour and lasts ``forecast_days`` days.
    days_needed = {init: 4 for init in inits}
    for (_, init), times in plan.items():
        hours_out = (max(times) - init) // pd.Timedelta(hours=1) + 1
        days_needed[init] = max(days_needed[init], -(-hours_out // 24))

    owns = client is None
    client = client or httpx.Client(timeout=180.0)
    frames = []
    group_runs: dict[pd.Timestamp, dict[str, pd.DataFrame]] = {}
    unpublished: set[pd.Timestamp] = set()

    def run_of(location: Location, init: pd.Timestamp) -> pd.DataFrame:
        if not grouped:
            return fetch_single_run(
                location,
                init,
                client=client,
                forecast_days=days_needed[init],
                model=model,
            ).set_index("timestamp")
        if init not in group_runs:
            group_runs[init] = fetch_single_run_group(
                locations,
                init,
                client=client,
                forecast_days=days_needed[init],
                model=model,
            )
        return group_runs[init][location.location_id].set_index("timestamp")

    try:
        for location in locations:
            out = pd.DataFrame(index=valid)
            for variable in NWP_VARIABLES:
                for version in run_versions:
                    out[nwp_column(variable, version)] = np.nan
            for init in inits:
                if init in unpublished:
                    continue
                try:
                    run = run_of(location, init)
                except SourceError as exc:
                    if not _run_unavailable(exc.__cause__):
                        raise
                    # Never published after every retry (GFS 18z of 2026-10-21 was
                    # still missing the next morning): a hole like one in the
                    # archive. Its versions stay NaN and _add_nwp takes the next
                    # older run of the hour; a hole in every run stays NaN.
                    logger.warning(
                        "%s run %s never published: left as a hole", model, init
                    )
                    unpublished.add(init)
                    continue
                for (version, run_init), times in plan.items():
                    if run_init != init:
                        continue
                    values = run.reindex(pd.DatetimeIndex(times))[list(NWP_VARIABLES)]
                    for variable in NWP_VARIABLES:
                        out.loc[times, nwp_column(variable, version)] = values[
                            variable
                        ].to_numpy()
            frames.append(
                out.rename_axis("timestamp")
                .reset_index()
                .assign(location_id=location.location_id)
            )
    finally:
        if owns:
            client.close()
    return pd.concat(frames, ignore_index=True)


# Persistent cache of CLOSED years, outside the checkout (refit-monthly.yml sets it on
# the runner: its workspace has `clean: true`, so data/raw starts empty every month and
# the refit re-downloaded every year; run 41838207190 of 2026-11-04 timed out on that).
# Unset (the default, and the daily issue): off, behaviour as before.
NWP_CACHE_ENV = "NEML_NWP_CACHE_DIR"
# A year is closed (cacheable) only this long after its Dec 31: the archive's tail
# (the last runs of the year) is still being published in its first days.
CLOSED_MARGIN_DAYS = 10


@cache
def _fetch_code_sha() -> str:
    """sha256 of the code that turns a request into the cached frame: a change to it
    is a new key, so no frame made by older code is ever served."""
    parts = (
        fetch_previous_runs,
        response_to_frame,
        PreviousRunsHourly,
        PreviousRunsResponse,
        _check_hourly,
        nwp_column,
        write_parquet,
    )
    text = "\n".join(inspect.getsource(o) for o in parts)
    return hashlib.sha256(text.encode()).hexdigest()


def closed_year_key(
    location: Location,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    model: str,
    variables: Sequence[str],
    versions: Sequence[int],
) -> str:
    """The cache key of one previous-runs request: what is asked (API, model,
    variables, versions, point, dates), the code that makes the frame, the module
    constants that code reads by name (``getsource`` sees only the names) and the
    pandas/pyarrow that write and read it."""
    import pyarrow

    spec = {
        "api": PREVIOUS_RUNS_URL,
        "model": model,
        "variables": list(variables),
        "versions": list(versions),
        "site": location.location_id,
        "latitude": location.latitude,
        "longitude": location.longitude,
        "start": str(pd.Timestamp(start).date()),
        "end": str(pd.Timestamp(end).date()),
        "timezone": "GMT",
        "code": _fetch_code_sha(),
        "physical_clip": PHYSICAL_CLIP,  # applied by response_to_frame
        "variable_ranges": VARIABLE_RANGES,  # enforced by _check_hourly
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def _persistent_entry(
    location: Location,
    year: int,
    today: date,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    model: str,
    variables: Sequence[str],
    versions: Sequence[int],
) -> Path | None:
    """``<NEML_NWP_CACHE_DIR>/<key>.parquet`` when the cache is on and ``year`` is
    closed (``CLOSED_MARGIN_DAYS`` past its Dec 31); otherwise ``None``, and the key is
    not even computed. Code whose source cannot be hashed turns the cache off."""
    root = os.environ.get(NWP_CACHE_ENV)
    if not root or (today - date(year, 12, 31)).days <= CLOSED_MARGIN_DAYS:
        return None
    try:
        key = closed_year_key(
            location, start, end, model=model, variables=variables, versions=versions
        )
    except (OSError, TypeError) as exc:  # no source: the key could not cover the code
        logger.warning("NWP cache off, the code cannot be hashed: %r", exc)
        return None
    return Path(root).expanduser() / f"{key}.parquet"


def _from_persistent(entry: Path, path: Path) -> bool:
    """Copy a verified entry to the checkout's ``path``. Missing, unreadable or a
    sha256 that does not match its sidecar: dropped and a miss (refetch), never used."""
    sidecar = entry.with_suffix(".sha256")
    try:
        data = entry.read_bytes()
        expected = sidecar.read_text().strip()
    except OSError:
        return False
    if hashlib.sha256(data).hexdigest() != expected:
        logger.warning("NWP cache %s fails its sha256: refetched", entry.name)
        with suppress(OSError):
            sidecar.unlink()
            entry.unlink()
        return False
    write_bytes_atomic(path, data)
    logger.info("NWP cache hit %s -> %s", entry.name[:12], path)
    return True


def _to_persistent(path: Path, entry: Path) -> None:
    """Store the checkout's ``path`` (data first, its sha256 last: an interrupted store
    has no sidecar and reads as a miss). A store that fails only warns."""
    data = path.read_bytes()
    try:
        write_bytes_atomic(entry, data)
        write_text_atomic(
            entry.with_suffix(".sha256"), hashlib.sha256(data).hexdigest() + "\n"
        )
    except OSError as exc:
        logger.warning("NWP cache store %s failed: %r", entry, exc)


def load_or_fetch_year(
    location: Location,
    year: int,
    *,
    root: Path,
    today: date | None = None,
    client: httpx.Client | None = None,
    versions: Sequence[int] = NWP_VERSIONS,
    ahead_days: int = 2,
    model: str = NWP_MODEL,
    variables: Sequence[str] = NWP_VARIABLES,
) -> pd.DataFrame:
    """Cached ``{root}/{site}/{year}.parquet``; the current year is always refetched.

    With ``NEML_NWP_CACHE_DIR`` set, a closed year (``CLOSED_MARGIN_DAYS`` past its
    Dec 31) is also kept there, outside the checkout, by :func:`closed_year_key` and
    checked by sha256 on read; the frame is byte for byte the one fetched.

    ``NEML_NWP_OFFLINE=1`` (experiments on the Mac, which shares the runners' IP and
    Open-Meteo quota): cache only, the current year too; a missing file raises.
    """
    today = today or datetime.now(FORTALEZA_TZ).date()  # BRT, not the CI's UTC
    path = Path(root) / location.location_id / f"{year}.parquet"
    if os.environ.get("NEML_NWP_OFFLINE") == "1":
        if not path.exists():
            raise SourceError(f"NEML_NWP_OFFLINE=1 and no NWP cache at {path}")
        return read_parquet(path)
    if path.exists() and year < today.year:
        return read_parquet(path)
    start = pd.Timestamp(max(date(year, 1, 1), NWP_ARCHIVE_START))
    # Through today+ahead_days: a live D+1 issue needs valid times up to D+2 00:00
    # BRT (ahead_days=2); the weekly issue up to D+7 00:00 (ahead_days=7).
    end = pd.Timestamp(min(date(year, 12, 31), today + timedelta(days=ahead_days)))
    entry = _persistent_entry(
        location,
        year,
        today,
        start,
        end,
        model=model,
        variables=variables,
        versions=versions,
    )
    if entry is not None and _from_persistent(entry, path):
        return read_parquet(path)
    frame = fetch_previous_runs(
        location,
        start,
        end,
        client=client,
        versions=versions,
        model=model,
        variables=variables,
    )
    write_parquet(frame, path)
    if entry is not None:
        _to_persistent(path, entry)
    return read_parquet(path)


def load_nwp(
    locations: Sequence[Location],
    years: Sequence[int],
    *,
    root: Path,
    versions: Sequence[int] = NWP_VERSIONS,
    ahead_days: int = 2,
    model: str = NWP_MODEL,
    variables: Sequence[str] = NWP_VARIABLES,
) -> pd.DataFrame:
    """Concatenate cached/fetched NWP for every ``location`` × ``year``.

    ``root`` is the model's own folder (``data/raw/open_meteo/<model>``)."""
    with httpx.Client(timeout=120.0) as client:
        frames = [
            load_or_fetch_year(
                loc,
                year,
                root=root,
                client=client,
                versions=versions,
                ahead_days=ahead_days,
                model=model,
                variables=variables,
            )
            for loc in locations
            for year in years
        ]
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "PREVIOUS_RUNS_URL",
    "NWP_MODEL",
    "NWP_MODELS",
    "MODEL_AVAILABILITY_DELAY",
    "NWP_VARIABLES",
    "NWP_VERSIONS",
    "WEEK_VERSIONS",
    "NWP_AVAILABILITY_DELAY",
    "VARIABLE_RANGES",
    "nwp_column",
    "run_init_utc",
    "run_available_at",
    "select_version",
    "PreviousRunsHourly",
    "PreviousRunsResponse",
    "response_to_frame",
    "fetch_previous_runs",
    "SINGLE_RUNS_URL",
    "SingleRunResponse",
    "fetch_single_run",
    "live_nwp_for_issue",
    "load_or_fetch_year",
    "load_nwp",
]
