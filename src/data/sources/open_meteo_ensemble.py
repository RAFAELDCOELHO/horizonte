"""Open-Meteo Ensemble API client -- real NWP ensemble members, archived per issue day.

Why: the spread of the 3 deterministic NWPs does not inform the error (Spearman
0.017 on wind); the frontier technique is to post-process real ensembles (EMOS, QRF,
spread as a predictor). Open-Meteo keeps no long ensemble archive, so each day's
members must be saved by us, prospectively.

What the API serves (probed 2026-10-17, ``ensemble-api.open-meteo.com/v1/ensemble``):

* Models and members (``member`` 0 is the unsuffixed control column, 1..N the
  ``_memberNN`` columns): ``gfs05`` (NCEP GEFS 0.5 deg) 31, ``gfs025`` (GEFS 0.25 deg)
  31, ``ecmwf_ifs025`` (IFS ENS) 51, ``ecmwf_aifs025`` (AIFS ENS) 51.
* ``gfs025`` has NO wind above 10 m (``wind_speed_100m/120m/80m`` are all null), so
  it only supplies radiation and cloud; the 100 m wind of GFS comes from ``gfs05``.
  ``wind_speed_100m`` is available for the other three (no 120 m is needed).
* HISTORY IS ~4 DAYS, NOT 92: the request window allowed is ``today-92d..today+35d``,
  but every model is null before 2026-10-13 23:00 UTC (measured 2026-10-17). What a
  past date returns is NOT the forecast that existed at the time: the API keeps, for
  past valid times, the early hours of each run (a stitched near-analysis series).
  ``*_previous_dayN`` is all null for ensembles and ``run=`` finds no run, so there is
  no way to rebuild a past D+1 ensemble. Past dates are therefore saved with
  ``kind="stitched_history"`` and must never be mixed with ``kind="forecast"`` rows.
* ``forecast``: fetched on issue day D (13:00-17:00 BRT), the latest run of each model.
  ``run_init`` / ``run_available`` (``.../data/<model>/static/meta.json``) say which run
  that was and when it became usable; filter ``run_available <= issue instant`` for a
  strict point-in-time use (IFS ENS 00z is usable ~11.7 h after init, AIFS ~9 h, GEFS
  06z ~6.7 h, measured on 2026-10-17: so the 16:00 UTC issue sees IFS/AIFS 00z and
  GEFS 06z).

Timestamps are UTC-3 (``FORTALEZA_TZ``, tz-aware). Units: wind km/h, radiation W/m2,
cloud %. A member that is absent (null) is absent from the frame: nothing is filled.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date, timedelta
from time import sleep
from typing import Any

import httpx
import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.locations import Location
from data.sources.open_meteo import _get_json

logger = logging.getLogger(__name__)

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
META_URL = "https://ensemble-api.open-meteo.com/data/{model}/static/meta.json"

WIND_SW_CLOUD = ("wind_speed_100m", "shortwave_radiation", "cloud_cover")
# API alias -> variables to archive (gfs025 has no wind above 10 m, see above).
ENSEMBLE_MODELS: dict[str, tuple[str, ...]] = {
    "gfs05": WIND_SW_CLOUD,
    "gfs025": ("shortwave_radiation", "cloud_cover"),
    "ecmwf_ifs025": WIND_SW_CLOUD,
    "ecmwf_aifs025": WIND_SW_CLOUD,
}
# Members per model, control included. Fewer with data = the run is incomplete.
EXPECTED_MEMBERS: dict[str, int] = {
    "gfs05": 31,
    "gfs025": 31,
    "ecmwf_ifs025": 51,
    "ecmwf_aifs025": 51,
}
# API alias -> name in the ``meta.json`` path.
META_NAMES: dict[str, str] = {
    "gfs05": "ncep_gefs05",
    "gfs025": "ncep_gefs025",
    "ecmwf_ifs025": "ecmwf_ifs025_ensemble",
    "ecmwf_aifs025": "ecmwf_aifs025_ensemble",
}
# Inclusive physical ranges. Cloud tolerates +-1 (rounding artifact, as in
# open_meteo.VARIABLE_RANGES) and is then clipped to [0, 100].
RANGES: dict[str, tuple[float, float]] = {
    "wind_speed_100m": (0.0, 250.0),
    "shortwave_radiation": (0.0, 1500.0),
    "cloud_cover": (-1.0, 101.0),
}
CLIP: dict[str, tuple[float, float]] = {"cloud_cover": (0.0, 100.0)}
MINUTELY_RETRIES = 3  # 429 "Minutely API request limit": wait a minute, ask again
MINUTELY_WAIT_S = 65.0
PROBE_DAYS = 14
HISTORY_WINDOW_DAYS = 92  # the API refuses start_date older than today - 92 d
KINDS = ("forecast", "stitched_history")
COLUMNS = (
    "issue_date",
    "kind",
    "model",
    "member",
    "location_id",
    "target_time",
    "variable",
    "value",
    "run_init",
    "run_available",
)


def _members(hourly: dict[str, Any], variable: str) -> dict[int, list[float | None]]:
    """``{member: values}`` of ``variable`` in one response (0 = control)."""
    out: dict[int, list[float | None]] = {}
    for key, values in hourly.items():
        if key == variable:
            out[0] = values
        elif key.startswith(f"{variable}_member"):
            out[int(key.rsplit("member", 1)[1])] = values
    return out


def response_to_frame(
    payload: dict[str, Any], model: str, location_id: str
) -> pd.DataFrame:
    """Long frame ``model, member, location_id, target_time, variable, value`` of one
    location's response. Null values are dropped; out-of-range ones raise."""
    hourly = payload["hourly"]
    times = pd.to_datetime(hourly["time"]).tz_localize("UTC").tz_convert(FORTALEZA_TZ)
    parts = []
    for variable in ENSEMBLE_MODELS[model]:
        low, high = RANGES[variable]
        for member, values in sorted(_members(hourly, variable).items()):
            if len(values) != len(times):
                raise SourceError(f"{model} {variable} m{member}: length mismatch")
            array = np.array([np.nan if v is None else v for v in values], dtype=float)
            bad = array[~np.isnan(array) & ((array < low) | (array > high))]
            if bad.size:
                raise SourceError(
                    f"{model} {variable} m{member} @ {location_id}: value outside "
                    f"[{low}, {high}]: {bad[:3].tolist()}"
                )
            if variable in CLIP:
                array = np.clip(array, *CLIP[variable])
            keep = ~np.isnan(array)
            parts.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "member": member,
                        "location_id": location_id,
                        "target_time": times[keep],
                        "variable": variable,
                        "value": array[keep],
                    }
                )
            )
    if not parts:
        return pd.DataFrame(columns=list(COLUMNS))
    return pd.concat(parts, ignore_index=True)


def _run_meta(model: str, client: httpx.Client) -> tuple[pd.Timestamp, pd.Timestamp]:
    """``(run_init, run_available)`` of the latest run of ``model`` (UTC-3)."""
    try:
        response = client.get(META_URL.format(model=META_NAMES[model]))
        response.raise_for_status()
        meta = response.json()
        init = meta["last_run_initialisation_time"]
        avail = meta["last_run_availability_time"]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise SourceError(f"Open-Meteo ensemble meta {model} failed: {exc}") from exc
    return (
        pd.Timestamp(init, unit="s", tz="UTC").tz_convert(FORTALEZA_TZ),
        pd.Timestamp(avail, unit="s", tz="UTC").tz_convert(FORTALEZA_TZ),
    )


def _request(
    client: httpx.Client,
    model: str,
    locations: Sequence[Location],
    start: date,
    end: date,
    variables: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "latitude": ",".join(str(loc.latitude) for loc in locations),
        "longitude": ",".join(str(loc.longitude) for loc in locations),
        "hourly": ",".join(variables or ENSEMBLE_MODELS[model]),
        "models": model,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "GMT",
    }
    for attempt in range(MINUTELY_RETRIES + 1):
        try:
            payload = _get_json(client, params, ENSEMBLE_URL)
            break
        except httpx.HTTPStatusError as exc:
            minutely = "Minutely" in exc.response.text
            if not minutely or attempt == MINUTELY_RETRIES:
                raise SourceError(f"Open-Meteo ensemble {model} failed: {exc}") from exc
            logger.warning(
                "ensemble %s: per-minute limit (attempt %d); retrying in %.0f s",
                model,
                attempt + 1,
                MINUTELY_WAIT_S,
            )
            sleep(MINUTELY_WAIT_S)  # only the per-minute budget is worth waiting
        except (httpx.HTTPError, ValueError) as exc:
            raise SourceError(f"Open-Meteo ensemble {model} failed: {exc}") from exc
    answers = payload if isinstance(payload, list) else [payload]
    if len(answers) != len(locations):
        raise SourceError(
            f"{model}: {len(answers)} answers for {len(locations)} locations"
        )
    return answers


def fetch_ensembles(
    locations: Sequence[Location],
    issue_date: date,
    *,
    kind: str = "forecast",
    models: Sequence[str] = tuple(ENSEMBLE_MODELS),
    horizon_days: int = 2,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """Members at ``locations`` for the target days D+1..D+``horizon_days`` (BRT).

    ``kind="forecast"``: the latest run of each model, to be called on D itself;
    ``run_init`` / ``run_available`` name it. ``kind="stitched_history"``: a past
    day (see module docstring): only whole BRT target days that are over and have all
    24 hours are kept, and the run columns are empty. Models with no data at all
    are absent from the frame (the caller checks :func:`missing_members`). One call
    per model, all locations batched. Columns: :data:`COLUMNS`, sorted for compression.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    first = pd.Timestamp(issue_date + timedelta(days=1), tz=FORTALEZA_TZ)
    last = first + pd.Timedelta(days=horizon_days)  # exclusive
    today = pd.Timestamp.now(tz=FORTALEZA_TZ).normalize()
    if kind == "stitched_history":
        last = min(last, today)  # only BRT days that are over: the API's past
    start = first.tz_convert("UTC").date()
    end = (last - pd.Timedelta(seconds=1)).tz_convert("UTC").date()
    if last <= first:
        return pd.DataFrame(columns=list(COLUMNS))
    if start < today.date() - timedelta(days=HISTORY_WINDOW_DAYS):
        raise SourceError(f"{issue_date}: older than the API's {HISTORY_WINDOW_DAYS} d")

    owns = client is None
    client = client or httpx.Client(timeout=180.0)
    frames = []
    try:
        for model in models:
            for _attempt in range(3):  # a new run landing mid-fetch: refetch
                before = _run_meta(model, client) if kind == "forecast" else None
                answers = _request(client, model, locations, start, end)
                after = _run_meta(model, client) if kind == "forecast" else None
                if before == after:
                    break
            else:
                raise SourceError(f"{model}: run changed on every attempt")
            frame = pd.concat(
                [
                    response_to_frame(a, model, loc.location_id)
                    for a, loc in zip(answers, locations, strict=True)
                ],
                ignore_index=True,
            )
            frame = frame[(frame.target_time >= first) & (frame.target_time < last)]
            if kind == "stitched_history":  # the API's past starts mid-day: whole days
                day_of = frame["target_time"].dt.normalize()
                hours = frame.groupby(
                    ["variable", "location_id", "member", day_of], observed=True
                )["value"].transform("size")
                frame = frame[hours == 24]
            if frame.empty:
                continue
            frame["run_init"], frame["run_available"] = after or (pd.NaT, pd.NaT)
            frames.append(frame)
    finally:
        if owns:
            client.close()
    if not frames:
        return pd.DataFrame(columns=list(COLUMNS))
    out = pd.concat(frames, ignore_index=True)
    out["issue_date"] = issue_date
    out["kind"] = kind
    for column in ("run_init", "run_available"):  # same dtype with or without runs
        out[column] = pd.to_datetime(out[column], utc=True).dt.tz_convert(FORTALEZA_TZ)
    out = out.sort_values(
        ["model", "variable", "location_id", "member", "target_time"], kind="stable"
    )
    out = out.astype(
        {
            "model": "category",
            "variable": "category",
            "location_id": "category",
            "kind": "category",
            "member": "int8",
            "value": "float32",
        }
    )
    return out[list(COLUMNS)].reset_index(drop=True)


def oldest_data(
    models: Sequence[str], location: Location, *, client: httpx.Client | None = None
) -> dict[str, pd.Timestamp | None]:
    """First hour (UTC-3) with data, per model, in the last ``PROBE_DAYS`` days.

    One cloud-cover request per model at ``location``; ``None`` if it has nothing.
    Short on purpose: the API weighs a request by members x days, and it keeps ~4 days.
    """
    today = pd.Timestamp.now(tz=FORTALEZA_TZ).date()
    since = today - timedelta(days=PROBE_DAYS)
    owns = client is None
    client = client or httpx.Client(timeout=180.0)
    try:
        out: dict[str, pd.Timestamp | None] = {}
        for model in models:
            answer = _request(client, model, [location], since, today, ["cloud_cover"])
            frame = response_to_frame(answer[0], model, location.location_id)
            out[model] = None if frame.empty else frame["target_time"].min()
    finally:
        if owns:
            client.close()
    return out


def missing_members(
    frame: pd.DataFrame, models: Sequence[str], locations: Sequence[Location]
) -> list[str]:
    """What is short of the full ensemble: one message per model/variable/location
    whose members with data are fewer than :data:`EXPECTED_MEMBERS`."""
    problems = []
    seen = frame.groupby(["model", "variable", "location_id"], observed=True)[
        "member"
    ].nunique()
    for model in models:
        for variable in ENSEMBLE_MODELS[model]:
            for loc in locations:
                got = int(seen.get((model, variable, loc.location_id), 0))
                if got < EXPECTED_MEMBERS[model]:
                    problems.append(
                        f"{model} {variable} {loc.location_id}: {got}/"
                        f"{EXPECTED_MEMBERS[model]} members"
                    )
    return problems


__all__ = [
    "COLUMNS",
    "ENSEMBLE_MODELS",
    "ENSEMBLE_URL",
    "EXPECTED_MEMBERS",
    "fetch_ensembles",
    "missing_members",
    "oldest_data",
    "response_to_frame",
]
