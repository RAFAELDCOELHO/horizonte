"""NOAA CPC Oceanic Niño Index (ONI) client and ascii->Series parser.

ONI is the operational ENSO index: the 3-month running mean of ERSSTv5 SST
anomalies in the Niño 3.4 region. It is an **exogenous monthly index**, not a
per-site hourly observation, so it does not map onto :class:`CanonicalRecord`;
it is merged in at feature-engineering time (lagged — see ``data.features``).

Live file (``Settings.enso_oni_url``) layout, verified against the source:

    SEAS  YR   TOTAL   ANOM
    DJF 1950  24.72  -1.53
    JFM 1950  25.17  -1.34
    ...

Columns are ``SEAS YR TOTAL ANOM`` — **not** the ``YR MON TOTAL CLIM ANOM`` shape
sometimes quoted (that is the monthly Niño-3.4 file, e.g. ``detrend.nino34.ascii``).
``ANOM`` is the ONI value. Each ``SEAS`` is a 3-month overlapping season labelled
by its center month: ``DJF`` -> January, ``JFM`` -> February, ..., ``NDJ`` ->
December. ``YR`` is the calendar year of that center month (so ``NDJ 2023`` is
Dec 2023 and ``DJF 2024`` is Jan 2024). We therefore index each value at the
**month-end** of its center month, yielding a clean monthly series.

The file is small and NOAA CPC is stable, so the fetch is a single plain GET (no
retry/backoff). Results are cached to a DVC-tracked parquet under
``data/reference/`` so repeat runs and offline work never re-hit the network.

``refresh=True`` (the daily issue) only goes back to NOAA when the cache is older
than ``CACHE_MAX_AGE_DAYS``; the age is the ``fetched_at`` stamp inside the
parquet (file mtime does not survive a git checkout). If NOAA is down the cache
is used with a warning -- the ONI moves monthly, so a week-old copy is enough.
"""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pandas as pd
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from data.config import Settings
from data.exceptions import SourceError
from data.io import read_parquet, write_parquet
from data.sources.ons import _RetryableStatusError

logger = logging.getLogger(__name__)

CACHE_MAX_AGE_DAYS = 7
FETCHED_AT = "fetched_at"

# Name of both the returned Series and its cached value column.
ONI_SERIES_NAME = "oni_anom"

# Each overlapping 3-month season maps to its center month (DJF -> Jan ... NDJ -> Dec).
SEASON_TO_CENTER_MONTH: dict[str, int] = {
    "DJF": 1,
    "JFM": 2,
    "FMA": 3,
    "MAM": 4,
    "AMJ": 5,
    "MJJ": 6,
    "JJA": 7,
    "JAS": 8,
    "ASO": 9,
    "SON": 10,
    "OND": 11,
    "NDJ": 12,
}


def _center_month_end(year: int, month: int) -> pd.Timestamp:
    """Month-end timestamp for a (year, center-month), leap-year aware."""
    first = pd.Timestamp(year=year, month=month, day=1)
    return (first + pd.offsets.MonthEnd(0)).normalize()


def parse_oni_text(text: str) -> pd.Series:
    """Parse the NOAA CPC ``oni.ascii.txt`` payload into a monthly ONI series.

    Returns a float :class:`pandas.Series` named ``oni_anom``, indexed by the
    month-end of each season's center month and sorted ascending. The header and
    any blank or unexpected lines are skipped; a payload with no parseable data
    rows raises :class:`SourceError`.
    """
    months: list[pd.Timestamp] = []
    values: list[float] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        season, year_str, _total, anom_str = parts
        center_month = SEASON_TO_CENTER_MONTH.get(season)
        if center_month is None:  # header row ("SEAS") or unexpected label
            continue
        try:
            year = int(year_str)
            anom = float(anom_str)
        except ValueError:
            continue
        months.append(_center_month_end(year, center_month))
        values.append(anom)

    if not months:
        raise SourceError("no ONI data rows parsed from NOAA CPC ascii payload")

    index = pd.DatetimeIndex(months, name="month")
    return pd.Series(values, index=index, name=ONI_SERIES_NAME).sort_index()


def _read_cache(path: Path) -> pd.Series:
    frame = read_parquet(path)
    series = frame.set_index("month")[ONI_SERIES_NAME]
    series.index = pd.DatetimeIndex(series.index, name="month")
    return series


def _write_cache(series: pd.Series, path: Path) -> None:
    frame = series.reset_index()
    frame[FETCHED_AT] = pd.Timestamp.now(tz="UTC")
    write_parquet(frame, path)


def _cache_age_days(path: Path) -> float:
    """Days since the cache was fetched; a cache without the stamp counts as stale."""
    frame = read_parquet(path)
    if FETCHED_AT not in frame.columns:
        return float("inf")
    return float(
        (pd.Timestamp.now(tz="UTC") - frame[FETCHED_AT].max()).total_seconds() / 86400
    )


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, max=30),
    retry=retry_if_exception_type((httpx.TransportError, _RetryableStatusError)),
)
def _get_text(client: httpx.Client, url: str) -> str:
    response = client.get(url)
    if response.status_code == 429 or response.status_code >= 500:
        raise _RetryableStatusError(f"retryable status {response.status_code}")
    response.raise_for_status()  # other 4xx: not retried
    return response.text


def _download(url: str, client: httpx.Client | None) -> str:
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        return _get_text(client, url)
    except (httpx.HTTPError, _RetryableStatusError) as exc:
        raise SourceError(f"NOAA CPC ONI request failed: {exc}") from exc
    finally:
        if owns_client:
            client.close()


def fetch_oni(
    *,
    client: httpx.Client | None = None,
    cache_path: Path | str | None = None,
    settings: Settings | None = None,
    refresh: bool = False,
) -> pd.Series:
    """Return the monthly ONI series, reading the local cache when available.

    On a cache miss the NOAA CPC ascii file is downloaded, parsed, and written to
    ``cache_path`` (default ``<data_root>/reference/enso_oni_cache.parquet``,
    DVC-tracked). HTTP failures are wrapped in :class:`SourceError`.

    ``refresh=True`` re-downloads only when the cache is older than
    ``CACHE_MAX_AGE_DAYS``; if that download (or its parse) fails, the stale cache
    is returned with a warning. With no cache a failure raises.
    """
    settings = settings or Settings()
    cache = (
        Path(cache_path)
        if cache_path is not None
        else settings.data_root / "reference" / "enso_oni_cache.parquet"
    )

    if cache.exists() and not (refresh and _cache_age_days(cache) > CACHE_MAX_AGE_DAYS):
        return _read_cache(cache)

    try:
        series = parse_oni_text(_download(settings.enso_oni_url, client))
    except SourceError as exc:
        if not cache.exists():
            raise
        logger.warning("ONI cache is stale and refresh failed (%s); using it", exc)
        return _read_cache(cache)
    _write_cache(series, cache)
    return series


__all__ = [
    "ONI_SERIES_NAME",
    "SEASON_TO_CENTER_MONTH",
    "parse_oni_text",
    "fetch_oni",
]
