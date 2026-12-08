"""Incremental, git-committed cache of one Open-Meteo previous-runs model.

The CI runner has no ``data/raw`` (DVC has no remote), so a history that is small and
cannot be rebuilt cheaply travels in git instead, one file per UTC month:
``<root>/<model>/<site>/<YYYY-MM>.parquet`` (the tidy frame of
``open_meteo.response_to_frame``). A month file is rewritten only while its values
can still change: the
previous month and the current one are refetched on every ``sync`` (the archive's tail
is null until the runs are published), older months are never touched again, so a
monthly refit commits two small files per site and not the whole history.

    sync(root, model, locations, first=date(2025, 2, 1))   # fetch what is missing/open
    read(root, model, locations)                           # the frame, as cached

Nulls stay null (``drop_nwp_gaps`` decides what a hole means); nothing is filled.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.io import write_parquet
from data.locations import Location
from data.sources import open_meteo

logger = logging.getLogger("nwp_cache")


def _month_start(day: date) -> date:
    return day.replace(day=1)


def _next_month(day: date) -> date:
    return (_month_start(day) + timedelta(days=32)).replace(day=1)


def _months(first: date, last: date) -> list[date]:
    out, month = [], _month_start(first)
    while month <= last:
        out.append(month)
        month = _next_month(month)
    return out


def sync(
    root: Path,
    model: str,
    locations: Sequence[Location],
    *,
    first: date,
    today: date | None = None,
    ahead_days: int = 2,
    client: httpx.Client | None = None,
    variables: Sequence[str] = open_meteo.NWP_VARIABLES,
) -> dict[str, float]:
    """Fetch the months that are missing or still open, per site; returns the cost
    (``requests`` and ``days`` requested, the unit the API bills by, and ``calls``, the
    published weight: sites x max(1, columns/10) x max(1, days/14), an estimate).
    ``variables``: the hourly variables (x the 2 previous-run versions) to cache.

    ``first``: first day of the archive's first month. Open months = the previous
    and the current one (``today`` in UTC-3, as ``load_or_fetch_year``).
    """
    today = today or datetime.now(FORTALEZA_TZ).date()
    end = today + timedelta(days=ahead_days)
    open_from = _month_start(_month_start(today) - timedelta(days=1))
    own = client is None
    client = client or httpx.Client(timeout=180.0)
    cost: dict[str, float] = {"requests": 0, "days": 0, "calls": 0.0}
    columns = len(variables) * len(open_meteo.NWP_VERSIONS)
    try:
        for loc in locations:
            site = Path(root) / model / loc.location_id
            need = [
                m
                for m in _months(first, end)
                if m >= open_from or not (site / f"{m:%Y-%m}.parquet").exists()
            ]
            if not need:
                continue
            start = need[0]
            parts = []
            for year in range(start.year, end.year + 1):  # one request per year
                lo, hi = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
                parts.append(
                    open_meteo.fetch_previous_runs(
                        loc,
                        pd.Timestamp(lo),
                        pd.Timestamp(hi),
                        client=client,
                        model=model,
                        variables=variables,
                    )
                )
                cost["requests"] += 1
                cost["days"] += (hi - lo).days + 1
                cost["calls"] += max(1, columns / 10) * max(
                    1, ((hi - lo).days + 1) / 14
                )
            frame = pd.concat(parts, ignore_index=True)
            label = pd.to_datetime(frame["timestamp"], utc=True).dt.strftime("%Y-%m")
            for month, part in frame.groupby(label, sort=True):
                write_parquet(part, site / f"{month}.parquet")
    finally:
        if own:
            client.close()
    logger.info(
        "%s: %d requests, %d days, ~%.0f weighted calls",
        model,
        cost["requests"],
        cost["days"],
        cost["calls"],
    )
    return cost


def read(root: Path, model: str, locations: Sequence[Location]) -> pd.DataFrame:
    """The cached frame of ``locations`` (months in order); raises if there is none."""
    parts = [
        pd.read_parquet(path)
        for loc in locations
        for path in sorted((Path(root) / model / loc.location_id).glob("*.parquet"))
    ]
    if not parts:
        raise FileNotFoundError(f"no cache under {Path(root) / model}: run sync first")
    return pd.concat(parts, ignore_index=True)
