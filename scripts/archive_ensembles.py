#!/usr/bin/env python
"""Archive the real NWP ensembles (GFS GEFS, ECMWF IFS ENS, AIFS ENS) once a day.

    PYTHONPATH=src:scripts python scripts/archive_ensembles.py [--date D]
    PYTHONPATH=src:scripts python scripts/archive_ensembles.py --backfill-from D0

Writes ``data/nwp_ensembles/<D>.parquet`` (zstd, write-once: an existing file is never
touched) with every member of every model at the study sites and the plants of
``config/plants.toml``, for the target days D+1 and D+2 (UTC-3). Long format, see
``data.sources.open_meteo_ensemble.COLUMNS``.

* ``--date D`` (default: today BRT) is a LIVE issue only when D is today: the latest
  run of each model, with its ``run_init`` / ``run_available``. Run it after 13:00 BRT.
  An earlier D can only be served from the API's stitched past (``kind`` column), which
  is not the forecast that existed on D: see the module docstring there.
* ``--backfill-from D0`` saves every day D0..yesterday the API can still serve, as
  ``kind="stitched_history"``. The API keeps only ~4 days, so this is a one-off.
* All-or-nothing per day: if any model is short of its members the file is NOT written
  (exit 1, so the reserve run can retry); ``--allow-partial`` writes what exists.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.locations import NE_LOCATIONS, Location
from data.plants import load_plants
from data.sources.open_meteo_ensemble import (
    ENSEMBLE_MODELS,
    fetch_ensembles,
    missing_members,
    oldest_data,
)

OUT_DIR = Path("data/nwp_ensembles")
ISSUE_HOUR_BRT = 13  # the D+1 issue of the other jobs


def all_locations() -> list[Location]:
    return [*NE_LOCATIONS, *(p.location for p in load_plants())]


def write_once(frame: pd.DataFrame, path: Path) -> bool:
    """Write ``frame`` to ``path`` (zstd) unless it exists. Atomic: temp + hard link."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_parquet(tmp, engine="pyarrow", index=False, compression="zstd")
        os.link(tmp, path)
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)
    return True


def archive_day(
    day: date, out: Path, locations: list[Location], *, allow_partial: bool = False
) -> str:
    """Archive issue day ``day``; returns what happened to it (one word)."""
    path = out / f"{day.isoformat()}.parquet"
    if path.exists():
        return "exists"
    today = pd.Timestamp.now(tz=FORTALEZA_TZ).date()
    if day > today:
        raise SystemExit(f"{day} is in the future")
    kind = "forecast" if day == today else "stitched_history"
    frame = fetch_ensembles(locations, day, kind=kind)
    if frame.empty:
        print(f"{day}: the API has no data for it yet/anymore, skipped")
        return "empty"
    problems = missing_members(frame, list(ENSEMBLE_MODELS), locations)
    if problems:
        print(f"::warning::{day}: {len(problems)} incomplete: {problems[:4]}")
        if not allow_partial:
            return "incomplete"
    if kind == "forecast":
        cutoff = pd.Timestamp(day, tz=FORTALEZA_TZ) + pd.Timedelta(hours=ISSUE_HOUR_BRT)
        late = frame.loc[frame["run_available"] > cutoff, "model"].unique().tolist()
        if late:  # a run that was not usable at the 13:00 issue: the row says which
            print(f"::warning::{day}: run newer than the {cutoff:%H:%M} issue: {late}")
    if not write_once(frame, path):
        return "exists"
    members = frame.groupby("model", observed=True)["member"].nunique().to_dict()
    print(f"{day}: {kind} {path} {path.stat().st_size / 1e3:.0f} kB members={members}")
    return "written"


def backfill_days(start: date, today: date, probe: Location) -> list[date]:
    """``start..yesterday``, cut to what the API still has: it keeps only ~4 days, and
    probing every empty day of the 92-day window would burn the minutely quota."""
    oldest = [t for t in oldest_data(list(ENSEMBLE_MODELS), probe).values() if t]
    if not oldest:
        print("the API has no ensemble data at all")
        return []
    first = max(oldest).date()  # the latest-starting model: every model in the file
    print(f"oldest data available (all models): {max(oldest)}")
    start = max(start, first - timedelta(days=2))  # D+2 may be the first whole day
    return [start + timedelta(days=i) for i in range((today - start).days)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--date", type=date.fromisoformat, help="issue day (default today)"
    )
    parser.add_argument("--backfill-from", type=date.fromisoformat)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)

    today = pd.Timestamp.now(tz=FORTALEZA_TZ).date()
    locations = all_locations()
    if args.backfill_from:
        days = backfill_days(args.backfill_from, today, locations[0])
    else:
        days = [args.date or today]
    results = {}
    for day in days:
        try:
            results[day] = archive_day(
                day, args.out, locations, allow_partial=args.allow_partial
            )
        except SourceError as exc:
            print(f"::error::{day}: {exc}")
            results[day] = "error"
    bad = [d for d, r in results.items() if r in ("incomplete", "error")]
    # a live day that the API cannot serve is a failure too; a stale backfill day is not
    if not args.backfill_from and results[days[0]] == "empty":
        bad.append(days[0])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
