#!/usr/bin/env python
"""Archive the NWP variables that exist only in the Open-Meteo Single Runs API.

    PYTHONPATH=src:scripts python scripts/archive_single_runs.py [--date D]
    PYTHONPATH=src:scripts python scripts/archive_single_runs.py \\
        --backfill-from 2026-04-02 [--backfill-to D1] --max-calls 3000 [--dry-run]

Why: ``cloud_cover_low/mid/high``, ``boundary_layer_height``, ``visibility`` and the
precipitable water (``total_column_integrated_water_vapour``) are NOT in the
Previous Runs API that feeds the production features. The Single Runs API serves them
but keeps only the last ~200 days of runs (measured 2026-10-18: the 2026-04-02 00z run
answers, 2026-04-01 and older give 400 "The requested model run is not available"; the
edge moves forward one day per day). A run not saved is gone for good. They feed the
prospective shadows (>= 90 days) of the cloud layers in solar.

What a day file holds (``data/nwp_single_runs/<D>.parquet``, D = issue day, UTC-3):
exactly the runs the D+1 production issue (D 13:00 BRT) reads, by the same rule as
``open_meteo.live_nwp_for_issue``: for each of the 25 valid hours of D+1 (00:00 BRT
..D+2 00:00 BRT) and each version N in (1, 2, 3) (3 = the fallback day) the run
``floor_6h(valid) - N days`` IF ``init + 8 h <= issue``. One row per (model, version,
valid_time, location), the variables as columns (float32; a model without a variable
has NaN there, nothing is filled). ``run_init`` says which run; ``kind`` is ``live``
when fetched on the issue day, ``backfill`` otherwise (a single run never changes, so
the content is the same: the plan, not the fetch time, decides what was usable).

* write-once; a hole stays a hole, with a ``::warning::``. A live day with a missing run
  is NOT written (exit 1, the reserve slot retries); a transient error never writes a
  partial day. In a backfill a run the API no longer has is accepted (nothing can
  bring it back): the day is written with what exists and the warning names the runs.
* Quota: one request per (model, run) for all sites, counted per site. ``--max-calls``
  caps the units of the invocation and the pacing keeps under ``--per-minute`` /
  ``--per-hour`` (the free tier is 600 / 5000 / 10000 a day, shared with production).
  The backfill never starts a day it cannot pay for, shares the runs between
  consecutive days (a run feeds 3 issue days), skips days already written, and is
  therefore resumable and idempotent. It goes oldest first: that is what expires.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from archive_ensembles import write_once

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.locations import NE_LOCATIONS, Location
from data.operational import issue_time
from data.plants import load_plants
from data.sources.open_meteo import (
    SINGLE_RUNS_URL,
    _get_json,
    run_available_at,
    run_init_utc,
)

OUT_DIR = Path("data/nwp_single_runs")
CLOUDS = ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high")
PWAT = "total_column_integrated_water_vapour"
# Only what each model serves (probed 2026-10-18: asking for more returns nulls, not an
# error, but there is no point paying for them).
MODELS: dict[str, tuple[str, ...]] = {
    "gfs_global": (*CLOUDS, "boundary_layer_height", "visibility", PWAT),
    "ecmwf_ifs025": (*CLOUDS, PWAT),
    "icon_global": CLOUDS,
}
VARIABLES: tuple[str, ...] = (*CLOUDS, "boundary_layer_height", "visibility", PWAT)
# the lead-1 versions of live_nwp_for_issue: (1, 2) plus the fallback day (3)
VERSIONS = (1, 2, 3)
RANGES: dict[str, tuple[float, float]] = {
    "cloud_cover_low": (-1.0, 101.0),
    "cloud_cover_mid": (-1.0, 101.0),
    "cloud_cover_high": (-1.0, 101.0),
    "boundary_layer_height": (0.0, 20000.0),  # m
    "visibility": (0.0, 500000.0),  # m
    PWAT: (0.0, 150.0),  # kg/m2
}
MINUTELY_RETRIES = 3
MINUTELY_WAIT_S = 65.0
FORECAST_DAYS = 4  # 96 h from init: the oldest version used (3) reads at most +78 h


class BudgetExhaustedError(Exception):
    """The ``--max-calls`` cap of this invocation is reached."""


class QuotaExhaustedError(Exception):
    """The API refused with its hourly/daily limit: resume later."""


class Budget:
    """Quota units: a hard cap for the invocation and sliding-window pacing."""

    def __init__(
        self,
        max_units: int,
        per_minute: int = 400,
        per_hour: int = 3500,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_units, self.spent = max_units, 0
        self._windows = ((60.0, per_minute), (3600.0, per_hour))
        self._clock, self._sleep = clock, sleep
        self._log: deque[tuple[float, int]] = deque()

    @property
    def remaining(self) -> int:
        return self.max_units - self.spent

    def spend(self, units: int) -> None:
        if units > self.remaining:
            raise BudgetExhaustedError(f"{units} units asked, {self.remaining} left")
        for span, cap in self._windows:
            while True:
                now = self._clock()
                inside = [(t, n) for t, n in self._log if now - t < span]
                if not inside or sum(n for _, n in inside) + units <= cap:
                    break
                self._sleep(inside[0][0] + span - now + 0.5)
        self._log.append((self._clock(), units))
        while self._log and self._clock() - self._log[0][0] >= 3600.0:
            self._log.popleft()
        self.spent += units


class RunSource:
    """``source(model, init)`` -> ``{location_id: frame}`` of one run, ``None`` if the
    API no longer (or not yet) has it. Memoised: a run is paid once."""

    def __init__(
        self,
        client: httpx.Client,
        locations: Sequence[Location],
        budget: Budget,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client, self.locations, self.budget = client, list(locations), budget
        self._sleep = sleep
        self._cache: dict[tuple[str, pd.Timestamp], dict[str, pd.DataFrame] | None] = {}

    def cost(self, model: str, init: pd.Timestamp) -> int:
        return 0 if (model, init) in self._cache else len(self.locations)

    def __call__(
        self, model: str, init: pd.Timestamp
    ) -> dict[str, pd.DataFrame] | None:
        key = (model, init)
        if key not in self._cache:
            self._cache[key] = self._fetch(model, init)
        return self._cache[key]

    def _fetch(self, model: str, init: pd.Timestamp) -> dict[str, pd.DataFrame] | None:
        self.budget.spend(len(self.locations))
        params = {
            "latitude": ",".join(str(loc.latitude) for loc in self.locations),
            "longitude": ",".join(str(loc.longitude) for loc in self.locations),
            "hourly": ",".join(MODELS[model]),
            "run": init.strftime("%Y-%m-%dT%H:%M"),
            "forecast_days": FORECAST_DAYS,
            "timezone": "GMT",
            "models": model,
        }
        for attempt in range(MINUTELY_RETRIES + 1):
            try:
                payload = _get_json(self.client, params, SINGLE_RUNS_URL)
                break
            except httpx.HTTPStatusError as exc:
                text, code = exc.response.text, exc.response.status_code
                if code == 400 and "not available" in text:
                    return None
                if code == 429 and "Minutely" in text and attempt < MINUTELY_RETRIES:
                    self._sleep(MINUTELY_WAIT_S)
                    continue
                if code == 429:
                    raise QuotaExhaustedError(text) from exc
                raise SourceError(f"{model} {init:%F %HZ}: {exc}") from exc
            except (httpx.HTTPError, ValueError) as exc:
                raise SourceError(f"{model} {init:%F %HZ}: {exc}") from exc
        return self._parse(payload, model, init)

    def _parse(
        self, payload: object, model: str, init: pd.Timestamp
    ) -> dict[str, pd.DataFrame]:
        answers = payload if isinstance(payload, list) else [payload]
        if len(answers) != len(self.locations):
            raise SourceError(
                f"{model}: {len(answers)} answers for {len(self.locations)} sites"
            )
        out: dict[str, pd.DataFrame] = {}
        for loc, answer in zip(self.locations, answers, strict=True):
            if abs(answer["latitude"] - loc.latitude) > 0.5:  # grid snap is < 0.25
                raise SourceError(
                    f"{model}: site order mismatch at {loc.location_id}: "
                    f"asked {loc.latitude}, got {answer['latitude']}"
                )
            hourly = answer["hourly"]
            index = pd.DatetimeIndex(pd.to_datetime(hourly["time"])).tz_localize("UTC")
            frame = pd.DataFrame(index=index)
            for var in MODELS[model]:
                if var not in hourly or len(hourly[var]) != len(index):
                    raise SourceError(f"{model} {var}: missing or wrong length")
                values = np.array(
                    [np.nan if v is None else v for v in hourly[var]], dtype=float
                )
                low, high = RANGES[var]
                bad = values[~np.isnan(values) & ((values < low) | (values > high))]
                if bad.size:
                    raise SourceError(
                        f"{model} {var} @ {loc.location_id} run {init:%F %HZ}: "
                        f"outside [{low}, {high}]: {bad[:3].tolist()}"
                    )
                frame[var] = values
            out[loc.location_id] = frame
        return out


# --------------------------------------------------------------------------- plan


def plan(day: date, model: str) -> pd.DataFrame:
    """``version, run_init, valid`` (UTC): the runs the D+1 issue of ``day`` can read.
    Same rule as ``open_meteo.live_nwp_for_issue`` with ``lead_days=(1,)``."""
    issue = issue_time(pd.Timestamp(day))
    midnight = issue - pd.Timedelta(hours=13)
    hours = pd.date_range(
        midnight + pd.Timedelta(days=1), midnight + pd.Timedelta(days=2), freq="1h"
    )
    rows = [
        (version, run_init_utc(when, version), when.tz_convert("UTC"))
        for when in hours
        for version in VERSIONS
        if run_available_at(when, version, model) <= issue
    ]
    return pd.DataFrame(rows, columns=["version", "run_init", "valid"])


def needed_runs(day: date, model: str) -> list[pd.Timestamp]:
    return sorted(plan(day, model)["run_init"].unique())


def estimate(days: Iterable[date], n_locations: int) -> dict[str, int]:
    """Requests and quota units to fetch the runs of ``days``, each shared run once."""
    runs = {(m, i) for d in days for m in MODELS for i in needed_runs(d, m)}
    return {"requests": len(runs), "units": len(runs) * n_locations}


# --------------------------------------------------------------------------- a day


def build_day(
    day: date, source: RunSource, kind: str
) -> tuple[pd.DataFrame, list[str]]:
    """The day's frame and the list of runs the source did not have."""
    parts, missing = [], []
    for model in MODELS:
        p = plan(day, model)
        for init, sub in p.groupby("run_init"):
            run = source(model, init)
            if run is None:
                missing.append(f"{model}@{init:%m-%d %HZ}")
                continue
            valid = pd.DatetimeIndex(sub["valid"])
            for location_id, frame in run.items():
                values = frame.reindex(valid).reindex(columns=list(VARIABLES))
                part = values.astype("float32").reset_index(drop=True)
                part.insert(0, "valid_time", valid.tz_convert(FORTALEZA_TZ))
                part.insert(0, "version", sub["version"].to_numpy().astype("int8"))
                part.insert(0, "run_init", pd.Timestamp(init).tz_convert(FORTALEZA_TZ))
                part.insert(0, "location_id", location_id)
                part.insert(0, "model", model)
                parts.append(part)
    if not parts:
        return pd.DataFrame(), missing
    frame = pd.concat(parts, ignore_index=True)
    frame.insert(0, "kind", kind)
    frame.insert(0, "issue_date", day)
    frame["fetched_at"] = pd.Timestamp.now(tz=FORTALEZA_TZ).floor("s")
    order = ["model", "version", "valid_time", "location_id"]
    return frame.sort_values(order, ignore_index=True), missing


def _warn_empty_variables(day: date, frame: pd.DataFrame) -> None:
    for model, variables in MODELS.items():
        sub = frame[frame["model"] == model]
        for var in variables:
            if len(sub) and sub[var].isna().mean() > 0.5:
                print(
                    f"::warning::{day}: {model} {var} {sub[var].isna().mean():.0%} null"
                )


def archive_day(
    day: date,
    out: Path,
    source: RunSource,
    *,
    kind: str,
    allow_partial: bool = False,
) -> str:
    """Archive issue day ``day``; returns what happened to it (one word)."""
    path = out / f"{day.isoformat()}.parquet"
    if path.exists():
        return "exists"
    if day > pd.Timestamp.now(tz=FORTALEZA_TZ).date():
        raise SystemExit(f"{day} is in the future")
    frame, missing = build_day(day, source, kind)
    if frame.empty:
        print(f"::warning::{day}: the API has none of the {len(missing)} runs")
        return "empty"
    if missing:
        print(
            f"::warning::{day}: {len(missing)} runs not available "
            f"(oldest {missing[0]}, newest {missing[-1]})"
        )
        if not (allow_partial or kind == "backfill"):
            return "incomplete"
    _warn_empty_variables(day, frame)
    if not write_once(frame, path):
        return "exists"
    print(f"{day}: {kind} {path} {path.stat().st_size / 1e3:.0f} kB rows={len(frame)}")
    return "written"


def backfill(days: Sequence[date], out: Path, source: RunSource) -> dict[date, str]:
    """Oldest first; stops before a day it cannot pay for (``budget``)."""
    results: dict[date, str] = {}
    for day in days:
        if (out / f"{day.isoformat()}.parquet").exists():
            results[day] = "exists"
            continue
        need = sum(source.cost(m, i) for m in MODELS for i in needed_runs(day, m))
        if need > source.budget.remaining:
            results[day] = "budget"
            break
        try:
            results[day] = archive_day(day, out, source, kind="backfill")
        except SourceError as exc:
            print(f"::error::{day}: {exc}")
            results[day] = "error"
    return results


def all_locations() -> list[Location]:
    return [*NE_LOCATIONS, *(p.location for p in load_plants())]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--date", type=date.fromisoformat, help="issue day (default today)"
    )
    parser.add_argument("--backfill-from", type=date.fromisoformat)
    parser.add_argument(
        "--backfill-to", type=date.fromisoformat, help="default yesterday"
    )
    parser.add_argument("--max-calls", type=int, default=3000, help="quota units")
    parser.add_argument("--per-minute", type=int, default=400)
    parser.add_argument("--per-hour", type=int, default=3500)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="estimate the requests and units, fetch nothing",
    )
    args = parser.parse_args(argv)

    today = pd.Timestamp.now(tz=FORTALEZA_TZ).date()
    locations = all_locations()
    if args.backfill_from:
        end = args.backfill_to or today - timedelta(days=1)
        span = [
            args.backfill_from + timedelta(days=i)
            for i in range((end - args.backfill_from).days + 1)
        ]
        todo = [d for d in span if not (args.out / f"{d.isoformat()}.parquet").exists()]
        est = estimate(todo, len(locations))
        print(
            f"backfill {span[0]}..{span[-1]}: {len(span)} days, {len(todo)} to do; "
            f"{est['requests']} requests = {est['units']} quota units "
            f"({len(locations)} sites each), about "
            f"{est['units'] / max(args.max_calls, 1):.1f} runs of "
            f"--max-calls {args.max_calls}"
        )
        if args.dry_run:
            return 0
    else:
        todo = [args.date or today]
        if args.dry_run:
            est = estimate(todo, len(locations))
            print(f"{todo[0]}: {est['requests']} requests = {est['units']} units")
            return 0

    budget = Budget(
        args.max_calls if args.backfill_from else 10**6, args.per_minute, args.per_hour
    )
    with httpx.Client(timeout=180.0) as client:
        source = RunSource(client, locations, budget)
        try:
            if args.backfill_from:
                results = backfill(todo, args.out, source)
            else:
                day = todo[0]
                kind = "live" if day == today else "backfill"
                results = {}
                try:
                    results[day] = archive_day(
                        day,
                        args.out,
                        source,
                        kind=kind,
                        allow_partial=args.allow_partial,
                    )
                except SourceError as exc:
                    print(f"::error::{day}: {exc}")
                    results[day] = "error"
        except QuotaExhaustedError as exc:
            print(
                f"::warning::API quota exhausted ({exc}); resume later, files are kept"
            )
            return 2
    counts = {
        r: sum(v == r for v in results.values()) for r in sorted(set(results.values()))
    }
    print(f"result {counts}; units spent {budget.spent}")
    bad = {"incomplete", "error", "empty"}
    return 1 if bad & set(results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
