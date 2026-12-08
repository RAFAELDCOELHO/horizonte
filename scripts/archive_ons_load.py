#!/usr/bin/env python
"""Archive the ONS scheduled load (``cargaprogramada``) of days D and D+1 as it is now.

    PYTHONPATH=src:scripts python scripts/archive_ons_load.py [--out DIR]

Source: ``https://apicarga.ons.org.br/prd/cargaprogramada?dat_inicio=&dat_fim=&
cod_areacarga=`` (open, no token). It returns a JSON list of ``{cod_areacarga,
dat_referencia, din_referenciautc, val_cargaglobalprogramada}``, MWmed per half hour,
and only the CURRENT value: it keeps no versions and carries no Last-Modified or ETag.
So the only way to know what the schedule said at a given moment is to save it then.

Areas (probed 2026-10-22): ``NE``, ``SECO``, ``S`` and ``N`` answer 48 half hours per
day; ``SE``, ``SIN``, ``CO``, ``NORTE``, ``SUL``... answer an empty list. The SIN is
the sum of ``NE + SECO + S + N`` (the four subsystems), left to the reader: nothing is
summed or filled here. Day D+1 was already published at 09:54 BRT of D (2026-10-22);
the first publication time is not measured. A day not yet published answers ``[]``.

Layout (the siblings of this script keep one write-once file per day, ``ons_detail``
adds a ``.v19`` suffix for the second version; here every collection is a version):

    data/ons_load_programmed/<target-day>/<collection-day>.parquet

Each run (13:20 BRT, reserve 14:20) writes the files of target D (today, the schedule
as of this collection) and D+1, by the Fortaleza clock. Each (target, collection day)
is written once and never over an existing file (tmp + hard link); the reserve slot is
a no-op when the first one worked. The revisions of a target day are its files sorted
by name. Columns, as published and nothing else: ``cod_areacarga``,
``dat_referencia`` (date), ``din_referenciautc`` (UTC), ``din_instante`` (the same
instant in BRT = UTC-3, naive, the half-hour END label as the ONS publishes it: the
first value of day D is ``D 00:30`` and the last ``D+1 00:00``) and
``val_cargaglobalprogramada``. The provenance is the parquet's ``ons_load`` key-value
metadata, read with :func:`read_meta`: source URL, ``fetched_at`` (UTC), the collection
day, and per area the sha256 and size of the downloaded response (one response per
area covers every target day pending in the run) and the row count.

A target is written only when ``NE`` has all its 48 half hours (otherwise
``unpublished``, exit 1, nothing written; D is still written when only D+1 is
missing). ``SECO``, ``S`` and ``N`` are included when they are complete; if one is
missing or fails, it is left out with a warning and named in the metadata
(``areas_missing``): a write-once file cannot be completed later, but losing NE for it
would be worse.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from archive_ons_detail import _get, _write_once

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError

OUT_DIR = Path("data/ons_load_programmed")
URL = "https://apicarga.ons.org.br/prd/cargaprogramada"
REQUIRED = "NE"
AREAS = (REQUIRED, "SECO", "S", "N")  # SIN = their sum
SLOTS = 48
META_KEY = b"ons_load"
KEYS = {
    "cod_areacarga",
    "dat_referencia",
    "din_referenciautc",
    "val_cargaglobalprogramada",
}
SCHEMA = pa.schema(
    [
        ("cod_areacarga", pa.string()),
        ("dat_referencia", pa.date32()),
        ("din_referenciautc", pa.timestamp("ns", tz="UTC")),
        ("din_instante", pa.timestamp("ns")),
        ("val_cargaglobalprogramada", pa.float64()),
    ]
)


def make_client() -> httpx.Client:
    return httpx.Client(timeout=60.0, follow_redirects=True)


def fetch_area(client: httpx.Client, area: str, first: date, last: date) -> bytes:
    """Raw response for ``area`` over ``first..last``; SourceError on any failure."""
    params = {"dat_inicio": str(first), "dat_fim": str(last), "cod_areacarga": area}
    try:
        response = _get(client, f"{URL}?{httpx.QueryParams(params)}")
        response.raise_for_status()
    except Exception as exc:  # httpx errors and the retry wrapper's, all one failure
        raise SourceError(f"ONS cargaprogramada {area} failed: {exc}") from exc
    return response.content


def day_table(raw: bytes, area: str, day: date) -> pa.Table | None:
    """Rows of ``area`` for ``day``, validated; ``None`` if not complete (48 slots)."""
    try:
        rows = json.loads(raw)
    except ValueError as exc:
        raise SourceError(f"{area}: response is not JSON: {exc}") from exc
    if not isinstance(rows, list) or any(
        not isinstance(r, dict) or set(r) != KEYS for r in rows
    ):
        raise SourceError(f"{area}: unexpected response shape")
    frame = pd.DataFrame(rows, columns=sorted(KEYS))
    frame = frame[frame["dat_referencia"] == day.isoformat()]
    if frame.empty:
        return None
    if set(frame["cod_areacarga"]) != {area}:
        raise SourceError(f"{area}: other areas in the response")
    frame["din_referenciautc"] = pd.to_datetime(frame["din_referenciautc"], utc=True)
    if frame["din_referenciautc"].duplicated().any():
        raise SourceError(f"{area} {day}: duplicate instants")
    if len(frame) != SLOTS:
        return None
    frame["din_instante"] = (
        frame["din_referenciautc"].dt.tz_convert(FORTALEZA_TZ).dt.tz_localize(None)
    )
    # the label is the END of the half hour, so day D runs D 00:30 .. D+1 00:00 BRT
    shifted = frame["din_instante"] - pd.Timedelta(minutes=30)
    if not (shifted.dt.date == day).all():
        raise SourceError(f"{area} {day}: instants outside the day in BRT")
    frame["dat_referencia"] = day
    frame = frame.sort_values("din_referenciautc")
    return pa.Table.from_pandas(
        frame[SCHEMA.names], schema=SCHEMA, preserve_index=False
    )


def read_meta(path: Path | str) -> dict[str, Any]:
    meta = pq.read_schema(path).metadata or {}
    out: dict[str, Any] = json.loads(meta[META_KEY])
    return out


def archive(now: pd.Timestamp, out: Path, client: httpx.Client) -> dict[date, str]:
    """Per target day (D, D+1 of the Fortaleza date of ``now``): ``written`` /
    ``exists`` / ``unpublished``. SourceError if NE cannot be fetched or is malformed.
    """
    collected: date = now.tz_convert(FORTALEZA_TZ).date()
    targets = [collected, collected + timedelta(days=1)]
    result = {t: "exists" for t in targets}
    pending = [
        t for t in targets if not (out / str(t) / f"{collected}.parquet").exists()
    ]
    if not pending:
        return result
    raws: dict[str, bytes] = {}
    for area in AREAS:
        try:
            raws[area] = fetch_area(client, area, min(pending), max(pending))
        except SourceError as exc:
            if area == REQUIRED:
                raise
            print(f"::warning::{area}: {exc}")
    fetched_at = pd.Timestamp.now(tz="UTC").floor("s").isoformat()
    for target in pending:
        tables = {a: day_table(raw, a, target) for a, raw in raws.items()}
        ne = tables.get(REQUIRED)
        if ne is None:
            print(f"::warning::{target}: NE not complete (48 half hours) in {URL}")
            result[target] = "unpublished"
            continue
        have = {a: t for a, t in tables.items() if t is not None}
        missing = [a for a in AREAS if a not in have]
        if missing:
            print(f"::warning::{target}: areas left out (not complete): {missing}")
        meta = {
            "source": URL,
            "fetched_at": fetched_at,
            "collection_day": str(collected),
            "target_day": str(target),
            "areas": {
                a: {
                    "sha256": hashlib.sha256(raws[a]).hexdigest(),
                    "bytes": len(raws[a]),
                    "rows": have[a].num_rows,
                }
                for a in have
            },
            "areas_missing": missing,
        }
        table = pa.concat_tables(list(have.values())).replace_schema_metadata(
            {META_KEY: json.dumps(meta)}
        )
        path = out / str(target) / f"{collected}.parquet"

        def write(p: Path, table: pa.Table = table) -> None:
            pq.write_table(table, p, compression="zstd", compression_level=19)

        if not _write_once(path, write):
            continue  # a concurrent run wrote it: "exists"
        result[target] = "written"
        print(
            f"{target}: {path} {path.stat().st_size / 1e3:.1f} kB "
            f"rows={table.num_rows} areas={list(have)}"
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    with make_client() as client:
        try:
            result = archive(pd.Timestamp.now(tz="UTC"), args.out, client)
        except SourceError as exc:
            print(f"::error::{exc}")
            return 1
    for target, status in result.items():
        print(f"{target}: {status}")
    return 1 if "unpublished" in result.values() else 0


if __name__ == "__main__":
    sys.exit(main())
