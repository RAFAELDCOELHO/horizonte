#!/usr/bin/env python
"""Archive the ONS wind/solar forecast (``val_previsao``) the evening it is published.

    PYTHONPATH=src:scripts python scripts/archive_ons_forecast.py [--date D]

Source: ``PROGRAMACAO_X_PREVISAO_AAAA_MM_DD.csv`` of the ONS open-data bucket (columns
``dat_programacao;num_patamar;cod_usinapdp;nom_usinapdp;val_previsao;val_programado``,
48 half-hour patamares, ~630 wind and solar dispatch points of the whole SIN). The file
of programming day D+1 appears around 19:20 BRT of D (Last-Modified ~22:20 UTC; measured
2026-10-17). The ONS catalogue warns that it may be rewritten afterwards, so only this
live copy is the forecast as it was: the archive keeps the Last-Modified, the ETag and
the sha256 of the downloaded bytes, and warns when the Last-Modified is after the start
of the programming day.

``data/ons_forecast/<D>.csv.xz`` is named by the PROGRAMMING day (``dat_programacao``,
UTC-3), i.e. the target day D+1 of the issue made that evening. Write-once.

Format, and why it is not parquet nor a filter (measured on the 2026-10-18 file, 30,192
rows, 2.0 MB as published): the file is ALREADY only wind and solar, so filtering by
technology removes nothing, and filtering to the plants we use would throw away the
other 627 dispatch points that a regional or portfolio signal may need. Kept whole, but
transposed (one row per plant, ``prev_01..prev_48`` and ``prog_01..prog_48``) and xz
compressed: 18 kB. The same table as zstd parquet is 120 kB (long: 93 kB), because the
columns of a plant repeat along the row, not down the column. 18 kB x 365 = 6.6 MB a
year. The first lines are ``# key: value`` provenance; read it with :func:`read_day`.
Values are the published ones with their two decimals; a missing patamar is blank.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import lzma
import os
import sys
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError

OUT_DIR = Path("data/ons_forecast")
BASE_URL = (
    "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/programacao_x_previsao/"
    "PROGRAMACAO_X_PREVISAO_{d:%Y_%m_%d}.csv"
)
COLUMNS = [
    "dat_programacao",
    "num_patamar",
    "cod_usinapdp",
    "nom_usinapdp",
    "val_previsao",
    "val_programado",
]
PATAMARES = 48
MIN_PLANTS = 100  # the real file has ~630; far fewer means a truncated copy
META_KEYS = ("source", "last_modified", "etag", "sha256", "bytes", "fetched_utc")


def url_for(day: date) -> str:
    return BASE_URL.format(d=day)


def target_day(now: pd.Timestamp) -> date:
    """The programming day to archive now: tomorrow from noon BRT on (the file of D+1
    is published in the evening of D), today if the run slipped past midnight."""
    local = now.tz_convert(FORTALEZA_TZ)
    today: date = local.date()
    return today + timedelta(days=1) if local.hour >= 12 else today


def to_wide(raw: bytes, day: date) -> pd.DataFrame:
    """One row per plant, ``prev_NN`` / ``prog_NN`` per patamar; validated."""
    long = pd.read_csv(
        io.BytesIO(raw),
        sep=";",
        dtype={"cod_usinapdp": str, "nom_usinapdp": str},
    )
    if list(long.columns) != COLUMNS:
        raise SourceError(f"unexpected columns {list(long.columns)}")
    if not (long["dat_programacao"] == int(f"{day:%Y%m%d}")).all():
        raise SourceError(f"dat_programacao is not {day}")
    long["cod_usinapdp"] = long["cod_usinapdp"].str.strip()
    long["nom_usinapdp"] = long["nom_usinapdp"].str.strip()
    if not long["num_patamar"].between(1, PATAMARES).all():
        raise SourceError(f"num_patamar outside 1..{PATAMARES}")
    if long.duplicated(["cod_usinapdp", "num_patamar"]).any():
        raise SourceError("duplicate (plant, patamar) rows")
    n = long["cod_usinapdp"].nunique()
    if n < MIN_PLANTS:
        raise SourceError(f"only {n} plants (< {MIN_PLANTS}): truncated file?")
    if long["num_patamar"].nunique() != PATAMARES or len(long) != n * PATAMARES:
        print(
            f"::warning::{day}: {len(long)} rows for {n} plants x {PATAMARES} patamares"
        )
    names = long.drop_duplicates("cod_usinapdp").set_index("cod_usinapdp")[
        "nom_usinapdp"
    ]
    wide = names.to_frame()
    for prefix, column in (("prev", "val_previsao"), ("prog", "val_programado")):
        table = long.pivot(index="cod_usinapdp", columns="num_patamar", values=column)
        table = table.reindex(columns=range(1, PATAMARES + 1))
        table.columns = [f"{prefix}_{k:02d}" for k in table.columns]
        wide = wide.join(table)
    return wide.sort_index().reset_index()


def write_day(path: Path, wide: pd.DataFrame, meta: dict[str, str]) -> bool:
    """Write-once ``.csv.xz``: ``# key: value`` lines, then the table. Atomic."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    head = "".join(f"# {k}: {meta[k]}\n" for k in META_KEYS)
    body = wide.to_csv(sep=";", index=False, float_format="%.2f")
    try:
        with lzma.open(
            tmp, "wt", preset=9 | lzma.PRESET_EXTREME, encoding="utf-8"
        ) as f:
            f.write(head + body)
        os.link(tmp, path)
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)
    return True


def read_day(path: Path | str) -> tuple[dict[str, str], pd.DataFrame]:
    """``(provenance, table)`` of one archived day."""
    with lzma.open(path, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines(keepends=True)
    head = [ln for ln in lines if ln.startswith("# ")]
    meta = dict(ln[2:].rstrip("\n").split(": ", 1) for ln in head)
    table = pd.read_csv(
        io.StringIO("".join(lines[len(head) :])), sep=";", dtype={"cod_usinapdp": str}
    )
    return meta, table


def make_client() -> httpx.Client:
    return httpx.Client(timeout=120.0, follow_redirects=True)


def archive_day(day: date, out: Path, client: httpx.Client) -> str:
    """``written`` / ``exists`` / ``unpublished``; SourceError on any other failure."""
    path = out / f"{day.isoformat()}.csv.xz"
    if path.exists():
        return "exists"
    url = url_for(day)
    try:
        response = client.get(url)
    except httpx.HTTPError as exc:
        raise SourceError(f"ONS download failed: {exc}") from exc
    if response.status_code == 404:
        print(f"::warning::{day}: the ONS has not published {url} yet")
        return "unpublished"
    try:
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise SourceError(f"ONS download failed: {exc}") from exc
    raw = response.content
    wide = to_wide(raw, day)
    modified = response.headers.get("Last-Modified", "")
    start = pd.Timestamp(day, tz=FORTALEZA_TZ)
    if not modified:
        print(f"::warning::{day}: no Last-Modified, the copy cannot be dated")
    elif pd.Timestamp(parsedate_to_datetime(modified)) >= start:
        print(f"::warning::{day}: Last-Modified {modified} is after the day began")
    meta = {
        "source": url,
        "last_modified": modified,
        "etag": response.headers.get("ETag", ""),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": str(len(raw)),
        "fetched_utc": pd.Timestamp.now(tz="UTC").floor("s").isoformat(),
    }
    if not write_day(path, wide, meta):
        return "exists"
    print(
        f"{day}: {path} {path.stat().st_size / 1e3:.0f} kB "
        f"({len(raw) / 1e3:.0f} kB raw) "
        f"plants={len(wide)} last_modified={modified}"
    )
    return "written"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--date", type=date.fromisoformat, help="programming day (default: next)"
    )
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    day = args.date or target_day(pd.Timestamp.now(tz=FORTALEZA_TZ))
    with make_client() as client:
        try:
            result = archive_day(day, args.out, client)
        except SourceError as exc:
            print(f"::error::{day}: {exc}")
            return 1
    return 1 if result == "unpublished" else 0


if __name__ == "__main__":
    sys.exit(main())
