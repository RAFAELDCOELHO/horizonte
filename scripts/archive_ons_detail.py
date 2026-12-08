#!/usr/bin/env python
"""Archive the ONS per-plant constrained-off detail of day D-1 as it was published.

    PYTHONPATH=src:scripts python scripts/archive_ons_detail.py [--date D-1] [--second]

Sources (ONS open-data bucket, same as ``data.sources.ons_curtailment``; one monthly
file per technology, half-hourly, per plant, all subsystems):

    eolica        restricao_coff_eolica_detail_tm/RESTRICAO_COFF_EOLICA_DETAIL_AAAA_MM
    fotovoltaica  restricao_coff_fotovoltaica_detail_tm/
                  RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_AAAA_MM

each as ``.csv`` (160 / 86 MB for 2026-10 through the 20th), ``.xlsx`` and ``.parquet``
(11 / 4.3 MB, the same table typed); the ``.parquet`` is read. They carry the measured
wind (``val_ventoverificado``, m/s, ``nom_origemvento`` Supervisão / Agente,
``flg_dadoventoinvalido``) or irradiance (``val_irradianciaverificado``), the
estimated, verified and final reference generation and ``flg_geracaorestrita``. The
published dictionary
``DicionarioDados_RestricaoContrainedoff_UsiEolicas_DetalhamentoPorUsina.json`` is the
one of the NON-detail dataset (val_geracao, cod_razaorestricao...), not of these
columns (checked 2026-10-21), so the schema below is the one of the files themselves.

Timing (S3 Last-Modified, 2026-10-21): the month file is rewritten ~12:07 BRT with every
half hour up to D-1 23:30, and again ~19:00 BRT; the previous month's files are also
rewritten (post-operation revisions). So a day keeps the copy that was published:

    data/ons_detail/<tech>/<D-1>.parquet       first copy (13:20 BRT run), write-once
    data/ons_detail/<tech>/<D-1>.v19.parquet   ``--second`` (20:30 BRT run): only when
                                               the source changed AND day D-1 changed
    data/ons_detail/<tech>/<D-1>.v19.json      ``--second``: the source changed but
                                               day D-1 is identical (provenance only)

Only rows of ``id_subsistema == "NE"`` and of day D-1 (``din_instante``, BRT = UTC-3
naive, interval start, as published) are kept, sorted by plant and instant; nothing is
filled or converted. The provenance (source URL, Last-Modified, ETag, sha256 and size of
the downloaded file, fetch time) is the parquet's ``ons_detail`` key-value metadata,
read with :func:`read_meta`. A day missing or not complete to 23:30 is not written
(``unpublished``); a schema change fails. One GET per file per run (the month of D-1).

Punctuality of the ONS monthly curtailment file (``ons_curtailment``, read by the
H108 candidate ``ne_points_cut`` at D 13:00 with ``PUBLICATION_LAG_DAYS = 1``), on
the first copy only (not ``--second``): one HEAD per month the cut columns of D read
(D-30..D-1) and, for the month of D-1, one suffix Range GET of the last 4 kB, the
last row's ``din_instante`` saying whether D-1 23:30 is out (the file is ordered by
plant, then instant; skipped when the server answers without a range). Write-once
``data/ons_detail/punctuality/<D-1>.json``: the first observation is kept. Any
failure is a warning and never changes the exit code.

Content, same run and rules: one streamed GET of the month file of D-1 and, parsed by
``ons_curtailment.read_month`` (the reader of the models: NE rows, ``timestamp`` UTC-3,
``gen_mw``, ``cut_mw`` with blank = 0), the rows of D-1 go to the write-once
``data/ons_detail/punctuality/<D-1>_cut_ne.parquet`` (provenance in its ``ons_detail``
metadata, read with :func:`read_meta`; ``slots`` says how complete D-1 was). It is the
first harvest of the cut the 13:00 issue would read, to compare later with the
consolidated file the models train on. Nothing is written for a day without NE rows.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.sources.ons import _RetryableStatusError
from data.sources.ons_curtailment import S3_BASE, month_url, read_month

OUT_DIR = Path("data/ons_detail")
FOLDER = {
    "eolica": "restricao_coff_eolica_detail_tm",
    "fotovoltaica": "restricao_coff_fotovoltaica_detail_tm",
}
STEM = {
    "eolica": "RESTRICAO_COFF_EOLICA_DETAIL",
    "fotovoltaica": "RESTRICAO_COFF_FOTOVOLTAICA_DETAIL",
}
SLOTS = 48
META_KEY = b"ons_detail"
PUNCT_DIR = "punctuality"
TAIL_BYTES = 4096
CUT_INSTANT_FIELD = 7  # din_instante in RESTRICAO_COFF_EOLICA_AAAA_MM.csv (";")


def _schema(measure: str, flag: str, origin: str, flag_sup: str) -> pa.Schema:
    s, f, i = pa.string(), pa.float64(), pa.int32()
    return pa.schema(
        [
            ("id_subsistema", s),
            ("id_estado", s),
            ("nom_modalidadeoperacao", s),
            ("nom_conjuntousina", s),
            ("nom_usina", s),
            ("id_ons", s),
            ("ceg", s),
            ("din_instante", pa.timestamp("ns")),
            (measure, f),
            (flag, i),
            ("val_geracaoestimada", f),
            ("val_geracaoverificada", f),
            ("id_ons_conjuntousina", s),
            (origin, s),
            (flag_sup, i),
            ("nom_origemgeracaoreferencia", s),
            ("val_geracaoreferenciafinal", f),
            ("flg_geracaorestrita", i),
        ]
    )


SCHEMAS = {  # as published 2026-10 (pyarrow schema of the .parquet files)
    "eolica": _schema(
        "val_ventoverificado",
        "flg_dadoventoinvalido",
        "nom_origemvento",
        "flg_dadoventosupervisaoinvalido",
    ),
    "fotovoltaica": _schema(
        "val_irradianciaverificado",
        "flg_dadoirradianciainvalido",
        "nom_origemirradiancia",
        "flg_dadoirradianciasupervisaoinvalido",
    ),
}


def url_for(tech: str, day: date) -> str:
    return f"{S3_BASE}/{FOLDER[tech]}/{STEM[tech]}_{day.year}_{day.month:02d}.parquet"


def default_day(now: pd.Timestamp) -> date:
    """Yesterday by the Fortaleza clock."""
    today: date = now.tz_convert(FORTALEZA_TZ).date()
    return today - timedelta(days=1)


def day_table(raw: bytes, tech: str, day: date) -> pa.Table | None:
    """NE rows of ``day``, validated and sorted; ``None`` if not complete to 23:30."""
    table = pq.read_table(io.BytesIO(raw))
    got = table.schema.remove_metadata()
    if not got.equals(SCHEMAS[tech]):
        raise SourceError(f"{tech}: schema changed: {got} != {SCHEMAS[tech]}")
    start = datetime(day.year, day.month, day.day)
    end = start + timedelta(days=1)
    ts = table["din_instante"]
    mask = pc.and_(
        pc.equal(table["id_subsistema"], "NE"),
        pc.and_(
            pc.greater_equal(ts, pa.scalar(start, ts.type)),
            pc.less(ts, pa.scalar(end, ts.type)),
        ),
    )
    rows = table.filter(mask)
    if rows.num_rows == 0 or pc.count_distinct(rows["din_instante"]).as_py() != SLOTS:
        return None
    keys = rows.select(["id_ons", "din_instante"]).group_by(["id_ons", "din_instante"])
    if keys.aggregate([]).num_rows != rows.num_rows:
        raise SourceError(f"{tech} {day}: duplicate (id_ons, din_instante) rows")
    return rows.sort_by([("id_ons", "ascending"), ("din_instante", "ascending")])


def read_meta(path: Path | str) -> dict[str, object]:
    meta = pq.read_schema(path).metadata or {}
    out: dict[str, object] = json.loads(meta[META_KEY])
    return out


def _write_once(path: Path, write: Callable[[Path], object]) -> bool:
    """Atomic and never over an existing file (tmp + hard link)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(tmp)
        os.link(tmp, path)
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)
    return True


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, max=20),
    retry=retry_if_exception_type((httpx.TransportError, _RetryableStatusError)),
)
def _get(client: httpx.Client, url: str) -> httpx.Response:
    response = client.get(url)
    if response.status_code == 429 or response.status_code >= 500:
        raise _RetryableStatusError(f"retryable status {response.status_code}")
    return response


def make_client() -> httpx.Client:
    return httpx.Client(timeout=300.0, follow_redirects=True)


def archive(
    tech: str, day: date, out: Path, client: httpx.Client, *, second: bool = False
) -> str:
    """``written`` / ``exists`` / ``unpublished`` / (second) ``unchanged`` / ``same``
    / ``revised``; SourceError on any other failure."""
    folder = out / tech
    first = folder / f"{day}.parquet"
    v19, marker = folder / f"{day}.v19.parquet", folder / f"{day}.v19.json"
    if first.exists() and (not second or v19.exists() or marker.exists()):
        return "exists"
    url = url_for(tech, day)
    try:
        response = _get(client, url)
    except (httpx.HTTPError, _RetryableStatusError) as exc:
        raise SourceError(f"ONS download failed: {exc}") from exc
    if response.status_code in (403, 404):  # S3 answers 403 for a missing key
        print(f"::warning::{tech} {day}: {url} not published ({response.status_code})")
        return "unpublished"
    try:
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise SourceError(f"ONS download failed: {exc}") from exc
    raw = response.content
    rows = day_table(raw, tech, day)
    if rows is None:
        print(f"::warning::{tech} {day}: the day is not complete to 23:30 in {url}")
        return "unpublished"
    meta: dict[str, object] = {
        "source": url,
        "last_modified": response.headers.get("Last-Modified", ""),
        "etag": response.headers.get("ETag", ""),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "fetched_utc": pd.Timestamp.now(tz="UTC").floor("s").isoformat(),
        "rows": rows.num_rows,
        "plants": pc.count_distinct(rows["id_ons"]).as_py(),
    }
    if first.exists():  # --second
        if meta["sha256"] == read_meta(first)["sha256"]:
            print(f"{tech} {day}: source unchanged since the first copy")
            return "unchanged"
        if rows.equals(pq.read_table(first).replace_schema_metadata(None)):
            body = json.dumps({**meta, "identical_to_first": True}, indent=1)
            _write_once(marker, lambda p: p.write_text(body + "\n"))
            print(f"{tech} {day}: source rewritten, day unchanged -> {marker}")
            return "same"
        path, meta["version"], status = v19, "v19", "revised"
    else:
        path, meta["version"], status = first, "first", "written"
    table = rows.replace_schema_metadata({META_KEY: json.dumps(meta)})

    def write(p: Path) -> None:
        pq.write_table(table, p, compression="zstd", compression_level=19)

    if not _write_once(path, write):
        return "exists"
    print(
        f"{tech} {day}: {path} {path.stat().st_size / 1e3:.0f} kB rows={meta['rows']} "
        f"plants={meta['plants']} last_modified={meta['last_modified']}"
    )
    return status


def cut_months(day: date) -> list[date]:
    """Months of the cut columns of the issue day D = ``day`` + 1 (D-30..D-1)."""
    return sorted({(day - timedelta(days=29)).replace(day=1), day.replace(day=1)})


def _tail_instant(client: httpx.Client, url: str) -> tuple[str | None, str]:
    """The last row's ``din_instante`` from a suffix Range GET, and the ETag answered;
    ``None`` when the server does not answer 206 (the body is then not read)."""
    with client.stream("GET", url, headers={"Range": f"bytes=-{TAIL_BYTES}"}) as r:
        etag = r.headers.get("ETag", "")
        if r.status_code != 206:
            return None, etag
        body = r.read().decode("utf-8", "replace")
    lines = [line for line in body.splitlines() if line.strip()]
    if len(lines) < 2:  # the first line of a 4 kB tail may be cut
        return None, etag
    fields = lines[-1].split(";")
    if len(fields) <= CUT_INSTANT_FIELD:
        return None, etag
    try:
        stamp = pd.Timestamp(fields[CUT_INSTANT_FIELD])
    except ValueError:
        return None, etag
    return stamp.strftime("%Y-%m-%d %H:%M:%S"), etag


def record_punctuality(day: date, out: Path, client: httpx.Client) -> Path | None:
    """Write-once ``out/punctuality/<day>.json`` (see the module docstring); ``None``
    when it already exists."""
    path = out / PUNCT_DIR / f"{day}.json"
    if path.exists():
        return None
    rec: dict[str, object] = {
        "data_day": str(day),
        "issue_day": str(day + timedelta(days=1)),
        "fetched_utc": pd.Timestamp.now(tz="UTC").floor("s").isoformat(),
    }
    files: dict[str, dict[str, object]] = {}
    for month in cut_months(day):
        url = month_url("eol", pd.Period(month, "M"))
        head = client.head(url)
        entry: dict[str, object] = {
            "source": url,
            "status": head.status_code,
            "last_modified": head.headers.get("Last-Modified", ""),
            "etag": head.headers.get("ETag", ""),
            "content_length": int(head.headers.get("Content-Length", -1)),
        }
        if month == day.replace(day=1) and head.status_code == 200:
            instant, etag = _tail_instant(client, url)
            entry["tail_last_instant"] = instant
            entry["tail_etag"] = etag
            entry["has_d1_2330"] = (
                None if instant is None else instant == f"{day} 23:30:00"
            )
        files[f"{month:%Y-%m}"] = entry
    rec["files"] = files
    body = json.dumps(rec, indent=1)
    if not _write_once(path, lambda p: p.write_text(body + "\n")):
        return None
    print(f"punctuality {day}: {path} {json.dumps(files)}")
    return path


def record_cut_vintage(day: date, out: Path, client: httpx.Client) -> Path | None:
    """Write-once ``out/punctuality/<day>_cut_ne.parquet`` (see the module docstring);
    ``None`` when it already exists, SourceError when the month or day is not out."""
    path = out / PUNCT_DIR / f"{day}_cut_ne.parquet"
    if path.exists():
        return None
    url = month_url("eol", pd.Period(day, "M"))
    digest, size = hashlib.sha256(), 0
    with tempfile.TemporaryDirectory() as tmp, client.stream("GET", url) as response:
        if response.status_code != 200:
            raise SourceError(f"{url}: status {response.status_code}")
        csv = Path(tmp) / Path(url).name
        with csv.open("wb") as fh:
            for chunk in response.iter_bytes():
                digest.update(chunk)
                size += len(chunk)
                fh.write(chunk)
        frame = read_month(csv)
    rows = frame[frame["timestamp"].dt.date == day]
    if rows.empty:
        raise SourceError(f"{url}: no NE rows of {day}")
    meta: dict[str, object] = {
        "source": url,
        "last_modified": response.headers.get("Last-Modified", ""),
        "etag": response.headers.get("ETag", ""),
        "sha256": digest.hexdigest(),
        "bytes": size,
        "fetched_utc": pd.Timestamp.now(tz="UTC").floor("s").isoformat(),
        "rows": len(rows),
        "slots": int(rows["timestamp"].nunique()),
    }
    table = pa.Table.from_pandas(rows, preserve_index=False).replace_schema_metadata(
        {META_KEY: json.dumps(meta)}
    )
    if not _write_once(path, lambda p: pq.write_table(table, p, compression="zstd")):
        return None
    print(f"cut vintage {day}: {path} rows={meta['rows']} slots={meta['slots']}")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--date", type=date.fromisoformat, help="day archived (default: yesterday)"
    )
    parser.add_argument(
        "--second", action="store_true", help="the 19h version (.v19), if it changed"
    )
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    day = args.date or default_day(pd.Timestamp.now(tz=FORTALEZA_TZ))
    code = 0
    with make_client() as client:
        for tech in FOLDER:  # one failing never stops the other
            try:
                result = archive(tech, day, args.out, client, second=args.second)
            except SourceError as exc:
                print(f"::error::{tech} {day}: {exc}")
                code = 1
                continue
            print(f"{tech} {day}: {result}")
            if result == "unpublished" and not args.second:
                code = 1
        if not args.second:
            try:
                record_punctuality(day, args.out, client)
            except Exception as exc:  # noqa: BLE001 - a record, never the archive's failure
                print(f"::warning::punctuality {day}: {exc}")
            try:
                record_cut_vintage(day, args.out, client)
            except Exception as exc:  # noqa: BLE001 - same: never the archive's failure
                print(f"::warning::cut vintage {day}: {exc}")
    return code


if __name__ == "__main__":
    sys.exit(main())
