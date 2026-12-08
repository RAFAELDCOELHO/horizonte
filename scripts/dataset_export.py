#!/usr/bin/env python
"""Export the public dataset of docs/dataset/DESIGN.md, byte-reproducibly, offline.

    .venv/bin/python scripts/dataset_export.py --commit <sha> --end 2026-09 --out <dir>
        [--start 2024-01] [--raw data/raw] [--version v2026.11] [--plants all|served]
        [--dry-run]
    .venv/bin/python scripts/dataset_export.py --commit <sha> --check <dir> [--raw ...]

Every repository input is read with ``git show <sha>:<path>`` (never the working tree);
the ONS monthly constrained-off files and the ONS capacity table come from the local raw
cache (``data/raw`` is not in git), each with its sha256 in provenance.json. The running
exporter must be byte-identical to ``scripts/dataset_export.py`` at ``<sha>``.

Tables (DESIGN.md §2): T1 ``ons_plant_curtailment`` (NE wind and solar plants, 30 min,
one file per tech and month), T3 ``ne_hourly``, T4 ``d1_ne`` / ``d1_plants`` /
``d1_night`` (the locked D+1 issues, every one at the commit), T5
``ons_d1_forecast_live``, T7 ``ons_capacity``, T8 ``pld``. Not built: T2 (T1 carries the
plant generation), T6 NWP (decision D5) and the shadows (D7). ``--plants`` is decision
D6: ``all`` NE plants in T1, or only the plants of ``config/plants.toml``.

Refuses to run when config/outages.toml at the commit has any [[parada]] (a private
outage schedule would then be encoded in the plant logs), when an input path is outside
ALLOWLIST, when a raw input is missing (no network fallback), when the ONS columns or
dtypes change between months, or when a column and docs/dataset/dictionary.csv disagree.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import lzma
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zlib
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FORTALEZA = "UTC-03:00"
LICENCE = "CC-BY-4.0"  # decision D4 (a): capacities from ONS, no ANEEL SIGA extract
# repository paths an export may read (prefix match); nothing else, ever
ALLOWLIST = (
    "config/outages.toml",
    "config/plants.toml",
    "data/forecasts/D+1_",
    "data/forecasts/plants/D+1_",
    "data/forecasts/night/D+1_",
    "data/ons_forecast/",
    "data/operational/ons_hourly.parquet",
    "data/operational/pld_",
    "docs/dataset/",
    "scripts/dataset_export.py",
)
RAW_CURTAILMENT = "ons_curtailment/RESTRICAO_COFF_{stem}_{y}_{m:02d}.csv"
RAW_CAPACITY = "ons_programacao/CAPACIDADE_GERACAO.csv"
TECH_STEM = {"eol": "EOLICA", "sol": "FOTOVOLTAICA"}  # the service's tech codes
FIRST_MONTH = {"eol": "2021-10", "sol": "2024-04"}  # ONS publication start
CAPACITY_TYPES = {"EOLIELÉTRICA": "eol", "FOTOVOLTAICA": "sol"}
SUBMARKETS = ("n", "ne", "s", "se")
CURTAILMENT_FLOATS = (
    "val_geracao",
    "val_geracaolimitada",
    "val_disponibilidade",
    "val_geracaoreferencia",
    "val_geracaoreferenciafinal",
    "val_geracaonaorealizadaapurada",
)
CURTAILMENT_MINUTES = (  # INTEIRO, nullable, in the ONS dictionary v1.5
    "num_minutos_rel",
    "num_minutos_cnf",
    "num_minutos_ene",
    "num_minutos_restricao",
)
STATIC_DOCS = ("README.md", "DATASHEET.md", "ATTRIBUTION.md")
DICTIONARY_FIELDS = (
    "table",
    "column",
    "dtype",
    "nullable",
    "unit",
    "timezone",
    "description",
    "source",
    "source_column",
)


class ExportError(RuntimeError):
    """The export cannot be made honestly: stop, say why."""


# ----------------------------------------------------------------------------- inputs
class GitSource:
    """Repository files at one commit, through ``git show`` only."""

    def __init__(self, commit: str, repo: Path = Path()) -> None:
        self.repo = repo
        self.commit = (
            self._git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
        )
        self.read: dict[str, str] = {}  # path -> sha256, for provenance

    def _git(self, *args: str) -> bytes:
        r = subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True)
        if r.returncode:
            raise ExportError(f"git {' '.join(args)}: {r.stderr.decode().strip()}")
        return r.stdout

    def _allowed(self, path: str) -> None:
        if not path.startswith(ALLOWLIST):
            raise ExportError(f"{path} is outside the export ALLOWLIST")

    def blob(self, path: str) -> bytes:
        self._allowed(path)
        data = self._git("show", f"{self.commit}:{path}")
        self.read[path] = hashlib.sha256(data).hexdigest()
        return data

    def versions(self, path: str) -> list[tuple[str, bytes]]:
        """Every committed version of ``path`` reachable from the commit (newest
        first); commits that deleted it are skipped."""
        self._allowed(path)
        commits = self._git("rev-list", self.commit, "--", path).decode().split()
        out = []
        for c in commits:
            r = subprocess.run(
                ["git", "-C", str(self.repo), "show", f"{c}:{path}"],
                capture_output=True,
            )
            if r.returncode == 0:
                out.append((c, r.stdout))
        return out

    def list(self, prefix: str) -> list[str]:
        """Files in ``prefix``'s directory whose path starts with ``prefix``."""
        self._allowed(prefix)
        folder = prefix.rsplit("/", 1)[0] + "/"
        names = (
            self._git("ls-tree", "--full-tree", "--name-only", self.commit, folder)
            .decode()
            .split()
        )
        return sorted(n for n in names if n.startswith(prefix))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def outages_gate(versions: list[tuple[str, bytes]]) -> None:
    """Refuse when ANY committed version of the outage schedule (edited by the plant
    team) up to the commit has an entry: a [[parada]] added and later removed is still
    encoded in the plant logs written while it was there."""
    for commit, text in versions:
        entries = tomllib.loads(text.decode("utf-8")).get("parada", [])
        if entries:
            raise ExportError(
                f"config/outages.toml at {commit[:12]} has {len(entries)} [[parada]] "
                "entr(y/ies): the plant logs would encode a private outage schedule; "
                "export refused"
            )


def served_plants(toml_text: str) -> tuple[frozenset[str], dict[str, frozenset[str]]]:
    """The plants the service forecasts (config/plants.toml): their ids and their ONS
    keys (id_ons, nom_usina, ceg)."""
    plants = tomllib.loads(toml_text).get("plant", [])
    if not plants:
        raise ExportError("config/plants.toml has no [[plant]]")
    return frozenset(p["id"] for p in plants), {
        col: frozenset(v for p in plants for v in p.get(key, []))
        for col, key in (
            ("id_ons", "ons_ids"),
            ("nom_usina", "ons_names"),
            ("ceg", "cegs"),
        )
    }


# ----------------------------------------------------------------------------- tables
def ons_curtailment_month(
    path: Path, tech: str, keep: dict[str, frozenset[str]] | None = None
) -> pd.DataFrame:
    """NE rows of one ONS monthly constrained-off CSV, as published: the ONS columns
    and names kept, blanks kept as nulls (blank GNRa = no limitation, ONS dictionary),
    no clipping; ``din_instante`` parsed into ``timestamp`` (UTC-3). ``keep`` (decision
    D6 = served) keeps only the rows whose id_ons, nom_usina or ceg is listed."""
    raw = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, na_values=[""])
    if "din_instante" not in raw or "id_subsistema" not in raw:
        raise ExportError(f"{path}: not an ONS constrained-off file")
    for col in raw.columns:
        raw[col] = raw[col].str.strip()
    raw = raw[raw["id_subsistema"] == "NE"].copy()
    if keep is not None:
        hit = pd.Series(False, index=raw.index)
        for col, values in keep.items():
            hit |= raw[col].isin(values)
        raw = raw[hit].copy()
    raw.insert(0, "tech", tech)
    raw.insert(
        1,
        "timestamp",
        pd.to_datetime(raw.pop("din_instante"), format="ISO8601")
        .dt.as_unit("us")  # fixed unit: an empty month would infer seconds
        .dt.tz_localize(FORTALEZA),
    )
    for col in CURTAILMENT_FLOATS:
        raw[col] = pd.to_numeric(raw[col], errors="raise").astype("float64")
    for col in CURTAILMENT_MINUTES:
        raw[col] = pd.to_numeric(raw[col], errors="raise").astype("Int64")
    return raw.sort_values(
        ["timestamp", "nom_usina", "id_ons"], kind="stable"
    ).reset_index(drop=True)


def ons_capacity(path: Path) -> pd.DataFrame:
    """NE wind and solar rows of the ONS capacity table (CAPACIDADE_GERACAO)."""
    raw = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, na_values=[""])
    for col in raw.columns:
        raw[col] = raw[col].str.strip()
    raw = raw[
        (raw["id_subsistema"] == "NE") & raw["nom_tipousina"].isin(CAPACITY_TYPES)
    ].copy()
    raw.insert(0, "tech", raw["nom_tipousina"].map(CAPACITY_TYPES))
    raw["val_potenciaefetiva"] = pd.to_numeric(raw["val_potenciaefetiva"]).astype(
        "float64"
    )
    return raw.sort_values(
        ["tech", "nom_usina", "cod_equipamento"], kind="stable"
    ).reset_index(drop=True)


def read_parquet_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(data))


def d1_logs(src: GitSource, prefix: str) -> pd.DataFrame:
    """Every locked D+1 log under ``prefix``, concatenated as written by the service
    (columns added later in the service's life are null in the older logs)."""
    paths = src.list(prefix)
    if not paths:
        raise ExportError(f"no locked logs under {prefix} at {src.commit[:12]}")
    frame = pd.concat(
        [read_parquet_bytes(src.blob(p)) for p in paths], ignore_index=True
    )
    keys = [
        c
        for c in ("series", "issue_date", "tech", "plant_id", "target_time")
        if c in frame
    ]
    return frame.sort_values(keys, kind="stable").reset_index(drop=True)


def issue_summary(frame: pd.DataFrame) -> dict:
    """Coverage facts of one locked-log table, computed for provenance.json: the issue
    days, the days missing between the first and the last, the rows written at or after
    their own target hour, and the issue days with any climatology (last-resort) row."""
    days = pd.DatetimeIndex(frame["issue_date"]).normalize()
    present = days.unique().sort_values()
    full = pd.date_range(present[0], present[-1], freq="D")
    out = {
        "issue_days": len(present),
        "first": f"{present[0]:%Y-%m-%d}",
        "last": f"{present[-1]:%Y-%m-%d}",
        "missing_days": [f"{d:%Y-%m-%d}" for d in full.difference(present)],
        "rows_issued_at_or_after_target": int(
            (frame["issued_at"] >= frame["target_time"]).sum()
        ),
    }
    if "served_by" in frame:
        clim = days[(frame["served_by"] == "climatology").to_numpy()].unique()
        out["climatology_issue_days"] = [f"{d:%Y-%m-%d}" for d in clim.sort_values()]
    return out


def ons_forecast_day(data: bytes) -> pd.DataFrame:
    """One archived ONS live copy (scripts/archive_ons_forecast.py format) in long form:
    one row per dispatch point x patamar, with the copy's provenance."""
    lines = lzma.decompress(data).decode("utf-8").splitlines(keepends=True)
    head = [ln for ln in lines if ln.startswith("# ")]
    meta = dict(ln[2:].rstrip("\n").split(": ", 1) for ln in head)
    wide = pd.read_csv(
        io.StringIO("".join(lines[len(head) :])),
        sep=";",
        dtype={"cod_usinapdp": str, "nom_usinapdp": str},
    )
    ids = ["cod_usinapdp", "nom_usinapdp"]
    parts = []
    for pre, name in (("prev_", "val_previsao"), ("prog_", "val_programado")):
        part = wide.melt(
            id_vars=ids,
            value_vars=[c for c in wide.columns if c.startswith(pre)],
            var_name="num_patamar",
            value_name=name,
        )
        part["num_patamar"] = part["num_patamar"].str[len(pre) :].astype("int64")
        part[name] = part[name].astype("float64")
        parts.append(part)
    out = parts[0].merge(
        parts[1], on=[*ids, "num_patamar"], how="outer", validate="one_to_one"
    )
    for key in ("source", "last_modified", "etag", "sha256", "fetched_utc"):
        out[f"copy_{key}"] = meta.get(key)
    return out


def ons_forecast_live(src: GitSource) -> pd.DataFrame:
    parts = []
    for path in src.list("data/ons_forecast/"):
        if not path.endswith(".csv.xz"):
            continue
        day = ons_forecast_day(src.blob(path))
        day.insert(0, "dat_programacao", path.rsplit("/", 1)[1].removesuffix(".csv.xz"))
        parts.append(day)
    if not parts:
        raise ExportError("no ONS live forecast copies at the commit")
    frame = pd.concat(parts, ignore_index=True)
    return frame.sort_values(
        ["dat_programacao", "cod_usinapdp", "num_patamar"], kind="stable"
    ).reset_index(drop=True)


def since(
    frame: pd.DataFrame, start: pd.Period, col: str = "timestamp"
) -> pd.DataFrame:
    """Rows from the first instant of ``start`` (UTC-3) on."""
    lo = start.start_time.tz_localize(FORTALEZA)
    return frame[frame[col] >= lo].reset_index(drop=True)


def realized_coverage(
    d1_ne: pd.DataFrame,
    ne_hourly: pd.DataFrame,
    d1_plants: pd.DataFrame,
    start: pd.Period,
    end: pd.Period,
) -> dict:
    """How many forecast target hours have a realized value in the deposit: NE rows
    against ``ne_hourly``; plant rows inside T1's period (the plants' realized values
    are T1's half hours)."""
    hourly = ne_hourly.drop_duplicates("timestamp").set_index("timestamp")
    with_value = 0
    for tech in ("eol", "sol"):
        target = pd.DatetimeIndex(d1_ne.loc[d1_ne["tech"] == tech, "target_time"])
        with_value += int(hourly[f"ne_{tech}"].reindex(target).notna().sum())
    lo = start.start_time.tz_localize(FORTALEZA)
    hi = (end + 1).start_time.tz_localize(FORTALEZA)
    inside = d1_plants["target_time"].between(lo, hi, inclusive="left")
    return {
        "d1_ne": {"target_hours": len(d1_ne), "with_ne_hourly_value": with_value},
        "d1_plants": {
            "target_hours": len(d1_plants),
            "inside_t1_period": int(inside.sum()),
        },
    }


def ons_copy_timing(live: pd.DataFrame) -> dict:
    """Per archived ONS day: was the copy's Last-Modified, and its download, before
    00:00 (UTC-3) of the programming day?"""
    days = live.drop_duplicates("dat_programacao")
    day0 = pd.to_datetime(days["dat_programacao"]).dt.tz_localize(FORTALEZA)
    modified = days["copy_last_modified"].map(parsedate_to_datetime)
    fetched = days["copy_fetched_utc"].map(pd.Timestamp)
    return {
        "days": len(days),
        "last_modified_before_programming_day": int(
            sum(m < d for m, d in zip(modified, day0, strict=True))
        ),
        "fetched_before_programming_day": int(
            sum(f < d for f, d in zip(fetched, day0, strict=True))
        ),
    }


def software() -> dict[str, str]:
    """The versions the output bytes can depend on."""
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "numpy": np.__version__,
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
    }


# ----------------------------------------------------------------------------- writers
def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Fixed writer settings: the same frame gives the same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(
        table, path, compression="zstd", compression_level=9, row_group_size=1 << 20
    )


def write_csv_gz(frame: pd.DataFrame, path: Path) -> None:
    """UTF-8, comma, ISO-8601 with offset, gzip with mtime 0 (no clock in the bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.DatetimeTZDtype):
            out[col] = out[col].map(lambda t: t.isoformat() if pd.notna(t) else "")
    text = out.to_csv(index=False, lineterminator="\n")  # floats as repr: exact
    with (
        path.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz,
    ):
        gz.write(text.encode("utf-8"))


def dictionary_rows(
    src: GitSource, tables: dict[str, pd.DataFrame]
) -> list[dict[str, str]]:
    """docs/dataset/dictionary.csv checked against the exported columns, in table and
    column order, with each column's dtype filled in. A column with no row, or a row
    with no column, stops the export before anything is written."""
    text = src.blob("docs/dataset/dictionary.csv").decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    have = {(r["table"], r["column"]) for r in rows}
    need = {(t, c) for t, f in tables.items() for c in f.columns}
    if need - have:
        raise ExportError(f"columns without a dictionary row: {sorted(need - have)}")
    if have - need:
        raise ExportError(f"dictionary rows for absent columns: {sorted(have - need)}")
    if len(rows) != len(have):
        raise ExportError("docs/dataset/dictionary.csv has a duplicated row")
    for r in rows:
        r["dtype"] = str(tables[r["table"]][r["column"]].dtype)
    order = list(tables)
    return sorted(
        rows,
        key=lambda r: (
            order.index(r["table"]),
            list(tables[r["table"]].columns).index(r["column"]),
        ),
    )


# ----------------------------------------------------------------------------- export
def months(tech: str, start: pd.Period, end: pd.Period) -> list[pd.Period]:
    first = max(start, pd.Period(FIRST_MONTH[tech], "M"))
    return list(pd.period_range(first, end, freq="M"))


def export(
    src: GitSource,
    raw: Path,
    out: Path,
    start: pd.Period,
    end: pd.Period,
    version: str,
    plants: str = "all",
    dry_run: bool = False,
    log: Callable[[str], None] = print,
    licence: str = LICENCE,
) -> dict:
    exporter = src.blob("scripts/dataset_export.py")
    # decision D1: the title is README.md's heading, so the deposit carries one title
    heading = src.blob("docs/dataset/README.md").decode("utf-8").partition("\n")[0]
    if not heading.startswith("# "):
        raise ExportError("docs/dataset/README.md must start with '# <title>'")
    if hashlib.sha256(exporter).hexdigest() != sha256_file(Path(__file__)):
        raise ExportError(
            "the running exporter differs from scripts/dataset_export.py at the commit"
        )
    outages_gate(src.versions("config/outages.toml"))
    if plants not in ("all", "served"):
        raise ExportError(f"--plants {plants!r}: expected 'all' or 'served'")
    plant_ids, plant_keys = served_plants(
        src.blob("config/plants.toml").decode("utf-8")
    )
    keep = plant_keys if plants == "served" else None
    # (output stem, raw path, tech, raw path relative to --raw)
    t1: list[tuple[Path, Path, str, str]] = []
    for tech, stem in TECH_STEM.items():
        for m in months(tech, start, end):
            raw_rel = RAW_CURTAILMENT.format(stem=stem, y=m.year, m=m.month)
            if not (raw / raw_rel).is_file():
                raise ExportError(
                    f"missing raw input {raw / raw_rel} (no network fallback)"
                )
            name = f"ons_plant_curtailment_{tech}_{m}"
            t1.append(
                (
                    Path(f"ons_plant_curtailment/{tech}/{name}"),
                    raw / raw_rel,
                    tech,
                    raw_rel,
                )
            )
    if not t1:
        raise ExportError("empty period")
    cap = raw / RAW_CAPACITY
    if not cap.is_file():
        raise ExportError(f"missing raw input {cap} (no network fallback)")
    raw_inputs = {RAW_CAPACITY: sha256_file(cap)}
    pld = pd.concat(
        [
            read_parquet_bytes(src.blob(f"data/operational/pld_{s}.parquet")).assign(
                submarket=s.upper()
            )
            for s in SUBMARKETS
        ],
        ignore_index=True,
    )
    # decision D6: forecasts only for the plants the service issues at the commit
    d1_plants = d1_logs(src, "data/forecasts/plants/D+1_")
    dropped = int((~d1_plants["plant_id"].isin(plant_ids)).sum())
    d1_night = d1_logs(src, "data/forecasts/night/D+1_")
    night_keep = d1_night["plant_id"].isna() | d1_night["plant_id"].isin(plant_ids)
    small = {
        # T3 and T8 are repository files: from --start to their last hour at the
        # commit, so they cover the target hours of the forecasts (T1's --end is the
        # last closed month of the local raw cache, not of these)
        "ne_hourly": since(
            read_parquet_bytes(src.blob("data/operational/ons_hourly.parquet")), start
        ),
        "d1_ne": d1_logs(src, "data/forecasts/D+1_"),
        "d1_plants": d1_plants[d1_plants["plant_id"].isin(plant_ids)].reset_index(
            drop=True
        ),
        "d1_night": d1_night[night_keep].reset_index(drop=True),
        "ons_d1_forecast_live": ons_forecast_live(src),
        "ons_capacity": ons_capacity(cap),
        "pld": since(
            pld.sort_values(["submarket", "timestamp"], kind="stable").reset_index(
                drop=True
            ),
            start,
        ),
    }
    first = ons_curtailment_month(t1[0][1], t1[0][2], keep)
    tables = {"ons_plant_curtailment": first.head(0), **small}
    dictionary = dictionary_rows(src, tables)  # fails before anything is written
    if not dry_run and out.exists():
        raise ExportError(f"{out} exists")
    part = out.with_name(f".{out.name}.partial")  # renamed to ``out`` only when done
    if not dry_run:
        part.mkdir(parents=True, exist_ok=False)
    rows: dict[str, int] = {}
    nulls: set[tuple[str, str]] = set()

    def emit(table: str, rel: Path, frame: pd.DataFrame) -> None:
        rows[rel.as_posix()] = len(frame)
        nulls.update((table, c) for c in frame.columns[frame.isna().any()])
        if not dry_run:
            write_parquet(frame, part / "parquet" / rel.with_suffix(".parquet"))
            write_csv_gz(frame, part / "csv" / rel.with_suffix(".csv.gz"))

    try:
        for i, (rel, path, tech, rawrel) in enumerate(t1):  # one month in memory
            frame = first if i == 0 else ons_curtailment_month(path, tech, keep)
            if not frame.dtypes.equals(first.dtypes):
                raise ExportError(
                    f"{path}: ONS constrained-off columns or dtypes changed"
                )
            raw_inputs[rawrel] = sha256_file(path)
            emit("ons_plant_curtailment", rel, frame)
            log(f"T1 {rel.name}: {len(frame):,} NE rows")
        for name, frame in small.items():
            emit(name, Path(f"{name}/{name}"), frame)
            log(f"{name}: {len(frame):,} rows")
    except BaseException:
        if not dry_run:  # a dry run made no folder: never remove one it did not make
            shutil.rmtree(part, ignore_errors=True)  # never leave a half export behind
        raise
    if dry_run:
        log(
            f"dry run: {len(rows)} files per format, {sum(rows.values()):,} rows, "
            "nothing written"
        )
        return {"rows": rows}

    for r in dictionary:
        r["nullable"] = "yes" if (r["table"], r["column"]) in nulls else "no"
    with (part / "dictionary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DICTIONARY_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(dictionary)
    for name in STATIC_DOCS:
        (part / name).write_bytes(src.blob(f"docs/dataset/{name}"))
    (part / "dataset_export.py").write_bytes(exporter)  # the repository is private
    provenance = {
        "title": heading[2:],
        "version": version,
        "licence": licence,
        "repo_commit": src.commit,
        "exporter_sha256": hashlib.sha256(exporter).hexdigest(),
        "period": {"start": str(start), "end": str(end)},
        "plants": plants,
        "timezone": FORTALEZA,
        "software": software(),
        "repo_inputs_sha256": dict(sorted(src.read.items())),
        "raw_inputs_sha256": dict(sorted(raw_inputs.items())),
        "rows": dict(sorted(rows.items())),
        "d1_plants_rows_dropped_not_in_plants_toml": dropped,
        "locked_logs": {
            n: issue_summary(small[n]) for n in ("d1_ne", "d1_plants", "d1_night")
        },
        "realized_coverage": realized_coverage(
            small["d1_ne"], small["ne_hourly"], small["d1_plants"], start, end
        ),
        "ons_copies": ons_copy_timing(small["ons_d1_forecast_live"]),
    }
    (part / "provenance.json").write_text(
        json.dumps(provenance, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest = [
        f"{sha256_file(p)}  {p.relative_to(part).as_posix()}"
        for p in sorted(part.rglob("*"))
        if p.is_file() and p.name != "MANIFEST.sha256"
    ]
    (part / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    part.rename(out)
    log(f"wrote {len(manifest)} files to {out}")
    return provenance


def check(src: GitSource, raw: Path, previous: Path) -> list[str]:
    """Rebuild ``previous``'s export from its provenance into a temp dir; return the
    MANIFEST lines that differ (empty = byte-identical), after a line per software
    version that differs from the one that made ``previous`` (bytes can follow it)."""
    prov = json.loads((previous / "provenance.json").read_text(encoding="utf-8"))
    if prov["repo_commit"] != src.commit:
        raise ExportError(f"{previous} was made at {prov['repo_commit'][:12]}")
    now = software()
    notes = [
        f"software {k}: {prov['software'].get(k)} then, {v} now"
        for k, v in now.items()
        if prov["software"].get(k) != v
    ]
    with tempfile.TemporaryDirectory() as tmp:
        export(
            src,
            raw,
            Path(tmp) / "x",
            pd.Period(prov["period"]["start"], "M"),
            pd.Period(prov["period"]["end"], "M"),
            prov["version"],
            prov["plants"],
            log=lambda s: None,
            licence=prov["licence"],
        )
        new = (Path(tmp) / "x" / "MANIFEST.sha256").read_text().splitlines()
    old = (previous / "MANIFEST.sha256").read_text().splitlines()
    diff = sorted(set(old) ^ set(new))
    return notes + diff if diff else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--commit", required=True)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--start", default="2024-01")
    ap.add_argument("--end")
    ap.add_argument("--version", default="v0-dev")
    ap.add_argument("--plants", choices=("all", "served"), default="all")
    ap.add_argument("--licence", default=LICENCE, help="decision D4 (the default)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--check", type=Path, help="rebuild this export and compare its MANIFEST"
    )
    a = ap.parse_args(argv)
    try:
        src = GitSource(a.commit)
        if a.check:
            diff = check(src, a.raw, a.check)
            print("check: identical" if not diff else "check: DIFFERENT")
            for line in diff:
                print(f"  {line}")
            return 1 if diff else 0
        if not a.end or (not a.out and not a.dry_run):
            ap.error("--end and --out (or --dry-run) are required")
        export(
            src,
            a.raw,
            a.out or Path("dry-run"),  # a dry run only names the folder it never writes
            pd.Period(a.start, "M"),
            pd.Period(a.end, "M"),
            a.version,
            a.plants,
            a.dry_run,
            licence=a.licence,
        )
    except ExportError as e:
        print(f"export refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
