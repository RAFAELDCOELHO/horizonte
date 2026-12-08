"""ONS (Operador Nacional do Sistema Elétrico) open-data client.

Parses ONS generation CSVs (``;``-separated), keeps the Nordeste subsystem,
validates per-type subsystem totals against ANEEL installed capacity, and
averages sub-hourly records to hourly MW (today's files are already hourly).
``din_instante`` is published in Brasília time, which is a fixed UTC-3 (no DST) —
the same offset used everywhere else.

The real ``geracao-usina-2`` plant-level CSV has 12 columns and publishes
``nom_tipousina`` as full Portuguese names (``FOTOVOLTAICA``, ``EOLIELÉTRICA``,
…); :func:`normalize_tipousina` maps them onto the short canonical codes the rest
of the pipeline (filter, capacity reference, ``ne_{type}`` location ids) speaks.
Yearly files run into hundreds of MB, so :func:`download_ons_csv` streams to disk
and :func:`read_ons_csv_path` reads only the needed columns.

TODO(Phase 4b): replace ``ckan_resource_urls`` discovery with a direct SIGEL API
fetch for the ANEEL capacity reference instead of the committed JSON snapshot.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from data.config import Settings
from data.contracts import FORTALEZA_TZ, CanonicalRecord
from data.exceptions import DataValidationError, SourceError
from data.io import write_parquet_atomic

logger = logging.getLogger(__name__)

CAPACITY_TOLERANCE = 1.05  # 5% headroom for measurement noise
DEFAULT_GENERATION_TYPES = ("EOL", "SOL")

# Real ONS ``geracao-usina-2`` publishes ``nom_tipousina`` as full Portuguese
# names; the pipeline (filter, capacity ref, ``ne_{type}`` location ids) speaks the
# short canonical codes. Map real names onto codes; unknown / already-canonical
# values pass through unchanged (so the simplified test fixtures still parse).
ONS_TIPOUSINA_TO_CANONICAL: dict[str, str] = {
    "FOTOVOLTAICA": "SOL",
    "EOLIELÉTRICA": "EOL",
    "HIDROELÉTRICA": "UHE",
    "TÉRMICA": "UTE",
}

# ``cod_modalidadeoperacao`` substring marking distributed micro/mini generation
# (MMGD). Excluded by default: the forecasting target is centralized utility-scale
# generation, and MMGD is a separate, behind-the-meter series.
MMGD_MARKER = "MMGD"

# Columns the streaming/file path reads; the rest of the 12-column plant-level CSV
# (usina name, CEG, state, …) is irrelevant to the subsystem target.
ONS_USECOLS: tuple[str, ...] = (
    "din_instante",
    "id_subsistema",
    "cod_modalidadeoperacao",
    "nom_tipousina",
    "val_geracao",
)

# Filename stem of the ``geracao-usina-2`` resources (``..._2019.csv`` yearly
# through 2021; ``..._2022_01.csv`` monthly from 2022).
ONS_USINA_STEM = "GERACAO_USINA-2"


class _RetryableStatusError(Exception):
    """Internal marker for HTTP statuses worth retrying (429 / 5xx)."""


def normalize_tipousina(name: str) -> str:
    """Map a real ONS ``nom_tipousina`` onto its short canonical code."""
    return ONS_TIPOUSINA_TO_CANONICAL.get(name, name)


def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps and canonicalize ``nom_tipousina`` on a parsed frame."""
    frame["din_instante"] = pd.to_datetime(frame["din_instante"])
    frame["nom_tipousina"] = frame["nom_tipousina"].map(normalize_tipousina)
    return frame


def parse_ons_csv(text: str) -> pd.DataFrame:
    """Parse a raw ONS generation CSV into a DataFrame with canonical types."""
    frame = pd.read_csv(StringIO(text), sep=";")
    return _normalize_frame(frame)


def read_ons_csv_path(path: Path | str) -> pd.DataFrame:
    """Read an ONS CSV from disk, keeping only the columns the target needs.

    Memory-conscious counterpart to :func:`parse_ons_csv` for the large
    plant-level yearly files (hundreds of MB): ``usecols`` keeps peak RAM low.
    """
    frame = pd.read_csv(
        path,
        sep=";",
        usecols=lambda column: column in ONS_USECOLS,
    )
    return _normalize_frame(frame)


def drop_mmgd(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop distributed-generation (MMGD) rows; no-op if the column is absent."""
    if "cod_modalidadeoperacao" not in frame.columns:
        return frame
    modalidade = frame["cod_modalidadeoperacao"].astype(str)
    return frame[~modalidade.str.contains(MMGD_MARKER, na=False)]


def ne_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """All rows for the Nordeste subsystem (every generation type)."""
    return frame[frame["id_subsistema"] == "NE"]


def filter_ne_generation(
    frame: pd.DataFrame, types: tuple[str, ...] = DEFAULT_GENERATION_TYPES
) -> pd.DataFrame:
    """NE rows for the requested generation types only."""
    rows = ne_rows(frame)
    return rows[rows["nom_tipousina"].isin(types)]


def validate_against_capacity(
    frame: pd.DataFrame,
    capacity_ref: dict[str, Any],
    *,
    subsystem: str = "NE",
    tolerance: float = CAPACITY_TOLERANCE,
) -> None:
    """Raise if any per-instant subsystem total exceeds ANEEL capacity.

    For each ``din_instante`` and ``nom_tipousina`` the per-plant values are
    summed; the total must not exceed ``capacity * tolerance``. A subsystem with
    no reference at all raises (the check would otherwise be off without a sign);
    unknown types inside a known subsystem are warned about and skipped so new
    technologies do not fail ingestion.
    """
    if subsystem not in capacity_ref:
        raise DataValidationError(
            f"no ANEEL capacity reference for subsystem {subsystem!r} "
            f"(have {sorted(capacity_ref)}); refusing to skip ONS validation"
        )
    reference = capacity_ref[subsystem]
    totals = frame.groupby(["din_instante", "nom_tipousina"], as_index=False)[
        "val_geracao"
    ].sum()

    warned: set[str] = set()
    for row in totals.itertuples(index=False):
        capacity = reference.get(row.nom_tipousina)
        if capacity is None:
            if row.nom_tipousina not in warned:
                logger.warning(
                    "no ANEEL capacity reference for %s/%s; skipping validation",
                    subsystem,
                    row.nom_tipousina,
                )
                warned.add(row.nom_tipousina)
            continue
        if row.val_geracao > capacity * tolerance:
            raise DataValidationError(
                f"{subsystem}/{row.nom_tipousina}: {row.val_geracao} MW at "
                f"{row.din_instante} exceeds ANEEL capacity {capacity} MW "
                f"(x{tolerance})"
            )


def to_hourly_generation(frame: pd.DataFrame) -> pd.DataFrame:
    """Hourly MW per generation type: plants summed per instant, instants averaged.

    MW is a rate, so a sub-hourly file must average within the hour, not add up
    (adding two half-hours would double it). Today's files are hourly, where this
    is the plain per-instant total.
    """
    per_instant = frame.groupby(["din_instante", "nom_tipousina"], as_index=False)[
        "val_geracao"
    ].sum()
    return per_instant.groupby(
        [pd.Grouper(key="din_instante", freq="1h"), "nom_tipousina"],
        as_index=False,
    )["val_geracao"].mean()


def build_ons_records(hourly: pd.DataFrame) -> list[CanonicalRecord]:
    """Build canonical records from hourly per-type generation totals."""
    records: list[CanonicalRecord] = []
    for row in hourly.itertuples(index=False):
        timestamp = row.din_instante.to_pydatetime().replace(tzinfo=FORTALEZA_TZ)
        records.append(
            CanonicalRecord(
                location_id=f"ne_{row.nom_tipousina.lower()}",
                timestamp=timestamp,
                source="ons",
                generation_mw=float(row.val_geracao),
            )
        )
    return records


def ingest_ons_frame(
    frame: pd.DataFrame,
    capacity_ref: dict[str, Any],
    *,
    types: tuple[str, ...] = DEFAULT_GENERATION_TYPES,
    exclude_mmgd: bool = True,
) -> list[CanonicalRecord]:
    """Shared ONS pipeline: (drop MMGD) -> filter -> validate -> hourly -> records.

    Capacity validation is scoped to the requested ``types`` (the modelled
    targets) so a stale reference for an unmodelled technology (hydro, thermal)
    can never abort ingestion. Hourly totals are clipped at 0 (generation is
    non-negative by domain rule) before hitting the ``ge=0`` record contract.
    """
    if exclude_mmgd:
        frame = drop_mmgd(frame)
    generation = filter_ne_generation(frame, types=types)
    validate_against_capacity(generation, capacity_ref)
    hourly = to_hourly_generation(generation)
    hourly["val_geracao"] = hourly["val_geracao"].clip(lower=0.0)
    return build_ons_records(hourly)


def ingest_ons_csv(
    text: str,
    capacity_ref: dict[str, Any],
    *,
    types: tuple[str, ...] = DEFAULT_GENERATION_TYPES,
    exclude_mmgd: bool = True,
) -> list[CanonicalRecord]:
    """Full ONS pipeline from raw CSV text (small payloads / tests)."""
    return ingest_ons_frame(
        parse_ons_csv(text), capacity_ref, types=types, exclude_mmgd=exclude_mmgd
    )


def ingest_ons_path(
    path: Path | str,
    capacity_ref: dict[str, Any],
    *,
    types: tuple[str, ...] = DEFAULT_GENERATION_TYPES,
    exclude_mmgd: bool = True,
) -> list[CanonicalRecord]:
    """Full ONS pipeline from a CSV on disk (memory-conscious; large files)."""
    return ingest_ons_frame(
        read_ons_csv_path(path), capacity_ref, types=types, exclude_mmgd=exclude_mmgd
    )


def load_capacity_reference(
    path: Path | str | None = None, *, settings: Settings | None = None
) -> dict[str, Any]:
    """Load the committed ANEEL capacity reference JSON."""
    if path is None:
        settings = settings or Settings()
        path = settings.data_root / "reference" / "aneel_ne_capacity.json"
    data: dict[str, Any] = json.loads(Path(path).read_text())
    return data


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, max=30),
    retry=retry_if_exception_type((httpx.TransportError, _RetryableStatusError)),
)
def _get(
    client: httpx.Client, url: str, params: dict[str, Any] | None = None
) -> httpx.Response:
    response = client.get(url, params=params)
    if response.status_code == 429 or response.status_code >= 500:
        raise _RetryableStatusError(f"retryable status {response.status_code}")
    response.raise_for_status()
    return response


def _with_client(
    client: httpx.Client | None, work: Any, *, timeout: float = 60.0
) -> Any:
    owns_client = client is None
    client = client or httpx.Client(timeout=timeout)
    try:
        return work(client)
    except (httpx.HTTPError, _RetryableStatusError) as exc:
        raise SourceError(f"ONS request failed: {exc}") from exc
    finally:
        if owns_client:
            client.close()


def ckan_resource_urls(
    dataset: str,
    *,
    client: httpx.Client | None = None,
    settings: Settings | None = None,
) -> list[str]:
    """Return CSV resource URLs for an ONS CKAN dataset via ``package_show``."""
    settings = settings or Settings()
    url = f"{settings.ons_base_url}/api/3/action/package_show"

    def work(active: httpx.Client) -> dict[str, Any]:
        payload: dict[str, Any] = _get(active, url, {"id": dataset}).json()
        return payload

    payload = _with_client(client, work)
    try:
        resources = payload["result"]["resources"]
    except (KeyError, TypeError) as exc:
        raise SourceError("unexpected CKAN package_show response shape") from exc
    return [
        resource["url"]
        for resource in resources
        if str(resource.get("format", "")).upper() == "CSV"
    ]


def ons_year_resource_urls(
    urls: Iterable[str], year: int, *, stem: str = ONS_USINA_STEM
) -> list[str]:
    """CSV resource URLs for one calendar ``year`` (yearly or monthly files).

    Matches ``{stem}_{year}.csv`` (yearly, through 2021) and
    ``{stem}_{year}_MM.csv`` (monthly, from 2022). Duplicate entries in the CKAN
    listing are collapsed and the result is sorted (so months come in order).
    """
    prefix = f"{stem}_{year}"
    matched: set[str] = set()
    for url in urls:
        name = url.rsplit("/", 1)[-1]
        if name == f"{prefix}.csv" or name.startswith(f"{prefix}_"):
            matched.add(url)
    return sorted(matched)


def fetch_ons_csv(url: str, *, client: httpx.Client | None = None) -> str:
    """Download a single ONS CSV resource and return its text (small payloads)."""

    def work(active: httpx.Client) -> str:
        return _get(active, url).text

    text: str = _with_client(client, work)
    return text


def download_ons_csv(
    url: str,
    dest: Path | str,
    *,
    client: httpx.Client | None = None,
    chunk_size: int = 1 << 20,
) -> Path:
    """Stream a (large) ONS CSV to ``dest`` on disk; return the written path."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)

    def work(active: httpx.Client) -> Path:
        with active.stream("GET", url) as response:
            if response.status_code == 429 or response.status_code >= 500:
                raise _RetryableStatusError(f"retryable status {response.status_code}")
            response.raise_for_status()
            with target.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size):
                    handle.write(chunk)
        return target

    # Yearly ONS files are hundreds of MB; a chunk read can stall well past the
    # default 60s, so give the streaming download a generous read timeout.
    written: Path = _with_client(client, work, timeout=180.0)
    return written


CVU_DATASET = "cvu-usitermica"


def fetch_cvu(
    usina: str, years: Iterable[int], *, client: httpx.Client | None = None
) -> pd.DataFrame:
    """Weekly CVU (R$/MWh) of one thermal plant from the ONS ``cvu-usitermica`` CSVs.

    Columns ``start``, ``end`` (PMO operating week, naive dates) and ``cvu``; one row
    per week (a later PMO revision of the same week wins). ``usina`` is matched
    case-insensitively against ``nom_usina`` (e.g. ``"PAMPA SUL"``). Years ONS does
    not list are skipped; an empty result means the plant was not found.
    """
    urls = ckan_resource_urls(CVU_DATASET, client=client)
    frames = []
    for year in years:
        name = f"CVU_USINA_TERMICA_{year}.csv"
        url = next((u for u in urls if u.endswith(name)), None)
        if url is None:
            continue
        raw = pd.read_csv(StringIO(fetch_ons_csv(url, client=client)), sep=";")
        raw = raw[raw["nom_usina"].str.upper() == usina.upper()]
        frames.append(raw)
    if not frames:
        return pd.DataFrame(columns=["start", "end", "cvu"])
    raw = pd.concat(frames).sort_values(["dat_iniciosemana", "num_revisao"])
    out = pd.DataFrame(
        {
            "start": pd.to_datetime(raw["dat_iniciosemana"]),
            "end": pd.to_datetime(raw["dat_fimsemana"]),
            "cvu": raw["val_cvu"].astype(float),
        }
    )
    return out.drop_duplicates("start", keep="last").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# ONS "Previsão versus Programado" (eólicas/solares), one CSV per day, 48 patamares
# --------------------------------------------------------------------------- #

PROG_PREV_BASE = (
    "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/programacao_x_previsao"
)
PROG_PREV_FIRST_DAY = date(2024, 10, 1)
# plant id -> ``cod_usinapdp`` (blank-padded in the ONS file) comes from the optional
# ``ons_pdp_code`` of each [[plant]] in config/plants.toml (``ons_pdp_codes``)
PROG_PREV_REFETCH_DAYS = 3  # ONS rewrites recent files; older complete days are kept
FORECAST_CACHE_DIR = Path("data/operational/ons_forecast")


def prog_prev_url(day: date) -> str:
    """URL of the file of ``day`` (published the evening of D-1, ~19 h BRT)."""
    return f"{PROG_PREV_BASE}/PROGRAMACAO_X_PREVISAO_{day:%Y_%m_%d}.csv"


def prog_prev_hourly(text: str, codes: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Plant -> hourly ``prev_mw`` / ``prog_mw`` (BRT hour start) from one daily CSV.

    ``num_patamar`` 1..48 are half hours starting 00:00 BRT (patamar 1 = 00:00-00:30;
    the dictionary does not say it, the alignment is checked against realized
    generation in ``docs/results/ons_compare.md``). The MW of an hour is the mean of
    its two patamares; an hour missing one of them is dropped, not extrapolated.
    """
    raw = pd.read_csv(StringIO(text), sep=";", dtype={"cod_usinapdp": str})
    raw["cod_usinapdp"] = raw["cod_usinapdp"].str.strip()
    out: dict[str, pd.DataFrame] = {}
    for plant, code in codes.items():
        rows = raw[raw["cod_usinapdp"] == code]
        start = pd.to_datetime(rows["dat_programacao"].astype(str), format="%Y%m%d") + (
            pd.to_timedelta((rows["num_patamar"] - 1) * 30, unit="min")
        )
        half = pd.DataFrame(
            {
                "timestamp": start.dt.floor("1h").dt.tz_localize(FORTALEZA_TZ),
                "prev_mw": rows["val_previsao"].astype(float),
                "prog_mw": rows["val_programado"].astype(float),
            }
        )
        grouped = half.groupby("timestamp")
        hourly = grouped[["prev_mw", "prog_mw"]].mean()
        out[plant] = hourly[grouped.size() == 2].reset_index()
    return out


def fetch_prog_prev_day(day: date, *, client: httpx.Client | None = None) -> str | None:
    """CSV text of ``day``, or ``None`` when ONS has not published it (404)."""

    def work(active: httpx.Client) -> str | None:
        try:
            return _get(active, prog_prev_url(day)).text
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise

    text: str | None = _with_client(client, work)
    return text


def _forecast_cache(plant: str, cache_dir: Path) -> Path:
    return cache_dir / f"{plant}.parquet"


def refresh_forecast_cache(
    through: date,
    *,
    codes: dict[str, str],
    first: date = PROG_PREV_FIRST_DAY,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
    refetch_days: int = PROG_PREV_REFETCH_DAYS,
    workers: int = 8,
) -> dict[str, int]:
    """Incremental, idempotent cache ``<cache_dir>/<plant>.parquet`` (hourly BRT).

    Downloads only the days ``first..through`` that are not yet complete (24 hours
    for every plant) plus the last ``refetch_days`` days (ONS revises recent files);
    days ONS has not published (404) are skipped. Rows of a refetched day replace
    the cached ones; any other column in the file (e.g. ``cut_mw``) is preserved.
    The file is rewritten only when its content changes. Returns rows per plant.
    """
    cache_dir = cache_dir or FORECAST_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    old = {
        plant: pd.read_parquet(path)
        if (path := _forecast_cache(plant, cache_dir)).exists()
        else None
        for plant in codes
    }
    done: set[date] | None = None
    for frame in old.values():
        days = (
            set()
            if frame is None
            else {
                d
                for d, n in frame["timestamp"].dt.date.value_counts().items()
                if n >= 24
            }
        )
        done = days if done is None else done & days
    done = done or set()
    refetch = {through - timedelta(days=k) for k in range(refetch_days)}
    todo = [
        d
        for d in (first + timedelta(days=k) for k in range((through - first).days + 1))
        if d not in done or d in refetch
    ]

    def one(day: date) -> dict[str, pd.DataFrame] | None:
        text = fetch_prog_prev_day(day, client=client)
        return None if text is None else prog_prev_hourly(text, codes)

    owns = client is None
    client = client or httpx.Client(timeout=60.0)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, todo))
    finally:
        if owns:
            client.close()
    missing = [d for d, r in zip(todo, results, strict=True) if r is None]
    if missing:
        logger.info(
            "ONS previsao_x_programado: %d days not published (404)", len(missing)
        )
    counts = {}
    for plant in codes:
        parts = [r[plant] for r in results if r is not None and len(r[plant])]
        prev = old[plant]
        if not parts:  # nothing new to merge: leave the file untouched
            counts[plant] = 0 if prev is None else len(prev)
            continue
        new = pd.concat(parts).set_index("timestamp").sort_index()
        merged = (
            new
            if prev is None
            else new.combine_first(prev.set_index("timestamp")).sort_index()
        )
        merged = merged.reset_index()
        if prev is not None:  # keep the file's column order (extra columns last)
            merged = merged[[*prev.columns, *merged.columns.difference(prev.columns)]]
        if (
            prev is None
            or len(merged) != len(prev)
            or not merged.equals(prev[merged.columns])
        ):
            write_parquet_atomic(merged, _forecast_cache(plant, cache_dir))
        counts[plant] = len(merged)
    return counts


def load_forecast_cache(plant: str, cache_dir: Path | None = None) -> pd.DataFrame:
    """Cached hourly ONS forecast of ``plant`` indexed by BRT hour start."""
    path = _forecast_cache(plant, cache_dir or FORECAST_CACHE_DIR)
    return pd.read_parquet(path).set_index("timestamp").sort_index()


__all__ = [
    "CAPACITY_TOLERANCE",
    "DEFAULT_GENERATION_TYPES",
    "ONS_TIPOUSINA_TO_CANONICAL",
    "MMGD_MARKER",
    "ONS_USECOLS",
    "ONS_USINA_STEM",
    "normalize_tipousina",
    "parse_ons_csv",
    "read_ons_csv_path",
    "drop_mmgd",
    "ne_rows",
    "filter_ne_generation",
    "validate_against_capacity",
    "to_hourly_generation",
    "build_ons_records",
    "ingest_ons_frame",
    "ingest_ons_csv",
    "ingest_ons_path",
    "load_capacity_reference",
    "ckan_resource_urls",
    "ons_year_resource_urls",
    "fetch_ons_csv",
    "download_ons_csv",
    "CVU_DATASET",
    "fetch_cvu",
    "PROG_PREV_FIRST_DAY",
    "FORECAST_CACHE_DIR",
    "prog_prev_url",
    "prog_prev_hourly",
    "fetch_prog_prev_day",
    "refresh_forecast_cache",
    "load_forecast_cache",
]
