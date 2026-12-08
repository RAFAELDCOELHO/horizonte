"""ANEEL SIGA (Sistema de Informações de Geração) — Nordeste installed capacity.

Open-data CKAN dataset ``siga-sistema-de-informacoes-de-geracao-da-aneel``. The
resource ``siga-empreendimentos-geracao.csv`` (``;``-separated, UTF-8, CRLF,
decimal comma) is a snapshot with one row per plant. Columns used:

- ``SigUFPrincipal``: state (the 9 NE states)
- ``SigTipoGeracao``: ``UFV`` (utility solar -> ``SOL``) and ``EOL`` (wind)
- ``MdaPotenciaFiscalizadaKw``: power cleared for operation, kW (-> MW)
- ``DatEntradaOperacao``: entry-into-operation date
- ``DatGeracaoConjuntoDados``: snapshot date of the file

Capacity on a day is the cumulative fiscalized power of plants whose entry date
is ``<= day``. Because the file is a snapshot of *current* plants, decommissioned
plants are absent (history is slightly understated); plants without a real date
carry the sentinel ``1900-01-03`` and count from the start of the series. MMGD
(distributed generation) is not in this file, matching the ONS store, which
excludes it.

The aggregate (~1.6k rows, not the 8 MB CSV) is cached as parquet. ``ne_capacity_mw``
refreshes it when older than ``MAX_AGE_DAYS`` and, if the network is down, keeps
using the stale cache with a warning.
"""

from __future__ import annotations

import datetime as dt
import logging
from io import StringIO
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from data.exceptions import SourceError
from data.io import write_parquet_atomic

logger = logging.getLogger(__name__)

SIGA_CSV_URL = (
    "https://dadosabertos.aneel.gov.br/dataset/6d90b77c-c5f5-4d81-bdec-7bc619494bb9"
    "/resource/11ec447d-698d-4ab8-977f-b424d5deee6a/download/"
    "siga-empreendimentos-geracao.csv"
)
SIGA_CACHE = Path("data/operational/aneel_siga_ne.parquet")
MAX_AGE_DAYS = 30  # SIGA moves ~1 GW/quarter; a month-old snapshot is plenty

NE_UFS = frozenset({"MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE", "BA"})
SIGA_TO_TECH = {"UFV": "SOL", "EOL": "EOL"}
TECHS = ("SOL", "EOL")
REQUIRED_COLUMNS = (
    "DatGeracaoConjuntoDados",
    "SigUFPrincipal",
    "SigTipoGeracao",
    "DatEntradaOperacao",
    "MdaPotenciaFiscalizadaKw",
)


class _RetryableStatusError(Exception):
    """HTTP status worth retrying (429 / 5xx)."""


class SigaRow(BaseModel):
    """One NE solar/wind plant row of the SIGA CSV."""

    model_config = ConfigDict(populate_by_name=True)

    uf: str = Field(alias="SigUFPrincipal")
    tipo: str = Field(alias="SigTipoGeracao")
    entrada: dt.date | None = Field(alias="DatEntradaOperacao")
    fiscalizada_kw: float = Field(alias="MdaPotenciaFiscalizadaKw", ge=0)

    @field_validator("fiscalizada_kw", mode="before")
    @classmethod
    def _decimal_comma(cls, value: Any) -> Any:
        return value.replace(",", ".") if isinstance(value, str) else value

    @field_validator("entrada", mode="before")
    @classmethod
    def _empty_date(cls, value: Any) -> Any:
        return None if value is None or value != value or value == "" else value


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, max=30),
    retry=retry_if_exception_type((httpx.TransportError, _RetryableStatusError)),
)
def _get(client: httpx.Client, url: str) -> httpx.Response:
    response = client.get(url, follow_redirects=True)
    if response.status_code == 429 or response.status_code >= 500:
        raise _RetryableStatusError(f"retryable status {response.status_code}")
    response.raise_for_status()
    return response


def fetch_siga_csv(*, client: httpx.Client | None = None) -> str:
    """Download the SIGA plant CSV (~8 MB) and return its text."""
    owns_client = client is None
    client = client or httpx.Client(timeout=120.0)
    try:
        return _get(client, SIGA_CSV_URL).content.decode("utf-8")
    except (httpx.HTTPError, _RetryableStatusError) as exc:
        raise SourceError(f"ANEEL SIGA request failed: {exc}") from exc
    finally:
        if owns_client:
            client.close()


def parse_siga_csv(text: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Return (``entrada``, ``tech``, ``mw``) rows for NE solar/wind + snapshot date.

    Rows with zero fiscalized power (not yet operating) are dropped. Schema drift
    in the relevant rows raises ``pydantic.ValidationError``.
    """
    raw = pd.read_csv(StringIO(text), sep=";", dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise SourceError(f"SIGA CSV missing columns: {missing}")
    if raw.empty:
        raise SourceError("SIGA CSV has a header but no rows")
    snapshot = pd.Timestamp(raw["DatGeracaoConjuntoDados"].iloc[0])
    relevant = raw[
        raw["SigUFPrincipal"].isin(NE_UFS) & raw["SigTipoGeracao"].isin(SIGA_TO_TECH)
    ]
    plants = [SigaRow.model_validate(r) for r in relevant.to_dict("records")]
    out = []
    for plant in plants:
        if plant.fiscalizada_kw <= 0:
            continue
        if plant.entrada is None:
            raise SourceError(f"SIGA plant with power but no entry date ({plant.uf})")
        out.append(
            (
                pd.Timestamp(plant.entrada),
                SIGA_TO_TECH[plant.tipo],
                plant.fiscalizada_kw / 1000.0,
            )
        )
    return pd.DataFrame(out, columns=["entrada", "tech", "mw"]), snapshot


def build_capacity_curve(rows: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Cumulative MW per tech at every date where it changes (step function)."""
    added = rows.pivot_table(
        index="entrada", columns="tech", values="mw", aggfunc="sum", fill_value=0.0
    ).reindex(columns=list(TECHS), fill_value=0.0)
    curve = added.sort_index().cumsum().rename_axis("date").reset_index()
    curve.columns.name = None
    curve["snapshot"] = snapshot
    return curve


def refresh_cache(
    path: Path | str = SIGA_CACHE, *, client: httpx.Client | None = None
) -> pd.DataFrame:
    """Download SIGA, aggregate to the capacity curve and write the parquet cache."""
    rows, snapshot = parse_siga_csv(fetch_siga_csv(client=client))
    curve = build_capacity_curve(rows, snapshot)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(curve, target)
    return curve


def _naive_day(day: Any) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize(None).normalize()  # wall-clock date


def ne_capacity_mw(
    day: Any,
    *,
    path: Path | str = SIGA_CACHE,
    today: Any = None,
    max_age_days: int = MAX_AGE_DAYS,
    client: httpx.Client | None = None,
) -> dict[str, float]:
    """NE installed capacity in operation up to ``day``: ``{"SOL": MW, "EOL": MW}``.

    ``day`` may be a date string, a naive Timestamp or a tz-aware one (its local
    calendar date is used). Days after the snapshot get the latest value.
    """
    target = Path(path)
    now = _naive_day(today if today is not None else pd.Timestamp.now(tz="UTC"))
    curve = None
    if target.exists():
        try:
            curve = pd.read_parquet(target)
        except (OSError, ValueError) as exc:  # truncated / corrupt cache: refetch
            logger.warning("SIGA cache %s is unreadable (%s); refreshing", target, exc)
    if curve is None or (now - curve["snapshot"].iloc[0]).days > max_age_days:
        try:
            curve = refresh_cache(target, client=client)
        # pydantic ValidationError, pandas ParserError / EmptyDataError and bad
        # dates are all ValueErrors: a schema change or an HTML page served with
        # HTTP 200 must not take the daily issue down while a cache exists.
        except (SourceError, ValueError) as exc:
            if curve is None:
                raise
            logger.warning(
                "SIGA cache is stale (snapshot %s) and refresh failed (%s: %s); "
                "using it",
                curve["snapshot"].iloc[0].date(),
                type(exc).__name__,
                str(exc)[:200],
            )
    pos = curve["date"].searchsorted(_naive_day(day), side="right") - 1
    if pos < 0:
        return {tech: 0.0 for tech in TECHS}
    return {tech: round(float(curve[tech].iloc[pos]), 3) for tech in TECHS}
