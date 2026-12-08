"""CCEE hourly PLD (Preço de Liquidação das Diferenças), the four submarkets.

Source: CCEE open data, dataset ``pld_horario``
(https://dadosabertos.ccee.org.br/dataset/pld_horario), one CSV per year,
``;``-separated, one row per (submarket, hour). Columns::

    MES_REFERENCIA;SUBMERCADO;PERIODO_COMERCIALIZACAO;DIA;HORA;PLD_HORA
    202512;NORDESTE;721;31;0;205.25

``MES_REFERENCIA`` is YYYYMM, ``DIA`` the day of that month, ``HORA`` 0-23 (hour
start, Brasília time = UTC-3), ``PLD_HORA`` R$/MWh (decimal point). Submarkets are
NORDESTE / NORTE / SUDESTE / SUL, keyed here by the short codes ``NE`` / ``N`` /
``SE`` / ``S`` (``Plant.submarket``). One cache file per submarket:
``data/operational/pld_<code>.parquet`` -- ``pld_ne.parquet`` keeps the name it had
when only the Nordeste was stored. The current-year file is rewritten by CCEE as
new days are published.

ACCESS (measured 2026-10-13): from the development host both the portal and the
``pda-download.ccee.org.br`` file host answer HTTP 403 ("Acesso bloqueado", Akamai
WAF), so the download cannot run there. The client is written against the URLs the
portal lists; when the WAF blocks it, a CSV downloaded elsewhere is loaded with
:func:`merge_cache` (``plant_ops_report.py --pld-file``). Only the 2025 and 2026
resource URLs were read from the portal (2021-2024 exist, hashes not captured).
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from data.contracts import FORTALEZA_TZ
from data.exceptions import DataValidationError, SourceError
from data.io import write_parquet_atomic
from data.sources.ons import _RetryableStatusError

PLD_DIR = Path("data/operational")
SUBMARKETS: dict[str, str] = {
    "NE": "NORDESTE",
    "SE": "SUDESTE",
    "S": "SUL",
    "N": "NORTE",
}
COLUMNS = ("MES_REFERENCIA", "SUBMERCADO", "DIA", "HORA", "PLD_HORA")
YEAR_URLS: dict[int, str] = {
    2025: "https://pda-download.ccee.org.br/korJMXwpSLGyVlpRMQWduA/content",
    2026: "https://pda-download.ccee.org.br/6A5wq97KTCWv_b" "vs3CqsQQ/content",
}


def cache_path(submarket: str, root: Path = PLD_DIR) -> Path:
    """Cache file of one submarket code (``NE`` -> ``pld_ne.parquet``)."""
    if submarket not in SUBMARKETS:
        raise SourceError(f"unknown submarket {submarket!r}; known: {list(SUBMARKETS)}")
    return Path(root) / f"pld_{submarket.lower()}.parquet"


PLD_CACHE = cache_path("NE")  # the original Nordeste-only name, still the NE cache


class PldRow(BaseModel):
    """Trust-boundary contract for one PLD row (pydantic v2)."""

    model_config = ConfigDict(extra="ignore")

    MES_REFERENCIA: int
    SUBMERCADO: str
    DIA: int
    HORA: int
    PLD_HORA: float

    @field_validator("HORA")
    @classmethod
    def _hour(cls, value: int) -> int:
        if not 0 <= value <= 23:
            raise ValueError(f"HORA {value} outside 0-23")
        return value

    @field_validator("DIA")
    @classmethod
    def _day(cls, value: int) -> int:
        if not 1 <= value <= 31:
            raise ValueError(f"DIA {value} outside 1-31")
        return value


def read_pld_all(path: Path | str) -> dict[str, pd.Series]:
    """Hourly PLD (R$/MWh) of every submarket, indexed by UTC-3 hour start.

    The CSV is untrusted: every row is validated, and a submarket name that is not
    one of the four is a :class:`DataValidationError` rather than silently dropped.
    """
    frame = pd.read_csv(path, sep=";", dtype=str, usecols=lambda c: c in COLUMNS)
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise SourceError(f"{path}: missing columns {sorted(missing)}")
    frame = frame.copy()
    frame["SUBMERCADO"] = frame["SUBMERCADO"].str.strip().str.upper()
    frame["PLD_HORA"] = frame["PLD_HORA"].str.replace(",", ".", regex=False)
    try:
        for rec in frame.to_dict("records"):
            PldRow.model_validate(rec)
    except ValueError as exc:
        raise DataValidationError(f"{path}: {exc}") from exc
    names = {name: code for code, name in SUBMARKETS.items()}
    unknown = sorted(set(frame["SUBMERCADO"]) - set(names))
    if unknown:
        raise DataValidationError(f"{path}: unknown submarkets {unknown}")
    out: dict[str, pd.Series] = {}
    for name, rows in frame.groupby("SUBMERCADO"):
        month = rows["MES_REFERENCIA"].astype(int)
        stamp = pd.to_datetime(
            pd.DataFrame(
                {
                    "year": month // 100,
                    "month": month % 100,
                    "day": rows["DIA"].astype(int),
                }
            )
        ) + pd.to_timedelta(rows["HORA"].astype(int), unit="h")
        series = pd.Series(
            rows["PLD_HORA"].astype(float).to_numpy(),
            index=pd.DatetimeIndex(stamp.to_numpy()).tz_localize(FORTALEZA_TZ),
            name="pld_brl_mwh",
        ).sort_index()
        if series.index.has_duplicates:
            raise DataValidationError(f"{path}: duplicated {name} hours")
        out[names[str(name)]] = series
    return out


def read_pld(path: Path | str, submarket: str = "NE") -> pd.Series:
    """Hourly PLD (R$/MWh) of one submarket (default ``NE``) from one CCEE CSV."""
    if submarket not in SUBMARKETS:
        raise SourceError(f"unknown submarket {submarket!r}; known: {list(SUBMARKETS)}")
    return read_pld_all(path).get(submarket, pd.Series(dtype=float, name="pld_brl_mwh"))


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, max=20),
    retry=retry_if_exception_type((httpx.TransportError, _RetryableStatusError)),
)
def _download(client: httpx.Client, url: str, dest: Path) -> None:
    response = client.get(url)
    if response.status_code == 429 or response.status_code >= 500:
        raise _RetryableStatusError(f"retryable status {response.status_code}")
    response.raise_for_status()
    dest.write_bytes(response.content)


def fetch_year_all(
    year: int, *, client: httpx.Client | None = None, tmp_dir: Path | None = None
) -> dict[str, pd.Series]:
    """Download and parse one year of hourly PLD for the four submarkets."""
    if year not in YEAR_URLS:
        raise SourceError(f"no known CCEE PLD URL for {year}; add it to YEAR_URLS")
    import tempfile

    owns = client is None
    client = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
            dest = Path(tmp) / f"pld_horario_{year}.csv"
            _download(client, YEAR_URLS[year], dest)
            return read_pld_all(dest)
    except (httpx.HTTPError, _RetryableStatusError) as exc:
        raise SourceError(f"CCEE PLD download failed ({year}): {exc}") from exc
    finally:
        if owns:
            client.close()


def fetch_year(
    year: int,
    submarket: str = "NE",
    *,
    client: httpx.Client | None = None,
    tmp_dir: Path | None = None,
) -> pd.Series:
    """Download and parse one year of hourly PLD of one submarket (default NE)."""
    if submarket not in SUBMARKETS:
        raise SourceError(f"unknown submarket {submarket!r}; known: {list(SUBMARKETS)}")
    got = fetch_year_all(year, client=client, tmp_dir=tmp_dir)
    return got.get(submarket, pd.Series(dtype=float, name="pld_brl_mwh"))


def load_pld(cache: Path = PLD_CACHE) -> pd.Series:
    """Cached hourly PLD of one cache file, empty when nothing was ever loaded."""
    if not Path(cache).exists():
        return pd.Series(dtype=float, name="pld_brl_mwh")
    frame = pd.read_parquet(cache)
    return frame.set_index("timestamp")["pld_brl_mwh"].astype(float).sort_index()


def merge_cache(new: pd.Series, cache: Path = PLD_CACHE) -> pd.Series:
    """Merge ``new`` into the cache (newer values win); idempotent. Returns all."""
    merged = pd.concat([load_pld(cache), new.rename("pld_brl_mwh")])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(merged.rename_axis("timestamp").reset_index(), cache)
    return merged


def load_pld_for(submarket: str, root: Path = PLD_DIR) -> pd.Series:
    """Cached hourly PLD of ``submarket`` (``NE`` / ``SE`` / ``S`` / ``N``)."""
    return load_pld(cache_path(submarket, root))


def merge_all(new: dict[str, pd.Series], root: Path = PLD_DIR) -> None:
    """Merge every submarket of ``new`` into its cache file under ``root``."""
    for submarket, series in new.items():
        merge_cache(series, cache_path(submarket, root))
