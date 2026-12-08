"""Per-plant D+1 inputs: the plant config, ONS plant series and a local cache.

The plant list lives in ``config/plants.toml`` (one ``[[plant]]`` block each; see
the header of that file). Everything here is driven by it, so specialising the
pipeline to a new fleet means editing that file only.

ONS ``geracao-usina-2`` has one row per *dispatch unit* per hour. Large wind and
solar parks appear as a "Conjunto" (``cod_modalidadeoperacao`` = ``Conjunto de
Usinas``) whose ``ceg`` is ``-``; only stand-alone plants carry a real CEG. So a
plant is matched by any of ``ons_names`` (``nom_usina``), ``ons_ids``
(``id_ons``) or ``cegs`` -- a list per field because ONS renames conjuntos (e.g.
``... CAMPO LARGO`` -> ``... CAMPO LARGO 230KV``), and the aliases are summed.

Series are hourly MW on a UTC-3 index, clipped at 0 and gated against the
plant's configured capacity (domain rule: validate ONS against installed
capacity). The monthly ONS CSVs are large (~70 MB, all plants), so only the
configured plants are kept, in ``data/operational/plants/<id>.parquet``.
"""

from __future__ import annotations

import logging
import tempfile
import tomllib
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from data.contracts import FORTALEZA_TZ
from data.exceptions import DataValidationError, SourceError
from data.io import write_parquet_atomic
from data.locations import BRAZIL_BBOX, NE_LOCATIONS, Location
from data.names import name_parts  # noqa: F401  (re-exported for callers)
from data.operational import merge_hourly
from data.sources.ons import (
    CAPACITY_TOLERANCE,
    ONS_USINA_STEM,
    ckan_resource_urls,
    download_ons_csv,
)

logger = logging.getLogger(__name__)

PLANTS_CONFIG = Path("config/plants.toml")
PLANT_CACHE_DIR = Path("data/operational/plants")
ONS_PLANT_DATASET = "geracao-usina-2"
HISTORY_START = pd.Timestamp("2024-01-01")  # first month of a plant's backfill
ONS_COLUMNS = ("din_instante", "nom_usina", "id_ons", "ceg", "val_geracao")
_NE_SITE_IDS = frozenset(loc.location_id for loc in NE_LOCATIONS)


class Plant(BaseModel):
    """One plant to forecast. ``id`` names its cache, NWP folder and artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{1,40}$")
    name: str
    group: str | None = None  # historic-group label, free text (reports only)
    portfolio: Literal["atual", "historico"]  # current book vs group history
    owner_now: str = Field(min_length=1)  # who owns the plant today, free text
    submarket: Literal["NE", "SE", "S", "N"]  # CCEE submarket: which PLD prices it
    tech: Literal["sol", "eol"]
    uf: str = Field(pattern=r"^[A-Z]{2}$")
    lat: float
    lon: float
    capacity_mw: float = Field(gt=0)
    ons_names: list[str] = Field(default_factory=list)
    ons_ids: list[str] = Field(default_factory=list)
    cegs: list[str] = Field(default_factory=list)
    # ``cod_usinapdp`` of the plant in the ONS "Previsao versus Programado" files
    # (blank-padded there; stored stripped). Optional: only plants that have a PDP
    # code are compared with the ONS forecast (scripts/ons_compare.py warns on others).
    ons_pdp_code: str | None = Field(default=None, pattern=r"^\S+$")
    # ONS hour starts (UTC-3, as in the file) known to be wrong, e.g. 2x capacity at
    # night. They become gaps instead of tripping the capacity gate; list each one
    # in the config next to the evidence. Any other hour above the gate still aborts.
    ons_drop_hours: list[datetime] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not (self.ons_names or self.ons_ids or self.cegs):
            raise ValueError(f"{self.id}: need ons_names, ons_ids or cegs to match ONS")
        if self.id in _NE_SITE_IDS:  # would share (and corrupt) that site's NWP cache
            raise ValueError(f"{self.id}: id collides with a fixed NE study site")
        self.location  # noqa: B018 -- raises if outside the Brazil bounding box
        return self

    @property
    def location(self) -> Location:
        return Location(
            self.id, self.name, self.uf, self.lat, self.lon, bbox=BRAZIL_BBOX
        )


class PlantsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plant: list[Plant] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [p.id for p in self.plant]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate plant ids: {dupes}")
        return self


def ons_pdp_codes(plants: Sequence[Plant]) -> dict[str, str]:
    """Plant id -> ONS ``cod_usinapdp`` for the plants that declare one."""
    return {p.id: p.ons_pdp_code for p in plants if p.ons_pdp_code}


def load_plants(
    path: Path | str = PLANTS_CONFIG, ids: Sequence[str] | None = None
) -> list[Plant]:
    """Validated plants from the TOML config, optionally restricted to ``ids``."""
    with Path(path).open("rb") as handle:
        plants = PlantsConfig.model_validate(tomllib.load(handle)).plant
    if ids is None:
        return plants
    by_id = {p.id: p for p in plants}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise KeyError(f"unknown plant ids {unknown}; configured: {sorted(by_id)}")
    return [by_id[i] for i in ids]


# --------------------------------------------------------------------------- #
# ONS rows -> hourly series
# --------------------------------------------------------------------------- #


def read_plant_month(path: Path | str, plants: Sequence[Plant]) -> pd.DataFrame:
    """Hourly ``plant_id, timestamp, generation_mw`` for ``plants`` from one ONS CSV.

    Rows of a plant (all its aliases) are summed per instant; instants within an
    hour are averaged (MW), which is the identity on today's hourly files and
    stays correct on half-hourly ones. Raises :class:`DataValidationError` if a
    plant exceeds ``capacity_mw`` x ``CAPACITY_TOLERANCE``.
    """
    if Path(path).suffix == ".parquet":
        raw = pd.read_parquet(path, columns=list(ONS_COLUMNS))
    else:
        raw = pd.read_csv(
            path, sep=";", usecols=lambda c: c in ONS_COLUMNS, dtype={"ceg": str}
        )
    raw["din_instante"] = pd.to_datetime(raw["din_instante"])
    raw["val_geracao"] = pd.to_numeric(raw["val_geracao"])  # some parquet months: str
    parts = []
    for plant in plants:
        hit = (
            raw["nom_usina"].isin(plant.ons_names)
            | raw["id_ons"].isin(plant.ons_ids)
            | raw["ceg"].isin(plant.cegs)
        )
        if not hit.any():
            continue
        per_instant = raw[hit].groupby("din_instante")["val_geracao"].sum(min_count=1)
        hourly = per_instant.resample("1h").mean().dropna().clip(lower=0.0)
        # getattr: data.thermal reuses this reader with its own plant type
        hourly = hourly.drop(
            index=getattr(plant, "ons_drop_hours", []), errors="ignore"
        )
        peak = hourly.max()
        if peak > plant.capacity_mw * CAPACITY_TOLERANCE:
            raise DataValidationError(
                f"{plant.id}: {peak:.1f} MW exceeds configured capacity "
                f"{plant.capacity_mw} MW (x{CAPACITY_TOLERANCE}) -- fix the ONS "
                "match or capacity_mw in config/plants.toml"
            )
        parts.append(
            pd.DataFrame(
                {
                    "plant_id": plant.id,
                    "timestamp": hourly.index.tz_localize(FORTALEZA_TZ),
                    "generation_mw": hourly.to_numpy(dtype=float),
                }
            )
        )
    if not parts:
        return pd.DataFrame(columns=["plant_id", "timestamp", "generation_mw"])
    return pd.concat(parts, ignore_index=True)


def _cache_path(plant: Plant | str, cache_dir: Path) -> Path:
    return Path(cache_dir) / f"{plant if isinstance(plant, str) else plant.id}.parquet"


def _read_cache(plant: Plant, cache_dir: Path) -> pd.DataFrame | None:
    path = _cache_path(plant, cache_dir)
    return pd.read_parquet(path) if path.exists() else None


def load_plant_series(plant: Plant, cache_dir: Path = PLANT_CACHE_DIR) -> pd.Series:
    """Cached hourly generation (MW) of ``plant``, indexed by UTC-3 timestamp."""
    cached = _read_cache(plant, cache_dir)
    if cached is None:
        raise FileNotFoundError(
            f"no cached series for {plant.id}; run scripts/plants_d1.py --stage ons"
        )
    return cached.set_index("timestamp")["generation_mw"].astype(float).sort_index()


def _fetch_month(
    period: pd.Period, local_dir: Path | None, tmp: Path, urls: list[str] | None
) -> tuple[Path | None, list[str] | None]:
    """Path of the month's ONS file (local copy, else downloaded into ``tmp``).

    ONS publishes each month as CSV (~70 MB) and as parquet (~5 MB, identical
    rows); parquet is tried first. Returns ``None`` when ONS has no file yet.
    """
    stem = f"{ONS_USINA_STEM}_{period.strftime('%Y_%m')}"
    for suffix in (".parquet", ".csv"):
        local = Path(local_dir) / f"{stem}{suffix}" if local_dir else None
        if local is not None and local.exists():
            return local, urls
    urls = urls if urls is not None else ckan_resource_urls(ONS_PLANT_DATASET)
    csv_url = next((u for u in urls if u.endswith(f"{stem}.csv")), None)
    if csv_url is None:
        return None, urls
    try:
        parquet_url = csv_url.removesuffix(".csv") + ".parquet"
        return download_ons_csv(parquet_url, tmp / f"{stem}.parquet"), urls
    except SourceError:
        logger.info("no parquet for %s; downloading the CSV", period)
        return download_ons_csv(csv_url, tmp / f"{stem}.csv"), urls


def refresh_plant_cache(
    plants: Sequence[Plant],
    through: pd.Timestamp,
    *,
    cache_dir: Path = PLANT_CACHE_DIR,
    local_dir: Path | None = None,
    start: pd.Timestamp = HISTORY_START,
) -> None:
    """Bring every plant's cache up to ``through`` (re-reading the last cached month).

    Months run from the oldest plant cache (or ``start`` for a plant with none --
    adding a plant backfills its history) to ``through``. The latest cached month is
    always re-read because ONS revises recent hours. A month file is taken from
    ``local_dir`` when present, else downloaded to a temp file and discarded.
    """
    cached = {p.id: _read_cache(p, cache_dir) for p in plants}
    firsts = [
        c["timestamp"].max().tz_localize(None) if c is not None else start
        for c in cached.values()
    ]
    if all(c is not None and c["timestamp"].max() >= through for c in cached.values()):
        return
    urls: list[str] | None = None
    for period in pd.period_range(min(firsts), through.tz_localize(None), freq="M"):
        with tempfile.TemporaryDirectory() as tmp:
            path, urls = _fetch_month(period, local_dir, Path(tmp), urls)
            if path is None:
                logger.warning("no ONS file for %s yet", period)
                continue
            fresh = read_plant_month(path, plants)
        for plant in plants:
            rows = fresh[fresh["plant_id"] == plant.id][["timestamp", "generation_mw"]]
            if rows.empty:
                continue
            old = cached[plant.id]
            cached[plant.id] = rows if old is None else merge_hourly(old, rows)
    for plant in plants:
        frame = cached[plant.id]
        if frame is None:
            raise DataValidationError(f"{plant.id}: no ONS rows matched in any month")
        _cache_path(plant, cache_dir).parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(frame, _cache_path(plant, cache_dir))


# --------------------------------------------------------------------------- #
# Deterministic features
# --------------------------------------------------------------------------- #


def plant_clearsky(plant: Plant, index: pd.DatetimeIndex) -> pd.Series:
    """Haurwitz clear-sky GHI (W/m2) at the plant, at each hour's midpoint.

    Same formula as :func:`data.operational.clearsky_ghi`, which only knows the
    five fixed NE sites; ``tests/data/test_plants.py`` pins the parity.
    """
    import pvlib

    place = pvlib.location.Location(plant.lat, plant.lon)
    ghi = place.get_clearsky(index + pd.Timedelta(minutes=30), model="haurwitz")["ghi"]
    return pd.Series(np.asarray(ghi), index=index, name="clearsky_ghi")


__all__ = [
    "PLANTS_CONFIG",
    "PLANT_CACHE_DIR",
    "HISTORY_START",
    "Plant",
    "PlantsConfig",
    "load_plants",
    "ons_pdp_codes",
    "read_plant_month",
    "load_plant_series",
    "refresh_plant_cache",
    "plant_clearsky",
]
