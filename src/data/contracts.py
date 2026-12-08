"""Canonical record contract shared by every source.

Each source (NASA POWER, ERA5, ONS) maps its raw payload onto
:class:`CanonicalRecord` so downstream cleaning, feature engineering, and storage
are source-agnostic. The contract encodes the domain rules from CLAUDE.md as
hard invariants: tz-aware UTC-3 timestamps, non-negative irradiance and power,
wind direction in ``[0, 360)``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# America/Fortaleza has no daylight saving — a fixed -03:00 offset is correct.
FORTALEZA_TZ = timezone(timedelta(hours=-3))
_UTC_MINUS_3 = timedelta(hours=-3)

SourceName = Literal["nasa_power", "era5", "ons"]

# Fields that count as an actual measurement (vs. provenance metadata).
MEASUREMENT_FIELDS: tuple[str, ...] = (
    "ghi_wm2",
    "clearsky_ghi_wm2",
    "dni_wm2",
    "dhi_wm2",
    "temp_2m_c",
    "wind_speed_10m",
    "wind_speed_50m",
    "wind_speed_100m",
    "wind_dir_deg",
    "generation_mw",
    "load_mw",
)


class CanonicalRecord(BaseModel):
    """One harmonized observation at a site and hour, from a single source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Identity
    location_id: str = Field(min_length=1)
    timestamp: datetime
    source: SourceName

    # Solar irradiance (W/m^2), never negative
    ghi_wm2: float | None = Field(default=None, ge=0)
    clearsky_ghi_wm2: float | None = Field(default=None, ge=0)
    dni_wm2: float | None = Field(default=None, ge=0)
    dhi_wm2: float | None = Field(default=None, ge=0)

    # Air temperature at 2 m (Celsius) — may be negative.
    temp_2m_c: float | None = None

    # Wind speeds (m/s) at the heights each source provides; never negative.
    # NASA POWER -> 10 m + 50 m; ERA5 -> 10 m + 100 m.
    wind_speed_10m: float | None = Field(default=None, ge=0)
    wind_speed_50m: float | None = Field(default=None, ge=0)
    wind_speed_100m: float | None = Field(default=None, ge=0)
    wind_dir_deg: float | None = Field(default=None, ge=0, lt=360)

    # Power (MW), never negative — ONS only
    generation_mw: float | None = Field(default=None, ge=0)
    load_mw: float | None = Field(default=None, ge=0)

    # Provenance
    ingested_at: datetime | None = None
    dataset_version: str | None = None
    raw_uri: str | None = None

    @field_validator("timestamp")
    @classmethod
    def _require_utc_minus_3(cls, value: datetime) -> datetime:
        offset = value.utcoffset()
        if value.tzinfo is None or offset is None:
            raise ValueError("timestamp must be tz-aware at UTC-3 (America/Fortaleza)")
        if offset != _UTC_MINUS_3:
            raise ValueError(
                f"timestamp must be at UTC-3 (America/Fortaleza); got offset {offset}"
            )
        return value

    @model_validator(mode="after")
    def _require_at_least_one_measurement(self) -> CanonicalRecord:
        if all(getattr(self, name) is None for name in MEASUREMENT_FIELDS):
            raise ValueError(
                "record must carry at least one measurement "
                f"(one of {MEASUREMENT_FIELDS})"
            )
        return self


__all__ = [
    "FORTALEZA_TZ",
    "SourceName",
    "MEASUREMENT_FIELDS",
    "CanonicalRecord",
]
