"""Typed, immutable pipeline configuration.

Values come from ``NE_``-prefixed environment variables (or a local ``.env``),
falling back to the documented defaults. Confirmed source endpoints live here so
the clients never hard-code URLs.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Project-wide settings; frozen so config cannot drift mid-run."""

    model_config = SettingsConfigDict(
        env_prefix="NE_",
        env_file=".env",
        extra="ignore",
        frozen=True,
    )

    # Root under which DVC-tracked raw/interim/processed data live.
    data_root: Path = Path("data")

    # Confirmed source endpoints (see docs/data-contracts.md).
    nasa_power_base_url: str = "https://power.larc.nasa.gov/api/temporal"
    ons_base_url: str = "https://dados.ons.org.br"
    era5_dataset: str = "reanalysis-era5-single-levels"
    enso_oni_url: str = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

    @property
    def raw_dir(self) -> Path:
        return self.data_root / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_root / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_root / "processed"


__all__ = ["Settings"]
