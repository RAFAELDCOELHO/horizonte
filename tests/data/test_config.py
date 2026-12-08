"""Tests for typed pipeline settings."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from data.config import Settings


def test_default_source_urls() -> None:
    settings = Settings(_env_file=None)
    assert "power.larc.nasa.gov" in settings.nasa_power_base_url
    assert "dados.ons.org.br" in settings.ons_base_url
    assert settings.era5_dataset == "reanalysis-era5-single-levels"


def test_data_root_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NE_DATA_ROOT", "/tmp/ne-data")
    settings = Settings(_env_file=None)
    assert settings.data_root == Path("/tmp/ne-data")


def test_derived_directories() -> None:
    settings = Settings(_env_file=None, data_root=Path("/data"))
    assert settings.raw_dir == Path("/data/raw")
    assert settings.interim_dir == Path("/data/interim")
    assert settings.processed_dir == Path("/data/processed")


def test_settings_is_frozen() -> None:
    settings = Settings(_env_file=None)
    with pytest.raises(ValidationError):  # pydantic raises on frozen assignment
        settings.data_root = Path("/elsewhere")  # type: ignore[misc]
