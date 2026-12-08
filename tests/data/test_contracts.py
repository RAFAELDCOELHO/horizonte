"""Tests for the canonical record contract.

Domain rules under test (CLAUDE.md):
- timestamps must be tz-aware and at UTC-3 (America/Fortaleza, no DST)
- GHI/DNI/DHI never negative
- wind direction in [0, 360)
- power in MW, never negative
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from data.contracts import FORTALEZA_TZ, CanonicalRecord

A_TIME = datetime(2024, 1, 15, 12, 0, tzinfo=FORTALEZA_TZ)


def _record(**overrides: object) -> CanonicalRecord:
    base: dict[str, object] = {
        "location_id": "fortaleza",
        "timestamp": A_TIME,
        "source": "nasa_power",
        "ghi_wm2": 800.0,
    }
    base.update(overrides)
    return CanonicalRecord(**base)  # type: ignore[arg-type]


def test_fortaleza_tz_is_utc_minus_3() -> None:
    assert FORTALEZA_TZ.utcoffset(None) == timedelta(hours=-3)


def test_valid_record_constructs() -> None:
    rec = _record(wind_speed_10m=5.0, wind_dir_deg=90.0)
    assert rec.location_id == "fortaleza"
    assert rec.ghi_wm2 == 800.0
    assert rec.source == "nasa_power"


def test_negative_ghi_rejected() -> None:
    with pytest.raises(ValidationError):
        _record(ghi_wm2=-1.0)


def test_negative_generation_rejected() -> None:
    with pytest.raises(ValidationError):
        _record(ghi_wm2=None, generation_mw=-0.1, source="ons")


@pytest.mark.parametrize("wind_dir", [0.0, 180.0, 359.9])
def test_valid_wind_direction_accepted(wind_dir: float) -> None:
    assert _record(wind_dir_deg=wind_dir).wind_dir_deg == wind_dir


@pytest.mark.parametrize("wind_dir", [-1.0, 360.0, 400.0])
def test_out_of_range_wind_direction_rejected(wind_dir: float) -> None:
    with pytest.raises(ValidationError):
        _record(wind_dir_deg=wind_dir)


def test_naive_timestamp_rejected() -> None:
    with pytest.raises(ValidationError, match="tz-aware"):
        _record(timestamp=datetime(2024, 1, 15, 12, 0))


def test_wrong_offset_timestamp_rejected() -> None:
    utc_time = datetime(2024, 1, 15, 12, 0, tzinfo=UTC)
    with pytest.raises(ValidationError, match="UTC-3"):
        _record(timestamp=utc_time)


def test_record_at_utc_minus_3_named_zone_accepted() -> None:
    # A different tzinfo object that still resolves to -3 is acceptable.
    other_minus_3 = timezone(timedelta(hours=-3), name="BRT")
    rec = _record(timestamp=datetime(2024, 6, 1, 9, 0, tzinfo=other_minus_3))
    assert rec.timestamp.utcoffset() == timedelta(hours=-3)


def test_record_is_frozen() -> None:
    rec = _record()
    with pytest.raises(ValidationError):
        rec.ghi_wm2 = 1.0  # type: ignore[misc]


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        _record(unexpected_field=123)


def test_all_measurements_none_rejected() -> None:
    with pytest.raises(ValidationError, match="measurement"):
        _record(ghi_wm2=None)


def test_invalid_source_rejected() -> None:
    with pytest.raises(ValidationError):
        _record(source="ecmwf_unknown")


def test_temperature_allows_negative() -> None:
    # T2M is a temperature in Celsius and may legitimately be negative.
    rec = _record(temp_2m_c=-2.5)
    assert rec.temp_2m_c == -2.5


def test_clearsky_ghi_rejects_negative() -> None:
    with pytest.raises(ValidationError):
        _record(clearsky_ghi_wm2=-1.0)


def test_wind_speed_50m_accepted() -> None:
    rec = _record(wind_speed_50m=7.3)
    assert rec.wind_speed_50m == 7.3


def test_temperature_only_record_is_valid() -> None:
    # Temperature counts as a measurement, so a temp-only record is allowed.
    rec = _record(ghi_wm2=None, temp_2m_c=28.0)
    assert rec.temp_2m_c == 28.0
