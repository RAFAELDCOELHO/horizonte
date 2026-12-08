"""Tests for the ERA5 client: ssrd deaccumulation, unit conversions, mapping.

No live CDS access: the mapper runs on an in-memory xarray Dataset and the fetch
path is driven by a fake cdsapi client that writes the dataset to NetCDF.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

# xarray / netCDF4 live in the optional ``era5`` extra: skip, never error, without it.
xr = pytest.importorskip("xarray")
pytest.importorskip("netCDF4")

from data.config import Settings
from data.exceptions import SourceError
from data.locations import FORTALEZA
from data.sources.era5 import (
    ERA5_ANALYSIS_ONLY,
    deaccumulate_ssrd,
    fetch_era5,
    parse_era5_dataset,
)


def _times_utc(hours: tuple[int, ...]) -> list[datetime]:
    return [datetime(2024, 1, 15, h, 0, tzinfo=UTC) for h in hours]


def test_deaccumulate_resets_at_init_boundaries() -> None:
    # 10,11,12 accumulate under the 00 UTC init; 13 is the first step of the
    # 12 UTC init, so it resets and is used directly.
    times = _times_utc((10, 11, 12, 13))
    ssrd = [0.0, 3600.0, 7200.0, 3600.0]
    assert deaccumulate_ssrd(times, ssrd) == [0.0, 1.0, 1.0, 1.0]


def test_deaccumulate_clips_negative_noise() -> None:
    times = _times_utc((10, 11))
    ssrd = [100.0, 50.0]  # accumulation should not decrease; clip the diff to 0
    result = deaccumulate_ssrd(times, ssrd)
    assert result[0] == pytest.approx(100.0 / 3600.0)
    assert result[1] == 0.0


def _dataset() -> xr.Dataset:
    times = pd.to_datetime([f"2024-01-15T{h:02d}:00:00" for h in (10, 11, 12, 13)])

    def cube(values: list[float]) -> tuple[tuple[str, str, str], np.ndarray]:
        arr = np.array(values, dtype=float).reshape(4, 1, 1)
        return (("valid_time", "latitude", "longitude"), arr)

    return xr.Dataset(
        {
            "ssrd": cube([0.0, 3600.0, 7200.0, 3600.0]),
            "t2m": cube([300.15, 301.15, 302.15, 303.15]),  # K -> 27..30 C
            "u10": cube([3.0, 3.0, 3.0, 3.0]),
            "v10": cube([4.0, 4.0, 4.0, 4.0]),  # speed 5
            "u100": cube([6.0, 8.0, 6.0, 8.0]),
            "v100": cube([8.0, 6.0, 8.0, 6.0]),  # speed 10
        },
        coords={
            "valid_time": times,
            "latitude": [FORTALEZA.latitude],
            "longitude": [FORTALEZA.longitude],
        },
    )


def test_parse_maps_units_and_deaccumulates() -> None:
    records = parse_era5_dataset(_dataset(), FORTALEZA)
    assert len(records) == 4
    assert [r.ghi_wm2 for r in records] == [0.0, 1.0, 1.0, 1.0]
    assert records[0].temp_2m_c == pytest.approx(27.0)
    assert all(r.wind_speed_10m == pytest.approx(5.0) for r in records)
    assert all(r.wind_speed_100m == pytest.approx(10.0) for r in records)
    assert records[0].source == "era5"
    assert records[0].location_id == "fortaleza"


def test_parse_wind_direction_met_convention() -> None:
    # u=3, v=4: dir = (270 - atan2(4,3)deg) % 360 = 270 - 53.13 = 216.87
    records = parse_era5_dataset(_dataset(), FORTALEZA)
    assert records[0].wind_dir_deg == pytest.approx(216.87, abs=0.1)


def test_parse_converts_utc_to_utc_minus_3() -> None:
    records = parse_era5_dataset(_dataset(), FORTALEZA)
    ts = records[0].timestamp
    assert ts.utcoffset().total_seconds() == -3 * 3600
    assert ts.hour == 7  # 10:00 UTC -> 07:00 UTC-3


def test_era5_fields_flagged_analysis_only() -> None:
    assert ERA5_ANALYSIS_ONLY is True
    records = parse_era5_dataset(_dataset(), FORTALEZA)
    assert "analysis-only" in (records[0].dataset_version or "")


class _FakeCDS:
    """Stands in for cdsapi.Client; writes the prepared dataset to the target."""

    def __init__(self, dataset: xr.Dataset) -> None:
        self._dataset = dataset
        self.requests: list[dict] = []

    def retrieve(self, name: str, request: dict, target: str) -> None:
        self.requests.append(request)
        self._dataset.to_netcdf(target)


def test_fetch_extracts_records_via_mock_client(tmp_path) -> None:
    fake = _FakeCDS(_dataset())
    records = fetch_era5(
        [FORTALEZA],
        date(2024, 1, 15),
        date(2024, 1, 15),
        client=fake,
        settings=Settings(_env_file=None),
        workdir=tmp_path,
    )
    assert len(records) == 4
    assert {r.location_id for r in records} == {"fortaleza"}
    assert fake.requests  # a request was issued


def test_fetch_wraps_client_errors_in_source_error(tmp_path) -> None:
    class _Boom:
        def retrieve(self, name: str, request: dict, target: str) -> None:
            raise RuntimeError("CDS exploded")

    with pytest.raises(SourceError):
        fetch_era5(
            [FORTALEZA],
            date(2024, 1, 15),
            date(2024, 1, 15),
            client=_Boom(),
            settings=Settings(_env_file=None),
            workdir=tmp_path,
        )


@pytest.mark.network
def test_fetch_era5_live_smoke(tmp_path) -> None:
    records = fetch_era5(
        [FORTALEZA], date(2024, 1, 1), date(2024, 1, 1), workdir=tmp_path
    )
    assert records
