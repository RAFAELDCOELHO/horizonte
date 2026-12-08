"""ERA5 (Copernicus CDS) client and xarray -> canonical mapper.

ERA5 is **reanalysis**: it assimilates future observations, so every ERA5 field
is analysis-only and must never be used as a prediction-time feature
(``ERA5_ANALYSIS_ONLY``). Two transforms matter:

- ``ssrd`` is *accumulated* from each forecast init (00 and 12 UTC). It is
  deaccumulated to an hourly value before converting J/m^2 -> W/m^2 (``÷3600``).
- Wind comes as u/v components; speed is the magnitude and direction follows the
  meteorological convention (direction the wind blows *from*).

Unit tests use an in-memory Dataset; ``fetch_era5`` talks to cdsapi (mocked in
tests). TODO: validate the exact CDS request fields against the live API
(network smoke test) — request construction may need per-dataset tweaks.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from data.config import Settings
from data.contracts import FORTALEZA_TZ, CanonicalRecord
from data.exceptions import SourceError
from data.locations import NE_BBOX, Location

# ERA5 is reanalysis — analysis-only, never prediction-time-available.
ERA5_ANALYSIS_ONLY = True
ERA5_DATASET_VERSION = "era5-reanalysis (analysis-only)"

# Long-form CDS variable names requested from the API.
ERA5_VARIABLES: tuple[str, ...] = (
    "surface_solar_radiation_downwards",
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
)

# Accumulation resets: the first hourly step after the 00 and 12 UTC inits.
_RESET_HOURS = (1, 13)
_ONE_HOUR = timedelta(hours=1)


def deaccumulate_ssrd(
    times_utc: Sequence[datetime], ssrd_jm2: Sequence[float]
) -> list[float]:
    """Convert accumulated ``ssrd`` (J/m^2) to hourly mean irradiance (W/m^2).

    At a reset hour (01/13 UTC) or when the previous step is missing / not
    exactly one hour earlier, the raw value is used directly; otherwise the
    previous accumulation is subtracted. Negative noise is clipped to zero.
    """
    result: list[float] = []
    prev_value: float | None = None
    prev_time: datetime | None = None
    for time, raw in zip(times_utc, ssrd_jm2, strict=True):
        value = float(raw)
        if (
            time.hour in _RESET_HOURS
            or prev_value is None
            or prev_time is None
            or (time - prev_time) != _ONE_HOUR
        ):
            hourly_j = value
        else:
            hourly_j = value - prev_value
        result.append(max(hourly_j, 0.0) / 3600.0)
        prev_value, prev_time = value, time
    return result


def _wind_speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.hypot(u, v)


def _wind_direction_from(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Meteorological direction (degrees the wind blows *from*), in [0, 360)."""
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


def parse_era5_dataset(
    dataset: xr.Dataset, location: Location
) -> list[CanonicalRecord]:
    """Extract the nearest grid point for ``location`` and map to canonical records."""
    time_name = "valid_time" if "valid_time" in dataset.coords else "time"
    point = dataset.sel(
        latitude=location.latitude, longitude=location.longitude, method="nearest"
    )

    times_utc = [
        pd.Timestamp(value).to_pydatetime().replace(tzinfo=UTC)
        for value in np.atleast_1d(point[time_name].values)
    ]

    ssrd = np.atleast_1d(point["ssrd"].values).astype(float)
    ghi = deaccumulate_ssrd(times_utc, ssrd.tolist())
    temp_c = np.atleast_1d(point["t2m"].values).astype(float) - 273.15
    u10 = np.atleast_1d(point["u10"].values)
    v10 = np.atleast_1d(point["v10"].values)
    u100 = np.atleast_1d(point["u100"].values)
    v100 = np.atleast_1d(point["v100"].values)
    speed_10 = _wind_speed(u10, v10)
    dir_10 = _wind_direction_from(u10, v10)
    speed_100 = _wind_speed(u100, v100)

    records: list[CanonicalRecord] = []
    for index, time in enumerate(times_utc):
        records.append(
            CanonicalRecord(
                location_id=location.location_id,
                timestamp=time.astimezone(FORTALEZA_TZ),
                source="era5",
                ghi_wm2=ghi[index],
                temp_2m_c=float(temp_c[index]),
                wind_speed_10m=float(speed_10[index]),
                wind_dir_deg=float(dir_10[index]),
                wind_speed_100m=float(speed_100[index]),
                dataset_version=ERA5_DATASET_VERSION,
            )
        )
    return records


def _build_request(start: date, end: date) -> dict[str, Any]:
    days = pd.date_range(start, end, freq="D")
    # area order is [North, West, South, East]
    area = [NE_BBOX.lat_max, NE_BBOX.lon_min, NE_BBOX.lat_min, NE_BBOX.lon_max]
    return {
        "product_type": "reanalysis",
        "variable": list(ERA5_VARIABLES),
        "year": sorted({d.strftime("%Y") for d in days}),
        "month": sorted({d.strftime("%m") for d in days}),
        "day": sorted({d.strftime("%d") for d in days}),
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "area": area,
        "data_format": "netcdf",
    }


def fetch_era5(
    locations: Sequence[Location],
    start: date,
    end: date,
    *,
    client: Any | None = None,
    settings: Settings | None = None,
    workdir: Path | str | None = None,
) -> list[CanonicalRecord]:
    """Download ERA5 for the NE area once and extract each location's nearest point."""
    settings = settings or Settings()
    workdir = Path(workdir) if workdir is not None else settings.interim_dir
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / f"era5_{start:%Y%m%d}_{end:%Y%m%d}.nc"

    if client is None:  # pragma: no cover - live path needs CDS credentials
        import cdsapi  # lazy: only needed for a live download

        client = cdsapi.Client()

    request = _build_request(start, end)
    try:
        client.retrieve(settings.era5_dataset, request, str(target))
    except Exception as exc:  # cdsapi raises a variety of error types
        raise SourceError(f"ERA5 retrieve failed: {exc}") from exc

    records: list[CanonicalRecord] = []
    with xr.open_dataset(target) as dataset:
        for location in locations:
            records.extend(parse_era5_dataset(dataset, location))
    return records


__all__ = [
    "ERA5_ANALYSIS_ONLY",
    "ERA5_DATASET_VERSION",
    "ERA5_VARIABLES",
    "deaccumulate_ssrd",
    "parse_era5_dataset",
    "fetch_era5",
]
