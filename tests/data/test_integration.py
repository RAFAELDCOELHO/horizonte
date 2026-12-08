"""End-to-end integration: multi-source records + ONI -> engineered features.

Ties the data layer together. Two real source parsers (NASA POWER from its JSON
fixture, ERA5 from an in-memory Dataset) are harmonized to the canonical frame,
the NOAA ONI series is parsed from its fixture, and ``build_features`` produces
the full feature set. Asserts source-appropriate feature availability and the
ENSO leakage rule on the *combined* heterogeneous frame.

All fixture rows fall in month 2024-01, so the ONI lags resolve to:
    lag3m -> 2023-10 (SON, 1.90)   lag4m -> 2023-09 (ASO, 1.70)
    lag5m -> 2023-08 (JAS, 1.30)   lag6m -> 2023-07 (JJA, 0.90)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# xarray lives in the optional ``era5`` extra: skip, never error, without it.
xr = pytest.importorskip("xarray")

from data.features import ENSO_LAG_MONTHS, build_features, enso_lag_column
from data.io import records_to_frame
from data.locations import FORTALEZA
from data.sources.enso import parse_oni_text
from data.sources.era5 import parse_era5_dataset
from data.sources.nasa_power import parse_nasa_power_response

FIXTURES = Path(__file__).parent / "fixtures"


def _nasa_records() -> list:
    payload = json.loads((FIXTURES / "nasa_power_hourly.json").read_text())
    return parse_nasa_power_response(payload, "fortaleza")


def _era5_dataset() -> xr.Dataset:
    times = pd.to_datetime([f"2024-01-15T{h:02d}:00:00" for h in (10, 11)])

    def cube(values: list[float]) -> tuple[tuple[str, str, str], np.ndarray]:
        arr = np.array(values, dtype=float).reshape(2, 1, 1)
        return (("valid_time", "latitude", "longitude"), arr)

    return xr.Dataset(
        {
            "ssrd": cube([0.0, 3600.0]),
            "t2m": cube([300.15, 301.15]),
            "u10": cube([3.0, 3.0]),
            "v10": cube([4.0, 4.0]),  # speed 5
            "u100": cube([6.0, 8.0]),
            "v100": cube([8.0, 6.0]),  # speed 10
        },
        coords={
            "valid_time": times,
            "latitude": [FORTALEZA.latitude],
            "longitude": [FORTALEZA.longitude],
        },
    )


def _oni() -> pd.Series:
    return parse_oni_text((FIXTURES / "oni.ascii.txt").read_text())


def _combined() -> pd.DataFrame:
    records = _nasa_records() + parse_era5_dataset(_era5_dataset(), FORTALEZA)
    frame = records_to_frame(records)
    return build_features(frame, _oni())


def test_combined_frame_carries_every_feature_column() -> None:
    out = _combined()
    assert len(out) == len(_nasa_records()) + 2  # 3 NASA hours + 2 ERA5 steps
    for lag in ENSO_LAG_MONTHS:
        assert enso_lag_column(lag) in out.columns
    assert {"clearsky_index", "wind_shear_exponent"} <= set(out.columns)


def test_clearsky_index_present_for_nasa_absent_for_era5() -> None:
    out = _combined()
    nasa = out[out["source"] == "nasa_power"]
    era5 = out[out["source"] == "era5"]
    # NASA POWER carries clear-sky GHI -> at least one finite index.
    assert nasa["clearsky_index"].notna().any()
    # ERA5 has no clear-sky reference -> index is NaN throughout.
    assert era5["clearsky_index"].isna().all()


def test_wind_shear_present_for_era5_absent_for_nasa() -> None:
    out = _combined()
    nasa = out[out["source"] == "nasa_power"]
    era5 = out[out["source"] == "era5"]
    # ERA5 has the 10 m + 100 m pair; alpha = ln(10/5)/ln(10) ~= 0.301.
    assert era5["wind_shear_exponent"].notna().all()
    assert era5["wind_shear_exponent"].iloc[0] == pytest.approx(
        np.log(10.0 / 5.0) / np.log(10.0)
    )
    # NASA POWER provides 10 m + 50 m (no 100 m) -> NaN throughout.
    assert nasa["wind_shear_exponent"].isna().all()


def test_enso_lags_join_and_leakage_on_combined_frame() -> None:
    out = _combined()
    # Every fixture row is month 2024-01, so the lags resolve to known ONI values.
    assert np.allclose(out["enso_oni_lag3m"], 1.90)  # SON 2023
    assert np.allclose(out["enso_oni_lag6m"], 0.90)  # JJA 2023
    # Leakage: lag-3m (2023-10) must never equal ONI of t-2/t-1/t.
    leak_values = {1.95, 1.85, 1.70}  # OND 2023 / NDJ 2023 / DJF 2024
    assert not set(out["enso_oni_lag3m"]).intersection(leak_values)
