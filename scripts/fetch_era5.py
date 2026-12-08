#!/usr/bin/env python
"""Manual ERA5 backfill — run on your local machine with ~/.cdsapirc configured.

ERA5 goes through the Copernicus CDS async queue (requests can sit for minutes to
hours), so it is deliberately **not** part of the in-session pipeline. Run this
yourself once your CDS credentials are in place:

    pip install -e '.[era5]'        # cdsapi + xarray + netCDF4
    # ~/.cdsapirc: url + key from https://cds.climate.copernicus.eu/how-to-api
    PYTHONPATH=src python scripts/fetch_era5.py

Output mirrors the NASA POWER layout: one canonical parquet per site per year
under ``data/raw/era5/{location_id}/{year}.parquet`` (DVC-tracked). The download
is chunked by month (one NE-area netcdf per month, nearest grid point per site)
so a queue hiccup only costs the current month, and complete years are skipped on
re-run.

⚠ ERA5 is reanalysis — every field is analysis-only (``ERA5_ANALYSIS_ONLY``) and
must never enter a prediction-time feature set. It feeds the wind-shear α
calibration and offline analysis only (see docs/data-contracts.md).
"""

from __future__ import annotations

import calendar
import logging
import sys
from datetime import date

from data.config import Settings
from data.io import records_to_frame, write_parquet
from data.locations import NE_LOCATIONS

logger = logging.getLogger("fetch_era5")

BACKFILL_YEARS = tuple(range(2019, 2025))


def fetch_year(settings: Settings, year: int) -> None:
    from data.sources.era5 import fetch_era5  # lazy: needs cdsapi

    root = settings.raw_dir / "era5"
    site_paths = {
        loc.location_id: root / loc.location_id / f"{year}.parquet"
        for loc in NE_LOCATIONS
    }
    if all(path.exists() for path in site_paths.values()):
        logger.info("skip ERA5 %d (all sites exist)", year)
        return

    records = []
    for month in range(1, 13):
        last_day = calendar.monthrange(year, month)[1]
        start, end = date(year, month, 1), date(year, month, last_day)
        logger.info("ERA5 retrieve %d-%02d (CDS queue may block)", year, month)
        records.extend(fetch_era5(NE_LOCATIONS, start, end, settings=settings))

    frame = records_to_frame(records)
    for location_id, path in site_paths.items():
        subset = frame[frame["location_id"] == location_id].reset_index(drop=True)
        write_parquet(subset, path)
        logger.info("wrote %s (%d rows)", path, len(subset))


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    settings = Settings()
    for year in BACKFILL_YEARS:
        fetch_year(settings, year)
    logger.info("ERA5 backfill complete; remember: dvc add data/raw/era5")
    return 0


if __name__ == "__main__":
    sys.exit(main())
