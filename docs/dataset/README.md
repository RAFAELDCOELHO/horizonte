# Northeast Brazil Wind and Solar: Curtailment and Day-Ahead Probabilistic Forecasts, 2024–2026

Half-hourly curtailment (constrained-off) records of the wind and solar plants of the
Northeast subsystem of Brazil that the ONS publishes them for (operation modalities Tipo I,
II-B and II-C), paired with prospective, write-once day-ahead
probabilistic forecasts (q10 / q50 / q90) and with the ONS's own day-ahead forecast as
published the evening before. The forecasts were issued by Horizonte, a forecasting
system for the Northeast. See `DATASHEET.md` for what the data are and are not, and
`ATTRIBUTION.md` for the sources and their licences.

## Files

| path | table | grain |
|---|---|---|
| `parquet/ons_plant_curtailment/<tech>/ons_plant_curtailment_<tech>_<YYYY-MM>.parquet` | per plant: verified generation, reference generation, curtailed generation (GNRa), restriction reason and minutes | plant × 30 min, one file per tech and month |
| `parquet/ne_hourly/ne_hourly.parquet` | NE realized wind and solar generation, from the start of the period to the last hour at the export commit | 1 h |
| `parquet/d1_ne/d1_ne.parquet` | locked day-ahead issues, NE wind and solar | issue × target hour |
| `parquet/d1_plants/d1_plants.parquet` | locked day-ahead issues, two wind plants | issue × plant × target hour |
| `parquet/d1_night/d1_night.parquet` | the night re-issue (our 13:00 issue blended with the ONS forecast), stopped on 2026-11-23 | issue × series × target hour |
| `parquet/ons_d1_forecast_live/ons_d1_forecast_live.parquet` | the ONS `val_previsao` / `val_programado` of every SIN wind and solar dispatch point, every day the service archived (not cut to the period) | day × dispatch point × half hour |
| `parquet/ons_capacity/ons_capacity.parquet` | NE wind and solar generating units and their effective capacity | unit |
| `parquet/pld/pld.parquet` | hourly settlement price (PLD) of the four submarkets, from the start of the period to the last hour at the export commit | submarket × 1 h |

`csv/` mirrors `parquet/` file by file (`.csv.gz`, UTF-8, comma, `.` decimal, ISO-8601
timestamps with their offset, empty field = null).

- `dictionary.csv`: one row per column per table, with dtype, whether it has nulls, unit,
  timezone, description and source column.
- `provenance.json`: the repository commit and exporter that produced the files, the
  software versions, the sha256 of every input, the row counts, and facts computed by the
  exporter: per forecast table the issue days, missing days and climatology days
  (`locked_logs`); how many forecast target hours have a realized value in this deposit
  (`realized_coverage`); and how many ONS copies were last modified, and downloaded,
  before their programming day (`ons_copies`).
- `dataset_export.py`: the exporter that wrote these files, for reading.
- `MANIFEST.sha256`: the sha256 of every other file. Check with
  `sha256sum -c MANIFEST.sha256` (or `shasum -a 256 -c` on macOS).

## Conventions

- Time: UTC-3 (Brazil, no daylight saving) written with its offset, for example
  `2026-11-22T13:00:00-03:00`. A few provenance columns are in UTC and say so in the
  dictionary (`issued_at`, `copy_fetched_utc`).
- Power in MW (the mean over the half hour or hour), energy in MWh, price in BRL/MWh.
- `tech`: `eol` = wind, `sol` = solar.
- ONS columns keep their ONS names and values; blanks stay null.

## Reproducing

The files were produced offline by `dataset_export.py` (included) from the Horizonte
repository at the commit in `provenance.json` and a local copy of the ONS raw files, whose
sha256 are in `provenance.json`. The source repository is private, so the rebuild
(`dataset_export.py --check <this folder>`) is a check for the maintainer: with the same
inputs and the software versions in `provenance.json` it gives byte-identical files.
Likewise, the sha256 columns of the forecast tables (`inputs_sha256`, `seed_sha256`,
`obs_sha256`, ...) identify files of that repository; they are not in this dataset.
