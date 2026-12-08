# Datasheet

Following *Datasheets for Datasets* (Gebru et al., Communications of the ACM 64(12),
2021, https://doi.org/10.1145/3458723). Counts and dates that depend on the export are
in `provenance.json`, computed by the exporter, not written here.

## Motivation

- **Purpose.** To let others study and benchmark wind and solar forecasting under
  curtailment in Northeast Brazil, the Brazilian region with the most curtailment, with
  forecasts that were locked before the hours they forecast.
- **Created by.** The author of the Horizonte forecasting system (see the record's
  metadata).

## Composition

- **Instances.** Half-hourly plant records (`ons_plant_curtailment`), hourly NE totals
  (`ne_hourly`), hourly forecasts (`d1_ne`, `d1_plants`, `d1_night`), half-hourly ONS
  forecasts per dispatch point (`ons_d1_forecast_live`), generating units
  (`ons_capacity`) and hourly prices (`pld`). Row counts per file: `provenance.json`
  (`rows`).
- **Coverage.** `ons_plant_curtailment` covers the export period in `provenance.json`
  (`period`), whose end is the last closed month of the ONS files at hand. `ne_hourly`
  and `pld` run from the start of the period to the last hour in the repository at the
  export commit. `ons_d1_forecast_live` holds every day the service archived, for the
  whole SIN (not only the Northeast), and `ons_capacity` is one snapshot of the capacity
  table. The forecast tables hold every locked log at the export commit; their issue
  days, the days missing in between and the climatology days are in `provenance.json`
  (`locked_logs`).
- **Realized values for the forecasts.** `provenance.json` (`realized_coverage`) counts
  the forecast target hours that have a realized value in this deposit: the NE issues
  against `ne_hourly`, the plant issues against the period of `ons_plant_curtailment`
  (their realized values are its half hours).
- **Plants.** The ONS constrained-off records cover plants of operation modalities
  Tipo I, II-B and II-C, not every plant. `provenance.json` (`plants`) says whether the
  export kept all NE plants (`all`) or only the plants the service forecasts
  (`served`). The plant forecasts (`d1_plants`) are for the plants the service issues
  at the export commit; rows of plants removed from the service's configuration are
  dropped (their count: `d1_plants_rows_dropped_not_in_plants_toml`).
- **Missing values.** Null means "not published" or "not applicable", never zero. In
  `ons_plant_curtailment`, a blank curtailed generation (GNRa) is read by the
  repository as "no ONS limitation in that half hour"; the ONS dictionary does not say
  so explicitly (see `dictionary.csv`). Forecast columns added during the service's
  life (`served_by`, `inputs_sha256`, `code_sha`, `regime_flag`, `recipe`) are null in
  the logs written before they existed.
- **Climatology rows.** Rows with `served_by = climatology` were issued by the
  last-resort climatology, not by a model: their bands are empirical quantiles of past
  generation, not conformally calibrated, and `model_sha256` and `calibrator` hold the
  text `climatology` (see `dictionary.csv`).
- **Negative generation.** The ONS dictionary says `val_geracao` is not negative, but
  small negative values occur (auxiliary load at night); they are kept as published.
- **No personal data.** Plants are identified by their public ONS and ANEEL codes.
  Nothing from private data or from any access-controlled product is included.

## Collection process

- **ONS and CCEE tables** were downloaded from the public open-data portals by the
  forecasting service and its maintenance scripts. The ONS rewrites the constrained-off
  files when it reprocesses a month, so each version of this dataset is a snapshot of the
  files as fetched; their sha256 are in `provenance.json` (`raw_inputs_sha256`).
- **ONS day-ahead forecast.** The ONS publishes the file of the next day around 19:20
  (UTC-3) and may rewrite it later. The service downloaded each file once and kept the
  bytes' sha256, the HTTP Last-Modified and the ETag (`copy_*` columns). `provenance.json`
  (`ons_copies`) counts the copies last modified by the ONS before their programming day
  began, and those downloaded before it; a copy downloaded later can still hold the
  evening's content, which its Last-Modified shows.
- **Forecasts.** Each issue was written once to a write-once file under version control;
  `issued_at` is the write time. `provenance.json` counts the rows whose
  `issued_at` is at or after their own `target_time` (`rows_issued_at_or_after_target`).
  Each row names the model artifact (`model_sha256`), and later rows the input snapshot
  (`inputs_sha256`) and the code commit (`code_sha`) that produced it. These identify
  files of the service's repository, which is private; they are not in this dataset.

## Preprocessing

Filtering to the NE subsystem (and to wind and solar units for `ons_capacity`), trimming
spaces in text fields, writing timestamps with their offset, reshaping the ONS forecast to
one row per dispatch point and half hour, and re-encoding. No value is clipped, filled or
recomputed. `ATTRIBUTION.md` lists the changes per source.

## Uses

- **Intended.** Out-of-sample scoring of the locked forecasts (for example CRPS or
  pinball loss against `ne_hourly` or the plant generation), comparison with the ONS
  forecast of the evening before, and studies of curtailment by reason, plant and hour.
- **Cautions.**
  - The realized data are the ONS's latest revision at fetch time, while the forecasts
    were made against what was published then; a score computed here can differ from the
    one the service computed live.
  - The issues of 2026-11-14 to 2026-11-16 read a partial ONS realized-generation file
    (repository commit 9340d1e9); treat those three issues with care.
  - The night re-issue (`d1_night`) was stopped on 2026-11-23 by a pre-registered
    abandonment rule; its days are a short, incomplete series.
  - The curtailed generation is an ONS estimate (reference minus verified generation),
    not a measured quantity, and not a compensation (ressarcimento) amount.
- **Not for operational use. No warranty.** The data are provided as they are, in line
  with the ONS "como estão" terms and the ECMWF no-liability statement in
  `ATTRIBUTION.md`.

## Distribution

Deposited on Zenodo with a DOI, under CC BY 4.0 (see `ATTRIBUTION.md` for the source
licences and the credit each one requires).

## Maintenance

A first snapshot, then new versions while the service runs. Each version names the
repository commit that produced it; a correction is a new version, never a rewrite of a
published one.
