# Data Contracts

Single source of truth for how each upstream source maps onto the canonical
record, with the leakage and availability notes the forecasting work depends on.

**Which sources the running service uses (checked 17/10/2026).** ONS (generation and
curtailment), ANEEL SIGA (capacity), CCEE (PLD), NOAA CPC (ONI) and **Open-Meteo**
(all weather forecasts, see its section below). NASA POWER and ERA5 belong to the
research phase (`scripts/pipeline.py`, the paper): the service never calls them.
The canonical record below is the research-phase contract; the operational path
(`src/data/operational.py`, `src/data/plants.py`) builds its own frames from the
hourly ONS series and the Open-Meteo NWP columns.

## Canonical record (`src/data/contracts.py::CanonicalRecord`)

| Field | Unit | Rule |
|---|---|---|
| `location_id` | — | one of the 5 fixed NE sites (`src/data/locations.py`) |
| `timestamp` | — | tz-aware, **UTC-3** (America/Fortaleza, no DST) |
| `source` | — | `nasa_power` \| `era5` \| `ons` (Open-Meteo is not a canonical source) |
| `ghi_wm2`, `clearsky_ghi_wm2` | W/m² | ≥ 0 |
| `dni_wm2`, `dhi_wm2` | W/m² | ≥ 0; **declared but never filled**: no source maps to them (always `None`) |
| `temp_2m_c` | °C | may be negative |
| `wind_speed_10m`, `wind_speed_50m`, `wind_speed_100m` | m/s | ≥ 0 |
| `wind_dir_deg` | deg | [0, 360) |
| `generation_mw` | MW | ≥ 0 (ONS only) |
| `load_mw` | MW | ≥ 0; **declared but never filled** (the ONS load dataset is not ingested; always `None`) |
| `ingested_at`, `dataset_version`, `raw_uri` | — | provenance |

Invariants enforced at construction: tz-aware UTC-3, non-negative irradiance/power,
wind direction in range, and **at least one measurement** present.

## NASA POWER — `src/data/sources/nasa_power.py` ✅ implemented

- **Access:** public REST, no auth. Endpoint `…/temporal/hourly/point`, `community=RE`.
- **Time standard:** requested as `UTC`, converted to UTC-3 on ingest.
- **Fill value:** `-999` → `None` (never stored as a negative measurement).
- **Parameter → field map:**

  | NASA POWER param | Canonical field | Unit |
  |---|---|---|
  | `ALLSKY_SFC_SW_DWN` | `ghi_wm2` | W/m² |
  | `CLRSKY_SFC_SW_DWN` | `clearsky_ghi_wm2` | W/m² |
  | `T2M` | `temp_2m_c` | °C |
  | `WS10M` | `wind_speed_10m` | m/s |
  | `WS50M` | `wind_speed_50m` | m/s |

- **Availability lag:** satellite-derived, multi-day latency — not a real-time
  feed. Encode the lag before using as a prediction-time feature (point-in-time join).

## ONS — `src/data/sources/ons.py` ✅ implemented (real schema wired)

- **Access:** Dados Abertos (CKAN) at `https://dados.ons.org.br`, no auth.
  `ckan_resource_urls(dataset)` lists CSV resources via `…/api/3/action/package_show`.
- **Dataset:** `geracao-usina-2` (plant-level; the files in use today have one row per plant per hour, and the code also accepts sub-hourly rows, see Resample). **Resource naming is not
  uniform:** one file per year through 2021 (`GERACAO_USINA-2_2019.csv`) and one file
  **per month** from 2022 (`GERACAO_USINA-2_2022_01.csv`); the CKAN listing also
  repeats some URLs. `ons_year_resource_urls(urls, year)` selects and de-dupes both
  shapes. Yearly files reach **~565 MB**, so `download_ons_csv` streams to disk and
  `read_ons_csv_path` reads only the needed columns (`ONS_USECOLS`).
- **Real CSV schema (12 columns, `;`-separated):** `din_instante`
  (`YYYY-MM-DD HH:MM:SS`), `id_subsistema`, `nom_subsistema`, `id_estado`,
  `nom_estado`, `cod_modalidadeoperacao`, `nom_tipousina`, `nom_tipocombustivel`,
  `nom_usina`, `id_ons`, `ceg`, `val_geracao` (MW, dot-decimal; `0E-8` == 0).
- **⚠ Type names — canonicalization:** the live `nom_tipousina` uses full Portuguese
  names, **not** the short codes. `normalize_tipousina` maps them onto canonical
  codes before anything downstream runs:
  `FOTOVOLTAICA → SOL`, `EOLIELÉTRICA → EOL`, `HIDROELÉTRICA → UHE`, `TÉRMICA → UTE`
  (already-canonical / unknown values pass through unchanged, so the simplified
  fixtures still parse). Without this the `{"EOL","SOL"}` filter matches **zero**
  rows on real data.
- **Modalidade — MMGD excluded by default:** `cod_modalidadeoperacao` containing
  `MMGD` is distributed micro/mini generation. The forecasting target is
  **centralized utility-scale** generation, so MMGD is dropped (`drop_mmgd`,
  `exclude_mmgd=True`). Including it roughly doubles the solar peak
  (~5.4 GW → ~9.0 GW). A variant that keeps MMGD does not exist in the code.
- **Timezone:** `din_instante` is Brasília time = fixed UTC-3 (no DST) → localized directly.
- **Filter:** `id_subsistema == "NE"` and `nom_tipousina in {"EOL", "SOL"}` (post-normalize).
- **Resample:** plants are summed at each instant, then the instants inside the hour are **averaged** (`to_hourly_generation`, `src/data/sources/ons.py:176-189`): MW is a rate, so adding two half-hours would double it. With today's hourly files this is just the per-instant total. Hourly totals are clipped ≥ 0.
- **location_id convention:** subsystem-level data → `ne_eol`, `ne_sol` (not the 5 met sites).
- **Validation:** per `din_instante` × `nom_tipousina`, summed across plants, must be
  ≤ ANEEL capacity × 1.05 (`data/reference/aneel_ne_capacity.json`); unknown type →
  warn + skip; exceed → `DataValidationError`. **Scoped to the modelled target types**
  (`EOL`/`SOL`) so a stale reference for an unmodelled technology (hydro/thermal)
  cannot abort ingestion. The committed `data/reference/aneel_ne_capacity.json` is an
  **approximate 2024** snapshot (`SOL=8000`, `EOL=30000` MW); it is the normalization
  of the CRPS in `docs/results/operational_d1.md` (same as the paper). The operational
  ingestion gate (`scripts/operational_d1.py::ingest_gate_reference`) overrides its
  NE `SOL`/`EOL` values with the capacity in operation today from ANEEL SIGA
  (`src/data/sources/aneel_siga.py`, cached in `data/operational/aneel_siga_ne.parquet`,
  refreshed every 30 days), and one value gates the whole file, so history is checked
  against today's larger capacity (a loose ceiling). Skill scores are invariant to
  the normalization (relative-RMSE ratios cancel it).

### ONS curtailment: which column is the cut (checked 03/11/2026)

- **The cut is the COFF `val_geracaonaorealizadaapurada`** (dataset
  `restricao_coff_eolica_usi`, `src/data/sources/ons_curtailment.py`): it feeds `cut_mw` of
  `data/operational/ons_forecast/<plant>.parquet` (`scripts/ons_compare.py`, hourly mean
  of the half hours), H71, H73, H74, the P(corte) and the site's "Ontem" block
  (`src/api/yesterday_view.py`, via `ons_curtailment`).
- **`val_geracaoreferenciafinal − val_geracaoverificada` of `data/ons_detail/eolica/<D>.parquet`
  is NOT the cut and not a potential.** On restricted half hours (`flg_geracaorestrita` = 1)
  the reference is often *below* the verified generation. Cacimbas (`CJU_CECBS`), days
  2026-10-20..11-02 (noon copies `<D>.parquet`): it gives a negative "loss" on 4 of 14 days
  (10-20: −120,6 MWh against 97,5 of COFF; 10-25: −34,3 against 60,6; 10-26: −143,0 against
  2,1; 10-27: −17,2 against 9,4) and 0,9 MWh on 10-31 against 109,4 of COFF, where 78 of 125
  restricted half hours had the reference below the verified. On the 8 other days with a cut
  it runs 6–42 % below COFF (11-02: 263,9 against 303,3). Off the restricted half hours the
  reference is written as 0. Use COFF for any cut or potential (`y + cut_mw`).
- **Match the plant by `id_ons_conjuntousina` (`ons_ids` in `config/plants.toml`), never by
  name:** in `ons_detail`, `Conj. Trairí` (`CJU_CETRA`) also has a unit whose `nom_usina`
  contains "Cacimbas".

## ERA5 / Copernicus CDS — `src/data/sources/era5.py` ✅ implemented

- **Access:** `cdsapi`, credentials in `~/.cdsapirc` (free CDS account). Async queue.
- **Dataset:** `reanalysis-era5-single-levels`. One NE-area pull → nearest grid
  point per site via `.sel(method="nearest")`. Time coord UTC → UTC-3.
- **Variable → field map:**

  | CDS variable (short) | Canonical field | Note |
  |---|---|---|
  | `surface_solar_radiation_downwards` (`ssrd`) | `ghi_wm2` | **deaccumulate, then ÷3600** (see below) |
  | `2m_temperature` (`t2m`) | `temp_2m_c` | K − 273.15 |
  | `10m_u/v` (`u10`,`v10`) | `wind_speed_10m`, `wind_dir_deg` | speed=√(u²+v²); dir=(270−atan2(v,u)·180/π)%360 (FROM) |
  | `100m_u/v` (`u100`,`v100`) | `wind_speed_100m` | speed only (ERA5-only height) |

- **ssrd deaccumulation (critical):** `ssrd` is *accumulated* from each forecast
  init (00 & 12 UTC). `hourly_J = ssrd[t] − ssrd[t−1]`, except at reset hours
  **01:00 / 13:00 UTC** (and the first/gapped step) where `ssrd[t]` is used
  directly; clip ≥ 0; ÷3600 → W/m². Dividing the raw accumulation is a silent bug.
- **⚠ Leakage:** ERA5 is *reanalysis* — assimilates future observations. All ERA5
  fields are **analysis-only** (`ERA5_ANALYSIS_ONLY=True`, `dataset_version`
  tagged `analysis-only`); never use as a prediction-time feature.
- **Wind-shear exponent α is not a production feature.** The power law
  α = `ln(ws100/ws10) / ln(100/10)` is computed in two places, and neither reaches the
  running service:
  - `src/data/features.py::add_wind_shear_exponent` (ERA5 10 m / 100 m wind, called by
    `build_features`, which no production script calls). ERA5 is analysis-only,
    so the leakage gate drops it (`ANALYSIS_ONLY_FEATURES` in `models.forecasting`).
  - `src/data/nwp_derived.py::g_shear` (`GROUPS["shear"]`, NWP 10 m / 100 m per model).
    It was only a candidate in `scripts/experiments/advanced_d1.py`; no feature group
    was adopted (`docs/results/advanced_d1.md`: "nenhuma entra").
  Production inputs, checked in the artifacts' `features` list
  (`data/operational/models/{sol,eol}.json.gz`, `models/plants/<id>.json.gz`): calendar,
  clear-sky GHI, ONS history (`last_obs`, `mean_24h`, `same_hour_d1/d7`, `kt_d1`), ONI
  lags 3–6 and, from each NWP model (GFS, IFS, ICON), shortwave radiation (now and next
  hour), wind at 100 m, cloud cover and 2 m temperature. There is no 10 m wind and no
  fixed per-site α applied at serving; the ensemble members (`models.d1_ensemble`) read
  the same variables (`nn_cov_cols`, `ws_cols`).
- **TODO:** validate the exact CDS request fields against the live API (network smoke).

## NOAA CPC ONI / ENSO — `src/data/sources/enso.py` ✅ implemented

ONI is an **exogenous monthly climate index**, not a per-site hourly observation,
so it is *not* a `CanonicalRecord` source (`SourceName` is unchanged). It is merged
in lagged at feature-engineering time (`src/data/features.py`).

- **Access:** public file, no auth, single plain GET (NOAA CPC is stable → no retry).
  Endpoint `Settings.enso_oni_url` = `…/data/indices/oni.ascii.txt`.
- **File layout (verified live):** whitespace-separated, columns **`SEAS YR TOTAL ANOM`**.
  Note this is *not* the `YR MON TOTAL CLIM ANOM` monthly Niño-3.4 file — `oni.ascii.txt`
  is the seasonal ONI. `ANOM` is the ONI value (°C); `TOTAL` (absolute SST) is ignored.
- **`SEAS` → month mapping:** each row is a 3-month overlapping season indexed at its
  **center month**: `DJF`→Jan, `JFM`→Feb, …, `NDJ`→Dec. `YR` is the center month's
  calendar year (`NDJ 2023`→Dec 2023, `DJF 2024`→Jan 2024). `fetch_oni()` returns a
  float `pd.Series` named `oni_anom`, indexed by **month-end** datetime, sorted ascending.
- **Cache:** the service reads `data/operational/oni.parquet` (cols `month`, `oni_anom`,
  `fetched_at`; in git; `ONI_CACHE` in `scripts/operational_d1.py`). `fetch_oni(refresh=True)`
  re-downloads it when it is older than 7 days (`forecast_plants.py` and `plants_week.py`
  do that; a failed download keeps the stale file with a warning). Point in time: the ONI
  centred on month m counts as published on the 15th of month m+2
  (`oni_publication_date`, `src/data/operational.py`). The default path
  `data/reference/enso_oni_cache.parquet` (DVC-tracked, no remote) is only the research
  pipeline's.
- **⚠ Leakage / teleconnection:** NE Brazil responds to ENSO with a lag, so ONI enters
  features **lagged 3–6 months** (CLAUDE.md). A given month's ONI is itself a 3-month
  centered mean (latest data = center+1 month), so the lag-3 feature's newest input is
  month `t−2` — still strictly before `t`. Enforced by the leakage test in
  `tests/data/test_features.py`.

## Open-Meteo (NWP) — `src/data/sources/open_meteo.py` ✅ production source

The only weather source of the service. Not a `CanonicalRecord` source: its columns
enter the D+1 frames directly, prefixed `nwp_` (`nwp_ifs_`, `nwp_icon_` for the extra
models).

- **Access:** public REST, no auth on the free plan (non-commercial). For commercial
  use set `OPEN_METEO_API_KEY` (repository secret): every call then goes to the
  `customer-` host, same product. Never put the key in files.
- **Models:** `gfs_global` (base), `ecmwf_ifs025` and `icon_global` (`NWP_MODELS`).
  When IFS or ICON is missing for the day, the issue falls back to the GFS-only twin
  artifact (`<id>_gfs.json.gz`) with a warning.
- **Variables:** `shortwave_radiation`, `wind_speed_100m`, `cloud_cover`,
  `temperature_2m` (`NWP_VARIABLES`); wind in km/h, radiation in W/m².
- **Training vs serving:** training uses the *Previous Runs* API
  (`<var>_previous_day1..7`, the value an older run predicted); the daily issue uses the
  *Single Runs* API with the same run rule (`live_nwp_for_issue`). A run counts as
  available 8 h after its init (`NWP_AVAILABILITY_DELAY`), so for D+1 issued at 13:00
  BRT: previous_day1 for target hours 00–08, previous_day2 for 09–23. Parity is guarded
  by `tests/data/test_train_serve_skew.py` (network tests).
- **Archive start:** radiation, cloud and temperature from ~20/01/2024; `wind_speed_100m`
  from ~01/03/2024 (null before), which is why the models train from 2024-03.

## Site endpoints
- `data/sun_map.json` (`src/api/sun_map.py`) is still published but not used by the page since 2026-10-21 (one map, "O Nordeste amanhã"); it is kept for the future solar product.
- `data/yesterday.json` (`src/api/yesterday_view.py`, `src/api/yesterday_reason.py`): `plants[].reason` ("Por que errou") has `error_mwh` and every `parts[].mwh` in the site's one sign convention, **realizado − previsto** (the "Erro do dia"; the reason itself carries it as `sign`). Until 2026-10-24 they were q50 − realizado and the page flipped them; no other consumer read them (the field was two days old), so they were inverted in place, names unchanged. The parts still add up to `error_mwh`: `-cut + (G - q50) + (V + cut - G) + rest`.
- `data/plant_ops/*.json`: `performance.alert_status` has a fifth value since 2026-10-24, `aguardando placar` (forecast recorded, no ONS realized hour yet; `alert` is null). `não avaliado (sem previsão)` now means only `forecast_source` = `none`. `alert_rule.statuses` lists all five.

## Locked NE D+1 log: `recipe` and `shadow/prod_legacy` (since 2026-11-04)

`data/forecasts/D+1_<D>.parquet` gains the column `recipe` on every day a recipe is
configured in `config/serving.toml` (`src/data/serving.py`; the user's decision of
2026-11-03, retroactive proof, `docs/results/hypothesis_ledger.md`, "Desvio da política"):

| `recipe` | meaning |
|---|---|
| `production` | the production recipe P served the tech (none configured for it) |
| `ne_points` (any shadow variant name) | that recipe served the tech: its rows are bit for bit the rows of `shadow/<recipe>/D+1_<D>.parquet` (`served_by = primary`) |
| `production_fallback` | a recipe was configured but could not issue (input missing or with a hole, stale or broken artifact, another tech by the climatology, a malformed config): P served |

Logs without the column (before 2026-11-04, or a day with nothing configured) are P's.
On a day a recipe served a tech, P's rows of that tech are written once, before the log, to
`data/forecasts/shadow/prod_legacy/D+1_<D>.parquet` (same schema as the log, no `recipe`):
P's calibration history, the shadows, the night product (H68) and the shadow scoreboard read
P from there (`serving.p_rows`). The replay rebuilds both files bit for bit. The public
scoreboard (`data/scoreboard.json`) scores what was served and adds `recipe_note` per tech
when its windows pool more than one recipe; `data/latest.json` carries the day's `recipe` in
each tech's `model`.
