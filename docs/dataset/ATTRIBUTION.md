# Attribution

This dataset re-encodes and combines third-party open data with the forecasts issued by
the Horizonte forecasting system. Each source below keeps its own licence and requires the
credit written here. "Changed" notes say what this dataset did to the source data.

## Operador Nacional do Sistema Elétrico (ONS), Brazil

Source: ONS Dados Abertos, https://dados.ons.org.br. Licence: Creative Commons
Attribution (CC-BY), as shown on each dataset page. Data are provided by the ONS "como
estão" (as they are).

Datasets used: `restricao_coff_eolica_usi` and `restricao_coff_fotovoltaica` (table
`ons_plant_curtailment`), `geracao-usina-2` (via `ne_hourly`), `programacao_x_previsao`
(table `ons_d1_forecast_live`), and the generation capacity table `CAPACIDADE_GERACAO`
(table `ons_capacity`).

Changed: rows filtered to the Northeast subsystem (`id_subsistema = NE`) and, for
`ons_capacity`, to wind and solar units; leading and trailing spaces removed from text
fields; `din_instante` renamed `timestamp` and written with its UTC-3 offset;
`programacao_x_previsao` transposed to one row per dispatch point and half hour;
`ne_hourly` holds the NE hourly totals per technology that the forecasting service
aggregates from `geracao-usina-2`; files re-encoded as Parquet and CSV. Values are otherwise as published, including blanks.

## Câmara de Comercialização de Energia Elétrica (CCEE), Brazil

Source: CCEE Dados Abertos, `pld_horario`,
https://dadosabertos.ccee.org.br/dataset/pld_horario. Licence: Creative Commons
Attribution 4.0 (CC-BY-4.0). Credit: CCEE.

Changed: the four submarkets stacked in one table with a `submarket` column; timestamps
written with their UTC-3 offset; re-encoded as Parquet and CSV.

## Weather data used by the forecasts (`d1_ne`, `d1_plants`, `d1_night`)

The forecasts in this dataset are model outputs derived from numerical weather prediction
(NWP) data. No NWP field is redistributed in this version.

- **Open-Meteo.** Weather data by Open-Meteo.com (https://open-meteo.com), licensed under
  CC BY 4.0 (https://open-meteo.com/en/licence). Zippenfenig, P. (2023). Open-Meteo.com
  Weather API. Zenodo. https://doi.org/10.5281/ZENODO.7970649
- **ECMWF.** Based on data and products of the European Centre for Medium-Range Weather
  Forecasts (ECMWF). © 2026 European Centre for Medium-Range Weather Forecasts (ECMWF).
  Source: www.ecmwf.int. Licence: CC BY 4.0 and the ECMWF Terms of Use for Open Data
  Products (https://apps.ecmwf.int/datasets/licences/general). The data were modified (the
  forecasts here are derived from them). ECMWF does not accept any liability whatsoever
  for any error or omission in the data, their availability, or for any loss or damage
  arising from their use.
- **Deutscher Wetterdienst.** Based on data from Deutscher Wetterdienst (DWD), ICON model.
  DWD licenses its open spatial data under CC BY 4.0; that this covers the ICON output used
  here (through Open-Meteo) is our reading of DWD's legal notice, which does not name
  ICON.
- **NOAA / NCEP.** GFS data from the U.S. National Oceanic and Atmospheric Administration
  are in the public domain. Their use here does not imply endorsement by NOAA, and the
  derived forecasts are not official NOAA products.

## This dataset

The curation, the data dictionary, the documentation and the Horizonte forecasts are
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The licence
choice is the author's decision D4 in the repository's `docs/dataset/DESIGN.md`.
