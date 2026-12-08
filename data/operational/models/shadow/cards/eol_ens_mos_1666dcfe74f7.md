# Ficha técnica: eol_ens_mos

- **Artefato**: `eol_ens_mos`, sha256 `1666dcfe74f7d9fb5ff8d2f9230440d7e037e1af2e749d5c8c4e871ba66ead2c`, criado em 2026-11-06T19:29:15.197331+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23087
- **Features**: 77 (sha256 `e4fa564333e0329105e04fc3fe624aa48bb59e208d34e75bdac763c7490dc0c4`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_fortaleza`, `nwp_wind_speed_100m_fortaleza`, `nwp_cloud_cover_fortaleza`, `nwp_temperature_2m_fortaleza`, `nwp_shortwave_radiation_next_fortaleza`, `nwp_shortwave_radiation_mossoro`, `nwp_wind_speed_100m_mossoro`, `nwp_cloud_cover_mossoro`, `nwp_temperature_2m_mossoro`, `nwp_shortwave_radiation_next_mossoro`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`, `nwp_ifs_shortwave_radiation_fortaleza`, `nwp_ifs_wind_speed_100m_fortaleza`, `nwp_ifs_cloud_cover_fortaleza`, `nwp_ifs_temperature_2m_fortaleza`, `nwp_ifs_shortwave_radiation_next_fortaleza`, `nwp_ifs_shortwave_radiation_mossoro`, `nwp_ifs_wind_speed_100m_mossoro`, `nwp_ifs_cloud_cover_mossoro`, `nwp_ifs_temperature_2m_mossoro`, `nwp_ifs_shortwave_radiation_next_mossoro`, `nwp_ifs_shortwave_radiation_caetite`, `nwp_ifs_wind_speed_100m_caetite`, `nwp_ifs_cloud_cover_caetite`, `nwp_ifs_temperature_2m_caetite`, `nwp_ifs_shortwave_radiation_next_caetite`, `nwp_icon_shortwave_radiation_fortaleza`, `nwp_icon_wind_speed_100m_fortaleza`, `nwp_icon_cloud_cover_fortaleza`, `nwp_icon_temperature_2m_fortaleza`, `nwp_icon_shortwave_radiation_next_fortaleza`, `nwp_icon_shortwave_radiation_mossoro`, `nwp_icon_wind_speed_100m_mossoro`, `nwp_icon_cloud_cover_mossoro`, `nwp_icon_temperature_2m_mossoro`, `nwp_icon_shortwave_radiation_next_mossoro`, `nwp_icon_shortwave_radiation_caetite`, `nwp_icon_wind_speed_100m_caetite`, `nwp_icon_cloud_cover_caetite`, `nwp_icon_temperature_2m_caetite`, `nwp_icon_shortwave_radiation_next_caetite`, `ens_mean_fortaleza`, `ens_p10_fortaleza`, `ens_p90_fortaleza`, `ens_sd_fortaleza`, `ens_mean_mossoro`, `ens_p10_mossoro`, `ens_p90_mossoro`, `ens_sd_mossoro`, `ens_mean_caetite`, `ens_p10_caetite`, `ens_p90_caetite`, `ens_sd_caetite`, `mos_mean`, `mos_p10`, `mos_p50`, `mos_p90`, `mos_sd`
- **Hash dos dados de treino**: `52f40da1fd0dadb06538873b9a608922a31da1c1cc881a578ea001c5e26a6b39`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `0318327791bd5209a4cac7dd5e76b95890c85772`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem portão: as colunas mos_* dependem da curva do mês)

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
