# Ficha técnica: sol

- **Artefato**: `sol`, sha256 `6eeff6ab8b2414ddfeee289b3043d7fddc1634991c00b848b35af8abe346b53e`, criado em 2026-10-14T20:37:14.197028+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-09-30 23:00:00-03:00 (mês de emissão 2026-10-01)
- **Treino (alvos)**: não registrado no treino
- **Linhas de treino**: não registrado no treino
- **Features**: 60 (sha256 `dc2096477604beefcab54d4b3bbe217f7a78fe46b7576beca85411eb58820032`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_juazeiro`, `nwp_wind_speed_100m_juazeiro`, `nwp_cloud_cover_juazeiro`, `nwp_temperature_2m_juazeiro`, `nwp_shortwave_radiation_next_juazeiro`, `nwp_shortwave_radiation_petrolina`, `nwp_wind_speed_100m_petrolina`, `nwp_cloud_cover_petrolina`, `nwp_temperature_2m_petrolina`, `nwp_shortwave_radiation_next_petrolina`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`, `nwp_ifs_shortwave_radiation_juazeiro`, `nwp_ifs_wind_speed_100m_juazeiro`, `nwp_ifs_cloud_cover_juazeiro`, `nwp_ifs_temperature_2m_juazeiro`, `nwp_ifs_shortwave_radiation_next_juazeiro`, `nwp_ifs_shortwave_radiation_petrolina`, `nwp_ifs_wind_speed_100m_petrolina`, `nwp_ifs_cloud_cover_petrolina`, `nwp_ifs_temperature_2m_petrolina`, `nwp_ifs_shortwave_radiation_next_petrolina`, `nwp_ifs_shortwave_radiation_caetite`, `nwp_ifs_wind_speed_100m_caetite`, `nwp_ifs_cloud_cover_caetite`, `nwp_ifs_temperature_2m_caetite`, `nwp_ifs_shortwave_radiation_next_caetite`, `nwp_icon_shortwave_radiation_juazeiro`, `nwp_icon_wind_speed_100m_juazeiro`, `nwp_icon_cloud_cover_juazeiro`, `nwp_icon_temperature_2m_juazeiro`, `nwp_icon_shortwave_radiation_next_juazeiro`, `nwp_icon_shortwave_radiation_petrolina`, `nwp_icon_wind_speed_100m_petrolina`, `nwp_icon_cloud_cover_petrolina`, `nwp_icon_temperature_2m_petrolina`, `nwp_icon_shortwave_radiation_next_petrolina`, `nwp_icon_shortwave_radiation_caetite`, `nwp_icon_wind_speed_100m_caetite`, `nwp_icon_cloud_cover_caetite`, `nwp_icon_temperature_2m_caetite`, `nwp_icon_shortwave_radiation_next_caetite`
- **Hash dos dados de treino**: `não registrado no treino`
- **Hiperparâmetros**: não registrado no treino
- **Git SHA do código**: `não registrado no treino`
- **Bibliotecas**: não registrado no treino

## Avaliação do gate de promoção

- **Decisão de promoção**: não registrado no treino

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.

## Procedência da ficha

- Ficha gerada do artefato já treinado (`render_production_cards.py`).
- Campos que o treino não registrou: train_target_start, train_target_end, n_rows, train_data_sha256, hyperparameters, git_sha, libs, promotion.
