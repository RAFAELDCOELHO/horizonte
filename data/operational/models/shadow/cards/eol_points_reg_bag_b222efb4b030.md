# Ficha técnica: eol_points_reg_bag

- **Artefato**: `eol_points_reg_bag`, sha256 `b222efb4b030840f12f4881f927ad6bd1e881d8244a39bcc9c10bedbb02bfff2`, criado em 2026-10-24T21:01:26.008228+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-09-30 23:00:00-03:00 (mês de emissão 2026-10-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-09-30 23:00:00-03:00
- **Linhas de treino**: 22343
- **Features**: 69 (sha256 `41c4b81d22c8de83dc11c158820f519981aa487a389d220b95fb761d10ac0efa`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_fortaleza`, `nwp_wind_speed_100m_fortaleza`, `nwp_cloud_cover_fortaleza`, `nwp_temperature_2m_fortaleza`, `nwp_shortwave_radiation_next_fortaleza`, `nwp_shortwave_radiation_mossoro`, `nwp_wind_speed_100m_mossoro`, `nwp_cloud_cover_mossoro`, `nwp_temperature_2m_mossoro`, `nwp_shortwave_radiation_next_mossoro`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`, `nwp_ifs_shortwave_radiation_fortaleza`, `nwp_ifs_wind_speed_100m_fortaleza`, `nwp_ifs_cloud_cover_fortaleza`, `nwp_ifs_temperature_2m_fortaleza`, `nwp_ifs_shortwave_radiation_next_fortaleza`, `nwp_ifs_shortwave_radiation_mossoro`, `nwp_ifs_wind_speed_100m_mossoro`, `nwp_ifs_cloud_cover_mossoro`, `nwp_ifs_temperature_2m_mossoro`, `nwp_ifs_shortwave_radiation_next_mossoro`, `nwp_ifs_shortwave_radiation_caetite`, `nwp_ifs_wind_speed_100m_caetite`, `nwp_ifs_cloud_cover_caetite`, `nwp_ifs_temperature_2m_caetite`, `nwp_ifs_shortwave_radiation_next_caetite`, `nwp_icon_shortwave_radiation_fortaleza`, `nwp_icon_wind_speed_100m_fortaleza`, `nwp_icon_cloud_cover_fortaleza`, `nwp_icon_temperature_2m_fortaleza`, `nwp_icon_shortwave_radiation_next_fortaleza`, `nwp_icon_shortwave_radiation_mossoro`, `nwp_icon_wind_speed_100m_mossoro`, `nwp_icon_cloud_cover_mossoro`, `nwp_icon_temperature_2m_mossoro`, `nwp_icon_shortwave_radiation_next_mossoro`, `nwp_icon_shortwave_radiation_caetite`, `nwp_icon_wind_speed_100m_caetite`, `nwp_icon_cloud_cover_caetite`, `nwp_icon_temperature_2m_caetite`, `nwp_icon_shortwave_radiation_next_caetite`, `nwp_wind_speed_100m_idx_n`, `nwp_wind_speed_100m_idx_c`, `nwp_wind_speed_100m_idx_s`, `nwp_ifs_wind_speed_100m_idx_n`, `nwp_ifs_wind_speed_100m_idx_c`, `nwp_ifs_wind_speed_100m_idx_s`, `nwp_icon_wind_speed_100m_idx_n`, `nwp_icon_wind_speed_100m_idx_c`, `nwp_icon_wind_speed_100m_idx_s`
- **Hash dos dados de treino**: `38854f2bca5f29a29aba55c10276d37904f81ad9b941229b8b19b356ddd69f37`
- **Hiperparâmetros**: colsample_bytree=0.7, deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=40, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `475695f16241880ed7301248c959cc6e91cf3c5d`
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, python 3.12.13

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem portão: o portão carregaria o artefato ativo como um modelo só (o membro de semente 0), não a média servida)

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
