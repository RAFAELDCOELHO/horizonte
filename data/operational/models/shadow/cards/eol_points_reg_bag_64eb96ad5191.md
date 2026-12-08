# Ficha técnica: eol_points_reg_bag

- **Artefato**: `eol_points_reg_bag`, sha256 `64eb96ad51911bf6c421ec4a9ecb7f73fe7f3b9af0e1c9703276f004c55e7464`, criado em 2026-11-06T19:28:42.616937+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23087
- **Features**: 69 (sha256 `41c4b81d22c8de83dc11c158820f519981aa487a389d220b95fb761d10ac0efa`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_fortaleza`, `nwp_wind_speed_100m_fortaleza`, `nwp_cloud_cover_fortaleza`, `nwp_temperature_2m_fortaleza`, `nwp_shortwave_radiation_next_fortaleza`, `nwp_shortwave_radiation_mossoro`, `nwp_wind_speed_100m_mossoro`, `nwp_cloud_cover_mossoro`, `nwp_temperature_2m_mossoro`, `nwp_shortwave_radiation_next_mossoro`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`, `nwp_ifs_shortwave_radiation_fortaleza`, `nwp_ifs_wind_speed_100m_fortaleza`, `nwp_ifs_cloud_cover_fortaleza`, `nwp_ifs_temperature_2m_fortaleza`, `nwp_ifs_shortwave_radiation_next_fortaleza`, `nwp_ifs_shortwave_radiation_mossoro`, `nwp_ifs_wind_speed_100m_mossoro`, `nwp_ifs_cloud_cover_mossoro`, `nwp_ifs_temperature_2m_mossoro`, `nwp_ifs_shortwave_radiation_next_mossoro`, `nwp_ifs_shortwave_radiation_caetite`, `nwp_ifs_wind_speed_100m_caetite`, `nwp_ifs_cloud_cover_caetite`, `nwp_ifs_temperature_2m_caetite`, `nwp_ifs_shortwave_radiation_next_caetite`, `nwp_icon_shortwave_radiation_fortaleza`, `nwp_icon_wind_speed_100m_fortaleza`, `nwp_icon_cloud_cover_fortaleza`, `nwp_icon_temperature_2m_fortaleza`, `nwp_icon_shortwave_radiation_next_fortaleza`, `nwp_icon_shortwave_radiation_mossoro`, `nwp_icon_wind_speed_100m_mossoro`, `nwp_icon_cloud_cover_mossoro`, `nwp_icon_temperature_2m_mossoro`, `nwp_icon_shortwave_radiation_next_mossoro`, `nwp_icon_shortwave_radiation_caetite`, `nwp_icon_wind_speed_100m_caetite`, `nwp_icon_cloud_cover_caetite`, `nwp_icon_temperature_2m_caetite`, `nwp_icon_shortwave_radiation_next_caetite`, `nwp_wind_speed_100m_idx_n`, `nwp_wind_speed_100m_idx_c`, `nwp_wind_speed_100m_idx_s`, `nwp_ifs_wind_speed_100m_idx_n`, `nwp_ifs_wind_speed_100m_idx_c`, `nwp_ifs_wind_speed_100m_idx_s`, `nwp_icon_wind_speed_100m_idx_n`, `nwp_icon_wind_speed_100m_idx_c`, `nwp_icon_wind_speed_100m_idx_s`
- **Hash dos dados de treino**: `f10d4e86319b49d234ab7b63adfdab90ceee961f390838c1be149670fe19f0eb`
- **Hiperparâmetros**: colsample_bytree=0.7, deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=40, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `e9edb657572efe9b7fb562d421a055b109d99b5e`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem portão: o portão carregaria o artefato ativo como um modelo só (o membro de semente 0), não a média servida)

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
