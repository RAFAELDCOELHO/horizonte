# Ficha técnica: cacimbas

- **Artefato**: `cacimbas`, sha256 `338496e6ac326020049988ff136df838ebd0aa1c2dbf7a3ea6ba02783248e269`, criado em 2026-10-14T19:41:26.820628+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-09-30 23:00:00-03:00 (mês de emissão 2026-10-01)
- **Treino (alvos)**: não registrado no treino
- **Linhas de treino**: não registrado no treino
- **Features**: 30 (sha256 `70e9d78a69eebf3cffd6285f5f79c04df47743e5a8e077953a85eada537a1731`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`, `nwp_ifs_shortwave_radiation_cacimbas`, `nwp_ifs_wind_speed_100m_cacimbas`, `nwp_ifs_cloud_cover_cacimbas`, `nwp_ifs_temperature_2m_cacimbas`, `nwp_ifs_shortwave_radiation_next_cacimbas`, `nwp_icon_shortwave_radiation_cacimbas`, `nwp_icon_wind_speed_100m_cacimbas`, `nwp_icon_cloud_cover_cacimbas`, `nwp_icon_temperature_2m_cacimbas`, `nwp_icon_shortwave_radiation_next_cacimbas`
- **Hash dos dados de treino**: `não registrado no treino`
- **Hiperparâmetros**: colsample_bytree=1.0, learning_rate=0.05, min_child_samples=150, num_leaves=4, reg_lambda=0.0, subsample=0.7, subsample_freq=1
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
- Campos que o treino não registrou: train_target_start, train_target_end, n_rows, train_data_sha256, git_sha, libs, promotion.
