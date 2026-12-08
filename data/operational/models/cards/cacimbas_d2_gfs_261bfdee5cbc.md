# Ficha técnica: cacimbas_d2_gfs

- **Artefato**: `cacimbas_d2_gfs`, sha256 `261bfdee5cbc2bdbe458e76b8bb96e43fb87b394e45a6d9eadf44c5564267cf1`, criado em 2026-10-14T20:13:13.270357+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-09-30 23:00:00-03:00 (mês de emissão 2026-10-01)
- **Treino (alvos)**: não registrado no treino
- **Linhas de treino**: não registrado no treino
- **Features**: 20 (sha256 `30764cce49be6cc1604cedf091c045d3dddad08f61a6bdcf216ad006f7e20a97`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`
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
