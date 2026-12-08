# Ficha técnica: malhadinha_d3_gfs

- **Artefato**: `malhadinha_d3_gfs`, sha256 `e9779141d593451d4a275038b17132e8fc03bf677f0662755a0a1f8dc51dc564`, criado em 2026-10-14T20:14:16.351067+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-09-30 23:00:00-03:00 (mês de emissão 2026-10-01)
- **Treino (alvos)**: não registrado no treino
- **Linhas de treino**: não registrado no treino
- **Features**: 20 (sha256 `c2c9c89938b1af61751583ead537d308b6d16c955414680b11c2092a8815d8a7`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `não registrado no treino`
- **Hiperparâmetros**: não registrado no treino
- **Git SHA do código**: `não registrado no treino`
- **Guarda de skew do refit**: não registrada (artefato salvo antes do registro da guarda)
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
