# Ficha técnica: malhadinha_gfs

- **Artefato**: `malhadinha_gfs`, sha256 `d7fbc0d1dbcf5ae3d937d1c00d7e65aee959eff24ba0e964f35439a5edb8ff37`, criado em 2026-11-06T19:07:15.967921+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-02 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23376
- **Features**: 20 (sha256 `c2c9c89938b1af61751583ead537d308b6d16c955414680b11c2092a8815d8a7`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `eaeb3c3ac8f28fcd2fc1e01d3b6a44bdbe9104c62b829de272ac5d7090d69ea4`
- **Hiperparâmetros**: colsample_bytree=1.0, deterministic=True, early_stopping={'days': 28, 'max': 1000, 'rounds': 50}, force_row_wise=True, learning_rate=0.05, min_child_samples=150, n_estimators=300, num_leaves=4, quantiles=[0.1, 0.5, 0.9], random_state=0, reg_lambda=0.0, subsample=0.7, subsample_freq=1, trees={'0.1': 1100, '0.5': 168, '0.9': 195}, verbose=-1
- **Git SHA do código**: `299fae481a21dbb1897883fa589844e410494805`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `9f93c8cd717d`
- RMSE da mediana: candidato 3.75 MW, ativo 3.75 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 1.66 MW, ativo 1.66 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.262 (0.229, 0.312), ativo 0.262 (0.229, 0.312)
- Cobertura q10-q90 calibrada do candidato: 0.797 (IC 95 % 0.755 a 0.868, 744 horas; faixa aceita [0.7, 0.9])
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.445, ativo 0.445 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.

## Procedência da ficha

- Ficha gerada do artefato já treinado (`render_production_cards.py`).
- Campos que o treino não registrou: nenhum.
