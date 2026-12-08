# Ficha técnica: malhadinha_gfs

- **Artefato**: `malhadinha_gfs`, sha256 `741efe844f05b5c7a4e7f9b71220225c8977de7ee0434a9fcd81626d01bfa609`, criado em 2026-12-03T06:59:06.288948+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-02 00:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 24096
- **Features**: 20 (sha256 `c2c9c89938b1af61751583ead537d308b6d16c955414680b11c2092a8815d8a7`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `410ac3b1bdd980fb1b245093aeb2be7e56ac483295db28706b9e1fcd40d03e28`
- **Hiperparâmetros**: colsample_bytree=1.0, deterministic=True, early_stopping={'days': 28, 'rounds': 50, 'max': 1000}, force_row_wise=True, learning_rate=0.05, min_child_samples=150, n_estimators=300, num_leaves=4, quantiles=[0.1, 0.5, 0.9], random_state=0, reg_lambda=0.0, subsample=0.7, subsample_freq=1, trees={'0.1': 867, '0.5': 257, '0.9': 217}, verbose=-1
- **Git SHA do código**: `e4e3202a8367a62245885a74c4807cef69c52d1e`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou sem divergência confirmada (rede, 429 ou cota do Open-Meteo, erro de setup, relatório ausente ou D-7 não confirmado em D-8), sem veredito, e o refit rodou mesmo assim (run 47045055928)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.16, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1464 horas); ativo `d7fbc0d1dbcf`
- RMSE da mediana: candidato 3.78 MW, ativo 3.78 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 1.66 MW, ativo 1.66 MW, variação +0,0 % (IC 95 % -0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.247 (0.216, 0.287), ativo 0.247 (0.216, 0.287)
- Cobertura q10-q90 calibrada do candidato: 0.779 (IC 95 % 0.745 a 0.830, 1464 horas; faixa aceita [0.7, 0.9]; nominal 0.80)
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.418, ativo 0.418 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
