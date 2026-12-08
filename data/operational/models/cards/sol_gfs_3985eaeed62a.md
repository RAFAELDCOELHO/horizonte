# Ficha técnica: sol_gfs

- **Artefato**: `sol_gfs`, sha256 `3985eaeed62a982d3850b9c885d6b77facdfc2c13c15731288f3e762a7129ec2`, criado em 2026-12-03T06:37:20.898930+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-02 00:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 24096
- **Features**: 30 (sha256 `42b7759ecdd2883a6eb2d04399bb928986cb35f76683e1694904aca9ab4ceb48`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_juazeiro`, `nwp_wind_speed_100m_juazeiro`, `nwp_cloud_cover_juazeiro`, `nwp_temperature_2m_juazeiro`, `nwp_shortwave_radiation_next_juazeiro`, `nwp_shortwave_radiation_petrolina`, `nwp_wind_speed_100m_petrolina`, `nwp_cloud_cover_petrolina`, `nwp_temperature_2m_petrolina`, `nwp_shortwave_radiation_next_petrolina`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`
- **Hash dos dados de treino**: `fe40b8eb86a859895910696972d49a9defdf863d5bd44ef7c3c3dcff7bb7e203`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `838f29448fb1b87dca630f129355b9787e298e44`
- **Guarda de skew do refit**: passou (run 47045055928)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.16, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1464 horas); ativo `cb9155674f75`
- RMSE da mediana: candidato 953.29 MW, ativo 953.29 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 283.29 MW, ativo 283.29 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.451 (0.378, 0.515), ativo 0.451 (0.378, 0.515)
- Cobertura q10-q90 calibrada do candidato: 0.781 (IC 95 % 0.723 a 0.839, 793 horas; faixa aceita [0.7, 0.9]; nominal 0.80)
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.751, ativo 0.751 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
