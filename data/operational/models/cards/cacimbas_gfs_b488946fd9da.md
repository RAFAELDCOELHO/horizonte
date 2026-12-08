# Ficha técnica: cacimbas_gfs

- **Artefato**: `cacimbas_gfs`, sha256 `b488946fd9da3d82a290b817cd9e35e4fb67011213c2e76b55fa9cc0ac4020f0`, criado em 2026-12-03T06:46:56.339821+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-02 00:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 24096
- **Features**: 20 (sha256 `30764cce49be6cc1604cedf091c045d3dddad08f61a6bdcf216ad006f7e20a97`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`
- **Hash dos dados de treino**: `93dcb48b76c1abf54f148dffa8536240fc437336511964bc29bb47a30da5f0f1`
- **Hiperparâmetros**: colsample_bytree=1.0, deterministic=True, early_stopping={'days': 28, 'rounds': 50, 'max': 1000}, force_row_wise=True, learning_rate=0.05, min_child_samples=150, n_estimators=300, num_leaves=4, quantiles=[0.1, 0.5, 0.9], random_state=0, reg_lambda=0.0, subsample=0.7, subsample_freq=1, trees={'0.1': 705, '0.5': 172, '0.9': 48}, verbose=-1
- **Git SHA do código**: `e4e3202a8367a62245885a74c4807cef69c52d1e`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou sem divergência confirmada (rede, 429 ou cota do Open-Meteo, erro de setup, relatório ausente ou D-7 não confirmado em D-8), sem veredito, e o refit rodou mesmo assim (run 47045055928)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.16, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1464 horas); ativo `9297c8cf0cfa`
- RMSE da mediana: candidato 16.01 MW, ativo 16.01 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 7.16 MW, ativo 7.16 MW, variação +0,0 % (IC 95 % -0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.297 (0.249, 0.343), ativo 0.297 (0.249, 0.343)
- Cobertura q10-q90 calibrada do candidato: 0.766 (IC 95 % 0.723 a 0.805, 1464 horas; faixa aceita [0.7, 0.9]; nominal 0.80)
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.442, ativo 0.442 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
