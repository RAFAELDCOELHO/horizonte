# Ficha técnica: malhadinha_d3_gfs

- **Artefato**: `malhadinha_d3_gfs`, sha256 `59a7fa7f6dd05cea01f1955218f3d0543d72c800b1722f2a8d6be3d446fe35e3`, criado em 2026-11-06T19:25:46.108529+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-04 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23328
- **Features**: 20 (sha256 `c2c9c89938b1af61751583ead537d308b6d16c955414680b11c2092a8815d8a7`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `b59358c3469be9385cdac9a65a1cd17cff07acd77a54fa016b362532dec9ae53`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `8768f2bce6f0bb36f910a2bedfb7ae2d4525f84f`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: rejected (crps (piora significativa, limite inferior +0.04%))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `e9779141d593`
- RMSE da mediana: candidato 3.89 MW, ativo 3.92 MW, variação -0,9 % (IC 95 % -2,1 % a +1,2 %)
- CRPS central: candidato 1.72 MW, ativo 1.70 MW, variação +1,3 % (IC 95 % +0,0 % a +3,1 %)
- Skill vs persistência (IC 95 %): candidato 0.243 (0.169, 0.289), ativo 0.237 (0.165, 0.288)
- Cobertura q10-q90 calibrada do candidato: 0.870 (IC 95 % 0.784 a 0.952, 648 horas; faixa aceita [0.7, 0.9]) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.360, ativo 0.351 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
