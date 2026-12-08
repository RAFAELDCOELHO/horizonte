# Ficha técnica: sol_gfs

- **Artefato**: `sol_gfs`, sha256 `f8952b1dd6a1adb3919bd09c91d151c6c319b49ec070c415f43e398675f73ced`, criado em 2026-11-06T16:38:56.990594+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-02 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23376
- **Features**: 30 (sha256 `42b7759ecdd2883a6eb2d04399bb928986cb35f76683e1694904aca9ab4ceb48`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_juazeiro`, `nwp_wind_speed_100m_juazeiro`, `nwp_cloud_cover_juazeiro`, `nwp_temperature_2m_juazeiro`, `nwp_shortwave_radiation_next_juazeiro`, `nwp_shortwave_radiation_petrolina`, `nwp_wind_speed_100m_petrolina`, `nwp_cloud_cover_petrolina`, `nwp_temperature_2m_petrolina`, `nwp_shortwave_radiation_next_petrolina`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`
- **Hash dos dados de treino**: `600256ef3a8bb099d65cfaae28b571eb65baf1e5a6ca3ec3346a6078e540c147`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `3579bcbbcb84f230c56a6af02a468528baa7ef58`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou só por rede, 429 ou cota do Open-Meteo, sem veredito, e o refit rodou mesmo assim (run 42253093875)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `fe7bbc7c630b`
- RMSE da mediana: candidato 985.35 MW, ativo 985.35 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 288.91 MW, ativo 288.91 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.469 (0.403, 0.579), ativo 0.469 (0.403, 0.579)
- Cobertura q10-q90 calibrada do candidato: 0.747 (IC 95 % 0.648 a 0.826, 403 horas; faixa aceita [0.7, 0.9])
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.733, ativo 0.733 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
