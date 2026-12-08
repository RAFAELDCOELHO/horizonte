# Ficha técnica: cacimbas_d3

- **Artefato**: `cacimbas_d3`, sha256 `c501413a28eeaed4d75084fd475c990ba0bbe7cb07f58373a24c9193e40e9d95`, criado em 2026-12-03T07:37:18.914095+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-09 00:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 23838
- **Features**: 30 (sha256 `70e9d78a69eebf3cffd6285f5f79c04df47743e5a8e077953a85eada537a1731`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`, `nwp_ifs_shortwave_radiation_cacimbas`, `nwp_ifs_wind_speed_100m_cacimbas`, `nwp_ifs_cloud_cover_cacimbas`, `nwp_ifs_temperature_2m_cacimbas`, `nwp_ifs_shortwave_radiation_next_cacimbas`, `nwp_icon_shortwave_radiation_cacimbas`, `nwp_icon_wind_speed_100m_cacimbas`, `nwp_icon_cloud_cover_cacimbas`, `nwp_icon_temperature_2m_cacimbas`, `nwp_icon_shortwave_radiation_next_cacimbas`
- **Hash dos dados de treino**: `9ddf5cd4c0e2301ad8af2a67c56af233965401a9b11b4ed74dfa11a7e0132cda`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `2f51b5d7056abf33e25af3d043c4b38cb21bd01c`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou sem divergência confirmada (rede, 429 ou cota do Open-Meteo, erro de setup, relatório ausente ou D-7 não confirmado em D-8), sem veredito, e o refit rodou mesmo assim (run 47045055928)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.16, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa (cobertura sem semente de calibração: só informativa))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1464 horas); ativo `6f013e808c1a`
- RMSE da mediana: candidato 15.65 MW, ativo 16.01 MW, variação -2,2 % (IC 95 % -3,5 % a -0,7 %)
- CRPS central: candidato 7.09 MW, ativo 7.21 MW, variação -1,7 % (IC 95 % -2,4 % a -0,7 %)
- Skill vs persistência (IC 95 %): candidato 0.293 (0.241, 0.314), ativo 0.277 (0.220, 0.303)
- Cobertura q10-q90 calibrada do candidato: 0.813 (IC 95 % 0.764 a 0.854, 1368 horas; faixa aceita [0.7, 0.9]; nominal 0.80) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.404, ativo 0.380 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
