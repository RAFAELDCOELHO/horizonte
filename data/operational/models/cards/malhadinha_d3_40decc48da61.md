# Ficha técnica: malhadinha_d3

- **Artefato**: `malhadinha_d3`, sha256 `40decc48da61ad7130a7e14ab3d980101632bfc7c2d43827b88adb6d3bbfae16`, criado em 2026-12-03T07:37:24.038446+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-09 00:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 23838
- **Features**: 30 (sha256 `fe3c31a868fa2fa8aa09c4179371a96cfee3df5c029117681eb3d8f19879ab59`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`, `nwp_ifs_shortwave_radiation_malhadinha`, `nwp_ifs_wind_speed_100m_malhadinha`, `nwp_ifs_cloud_cover_malhadinha`, `nwp_ifs_temperature_2m_malhadinha`, `nwp_ifs_shortwave_radiation_next_malhadinha`, `nwp_icon_shortwave_radiation_malhadinha`, `nwp_icon_wind_speed_100m_malhadinha`, `nwp_icon_cloud_cover_malhadinha`, `nwp_icon_temperature_2m_malhadinha`, `nwp_icon_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `36f6896c95531e5d39f16e4a4dbe459de8c6d4c27926352166886c5452966f4d`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `2f51b5d7056abf33e25af3d043c4b38cb21bd01c`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou sem divergência confirmada (rede, 429 ou cota do Open-Meteo, erro de setup, relatório ausente ou D-7 não confirmado em D-8), sem veredito, e o refit rodou mesmo assim (run 47045055928)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.16, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa (cobertura sem semente de calibração: só informativa); AVISO: mediana P(y ≤ q50) do candidato 0.407 fora de 0,45 a 0,55 e pior que a do ativo (0.411))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1464 horas); ativo `8947b53ea1de`
- RMSE da mediana: candidato 3.94 MW, ativo 3.93 MW, variação +0,1 % (IC 95 % -1,2 % a +1,8 %)
- CRPS central: candidato 1.72 MW, ativo 1.71 MW, variação +0,3 % (IC 95 % -1,1 % a +2,2 %)
- Skill vs persistência (IC 95 %): candidato 0.251 (0.194, 0.307), ativo 0.251 (0.198, 0.307)
- Cobertura q10-q90 calibrada do candidato: 0.811 (IC 95 % 0.735 a 0.876, 1368 horas; faixa aceita [0.7, 0.9]; nominal 0.80) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.407, ativo 0.411 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): NÃO atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
