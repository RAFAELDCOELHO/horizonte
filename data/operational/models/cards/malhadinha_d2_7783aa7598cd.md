# Ficha técnica: malhadinha_d2

- **Artefato**: `malhadinha_d2`, sha256 `7783aa7598cd20d58c41529a54e1caa5708efaa0bda721d56d778c13edc9c703`, criado em 2026-12-03T07:37:22.693420+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-08 00:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 23861
- **Features**: 30 (sha256 `fe3c31a868fa2fa8aa09c4179371a96cfee3df5c029117681eb3d8f19879ab59`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`, `nwp_ifs_shortwave_radiation_malhadinha`, `nwp_ifs_wind_speed_100m_malhadinha`, `nwp_ifs_cloud_cover_malhadinha`, `nwp_ifs_temperature_2m_malhadinha`, `nwp_ifs_shortwave_radiation_next_malhadinha`, `nwp_icon_shortwave_radiation_malhadinha`, `nwp_icon_wind_speed_100m_malhadinha`, `nwp_icon_cloud_cover_malhadinha`, `nwp_icon_temperature_2m_malhadinha`, `nwp_icon_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `afd97103b752a9ce13a2f50ac69ea735f3be19fb3b818c636337c2e3d2205fd9`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `2f51b5d7056abf33e25af3d043c4b38cb21bd01c`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou sem divergência confirmada (rede, 429 ou cota do Open-Meteo, erro de setup, relatório ausente ou D-7 não confirmado em D-8), sem veredito, e o refit rodou mesmo assim (run 47045055928)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.16, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: rejected (rmse (piora significativa, limite inferior +0.08%); crps (piora significativa, limite inferior +0.34%))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1464 horas); ativo `7ca0532a5b2a`
- RMSE da mediana: candidato 4.00 MW, ativo 3.91 MW, variação +2,3 % (IC 95 % +0,1 % a +3,5 %)
- CRPS central: candidato 1.72 MW, ativo 1.68 MW, variação +2,6 % (IC 95 % +0,3 % a +3,7 %)
- Skill vs persistência (IC 95 %): candidato 0.203 (0.138, 0.293), ativo 0.221 (0.153, 0.300)
- Cobertura q10-q90 calibrada do candidato: 0.805 (IC 95 % 0.723 a 0.872, 1392 horas; faixa aceita [0.7, 0.9]; nominal 0.80) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.443, ativo 0.469 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): NÃO atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
