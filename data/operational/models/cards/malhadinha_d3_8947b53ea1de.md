# Ficha técnica: malhadinha_d3

- **Artefato**: `malhadinha_d3`, sha256 `8947b53ea1de0a6664b11fe908197cdd1c43d0d48056d16b4082b3289257a725`, criado em 2026-11-06T19:25:45.855879+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-09 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23118
- **Features**: 30 (sha256 `fe3c31a868fa2fa8aa09c4179371a96cfee3df5c029117681eb3d8f19879ab59`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`, `nwp_ifs_shortwave_radiation_malhadinha`, `nwp_ifs_wind_speed_100m_malhadinha`, `nwp_ifs_cloud_cover_malhadinha`, `nwp_ifs_temperature_2m_malhadinha`, `nwp_ifs_shortwave_radiation_next_malhadinha`, `nwp_icon_shortwave_radiation_malhadinha`, `nwp_icon_wind_speed_100m_malhadinha`, `nwp_icon_cloud_cover_malhadinha`, `nwp_icon_temperature_2m_malhadinha`, `nwp_icon_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `b8bb6c7b88c73e102b94266dd648dccb63a374dc16bd08aa7c37a759b07e2b68`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `8768f2bce6f0bb36f910a2bedfb7ae2d4525f84f`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa (cobertura sem semente de calibração: só informativa))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `3fd217c713c8`
- RMSE da mediana: candidato 3.83 MW, ativo 3.74 MW, variação +2,6 % (IC 95 % -0,5 % a +5,5 %)
- CRPS central: candidato 1.69 MW, ativo 1.67 MW, variação +1,0 % (IC 95 % -2,0 % a +3,4 %)
- Skill vs persistência (IC 95 %): candidato 0.254 (0.173, 0.306), ativo 0.272 (0.197, 0.312)
- Cobertura q10-q90 calibrada do candidato: 0.900 (IC 95 % 0.824 a 0.960, 648 horas; faixa aceita [0.7, 0.9]) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.300, ativo 0.294 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.

## Procedência da ficha

- Ficha gerada do artefato já treinado (`render_production_cards.py`).
- Campos que o treino não registrou: nenhum.
