# Ficha técnica: malhadinha_d4

- **Artefato**: `malhadinha_d4`, sha256 `1b333289e7db353300e8549f8e3b24f90638400248e8a7f75f64a7407a93af56`, criado em 2026-11-06T19:25:46.344202+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-10 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23171
- **Features**: 25 (sha256 `1cbaeb910ea90790e834d50a8bc8107f3f95493be9dc5a47a13b78c5912074b5`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`, `nwp_ifs_shortwave_radiation_malhadinha`, `nwp_ifs_wind_speed_100m_malhadinha`, `nwp_ifs_cloud_cover_malhadinha`, `nwp_ifs_temperature_2m_malhadinha`, `nwp_ifs_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `af2a79e2e0959425406edd7ea3fe6ac88a884f8556d4366d9f3a3916f1fcc77a`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `8768f2bce6f0bb36f910a2bedfb7ae2d4525f84f`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa (cobertura sem semente de calibração: só informativa))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `e7525e7ba0d8`
- RMSE da mediana: candidato 4.18 MW, ativo 4.16 MW, variação +0,4 % (IC 95 % -0,6 % a +2,0 %)
- CRPS central: candidato 1.81 MW, ativo 1.83 MW, variação -1,0 % (IC 95 % -2,5 % a +0,6 %)
- Skill vs persistência (IC 95 %): candidato 0.220 (0.136, 0.300), ativo 0.223 (0.138, 0.307)
- Cobertura q10-q90 calibrada do candidato: 0.878 (IC 95 % 0.798 a 0.957, 624 horas; faixa aceita [0.7, 0.9]) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.238, ativo 0.237 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.

## Procedência da ficha

- Ficha gerada do artefato já treinado (`render_production_cards.py`).
- Campos que o treino não registrou: nenhum.
