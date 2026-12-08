# Ficha técnica: cacimbas_d5

- **Artefato**: `cacimbas_d5`, sha256 `2933c4a717cdadeab0136ec7a2a954818a1dae361b0c2841b2c41cef7e009618`, criado em 2026-11-06T19:25:44.549733+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-06 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23280
- **Features**: 20 (sha256 `30764cce49be6cc1604cedf091c045d3dddad08f61a6bdcf216ad006f7e20a97`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`
- **Hash dos dados de treino**: `fbe6f4dcffeac7e2869af42a656f8dad2876d54db27ccddbee4380fde7da0c07`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `8768f2bce6f0bb36f910a2bedfb7ae2d4525f84f`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa (cobertura sem semente de calibração: só informativa))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `65a4c3a6429b`
- RMSE da mediana: candidato 16.72 MW, ativo 16.78 MW, variação -0,3 % (IC 95 % -1,7 % a +0,5 %)
- CRPS central: candidato 7.35 MW, ativo 7.39 MW, variação -0,6 % (IC 95 % -2,1 % a -0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.266 (0.190, 0.307), ativo 0.264 (0.187, 0.303)
- Cobertura q10-q90 calibrada do candidato: 0.842 (IC 95 % 0.747 a 0.928, 600 horas; faixa aceita [0.7, 0.9]) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.391, ativo 0.375 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.

## Procedência da ficha

- Ficha gerada do artefato já treinado (`render_production_cards.py`).
- Campos que o treino não registrou: nenhum.
