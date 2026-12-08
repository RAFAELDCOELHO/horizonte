# Ficha técnica: cacimbas_d2_gfs

- **Artefato**: `cacimbas_d2_gfs`, sha256 `60e2386b57a724b0eb4392ceeed16219f18574e42e5f92676e32cd08e6ec6114`, criado em 2026-11-06T19:25:43.088349+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-03 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23352
- **Features**: 20 (sha256 `30764cce49be6cc1604cedf091c045d3dddad08f61a6bdcf216ad006f7e20a97`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`
- **Hash dos dados de treino**: `ab063a3724f850d48dc3b7f26724b6645b8c1aa97b0f27e0d3e631a19884b6ca`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `8768f2bce6f0bb36f910a2bedfb7ae2d4525f84f`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa (cobertura sem semente de calibração: só informativa))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `261bfdee5cbc`
- RMSE da mediana: candidato 16.40 MW, ativo 16.15 MW, variação +1,6 % (IC 95 % -1,1 % a +4,2 %)
- CRPS central: candidato 7.14 MW, ativo 7.04 MW, variação +1,4 % (IC 95 % -0,2 % a +3,6 %)
- Skill vs persistência (IC 95 %): candidato 0.274 (0.207, 0.323), ativo 0.285 (0.212, 0.336)
- Cobertura q10-q90 calibrada do candidato: 0.833 (IC 95 % 0.731 a 0.903, 672 horas; faixa aceita [0.7, 0.9]) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.413, ativo 0.397 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.

## Procedência da ficha

- Ficha gerada do artefato já treinado (`render_production_cards.py`).
- Campos que o treino não registrou: nenhum.
