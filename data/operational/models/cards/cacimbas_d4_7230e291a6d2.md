# Ficha técnica: cacimbas_d4

- **Artefato**: `cacimbas_d4`, sha256 `7230e291a6d206bcf50d503643a90d02ef69639d96ae06d0d907c6fcbc66e2c7`, criado em 2026-11-06T19:25:43.890435+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-10 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23171
- **Features**: 25 (sha256 `3998770c87749858aef054f8ac05cd566547a5c4ad2769365772f0e7a91a588f`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`, `nwp_ifs_shortwave_radiation_cacimbas`, `nwp_ifs_wind_speed_100m_cacimbas`, `nwp_ifs_cloud_cover_cacimbas`, `nwp_ifs_temperature_2m_cacimbas`, `nwp_ifs_shortwave_radiation_next_cacimbas`
- **Hash dos dados de treino**: `1a1c62ce4dfcfe386e8c63d8ed741959379925113dfeb1726d6748c530f181c2`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `8768f2bce6f0bb36f910a2bedfb7ae2d4525f84f`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa (cobertura sem semente de calibração: só informativa); AVISO: mediana P(y ≤ q50) do candidato 0.388 fora de 0,45 a 0,55 e pior que a do ativo (0.391))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `40ce7d3736b7`
- RMSE da mediana: candidato 16.02 MW, ativo 16.23 MW, variação -1,3 % (IC 95 % -2,6 % a +1,3 %)
- CRPS central: candidato 7.09 MW, ativo 7.16 MW, variação -1,0 % (IC 95 % -2,2 % a +0,5 %)
- Skill vs persistência (IC 95 %): candidato 0.283 (0.221, 0.338), ativo 0.274 (0.218, 0.339)
- Cobertura q10-q90 calibrada do candidato: 0.885 (IC 95 % 0.816 a 0.933, 624 horas; faixa aceita [0.7, 0.9]) [sem semente de calibração: só informativa]
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.388, ativo 0.391 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): NÃO atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.

## Procedência da ficha

- Ficha gerada do artefato já treinado (`render_production_cards.py`).
- Campos que o treino não registrou: nenhum.
