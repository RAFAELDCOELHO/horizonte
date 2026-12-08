# Ficha técnica: cacimbas

- **Artefato**: `cacimbas`, sha256 `adb3214459dae54677ad7ece413cea8389478f995a36416c43509a3faf0f01ff`, criado em 2026-11-06T18:55:41.039898+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23087
- **Features**: 30 (sha256 `70e9d78a69eebf3cffd6285f5f79c04df47743e5a8e077953a85eada537a1731`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`, `nwp_ifs_shortwave_radiation_cacimbas`, `nwp_ifs_wind_speed_100m_cacimbas`, `nwp_ifs_cloud_cover_cacimbas`, `nwp_ifs_temperature_2m_cacimbas`, `nwp_ifs_shortwave_radiation_next_cacimbas`, `nwp_icon_shortwave_radiation_cacimbas`, `nwp_icon_wind_speed_100m_cacimbas`, `nwp_icon_cloud_cover_cacimbas`, `nwp_icon_temperature_2m_cacimbas`, `nwp_icon_shortwave_radiation_next_cacimbas`
- **Hash dos dados de treino**: `d17c0ff81f71db525bb09eed0def9bb707870b5420a6c89455632e873bd1d695`
- **Hiperparâmetros**: colsample_bytree=1.0, deterministic=True, early_stopping={'days': 28, 'max': 1000, 'rounds': 50}, force_row_wise=True, learning_rate=0.05, min_child_samples=150, n_estimators=300, num_leaves=4, quantiles=[0.1, 0.5, 0.9], random_state=0, reg_lambda=0.0, subsample=0.7, subsample_freq=1, trees={'0.1': 666, '0.5': 447, '0.9': 161}, verbose=-1
- **Git SHA do código**: `299fae481a21dbb1897883fa589844e410494805`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `94d10cb79f85`
- RMSE da mediana: candidato 14.93 MW, ativo 14.93 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 6.70 MW, ativo 6.70 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.362 (0.307, 0.407), ativo 0.362 (0.307, 0.407)
- Cobertura q10-q90 calibrada do candidato: 0.796 (IC 95 % 0.749 a 0.823, 744 horas; faixa aceita [0.7, 0.9])
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.429, ativo 0.429 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.

## Procedência da ficha

- Ficha gerada do artefato já treinado (`render_production_cards.py`).
- Campos que o treino não registrou: nenhum.
