# Ficha técnica: sol_points

- **Artefato**: `sol_points`, sha256 `290783bbd70041f78028d6bdc96d356b784dcb80cd8b7f3a9688d83cc949df00`, criado em 2026-11-06T19:29:38.506979+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23087
- **Features**: 87 (sha256 `37594599e53067c99b7d5454ba9b1da1695b1da5eac6da8f0cf0f87a579de40f`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_juazeiro`, `nwp_wind_speed_100m_juazeiro`, `nwp_cloud_cover_juazeiro`, `nwp_temperature_2m_juazeiro`, `nwp_shortwave_radiation_next_juazeiro`, `nwp_shortwave_radiation_petrolina`, `nwp_wind_speed_100m_petrolina`, `nwp_cloud_cover_petrolina`, `nwp_temperature_2m_petrolina`, `nwp_shortwave_radiation_next_petrolina`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`, `nwp_ifs_shortwave_radiation_juazeiro`, `nwp_ifs_wind_speed_100m_juazeiro`, `nwp_ifs_cloud_cover_juazeiro`, `nwp_ifs_temperature_2m_juazeiro`, `nwp_ifs_shortwave_radiation_next_juazeiro`, `nwp_ifs_shortwave_radiation_petrolina`, `nwp_ifs_wind_speed_100m_petrolina`, `nwp_ifs_cloud_cover_petrolina`, `nwp_ifs_temperature_2m_petrolina`, `nwp_ifs_shortwave_radiation_next_petrolina`, `nwp_ifs_shortwave_radiation_caetite`, `nwp_ifs_wind_speed_100m_caetite`, `nwp_ifs_cloud_cover_caetite`, `nwp_ifs_temperature_2m_caetite`, `nwp_ifs_shortwave_radiation_next_caetite`, `nwp_icon_shortwave_radiation_juazeiro`, `nwp_icon_wind_speed_100m_juazeiro`, `nwp_icon_cloud_cover_juazeiro`, `nwp_icon_temperature_2m_juazeiro`, `nwp_icon_shortwave_radiation_next_juazeiro`, `nwp_icon_shortwave_radiation_petrolina`, `nwp_icon_wind_speed_100m_petrolina`, `nwp_icon_cloud_cover_petrolina`, `nwp_icon_temperature_2m_petrolina`, `nwp_icon_shortwave_radiation_next_petrolina`, `nwp_icon_shortwave_radiation_caetite`, `nwp_icon_wind_speed_100m_caetite`, `nwp_icon_cloud_cover_caetite`, `nwp_icon_temperature_2m_caetite`, `nwp_icon_shortwave_radiation_next_caetite`, `nwp_shortwave_radiation_sidx_n`, `nwp_shortwave_radiation_next_sidx_n`, `nwp_cloud_cover_sidx_n`, `nwp_shortwave_radiation_sidx_c`, `nwp_shortwave_radiation_next_sidx_c`, `nwp_cloud_cover_sidx_c`, `nwp_shortwave_radiation_sidx_s`, `nwp_shortwave_radiation_next_sidx_s`, `nwp_cloud_cover_sidx_s`, `nwp_ifs_shortwave_radiation_sidx_n`, `nwp_ifs_shortwave_radiation_next_sidx_n`, `nwp_ifs_cloud_cover_sidx_n`, `nwp_ifs_shortwave_radiation_sidx_c`, `nwp_ifs_shortwave_radiation_next_sidx_c`, `nwp_ifs_cloud_cover_sidx_c`, `nwp_ifs_shortwave_radiation_sidx_s`, `nwp_ifs_shortwave_radiation_next_sidx_s`, `nwp_ifs_cloud_cover_sidx_s`, `nwp_icon_shortwave_radiation_sidx_n`, `nwp_icon_shortwave_radiation_next_sidx_n`, `nwp_icon_cloud_cover_sidx_n`, `nwp_icon_shortwave_radiation_sidx_c`, `nwp_icon_shortwave_radiation_next_sidx_c`, `nwp_icon_cloud_cover_sidx_c`, `nwp_icon_shortwave_radiation_sidx_s`, `nwp_icon_shortwave_radiation_next_sidx_s`, `nwp_icon_cloud_cover_sidx_s`
- **Hash dos dados de treino**: `90adcf343aea8c91b862c2584f15447532f5f70790f924e61a4f2dc3b0de1fb6`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `bff52490ed4bf9e9734ec459ebb9743affba0efe`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `e5cba705e83b`
- RMSE da mediana: candidato 1012.74 MW, ativo 1012.74 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 289.53 MW, ativo 289.53 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.455 (0.379, 0.564), ativo 0.455 (0.379, 0.564)
- Cobertura q10-q90 calibrada do candidato: 0.764 (IC 95 % 0.645 a 0.834, 403 horas; faixa aceita [0.7, 0.9])
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.738, ativo 0.738 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
