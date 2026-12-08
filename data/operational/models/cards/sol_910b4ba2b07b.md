# Ficha técnica: sol

- **Artefato**: `sol`, sha256 `910b4ba2b07b705ccbd9607318214e9160ae0b78b9a3ff839e25a16e98b89ab4`, criado em 2026-12-03T06:37:07.184693+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 23807
- **Features**: 60 (sha256 `dc2096477604beefcab54d4b3bbe217f7a78fe46b7576beca85411eb58820032`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_juazeiro`, `nwp_wind_speed_100m_juazeiro`, `nwp_cloud_cover_juazeiro`, `nwp_temperature_2m_juazeiro`, `nwp_shortwave_radiation_next_juazeiro`, `nwp_shortwave_radiation_petrolina`, `nwp_wind_speed_100m_petrolina`, `nwp_cloud_cover_petrolina`, `nwp_temperature_2m_petrolina`, `nwp_shortwave_radiation_next_petrolina`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`, `nwp_ifs_shortwave_radiation_juazeiro`, `nwp_ifs_wind_speed_100m_juazeiro`, `nwp_ifs_cloud_cover_juazeiro`, `nwp_ifs_temperature_2m_juazeiro`, `nwp_ifs_shortwave_radiation_next_juazeiro`, `nwp_ifs_shortwave_radiation_petrolina`, `nwp_ifs_wind_speed_100m_petrolina`, `nwp_ifs_cloud_cover_petrolina`, `nwp_ifs_temperature_2m_petrolina`, `nwp_ifs_shortwave_radiation_next_petrolina`, `nwp_ifs_shortwave_radiation_caetite`, `nwp_ifs_wind_speed_100m_caetite`, `nwp_ifs_cloud_cover_caetite`, `nwp_ifs_temperature_2m_caetite`, `nwp_ifs_shortwave_radiation_next_caetite`, `nwp_icon_shortwave_radiation_juazeiro`, `nwp_icon_wind_speed_100m_juazeiro`, `nwp_icon_cloud_cover_juazeiro`, `nwp_icon_temperature_2m_juazeiro`, `nwp_icon_shortwave_radiation_next_juazeiro`, `nwp_icon_shortwave_radiation_petrolina`, `nwp_icon_wind_speed_100m_petrolina`, `nwp_icon_cloud_cover_petrolina`, `nwp_icon_temperature_2m_petrolina`, `nwp_icon_shortwave_radiation_next_petrolina`, `nwp_icon_shortwave_radiation_caetite`, `nwp_icon_wind_speed_100m_caetite`, `nwp_icon_cloud_cover_caetite`, `nwp_icon_temperature_2m_caetite`, `nwp_icon_shortwave_radiation_next_caetite`
- **Hash dos dados de treino**: `828f65f1f4139d86faef4ad3dca921fd9d924a677ed27ad0975e20e509f78b8e`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `838f29448fb1b87dca630f129355b9787e298e44`
- **Guarda de skew do refit**: passou (run 47045055928)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.16, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa; AVISO: mediana P(y ≤ q50) do candidato 0.749 fora de 0,45 a 0,55 e pior que a do ativo (0.744))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1464 horas); ativo `60a5972269fa`
- RMSE da mediana: candidato 937.23 MW, ativo 913.05 MW, variação +2,6 % (IC 95 % -0,3 % a +4,8 %)
- CRPS central: candidato 275.62 MW, ativo 275.11 MW, variação +0,2 % (IC 95 % -2,1 % a +2,2 %)
- Skill vs persistência (IC 95 %): candidato 0.461 (0.385, 0.526), ativo 0.475 (0.406, 0.532)
- Cobertura q10-q90 calibrada do candidato: 0.782 (IC 95 % 0.719 a 0.837, 793 horas; faixa aceita [0.7, 0.9]; nominal 0.80)
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.749, ativo 0.744 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): NÃO atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
