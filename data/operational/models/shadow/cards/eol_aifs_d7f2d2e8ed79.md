# Ficha técnica: eol_aifs

- **Artefato**: `eol_aifs`, sha256 `d7f2d2e8ed79f2f670f645123970da4d3a94b89cb1ce44ca3e2152ff9f8b38af`, criado em 2026-11-06T19:27:47.208564+00:00
- **Treino (início das emissões)**: 2025-02-19; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2025-02-20 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 14694
- **Features**: 75 (sha256 `92dc49339297afc8cb1d62d0a243d435bdcfae5d14bc2d33507aa306591b29b3`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_fortaleza`, `nwp_wind_speed_100m_fortaleza`, `nwp_cloud_cover_fortaleza`, `nwp_temperature_2m_fortaleza`, `nwp_shortwave_radiation_next_fortaleza`, `nwp_shortwave_radiation_mossoro`, `nwp_wind_speed_100m_mossoro`, `nwp_cloud_cover_mossoro`, `nwp_temperature_2m_mossoro`, `nwp_shortwave_radiation_next_mossoro`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`, `nwp_ifs_shortwave_radiation_fortaleza`, `nwp_ifs_wind_speed_100m_fortaleza`, `nwp_ifs_cloud_cover_fortaleza`, `nwp_ifs_temperature_2m_fortaleza`, `nwp_ifs_shortwave_radiation_next_fortaleza`, `nwp_ifs_shortwave_radiation_mossoro`, `nwp_ifs_wind_speed_100m_mossoro`, `nwp_ifs_cloud_cover_mossoro`, `nwp_ifs_temperature_2m_mossoro`, `nwp_ifs_shortwave_radiation_next_mossoro`, `nwp_ifs_shortwave_radiation_caetite`, `nwp_ifs_wind_speed_100m_caetite`, `nwp_ifs_cloud_cover_caetite`, `nwp_ifs_temperature_2m_caetite`, `nwp_ifs_shortwave_radiation_next_caetite`, `nwp_icon_shortwave_radiation_fortaleza`, `nwp_icon_wind_speed_100m_fortaleza`, `nwp_icon_cloud_cover_fortaleza`, `nwp_icon_temperature_2m_fortaleza`, `nwp_icon_shortwave_radiation_next_fortaleza`, `nwp_icon_shortwave_radiation_mossoro`, `nwp_icon_wind_speed_100m_mossoro`, `nwp_icon_cloud_cover_mossoro`, `nwp_icon_temperature_2m_mossoro`, `nwp_icon_shortwave_radiation_next_mossoro`, `nwp_icon_shortwave_radiation_caetite`, `nwp_icon_wind_speed_100m_caetite`, `nwp_icon_cloud_cover_caetite`, `nwp_icon_temperature_2m_caetite`, `nwp_icon_shortwave_radiation_next_caetite`, `nwp_aifs_shortwave_radiation_fortaleza`, `nwp_aifs_wind_speed_100m_fortaleza`, `nwp_aifs_cloud_cover_fortaleza`, `nwp_aifs_temperature_2m_fortaleza`, `nwp_aifs_shortwave_radiation_next_fortaleza`, `nwp_aifs_shortwave_radiation_mossoro`, `nwp_aifs_wind_speed_100m_mossoro`, `nwp_aifs_cloud_cover_mossoro`, `nwp_aifs_temperature_2m_mossoro`, `nwp_aifs_shortwave_radiation_next_mossoro`, `nwp_aifs_shortwave_radiation_caetite`, `nwp_aifs_wind_speed_100m_caetite`, `nwp_aifs_cloud_cover_caetite`, `nwp_aifs_temperature_2m_caetite`, `nwp_aifs_shortwave_radiation_next_caetite`
- **Hash dos dados de treino**: `111e7ddd21a3b99002555199e4ca1d95748f72609fcca352c2b60c90a974207d`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `d64517830b0dde6ad09547c254dd4a92f72dc647`
- **Guarda de skew do refit**: passou (run 42273955243)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `d38a42c7b92e`
- RMSE da mediana: candidato 1745.04 MW, ativo 1745.04 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 848.32 MW, ativo 848.32 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.683 (0.578, 0.718), ativo 0.683 (0.578, 0.718)
- Cobertura q10-q90 calibrada do candidato: 0.738 (IC 95 % 0.675 a 0.824, 744 horas; faixa aceita [0.7, 0.9])
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.379, ativo 0.379 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
