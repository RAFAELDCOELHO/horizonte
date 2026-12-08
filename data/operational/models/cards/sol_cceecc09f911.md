# Ficha técnica: sol

- **Artefato**: `sol`, sha256 `cceecc09f911686330c88a044bacb49091312e83b07513efe59478124773e7cf`, criado em 2026-11-06T16:38:53.585473+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23087
- **Features**: 60 (sha256 `dc2096477604beefcab54d4b3bbe217f7a78fe46b7576beca85411eb58820032`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_juazeiro`, `nwp_wind_speed_100m_juazeiro`, `nwp_cloud_cover_juazeiro`, `nwp_temperature_2m_juazeiro`, `nwp_shortwave_radiation_next_juazeiro`, `nwp_shortwave_radiation_petrolina`, `nwp_wind_speed_100m_petrolina`, `nwp_cloud_cover_petrolina`, `nwp_temperature_2m_petrolina`, `nwp_shortwave_radiation_next_petrolina`, `nwp_shortwave_radiation_caetite`, `nwp_wind_speed_100m_caetite`, `nwp_cloud_cover_caetite`, `nwp_temperature_2m_caetite`, `nwp_shortwave_radiation_next_caetite`, `nwp_ifs_shortwave_radiation_juazeiro`, `nwp_ifs_wind_speed_100m_juazeiro`, `nwp_ifs_cloud_cover_juazeiro`, `nwp_ifs_temperature_2m_juazeiro`, `nwp_ifs_shortwave_radiation_next_juazeiro`, `nwp_ifs_shortwave_radiation_petrolina`, `nwp_ifs_wind_speed_100m_petrolina`, `nwp_ifs_cloud_cover_petrolina`, `nwp_ifs_temperature_2m_petrolina`, `nwp_ifs_shortwave_radiation_next_petrolina`, `nwp_ifs_shortwave_radiation_caetite`, `nwp_ifs_wind_speed_100m_caetite`, `nwp_ifs_cloud_cover_caetite`, `nwp_ifs_temperature_2m_caetite`, `nwp_ifs_shortwave_radiation_next_caetite`, `nwp_icon_shortwave_radiation_juazeiro`, `nwp_icon_wind_speed_100m_juazeiro`, `nwp_icon_cloud_cover_juazeiro`, `nwp_icon_temperature_2m_juazeiro`, `nwp_icon_shortwave_radiation_next_juazeiro`, `nwp_icon_shortwave_radiation_petrolina`, `nwp_icon_wind_speed_100m_petrolina`, `nwp_icon_cloud_cover_petrolina`, `nwp_icon_temperature_2m_petrolina`, `nwp_icon_shortwave_radiation_next_petrolina`, `nwp_icon_shortwave_radiation_caetite`, `nwp_icon_wind_speed_100m_caetite`, `nwp_icon_cloud_cover_caetite`, `nwp_icon_temperature_2m_caetite`, `nwp_icon_shortwave_radiation_next_caetite`
- **Hash dos dados de treino**: `3bb25a882ce952accd3353201461d500596383f29d6f9170decddd75fa60c3c5`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `3579bcbbcb84f230c56a6af02a468528baa7ef58`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou só por rede, 429 ou cota do Open-Meteo, sem veredito, e o refit rodou mesmo assim (run 42253093875)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.15, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `6eeff6ab8b24`
- RMSE da mediana: candidato 938.73 MW, ativo 938.73 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 277.68 MW, ativo 277.68 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.495 (0.428, 0.593), ativo 0.495 (0.428, 0.593)
- Cobertura q10-q90 calibrada do candidato: 0.782 (IC 95 % 0.663 a 0.849, 403 horas; faixa aceita [0.7, 0.9])
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.730, ativo 0.730 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
