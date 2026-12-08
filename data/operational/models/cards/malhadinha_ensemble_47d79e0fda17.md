# Ficha técnica: malhadinha_ensemble

- **Artefato**: `malhadinha_ensemble`, sha256 `47d79e0fda17b8ddca2e768002c5d971e072f6ba04c92f12c0c9d434c4b63b0b`, criado em 2026-11-06T16:54:50.453405+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23087
- **Features**: 20 (sha256 `34bee8cf79ed057b18cc6ddf7391e0a891eb40df531d12fd587b66e26426174b`): `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`, `nwp_ifs_shortwave_radiation_malhadinha`, `nwp_ifs_wind_speed_100m_malhadinha`, `nwp_ifs_cloud_cover_malhadinha`, `nwp_ifs_temperature_2m_malhadinha`, `nwp_ifs_shortwave_radiation_next_malhadinha`, `nwp_icon_shortwave_radiation_malhadinha`, `nwp_icon_wind_speed_100m_malhadinha`, `nwp_icon_cloud_cover_malhadinha`, `nwp_icon_temperature_2m_malhadinha`, `nwp_icon_shortwave_radiation_next_malhadinha`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`
- **Hash dos dados de treino**: `2bb038b2abb05483e832db20510460ad7501f3c78df29a3f371ad663676791c4`
- **Hiperparâmetros**: blend_w=0.8, cfg_ae={'w': [0.849, 1.686, 0.465], 'w_win': 1.0, 'k': 150, 'hw': 2, 'center': 'median'}, cfg_nhits={'length': 168, 'stride': 3, 'lr': 0.003, 'wd': 0.01, 'dropout': 0.1, 'batch': 64, 'max_epochs': 60, 'patience': 10, 'seeds': 3, 'hidden': 64, 'layers': 2, 'pools': [12, 4, 1], 'freqs': [8, 4, 1]}, cfg_tft={'length': 96, 'stride': 24, 'lr': 0.001, 'wd': 0.0001, 'dropout': 0.3, 'batch': 64, 'max_epochs': 60, 'patience': 10, 'seeds': 3, 'd': 32, 'heads': 2}
- **Git SHA do código**: `ce079bc9185eee665faaa5e15a2862d70c1ab828`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou só por rede, 429 ou cota do Open-Meteo, sem veredito, e o refit rodou mesmo assim (run 42253093875)
- **Bibliotecas**: numpy 2.5.4, pandas 3.0.6, python 3.12.15, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: rejected (crps (piora significativa, limite inferior +0.31%))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `edd5e5c3bd30`
- RMSE da mediana: candidato 3.32 MW, ativo 3.31 MW, variação +0,2 % (IC 95 % -0,4 % a +1,1 %)
- CRPS central: candidato 1.45 MW, ativo 1.44 MW, variação +0,7 % (IC 95 % +0,3 % a +1,2 %)
- Skill vs persistência (IC 95 %): candidato 0.347 (0.286, 0.397), ativo 0.348 (0.291, 0.396)
- Cobertura q10-q90 calibrada do candidato: 0.840 (IC 95 % 0.816 a 0.874, 744 horas; faixa aceita [0.7, 0.9])
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.465, ativo 0.472 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%
- Shadow do portão por membro (reaproveitado = o próprio artefato ativo, com os mesmos dados de treino, configuração, corte e versões, não retreinado): ae retreinado: o artefato ativo não registra train_data_sha256; nhits retreinado: o artefato ativo não registra train_data_sha256; tft retreinado: o artefato ativo não registra train_data_sha256

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
