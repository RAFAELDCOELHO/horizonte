# Ficha técnica: malhadinha_ensemble

- **Artefato**: `malhadinha_ensemble`, sha256 `c06762d23b18cb741c1858a2fd148a769c5355cfbeda3a4dc4b6e239d0ed05b9`, criado em 2026-12-03T07:08:00.016223+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 23807
- **Features**: 20 (sha256 `34bee8cf79ed057b18cc6ddf7391e0a891eb40df531d12fd587b66e26426174b`): `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`, `nwp_ifs_shortwave_radiation_malhadinha`, `nwp_ifs_wind_speed_100m_malhadinha`, `nwp_ifs_cloud_cover_malhadinha`, `nwp_ifs_temperature_2m_malhadinha`, `nwp_ifs_shortwave_radiation_next_malhadinha`, `nwp_icon_shortwave_radiation_malhadinha`, `nwp_icon_wind_speed_100m_malhadinha`, `nwp_icon_cloud_cover_malhadinha`, `nwp_icon_temperature_2m_malhadinha`, `nwp_icon_shortwave_radiation_next_malhadinha`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`
- **Hash dos dados de treino**: `b821aceccdc8083c9bbf7eb62aaf117178ba74d713ef235b36829f41498985e8`
- **Hiperparâmetros**: blend_w=0.8, cfg_ae={'w': [0.849, 1.686, 0.465], 'w_win': 1.0, 'k': 150, 'hw': 2, 'center': 'median'}, cfg_nhits={'length': 168, 'stride': 3, 'lr': 0.003, 'wd': 0.01, 'dropout': 0.1, 'batch': 64, 'max_epochs': 60, 'patience': 10, 'seeds': 3, 'hidden': 64, 'layers': 2, 'pools': [12, 4, 1], 'freqs': [8, 4, 1]}, cfg_tft={'length': 96, 'stride': 24, 'lr': 0.001, 'wd': 0.0001, 'dropout': 0.3, 'batch': 64, 'max_epochs': 60, 'patience': 10, 'seeds': 3, 'd': 32, 'heads': 2}
- **Git SHA do código**: `e4e3202a8367a62245885a74c4807cef69c52d1e`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou sem divergência confirmada (rede, 429 ou cota do Open-Meteo, erro de setup, relatório ausente ou D-7 não confirmado em D-8), sem veredito, e o refit rodou mesmo assim (run 47045055928)
- **Bibliotecas**: numpy 2.5.4, pandas 3.0.6, python 3.12.16, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1464 horas); ativo `305035937d36`
- RMSE da mediana: candidato 3.57 MW, ativo 3.57 MW, variação -0,0 % (IC 95 % -1,1 % a +1,2 %)
- CRPS central: candidato 1.55 MW, ativo 1.54 MW, variação +0,1 % (IC 95 % -0,8 % a +1,0 %)
- Skill vs persistência (IC 95 %): candidato 0.288 (0.220, 0.352), ativo 0.288 (0.226, 0.348)
- Cobertura q10-q90 calibrada do candidato: 0.779 (IC 95 % 0.714 a 0.833, 1464 horas; faixa aceita [0.7, 0.9]; nominal 0.80)
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.492, ativo 0.495 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%
- Shadow do portão por membro (reaproveitado = o próprio artefato ativo, com os mesmos dados de treino, configuração, corte e versões, não retreinado): ae retreinado: o artefato ativo não registra train_data_sha256; nhits retreinado: o artefato ativo não registra train_data_sha256; tft retreinado: o artefato ativo não registra train_data_sha256

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
