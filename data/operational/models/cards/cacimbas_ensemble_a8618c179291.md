# Ficha técnica: cacimbas_ensemble

- **Artefato**: `cacimbas_ensemble`, sha256 `a8618c1792915021f160e043ceef443f8675474db525ca44b98e0a2d78ffbee0`, criado em 2026-11-06T16:47:40.329602+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-10-31 23:00:00-03:00 (mês de emissão 2026-11-01)
- **Treino (alvos)**: 2024-03-07 00:00:00-03:00 a 2026-10-31 23:00:00-03:00
- **Linhas de treino**: 23087
- **Features**: 20 (sha256 `a1288ba318e221b6715c0b7a797bba758ef628b3adbcabeb63ce9ad7ba231fed`): `nwp_shortwave_radiation_cacimbas`, `nwp_wind_speed_100m_cacimbas`, `nwp_cloud_cover_cacimbas`, `nwp_temperature_2m_cacimbas`, `nwp_shortwave_radiation_next_cacimbas`, `nwp_ifs_shortwave_radiation_cacimbas`, `nwp_ifs_wind_speed_100m_cacimbas`, `nwp_ifs_cloud_cover_cacimbas`, `nwp_ifs_temperature_2m_cacimbas`, `nwp_ifs_shortwave_radiation_next_cacimbas`, `nwp_icon_shortwave_radiation_cacimbas`, `nwp_icon_wind_speed_100m_cacimbas`, `nwp_icon_cloud_cover_cacimbas`, `nwp_icon_temperature_2m_cacimbas`, `nwp_icon_shortwave_radiation_next_cacimbas`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`
- **Hash dos dados de treino**: `cac41a4228859a49eb6f6b8597a2dab5b15c38e6e1942264afe7495c044c5902`
- **Hiperparâmetros**: blend_w=0.8, cfg_ae={'w': [0.849, 1.686, 0.465], 'w_win': 1.0, 'k': 150, 'hw': 2, 'center': 'median'}, cfg_nhits={'length': 168, 'stride': 3, 'lr': 0.003, 'wd': 0.01, 'dropout': 0.1, 'batch': 64, 'max_epochs': 60, 'patience': 10, 'seeds': 3, 'hidden': 64, 'layers': 2, 'pools': [12, 4, 1], 'freqs': [8, 4, 1]}, cfg_tft={'length': 96, 'stride': 24, 'lr': 0.001, 'wd': 0.0001, 'dropout': 0.3, 'batch': 64, 'max_epochs': 60, 'patience': 10, 'seeds': 3, 'd': 32, 'heads': 2}
- **Git SHA do código**: `ce079bc9185eee665faaa5e15a2862d70c1ab828`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou só por rede, 429 ou cota do Open-Meteo, sem veredito, e o refit rodou mesmo assim (run 42253093875)
- **Bibliotecas**: numpy 2.5.4, pandas 3.0.6, python 3.12.15, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: rejected (crps (piora significativa, limite inferior +0.16%))
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-10-31 23:00:00-03:00 (31 dias, 744 horas); ativo `2d08772b89f5`
- RMSE da mediana: candidato 14.04 MW, ativo 14.07 MW, variação -0,2 % (IC 95 % -0,6 % a +0,4 %)
- CRPS central: candidato 6.35 MW, ativo 6.32 MW, variação +0,5 % (IC 95 % +0,2 % a +0,8 %)
- Skill vs persistência (IC 95 %): candidato 0.400 (0.337, 0.444), ativo 0.399 (0.337, 0.443)
- Cobertura q10-q90 calibrada do candidato: 0.797 (IC 95 % 0.739 a 0.836, 744 horas; faixa aceita [0.7, 0.9])
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.477, ativo 0.464 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%
- Shadow do portão por membro (reaproveitado = o próprio artefato ativo, com os mesmos dados de treino, configuração, corte e versões, não retreinado): ae retreinado: o artefato ativo não registra train_data_sha256; nhits retreinado: o artefato ativo não registra train_data_sha256; tft retreinado: o artefato ativo não registra train_data_sha256

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
