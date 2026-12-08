# Ficha técnica: malhadinha_m0_gfs

- **Artefato**: `malhadinha_m0_gfs`, sha256 `a0badf68728d5a5ce76141e27d053376047211aa769edf4a5abeb94721221dd2`, criado em 2026-12-03T07:44:03.250544+00:00
- **Treino (início das emissões)**: 2024-03-01; treinado até 2026-11-30 23:00:00-03:00 (mês de emissão 2026-12-01)
- **Treino (alvos)**: 2024-03-02 07:00:00-03:00 a 2026-11-30 23:00:00-03:00
- **Linhas de treino**: 17068
- **Features**: 20 (sha256 `c2c9c89938b1af61751583ead537d308b6d16c955414680b11c2092a8815d8a7`): `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow`, `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`, `enso_oni_lag3m`, `enso_oni_lag4m`, `enso_oni_lag5m`, `enso_oni_lag6m`, `nwp_shortwave_radiation_malhadinha`, `nwp_wind_speed_100m_malhadinha`, `nwp_cloud_cover_malhadinha`, `nwp_temperature_2m_malhadinha`, `nwp_shortwave_radiation_next_malhadinha`
- **Hash dos dados de treino**: `bd9caad7f5507e1cf3e16a141f7ef536c4c310ad4c41424ce0ddf06cd678069c`
- **Hiperparâmetros**: deterministic=True, early_stopping=None, force_row_wise=True, learning_rate=0.05, min_child_samples=20, n_estimators=300, num_leaves=31, quantiles=[0.1, 0.5, 0.9], random_state=0, trees={'0.1': 300, '0.5': 300, '0.9': 300}, verbose=-1
- **Git SHA do código**: `d6bd165958b8394eee7ab693cb1c1a1c8259519a`
- **Guarda de skew do refit**: NÃO conferida: a guarda falhou sem divergência confirmada (rede, 429 ou cota do Open-Meteo, erro de setup, relatório ausente ou D-7 não confirmado em D-8), sem veredito, e o refit rodou mesmo assim (run 47045055928)
- **Bibliotecas**: lightgbm 4.7.0, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0, python 3.12.16, scikit-learn 1.9.1, scipy 1.18.1, torch 2.14.1+cpu

## Avaliação do gate de promoção

- **Decisão de promoção**: promoted (sem piora significativa e cobertura calibrada na faixa)
- Janela fora da amostra: 2026-09-30 23:00:00-03:00 a 2026-11-30 23:00:00-03:00 (61 dias, 1037 horas); ativo `7db500f6d020`
- RMSE da mediana: candidato 4.20 MW, ativo 4.20 MW, variação +0,0 % (IC 95 % +0,0 % a +0,0 %)
- CRPS central: candidato 1.83 MW, ativo 1.83 MW, variação +0,0 % (IC 95 % -0,0 % a +0,0 %)
- Skill vs persistência (IC 95 %): candidato 0.201 (0.103, 0.282), ativo 0.201 (0.103, 0.282)
- Cobertura q10-q90 calibrada do candidato: 0.778 (IC 95 % 0.736 a 0.819, 1037 horas; faixa aceita [0.7, 0.9]; nominal 0.80)
- Confiabilidade da mediana, P(y ≤ q50) na janela: candidato 0.478, ativo 0.478 (ideal 0,5; critério: dentro de 0.45 a 0.55 ou não pior que o ativo): atende (só aviso)
- Regra: rejeita se o IC 95 % inteiro da piora ficar acima de 0%

## Limitações

- Horizonte D-1: usa só observações até D-1 23:00 (UTC-3); o alvo é o do produto (D+1, D+2..D+6 ou atualização da manhã).
- O gate é uma avaliação retrospectiva (ajuste-sombra fora da amostra); o holdout prospectivo é o placar ao vivo (previsões travadas em data/forecasts).
- Métricas do gate sobre os quantis brutos do modelo, antes da correção de viés e da calibração conformal de produção.
