# Métricas padrão (H89): NMAE, NRMSE, pinball e CRPS nas convenções de fora

Gerado em 2026-10-25 por `scripts/experiments/standard_metrics.py`. **Descritivo.** Não é
hipótese, não tem veredito e não entra no ledger como comparação de promoção (a linha
H89 do ledger é descritiva, como os diagnósticos H70 a H73). Serve para pôr os números
do serviço ao lado das referências externas, que usam outras convenções.

**O que é medido.** A previsão D+1 de produção (emissão das 13:00, horária) da eólica e
da solar do NE e das usinas Cacimbas e Malhadinha: as mesmas linhas, a mesma mediana
entregue e a mesma grade de 99 níveis alinhada ao intervalo entregue que
`scripts/eval_report.py` usa para a seção 4 do `paper/horizonte/FACTS.md`
(`build_series_frame` e `eligible`). Dois períodos: **desenvolvimento** (emissões
2025-01-01 a 2026-10-12, já visto por dezenas de estudos) e **prospectivo** (arquivos
travados desde 2026-10-13, n pequeno, só descritivo, sem IC).

**Definições.** Erro e = previsão − realizado (MW). Capacidade no momento: NE = curva da
ANEEL SIGA (`data/operational/aneel_siga_ne.parquet`, potência fiscalizada em operação
comercial até a data local da hora-alvo, snapshot de 2026-10-01; datas depois do
snapshot ficam com o último valor); usinas = `capacity_mw` de `config/plants.toml`
(constante). NMAE = média(|e| / cap), NRMSE = √média((e / cap)²); "% média" divide o
MAE e o RMSE pela média do realizado nas mesmas linhas. Pinball médio = média da perda
quantílica ρ_τ sobre as linhas e os níveis, com y e os quantis divididos pela
capacidade da linha: 9 níveis (0,1 a 0,9, pedido aqui) e 99 níveis (0,01 a 0,99, a grade
da GEFCom2014). CRPS completo = 2∫ρ_τ dτ sobre a grade de 99 níveis
(`crps_dense_per_obs`), dividido pela capacidade no momento e, à parte, pela capacidade
de referência fixa do backtest (NE solar 8000 MW, NE eólica 30000 MW; reproduz o FACTS
§4.2). Corte: hora com corte do ONS > 1 % da capacidade no momento (NE: corte do NE
de `restricao_coff`, `data/raw/ons_curtailment`; usinas: `cut_mw` do cache do ONS de
`scripts/ons_compare.py`); hora sem dado de corte fica fora dos dois recortes. Solar:
"horas de sol" = `clearsky_ghi > 0` (máscara do protocolo); "todas as horas" inclui a
noite, em que todos acertam o zero e as médias normalizadas caem. IC 95 %: bootstrap de
blocos móveis de 7 dias de emissão (1000 réplicas, semente 0), pareado entre as
previsões; diferenças em pontos percentuais (pp) da capacidade, negativas = nós erramos
menos.

**Referências nas mesmas linhas.** ONS `val_previsao` e `val_programado` (NE: soma dos
pontos de despacho do NE pelo mapeamento congelado da H61, `ons_compare_ne.py`; usinas:
o cache de `ons_compare.py`), média das duas meias horas. Persistência 48 h (a mesma
hora do último dia observado), climatologia hora×mês (história antes do início de cada
holdout; NE escalada pelo pico móvel de 365 dias) e NWP cru pela isotônica expansiva
mensal (não existe no prospectivo: os arquivos travados não guardam o NWP). Para uma
previsão pontual o CRPS é o MAE e o pinball médio de níveis simétricos é metade do
MAE, por isso as referências só têm as métricas pontuais.

**Ressalvas para comparar com fora.** (1) O realizado do ONS inclui o corte; as
referências estrangeiras quase nunca têm corte no alvo, por isso o recorte "sem corte"
é o mais comparável. (2) O ONS publica a previsão e o programado por volta das 19 h da
véspera, cerca de 6 h depois da nossa emissão; o `val_programado` já traz o corte
previsto e o `val_previsao` parece ser a geração potencial (ons_compare.md), então o
"com corte" desfavorece o `val_previsao`. (3) A SIGA conta usinas que não estão na
série realizada do ONS e a série do ONS não inclui a geração distribuída; a tabela de
conferência abaixo compara a SIGA com a capacidade das entidades do ONS
(`fator_capacidade_2_di`) nos dois meses em cache. (4) O desenvolvimento já foi visto; o
modelo foi escolhido olhando o mesmo período. (5) No NE, o `val_previsao` e o
`val_programado` cobrem os pontos mapeados (cobertura mínima de MW indicada em cada
série), e o cache do ONS do NE vai só até o último dia baixado.

## Conferência da capacidade: SIGA contra o ONS

| mês | SIGA solar (MW) | ONS solar (MW) | SIGA eólica (MW) | ONS eólica (MW) |
|---|---|---|---|---|
| 2025-06 | 9252 | 9326 | 31498 | 30340 |
| 2026-09 | 12147 | 11653 | 32605 | 32295 |

## Desenvolvimento (emissões 2025-01-01 a 2026-10-12, já visto)

### Resumo: nossa previsão contra o ONS, nas mesmas linhas (% da capacidade no momento)

| série | horas | recorte | dias | NMAE % cap nossa | NRMSE % cap nossa | pinball 9 / cap (%) | CRPS / cap (%) | NMAE ONS prev. | NMAE ONS prog. | NRMSE ONS prev. | NRMSE ONS prog. | nossa − prev. NRMSE (pp) | nossa − prog. NRMSE (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NE eólica | todas as horas | todas | 644 | 5.08 [4.85; 5.35] | 6.61 [6.30; 6.96] | 1.917 | 3.516 | 5.71 | 3.61 | 8.12 | 4.75 | -1.51 [-2.10; -0.85] | +1.86 [+1.50; +2.22] |
| NE eólica | todas as horas | com corte | 602 | 4.82 [4.56; 5.14] | 6.39 [6.01; 6.78] | 1.797 | 3.293 | 6.31 | 3.24 | 9.04 | 4.26 | -2.66 [-3.30; -2.01] | +2.13 [+1.71; +2.56] |
| NE eólica | todas as horas | sem corte | 461 | 5.64 [5.33; 5.99] | 7.06 [6.67; 7.47] | 2.174 | 3.987 | 4.43 | 4.40 | 5.69 | 5.67 | +1.37 [+0.95; +1.90] | +1.39 [+0.98; +1.92] |
| NE solar | horas de sol | todas | 644 | 6.71 [6.41; 7.05] | 9.03 [8.58; 9.52] | 2.599 | 4.766 | 12.67 | 5.96 | 18.22 | 8.07 | -9.19 [-10.37; -7.93] | +0.96 [+0.50; +1.33] |
| NE solar | horas de sol | com corte | 618 | 7.62 [7.23; 8.04] | 9.88 [9.34; 10.47] | 2.942 | 5.394 | 16.17 | 6.73 | 21.28 | 8.86 | -11.40 [-12.54; -10.15] | +1.03 [+0.42; +1.52] |
| NE solar | horas de sol | sem corte | 626 | 4.45 [3.99; 4.83] | 6.43 [5.89; 6.85] | 1.744 | 3.200 | 3.95 | 4.02 | 5.52 | 5.64 | +0.91 [+0.50; +1.25] | +0.79 [+0.33; +1.15] |
| NE solar | todas as horas | todas | 644 | 3.40 [3.23; 3.56] | 6.40 [6.08; 6.76] | 1.317 | 2.416 | 6.39 | 3.02 | 12.91 | 5.72 | -6.51 [-7.37; -5.60] | +0.68 [+0.36; +0.94] |
| NE solar | todas as horas | com corte | 618 | 7.62 [7.23; 8.04] | 9.88 [9.33; 10.46] | 2.941 | 5.393 | 16.16 | 6.73 | 21.28 | 8.86 | -11.40 [-12.54; -10.15] | +1.03 [+0.42; +1.52] |
| NE solar | todas as horas | sem corte | 644 | 1.04 [0.88; 1.20] | 3.06 [2.71; 3.36] | 0.410 | 0.753 | 0.93 | 0.95 | 2.63 | 2.68 | +0.43 [+0.23; +0.59] | +0.37 [+0.16; +0.55] |
| Cacimbas | todas as horas | todas | 645 | 15.98 [15.45; 16.56] | 20.44 [19.82; 21.16] | 6.158 | 11.252 | 17.33 | 16.44 | 22.88 | 21.76 | -2.44 [-3.08; -1.83] | -1.33 [-1.83; -0.81] |
| Cacimbas | todas as horas | com corte | 552 | 15.92 [14.91; 17.06] | 20.98 [19.69; 22.33] | 6.071 | 11.076 | 19.46 | 16.48 | 26.50 | 23.06 | -5.52 [-6.71; -4.28] | -2.08 [-3.26; -1.07] |
| Cacimbas | todas as horas | sem corte | 641 | 16.01 [15.54; 16.58] | 20.15 [19.56; 20.82] | 6.204 | 11.343 | 16.22 | 16.41 | 20.74 | 21.06 | -0.59 [-1.08; -0.12] | -0.91 [-1.39; -0.43] |
| Malhadinha | todas as horas | todas | 645 | 16.35 [15.65; 17.24] | 21.02 [20.21; 22.02] | 6.297 | 11.520 | 19.48 | 18.61 | 24.98 | 24.21 | -3.96 [-4.69; -3.27] | -3.19 [-3.93; -2.50] |
| Malhadinha | todas as horas | com corte | 539 | 15.57 [14.22; 17.05] | 20.86 [19.22; 22.60] | 5.856 | 10.716 | 18.21 | 14.97 | 24.71 | 21.37 | -3.85 [-5.32; -2.36] | -0.52 [-1.88; +0.83] |
| Malhadinha | todas as horas | sem corte | 641 | 16.72 [15.98; 17.60] | 21.10 [20.23; 22.10] | 6.506 | 11.901 | 20.08 | 20.33 | 25.11 | 25.45 | -4.01 [-5.09; -3.06] | -4.35 [-5.44; -3.37] |

### NE eólica

Capacidade no momento: ANEEL SIGA (curva em degrau); referência fixa 30000 MW. cobertura_mw_minima: 1.0; ultimo_dia_xprev: 2026-10-18; dias_xprev: 746

#### todas as horas (capacidade média 31958.2 MW; horas com corte 10464, sem corte 4950, sem dado de corte 0)

Nossa previsão e as referências simples, nas mesmas linhas:

646 dias, 15414 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 5.08 [4.83; 5.34] | 6.61 [6.28; 6.95] | 13.57 | 17.62 | 1622.41 | 2106.88 | +578.47 |
| persistência 48 h | 7.88 [7.41; 8.40] | 10.70 [9.98; 11.40] | 21.08 | 28.63 | 2520.77 | 3422.59 | -6.73 |
| climatologia hora×mês | 9.79 [9.23; 10.31] | 12.34 [11.71; 12.99] | 26.16 | 33.02 | 3128.16 | 3947.98 | +989.22 |
| NWP cru (isotônica) | 9.96 [9.44; 10.45] | 12.53 [11.88; 13.15] | 26.66 | 33.60 | 3187.60 | 4016.94 | +199.47 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 1.917 | 1.775 | 3.515 | 3.739 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

644 dias, 15366 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 5.08 [4.85; 5.35] | 6.61 [6.30; 6.96] | 13.57 | 17.62 | 1622.75 | 2108.14 | +582.08 |
| ONS val_previsao | 5.71 [5.32; 6.14] | 8.12 [7.47; 8.74] | 15.26 | 21.74 | 1824.95 | 2600.29 | +981.44 |
| ONS val_programado | 3.61 [3.42; 3.80] | 4.75 [4.49; 4.99] | 9.65 | 12.72 | 1154.07 | 1521.55 | +15.67 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (644 dias) | -0.62 [-1.04; -0.17] | -1.51 [-2.10; -0.85] | +1.47 [+1.22; +1.75] | +1.86 [+1.50; +2.22] | 1.917 | 1.775 | 3.516 | 3.740 |
| com corte (602 dias) | -1.49 [-1.96; -1.01] | -2.66 [-3.30; -2.01] | +1.59 [+1.29; +1.91] | +2.13 [+1.71; +2.56] | 1.797 | 1.662 | 3.293 | 3.506 |
| sem corte (461 dias) | +1.21 [+0.86; +1.61] | +1.37 [+0.95; +1.90] | +1.24 [+0.89; +1.65] | +1.39 [+0.98; +1.92] | 2.174 | 2.013 | 3.987 | 4.235 |

Com corte:

602 dias, 10440 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 4.82 [4.56; 5.14] | 6.39 [6.01; 6.78] | 12.19 | 16.12 | 1540.03 | 2036.82 | +546.59 |
| ONS val_previsao | 6.31 [5.81; 6.84] | 9.04 [8.34; 9.79] | 15.98 | 22.93 | 2019.03 | 2897.31 | +1371.50 |
| ONS val_programado | 3.24 [3.07; 3.42] | 4.26 [4.04; 4.51] | 8.20 | 10.79 | 1036.11 | 1364.10 | -27.07 |

Sem corte:

461 dias, 4926 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 5.64 [5.33; 5.99] | 7.06 [6.67; 7.47] | 17.07 | 21.38 | 1798.04 | 2251.84 | +657.31 |
| ONS val_previsao | 4.43 [4.14; 4.69] | 5.69 [5.29; 6.04] | 13.42 | 17.25 | 1413.62 | 1816.82 | +154.77 |
| ONS val_programado | 4.40 [4.11; 4.66] | 5.67 [5.26; 6.02] | 13.33 | 17.19 | 1404.07 | 1810.55 | +106.23 |

Por ano (IC 95 %):

| ano | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025 | 362 | 5.26 [4.88; 5.66] | 5.56 | 3.50 | 6.83 [6.32; 7.35] | 7.88 | 4.63 | -0.30 [-0.87; +0.23] | -1.05 [-1.84; -0.29] | 2.000 | 3.669 |
| 2026 | 282 | 4.85 [4.53; 5.13] | 5.89 | 3.75 | 6.31 [5.87; 6.66] | 8.42 | 4.92 | -1.03 [-1.69; -0.38] | -2.11 [-3.07; -1.06] | 1.809 | 3.316 |

Por mês (sem IC):

| mês | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 30 | 6.49 | 4.35 | 4.10 | 8.37 | 5.40 | 5.11 | +2.14 | +2.97 | 2.519 | 4.613 |
| 2025-02 | 27 | 6.53 | 8.19 | 3.34 | 8.22 | 11.08 | 4.44 | -1.67 | -2.87 | 2.475 | 4.528 |
| 2025-03 | 30 | 5.20 | 4.70 | 3.73 | 6.33 | 6.19 | 5.05 | +0.50 | +0.15 | 2.101 | 3.856 |
| 2025-04 | 30 | 6.28 | 4.04 | 4.05 | 7.55 | 5.32 | 5.15 | +2.24 | +2.23 | 2.387 | 4.376 |
| 2025-05 | 31 | 4.88 | 5.79 | 3.20 | 6.37 | 8.14 | 4.05 | -0.91 | -1.77 | 1.950 | 3.576 |
| 2025-06 | 30 | 4.56 | 4.81 | 2.99 | 6.15 | 7.10 | 3.87 | -0.26 | -0.96 | 1.732 | 3.171 |
| 2025-07 | 31 | 4.83 | 5.17 | 2.81 | 6.32 | 7.72 | 3.58 | -0.34 | -1.39 | 1.696 | 3.106 |
| 2025-08 | 31 | 4.94 | 6.10 | 2.79 | 6.46 | 8.97 | 3.58 | -1.16 | -2.51 | 1.692 | 3.091 |
| 2025-09 | 30 | 3.90 | 5.82 | 2.85 | 5.04 | 8.60 | 3.75 | -1.92 | -3.56 | 1.379 | 2.527 |
| 2025-10 | 31 | 4.60 | 7.61 | 3.20 | 6.41 | 10.41 | 4.33 | -3.01 | -4.00 | 1.700 | 3.122 |
| 2025-11 | 30 | 6.22 | 5.54 | 4.28 | 7.91 | 7.50 | 5.87 | +0.67 | +0.40 | 2.454 | 4.531 |
| 2025-12 | 31 | 4.89 | 4.83 | 4.63 | 6.29 | 6.08 | 5.90 | +0.05 | +0.22 | 1.998 | 3.680 |
| 2026-01 | 31 | 4.54 | 4.60 | 3.89 | 5.98 | 5.74 | 4.97 | -0.06 | +0.23 | 1.836 | 3.369 |
| 2026-02 | 28 | 5.84 | 4.30 | 4.20 | 7.42 | 5.73 | 5.64 | +1.54 | +1.70 | 2.270 | 4.169 |
| 2026-03 | 31 | 5.00 | 4.21 | 4.03 | 6.20 | 5.23 | 5.13 | +0.79 | +0.97 | 1.887 | 3.453 |
| 2026-04 | 27 | 4.67 | 4.45 | 3.70 | 6.06 | 5.80 | 4.72 | +0.22 | +0.26 | 1.801 | 3.307 |
| 2026-05 | 31 | 4.89 | 6.34 | 4.42 | 6.08 | 8.38 | 5.43 | -1.45 | -2.30 | 1.784 | 3.267 |
| 2026-06 | 30 | 4.41 | 6.28 | 4.25 | 5.72 | 8.77 | 5.69 | -1.87 | -3.05 | 1.618 | 2.968 |
| 2026-07 | 31 | 5.51 | 6.22 | 3.31 | 7.17 | 9.24 | 4.49 | -0.71 | -2.07 | 1.932 | 3.544 |
| 2026-08 | 31 | 4.49 | 7.92 | 3.20 | 6.05 | 11.22 | 4.02 | -3.43 | -5.17 | 1.583 | 2.890 |
| 2026-09 | 30 | 4.40 | 7.69 | 3.09 | 5.93 | 10.91 | 4.12 | -3.29 | -4.98 | 1.625 | 2.967 |
| 2026-10 | 12 | 4.77 | 7.31 | 3.05 | 6.21 | 11.31 | 4.27 | -2.53 | -5.10 | 1.760 | 3.223 |

### NE solar

Capacidade no momento: ANEEL SIGA (curva em degrau); referência fixa 8000 MW. cobertura_mw_minima: 0.9823; ultimo_dia_xprev: 2026-10-18; dias_xprev: 746

#### horas de sol (capacidade média 10485.6 MW; horas com corte 5518, sem corte 2220, sem dado de corte 0)

Nossa previsão e as referências simples, nas mesmas linhas:

646 dias, 7738 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 6.71 [6.38; 7.02] | 9.02 [8.55; 9.49] | 16.55 | 22.24 | 697.62 | 937.62 | +43.54 |
| persistência 48 h | 11.31 [10.76; 11.85] | 15.66 [14.82; 16.42] | 28.15 | 39.26 | 1186.46 | 1655.13 | -9.44 |
| climatologia hora×mês | 11.86 [11.17; 12.61] | 16.54 [15.64; 17.49] | 29.27 | 40.87 | 1234.00 | 1722.90 | +821.05 |
| NWP cru (isotônica) | 12.65 [12.22; 13.08] | 15.51 [15.01; 15.97] | 31.34 | 38.53 | 1321.10 | 1624.12 | -217.62 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 2.598 | 2.405 | 4.765 | 6.188 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

644 dias, 7714 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 6.71 [6.41; 7.05] | 9.03 [8.58; 9.52] | 16.58 | 22.28 | 698.45 | 938.60 | +44.73 |
| ONS val_previsao | 12.67 [11.72; 13.63] | 18.22 [16.99; 19.38] | 31.58 | 45.78 | 1330.70 | 1928.96 | +1020.42 |
| ONS val_programado | 5.96 [5.70; 6.30] | 8.07 [7.68; 8.54] | 14.69 | 19.84 | 618.91 | 835.85 | +140.89 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (644 dias) | -5.96 [-6.98; -4.96] | -9.19 [-10.37; -7.93] | +0.76 [+0.40; +1.02] | +0.96 [+0.50; +1.33] | 2.599 | 2.406 | 4.766 | 6.191 |
| com corte (618 dias) | -8.54 [-9.60; -7.46] | -11.40 [-12.54; -10.15] | +0.89 [+0.40; +1.29] | +1.03 [+0.42; +1.52] | 2.942 | 2.723 | 5.394 | 7.036 |
| sem corte (626 dias) | +0.50 [+0.22; +0.73] | +0.91 [+0.50; +1.25] | +0.43 [+0.13; +0.68] | +0.79 [+0.33; +1.15] | 1.744 | 1.616 | 3.200 | 4.086 |

Com corte:

618 dias, 5505 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 7.62 [7.23; 8.04] | 9.88 [9.34; 10.47] | 17.01 | 22.00 | 796.21 | 1030.12 | +92.40 |
| ONS val_previsao | 16.17 [15.10; 17.21] | 21.28 [20.04; 22.39] | 36.35 | 48.17 | 1701.93 | 2255.13 | +1480.46 |
| ONS val_programado | 6.73 [6.38; 7.19] | 8.86 [8.35; 9.45] | 14.99 | 19.64 | 701.95 | 919.64 | +254.46 |

Sem corte:

626 dias, 2209 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 4.45 [3.99; 4.83] | 6.43 [5.89; 6.85] | 14.93 | 21.58 | 454.82 | 657.25 | -74.07 |
| ONS val_previsao | 3.95 [3.65; 4.26] | 5.52 [5.15; 5.90] | 13.32 | 18.57 | 405.55 | 565.61 | -126.04 |
| ONS val_programado | 4.02 [3.70; 4.35] | 5.64 [5.24; 6.05] | 13.53 | 18.92 | 411.98 | 576.27 | -142.16 |

Por ano (IC 95 %):

| ano | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025 | 362 | 7.00 [6.53; 7.47] | 12.95 | 6.24 | 9.42 [8.75; 10.10] | 18.59 | 8.43 | -5.95 [-7.47; -4.73] | -9.16 [-10.87; -7.72] | 2.726 | 5.000 |
| 2026 | 282 | 6.34 [5.97; 6.67] | 12.30 | 5.58 | 8.48 [7.99; 8.95] | 17.72 | 7.56 | -5.96 [-7.14; -4.45] | -9.24 [-10.77; -7.19] | 2.430 | 4.455 |

Por mês (sem IC):

| mês | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 30 | 7.94 | 7.63 | 6.38 | 10.96 | 11.04 | 8.82 | +0.32 | -0.08 | 3.125 | 5.744 |
| 2025-02 | 27 | 10.31 | 12.59 | 7.35 | 12.81 | 18.27 | 10.43 | -2.28 | -5.46 | 3.950 | 7.232 |
| 2025-03 | 30 | 6.37 | 8.52 | 6.74 | 8.30 | 12.16 | 8.93 | -2.15 | -3.87 | 2.678 | 4.915 |
| 2025-04 | 30 | 7.92 | 8.96 | 7.06 | 10.37 | 13.15 | 9.55 | -1.05 | -2.78 | 3.031 | 5.556 |
| 2025-05 | 31 | 7.49 | 14.10 | 5.58 | 9.67 | 19.37 | 7.25 | -6.61 | -9.70 | 2.911 | 5.343 |
| 2025-06 | 30 | 6.59 | 13.74 | 6.39 | 8.90 | 18.68 | 8.67 | -7.14 | -9.78 | 2.637 | 4.852 |
| 2025-07 | 31 | 7.00 | 16.84 | 6.37 | 9.42 | 22.81 | 8.22 | -9.84 | -13.39 | 2.661 | 4.872 |
| 2025-08 | 31 | 6.56 | 20.21 | 5.69 | 9.48 | 26.40 | 7.51 | -13.65 | -16.92 | 2.509 | 4.607 |
| 2025-09 | 30 | 6.09 | 17.13 | 6.53 | 8.30 | 22.57 | 8.76 | -11.03 | -14.27 | 2.451 | 4.509 |
| 2025-10 | 31 | 6.23 | 15.91 | 5.58 | 8.24 | 21.86 | 7.43 | -9.68 | -13.63 | 2.353 | 4.314 |
| 2025-11 | 30 | 6.13 | 12.40 | 5.43 | 8.13 | 17.98 | 7.36 | -6.27 | -9.85 | 2.324 | 4.254 |
| 2025-12 | 31 | 5.94 | 7.43 | 6.03 | 8.05 | 10.69 | 8.07 | -1.49 | -2.63 | 2.332 | 4.268 |
| 2026-01 | 31 | 6.85 | 10.62 | 7.42 | 8.47 | 14.50 | 9.89 | -3.77 | -6.04 | 2.575 | 4.718 |
| 2026-02 | 28 | 6.57 | 5.95 | 5.13 | 8.57 | 7.91 | 6.50 | +0.61 | +0.67 | 2.439 | 4.454 |
| 2026-03 | 31 | 6.65 | 8.73 | 6.35 | 8.70 | 12.25 | 8.14 | -2.08 | -3.55 | 2.668 | 4.896 |
| 2026-04 | 27 | 5.99 | 9.86 | 6.97 | 8.70 | 14.06 | 9.58 | -3.87 | -5.36 | 2.398 | 4.420 |
| 2026-05 | 31 | 6.22 | 12.86 | 7.01 | 8.32 | 17.48 | 9.22 | -6.64 | -9.16 | 2.455 | 4.510 |
| 2026-06 | 30 | 5.53 | 12.09 | 5.80 | 7.37 | 16.69 | 7.56 | -6.56 | -9.32 | 2.151 | 3.952 |
| 2026-07 | 31 | 6.15 | 13.91 | 4.16 | 8.21 | 19.49 | 5.31 | -7.76 | -11.28 | 2.302 | 4.215 |
| 2026-08 | 31 | 6.19 | 16.60 | 4.53 | 8.47 | 23.21 | 6.00 | -10.41 | -14.74 | 2.369 | 4.343 |
| 2026-09 | 30 | 6.62 | 16.99 | 4.21 | 9.18 | 23.14 | 5.77 | -10.37 | -13.96 | 2.491 | 4.560 |
| 2026-10 | 12 | 6.64 | 16.96 | 3.27 | 8.97 | 24.28 | 4.59 | -10.33 | -15.30 | 2.413 | 4.397 |

#### todas as horas (capacidade média 10488.4 MW; horas com corte 5520, sem corte 9894, sem dado de corte 0)

Nossa previsão e as referências simples, nas mesmas linhas:

646 dias, 15414 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 3.40 [3.22; 3.56] | 6.40 [6.07; 6.71] | 16.65 | 31.34 | 353.05 | 664.70 | +20.67 |
| persistência 48 h | 5.71 [5.43; 5.98] | 11.10 [10.51; 11.63] | 28.25 | 55.31 | 599.28 | 1173.06 | -4.77 |
| climatologia hora×mês | 6.00 [5.65; 6.37] | 11.72 [11.08; 12.36] | 29.42 | 57.57 | 623.92 | 1221.02 | +412.48 |
| NWP cru (isotônica) | 7.15 [6.95; 7.35] | 11.42 [11.11; 11.73] | 35.20 | 56.35 | 746.51 | 1195.27 | -28.53 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 1.316 | 1.219 | 2.415 | 3.136 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

644 dias, 15366 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 3.40 [3.23; 3.56] | 6.40 [6.08; 6.76] | 16.67 | 31.39 | 353.48 | 665.41 | +21.26 |
| ONS val_previsao | 6.39 [5.89; 6.89] | 12.91 [12.03; 13.75] | 31.66 | 64.48 | 671.10 | 1366.93 | +510.62 |
| ONS val_programado | 3.02 [2.89; 3.19] | 5.72 [5.45; 6.05] | 14.80 | 27.96 | 313.77 | 592.69 | +69.05 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (644 dias) | -2.99 [-3.50; -2.49] | -6.51 [-7.37; -5.60] | +0.38 [+0.20; +0.51] | +0.68 [+0.36; +0.94] | 1.317 | 1.220 | 2.416 | 3.138 |
| com corte (618 dias) | -8.54 [-9.60; -7.46] | -11.40 [-12.54; -10.15] | +0.89 [+0.40; +1.29] | +1.03 [+0.42; +1.52] | 2.941 | 2.722 | 5.393 | 7.034 |
| sem corte (644 dias) | +0.11 [+0.04; +0.16] | +0.43 [+0.23; +0.59] | +0.09 [+0.02; +0.15] | +0.37 [+0.16; +0.55] | 0.410 | 0.380 | 0.753 | 0.963 |

Com corte:

618 dias, 5507 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 7.62 [7.23; 8.04] | 9.88 [9.33; 10.46] | 17.01 | 22.01 | 795.95 | 1029.93 | +92.39 |
| ONS val_previsao | 16.16 [15.10; 17.20] | 21.28 [20.03; 22.38] | 36.35 | 48.18 | 1701.33 | 2254.72 | +1479.94 |
| ONS val_programado | 6.73 [6.38; 7.19] | 8.86 [8.35; 9.45] | 14.99 | 19.65 | 701.72 | 919.47 | +254.39 |

Sem corte:

644 dias, 9859 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 1.04 [0.88; 1.20] | 3.06 [2.71; 3.36] | 15.41 | 45.28 | 106.32 | 312.37 | -18.48 |
| ONS val_previsao | 0.93 [0.80; 1.07] | 2.63 [2.37; 2.88] | 13.86 | 39.04 | 95.64 | 269.31 | -30.83 |
| ONS val_programado | 0.95 [0.81; 1.09] | 2.68 [2.41; 2.95] | 14.07 | 39.77 | 97.08 | 274.33 | -34.48 |

Por ano (IC 95 %):

| ano | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025 | 362 | 3.58 [3.34; 3.81] | 6.60 | 3.19 | 6.71 [6.25; 7.19] | 13.23 | 6.01 | -3.02 [-3.78; -2.38] | -6.52 [-7.74; -5.49] | 1.396 | 2.563 |
| 2026 | 282 | 3.16 [2.96; 3.33] | 6.12 | 2.79 | 5.97 [5.62; 6.29] | 12.48 | 5.33 | -2.96 [-3.56; -2.21] | -6.51 [-7.61; -5.06] | 1.214 | 2.225 |

Por mês (sem IC):

| mês | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 30 | 4.07 | 3.90 | 3.27 | 7.80 | 7.86 | 6.28 | +0.17 | -0.06 | 1.598 | 2.936 |
| 2025-02 | 27 | 5.19 | 6.33 | 3.70 | 9.06 | 12.92 | 7.38 | -1.14 | -3.86 | 1.987 | 3.637 |
| 2025-03 | 30 | 3.20 | 4.27 | 3.38 | 5.87 | 8.60 | 6.32 | -1.07 | -2.73 | 1.346 | 2.470 |
| 2025-04 | 30 | 3.98 | 4.50 | 3.54 | 7.33 | 9.30 | 6.75 | -0.52 | -1.97 | 1.523 | 2.792 |
| 2025-05 | 31 | 3.57 | 6.68 | 2.67 | 6.64 | 13.29 | 4.97 | -3.11 | -6.65 | 1.390 | 2.552 |
| 2025-06 | 30 | 3.13 | 6.50 | 3.04 | 6.11 | 12.82 | 5.95 | -3.36 | -6.71 | 1.253 | 2.305 |
| 2025-07 | 31 | 3.52 | 8.45 | 3.21 | 6.66 | 16.13 | 5.82 | -4.92 | -9.47 | 1.340 | 2.454 |
| 2025-08 | 31 | 3.29 | 10.12 | 2.86 | 6.70 | 18.67 | 5.31 | -6.83 | -11.97 | 1.260 | 2.313 |
| 2025-09 | 30 | 3.10 | 8.68 | 3.32 | 5.90 | 16.05 | 6.23 | -5.58 | -10.15 | 1.246 | 2.293 |
| 2025-10 | 31 | 3.50 | 8.74 | 3.14 | 6.11 | 16.11 | 5.53 | -5.24 | -10.00 | 1.335 | 2.457 |
| 2025-11 | 30 | 3.33 | 6.72 | 2.95 | 5.99 | 13.23 | 5.42 | -3.40 | -7.25 | 1.261 | 2.309 |
| 2025-12 | 31 | 3.27 | 4.08 | 3.32 | 5.93 | 7.87 | 5.94 | -0.81 | -1.94 | 1.287 | 2.361 |
| 2026-01 | 31 | 3.51 | 5.43 | 3.80 | 6.04 | 10.34 | 7.05 | -1.92 | -4.30 | 1.319 | 2.418 |
| 2026-02 | 28 | 3.31 | 3.01 | 2.60 | 6.06 | 5.59 | 4.60 | +0.30 | +0.47 | 1.232 | 2.251 |
| 2026-03 | 31 | 3.35 | 4.39 | 3.20 | 6.15 | 8.66 | 5.76 | -1.04 | -2.51 | 1.346 | 2.470 |
| 2026-04 | 27 | 2.94 | 4.84 | 3.42 | 6.08 | 9.83 | 6.70 | -1.90 | -3.75 | 1.178 | 2.171 |
| 2026-05 | 31 | 2.95 | 6.09 | 3.34 | 5.71 | 11.99 | 6.33 | -3.14 | -6.28 | 1.164 | 2.139 |
| 2026-06 | 30 | 2.62 | 5.71 | 2.75 | 5.06 | 11.45 | 5.19 | -3.09 | -6.39 | 1.020 | 1.874 |
| 2026-07 | 31 | 3.08 | 6.96 | 2.09 | 5.81 | 13.78 | 3.75 | -3.88 | -7.98 | 1.154 | 2.113 |
| 2026-08 | 31 | 3.11 | 8.32 | 2.28 | 5.99 | 16.41 | 4.25 | -5.21 | -10.42 | 1.192 | 2.184 |
| 2026-09 | 30 | 3.37 | 8.62 | 2.15 | 6.53 | 16.45 | 4.11 | -5.25 | -9.93 | 1.267 | 2.320 |
| 2026-10 | 12 | 3.62 | 9.22 | 1.80 | 6.60 | 17.87 | 3.38 | -5.60 | -11.26 | 1.319 | 2.403 |

### Cacimbas

Capacidade no momento: capacity_mw de config/plants.toml; referência fixa 86.1 MW. ultimo_dia_ons: 2026-10-25

#### todas as horas (capacidade média 86.1 MW; horas com corte 5275, sem corte 10115, sem dado de corte 48)

Nossa previsão e as referências simples, nas mesmas linhas:

647 dias, 15438 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 15.99 [15.47; 16.59] | 20.44 [19.81; 21.19] | 41.47 | 53.02 | 13.77 | 17.60 | +0.58 |
| persistência 48 h | 22.94 [22.04; 23.91] | 30.16 [29.03; 31.33] | 59.51 | 78.22 | 19.76 | 25.97 | -0.05 |
| climatologia hora×mês | 19.68 [18.96; 20.48] | 24.27 [23.41; 25.20] | 51.03 | 62.95 | 16.94 | 20.90 | +1.34 |
| NWP cru (isotônica) | 20.11 [19.42; 20.91] | 24.76 [23.94; 25.71] | 52.14 | 64.22 | 17.31 | 21.32 | +0.95 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 6.161 | 5.684 | 11.258 | 11.258 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

645 dias, 15390 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 15.98 [15.45; 16.56] | 20.44 [19.82; 21.16] | 41.40 | 52.95 | 13.76 | 17.60 | +0.57 |
| ONS val_previsao | 17.33 [16.62; 18.15] | 22.88 [21.90; 23.94] | 44.90 | 59.28 | 14.92 | 19.70 | +2.87 |
| ONS val_programado | 16.44 [15.81; 17.16] | 21.76 [20.98; 22.66] | 42.58 | 56.38 | 14.15 | 18.74 | +0.15 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (645 dias) | -1.35 [-1.80; -0.90] | -2.44 [-3.08; -1.83] | -0.46 [-0.83; -0.06] | -1.33 [-1.83; -0.81] | 6.158 | 5.681 | 11.252 | 11.252 |
| com corte (552 dias) | -3.54 [-4.51; -2.55] | -5.52 [-6.71; -4.28] | -0.56 [-1.53; +0.28] | -2.08 [-3.26; -1.07] | 6.071 | 5.593 | 11.076 | 11.076 |
| sem corte (641 dias) | -0.21 [-0.56; +0.17] | -0.59 [-1.08; -0.12] | -0.40 [-0.75; -0.01] | -0.91 [-1.39; -0.43] | 6.204 | 5.727 | 11.343 | 11.343 |

Com corte:

552 dias, 5275 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 15.92 [14.91; 17.06] | 20.98 [19.69; 22.33] | 62.53 | 82.42 | 13.70 | 18.06 | +5.59 |
| ONS val_previsao | 19.46 [18.02; 21.13] | 26.50 [24.62; 28.53] | 76.44 | 104.12 | 16.75 | 22.82 | +11.27 |
| ONS val_programado | 16.48 [15.18; 18.03] | 23.06 [21.46; 24.97] | 64.73 | 90.58 | 14.19 | 19.85 | +3.91 |

Sem corte:

641 dias, 10115 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 16.01 [15.54; 16.58] | 20.15 [19.56; 20.82] | 35.23 | 44.33 | 13.79 | 17.35 | -2.05 |
| ONS val_previsao | 16.22 [15.65; 16.80] | 20.74 [20.07; 21.44] | 35.68 | 45.63 | 13.96 | 17.86 | -1.51 |
| ONS val_programado | 16.41 [15.84; 17.02] | 21.06 [20.37; 21.77] | 36.11 | 46.33 | 14.13 | 18.13 | -1.80 |

Por ano (IC 95 %):

| ano | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025 | 362 | 16.95 [16.26; 17.75] | 18.38 | 17.25 | 21.58 [20.79; 22.53] | 24.45 | 22.98 | -1.43 [-2.13; -0.75] | -2.87 [-3.80; -2.01] | 6.506 | 11.883 |
| 2026 | 283 | 14.72 [14.08; 15.52] | 15.97 | 15.38 | 18.85 [18.05; 19.85] | 20.66 | 20.08 | -1.24 [-1.86; -0.69] | -1.81 [-2.65; -1.07] | 5.707 | 10.434 |

Por mês (sem IC):

| mês | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 30 | 17.61 | 17.42 | 17.49 | 21.51 | 21.89 | 22.02 | +0.18 | -0.39 | 6.873 | 12.557 |
| 2025-02 | 27 | 22.07 | 26.33 | 25.68 | 26.96 | 31.84 | 31.28 | -4.25 | -4.88 | 8.263 | 15.092 |
| 2025-03 | 30 | 16.53 | 17.98 | 17.46 | 21.00 | 22.32 | 21.62 | -1.46 | -1.32 | 6.503 | 11.900 |
| 2025-04 | 30 | 15.85 | 15.34 | 15.23 | 20.24 | 20.02 | 19.91 | +0.51 | +0.22 | 6.137 | 11.201 |
| 2025-05 | 31 | 17.03 | 16.33 | 16.56 | 21.27 | 21.05 | 21.31 | +0.70 | +0.21 | 6.551 | 11.952 |
| 2025-06 | 30 | 16.73 | 18.30 | 17.90 | 20.63 | 23.72 | 23.90 | -1.57 | -3.09 | 6.368 | 11.621 |
| 2025-07 | 31 | 18.18 | 18.38 | 19.22 | 22.61 | 23.11 | 24.67 | -0.20 | -0.50 | 6.897 | 12.595 |
| 2025-08 | 31 | 18.50 | 21.33 | 18.16 | 23.86 | 29.15 | 24.91 | -2.83 | -5.29 | 7.057 | 12.889 |
| 2025-09 | 30 | 16.00 | 16.63 | 14.07 | 20.16 | 24.35 | 20.30 | -0.62 | -4.20 | 6.017 | 10.978 |
| 2025-10 | 31 | 15.44 | 18.96 | 15.12 | 20.87 | 27.11 | 21.54 | -3.53 | -6.24 | 6.116 | 11.187 |
| 2025-11 | 30 | 14.63 | 16.55 | 14.02 | 20.27 | 23.87 | 20.48 | -1.91 | -3.60 | 5.676 | 10.392 |
| 2025-12 | 31 | 15.35 | 17.79 | 16.98 | 19.08 | 23.12 | 22.41 | -2.44 | -4.04 | 5.790 | 10.557 |
| 2026-01 | 31 | 16.68 | 17.38 | 16.91 | 22.00 | 23.40 | 22.34 | -0.70 | -1.40 | 6.575 | 12.025 |
| 2026-02 | 28 | 16.80 | 16.33 | 16.28 | 21.53 | 21.18 | 21.12 | +0.47 | +0.35 | 6.563 | 12.015 |
| 2026-03 | 31 | 12.93 | 13.32 | 12.87 | 16.33 | 17.11 | 16.78 | -0.39 | -0.78 | 5.134 | 9.402 |
| 2026-04 | 27 | 14.69 | 15.16 | 14.76 | 18.64 | 19.59 | 19.14 | -0.47 | -0.95 | 5.611 | 10.256 |
| 2026-05 | 31 | 14.64 | 14.68 | 14.14 | 18.86 | 19.06 | 18.68 | -0.04 | -0.20 | 5.733 | 10.476 |
| 2026-06 | 30 | 15.97 | 16.94 | 15.92 | 20.09 | 20.88 | 19.92 | -0.97 | -0.79 | 6.152 | 11.242 |
| 2026-07 | 31 | 15.06 | 18.34 | 17.61 | 18.53 | 22.80 | 22.31 | -3.28 | -4.27 | 5.693 | 10.390 |
| 2026-08 | 31 | 14.17 | 16.46 | 17.24 | 17.68 | 20.49 | 22.18 | -2.29 | -2.81 | 5.408 | 9.870 |
| 2026-09 | 30 | 12.89 | 15.34 | 13.95 | 16.76 | 20.83 | 18.83 | -2.45 | -4.07 | 4.998 | 9.147 |
| 2026-10 | 13 | 11.97 | 14.95 | 12.09 | 15.23 | 20.00 | 16.04 | -2.98 | -4.77 | 4.634 | 8.466 |

### Malhadinha

Capacidade no momento: capacity_mw de config/plants.toml; referência fixa 23.1 MW. ultimo_dia_ons: 2026-10-25

#### todas as horas (capacidade média 23.1 MW; horas com corte 4949, sem corte 10441, sem dado de corte 48)

Nossa previsão e as referências simples, nas mesmas linhas:

647 dias, 15438 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 16.36 [15.68; 17.22] | 21.03 [20.22; 22.03] | 42.83 | 55.04 | 3.78 | 4.86 | +0.25 |
| persistência 48 h | 22.40 [21.29; 23.62] | 30.30 [29.13; 31.56] | 58.64 | 79.31 | 5.18 | 7.00 | -0.01 |
| climatologia hora×mês | 21.86 [21.00; 22.87] | 26.67 [25.71; 27.80] | 57.23 | 69.79 | 5.05 | 6.16 | +0.92 |
| NWP cru (isotônica) | 24.95 [23.93; 26.10] | 29.61 [28.51; 30.89] | 65.31 | 77.50 | 5.76 | 6.84 | +0.75 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 6.301 | 5.820 | 11.528 | 11.528 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

645 dias, 15390 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 16.35 [15.65; 17.24] | 21.02 [20.21; 22.02] | 42.74 | 54.96 | 3.78 | 4.86 | +0.25 |
| ONS val_previsao | 19.48 [18.74; 20.48] | 24.98 [24.05; 26.20] | 50.93 | 65.32 | 4.50 | 5.77 | -0.21 |
| ONS val_programado | 18.61 [17.85; 19.60] | 24.21 [23.27; 25.42] | 48.65 | 63.30 | 4.30 | 5.59 | -0.68 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (645 dias) | -3.13 [-3.82; -2.47] | -3.96 [-4.69; -3.27] | -2.26 [-2.92; -1.61] | -3.19 [-3.93; -2.50] | 6.297 | 5.816 | 11.520 | 11.520 |
| com corte (539 dias) | -2.64 [-3.96; -1.47] | -3.85 [-5.32; -2.36] | +0.60 [-0.39; +1.57] | -0.52 [-1.88; +0.83] | 5.856 | 5.410 | 10.716 | 10.716 |
| sem corte (641 dias) | -3.36 [-4.36; -2.50] | -4.01 [-5.09; -3.06] | -3.61 [-4.61; -2.76] | -4.35 [-5.44; -3.37] | 6.506 | 6.009 | 11.901 | 11.901 |

Com corte:

539 dias, 4949 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 15.57 [14.22; 17.05] | 20.86 [19.22; 22.60] | 97.08 | 130.04 | 3.60 | 4.82 | +2.33 |
| ONS val_previsao | 18.21 [16.43; 20.44] | 24.71 [22.46; 27.26] | 113.55 | 154.04 | 4.21 | 5.71 | +2.82 |
| ONS val_programado | 14.97 [13.30; 17.03] | 21.37 [19.06; 24.07] | 93.37 | 133.27 | 3.46 | 4.94 | +1.56 |

Sem corte:

641 dias, 10441 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 16.72 [15.98; 17.60] | 21.10 [20.23; 22.10] | 34.28 | 43.26 | 3.86 | 4.87 | -0.74 |
| ONS val_previsao | 20.08 [19.25; 21.23] | 25.11 [24.07; 26.44] | 41.17 | 51.49 | 4.64 | 5.80 | -1.65 |
| ONS val_programado | 20.33 [19.50; 21.47] | 25.45 [24.42; 26.74] | 41.68 | 52.17 | 4.70 | 5.88 | -1.74 |

Por ano (IC 95 %):

| ano | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025 | 362 | 17.47 [16.47; 18.67] | 20.84 | 19.86 | 22.36 [21.27; 23.61] | 26.69 | 25.86 | -3.37 [-4.46; -2.34] | -4.33 [-5.48; -3.26] | 6.699 | 12.262 |
| 2026 | 283 | 14.90 [13.96; 15.98] | 17.72 | 16.98 | 19.15 [17.99; 20.43] | 22.58 | 21.88 | -2.82 [-3.45; -2.20] | -3.43 [-4.18; -2.73] | 5.776 | 10.558 |

Por mês (sem IC):

| mês | dias | NMAE nossa | NMAE prev. | NMAE prog. | NRMSE nossa | NRMSE prev. | NRMSE prog. | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | pinball 9 | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 30 | 19.38 | 21.23 | 21.20 | 23.40 | 27.56 | 27.65 | -1.85 | -4.16 | 7.631 | 14.014 |
| 2025-02 | 27 | 25.34 | 30.23 | 29.41 | 30.64 | 36.52 | 35.85 | -4.89 | -5.88 | 9.542 | 17.458 |
| 2025-03 | 30 | 19.89 | 22.13 | 21.78 | 24.12 | 26.77 | 26.53 | -2.24 | -2.65 | 7.596 | 13.845 |
| 2025-04 | 30 | 17.80 | 18.44 | 18.19 | 22.07 | 23.10 | 22.92 | -0.65 | -1.03 | 6.821 | 12.452 |
| 2025-05 | 31 | 17.34 | 19.72 | 18.89 | 21.43 | 24.42 | 23.46 | -2.38 | -2.98 | 6.676 | 12.197 |
| 2025-06 | 30 | 16.88 | 17.63 | 17.57 | 21.25 | 22.20 | 23.05 | -0.74 | -0.94 | 6.472 | 11.822 |
| 2025-07 | 31 | 19.93 | 20.06 | 18.35 | 23.85 | 25.80 | 24.37 | -0.13 | -1.95 | 7.321 | 13.380 |
| 2025-08 | 31 | 16.87 | 22.42 | 17.94 | 21.93 | 28.26 | 23.37 | -5.55 | -6.33 | 6.348 | 11.596 |
| 2025-09 | 30 | 11.17 | 18.34 | 17.12 | 14.81 | 23.77 | 22.37 | -7.18 | -8.96 | 4.381 | 8.024 |
| 2025-10 | 31 | 12.73 | 19.25 | 18.14 | 17.66 | 25.24 | 24.50 | -6.52 | -7.58 | 4.858 | 8.910 |
| 2025-11 | 30 | 14.91 | 20.12 | 19.72 | 21.30 | 26.65 | 26.52 | -5.21 | -5.35 | 5.773 | 10.653 |
| 2025-12 | 31 | 18.22 | 21.47 | 21.13 | 23.39 | 28.34 | 28.15 | -3.25 | -4.95 | 7.282 | 13.379 |
| 2026-01 | 31 | 18.29 | 19.92 | 19.52 | 23.71 | 25.36 | 24.61 | -1.64 | -1.65 | 7.110 | 13.008 |
| 2026-02 | 28 | 19.60 | 22.06 | 22.01 | 24.43 | 27.40 | 27.36 | -2.46 | -2.97 | 7.681 | 14.039 |
| 2026-03 | 31 | 15.72 | 17.46 | 17.12 | 19.51 | 22.06 | 21.86 | -1.74 | -2.55 | 6.084 | 11.107 |
| 2026-04 | 27 | 16.40 | 17.92 | 17.72 | 20.39 | 23.09 | 22.91 | -1.52 | -2.69 | 6.213 | 11.326 |
| 2026-05 | 31 | 15.12 | 16.93 | 16.48 | 18.97 | 21.69 | 21.38 | -1.81 | -2.71 | 5.779 | 10.567 |
| 2026-06 | 30 | 14.66 | 18.33 | 18.04 | 18.71 | 22.64 | 22.34 | -3.67 | -3.93 | 5.750 | 10.535 |
| 2026-07 | 31 | 13.45 | 17.84 | 16.29 | 16.56 | 22.31 | 21.06 | -4.40 | -5.75 | 5.200 | 9.499 |
| 2026-08 | 31 | 12.55 | 16.63 | 16.69 | 15.75 | 20.05 | 21.07 | -4.09 | -4.30 | 4.874 | 8.893 |
| 2026-09 | 30 | 11.00 | 14.32 | 11.85 | 14.76 | 19.81 | 15.89 | -3.32 | -5.05 | 4.313 | 7.912 |
| 2026-10 | 13 | 10.15 | 13.91 | 11.32 | 13.49 | 18.11 | 14.55 | -3.75 | -4.62 | 3.926 | 7.173 |

## Prospectivo (arquivos travados desde 2026-10-13; só descritivo, sem IC)

### Resumo: nossa previsão contra o ONS, nas mesmas linhas (% da capacidade no momento)

| série | horas | recorte | dias | NMAE % cap nossa | NRMSE % cap nossa | pinball 9 / cap (%) | CRPS / cap (%) | NMAE ONS prev. | NMAE ONS prog. | NRMSE ONS prev. | NRMSE ONS prog. | nossa − prev. NRMSE (pp) | nossa − prog. NRMSE (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NE eólica | todas as horas | todas | 5 | 5.49 | 6.52 | 1.980 | 3.644 | 7.58 | 5.64 | 9.41 | 7.52 | -2.88 | -0.99 |
| NE eólica | todas as horas | com corte | 0 | — | — | — | — | — | — | — | — | — | — |
| NE eólica | todas as horas | sem corte | 0 | — | — | — | — | — | — | — | — | — | — |
| NE solar | horas de sol | todas | 5 | 11.29 | 15.23 | 4.599 | 8.463 | 13.87 | 4.87 | 23.31 | 6.84 | -8.07 | +8.40 |
| NE solar | horas de sol | com corte | 0 | — | — | — | — | — | — | — | — | — | — |
| NE solar | horas de sol | sem corte | 0 | — | — | — | — | — | — | — | — | — | — |
| NE solar | todas as horas | todas | 5 | 6.14 | 11.21 | 2.502 | 4.606 | 7.54 | 2.66 | 17.15 | 5.03 | -5.94 | +6.18 |
| NE solar | todas as horas | com corte | 0 | — | — | — | — | — | — | — | — | — | — |
| NE solar | todas as horas | sem corte | 0 | — | — | — | — | — | — | — | — | — | — |
| Cacimbas | todas as horas | todas | 11 | 13.50 | 17.90 | 5.269 | 9.660 | 15.45 | 14.80 | 21.91 | 20.41 | -4.00 | -2.50 |
| Cacimbas | todas as horas | com corte | 9 | 12.65 | 17.73 | 5.206 | 9.554 | 18.68 | 15.52 | 27.03 | 22.09 | -9.30 | -4.36 |
| Cacimbas | todas as horas | sem corte | 11 | 13.84 | 17.97 | 5.295 | 9.703 | 14.15 | 14.51 | 19.46 | 19.68 | -1.48 | -1.71 |
| Malhadinha | todas as horas | todas | 11 | 11.11 | 15.23 | 4.182 | 7.691 | 15.21 | 15.19 | 19.91 | 19.45 | -4.68 | -4.22 |
| Malhadinha | todas as horas | com corte | 9 | 12.39 | 16.13 | 4.592 | 8.387 | 16.55 | 16.05 | 22.81 | 20.95 | -6.68 | -4.82 |
| Malhadinha | todas as horas | sem corte | 11 | 10.63 | 14.88 | 4.028 | 7.430 | 14.72 | 14.86 | 18.70 | 18.85 | -3.82 | -3.98 |

### NE eólica

Capacidade no momento: ANEEL SIGA (curva em degrau); referência fixa 30000 MW. cobertura_mw_minima: 1.0; ultimo_dia_xprev: 2026-10-18; dias_xprev: 746

#### todas as horas (capacidade média 32604.7 MW; horas com corte 0, sem corte 0, sem dado de corte 216)

Nossa previsão e as referências simples, nas mesmas linhas:

9 dias, 216 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 5.11 | 6.22 | 14.39 | 17.52 | 1666.15 | 2028.37 | +501.37 |
| persistência 48 h | 13.14 | 16.58 | 37.00 | 46.70 | 4284.39 | 5407.33 | -542.51 |
| climatologia hora×mês | 14.16 | 16.57 | 39.86 | 46.65 | 4615.38 | 5401.52 | +3326.74 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 1.875 | 1.741 | 3.450 | 3.750 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

5 dias, 120 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 5.49 | 6.52 | 18.94 | 22.52 | 1788.62 | 2126.76 | +1165.49 |
| ONS val_previsao | 7.58 | 9.41 | 26.17 | 32.48 | 2471.09 | 3066.97 | +2308.45 |
| ONS val_programado | 5.64 | 7.52 | 19.47 | 25.95 | 1838.58 | 2450.59 | +1585.95 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (5 dias) | -2.09 | -2.88 | -0.15 | -0.99 | 1.980 | 1.839 | 3.644 | 3.960 |
| com corte (0 dias) | — | — | — | — | — |
| sem corte (0 dias) | — | — | — | — | — |

Com corte:

(sem linhas)

Sem corte:

(sem linhas)

### NE solar

Capacidade no momento: ANEEL SIGA (curva em degrau); referência fixa 8000 MW. cobertura_mw_minima: 0.9823; ultimo_dia_xprev: 2026-10-18; dias_xprev: 746

#### horas de sol (capacidade média 12147.2 MW; horas com corte 0, sem corte 0, sem dado de corte 117)

Nossa previsão e as referências simples, nas mesmas linhas:

9 dias, 117 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 9.25 | 13.30 | 22.38 | 32.20 | 1123.06 | 1615.65 | +477.92 |
| persistência 48 h | 16.67 | 24.00 | 40.35 | 58.10 | 2024.56 | 2915.41 | -119.54 |
| climatologia hora×mês | 13.32 | 18.44 | 32.25 | 44.64 | 1618.38 | 2240.13 | +626.09 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 3.661 | 3.394 | 6.724 | 10.210 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

5 dias, 65 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 11.29 | 15.23 | 26.58 | 35.85 | 1371.76 | 1850.13 | +350.55 |
| ONS val_previsao | 13.87 | 23.31 | 32.65 | 54.85 | 1685.36 | 2831.00 | +1416.27 |
| ONS val_programado | 4.87 | 6.84 | 11.46 | 16.09 | 591.68 | 830.27 | -2.76 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (5 dias) | -2.58 | -8.07 | +6.42 | +8.40 | 4.599 | 4.270 | 8.463 | 12.851 |
| com corte (0 dias) | — | — | — | — | — |
| sem corte (0 dias) | — | — | — | — | — |

Com corte:

(sem linhas)

Sem corte:

(sem linhas)

#### todas as horas (capacidade média 12147.2 MW; horas com corte 0, sem corte 0, sem dado de corte 216)

Nossa previsão e as referências simples, nas mesmas linhas:

9 dias, 216 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 5.03 | 9.79 | 22.46 | 43.71 | 610.95 | 1189.14 | +257.22 |
| persistência 48 h | 9.05 | 17.66 | 40.41 | 78.87 | 1099.35 | 2145.72 | -65.32 |
| climatologia hora×mês | 7.25 | 13.57 | 32.36 | 60.60 | 880.48 | 1648.73 | +339.95 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 1.992 | 1.847 | 3.660 | 5.558 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

5 dias, 120 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 6.14 | 11.21 | 26.65 | 48.66 | 745.82 | 1361.73 | +188.75 |
| ONS val_previsao | 7.54 | 17.15 | 32.71 | 74.46 | 915.32 | 2083.61 | +764.73 |
| ONS val_programado | 2.66 | 5.03 | 11.54 | 21.84 | 322.91 | 611.21 | -3.91 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (5 dias) | -1.40 | -5.94 | +3.48 | +6.18 | 2.502 | 2.324 | 4.606 | 6.993 |
| com corte (0 dias) | — | — | — | — | — |
| sem corte (0 dias) | — | — | — | — | — |

Com corte:

(sem linhas)

Sem corte:

(sem linhas)

### Cacimbas

Capacidade no momento: capacity_mw de config/plants.toml; referência fixa 86.1 MW. ultimo_dia_ons: 2026-10-25

#### todas as horas (capacidade média 86.1 MW; horas com corte 76, sem corte 188, sem dado de corte 0)

Nossa previsão e as referências simples, nas mesmas linhas:

11 dias, 264 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 13.50 | 17.90 | 25.99 | 34.47 | 11.62 | 15.42 | +0.54 |
| persistência 48 h | 21.79 | 28.59 | 41.95 | 55.06 | 18.76 | 24.62 | +0.75 |
| climatologia hora×mês | 15.77 | 20.03 | 30.36 | 38.56 | 13.57 | 17.24 | -2.85 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 5.269 | 4.877 | 9.660 | 9.660 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

11 dias, 264 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 13.50 | 17.90 | 25.99 | 34.47 | 11.62 | 15.42 | +0.54 |
| ONS val_previsao | 15.45 | 21.91 | 29.75 | 42.18 | 13.30 | 18.86 | +4.14 |
| ONS val_programado | 14.80 | 20.41 | 28.50 | 39.29 | 12.74 | 17.57 | -0.31 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (11 dias) | -1.95 | -4.00 | -1.30 | -2.50 | 5.269 | 4.877 | 9.660 | 9.660 |
| com corte (9 dias) | -6.02 | -9.30 | -2.87 | -4.36 | 5.206 | 4.824 | 9.554 | 9.554 |
| sem corte (11 dias) | -0.30 | -1.48 | -0.67 | -1.71 | 5.295 | 4.898 | 9.703 | 9.703 |

Com corte:

9 dias, 76 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 12.65 | 17.73 | 33.15 | 46.46 | 10.89 | 15.27 | +1.40 |
| ONS val_previsao | 18.68 | 27.03 | 48.93 | 70.82 | 16.08 | 23.27 | +11.65 |
| ONS val_programado | 15.52 | 22.09 | 40.67 | 57.88 | 13.37 | 19.02 | -2.37 |

Sem corte:

11 dias, 188 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 13.84 | 17.97 | 24.07 | 31.26 | 11.92 | 15.47 | +0.19 |
| ONS val_previsao | 14.15 | 19.46 | 24.60 | 33.84 | 12.18 | 16.75 | +1.11 |
| ONS val_programado | 14.51 | 19.68 | 25.23 | 34.23 | 12.49 | 16.95 | +0.53 |

### Malhadinha

Capacidade no momento: capacity_mw de config/plants.toml; referência fixa 23.1 MW. ultimo_dia_ons: 2026-10-25

#### todas as horas (capacidade média 23.1 MW; horas com corte 72, sem corte 192, sem dado de corte 0)

Nossa previsão e as referências simples, nas mesmas linhas:

11 dias, 264 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 11.11 | 15.23 | 20.11 | 27.58 | 2.57 | 3.52 | -0.38 |
| persistência 48 h | 16.84 | 24.09 | 30.48 | 43.62 | 3.89 | 5.57 | -0.78 |
| climatologia hora×mês | 15.51 | 19.32 | 28.09 | 34.98 | 3.58 | 4.46 | -2.18 |

| pinball 9 níveis / cap (%) | pinball 99 níveis / cap (%) | CRPS completo / cap no momento (%) | CRPS completo / cap de referência fixa (%) |
|---|---|---|---|
| 4.182 | 3.882 | 7.691 | 7.691 |

Nossa previsão e o ONS, nas linhas em que o ONS existe:

11 dias, 264 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 11.11 | 15.23 | 20.11 | 27.58 | 2.57 | 3.52 | -0.38 |
| ONS val_previsao | 15.21 | 19.91 | 27.55 | 36.04 | 3.51 | 4.60 | -1.05 |
| ONS val_programado | 15.19 | 19.45 | 27.49 | 35.21 | 3.51 | 4.49 | -1.72 |

| recorte | nossa − prev. NMAE (pp) | nossa − prev. NRMSE (pp) | nossa − prog. NMAE (pp) | nossa − prog. NRMSE (pp) | pinball 9 / cap (%) | pinball 99 / cap (%) | CRPS / cap (%) | CRPS / cap ref. (%) |
|---|---|---|---|---|---|---|---|---|
| todas (11 dias) | -4.11 | -4.68 | -4.08 | -4.22 | 4.182 | 3.882 | 7.691 | 7.691 |
| com corte (9 dias) | -4.16 | -6.68 | -3.66 | -4.82 | 4.592 | 4.236 | 8.387 | 8.387 |
| sem corte (11 dias) | -4.09 | -3.82 | -4.23 | -3.98 | 4.028 | 3.749 | 7.430 | 7.430 |

Com corte:

9 dias, 72 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 12.39 | 16.13 | 41.46 | 54.00 | 2.86 | 3.73 | +0.77 |
| ONS val_previsao | 16.55 | 22.81 | 55.37 | 76.35 | 3.82 | 5.27 | +1.46 |
| ONS val_programado | 16.05 | 20.95 | 53.71 | 70.13 | 3.71 | 4.84 | -0.86 |

Sem corte:

11 dias, 192 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] | NMAE % média | NRMSE % média | MAE MW | RMSE MW | viés MW |
|---|---|---|---|---|---|---|---|
| nossa q50 | 10.63 | 14.88 | 16.41 | 22.98 | 2.45 | 3.44 | -0.80 |
| ONS val_previsao | 14.72 | 18.70 | 22.73 | 28.88 | 3.40 | 4.32 | -1.99 |
| ONS val_programado | 14.86 | 18.85 | 22.96 | 29.12 | 3.43 | 4.35 | -2.04 |

## Proveniência

- HEAD do repositório na execução: `9c38394` (com alterações não commitadas em scripts/ ou src/; o sha256 do script abaixo identifica o código)
- Protocolo `config/eval_protocol.toml` sha256 `9431a5420fa3352e12d03b2a8202bd4417281d2b85fc6d649fce6f5b75ef896c`
- Parâmetros: corte > 1% da capacidade no momento; bootstrap de blocos móveis de 7 dias, 1000 réplicas, semente 0; IC só com >= 30 dias; níveis do pinball 0,1..0,9 e 0,01..0,99; `NEML_NWP_OFFLINE=1`, rede recusada.
- Entradas (sha256, 16 primeiros caracteres):
  - `scripts/experiments/standard_metrics.py` `404e1be0e33c53ec`
  - `data/operational/aneel_siga_ne.parquet` `db3af9ffaadcd79c`
  - `data/operational/ons_hourly.parquet` `740f479b5b4d0059`
  - `data/processed/operational_d1_preds_mnx_ne_eol_multi.parquet` `8e85fe1969fc8e5e`
  - `data/processed/operational_d1_preds_mnx_ne_sol_multi.parquet` `9bb18ae7c42c5ca9`
  - `data/processed/operational_d1_preds_mnwp_cacimbas_b.parquet` `9b9f402d1399d601`
  - `data/processed/operational_d1_preds_mnwp_malhadinha_b.parquet` `87f6fd37eaa57f76`
  - `data/processed/ons_compare_ne/mapping.csv` `0bfa84f8f48efc26`
  - `data/operational/plants/calib_seed_cacimbas.parquet` `4f392cbc69bd12cb`
  - `data/operational/plants/calib_seed_malhadinha.parquet` `72eb21b295d00b2d`
  - `data/operational/plants/cacimbas.parquet` `9a9fb5d4b2e1d769`
  - `data/operational/plants/malhadinha.parquet` `76106585804afe72`
  - `data/operational/ons_forecast/cacimbas.parquet` `b423a2bb08cadbd3`
  - `data/operational/ons_forecast/malhadinha.parquet` `2840797a30e48bf8`
