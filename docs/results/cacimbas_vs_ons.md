# Cacimbas contra o ONS: de onde vem o −2,3 % sem corte? (Parte 2 da H59)

Diagnóstico descritivo, pedido junto da H59 (cobertura nas rampas, `cacimbas_ramps.md`; o pré-registro de lá declara, antes da decomposição, os recortes e a regra de leitura da pergunta "o modelo aprende o realizado cortado?"). Período de desenvolvimento (2025-01-01 a 2026-10-13), já visto: nada aqui promove nem entra no ledger como comparação de veredito. Tabelas geradas por `scripts/experiments/cacimbas_ramps.py --part 2`; só caches locais.

## Leitura

**1. O −2,3 % não é da produção.** O backtest do `scripts/ons_compare.py` (`multi_q50`, linha 347) pontua a `q0.5` de `operational_d1_preds_plant_cacimbas_b_mnwp.parquet`: o LightGBM multi-NWP anterior à receita (sem o viés de 14 dias, sem a mistura com AE, N-HiTS e TFT). A produção é a `q0.5` de `calib_seed_cacimbas.parquet` (a mistura, RMSE 17,61 MW nas mesmas 15.312 horas, 17,608 no torneio A). Nas mesmas 638 dias e contra o mesmo `val_previsao`:

| recorte | R (o que o `ons_compare` pontua) | P (produção) |
|---|---|---|
| sem corte (10.068 h) | −2,3 % (−5,5; +0,8) | **+2,9 % (+0,4; +5,2)** |
| com corte (5.244 h) | +17,8 % (+13,1; +21,8) | +20,9 % (+17,3; +24,3) |
| todas (15.312 h) | +6,5 % (+3,3; +9,3) | +10,7 % (+8,5; +13,1) |

O ponto do R reproduz o −2,3 % do `ons_compare.md`. O IC de hoje (−5,5; +0,8) não reproduz o do documento (−4,7; −0,1) com os mesmos caches; não foi reconciliado (o número de horas sem corte também difere em 7: 10.068 contra 10.075). Para a produção, então, o "pior ponto" da Cacimbas contra o ONS deixa de existir: o skill sem corte é positivo, com o IC acima de 0 (por pouco), no período de desenvolvimento. Só o placar ao vivo prova. (Malhadinha: a mesma troca de modelo existe no código; não conferi os números.)

**2. Onde está o déficit do R sem corte.** Horas 06 a 11: −9,1 % (−16,2; −2,7), viés −6,7 MW contra −3,0 do ONS; 18 a 23: −5,8 %; vento baixo: −5,0 % (−9,2; −1,3); por mês, o IC do R fica abaixo de 0 em mar, mai e out/2025 e jun/2026 e acima de 0 em jan/2025, jul e ago/2026 (os demais meses cobrem 0). A produção só fica abaixo do ONS em 06 a 11 h (−5,9 %, IC −13,5 a +0,4), e por mês só em mar/2025 com IC abaixo de 0 (ela é positiva com IC acima de 0 em dez/2025, jul, ago e set/2026); no vento (−0,4 % no baixo, +5,1 % no médio, +4,0 % no alto) e nos demais blocos horários ela empata ou ganha. O viés negativo sem corte não depende do nível de vento (R: −2,4, −2,5, −4,3 MW) nem do tipo de dia (R: −2,9 em dia sem corte nenhum, −3,0 em dia com corte em outra hora).

**3. É o corte? Sim para o R, e é um efeito de alvo, não de erro.** A regra pré-registrada (viés sem corte negativo com IC abaixo de 0 e viés²−viés²_ONS ≥ 50 % da diferença de MSE) dá **"não, por pouco" para o R**: viés −2,99 (IC −4,10; −1,89), parcela 45 %; para a produção a pergunta é moot (ela ganha do ONS, MSE 301,0 contra 319,0). Mas o contrafactual que o pré-registro também pedia, sem treinar nada novo (caches da H16: mesmo LightGBM, mesmo NWP, só o alvo muda de realizado para `realizado + corte`), mostra o efeito inteiro:

* sem corte, o viés vai de −2,99 para −0,21 MW e o RMSE de 18,27 para 17,34 (+5,1 % pareado, IC +3,5 a +6,7), e o skill contra o ONS de −2,3 % para +2,9 %. A troca explica a virada toda, e não só o viés: o corte que o alvo realizado carrega é ruído que o modelo tenta aprender, e a variância cai junto (MSE 333,7 para 300,7).
* o custo está nas horas com corte: RMSE 25,44 contra 18,80 (−35,3 % pareado, IC −41,9 a −28,4), viés +16,5 MW. O alvo do projeto é o realizado, que inclui o corte: o ganho de 5 % sem corte custa 35 % com corte (mesma conclusão da H16 (b) e (c)).

Há também uma leitura de metrologia: o viés de −2,07 MW da produção nas horas sem corte (IC −2,95; −1,12) é o espelho de +5,59 nas horas com corte (a média ponderada é +0,56). Condicionado a uma etiqueta conhecida só depois (houve corte ou não), qualquer previsor da média condicional do realizado erra com sinais opostos nos dois recortes. O recorte "sem corte" penaliza por construção um alvo realizado; o `val_previsao` é geração potencial e leva o viés de sinal oposto (+11,3 MW com corte). As horas 06 a 11 mostram a mecânica: 65 % delas têm corte (2.488 de 3.828, contra 6 % em 00-05 h e em 18-23 h), então a média condicional fica entre o potencial e o cortado, com viés de −6,6 MW sem corte e +6,6 MW com corte.

**4. O que uma previsão potencial mudaria na produção: quase nada, a favor.** Nas horas sem corte a produção já empata com o LightGBM de alvo potencial (RMSE 17,35 contra 17,34) e ganha dele com corte (18,09 contra 25,44): a receita (viés + mistura) fecha, sem abrir mão das horas com corte, o ganho que o alvo potencial dá ao LightGBM sozinho. A aproximação indicativa `P + (pot − A)` (somar à produção o que o alvo potencial muda no LightGBM) piora a produção sem corte (17,59) e destrói a com corte (27,26); não foi treinada, só indica que não há ganho a somar. Contra o potencial `realizado + corte` em todas as horas, o LightGBM de alvo potencial ganha do ONS (+7,4 %, IC +5,2 a +9,3) e a produção perde (−6,4 %, IC −9,6 a −3,5): isso responderia a "quanto gera se não houvesse corte", que não é o produto entregue.

**5. Próximo passo, com a evidência acima.**

* (a) **Corrigir a métrica, não o modelo.** Fazer o backtest de `scripts/ons_compare.py` ler a `q0.5` da mistura de produção (o cache de semente `data/operational/plants/calib_seed_<usina>.parquet`, versionado) em vez de `b_mnwp`, e republicar a tabela. Hoje o relatório e o site mostram "Cacimbas −2,3 % sem corte" para um modelo que não está mais em produção. Fora do meu escopo (não editei `ons_compare.py`); é decisão do Tier 1. Conferir a Malhadinha na mesma troca.
* (b) **Não abrir sombra de alvo potencial nem de P(corte).** O ganho sem corte já está coberto pela receita, o custo com corte é de 35 %, e o torneio de corte (hurdle E, estado do corte D, empilhamento F) já fechou sem vencedor.
* (c) **Se houver um próximo experimento, é nas horas 06 a 11, por bloco de hora e por estado de corte conhecido na emissão,** e não no alvo: é onde a produção ainda fica abaixo do ONS sem corte (viés −6,6 MW) e onde o corte se concentra. Precisaria de um pré-registro novo; não há hipótese testada aqui.

Limites: período já visto; o "sem corte" é uma etiqueta conhecida só depois, não um recorte que o modelo possa usar na emissão; o tercil de vento usa a média dos três NWP no sítio (sem a rampa do D+1); `P + (pot − A)` é uma aproximação sem validação; a regra de 50 % do pré-registro foi escrita sabendo que o skill da produção sem corte era positivo (item 5 do pré-registro).

## Tabelas

<!-- GERADO:INICIO -->
Gerado por `scripts/experiments/cacimbas_ramps.py --part 2` em 2026-10-18. Descritivo (Parte 2 do pré-registro de `cacimbas_ramps.md`). 638 dias completos, 15312 horas, 2025-01-01 a 2026-10-13, o recorte do `ons_compare`. **R** = `b_mnwp` (o que `ons_compare.py` chama de "nossa" no backtest); **P** = a produção (mistura 0,2 · LightGBM + 0,8 · média(AE, N-HiTS, TFT) com viés). Skill = 1 − RMSE do modelo / RMSE do `val_previsao`; entre parênteses o IC 95 % por blocos de 7 dias. Viés = média de (previsão − realizado) em MW.

### Recortes do `ons_compare` (reprodução e produção)

| recorte | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| com corte | 5244 | 22.88 | 18.80 | 18.09 | +0.178 (+0.131; +0.218) | +0.209 (+0.173; +0.243) | +11.30 (+9.34; +13.39) | +5.05 (+3.02; +7.12) | +5.59 (+3.91; +7.40) |
| sem corte | 10068 | 17.86 | 18.27 | 17.35 | -0.023 (-0.055; +0.008) | +0.029 (+0.004; +0.052) | -1.52 (-2.55; -0.40) | -2.99 (-4.10; -1.89) | -2.07 (-2.95; -1.12) |
| todas | 15312 | 19.72 | 18.45 | 17.61 | +0.065 (+0.033; +0.093) | +0.107 (+0.085; +0.131) | +2.87 (+1.69; +4.20) | -0.23 (-1.36; +0.97) | +0.56 (-0.34; +1.53) |

### Sem corte por nível de vento (tercis da média dos 3 NWP de vento a 100 m no sítio; cortes 20.27, 26.93 m/s)

| vento | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| vento baixo | 3759 | 16.92 | 17.77 | 17.00 | -0.050 (-0.092; -0.013) | -0.004 (-0.040; +0.030) | -1.38 (-2.60; +0.18) | -2.37 (-3.67; -0.74) | -2.22 (-3.59; -0.65) |
| vento médio | 3308 | 18.74 | 18.58 | 17.78 | +0.009 (-0.031; +0.046) | +0.051 (+0.020; +0.084) | -0.93 (-2.35; +0.69) | -2.46 (-3.99; -0.89) | -1.34 (-2.53; -0.10) |
| vento alto | 3001 | 18.01 | 18.53 | 17.29 | -0.029 (-0.094; +0.029) | +0.040 (-0.001; +0.076) | -2.35 (-4.29; -0.43) | -4.34 (-6.19; -2.65) | -2.67 (-4.18; -1.25) |

### Com corte por nível de vento

| vento | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| vento baixo | 1348 | 17.14 | 15.11 | 14.37 | +0.119 (+0.057; +0.175) | +0.162 (+0.107; +0.224) | +9.04 (+6.35; +11.75) | +7.37 (+4.86; +9.42) | +6.82 (+4.51; +8.91) |
| vento médio | 1804 | 18.61 | 16.41 | 15.84 | +0.118 (+0.061; +0.170) | +0.149 (+0.088; +0.206) | +7.76 (+5.54; +10.94) | +5.09 (+3.20; +7.48) | +4.97 (+3.02; +7.16) |
| vento alto | 2092 | 28.71 | 22.50 | 21.70 | +0.216 (+0.148; +0.275) | +0.244 (+0.203; +0.281) | +15.81 (+12.69; +18.80) | +3.53 (+0.28; +7.01) | +5.34 (+2.73; +8.16) |

### Sem corte por hora do dia

| hora | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| 00-05 h | 3613 | 19.93 | 19.46 | 18.38 | +0.023 (-0.021; +0.070) | +0.078 (+0.044; +0.113) | +0.44 (-1.25; +2.26) | -2.32 (-3.98; -0.62) | -1.16 (-2.43; +0.14) |
| 06-11 h | 1340 | 18.15 | 19.81 | 19.22 | -0.091 (-0.162; -0.027) | -0.059 (-0.135; +0.004) | -2.99 (-4.85; -1.02) | -6.67 (-8.66; -4.59) | -6.55 (-8.47; -4.47) |
| 12-17 h | 1541 | 13.54 | 13.63 | 13.27 | -0.007 (-0.054; +0.038) | +0.020 (-0.022; +0.058) | -3.28 (-4.36; -2.11) | -2.49 (-3.68; -1.28) | -2.12 (-3.28; -0.99) |
| 18-23 h | 3574 | 17.17 | 18.16 | 17.08 | -0.058 (-0.091; -0.025) | +0.005 (-0.015; +0.022) | -2.20 (-3.35; -1.02) | -2.49 (-3.92; -1.03) | -1.28 (-2.41; -0.09) |

### Com corte por hora do dia

| hora | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| 00-05 h | 215 | 34.00 | 30.35 | 30.56 | +0.107 (+0.047; +0.147) | +0.101 (+0.042; +0.158) | +26.92 (+20.60; +31.44) | +22.85 (+17.89; +26.53) | +22.88 (+17.08; +27.50) |
| 06-11 h | 2488 | 28.54 | 22.15 | 21.24 | +0.224 (+0.164; +0.270) | +0.256 (+0.216; +0.292) | +17.29 (+14.42; +20.12) | +5.56 (+2.82; +8.13) | +6.61 (+4.42; +8.59) |
| 12-17 h | 2287 | 11.71 | 11.72 | 10.93 | -0.001 (-0.068; +0.058) | +0.067 (+0.028; +0.103) | +2.56 (+1.63; +3.58) | +1.74 (+0.53; +3.14) | +1.75 (+0.74; +2.85) |
| 18-23 h | 254 | 24.83 | 21.67 | 21.75 | +0.127 (+0.038; +0.210) | +0.124 (+0.052; +0.184) | +18.17 (+13.13; +21.42) | +14.81 (+10.07; +17.66) | +15.68 (+11.39; +18.13) |

### Todas as horas por hora do dia

| hora | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| 00-05 h | 3828 | 20.97 | 20.23 | 19.27 | +0.035 (-0.004; +0.071) | +0.081 (+0.052; +0.110) | +1.93 (+0.09; +3.75) | -0.91 (-2.56; +0.75) | +0.19 (-1.23; +1.51) |
| 06-11 h | 3828 | 25.39 | 21.36 | 20.55 | +0.159 (+0.102; +0.202) | +0.190 (+0.147; +0.229) | +10.19 (+7.80; +12.71) | +1.28 (-0.94; +3.38) | +2.00 (+0.28; +3.77) |
| 12-17 h | 3828 | 12.48 | 12.53 | 11.93 | -0.004 (-0.045; +0.035) | +0.044 (+0.015; +0.072) | +0.21 (-0.52; +1.01) | +0.04 (-0.83; +1.06) | +0.19 (-0.50; +0.99) |
| 18-23 h | 3828 | 17.78 | 18.42 | 17.43 | -0.036 (-0.072; -0.003) | +0.020 (-0.001; +0.040) | -0.85 (-2.14; +0.52) | -1.34 (-2.80; +0.15) | -0.15 (-1.32; +1.11) |

### Sem corte: dia limpo contra dia com corte em outra hora

| tipo de dia | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| dia sem corte nenhum | 2208 | 17.35 | 18.35 | 17.44 | -0.058 (-0.112; -0.017) | -0.005 (-0.049; +0.025) | -1.90 (-3.69; +0.57) | -2.94 (-4.99; -0.17) | -1.93 (-3.64; +0.34) |
| dia com corte em outra hora | 7860 | 18.00 | 18.24 | 17.32 | -0.013 (-0.054; +0.022) | +0.038 (+0.010; +0.063) | -1.42 (-2.56; -0.22) | -3.00 (-4.27; -1.68) | -2.10 (-3.09; -1.00) |

### Sem corte por mês

| mês | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 595 | 17.67 | 16.83 | 16.70 | +0.047 (+0.029; +0.072) | +0.055 (-0.011; +0.086) | -4.38 (-9.16; +0.13) | -3.89 (-8.43; +0.78) | -1.47 (-6.47; +4.62) |
| 2025-02 | 308 | 21.11 | 22.83 | 22.72 | -0.082 (-0.177; +0.052) | -0.076 (-0.181; +0.074) | +0.57 (-3.12; +9.56) | -6.20 (-9.86; +3.25) | -7.11 (-11.15; +2.25) |
| 2025-03 | 568 | 17.29 | 19.89 | 18.43 | -0.150 (-0.199; -0.110) | -0.066 (-0.137; -0.018) | -1.62 (-3.83; +0.58) | -5.85 (-8.35; -2.37) | -5.68 (-9.24; -2.93) |
| 2025-04 | 580 | 15.92 | 17.10 | 16.36 | -0.074 (-0.120; +0.019) | -0.028 (-0.043; +0.029) | -2.05 (-4.40; +1.95) | +0.56 (-1.89; +5.18) | -0.05 (-2.56; +3.27) |
| 2025-05 | 462 | 18.03 | 20.32 | 18.42 | -0.128 (-0.216; -0.070) | -0.022 (-0.067; +0.012) | -4.67 (-8.91; -1.85) | -7.30 (-11.00; -5.93) | -4.69 (-9.22; -2.78) |
| 2025-06 | 515 | 16.97 | 17.64 | 16.33 | -0.039 (-0.135; +0.116) | +0.038 (-0.062; +0.138) | +2.16 (-0.84; +5.81) | -1.46 (-6.19; +1.84) | -0.26 (-3.50; +2.52) |
| 2025-07 | 476 | 20.70 | 21.43 | 20.22 | -0.035 (-0.126; +0.028) | +0.023 (-0.023; +0.060) | -1.62 (-5.61; +2.93) | +1.65 (-2.61; +7.46) | -2.26 (-5.38; +2.82) |
| 2025-08 | 401 | 20.32 | 19.80 | 19.34 | +0.025 (-0.132; +0.105) | +0.048 (-0.033; +0.114) | -4.59 (-9.78; -0.46) | -6.35 (-9.85; -4.31) | -5.27 (-8.84; -2.49) |
| 2025-09 | 421 | 15.29 | 19.34 | 15.77 | -0.264 (-0.619; +0.043) | -0.031 (-0.158; +0.075) | +0.20 (-3.63; +5.41) | -9.12 (-14.21; -2.86) | -3.92 (-7.51; +0.78) |
| 2025-10 | 368 | 15.92 | 18.57 | 16.47 | -0.166 (-0.326; -0.001) | -0.034 (-0.199; +0.047) | -0.23 (-2.91; +2.40) | -4.35 (-7.80; -0.28) | -1.76 (-6.03; +1.58) |
| 2025-11 | 407 | 16.55 | 15.39 | 15.45 | +0.070 (-0.075; +0.131) | +0.067 (-0.027; +0.111) | +2.24 (-2.29; +4.99) | -3.29 (-6.45; -1.78) | -0.88 (-5.12; +1.07) |
| 2025-12 | 485 | 19.52 | 18.04 | 16.67 | +0.076 (-0.017; +0.143) | +0.146 (+0.064; +0.220) | +7.57 (+5.06; +11.55) | +5.21 (+3.05; +8.92) | +3.77 (+1.43; +6.32) |
| 2026-01 | 485 | 18.56 | 18.84 | 18.20 | -0.015 (-0.045; +0.030) | +0.019 (-0.005; +0.072) | -2.31 (-6.39; -0.21) | -6.72 (-9.48; -4.64) | -4.44 (-6.04; -3.10) |
| 2026-02 | 585 | 18.64 | 18.90 | 19.10 | -0.014 (-0.034; +0.023) | -0.024 (-0.086; +0.049) | -3.29 (-6.09; -1.41) | -2.93 (-5.99; -1.70) | -3.68 (-8.03; -2.36) |
| 2026-03 | 500 | 14.75 | 15.19 | 14.39 | -0.030 (-0.093; +0.066) | +0.025 (-0.025; +0.097) | -0.17 (-4.02; +2.75) | +1.75 (-1.89; +4.66) | +2.29 (-0.80; +4.31) |
| 2026-04 | 242 | 16.05 | 16.73 | 16.36 | -0.042 (-0.104; +0.062) | -0.019 (-0.079; +0.091) | -3.44 (-7.34; -1.88) | -2.17 (-6.71; +1.27) | -1.76 (-6.77; +1.21) |
| 2026-05 | 511 | 16.86 | 18.34 | 17.65 | -0.088 (-0.197; +0.000) | -0.047 (-0.118; +0.025) | -5.60 (-9.93; -3.46) | -5.80 (-8.41; -4.31) | -4.44 (-7.77; -2.70) |
| 2026-06 | 542 | 18.40 | 19.67 | 18.11 | -0.069 (-0.118; -0.036) | +0.015 (-0.047; +0.063) | -1.94 (-4.92; +2.81) | -5.56 (-7.85; -1.30) | -1.98 (-3.40; +1.18) |
| 2026-07 | 494 | 20.68 | 17.27 | 17.27 | +0.165 (+0.100; +0.263) | +0.165 (+0.094; +0.263) | -0.62 (-4.35; +5.75) | +1.59 (-1.98; +5.12) | +0.98 (-2.06; +4.70) |
| 2026-08 | 475 | 18.83 | 15.75 | 15.78 | +0.164 (+0.052; +0.244) | +0.162 (+0.073; +0.236) | -5.50 (-10.73; +0.44) | +0.40 (-3.39; +5.08) | -1.28 (-5.51; +3.72) |
| 2026-09 | 457 | 16.64 | 15.77 | 14.68 | +0.052 (-0.066; +0.190) | +0.118 (+0.058; +0.190) | -0.21 (-6.98; +4.63) | -4.61 (-8.89; -2.01) | -0.94 (-6.35; +1.94) |
| 2026-10 | 191 | 14.49 | 15.49 | 14.14 | -0.070 (-0.147; +0.105) | +0.024 (-0.056; +0.075) | -4.29 (-8.48; -2.58) | -5.08 (-8.59; -2.09) | -3.51 (-8.24; -1.43) |

### Com corte por mês

| mês | horas | RMSE ONS | RMSE R | RMSE P | skill R vs ONS | skill P vs ONS | viés ONS | viés R | viés P |
|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 149 | 23.23 | 22.96 | 24.36 | +0.011 (-0.062; +0.090) | -0.049 (-0.110; +0.019) | +14.15 (+6.29; +19.54) | +15.51 (+6.20; +21.60) | +17.22 (+8.67; +22.83) |
| 2025-02 | 340 | 32.07 | 25.29 | 23.65 | +0.211 (+0.200; +0.250) | +0.263 (+0.220; +0.350) | +27.01 (+24.35; +30.86) | +19.08 (+16.67; +21.50) | +17.41 (+13.58; +20.95) |
| 2025-03 | 152 | 25.16 | 16.28 | 16.71 | +0.353 (+0.224; +0.426) | +0.336 (+0.200; +0.458) | +17.88 (+9.34; +24.24) | +7.55 (+2.57; +11.71) | +9.53 (+4.37; +11.72) |
| 2025-04 | 140 | 21.84 | 21.22 | 21.27 | +0.028 (-0.069; +0.136) | +0.026 (-0.023; +0.166) | +9.05 (+4.07; +12.56) | +7.15 (+2.66; +10.05) | +8.45 (+2.32; +11.17) |
| 2025-05 | 282 | 18.29 | 17.19 | 18.13 | +0.060 (-0.102; +0.260) | +0.009 (-0.117; +0.180) | +5.43 (+2.40; +11.71) | +5.99 (-0.16; +9.54) | +7.39 (+0.10; +11.58) |
| 2025-06 | 205 | 27.22 | 20.91 | 20.92 | +0.232 (+0.163; +0.308) | +0.231 (+0.163; +0.380) | +16.29 (+10.45; +19.56) | +7.68 (+0.47; +10.05) | +9.12 (+1.89; +11.04) |
| 2025-07 | 268 | 18.39 | 20.07 | 18.06 | -0.091 (-0.165; -0.012) | +0.018 (-0.048; +0.081) | +8.45 (+5.15; +12.32) | +7.52 (+3.93; +12.73) | +4.39 (+0.24; +11.29) |
| 2025-08 | 343 | 29.73 | 23.81 | 21.87 | +0.199 (+0.141; +0.218) | +0.264 (+0.135; +0.305) | +17.35 (+8.68; +21.34) | +11.72 (+5.24; +14.74) | +6.31 (-0.66; +9.76) |
| 2025-09 | 299 | 27.01 | 24.14 | 19.36 | +0.106 (-0.475; +0.301) | +0.283 (+0.025; +0.389) | +14.41 (+6.94; +19.64) | -8.11 (-19.87; +2.39) | -0.16 (-6.67; +3.88) |
| 2025-10 | 376 | 28.82 | 18.02 | 19.33 | +0.375 (+0.307; +0.405) | +0.329 (+0.285; +0.423) | +17.43 (+14.31; +21.28) | +6.57 (+4.56; +9.34) | +8.24 (+4.15; +11.99) |
| 2025-11 | 313 | 24.81 | 20.02 | 19.75 | +0.193 (+0.139; +0.240) | +0.204 (+0.141; +0.242) | +13.12 (+8.29; +18.39) | +5.94 (+0.07; +12.47) | +4.90 (-1.36; +11.82) |
| 2025-12 | 259 | 20.60 | 17.86 | 15.96 | +0.133 (-0.000; +0.201) | +0.225 (+0.100; +0.271) | +7.70 (-0.14; +15.52) | +6.93 (-2.06; +16.08) | +4.91 (-2.94; +12.56) |
| 2026-01 | 259 | 22.82 | 19.45 | 20.26 | +0.148 (+0.012; +0.209) | +0.112 (+0.037; +0.146) | +8.34 (+1.71; +15.50) | +1.60 (-5.15; +9.65) | +3.64 (-3.78; +12.54) |
| 2026-02 | 87 | 15.21 | 14.61 | 14.20 | +0.040 (-0.019; +0.198) | +0.066 (+0.022; +0.095) | +4.01 (+0.80; +7.89) | -0.11 (-2.74; +3.59) | +2.10 (+0.30; +4.99) |
| 2026-03 | 244 | 14.68 | 15.02 | 13.36 | -0.023 (-0.080; +0.082) | +0.090 (+0.005; +0.174) | +5.74 (+1.56; +7.79) | +5.79 (+1.30; +7.44) | +4.20 (-0.46; +5.73) |
| 2026-04 | 214 | 18.15 | 15.37 | 15.65 | +0.153 (+0.031; +0.203) | +0.138 (+0.045; +0.161) | +9.74 (+1.66; +11.55) | +8.22 (+0.38; +10.32) | +8.22 (-0.37; +10.39) |
| 2026-05 | 233 | 15.38 | 13.72 | 12.59 | +0.108 (-0.026; +0.139) | +0.181 (+0.019; +0.236) | +6.53 (-1.36; +10.69) | +3.42 (-2.04; +6.48) | +2.82 (-2.10; +5.04) |
| 2026-06 | 178 | 16.65 | 13.53 | 14.54 | +0.188 (+0.092; +0.341) | +0.127 (+0.124; +0.200) | +7.08 (+5.20; +10.88) | +1.94 (+0.31; +5.34) | +4.40 (+1.68; +8.41) |
| 2026-07 | 250 | 17.37 | 13.40 | 12.96 | +0.229 (+0.180; +0.318) | +0.254 (+0.126; +0.385) | +5.73 (+1.05; +12.42) | +4.07 (-0.61; +9.85) | +0.36 (-3.53; +5.30) |
| 2026-08 | 269 | 15.31 | 13.14 | 14.17 | +0.142 (-0.017; +0.377) | +0.074 (-0.117; +0.186) | +0.03 (-4.61; +5.00) | -1.72 (-6.40; +2.67) | -1.98 (-7.01; +3.78) |
| 2026-09 | 263 | 20.00 | 15.40 | 13.99 | +0.230 (-0.106; +0.373) | +0.301 (+0.112; +0.448) | +9.67 (+4.14; +14.43) | -6.95 (-10.78; -3.63) | +1.43 (-2.81; +4.57) |
| 2026-10 | 121 | 20.80 | 13.31 | 11.30 | +0.360 (+0.235; +0.494) | +0.457 (+0.408; +0.573) | +9.74 (+7.23; +11.95) | -7.33 (-9.36; -4.76) | -1.82 (-4.33; -0.56) |

### Decomposição do MSE sem corte (MSE = viés² + variância)

| modelo | viés do modelo | viés do ONS | MSE do modelo | MSE do ONS | diferença de MSE | parcela do viés² (viés²_modelo − viés²_ONS) / diferença | IC do viés do modelo |
|---|---|---|---|---|---|---|---|
| R | -2.99 | -1.52 | 333.7 | 319.0 | +14.6 | 45 % | -2.99 (-4.10; -1.89) |
| P | -2.07 | -1.52 | 301.0 | 319.0 | -18.1 | n/d (o modelo ganha) | -2.07 (-2.95; -1.12) |

### Previsão de geração POTENCIAL (lê os caches da H16; sem treino novo)

`A` = LightGBM multi-NWP com o alvo realizado (é o R); `pot` = o mesmo com o alvo `y + corte`; `P + (pot − A)` é uma **aproximação indicativa** da produção com o alvo potencial (soma à mistura de produção o que o alvo potencial muda no LightGBM; não foi treinada nem validada). Potencial = `y + corte` limitado à capacidade.

| recorte | referência de erro | modelo | RMSE | viés | skill vs `val_previsao` (IC 95 %) |
|---|---|---|---|---|---|
| sem corte | realizado | A (= R) | 18.27 | -2.99 (-4.10; -1.89) | -0.023 (-0.055; +0.008) |
| sem corte | realizado | pot | 17.34 | -0.21 (-1.23; +0.78) | +0.029 (+0.004; +0.053) |
| sem corte | realizado | P | 17.35 | -2.07 (-2.95; -1.12) | +0.029 (+0.004; +0.052) |
| sem corte | realizado | P + (pot − A) | 17.59 | +0.71 (-0.27; +1.71) | +0.015 (-0.009; +0.039) |
| com corte | realizado | A (= R) | 18.80 | +5.05 (+3.02; +7.12) | +0.178 (+0.131; +0.218) |
| com corte | realizado | pot | 25.44 | +16.51 (+14.87; +18.25) | -0.112 (-0.144; -0.083) |
| com corte | realizado | P | 18.09 | +5.59 (+3.91; +7.40) | +0.209 (+0.173; +0.243) |
| com corte | realizado | P + (pot − A) | 27.26 | +17.05 (+15.14; +18.96) | -0.192 (-0.260; -0.129) |
| todas | potencial | A (= R) | 19.74 | -6.52 (-7.66; -5.30) | -0.134 (-0.190; -0.083) |
| todas | potencial | pot | 16.12 | -0.78 (-1.57; +0.11) | +0.074 (+0.052; +0.093) |
| todas | potencial | P | 18.52 | -5.73 (-6.63; -4.81) | -0.064 (-0.096; -0.035) |
| todas | potencial | P + (pot − A) | 16.79 | +0.01 (-0.89; +1.02) | +0.035 (+0.010; +0.057) |
| todas | potencial | `val_previsao` do ONS | 17.40 | -3.42 (-4.30; -2.49) | referência |

Pareado, sem corte, contra o `A` (= R), skill = 1 − RMSE do modelo / RMSE de `A` (IC 95 %, blocos de 7 dias):

| modelo | skill contra A, sem corte | skill contra A, com corte |
|---|---|---|
| pot | +0.051 (+0.035; +0.067) | -0.353 (-0.419; -0.284) |
| P | +0.050 (+0.031; +0.071) | +0.038 (+0.004; +0.076) |

<!-- GERADO:FIM -->

## Como reproduzir

```
PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python scripts/experiments/cacimbas_ramps.py --part 2
```

Lê `data/processed/operational_d1_preds_plant_cacimbas_b_mnwp.parquet`, `curtailment_tournament_cacimbas_pot.parquet`, `calib_seed_cacimbas.parquet` (via `conformal_level.load_rows`) e `data/operational/ons_forecast/cacimbas.parquet`; não chama a Open-Meteo. Leva cerca de 4 s.
