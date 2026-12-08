# Pesos de recência no treino do LightGBM (H84)

## Pré-registro

Escrito em 2026-10-23 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhum modelo foi ajustado com pesos de amostra, e nenhum CRPS, RMSE, cobertura, PIT ou ganho de qualquer braço ponderado ou do placebo (definidos abaixo) foi calculado. Os únicos números vistos são os já registrados em `wind_bias_drift.md` (H63) e `ne_bias_hl.md` (H60), citados abaixo. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` (ou o fim do arquivo), sem as quebras de linha finais.

O estudo tem uma só parte, **H84a**, retrospectiva e de desenvolvimento, que decide só se o treino ponderado vira candidato a sombra. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

A ideia é a I13 do levantamento de 2026-10-23. Hoje o treino do LightGBM (`models.d1.D1QuantileModel.fit`) dá o mesmo peso a toda linha de 2024-03-01 até o corte do mês; `src/` não tem `sample_weight` nem `init_model`. O regime muda: a normalização por `scale` (máx. móvel de 365 dias da geração) deriva cerca de 8 %/ano enquanto a energia por vento NWP não cresce, porque o corte absorve a expansão (H63, `wind_bias_drift.md`), e a correção do viés recente já mostrou que o dado novo informa (H36/H60: o viés da mediana da eólica do NE cresce de 0,49 em 2024 a 0,65 em 2026 em P(y ≤ q50)). As correções de H36, H60, H66 e H67 agem **depois** do modelo; a H84 muda o **treino**: o modelo pondera o dado recente. O que não foi visto: nenhum modelo ponderado foi ajustado, em nenhuma série.

### Hipótese

Na receita de produção, dar a cada linha de treino o peso `0,5^(idade / h)` (h = 365 dias), com a idade contada do corte do mês até o rótulo da linha, reduz o CRPS completo da D+1 contra o treino uniforme, e o ganho não é obtido por qualquer perda de amostra efetiva (placebo: os mesmos pesos embaralhados entre as linhas).

### Séries

Células decisivas (**m = 3**): `ne_eol`, `ne_sol` e `cacimbas` (usina prioritária). `malhadinha` é **controle**: nunca pode piorar. Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, UTC−3 (Fortaleza).

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

Tudo é a receita de produção da série, **uma única mudança**: o `sample_weight` do `fit` dos três boosters (q0.1, q0.5, q0.9).

1. **Idade.** Para o modelo do mês m (treino: linhas com `issue_date` ≥ `NWP_TRAIN_START` e `target_time` ≤ `obs_cutoff(m)`, o corte do `fit_month_model`), a idade de uma linha é `(obs_cutoff(m) − target_time) / 1 dia`, fracionária, ≥ 0. O corte é o do mês do modelo, nunca a data de hoje nem o último rótulo do quadro inteiro.
2. **Peso.** `w = 0,5^(idade / h)`, depois normalizado para **média 1** sobre as linhas efetivamente usadas no ajuste (`y` observado e `scale` > 0). **h = 365 dias** é o braço **W** (o primário). **h = 180 dias** é o braço **W180** (descritivo, fora do portão). Os dois h foram fixados a priori e **não** foram escolhidos com dados: o treino só começa em 2024-03 e a janela anterior ao desenvolvimento (2024) não tem validação separada.
3. **Parada antecipada das usinas.** Nas usinas eólicas (`plants_d1.recipe`: `WIND_PARAMS`, `WIND_EARLY_STOPPING`), a sonda de parada antecipada usa os mesmos pesos na parte de ajuste e a validação sem peso (a perda de pinball na janela final). O resto da receita das usinas é o de produção: viés recente de 14 dias, mistura 0,2 LightGBM + 0,8 média dos membros (AE, N-HiTS, TFT; os membros são os do cache de produção, **inalterados**), e o calibrador `mondrian_median_aci`. O efeito do peso nas usinas chega, portanto, diluído pelo peso 0,2 do LightGBM na mistura; é o que a produção entrega e é isso que se mede.
4. **NE.** A receita de produção do NE (GFS + IFS + ICON, `operational_d1.walk_forward`, `models.d1._PARAMS` sem ajuste, refit mensal) e o calibrador de produção da série (`CALIBRATOR`), com o recorte em [0, capacidade SIGA do dia de emissão].
5. **Nada mais muda:** features, parâmetros, janela inicial, refit mensal e calibrador. Parâmetros livres escolhidos com dados: **0**.

### Braços

Todos sobre as mesmas linhas (dia de emissão em 2025-01-01..2026-10-12, `y`, q50 e grade densa finitos em todos; solar com `clearsky_ghi` > 0).

- **P** = produção recalculada pelo mesmo código, que tem de reproduzir os caches de produção **bit a bit** (|Δq50| máx. **0**; NE: `operational_d1_preds_eol_b_mnwp.parquet` e `..._sol_b_mnwp.parquet`; usinas: a semente `calib_seed_<id>.parquet` e o cache LightGBM `operational_d1_preds_plant_<id>_b_adv.parquet`, como em `plants_obs_wind.reproduces_caches`; senão é defeito do estudo e o resultado não é lido).
- **W** = P com os pesos de h = 365 dias. **W180** = h = 180 dias (descritivo).
- **Wp** (placebo) = W com os pesos **embaralhados entre as linhas** de cada ajuste (o mesmo multiconjunto de pesos, atribuição aleatória; semente 0 + índice do mês): tem a mesma perda de amostra efetiva e nenhuma ordem temporal.

### H84a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com refit mensal (nenhum ajuste vê o mês que pontua). O aquecimento do conformal é o de produção (a partir de 2024-10-01).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada) de W contra P, `1 − CRPS_W / CRPS_P`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, a reamostragem de `night_blend.crps_block_skill`) a **98,33 %** (Bonferroni, m = 3 células decisivas). O IC de 95 % é reportado ao lado. "IC" sem nível é o de 98,33 %.
- **Secundárias:** ganho do RMSE do q50 (IC 95 %, `models.d1.block_bootstrap_skill`); cobertura de 80 %; largura; P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10); por ano e por bloco de 6 h; W contra Wp (CRPS, IC 98,33 %).
- **Descritivas (não decidem):** W180 contra P e contra W; a amostra efetiva `(Σw)² / Σw²` e a razão entre o maior e o menor peso do último ajuste de cada série; o ganho por mês; o skill contra a referência forte R da H57 onde estiver em cache.

#### Portão G84 (vira candidata a sombra?)

Calculado por `scripts/experiments/recency_weights.py --stage describe`, a criar depois do commit deste registro. Vale para a célula s (`ne_eol`, `ne_sol`, `cacimbas`) se, ao mesmo tempo:

1. **CRPS completo contra a produção:** ganho de W contra P ≥ **1,0 %** (estimativa pontual) **e** limite inferior do IC (98,33 %) > 0;
2. **Placebo:** ganho de CRPS de W contra Wp com limite inferior do IC (98,33 %) > 0;
3. **Estabilidade:** estimativa pontual do ganho de CRPS de W contra P > 0 em 2025 e em 2026 separadamente;
4. **RMSE do q50:** ganho pontual de W contra P ≥ 0;
5. **Calibração:** cobertura do intervalo de 80 % de W em **0,80 ± 0,03** e desvio máximo do PIT de 10 classes de W **menor ou igual** ao de P mais 0,01;
6. **Controle:** na `malhadinha`, W contra P com estimativa pontual ≥ −0,5 % **e** limite superior do IC de 95 % > 0. Se o controle falha, o portão não vale em nenhuma célula;
7. **Igualdade:** P reproduz os caches de produção (|Δq50| máx. 0) em todas as séries, e a receita com todos os pesos iguais a 1 devolve o ajuste não ponderado bit a bit.

Se G84 vale em s, o treino ponderado é **candidata a sombra** em s (rótulo máximo; nada é declarado por este estudo). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_recency_weights.py`:

1. **Só o passado.** O peso de uma linha depende só do seu `target_time` e do corte do mês; acrescentar ao quadro linhas com `target_time` > corte (ou corromper o `y` e as features delas) não muda o modelo do mês nem as suas previsões (tolerância zero).
2. **Controle vermelho permanente.** Uma versão que mede a idade a partir do último rótulo do quadro inteiro (olha o futuro) muda de peso quando linhas futuras são acrescentadas, e é apanhada pelo teste 1.
3. **Forma do peso.** Média 1 sobre as linhas usadas; não crescente com a idade; razão 0,5 entre idades que diferem de h; todos os pesos iguais a 1 reproduzem o `D1QuantileModel.fit` não ponderado **bit a bit** (previsões idênticas) com e sem parada antecipada.
4. **Placebo.** Wp preserva o multiconjunto de pesos de cada ajuste, muda a atribuição, e é determinístico (semente 0 + mês).
5. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** o P do estudo é `operational_d1.walk_forward` (NE) e a receita das usinas de `plants_obs_wind.walk_forward` bit a bit, e rodar o estudo não altera nenhum insumo de produção.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a produção de cada série; não há sombra de treino ponderado. W só entra na família de promoção se vencer P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50 (o recorte já foi visto pelos diagnósticos H60/H63, declarado). Entrando, m = 11 passa a 11 + (nº de células que entram); sem isso, W fica descritiva e m não muda.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive o G84); W180, os recortes por ano, bloco e mês, a amostra efetiva (descrevem, não decidem); qualquer variante derivada depois de ver resultado (outro h, peso por estação, peso por regime de corte, janela deslizante em vez de decaimento, `init_model` ou ajuste fino semanal): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/models/d1.py`, `forecast_daily`, a receita ou o calibrador de produção, nem nenhum artefato de `data/operational/models/`. O peso vive só no script do estudo (uma subclasse local de `D1QuantileModel`). Não declara sombra e não aparece no site, nos endpoints nem em produto nenhum.

### Fora do escopo

Ajuste fino semanal com `init_model` (a segunda metade da I13: precisaria de um desenho de continuação de boosting e de seu próprio registro), pesos por regime ou por mês do ano, e qualquer série além das quatro.

### Leituras que o registro deixa ao código

- A implementação da subclasse ponderada (cópia mínima do `fit`/`_best_iterations` de `D1QuantileModel` com `sample_weight`) e o nome dos arquivos de saída e do `gate.json`.
- A semente exata do placebo por mês (semente 0 + ordinal do mês) e o formato da amostra efetiva reportada.
- Em qual passo do pipeline das usinas o `reproduces_caches` é conferido (o do estudo `plants_obs_wind`).

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/recency_weights.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/recency_weights.py --stage describe` em 2026-10-23. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se o treino ponderado vira candidato a sombra (portão G84), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_recency_weights.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. As leituras que o texto deixou ao código estão em "Desvio do pré-registro".

### Verificações

- NE eólica: 15414 horas pontuadas em 646 dias de emissão; P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; pesos todos iguais a 1 contra o ajuste simples: max |Δ| = 0.00e+00.
- NE solar: 7738 horas pontuadas em 646 dias de emissão; P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; pesos todos iguais a 1 contra o ajuste simples: max |Δ| = 0.00e+00.
- Cacimbas: 15438 horas pontuadas em 647 dias de emissão; P contra o cache de produção: lgbm: 0.00e+00 (faltantes 0), seed: 0.00e+00 (faltantes 0); pesos todos iguais a 1 contra o ajuste simples: max |Δ| = 0.00e+00.
- Malhadinha: 15438 horas pontuadas em 647 dias de emissão; P contra o cache de produção: lgbm: 0.00e+00 (faltantes 0), seed: 0.00e+00 (faltantes 0); pesos todos iguais a 1 contra o ajuste simples: max |Δ| = 0.00e+00.

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

**NE eólica** (último ajuste: 22343 linhas; amostra efetiva W 17834, W180 11647; razão maior/menor peso W 5.9, W180 37.0)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 0,803 | 5032 | 0,0380 |
| W | 1105.5 | 2068.1 | 0,614 | 0,803 | 0,803 | 5003 | 0,0329 |
| W180 | 1098.1 | 2036.2 | 0,602 | 0,801 | 0,801 | 5040 | 0,0360 |
| Wp | 1115.7 | 2090.9 | 0,611 | 0,804 | 0,804 | 4994 | 0,0349 |

**NE solar** (último ajuste: 22343 linhas; amostra efetiva W 17834, W180 11647; razão maior/menor peso W 5.9, W180 37.0)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| W | 494.2 | 934.2 | 0,488 | 0,799 | 0,799 | 2262 | 0,0099 |
| W180 | 494.4 | 929.3 | 0,490 | 0,798 | 0,798 | 2270 | 0,0115 |
| Wp | 494.7 | 940.7 | 0,482 | 0,799 | 0,799 | 2255 | 0,0092 |

**Cacimbas** (último ajuste: 22343 linhas; amostra efetiva W 17834, W180 11647; razão maior/menor peso W 5.9, W180 37.0)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 9.7 | 17.6 | 0,523 | 0,799 | 0,803 | 43 | 0,0292 |
| W | 9.7 | 17.6 | 0,523 | 0,799 | 0,803 | 43 | 0,0300 |
| W180 | 9.7 | 17.6 | 0,524 | 0,800 | 0,804 | 43 | 0,0302 |
| Wp | 9.7 | 17.6 | 0,522 | 0,799 | 0,804 | 43 | 0,0280 |

**Malhadinha** (último ajuste: 22343 linhas; amostra efetiva W 17834, W180 11647; razão maior/menor peso W 5.9, W180 37.0)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 2.7 | 4.9 | 0,534 | 0,807 | 0,807 | 12 | 0,0603 |
| W | 2.7 | 4.9 | 0,533 | 0,807 | 0,807 | 12 | 0,0598 |
| W180 | 2.7 | 4.9 | 0,535 | 0,807 | 0,807 | 12 | 0,0603 |
| Wp | 2.7 | 4.9 | 0,533 | 0,807 | 0,807 | 12 | 0,0606 |

### Ganhos de CRPS completo (IC 98,33 % de bloco de 7 dias; IC de 95 % ao lado) e de RMSE do q50 (IC 95 %)

**NE eólica**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| W vs P | +1,45 % [+0,50; +2,38] | +1,45 % [+0,70; +2,25] | +1,29 % | +1,66 % | +1,84 % [+1,00; +2,74] | +1,57 % | +2,24 % |
| W vs Wp | +0,91 % [-0,14; +1,93] | +0,91 % [+0,09; +1,78] | +0,48 % | +1,52 % | +1,09 % [+0,08; +2,02] | +0,69 % | +1,67 % |
| W180 vs P | +2,11 % [+0,45; +3,67] | +2,11 % [+0,75; +3,46] | +2,03 % | +2,22 % | +3,35 % [+1,73; +4,95] | +2,53 % | +4,56 % |
| W180 vs W | +0,67 % [-0,54; +1,89] | +0,67 % [-0,37; +1,67] | +0,75 % | +0,56 % | +1,54 % [+0,34; +2,74] | +0,97 % | +2,38 % |
| Wp vs P | +0,54 % [-0,40; +1,36] | +0,54 % [-0,21; +1,23] | +0,82 % | +0,14 % | +0,76 % [+0,06; +1,48] | +0,89 % | +0,58 % |

**NE solar**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| W vs P | +0,16 % [-1,40; +1,39] | +0,16 % [-1,06; +1,18] | -0,01 % | +0,37 % | +0,37 % [-0,91; +1,38] | -0,13 % | +0,90 % |
| W vs Wp | +0,10 % [-1,27; +1,25] | +0,10 % [-1,06; +1,04] | -0,57 % | +0,91 % | +0,70 % [-0,64; +1,66] | -0,50 % | +1,97 % |
| W180 vs P | +0,13 % [-1,68; +1,77] | +0,13 % [-1,36; +1,54] | -0,67 % | +1,12 % | +0,88 % [-0,92; +2,44] | -0,30 % | +2,19 % |
| W180 vs W | -0,03 % [-1,46; +1,36] | -0,03 % [-1,13; +1,14] | -0,66 % | +0,75 % | +0,52 % [-0,69; +1,88] | -0,17 % | +1,29 % |
| Wp vs P | +0,06 % [-0,95; +1,26] | +0,06 % [-0,76; +1,01] | +0,56 % | -0,55 % | -0,33 % [-1,13; +0,69] | +0,37 % | -1,09 % |

**Cacimbas**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| W vs P | -0,08 % [-0,18; +0,03] | -0,08 % [-0,16; +0,00] | -0,04 % | -0,14 % | -0,02 % [-0,10; +0,05] | +0,00 % | -0,07 % |
| W vs Wp | -0,05 % [-0,17; +0,05] | -0,05 % [-0,15; +0,03] | -0,04 % | -0,07 % | -0,01 % [-0,10; +0,07] | -0,01 % | -0,03 % |
| W180 vs P | -0,13 % [-0,28; +0,01] | -0,13 % [-0,26; -0,02] | +0,01 % | -0,34 % | -0,08 % [-0,20; +0,04] | +0,04 % | -0,28 % |
| W180 vs W | -0,06 % [-0,17; +0,05] | -0,06 % [-0,15; +0,04] | +0,04 % | -0,20 % | -0,06 % [-0,14; +0,03] | +0,03 % | -0,21 % |
| Wp vs P | -0,03 % [-0,10; +0,05] | -0,03 % [-0,08; +0,03] | +0,00 % | -0,07 % | -0,01 % [-0,06; +0,04] | +0,01 % | -0,04 % |

**Malhadinha**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| W vs P | +0,10 % [-0,03; +0,25] | +0,10 % [-0,01; +0,22] | +0,28 % | -0,17 % | +0,08 % [-0,02; +0,20] | +0,22 % | -0,17 % |
| W vs Wp | +0,04 % [-0,10; +0,18] | +0,04 % [-0,08; +0,16] | +0,20 % | -0,21 % | +0,05 % [-0,05; +0,16] | +0,19 % | -0,20 % |
| W180 vs P | +0,01 % [-0,16; +0,20] | +0,01 % [-0,14; +0,16] | +0,23 % | -0,31 % | +0,02 % [-0,11; +0,16] | +0,21 % | -0,31 % |
| W180 vs W | -0,09 % [-0,23; +0,06] | -0,09 % [-0,21; +0,03] | -0,05 % | -0,14 % | -0,05 % [-0,16; +0,05] | -0,01 % | -0,14 % |
| Wp vs P | +0,06 % [-0,03; +0,18] | +0,06 % [-0,02; +0,15] | +0,08 % | +0,05 % | +0,03 % [-0,05; +0,11] | +0,03 % | +0,03 % |

### Portão G84

| item | NE eólica | NE solar | Cacimbas |
|---|---|---|---|
| 1 CRPS de W contra P ≥ 1,0 % e IC > 0 | vale | não vale | não vale |
| 2 W contra Wp com IC > 0 | não vale | não vale | não vale |
| 3 ganho > 0 em 2025 e 2026 | vale | não vale | não vale |
| 4 RMSE do q50 ≥ 0 | vale | vale | não vale |
| 5 cobertura 0,80 ± 0,03 | vale | vale | vale |
| 5 PIT não pior que P + 0,01 | vale | vale | vale |
| 7 igualdade (P e pesos 1) | vale | vale | vale |
| 6 controle (Malhadinha: W contra P +0,10 %, IC 95 % [-0,01 %; +0,22 %]) | vale | vale | vale |

- NE eólica: W contra P, CRPS +1,45 % [+0,50; +2,38]; **G84 não vale**.
- NE solar: W contra P, CRPS +0,16 % [-1,40; +1,39]; **G84 não vale**.
- Cacimbas: W contra P, CRPS -0,08 % [-0,18; +0,03]; **G84 não vale**.

**Resultado de G84:** **não vale** em nenhuma célula: o treino ponderado fica **descritivo**, nada é emitido nem declarado.

<!-- G84 {"cells": {"cacimbas": false, "ne_eol": false, "ne_sol": false}, "control": true, "holds": false} -->

### Família de Holm (relato)

Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, W contra P (a entrada pede G84 e os dois limites inferiores, de CRPS completo e de RMSE do q50, > 0):

- NE eólica: CRPS +1,66 % [+0,42; +2,38], RMSE +2,24 % [+1,04; +2,82] → não entra na família.
- NE solar: CRPS +0,37 % [-1,71; +1,79], RMSE +0,90 % [-1,28; +2,57] → não entra na família.
- Cacimbas: CRPS -0,14 % [-0,28; +0,00], RMSE -0,07 % [-0,19; +0,05] → não entra na família.

### Leitura (descritiva, não é veredito)

1. Só a eólica do NE responde. W (h = 365 dias) ganha +1,45 % de CRPS completo contra P (IC 98,33 % [+0,50; +2,38]), +1,84 % de RMSE do q50, +1,29 % em 2025 e +1,66 % em 2026, com cobertura 0,803: os itens 1, 3, 4, 5 e 7 valem. O item 2 **falha**: W contra o placebo Wp é +0,91 % [−0,14; +1,93] (IC de 95 % [+0,09; +1,78]), e o próprio Wp, com os mesmos pesos embaralhados, ganha +0,54 % [−0,40; +1,36] contra P, ou seja, cerca de um terço do ganho de W aparece sem a ordem temporal (efeito de menor amostra efetiva, 17,8 mil de 22,3 mil linhas, e não de recência).
2. O braço descritivo W180 vai além na eólica do NE: +2,11 % [+0,45; +3,67] de CRPS e +3,35 % [+1,73; +4,95] de RMSE contra P, +2,03 % em 2025 e +2,22 % em 2026; contra W, +0,67 % [−0,54; +1,89], indistinguível. O ganho cresce com o decaimento (h de 365 para 180 dias), coerente com a deriva de regime da H63, mas h = 180 não é o braço primário e foi visto depois, de modo que serve só para gerar uma hipótese. Os pesos não corrigem o viés da mediana (P(y ≤ q50) 0,614 em P e W, 0,602 em W180).
3. Na solar do NE (W contra P +0,16 % [−1,40; +1,39]) e nas usinas (Cacimbas −0,08 % [−0,18; +0,03], Malhadinha +0,10 %) o efeito é nulo. Nas usinas ele chega diluído pelo peso 0,2 do LightGBM na mistura com os membros, e a variação de CRPS fica abaixo de 0,15 %. A Malhadinha, controle, não piora (IC 95 % [−0,01; +0,22]).
4. **O portão G84 não vale em nenhuma célula.** Recomendação: descartar o treino ponderado de h = 365 dias como candidato. Se o Tier 1 quiser perseguir a eólica do NE, é um registro novo (por exemplo h = 180 dias, contra o placebo de pesos embaralhados do mesmo h e contra as fontes que já passaram, `ne_ens`, `plan_cut_state`), com o ganho declarado de +1,5 a +2 % e a ressalva de que ele nasceria de dado já visto.

## Desvio do pré-registro

Escrito em 2026-10-23, **antes** de qualquer número do treino ponderado (nenhum modelo com `sample_weight` foi ajustado em dado real; as únicas leituras de dado real foram o nome e as colunas dos caches de produção e a prova, em H83, de que a mediana da grade difere do `q0.5` do quadro na `ne_sol`). A seção "## Pré-registro" não muda (sha256 `04f2c8f6f971…1ae0280`). São leituras que o texto deixou ao código, ou que ele torna ambíguas, e uma correção de um teste que o texto descreve e que não pode ser construído; nenhuma muda o método, os braços, as métricas ou o portão.

1. **O controle vermelho do teste 2 não é construível como descrito.** O texto diz que uma versão que mede a idade a partir do último rótulo do quadro inteiro "muda de peso quando linhas futuras são acrescentadas". Com a normalização para média 1, deslocar o corte soma uma constante a todas as idades e o fator `0,5^(−c/h)` sai na normalização: os pesos são **idênticos** para qualquer corte (provado em `tests/experiments/test_recency_weights.py`). Logo, o corte não é um canal de vazamento, e o controle vermelho passa a ser o do filtro de treino: um walk-forward sem a condição `target_time ≤ corte` (que deixa entrar os rótulos do próprio mês) é apanhado pelo teste 1 (envenenamento dos rótulos posteriores ao corte e de toda coluna dos dias de emissão posteriores ao mês).
2. **Semente do placebo.** `0 + (ano − 2000)·12 + mês` do mês do modelo (2025-01 → 301), uma permutação por ajuste (`numpy.random.default_rng(semente).permutation` dos pesos de W).
3. **NE: a entrega.** O braço entregue da NE é o `deliver` das H76 e H82 (calibrador de produção sobre os resíduos do próprio braço, mediana, intervalo e grade recortados a [0, capacidade SIGA do dia de emissão]); a eólica usa `CALIBRATOR["eol"]` e a solar `CALIBRATOR["sol"]`, com a capacidade `SOL` ou `EOL` do SIGA. A solar pontua só com `clearsky_ghi` > 0.
4. **Mediana, cobertura e PIT** seguem as leituras 1, 2, 4, 6 e 7 do desvio da H83 (a mediana da grade em todos os braços; cobertura do intervalo entregue e, ao lado, a da grade; o IC de CRPS de `algo_gate.block_skill_ci`; os recortes e a "Família de Holm" pelo IC de 95 %).
5. **Igualdade (item 7).** NE: o q0.1, o q0.5 e o q0.9 de P contra o cache `operational_d1_preds_{eol,sol}_b_mnwp.parquet` (maior |Δ| exatamente 0, sem linha faltante). Usinas: `plants_obs_wind.reproduces_caches` (LightGBM `b_adv` e semente `calib_seed`, tolerância 1e-6 daquele estudo; o P das usinas é o `plants_obs_wind.walk_forward`, a receita de produção). Nas duas, um ajuste de um mês (2025-06) com `sample_weight` todo igual a 1 contra o ajuste simples, |Δ| exatamente 0, com a parada antecipada nas usinas.
6. **Insumos das usinas.** A série das usinas é a do vintage `04d5e55` (`plants_obs_wind.vintage_series`), os membros são os do cache de produção (`plants_obs_wind.cached_members`, que recusa treinar), e o recorte do quadro é o do último dia de emissão 2026-10-12.
7. **Saídas.** `data/processed/recency_weights/gate.json`; a seção "## Resultado" é gerada pelo script e gravada só se o sha256 do pré-registro confere.
