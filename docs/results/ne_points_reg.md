# Eólica do NE com os índices regionais da H50 e a regularização R da H98 (H101)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `scripts/experiments/ne_wind_points_plan.py` (H100), `scripts/experiments/ne_wind_union.py`, `scripts/experiments/ne_regularization.py`, `scripts/experiments/ne_ensemble_control.py` e os documentos `ne_wind_points_plan.md`, `ne_regularization.md` e `ne_nwp_points.md`. Os números dessas hipóteses já publicados foram vistos (abaixo). **O braço AR desta hipótese já foi visto em parte**: a H100 mediu R sobre A + o plano do ONS (AVR contra AV +1,29 % [+0,59; +2,11]), não sobre A; nenhum modelo com os 9 índices e R sem o plano foi ajustado, e nenhum número dos braços abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H101a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

- **H50** (`ne_nwp_points.md`, sombra `ne_points`): os 9 índices regionais de vento (braço A), a melhor receita da eólica do NE no desenvolvimento (H97: o ensemble não acrescenta a ela).
- **H98** (`ne_regularization.md`): na eólica do NE, a regularização escolhida numa grade fixa pela validação de **2024**, R = (`subsample` 1,0; `colsample_bytree` 0,7; `min_child_samples` 40), sobre a receita de produção; a leitura foi "a escolha de 2024 não se distingue de um sorteio na grade" (R contra o ponto sorteado Rp = (0,8; 1,0; 40)).
- **H100** (`ne_wind_points_plan.md`): sobre A + o plano, R ganhou +1,29 % [+0,59; +2,11]; a média de 4 sementes por cima de R não se estabeleceu (+0,38 % [−0,12; +0,85]). A leitura da H100 indicou este registro: R sobre A, sem o plano (sem a questão da paridade do plano).

Consequência, declarada antes: R já foi visto ganhando sobre AV, e o período foi usado por H50, H97, H98 e H100; o portão G101 é **necessário, nunca suficiente**.

### Hipótese

Na eólica do NE, o LightGBM da receita A (produção + os 9 índices da H50) com a regularização R da H98, fixada em 2024, reduz o CRPS completo da D+1 contra A, e a escolha de 2024 não é pior que o ponto sorteado da mesma grade.

### Série

`ne_eol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3. Célula única: **m = 1**, IC de 95 %.

### Dados e receita (tudo reusado, nada reescrito)

- **Quadro dos pontos e A:** `ne_wind_union.points_frame` e a lista de features de A da H50 (como na H97 e na H100).
- **R e Rp:** `ne_regularization.overrides((1,0; 0,7; 40))` e `ne_regularization.overrides((0,8; 1,0; 40))`, os pontos escolhido e sorteado da H98 para a eólica do NE, **fixos** (não reescolhidos aqui); o walk-forward é `ne_ensemble_control.walk_forward_with` (o de produção com esses parâmetros).
- **Sementes (descritivo):** `random_state` 0, 1, 2 e 3 com R, média com pesos 1/4 (`ne_per_nwp.combine`).
- **Treino, calibrador e recorte:** os de produção (`operational_d1.walk_forward`, refit mensal desde `NWP_TRAIN_START`, `mondrian_median_aci`, recorte em [0, capacidade SIGA do dia de emissão], `ne_ifs_ens.deliver`).
- **Sem rede:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network`.

Parâmetros livres escolhidos com dados neste estudo: **0** (R e Rp vêm da H98).

### Braços

- **P** = produção (quadro de produção; reproduz o cache bit a bit; usada só no alinhamento e nas descritivas).
- **A** = a receita da H50 (`ne_points`); reproduz `operational_d1_preds_points_A.parquet` bit a bit, senão o estudo para.
- **AR** = A com R, `random_state` 0 (o braço **primário**).
- **ARp** (placebo da escolha) = A com Rp, `random_state` 0: uma regularização sorteada da mesma grade, o teste de escolha da H98.
- **AB** (descritivo) = a média de AR nas sementes 0..3.

### H101a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, q50, intervalo e grade densa finitos (`ne_wind_union.align`).

- **Primária:** ganho relativo do **CRPS completo** de AR contra A, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** AR contra ARp; RMSE do q50 de AR contra A (`models.d1.block_bootstrap_skill`); por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** AB contra AR e contra A; ARp contra A; todos contra P; NMAE e NRMSE do q50 de P, A, AR e AB e do `val_programado` do ONS em % da capacidade SIGA da data-alvo, em todas as horas e por estado de corte (com corte: corte do NE > 1 % da capacidade), pelas funções de `standard_metrics.py`, com IC 95 % das diferenças AR − A e AR − ONS. O `val_programado` sai ~7 h depois da emissão das 13:00, e o estado de corte é o realizado do dia-alvo (estratificação depois do fato).

#### Portão G101 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_points_reg.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo:** ganho de AR contra A com limite inferior do IC 95 % > 0;
2. **Escolha:** estimativa pontual do ganho de CRPS de AR contra ARp ≥ 0 (a escolha de 2024 não é pior que um sorteio; a mesma regra da H98, item 5);
3. **Estabilidade:** estimativa pontual do ganho de CRPS de AR contra A > 0 em 2025 **e** ≥ 0 em 2026;
4. **RMSE do q50:** ganho pontual de AR contra A ≥ 0;
5. **Calibração:** cobertura do intervalo entregue de 80 % de AR em **0,80 ± 0,02** e desvio máximo do PIT de AR ≤ o de A + 0,01;
6. **Igualdade:** P e A reproduzem as gravações bit a bit.

**Leitura da escolha (fixada aqui):** se AR contra ARp tiver IC 95 % > 0, "a escolha de 2024 informa"; senão, "regularização genérica" (AR pode valer o portão e ainda assim não se distinguir de um sorteio da grade; isso é relatado). Se G101 vale, a variante é **candidata a sombra** `ne_points_reg` (rótulo máximo; declarar é decisão do Tier 1). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_points_reg.py`:

1. **Envenenamento do futuro, tolerância zero.** Corromper o realizado, o NWP e os índices de dias posteriores ao corte de produção do primeiro dia D de um mês deixa os quantis de AR (brutos, intervalo e grade densa) de todos os dias de emissão até D **idênticos**; corromper a partir de D−2 os muda.
2. **Os parâmetros.** AR usa exatamente R, ARp exatamente Rp, os dois com `random_state` 0; AB é a média com pesos 1/4 de R nas sementes 0..3; uma versão com os parâmetros de produção falha.
3. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** nenhum ajuste vê alvo do mês pontuado; P é `operational_d1.walk_forward` bit a bit; `walk_forward_with` restaura o modelo de produção depois de cada braço (um braço sem parâmetros depois de AR é A bit a bit).

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_points`** (A). AR só entraria na família de promoção se G101 valesse **e** vencesse A no recorte 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G101; os descritivos; qualquer variante derivada depois de ver o resultado (outra regularização, outra grade, outra escolha, mais sementes, o plano junto, a solar, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a emissão ou o site. Não declara sombra. Não baixa dado nem acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_points_reg.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_points_reg.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G101), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_points_reg.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

Insumos: o quadro de produção e o dos pontos da H50 (22631 linhas), o realizado até 2026-10-12 23:00:00-03:00, a capacidade SIGA e o calibrador de produção. R = (1.0, 0.7, 40), Rp = (0.8, 1.0, 40) (da H98), sementes (0, 1, 2, 3).

### Verificações

- **Igualdade:** P contra o cache de produção 17622 linhas, 0 faltantes, |Δ| máx. 0.00e+00; A contra `operational_d1_preds_points_A.parquet` 17622 linhas, 0 faltantes, |Δ| máx. 0.00e+00 → reproduzem.
- Horas pontuadas: 15414 em 646 dias (2025-01-01..2026-10-11), as mesmas em todos os braços. Sementes de AB idênticas: não.

### Braços

| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0.803 | 5032 | 0.614 | 0.0380 |
| A | 994.4 | 1918.0 | 0.799 | 4376 | 0.623 | 0.0408 |
| AR | 983.4 | 1878.2 | 0.798 | 4373 | 0.616 | 0.0375 |
| ARp | 995.5 | 1915.1 | 0.798 | 4365 | 0.628 | 0.0423 |
| AB | 972.3 | 1859.5 | 0.797 | 4304 | 0.618 | 0.0377 |

| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| AR vs A | +1.10 % [+0.16; +1.98] | +2.07 % [+0.94; +3.29] | +1.81 % [+0.72; +3.04] | +0.07 % [-1.48; +1.52] |
| AR vs ARp | +1.21 % [+0.33; +2.07] | +1.93 % [+0.95; +2.83] | +2.10 % [+1.03; +3.07] | -0.07 % [-1.48; +1.36] |
| ARp vs A | -0.12 % [-1.03; +0.77] | +0.15 % [-0.84; +1.21] | -0.29 % [-1.43; +0.84] | +0.13 % [-1.46; +1.70] |
| AB vs AR | +1.13 % [+0.64; +1.67] | +0.99 % [+0.48; +1.59] | +1.13 % [+0.51; +1.77] | +1.14 % [+0.37; +2.14] |
| AB vs A | +2.22 % [+1.37; +3.10] | +3.05 % [+2.07; +4.16] | +2.92 % [+1.76; +4.12] | +1.21 % [+0.02; +2.40] |
| A vs P | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |
| AR vs P | +12.33 % [+7.34; +16.26] | +10.85 % [+4.95; +15.63] | +12.18 % [+4.61; +18.40] | +12.53 % [+7.45; +17.02] |

### Portão G101

1 AR contra A com IC 95 % > 0 vale; 2 AR contra ARp pontual ≥ 0 vale; 3 contra A > 0 em 2025 e ≥ 0 em 2026 vale; 4 RMSE do q50 contra A ≥ 0 vale; 5 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01 vale; 6 igualdade (P e A) vale.

**Resultado de G101:** **vale**: AR é **candidata a sombra** `ne_points_reg` (declarar é decisão do Tier 1). Leitura da escolha: a escolha de 2024 informa (AR contra ARp com IC > 0).

<!-- G101 {"choice_informs": true, "family": false, "holds": true, "items": {"1_crps": true, "2_choice": true, "3_years": true, "4_rmse": true, "5_calib": true, "6_equality": true}} -->

### Checagem do item 6 da política (contra a `ne_points`, A)

Recorte 2026-01-01..2026-10-12 (281 dias): AR contra A CRPS +0.07 % [-1.48; +1.52], RMSE +0.54 % [-1.52; +2.31] → não entra na família.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE AR | NMAE AB | NMAE ONS prog | AR − A | AR − ONS | NRMSE AR | NRMSE ONS |
|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 4.48 % | 4.43 % | 3.61 % | -0.09 pp [-0.14; -0.04] | +0.87 pp [+0.59; +1.23] | 5.90 % | 4.75 % |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 4.61 % | 4.56 % | 3.24 % | -0.10 pp [-0.16; -0.04] | +1.37 pp [+1.02; +1.79] | 6.16 % | 4.26 % |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 4.22 % | 4.15 % | 4.40 % | -0.08 pp [-0.14; -0.02] | -0.18 pp [-0.42; +0.08] | 5.31 % | 5.67 % |

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão (o código e os testes só rodaram no mundo sintético da H82 com o índice sintético da H100), no mesmo commit do código. A seção "## Pré-registro" não muda (sha256 `0e18bea5be02…2074e8c`). São leituras que o texto deixou ao código; nenhuma muda o método, as métricas, os braços ou o portão.

1. **Parâmetros.** R = `ne_regularization.overrides((1,0; 0,7; 40))` = {`colsample_bytree`: 0,7, `min_child_samples`: 40}; Rp = `overrides((0,8; 1,0; 40))` = {`subsample`: 0,8, `subsample_freq`: 1, `min_child_samples`: 40}; os dois com `random_state` 0 explícito (o de produção). AR é o membro de semente 0 de AB.
2. **Linhas pontuadas.** `ne_wind_union.align` sobre os cinco braços (P no quadro de produção, os outros no dos pontos).
3. **Métricas padrão.** `ne_wind_points_plan.standard` (H100), agora com os braços e os pares como parâmetros (valores padrão = os da H100, sem mudança de comportamento; os testes da H100 seguem verdes); aqui P, A, AR e AB e os pares AR − A, AR − ONS, A − ONS e AB − AR.
4. **Mundo real.** `ne_wind_points_plan.real_world` (o da H100: o quadro de produção, o dos pontos, a capacidade; a série do plano que ele monta não é usada aqui).

## Leitura do resultado (2026-10-24, depois do número)

Descritiva; não muda o método nem o portão.

1. **Determinismo contra uma execução anterior.** Uma segunda execução (16:50–16:54 BRT) gravou os 10 arquivos de braços e grades, o `gate.json` e a seção "Resultado" byte a byte iguais aos da primeira (16:45–16:49).
2. **G101 vale, mas é frágil.** AR contra A +1,10 % [+0,16; +1,98] de CRPS completo, e todo o ganho é de 2025 (+1,81 %): em 2026 fica +0,07 % [−1,48; +1,52], o item 3 passou no limite (pontual ≥ 0) e o item 6 da política não vale (a variante não entraria na família de promoção). Em 2026 nada se distingue de nada: AR contra ARp −0,07 %, ARp contra A +0,13 %.
3. **A semente pesa tanto quanto o ganho (conferência depois do número, descritiva).** AR com cada semente de R contra A, CRPS completo, IC 95 %: semente 0 +1,10 % [+0,16; +1,98] (o braço registrado); semente 1 +0,80 % [−0,12; +1,89] (2026 −0,02 %); semente 2 +2,01 % [+1,02; +3,02] (2026 +0,82 %); semente 3 +1,68 % [+0,74; +2,67] (2026 +0,73 %). Com a semente 1 o portão **não** valeria (itens 1 e 3). O sinal é positivo nas quatro sementes, e em 2026 não se estabelece em nenhuma. Script fora do repositório (scratchpad da sessão), com as mesmas funções do estudo.
4. **O que a comparação com ARp diz.** A H98 escolheu R sobre a receita de **produção** (P), não sobre A, e ali R não se distinguiu do sorteio Rp. Aqui AR ganha de ARp +1,21 % [+0,33; +2,07] porque, sobre A, amostrar colunas (R, `colsample_bytree` 0,7) ajuda e amostrar linhas (Rp, `subsample` 0,8) não (ARp contra A −0,12 %). É uma afirmação sobre **qual regularizador** funciona em A, não sobre o procedimento de escolha de 2024; o rótulo automático "a escolha de 2024 informa" deve ser lido assim.
5. **A média de sementes (descritiva).** AB contra AR +1,13 % [+0,64; +1,67], coerente com o RB contra R da H98 sobre P (+0,96 % [+0,43; +1,50]) e não com o AVB contra AVR da H100 sobre A + plano (+0,38 % n.s.): 2 de 3 contextos, consistente com ruído de semente quando `colsample_bytree` < 1. Média de sementes é outro nome e outro registro.
6. **Contra o ONS.** AR erra **mais** que o `val_programado` em todas as horas (+0,87 pp [+0,59; +1,23] de NMAE) e com corte (4,61 % contra 3,24 %, +1,37 pp); sem corte empata (−0,18 pp [−0,42; +0,08]). O `val_programado` sai ~7 h depois da emissão, e o estado de corte é o realizado do dia-alvo.
7. **Revisão independente (fable-advisor, 2026-10-24).** Sem vazamento e sem defeito no caminho dos parâmetros (`walk_forward_with` troca e restaura o modelo; o teste 3 prova a restauração bit a bit). As leituras 2 a 6 vêm dela. G101 é necessário, nunca suficiente: só a sombra prospectiva decide, e uma sombra com uma semente só herdaria a fragilidade do item 3.
