# Viés da mediana da receita servida (`ne_points`): escala constante e correção por hora × nível (H124)

## Pré-registro

Escrito em 2026-11-03, **antes** de qualquer código desta hipótese: nenhuma previsão, erro, RMSE, CRPS, viés ou cobertura dos braços novos (S, X, Ah, Xp, abaixo) foi calculado antes do commit deste texto, e os parâmetros livres (cortes e β) **não** foram escolhidos. Este documento entra num commit **sozinho** (item 7 da política do ledger), antes do código.

Tudo o que for medido aqui usa emissões de 2025-01-01 a 2026-10-11, o período de **desenvolvimento**. Por isso não tem poder de veredito (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`; política do ledger, itens 1, 6 e 7). O portão abaixo é **necessário, nunca suficiente**: no máximo leva a uma proposta de sombra descritiva, que só o autor declara. **Nada vai para `config/serving.toml`.**

### Origem da hipótese, e o que ela já viu

* A eólica do NE é servida pela `ne_points` (H50, `ne_nwp_points.md`) desde a emissão de 2026-11-04 (`config/serving.toml`).
* A nota r2 do avaliador (Eixo 2, item 1) recalculou, nas emissões de 2025-01-01 a 2026-10-12, o viés da mediana dessa receita: P(y ≤ q50) = 0,623 e viés de +550 MW, com P de 0,610 em 2025 e 0,640 em 2026. Nas horas com corte o P é 0,655 (+740 MW); nas horas sem corte, 0,556 (+149 MW).
* A H121 (`ne_median_bias.md`, commit `9817fd1`) decompôs o viés da **produção P**, não da `ne_points`. O nível vem da escala móvel, o máximo de 365 dias da geração: P − S = +641 / +511 MW em 2025 / 2026. A forma diurna vem do corte, que o modelo espalha pelo dia: com escala constante, erro positivo de dia e negativo à noite.
* As correções que já existem foram todas medidas sobre P:
  * H66 (`ne_scale_const`): escala constante;
  * H67 (`ne_scale_hl`): escala constante + correção por célula;
  * H60 (`ne_bias_hl`): correção por célula;
  * H121 C (`cut_split_correct`): falhou a regra congelada dela.
* `median_reliability.md:70-72` registra que a correção de viés **perde** nos meses de viés pequeno ou de sinal trocado (mar e abr/2025, dez/2025 a fev/2026, abr/2026, na P).

A ideia nasceu de números do período de desenvolvimento, 2026 incluído. Logo, o recorte de 2026 abaixo é fora da **seleção dos parâmetros**, não fora da **visão da ideia**. Nenhum braço desta hipótese foi calculado sobre a `ne_points` antes deste registro.

### Hipótese

Na `ne_points`, trocar a escala móvel por uma escala constante por ajuste (S, a H66 transplantada) e aplicar sobre o q0.5 cru de S a correção por célula da H60 (X, a H67 transplantada) leva a P(y ≤ q50) da receita servida para perto de 0,50. Há dois motivos: S tira o nível do viés, e o bloco de 6 h-alvo × nível tira a forma diurna do corte. Com isso, X tem CRPS completo e RMSE do q50 menores que a `ne_points` servida (A) e que a correção sintomática da mesma receita (Ah). A cobertura do intervalo de 80 % fica em 0,80 ± 0,03. O ganho vem da informação recente do erro: X vence o placebo Xp.

### Série e dado

* Só `ne_eol` (eólica do NE, ONS, alvo D+1 de 00 a 23 h, emissão em D, observações até D−1 23:00 UTC−3).
* O frame de features é o da H50, com as 69 colunas: o mesmo `ne_wind_points_plan.real_world()` que a H122 usou, offline (`NEML_NWP_OFFLINE=1`, rede recusada, só caches locais, **nenhuma chamada ao Open-Meteo**).
* A capacidade de recorte final é a SIGA do dia (`ne_ifs_ens.deliver`).

### Braços (fixados aqui; mudar qualquer item é outro registro)

| braço | o quê |
|---|---|
| **A** | a `ne_points` servida: o walk-forward guardado da H50 (`operational_d1_preds_points_A.parquet`), lido sem reajuste. Antes, conferem-se as chaves, o `y` e as 69 features contra o frame (`ne_points_linear_qr.check_cache`) |
| **S** | a receita de A (mesmas 69 features, mesmos hiperparâmetros, treino expansivo desde `NWP_TRAIN_START`, refit mensal com o `obs_cutoff` do primeiro dia do mês) com `scale` constante por ajuste, `c_fit` da H66: o `scale` de produção da linha de treino de maior `issue_date` do ajuste, igual no treino e em toda previsão daquele ajuste (`ne_scale_const.walk_forward` sobre o frame da H50) |
| **X** (primário) | `shadow.hl_bias_correct` sobre o q0.5/q0.1/q0.9 cru de S, com as regras da H60: erro `y − q0.5` cru; janela das emissões D−2..D−61 (K = 60); célula = bloco de 6 h-alvo × terço do q0.5 cru da linha (12 células); encolhimento λ = 48 h para o viés global da janela; deslocamento β · m_c em q0.1/q0.5/q0.9, recortado em [0; capacidade de referência da eólica do `eval_report`, `reference_capacity()["eol"]`, a mesma da H60] e reordenado. Os cortes e o β são escolhidos de novo (item seguinte) |
| **Ah** | a mesma correção (`hl_bias_correct`, regras da H60) sobre o cru de **A**, com cortes e β próprios, escolhidos pela mesma regra. É o comparador equivalente: a correção sintomática da receita servida, sem mexer na escala |
| **Xp** (placebo) | X com o mesmo β e os mesmos cortes, mas com o erro de cada dia de emissão deslocado 28 dias para frente antes da janela. A janela de D passa a ler as emissões D−30..D−89 em vez de D−2..D−61. Separa a informação recente do erro de um deslocamento médio estável |
| **S** | entra também como braço descritivo, para separar o que é escala do que é correção |

Todos os braços passam pelo mesmo pós-processamento de serviço, `ne_ifs_ens.deliver`: o conformal de produção (`CALIBRATOR["eol"]`, `mondrian_median_aci`) sobre os resíduos do **próprio** braço, a grade densa de 99 níveis alinhada e o recorte na capacidade SIGA. Os braços corrigidos recalibram, portanto, com os resíduos corrigidos, como as sombras `ne_bias_hl` e `ne_scale_hl`.

**Parâmetros livres: só cortes e β, escolhidos pela regra da H60/H67.**
* Cortes `c1 < c2`: os terços (quantis 1/3 e 2/3, interpolação linear do `numpy`) do q0.5 cru do braço de base (S para X, A para Ah), nas linhas com `y` das emissões de **2025-01-01 a 2025-12-31**. São arredondados ao MW e ficam fixos.
* β: o valor da grade {0,25; 0,5; 0,75; 1,0} com menor RMSE do q50 nas mesmas linhas, com empate para o menor β.
* São 8 pontuações de seleção (4 para X e 4 para Ah) para o ledger, sem teste.
* Os valores escolhidos vão para a seção "Resultado" e para uma constante `FROZEN` no script **antes** de qualquer métrica fora de 2025.
* K, λ, o bloco, as classes, a grade e a defasagem do placebo **não** são ajustados.

### Recortes, métricas e IC

* **Treino** (2025, só descreve; é onde β e os cortes foram escolhidos) e **holdout** (emissões de 2026-01-01 a 2026-10-11, fora da seleção dos parâmetros). Os mesmos pares (dia, hora) em todos os braços: `y` observado, intervalo finito e grade densa finita.
* Métricas:
  * RMSE do q50;
  * CRPS completo (grade de 99 níveis entregue);
  * NMAE em % da capacidade SIGA;
  * P(y ≤ q50);
  * viés q50 − y;
  * cobertura do intervalo de 80 % entregue.
* Ganho = 1 − métrica do braço / métrica da referência; positivo = o braço é melhor.
* IC 95 % por bootstrap de blocos móveis de 7 dias, 1000 sorteios, semente 0 (`block_bootstrap_skill` para o RMSE, `ne_scale_const.crps_block_skill` para o CRPS, como na H67).
* Descritivo, sem regra: as mesmas métricas por hora (blocos de 6 h), por mês, com e sem corte na hora-alvo (corte do ONS > 1 % da capacidade, condicionado no resultado), e contra o `prog` do ONS.

### Portão G (retrospectivo, necessário, nunca suficiente)

No holdout de 2026, G vale só se **todos** os itens valerem:

1. **X contra A:** limite inferior do IC do ganho > 0 no CRPS completo **e** no RMSE do q50.
2. **X contra Ah:** limite inferior do IC do ganho > 0 no CRPS completo **e** no RMSE do q50 (item 6 da política: vencer a correção equivalente).
3. **X contra Xp (placebo):** limite inferior do IC do ganho > 0 no CRPS completo.
4. Cobertura de X entre 0,77 e 0,83.
5. \|P(y ≤ q50) de X − 0,5\| ≤ 0,05.
6. **Meses de viés pequeno** (o \[RISCO\] de `median_reliability.md:70-72`).
   * São os meses-alvo do período inteiro (2025-01 a 2026-10) em que o viés médio de **A** (q50 − y) fica em \|viés\| ≤ 250 MW. A definição condiciona no resultado de A, não no de X.
   * Nesses meses juntos, o ganho de CRPS de X contra A precisa ter estimativa ≥ −1,0 % e limite superior do IC > 0, ou seja, X não piora A com significância.
   * A lista dos meses e o ganho mês a mês saem no relatório.

**Leitura.**
* G vale: "X promissora". Proposta de sombra **descritiva** (`config/shadow.toml`, `versus = "ne_points"`), levada ao coordenador e ao autor. Ela só é declarada com o OK do usuário e nunca entra em `config/serving.toml` por este estudo.
* G não vale: "X não promissora", com o item que falhou. Nenhuma sombra.
* Ah, S e Xp só descrevem.
* Se Ah passar os itens 1, 4, 5 e 6 no lugar de X e X falhar, isso é registrado como descritivo e não troca o primário.

### Execução e proveniência

* Script `scripts/experiments/ne_points_bias.py`, criado depois deste commit, com `--stage train`, que imprime os cortes e o β a congelar, e `--stage describe`, que roda o portão.
* Teste `tests/experiments/test_ne_points_bias.py`, com oráculos independentes:
  * o placebo com deslocamento 0 é exatamente `hl_bias_correct`;
  * um caso à mão de deslocamento de 28 dias;
  * `c_fit` só lê linhas de treino;
  * um mutante vermelho por oráculo.
* Só caches locais, com `nice`.
* O relatório grava o load average, o `git_sha`, os sha256 dos parquets de entrada e o sha256 deste pré-registro.

## Escolhas do treino (congeladas antes de qualquer métrica fora de 2025)

`--stage train`, 2026-11-03 17:43 BRT, emissões de 2025 com `y` (8760 h), regra da H60/H67. A única métrica olhada é o RMSE do q50 em 2025, o critério da própria regra.

| base | cortes c1, c2 (MW) | RMSE do q50 por β (0,25 / 0,5 / 0,75 / 1,0) | RMSE cru | β escolhido |
|---|---|---|---|---|
| S → X | 9862, 14465 | 1859,1 / **1844,7** / 1845,0 / 1860,1 | 1887,8 | **0,5** |
| A → Ah | 10409, 15316 | 1923,0 / 1884,8 / **1870,4** / 1880,3 | 1983,7 | **0,75** |

Xp usa as escolhas de X. Os valores estão em `FROZEN` (`scripts/experiments/ne_points_bias.py`).

## Resultado

Saída literal de `scripts/experiments/ne_points_bias.py --stage describe` (só caches locais, rede recusada).

* Escolhas do treino (2025, congeladas antes desta passada): {"X": {"cuts": [9862.0, 14465.0], "beta": 0.5}, "Ah": {"cuts": [10409.0, 15316.0], "beta": 0.75}}.
* Linhas: 15414 h em 646 dias de emissão (2025-01-01..2026-10-11), as mesmas em todos os braços.
* Proveniência: git b150ed9 (árvore suja: True), sha256 A `a309a245808762b4…`, sha256 S `991f08a6af71a1f8…`, sha256 do pré-registro `5c4289e8d2e9b4a8…`; load average [11.11, 8.43, 9.86] → [10.14, 8.47, 9.82].
* Checagem do A guardado contra o frame da H50: {'rows': 17622, 'keys': True, 'max_abs': 0.0, 'ok': True}.

### Portão G (holdout 2026-01-01..2026-10-11): **não vale**

| item | vale? |
|---|---|
| 1 X vs A (CRPS, RMSE) | sim |
| 2 X vs Ah (CRPS, RMSE) | não |
| 3 X vs Xp (CRPS) | sim |
| 4 coverage 0.77..0.83 | sim |
| 5 |P(y<=q50) - 0.5| <= 0.05 | sim |
| 6 small-bias months | sim |

| braço | NMAE % cap | RMSE q50 | CRPS | P(y ≤ q50) | viés q50 − y (MW) | cobertura 80 % |
|---|---|---|---|---|---|---|
| A | 4.311 | 1827.8 | 943.6 | 0.641 | +530 | 0.803 |
| S | 4.073 | 1714.2 | 909.6 | 0.501 | -15 | 0.806 |
| X | 3.906 | 1639.1 | 888.5 | 0.497 | -27 | 0.810 |
| Ah | 3.899 | 1642.0 | 893.6 | 0.549 | +170 | 0.806 |
| Xp | 4.011 | 1677.7 | 902.8 | 0.484 | -60 | 0.809 |

| ganho (positivo = o primeiro melhor) | RMSE q50 | CRPS completo |
|---|---|---|
| X contra A | +10.32 % [+5.59; +14.75] | +5.84 % [+2.05; +9.66] |
| X contra Ah | +0.18 % [-2.54; +2.98] | +0.58 % [-1.86; +2.93] |
| X contra Xp | +2.30 % [+1.48; +3.18] | +1.58 % [+0.83; +2.42] |
| S contra A | +6.22 % [+1.61; +11.07] | +3.60 % [-0.18; +7.25] |
| Ah contra A | +10.17 % [+6.71; +13.24] | +5.29 % [+2.21; +8.03] |
| X contra S | +4.38 % [+2.78; +5.56] | +2.32 % [+0.80; +3.57] |

### Meses de viés pequeno (\|viés de A\| ≤ 250 MW, período inteiro)

Meses: 2025-01, 2025-04, 2025-11, 2025-12, 2026-01, 2026-03. Ganho de CRPS de X contra A, juntos: -0.59 % [-3.16; +1.67].

| mês-alvo | n | viés A (MW) | viés X (MW) | ganho de CRPS X contra A |
|---|---|---|---|---|
| 2025-01 | 720 | +237 | -43 | +2.17 % |
| 2025-02 | 672 | +1576 | +599 | +5.10 % |
| 2025-03 | 744 | +540 | -516 | -3.56 % |
| 2025-04 | 720 | -142 | -383 | -4.89 % |
| 2025-05 | 744 | +959 | -26 | +12.73 % |
| 2025-06 | 720 | +339 | -485 | -0.40 % |
| 2025-07 | 744 | +1099 | +207 | +7.53 % |
| 2025-08 | 744 | +920 | +506 | +4.38 % |
| 2025-09 | 720 | +325 | -486 | +2.48 % |
| 2025-10 | 744 | +1215 | +930 | -0.35 % |
| 2025-11 | 720 | -59 | -231 | -1.94 % |
| 2025-12 | 744 | -138 | -279 | +0.79 % |
| 2026-01 | 744 | -218 | -52 | -1.79 % |
| 2026-02 | 672 | -754 | -426 | +0.38 % |
| 2026-03 | 744 | +214 | +303 | +2.16 % |
| 2026-04 | 558 | +685 | +478 | +2.11 % |
| 2026-05 | 744 | +955 | +293 | +14.63 % |
| 2026-06 | 720 | +1053 | +238 | +9.30 % |
| 2026-07 | 744 | +1210 | -220 | +9.42 % |
| 2026-08 | 744 | +1153 | -168 | +17.82 % |
| 2026-09 | 720 | +411 | -527 | -4.98 % |
| 2026-10 | 288 | +385 | -305 | +6.89 % |

### Treino (2025, onde β e os cortes foram escolhidos; só descreve)

| braço | NMAE % cap | RMSE q50 | CRPS | P(y ≤ q50) | viés q50 − y (MW) | cobertura 80 % |
|---|---|---|---|---|---|---|
| A | 4.771 | 1983.7 | 1032.9 | 0.609 | +567 | 0.796 |
| S | 4.693 | 1887.8 | 1015.7 | 0.457 | -70 | 0.792 |
| X | 4.541 | 1844.7 | 1011.6 | 0.472 | -20 | 0.790 |
| Ah | 4.525 | 1870.4 | 1025.2 | 0.508 | +121 | 0.793 |
| Xp | 4.524 | 1851.0 | 1009.5 | 0.474 | -1 | 0.789 |

| ganho (positivo = o primeiro melhor) | RMSE q50 | CRPS completo |
|---|---|---|
| X contra A | +7.01 % [+2.49; +11.00] | +2.06 % [-1.60; +5.58] |
| X contra Ah | +1.37 % [-2.15; +4.30] | +1.32 % [-1.35; +3.78] |
| X contra Xp | +0.34 % [-1.46; +1.83] | -0.21 % [-1.79; +1.28] |
| S contra A | +4.83 % [+0.16; +8.78] | +1.67 % [-1.74; +4.97] |
| Ah contra A | +5.71 % [+2.39; +8.86] | +0.75 % [-1.87; +3.34] |
| X contra S | +2.29 % [+0.68; +4.03] | +0.40 % [-0.89; +1.71] |

### Holdout por bloco de 6 h-alvo (descritivo)

| bloco | braço | P(y ≤ q50) | viés (MW) | CRPS |
|---|---|---|---|---|
| 00-05 | A | 0.578 | +131 | 870.4 |
| 00-05 | S | 0.367 | -537 | 877.2 |
| 00-05 | X | 0.419 | -382 | 847.6 |
| 00-05 | Ah | 0.503 | -45 | 831.3 |
| 06-11 | A | 0.710 | +888 | 998.7 |
| 06-11 | S | 0.609 | +425 | 910.2 |
| 06-11 | X | 0.562 | +279 | 892.2 |
| 06-11 | Ah | 0.595 | +370 | 923.7 |
| 12-17 | A | 0.701 | +912 | 1017.4 |
| 12-17 | S | 0.618 | +483 | 932.9 |
| 12-17 | X | 0.574 | +290 | 916.3 |
| 12-17 | Ah | 0.592 | +349 | 945.6 |
| 18-23 | A | 0.576 | +190 | 888.7 |
| 18-23 | S | 0.413 | -425 | 918.8 |
| 18-23 | X | 0.433 | -294 | 898.7 |
| 18-23 | Ah | 0.506 | +8 | 874.8 |

### Holdout com e sem corte na hora-alvo (corte > 1 % da capacidade; condiciona no resultado, só descreve)

| recorte | braço | n | P(y ≤ q50) | viés (MW) | NMAE % cap | CRPS |
|---|---|---|---|---|---|---|
| com corte | A | 4477 | 0.676 | +727 | 4.353 | 931.0 |
| com corte | S | 4477 | 0.504 | +52 | 4.084 | 892.5 |
| com corte | X | 4477 | 0.483 | -13 | 3.851 | 862.0 |
| com corte | Ah | 4477 | 0.543 | +188 | 3.810 | 867.0 |
| sem corte | A | 2177 | 0.569 | +123 | 4.224 | 969.6 |
| sem corte | S | 2177 | 0.496 | -153 | 4.052 | 944.7 |
| sem corte | X | 2177 | 0.525 | -56 | 4.019 | 943.1 |
| sem corte | Ah | 2177 | 0.562 | +132 | 4.083 | 948.5 |

Contra o `prog` do ONS no holdout (6654 h com `prog`): NMAE A 4.31 %, X 3.91 %, `prog` 3.76 %.

## Leitura

**Pela regra congelada: G não vale (item 2), então "X não promissora". Nenhuma sombra é proposta pela regra.** Os outros cinco itens valem.

1. **X corrige o viés da receita servida, mas não vence a correção sintomática Ah.** Holdout de 2026:
   * X contra A: CRPS +5,84 % [+2,05; +9,66], RMSE +10,32 % [+5,59; +14,75]; P(y ≤ q50) 0,641 → 0,497; viés +530 → −27 MW; cobertura 0,810.
   * X contra Ah: CRPS +0,58 % [−1,86; +2,93], RMSE +0,18 % [−2,54; +2,98]. Ah chega ao mesmo CRPS sem retreinar a escala (Ah contra A: +5,29 % [+2,21; +8,03]), mas fica com P 0,549 e viés +170 MW.
2. **A escala móvel também é a causa do nível na `ne_points`, o que confirma a H121 nesta receita.** S sozinho leva P a 0,501 e o viés a −15 MW (RMSE contra A +6,22 % [+1,61; +11,07]; CRPS +3,60 % [−0,18; +7,25]). Sem a escala aparece a forma diurna do corte:
   * S fica abaixo à noite (00–05 h −537 MW, P 0,367; 18–23 h −425 MW) e acima de dia (+425/+483 MW);
   * a correção por célula de X reduz essa forma pela metade (β = 0,5), sem zerá-la (noite −382/−294; dia +279/+290 MW);
   * Ah calibra melhor a noite (−45/+8 MW), mas deixa o dia em +370/+349 MW.
3. **O placebo vale só em 2026.** X contra Xp: CRPS +1,58 % [+0,83; +2,42] no holdout e −0,21 % [−1,79; +1,28] em 2025. A informação recente do erro ajuda num ano, não nos dois.
4. **Meses de viés pequeno (o \[RISCO\]).** Seis meses-alvo com \|viés de A\| ≤ 250 MW.
   * X: −0,59 % [−3,16; +1,67]; não piora A com significância, e o item 6 vale.
   * **Post hoc, fora da regra:** Ah nos mesmos meses fica em −2,82 % [−4,63; −0,97]. Ele piora A com significância, como a `ne_bias`/`ne_bias_hl` sobre P (`median_reliability.md:70-72`). Ah reprovaria no item 6, e X é a mais robusta das duas onde o risco mora.
   * Meses do holdout em que X perde CRPS para A: 2026-01 (−1,79 %) e 2026-09 (−4,98 %). Para Ah: 2026-03.
5. **Contra o ONS** (NMAE no holdout): A 4,31 %, X 3,91 %, `prog` 3,76 %. X fecha cerca de 73 % da distância de A ao `prog`.

**Limites.**
* Tudo é desenvolvimento retrospectivo, sem poder de veredito.
* A ideia viu 2026, pelos números da nota r2.
* Os meses saem na hora local de `target_time`, com o fuso descartado.
* O prospectivo da sombra `ne_points` (desde 19/10) não entrou.
* Contas de portão: 6 itens, mais 1 checagem post hoc (item 6 de Ah). Pontuações de seleção: 8 (as grades de β de X e Ah, em 2025).

**Decisão em aberto para o autor** (não decidida aqui): a regra fecha a porta. Se o autor quiser um prospectivo mesmo assim, o candidato seria X como sombra **descritiva** `versus = "ne_points"`, fora da família de Holm. X é mais robusta que Ah nos meses de viés pequeno, mas pede um artefato novo, a `ne_points` com escala constante por ajuste. Nada vai para `config/serving.toml`.

**Decisão do autor (2026-11-03, repassada pela sessão coordenadora b7):** "Não, segue a regra". Não haverá sombra de X.

### Ordem dos fatos (2026-11-03, BRT)

| passo | commit | o quê |
|---|---|---|
| pré-registro | `b7024f6` | este doc até "Execução e proveniência", sozinho |
| código | `609bf3c` | script e testes do placebo (oráculos: defasagem 0 = `hl_bias_correct`; caso à mão de 28 dias; 2 mutantes vermelhos: sinal da defasagem e linhas de hoje sem máscara) |
| treino | `f7ef97d` | S e as escolhas de 2025 congeladas em `FROZEN` e na seção acima; só o RMSE de 2025 foi visto |
| correção | `690871a` | o placebo devolvia o `y` mascarado: o `describe` quebrou com 0 linhas **antes de qualquer métrica**. Teste vermelho → verde. Nenhuma escolha mudou. A correção foi commitada como `b150ed9`; um `git reset --soft HEAD~1` de outra sessão o tirou do histórico, e o mesmo conteúdo (diff vazio contra `b150ed9`) entrou em `690871a`, cuja mensagem (linha da H122 no ledger) não menciona esta correção |
| avaliação | este commit | uma passada do `describe` com o código de `690871a` (o `git_sha` impresso acima, `b150ed9`, é o do commit desfeito, de mesmo conteúdo). A árvore estava "suja" por mudanças não commitadas de outras sessões em `src/models/d1.py` (metadados `runtime_libs`/`lock_sha256` no `meta`), `src/evaluation/probabilistic.py` (nova `pit_uniformity`) e `scripts/eval_report.py` (não importado aqui). Conferi o diff: nenhuma toca no ajuste, no predict ou no CRPS |
