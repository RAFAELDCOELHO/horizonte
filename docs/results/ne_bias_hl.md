# Correção do viés da mediana da eólica do NE por hora do dia e nível previsto (H60, sombra `ne_bias_hl`)

## Pré-registro

Escrito em 2026-10-18 **antes** de rodar qualquer coisa desta variante: nenhuma métrica de `ne_bias_hl` (RMSE, CRPS, P(y ≤ q50), cobertura) foi calculada antes do congelamento do texto desta seção. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; a política do ledger de 2026-10-18: o período de desenvolvimento descreve e gera hipóteses, nunca promove). A promoção só pode vir do placar prospectivo da sombra (`scripts/shadow.py scoreboard`).

### Origem da hipótese, e o que ela já viu

`docs/results/median_reliability.md` (commit `9c38569`) diagnosticou, **no próprio período de desenvolvimento**, que a mediana servida da eólica do NE tem P(y ≤ q50) = 0,614: viés real e crescente (0,49 em 2024, 0,59 em 2025, 0,65 em 2026), concentrado de dia (06 a 17 h, cerca de −10 %; de noite quase calibrado) e maior com vento fraco (quintil Q1 −10,7 %, Q5 −1,3 %). A sombra `ne_bias` (14 dias, β = 0,5, por hora) leva o P a 0,56 e o RMSE do q50 −6,6 %, mas **perde em alguns meses** (mar e abr/2025, dez/2025 a fev/2026, abr/2026), porque o β fixo e a janela de 14 dias exageram quando o viés é pequeno ou muda de sinal. Esse diagnóstico usou toda a amostra de desenvolvimento, 2026 incluído; por isso a forma do desenho (hora do dia, nível) **nasceu de dados já vistos** e a descrição abaixo não é evidência confirmatória. Nenhuma variante com células de hora × nível foi calculada antes deste registro.

### Hipótese

Um viés estimado **por célula** (bloco de hora do dia × classe do nível previsto), numa janela móvel mais longa, **encolhido para o viés global da mesma janela**, corrige a mediana da eólica do NE melhor que o fator único da `ne_bias`: menor RMSE do q50 e menor CRPS completo, contra a produção **e** contra a `ne_bias`, com a cobertura do intervalo de 80 % mantida em 0,80 ± 0,03.

### Série

Só `ne_eol` (eólica do NE, ONS, alvo D+1 00 a 23 h, emissão em D, observações até D−1 23:00 UTC−3, `data.operational.obs_cutoff`). A solar não entra (`techs = ["eol"]`): o diagnóstico é da eólica e a hora/nível não tem o mesmo sentido na solar.

### A receita (fixada aqui; mudá-la é outro nome de variante)

Entrada: as linhas cruas do modelo (`q0.1`, `q0.5`, `q0.9`, antes do conformal), uma por (dia de emissão D, hora-alvo h), mais o histórico cru de produção com o `y` do ONS, exatamente como a `ne_bias` (`scripts/shadow.py`: `own_history`, `_correct`).

1. **Erro.** `e = y − q0.5` (cru). Linhas sem `y` não entram; buracos nunca são preenchidos (nem `y`, nem NWP, nem erro).
2. **Janela, só com o que existe na emissão.** Para o dia D, as emissões de D−2 a D−K−1 (alvos até D−1 23 h, o corte do ONS). K = **60 dias**, fixado a priori (a janela do conformal de produção, `CONFORMAL_WINDOW`), sem teste. A mesma função serve ao replay e à emissão do dia, como `recent_bias_correct`: o histórico mais as linhas de hoje (`y` ausente); nada posterior a D−2 entra no viés de D.
3. **Células.** `bloco = hora // 6` (00 a 05, 06 a 11, 12 a 17, 18 a 23; **hora-alvo**, UTC−3) e `classe` = a posição do **q0.5 cru da própria linha** (MW) contra dois cortes `c1 < c2` (classe 0 abaixo de `c1`, 1 de `c1` a `c2`, 2 acima de `c2`). 4 × 3 = 12 células. A classe de uma linha histórica usa o q0.5 cru dessa linha; a da linha de hoje, o q0.5 cru de hoje (antes de qualquer deslocamento).
4. **Cortes `c1`, `c2`.** Os terços (quantis 1/3 e 2/3, interpolação linear do `numpy`) do q0.5 cru de todas as linhas com `y` observado dos dias de emissão de **treino** (abaixo), arredondados ao MW inteiro; **fixos em MW** daí em diante (sem depender da capacidade do dia, que muda entre a emissão e o placar).
5. **Encolhimento.** Na janela, `S_c` = soma de `e` e `N_c` = número de linhas da célula `c`; `m_g` = Σ S_c / Σ N_c (viés global da janela). `m_c = (S_c + λ·m_g) / (N_c + λ)` com λ = **48 horas** de pseudo-contagem, fixado a priori (duas jornadas de erro por célula; sem teste). Célula sem linha → `m_g`; janela sem nenhuma linha → deslocamento 0 (o modelo fica como está).
6. **Deslocamento.** `shift = β · m_c(D, bloco, classe)`, somado a `q0.1`, `q0.5` e `q0.9` e recortado em [0, capacidade], reordenado (como `recent_bias_correct`). **β escolhido no treino** na grade {0,25; 0,5; 0,75; 1,0}.
7. **Calibração e q50 entregue.** Como a `ne_bias`: o conformal de produção (`MondrianMedian`, janela, α e ACI de produção) é recalibrado com os resíduos **corrigidos** (histórico = a semente de produção recomputada com a correção, e, nos dias em que a variante tem emissão própria, o log dela); `q10`/`q90` entregues vêm do conformal, `q50` = o q0.5 corrigido recortado, `raw_q10`/`raw_q90` os corrigidos.

### Treino (única escolha de parâmetros)

- **Janela de treino:** dias de emissão de **2025-01-01 a 2025-12-31** (todas as linhas com `y` observado), anterior ao pedaço fora da seleção (2026-01-01 a 2026-10-12) e ao prospectivo (2026-10-13 em diante).
- **O que se escolhe:** `c1`, `c2` (regra do item 4) e β (grade do item 6).
- **Regra de escolha de β:** o β da grade com **menor RMSE do q50** (MW) nas linhas de treino; empate pelo menor β. O RMSE é o único critério (sem CRPS, sem cobertura, sem mês a mês), porque o objeto corrigido é a mediana.
- **Registro:** o script de treino (`scripts/experiments/ne_bias_hl.py --stage train`) imprime `c1`, `c2`, β e o RMSE de cada β; os valores escolhidos são copiados para `NE_BIAS_HL` em `scripts/shadow.py` (pinados por teste) e para a seção "Parâmetros congelados" deste documento, **antes** de qualquer avaliação fora do treino. As quatro pontuações de seleção entram no ledger como pontuações de seleção (janela de desenvolvimento), sem teste.

### Avaliação descritiva (período de desenvolvimento, sem veredito)

`scripts/experiments/ne_bias_hl.py --stage describe`, só com os caches locais (nenhuma chamada à Open-Meteo), sobre os dias de emissão de 2025-01-01 a 2026-10-12, as mesmas linhas elegíveis nos três braços (realizado, quantis densos finitos, intervalo finito): **P** (produção), **B** (`ne_bias`: `recent_bias_correct` k = 14, β = 0,5, por hora, conformal recalibrado) e **H** (`ne_bias_hl`). Por ano (2025 e 2026) e por mês: P(y ≤ q50 entregue), RMSE do q50 (MW), CRPS completo (grade de 99 níveis alinhada ao entregue, `dense_walk_forward`), cobertura do intervalo de 80 %; H contra P e H contra B em Δ % (RMSE com IC 95 % de bloco móvel de 7 dias, `models.d1.block_bootstrap_skill`). **2025 é in-sample para β e para os cortes**; o pedaço **fora da seleção** é 2026-01-01..2026-10-12 e é o único que a leitura descritiva deve citar. Sem valor-p, sem Holm, sem rótulo de veredito: é um retrato, e o placar prospectivo é quem decide.

### Comparação PRIMÁRIA (prospectiva, a única com poder de veredito)

Placar `scripts/shadow.py scoreboard` (`config/eval_protocol.toml` v3), dias de emissão **a partir de 2026-10-19** (`start` em `config/shadow.toml`), gravados antes da primeira hora-alvo, 24 alvos publicados, dias em que as duas pontas têm emissão. Duas comparações declaradas, ambas na série `ne_eol`:

- **H60-P:** `ne_bias_hl` contra a **produção**;
- **H60-B:** `ne_bias_hl` contra a **`ne_bias`** (entra no placar como a célula `ne_bias_hl vs ne_bias`, declarada em `config/shadow.toml` pelo campo `versus`).

Métrica da família de promoção: **CRPS completo** (99 níveis, grade alinhada ao entregue). Teste: Diebold-Mariano com variância HAC e correção HLN sobre a diferença diária. **Holm** sobre a família de promoção inteira do placar na data da leitura (cada célula declarada, variante × série, mais as duas deste registro; com as variantes declaradas hoje, m = 11). Confirmatórias, **fora** da família de Holm: o **RMSE do q50** (diferença com IC 95 % de bloco móvel de 7 dias, e o DM-HLN sobre a perda quadrática diária reportado sem ajuste) e a cobertura.

**Critério de aceitação** (mecânico, na leitura, n ≥ 90 dias): a variante é **candidata a promoção** se, ao mesmo tempo:

1. H60-P: diferença média de CRPS < 0 e p Holm < 0,05;
2. H60-B: diferença média de CRPS < 0 e p Holm < 0,05;
3. o ganho do RMSE do q50 é positivo contra a produção **e** contra a `ne_bias`, com IC 95 % de bloco de 7 dias que exclui 0 nas duas;
4. a cobertura do intervalo de 80 % está em 0,80 ± 0,03.

Rótulos: 1 a 4 → **candidata a promoção** (nada vira produção por este estudo; promover é decisão do Tier 1). 1 vale e 2 não → **`ne_bias` basta** (a hora e o nível não acrescentam). CRPS significativamente pior que o da produção (diferença > 0, p Holm < 0,05) → **rejeitada**. O resto → **inconclusiva**. Enquanto n < 90, nada aqui promove.

**Data mínima de leitura:** com a primeira emissão em 2026-10-19, o 90º dia de emissão é 2027-01-16; os alvos de D+1 saem do ONS com atraso, então a **primeira leitura é em 2027-01-18**, e a data desliza um dia a cada dia sem emissão válida. Ler antes não dá veredito.

### Produção intacta

A variante só lê o que a emissão já tem (as linhas cruas, o histórico, o `y` do ONS, a capacidade) e grava em `data/forecasts/shadow/ne_bias_hl/D+1_<D>.parquet`, write-once, com o `issued_at` e o snapshot da produção. Nada de `scripts/forecast_daily.py`, `src/` ou da produção muda; testes provam o bit a bit da produção com e sem a sombra e o replay exato do log.

### Fora do escopo

Ajustar K, λ, o tamanho do bloco de hora, o número de classes de nível ou a grade de β depois de ver qualquer resultado; condicionar a outras variáveis (mês, direção do vento, corte do ONS); aplicar à solar ou às usinas; qualquer mudança em `src/`, em `scripts/forecast_daily.py` ou em `config/eval_protocol.toml`. Se o desenho falhar, **não se reajusta**: vira outro nome e outro registro.

### Como rodar

```
PYTHONPATH=src:scripts python scripts/experiments/ne_bias_hl.py --stage train
PYTHONPATH=src:scripts python scripts/experiments/ne_bias_hl.py --stage describe
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

Ordem dos fatos (UTC, 2026-10-18):

| passo | quando | o quê |
|---|---|---|
| pré-registro (original, numerado H57) | 20:07:19 | texto da seção "Pré-registro" congelado antes de qualquer métrica da variante; sha256 `6e6eb0f41c46d7a5fd789d00e4a2b785c167c51c0aa68a68e8ccbdd00cf8dda4` (de "## Pré-registro" até antes de "## Resultado", sem as quebras de linha finais) |
| renumeração | 20:32:43 | o coordenador informou que H57 já era de outro estudo (a linha de base forte); a hipótese passou a **H60**. **Renumerada de H57 antes de qualquer resultado entrar no ledger**; a troca é só o identificador no texto (`H57` → `H60`, nas duas comparações H60-P e H60-B), feita **depois** do treino e da avaliação descritiva abaixo. O sha256 do texto renumerado é `1096477a744aec65aa3c942a6f8ce4738820f9c39732a92bb0f85ac8ae11a1bf` (mesma regra) e é o que `tests/scripts/test_shadow_hl.py` confere; o sha256 original acima, de 20:07:19, é a prova de que o critério precede toda métrica.
| código | depois | `hl_bias_correct` e testes sintéticos escritos depois do congelamento; nenhuma métrica da variante calculada antes dele |
| treino | depois de 20:07:19 | `scripts/experiments/ne_bias_hl.py --stage train`, uma única passada (saída abaixo); só os dias de emissão de 2025; os valores foram copiados para `NE_BIAS_HL` antes de qualquer avaliação fora do treino |

**Desvio de processo.** O ledger pede o commit do critério antes do resultado; esta tarefa não podia commitar. A evidência da ordem é o sha256 do texto e a hora acima. O Tier 1 deve commitar este documento, o ledger (linha H60), o código e os testes juntos.

### Parâmetros congelados (treino, dias de emissão de 2025-01-01 a 2025-12-31, 8 760 linhas com `y`)

Escolhidos pela regra do pré-registro, em `shadow.NE_BIAS_HL`: **c1 = 10439** MW, **c2 = 15127** MW (terços do q0.5 cru) e **β\* = 0,75**.

| β | RMSE do q50 no treino (MW) | contra o q50 sem correção (2148,06) |
|---|---|---|
| 0,25 | 2105,87 | −1,96 % |
| 0,5 | 2081,17 | −3,11 % |
| **0,75** | **2074,56** | **−3,42 %** |
| 1,0 | 2086,24 | −2,88 % |

**Informação para o Tier 1, fora do registro (não muda nada do que foi congelado).** O corretor reproduz a `recent_bias_correct` quando configurado igual (k = 14, bloco de 1 hora, uma classe de nível, β = 0,5, sem encolhimento: diferença máxima 9e-10 MW; `tests/scripts/test_shadow_hl.py`), então a implementação não é a causa do que segue. Nas mesmas linhas de treino a `ne_bias` (14 dias, por hora, β = 0,5) tem RMSE 2005,21 MW (−6,65 %), melhor que qualquer β desta receita (melhor: −3,42 %): a janela de 60 dias, fixada a priori, acompanha pior um viés que muda em semanas que a de 14 dias. Reajustar K seria outro nome de variante e outro registro (ver "Fora do escopo").

### Avaliação descritiva no período de desenvolvimento (sem poder de veredito)

`scripts/experiments/ne_bias_hl.py --stage describe` (uma passada, só caches locais), 15 414 horas elegíveis, 646 dias de emissão de 2025-01-01 a 2026-10-12, as mesmas linhas nos três braços. P = produção, B = `ne_bias`, H = `ne_bias_hl`. Δ em % (negativo = H melhor). RMSE em MW; CRPS completo em MW (grade de 99 níveis alinhada ao entregue); P = P(y ≤ q50 entregue), ideal 0,5; cob. = cobertura do intervalo de 80 % entregue. A linha 2025 é **in-sample** (β e cortes saíram dela); a única linha fora da seleção é **2026**. A cobertura dos braços 2025/2026/total é 0,79 a 0,82 nos três (tabela de saída abaixo): nenhum braço quebra a cobertura.

| período | n | P prod. | P B | P H | RMSE prod. | RMSE B | RMSE H | Δ RMSE H/prod. | Δ RMSE H/B | CRPS prod. | CRPS B | CRPS H | Δ CRPS H/prod. | Δ CRPS H/B | cob. prod. / B / H |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025 (in-sample) | 8 760 | 0,587 | 0,543 | 0,517 | 2148,1 | 2005,2 | 2074,6 | −3,42 % | +3,46 % | 1154,9 | 1107,7 | 1149,9 | −0,43 % | +3,81 % | 0,795 / 0,797 / 0,790 |
| **2026 (fora da seleção)** | 6 654 | 0,649 | 0,579 | 0,540 | 2051,4 | 1918,4 | 1889,5 | **−7,89 %** | **−1,51 %** | 1078,0 | 1049,5 | 1038,2 | −3,69 % | −1,07 % | 0,813 / 0,814 / 0,821 |
| dev total | 15 414 | 0,614 | 0,559 | 0,527 | 2106,9 | 1968,2 | 1996,8 | −5,23 % | +1,45 % | 1121,7 | 1082,6 | 1101,7 | −1,79 % | +1,77 % | 0,803 / 0,804 / 0,803 |

Ganho do RMSE do q50 de H com IC 95 % de bloco móvel de 7 dias (positivo = H melhor): 2026 fora da seleção, contra a produção **+7,89 % [+5,41; +10,49]**, contra a `ne_bias` **+1,51 % [−0,03; +3,44]** (inclui 0); dev total, contra a produção +5,23 % [+3,24; +7,17], contra a `ne_bias` −1,45 % [−3,34; +0,28].

Leitura (descritiva, não é veredito): (i) H reduz o viés da mediana mais que a `ne_bias` (P(y ≤ q50) 0,527 contra 0,559 no total e 0,540 contra 0,579 em 2026) e tem RMSE menor que a produção em 18 dos 22 meses; (ii) contra a `ne_bias` o desenho **perde em 2025** (+3,5 % de RMSE, o ano em que ele foi treinado) e **ganha por pouco em 2026** (−1,5 % de RMSE e −1,1 % de CRPS, com o IC do RMSE tocando 0); no total do desenvolvimento fica ligeiramente atrás (+1,5 % de RMSE, +1,8 % de CRPS); (iii) por mês, H perde para a produção em 2025-03 (+8,1 % de RMSE), 2025-04 (+0,4 %), 2025-11 (+0,7 %) e 2025-12 (+3,1 %), os meses de viés pequeno ou de sinal trocado, o mesmo defeito da `ne_bias` (que também perde em 2025-03 e 2025-04 e em 2025-12 a 2026-02 e 2026-04), mas H não perde nenhum mês de 2026; (iv) a cobertura de H fica em 0,79 a 0,82 em cada ano e no total, e abaixo de 0,77 em 2025-02, 2025-10, 2025-11, 2026-02 e 2026-10 (os mesmos meses fracos de P e B). O que isso autoriza: nada além de manter a sombra e esperar o prospectivo.

### Saída do script (`--stage describe`)

P arm equals eval_report's conformal interval: True; eligible rows: 15414 (646 issue days)

#### por ano do dia de emissão (2025 in-sample; 2026 fora da seleção) e totais
|                        |     n |   P P |   RMSE P |   CRPS P |   cob P |   P B |   RMSE B |   CRPS B |   cob B |   P H |   RMSE H |   CRPS H |   cob H |   dRMSE H/P % |   dCRPS H/P % |   dRMSE H/B % |   dCRPS H/B % |
|:-----------------------|------:|------:|---------:|---------:|--------:|------:|---------:|---------:|--------:|------:|---------:|---------:|--------:|--------------:|--------------:|--------------:|--------------:|
| 2025 (in-sample)       |  8760 | 0.587 |  2148.06 |  1154.88 |   0.795 | 0.543 |  2005.21 |  1107.69 |   0.797 | 0.517 |  2074.56 |  1149.89 |   0.79  |        -3.421 |        -0.432 |         3.459 |         3.81  |
| 2026 (fora da seleção) |  6654 | 0.649 |  2051.4  |  1078.02 |   0.813 | 0.579 |  1918.41 |  1049.49 |   0.814 | 0.54  |  1889.51 |  1038.22 |   0.821 |        -7.892 |        -3.692 |        -1.507 |        -1.074 |
| dev total              | 15414 | 0.614 |  2106.88 |  1121.7  |   0.803 | 0.559 |  1968.21 |  1082.56 |   0.804 | 0.527 |  1996.78 |  1101.68 |   0.803 |        -5.225 |        -1.785 |         1.452 |         1.766 |

#### por mês do dia de emissão
|         |   n |   P P |   RMSE P |   CRPS P |   cob P |   P B |   RMSE B |   CRPS B |   cob B |   P H |   RMSE H |   CRPS H |   cob H |   dRMSE H/P % |   dCRPS H/P % |   dRMSE H/B % |   dCRPS H/B % |
|:--------|----:|------:|---------:|---------:|--------:|------:|---------:|---------:|--------:|------:|---------:|---------:|--------:|--------------:|--------------:|--------------:|--------------:|
| 2025-01 | 744 | 0.685 |  2555.88 | 1410.01  |   0.784 | 0.613 |  2380.72 | 1344.44  |   0.755 | 0.637 |  2484.65 | 1384.4   |   0.776 |        -2.787 |        -1.817 |         4.365 |         2.972 |
| 2025-02 | 672 | 0.638 |  2508.49 | 1386.11  |   0.79  | 0.533 |  2253.86 | 1299.37  |   0.799 | 0.494 |  2441.23 | 1414.43  |   0.753 |        -2.681 |         2.043 |         8.314 |         8.855 |
| 2025-03 | 744 | 0.466 |  2098.71 | 1273.13  |   0.777 | 0.468 |  2141.95 | 1236.76  |   0.84  | 0.38  |  2268.91 | 1362.06  |   0.784 |         8.11  |         6.985 |         5.928 |        10.132 |
| 2025-04 | 720 | 0.46  |  2261.98 | 1300.48  |   0.782 | 0.493 |  2318.75 | 1327.5   |   0.771 | 0.472 |  2271.06 | 1308.38  |   0.799 |         0.402 |         0.607 |        -2.056 |        -1.441 |
| 2025-05 | 744 | 0.688 |  2063.17 | 1140.9   |   0.862 | 0.602 |  1854.36 | 1047.59  |   0.892 | 0.698 |  1980.98 | 1131.14  |   0.86  |        -3.984 |        -0.856 |         6.829 |         7.975 |
| 2025-06 | 720 | 0.562 |  1852.3  |  968.97  |   0.851 | 0.504 |  1724.73 |  947.636 |   0.831 | 0.462 |  1736.14 |  964.739 |   0.825 |        -6.271 |        -0.437 |         0.662 |         1.805 |
| 2025-07 | 744 | 0.649 |  1972.93 |  960.568 |   0.86  | 0.597 |  1639.15 |  874.241 |   0.844 | 0.534 |  1729.38 |  900.24  |   0.863 |       -12.345 |        -6.28  |         5.504 |         2.974 |
| 2025-08 | 744 | 0.616 |  2037.5  |  982.521 |   0.821 | 0.577 |  1656.82 |  881.74  |   0.802 | 0.52  |  1733.41 |  895.411 |   0.828 |       -14.924 |        -8.866 |         4.623 |         1.551 |
| 2025-09 | 720 | 0.474 |  1623.39 |  809.44  |   0.804 | 0.467 |  1410.68 |  767.392 |   0.803 | 0.394 |  1486.47 |  806.192 |   0.779 |        -8.434 |        -0.401 |         5.372 |         5.056 |
| 2025-10 | 744 | 0.711 |  2061.19 | 1000.96  |   0.758 | 0.621 |  1816.56 |  923.659 |   0.774 | 0.653 |  1822.11 |  959.682 |   0.753 |       -11.599 |        -4.124 |         0.306 |         3.9   |
| 2025-11 | 720 | 0.524 |  2523.32 | 1452.06  |   0.642 | 0.457 |  2506.96 | 1479.53  |   0.622 | 0.414 |  2539.91 | 1475.42  |   0.657 |         0.657 |         1.609 |         1.314 |        -0.278 |
| 2025-12 | 744 | 0.567 |  2043.1  | 1192.99  |   0.804 | 0.581 |  2058.69 | 1183.87  |   0.821 | 0.527 |  2107.16 | 1220.75  |   0.797 |         3.135 |         2.327 |         2.354 |         3.115 |
| 2026-01 | 744 | 0.575 |  1935.71 | 1088.34  |   0.863 | 0.504 |  1947.5  | 1091.44  |   0.843 | 0.516 |  1931.47 | 1090.07  |   0.874 |        -0.219 |         0.159 |        -0.823 |        -0.126 |
| 2026-02 | 672 | 0.631 |  2441.79 | 1377.62  |   0.753 | 0.652 |  2448.81 | 1378.77  |   0.763 | 0.609 |  2438.59 | 1379.1   |   0.76  |        -0.131 |         0.108 |        -0.417 |         0.024 |
| 2026-03 | 744 | 0.534 |  1972.74 | 1097.56  |   0.866 | 0.505 |  1957.61 | 1089.93  |   0.872 | 0.496 |  1945.09 | 1087.26  |   0.875 |        -1.402 |        -0.938 |        -0.639 |        -0.244 |
| 2026-04 | 558 | 0.668 |  2159.47 | 1169.74  |   0.803 | 0.615 |  2182.9  | 1206.38  |   0.792 | 0.616 |  2079.56 | 1147.1   |   0.801 |        -3.7   |        -1.936 |        -4.734 |        -4.914 |
| 2026-05 | 744 | 0.755 |  1826.56 |  991.072 |   0.851 | 0.673 |  1618.37 |  919.96  |   0.864 | 0.64  |  1564.99 |  886.682 |   0.878 |       -14.321 |       -10.533 |        -3.299 |        -3.617 |
| 2026-06 | 720 | 0.661 |  1880.51 |  972.23  |   0.815 | 0.568 |  1714.73 |  944.986 |   0.807 | 0.515 |  1668.58 |  930.31  |   0.817 |       -11.27  |        -4.312 |        -2.691 |        -1.553 |
| 2026-07 | 744 | 0.75  |  2404.94 | 1178.26  |   0.763 | 0.637 |  2017.92 | 1067.55  |   0.763 | 0.59  |  2032.55 | 1074.12  |   0.772 |       -15.484 |        -8.838 |         0.725 |         0.616 |
| 2026-08 | 744 | 0.738 |  1860.41 |  907.929 |   0.849 | 0.61  |  1594.4  |  864.032 |   0.847 | 0.543 |  1551.78 |  850.691 |   0.844 |       -16.589 |        -6.304 |        -2.673 |        -1.544 |
| 2026-09 | 720 | 0.575 |  1916.84 |  964.075 |   0.772 | 0.476 |  1741.09 |  954.166 |   0.781 | 0.393 |  1712.77 |  950.002 |   0.774 |       -10.646 |        -1.46  |        -1.627 |        -0.436 |
| 2026-10 | 264 | 0.515 |  2093.94 | 1078.59  |   0.735 | 0.519 |  1904.93 | 1029.34  |   0.765 | 0.436 |  1899.44 | 1045.36  |   0.761 |        -9.289 |        -3.081 |        -0.288 |         1.556 |

#### ganho do RMSE do q50 de H, IC 95 % de bloco de 7 dias (positivo = H melhor)

* 2026 fora da seleção, H contra P: +7.89 % [+5.41; +10.49]
* 2026 fora da seleção, H contra B: +1.51 % [-0.03; +3.44]
* dev total, H contra P: +5.23 % [+3.24; +7.17]
* dev total, H contra B: -1.45 % [-3.34; +0.28]


