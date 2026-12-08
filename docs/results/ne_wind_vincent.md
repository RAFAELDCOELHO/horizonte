# Eólica do NE: média dos quantis, com pesos iguais, das melhores receitas já medidas (H115)

## Pré-registro

Escrito em 2026-10-25 **antes** de qualquer código de estudo e de qualquer número **novo** desta hipótese. Antes do congelamento só se fez leitura de código e de documentos (`scripts/experiments/ne_points_reg_bag.py` e `docs/results/ne_points_reg_bag.md`, H103; `scripts/experiments/ne_points_cut.py` e `docs/results/ne_points_cut.md`, H108; `scripts/experiments/ne_wind_full_v2.py` e `docs/results/ne_wind_full_v2.md`, H111; `scripts/experiments/ne_per_nwp.py`, `combine`; `scripts/experiments/ne_ifs_ens.py`, `deliver`; `src/evaluation/probabilistic.py`, `realign_to_served`), a listagem e as somas `SHA256SUMS` de `data/processed/ne_wind_full_v2/` (os braços gravados da H111) e a leitura das **colunas** de um desses arquivos (nenhum valor). Nenhuma média de membros foi calculada e nenhum número de nenhum braço novo abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H115a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu (declarado: os membros já foram medidos)

- **Os 4 membros e os seus números nesta janela já são conhecidos** (CRPS completo em MW nas 15 414 horas pontuadas): A (H50, `ne_points`) 994,4; AB8 (H103, a média de 8 sementes com a regularização R) 973,1; AC (H108, A + o corte realizado) 960,5; ACV (H111, A + o corte + o plano do ONS de D) 937,0. ACV é o melhor membro; AB8 é o único que muda o modelo (sementes e regularização) em vez das colunas.
- **Ideia I16** do levantamento: a média dos quantis com pesos iguais ("Vincentização", Genest 1992; Lichtendahl, Grushka-Cockayne e Winkler 2013) costuma vencer o melhor membro quando os membros erram de modos diferentes. Aqui os 4 membros partilham a receita A e os mesmos dados, e foram escolhidos **depois** de vistos nesta janela: a expectativa honesta é pequena e o viés de seleção é declarado.
- **H103** já fez uma média de quantis crus (as 8 sementes) antes do calibrador de produção, com ganho (+2,14 % contra A, +1,03 % contra o placebo). A pergunta aqui é a média entre **receitas**, não entre sementes.
- **O placar mudou** em 2026-10-25 (`realign_to_served`): só os logs prospectivos travados são pontuados na faixa servida; um estudo retrospectivo continua pontuando a faixa reproduzida hoje, como H103, H108 e H111.

Consequência, declarada antes: o portão G115 é **necessário, nunca suficiente**.

### Hipótese

Na eólica do NE, a média com pesos iguais dos quantis crus das receitas A, AB8, AC e ACV, passada pelo calibrador de produção, reduz o CRPS completo da D+1 contra o melhor membro (ACV), e o ganho vem de os membros AB8 e AC acrescentarem algo, não de simplesmente misturar A.

### Série

`ne_eol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3. Célula única: **m = 1**, IC de 95 % (o portão exige os dois ICs ao mesmo tempo, interseção-união, sem correção).

### Membros, média e entrega

- **Membros, recalculados pelo código dos estudos sem mudança:** P e A por `ne_points_reg.run` (H101); AC e ACV por `ne_wind_full_v2.run` (H111, quadros da H108); AB8 por `ne_points_reg_bag.run` (H103: as sementes 0..7 com `R_PARAMS`, a média `mean_of`). Todos com o walk-forward de produção (`operational_d1.walk_forward`, refit mensal desde `NWP_TRAIN_START`), sem rede (`ne_wind_points_plan.real_world`, `NEML_NWP_OFFLINE=1`).
- **A média:** em cada linha (dia de emissão, hora), os 3 quantis crus q0.1, q0.5 e q0.9 de cada membro (antes do calibrador) com peso igual, e cada linha depois ordenada (`ne_per_nwp.combine`, a mesma de `mean_of`).
- **A entrega:** a média passa pelo calibrador de produção (`ne_ifs_ens.deliver`: `mondrian_median_aci` sobre os próprios resíduos, grade densa de 99 níveis, recorte na capacidade SIGA de D), como qualquer braço.

### Braços

- **P** = produção; reproduz o cache de produção bit a bit, senão o estudo para.
- **A, AB8, AC, ACV** = os membros, cada um entregue sozinho. A reproduz `operational_d1_preds_points_A.parquet` bit a bit; P, A, AC e ACV reproduzem os braços gravados da H111 (`data/processed/ne_wind_full_v2/arm_*.parquet` e `dense_*.npy`, conferidos antes contra `SHA256SUMS`) bit a bit; AB8 reproduz a tabela de braços da H103 no dígito impresso (CRPS 973,1, RMSE 1862,6, cobertura 0,797, largura 4315, P(y ≤ q50) 0,617, PIT 0,0399). Qualquer falha para o estudo.
- **V4** (primário) = a média de A, AB8, AC e ACV, pesos 1/4.
- **VA** (controle) = a média de ACV e de três cópias de A (pesos 1/4 e 3/4): a mesma forma de V4, com AB8 e AC trocados por A.
- **Descritivos:** V2 = (AC, ACV), V3 = (AB8, AC, ACV), VB = (AB8, ACV), com pesos iguais; Vd = a média com pesos iguais das **saídas entregues** dos 4 membros (grades densas, intervalos e q50 nível a nível), sem recalibrar.

### H115a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, q50, intervalo e grade densa finitos (`ne_wind_union.align`).

- **Primária:** ganho relativo do **CRPS completo** de V4 contra ACV, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** V4 contra VA; RMSE do q50 de V4 contra ACV; por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** V4 contra A e contra AB8 (as duas sombras declaradas, `ne_points` e `ne_points_reg_bag`); V2, V3, VB e Vd contra ACV; VA contra ACV; todos contra P; a correlação, nas linhas pontuadas, entre os erros do q50 dos membros; NMAE e NRMSE do q50 de P, A, ACV e V4 e do `val_programado` do ONS em % da capacidade SIGA da data-alvo, em todas as horas e por estado de corte, com IC 95 % das diferenças V4 − ACV e V4 − ONS, pelas funções de `standard_metrics.py` (o `val_programado` sai ~7 h depois da emissão; o estado de corte é o realizado do dia-alvo, estratificação depois do fato).

#### Portão G115 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_wind_vincent.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra o melhor membro:** ganho de V4 contra ACV com limite inferior do IC 95 % > 0;
2. **Controle:** ganho de CRPS completo de V4 contra VA com limite inferior do IC 95 % > 0;
3. **2026:** estimativa pontual do ganho de CRPS de V4 contra ACV em 2026-01-01..2026-10-12 ≥ 0;
4. **RMSE do q50:** ganho pontual de V4 contra ACV ≥ 0;
5. **Calibração:** cobertura do intervalo entregue de 80 % de V4 em **0,80 ± 0,02** e desvio máximo do PIT de V4 ≤ o de ACV + 0,01;
6. **Igualdade:** as reproduções da seção "Braços" valem.

Se G115 vale, V4 é **candidata a sombra** `ne_wind_vincent` (rótulo máximo; declarar é decisão do Tier 1 e herda as condições de declaração de AC e ACV: pontualidade e safra do corte, paridade do plano). Se não vale, fica **descritiva**.

#### Ressalvas declaradas antes

- **Seleção:** os 4 membros foram escolhidos por terem ido bem nesta janela; a média herda essa seleção.
- **As ressalvas de AC e ACV** (safra do corte, paridade do plano, pontualidade do arquivo mensal) valem para V4.
- **Custo:** V4 exige os 4 membros ao vivo (11 ajustes por mês, contando as 8 sementes de AB8).

### Vazamento e correção: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_wind_vincent.py`:

1. **A média é a registrada.** Em quantis à mão, V4 é a média de 1/4 em cada nível com as linhas ordenadas; VA tem pesos 1/4 (ACV) e 3/4 (A); a média de um membro com ele mesmo é ele mesmo, bit a bit.
2. **A média só usa a mesma linha.** Mudar os quantis de um membro numa linha muda V4 só nessa linha (antes do calibrador).
3. **Envenenamento do futuro, tolerância zero.** No mundo sintético da H108, corromper o realizado depois do corte do mês, o NWP, os índices e o corte posteriores deixa os quantis entregues de V4 de todos os dias de emissão até D idênticos; corromper a partir de D−2 os muda.
4. **Reprodução e integridade.** Um arquivo gravado da H111 com um byte trocado é recusado pela conferência do `SHA256SUMS`; uma diferença de um único valor entre um membro recalculado e o gravado é recusada.

### Família de Holm (política do ledger, item 6)

As incumbentes equivalentes são as sombras **`ne_points`** (A) e **`ne_points_reg_bag`** (AB8). V4 só entraria na família de promoção se G115 valesse **e** vencesse A em 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G115; os descritivos; qualquer variante derivada depois de ver o resultado (outros pesos, pesos escolhidos com dados, outro conjunto de membros, média das saídas entregues como primário, a mistura linear das distribuições): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a emissão ou o site. Não declara sombra. Não acessa a rede. Não regrava os braços da H111. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_wind_vincent.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_wind_vincent.py --stage describe` em 2026-10-25. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G115), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os membros já tinham sido medidos nesta janela (H50, H103, H108, H111). Os testes do pré-registro (`tests/experiments/test_ne_wind_vincent.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão e toda conexão recusada.

Insumos: o quadro de produção e o dos pontos da H50 (22631 linhas), o realizado até 2026-10-12 23:00:00-03:00, o corte do ONS de 2021-10-01 00:00:00-03:00 a 2026-10-12 23:00:00-03:00, 746 arquivos do plano do ONS, a capacidade SIGA e o calibrador de produção; os braços gravados da H111 (13 arquivos conferidos contra `SHA256SUMS`). Load médio de 1 / 5 / 15 min no início e no fim: [5.83, 5.3, 4.04] / [4.15, 4.9, 4.26].

### Verificações

- **Produção:** P contra o cache de produção 17622 linhas, |Δ| máx. 0.00e+00; A contra `operational_d1_preds_points_A.parquet` 17622 linhas, |Δ| máx. 0.00e+00 → reproduzem.
- **Braços da H111:** P bit a bit; A bit a bit; AC bit a bit; ACV bit a bit.
- **AB8 contra a tabela da H103:** crps 973.1 (973.1), rmse 1862.6 (1862.6), coverage 0.797 (0.797), width 4315.0 (4315.0), below 0.617 (0.617), pit_dev 0.0399 (0.0399) → reproduz.
- Horas pontuadas: 15414 em 646 dias (2025-01-01..2026-10-11), as mesmas em todos os braços.
- Correlação dos erros do q50 entre os membros: A–AB8 0.982, A–AC 0.971, A–ACV 0.952, AB8–AC 0.973, AB8–ACV 0.958, AC–ACV 0.969.

### Braços

| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0.803 | 5032 | 0.614 | 0.0380 |
| A | 994.4 | 1918.0 | 0.799 | 4376 | 0.623 | 0.0408 |
| AB8 | 973.1 | 1862.6 | 0.797 | 4315 | 0.617 | 0.0399 |
| AC | 960.5 | 1812.9 | 0.799 | 4285 | 0.587 | 0.0271 |
| ACV | 937.0 | 1748.2 | 0.799 | 4184 | 0.580 | 0.0253 |
| V4 | 954.3 | 1813.2 | 0.798 | 4224 | 0.605 | 0.0303 |
| VA | 970.8 | 1859.0 | 0.799 | 4279 | 0.614 | 0.0356 |
| V2 | 940.4 | 1767.4 | 0.798 | 4197 | 0.585 | 0.0242 |
| V3 | 945.9 | 1787.8 | 0.798 | 4207 | 0.597 | 0.0280 |
| VB | 944.8 | 1785.9 | 0.799 | 4173 | 0.602 | 0.0294 |
| Vd | 950.9 | 1813.2 | 0.807 | 4290 | 0.605 | 0.0342 |

| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| V4 vs ACV | -1.85 % [-2.87; -0.84] | -3.71 % [-4.98; -2.41] | -1.80 % [-2.94; -0.74] | -1.93 % [-3.71; -0.27] |
| V4 vs VA | +1.70 % [+1.28; +2.15] | +2.47 % [+1.98; +3.00] | +1.61 % [+1.06; +2.12] | +1.82 % [+1.10; +2.46] |
| VA vs ACV | -3.61 % [-4.95; -2.37] | -6.34 % [-7.94; -4.72] | -3.47 % [-4.87; -2.06] | -3.82 % [-6.09; -1.70] |
| V4 vs A | +4.02 % [+3.32; +4.81] | +5.46 % [+4.58; +6.44] | +3.68 % [+2.82; +4.48] | +4.52 % [+3.18; +5.86] |
| V4 vs AB8 | +1.93 % [+1.12; +2.73] | +2.65 % [+1.63; +3.60] | +0.87 % [-0.17; +1.92] | +3.43 % [+2.26; +4.66] |
| V2 vs ACV | -0.37 % [-0.80; +0.08] | -1.09 % [-1.66; -0.55] | -0.80 % [-1.23; -0.36] | +0.27 % [-0.71; +1.05] |
| V3 vs ACV | -0.95 % [-1.75; -0.16] | -2.27 % [-3.27; -1.20] | -0.96 % [-1.86; -0.15] | -0.93 % [-2.36; +0.35] |
| VB vs ACV | -0.83 % [-1.75; +0.06] | -2.16 % [-3.29; -0.97] | -0.41 % [-1.64; +0.62] | -1.43 % [-2.83; -0.18] |
| Vd vs ACV | -1.49 % [-2.48; -0.48] | -3.71 % [-4.98; -2.41] | -1.45 % [-2.61; -0.39] | -1.54 % [-3.31; +0.06] |
| V4 vs Vd | -0.36 % [-0.44; -0.28] | +0.00 % [+0.00; +0.00] | -0.34 % [-0.45; -0.24] | -0.38 % [-0.52; -0.26] |
| ACV vs A | +5.77 % [+4.32; +7.32] | +8.85 % [+7.09; +10.73] | +5.38 % [+3.66; +6.96] | +6.33 % [+3.62; +8.97] |
| A vs P | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |
| V4 vs P | +14.92 % [+10.15; +18.75] | +13.94 % [+8.58; +18.45] | +13.85 % [+6.71; +19.75] | +16.43 % [+11.46; +20.97] |

### Portão G115

1 V4 contra ACV com IC 95 % > 0 **não vale**; 2 V4 contra VA (ACV + 3 × A) com IC 95 % > 0 vale; 3 2026 contra ACV pontual ≥ 0 **não vale**; 4 RMSE do q50 contra ACV ≥ 0 **não vale**; 5 cobertura 0,80 ± 0,02 e PIT ≤ ACV + 0,01 vale; 6 igualdade (P e A = produção; P, A, AC, ACV = braços da H111; AB8 = tabela da H103) vale.

**Resultado de G115:** **não vale**: a variante fica **descritiva**.

<!-- G115 {"family": false, "holds": false, "items": {"1_crps": false, "2_control": true, "3_2026": false, "4_rmse": false, "5_calib": true, "6_equality": true}} -->

### Checagem do item 6 da política (contra a `ne_points`, A)

Recorte 2026-01-01..2026-10-12 (281 dias): V4 contra A CRPS +4.52 % [+3.18; +5.86], RMSE +6.11 % [+4.16; +7.99] → não entra na família.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE ACV | NMAE V4 | NMAE ONS prog | V4 − ACV | V4 − ONS | ACV − ONS | V4 − A |
|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 4.20 % | 4.33 % | 3.61 % | +0.13 pp [+0.08; +0.19] | +0.73 pp [+0.45; +1.04] | +0.59 pp [+0.34; +0.87] | -0.24 pp [-0.29; -0.20] |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 4.22 % | 4.42 % | 3.24 % | +0.20 pp [+0.14; +0.27] | +1.19 pp [+0.85; +1.58] | +0.99 pp [+0.68; +1.34] | -0.28 pp [-0.34; -0.23] |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 4.16 % | 4.14 % | 4.40 % | -0.01 pp [-0.06; +0.03] | -0.26 pp [-0.50; +0.01] | -0.24 pp [-0.48; +0.01] | -0.15 pp [-0.23; -0.09] |

### Leitura (escrita depois dos números; não decide)

- **2ª execução** byte a byte igual (o documento, salvo a linha do load, e `gate.json`).
- **A média perde para o melhor membro.** V4 contra ACV −1,85 % [−2,87; −0,84], RMSE −3,71 %, nos dois anos. Os erros do q50 dos membros têm correlação de 0,95 a 0,98: as 4 receitas partilham A e os mesmos dados, então não há diversidade a somar, e a média com pesos iguais só puxa ACV para os membros mais fracos (V4 fica entre eles: 954,3 MW contra 937,0 de ACV e 994,4 de A).
- **O controle passa e não basta.** V4 contra VA +1,70 % [+1,28; +2,15]: AB8 e AC acrescentam algo **em relação a A**, mas nada em relação a ACV.
- **Nenhuma média vence ACV:** a melhor, V2 (AC e ACV), empata (−0,37 % [−0,80; +0,08]; 2026 +0,27 %); V3 −0,95 %, VB −0,83 %.
- **Média antes ou depois do calibrador:** Vd (a média das saídas entregues) fica 0,36 % melhor que V4 em CRPS (o mesmo q50, faixa mais larga: cobertura 0,807), e também perde para ACV (−1,49 %).
- **Métricas padrão:** V4 erra mais que ACV com corte (+0,20 pp) e empata sem corte (−0,01 pp); ACV continua o melhor contra o ONS `prog` sem corte (−0,24 pp [−0,48; +0,01]).

## Desvio do pré-registro

Escrito em 2026-10-25, **antes** de qualquer número novo desta hipótese (nenhuma média foi calculada com dado real). A seção "## Pré-registro" não muda (sha256 `ef23b333eb34…bcfbf3b`). São leituras que o texto deixou ao código; nenhuma muda o método, os braços, as métricas ou o portão.

1. **VA** é calculado com dois pesos (ACV 1/4, A 3/4), não com quatro cópias: o teste confere que dá o mesmo valor que ACV com três cópias de A (até o arredondamento da soma).
2. **Testes acrescentados** além dos exigidos: os membros de `build` são os braços crus dos próprios estudos (`ne_wind_full_v2.run`, `ne_points_reg_bag.run`) bit a bit; V4 e VA entregues são `ne_ifs_ens.deliver` das suas médias; Vd é a média das 4 grades entregues; a média das saídas entregues é nível a nível; a reprodução da H103 compara o dígito impresso. Nos testes, `ne_points_reg_bag.SEEDS` cai para (0, 1), só para encurtar o mundo sintético; o estudo real usa as 8 sementes.
3. **Primeira execução dos testes verde.** Os 10 testes passaram na primeira execução depois de escritos; a prova de que apanham defeitos são os **mutantes** (cada um deixa `tests/experiments/test_ne_wind_vincent.py` vermelho; o código foi restaurado depois, 10 testes verdes): M1 V4 com pesos desiguais (1 falha); M2 VA com 1/2 e 1/2 (1); M3 a média sem ordenar as linhas (1); M4 sem a checagem das linhas (1); M5 a conferência do `SHA256SUMS` inerte (1); M6 a reprodução só pela grade densa (1); M7 o membro ACV trocado pelo AC no cru (1); M8 Vd com 3 membros (1); M9 o item 2 do portão contra ACV (1).
