# Escala constante por ajuste somada à correção por célula na eólica do NE (H67, sombra `ne_scale_hl`)

## Pré-registro

Escrito em 2026-10-19 **antes** de qualquer código desta variante: nenhuma previsão, erro, RMSE, CRPS, viés ou cobertura de `ne_scale_hl` foi calculado antes do congelamento do texto desta seção, e os parâmetros livres (cortes e β, abaixo) **não** foram escolhidos. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias. Este documento entra num commit **sozinho** (item 7 da política), antes do código.

### Origem da hipótese, e o que ela já viu

Duas hipóteses anteriores tratam o mesmo defeito, o viés da mediana servida da eólica do NE, por caminhos diferentes:

- **H60** (`ne_bias_hl.md`, sombra `ne_bias_hl`) corrige o **sintoma**: um viés por célula (bloco de 6 h-alvo × terço do nível previsto), janela de 60 dias, encolhido ao viés global; em 2026, fora da seleção, tem RMSE 1889,5 MW e CRPS completo 1038,2 MW (produção 2051,4 e 1078,0; `ne_bias` 1918,4 e 1049,5).
- **H66** (`ne_scale_const.md`, sombra `ne_scale_const` **não declarada**) corrige a **causa** (escala constante por ajuste, `c_fit`). Em 2026 tira o viés (P(y ≤ q50) 0,531; viés +1,4 %) e bate a produção em RMSE (ganho +5,33 % [+1,87; +8,58]), mas ficou atrás de `ne_bias_hl` (RMSE +2,78 %, CRPS +1,69 %) e de `ne_bias` (RMSE +1,23 %, CRPS +0,60 %), com ICs que incluem 0. O portão da H66 **não valeu** (commit `307968c`; pré-registro em `48e7e26`).

A hipótese desta H67 nasceu **de ver S (`ne_scale_const`) e H (`ne_bias_hl`) lado a lado em 2026-01-01..2026-10-12**, exatamente o recorte em que o portão abaixo será lido. Portanto: (i) o portão, medido nesse recorte já visto, é **necessário mas não suficiente**; ele só decide a entrada na família de Holm, nunca a promoção; (ii) a ideia nasceu de dados de desenvolvimento e **não é evidência confirmatória**; (iii) o veredito vem **somente** do prospectivo de 90 dias. O padrão de S e H também sugere por que a combinação pode funcionar (S remove o nível do viés; H mexe nas células de hora e nível que S deixou, de dia +6,4 % e de noite −1,4 % de viés em 2026), mas essa leitura é conjetura, não resultado. Nenhuma variante que combine escala constante e correção por célula foi calculada antes deste registro.

### Hipótese

Aplicar a correção por célula de `ne_bias_hl` (hora × nível, janela de 60 dias, encolhimento, β) sobre o q0.5 cru do modelo de **escala constante por ajuste** (S) corrige o viés da mediana da eólica do NE melhor do que cada uma das duas correções sozinhas, e por isso tem **CRPS completo menor** que a produção, que `ne_bias_hl` e que `ne_bias`, com o RMSE do q50 melhor e a cobertura do intervalo de 80 % mantida em 0,80 ± 0,03.

### Série

Só `ne_eol` (eólica do NE, ONS, alvo D+1 00 a 23 h, emissão em D, observações até D−1 23:00 UTC−3, `data.operational.obs_cutoff`). A solar não entra (`techs = ["eol"]`).

### A variante (fixada aqui; mudar qualquer item é outro nome de variante e outro registro)

1. **Modelo cru = o da H66, sem mudança.** A receita de produção da eólica do NE com `scale` constante por ajuste: `c_fit` = o `scale` de produção da linha de treino de maior `issue_date` do ajuste, igual nas linhas de treino e em toda previsão do ajuste; mesmas features, mesmos hiperparâmetros (`_PARAMS`, quantis 0,1/0,5/0,9), treino expansivo desde `NWP_TRAIN_START`, refit mensal com o `obs_cutoff` do primeiro dia do mês. O artefato é o da receita de S (pode ser compartilhado com `ne_scale_const` se ela vier a ser emitida; o log e o placar são de cada variante). A semente de calibração e o histórico cru são os do walk-forward de S (`ne_scale_const.py --stage seed`, já calculado na H66, que é só entrada do modelo e não uma métrica desta variante).
2. **Correção = a da H60, com as mesmas regras e os mesmos números de estrutura.** `hl_bias_correct` (`scripts/shadow.py`) sobre as linhas cruas de S (`q0.1`, `q0.5`, `q0.9`), uma por (dia de emissão D, hora-alvo h), com o histórico cru de S e o `y` do ONS. Exatamente como em `ne_bias_hl.md`: erro `e = y − q0.5` cru de S, buracos nunca preenchidos; janela das emissões de D−2 a D−K−1 com **K = 60 dias**; célula = `bloco = hora // 6` × `classe` (posição do q0.5 cru da própria linha de S contra dois cortes `c1 < c2` em MW, 4 × 3 = 12 células); encolhimento `m_c = (S_c + λ·m_g) / (N_c + λ)` com **λ = 48 horas**; célula sem linha → `m_g`; janela vazia → deslocamento 0; deslocamento `β · m_c` somado a `q0.1`, `q0.5` e `q0.9`, recortado em [0, capacidade] e reordenado.
3. **Os dois parâmetros livres são escolhidos de novo, no treino, pela regra da H60** (porque o q0.5 cru de S não tem a distribuição nem o viés do da produção, e reusar os cortes 10439 e 15127 MW e β = 0,75 da H60 seria aplicar números ajustados a outro modelo): (a) `c1`, `c2` = os terços (quantis 1/3 e 2/3, interpolação linear do `numpy`) do q0.5 cru **de S** em todas as linhas com `y` dos dias de emissão de **2025-01-01 a 2025-12-31**, arredondados ao MW inteiro e fixos em MW daí em diante; (b) β na grade {0,25; 0,5; 0,75; 1,0} com **menor RMSE do q50 (MW)** nas linhas de treino, empate pelo menor β. Treino = dias de emissão de 2025; anterior ao pedaço fora da seleção (2026-01-01 a 2026-10-12) e ao prospectivo. Os valores escolhidos são gravados no doc (seção "Resultado") **antes** de qualquer avaliação fora do treino. São 4 pontuações de seleção (a grade de β) para o ledger, sem teste. K, λ, o bloco de hora, o número de classes e a grade **não** são ajustados.
4. **Calibração e q50 entregue.** Como em `ne_bias_hl`: o conformal de produção (`MondrianMedian`, janela, α e ACI de produção) é recalibrado com os resíduos **corrigidos** (histórico = a semente de S recomputada com a correção e, nos dias em que a variante tem emissão própria, o log dela); `q10`/`q90` entregues vêm do conformal, `q50` = o q0.5 corrigido recortado, `raw_q10`/`raw_q90` os corrigidos.
5. **Emissão.** Sem emissão (nada é gravado) se faltar NWP ou houver buraco, como a produção. Log write-once em `data/forecasts/shadow/ne_scale_hl/D+1_<D>.parquet`, com `issued_at`, `model_sha256`, `c_fit` e o `scale` de produção do dia.

### Incumbentes e portão de entrada na família de Holm (política do ledger, item 6)

As sombras incumbentes equivalentes (mesmo objeto, a mediana da eólica do NE) são **`ne_bias_hl`** e **`ne_bias`**. O recorte fora da seleção dos parâmetros desta variante (cortes e β saem de 2025) é o mesmo da H60 e da H66: dias de emissão **2026-01-01..2026-10-12** (6 654 horas); 2025 é lido, mas só descreve. Como dito acima, a **ideia** já viu esse recorte.

**Portão G** (necessário, **nunca suficiente** para promover). `scripts/experiments/ne_scale_hl.py --stage describe` (a criar depois do commit deste registro; só caches locais, nenhuma chamada à Open-Meteo), nas horas de 2026-01-01..2026-10-12 em que os braços têm realizado, quantis densos finitos e intervalo finito (**P** produção, **B** `ne_bias`, **H** `ne_bias_hl`, **X** `ne_scale_hl`; **S** `ne_scale_const` entra só como referência descritiva). G vale se, ao mesmo tempo, **contra H e contra B**:

1. o ganho do RMSE do q50 de X tem IC 95 % de bloco móvel de 7 dias com limite inferior > 0 (`models.d1.block_bootstrap_skill`);
2. o ganho do CRPS completo (grade de 99 níveis alinhada ao entregue, `dense_walk_forward`) tem IC 95 % de bloco móvel de 7 dias com limite inferior > 0 (`ne_scale_const.crps_block_skill`).

Se G vale, a variante é declarada em `config/shadow.toml` com célula na família de promoção, que passa de **m = 11 para m = 12** (uma célula: `ne_scale_hl` na série `ne_eol` contra a produção; a H66 não está na família). Se G **não** vale, **não há célula e m continua 11**: a variante fica descritiva (ou não é emitida), com rótulo máximo "candidata a sombra", e a seção prospectiva abaixo não produz veredito. O resultado de G é gravado na seção "Resultado" por commit **antes** da declaração na família e antes de qualquer leitura do placar; G usa só dados de desenvolvimento, de modo que a pertença à família não depende de nenhum dia prospectivo. Esta é a terceira hipótese lida no mesmo recorte (H60, H66, H67) e o portão não corrige essa multiplicidade; é mais uma razão para ele ser só condição de entrada.

### Avaliação descritiva (período de desenvolvimento, sem veredito)

Além de G, a mesma execução descreve, por ano (2025 in-sample dos cortes e do β; 2026 fora da seleção) e por mês, os braços P, B, H, S e X: P(y ≤ q50), viés (Σ(q50 − y)/Σy, %), RMSE do q50 (MW), CRPS completo (MW), cobertura do intervalo de 80 %, por faixa horária (06 a 17 h-alvo e o resto) e por terço do q0.5 cru de produção (cortes 10439 e 15127 MW, os da H60). Inclui X contra S, para ver o que a correção acrescenta à escala constante, e S contra H, já conhecido. Sem valor-p, sem Holm, sem rótulo de veredito: é um retrato.

### Comparação PRIMÁRIA (prospectiva, a única com poder de veredito)

Placar `scripts/shadow.py scoreboard` (`config/eval_protocol.toml` v3), dias de emissão **a partir do início declarado em `config/shadow.toml` (`start`), nunca antes de 2026-10-20**, gravados antes da primeira hora-alvo, 24 alvos publicados, dias em que as duas pontas têm emissão. Dias sem emissão da sombra não entram e **nunca são preenchidos**; replay e backfill reproduzem o log mas não acrescentam dias.

- **H67-P:** `ne_scale_hl` contra a **produção**, série `ne_eol`. Métrica da família de promoção: **CRPS completo** (99 níveis, grade alinhada ao entregue). Teste: Diebold-Mariano com variância HAC e correção HLN sobre a diferença diária. **Holm** sobre a família inteira do placar na data da leitura (cada célula declarada; com as variantes declaradas hoje, m = 11, e **m = 12** com esta se G valer).
- **Fora do Holm, como condição adicional (só restringe):** a comparação de X contra `ne_bias_hl` e contra `ne_bias` (diferença média de CRPS e ganho do RMSE do q50 com IC 95 % de bloco de 7 dias), calculada na leitura. Não é declarada como célula `versus` (isso faria m = 13).

**Critério de aceitação** (mecânico, na leitura, n ≥ 90 dias de emissão), todos ao mesmo tempo:

1. H67-P: diferença média de CRPS < 0 e p Holm (m = 12) < 0,05;
2. contra `ne_bias_hl` **e** contra `ne_bias`: diferença média de CRPS < 0 e ganho do RMSE do q50 com IC 95 % de bloco de 7 dias que exclui 0 (positivo), nas duas;
3. contra a produção, ganho do RMSE do q50 positivo com IC 95 % de bloco de 7 dias que exclui 0;
4. cobertura do intervalo de 80 % em 0,80 ± 0,03;
5. P(y ≤ q50 entregue) em 0,50 ± 0,05.

Rótulos: 1 a 5 → **candidata a promoção** (nada vira produção por este estudo; mudar o modelo servido é decisão do Tier 1 e exige o gate de produção). 1 vale e 2 não → **`ne_bias_hl` basta** (a combinação não acrescenta à correção sozinha). CRPS significativamente pior que o da produção (diferença > 0, p Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Se G não valeu, não há célula no Holm: o máximo é "candidata a sombra" e os itens 1 a 5 são lidos como descrição. Enquanto n < 90, nada promove.

**Data mínima de leitura:** com a primeira emissão em 2026-10-20, o 90º dia de emissão é 2027-01-17; os alvos de D+1 saem do ONS com atraso, então a **primeira leitura é em 2027-01-19**, e a data desliza um dia a cada dia sem emissão válida (e para cada dia de atraso do `start`). Ler antes não dá veredito.

### Métricas secundárias (descrevem; fora da família de Holm; nenhuma decide)

RMSE e MAE do q50 (MW); viés (Σ(q50 − y)/Σy, %); P(y ≤ q50) no total, de dia (06 a 17 h-alvo) e no resto, com o mesmo para RMSE e CRPS; pinball do q10 e do q90, largura média do intervalo e cobertura por trimestre; ΔCRPS contra a produção, contra `ne_bias_hl` e contra `ne_bias` por mês e por terço do q0.5 cru (cortes 10439 e 15127 MW); X contra S (`ne_scale_const`) quando houver o log dela, para isolar o que a correção acrescenta; os riscos do H63 como números próprios: **teto** (fração das horas com `y` acima do máximo de `y` do treino do ajuste e RMSE nelas), **noite** (P(y ≤ q50) e viés fora de 06 a 17 h), **q10/q90** (cobertura e pinball); o deslocamento médio absoluto aplicado (MW) por célula e a fração de horas em que o recorte em [0, capacidade] atua; `c_fit` e a razão `c_fit` / `scale` de produção do dia. DM-HLN sobre a perda quadrática diária do q50, reportado sem ajuste.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito de promoção)

A sombra passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem emissão válida, com pelo menos 30 dias de janela;
2. **cobertura:** com pelo menos 60 dias de emissão, cobertura do intervalo de 80 % fora de 0,80 ± 0,06;
3. **acurácia:** com pelo menos 60 dias, skill de CRPS completo de X sobre a produção ≤ −3 % e limite superior do IC 95 % de bloco de 7 dias < 0 (pior com significância);
4. **viés trocado:** com pelo menos 60 dias, P(y ≤ q50 entregue) fora de [0,40; 0,60];
5. **instabilidade da correção:** com pelo menos 60 dias, o deslocamento médio absoluto aplicado maior que 8 % do q50 médio do mesmo período (a correção estaria corrigindo ruído, não viés);
6. **suplantada ou quebrada:** a produção passa a usar escala constante, a receita dos itens 1 a 4 muda, ou o artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- **Qualquer métrica de 2025-01-01..2026-10-12**, inclusive os números da H60, da H66 e do portão G desta H67: a janela de desenvolvimento serve ao portão e à descrição e **não dá veredito**. O portão no recorte já visto é necessário, não suficiente.
- A semente (walk-forward de S) e qualquer previsão de dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras intermediárias semanais (só servem às regras de abandono) e qualquer p-valor delas.
- Faixa horária, mês, terço de nível e qualquer outro recorte: descrevem, não decidem, e não são corrigidos por Holm.
- Ganho sobre a produção sem ganho sobre `ne_bias_hl` e `ne_bias` (rótulo "basta", não "candidata").
- Ganho de X sobre S ou sobre H isolado como argumento de promoção: a comparação que decide é H67-P no Holm e as condições 2 a 5.
- Qualquer variante derivada depois de ver resultado: outro K, λ, bloco, número de classes, outra grade de β, outra regra de constante, ou outros hiperparâmetros. É outro nome e outro registro.

### Produção intacta

A variante só lê o que a emissão já tem (o snapshot de entradas, a geração do ONS, a capacidade) e grava em `data/forecasts/shadow/ne_scale_hl/D+1_<D>.parquet`, write-once. Nada de `src/`, de `scripts/forecast_daily.py` (além do registro da sombra) ou do artefato de produção muda; testes provam o bit a bit da produção com e sem a sombra e o replay exato do log.

### Fora do escopo

Mudar a normalização do modelo servido; reajustar K, λ, o bloco de hora, as classes ou a grade de β depois de ver resultado; condicionar a outras variáveis (mês, direção do vento, corte do ONS); aplicar à solar ou às usinas; mudar `config/eval_protocol.toml`. Se o desenho falhar, **não se reajusta**: vira outro nome e outro registro.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/ne_scale_hl.py --stage train
PYTHONPATH=src:scripts python scripts/experiments/ne_scale_hl.py --stage describe
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

**Portão G: NÃO VALE** (2026-10-19, desenvolvimento, sem poder de veredito). Por política (item 6 do ledger) `ne_scale_hl` **não entra na família de Holm** (m continua 11) e fica como candidata a sombra **descritiva**. Nada da seção "Pré-registro" foi alterado.

### Parâmetros congelados (treino, dias de emissão de 2025-01-01 a 2025-12-31, 8 760 linhas com `y`)

Escolhidos pela regra do pré-registro, uma única passada de `scripts/experiments/ne_scale_hl.py --stage train`, copiados para `FROZEN` do script **antes** de qualquer avaliação fora do treino: **c1 = 9867** MW, **c2 = 14113** MW (terços do q0.5 cru **de S**) e **β\* = 0,75**.

| β | RMSE do q50 no treino (MW) | contra o q50 de S sem correção (2126,62) |
|---|---|---|
| 0,25 | 2084,67 | −1,97 % |
| 0,5 | 2058,76 | −3,19 % |
| **0,75** | **2049,48** | **−3,63 %** |
| 1,0 | 2057,08 | −3,27 % |

Congelamento (sha256 e hora UTC) abaixo; commit do pré-registro: `7e78515`, sozinho, só o texto (o sha256 confere nesse commit).

| passo | quando | o quê |
|---|---|---|
| pré-registro | 2026-10-19 12:41:34 UTC | texto da seção "Pré-registro" congelado antes de qualquer código ou métrica da variante; sha256 `5167a212af733a05b581d895d40a72c58a7995009aa8cff58b00325aa5987b66` (de "## Pré-registro" até antes de "## Resultado", sem as quebras de linha finais) |
| código | depois do commit | `scripts/experiments/ne_scale_hl.py` e `tests/experiments/test_ne_scale_hl.py`, testes primeiro; reaproveitam `ne_scale_const` (semente de S, IC de bloco do CRPS, regra do portão, tabelas, agora em `describe_arms`) e `ne_bias_hl` (terços, escolha de β, braços P/B/H) |
| treino | depois do código | `--stage train`, uma única passada, só os dias de emissão de 2025; os valores foram copiados para `FROZEN` antes de qualquer avaliação fora do treino |
| descrição e portão | depois do treino | `--stage describe`: uma passada, só caches locais; nenhum parâmetro ajustado, nenhuma regra mudou |

Reproduzir: `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/ne_scale_hl.md | perl -0pe 's/\s+\z//' | shasum -a 256`.

### Avaliação descritiva (período de desenvolvimento, 15 414 horas, 646 dias de emissão de 2025-01-01 a 2026-10-12, as mesmas linhas nos cinco braços)

P = produção, B = `ne_bias`, H = `ne_bias_hl`, S = `ne_scale_const` (H66), X = `ne_scale_hl`. P(y ≤ q50) ideal 0,5; viés = Σ(q50 − y) / Σy em %; RMSE do q50 e CRPS completo (grade de 99 níveis alinhada ao entregue) em MW; cob. = cobertura do intervalo de 80 %. P, B, H e S reproduzem as tabelas do `ne_bias_hl.md` e do `ne_scale_const.md`. 2025 é in-sample dos cortes e do β de X; só **2026** é fora da seleção (e, como dito no pré-registro, é o recorte em que a ideia nasceu).

| período | braço | P(y ≤ q50) | viés % | RMSE | CRPS | cob. |
|---|---|---|---|---|---|---|
| 2025 (8 760 h, in-sample de X) | P | 0,587 | +4,10 | 2148,1 | 1154,9 | 0,795 |
| | B | 0,543 | +2,16 | 2005,2 | 1107,7 | 0,797 |
| | H | 0,517 | +1,15 | 2074,6 | 1149,9 | 0,790 |
| | S | 0,451 | −1,12 | 2126,6 | 1158,2 | 0,796 |
| | **X** | **0,486** | +0,02 | 2049,5 | 1139,9 | 0,792 |
| **2026, fora da seleção (6 654 h)** | P | 0,649 | +5,87 | 2051,4 | 1078,0 | 0,813 |
| | B | 0,579 | +2,84 | 1918,4 | 1049,5 | 0,814 |
| | H | 0,540 | +1,53 | 1889,5 | 1038,2 | 0,821 |
| | S | 0,531 | +1,43 | 1942,0 | 1055,8 | 0,805 |
| | **X** | **0,484** | −0,25 | **1869,8** | **1032,8** | 0,811 |
| dev total (15 414 h) | P | 0,614 | +4,84 | 2106,9 | 1121,7 | 0,803 |
| | B | 0,559 | +2,45 | 1968,2 | 1082,6 | 0,804 |
| | H | 0,527 | +1,31 | 1996,8 | 1101,7 | 0,803 |
| | S | 0,486 | −0,05 | 2048,9 | 1114,0 | 0,800 |
| | **X** | **0,485** | −0,10 | 1973,9 | 1093,6 | 0,800 |

Dia (06 a 17 h-alvo) e resto em 2026, fora da seleção: de dia, X tem P(y ≤ q50) 0,535, viés +1,96 %, RMSE 1826,7 e CRPS 1006,0 (H 1878,4 e 1025,3; S 1921,1 e 1029,0; P 2150,3 e 1093,6); no resto, X tem 0,434, −1,52 %, RMSE 1911,9 e CRPS 1059,5 (H 1900,5 e 1051,1; S 1962,5 e 1082,5): a subprevisão da noite que a escala constante trazia não some, e a correção por célula só melhora o dia.

### Portão G (2026-01-01..2026-10-12, fora da seleção): ganho de X, IC 95 % de bloco móvel de 7 dias (positivo = X melhor)

| X contra | RMSE do q50 | CRPS completo | limite inferior > 0 nos dois? |
|---|---|---|---|
| `ne_bias_hl` (H) | +1,04 % [−1,30; +3,16] | +0,52 % [−1,57; +2,45] | **não** |
| `ne_bias` (B) | +2,53 % [−0,49; +5,40] | +1,59 % [−1,04; +4,46] | **não** |
| S (`ne_scale_const`), informativo | +3,71 % [+2,03; +5,16] | +2,18 % [+0,90; +3,23] | n/a |
| produção (P), informativo | +8,85 % [+5,28; +12,63] | +4,20 % [+1,26; +7,12] | n/a |

Os quatro pontos são positivos, mas **nenhum dos quatro limites inferiores exigidos é > 0** (−1,30, −1,57, −0,49 e −1,04): **G não vale**. Informativos (sem poder de veredito): dev total, X contra H RMSE +1,14 % [−1,20; +3,38], CRPS +0,73 % [−1,23; +2,75]; X contra B RMSE −0,29 % [−2,86; +2,11], CRPS −1,02 % [−3,37; +1,19]; 2025 (in-sample), X contra H RMSE +1,21 % [−2,33; +4,47], contra B −2,21 % [−5,94; +1,10].

Leitura (descritiva, não é veredito): (i) a combinação remove o viés (P(y ≤ q50) 0,484 em 2026, 0,485 no total) e é o melhor braço em RMSE e CRPS em 2026, mas a margem sobre `ne_bias_hl` (+1,0 % e +0,5 %) e sobre `ne_bias` (+2,5 % e +1,6 %) está dentro do ruído do bloco de 7 dias; (ii) sobre S ela ganha com IC > 0 (a correção por célula acrescenta à escala constante), e sobre a produção ganha +8,9 % de RMSE e +4,2 % de CRPS em 2026, com IC > 0 nos dois; (iii) no total do desenvolvimento ela empata com `ne_bias` (RMSE −0,3 %, CRPS −1,0 %), porque `ne_bias` é melhor em 2025; (iv) a cobertura fica em 0,79 a 0,81. O que isso autoriza: nada além de registrar a variante como candidata a sombra descritiva.

**Decisão do Tier 1 (2026-10-19, depois do portão, commit do resultado `85dbb21`):** `ne_scale_hl` é declarada em `config/shadow.toml` como sombra **descritiva** (`family = false`, `versus = "ne_bias_hl"`, `start = "2026-10-20"`), **fora da família de Holm (m = 11)**, para gerar evidência prospectiva; o placar a mostra como "descritiva, fora do Holm", com as métricas e sem p de promoção. Os itens 1 a 5 do critério de aceitação são lidos como descrição, como o pré-registro prevê para G que não vale, e nada promove. A H66 (`ne_scale_const`) não vira sombra: a `ne_scale_hl` a domina (X contra S: RMSE +3,71 % [+2,03; +5,16], CRPS +2,18 % [+0,90; +3,23]).

Como reproduzir: `PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ne_scale_hl.py --stage train` e `--stage describe` (a semente de S vem de `ne_scale_const.py --stage seed`); testes: `tests/experiments/test_ne_scale_hl.py`.
