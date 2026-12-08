# Escala constante por ajuste na eólica do NE, no lugar do máximo móvel de 365 dias (H66, sombra `ne_scale_const`)

## Pré-registro

Escrito em 2026-10-19 **antes** de qualquer código desta variante: nenhuma previsão, erro, viés, RMSE, CRPS ou cobertura de `ne_scale_const` (nenhum quantil, nem o q0.1 e o q0.9, que `wind_bias_drift.md` nunca mediu) foi calculado antes do congelamento do texto desta seção. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`). Este documento entra num commit **sozinho** (item 7 da política), antes do código.

### Origem da hipótese, e o que ela já viu

`docs/results/wind_bias_drift.md` (H63, diagnóstico de 2026-10-18, sem mudança de produção) achou a causa-raiz do viés crescente da mediana servida da eólica do NE: o modelo aprende `y / scale` e devolve `árvore(x / scale) × scale`, com `scale` = máximo móvel de 365 dias da geração ONS (`src/data/operational.py`, `SCALE_WINDOW`; `src/models/d1.py`, `_design`, `fit`, `predict`). A escala cresce (21,2 → 22,9 GW, +8 % no período de teste) enquanto a energia realizada por unidade de vento NWP não cresce (o corte absorve a expansão); na hora do teste a saída é multiplicada por uma escala em média 7,5 % acima da média das linhas de treino, e o refit mensal reaprende com a mesma normalização. Contrafactual do H63 (mesmo walk-forward mensal, só a mediana, só `scale` muda; 2025 em diante):

| `scale` | crescimento da escala | P(y ≤ q50) 2025 / 2026 | viés | RMSE |
|---|---|---|---|---|
| produção (máx. móvel 365 d) | ~+8 % | 0,585 / 0,649 | −4,6 % | 2113 MW |
| capacidade linear 30,3 → 32,3 GW | +6,6 % | 0,481 / 0,595 | −1,7 % | 2070 MW |
| **constante (= sem normalização)** | 0 | **0,449 / 0,529** | **+0,1 %** | **2054 MW (−2,8 %)** |

A relação é monotônica (quanto mais rápido cresce a escala, maior o viés) e só o braço sem crescimento zera o viés; a capacidade real, que cresce 6,6 %, ainda deixa −1,7 %. Esses números vieram **de todo o período de desenvolvimento, 2026 incluído**, de um modelo **só da mediana** e com **uma única constante congelada no primeiro ajuste** (`walk_median`, braço `scale_flat`); por isso a ideia **nasceu de dados já vistos** e o contrafactual não é evidência confirmatória. O H63 também listou o que a correção custa e não mediu: (1) em MW a árvore não passa do máximo de treino (~22 GW); (2) a noite passa a subprever (no braço constante, P(y ≤ q50) = 0,370 à noite contra 0,597 de dia, 06 a 17 h); (3) o efeito no q0.1 e no q0.9 e o conformal recalibrado; (4) uma só janela de 22 meses. Nenhum desses quatro foi medido com a receita abaixo antes deste registro.

### Hipótese

Treinar e servir o modelo da eólica do NE com uma **escala constante por ajuste** (fixada a partir do treino, igual para as linhas de treino e para toda previsão servida por aquele ajuste) remove o viés crescente da mediana pela causa e não pelo sintoma, e por isso tem **CRPS completo menor** que a produção, e também menor que as sombras incumbentes `ne_bias_hl` (H60) e `ne_bias`, com o RMSE do q50 melhor e a cobertura do intervalo de 80 % mantida em 0,80 ± 0,03.

### Série

Só `ne_eol` (eólica do NE, ONS, alvo D+1 00 a 23 h, emissão em D, observações até D−1 23:00 UTC−3, `data.operational.obs_cutoff`). A solar não entra (`techs = ["eol"]`): o diagnóstico é da eólica.

### A variante (fixada aqui; mudar qualquer item é outro nome de variante e outro registro)

1. **Modelo.** A receita de produção da eólica do NE, sem outra mudança: as mesmas features (`operational_d1.build_frames` e `forecast_daily.issue_frame`), os mesmos hiperparâmetros (`D1QuantileModel(features)` com `_PARAMS`, quantis 0,1, 0,5 e 0,9), treino expansivo desde `NWP_TRAIN_START` (2024-03-01) com os alvos observados até o `obs_cutoff` do primeiro dia do mês, refit mensal. Artefato próprio (`eol_scale_const`), como `ne_aifs` e `ne_points`; a produção não é tocada.
2. **A regra da constante.** A cada ajuste, `c_fit` = o `scale` de produção (máximo móvel de 365 dias da geração ONS, em MW, como `data.operational` o calcula) da **linha de treino de maior `issue_date`**, isto é, o `scale` que a produção usaria no último dia de emissão da janela de treino. Só usa informação até o corte do ajuste; não olha nenhuma linha posterior, nenhum erro e nenhum resultado de teste. Vale ~22,9 GW com os dados de hoje.
3. **Uso.** `scale ← c_fit` em **todas** as linhas de treino do ajuste, em **todas** as linhas servidas por aquele artefato (emissão, replay e placar) e na multiplicação da saída. As cinco features normalizadas (`SCALED_FEATURES`: `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`) são divididas por `c_fit`, o alvo é `y / c_fit`, a saída é `árvore × c_fit`, recortada em [0, capacidade]. `c_fit` fica gravado na meta do artefato e no log, junto do `scale` de produção do dia (para o placar poder mostrar a razão entre os dois). Um ajuste novo (refit mensal) tem um `c_fit` novo; dentro de um ajuste a constante não muda.
4. **Por que essa constante e não outra.** (a) `c_fit` mantém as features e o alvo na mesma ordem de grandeza da produção (0 a ~1), então nenhum hiperparâmetro do LightGBM muda de significado; (b) os quantis do LightGBM são equivariantes à escala do alvo e as árvores são invariantes à escala monótona das features, então **o valor da constante é irrelevante** (1,0 MW, 22,9 GW ou a capacidade fixa dariam as mesmas previsões, a menos de arredondamento): o que importa, e o que o H63 mostra, é que a escala **não cresça dentro do ajuste e entre o treino e a previsão**; (c) é a regra mais próxima do braço `scale_flat` do H63 que ainda é definida por ajuste (o braço do H63 congelou uma só constante no primeiro ajuste e nunca a atualizou); (d) usar a capacidade ANEEL como escala fixa foi descartada: cresce 6,6 % (ou 26 % no arquivo local) e o H63 mostra que isso deixa viés (−1,7 % e −7,4 %). A equivalência entre constantes é uma propriedade do modelo, **verificada por teste na fase de código**, não pressuposta como resultado.
5. **Sem correção de viés.** A variante **não** soma `recent_bias_correct` nem `hl_bias_correct`: ela testa a causa sozinha. Combinar escala constante com a correção por célula da H60 seria outra variante.
6. **Calibração e q50 entregue.** Como `ne_aifs`: o conformal de produção (`MondrianMedian`, janela, α e ACI de produção) sobre o histórico da própria variante, isto é, a **semente** (walk-forward mensal da receita acima, de `WARMUP_START` até o dia anterior à primeira emissão, quantis crus q0.1/q0.5/q0.9 fora da amostra) mais o log dela nos dias em que existe; `q10`/`q90` entregues vêm do conformal, `q50` = o q0.5 cru recortado, `raw_q10`/`raw_q90` os crus. Sem emissão (nada é gravado) se faltar NWP ou houver buraco, como a produção.
7. **Parâmetros escolhidos.** **Nenhum.** Não há β, janela, grade nem corte: a regra do item 2 é determinística. Logo a variante não tem janela de treino de seleção nem pontuações de seleção para o ledger (coluna "sel." = 0).

### Incumbentes e portão de entrada na família de Holm (política do ledger, item 6)

As sombras incumbentes equivalentes (mesmo objeto, a mediana da eólica do NE) são **`ne_bias_hl` (H60)** e **`ne_bias`**. A regra do item 6 diz que uma sombra nova só entra na família de Holm se vencer a incumbente **fora da seleção, com IC > 0**. Como esta variante não escolhe parâmetro algum, o recorte fora da seleção é o mesmo em que a H60 foi lida: dias de emissão **2026-01-01..2026-10-12** (6 654 horas na H60); 2025 é lido, mas só descreve. Honestidade sobre o recorte: a **ideia** (H63) já viu 2026; o recorte é "fora da seleção" no sentido de que nada foi ajustado nele, não no sentido de dados nunca vistos.

**Portão G** (necessário, nunca suficiente para promover). `scripts/experiments/ne_scale_const.py --stage describe` (a criar depois do commit deste registro; só caches locais, nenhuma chamada à Open-Meteo), nas horas de 2026-01-01..2026-10-12 em que os quatro braços têm realizado, quantis densos finitos e intervalo finito (**P** produção, **B** `ne_bias`, **H** `ne_bias_hl`, **S** `ne_scale_const`). G vale se, ao mesmo tempo, **contra H e contra B**:

1. o ganho do RMSE do q50 de S tem IC 95 % de bloco móvel de 7 dias com limite inferior > 0 (`models.d1.block_bootstrap_skill`);
2. o ganho do CRPS completo (grade de 99 níveis alinhada ao entregue, `dense_walk_forward`) tem IC 95 % de bloco móvel de 7 dias com limite inferior > 0 (mesmo bootstrap, aplicado ao CRPS diário; implementação a escrever e testar na fase de código).

Se G vale, a variante é declarada em `config/shadow.toml` com célula na família de promoção, que passa de **m = 11 para m = 12** (uma célula: `ne_scale_const` na série `ne_eol` contra a produção). Se G **não** vale, a variante **não entra no Holm** (m continua 11): vira sombra **descritiva** (ou não é emitida), com rótulo máximo "candidata a sombra", e nada abaixo na seção prospectiva produz veredito. O resultado de G é gravado na seção "Resultado" por commit **antes** da declaração na família e antes de qualquer leitura do placar; G é calculado só com dados de desenvolvimento, de modo que a pertença à família não depende de nenhum dia prospectivo.

### Avaliação descritiva (período de desenvolvimento, sem veredito)

Além de G, a mesma execução descreve, por ano (2025 e 2026) e por mês, os quatro braços: P(y ≤ q50 entregue), viés (q50 − y, % de y), RMSE do q50 (MW), CRPS completo (MW), cobertura do intervalo de 80 %, e as mesmas por faixa horária (06 a 17 h e o resto) e por terço do q0.5 cru de produção (cortes fixos 10439 e 15127 MW, já congelados na H60). Sem valor-p, sem Holm, sem rótulo de veredito: é um retrato.

### Comparação PRIMÁRIA (prospectiva, a única com poder de veredito)

Placar `scripts/shadow.py scoreboard` (`config/eval_protocol.toml` v3), dias de emissão **a partir do início declarado em `config/shadow.toml` (`start`), nunca antes de 2026-10-20**, gravados antes da primeira hora-alvo, 24 alvos publicados, dias em que as duas pontas têm emissão. Dias sem emissão da sombra (buraco de NWP, falha) não entram e **nunca são preenchidos**; replay e backfill reproduzem o log mas não acrescentam dias.

- **H66-P:** `ne_scale_const` contra a **produção**, série `ne_eol`. Métrica da família de promoção: **CRPS completo** (99 níveis, grade alinhada ao entregue). Teste: Diebold-Mariano com variância HAC e correção HLN sobre a diferença diária. **Holm** sobre a família inteira do placar na data da leitura (cada célula declarada; com as variantes declaradas hoje, m = 11, e **m = 12** com esta se G valer).
- **Fora do Holm, como condição adicional (só restringe, nunca soma pontos):** a comparação de S contra `ne_bias_hl` e contra `ne_bias` (diferença média de CRPS, e ganho do RMSE do q50 com IC 95 % de bloco de 7 dias), calculada na leitura. Não é declarada como célula `versus` (isso faria m = 13).

**Critério de aceitação** (mecânico, na leitura, n ≥ 90 dias de emissão), todos ao mesmo tempo:

1. H66-P: diferença média de CRPS < 0 e p Holm (m = 12) < 0,05;
2. contra `ne_bias_hl` **e** contra `ne_bias`: diferença média de CRPS < 0 e ganho do RMSE do q50 com IC 95 % de bloco de 7 dias que exclui 0 (positivo), nas duas;
3. contra a produção, ganho do RMSE do q50 positivo com IC 95 % de bloco de 7 dias que exclui 0;
4. cobertura do intervalo de 80 % em 0,80 ± 0,03;
5. P(y ≤ q50 entregue) em 0,50 ± 0,05 (a guarda de confiabilidade da mediana proposta no H63).

Rótulos: 1 a 5 → **candidata a promoção** (nada vira produção por este estudo; mudar a normalização do modelo servido é decisão do Tier 1 e exige o gate de produção). 1 vale e 2 não → **`ne_bias_hl` basta** (a causa-raiz não acrescenta à correção). CRPS significativamente pior que o da produção (diferença > 0, p Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Se G não valeu, não há célula no Holm: o máximo é "candidata a sombra", e os itens 1 a 5 são lidos como descrição. Enquanto n < 90, nada promove.

**Data mínima de leitura:** com a primeira emissão em 2026-10-20, o 90º dia de emissão é 2027-01-17; os alvos de D+1 saem do ONS com atraso, então a **primeira leitura é em 2027-01-19**, e a data desliza um dia a cada dia sem emissão válida (e para cada dia de atraso do `start`). Ler antes não dá veredito.

### Métricas secundárias (descrevem; fora da família de Holm; nenhuma decide)

RMSE e MAE do q50 (MW); viés (q50 − y, % de y); P(y ≤ q50) no total, de dia (06 a 17 h-alvo) e no resto, com o mesmo para RMSE e CRPS; pinball do q10 e do q90, largura média do intervalo e cobertura por trimestre; ΔCRPS contra a produção por mês e por terço do q0.5 cru (cortes 10439 e 15127 MW); os três riscos do H63 como números próprios: (1) **teto**: fração das horas com `y` acima do máximo de `y` do treino do ajuste e RMSE nessas horas, e fração das horas com o q0.9 cru no teto; (2) **noite**: P(y ≤ q50) e viés fora de 06 a 17 h; (3) **q10/q90**: cobertura e pinball; e a razão `c_fit` / `scale` de produção do dia. DM-HLN sobre a perda quadrática diária do q50, reportado sem ajuste.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito de promoção)

A sombra passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem emissão válida, com pelo menos 30 dias de janela (a variante não seria pontuável em tempo razoável);
2. **cobertura:** com pelo menos 60 dias de emissão, cobertura do intervalo de 80 % fora de 0,80 ± 0,06;
3. **acurácia:** com pelo menos 60 dias, skill de CRPS completo de S sobre a produção ≤ −3 % e limite superior do IC 95 % de bloco de 7 dias < 0 (pior com significância);
4. **viés trocado:** com pelo menos 60 dias, P(y ≤ q50 entregue) fora de [0,40; 0,60] (a noite subprevê e domina, ou o viés da produção não foi removido);
5. **suplantada ou quebrada:** a produção passa a usar escala constante (a sombra vira redundante), a receita do item 1 a 6 muda, ou o artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- **Qualquer métrica de 2025-01-01..2026-10-12**, inclusive os números do H63 (P 0,449 / 0,529, viés +0,1 %, RMSE −2,8 %), que são de um modelo só da mediana com uma constante congelada no primeiro ajuste, não da variante registrada aqui. A janela de desenvolvimento serve ao portão G e à descrição, e a nada além; **não dá veredito**.
- A semente (walk-forward da variante) e qualquer previsão de dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras intermediárias semanais (só servem às regras de abandono) e qualquer p-valor delas.
- Faixa horária, mês, terço de nível e qualquer outro recorte: descrevem, não decidem, e não são corrigidos por Holm.
- Ganho sobre a produção sem ganho sobre `ne_bias_hl` e `ne_bias` (rótulo "basta", não "candidata").
- Qualquer variante derivada depois de ver resultado: outra regra de constante, escala por tipo de hora, outra janela de treino ou outros hiperparâmetros, ou a soma com a correção de viés. É outro nome e outro registro.

### Produção intacta

A variante só lê o que a emissão já tem (o snapshot de entradas, a geração do ONS, a capacidade) e grava em `data/forecasts/shadow/ne_scale_const/D+1_<D>.parquet`, write-once, com o `issued_at`, o `model_sha256` e o snapshot da produção. Nada de `src/`, de `scripts/forecast_daily.py` (além do registro da sombra) ou do artefato de produção muda; testes provam o bit a bit da produção com e sem a sombra e o replay exato do log.

### Fora do escopo

Mudar a normalização do modelo servido; escolher entre constantes por qualquer critério de acurácia; combinar com `ne_bias_hl`; aplicar à solar ou às usinas; mudar `config/eval_protocol.toml`; recalibrar o conformal de produção. Se o desenho falhar, **não se reajusta**: vira outro nome e outro registro.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/ne_scale_const.py --stage seed
PYTHONPATH=src:scripts python scripts/experiments/ne_scale_const.py --stage describe
PYTHONPATH=src:scripts python scripts/train_shadow.py --variant ne_scale_const
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

**Portão G: NÃO VALE** (2026-10-19, desenvolvimento, sem poder de veredito). Por política (item 6 do ledger) `ne_scale_const` **não entra na família de Holm** (m continua 11) e fica como candidata a sombra **descritiva**. Nada da seção "Pré-registro" foi alterado.

Ordem dos fatos (UTC, 2026-10-19):

| passo | quando | o quê |
|---|---|---|
| pré-registro | 2026-10-19 12:29:48 UTC | texto da seção "Pré-registro" congelado antes de qualquer código ou métrica da variante; sha256 `26dc804eb652e27e5768986ea0a8ba38372de310d47ef7c0555c9ac1ea5357f1` (de "## Pré-registro" até antes de "## Resultado", sem as quebras de linha finais) |
| commit do pré-registro | depois | `48e7e26`, sozinho, só o texto (item 7 da política); o sha256 acima confere nesse commit |
| código | depois do commit | `scripts/experiments/ne_scale_const.py` e `tests/experiments/test_ne_scale_const.py` (invariância a `c`, `c_fit` sem vazamento, sha256 do pré-registro, IC de bloco do CRPS, regra do portão), escritos com os testes primeiro |
| semente | depois do código | `--stage seed`: walk-forward mensal de q0.1/q0.5/q0.9 com `c_fit` por mês, 17 622 linhas, 738 dias de emissão (as mesmas linhas da produção), uma passada, 1 min de relógio |
| descrição e portão | depois da semente | `--stage describe`: uma passada, só caches locais; nenhum parâmetro foi ajustado, nenhuma regra mudou |

Reproduzir o sha256: `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/ne_scale_const.md | perl -0pe 's/\s+\z//' | shasum -a 256`.

### Avaliação descritiva (período de desenvolvimento, 15 414 horas, 646 dias de emissão de 2025-01-01 a 2026-10-12, as mesmas linhas nos quatro braços)

P = produção, B = `ne_bias`, H = `ne_bias_hl`, S = `ne_scale_const`. P(y ≤ q50) ideal 0,5; viés = Σ(q50 − y) / Σy em %; RMSE do q50 e CRPS completo (grade de 99 níveis alinhada ao entregue) em MW; cob. = cobertura do intervalo de 80 % entregue. Os braços P, B e H reproduzem exatamente a tabela do `ne_bias_hl.md`. Só a linha **2026** é fora da seleção.

| período | braço | P(y ≤ q50) | viés % | RMSE | CRPS | cob. |
|---|---|---|---|---|---|---|
| 2025 (8 760 h) | P | 0,587 | +4,10 | 2148,1 | 1154,9 | 0,795 |
| | B | 0,543 | +2,16 | 2005,2 | 1107,7 | 0,797 |
| | H | 0,517 | +1,15 | 2074,6 | 1149,9 | 0,790 |
| | **S** | **0,451** | −1,12 | 2126,6 | 1158,2 | 0,796 |
| **2026, fora da seleção (6 654 h)** | P | 0,649 | +5,87 | 2051,4 | 1078,0 | 0,813 |
| | B | 0,579 | +2,84 | 1918,4 | 1049,5 | 0,814 |
| | H | 0,540 | +1,53 | 1889,5 | 1038,2 | 0,821 |
| | **S** | **0,531** | +1,43 | 1942,0 | 1055,8 | 0,805 |
| dev total (15 414 h) | P | 0,614 | +4,84 | 2106,9 | 1121,7 | 0,803 |
| | B | 0,559 | +2,45 | 1968,2 | 1082,6 | 0,804 |
| | H | 0,527 | +1,31 | 1996,8 | 1101,7 | 0,803 |
| | **S** | **0,486** | −0,05 | 2048,9 | 1114,0 | 0,800 |

Em 2026 fora da seleção, S contra P: RMSE −5,33 %, CRPS −2,06 %; contra B: RMSE +1,23 %, CRPS +0,60 %; contra H: RMSE +2,78 %, CRPS +1,69 % (negativo = S melhor). Dia (06 a 17 h-alvo) e resto, 2026 fora da seleção: de dia, P(y ≤ q50) de S = 0,625 (P 0,711, H 0,578), viés +6,4 % e RMSE 1921 (P 2150, H 1878); no resto, P(y ≤ q50) de S = 0,437 (P 0,587, H 0,502), viés −1,4 % e RMSE 1963 (P 1948, H 1901). O H63 previu a subprevisão da noite e ela aparece, mas menor que a prevista (0,437 em 2026 contra 0,370 em 2025 em diante no braço só da mediana do H63; períodos diferentes).

### Portão G (2026-01-01..2026-10-12, fora da seleção): ganho de S, IC 95 % de bloco móvel de 7 dias (positivo = S melhor)

| S contra | RMSE do q50 | CRPS completo | limite inferior > 0 nos dois? |
|---|---|---|---|
| `ne_bias_hl` (H) | −2,78 % [−5,73; +0,06] | −1,69 % [−4,31; +0,69] | **não** |
| `ne_bias` (B) | −1,23 % [−4,71; +2,42] | −0,60 % [−3,69; +2,79] | **não** |
| produção (P), informativo | +5,33 % [+1,87; +8,58] | +2,06 % [−1,07; +5,02] | n/a |

Nenhum dos quatro limites inferiores exigidos é positivo (pontos negativos nos quatro): **G não vale**. Informativos (dev total, sem poder de veredito): S contra H RMSE −2,61 % [−5,02; +0,04], CRPS −1,12 % [−3,09; +1,11]; S contra B RMSE −4,10 % [−6,75; −1,41], CRPS −2,91 % [−5,16; −0,56]; S contra P RMSE +2,75 % [−0,07; +5,72], CRPS +0,69 % [−1,74; +3,21]. Em 2025, S contra H RMSE −2,51 % [−6,64; +1,32], CRPS −0,72 % [−4,17; +2,59]; contra B RMSE −6,05 % [−10,06; −2,48], CRPS −4,56 % [−8,15; −1,42].

Leitura (descritiva, não é veredito): (i) a escala constante sozinha tira o viés (P(y ≤ q50) 0,531 em 2026, 0,486 no total; viés +1,4 % e −0,05 %) e melhora a produção em RMSE (−5,3 % em 2026, IC > 0), mas não em CRPS (IC inclui 0); (ii) ela perde para as duas correções de viés em 2026, por pouco contra B e H, com IC que inclui 0 em todos os casos; (iii) a cobertura fica em 0,80 a 0,81; (iv) a subprevisão da noite e o excesso de dia aparecem como no H63. O que isso autoriza: nada além de registrar a variante como candidata a sombra descritiva. `c_fit` mensal: 21 041 (2024-10) a 22 912 (2025-10 a 2026-09) e 22 641 (2026-10).

**Consequências (decisão do Tier 1 pendente):** não declarar `ne_scale_const` na família de promoção; `config/shadow.toml`, `scripts/shadow.py` e `scripts/train_shadow.py` não foram tocados. Comparações prospectivas só seriam descrição. Combinar a escala constante com a correção por célula é outra hipótese e outro registro (fora do escopo, ver "Fora do escopo").

Como reproduzir: `PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ne_scale_const.py --stage seed` e `--stage describe`; testes: `tests/experiments/test_ne_scale_const.py`.
