# Carga programada e carga líquida de D+1 na eólica do NE (H102)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez: leitura de código e de documentos (`scripts/experiments/ne_wind_points_plan.py` e `ne_wind_union.py`, H100 e H97: `points_frame`, `align`, `match`, `standard`, `deliver`; `scripts/archive_ons_load.py`; `scripts/experiments/ne_bottom_up.py`, `allow_only`; `scripts/experiments/sol_twostage.py`, `placebo_days`; `scripts/experiments/ons_compare_ne.py`, `to_hourly`, `fetch_dessem`; os documentos `ne_wind_points_plan.md`, `curtailment_signals_research.md` e `external_benchmark.md`) e quatro sondas de **disponibilidade** do dado, nenhuma ligada ao alvo:

- **A API** `apicarga.ons.org.br/prd/cargaprogramada` (2026-10-24, ~16:45 BRT): pedindo 2026-10-25..26, `NE`, `SECO`, `S` e `N` devolvem 48 meias horas de 2026-10-25 e nada de 2026-10-26; `SIN` devolve lista vazia. `NE` de 2021-01 vem vazio, de 2022-01 em diante vem completo; um pedido de 2024-03-01..2024-12-31 voltou cortado em 288 dias (13 824 linhas), então o histórico é baixado em pedidos de no máximo 243 dias.
- **O arquivo diário** (`scripts/archive_ons_load.py`, desde 2026-10-22) **não existe no git**: `.gitignore` exclui `*.parquet`, o passo `git_add_existing.sh` registra "nada em 'data/ons_load_programmed', ignorado" e o runner limpa a árvore a cada job. Só sobrou uma coleta, copiada do runner `runner-1` para `data/raw/ons_load/pit/runner-1/` do checkout principal: coleta de 2026-10-24, `fetched_at` 2026-10-24T18:50:34Z (15:50 BRT), alvos 2026-10-24 e 2026-10-25, as quatro áreas (arquivo do alvo 2026-10-24 com sha256 `74e4dbcd…daa40`, do alvo 2026-10-25 com sha256 `43bc4331…1f025334`). Os logs das execuções do arquivo (13:25 a 13:28 BRT de 2026-10-22, 23 e 24) mostram D+1 completo nos três dias.
- **O balanço DESSEM** (`balanco_dessem_detalhe`, já em `data/raw/ons_programacao/dessem/`, 2025-05-23..2026-10-19): em 2026-10-10, o `val_demanda` do NE difere da API em no máximo 4,3 MW por meia hora (média −0,66 MW); a listagem do bucket S3 do ONS dá `LastModified` dos arquivos de 2026-10 entre ~13:50 e ~17:00 BRT do dia anterior ao alvo.

Nenhum modelo com as colunas de carga foi ajustado, e nenhum número de nenhum braço abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H102a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese

- **H100** (`ne_wind_points_plan.md`) e **H97**: nas horas **com corte**, a melhor combinação tem NMAE de 4,33 % da capacidade contra 3,24 % do `val_programado` do ONS; sem corte, empata (4,14 % contra 4,40 %). A distância que sobra está no corte.
- **O mecanismo** (`curtailment_signals_research.md`, item 2 do ranking): o corte ENE é decidido pelo ONS em carga leve com excesso de renováveis, rateado no país inteiro. A carga programada de D+1 sai antes das 10:00 de D (09:54 em 2026-10-22), antes da emissão das 13:00. A carga líquida (carga menos a nossa eólica e solar do NE previstas) mede o excesso que o ONS terá de cortar.

### Hipótese

**H102:** somar à receita A (produção + os 9 índices regionais da H50, a sombra `ne_points`) cinco colunas fixas da carga programada do ONS para D+1 e da carga líquida derivada dela (AL contra A) reduz o CRPS completo da D+1 da eólica do NE, e o ganho vem da carga do próprio dia-alvo (placebo ALp).

### Série

`ne_eol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3.

### Dados

- **Carga programada:** a API `cargaprogramada` (aberta, sem token, sem versões), áreas `NE`, `SECO`, `S` e `N`; o SIN é a soma das quatro (a API não aceita `SIN`). Baixada por `scripts/experiments/ne_net_load.py --stage fetch` em pedidos de no máximo 243 dias por área, cobrindo 2024-03-01..2026-10-25, gravada como as respostas cruas em `data/raw/ons_load/api/` do checkout principal (fora do git), com sha256 e hora de cada resposta num manifesto; o sha256 de cada arquivo vai para a seção "Resultado". Cada dia pedido tem de vir com 48 meias horas por área, senão o estágio para (sem preenchimento).
- **Hora:** a API rotula o **fim** da meia hora (o primeiro valor de D é D 00:30 BRT). A hora h de D+1 (a convenção do projeto, início da hora, `ons_compare_ne.to_hourly`) é a média das duas meias horas com rótulos h:30 e h+1:00; faltando uma, a hora fica NaN.
- **Corte de disponibilidade (as-of):** a carga do dia-alvo T conta como disponível a partir de T−1 às **10:00 BRT** (a regra é a observação de 09:54 de 2026-10-22, não uma medição do histórico). Na emissão de D, o código usa **só** a carga do dia-alvo D+1 com disponibilidade ≤ D 13:00; nada de D+2 em diante, nada publicado depois das 13:00.
- **As nossas q50:** o `q0.5` cru do walk-forward de produção, caches `operational_d1_preds_eol_b_mnwp.parquet` e `operational_d1_preds_sol_b_mnwp.parquet`, na linha (dia de emissão D, hora h), isto é, a previsão da produção feita na emissão de D para a hora h de D+1. Nunca o realizado. É o q50 **cru** do LightGBM, antes do conformal e do recorte (o entregue difere pouco; a escolha segue o pedido de usar os caches). Os caches começam nas emissões de 2024-10-01: nas linhas de treino de 2024-03..2024-09 as colunas líquidas ficam NaN (o LightGBM trata NaN como ausente); falta de linha no cache também deixa NaN.
- **Quadro dos pontos e treino:** o da H50 e da H100 (`ne_wind_union.points_frame`), `operational_d1.walk_forward` com refit mensal desde `NWP_TRAIN_START`, `mondrian_median_aci`, recorte em [0, capacidade SIGA do dia de emissão] (`ne_ifs_ens.deliver`).
- **Sem rede no estudo:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network` nos estágios `parity` e `describe`. O estágio `fetch` só resolve `apicarga.ons.org.br`, `dados.ons.org.br` e `ons-aws-prod-opendata.s3.amazonaws.com` (a forma de `ne_bottom_up.allow_only`); o Open-Meteo e qualquer outro host são recusados.

### As cinco colunas (fixas, nesta ordem, depois das de A)

1. `load_ne`: carga programada do NE na hora h de D+1 (MWmed).
2. `load_sin`: `NE + SECO + S + N` na hora h de D+1 (NaN se faltar uma área).
3. `net_ne`: `load_ne − q50_eol − q50_sol`, as nossas q50 do NE da emissão de D para a hora h.
4. `net_ne_min`: o mínimo de `net_ne` nas horas de D+1 com valor (o mesmo nas 24 linhas do dia; NaN se nenhuma hora tiver).
5. `net_sin`: `load_sin − q50_eol − q50_sol` (a carga do SIN menos as renováveis previstas do NE; as dos outros subsistemas não são previstas aqui).

Parâmetros livres escolhidos com dados neste estudo: **0**.

### Braços

- **A** = P + os 9 índices, no quadro dos pontos; reproduz o braço A gravado pela H50 (`operational_d1_preds_points_A.parquet`) bit a bit (q0.1, q0.5, q0.9), senão o estudo para.
- **AL** = A + as 5 colunas (o braço da H102).
- **ALp** (placebo, regra da H90) = AL com a **carga** de um dia de emissão doador do mesmo mês-calendário (`sol_twostage.placebo_days` sobre `load_ne` e `load_sin`, semente 0, as 24 horas de um dia juntas), no treino e na previsão; `net_ne`, `net_ne_min` e `net_sin` são recalculadas com a carga do doador e as **nossas q50 do próprio dia**. Assim AL contra ALp isola a informação do ONS, e ALp contra A mede o que vem só de empilhar as nossas q50 (descritivo).

### H102a: retrospectiva (desenvolvimento, sem veredito)

#### Paridade e hora de publicação, medidas antes de qualquer número do portão

`--stage parity` grava, antes de `--stage describe` e num commit próprio, uma subseção da seção "Resultado" com:

1. **Arquivo diário contra a API:** a única coleta que existe (runner-1, 2026-10-24 15:50 BRT, alvos 2026-10-24 e 2026-10-25, quatro áreas) contra a resposta da API baixada pelo `fetch`: meias horas diferentes e |Δ| máximo em MW, por área e alvo.
2. **Balanço DESSEM contra a API (dias em que os dois existem):** `val_demanda` por subsistema do `balanco_dessem_detalhe` (`SE` ↔ `SECO`), os arquivos de `data/raw/ons_programacao/dessem/` mais os de 2026-10-20..2026-10-25 baixados pelo `fetch` para `data/raw/ons_load/dessem/`, contra a API por meia hora: por dia, |Δ| máximo e médio em MW e em % da carga média do dia; a distribuição (mediana, p95, máximo) e o número de dias com |Δ| máximo > 1 % da carga. O DESSEM é uma cópia **datada** (o `LastModified` do S3 é a última gravação); se a API tivesse sido revisada depois da publicação do DESSEM, apareceria aqui.
3. **Hora de publicação:** a distribuição do `LastModified` do S3 de cada `BALANCO_DESSEM_DETALHE_<alvo>.csv` em horas antes do início do dia-alvo, e quantos foram gravados depois das 13:00 de D e depois do início do alvo; na hora do `fetch`, se D+1 está completo e D+2 vazio na API; e as observações já feitas (09:54 de 2026-10-22; D+1 completo às ~13:25 em 2026-10-22, 23 e 24).

Leitura, declarada antes: a paridade **não** entra no portão; ela qualifica o resultado. A cópia ponto a ponto às 13:00 não existe, e a paridade com o DESSEM cobre só revisões **depois** da publicação do DESSEM (~16:30 BRT de D), não as que houvesse entre 09:54 e 13:00. Qualquer ganho de AL sobre A depende de a carga das 10:00 de D ser a do histórico.

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**. Linhas pontuadas: as que **todos** os braços entregam, com realizado, q50, intervalo e grade densa finitos (`ne_wind_union.align`).

- **Primária (m = 1):** ganho de CRPS completo de AL contra A, IC de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0), 95 %.
- **Secundárias:** AL contra ALp (IC 95 %); RMSE do q50 de AL contra A (`models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** ALp contra A; AL contra A por tercil de `net_ne_min` (tercis sobre as horas pontuadas com valor; sem valor num grupo à parte); a importância das 5 colunas no último ajuste de AL.
- **Métricas padrão contra o ONS (descritivas, a pergunta que motiva):** NMAE e NRMSE do q50 de A, AL e ALp e do `val_programado` em % da capacidade SIGA da data-alvo, em todas as horas e por estado de corte (com corte: corte do NE > 1 % da capacidade), com IC 95 % das diferenças AL − A, AL − ONS e A − ONS, pelas funções de `standard_metrics.py` (`ne_ons`, `siga_capacity`, `cut_state`, `score`). O `val_programado` sai ~7 h depois da emissão das 13:00, com informação que a emissão não tem.

#### Portão G102 (célula única; vira candidata a sombra?)

Calculado por `scripts/experiments/ne_net_load.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. AL contra A: ganho de CRPS completo com limite inferior do IC 95 % > 0;
2. AL contra ALp: limite inferior do IC 95 % > 0;
3. item 6: ganho pontual de AL contra A ≥ 0 em 2026-01-01..2026-10-12;
4. ganho pontual do RMSE do q50 de AL contra A ≥ 0;
5. cobertura entregue de AL em 0,80 ± 0,02 e PIT de AL ≤ PIT de A + 0,01;
6. igualdade: A reproduz a gravação da H50 (acima).

Leitura: vale → candidata `ne_net_load` (AL); não vale → descritiva. Nada é declarado por este estudo; o resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração. Com a carga, nenhuma sombra antes de o arquivo diário existir de fato (hoje ele não é guardado) e de ≥ 30 dias de paridade entre ele e a API.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_net_load.py`:

1. **Envenenamento do futuro, tolerância zero.** Corromper o realizado e o NWP depois do corte de produção do primeiro dia D de um mês, a carga dos dias-alvo ≥ D+2 e as q50 das emissões > D deixa as 5 colunas e os quantis de AL (brutos, intervalo e grade densa) de todos os dias de emissão até D **idênticos**; corromper a carga de D+1 os muda.
2. **Controle vermelho permanente.** Uma versão que lê a carga de D+2 como se fosse a de D+1 é apanhada pelo teste 1.
3. **Corte das 13:00.** Uma carga de D+1 com disponibilidade depois de D 13:00 não entra: as 5 colunas da emissão de D ficam NaN.
4. **Hora e colunas à mão.** A média das meias horas com rótulos h:30 e h+1:00, a soma do SIN, `net_ne`, `net_ne_min` e `net_sin` batem com valores calculados à mão; uma meia hora faltante deixa a hora NaN.
5. **Placebo.** ALp move só a carga, dias inteiros dentro do mês; as colunas líquidas são recalculadas com as q50 do próprio dia; o resto do quadro fica idêntico.
6. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** A é `operational_d1.walk_forward` bit a bit; rodar o estudo não altera o quadro, a carga nem as q50.
7. **Rede.** `parity` e `describe` recusam qualquer conexão; `fetch` recusa qualquer host fora dos três do ONS.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_points`** (o braço A). AL só entraria na família de promoção se o portão valesse **e** AL vencesse A no recorte 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G102; os descritivos (ALp contra A, os tercis, a importância, as métricas contra o ONS); qualquer variante derivada depois de ver o resultado (outras colunas, outra hora de corte, a carga verificada, o DESSEM como fonte, o entregue no lugar do cru, outra receita de base, a solar, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, o arquivo diário, a emissão ou o site. Não declara sombra. Não acessa a rede fora do estágio `fetch` e dos três hosts do ONS. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_net_load.py --stage fetch
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_net_load.py --stage parity
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_net_load.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_net_load.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se AL vira candidata a sombra (portão G102), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_net_load.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número; a paridade abaixo foi gravada por commit antes do portão.

### Paridade e hora de publicação (medidas antes de qualquer número do portão)

Gerado por `--stage parity` (sem rede) a partir do que `--stage fetch` baixou (só hosts do ONS).

**1. Arquivo diário contra a API.** A única coleta que existe (o arquivo diário não é guardado; ver o pré-registro), contra a API baixada pelo `fetch`:

| arquivo | coletado (UTC) | alvo | área | meias horas | diferentes | \|Δ\| máx. (MW) |
|---|---|---|---|---|---|---|
| `runner-1/2026-10-24/2026-10-24.parquet` | 2026-10-24T18:50:34+00:00 | 2026-10-24 | N | 48 | 0 | 0.000 |
| `runner-1/2026-10-24/2026-10-24.parquet` | 2026-10-24T18:50:34+00:00 | 2026-10-24 | NE | 48 | 0 | 0.000 |
| `runner-1/2026-10-24/2026-10-24.parquet` | 2026-10-24T18:50:34+00:00 | 2026-10-24 | S | 48 | 0 | 0.000 |
| `runner-1/2026-10-24/2026-10-24.parquet` | 2026-10-24T18:50:34+00:00 | 2026-10-24 | SECO | 48 | 0 | 0.000 |
| `runner-1/2026-10-25/2026-10-24.parquet` | 2026-10-24T18:50:34+00:00 | 2026-10-25 | N | 48 | 0 | 0.000 |
| `runner-1/2026-10-25/2026-10-24.parquet` | 2026-10-24T18:50:34+00:00 | 2026-10-25 | NE | 48 | 0 | 0.000 |
| `runner-1/2026-10-25/2026-10-24.parquet` | 2026-10-24T18:50:34+00:00 | 2026-10-25 | S | 48 | 0 | 0.000 |
| `runner-1/2026-10-25/2026-10-24.parquet` | 2026-10-24T18:50:34+00:00 | 2026-10-25 | SECO | 48 | 0 | 0.000 |

**2. Balanço DESSEM contra a API.** `val_demanda` de 515 arquivos (dias 2025-05-23..2026-10-25) contra a API, por meia hora; por dia, o |Δ| máximo em MW e em % da carga média do dia:

| dias | área | dias (completos) | \|Δ\| máx. mediana (MW) | p95 (MW) | máx. (MW) | \|Δ\| médio mediana (MW) | máx. em % mediana | p95 | máx. | dias > 1 % | pior dia |
|---|---|---|---|---|---|---|---|---|---|---|---|
| todos | NE | 515 (481) | 2.81 | 4.46 | 51.71 | 0.99 | 0.020 % | 0.033 % | 0.348 % | 0 | 2025-11-28 |
| todos | SECO | 515 (481) | 39.00 | 77.48 | 147.45 | 18.50 | 0.087 % | 0.187 % | 0.363 % | 0 | 2025-09-21 |
| todos | S | 515 (481) | 2.05 | 2.71 | 27.75 | 0.72 | 0.015 % | 0.021 % | 0.249 % | 0 | 2025-07-13 |
| todos | N | 514 (481) | 2.82 | 4.18 | 5.66 | 1.04 | 0.033 % | 0.051 % | 0.072 % | 0 | 2026-02-01 |
| não regravados | NE | 440 (406) | 2.84 | 4.47 | 5.36 | 0.99 | 0.021 % | 0.033 % | 0.040 % | 0 | 2026-07-06 |
| não regravados | SECO | 440 (406) | 39.00 | 80.22 | 136.42 | 18.47 | 0.088 % | 0.190 % | 0.282 % | 0 | 2025-09-22 |
| não regravados | S | 440 (406) | 2.04 | 2.71 | 27.75 | 0.72 | 0.015 % | 0.020 % | 0.249 % | 0 | 2025-07-13 |
| não regravados | N | 439 (406) | 2.85 | 4.20 | 4.92 | 1.05 | 0.033 % | 0.052 % | 0.064 % | 0 | 2025-07-13 |

"Não regravados": só os dias-alvo cujo `BALANCO_DESSEM_DETALHE_<alvo>.csv` tem `LastModified` antes do início do dia-alvo (a cópia datada de D); "dias (completos)": dias com alguma meia hora nos dois lados (com as 48).

**3. Hora de publicação.** DESSEM no S3 (515 arquivos, alvos 2025-05-23..2026-10-25): `LastModified` em mediana 8.8 h antes do início do dia-alvo (~15:12 BRT de D), p5 -254.8 h, mínimo -3783.8 h, máximo 12.1 h; gravados depois das 13:00 de D: 473; depois do início do alvo: 75. API na hora do `fetch` (2026-10-24T20:03:25+00:00, hoje 2026-10-24 BRT): D+1 com 48 meias horas, D+2 com 0. Observações anteriores: D+1 completo às 09:54 de 2026-10-22 (`curtailment_signals_research.md`) e às ~13:25 de 2026-10-22, 23 e 24 (logs do arquivo).

Dias que a API devolveu sem as 48 meias horas (gravados, nunca preenchidos; as horas sem as duas meias horas ficam NaN): NE: 2024-03-31 (0), 2025-03-08 (0); SECO: 2024-03-31 (0); N: 2025-08-09 (0).

sha256 dos arquivos lidos (em `data/raw/ons_load/` do checkout principal, fora do git):

| arquivo | sha256 |
|---|---|
| `api/NE_2024-03-01_2024-10-29.json` | `b755584f3c279d0aa317fd2c67bcdd95e227d2ee0e1adbf5031b78d283aba02a` |
| `api/NE_2024-10-30_2025-06-29.json` | `e9bcb6ef11414f6bebc26c54805e4973708c07c49682077683f3d4c13cd922d2` |
| `api/NE_2025-06-30_2026-02-27.json` | `27c007033ffe31761cd7134f552691c501c2e121afd4097b714484c84ec36e00` |
| `api/NE_2026-02-28_2026-10-25.json` | `bc3958d73a981943b09800961d95a7e4450776005b73cba08441ad4aac9ec937` |
| `api/N_2024-03-01_2024-10-29.json` | `3817f34275d85d5fb11ebf0d44961f7c01828d63780b2c9e379039a08e56a210` |
| `api/N_2024-10-30_2025-06-29.json` | `49e0ba49e6a5d4ac3440113e3093fd4262837e315d453f0c2467528ea16513cf` |
| `api/N_2025-06-30_2026-02-27.json` | `75d36e18d43ad3f7973ed2b5ae5126cb6a2f2c55ae1ab398f2b1be491ce98e38` |
| `api/N_2026-02-28_2026-10-25.json` | `f6a5a99a0f5c74374422c630047954ae46d61540f91131333851f901c54b87c9` |
| `api/SECO_2024-03-01_2024-10-29.json` | `58291b03d326db1d6aeab40a3b777bb5d8c5c912e97c4346df0990a0d89a45a3` |
| `api/SECO_2024-10-30_2025-06-29.json` | `4f641fb847638e1fb327a34ee8004712f27559601887c78c078baa8687f2ca9c` |
| `api/SECO_2025-06-30_2026-02-27.json` | `a5fea0ea93ec92eb8b348045125cbd0c92cd015fcaac942e12d0ed23c4d3de8a` |
| `api/SECO_2026-02-28_2026-10-25.json` | `1a190391ab6058e096478332c00f4ae540e338de284fa356e964557b95873627` |
| `api/S_2024-03-01_2024-10-29.json` | `10b515b9d25e5d0997fbeba991844f5aeefda990b7193450b7660e3d086c10fa` |
| `api/S_2024-10-30_2025-06-29.json` | `79981bb42ea891d5d01672a9eb6369fb480993af0a14ac76f2ece6f1b9fb56cd` |
| `api/S_2025-06-30_2026-02-27.json` | `98088bc3c1c4011af801d248424eacf97b347028cc86a01e3a9aa2056ae037d5` |
| `api/S_2026-02-28_2026-10-25.json` | `ad1f46bef05d5a2b585de2432b6d5de73fbde86d6105e3cf75bed6163ce6a43e` |
| `dessem/2026_10_20.csv` | `c73f56857146de77471dbd2d3ce16ce3cdbdd88204ee3ab7c76a65a19d99d9be` |
| `dessem/2026_10_21.csv` | `12da4adc6c76f40dbc566b186b2dc994e64a27662566538c673a68da6d70f368` |
| `dessem/2026_10_22.csv` | `5960d53ac3b20131ba0bea09916748bb1afcff2f9871a382bbf0c4188ae1277e` |
| `dessem/2026_10_23.csv` | `6045265bf9a3eb066ea3ef0563a3e4b89af2c6c7949695867458f88df67624f6` |
| `dessem/2026_10_24.csv` | `8d0550f47149fb1ed5d504d81f294105085bdf4a1afba0368b7cf6836234f3cc` |
| `dessem/2026_10_25.csv` | `bc155169eefd2708a5cb1a7d5c49b5c1da1f283c7949d017f29e21e3d647d85a` |
| `s3_dessem_2025.xml` | `e591b2598bb5298da4be3f6dbad5d7bd1f3e05a77b1d23bf8cdf1865add67a2f` |
| `s3_dessem_2026.xml` | `45b52473d8bf12d57210f1da55ed59ccb54683d7f678697d14925529724dbfd5` |
| `pit/runner-1/2026-10-24/2026-10-24.parquet` | `74e4dbcda95abb4983d4d1ba7b193dc3e8630ab66d034ef56affe58e459daa40` |
| `pit/runner-1/2026-10-25/2026-10-24.parquet` | `43bc43312ea8eca69e04fb7de47077f7c599eba14195eeea67e8a9df1f025334` |

### Insumos e verificações

- O quadro dos pontos da H50 (22631 linhas, 289 descartadas por lacuna de NWP), o realizado até 2026-10-12 23:00:00-03:00, a carga programada da API (185856 meias horas, 2024-03-01 00:30:00..2026-10-26 00:00:00 BRT), as q50 cruas dos caches de produção, a capacidade SIGA e o calibrador de produção. Load médio de 1 / 5 / 15 min no início e no fim: [7.81, 6.44, 5.4] / [7.64, 7.03, 5.8].
- **Igualdade:** A contra `operational_d1_preds_points_A.parquet` 17622 linhas, 0 faltantes, |Δ| máx. 0.00e+00 → reproduz.
- Horas pontuadas: 15414 em 646 dias (2025-01-01..2026-10-11), as mesmas nos três braços (linhas brutas: {'A': 17622, 'AL': 17622, 'ALp': 17622}). Fração NaN das colunas na janela: `load_ne` 0.16 %, `load_sin` 0.31 %, `net_ne` 0.16 %, `net_ne_min` 0.16 %, `net_sin` 0.31 %.

### Braços

| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|
| A | 994.4 | 1918.0 | 0.799 | 4376 | 0.623 | 0.0408 |
| AL | 973.3 | 1849.1 | 0.798 | 4295 | 0.618 | 0.0418 |
| ALp | 979.2 | 1854.7 | 0.798 | 4370 | 0.612 | 0.0347 |

| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| AL vs A | +2.12 % [+1.06; +3.04] | +3.59 % [+2.35; +4.77] | +2.95 % [+1.68; +4.02] | +0.93 % [-1.03; +2.60] |
| AL vs ALp | +0.60 % [-0.42; +1.46] | +0.30 % [-0.90; +1.48] | +1.70 % [+0.49; +2.53] | -1.00 % [-2.60; +0.68] |
| ALp vs A | +1.53 % [+0.67; +2.40] | +3.30 % [+2.26; +4.40] | +1.27 % [+0.29; +2.25] | +1.90 % [+0.17; +3.34] |

### Portão G102

1 AL contra A com IC 95 % > 0 vale; 2 AL contra ALp com IC 95 % > 0 **não vale**; 3 contra A ≥ 0 em 2026 vale; 4 RMSE do q50 contra A ≥ 0 vale; 5 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01 vale; 6 igualdade de A vale.

**Resultado de G102:** **não vale** → descritiva. Nada é declarado por este estudo; com a carga, nenhuma sombra antes de o arquivo diário existir de fato e de ≥ 30 dias de paridade com a API.

<!-- G102 {"family": false, "holds": false, "items": {"1_vs_A": true, "2_placebo": false, "3_item6": true, "4_rmse": true, "5_calib": true, "6_equality": true}, "label": "descritiva"} -->

### Checagem do item 6 da política (contra a `ne_points`, A)

Recorte 2026-01-01..2026-10-12 (281 dias): AL contra A CRPS +0.93 % [-1.03; +2.60], RMSE +1.69 % [-0.25; +3.49]. Entraria na família: não.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão.

| horas | n horas (dias) | NMAE A | NMAE AL | NMAE ALp | NMAE ONS prog | AL − A | AL − ONS | A − ONS | NRMSE AL | NRMSE ONS |
|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 4.57 % | 4.45 % | 4.44 % | 3.61 % | -0.12 pp [-0.18; -0.06] | +0.84 pp [+0.57; +1.19] | +0.96 pp [+0.67; +1.31] | 5.81 % | 4.75 % |
| com corte | 10440 (602) | 4.71 % | 4.53 % | 4.53 % | 3.24 % | -0.17 pp [-0.24; -0.10] | +1.30 pp [+0.97; +1.71] | +1.47 pp [+1.11; +1.90] | 6.00 % | 4.26 % |
| sem corte | 4926 (461) | 4.30 % | 4.28 % | 4.25 % | 4.40 % | -0.01 pp [-0.08; +0.06] | -0.12 pp [-0.36; +0.15] | -0.11 pp [-0.37; +0.19] | 5.38 % | 5.67 % |

Horas por estado de corte: com 10464, sem 4950, sem dado 0.

### Descritivas (não decidem)

AL contra A por tercil de `net_ne_min` (cortes -6975 e -3818 MW):

- baixo (214 dias): CRPS +3.81 % [+1.60; +5.37], RMSE +6.73 % [+4.12; +8.95].
- médio (215 dias): CRPS +1.49 % [-0.43; +3.25], RMSE +2.60 % [+0.70; +4.41].
- alto (216 dias): CRPS +1.40 % [-0.15; +2.92], RMSE +1.46 % [-0.31; +3.35].
- sem valor (1 dias): CRPS -35.33 % [-35.33; -35.33], RMSE -48.50 % [-48.50; -48.50].

Importância no último ajuste de AL (mês 2026-10-01, 74 colunas): os 9 índices somam 29.1 %; `load_ne` 2.0 % (posição 10), `load_sin` 1.3 % (posição 19), `net_ne` 1.7 % (posição 14), `net_ne_min` 1.5 % (posição 18), `net_sin` 0.7 % (posição 31); as oito maiores: `same_hour_d1` 22.6 %, `nwp_ifs_wind_speed_100m_idx_s` 9.7 %, `nwp_ifs_wind_speed_100m_idx_n` 5.4 %, `nwp_wind_speed_100m_idx_s` 3.7 %, `same_hour_d7` 3.6 %, `nwp_icon_wind_speed_100m_idx_n` 3.5 %, `doy_sin` 3.1 %, `nwp_icon_wind_speed_100m_idx_s` 2.3 %.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão e antes da paridade (o código e os testes só rodaram no mundo sintético da H82). A seção "## Pré-registro" não muda (sha256 `19b8a159efeb…23f54a9`). Nenhum desvio muda as colunas, os braços, as métricas ou o portão.

1. **Dias que a API não devolve.** O pré-registro mandava o `fetch` parar se um dia viesse sem 48 meias horas. Ele parou na primeira execução: a API não devolve nada para `NE` em 2024-03-31 (o dia inteiro ausente na fonte, não um erro de rede). Em vez de parar, o `fetch` agora **grava** os dias ausentes no manifesto e segue; nada é preenchido, e as horas desses dias ficam NaN pela regra das meias horas que já estava no texto. A segunda execução achou: `NE` 2024-03-31 e 2025-03-08, `SECO` 2024-03-31, `N` 2025-08-09 (o dia inteiro ausente nos quatro casos). Na janela, isso deixa NaN as colunas da emissão de 2025-03-07 (todas) e de 2025-08-08 (`load_sin` e `net_sin`). A lista sai na seção "Resultado".
2. **Paridade com o DESSEM, recorte dos arquivos datados.** Na primeira leitura da paridade, 75 dos 515 arquivos do DESSEM tinham `LastModified` depois do início do dia-alvo (regravados), e para eles a cópia local não é a de D. A tabela 2 ganhou, além de "todos", a linha "não regravados" (só os dias com `LastModified` antes do início do alvo), que é a comparação que o texto descrevia como "cópia datada". Feito antes de qualquer número do portão; a paridade continua fora do portão.
