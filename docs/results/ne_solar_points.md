# Índices regionais de GHI e nuvem ponderados por capacidade na solar do NE (D+1)

## Pré-registro

Escrito em 2026-10-18 **antes** de baixar qualquer dado de NWP dos pontos novos e antes de rodar qualquer braço. Tudo abaixo vale como evidência de **desenvolvimento**: o período 2025-01..2026-10-12 já foi visto por vários estudos (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`). A promoção só vem do placar prospectivo da sombra (≥ 90 dias de emissão), nunca deste teste. Hipótese H53 do `docs/results/hypothesis_ledger.md`; a irmã H54 (precipitação e ponto de orvalho) está em `docs/results/solar_precip_dew.md` e as duas formam **uma família de Holm com m = 2**.

### Hipótese

O modelo de produção da solar do NE enxerga o céu por 3 sítios (Juazeiro, Petrolina, Caetité), que não são onde a capacidade fotovoltaica está (RN/CE, sertão de PE e PI, oeste da BA). Somar **índices regionais de GHI e de nuvem, ponderados pela capacidade das maiores usinas fotovoltaicas do NE**, calculados dos mesmos NWPs (GFS, IFS 0,25°, ICON) já em uso, reduz o RMSE do q50 do D+1 de dia em pelo menos 1,5 %. H0: os índices não trazem informação além dos 3 sítios.

Informação prévia, que **não** foi usada para escolher nada abaixo: a H50 (eólica) ganhou +8,97 % com o mesmo desenho; a H15 mostrou que a solar é frágil a mudanças de NWP (multi-NWP +1,8 %, IC +0,5; +3,0) e a H38 (AIFS) não achou efeito na solar. Nenhum índice de GHI/nuvem das usinas foi calculado antes deste registro. Efeito esperado menor que na eólica: a nuvem varia em escala maior que o vento de rampa e o GHI em 3 sítios já capta parte do ciclo; por isso o limiar fica em 1,5 % e não se promete mais.

### Série

Só `ne_sol` (solar do NE, ONS, alvo D+1 00–23 h, emissão em D às 13:00 BRT, observações até D−1 23:00). A eólica já foi tratada na H50.

### Pontos e pesos (regra objetiva, fixada aqui)

Fonte: ANEEL SIGA, `siga-empreendimentos-geracao.csv`, snapshot de **2026-10-01** (`DatGeracaoConjuntoDados`), o mesmo recurso e a mesma data da H50 (cópia em `data/raw/aneel_siga/`, fora do git). A regra é a da H50 trocando a fonte, aplicada na ordem:

1. `SigTipoGeracao = UFV`, `DscFaseUsina = Operação`, `MdaPotenciaFiscalizadaKw > 0`, UF em MA, PI, CE, RN, PB, PE, AL, SE, BA, coordenada dentro de `NE_BBOX` (isso tira São Gonçalo do Gurguéia, PI, em −45,28: fora da caixa, 790 MW).
2. `DatEntradaOperacao ≤ 2024-03-01` (início do treino, `NWP_TRAIN_START`, **anterior ao período avaliado**, que começa em 2025-01-01): só usinas que já existiam no começo da amostra entram na escolha e nos pesos, para que a ponderação não use a frota de 2026 para explicar 2025. As duas usinas com a data sentinela `1900-01-03` contam desde o começo. Resultado: 274 usinas, 6 486 MW. A geração distribuída (MMGD) não está no arquivo, como no ONS.
3. Células de **0,5° × 0,5°**: `(round(lat/0,5), round(lon/0,5))`. O ponto da célula é o **centroide das usinas ponderado pela potência fiscalizada**, arredondado a 2 casas; o peso é a **soma da potência fiscalizada** da célula (MW).
4. Os **12 pontos de maior capacidade** (desempate: índices da célula crescentes). Cobrem 4 661,4 MW, 71,9 % da frota da regra. São 12 e não 18 como na H50 por orçamento de cota da Open-Meteo (ver "Dados e cota"); o número foi fixado pelo orçamento, não por resultado.
5. Três regiões, **só por latitude do ponto** (a regra da H50, sem olhar resultado): `n` = lat > −7,0 (RN, CE e PB), `c` = −9,5 ≤ lat ≤ −7,0 (sertão de PE e PI) e `s` = lat < −9,5 (BA).

| id | região | UF | município (maior usina) | peso (MW) | lat | lon |
|---|---|---|---|---|---|---|
| sp01 | n | RN | Açu | 649,6 | −5,52 | −37,07 |
| sp02 | n | RN | Areia Branca | 326,6 | −5,08 | −37,00 |
| sp03 | n | CE | Limoeiro do Norte | 286,7 | −5,15 | −37,89 |
| sp04 | n | CE | Jaguaretama | 230,0 | −5,34 | −38,81 |
| sp05 | n | PB | Coremas | 216,0 | −6,95 | −38,00 |
| sp06 | c | PE | São José do Belmonte | 455,0 | −7,86 | −38,83 |
| sp07 | c | PE | São José do Belmonte | 408,0 | −7,93 | −38,65 |
| sp08 | c | PI | Caldeirão Grande do Piauí | 213,1 | −7,37 | −40,57 |
| sp09 | s | BA | Juazeiro | 971,6 | −9,64 | −40,62 |
| sp10 | s | BA | Oliveira dos Brejinhos | 415,0 | −12,32 | −42,62 |
| sp11 | s | BA | Tabocas do Brejo Velho | 275,8 | −12,60 | −44,10 |
| sp12 | s | BA | Bom Jesus da Lapa | 214,0 | −13,32 | −43,33 |

Pesos por região: `n` 5 pontos, 1 708,9 MW; `c` 3 pontos, 1 076,1 MW; `s` 4 pontos, 1 876,4 MW. Os pontos e pesos ficam fixos no código (`POINTS` em `scripts/experiments/ne_solar_points.py`); o estágio `points` refaz a regra a partir do CSV e confere (`matches the pinned POINTS: True` foi conferido antes deste registro). Os pesos são **estáticos** (capacidade na data de corte): a frota de depois de 2024-03 não pesa, e o arquivo é um retrato de 2026 (usinas desativadas não aparecem). Limitações declaradas, não ajustes.

### Features

Por região `r ∈ {n, c, s}` e por NWP `m ∈ {GFS, IFS, ICON}`, três colunas
`nwp_[<tag>_]<variável>_sidx_<r>` = Σ_i w_i · x_{m,i} / Σ_i w_i, para `shortwave_radiation` (hora-alvo), `shortwave_radiation_next` (rótulo seguinte, como na produção) e `cloud_cover`, com i nos pontos da região. A média é feita **antes** da escolha da versão da rodada, em cada coluna `_previous_day1` e `_previous_day2` separadamente, e a versão disponível na emissão sai do mesmo `select_version` por NWP que as demais colunas (emissão D 13:00 BRT, atraso de publicação de 8 h, `_add_nwp` como `NwpSpec`, com o mesmo `assert_point_in_time` e a mesma proveniência). São **27 colunas** novas (3 regiões × 3 NWPs × 3). Sem seleção de colunas, sem ajuste de peso, sem outros agrupamentos, sem temperatura nem vento nos índices. Se um ponto tiver buraco numa hora e versão, o índice dessa região, modelo, variável e versão é NaN (nada é preenchido nem renormalizado); `drop_nwp_gaps` decide o que um buraco significa e a regra `MAX_DROPPED_SHARE` (3 %) vale: se for violada, o teste não é válido e fica `BLOCKED` por buraco de dados.

### Braços (mesmas linhas, mesmo modelo, mesmos hiperparâmetros, mesma calibração)

- **P (produção):** `BASE_FEATURES` + as colunas de NWP da produção da solar (GFS + IFS + ICON, 4 variáveis + `shortwave_radiation_next` por sítio, sítios Juazeiro, Petrolina, Caetité).
- **A (produção + índices):** P mais as 27 colunas acima.
- **Placebo (controle, entra no critério):** P mais as 27 colunas com **dias de emissão embaralhados** (`multi_nwp.shuffle_days`, semente 0, a mesma permutação em todas): o piso de ruído de somar 27 colunas.

Treino e teste no harness do NE: `operational_d1.walk_forward` (refit mensal, `fit_month_model`), treino a partir de **2024-03-01**, aquecimento do calibrador a partir de 2024-10-01 (não pontuado), **pontuado a partir dos dias de emissão de 2025-01-01** até o último com alvo observado. As linhas dos três braços são as mesmas: as completas nas features de A (as demais são descartadas pelo `drop_nwp_gaps` de produção), e P é re-treinado nessas linhas. Calibração: a da produção da solar, `CALIBRATOR["sol"]` (`mondrian_median_aci_sunrise`), igual nos três braços.

### Métricas

Todas sobre as **horas de dia** (`clearsky_ghi > 0`, `metric.solar_mask` do protocolo v3). A noite tem y ≈ 0 e previsão ≈ 0 nos dois braços e só diluiria o ganho; o RMSE de 24 h é reportado como descritivo.

- **Primária:** RMSE do q50 (MW) de dia, P contra A. Ganho = 1 − RMSE(A)/RMSE(P). IC 95 % por `models.d1.block_bootstrap_skill` (bloco móvel de **7 dias**, 1000 sorteios, semente 0). Valor-p unilateral (H1: A melhor que P) = fração de 10 000 sorteios do mesmo bloco com ganho ≤ 0, com +1 no numerador e no denominador (`aifs_d1.one_sided_p`).
- **Secundárias:** CRPS **completo** (grade de 99 níveis alinhada ao intervalo entregue, `dense_walk_forward` com o calibrador da solar, `crps_dense_per_obs`), de dia, ganho com IC de bloco de 7 dias; CRPS de 3 pontos; cobertura do intervalo calibrado de 80 % e sua largura; **ganho do RMSE por ano** (2025 e 2026 em separado, com IC), porque na H50 o IC de 2025 isolado incluía 0.
- **Holm:** família **`solar_nwp`, m = 2**: os valores-p unilaterais de H53 e H54 (cada um, A contra P no RMSE do q50 de dia da `ne_sol`). O ajustado de cada um é o de `holm({H53, H54})`; enquanto a outra não tem resultado, o p dela conta 1 (célula faltante = 1, como no protocolo), isto é, o ajustado é 2·p.

### Critério de aceitação (fixado aqui, aplicado mecanicamente)

O estudo é **aprovado** se, ao mesmo tempo:

1. o ganho pontual de RMSE do q50 de dia de A contra P é **≥ 1,5 %**;
2. o IC 95 % de bloco de 7 dias do ganho **exclui 0** (limite inferior > 0) e o valor-p unilateral com Holm (m = 2) é **≤ 0,025**;
3. o **placebo** é ≈ 0: ganho pontual de RMSE contra P com módulo **< 0,5 ponto percentual** e IC 95 % que inclui 0;
4. o **CRPS completo** de dia de A não é pior que o de P: ganho pontual ≥ 0;
5. a **cobertura** do intervalo calibrado de 80 % de A, de dia, fica em **0,80 ± 0,03** (0,77 a 0,83);
6. o ganho pontual de RMSE é **> 0 em 2025 e em 2026**, cada ano isolado. O IC de cada ano é reportado; se o de um ano incluir 0, isso entra como ressalva escrita no veredito, sem mudar o rótulo.

Rótulos: aprovado → **candidato a sombra prospectiva** (a variante `sol_points` seria criada; nada vira produção por este estudo). Não aprovado e limite superior do IC do ganho de A < 1,5 % → **rejeitado**. O resto → **inconclusivo**. Nos dois casos não aprovados, não se cria variante. Aprovação aqui **não** promove nada: a sombra é pontuada pelo placar com `config/eval_protocol.toml` v3 (n ≥ 90 dias, DM-HLN, Holm).

### Dados e cota

Previous-runs do Open-Meteo, `shortwave_radiation` e `cloud_cover` (versões `_previous_day1` e `_previous_day2`, 4 colunas por requisição, abaixo do limite de 10 variáveis), dos 12 pontos, para `gfs_global`, `ecmwf_ifs025` e `icon_global`, de 2024-03-01 até hoje + 2 dias, uma requisição por ano e por ponto, **sem chave de API** (camada gratuita). Cache bruto por mês e por ponto no padrão de `scripts/nwp_cache.py`: `data/raw/open_meteo_points/<modelo>/spNN/<YYYY-MM>.parquet` (fora do git, como os pontos da H50), retomável: um par modelo × ponto com o arquivo do último mês já existe não é buscado de novo. O custo é a fórmula publicada (localizações × max(1, variáveis/10) × max(1, dias/14), por requisição), **estimativa e não contador do servidor**: ≈ 68,9 chamadas ponderadas por par modelo × ponto, 36 pares = **≈ 2 479 chamadas** (108 requisições). Orçamento de hoje, somando H53 e H54: ≤ 4 000 chamadas ponderadas, parando antes do ponto que o cruzaria; um 429 é tentado 4 vezes com espera de 70 s e depois o estágio para (`BLOCKED`, com o que falta), porque o limite diário não passa esperando. Os índices regionais são calculados do cache bruto na hora de avaliar.

### Fora do escopo

Ajuste de pesos, de raio de célula, de número de pontos ou de regiões; outras variáveis (temperatura, vento, albedo, umidade); pesos que variam no tempo; índices nas usinas; troca dos 3 sítios atuais; qualquer mudança em `src/models/`, `src/evaluation/`, `config/eval_protocol.toml` ou `config/shadow.toml`; criação da sombra `sol_points` (só descrita se o estudo passar). Execução única: um erro de código corrigido e re-executado fica registrado em "Desvios"; nada do que está acima muda depois de ver o resultado.

### Como rodar

```
PYTHONPATH=src:scripts python scripts/experiments/ne_solar_points.py --stage fetch-h53
PYTHONPATH=src:scripts python scripts/experiments/ne_solar_points.py --stage evaluate --hyp h53
PYTHONPATH=src:scripts python scripts/experiments/ne_solar_points.py --stage report
```

## Resultado

Executado em 2026-10-18 por `scripts/experiments/ne_solar_points.py`. Ordem dos fatos (UTC):

| passo | quando | o quê |
|---|---|---|
| pontos | antes de 17:55 | `--stage points` refez os 12 pontos do CSV do SIGA: `matches the pinned POINTS: True` |
| pré-registro | 17:55:45 | texto da seção "Pré-registro" congelado; sha256 `a6782996c27b3224199e748d3b70288ebf7cd4ace70dc826f93955c8da6dea2a` (da seção, de "## Pré-registro" até antes de "## Resultado") |
| dados | 17:55:5x a 18:01 | primeira requisição dos pontos novos depois do pré-registro (primeiro arquivo gravado 17:55:59); 3 NWPs × 12 pontos × 2024-03..2026-10, 108 requisições, nenhum 429 |
| execução | 18:02 a 18:05 | `--stage evaluate --hyp h53`; uma única passada, sem falha de código |

**Desvio de processo.** O ledger pede o commit do critério antes do resultado; esta tarefa não podia commitar. A evidência da ordem é o sha256 do texto e a hora acima (o ledger, com as linhas H53 e H54 "pendente", tinha sha256 `4895c23923913274a895519f39d1d2cd30df9868fe611898d89eb0e2f6950c1c` na mesma hora). O Tier 1 deve commitar os dois docs, o ledger, o script e os testes juntos. Nenhum commit é citado aqui por esse motivo.

### Tabela

646 dias de emissão (2025-01-01 a 2026-10-11), 7 738 horas de dia (de 15 414); 22 631 linhas na janela, 289 (1,3 %) fora por buraco do arquivo de NWP (limite de 3 %); 60 features em P, 87 em A. Preenchimento dos índices: GFS 100 %, IFS 99,3 a 100 %, ICON 99,7 %.

| braço | RMSE q50 de dia (MW) | ganho de RMSE vs P (IC 95 %) | CRPS completo de dia (MW) | ganho do CRPS completo vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) | RMSE 24 h (MW) |
|---|---|---|---|---|---|---|---|
| P, produção (GFS+IFS+ICON, 3 sítios) | 937,616 | — | 495,017 | — | 0,800 (0,739) | 2244,2 | 664,704 |
| A, P + 27 índices regionais | 932,194 | **+0,58 %** (−1,61; +2,42) | 480,449 | +2,94 % (+1,20; +4,38) | 0,798 (0,728) | 2186,0 | 660,862 |
| placebo (colunas novas com dias embaralhados) | 940,901 | −0,35 % (−1,38; +0,80) | 496,783 | −0,36 % (−1,30; +0,61) | 0,799 (0,737) | 2249,0 | 667,025 |

A contra P: valor-p unilateral 0,2841, Holm (família `solar_nwp`, m = 2, com a H54 em p = 0,9590) **0,5681**; CRPS de 3 pontos +2,72 %. Por ano: 2025 +1,18 % (−1,95; +4,17), 2026 −0,07 % (−2,59; +2,38).

### Veredito: inconclusivo

| critério | resultado | passou |
|---|---|---|
| 1. ganho de RMSE de dia ≥ 1,5 % | +0,58 % | não |
| 2. IC 95 % exclui 0 e p com Holm (m = 2) ≤ 0,025 | IC (−1,61; +2,42), p Holm = 0,568 | não |
| 3. placebo ≈ 0 (\|ganho\| < 0,5 p.p. e IC inclui 0) | −0,35 %, IC (−1,38; +0,80) | sim |
| 4. CRPS completo de A não pior | +2,94 % | sim |
| 5. cobertura de A em 0,80 ± 0,03 | 0,798 | sim |
| 6. ganho > 0 em 2025 e em 2026 | +1,18 % e −0,07 % | não |

Não é "rejeitado" porque o limite superior do IC do ganho (+2,42 %) ainda contém o limiar de 1,5 %: os dados não excluem um ganho de 1,5 %, só não o mostram. Nada vira variante nem produção.

Leituras e limites, sem mudar o veredito:

- A mediana não melhora: o ganho de RMSE é +0,58 % com IC de −1,6 a +2,4 %, e o placebo (27 colunas sem informação) fica em −0,35 %, dentro do ruído. Os 27 índices de GHI e nuvem não acrescentam à mediana o que os 3 sítios já dão; o contraste com a eólica (+8,97 % na H50) é grande, e faz sentido físico: o GHI do NWP de 3 sítios do sertão já amostra o céu da região, o vento de rampa muda em escala menor.
- O que aparece é na **distribuição**: CRPS completo de dia +2,94 % com IC (+1,20; +4,38), acima de 0, e intervalo 2,6 % mais estreito com a mesma cobertura (0,798). Isto é descritivo e foi visto **depois** de o critério primário falhar. O critério pré-registrado só pedia CRPS "não pior" (passou); não se troca o rótulo por ele. Uma hipótese nova com o CRPS completo como primário teria de ser pré-registrada antes e contaria no ledger (ver "Próximo passo" do relatório).
- O ganho por ano não se sustenta (2026 ≈ 0), o que o critério 6 existe para pegar; os dois ICs anuais incluem 0.
- Pesos estáticos (entrada ≤ 2024-03-01), 71,9 % da frota da regra e 12 pontos (cota); a frota posterior e o oeste fora de `NE_BBOX` (São Gonçalo do Gurguéia) não pesam. Os índices vêm do arquivo de previous-runs, não da Single Runs API.
- Execução reprodutível: o `h53_results.json` foi regravado duas vezes, a partir dos quantis brutos em cache e com `--recompute` (retreino completo do LightGBM, semente fixa), e saiu idêntico byte a byte (`diff` vazio); o `h54_results.json`, a partir do cache.

### Cota (Open-Meteo, camada gratuita, sem chave)

Estimativa pela fórmula publicada (o servidor não devolve contador); ver `data/processed/ne_solar_points/fetch_cost.json`.

| o quê | requisições | dias-localização | chamadas ponderadas (estimativa) |
|---|---|---|---|
| H53: 3 NWPs × 12 pontos × 2024-03-01..2026-10-20 | 108 | 34 704 | 2 479 |
| H54 (ver `solar_precip_dew.md`) | 27 | 8 676 | 620 |
| teste de existência de H54 | 6 | 12 | 6 |
| **total do dia desta tarefa** | **141** | | **3 105** (orçamento 4 000) |

### Desvios

Nenhum do pré-registro. Acréscimo de código fora dele, sem efeito no resultado: o cache bruto fica em `data/raw/open_meteo_points/<modelo>/spNN/` (ids `sp`, os `wp` da H50 convivem); o índice não é gravado em git (calculado do bruto na hora), diferente da H50, porque não há sombra a servir.

### Sombra `sol_points`

Não criada por este estudo: ele não passou. A sombra existe por uma **hipótese nova**, a H55 (seção abaixo), pré-registrada antes da primeira emissão, com o CRPS completo de dia como primário.

## H55 (prospectiva)

### Pré-registro H55

Escrito em 2026-10-18 **antes** de qualquer emissão da sombra `sol_points`, de qualquer treino do artefato dela e de qualquer linha em `data/forecasts/shadow/sol_points/`. Hipótese H55 do `docs/results/hypothesis_ledger.md`. Nada abaixo muda depois da primeira emissão.

**Por que existe.** A H53 foi inconclusiva no critério que ela mesma pré-registrou (RMSE do q50 de dia +0,58 % [−1,61; +2,42]), mas o CRPS completo de dia do braço A melhorou +2,94 % [+1,20; +4,38], com o intervalo 2,6 % mais estreito e cobertura 0,798. Esse achado é **pós-hoc**: foi visto depois de o primário falhar, numa janela (2025-01..2026-10-12) que dezenas de estudos já viram (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`). **Não tem poder de veredito** e, por ter sido escolhido por ser o melhor número de uma tabela, tende a ser otimista. Ele só gerou esta hipótese. O lugar de testá-la é o holdout prospectivo: a sombra é emitida e travada todo dia, nunca é servida, e o placar a compara com a produção só em dias que ninguém viu. Esta é uma **hipótese nova** (H55), não uma aprovação da H53: o rótulo da H53 continua "inconclusivo".

**Hipótese.** H1: na solar do NE, o CRPS completo de dia da sombra `sol_points` é menor que o da produção. H0: é igual ou maior.

**A variante (fixa).** Exatamente o braço A da H53, sem nenhum ajuste:

- Série: só `ne_sol`, `techs = ["sol"]`, emitida junto da produção (mesmo snapshot de insumos, mesmas horas, mesma capacidade).
- Modelo: artefato próprio `sol_points`, a receita de produção (`operational_d1.fit_month_model`: mesmos hiperparâmetros, `BASE_FEATURES`, as colunas de NWP de produção da solar: GFS, IFS e ICON nos 3 sítios) mais as **27 colunas** da H53 (3 regiões × 3 NWPs × GHI, GHI do rótulo seguinte e nuvem), treino a partir de 2024-03-01, refit mensal com a mesma receita (portão de promoção de produção).
- Os **12 pontos e os pesos** da tabela da H53 (`POINTS` em `scripts/experiments/ne_solar_points.py`), estáticos, os mesmos números; as 3 regiões por latitude como na H53.
- Calibrador: `CALIBRATOR["sol"]` (`mondrian_median_aci_sunrise`), o da produção, sobre a história própria da variante: a semente (os quantis brutos fora da amostra do braço A da H53, `operational_d1_preds_solpts_h53_A.parquet`) mais os logs da própria sombra.
- Insumo ao vivo: os 12 pontos × 3 modelos (GFS, IFS 0,25°, ICON) na Single Runs API, uma requisição agrupada por rodada e modelo, gravada no snapshot de insumos como `sol_points:<modelo>`. Se faltar uma rodada, ou houver buraco em qualquer ponto, hora ou coluna que o modelo lê, a variante **não é emitida** naquele dia (`::warning::`); nada é preenchido, interpolado nem renormalizado. A produção não é tocada. Limite declarado: o treino usa o arquivo de previous-runs e a emissão usa a Single Runs (o contrato de `live_nwp_for_issue`); o descompasso entra no teste, de propósito, porque é o que o serviço teria.

**Critério primário.** CRPS completo (99 níveis, distribuição alinhada ao intervalo entregue) das **horas de dia** (`clearsky_ghi > 0`, `metric.solar_mask`), variante contra produção, nos mesmos dias de emissão, diferença média por dia de emissão. Teste: Diebold-Mariano com variância HAC (lag de 6 dias) e correção HLN, bilateral, α = 0,05 **depois do Holm da família de promoção** (`config/eval_protocol.toml` v3, sha256 `9431a5420fa3`), com a direção: a perda da variante menor. Exige **n ≥ 90 dias** (`promotion.min_days`). Só entram os dias gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas e com emissão da produção e da variante.

**Família de Holm.** A família de promoção de `scripts/shadow.py scoreboard` (variantes ativas × séries declaradas de cada uma), célula faltante com p = 1. Com esta variante são **m = 9** células (`ne_bias` 2, `ne_level` 2, `ne_aifs` 1, `plants_cqr` 2, `ne_points` 1, `sol_points` 1). O m vale o do dia da leitura: se outra variante entrar antes, o m sobe e o p ajustado que conta é o do placar daquele dia.

**Critérios secundários** (na mesma linha da tabela do placar):

1. **Cobertura** do intervalo entregue de 80 %, de dia, da variante em **0,80 ± 0,03** (0,77 a 0,83).
2. **RMSE do q50 de dia**, ganho com IC 95 % de bloco de 7 dias: relatado; a variante **não pode ser significativamente pior** (IC do Δ RMSE inteiro acima de 0 reprova).
3. Descritivos, sem peso na decisão: largura do intervalo, interval score α = 0,2, número de dias fora do prazo (`n_late`).

**Regra de decisão.** "Candidata à promoção" se e só se: o primário é significativo com a variante melhor, a cobertura (1) está na faixa e o RMSE (2) não é significativamente pior. Qualquer outro resultado com n ≥ 90 é "não promovida". Com n < 90 não há veredito: o placar mostra "ainda não significativo (n=…)" e olhar antes não permite parar nem promover. "Candidata" não promove nada: a decisão de pôr no serviço é do Tier 1, com o resultado na mão.

**Data mínima de avaliação.** A sombra começa em **2026-10-19** (`start` em `config/shadow.toml`). Com emissão em todos os dias, o 90º dia de emissão é 2027-01-16 e as 24 horas-alvo dele saem em 2027-01-17: a primeira leitura com n ≥ 90 é a de **2027-01-18**. Cada dia sem emissão da variante (buraco de insumo, falha) ou sem as 24 horas publicadas empurra a data em um dia.

**Imutabilidade.** Não mudam depois da primeira emissão: os 12 pontos, os pesos, as 27 colunas, os hiperparâmetros, o calibrador, o início, o critério e a regra de decisão. O refit mensal com a mesma receita faz parte do protocolo (o sha256 do artefato de cada dia está no log). Um erro de código que exija mudar algo vira uma seção "Desvios" com a data; os logs travados não se reescrevem; se a mudança alterar o modelo, a variante muda de nome e recomeça como hipótese nova.

**Contagem.** Uma comparação (1 variante × 1 série), prospectiva: entra no ledger como `nº = 0 (1 declarada, n = 0 dias)` até haver resultado, como a H49.

### Implementação e congelamento

Ordem dos fatos (UTC), nesta tarefa, sem commit (o Tier 1 commita doc, ledger, código e testes juntos):

| passo | quando | o quê |
|---|---|---|
| pré-registro | 2026-10-18 18:22:11 | texto da seção "Pré-registro H55" congelado (da linha `### Pré-registro H55` até antes de `### Implementação e congelamento`); sha256 `a97231a28470a31d578e3c3b698f88c1d57f5735c86717adf2663e837ae04670` |
| ledger | logo depois | linha H55 acrescentada (`pré = s`, o sha256 acima) |
| depois | depois dos dois | código, artefato, semente e testes; nenhuma emissão da `sol_points` antes do passo acima |

**Desvio de processo**, o mesmo da H53: o ledger pede o commit do critério antes do resultado; esta tarefa não commita. A evidência da ordem é o sha256 do texto e a hora acima; o Tier 1 deve commitar o ledger e este doc antes da primeira emissão real (2026-10-19).

### Implementação (padrão do commit `63a829c`, `ne_points`)

- `config/shadow.toml`: variante `sol_points`, `scope = "ne"`, `techs = ["sol"]`, `start = "2026-10-19"`, `status = "active"`.
- `scripts/shadow.py`: `issue_sol_points` (sobre `_issue_own_model`, agora com a série de cada variante em `OWN_TECH`), `solar_point_locations`, `solar_point_indices`, tabelas `SHADOW_SOLAR_POINTS` / `SOLAR_POINTS_PREFIX = "sol_points:"`, `POINT_SETS`; receita e construtor registrados; o placar não muda de código e já traz a célula (`sol_points`, NE solar), com a máscara `clearsky_ghi > 0` do protocolo.
- `scripts/forecast_daily.py`: `_shadow_points_nwp` busca os conjuntos de pontos de cada sombra ativa (uma requisição agrupada por rodada e modelo) e grava `sol_points:<modelo>` no snapshot; sem uma rodada, ou com buraco, a variante não é emitida (`::warning::`) e a produção segue igual.
- `scripts/train_shadow.py --variant sol_points`: artefato `data/operational/models/shadow/sol_points.json.gz`, semente `sol_points_seed.parquet` (os quantis brutos do braço A da H53), ficha em `shadow/cards/`, portão de promoção da solar.
- `scripts/experiments/ne_solar_points.py` (só acréscimos, o resultado da H53 não muda): `index_locations`, `build_index`, `sync_index`, estágio `--stage index`; e `regional_index` passa a manter o `_previous_day3` de cada variável quando o quadro o tem (a busca ao vivo tem; os caches de treino não), porque a regra de produção (`_add_nwp`) cai na rodada de um dia antes, hora a hora, onde a agendada tem buraco. Motivo: em 2026-10-18 a `ne_points` não foi emitida por um buraco assim no GFS; a mesma regra vale aqui, com teste.
- `.github/workflows/refit-monthly.yml`: passo mensal `Refit shadow sol_points` no job `refit`, sob o portão `ne_ok`, `continue-on-error`, com descarte só dos arquivos dele (`*sol_points*`, `sidx_*`) e alerta.
- Testes: `tests/scripts/test_shadow_sol_points.py` (25) e acréscimos em `tests/scripts/test_shadow.py` e `tests/experiments/test_ne_solar_points.py`.

**Artefato.** sha256 `e5cba705e83bfbb3a641fe8a70d2ad5bed147e1b9c97e805d543b1075f7af749`, mês de emissão 2026-10-01 (treinado até 2026-09-30 23:00), 87 features (60 de produção + 27 índices), 22 343 linhas, treino desde 2024-03-01, hash dos dados de treino sha256 `49d7c7fe0a4302795dd9daedd233e2e2024dd150aa498c3a1423a0621be8b237` (na ficha). Semente `sol_points_seed.parquet` (arquivo com sha256 `eb8e1a6a0f1c0ba3d6ece2d79620583f5ee32b2d76b7cb1e0999bb6fc064515b`): o walk-forward do braço A (2024-10-01 a 2026-10-11). Cache de índice commitado `data/operational/nwp_cache/<modelo>/sidx_<r>/<mês>.parquet`: 288 arquivos, +8,7 MB, montado do cache bruto da H53 (`--stage index`, sem requisição); o treino local leu este cache.

**Custo de cota ao vivo, medido** (a `live_nwp_for_issue` real, `fetch_single_run_group` contado, emissão de 2026-10-17 em dados reais): **30 requisições** (10 rodadas por modelo × 3 modelos), cada uma com 12 localizações, 4 variáveis e até 4 dias: **360 chamadas ponderadas** por emissão pela fórmula publicada (estimativa, não contador do servidor). Somada à `ne_points` (540): 900 por dia, contra o limite gratuito de 10 000. O snapshot de insumos cresce **+46,8 kB por dia** (122 041 contra 75 222 bytes na emissão medida; ≈ 17 MB por ano). Refit mensal: 3 modelos × 12 pontos = 36 requisições, de 85 a 160 chamadas ponderadas conforme o dia do mês (só os 2 meses abertos).

**Simulação local de 1 dia, com o artefato e a busca ao vivo reais.** Dia 2026-10-17 (snapshot real commitado + a busca real dos 12 pontos × 3 modelos): a variante foi emitida (24 linhas, solar, `written`), uma segunda chamada deu `exists` (write-once) e o replay a partir do snapshot recodificado deu bit a bit igual ao log (`replay_all`: `{'sol_points': True}`). O replay local da **produção** desse mesmo dia não bate em `clearsky_ghi` (também para `ne_bias`, `ne_level` e `ne_aifs`): diferença de ambiente local anterior a este trabalho, não da variante.
