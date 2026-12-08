# Índices regionais de NWP ponderados por capacidade na eólica do NE (D+1)

## Pré-registro

Escrito e commitado em 2026-10-17 **antes** de baixar qualquer dado de NWP dos pontos novos e antes de rodar qualquer braço. O hash do commit está na seção "Resultado". Tudo abaixo vale como evidência de **desenvolvimento**: o período 2025-01..2026-10-12 já foi visto por vários estudos (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`). A promoção só vem do placar prospectivo da sombra (≥ 90 dias de emissão), nunca deste teste. Hipótese H50 do `docs/results/hypothesis_ledger.md`.

### Hipótese

O modelo de produção da eólica do NE enxerga o vento por 3 sítios (Fortaleza, Mossoró, Caetité), que não são onde a capacidade está. Substituir a representação por **índices regionais de vento a 100 m, ponderados pela capacidade instalada dos maiores complexos eólicos do NE**, calculados dos mesmos NWPs (GFS, IFS 0,25°, ICON) já em uso, reduz o RMSE do q50 do D+1 em pelo menos 1,5 %. H0: os índices não trazem informação além dos 3 sítios.

Informação prévia, que **não** foi usada para escolher nada abaixo: uma crítica interna mediu, com 7 sítios extras já em cache (só GFS, LightGBM q50 walk-forward), RMSE −1,96 % [−0,81; −3,53] e skill 0,392 → 0,404. O NWP convertido em potência tem skill −17 % contra a persistência, o que aponta erro de representatividade. Aquele resultado não decide este teste: aqui são 3 NWPs, pontos escolhidos por uma regra declarada e índices em vez de colunas por sítio.

### Série

Só `ne_eol` (eólica do NE, ONS, alvo D+1 00–23 h, emissão em D às 13:00 BRT, observações até D−1 23:00). Solar não é testada: o vento a 100 m não entra na solar.

### Pontos e pesos (regra objetiva, fixada aqui)

Fonte: ANEEL SIGA, `siga-empreendimentos-geracao.csv`, snapshot de **2026-10-01** (`DatGeracaoConjuntoDados`), o mesmo recurso que `src/data/sources/aneel_siga.py` consome. Regra, aplicada na ordem:

1. `SigTipoGeracao = EOL`, `DscFaseUsina = Operação`, `MdaPotenciaFiscalizadaKw > 0`, UF em MA, PI, CE, RN, PB, PE, AL, SE, BA, coordenada dentro de `NE_BBOX`.
2. `DatEntradaOperacao ≤ 2024-03-01` (início do treino, `NWP_TRAIN_START`): só parques que já existiam no começo da amostra entram na escolha e nos pesos. Isso evita que a ponderação use a frota de 2026 para explicar 2025 (olhar para frente na ponderação). Resultado: 921 parques, 27 781 MW.
3. Células de **0,5° × 0,5°**: `(round(lat/0,5), round(lon/0,5))`. O ponto da célula é o **centroide dos parques ponderado pela potência fiscalizada**, arredondado a 2 casas; o peso do ponto é a **soma da potência fiscalizada** da célula (MW). Os NWPs têm grade de 0,25° (GFS, IFS) e 0,125° (ICON); a célula de 0,5° reúne os parques que cairiam em 2 a 4 nós vizinhos.
4. Os **18 pontos de maior capacidade** (desempate: índices da célula crescentes). Cobrem 19 103,7 MW, 68,8 % da frota da regra.
5. Três regiões, só por **latitude do ponto** (sem olhar resultado): `n` = lat > −7,0 (RN e PB), `c` = −9,5 ≤ lat ≤ −7,0 (sertão PI/PE) e `s` = lat < −9,5 (BA).

| id | região | UF | município (maior parque) | parques | peso (MW) | lat | lon |
|---|---|---|---|---|---|---|---|
| wp01 | n | RN | João Câmara | 93 | 2843,0 | −5,43 | −36,01 |
| wp02 | n | RN | São Bento do Norte | 52 | 1510,3 | −5,14 | −35,93 |
| wp03 | n | RN | Serra do Mel | 41 | 1275,9 | −5,09 | −37,03 |
| wp04 | n | RN | Lajes | 19 | 1092,8 | −5,82 | −36,05 |
| wp05 | n | PB | Santa Luzia | 26 | 894,9 | −6,96 | −36,84 |
| wp06 | n | RN | Bodó | 27 | 843,3 | −5,99 | −36,46 |
| wp07 | n | RN | Pedro Avelino | 17 | 613,4 | −5,56 | −36,33 |
| wp08 | c | PI | Dom Inocêncio | 27 | 1195,2 | −8,92 | −41,63 |
| wp09 | c | PI | Caldeirão Grande do Piauí | 35 | 982,9 | −7,50 | −40,67 |
| wp10 | c | PI | Lagoa do Barro do Piauí | 27 | 897,0 | −8,64 | −41,53 |
| wp11 | c | PI | Curral Novo do Piauí | 21 | 711,6 | −7,97 | −40,63 |
| wp12 | s | BA | Gentio do Ouro | 37 | 1142,6 | −11,05 | −42,62 |
| wp13 | s | BA | Morro do Chapéu | 27 | 1090,6 | −11,01 | −41,36 |
| wp14 | s | BA | Sento Sé | 40 | 1047,9 | −10,53 | −41,51 |
| wp15 | s | BA | Caetité | 48 | 1026,5 | −14,05 | −42,63 |
| wp16 | s | BA | Sento Sé | 22 | 662,8 | −9,89 | −41,02 |
| wp17 | s | BA | Pindaí | 37 | 639,4 | −14,40 | −42,60 |
| wp18 | s | BA | Campo Formoso | 17 | 633,6 | −10,43 | −40,51 |

Pesos por região: `n` 7 pontos, 9 073,6 MW; `c` 4 pontos, 3 786,7 MW; `s` 7 pontos, 6 243,4 MW. Os pontos e pesos ficam fixos no código (`POINTS` em `scripts/experiments/ne_nwp_points.py`), como `NE_LOCATIONS`; o estágio `points` do script refaz a regra a partir de um CSV do SIGA para auditar. Os pesos são **estáticos** (capacidade na data de corte da regra): a frota que entra depois de 2024-03 não pesa, e isso é uma limitação declarada, não um ajuste.

### Features

Por região `r ∈ {n, c, s}` e por NWP `m ∈ {GFS, IFS, ICON}`, uma coluna

`nwp_[<tag>_]wind_speed_100m_idx_<r>` = Σ_i w_i · v_{m,i} / Σ_i w_i,

com i nos pontos da região. A média é feita **antes** da escolha da versão da rodada, em cada coluna `wind_speed_100m_previous_day1` e `_previous_day2` separadamente, e a versão disponível na emissão sai do mesmo `select_version` por NWP que as demais colunas (emissão D 13:00 BRT, atraso de publicação de 8 h, `_add_nwp` como `NwpSpec`, com o mesmo `assert_point_in_time` e a mesma proveniência). São **9 colunas** novas. Só o vento a 100 m (nada de radiação, nuvem, temperatura, direção). Sem seleção de colunas, sem ajuste de peso, sem outros agrupamentos. Se um ponto tiver buraco numa hora e versão, o índice dessa região, modelo e versão é NaN (nada é preenchido nem renormalizado); `drop_nwp_gaps` decide o que um buraco significa, e a regra `MAX_DROPPED_SHARE` (3 %) vale.

### Braços (mesmas linhas, mesmo modelo, mesmos hiperparâmetros, mesma calibração)

- **P (produção):** as features de produção do NE eólico (`BASE_FEATURES` + 5 colunas por NWP e por sítio, GFS + IFS + ICON, sítios Fortaleza, Mossoró, Caetité).
- **A (produção + índices):** P mais as 9 colunas acima.
- **Placebo (controle, entra no critério):** P mais as 9 colunas com **dias de emissão embaralhados** (`multi_nwp.shuffle_days`, semente 0, a mesma permutação nas 9 colunas): o piso de ruído de somar 9 colunas.

Treino e teste no mesmo harness do NE: `operational_d1.walk_forward` (refit mensal, `fit_month_model`, alvos ≤ D−1 23:00 do primeiro dia do mês), treino a partir de **2024-03-01**, aquecimento do calibrador a partir de 2024-10-01 (não pontuado), **pontuado a partir dos dias de emissão de 2025-01-01** até o último com alvo observado. As linhas dos três braços são as mesmas: as completas nas features de A (as demais são descartadas pelo mesmo `drop_nwp_gaps` de produção), e P é re-treinado nessas linhas.

Calibração: a da produção, `CALIBRATOR["eol"]` (`mondrian_median_aci`) por `conformalize`, igual nos três braços.

### Métricas

- **Primária:** RMSE do q50 (MW), todas as horas dos dias de teste, P contra A. Ganho = 1 − RMSE(A)/RMSE(P). IC 95 % por `models.d1.block_bootstrap_skill(y, q50_A, q50_P, dia_de_emissão)` (bloco móvel de **7 dias**, 1000 sorteios, semente 0). Valor-p unilateral (H1: A melhor que P) = fração de 10 000 sorteios do mesmo bloco de 7 dias com ganho ≤ 0, com +1 no numerador e no denominador.
- **Secundárias:** CRPS **completo** (grade de 99 níveis alinhada ao intervalo entregue, `evaluation.probabilistic.dense_walk_forward` com o calibrador de produção, `crps_dense_per_obs`), ganho com IC de bloco de 7 dias; CRPS de 3 pontos (`crps_quantile`, q10/q50/q90 brutos); cobertura do intervalo calibrado de 80 % e sua largura; ganho do RMSE por metade do teste (2025-01 a 2025-12, 2026-01 em diante). Descritivas, exceto o CRPS completo, que entra na aceitação abaixo.
- **Holm:** família de promoção deste estudo com **m = 1** (uma comparação primária: A contra P no RMSE do q50 da `ne_eol`). O ajustado é o próprio p.

### Critério de aceitação (fixado aqui, aplicado mecanicamente)

O estudo é **aprovado** se, ao mesmo tempo:

1. o ganho pontual de RMSE do q50 de A contra P é **≥ 1,5 %**;
2. o IC 95 % de bloco de 7 dias do ganho **exclui 0** (limite inferior > 0) e o valor-p unilateral com Holm (m = 1) é **≤ 0,025**;
3. o **placebo** é ≈ 0: ganho pontual de RMSE contra P com módulo **< 0,5 ponto percentual** e IC 95 % que inclui 0;
4. o **CRPS completo** de A não é pior que o de P: ganho pontual ≥ 0.

Rótulos: aprovado → **candidato a sombra prospectiva** (a variante `ne_points` é criada; nada vira produção por este estudo). Não aprovado e limite superior do IC do ganho de A < 1,5 % → **rejeitado**. O resto → **inconclusivo**. Nos dois casos não aprovados, não se cria variante.

Aprovação aqui **não** promove nada: a sombra é pontuada pelo placar com `config/eval_protocol.toml` v3 (n ≥ 90 dias, DM-HLN, Holm).

### Dados e cota

Previous-runs do Open-Meteo, só `wind_speed_100m` (versões `_previous_day1` e `_previous_day2`), dos 18 pontos, para `gfs_global`, `ecmwf_ifs025` e `icon_global`, de 2024-03 até hoje. Cache incremental por mês no padrão de `scripts/nwp_cache.py`: `data/operational/nwp_cache/<modelo>/<wpNN>/<YYYY-MM>.parquet` (só o mês anterior e o corrente são refeitos em cada `sync`). Sem chave de API (camada gratuita). A cota é medida e reportada em "Resultado": requisições, dias-localização e o custo ponderado pela fórmula publicada do Open-Meteo (chamadas = localizações × max(1, variáveis/10) × max(1, dias/14), por requisição), que é uma estimativa e não um contador do servidor. Na emissão ao vivo (só se aprovado), os pontos vão agrupados em **uma requisição por rodada e modelo** (`fetch_single_run_group`).

### Fora do escopo

Tuning de pesos, de raio de célula, de número de pontos ou de regiões; outras variáveis (direção, 10 m, radiação); pesos que variam no tempo; índices para a solar; índices nas usinas (Cacimbas e Malhadinha); troca dos 3 sítios atuais; qualquer mudança em `src/models/`, `src/evaluation/`, no ledger ou em `config/eval_protocol.toml`. Execução única: um erro de código corrigido e re-executado fica registrado em "Desvios"; nada do que está acima muda depois de ver o resultado.

### Como rodar

```
PYTHONPATH=src:scripts python scripts/experiments/ne_nwp_points.py --stage fetch
PYTHONPATH=src:scripts python scripts/experiments/ne_nwp_points.py --stage evaluate
```

## Resultado

Executado em 2026-10-17 por `scripts/experiments/ne_nwp_points.py`. Ordem dos commits e dos dados (horários de Brasília):

| passo | quando | o quê |
|---|---|---|
| pré-registro | 14:34 | commit `5613695` (este documento, seção "Pré-registro"), sem nenhum dado dos pontos novos |
| dados | 14:36 a 14:39 | primeira requisição às 14:36:49, depois do commit; 3 NWPs × 18 pontos × 2024-03..2026-10, 121 s, nenhum 429 |
| execução | 14:39 a 14:48 | `--stage evaluate`; uma falha de código na primeira passada (ver "Desvios") e uma segunda passada |
| resultado | este commit | script, testes, cache dos índices e esta seção |

### Tabela

646 dias de emissão (2025-01-01 a 2026-10-11), 15 414 horas; 22 631 linhas na janela, 289 (1,3 %) fora por buraco do arquivo de NWP (limite de 3 %); 60 features em P, 69 em A.

| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS completo (MW) | ganho do CRPS completo vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |
|---|---|---|---|---|---|---|
| P, produção (GFS+IFS+ICON, 3 sítios) | 2106,875 | — | 1121,704 | — | 0,803 (0,613) | 5032,3 |
| A, P + 9 índices regionais | 1917,962 | **+8,97 %** (+3,04; +13,93) | 994,359 | +11,35 % (+6,12; +15,47) | 0,799 (0,606) | 4376,2 |
| placebo (índices com dias embaralhados) | 2106,258 | +0,03 % (−0,75; +0,78) | 1122,302 | −0,05 % (−0,74; +0,65) | 0,803 (0,619) | 5083,9 |

A contra P: valor-p unilateral 0,0012, Holm (m = 1) 0,0012; CRPS de 3 pontos +9,41 %. Por ano: 2025 +7,65 % (−0,68; +14,92), 2026 +10,90 % (+4,90; +16,94). Participação dos NWPs nos índices: GFS e ICON 100 % preenchidos, IFS 99,4 % (buracos do arquivo desde 2024-03).

### Veredito: candidato a sombra prospectiva

| critério | resultado | passou |
|---|---|---|
| ganho de RMSE ≥ 1,5 % | +8,97 % | sim |
| IC 95 % exclui 0 e p com Holm (m = 1) ≤ 0,025 | IC (+3,04; +13,93), p = 0,0012 | sim |
| placebo ≈ 0 (\|ganho\| < 0,5 p.p. e IC inclui 0) | +0,03 %, IC (−0,75; +0,78) | sim |
| CRPS completo de A não pior | +11,35 % | sim |

A cobertura de 80 % ficou em 0,799 (P: 0,803) com intervalos 13 % mais estreitos. Nada vira produção por este estudo.

Leituras e limites, sem mudar o veredito:

- O ganho é bem maior que o 2 % da evidência prévia (7 sítios, só GFS). Faz sentido físico: aqui os pontos estão onde a capacidade está (RN, sertão PI/PE, BA), enquanto os 3 sítios de produção estão em Fortaleza, Mossoró e Caetité, e o placebo (as mesmas 9 colunas com os dias trocados) dá zero, então não é ruído nem excesso de colunas. Ainda assim é desenvolvimento: o período foi visto, o limite inferior do IC de 2025 inclui 0 (−0,68 %) e o de 2026 não.
- Pesos estáticos (capacidade na entrada ≤ 2024-03-01) e 69 % da frota coberta pelos 18 pontos. A frota posterior não pesa.
- Os índices vêm do arquivo de previous-runs; ao vivo vêm da Single Runs API. A diferença entre os dois produtos já medida (IFS nos horários interpolados, 0,05 a 0,6 km/h) vale aqui também; a sombra mede o efeito real.
- Sem ensembles de usinas, sem solar, sem os braços de GFS só: não testados.

### Cota (Open-Meteo, camada gratuita, sem chave)

Medida pelo número de requisições e de dias-localização; o custo ponderado usa a fórmula publicada (localizações × max(1, variáveis/10) × max(1, dias/14)) e é uma **estimativa**, o servidor não devolve contador.

| o quê | requisições | dias-localização | chamadas ponderadas (estimativa) |
|---|---|---|---|
| histórico, 1 modelo (18 pontos, 2024-03..2026-10-19) | 54 | 17 334 | 1 238 |
| histórico, 3 modelos (única vez) | 162 | 52 002 | 3 714 |
| refit mensal (`sync_index`: mês anterior e corrente, 3 modelos) | 54 a 108 | ~2 700 | ~190 |
| emissão ao vivo (só se aprovado; 30 rodadas agrupadas, 18 pontos cada) | 30 | — | 540 |
| um mês de emissões (30 dias) | 900 | — | ~16 200 |

A emissão ao vivo usa uma requisição por rodada e modelo com os 18 pontos juntos (`fetch_single_run_group`): são 10 rodadas por modelo (as versões 1, 2 e a 3 de reserva do `select_version`), contadas simulando `live_nwp_for_issue` sem rede. Uma emissão são 540 chamadas, 5,4 % do limite de 10 000 por dia, mais a produção já em uso.

### Desvios

1. **Placebo, 1ª passada.** `shuffle_days` recebeu a janela inteira, que começa em 2019 (sem NWP antes de 2024-03); os dias sem NWP foram trocados para dentro de 2024+ e o treino recusou (`assert_nwp_complete`: 3 384 de 4 985 linhas com NaN). Correção: a janela é cortada em `NWP_TRAIN_START` antes do embaralhamento (`ne_nwp_points.py`, em `evaluate`). P e A já estavam calculados e continuam válidos: o treino só usa linhas ≥ 2024-03-01, as mesmas. Nada do pré-registro mudou.
2. **Cache.** O pré-registro dizia `<modelo>/<wpNN>/<mês>.parquet`; os 18 pontos crus são 26 MB no git. O que se commita é o índice: `data/operational/nwp_cache/<modelo>/idx_<n|c|s>/<mês>.parquet` (6,6 MB, mesmo layout); os pontos crus ficam em `data/raw/open_meteo_points/` (fora do git) e `sync_index` os baixa numa pasta temporária. O índice é o mesmo.
3. `scripts/nwp_cache.py` (fora da lista de arquivos do escopo): acréscimo compatível, o parâmetro `variables` (padrão igual ao antigo) e a chave `calls` no custo.

### Sombra `ne_points`

O veredito aprova a sombra, não a produção. Registrada em `config/shadow.toml` (eólica do NE, `techs = ["eol"]`, início **2026-10-18**), por `scripts/shadow.py`:

- **Artefato próprio** `data/operational/models/shadow/eol_points.json.gz` (sha256 `aac75dbd2179b7ab…`, mês 2026-10-01, 69 features = 60 de produção + 9 índices, treino desde 2024-03-01, `scripts/train_shadow.py --variant ne_points`), com semente `eol_points_seed.parquet` (os quantis brutos fora da amostra do braço A deste estudo) e ficha técnica em `shadow/cards/`. Passou pelo portão de promoção de produção (primeiro artefato: nada para comparar).
- **Busca ao vivo:** 18 pontos × 3 modelos, uma requisição agrupada por rodada e modelo (30 requisições, ~540 chamadas ponderadas por emissão), gravada no snapshot como `points:<modelo>`. Sem uma rodada ou com buraco num ponto, a variante não é emitida naquele dia (`::warning::`); a produção não é tocada. O índice ao vivo é o mesmo `regional_index` do treino.
- **Refit mensal** no `refit-monthly.yml` (passo próprio, `continue-on-error`, restaura só os arquivos dele e avisa): `sync_index` baixa só os meses abertos (3 modelos × 18 pontos, 54 requisições, ~190 chamadas ponderadas; medido: 882 dias-localização por modelo).
- **Testes** (`tests/scripts/test_shadow_points.py`): emitida junto da produção a partir do mesmo snapshot; produção bit a bit igual com e sem a variante (muda só o hash do snapshot); 1 requisição agrupada por rodada e modelo; sem rodada, ou com buraco, não emite e a produção segue; log write-once; replay bit a bit do snapshot e do artefato arquivado; log adulterado falha o replay; índice só dos meses abertos; ficha completa.
- Placar: `docs/results/shadow_scoreboard.md` regenerado (Holm sobre 8 comparações). Promoção só com n ≥ 90 dias prospectivos, DM-HLN e Holm, `config/eval_protocol.toml` v3.
