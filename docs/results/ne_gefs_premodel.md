# Pré-modelo de longo histórico do NOAA GEFS como feature da D+1 do NE (H105)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez: leitura de código e de documentos (`ideias_algoritmo.md`, seção I14, do levantamento de 2026-10-23; `scripts/experiments/ne_ifs_ens.py`, `ne_solar_ens.py`, `ne_solar_obs.py`, `ne_solar_kt.py`, `recency_weights.py`, `algo_gate.py`, `sol_twostage.py`, `standard_metrics.py`; `src/models/d1.py`, `src/data/operational.py`, `scripts/operational_d1.py`; `docs/results/ne_solar_obs.md`, `recency_weights.md`) e três sondas de **disponibilidade**, nenhuma ligada ao alvo:

- **O catálogo da dynamical.org** (`dynamical_catalog.get_repository("noaa-gefs-forecast-35-day")`, snapshot `Y7ZQB08D755E7A21WQB0` em 2026-10-24): 2 215 corridas diárias de 00 UTC, de 2020-10-01 a 2026-10-24; 31 membros; prazos de 3 h até 240 h a 0,25°; existem `wind_u_100m` e `wind_v_100m` (instantâneos) e `downward_short_wave_radiation_flux_surface` (`step_type = avg`, com o comentário "média do último período de 6 h (00, 06, 12, 18 UTC) ou de 3 h (03, 09, 15, 21 UTC)": **não** está desacumulada); pedaços de (1 corrida, 31 membros, 64 prazos, 17 × 16 pontos), compressão zstd em shards.
- **Os pontos de grade** mais próximos dos sítios de produção (`data.locations`): Fortaleza (−3,75; −38,50), Mossoró (−5,25; −37,25), Caetité (−14,00; −42,50), Juazeiro e Petrolina no **mesmo** ponto (−9,50; −40,50).
- **Uma leitura de teste** de duas corridas (2022-06-01 e 2022-06-02), os três campos nos quatro pontos e prazos 27..51 h: 4,5 a 6,6 s por corrida em série, sem membro ausente; a média dos membros da radiação de um ponto foi impressa (só para conferir a forma dos períodos de 3 e 6 h; nenhum valor foi comparado com a geração).

O histórico do ONS (`data/raw/ons/ne_eol` e `ne_sol`, arquivos anuais de 2019 a 2026) só teve listados o nome, as colunas e a primeira linha de cada arquivo. Nenhum modelo com GEFS foi ajustado e nenhum número de nenhum braço existe; nenhuma correlação, erro ou acurácia do GEFS foi calculada. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H105a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra** em cada série. Este estudo não declara nada.

### Origem da hipótese

- **O que a produção não vê.** O treino da D+1 começa em 2024-03-01 (`operational_d1.NWP_TRAIN_START`), porque o arquivo de NWP (Open-Meteo previous-runs) começa em 2024-01-01 (`data.sources.open_meteo.NWP_ARCHIVE_START`). O ONS tem a geração do NE desde 2019, e 2021–2023 ficam fora do treino: três anos de regimes (La Niña de 2021–2022, El Niño de 2023, secas e anos de vento forte) que a regra de domínio do `CLAUDE.md` pede para considerar (ENSO defasado de 3 a 6 meses) e que 2,5 anos de treino não cobrem.
- **A distância que sobra** (`standard_metrics.md`, H89; `external_benchmark.md`, H92): solar sem corte, NMAE 4,45 % da capacidade contra 3,95 % do ONS; eólica nas horas com corte, ~1,1 a 1,3 pp atrás do `prog` do ONS.
- **O que já foi testado e é outra coisa:** H76/H90 (IFS ENS desde 2024-04, só colunas do dia, no mesmo treino de 2024+), H87 (radiação do IFS ENS), H22/H23 (modelos de fundação). O novo aqui é **aprender com anos que a produção nunca vê**: um pré-modelo treinado só em 2021–2023, congelado, cuja previsão entra como coluna (empilhamento) no modelo de produção de 2024+.
- **Os riscos que a I14 lista**, e como o desenho os trata: (1) o GEFS não é o GFS/IFS/ICON de produção, mas o pré-modelo usa só o GEFS no treino e na aplicação (não há troca de fonte dentro dele), e o modelo de produção aprende em 2024+ quanto confiar na coluna; (2) a versão: o GEFS v12 entrou em operação em 2020-09, e o treino começa em 2021-01-01, depois dela e do início do arquivo (2020-10-01); (3) o vazamento: o pré-modelo só vê rótulos até 2023-12-31 23:00 BRT, provado por teste.

### Hipótese

**H105:** somar à receita de produção da D+1 do NE as três colunas (q0.1, q0.5, q0.9) de um pré-modelo LightGBM quantílico que só usa o GEFS (média dos membros) e o calendário, treinado uma vez com o ONS de 2021-01 a 2023-12 e congelado (G contra P), reduz o CRPS completo, e o ganho vem da previsão do próprio dia (placebo Gp).

### Séries

`ne_eol` e `ne_sol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3 (Fortaleza). Família de Holm com **m = 2**.

### Dados

- **GEFS:** `noaa-gefs-forecast-35-day` da dynamical.org (Icechunk, leitura como em `ne_ifs_ens.fetch`), a corrida de **00 UTC de D** para a emissão de D (a NOAA publica a corrida de 00 UTC por volta das 05 a 06 UTC de D, antes das 13:00 BRT; não medido aqui), prazos armazenados **27..51 h**, os 31 membros, no ponto de grade de 0,25° mais próximo de cada sítio. Corridas de **2021-01-01** até a última listada, uma por arquivo em `data/raw/gefs/runs/` do checkout principal (fora do git), baixadas por `scripts/experiments/ne_gefs_premodel.py --stage fetch`, com o snapshot id, a hora da leitura, os pontos de grade e as corridas listadas num `listing.json`; o volume baixado e o tempo de parede do download vão para a seção "Resultado".
  - Eólica: `wind_u_100m` e `wind_v_100m` em Fortaleza, Mossoró e Caetité (`TECH_SITES["eol"]`).
  - Solar: `downward_short_wave_radiation_flux_surface` nos pontos **juazeiro** (o ponto comum de Juazeiro e Petrolina) e **caetite** (`TECH_SITES["sol"]`, os pontos da H87).
- **Rede:** o estágio `fetch` só lê a dynamical.org; qualquer conexão do Python a um host do Open-Meteo é recusada (a leitura do Icechunk é feita em Rust, fora do alcance de uma guarda de socket do Python; o código do estágio não chama outro cliente). Os estágios que produzem números rodam com `NEML_NWP_OFFLINE=1` (caches de NWP como estão) e `standard_metrics._forbid_network` (toda conexão recusada).
- **Quadro e treino de produção:** o quadro de produção de cada série (`recency_weights.ne_world`, GFS + IFS + ICON), `operational_d1.walk_forward` com refit mensal (treino: `issue_date` ≥ 2024-03-01 e `target_time` ≤ `obs_cutoff(m)`), `D1QuantileModel` com `_PARAMS` sem ajuste, a entrega de `recency_weights.deliver_ne` (calibrador de produção sobre os resíduos do próprio braço, grade de 99 níveis, recorte em [0, capacidade SIGA do dia de emissão]). O quadro tem linhas desde 2019 (só o NWP é NaN antes de 2024); as linhas de 2021–2023 dele dão o rótulo `y`, o `scale` (máximo móvel de 365 dias até D−1 23:00) e o calendário do pré-modelo.

### As colunas do GEFS (fixas; parâmetros livres escolhidos com dados: 0)

Para cada (dia de emissão D, hora-alvo h de D+1), com o prazo `L = target_time (UTC) − D 00 UTC` em horas (27..50), só da corrida de 00 UTC de D:

1. **Vento:** por membro, a velocidade `√(u² + v²)` nos prazos 27, 30, …, 51 h, interpolada linearmente no tempo até L (`ne_ifs_ens.member_speeds` e `interpolate`, membro a membro); a coluna `gefs_ws_<sítio>` é a média dos membros.
2. **Radiação:** por membro, a média do bloco de 3 h (3b, 3b + 3] que contém a hora [L, L + 1) (`ne_solar_ens.block_lead`), desacumulada da média de 6 h: se a hora UTC do fim do bloco é 00, 06, 12 ou 18, `v₃(L) = 2·v(L) − v(L − 3)`; senão `v₃(L) = v(L)`; recortada em ≥ 0 (GHI nunca negativo). A coluna `gefs_sw_<ponto>` é a média dos membros.
3. **Membros:** a média usa os membros com valor finito; com menos de 16 dos 31, a coluna fica NaN. Uma corrida ausente deixa as colunas daquela emissão NaN.

### O pré-modelo (um por série, ajustado uma vez e congelado)

- **Features:** eólica: `hour`, `doy_sin`, `doy_cos`, `gefs_ws_fortaleza`, `gefs_ws_mossoro`, `gefs_ws_caetite` (6); solar: `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `gefs_sw_juazeiro`, `gefs_sw_caetite` (6). Ficam de fora, por decisão a priori: as defasagens do ONI (com três anos de treino, elas funcionam como um identificador do ano e não extrapolam), a persistência do ONS (`last_obs`, `same_hour_d1` etc., que a produção já tem) e o calendário de feriados.
- **Modelo:** `models.d1.D1QuantileModel` com `_PARAMS` (q0.1, q0.5, q0.9; alvo `y / scale`, a normalização de produção), sem parada antecipada.
- **Treino:** as linhas do quadro de produção com `issue_date` em **2021-01-01..2023-12-30**, `target_time` ≤ **2023-12-31 23:00 BRT**, `y` finito, `scale` > 0 e todas as colunas do GEFS do pré-modelo finitas. Nenhum rótulo de 2024 ou depois.
- **Saída:** em toda linha do quadro, `gefs_pre_q10`, `gefs_pre_q50` e `gefs_pre_q90` = os quantis previstos (ordenados) divididos pelo `scale` da linha, isto é, na unidade do alvo normalizado de produção; NaN onde faltar o GEFS.

### Braços (por série)

- **P** = produção recalculada, que tem de reproduzir o cache `operational_d1_preds_{eol,sol}_b_mnwp.parquet` **bit a bit** (q0.1, q0.5, q0.9 crus; |Δ| máx. 0, nenhuma linha faltante), senão o estudo para.
- **G** = P + as três colunas `gefs_pre_*` (o braço primário).
- **Gp** (placebo, regra da H90) = G com as três colunas de um dia de emissão doador do mesmo mês-calendário (`sol_twostage.placebo_days`, semente 0, as três colunas e as 24 horas de um dia juntas), no treino e na previsão.
- **G0** (descritivo) = o pré-modelo sozinho: os seus quantis × `scale` nas linhas de teste do walk-forward, entregues por `deliver_ne` como os outros braços.

### H105a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**. Linhas pontuadas: as que todos os braços entregam com realizado, intervalo e grade densa finitos (na solar, `clearsky_ghi` > 0; `pit_recal.scored_rows`).

- **Primária:** ganho de CRPS completo de G contra P, IC de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0), Holm com m = 2: uma série vale no item 1 se o limite inferior do IC de **97,5 %** for > 0; se uma série vale assim, a outra vale se o limite inferior do seu IC de **95 %** for > 0.
- **Secundárias:** G contra Gp (IC 95 %); RMSE do q50 de G contra P (`models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** G0 contra P; Gp contra P; a importância (ganho) das três colunas no último ajuste de G; a fração NaN das colunas na janela e nas linhas de treino; o número de linhas do treino do pré-modelo; o volume e o tempo do download e o snapshot id.
- **Métricas padrão contra o ONS (descritivas, a pergunta que motiva):** NMAE e NRMSE do q50 de P, G, Gp e G0 e do `val_previsao` e `val_programado` do ONS em % da capacidade SIGA da data-alvo, nas horas pontuadas, em todas, com corte e sem corte (corte do NE > 1 % da capacidade), com IC 95 % das diferenças G − P, G − ONS `prog` e P − ONS `prog`, pelas funções de `standard_metrics.py` (`ne_ons`, `siga_capacity`, `cut_state`, `score`). O `val_programado` sai depois da emissão das 13:00, com informação que a emissão não tem.
- **Opcional, só descritivo, se o tempo permitir:** na eólica, as mesmas três colunas somadas ao braço A da H50 (`ne_points`); se não rodar, o resultado diz que não rodou.

#### Portão G105 (por série; vira candidata a sombra?)

Calculado por `scripts/experiments/ne_gefs_premodel.py --stage describe`, a criar depois do commit deste registro. Vale na série s se, ao mesmo tempo:

1. G contra P: ganho de CRPS completo com o limite inferior do IC > 0 no nível de Holm acima;
2. G contra Gp: limite inferior do IC 95 % > 0;
3. item 6: ganho pontual de G contra P ≥ 0 em 2026-01-01..2026-10-12;
4. ganho pontual do RMSE do q50 de G contra P ≥ 0;
5. cobertura entregue de G em 0,80 ± 0,02 e PIT de G ≤ PIT de P + 0,01;
6. igualdade: P reproduz o cache de produção bit a bit.

Leitura: vale → candidata `ne_gefs_premodel` na série (G); não vale → descritiva. Nada é declarado por este estudo; o resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração. Nenhuma sombra antes de medir a pontualidade da dynamical.org para a corrida de 00 UTC do GEFS antes das 13:00 BRT (o estudo é retrospectivo e não a mede).

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_gefs_premodel.py`:

1. **O pré-modelo não vê 2024.** As linhas de treino do pré-modelo têm `target_time` < 2024-01-01 00:00 BRT; corromper todo `y` com `target_time` ≥ 2024-01-01 e todo o GEFS das emissões ≥ 2024-01-01 deixa o pré-modelo e as suas previsões de toda linha **idênticos** (tolerância zero).
2. **Controle vermelho permanente.** Uma versão que treina o pré-modelo com os rótulos até o corte do mês (ou até o fim do quadro) é apanhada pelo teste 1.
3. **Envenenamento do futuro no walk-forward.** Num walk-forward sintético de G, corromper o realizado depois do corte do mês m, as features (inclusive as três colunas) das emissões posteriores ao mês m e o GEFS das corridas posteriores ao último dia de emissão do mês m deixa os quantis do mês m idênticos.
4. **Só a corrida de 00 UTC de D.** As colunas de uma emissão D mudam se a corrida de D mudar e não mudam se as corridas de D+1 em diante mudarem; uma corrida depois de 00 UTC de D, ou um prazo fora de 27..50 h, levanta erro.
5. **Valores à mão.** A desacumulação (blocos de 3 h a partir das médias de 6 h), o bloco da hora, a interpolação do vento, a regra dos 16 membros e a divisão pelo `scale` batem com valores calculados à mão.
6. **Placebo.** Gp move só as três colunas, dias inteiros dentro do mês-calendário; o resto do quadro fica idêntico.
7. **A produção fica intacta:** P é `operational_d1.walk_forward` bit a bit; rodar o estudo não altera o quadro.
8. **Rede.** `describe` recusa qualquer conexão; `fetch` recusa os hosts do Open-Meteo.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a produção de cada série (P). G só entraria na família de promoção numa série se o portão valesse **e** G vencesse P no recorte 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G105; os descritivos (G0, Gp contra P, a importância, as métricas contra o ONS, o braço opcional sobre A); qualquer variante derivada depois de ver o resultado (outros prazos, outras variáveis como `total_cloud_cover_atmosphere` ou o vento a 80 m, os momentos do ensemble em vez da média, o ONI no pré-modelo, outro período de treino, refit do pré-modelo, treino conjunto em 2021+ no lugar do empilhamento, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a emissão ou o site. Não declara sombra. Não acessa a rede fora do estágio `fetch` e da dynamical.org. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_gefs_premodel.py --stage fetch
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_gefs_premodel.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_gefs_premodel.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se G vira candidata a sombra em cada série (portão G105), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_gefs_premodel.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada no `describe`.

### Download do GEFS (dynamical.org)

- Conjunto `noaa-gefs-forecast-35-day` (versão 0.2.0), snapshot Icechunk `Y7ZQB08D755E7A21WQB0` (listado em 2026-10-24T21:27:39 UTC): 2215 corridas de 00 UTC, 2020-10-01..2026-10-24. Snapshots gravados nos arquivos lidos: `Y7ZQB08D755E7A21WQB0`; datas de leitura 2026-10-24.
- Pontos de grade (0,25°): fortaleza (-3.75; -38.50), 3.1 km; mossoro (-5.25; -37.25), 12.0 km; caetite (-14.00; -42.50), 7.0 km; juazeiro (-9.50; -40.50), 11.1 km.
- 2123 corridas armazenadas (2021-01-01..2026-10-24), 27.6 MB em disco (parquet, só os 4 pontos, prazos 27..51 h, 31 membros, 3 campos). Download: 2123 corridas em 1 sessão(ões), 28.9 min de parede com 8 leituras em paralelo, 0 falhas. Volume: 5.86 MB por corrida (`--stage volume`: 20 corridas relidas em série em 52 s, diferença do contador de 64 bits das interfaces, `netstat -ib`, menos a taxa ociosa medida antes, 5.2 kB/s), isto é, cerca de **12.4 GB** para as 2123 corridas (estimativa; o contador do `psutil` gravado no `fetch_log.json` não serve: o do macOS dá a volta em 4 GiB)

### NE eólica

- Pré-modelo: features `hour`, `doy_sin`, `doy_cos`, `gefs_ws_fortaleza`, `gefs_ws_mossoro`, `gefs_ws_caetite`; 26 256 linhas de treino em 1094 dias de emissão, alvos 2021-01-02 00:00..2023-12-31 23:00; linhas de 2021–2023 sem GEFS completo: 0.00 %.
- P contra o cache de produção: 17 622 linhas, 0 faltantes, max |Δ| = 0.00e+00 → reproduz.
- 15 414 horas pontuadas em 646 dias de emissão; 60 features em P e 63 em G e Gp. Fração NaN das colunas na janela: `gefs_pre_q10` 0.00 %, `gefs_pre_q50` 0.00 %, `gefs_pre_q90` 0.00 %; no treino do último ajuste de G (22 343 linhas): `gefs_pre_q10` 0, `gefs_pre_q50` 0, `gefs_pre_q90` 0.
- Carga média (1, 5, 15 min) no início 2.6, 3.6, 3.9 e no fim 5.5, 4.3, 4.1.

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 0,803 | 5032 | 0,0380 |
| G | 1125.4 | 2122.3 | 0,620 | 0,801 | 0,801 | 5072 | 0,0400 |
| Gp | 1119.1 | 2102.2 | 0,620 | 0,804 | 0,804 | 5028 | 0,0377 |
| G0 | 1700.3 | 3704.7 | 0,633 | 0,807 | 0,807 | 6663 | 0,0620 |

| comparação | CRPS (IC 97,5 %) | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |
|---|---|---|---|---|---|---|
| G vs P | -0,33 % [-3,81; +2,55] | -0,33 % [-3,38; +2,22] | -0,73 % [-4,49; +2,52] | +0,23 % | -1,11 % [-4,15; +2,46] | -0,17 % [-3,66; +4,00] |
| G vs Gp | -0,56 % [-3,94; +2,48] | -0,56 % [-3,44; +2,18] | -0,96 % [-4,41; +2,16] | -0,07 % | -1,25 % [-4,27; +2,56] | -0,64 % [-4,08; +3,80] |
| Gp vs P | +0,23 % [-0,64; +1,10] | +0,23 % [-0,57; +0,97] | +0,22 % [-0,64; +1,04] | +0,30 % | +0,13 % [-1,07; +1,09] | +0,47 % [-0,79; +1,44] |
| G0 vs P | -51,58 % [-60,81; -42,35] | -51,58 % [-59,77; -43,35] | -75,84 % [-86,27; -65,28] | -46,84 % | -58,27 % [-69,27; -45,80] | -80,45 % [-94,04; -65,28] |

Portão G105 em `ne_eol`:

- 1 G contra P com IC > 0 (Holm m = 2: 97,5 %, ou 95 % se a outra série vale a 97,5 %): não vale
- 2 G contra Gp com IC 95 % > 0: não vale
- 3 item 6: ganho de G contra P em 2026 ≥ 0: não vale
- 4 RMSE do q50 de G contra P ≥ 0: não vale
- 5 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01: vale
- 6 P bit a bit com o cache: vale

**NE eólica: G105 não vale** → descritiva. Item 6 da política (recorte 2026, contra P): CRPS -1,11 % [-4,15; +2,46], RMSE -0,17 % [-3,66; +4,00]; entraria na família: não.

Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, horas pontuadas): NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.

| horas | dias | métrica | P | G | Gp | G0 | ONS prev | ONS prog | G − P | G − prog | P − prog |
|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 5,08 [4,85; 5,35] | 5,10 [4,81; 5,41] | 5,07 [4,82; 5,35] | 8,65 [8,19; 9,16] | 5,71 [5,32; 6,14] | 3,61 [3,42; 3,80] | +0,02 [-0,13; +0,17] | +1,49 [+1,17; +1,85] | +1,47 [+1,22; +1,75] |
| todas | 644 | NRMSE | 6,61 [6,30; 6,96] | 6,66 [6,25; 7,15] | 6,60 [6,28; 6,97] | 11,58 [10,95; 12,28] | 8,12 [7,47; 8,74] | 4,75 [4,49; 4,99] | +0,05 [-0,16; +0,32] | +1,91 [+1,43; +2,42] | +1,86 [+1,50; +2,22] |
| com corte | 602 | NMAE | 4,82 [4,56; 5,14] | 4,97 [4,64; 5,37] | 4,83 [4,56; 5,15] | 9,76 [9,26; 10,27] | 6,31 [5,81; 6,84] | 3,24 [3,07; 3,42] | +0,15 [-0,01; +0,33] | +1,73 [+1,38; +2,14] | +1,59 [+1,29; +1,91] |
| com corte | 602 | NRMSE | 6,39 [6,01; 6,78] | 6,59 [6,09; 7,17] | 6,39 [6,01; 6,80] | 12,93 [12,27; 13,62] | 9,04 [8,34; 9,79] | 4,26 [4,04; 4,51] | +0,20 [-0,07; +0,51] | +2,33 [+1,79; +2,94] | +2,13 [+1,71; +2,56] |
| sem corte | 461 | NMAE | 5,64 [5,33; 5,99] | 5,38 [5,04; 5,77] | 5,59 [5,25; 5,96] | 6,30 [5,90; 6,78] | 4,43 [4,14; 4,69] | 4,40 [4,11; 4,66] | -0,26 [-0,50; -0,00] | +0,98 [+0,61; +1,40] | +1,24 [+0,89; +1,65] |
| sem corte | 461 | NRMSE | 7,06 [6,67; 7,47] | 6,81 [6,38; 7,28] | 7,03 [6,63; 7,46] | 7,97 [7,45; 8,57] | 5,69 [5,29; 6,04] | 5,67 [5,26; 6,02] | -0,25 [-0,56; +0,06] | +1,15 [+0,71; +1,69] | +1,39 [+0,98; +1,92] |

Horas por estado de corte: com 10464, sem 4950, sem dado 0. Importância (ganho, três quantis) no último ajuste de G (mês 2026-10-01, 63 colunas): `gefs_pre_q10` 13.6 % (posição 1), `gefs_pre_q50` 8.2 % (posição 3), `gefs_pre_q90` 8.0 % (posição 4); as oito maiores: `gefs_pre_q10` 13.6 %, `same_hour_d1` 13.4 %, `gefs_pre_q50` 8.2 %, `gefs_pre_q90` 8.0 %, `doy_sin` 4.5 %, `dow` 3.4 %, `same_hour_d7` 3.1 %, `doy_cos` 3.0 %.

### NE solar

- Pré-modelo: features `hour`, `clearsky_ghi`, `doy_sin`, `doy_cos`, `gefs_sw_juazeiro`, `gefs_sw_caetite`; 26 256 linhas de treino em 1094 dias de emissão, alvos 2021-01-02 00:00..2023-12-31 23:00; linhas de 2021–2023 sem GEFS completo: 0.00 %.
- P contra o cache de produção: 17 622 linhas, 0 faltantes, max |Δ| = 0.00e+00 → reproduz.
- 7 738 horas pontuadas em 646 dias de emissão; 60 features em P e 63 em G e Gp. Fração NaN das colunas na janela: `gefs_pre_q10` 0.00 %, `gefs_pre_q50` 0.00 %, `gefs_pre_q90` 0.00 %; no treino do último ajuste de G (22 343 linhas): `gefs_pre_q10` 0, `gefs_pre_q50` 0, `gefs_pre_q90` 0.
- Carga média (1, 5, 15 min) no início 5.2, 4.3, 4.1 e no fim 5.6, 4.6, 4.3.

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| G | 494.7 | 940.0 | 0,489 | 0,800 | 0,800 | 2248 | 0,0134 |
| Gp | 499.3 | 943.9 | 0,487 | 0,800 | 0,800 | 2279 | 0,0071 |
| G0 | 848.6 | 2012.4 | 0,714 | 0,798 | 0,798 | 3197 | 0,0803 |

| comparação | CRPS (IC 97,5 %) | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |
|---|---|---|---|---|---|---|
| G vs P | +0,06 % [-1,23; +1,37] | +0,06 % [-0,98; +1,22] | -0,25 % [-1,60; +1,10] | +0,00 % | +0,12 % [-1,40; +1,40] | -0,18 % [-2,06; +1,45] |
| G vs Gp | +0,91 % [-0,21; +2,12] | +0,91 % [-0,06; +1,94] | +0,42 % [-0,63; +1,55] | +0,75 % | +1,09 % [-0,10; +2,80] | +0,72 % [-0,60; +2,41] |
| Gp vs P | -0,86 % [-1,98; +0,22] | -0,86 % [-1,87; +0,07] | -0,68 % [-1,76; +0,18] | -0,76 % | -0,98 % [-2,73; +0,03] | -0,90 % [-2,78; +0,10] |
| G0 vs P | -71,43 % [-84,98; -58,69] | -71,43 % [-83,52; -60,46] | -114,63 % [-129,40; -100,04] | -70,58 % | -72,47 % [-89,06; -56,15] | -113,19 % [-132,16; -92,40] |

Portão G105 em `ne_sol`:

- 1 G contra P com IC > 0 (Holm m = 2: 97,5 %, ou 95 % se a outra série vale a 97,5 %): não vale
- 2 G contra Gp com IC 95 % > 0: não vale
- 3 item 6: ganho de G contra P em 2026 ≥ 0: vale
- 4 RMSE do q50 de G contra P ≥ 0: não vale
- 5 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01: vale
- 6 P bit a bit com o cache: vale

**NE solar: G105 não vale** → descritiva. Item 6 da política (recorte 2026, contra P): CRPS +0,12 % [-1,40; +1,40], RMSE -0,18 % [-2,06; +1,45]; entraria na família: não.

Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, horas pontuadas): NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.

| horas | dias | métrica | P | G | Gp | G0 | ONS prev | ONS prog | G − P | G − prog | P − prog |
|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 6,71 [6,41; 7,05] | 6,70 [6,36; 7,04] | 6,77 [6,45; 7,12] | 13,67 [12,75; 14,66] | 12,67 [11,72; 13,63] | 5,96 [5,70; 6,30] | -0,02 [-0,11; +0,07] | +0,74 [+0,40; +1,01] | +0,76 [+0,40; +1,02] |
| todas | 644 | NRMSE | 9,03 [8,58; 9,52] | 9,05 [8,53; 9,59] | 9,09 [8,61; 9,60] | 19,29 [18,16; 20,43] | 18,22 [16,99; 19,38] | 8,07 [7,68; 8,54] | +0,02 [-0,11; +0,14] | +0,98 [+0,51; +1,37] | +0,96 [+0,50; +1,33] |
| com corte | 618 | NMAE | 7,62 [7,23; 8,04] | 7,60 [7,18; 8,05] | 7,64 [7,24; 8,09] | 17,31 [16,21; 18,42] | 16,17 [15,10; 17,21] | 6,73 [6,38; 7,19] | -0,03 [-0,13; +0,09] | +0,86 [+0,40; +1,27] | +0,89 [+0,40; +1,29] |
| com corte | 618 | NRMSE | 9,88 [9,34; 10,47] | 9,91 [9,32; 10,59] | 9,92 [9,35; 10,53] | 22,47 [21,21; 23,61] | 21,28 [20,04; 22,39] | 8,86 [8,35; 9,45] | +0,03 [-0,12; +0,18] | +1,06 [+0,43; +1,59] | +1,03 [+0,42; +1,52] |
| sem corte | 626 | NMAE | 4,45 [3,99; 4,83] | 4,45 [4,01; 4,80] | 4,59 [4,14; 4,96] | 4,59 [4,23; 4,98] | 3,95 [3,65; 4,26] | 4,02 [3,70; 4,35] | +0,00 [-0,12; +0,10] | +0,43 [+0,11; +0,65] | +0,43 [+0,13; +0,68] |
| sem corte | 626 | NRMSE | 6,43 [5,89; 6,85] | 6,40 [5,87; 6,78] | 6,56 [6,00; 6,94] | 6,46 [6,04; 6,94] | 5,52 [5,15; 5,90] | 5,64 [5,24; 6,05] | -0,03 [-0,22; +0,12] | +0,76 [+0,29; +1,06] | +0,79 [+0,33; +1,15] |

Horas por estado de corte: com 5518, sem 2220, sem dado 0. Importância (ganho, três quantis) no último ajuste de G (mês 2026-10-01, 63 colunas): `gefs_pre_q10` 4.4 % (posição 3), `gefs_pre_q50` 6.5 % (posição 2), `gefs_pre_q90` 0.3 % (posição 14); as oito maiores: `same_hour_d1` 71.2 %, `gefs_pre_q50` 6.5 %, `gefs_pre_q10` 4.4 %, `doy_sin` 4.2 %, `nwp_ifs_shortwave_radiation_next_juazeiro` 2.5 %, `same_hour_d7` 2.2 %, `clearsky_ghi` 1.7 %, `nwp_icon_shortwave_radiation_next_juazeiro` 1.0 %.

### Portão G105

| item | NE eólica | NE solar |
|---|---|---|
| 1 G contra P com IC > 0 (Holm m = 2: 97,5 %, ou 95 % se a outra série vale a 97,5 %) | não vale | não vale |
| 2 G contra Gp com IC 95 % > 0 | não vale | não vale |
| 3 item 6: ganho de G contra P em 2026 ≥ 0 | não vale | vale |
| 4 RMSE do q50 de G contra P ≥ 0 | não vale | não vale |
| 5 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01 | vale | vale |
| 6 P bit a bit com o cache | vale | vale |

**Resultado de G105:** NE eólica **não vale** (descritiva); NE solar **não vale** (descritiva). Nada é declarado por este estudo; nenhuma sombra antes de medir a pontualidade da corrida de 00 UTC do GEFS na dynamical.org antes das 13:00 BRT.

<!-- G105 {"cells": {"eol": {"family": false, "holds": false, "items": {"1_vs_P": false, "2_placebo": false, "3_item6": false, "4_rmse": false, "5_calib": true, "6_equality": true}, "label": "descritiva"}, "sol": {"family": false, "holds": false, "items": {"1_vs_P": false, "2_placebo": false, "3_item6": true, "4_rmse": false, "5_calib": true, "6_equality": true}, "label": "descritiva"}}, "holds": false} -->

- O braço opcional (as três colunas sobre o braço A da H50, `ne_points`) **não rodou**.
- Determinismo: uma segunda execução do `describe` (mesmo código, logo depois) gravou os 10 parquets de saída (`raw_{eol,sol}_{P,G,Gp,G0}`, `pre_{eol,sol}`) byte a byte iguais aos da primeira, e o `gate.json` igual fora a carga média; este texto é o da primeira.
- Proveniência: código `a57f43720c07` (script sem alteração local: vale), lightgbm 4.7.0, pandas 3.0.6, numpy 2.5.4, `OMP_NUM_THREADS` = 3.

### Leitura (descritiva, escrita à mão depois dos números; não é veredito)

1. **Nenhuma série passa.** Na eólica, G contra P perde −0,33 % de CRPS com um IC largo (97,5 % [−3,81; +2,55]), perde −1,11 % em 2026 e −0,73 % de RMSE; o placebo Gp, que só embaralha dias, fica em +0,23 % contra P. Na solar, G contra P é nulo (+0,06 % [−1,23; +1,37]; RMSE −0,25 %).
2. **A eólica usa muito as colunas, e o que elas carregam é o regime sem corte.** No último ajuste de G, `gefs_pre_q10` é a coluna de maior ganho (13,6 %, acima de `same_hour_d1`) e as três somam ~30 %. O pré-modelo aprendeu em 2021–2023, quando quase não havia corte: sozinho (G0), ele superestima (P(y ≤ q50) 0,633) e perde −52 % de CRPS. Nas horas sem corte, G erra menos que P (NMAE −0,26 pp [−0,50; −0,00]); nas horas com corte, erra mais (+0,15 pp [−0,01; +0,33]), e as horas com corte são 68 % das pontuadas. É a mesma divisão que a H78 e a H81 viram: o que falta à eólica do NE é prever o corte, não o vento.
3. **Na solar, o GEFS de longo histórico não acrescenta.** Sem corte, o pré-modelo sozinho chega a NMAE 4,59 % contra 4,45 % de P (o ONS `prev` faz 3,95 %), e G não muda P (4,45 %): a informação de nuvem que ele traz já está nas três NWP de produção e em `same_hour_d1` (71 % do ganho).
4. Recomendação: descartar o empilhamento do pré-modelo GEFS como candidato. Se o Tier 1 quiser aproveitar 2021–2023, o desenho que a leitura 2 sugere é outro registro: o pré-modelo como previsão do **potencial** (sem corte) combinada com um modelo do corte (a linha da H78/H81), e não como coluna livre de um modelo que aprende a geração realizada.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número desta hipótese (nenhum pré-modelo foi ajustado com dado real e nenhum braço rodou; o download do GEFS estava em curso e só os seus contadores de NaN por corrida foram vistos, todos 0,000). A seção "## Pré-registro" não muda (sha256 `a55c1dfce279…305261b`). São leituras que o texto deixou ao código; nenhuma muda o método, os braços, as métricas ou o portão.

1. **Teste 1, "as suas previsões de toda linha idênticas".** Corromper o GEFS das emissões ≥ 2024-01-01 muda, por construção, as entradas dessas linhas; o teste compara o pré-modelo ajustado no quadro limpo e no envenenado (as árvores dos três quantis, `model_to_string`, e as previsões dos dois **sobre o quadro limpo**), que têm de ser idênticos.
2. **Mutantes** (cada um deixa `tests/experiments/test_ne_gefs_premodel.py` vermelho; o código foi restaurado depois, 18 testes verdes): M1 sem o corte de 2023-12-31 nas linhas do pré-modelo (3 falhas); M2 a corrida de D+1 lida passando pela checagem da corrida (apanhado pela checagem dos prazos 27..50 h: 1 falha e 11 erros); M3 sem a desacumulação (2); M4 sem a regra dos 16 membros (1); M5 sem a divisão pelo `scale` (1); M6 placebo identidade (1); M7 guarda do `fetch` inerte (1); M8 bloco da hora deslocado de um (1); M9 Holm sem o nível de 97,5 % (1).
3. **Volume do download.** O volume lido pelo Icechunk (Rust) não é exposto ao Python. O contador de bytes da interface gravado pelo `fetch` (`psutil`) **não serve**: no macOS ele dá a volta em 4 GiB (deu 0,25 GB para 2 123 corridas). O volume sai de `--stage volume` (acrescentado depois do download, antes de qualquer número): 20 corridas espalhadas relidas em série, a diferença do contador de 64 bits das interfaces (`netstat -ib`) menos a taxa ociosa medida nos 20 s anteriores, dividida pelas corridas; o total é essa média × o número de corridas baixadas (estimativa). O tempo de parede é o do `fetch` e o tamanho em disco o das corridas armazenadas.
4. **Pontos.** Juazeiro e Petrolina caem no mesmo ponto de 0,25° (−9,50; −40,50), escolhido pelo centro dos dois sítios; Caetité é ao mesmo tempo sítio eólico e ponto solar. As corridas guardam u, v e a radiação nos quatro pontos (o vento de Juazeiro e a radiação de Fortaleza e Mossoró ficam sem uso).
5. **Linhas do G0.** O G0 é pontuado nas mesmas linhas dos outros braços; o estudo para se alguma linha do walk-forward ficar sem as colunas do pré-modelo (nenhuma corrida pode faltar na janela).
6. **Braço opcional** (as três colunas sobre A da H50): não rodou.
