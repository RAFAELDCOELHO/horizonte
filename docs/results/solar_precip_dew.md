# Precipitação e ponto de orvalho dos 3 NWPs na solar do NE (D+1)

## Pré-registro

Escrito em 2026-10-18 **antes** de baixar qualquer precipitação ou ponto de orvalho e antes de rodar qualquer braço desta hipótese. Evidência de **desenvolvimento** (2025-01..2026-10-12 já visto, `config/eval_protocol.toml` v3, `usable_for_promotion = false`); a promoção só vem do placar prospectivo. Hipótese H54 do `docs/results/hypothesis_ledger.md`, irmã da H53 (`docs/results/ne_solar_points.md`): o harness, os braços, as métricas, o critério e a família de Holm (**`solar_nwp`, m = 2**) são os de lá, repetidos na íntegra abaixo no que muda.

### Hipótese

O modelo de produção da solar do NE vê, por sítio e por NWP, GHI, nuvem, temperatura, vento a 100 m e GHI do rótulo seguinte. Somar **precipitação** (`precipitation`) e **ponto de orvalho** (`dew_point_2m`) dos mesmos 3 NWPs (GFS, IFS 0,25°, ICON) nos mesmos 3 sítios (Juazeiro, Petrolina, Caetité) reduz o RMSE do q50 de dia do D+1 em pelo menos 1,5 %. A física: a chuva marca a nuvem convectiva que o `cloud_cover` e o GHI do NWP erram em quantidade, e o ponto de orvalho (com a temperatura que já está lá) dá a umidade e a base da nuvem. H0: as duas variáveis não trazem informação além das atuais.

**Precedente contrário, declarado.** A H33 (`docs/results/advanced_d1.md`) somou colunas brutas extras (vento a 10 m, direção, pressão, umidade) à eólica das usinas e foi rejeitada: +0,30 % sobre a produção e −0,85 % sobre o modelo regularizado, com 5 mil linhas de treino, e a leitura foi que "qualquer coluna a mais é variância". Aqui o treino tem 2,5 anos (~15 mil linhas de dia por modelo) e a variável é de outra natureza (nuvem, não vento), mas o prior é de que **colunas brutas extras não ajudam**; o placebo e o limiar de 1,5 % existem para isso. Nenhuma coluna de precipitação ou orvalho foi calculada, olhada ou treinada antes deste registro. Única coisa buscada antes: um teste de existência (6 requisições, 2 dias de 2024-03 e 2 de 2026-10, Juazeiro, os 3 NWPs): as colunas `precipitation_previous_day1/2` e `dew_point_2m_previous_day1/2` existem nos três; o IFS tinha 25 % de buraco no `dew_point_2m_previous_day2` nos 2 dias de 2024-03 (olhado só para saber se existem, não para escolher nada).

### Série

Só `ne_sol` (alvo D+1 00–23 h, emissão em D às 13:00 BRT, observações até D−1 23:00).

### Features

Por NWP `m ∈ {GFS, IFS, ICON}` e sítio `s ∈ {juazeiro, petrolina, caetite}` (`TECH_SITES["sol"]`), duas colunas, **na hora-alvo, sem deslocamento**: `nwp_[<tag>_]precipitation_<s>` e `nwp_[<tag>_]dew_point_2m_<s>`. **18 colunas** novas (3 × 3 × 2). Mesmo mecanismo da produção: `NwpSpec` por NWP, versão da rodada escolhida por `select_version` (emissão D 13:00 BRT, atraso de publicação de 8 h), `assert_point_in_time`, proveniência. A precipitação do Open-Meteo é a soma da hora que **termina** no rótulo, como o GHI; o deslocamento de 1 h (`_next`) **não** é testado aqui. Sem transformação (nada de log da chuva, indicador de chuva, depressão do ponto de orvalho): colunas brutas. Buraco numa hora e versão = NaN, nada preenchido; vale a regra `MAX_DROPPED_SHARE` de 3 % do `drop_nwp_gaps` e, se for violada, o teste fica `BLOCKED` por buraco de dados.

### Braços, métricas, critério e Holm

Idênticos à H53: **P** (produção), **A** (P + as 18 colunas) e **placebo** (P + as 18 com dias de emissão embaralhados, `shuffle_days`, semente 0); treino desde 2024-03-01, aquecimento 2024-10, pontuação de 2025-01-01 em diante; calibrador `mondrian_median_aci_sunrise`; métricas sobre as horas de dia (`clearsky_ghi > 0`); RMSE do q50 como primária; IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0); p unilateral por 10 000 sorteios; CRPS completo de 99 níveis; cobertura; ganho por ano. **Critério** (todos ao mesmo tempo): (1) ganho pontual ≥ 1,5 %; (2) limite inferior do IC > 0 e p unilateral com Holm (família `solar_nwp`, m = 2) ≤ 0,025; (3) placebo com |ganho| < 0,5 p.p. e IC que inclui 0; (4) CRPS completo de A não pior (ganho ≥ 0); (5) cobertura de 80 % calibrada de A em 0,80 ± 0,03; (6) ganho pontual > 0 em 2025 e em 2026, cada um isolado (ressalva escrita se o IC de um ano incluir 0). Rótulos: aprovado → **candidato a sombra prospectiva**; não aprovado e limite superior do IC < 1,5 % → **rejeitado**; o resto → **inconclusivo**. Aprovação aqui não promove nada nem cria variante.

### Dados e cota

`precipitation` e `dew_point_2m` (versões 1 e 2; 4 colunas por requisição), 3 sítios × 3 NWPs, de 2024-03-01 até hoje + 2 dias, uma requisição por ano e par, sem chave. Cache: `data/raw/open_meteo_extra/<modelo>/<sítio>/<YYYY-MM>.parquet`, retomável como na H53. Custo publicado ≈ 68,9 chamadas ponderadas por par × 9 pares = **≈ 620 chamadas** (27 requisições), mais as 6 do teste de existência. Mesmo orçamento do dia da H53 (≤ 4 000 no total), mesma regra de parada. Os intervalos de validade das duas variáveis (precipitação 0 a 300 mm, ponto de orvalho −40 a 40 °C) são declarados no script, porque o validador de `src/data/sources/open_meteo.py` não os tem e esse arquivo não é editado aqui.

### Fora do escopo

Outras variáveis, transformações, deslocamentos de hora, índices regionais de precipitação, o AIFS, a sombra. Execução única; desvios ficam em "Desvios".

### Como rodar

```
PYTHONPATH=src:scripts python scripts/experiments/ne_solar_points.py --stage fetch-h54
PYTHONPATH=src:scripts python scripts/experiments/ne_solar_points.py --stage evaluate --hyp h54
PYTHONPATH=src:scripts python scripts/experiments/ne_solar_points.py --stage report
```

## Resultado

Executado em 2026-10-18 por `scripts/experiments/ne_solar_points.py`, depois da H53 (mesma família de Holm).

| passo | quando | o quê |
|---|---|---|
| teste de existência | antes do pré-registro | 6 requisições, Juazeiro, 3 NWPs × 2 janelas de 3 dias: as colunas existem |
| pré-registro | 17:55:45 | sha256 da seção "Pré-registro" `170b4a3c6a11ab55ea36aaf5081f87cf002d8a2c87c2c4ad3af7992f97b1a47b` (de "## Pré-registro" até antes de "## Resultado") |
| dados | 18:02 | 3 sítios × 3 NWPs × 2024-03..2026-10, 27 requisições (primeiro arquivo gravado 18:02:06, depois do pré-registro), nenhum 429 |
| execução | 18:05 a 18:08 | `--stage evaluate --hyp h54`, uma passada |

**Desvio de processo:** igual ao da H53 (nenhum commit nesta tarefa; a ordem é provada pelo sha256 e pela hora).

### Tabela

646 dias (2025-01-01 a 2026-10-11), 7 738 horas de dia; 22 631 linhas na janela, 289 (1,3 %) fora por buraco (as mesmas da H53: o buraco vem das colunas de produção); 60 features em P, 78 em A. Preenchimento: GFS 100 %, IFS 99,4 % (orvalho, versão 1) a 100 %, ICON 99,7 %.

| braço | RMSE q50 de dia (MW) | ganho de RMSE vs P (IC 95 %) | CRPS completo de dia (MW) | ganho do CRPS completo vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) | RMSE 24 h (MW) |
|---|---|---|---|---|---|---|---|
| P, produção | 937,616 | — | 495,017 | — | 0,800 (0,739) | 2244,2 | 664,704 |
| A, P + 18 colunas (precipitação e orvalho) | 947,119 | **−1,01 %** (−2,25; +0,16) | 497,876 | −0,58 % (−1,45; +0,28) | 0,801 (0,738) | 2268,6 | 671,431 |
| placebo (colunas novas com dias embaralhados) | 945,519 | −0,84 % (−1,69; +0,02) | 497,730 | −0,55 % (−1,32; +0,20) | 0,799 (0,739) | 2264,6 | 670,298 |

A contra P: valor-p unilateral 0,9590, Holm (m = 2) 0,9590; CRPS de 3 pontos −0,31 %. Por ano: 2025 −0,62 % (−2,23; +1,00), 2026 −1,44 % (−3,05; +0,35).

### Veredito: rejeitado

| critério | resultado | passou |
|---|---|---|
| 1. ganho de RMSE de dia ≥ 1,5 % | −1,01 % | não |
| 2. IC 95 % exclui 0 e p com Holm (m = 2) ≤ 0,025 | IC (−2,25; +0,16), p Holm = 0,959 | não |
| 3. placebo ≈ 0 | −0,84 % (módulo ≥ 0,5 p.p.) | não |
| 4. CRPS completo de A não pior | −0,58 % | não |
| 5. cobertura de A em 0,80 ± 0,03 | 0,801 | sim |
| 6. ganho > 0 em 2025 e em 2026 | −0,62 % e −1,44 % | não |

O limite superior do IC do ganho (+0,16 %) está abaixo de 1,5 %: os dados excluem um ganho de 1,5 %. **Rejeitado.**

Leituras e limites:

- O resultado repete a H33: colunas brutas extras pioram. O braço A e o placebo (as mesmas 18 colunas sem informação) perdem juntos, A −1,01 % e placebo −0,84 %, a diferença entre os dois é ~0,2 p.p. dentro do ruído. O custo de somar 18 colunas ao modelo de produção é de cerca de 1 % de RMSE e a precipitação e o orvalho não pagam por ele. O critério 3 falha aqui por esse motivo (o placebo não é ≈ 0 porque o piso de ruído dessa quantidade de colunas é negativo), o que não muda o rótulo: o critério 1 e o limite superior do IC já rejeitam.
- Não é prova de que a chuva e o orvalho não ajudam em outra forma (indicador de chuva, índice regional, depressão do ponto de orvalho): só que 18 colunas brutas, como estão, não passam. Transformações e índices regionais ficaram fora do escopo.
- O buraco do IFS no orvalho na 2ª versão (25 % nos 2 dias de 2024-03 do teste de existência) não se repete no arquivo inteiro (99,9 %).

### Cota

Ver a tabela da H53 (`ne_solar_points.md`): 27 requisições, 620 chamadas ponderadas (estimativa).

### Desvios

Nenhum do pré-registro. O validador de `src/data/sources/open_meteo.py` não tem faixa para `precipitation` e `dew_point_2m`; o script as declara com `VARIABLE_RANGES.setdefault` (0 a 300 mm; −40 a 40 °C), como o pré-registro avisou.

### Sombra

Não aplicável: rejeitada.
