# Referência forte: regressão quantílica linear contra o modelo de produção (H57)

## Pré-registro

Escrito e congelado em 2026-10-18 **antes** de qualquer número de acurácia da referência (o único dado visto antes foi o tempo de um ajuste de regressão quantílica em dados sintéticos e a conferência de que os quadros reconstruídos dos caches têm as mesmas linhas e o mesmo `y` dos caches de produção). Tudo abaixo vale como **descrição**: o período 2025-01..2026-10-12 já foi visto por vários estudos (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`). Este estudo não promove nada, não cria variante da sombra e não altera o protocolo congelado. Hipótese H57 do `docs/results/hypothesis_ledger.md`.

### Por que existe

Os skills publicados em `docs/results/probabilistic_eval.md` são contra a persistência, a climatologia hora × mês e o NWP cru com isotônica. São referências fracas: um modelo que só soubesse transformar o NWP em potência já as bateria. A pergunta de um revisor externo é se o LightGBM com conformal, o conjunto das eólicas das usinas e o resto da maquinaria ganham de um modelo **simples e forte** com a mesma informação. Esta é a referência que faltava.

### Hipótese (descritiva)

H0: o CRPS completo do modelo entregue em produção não é menor que o de uma regressão quantílica linear por hora, com as mesmas variáveis, o mesmo treino mensal e o mesmo calibrador conformal. Não há limiar de ganho: o objetivo é medir a distância, não aprovar.

### Séries e janela

As 4 séries do protocolo: `ne_sol`, `ne_eol`, `cacimbas`, `malhadinha`. Emissão em D às 13:00 BRT, alvo D+1 00 a 23 h, observações até D-1 23:00, UTC-3. Treino a partir de **2024-03-01** (`NWP_TRAIN_START`), aquecimento do conformal a partir de 2024-10-01 (não pontuado), **pontuado nos dias de emissão de 2025-01-01 a 2026-10-12** (`holdout.development`). Refit mensal: o modelo de um mês usa só alvos <= D-1 23:00 do primeiro dia de emissão do mês (`operational_d1.fit_month_model`, `data.operational.obs_cutoff`).

### Modelo de produção (P)

O que `scripts/eval_report.py` já pontua em `probabilistic_eval.md`: para o NE, o LightGBM quantílico multi-NWP (cache `operational_d1_preds_mnx_<série>_multi`); para as usinas, `data/operational/plants/calib_seed_<usina>.parquet` (LightGBM com a receita das eólicas, correção de viés e conjunto de produção), tudo passado pelo calibrador de produção `CALIBRATOR[tech]` por `evaluation.probabilistic.dense_walk_forward`. **Teste de reprodução (parte do critério):** o CRPS completo de P, dividido pela capacidade da série, tem de bater com a tabela de `probabilistic_eval.md` (NE solar 0,0619, NE eólica 0,0374, Cacimbas 0,1126, Malhadinha 0,1153) com diferença absoluta < 0,0005 em cada série. Se não bater, o estudo para e o desvio é investigado antes de qualquer conclusão.

### Referência forte (R)

Regressão quantílica linear, **uma por hora-alvo** (0 a 23) e por nível τ em {0,1; 0,5; 0,9}, `sklearn.linear_model.QuantileRegressor(solver="highs")` (já instalado; nada novo é instalado). Alvo: `y / scale` (a mesma normalização do LightGBM de produção; `scale` = pico dos 365 dias anteriores). Variáveis:

- as `BASE_FEATURES` de `scripts/operational_d1.py`, menos `hour` (cada hora tem o seu modelo): `clearsky_ghi`, `doy_sin`, `doy_cos`, `dow` (6 indicadoras: `dow` = 1..6 contra `dow` = 0), `hol_today`, `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7` (as quatro em MW, divididas por `scale`), `kt_d1` e as 4 defasagens do ONI (3 a 6 meses);
- **todas** as colunas `nwp_*` que o modelo de produção da série usa (GFS, IFS e ICON; NE: 3 sítios; usinas: o sítio da usina; 5 variáveis cada). A lista vem do próprio quadro de produção, sem seleção.

Sem vazamento: o quadro vem de `operational_d1.build_frames`/`_multi_frames` (NE) e `plants_d1.plant_frame` + `complete_rows` (usinas), que passam por `assert_point_in_time` (feições só até D-1 23:00; NWP da rodada disponível às 13:00 BRT). Os quadros reconstruídos são conferidos linha a linha contra os caches de produção (mesmas chaves `(issue_date, hour)`, mesmo `y`); divergência para o estudo.

Pré-processamento (ajustado só no treino do mês): padronização (média 0, desvio 1) de cada coluna, valor faltante trocado pela mediana do treino; coluna constante no treino é descartada. Penalidade L1 `alpha` do `QuantileRegressor`: **braço primário alpha = 1e-3**, fixado agora e **sem ajuste**. Braços de sensibilidade (descritivos, mesma receita): alpha = 1e-4 e alpha = 1e-2. Regras de borda, fixadas agora: hora cujo treino tem `y` sempre 0 (noite da solar) prevê 0 nos 3 níveis; menos de 30 linhas de treino na hora usa o quantil empírico de `y/scale` do treino; saída ordenada por linha (sem cruzamento de quantis) e cortada em [0, 1] (potência não negativa e no máximo o pico de 365 dias, a cota que o LightGBM, por construção, também respeita), voltando a MW por `scale`.

Conformal: **o mesmo** de P. Os quantis brutos de R passam por `CALIBRATOR[tech]` e `dense_walk_forward`, como os de P. A comparação isola, portanto, o modelo de quantis, não o calibrador. R não leva correção de viés nem conjunto (P leva, nas eólicas das usinas: faz parte do que a produção entrega).

### Métricas e comparação

Linhas pontuadas: as de `eval_report.eligible(..., "dev", spec)` (y observado, grade finita, solar só de dia), **interseção** entre P e o braço primário de R, mesmas linhas nos dois. Normalização por `spec.capacity` (como `probabilistic_eval.md`).

- **Primária:** CRPS completo (grade alinhada de 99 níveis, `crps_dense_per_obs`). Skill de P sobre R = 1 - CRPS(P) / CRPS(R), IC 95 % por bloco móvel de **7 dias** (1000 sorteios, semente 0, `aifs_d1.gain_draws`); valor-p do **DM-HLN bilateral** na perda diária (`evaluation.significance.dm_test_by_day`, lag 6, h = 1, o do protocolo).
- **Holm:** família **descritiva** deste estudo, **m = 4** (as 4 séries, braço primário). Não é a família de promoção e não entra no m = 12 de `probabilistic_eval.md`; é uma família nova, declarada aqui.
- **Secundárias:** RMSE do q50 em MW e ganho 1 - RMSE(P) / RMSE(R) com IC de bloco de 7 dias; cobertura do intervalo entregue de 80 %; largura média; interval score (α = 0,2). Sensibilidade: o skill de CRPS de P contra R com alpha = 1e-4 e 1e-2 (só o ponto), e o **melhor** dos três R por CRPS na própria janela pontuada (otimista para R de propósito: é o teto da referência).

### Leitura (fixada agora, aplicada mecanicamente, por série)

- **P acima da referência forte:** o IC 95 % do skill de CRPS sobre R(primário) é > 0, o valor-p de Holm (m = 4) é < 0,05 e o skill pontual sobre o melhor dos três R também é > 0.
- **P abaixo da referência forte:** o IC 95 % do skill sobre R(primário) é < 0.
- **Empate:** o resto.

Nada disso promove ou rebaixa um modelo. Efeitos: (i) o skill contra R passa a ser o número de rigor citado ao lado dos skills fracos; (ii) uma série "abaixo" ou "empate" é um achado que o ledger registra como hipótese (a complexidade do LightGBM não se paga nela) e que só se decide no holdout prospectivo.

### Determinismo

HiGHS é determinístico; o bootstrap usa a semente 0. Os resultados de R ficam em cache em `data/processed/strong_baseline/` (fora do git), com a chave dos recursos, de alpha e do último dia de emissão.

### Dados e cota

**Nenhuma chamada à API.** Só caches locais: previous-runs de GFS, IFS e ICON em `data/raw/open_meteo/` (leitura por `multi_nwp_extend.read_cache`, sem recarregar), geração do ONS, `data/operational/oni.parquet`, `data/operational/plants/`, e os caches de produção em `data/processed/` e `data/operational/`. Faltando dado, o script falha; nada é preenchido.

### Fora do escopo

Outros modelos de referência (EMOS, redes), ajustar `alpha` no período pontuado, correção de viés em R, qualquer mudança em `src/`, `scripts/` fora de `scripts/experiments/`, `config/`, workflows ou `web/`. Execução única: um erro de código corrigido e re-executado fica registrado em "Desvios".

### Como rodar

```
PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python scripts/experiments/strong_baseline.py --workers 8
```

O congelamento é a extração `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/strong_baseline.md | shasum -a 256` (da linha "## Pré-registro" até antes de "## Resultado").

## Resultado

Executado por `scripts/experiments/strong_baseline.py`. Desenvolvimento (2025-01-01 a 2026-10-12), já visto: descritivo, nada é promovido. R = regressão quantílica linear por hora, `alpha = 0.001`; P = modelo entregue em produção; mesmo calibrador conformal nos dois.

### Skill de CRPS completo de P sobre R

| série | dias | CRPS/cap P | CRPS/cap R | skill de P (IC 95 %) | p DM-HLN | p Holm (m = 4) | leitura |
|---|---|---|---|---|---|---|---|
| NE solar | 646 | 0.0619 | 0.0649 | +4.59 % (+2.02; +7.57) | 0.0016 | 0.0016 | P acima da referência forte |
| NE eólica | 646 | 0.0374 | 0.0409 | +8.56 % (+5.46; +11.80) | 0.0000 | 0.0000 | P acima da referência forte |
| Cacimbas | 647 | 0.1126 | 0.1206 | +6.66 % (+4.71; +8.49) | 0.0000 | 0.0000 | P acima da referência forte |
| Malhadinha | 647 | 0.1153 | 0.1257 | +8.26 % (+5.93; +10.48) | 0.0000 | 0.0000 | P acima da referência forte |

### RMSE do q50, cobertura de 80 % e largura

| série | RMSE P (MW) | RMSE R (MW) | ganho de P (IC 95 %) | cobertura P | cobertura R | largura/cap P | largura/cap R | interval score/cap P | interval score/cap R |
|---|---|---|---|---|---|---|---|---|---|
| NE solar | 937.6 | 974.3 | +3.77 % (+0.55; +7.42) | 0.800 | 0.809 | 0.281 | 0.305 | 0.3908 | 0.4146 |
| NE eólica | 2106.9 | 2238.0 | +5.86 % (+1.38; +10.70) | 0.803 | 0.800 | 0.168 | 0.190 | 0.2340 | 0.2636 |
| Cacimbas | 17.6 | 19.5 | +9.65 % (+7.37; +12.09) | 0.803 | 0.801 | 0.511 | 0.538 | 0.6862 | 0.7366 |
| Malhadinha | 4.9 | 5.6 | +12.65 % (+9.52; +15.30) | 0.807 | 0.803 | 0.507 | 0.539 | 0.7000 | 0.7583 |

### Sensibilidade ao `alpha` de R (CRPS/cap e skill de P)

| série | CRPS R 0.0001 | skill 0.0001 | CRPS R 0.001 | skill 0.001 | CRPS R 0.01 | skill 0.01 | melhor R | skill sobre o melhor |
|---|---|---|---|---|---|---|---|---|
| NE solar | 0.0683 | +9.38 % | 0.0649 | +4.59 % | 0.0621 | +0.41 % | R0.01 | +0.41 % |
| NE eólica | 0.0424 | +11.71 % | 0.0409 | +8.56 % | 0.0386 | +3.17 % | R0.01 | +3.17 % |
| Cacimbas | 0.1235 | +8.84 % | 0.1206 | +6.66 % | 0.1166 | +3.47 % | R0.01 | +3.47 % |
| Malhadinha | 0.1307 | +11.79 % | 0.1257 | +8.26 % | 0.1212 | +4.86 % | R0.01 | +4.86 % |

### Teste de reprodução da produção

| série | CRPS/cap de P (linhas de P) | publicado | diferença | passa (< 0,0005) |
|---|---|---|---|---|
| NE solar | 0.0619 | 0.0619 | -0.0000 | sim |
| NE eólica | 0.0374 | 0.0374 | -0.0000 | sim |
| Cacimbas | 0.1126 | 0.1126 | -0.0000 | sim |
| Malhadinha | 0.1153 | 0.1153 | -0.0000 | sim |
### Pós-hoc: o teto de R (acrescentado DEPOIS do resultado; fora da regra de leitura)

O CRPS de R caiu a cada aumento de `alpha` até a borda da grade pré-registrada (1e-2), então o melhor R estava na borda. Aqui a grade vai além (3e-2 e 1e-1) e cada R tem o seu skill de P com IC de bloco de 7 dias. É descrição, não critério.

| série | R 0.01: CRPS/cap, skill de P (IC 95 %) | R 0.03: CRPS/cap, skill de P (IC 95 %) | R 0.1: CRPS/cap, skill de P (IC 95 %) |
|---|---|---|---|
| NE solar | 0.0621, +0.41 % (-1.55; +2.67) | 0.0634, +2.34 % (+0.42; +4.90) | 0.0707, +12.51 % (+9.68; +15.92) |
| NE eólica | 0.0386, +3.17 % (+0.68; +5.97) | 0.0382, +2.10 % (-0.54; +4.98) | 0.0408, +8.44 % (+4.85; +11.77) |
| Cacimbas | 0.1166, +3.47 % (+1.99; +4.91) | 0.1160, +2.96 % (+1.69; +4.14) | 0.1189, +5.34 % (+3.90; +6.71) |
| Malhadinha | 0.1212, +4.86 % (+2.67; +6.71) | 0.1213, +4.98 % (+2.97; +6.77) | 0.1267, +8.99 % (+6.85; +10.89) |

## Leitura

**Regra pré-registrada, aplicada mecanicamente: P acima da referência forte nas 4 séries.** Skill de CRPS completo de P sobre R (`alpha` 1e-3): NE solar +4,59 % [+2,02; +7,57] (p de Holm 0,0016), NE eólica +8,56 % [+5,46; +11,80], Cacimbas +6,66 % [+4,71; +8,49], Malhadinha +8,26 % [+5,93; +10,48] (as três com p de Holm < 1e-4). O RMSE do q50 acompanha: +3,77 %, +5,86 %, +9,65 %, +12,65 % (IC de 95 % > 0 nas quatro). A cobertura de 80 % é a mesma nos dois (0,800 a 0,809), como esperado com o calibrador compartilhado; o intervalo de R é mais largo (largura/cap 0,305 contra 0,281 na solar, 0,190 contra 0,168 na eólica NE, 0,538 contra 0,511 e 0,539 contra 0,507 nas usinas). A produção reproduz a tabela de `probabilistic_eval.md` à quarta casa nas 4 séries.

**A margem depende do `alpha` de R, e o melhor R estava na borda da grade pré-registrada.** O CRPS de R cai a cada aumento de `alpha` de 1e-4 a 1e-2 (borda). O pós-hoc que estende a grade (3e-2 e 1e-1, depois do resultado, fora da regra) mostra o mínimo de R em `alpha` 1e-2 a 3e-2 e a curva em U (1e-1 é pior). Contra o melhor R de cada série (escolhido na própria janela pontuada, portanto **otimista para R**): NE solar +0,41 % [−1,55; +2,67] com `alpha` 1e-2 (empate), NE eólica +2,10 % [−0,54; +4,98] com 3e-2 (empate; +3,17 % [+0,68; +5,97] com 1e-2), Cacimbas +2,96 % [+1,69; +4,14] com 3e-2 e Malhadinha +4,86 % [+2,67; +6,71] com 1e-2 (acima). Em português simples: contra uma regressão linear bem regularizada, o LightGBM com conformal só se separa com folga nas usinas (+3 % a +5 %); no NE agregado ele empata com ela dentro do ruído. As usinas ainda carregam correção de viés e conjunto em P que R não tem (parte da distância vem daí, não do LightGBM).

**O que muda nos números de rigor.** O skill de CRPS contra a persistência (49 % a 58 % em `probabilistic_eval.md`) vira, contra a referência forte, +0,4 % a +4,9 % (melhor R, pós-hoc) ou +4,6 % a +8,6 % (R com `alpha` pré-registrado). Esses são os números honestos para citar ao lado dos fracos. Nenhuma decisão de produção muda: o estudo é descritivo.

**Limites.** Período de desenvolvimento, já visto; R foi fixado antes (`alpha` 1e-3) e o `alpha` melhor só foi conhecido depois, no mesmo período; só uma família de referência (linear por hora), sem EMOS nem rede; as 4 séries não são independentes (mesmas datas, o clima do NE em comum) e o p de Holm m = 4 as trata como testes separados; o p de DM-HLN é bilateral e os dois braços usam o mesmo calibrador, então a comparação isola o modelo de quantis.

**Desvio de execução (sem efeito nos números).** A primeira versão de `write_doc` cortou o documento na primeira ocorrência da string `## Resultado`, que o próprio pré-registro cita na frase do congelamento; a gravação do resultado truncou o fim desse parágrafo. O texto foi restaurado ao original e o sha256 da seção "Pré-registro" voltou a `ae830f4ab2535f21d7d278f199b7f2fde477cbc6627f764217ba4826c3b1b740`, o mesmo do congelamento (conferido). O resultado não depende dessa função; ela foi corrigida (só reconhece a linha inteira) e testada.
