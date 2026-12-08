# D+1 por usina: seleção em 2024, um único teste em 2025-26

Data: 2026-10-14. Usinas: Cacimbas (86,1 MW) e Malhadinha (23,1 MW), CE.
Script: `scripts/experiments/advanced_d1.py`. Log completo da validação, com as variantes que perderam: `docs/results/advanced_d1_validation_log.md` (220 registros; o bruto está em `data/processed/advanced_d1/validation_log.jsonl`). Resultado do teste final: `docs/results/advanced_d1_final.json`.

## Resumo

Dos sete candidatos, **só dois sobreviveram à validação de 2024** e foram ao teste final: (3) hiperparâmetros (árvores pequenas e regularizadas, número de árvores por parada antecipada temporal) e (6) correção adaptativa do viés recente da mediana. O teste único em 2025-01..2026-10 passou nos três requisitos nas duas usinas, e a configuração foi **promovida ao pipeline D+1 das usinas eólicas**.

| usina | RMSE do q50, produção anterior | RMSE do q50, novo | ganho (IC 95 %) | skill vs persistência |
|---|---|---|---|---|
| Cacimbas | 18,46 MW | 18,01 MW | +0,46 MW, +2,5 % (+0,23 a +0,66 MW) | 0,289 para 0,307 |
| Malhadinha | 5,23 MW | 5,01 MW | +0,22 MW, +4,2 % (+0,14 a +0,30 MW) | 0,252 para 0,284 |

Cobertura de 80 % calibrada: 0,804 e 0,804. O pinball bruto e o CRPS melhoram nas duas usinas.

**Ressalva que importa:** o ganho de RMSE está quase todo em 2025 (+0,73 MW em Cacimbas, +0,37 MW em Malhadinha) e é **indistinguível de zero em 2026** (+0,05 e −0,002 MW). O IC do conjunto exclui o zero, mas o ganho de 2026 não se sustenta sozinho. Vale acompanhar na série ao vivo (`score_realized`). A validação previa +7,6 % e +6,7 %, o teste deu +2,5 % e +4,2 %: o encolhimento esperado de uma seleção feita em 7 meses.

Nenhum candidato de features entrou (vizinhança espacial, físicas, temporais, discordância entre modelos, corte do ONS): na validação nenhum foi elegível e, depois de regularizar o modelo, todos pioraram. Sementes/bagging, mistura com modelo linear e mais quantis também não entraram.

## 1. Protocolo e critério (declarados antes de rodar qualquer variante)

Estão no docstring do script e em `data/processed/advanced_d1/selected.json` (gravado antes do teste, sha1 `c9077486`).

- **Validação**: alvos de 2024-03-06 a 2024-12-31, walk-forward igual ao de produção (refit mensal, treino só com alvos ≤ D-1 23:00 do primeiro dia do mês). Nenhum dado de 2025 em diante é carregado antes do estágio `final` (caches de NWP lidos só de 2024; série da usina cortada em 2024-12-31 23:00). Meses 2024-04 e 2024-05 são aquecimento do calibrador; a seleção usa os dias de emissão 2024-06-01..2024-12-29 (7 meses, ~210 dias por usina), RMSE do q50 e pinball bruto médio (q10/q50/q90). A janela é curta e cobre só o semestre ventoso: o período de pouco vento (fev a mai) quase não aparece.
- **Regra de seleção**: para um candidato entrar, o ganho de RMSE precisa ser > 0 nas duas usinas, o ganho agregado (média dos ganhos relativos das duas usinas) ter IC de 99 % inteiro > 0 (bootstrap pareado em blocos de 7 dias; 99 % porque há ~15 comparações por rodada) e o pinball agregado não pior. Features: seleção gulosa a partir do conjunto de produção. Hiperparâmetros: 48 configurações aleatórias, regra de um erro-padrão (a mais simples dentro de 1 EP da melhor em pinball), iguais para as duas usinas.
- **Teste final** (`--stage final`, recusa uma segunda execução): a configuração escolhida contra a produção anterior (GFS+IFS+ICON, parâmetros padrão), 2025-01-01..2026-10-12 (647 dias, 15.438 horas por usina), calibrador de produção, bootstrap pareado em blocos de dias (2000 sorteios, semente 0). **Passa** se, nas DUAS usinas: (1) IC 95 % do ganho de RMSE do q50 inteiro > 0; (2) ganho de pinball bruto com limite superior do IC ≥ 0 (não pior); (3) cobertura calibrada em 0,75 a 0,85.

Duas coisas que mudaram durante a validação, e estão no log: (a) a primeira passada usou um quadro de 7164 linhas por usina; ao incluir o candidato `d1ws` (NWP de 24 h antes), 6 linhas saíram (7158) e **os ganhos de grupos de features mudaram de sinal** (ex.: `dir` +0,53 % para −0,03 %, `shear` +0,86 % para −0,66 %, `lag1` +0,84 % para −0,34 %), ou seja, diferenças de ±1 % nessa validação são ruído de ajuste. As duas passadas estão no log. (b) Por isso a seleção de features foi refeita também sobre a base já regularizada (onda `t_g_*`), o que não estava no plano original; o resultado é o mesmo (nenhuma entra).

## 2. Dados novos pesquisados

Open-Meteo previous-runs, 2024, nos pontos das usinas. `wind_speed_10m`, `wind_direction_10m/100m`, `surface_pressure` e `relative_humidity_2m` existem para GFS, IFS 0,25° e ICON (100 % não nulos). Não existem de forma nativa: temperatura a 80/100 m, camada limite; rajada e CAPE só em GFS/ICON (não usados). Os ventos a 80/120 m do IFS são derivados do 10/100 m, por isso não foram usados.

**Vizinhança espacial.** Pontos a ±0,25° e ±0,5° retornam **células diferentes** nos três modelos (24 séries distintas do centro numa grade 5×5; correlação do vento a 100 m com o centro de −0,3 a 0,95 numa semana de teste, mais alta no eixo norte-sul que ao longo da escarpa da Ibiapaba). Custo: 8 pontos × 2 usinas × 3 modelos = 48 requisições de previous-runs por ano (22 min com espera entre chamadas para respeitar o limite por minuto); ao vivo seriam mais 4 × 48 chamadas à Single Runs por emissão. **Nada disso foi para a produção**, porque a vizinhança não passou na validação.

Código novo, sem mudar o comportamento atual: `variables=` em `fetch_previous_runs`/`load_nwp` (`src/data/sources/open_meteo.py`), `NwpSpec` e `hour_shift_lookup` em `src/data/operational.py` (blocos extras de NWP, deslocamentos de hora, pseudo-sites vizinhos, todos pelo mesmo `assert_point_in_time`), `src/data/nwp_derived.py` (features derivadas) e `src/data/cut_features.py` (candidato 7). Caches: `data/raw/open_meteo/<modelo>_ext/` e `<modelo>_nb/` (só 2024).

## 3. Validação: resultados

Referência `v0_prod`: GFS+IFS+ICON com parâmetros padrão, RMSE 20,68 / 5,05 MW (Cacimbas / Malhadinha), pinball bruto 5,07 / 1,30. Ganhos abaixo são relativos, agregados, `[IC 99 %]`.

### Candidatos 1, 2 e 7: features (um grupo por vez sobre a produção, 7158 linhas)

Nenhum elegível (ganhos de −2,3 % a +0,3 %, todos com IC cobrindo o zero). Sobre o modelo regularizado (`t_g_*`) **todos pioram**, oito deles com IC inteiro abaixo de zero:

| grupo | sobre a produção | sobre o modelo regularizado |
|---|---|---|
| vizinhança 8 células, GFS bruto / 3 modelos bruto | −0,34 % / +0,11 % | −0,41 % / −1,57 % |
| vizinhança, agregados 3×3 + gradientes | −1,39 % | −2,00 % [−3,94; −0,21] |
| direção sin/cos, cisalhamento, veer | −0,03 / −0,66 / −0,46 % | −0,98 / −0,75 / −0,16 % |
| densidade do ar, v³ limitado, potência com densidade | −0,09 / −0,43 / −0,40 % | −0,25 / −0,60 / −0,72 % |
| discordância entre modelos (média, desvio, mín, máx) | +0,17 % | −1,06 % [−1,67; −0,42] |
| vento ±1 h / ±1..3 h / tendência | −0,34 / −2,30 / −0,14 % | −0,18 / −0,97 / −0,91 % |
| vento NWP 24 h antes (`d1ws`) | −0,37 % | −0,29 % |
| variáveis extras brutas (ws10, wd, p, UR) | +0,30 % | −0,85 % |
| **corte do ONS** (7 estado + 6 calendário), estado só, calendário só | −0,37 / −0,25 / −0,15 % | −1,71 [−3,72; −0,24] / −1,43 / −0,15 % |

**Candidato 7 (corte do ONS).** Não entra. Na validação o corte existia (Cacimbas teve corte > 1 % da capacidade em 21 % das horas de 2024, Malhadinha em 7 %), então a validação não é cega ao regime; o resultado foi negativo. O estudo de `potential_target.md` (+1,8 % / +1,7 % em 2025-26) não foi usado para decidir. Defasagem do corte do ONS, medida de novo em 2026-10-14: o CSV mensal foi regravado às 15:07 GMT (12:07 BRT), igual ao dia 13, e já continha até D-1 23:30 (duas amostras, consistentes). Ressalva medida: entre duas regravações diárias consecutivas, 0,9 % das linhas da frota (813 de 87.552) tiveram o corte revisado, até 136 MW; em Cacimbas 0 linhas, em Malhadinha 64 linhas de até 0,66 MW. Um backtest vê a versão consolidada e o ao vivo veria a primeira.

Leitura: com 5 mil linhas de treino, qualquer coluna a mais é variância; o ganho de ~1 % que cada grupo mostrava na primeira passada era ruído. **Não é prova de que não ajudam com 2,5 anos de treino**, só que a validação de 2024 não sustenta nenhuma. Escolha conservadora: nenhuma entra.

### Candidato 3: hiperparâmetros (48 configurações aleatórias + 4 com parada antecipada)

Espaço: folhas {4, 7, 15, 31, 63}, taxa {0,02..0,08}, árvores {100..800}, `min_child_samples` {10..150}, `reg_lambda` {0..20}, `colsample_bytree` {0,5..1}, `subsample` {0,7..1}. 5 de 48 elegíveis; ganho de pinball bruto de até +6,8 % (a maior parte vem de a mediana ficar menos ajustada e os quantis brutos menos estreitos: a cobertura bruta sobe de 0,57 para ~0,72; depois do calibrador a vantagem cai para ~3 %). Melhores: `hp17` (4 folhas, 300 árvores, taxa 0,05, `min_child_samples` 150, `subsample` 0,7): pinball +6,77 %, RMSE +2,07 %. Os modelos pequenos dominam o topo. Variantes com **parada antecipada temporal** (últimos 28 dias do treino escolhem o número de árvores por quantil; refit com 1,1× esse número): `es_l4_lr0.05` fez pinball +7,18 % / RMSE +2,59 % [+0,50; +4,96] (elegível), dentro de 1 EP da melhor e adaptativa ao tamanho do treino. **Escolhida**: `models.d1.WIND_PARAMS` + `WIND_EARLY_STOPPING`. Motivo da preferência pela parada antecipada: a validação treina com 1 a 9 meses e o modelo de produção treina com 2,5 anos; fixar 300 árvores de 4 folhas em 2024 poderia subajustar em 2026. No refit de outubro o q10 usa 700 a 1100 árvores e o q50 120 a 290: o número realmente muda com o treino (o q10 chega ao teto de 1000 do early stopping).

### Candidato 4: sementes, bagging e mistura linear (sobre o modelo regularizado)

| variante | ganho RMSE | ganho pinball | elegível |
|---|---|---|---|
| média de 5 sementes (bagging 0,8/0,8) | −0,35 % [−0,80; +0,15] | −0,09 % | não |
| média de 3 sementes | −0,19 % | −0,11 % | não |
| mistura 15 % / 30 % / 50 % com regressão linear de quantis L1 (splines do vento + harmônicos da hora) | +0,44 % / +0,47 % / −0,15 % | +0,81 / +1,03 / +0,44 % | não |
| só o modelo linear | −4,83 % [−7,66; −1,48] | −5,12 % | não |

### Candidato 5: mais quantis (q05..q95) e CRPS

11 quantis independentes (0,05, 0,1, 0,2 … 0,9, 0,95). Os q10/q50/q90 publicados são os mesmos modelos; ordenar os 11 muda os 3 publicados só quando há cruzamento, e o ganho é desprezível. Cruzamento antes de ordenar: com parâmetros padrão em 5936 de 6552 linhas (91 %) em Cacimbas e 6164 (94 %) em Malhadinha; com o modelo regularizado em 1721 (26 %) e 2584 (39 %). CRPS (q05..q95): padrão 10,95 / 2,75 MW, regularizado 10,52 / 2,63 MW. **Não adotado**: custa 4× o treino e o esquema publicado continua q10/q50/q90; a redução de cruzamentos já vem do modelo regularizado (e `predict` ordena sempre).

### Candidato 6: correção adaptativa do viés recente

Para o dia de emissão D (alvo D+1) a correção soma `beta` × a média de `y − q50` das emissões D-2 … D-k-1 **na mesma hora** (os alvos de D-1 e anteriores já foram observados às 13:00; o corte do ONS é D-1 23:00, medido), nos três quantis. 40 variantes (hora/dia; k = 3, 7, 14, 21, 30; beta = 0,35, 0,5, 0,7, 1,0), sobre o modelo regularizado. 21 de 40 elegíveis; platô amplo de +3,0 % a +4,9 % para a correção por hora com k de 7 a 30 e beta de 0,35 a 0,7. Escolhida a parte central do platô: **por hora, k = 14, beta = 0,5**: RMSE +4,66 % [+1,05; +8,36], pinball +3,59 %, positiva nas duas usinas (+4,8 / +4,5 %). Controles: o mesmo operador com erros 30 dias mais velhos (placebo) dá −0,69 % e com 90 dias −4,06 %, então o efeito é de recência; sobre o modelo padrão (sem regularizar) dá +3,80 % [+0,37; +7,59]. Correção diária (média das 24 h) rende menos (+2,7 %).

### Ablação na validação (informativa)

| configuração | RMSE Cacimbas / Malhadinha | pinball bruto | ganho RMSE agregado vs produção |
|---|---|---|---|
| produção (`v0_prod`) | 20,68 / 5,05 | 5,07 / 1,30 | — |
| só regularizar (parada antecipada) | 20,07 / 4,94 | 4,73 / 1,20 | +2,59 % [+0,50; +4,96] |
| só a correção de viés (sobre o padrão) | 19,86 / 4,86 | 4,91 / 1,24 | +3,80 % [+0,37; +7,59] |
| **os dois (escolhida)** | **19,11 / 4,71** | 4,56 / 1,16 | **+7,12 % [+4,04; +10,21]** |

## 4. Teste final (único)

2025-01-01 a 2026-10-12, 647 dias, 15.438 horas por usina. A referência reproduz a produção exatamente (RMSE 18,463 e 5,234, diferença máxima de q50 igual a 0, conferida antes de rodar). Calibração de produção sobre ambos.

| | Cacimbas produção | Cacimbas novo | Malhadinha produção | Malhadinha novo |
|---|---|---|---|---|
| RMSE q50 (MW) | 18,463 | **18,007** | 5,234 | **5,014** |
| ganho (IC 95 %) | | +0,456 (+0,234; +0,665), +2,5 % | | +0,220 (+0,144; +0,296), +4,2 % |
| skill vs persistência | 0,289 | 0,307 | 0,252 | 0,284 |
| pinball bruto médio | 4,451 | 4,327 | 1,268 | 1,192 |
| ganho de pinball (IC 95 %) | | +0,125 (+0,070; +0,180) | | +0,076 (+0,054; +0,098) |
| CRPS (MW) | 8,222 | 8,019 | 2,340 | 2,211 |
| cobertura 80 % calibrada (bruta) | 0,800 (0,682) | 0,804 (0,775) | 0,801 (0,620) | 0,804 (0,770) |
| largura do intervalo (MW) | 45,44 | 44,67 | 12,18 | 12,08 |
| ganho de RMSE 2025 / 2026 (MW) | | +0,726 / +0,050 | | +0,367 / −0,002 |

**Veredito: PASSA** (RMSE com IC > 0, pinball não pior, cobertura em 0,75 a 0,85, nas duas usinas). Reproduzido pelo `plants_d1.py --stage evaluate`: skill 0,307 e 0,284, cobertura 0,804 e 0,804, CRPSS 0,493 e 0,466 (antes 0,480 e 0,435).

## 5. O que mudou no pipeline

Esquema de saída **igual** (19 colunas, mesmos dtypes; conferido contra o arquivo travado de 2026-10-13 no replay). Só usinas eólicas (`tech = "eol"`); solar continua com o modelo padrão e sem correção (nunca foi validado). Nenhuma fonte nova de dados no ao vivo, então o teste de skew de rede não precisou de extensão.

- `src/models/d1.py`: `D1QuantileModel.fit(frame, early_stopping=...)`, `WIND_PARAMS`, `WIND_EARLY_STOPPING`, `WIND_BIAS` e `recent_bias_correct` (a mesma função no backtest e na emissão; testada contra vazamento e contra o índice do chamador).
- `scripts/plants_d1.py`: `recipe(plant)`, `fit_plant_model`, `plant_walk_forward`/`cached_plant_walk_forward` (cache `plant_<id>_b_adv`), `write_raw_q50`. `evaluate` grava a **semente de calibração com a mediana corrigida** e o histórico `data/operational/plants/raw_q50_<id>.parquet` com a **mediana não corrigida** (backtest + 2 emissões antigas de 10-13 e 10-14 + uma linha por emissão ao vivo); o relatório ganhou a linha "(previous model)". `refit` grava os dois artefatos (principal e gêmeo só-GFS) com a receita e `meta["bias"]`. `plant_frame` ganhou `nwp_specs` opcional.
- `scripts/forecast_plants.py`: lê `meta["bias"]` do artefato (o gêmeo só-GFS também a tem); sem histórico de viés ou com o arquivo ausente a emissão falha (nunca corrige em silêncio); só enxerga alvos ≤ D-1 23:00 (também num replay, que não vê o realizado depois do corte); horas com parada programada ficam fora do histórico, como na calibração; só uma emissão real acrescenta ao `raw_q50` (replay não). `raw_q10`/`raw_q90`/`q50` do log passam a ser os quantis **corrigidos antes do calibrador**, coerentes com a semente. Um artefato antigo, sem `meta["bias"]`, é emitido como antes.
- Dados e artefatos regenerados: `data/operational/models/plants/{cacimbas,malhadinha}{,_gfs}.json.gz` (+ arquivo por sha), `data/operational/plants/{backtest.json, calib_seed_*.parquet, raw_q50_*.parquet}`.
- Testes novos: `tests/scripts/test_plants_d1_wind.py` (emissão com viés = quantis + beta × erro, vetorizado igual ao ao vivo, replay não vê o pós-corte, parada fora do histórico, histórico ausente recusa, só emissão real grava, refit com receita nos dois artefatos, solar intacto), `tests/models/test_d1.py` (parada antecipada, correção, índice preservado), `tests/data/test_nwp_derived.py`, `tests/data/test_cut_features.py`, `tests/data/test_operational.py` e `tests/data/test_open_meteo.py` (blocos extras, deslocamentos de hora, `variables=`).

### Replay e tempos

`forecast_plants.py --date 2026-10-12 --out <scratch>`: 48 linhas, 15 s, esquema e dtypes iguais ao log travado, `model_sha256` = artefato novo. Tempos nesta máquina: download dos caches de 2024 (54 requisições) 22 min; quadro de validação 13 s; os 48 hiperparâmetros × 2 usinas 76 s; 17 grupos 37 s; correção de viés (40 variantes) ~1 min; teste final 4 min 20 s; `plants_d1 --stage evaluate` 1 min 38 s com o walk-forward novo (46 s com cache); `--stage refit` 32 s.

## 6. Cuidados

- **2026 sem ganho.** Ver o Resumo. Se a série ao vivo não mostrar ganho de RMSE em ~2 meses, reverter é simples: refit com artefato sem `meta["bias"]` volta ao comportamento anterior; o código aceita os dois.
- A correção de viés depende do arquivo `raw_q50_<id>.parquet`, que o `forecast-daily` já comita (`git add data/operational/plants`). Se ficar sem emissões por vários dias o aviso "bias history ends at" aparece no log e a correção usa os dias que houver.
- Primeiro dia com artefatos novos: 2026-10-15. A emissão de 10-14 já estava travada com o modelo anterior.
- Os 289 pontos de arquivo incompleto (IFS e ICON) e o teto de 1000 árvores do q10 (a parada antecipada chega ao teto no refit de outubro) são conhecidos e iguais aos do teste.
- O teste usa o mesmo período que outros estudos do projeto olharam; a seleção, porém, foi feita só em 2024 e o critério fixado antes.
- A validação cobre só o semestre ventoso de um ano. Os candidatos de features foram rejeitados com 5 mil linhas de treino; com mais treino podem valer a pena: repetir a seleção em 2027, com o 2025-26 como validação.

## 7. Reprodução

```
PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/advanced_d1.py --stage data   # caches 2024
... --stage rows            # quadro de validação
... --stage wave --wave w0|w1|w2|w2b|w3|w3b --ref <id> [--base cfg.json]
... --stage bias --ref es_l4_lr0.05
... --stage quantiles ; --stage log ; --stage final_dry ; --stage final   # final roda uma vez
PYTHONPATH=src:scripts python scripts/plants_d1.py --stage evaluate ; --stage refit
```

## 8. O que muda em workflows (não editei `.github/workflows/*`)

- Nada obrigatório. `forecast-daily.yml` já faz `git add ... data/operational/plants` (inclui `raw_q50_*.parquet`) e já roda o teste de skew; `refit-monthly.yml` já chama `plants_d1.py --stage refit` (agora com parada antecipada, 32 s).
- Opcional: rodar `plants_d1.py --stage evaluate` todo mês renova semente e `backtest.json`; ele preserva as linhas ao vivo de `raw_q50` depois do fim do backtest.
- Vale um alerta se o log do passo de emissão trouxer "bias history ends at" ou "issuing with the GFS-only fallback model" em dois dias seguidos.

## 9. Atualização (2026-10-14)

O D+1 eólico de produção deixou de ser só o LightGBM desta receita: é a mistura `0,2 · LightGBM + 0,8 · média(Analog Ensemble, N-HiTS, TFT)` do torneio A, cada membro com a mesma correção de viés. A receita acima continua sendo o componente LightGBM e o fallback. Detalhes, números e fallbacks em `docs/results/sota_tournament_a.md`, seção 9.
