# Regressão quantílica linear com as features da `ne_points`: o ganho da H50 é das features ou do modelo? (H122, descritivo)

## Desenho

**Descritivo, sem pré-registro, sem hipótese a aprovar e sem veredito**, fora da família de promoção (como H64, H70, H112, H117 e H118). Nada é promovido, nenhuma variante da sombra é criada e nenhum número daqui entra no placar. Este desenho foi escrito e commitado antes de rodar qualquer braço novo; os números de A e P já eram conhecidos (H50, `ne_nwp_points.md`; H57, `strong_baseline.md`), então a ordem prova só que os braços novos e a leitura não foram escolhidos depois de ver os números deles. Período de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`).

### Pergunta

A H50 trocou duas coisas ao mesmo tempo em relação ao que um revisor chamaria de linha de base: as features (os 9 índices regionais de vento a 100 m ponderados pela capacidade) e o modelo (LightGBM quantílico). A H57 já mediu o modelo com as features de produção: o LightGBM ganha da regressão quantílica linear por hora em CRPS completo por +8,56 % [+5,46; +11,80] com `alpha` 1e-3 e por +2,10 % [−0,54; +4,98] (empate) com o melhor `alpha` da janela. Falta a outra casa da tabela 2 × 2: a mesma regressão linear com as features da H50. Com as quatro casas dá para dizer se o ganho de +11,35 % da H50 em CRPS é das features (aparece também no modelo linear), do modelo (só o LightGBM aproveita os índices) ou dos dois (interação).

### Braços (as mesmas linhas, o mesmo calibrador)

| braço | modelo | features |
|---|---|---|
| P | LightGBM de produção | produção (60) |
| A | LightGBM, receita `ne_points` (H50) | produção + 9 índices (69) |
| LP | regressão quantílica linear por hora (H57) | produção (60) |
| LA | regressão quantílica linear por hora (H57) | produção + 9 índices (69) |

- **P e A** não são re-treinados: são lidos dos caches gravados (`operational_d1_preds_eol_b_mnwp.parquet` e `operational_d1_preds_points_A.parquet`, reproduzidos bit a bit pela H101a). O script confere, antes de usar, que as chaves `(issue_date, hour)` e o `y` dos dois caches são os do quadro da H50 e que as 69 colunas de features gravadas no cache de A são iguais às do quadro reconstruído (NaN igual a NaN, diferença zero).
- **LP e LA** usam o código da H57 sem mudança (`strong_baseline.design`, `fit_predict_hour`, `qr_walk_forward`): uma regressão por hora-alvo e por nível τ ∈ {0,1; 0,5; 0,9}, `QuantileRegressor(solver="highs")`, alvo `y / scale`, padronização e mediana do treino do mês, `dow` em 6 indicadoras, as 4 defasagens em MW divididas por `scale`, saída ordenada e cortada em [0, 1]. Refit mensal com o corte `obs_cutoff` do primeiro dia de emissão, treino desde 2024-03-01, quantis desde 2024-10-01 (aquecimento do calibrador, não pontuado). O quadro é o da H50 (`ne_wind_union.points_frame`, as mesmas linhas de A); LP usa as features de P nesse quadro.
- **`alpha` (penalidade L1):** o **primário é 1e-3**, o pré-registrado da H57, sem ajuste. Sensibilidade, nas duas features: 1e-2 e 3e-2, os melhores da H57 na eólica do NE, escolhidos naquela janela, que é esta. Por isso o melhor dos três para LA é **otimista para o modelo linear** de propósito: funciona como teto da parte que as features explicam sozinhas.
- **Entrega:** os quatro braços passam pelo mesmo pós-processamento de produção (`ne_ifs_ens.deliver`: `mondrian_median_aci` sobre os resíduos do próprio braço, grade densa de 99 níveis alinhada, corte em [0, capacidade SIGA do dia]). A comparação isola o modelo de quantis e as features, não o calibrador.

### Linhas pontuadas e métricas

Dias de emissão 2025-01-01 a 2026-10-12, as horas em que todos os braços têm `y`, q50, intervalo e grade densa finitos (`ne_wind_union.align`). Por braço: CRPS completo (`crps_dense_per_obs`), RMSE do q50, cobertura do intervalo entregue de 80 %, largura, P(y ≤ q50) e o desvio máximo do histograma do PIT de 10 classes (`algo_gate.pit_max_dev`), estes dois com IC 95 % de bloco móvel de 7 dias para a média. Comparações (positivo = o primeiro erra menos): ganho de CRPS e de RMSE com IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0; `algo_gate.block_skill_ci` e `models.d1.block_bootstrap_skill`), no total e por ano:

- LA contra A e LA contra P (o que foi pedido);
- features no LightGBM, A contra P; features no linear, LA contra LP;
- modelo com as features de produção, P contra LP; modelo com as features da H50, A contra LA;
- **interação** = (ganho de A sobre P) − (ganho de LA sobre LP) em CRPS, com IC do mesmo bloco de 7 dias sorteado em conjunto nas quatro séries de perda.

Métricas padrão contra o ONS (as de `standard_metrics.py`, via `ne_wind_points_plan.standard`): NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo, todas as horas, com corte e sem corte (corte do NE > 1 % da capacidade no realizado do dia-alvo, estratificação depois do fato), diferenças em pontos percentuais com IC de bloco de 7 dias, contra o `val_programado` do ONS (que sai ~7 h depois da emissão das 13:00).

### Leitura (fixada aqui, antes dos números dos braços novos)

Sobre o CRPS completo, no `alpha` primário e no melhor `alpha` de LA:

- **das features:** LA ganha de LP com IC 95 % > 0 e a interação tem IC que inclui 0;
- **do modelo:** LA contra LP tem IC que inclui 0 (ou < 0) e A contra P tem IC > 0;
- **dos dois:** LA ganha de LP com IC > 0 e a interação tem IC > 0 (o LightGBM aproveita os índices mais que o linear);
- o resto se descreve como está.

Nenhuma dessas leituras muda produção, sombra ou o protocolo.

### Dados e cota

**Nenhuma chamada de rede** (`NEML_NWP_OFFLINE=1`, `standard_metrics._forbid_network`, e `ne_solar_ens.offline` recusa buscar NWP): só caches locais (previous-runs de GFS, IFS e ICON, os índices commitados em `data/operational/nwp_cache/<modelo>/idx_<r>/`, geração e programação do ONS, ANEEL SIGA, ONI). Faltando dado, o script falha.

### Como rodar

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_points_linear_qr.py [--workers 3] [--recompute]
```

Os quantis crus de LP e LA ficam em cache em `data/processed/ne_points_linear_qr/` (fora do git), com a chave das features, do `alpha` e do conteúdo do quadro; `--recompute` refaz tudo. O script reescreve só a seção "## Resultado"; a "## Leitura" escrita à mão depois do resultado é preservada.
## Resultado

Gerado por `scripts/experiments/ne_points_linear_qr.py`. Desenvolvimento (dias de emissão 2025-01-01..2026-10-11), já visto: descritivo, nada é promovido.

### Verificações

- **Caches de P e A contra o quadro da H50:** P 17622 linhas, chaves iguais, |Δ| máx. de `y` e das 60 features 0.0e+00; A 17622 linhas, chaves iguais, |Δ| máx. de `y` e das 69 features 0.0e+00.
- Quadro da H50: 22631 linhas desde 2024-03-01; 60 features em P/LP, 69 em A/LA. Caches lidos: P sha256 `8e85fe1969fc8e5e`, A sha256 `a309a245808762b4`.
- Horas pontuadas: 15414 em 646 dias, as mesmas nos 8 braços. Carga da máquina (1, 5, 15 min) no início [14.15, 188.85, 200.95] e no fim [4.43, 84.47, 151.0].

### Braços

| braço | CRPS completo (MW) | RMSE q50 (MW) | cobertura 80 % [IC 95 %] | largura (MW) | P(y ≤ q50) [IC 95 %] | PIT (desvio máx.) |
|---|---|---|---|---|---|---|
| P, LightGBM, features de produção | 1121.7 | 2106.9 | 0.803 [0.783; 0.821] | 5032 | 0.614 [0.584; 0.646] | 0.0380 |
| A, LightGBM, features da H50 (`ne_points`) | 994.4 | 1918.0 | 0.799 [0.776; 0.819] | 4376 | 0.623 [0.589; 0.662] | 0.0408 |
| LP0.001, linear, features de produção, alpha 0.001 | 1226.7 | 2238.0 | 0.800 [0.781; 0.817] | 5688 | 0.539 [0.505; 0.577] | 0.0194 |
| LA0.001, linear, features da H50, alpha 0.001 | 1073.2 | 1956.9 | 0.800 [0.782; 0.817] | 5035 | 0.547 [0.514; 0.585] | 0.0215 |
| LP0.01, linear, features de produção, alpha 0.01 | 1158.4 | 2108.8 | 0.800 [0.781; 0.817] | 5333 | 0.560 [0.527; 0.596] | 0.0220 |
| LA0.01, linear, features da H50, alpha 0.01 | 1020.7 | 1875.7 | 0.798 [0.777; 0.816] | 4773 | 0.563 [0.527; 0.600] | 0.0258 |
| LP0.03, linear, features de produção, alpha 0.03 | 1145.8 | 2121.5 | 0.801 [0.782; 0.819] | 5232 | 0.583 [0.553; 0.619] | 0.0287 |
| LA0.03, linear, features da H50, alpha 0.03 | 1012.5 | 1895.7 | 0.798 [0.776; 0.816] | 4668 | 0.590 [0.557; 0.626] | 0.0296 |

Melhor `alpha` por CRPS na própria janela (otimista para o linear): LA 0.03, LP 0.03.

### Comparações (positivo = o primeiro erra menos; IC 95 % de bloco móvel de 7 dias)

| comparação | alpha | CRPS completo | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|---|
| linear H50 contra A: LA0.001 vs A | 0.001 | -7.93 % [-12.40; -3.59] | -2.03 % [-7.20; +2.49] | -13.44 % [-20.04; -7.67] | +0.01 % [-5.50; +4.97] |
| linear H50 contra P: LA0.001 vs P | 0.001 | +4.32 % [-0.55; +8.62] | +7.12 % [+1.85; +11.89] | -1.46 % [-8.41; +4.51] | +12.47 % [+7.03; +16.83] |
| features no LightGBM (A contra P): A vs P | — | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |
| features no linear (LA contra LP): LA0.001 vs LP0.001 | 0.001 | +12.51 % [+8.85; +15.60] | +12.56 % [+7.67; +16.64] | +11.75 % [+6.34; +15.78] | +13.73 % [+9.40; +17.25] |
| modelo, features de produção (P contra LP): P vs LP0.001 | 0.001 | +8.56 % [+5.46; +11.80] | +5.86 % [+1.38; +10.70] | +13.02 % [+9.10; +17.44] | +1.43 % [-2.94; +5.52] |
| modelo, features da H50 (A contra LA): A vs LA0.001 | 0.001 | +7.35 % [+3.46; +11.04] | +1.99 % [-2.56; +6.71] | +11.85 % [+7.12; +16.69] | -0.01 % [-5.23; +5.21] |
| linear H50 contra A: LA0.01 vs A | 0.01 | -2.65 % [-6.28; +0.58] | +2.20 % [-1.99; +5.70] | -5.99 % [-11.10; -1.73] | +2.17 % [-2.72; +6.70] |
| linear H50 contra P: LA0.01 vs P | 0.01 | +9.01 % [+4.09; +13.10] | +10.97 % [+5.64; +15.57] | +5.21 % [-1.97; +11.04] | +14.37 % [+8.92; +18.80] |
| features no linear (LA contra LP): LA0.01 vs LP0.01 | 0.01 | +11.89 % [+7.98; +15.46] | +11.05 % [+6.22; +15.21] | +10.43 % [+4.87; +15.05] | +14.07 % [+9.19; +17.98] |
| modelo, features de produção (P contra LP): P vs LP0.01 | 0.01 | +3.17 % [+0.68; +5.97] | +0.09 % [-2.91; +3.20] | +5.51 % [+2.04; +9.20] | -0.34 % [-4.05; +3.28] |
| modelo, features da H50 (A contra LA): A vs LA0.01 | 0.01 | +2.58 % [-0.58; +5.91] | -2.25 % [-6.05; +1.96] | +5.65 % [+1.70; +9.99] | -2.22 % [-7.18; +2.65] |
| linear H50 contra A: LA0.03 vs A | 0.03 | -1.83 % [-5.61; +1.40] | +1.16 % [-3.18; +4.63] | -3.81 % [-9.53; +0.43] | +1.03 % [-3.57; +5.77] |
| linear H50 contra P: LA0.03 vs P | 0.03 | +9.73 % [+4.74; +13.81] | +10.02 % [+4.37; +14.83] | +7.15 % [-0.07; +13.06] | +13.37 % [+8.17; +18.01] |
| features no linear (LA contra LP): LA0.03 vs LP0.03 | 0.03 | +11.63 % [+7.26; +15.46] | +10.64 % [+5.41; +15.19] | +10.50 % [+4.31; +15.91] | +13.28 % [+8.13; +17.47] |
| modelo, features de produção (P contra LP): P vs LP0.03 | 0.03 | +2.10 % [-0.54; +4.98] | +0.69 % [-2.50; +3.90] | +3.60 % [+0.11; +7.46] | -0.10 % [-4.28; +3.43] |
| modelo, features da H50 (A contra LA): A vs LA0.03 | 0.03 | +1.79 % [-1.42; +5.32] | -1.17 % [-4.85; +3.08] | +3.67 % [-0.43; +8.70] | -1.04 % [-6.12; +3.45] |

### Decomposição do ganho de CRPS da H50

| alpha | features no LightGBM (A vs P) | features no linear (LA vs LP) | interação (diferença) | leitura fixada |
|---|---|---|---|---|
| 0.001 (primário) | +11.35 % [+6.12; +15.47] | +12.51 % [+8.85; +15.60] | -1.16 pp [-3.63; +1.46] | das features |
| 0.01 | +11.35 % [+6.12; +15.47] | +11.89 % [+7.98; +15.46] | -0.54 pp [-2.92; +1.95] | das features |
| 0.03 (melhor LA) | +11.35 % [+6.12; +15.47] | +11.63 % [+7.26; +15.46] | -0.27 pp [-2.69; +2.24] | das features |

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE LP0.001 | NMAE LA0.001 | NMAE LA0.03 | NMAE ONS prog | LA0.001-A | LA0.001-P | LA0.001-prog | A-prog | LA0.03-A | LA0.03-prog | NRMSE LA0.001 | NRMSE ONS prog |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 5.36 % | 4.70 % | 4.52 % | 3.61 % | +0.12 pp [-0.08; +0.34] | -0.39 pp [-0.63; -0.15] | +1.09 pp [+0.77; +1.44] | +0.96 pp [+0.67; +1.31] | -0.06 pp [-0.21; +0.13] | +0.91 pp [+0.60; +1.27] | 6.17 % | 4.75 % |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 5.03 % | 4.73 % | 4.59 % | 3.24 % | +0.02 pp [-0.22; +0.27] | -0.09 pp [-0.38; +0.22] | +1.49 pp [+1.13; +1.89] | +1.47 pp [+1.11; +1.90] | -0.12 pp [-0.31; +0.11] | +1.35 pp [+0.97; +1.79] | 6.28 % | 4.26 % |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 6.07 % | 4.63 % | 4.37 % | 4.40 % | +0.33 pp [+0.05; +0.63] | -1.01 pp [-1.34; -0.71] | +0.23 pp [-0.08; +0.60] | -0.11 pp [-0.37; +0.19] | +0.07 pp [-0.22; +0.36] | -0.04 pp [-0.28; +0.28] | 5.92 % | 5.67 % |

## Leitura

Escrita à mão depois do resultado; os números são os das tabelas acima. Nada muda em produção, na sombra ou no protocolo.

**O ganho da H50 é das features.** Os 9 índices regionais rendem o mesmo no modelo linear e no LightGBM: em CRPS completo, LA contra LP dá +12,51 % [+8,85; +15,60] com `alpha` 1e-3 (+11,89 % com 1e-2, +11,63 % com 3e-2), contra +11,35 % [+6,12; +15,47] de A contra P. A interação, (A contra P) − (LA contra LP), fica em −1,16 pp [−3,63; +1,46] no `alpha` primário e −0,27 pp [−2,69; +2,24] no melhor: não há evidência de que o LightGBM aproveite os índices mais que uma regressão linear. O RMSE do q50 conta a mesma história (+12,56 % no linear, +8,97 % no LightGBM). A leitura fixada no desenho sai "das features" nos três `alpha`. Os ganhos são estáveis nos dois anos: no linear, +11,75 % em 2025 e +13,73 % em 2026 (1e-3), com IC acima de 0 nos dois.

**A margem do modelo é a mesma com ou sem os índices, e pequena contra um linear bem regularizado.** A contra LA: +7,35 % [+3,46; +11,04] com 1e-3, +2,58 % [−0,58; +5,91] com 1e-2 e +1,79 % [−1,42; +5,32] com 3e-2 (empate). Com as features de produção, P contra LP repete a H57 casa por casa (+8,56 %, +3,17 %, +2,10 %), o que serve de conferência independente do caminho de código. A margem está toda em 2025 (A contra LA com 3e-2: +3,67 % [−0,43; +8,70] em 2025, −1,04 % [−6,12; +3,45] em 2026). No RMSE do q50, o linear com 1e-2 erra pontualmente menos que A (A contra LA com 1e-2: −2,25 % [−6,05; +1,96]), dentro do ruído.

**O que foi pedido, LA contra A e contra P.** Contra A (`ne_points`): −7,93 % [−12,40; −3,59] com 1e-3 (A melhor), −1,83 % [−5,61; +1,40] com 3e-2 (empate). Contra P (produção antiga): +4,32 % [−0,55; +8,62] com 1e-3 e +9,73 % [+4,74; +13,81] com 3e-2. Uma regressão quantílica linear com as features da H50 ganha do LightGBM com as features de produção.

**Calibração.** A cobertura de 80 % fica entre 0,798 e 0,803 em todos os braços: o calibrador compartilhado faz o trabalho. A mediana muda. P(y ≤ q50) é 0,614 [0,584; 0,646] em P e 0,623 [0,589; 0,662] em A, contra 0,539 a 0,590 no linear, que sobe com o `alpha`. O viés da mediana da H121 é, portanto, maior no LightGBM. O desvio máximo do PIT também é menor no linear (0,019 a 0,030, contra 0,038 em P e 0,041 em A). O intervalo do linear é mais largo com 1e-3 (5035 MW contra 4376 MW de A) e se aproxima com 3e-2 (4668 MW).

**Contra o ONS.** Em todas as horas, o NMAE do q50 é 4,57 % em A e 4,52 % em LA com 3e-2 (diferença −0,06 pp [−0,21; +0,13]); os dois ficam acima do `val_programado` (3,61 %): A +0,96 pp [+0,67; +1,31], LA 3e-2 +0,91 pp [+0,60; +1,27]. A distância está nas horas com corte (A +1,47 pp [+1,11; +1,90], LA 3e-2 +1,35 pp [+0,97; +1,79]); sem corte, os dois empatam com o ONS (A −0,11 pp [−0,37; +0,19], LA 3e-2 −0,04 pp [−0,28; +0,28]). Trocar o modelo não fecha a distância do corte; o que falta é informação sobre o corte, não capacidade do modelo. O `val_programado` sai ~7 h depois da nossa emissão das 13:00.

### Limitações

- Período de desenvolvimento, já visto por muitos estudos; o melhor `alpha` (3e-2) foi escolhido na própria janela pontuada e é otimista para o linear de propósito. O primário (1e-3) é o congelado da H57. A grade de três `alpha` é a da H57, não uma busca nova.
- Uma família de modelo linear (por hora, L1, sem interações nem splines) e um único LightGBM (os hiperparâmetros de produção, sem ajuste). Nenhum dos dois foi ajustado para este quadro.
- A é o braço gravado da H50 (walk-forward fora da amostra), não o artefato servido ao vivo pela `ne_points`; a busca ao vivo vem da Single Runs API, não do arquivo previous-runs.
- O IC da interação é uma diferença de dois ganhos de razão, com os quatro braços sorteados nos mesmos blocos de 7 dias; não há correção para múltiplas comparações (16 comparações, por ano e no total, e três `alpha`): é descrição, e algum IC pode excluir 0 por acaso.
- A estratificação por corte usa o realizado do dia-alvo (depois do fato) e o `val_programado` sai ~7 h depois da emissão; as horas com corte são 68 % das pontuadas.
- A carga da máquina estava alta durante as duas execuções (load average até ~250, por outros processos; a da última está em "Verificações"). Não muda os números: uma segunda execução com `--recompute` (os 6 braços lineares reajustados do zero) deu `results.json` idêntico ao da primeira e o mesmo documento, a menos da linha da carga.
- O desvio máximo do PIT não tem IC; P(y ≤ q50) e a cobertura têm IC de bloco de 7 dias.

### Decisões em aberto para o autor

- Usar LA (regressão quantílica linear com as features da H50) como a referência forte citada para a eólica do NE no artigo e no site, no lugar do R da H57 com as features de produção.
- Testar no prospectivo um LA como reserva barata da `ne_points` (empata com A em CRPS com `alpha` 3e-2 e tem mediana menos enviesada); exigiria pré-registro próprio e entraria na família de Holm do placar.

### Linha sugerida para o ledger (H122)

Não foi acrescentada ao `hypothesis_ledger.md`, que outro agente está editando; fica aqui para quem integra:

```
| H122 | 2026-11-03 | `ne_points_linear_qr.md` | Descritivo, sem pré-registro, sem veredito, fora da família de promoção (como H64/H70/H112/H117/H118): a regressão quantílica linear por hora da H57 (`strong_baseline.qr_walk_forward`; alpha 1e-3 primário, 1e-2 e 3e-2 de sensibilidade) com as features da H50 (LA, 69) e com as de produção (LP, 60), no quadro e nas linhas da H50, contra A (`ne_points`) e P lidos dos caches (conferidos contra o quadro, Δ = 0), mesmo calibrador de produção; tabela 2 × 2 modelo × features e interação com IC de bloco conjunto (`scripts/experiments/ne_points_linear_qr.py`) | eol | 0 | 0 (alphas herdados da H57; o melhor de 3 é descritivo) | n (desenho commitado antes dos braços novos; A e P já conhecidos) | features no linear +12,51 % [+8,85; +15,60] (1e-3) a +11,63 % (3e-2) contra +11,35 % no LightGBM; interação −1,16 pp [−3,63; +1,46] a −0,27 pp: o ganho da H50 é das features; A contra LA +7,35 % [+3,46; +11,04] (1e-3) e +1,79 % [−1,42; +5,32] (3e-2, empate); LA 3e-2 contra P +9,73 % [+4,74; +13,81]; contra o ONS prog, a distância toda está nas horas com corte | nada; descritivo |
```
