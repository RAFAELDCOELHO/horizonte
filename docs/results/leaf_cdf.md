# CDF condicional pelos pesos de folha do LightGBM (H88)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhuma matriz de folhas (`predict(pred_leaf=True)`) foi extraída de modelo nenhum do repositório, e nenhum CRPS, RMSE, cobertura, PIT, largura, tempo ou ganho de qualquer braço de folhas ou do placebo (definidos abaixo) foi calculado. Os únicos números vistos são os já registrados em `median_reliability.md`, `pit_recal.md` (H83), `recency_weights.md` (H84, que traz as métricas do braço P de produção) e `advanced_d1.md` (candidato 5, "mais quantis"), citados abaixo. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H88a**, retrospectiva e de desenvolvimento, que decide só se a forma por folhas vira candidata a sombra. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

Hoje a D+1 tem três LightGBM de pinball (q0.1, q0.5, q0.9) sobre `y / scale` (`src/models/d1.py`), o conformal Mondrian por hora com ACI (`MondrianMedian`, γ = 0,005) só nas âncoras q10/q90, e os outros 96 níveis da CDF entregue desenhados com a **forma dos resíduos da janela** (os últimos 60 resíduos `y − q50` da hora, `evaluation.probabilistic.dense_walk_forward` e `aligned_quantiles`): a forma é a mesma para toda hora-alvo da mesma hora do dia, qualquer que seja o tempo previsto. Medido: na eólica do NE, P(y ≤ q50) = 0,614 (`median_reliability.md`); a H83 (recalibração monótona da CDF inteira por PIT) falhou, e o que sobra é viés da mediana, não forma (`pit_recal.md`); a H33/`advanced_d1` (candidato 5: mais quantis de pinball independentes) não rendeu e **não** é repetida aqui. A H88 é outra coisa: não treina modelo novo; usa a partição do espaço de features que as árvores do booster q0.5 **de produção** já aprenderam como vizinhança, e lê a CDF condicional dos rótulos de treino nessa vizinhança (Quantile Regression Forest, Meinshausen 2006, JMLR 7:983–999, aplicada às árvores de um gradient boosting). A forma passa a depender da linha (do tempo previsto), e a mediana pode sair do q50 do booster. O que não foi visto: nenhuma folha, nenhum peso e nenhuma CDF de folhas, em nenhuma série.

### Hipótese

A CDF condicional ponderada pelas folhas do booster q0.5 de produção, `F̂(z | x) = Σ_i w_i(x) 1{Z_i ≤ z}` com `Z_i = y_i / scale_i` das linhas de treino do modelo do mês, multiplicada pela `scale` da linha e com o conformal de produção por cima, entregue como os 99 níveis, reduz o CRPS completo da D+1 contra a produção, e o ganho vem da forma **da própria linha** (placebo: a forma de folhas de outra linha da mesma hora).

### Séries

Células decisivas (**m = 3**): `ne_eol`, `ne_sol` e `cacimbas` (usina prioritária). `malhadinha` é **controle**: nunca pode piorar. Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, UTC−3 (Fortaleza).

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

1. **Modelo e árvores.** O modelo do mês m é o da produção, ajustado pelo mesmo código (NE: `operational_d1.walk_forward`, `models.d1._PARAMS`, 300 árvores, sem parada antecipada; usinas: `plants_obs_wind.walk_forward`, `WIND_PARAMS` e `WIND_EARLY_STOPPING`, as árvores do refit final). Usa-se **só o booster q0.5** e **todas** as suas árvores, com peso igual por árvore. Nenhum modelo é treinado a mais.
2. **Linhas de treino.** As linhas usadas no ajuste do modelo do mês, e só elas: `issue_date ≥ NWP_TRAIN_START`, `target_time ≤ obs_cutoff(m)`, `y` observado e `scale > 0`. As folhas delas vêm de `predict(_design(linhas), pred_leaf=True)` no booster já ajustado (todas as linhas de treino, sem levar em conta a subamostragem por árvore das usinas, `subsample = 0,7`).
3. **Pesos (Meinshausen 2006, eq. 4 e 5).** Para a linha de teste x e a árvore t, `w_i^t(x) = 1{L_t(i) = L_t(x)} / #{j : L_t(j) = L_t(x)}`, e `w_i(x) = (1/T) Σ_t w_i^t(x)` (soma 1). Uma folha de teste sem linha de treino (impossível no booster ajustado nessas linhas, mas tratado) sai da média e o peso é renormalizado sobre as árvores restantes.
4. **Quantis.** `Q_τ(x) = scale(x) · min{Z_(k) : Σ_{j ≤ k} w_(j)(x) ≥ τ − 1e−9}`, sobre os `Z` de treino ordenados (função degrau, sem interpolação; a tolerância de 1e−9 absorve o erro de soma em ponto flutuante), nos 99 níveis `τ = 0,01..0,99`, recortados em ≥ 0. É a **CDF de folhas** da linha.
5. **Normalização.** `Z = y / scale` e a multiplicação de volta pela `scale` da linha de teste, a mesma da produção.
6. **Conformal de produção por cima (decisão, com a justificativa).** O braço primário passa a CDF de folhas pelo calibrador de produção da série. Justificativa, fixada antes de qualquer número: (a) os rótulos das folhas são os **mesmos** rótulos de treino que o booster ajustou (sem bootstrap nem out-of-bag), e as folhas foram escolhidas para eles, então a CDF de folhas crua tende a ser estreita demais; (b) o treino vai de 2024-03 até o corte e o regime deriva (H63, ~8 %/ano na escala), o que nenhuma vizinhança de treino corrige e o ACI da produção corrige; (c) o portão pede cobertura de 80 % em 0,80 ± 0,03, que é a garantia que a produção entrega e que um estudo de **forma** não deve trocar. A CDF de folhas crua entra como braço descritivo (L0), para medir (a) e (b).

### Braços

Todos sobre as mesmas linhas (dia de emissão em 2025-01-01..2026-10-12, `y`, q50 e grade densa finitos em todos os braços; solar com `clearsky_ghi` > 0). "Alinhada" = `evaluation.probabilistic.aligned_quantiles(mediana, deslocamentos, lo, hi)` com os 99 níveis da CDF de folhas (em MW) como deslocamentos: a forma de folhas, deformada por partes para que os níveis 0,1 / 0,5 / 0,9 sejam exatamente `lo` / a mediana / `hi`.

**NE (eólica e solar).**

- **P** = produção recalculada pelo mesmo código, que tem de reproduzir os caches de produção **bit a bit** (q0.1, q0.5 e q0.9 contra `operational_d1_preds_{eol,sol}_b_mnwp.parquet`, |Δ| máx. **0**, nenhuma linha faltante; senão é defeito do estudo e o resultado não é lido). Entrega: o calibrador de produção (`CALIBRATOR`) sobre os resíduos do próprio braço, mediana, intervalo e grade recortados em [0, capacidade SIGA do dia de emissão].
- **L** (primário) = os níveis 0,1, 0,5 e 0,9 da CDF de folhas no lugar dos q0.1/q0.5/q0.9 do booster; o calibrador de produção roda sobre os resíduos `y − Q_0,5` (na solar, a normalização das horas do nascer usa a largura Q_0,9 − Q_0,1 de folhas, como a produção usa a do booster); a grade entregue é a CDF de folhas **alinhada** à mediana de folhas e ao intervalo conformal de L; recorte em [0, capacidade].
- **Lp** (placebo) = L com a forma de **outra linha**: mesma mediana e mesmo intervalo conformal de L, e os deslocamentos da CDF de folhas de uma outra linha de teste do mesmo mês e da mesma hora (um desarranjo determinístico dentro de cada grupo mês × hora: os índices embaralhados com a semente `(ano − 2000)·12 + mês` e cada um levado ao seguinte, em ciclo). Só a forma muda; a forma ainda é uma forma de folhas plausível, mas não é a da linha.
- **La** (descritivo) = a forma de folhas **alinhada às âncoras de produção** (mediana e intervalo de P): isola a forma.
- **Lm** (descritivo) = a mediana de folhas com a forma da janela de resíduos de produção (o `dense_walk_forward` de produção sobre o braço L): isola a mediana.
- **L0** (descritivo) = a CDF de folhas crua, sem conformal, recortada em [0, capacidade]; o intervalo é o dos seus níveis 0,1 e 0,9.

**Usinas (Cacimbas e Malhadinha).** O LightGBM é 20 % da mistura entregue (0,2 LightGBM + 0,8 média dos membros AE, N-HiTS e TFT do cache de produção, depois do viés de 14 dias, e o calibrador `mondrian_median_aci`), de modo que a mediana de folhas de um só componente não é a mediana entregue. Nas usinas a H88 testa **só a forma**:

- **P** = produção pelo pipeline de `plants_obs_wind` (`walk_forward`, `apply_bias`, `mix_with_members` com os membros do cache, inalterados, e o calibrador de produção), que tem de reproduzir os caches (`plants_obs_wind.reproduces_caches`: LightGBM `b_adv` e semente `calib_seed`, tolerância 1e−6 daquele estudo).
- **L** (primário das usinas) = a CDF de folhas do booster q0.5 do LightGBM da usina, **alinhada** à mediana e ao intervalo entregues por P (a forma de folhas aplicada ao centro e à largura da mistura entregue), recortada em [0, capacidade].
- **Lp** (placebo) = o mesmo com a forma de outra linha (o desarranjo do NE).

Nas usinas a mediana e o intervalo de L e Lp são os de P por construção: o ganho de RMSE do q50 é 0 e a cobertura é a de P.

### H88a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com refit mensal (nenhum ajuste nem nenhuma vizinhança vê o mês que pontua). O aquecimento do conformal é o de produção (a partir de 2024-10-01).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, `crps_dense_per_obs`) de L contra P, `1 − CRPS_L / CRPS_P`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, `algo_gate.block_skill_ci`) a **98,33 %** (Bonferroni, m = 3 células decisivas). O IC de 95 % é reportado ao lado. "IC" sem nível é o de 98,33 %.
- **Secundárias:** ganho do RMSE do q50 da grade (IC 95 %, `models.d1.block_bootstrap_skill`); cobertura do intervalo entregue e da grade (0,1–0,9); largura; P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10); por ano; L contra Lp (CRPS, IC 98,33 %).
- **Descritivas (não decidem):** La, Lm e L0 contra P; L contra La e contra Lm (a decomposição forma × mediana); a amostra efetiva média `1 / Σ w_i²` das linhas de teste do último mês; o tempo por emissão (item 8).
- **Tempo por emissão.** Para o modelo do último mês (2026-10) de cada série: o tempo de parede, com um fio, de `pred_leaf` do booster q0.5 sobre as linhas de treino, mais `pred_leaf` sobre as 24 linhas de um dia de emissão, mais os pesos e os 99 quantis; mediana sobre os 5 últimos dias de emissão até 2026-10-12, com `nice -n 15`, e o load average da máquina anotado ao lado. Reporta-se também o tempo sem a parte do treino (as folhas de treino guardadas no refit).

#### Portão G88 (vira candidata a sombra?)

Calculado por `scripts/experiments/leaf_cdf.py --stage describe`, a criar depois do commit deste registro. Vale para a célula s (`ne_eol`, `ne_sol`, `cacimbas`) se, ao mesmo tempo:

1. **CRPS completo contra a produção:** ganho de L contra P ≥ **1,0 %** (estimativa pontual) **e** limite inferior do IC (98,33 %) > 0;
2. **Placebo:** ganho de CRPS de L contra Lp com limite inferior do IC (98,33 %) > 0;
3. **Estabilidade:** estimativa pontual do ganho de CRPS de L contra P > 0 em 2025 e em 2026 separadamente;
4. **RMSE do q50:** ganho pontual de L contra P ≥ 0;
5. **Calibração:** cobertura do intervalo de 80 % de L em **0,80 ± 0,03** e desvio máximo do PIT de 10 classes de L **menor ou igual** ao de P mais 0,01;
6. **Controle:** na `malhadinha`, L contra P com estimativa pontual ≥ −0,5 % **e** limite superior do IC de 95 % > 0. Se o controle falha, o portão não vale em nenhuma célula;
7. **Igualdade:** P reproduz os caches de produção em todas as séries (NE |Δ| 0; usinas a tolerância de `reproduces_caches`);
8. **Custo:** a mediana do tempo por emissão (com a parte do treino) ≤ **60 s** na série.

Se G88 vale em s, a forma por folhas é **candidata a sombra** em s (rótulo máximo; nada é declarado por este estudo). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento e oráculo: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_leaf_cdf.py`:

1. **Oráculo calculado à mão.** Duas árvores, seis linhas de treino com `Z = 1..6`, folhas da árvore 1 `[0, 0, 0, 1, 1, 1]` e da árvore 2 `[0, 1, 0, 1, 0, 1]`; uma linha de teste na folha 0 da árvore 1 e na folha 1 da árvore 2. Pesos à mão: `[1/6, 1/3, 1/6, 1/6, 0, 1/6]`; CDF `F(1) = 1/6, F(2) = 1/2, F(3) = 2/3, F(4) = F(5) = 5/6, F(6) = 1`; quantis `Q_0,1 = 1`, `Q_0,5 = 2` (exatamente no degrau), `Q_0,51 = 3`, `Q_0,9 = 6`. A função do estudo tem de devolver esses pesos e quantis (sem LightGBM no teste).
2. **Só o passado.** A CDF de folhas do mês depende só das linhas com `target_time ≤ obs_cutoff(m)` e das features da própria linha de teste: corromper os rótulos posteriores ao corte e toda coluna dos dias de emissão posteriores ao mês não muda a CDF de folhas, a mediana nem a grade entregue dos dias do mês (tolerância zero).
3. **Controle vermelho permanente.** Uma versão que toma como vizinhança todas as linhas do quadro com `y` observado (inclusive as posteriores ao corte) é apanhada pelo teste 2.
4. **Placebo.** O desarranjo não tem ponto fixo em grupo de 2 ou mais linhas, fica dentro do grupo mês × hora, é determinístico, e Lp tem a mesma mediana e o mesmo intervalo de L.
5. **Produção intacta.** O P do estudo é `operational_d1.walk_forward` (NE) e `plants_obs_wind.walk_forward` (usinas) bit a bit, e rodar o estudo não altera nenhum insumo de produção.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a produção de cada série; não há sombra de forma da CDF. L só entra na família de promoção se vencer P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** RMSE do q50 ≥ 0 (nas usinas o RMSE é idêntico por construção; o recorte já foi visto pelos diagnósticos H60/H63/H83/H84, declarado). Na eólica do NE, a entrada pede também vencer, no mesmo recorte e com o mesmo IC, as sombras de mediana incumbentes `ne_bias` e `ne_bias_hl`, se o braço L mudar a mediana (o que a decomposição Lm dirá); como o estudo não recalcula essas sombras, isso fica para o registro da sombra. Entrando, m = 11 passa a 11 + (nº de células que entram); sem isso, L fica descritiva e m não muda.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive o G88); La, Lm, L0, os recortes por ano e a amostra efetiva (descrevem, não decidem); qualquer variante derivada depois de ver resultado (as folhas dos boosters q0.1/q0.9, peso por árvore diferente de 1/T, só as últimas árvores, interpolação entre degraus, rótulos out-of-bag, vizinhança com recência, CDF de folhas sem conformal como primária): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/models/d1.py`, `src/evaluation/probabilistic.py`, `forecast_daily`, a receita ou o calibrador de produção, nem nenhum artefato de `data/operational/models/`. A CDF de folhas vive só no script do estudo. Não declara sombra e não aparece no site, nos endpoints nem em produto nenhum.

### Fora do escopo

Guardar as folhas e os `Z` de treino no artefato do refit (a emissão de produção carrega só os boosters; uma sombra precisaria disso, e o tempo do item 8 mede as duas formas), a CDF de folhas dos boosters q0.1 e q0.9, uma floresta aleatória de verdade (outro modelo) e qualquer série além das quatro.

### Leituras que o registro deixa ao código

- A forma exata do desarranjo (a ordem embaralhada e o ciclo) e os nomes dos arquivos de saída e do `gate.json`.
- Como o cálculo dos pesos é feito (matriz esparsa de folhas ou laço por árvore), desde que dê os pesos da receita, item 3, conferidos pelo oráculo.
- Em qual passo do pipeline das usinas o `reproduces_caches` é conferido (o do estudo `plants_obs_wind`).
- A leitura dos caches de NWP sem rede (a emissão de 2026 está em cache local; o estudo não chama o Open-Meteo).

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts nice -n 15 python scripts/experiments/leaf_cdf.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/leaf_cdf.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a forma por folhas vira candidata a sombra (portão G88), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_leaf_cdf.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. As leituras que o texto deixou ao código estão em "Desvio do pré-registro".

### Verificações e custo

- NE eólica: 15414 horas pontuadas em 646 dias de emissão; P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00. Tempo por emissão (modelo de 2026-10, 22343 linhas de treino, 300 árvores): 0.40 s com o `pred_leaf` do treino, 0.137 s só com as 24 linhas (folhas do treino guardadas); amostra efetiva média 10563 linhas; load average [13.84, 11.14, 7.89].
- NE solar: 7738 horas pontuadas em 646 dias de emissão; P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00. Tempo por emissão (modelo de 2026-10, 22343 linhas de treino, 300 árvores): 0.26 s com o `pred_leaf` do treino, 0.106 s só com as 24 linhas (folhas do treino guardadas); amostra efetiva média 8122 linhas; load average [11.06, 10.91, 8.03].
- Cacimbas: 15438 horas pontuadas em 647 dias de emissão; P contra o cache de produção: lgbm: 0.00e+00 (faltantes 0), seed: 0.00e+00 (faltantes 0). Tempo por emissão (modelo de 2026-10, 22343 linhas de treino, 121 árvores): 0.07 s com o `pred_leaf` do treino, 0.049 s só com as 24 linhas (folhas do treino guardadas); amostra efetiva média 15195 linhas; load average [8.21, 10.15, 7.94].
- Malhadinha: 15438 horas pontuadas em 647 dias de emissão; P contra o cache de produção: lgbm: 0.00e+00 (faltantes 0), seed: 0.00e+00 (faltantes 0). Tempo por emissão (modelo de 2026-10, 22343 linhas de treino, 287 árvores): 0.16 s com o `pred_leaf` do treino, 0.109 s só com as 24 linhas (folhas do treino guardadas); amostra efetiva média 17520 linhas; load average [7.42, 9.63, 7.89].

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

**NE eólica**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 0,803 | 5032.3 | 0,0380 |
| L | 1532.9 | 3166.3 | 0,569 | 0,803 | 0,803 | 6198.6 | 0,0324 |
| Lp | 1538.9 | 3166.3 | 0,569 | 0,803 | 0,803 | 6198.6 | 0,0329 |
| La | 1116.9 | 2106.9 | 0,614 | 0,803 | 0,803 | 5032.3 | 0,0449 |
| Lm | 1570.8 | 3166.3 | 0,569 | 0,803 | 0,803 | 6198.6 | 0,0364 |
| L0 | 1964.0 | 3166.3 | 0,569 | 0,906 | 0,906 | 12717.6 | 0,0762 |

**NE solar**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244.2 | 0,0077 |
| L | 672.8 | 1383.1 | 0,410 | 0,791 | 0,791 | 2758.1 | 0,0826 |
| Lp | 675.9 | 1383.1 | 0,410 | 0,791 | 0,791 | 2758.1 | 0,0835 |
| La | 499.5 | 937.6 | 0,487 | 0,800 | 0,800 | 2244.2 | 0,0824 |
| Lm | 693.3 | 1383.1 | 0,410 | 0,791 | 0,791 | 2758.1 | 0,0497 |
| L0 | 982.4 | 1383.1 | 0,410 | 0,951 | 0,951 | 6857.3 | 0,1000 |

**Cacimbas**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 9.693 | 17.6 | 0,523 | 0,799 | 0,803 | 43.3 | 0,0292 |
| L | 9.665 | 17.6 | 0,523 | 0,799 | 0,799 | 43.3 | 0,0234 |
| Lp | 9.672 | 17.6 | 0,523 | 0,799 | 0,799 | 43.3 | 0,0233 |
| Pc | 9.664 | 17.6 | 0,523 | 0,799 | 0,799 | 43.3 | 0,0292 |

**Malhadinha**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 2.663 | 4.858 | 0,534 | 0,807 | 0,807 | 11.6 | 0,0603 |
| L | 2.658 | 4.858 | 0,534 | 0,807 | 0,807 | 11.6 | 0,0387 |
| Lp | 2.661 | 4.858 | 0,534 | 0,807 | 0,807 | 11.6 | 0,0390 |
| Pc | 2.658 | 4.858 | 0,534 | 0,807 | 0,807 | 11.6 | 0,0603 |

### Ganhos de CRPS completo (IC 98,33 % de bloco de 7 dias; IC de 95 % ao lado) e de RMSE do q50 (IC 95 %)

**NE eólica**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| L vs P | -36,66 % [-44,43; -28,40] | -36,66 % [-43,18; -30,40] | -34,93 % | -39,09 % | -50,28 % [-57,81; -42,87] | -48,21 % | -53,22 % |
| L vs Lp | +0,39 % [+0,27; +0,52] | +0,39 % [+0,29; +0,50] | +0,26 % | +0,57 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| Lp vs P | -37,19 % [-45,03; -28,88] | -37,19 % [-43,79; -30,89] | -35,28 % | -39,89 % | -50,28 % [-57,81; -42,87] | -48,21 % | -53,22 % |
| La vs P | +0,43 % [+0,05; +0,80] | +0,43 % [+0,13; +0,74] | +0,49 % | +0,35 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| Lm vs P | -40,04 % [-48,37; -31,50] | -40,04 % [-46,98; -33,27] | -38,10 % | -42,77 % | -50,28 % [-57,81; -42,87] | -48,21 % | -53,22 % |
| L0 vs P | -75,09 % [-85,51; -65,10] | -75,09 % [-83,72; -66,87] | -69,33 % | -83,20 % | -50,28 % [-57,81; -42,87] | -48,21 % | -53,22 % |
| L vs La | -37,25 % [-45,43; -28,72] | -37,25 % [-44,03; -30,77] | -35,60 % | -39,58 % | -50,28 % [-57,81; -42,87] | -48,21 % | -53,22 % |
| L vs Lm | +2,41 % [+1,84; +2,98] | +2,41 % [+1,96; +2,86] | +2,29 % | +2,58 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |

**NE solar**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| L vs P | -35,92 % [-43,12; -29,41] | -35,92 % [-41,89; -30,52] | -34,84 % | -37,23 % | -47,51 % [-56,35; -40,14] | -45,83 % | -49,32 % |
| L vs Lp | +0,46 % [+0,35; +0,56] | +0,46 % [+0,37; +0,55] | +0,46 % | +0,46 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| Lp vs P | -36,55 % [-43,79; -29,98] | -36,55 % [-42,64; -31,10] | -35,47 % | -37,87 % | -47,51 % [-56,35; -40,14] | -45,83 % | -49,32 % |
| La vs P | -0,90 % [-1,34; -0,50] | -0,90 % [-1,27; -0,55] | -0,83 % | -0,98 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| Lm vs P | -40,07 % [-47,90; -33,31] | -40,07 % [-46,49; -34,45] | -38,56 % | -41,91 % | -47,51 % [-56,35; -40,14] | -45,83 % | -49,32 % |
| L0 vs P | -98,46 % [-109,04; -88,19] | -98,46 % [-107,49; -90,80] | -96,40 % | -100,98 % | -47,51 % [-56,35; -40,14] | -45,83 % | -49,32 % |
| L vs La | -34,70 % [-41,85; -28,22] | -34,70 % [-40,60; -29,69] | -33,73 % | -35,90 % | -47,51 % [-56,35; -40,14] | -45,83 % | -49,32 % |
| L vs Lm | +2,96 % [+2,41; +3,52] | +2,96 % [+2,51; +3,39] | +2,68 % | +3,30 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |

**Cacimbas**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| L vs P | +0,29 % [-0,03; +0,58] | +0,29 % [+0,05; +0,52] | +0,42 % | +0,08 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| L vs Lp | +0,07 % [+0,01; +0,13] | +0,07 % [+0,02; +0,12] | +0,09 % | +0,04 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| Lp vs P | +0,22 % [-0,07; +0,51] | +0,22 % [-0,01; +0,44] | +0,34 % | +0,04 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| L vs Pc | -0,01 % [-0,30; +0,25] | -0,01 % [-0,25; +0,22] | +0,08 % | -0,16 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| Pc vs P | +0,30 % [+0,19; +0,43] | +0,30 % [+0,21; +0,40] | +0,34 % | +0,24 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |

**Malhadinha**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| L vs P | +0,18 % [-0,11; +0,53] | +0,18 % [-0,07; +0,46] | +0,55 % | -0,38 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| L vs Lp | +0,11 % [+0,02; +0,23] | +0,11 % [+0,03; +0,21] | +0,11 % | +0,12 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| Lp vs P | +0,07 % [-0,24; +0,41] | +0,07 % [-0,19; +0,36] | +0,44 % | -0,50 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| L vs Pc | -0,03 % [-0,34; +0,33] | -0,03 % [-0,27; +0,27] | +0,30 % | -0,53 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |
| Pc vs P | +0,21 % [+0,13; +0,29] | +0,21 % [+0,14; +0,28] | +0,25 % | +0,15 % | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % |

### Portão G88

| item | NE eólica | NE solar | Cacimbas |
|---|---|---|---|
| 1 CRPS de L contra P ≥ 1,0 % e IC > 0 | não vale | não vale | não vale |
| 2 L contra Lp com IC > 0 | vale | vale | vale |
| 3 ganho > 0 em 2025 e 2026 | não vale | não vale | vale |
| 4 RMSE do q50 ≥ 0 | não vale | não vale | vale |
| 5 cobertura 0,80 ± 0,03 | vale | vale | vale |
| 5 PIT não pior que P + 0,01 | vale | não vale | vale |
| 7 P reproduz os caches | vale | vale | vale |
| 8 tempo por emissão ≤ 60 s | vale | vale | vale |
| 6 controle (Malhadinha: L contra P +0,18 %, IC 95 % [-0,07 %; +0,46 %]) | vale | vale | vale |

- NE eólica: L contra P, CRPS -36,66 % [-44,43; -28,40]; **G88 não vale**.
- NE solar: L contra P, CRPS -35,92 % [-43,12; -29,41]; **G88 não vale**.
- Cacimbas: L contra P, CRPS +0,29 % [-0,03; +0,58]; **G88 não vale**.

**Resultado de G88:** **não vale** em nenhuma célula: a forma por folhas fica **descritiva**, nada é emitido nem declarado.

<!-- G88 {"cells": {"cacimbas": false, "ne_eol": false, "ne_sol": false}, "control": true, "holds": false} -->

### Família de Holm (relato)

Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, L contra P (a entrada pede G88, o limite inferior do CRPS completo > 0 e o RMSE do q50 ≥ 0):

- NE eólica: CRPS -39,09 % [-48,76; -29,36], RMSE -53,22 % [-65,53; -40,91] → não entra na família.
- NE solar: CRPS -37,23 % [-46,59; -28,91], RMSE -49,32 % [-61,64; -39,53] → não entra na família.
- Cacimbas: CRPS +0,08 % [-0,24; +0,41], RMSE +0,00 % [+0,00; +0,00] → não entra na família.

### Leitura (descritiva, não é veredito; escrita à mão depois dos números)

1. **No NE a vizinhança de folhas é quase a marginal.** A amostra efetiva média `1 / Σ w²` é de 10563 das 22343 linhas de treino na eólica e 8122 na solar: com árvores rasas de boosting (31 folhas, ~700 linhas por folha) cujas divisões depois da primeira seguem o gradiente do resíduo e não o nível do alvo, a média de 300 pertinências de folha mistura metade do treino. A mediana de folhas fica longe da do booster (RMSE do q50 −50,3 % na eólica, −47,5 % na solar, contra P) e L perde −36,7 % [−44,4; −28,4] e −35,9 % [−43,1; −29,4] de CRPS completo. A CDF crua (L0) é **larga demais**, não estreita como o registro previa no item 6 (cobertura 0,906 e 0,951, largura 2,5 a 3 vezes a de P): a justificativa (a) do conformal por cima estava errada no sinal, a (c) se confirma.
2. **A forma sozinha quase não muda nada.** Nas âncoras de produção (La, descritivo), a forma de folhas rende +0,43 % [+0,05; +0,80] na eólica do NE e perde −0,90 % [−1,34; −0,50] na solar; a decomposição L contra Lm (forma de folhas contra forma da janela, ambas na mediana de folhas) dá +2,4 % e +3,0 %, mas sobre um braço já 36 % pior.
3. **Usinas: o ganho é o recorte, não a forma.** Cacimbas L contra P +0,29 % [−0,03; +0,58] e Malhadinha +0,18 %, mas o braço Pc (a grade de produção só recortada na capacidade) rende +0,30 % [+0,19; +0,43] e +0,21 % [+0,13; +0,29], e L contra Pc é −0,01 % e −0,03 %: a forma de folhas nas âncoras da mistura não acrescenta nada.
4. **O placebo perde para L em todas as séries** (+0,07 % a +0,46 %, IC > 0): a forma da própria linha carrega um pouco mais que a de outra linha, mas o efeito é uma ordem de grandeza menor que o limiar de 1 %.
5. **Custo:** 0,07 a 0,40 s por emissão com o `pred_leaf` do treino (load average 7 a 14 na hora da medida), muito abaixo dos 60 s; o custo não é o que impede.
6. **O portão G88 não vale em nenhuma célula.** Recomendação: descartar a CDF de folhas do booster de produção. Os achados que sobram são hipóteses novas, nascidas de dado visto: (i) recortar em [0, capacidade] a grade das usinas, que hoje só recorta o intervalo (+0,2 a +0,3 % de CRPS completo, IC > 0 nas duas usinas); (ii) uma vizinhança de verdade (floresta aleatória ou árvores profundas treinadas para a CDF) seria outro modelo e outro registro.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número da CDF de folhas em dado real (nenhuma folha de modelo de produção foi extraída; os testes rodaram só em quadros sintéticos). A seção "## Pré-registro" não muda (sha256 `c68b50b4f1c5…1af3c2`). São leituras que o texto deixou ao código, ou que ele torna ambíguas; nenhuma muda o método, os braços primários, as métricas ou o portão.

1. **O placebo não é causal, e isso o favorece.** O desarranjo registrado (dentro do grupo mês × hora) pode dar a uma linha a forma de uma linha de um dia **posterior** do mesmo mês, cujas features ainda não existiam na emissão. Lp não é entregável; a informação a mais só pode deixá-lo mais forte, então o item 2 fica conservador para L. O teste de envenenamento por dia cobre os braços entregáveis (P, L, La, Lm, L0) e, em Lp, a mediana e o intervalo (que são os de L); um teste confere que a forma de Lp muda com o envenenamento (o efeito é real e declarado).
2. **O teste 2 em dois níveis.** A grade entregue usa, de propósito, os rótulos do próprio mês dia a dia (o conformal de produção soma o resíduo de D−1 na emissão de D), então "não muda a grade entregue dos dias do mês" sob o envenenamento posterior ao corte do mês não vale nem para a produção. O teste fica: (a) por mês, os quantis do booster e a CDF de folhas de **todas** as linhas do mês não mudam com os rótulos posteriores a `obs_cutoff(m)` e as features dos dias posteriores ao mês envenenados; (b) por dia, para um dia de emissão D no meio do mês, todos os braços entregáveis não mudam com os rótulos posteriores a `obs_cutoff(D)` e as features dos dias posteriores a D envenenados. O controle vermelho (teste 3) é a vizinhança feita de todas as linhas com rótulo do quadro.
3. **Usinas: o recorte na capacidade.** A grade de produção das usinas (`recency_weights.deliver_plant`, a de `plants_obs_wind`) recorta só o intervalo em [0, capacidade], não a grade; o registro manda recortar L e Lp em [0, capacidade]. Para que a comparação mostre a forma sem o efeito do recorte, entra o braço descritivo **Pc** (a grade de P recortada em [0, capacidade]) e as contas L contra Pc e Pc contra P. O portão continua L contra P, como registrado.
4. **Usinas: as âncoras.** A mediana e o intervalo de L e Lp nas usinas são as colunas 0,5, 0,1 e 0,9 da própria grade de P (o intervalo conformal sem recorte superior, com piso 0: as mesmas âncoras que a grade de P usa).
5. **NE: o fim do quadro.** O quadro do NE é cortado no último dia de emissão do cache de produção (2026-10-11), como na H84 (646 dias de emissão do NE); os modelos do mês e os intervalos anteriores não veem as linhas depois disso.
6. **Sem rede.** O carregador de NWP refaz o download do ano corrente do Open-Meteo; o script o troca por uma leitura só do cache local (falha alto se faltar arquivo) e recusa toda conexão de rede.
7. **Cálculo dos pesos.** Matriz esparsa folha × linha de treino (`scipy.sparse`), montada uma vez por modelo, em blocos de 256 linhas de teste; conferida contra o oráculo à mão e contra um laço simples por árvore num booster real. O tempo "só com as 24 linhas" inclui montar essa matriz (conservador).
8. **Testes vistos vermelhos** (defeito injetado por `mutate_leaf_cdf.py`, no rascunho da sessão, e o arquivo restaurado): tolerância 0 (o oráculo falha no degrau τ = 0,5), peso sem a média sobre as árvores (oráculo e laço falham), filtro de treino sem o corte do mês (os testes de igualdade com a produção e o de envenenamento por mês falham), doador igual à própria linha (os três testes do placebo falham), quantil interpolado (oráculo falha). Trocar `side="left"` por `side="right"` na busca não é apanhado: com a tolerância de 1e−9 os dois lados só diferem num empate exato da soma acumulada, um mutante equivalente.
9. **Saídas.** `data/processed/leaf_cdf/gate.json`; a seção "## Resultado" é gerada pelo script e gravada só se o sha256 do pré-registro confere.
