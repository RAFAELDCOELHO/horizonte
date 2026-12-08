# Desacordo entre modelos e entre corridas do NWP como features de incerteza (H85)

## Pré-registro

Escrito em 2026-10-23 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhum modelo foi ajustado com as colunas de desacordo, e nenhum CRPS, RMSE, cobertura, PIT ou ganho de qualquer braço com elas ou do placebo (definidos abaixo) foi calculado. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` (ou o fim do arquivo), sem as quebras de linha finais.

O estudo tem uma só parte, **H85a**, retrospectiva e de desenvolvimento, que decide só se as colunas viram candidata a sombra. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

A ideia é a I21 do levantamento de 2026-10-23: a dispersão entre previsões de corridas diferentes (previsão média defasada, "lagged average forecasting", Hoffman e Kalnay 1983, Tellus 35(2):100-118) e entre modelos diferentes indica quando a previsão perde habilidade. O projeto já carrega duas corridas por modelo (`NWP_VERSIONS = (1, 2)`) e três modelos (GFS, IFS, ICON), mas a receita escolhe **uma** corrida por hora-alvo (`select_version`) e entrega ao LightGBM as colunas de cada modelo lado a lado; o desacordo entre elas nunca foi uma coluna explícita. A H33 (`advanced_d1.md`: vizinhança, direção, defasagens, corte do ONS) e a H38 (AIFS) não são isto: nenhuma resume o desacordo. A H76 usa a dispersão de um **ensemble** (IFS ENS, 51 membros) para a eólica do NE; a H85 usa informação que já está em cache, sem extração nova. O que não foi visto: nenhum modelo foi ajustado com estas colunas.

### Hipótese

Resumos explícitos do **desacordo entre os três modelos** (GFS, IFS, ICON, na corrida selecionada) e da **revisão entre as duas corridas** de cada modelo (a corrida mais nova contra a anterior) informam ao LightGBM quando o NWP é menos confiável e reduzem o CRPS completo da D+1 contra a receita de produção, e o ganho não vem de colunas quaisquer (placebo: as mesmas colunas permutadas entre dias).

### Séries

Células decisivas (**m = 3**): `ne_eol`, `ne_sol` e `cacimbas` (usina prioritária). `malhadinha` é **controle**: nunca pode piorar. Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, UTC−3 (Fortaleza).

### Dados e colunas (fixados aqui)

Só os caches locais (nenhuma chamada à Open-Meteo). A receita de produção de cada série (modelo b multi-NWP com GFS + IFS + ICON) e o seu quadro de features não mudam; o estudo **acrescenta** colunas.

**Colunas M (desacordo entre modelos).** Para cada variável v e cada sítio s do quadro, sobre os três valores já presentes no quadro (corrida selecionada de cada modelo, hora-alvo, `nwp_<v>_<s>`, `nwp_ifs_<v>_<s>`, `nwp_icon_<v>_<s>`):

- `dis_sd_<v>_<s>` = desvio-padrão populacional (ddof = 0) dos três valores; `dis_rng_<v>_<s>` = máximo menos mínimo; NaN se qualquer dos três é NaN;
- se a série tem mais de um sítio: `dis_sd_<v>_mean` = média dos `dis_sd_<v>_<s>` sobre os sítios (NaN se algum falta).

Variáveis: eólica (`ne_eol`, `cacimbas`, `malhadinha`) = `wind_speed_100m`; solar (`ne_sol`) = `shortwave_radiation` e `cloud_cover`. Sítios: `ne_eol` = fortaleza, mossoro, caetite; `ne_sol` = juazeiro, petrolina, caetite; usinas = o próprio id da usina. Contagem: `ne_eol` 7 colunas, `ne_sol` 14, usina 2.

**Colunas R (revisão entre corridas).** Para cada variável v e sítio s, sobre as colunas `<v>_previous_day1` e `<v>_previous_day2` do cache de previsões anteriores do Open-Meteo de cada um dos três modelos, no instante-alvo (`target_time`), `d_m = previous_day1 − previous_day2` do modelo m:

- `rev_abs_<v>_<s>` = média sobre os três modelos de `|d_m|`; `rev_sgn_<v>_<s>` = média de `d_m`;
- **definidas só nas linhas em que a corrida selecionada é a versão 1 nos três modelos** (a `select_version` com o atraso de 8 h dá a versão 1 às horas-alvo 00 a 08 da emissão das 13:00; as horas 09 a 23 usam a versão 2, cuja anterior, a `previous_day3`, não está no cache local de nenhum sítio do NE). Nas outras linhas, NaN. NaN se qualquer dos seis valores da linha falta. Contagem: `ne_eol` 6 colunas, `ne_sol` 12, usina 2.

Estas colunas só usam corridas que a emissão das 13:00 de D já tem: a versão 1 das horas 00 a 08 de D+1 (corrida das 00 UTC de D, disponível às 08 UTC) e a versão 2, mais antiga.

**Dado que falta, e de onde viria (a parte R das horas 09 a 23 não pode ser feita aqui).** A revisão das horas 09 a 23 (versão 2 contra versão 3) pede a coluna `<v>_previous_day3` dos três modelos em cada sítio. Nos caches locais `data/raw/open_meteo/{gfs_global,ecmwf_ifs025,icon_global}/<sítio>/` só existem `previous_day1` e `previous_day2`. As usinas têm `previous_day1..7` nos caches `*_week/`, mas esses caches diferem dos principais nos mesmos instantes (maior |Δ| de 12,1 km/h no vento a 100 m de `previous_day1` em Cacimbas, medido em 2026-10-23 antes deste registro), e a mistura de dois downloads não é aceita sem registro à parte. A fonte seria a API de previous-runs do Open-Meteo (`previous-runs-api.open-meteo.com`, `<v>_previous_day3`), buscada pelo IP dos runners de produção e **não** desta máquina, para os cinco sítios do NE e as duas usinas, os três modelos e as quatro variáveis, de 2024-01-01 a 2026-10-12. Com ela, a revisão completa seria um registro seguinte (H85b); este registro mede o que o cache local dá.

### Braços

Todos com a receita de produção, o mesmo walk-forward mensal, `_PARAMS` (NE) ou a receita das usinas (`plants_d1.recipe`) **sem ajuste**, e o calibrador de produção. Mesmas linhas em todos os braços.

- **P** = produção recalculada pelo mesmo código, que tem de reproduzir os caches de produção bit a bit (|Δq50| máx. **0**).
- **M** = P + colunas M. **R** = P + colunas R. **X** = P + colunas M + R (o braço **primário**).
- **Xp** (placebo) = X com todas as colunas M e R permutadas entre os dias de emissão dentro de cada mês-calendário, semente 0, a **mesma** permutação para todas as colunas e para as 24 horas do dia, no treino e na previsão (o mecanismo do placebo das H76, H81 e H82: `sol_twostage.placebo_days`).
- Usinas: o LightGBM ganha as colunas; os membros da mistura (AE, N-HiTS, TFT) são os do cache de produção, **inalterados**, e a mistura, o viés de 14 dias e o calibrador são os de produção (como em `plants_obs_wind.arm`). O efeito chega diluído pelo peso 0,2 do LightGBM na mistura; é o que a produção entrega.

### H85a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com refit mensal. O aquecimento do conformal é o de produção.

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada) de X contra P, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, `night_blend.crps_block_skill`) a **98,33 %** (Bonferroni, m = 3). O IC de 95 % é reportado ao lado. "IC" sem nível é o de 98,33 %.
- **Secundárias:** ganho do RMSE do q50 de X contra P (IC 95 %); X contra Xp (CRPS, IC 98,33 %); cobertura de 80 %; largura; P(y ≤ q50); PIT de 10 classes (desvio máximo); por ano e por bloco de 6 h.
- **Descritivas (não decidem):** os ganhos de M e de R contra P e contra X; a correlação de postos (Spearman) entre `dis_sd_<v>_mean` (ou `dis_sd_<v>_<site>` nas usinas) e `|y − q50| / scale` nas horas pontuadas de P, por série; o ganho de X contra P por tercil de `dis_sd`; a importância (ganho) das colunas no último ajuste; o número de linhas com as colunas R definidas; o skill contra a referência forte R da H57 onde estiver em cache.

#### Portão G85 (vira candidata a sombra?)

Calculado por `scripts/experiments/nwp_disagreement.py --stage describe`, a criar depois do commit deste registro. Vale para a célula s (`ne_eol`, `ne_sol`, `cacimbas`) se, ao mesmo tempo:

1. **CRPS completo contra a produção:** ganho de X contra P ≥ **1,0 %** (estimativa pontual) **e** limite inferior do IC (98,33 %) > 0;
2. **Placebo:** ganho de CRPS de X contra Xp com limite inferior do IC (98,33 %) > 0;
3. **Estabilidade:** ganho pontual de CRPS de X contra P > 0 em 2025 e em 2026 separadamente;
4. **RMSE do q50:** ganho pontual de X contra P ≥ 0;
5. **Calibração:** cobertura do intervalo de 80 % de X em **0,80 ± 0,03** e desvio máximo do PIT de 10 classes de X **menor ou igual** ao de P mais 0,01;
6. **Controle:** na `malhadinha`, X contra P com estimativa pontual ≥ −0,5 % **e** limite superior do IC de 95 % > 0. Se o controle falha, o portão não vale em nenhuma célula;
7. **Igualdade:** P reproduz os caches de produção (|Δq50| máx. 0) em todas as séries.

Se G85 vale em s, X é **candidata a sombra** em s (rótulo máximo; nada é declarado por este estudo). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_nwp_disagreement.py`:

1. **Colunas M só das colunas do quadro.** As colunas M são função exata dos três valores do quadro na linha; trocar os valores de qualquer outra linha não muda nada; uma versão que usa a corrida **mais nova** que a selecionada (a que não existe na emissão) é apanhada.
2. **Colunas R só onde a versão 1 existe na emissão.** R é NaN nas horas-alvo 09 a 23, é a diferença `previous_day1 − previous_day2` exata nas horas 00 a 08, e uma versão que também preenche as horas 09 a 23 com a `previous_day1` (uma corrida não disponível às 13:00) é apanhada pelo teste de disponibilidade (`run_available_at` ≤ emissão).
3. **Envenenamento do futuro, tolerância zero.** Corromper o realizado, todo NWP de corridas e horas posteriores ao corte de produção do primeiro dia de um mês do recorte, e o `y` posterior, não muda as colunas nem os quantis de X de nenhum dia de emissão até D; envenenar a partir de D−2 as colunas de entrada do dia muda as colunas, para provar que o teste não é vazio.
4. **Junção.** As colunas de X são exatamente as de M e as de R, sem colisão de nomes com as de produção; a permutação de Xp é uma só para todas as colunas e as 24 horas, no treino e na previsão (uma versão que permuta cada bloco à parte falha).
5. **Contagem e nomes.** `ne_eol` 7 + 6 colunas, `ne_sol` 14 + 12, usina 2 + 2, nos nomes acima.
6. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** o P do estudo é `operational_d1.walk_forward` (NE) ou a receita de `plants_obs_wind` (usinas), bit a bit, e rodar o estudo não altera nenhum insumo de produção.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a produção de cada série; não há sombra de desacordo. X só entra na família de promoção se vencer P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50 (o recorte já foi visto por outros diagnósticos, declarado). Entrando, m = 11 passa a 11 + (nº de células que entram); sem isso, X fica descritiva e m não muda. Para a `ne_eol`, X é uma segunda fonte além das sombras `ne_ens` (H76b) e `plan_cut_state` (H81); o registro não as combina (isso seria outro nome, como a H82).

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive o G85); M e R isoladas, a correlação de postos, os recortes por ano, bloco e tercil (descrevem, não decidem); qualquer variante derivada depois de ver resultado (outras estatísticas de dispersão, outras variáveis, o AIFS, pesos entre modelos, interações à mão, colunas só de alguns sítios): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, a receita de produção nem o `forecast_daily`; não busca dado novo; não chama a Open-Meteo; não declara sombra; não aparece no site, nos endpoints nem em produto nenhum. Parâmetros livres escolhidos com dados: **0**.

### Fora do escopo

O AIFS como quarto modelo (H38), a revisão das horas 09 a 23 (precisa de `previous_day3`, ver "Dado que falta"), o desacordo dentro de um ensemble (H76), e qualquer série além das quatro.

### Leituras que o registro deixa ao código

- A ordem das colunas (as de produção, depois M, depois R) e o nome dos arquivos de saída e do `gate.json`.
- Como o valor `previous_day1`/`previous_day2` do instante-alvo é lido do cache (a mesma leitura de `operational._add_nwp`), e o tratamento do fuso (UTC−3).
- O tratamento das linhas em que a corrida selecionada caiu para a versão mais antiga por buraco no arquivo (`older_run_used`): as colunas R dessas linhas são NaN.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/nwp_disagreement.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/nwp_disagreement.py --stage describe` em 2026-10-23. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se as colunas viram candidata a sombra (portão G85), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_nwp_disagreement.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. As leituras que o texto deixou ao código estão em "Desvio do pré-registro".

### Verificações

- NE eólica: 15414 horas pontuadas em 646 dias de emissão; colunas M 7 e R 6; colunas R definidas em 37.7 % das horas pontuadas; P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00.
- NE solar: 7738 horas pontuadas em 646 dias de emissão; colunas M 14 e R 12; colunas R definidas em 26.4 % das horas pontuadas; P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00.
- Cacimbas: 15438 horas pontuadas em 647 dias de emissão; colunas M 2 e R 2; colunas R definidas em 37.7 % das horas pontuadas; P contra o cache de produção: lgbm: 0.00e+00 (faltantes 0), seed: 0.00e+00 (faltantes 0).
- Malhadinha: 15438 horas pontuadas em 647 dias de emissão; colunas M 2 e R 2; colunas R definidas em 37.7 % das horas pontuadas; P contra o cache de produção: lgbm: 0.00e+00 (faltantes 0), seed: 0.00e+00 (faltantes 0).

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

**NE eólica**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 0,803 | 5032 | 0,0380 |
| M | 1118.2 | 2101.5 | 0,609 | 0,803 | 0,803 | 5012 | 0,0359 |
| R | 1122.5 | 2108.5 | 0,615 | 0,801 | 0,801 | 5043 | 0,0381 |
| X | 1120.7 | 2104.3 | 0,611 | 0,802 | 0,802 | 5022 | 0,0370 |
| Xp | 1117.2 | 2095.2 | 0,612 | 0,802 | 0,802 | 5003 | 0,0346 |

**NE solar**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| M | 494.1 | 938.2 | 0,486 | 0,800 | 0,800 | 2255 | 0,0119 |
| R | 495.8 | 940.1 | 0,481 | 0,800 | 0,800 | 2275 | 0,0128 |
| X | 498.1 | 944.4 | 0,482 | 0,801 | 0,801 | 2295 | 0,0116 |
| Xp | 495.8 | 939.5 | 0,485 | 0,799 | 0,799 | 2277 | 0,0097 |

**Cacimbas**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 9.7 | 17.6 | 0,523 | 0,799 | 0,803 | 43 | 0,0292 |
| M | 9.7 | 17.6 | 0,523 | 0,800 | 0,804 | 43 | 0,0292 |
| R | 9.7 | 17.6 | 0,524 | 0,800 | 0,804 | 43 | 0,0290 |
| X | 9.7 | 17.6 | 0,523 | 0,800 | 0,804 | 43 | 0,0292 |
| Xp | 9.7 | 17.6 | 0,523 | 0,800 | 0,804 | 43 | 0,0283 |

**Malhadinha**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 2.7 | 4.9 | 0,534 | 0,807 | 0,807 | 12 | 0,0603 |
| M | 2.7 | 4.9 | 0,533 | 0,807 | 0,807 | 12 | 0,0601 |
| R | 2.7 | 4.9 | 0,533 | 0,807 | 0,807 | 12 | 0,0607 |
| X | 2.7 | 4.9 | 0,533 | 0,807 | 0,807 | 12 | 0,0599 |
| Xp | 2.7 | 4.9 | 0,533 | 0,807 | 0,807 | 12 | 0,0609 |

### Ganhos de CRPS completo (IC 98,33 % de bloco de 7 dias; IC de 95 % ao lado) e de RMSE do q50 (IC 95 %)

**NE eólica**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| X vs P | +0,09 % [-0,61; +0,91] | +0,09 % [-0,49; +0,77] | +0,10 % | +0,07 % | +0,12 % [-0,49; +0,80] | +0,07 % | +0,20 % |
| X vs Xp | -0,31 % [-1,14; +0,52] | -0,31 % [-1,01; +0,33] | -0,34 % | -0,28 % | -0,43 % [-1,10; +0,24] | -0,33 % | -0,59 % |
| M vs P | +0,31 % [-0,25; +0,97] | +0,31 % [-0,18; +0,87] | +0,32 % | +0,30 % | +0,25 % [-0,25; +0,82] | +0,25 % | +0,26 % |
| R vs P | -0,07 % [-0,96; +0,83] | -0,07 % [-0,76; +0,68] | -0,02 % | -0,13 % | -0,08 % [-0,86; +0,76] | -0,26 % | +0,18 % |
| M vs X | +0,22 % [-0,53; +1,00] | +0,22 % [-0,47; +0,84] | +0,21 % | +0,22 % | +0,13 % [-0,48; +0,79] | +0,18 % | +0,06 % |
| R vs X | -0,16 % [-0,85; +0,59] | -0,16 % [-0,75; +0,41] | -0,13 % | -0,21 % | -0,20 % [-0,86; +0,40] | -0,33 % | -0,02 % |
| Xp vs P | +0,40 % [-0,24; +1,15] | +0,40 % [-0,13; +0,98] | +0,44 % | +0,35 % | +0,55 % [+0,09; +1,10] | +0,40 % | +0,78 % |

**NE solar**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| X vs P | -0,63 % [-1,78; +0,29] | -0,63 % [-1,65; +0,13] | -1,52 % | +0,46 % | -0,72 % [-1,98; +0,26] | -1,49 % | +0,13 % |
| X vs Xp | -0,48 % [-1,43; +0,58] | -0,48 % [-1,27; +0,41] | -1,60 % | +0,90 % | -0,52 % [-1,42; +0,42] | -1,51 % | +0,55 % |
| M vs P | +0,19 % [-0,65; +1,02] | +0,19 % [-0,52; +0,89] | +0,04 % | +0,37 % | -0,06 % [-0,84; +0,75] | -0,18 % | +0,06 % |
| R vs P | -0,15 % [-1,00; +0,68] | -0,15 % [-0,87; +0,52] | +0,01 % | -0,36 % | -0,27 % [-1,15; +0,57] | +0,23 % | -0,81 % |
| M vs X | +0,81 % [-0,05; +1,85] | +0,81 % [+0,13; +1,72] | +1,54 % | -0,09 % | +0,65 % [-0,15; +1,76] | +1,29 % | -0,06 % |
| R vs X | +0,47 % [-0,50; +1,76] | +0,47 % [-0,33; +1,52] | +1,50 % | -0,82 % | +0,45 % [-0,57; +1,86] | +1,70 % | -0,94 % |
| Xp vs P | -0,15 % [-1,16; +0,63] | -0,15 % [-0,99; +0,51] | +0,08 % | -0,44 % | -0,20 % [-1,14; +0,49] | +0,01 % | -0,43 % |

**Cacimbas**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| X vs P | +0,01 % [-0,07; +0,08] | +0,01 % [-0,05; +0,06] | +0,05 % | -0,06 % | -0,02 % [-0,06; +0,03] | +0,01 % | -0,07 % |
| X vs Xp | +0,03 % [-0,04; +0,10] | +0,03 % [-0,03; +0,09] | +0,06 % | -0,02 % | -0,00 % [-0,05; +0,05] | +0,01 % | -0,02 % |
| M vs P | +0,03 % [-0,03; +0,09] | +0,03 % [-0,02; +0,08] | +0,02 % | +0,04 % | +0,04 % [-0,00; +0,08] | +0,04 % | +0,03 % |
| R vs P | +0,06 % [+0,00; +0,12] | +0,06 % [+0,01; +0,11] | +0,07 % | +0,05 % | +0,02 % [-0,02; +0,07] | +0,02 % | +0,03 % |
| M vs X | +0,02 % [-0,08; +0,13] | +0,02 % [-0,06; +0,11] | -0,03 % | +0,10 % | +0,06 % [-0,01; +0,13] | +0,03 % | +0,10 % |
| R vs X | +0,05 % [-0,01; +0,12] | +0,05 % [+0,00; +0,11] | +0,02 % | +0,11 % | +0,04 % [-0,00; +0,09] | +0,01 % | +0,10 % |
| Xp vs P | -0,02 % [-0,08; +0,03] | -0,02 % [-0,07; +0,02] | -0,01 % | -0,04 % | -0,02 % [-0,06; +0,02] | +0,00 % | -0,05 % |

**Malhadinha**

| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| X vs P | -0,01 % [-0,07; +0,06] | -0,01 % [-0,06; +0,04] | -0,02 % | -0,00 % | +0,02 % [-0,03; +0,07] | +0,02 % | +0,00 % |
| X vs Xp | -0,07 % [-0,15; +0,00] | -0,07 % [-0,14; -0,01] | -0,11 % | -0,01 % | -0,05 % [-0,11; +0,00] | -0,08 % | +0,00 % |
| M vs P | +0,05 % [-0,03; +0,15] | +0,05 % [-0,02; +0,13] | +0,07 % | +0,03 % | +0,08 % [+0,01; +0,16] | +0,12 % | +0,01 % |
| R vs P | +0,00 % [-0,04; +0,05] | +0,00 % [-0,03; +0,04] | -0,02 % | +0,04 % | +0,01 % [-0,02; +0,04] | +0,02 % | +0,01 % |
| M vs X | +0,06 % [+0,01; +0,15] | +0,06 % [+0,01; +0,13] | +0,09 % | +0,03 % | +0,06 % [+0,01; +0,14] | +0,10 % | +0,01 % |
| R vs X | +0,02 % [-0,06; +0,08] | +0,02 % [-0,05; +0,07] | +0,00 % | +0,04 % | -0,00 % [-0,07; +0,04] | -0,01 % | +0,00 % |
| Xp vs P | +0,06 % [-0,01; +0,14] | +0,06 % [+0,00; +0,13] | +0,09 % | +0,01 % | +0,07 % [+0,01; +0,13] | +0,10 % | -0,00 % |

### Descritivas (não decidem)

| série | coluna | Spearman(coluna, \|y − q50\| / capacidade) | X contra P, desacordo baixo | médio | alto | importância de M | importância de R |
|---|---|---|---|---|---|---|---|
| NE eólica | `dis_sd_wind_speed_100m_mean` | -0,009 | +0,08 % [-0,75; +0,95] | -0,53 % [-1,31; +0,32] | +0,71 % [-0,01; +1,48] | +1,57 % | +1,78 % |
| NE solar | `dis_sd_shortwave_radiation_mean` | 0,170 | -0,78 % [-2,27; +0,28] | -1,53 % [-2,83; -0,40] | +0,34 % [-0,83; +1,57] | +0,17 % | +0,11 % |
| Cacimbas | `dis_sd_wind_speed_100m_cacimbas` | 0,142 | +0,05 % [-0,05; +0,16] | -0,00 % [-0,09; +0,08] | -0,02 % [-0,10; +0,05] | +0,16 % | +0,82 % |
| Malhadinha | `dis_sd_wind_speed_100m_malhadinha` | 0,199 | -0,01 % [-0,08; +0,08] | -0,03 % [-0,10; +0,05] | -0,00 % [-0,08; +0,07] | +0,21 % | +0,48 % |

### Portão G85

| item | NE eólica | NE solar | Cacimbas |
|---|---|---|---|
| 1 CRPS de X contra P ≥ 1,0 % e IC > 0 | não vale | não vale | não vale |
| 2 X contra Xp com IC > 0 | não vale | não vale | não vale |
| 3 ganho > 0 em 2025 e 2026 | vale | não vale | não vale |
| 4 RMSE do q50 ≥ 0 | vale | não vale | não vale |
| 5 cobertura 0,80 ± 0,03 | vale | vale | vale |
| 5 PIT não pior que P + 0,01 | vale | vale | vale |
| 7 igualdade (P) | vale | vale | vale |
| 6 controle (Malhadinha: X contra P -0,01 %, IC 95 % [-0,06 %; +0,04 %]) | vale | vale | vale |

- NE eólica: X contra P, CRPS +0,09 % [-0,61; +0,91]; **G85 não vale**.
- NE solar: X contra P, CRPS -0,63 % [-1,78; +0,29]; **G85 não vale**.
- Cacimbas: X contra P, CRPS +0,01 % [-0,07; +0,08]; **G85 não vale**.

**Resultado de G85:** **não vale** em nenhuma célula: X fica **descritiva**, nada é emitido nem declarado.

<!-- G85 {"cells": {"cacimbas": false, "ne_eol": false, "ne_sol": false}, "control": true, "holds": false} -->

### Família de Holm (relato)

Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, X contra P (a entrada pede G85 e os dois limites inferiores, de CRPS completo e de RMSE do q50, > 0):

- NE eólica: CRPS +0,07 % [-0,99; +0,96], RMSE +0,20 % [-0,84; +1,11] → não entra na família.
- NE solar: CRPS +0,46 % [-0,63; +1,28], RMSE +0,13 % [-1,28; +1,22] → não entra na família.
- Cacimbas: CRPS -0,06 % [-0,15; +0,03], RMSE -0,07 % [-0,15; +0,01] → não entra na família.

### Leitura (descritiva, não é veredito)

1. **Nenhum ganho em nenhuma célula.** X contra P: eólica do NE +0,09 % [−0,61; +0,91] (IC 98,33 %), solar do NE −0,63 % [−1,78; +0,29], Cacimbas +0,01 % [−0,07; +0,08]; a Malhadinha, controle, −0,01 % (vale). O item 1 falha nas três células. O placebo Xp, com as mesmas colunas permutadas entre dias, rende na eólica do NE mais que X contra P (+0,40 % contra +0,09 %), o que indica que a variação observada é ruído de ajuste e não informação do desacordo.
2. **As partes isoladas não mudam isto.** Só o desacordo entre modelos (M, que cobre as 24 horas) dá +0,31 % [−0,25; +0,97] na eólica do NE e +0,19 % na solar; só a revisão entre corridas (R) dá −0,07 % e −0,15 %. Nenhum IC exclui 0.
3. **O desacordo quase não informa o erro da mediana.** A correlação de postos entre o desacordo médio dos três modelos e `|y − q50|` / capacidade em P é −0,009 na eólica do NE (nenhuma relação), +0,170 na solar e +0,142 e +0,199 nas usinas; mesmo onde há correlação, o LightGBM não ganha, porque a árvore já vê os valores de cada modelo lado a lado e recupera o desacordo deles. A parcela do ganho do último ajuste que cabe às colunas de M e de R é pequena (eólica do NE 1,6 % e 1,8 %; as outras séries entre 0,1 % e 0,8 %).
4. **Cobertura da parte R.** As colunas de revisão estão definidas em 37,7 % das horas pontuadas das eólicas (hora-alvo 00 a 08) e em 26,4 % das da solar. O que falta, a revisão das horas 09 a 23 (versão 2 contra versão 3), pede `previous_day3` dos três modelos nos sítios (ver "Dado que falta, e de onde viria" no pré-registro). Como M, que não depende do dado que falta e cobre todas as horas, também é nulo, não se espera que a revisão completa mude a conclusão.
5. **O portão G85 não vale em nenhuma célula.** Recomendação: descartar. Não vale pedir aos runners o `previous_day3` só para a H85b.

## Desvio do pré-registro

Escrito em 2026-10-23, **antes** de qualquer número do desacordo (nenhum modelo com as colunas M, R ou X foi ajustado em dado real; as únicas leituras de dado real foram os nomes e as colunas dos caches de previsões anteriores e do quadro de produção, a regra de versão por hora-alvo, e a diferença entre os caches `*_week/` e os principais). A seção "## Pré-registro" não muda (sha256 `0f138ce47d14…1eb08`). São leituras que o texto deixou ao código; nenhuma muda o método, as colunas, os braços, as métricas ou o portão.

1. **Regra da versão 1.** As horas-alvo 00 a 08 (UTC−3) de D+1 usam a versão 1 e as horas 09 a 23 usam a versão 2 nos três modelos, conferido por `select_version` com o atraso de 8 h e a emissão de D 13:00 (verificado antes do registro). O código usa `select_version` por modelo e exige a versão 1 nos três; o teste de disponibilidade confere `run_available_at(versão 1) ≤ emissão` nas linhas com R definido.
2. **Valores de R.** `previous_day1` e `previous_day2` são lidos do cache de cada modelo por `(sítio, instante-alvo)` com a mesma leitura de `data.operational._at`; qualquer dos seis valores ausente dá NaN na linha, inclusive a linha em que a corrida selecionada caiu para a versão anterior por buraco no arquivo (a versão 1 está ausente).
3. **Os insumos.** NE: o quadro e a lista de colunas de `recency_weights.ne_world` (a mesma receita de produção do H84, o multi-NWP GFS + IFS + ICON, linhas com buraco do arquivo descartadas) e os caches `stage_nwp` e `stage_nwp_extra` dos três modelos. Usinas: o quadro de produção de `plants_obs_wind.production_frame` (série do vintage `04d5e55`) e os caches de `plants_d1.stage_nwp` e `stage_nwp_extra`. Para a solar, as colunas M e R usam `shortwave_radiation` e `cloud_cover` dos sítios juazeiro, petrolina e caetite.
4. **Ordem das colunas.** As de produção, depois M (por variável, por sítio: `dis_sd_`, `dis_rng_`; depois `dis_sd_<v>_mean` se há mais de um sítio), depois R (por variável, por sítio: `rev_abs_`, `rev_sgn_`). Nomes sem o prefixo `nwp_`, de modo que a checagem de buraco de NWP do treino (`assert_nwp_complete`) não as inclui e o LightGBM trata o NaN nativamente.
5. **Entrega e igualdade.** NE: a entrega da H84 (`recency_weights.deliver_ne`) e P contra o cache `operational_d1_preds_{eol,sol}_b_mnwp.parquet` (q0.1, q0.5, q0.9, |Δ| exatamente 0, sem linha faltante). Usinas: `plants_obs_wind.reproduces_caches` (tolerância 1e-6 daquele estudo) e a entrega de `recency_weights.deliver_plant`. As usinas usam o `plants_obs_wind.walk_forward` com as colunas somadas à lista de features.
6. **Descritivas.** A coluna do Spearman é `dis_sd_<v>_mean` da primeira variável da série (a eólica: o vento; a solar: a radiação), ou `dis_sd_<v>_<usina>` nas usinas; os tercis são sobre as horas pontuadas; a importância é a parcela do ganho total (soma dos três boosters) de M e de R no ajuste do último mês de X.
7. **Mediana, cobertura, PIT, IC e Holm** seguem as leituras do desvio da H83 (a mediana da grade em todos os braços; cobertura do intervalo entregue e da grade; `algo_gate.block_skill_ci`; recortes e "Família de Holm" por IC de 95 %).
8. **Saídas.** `data/processed/nwp_disagreement/gate.json`; a seção "## Resultado" é gerada pelo script e gravada só se o sha256 do pré-registro confere.
