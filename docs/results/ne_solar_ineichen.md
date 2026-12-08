# Solar do NE: céu claro de Ineichen com turbidez de Linke e o índice de claridade previsto como features (H113)

## Pré-registro

Escrito em 2026-10-25 (BRT; 13:20 UTC) **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos (`docs/results/ne_solar_kt.md` e `scripts/experiments/ne_solar_kt.py`, H95, **com o resultado**; `docs/results/ne_solar_cut.md` e `scripts/experiments/ne_solar_cut.py`, H109, com o resultado; `sol_twostage.placebo_days`, `plants_obs_wind.placebo`; `recency_weights.ne_world`, `deliver_ne`, `equality_ne`; `data.operational.clearsky_ghi` e `_NWP_LOOKUPS`; `operational_d1.assert_nwp_complete`), a lista das 60 features de produção da solar do NE (nomes, nenhum valor) e três checagens da biblioteca **sem rede** (todo socket recusado): `pvlib` 0.16.1 lê a turbidez de Linke do arquivo embutido `pvlib/data/LinkeTurbidities.h5` (sha256 `34c7e4c0bf86…`) e a altitude do `pvlib/data/Altitude.h5` (sha256 `d3cad4677889…`; juazeiro 390 m, petrolina 390 m, caetite 922 m), e `pvlib.clearsky.ineichen` com zênite 0, massa de ar 1, T_L = 3 e altitude 0 dá 1054,17 W/m², igual à conta à mão da fórmula (abaixo). Nenhum modelo com as colunas novas foi ajustado e nenhuma coluna nova foi calculada sobre o quadro. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H113a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese, e o que já se sabe

- **I17 da varredura de 2026-10-23:** o céu claro de Ineichen–Perez com a turbidez de Linke (pvlib) descreve a atenuação por aerossol e vapor do local e da estação; o Haurwitz da produção (`data.operational.clearsky_ghi`, média dos três sítios `TECH_SITES["sol"]` no meio da hora) só depende do zênite. No NE semiárido a turbidez varia ao longo do ano (no arquivo do pvlib, em juazeiro, de ~3,5 a ~4,5 entre os meses).
- **H95** (`ne_solar_kt.md`): o índice de céu claro (Haurwitz, piso g0 = 50 W/m²) como **ALVO** do LightGBM perdeu: K contra P CRPS completo **−4,62 %**. **Diferença declarada:** aqui o alvo, o modelo, os parâmetros, o treino e a entrega são **os de produção, sem mudança**; o céu claro e o índice de claridade **previsto** entram só como **colunas de entrada** a mais. A H95 não diz nada sobre esta pergunta além de que mudar o alvo prejudica; nenhuma linha do ledger testou o Ineichen nem o índice de claridade do NWP como feature.
- **O que a produção já tem:** `clearsky_ghi` (Haurwitz, média dos sítios) e `kt_d1` (índice de céu claro **observado** de D−1, sobre o Haurwitz), além das colunas cruas `nwp_[ifs_|icon_]shortwave_radiation[_next]_<sítio>` dos três NWPs (GFS sem prefixo, IFS e ICON) nos três sítios. O índice de claridade **previsto** é uma razão de colunas que P já tem com um céu claro que P não tem; árvores aproximam razões mal. A expectativa a priori é, portanto, um efeito pequeno.
- **Números já vistos do mesmo período e da mesma base P** (H104, H109; `standard_metrics.md`, H89): P tem CRPS completo 495,0 MW e RMSE do q50 937,6 MW nas horas de sol; NMAE 7,62 % com corte e 4,45 % sem corte contra 6,73 % e 3,95 %/4,02 % do ONS. O período foi usado por muitos estudos da solar do NE; o portão G113 é **necessário, nunca suficiente**.

### Hipótese

Na D+1 da solar do NE, acrescentar à receita de produção o céu claro de Ineichen com turbidez de Linke por sítio e o índice de claridade previsto `kt = GHI do NWP / céu claro de Ineichen` por NWP e por sítio reduz o CRPS completo contra a produção, e o ganho vem da informação do próprio dia (não de colunas quaisquer com a mesma distribuição do mês).

### Série

`ne_sol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3 (Fortaleza). Célula única: **m = 1**, IC de 95 % (o portão exige os ICs ao mesmo tempo, um teste de interseção-união, sem correção). Sem série de controle (a eólica não tem céu claro; as usinas não entram).

### Dados

- **Quadro:** o de produção da solar do NE (`recency_weights.ne_world("sol")`: `operational_d1._multi_frames` com GFS + IFS + ICON, as mesmas linhas e as mesmas 60 features).
- **Céu claro de Ineichen:** `pvlib` 0.16.1 (versão instalada, gravada na proveniência com o sha256 dos dois arquivos `.h5`), sem dado novo e **sem rede**: `pvlib.location.Location(lat, lon)` com as coordenadas de `data.locations` (as mesmas do Haurwitz de produção) e a altitude que o próprio pvlib atribui (`Altitude.h5`), `get_clearsky(t, model="ineichen")` com os padrões do pvlib: turbidez de Linke de `pvlib.clearsky.lookup_linke_turbidity` (climatologia mensal embutida, interpolada para o dia), massa de ar absoluta com a pressão da altitude, `dni_extra` do dia, sem a correção de Perez (`perez_enhancement = False`).
- **Sem rede:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network` (a guarda `ne_solar_cut.guard`), chamados antes de ler qualquer dado; o pvlib roda depois da guarda.

### As colunas (fixadas aqui; mudar qualquer item é outro nome e outro registro)

Sítios `S` = `TECH_SITES["sol"]` = juazeiro, petrolina, caetite; NWPs = GFS (`nwp_shortwave_radiation_next_<s>`), IFS (`nwp_ifs_shortwave_radiation_next_<s>`) e ICON (`nwp_icon_shortwave_radiation_next_<s>`).

1. **`ine_cs_<s>`** (3 colunas): GHI de céu claro de Ineichen do sítio `s` em W/m² no **meio da hora-alvo** (`target_time` + 30 min), a mesma convenção do `clearsky_ghi` de produção. Instantâneo no meio da hora, não a média da hora (como a produção).
2. **`ine_kt_<nwp>_<s>`** (9 colunas): `nwp_[tag_]shortwave_radiation_next_<s> / max(ine_cs_<s>, g0)`, com **g0 = 50 W/m²** (o piso da H95, fixado aqui, não escolhido com dados). Usa a coluna `_next` (a média do NWP na hora que termina no rótulo seguinte, ou seja, a hora `[t, t+1)` cujo meio é o do céu claro); a coluna sem sufixo (hora anterior) não entra. À noite o NWP dá 0 e a coluna dá 0; nenhuma coluna é recortada nem preenchida.

Total: **12 colunas** novas. Nenhuma tem o prefixo `nwp_` (o `assert_nwp_complete` de produção não muda). `describe` para se alguma das 12 já estiver em P.

### Braços

Todos com o treino de produção (`ne_solar_kt.walk_forward_arm` sem fator, que é `operational_d1.walk_forward` bit a bit: refit mensal desde `WARMUP_START`, treino desde `NWP_TRAIN_START` com o corte de observação do mês, `models.d1.D1QuantileModel` com `_PARAMS` sem ajuste) e a entrega de produção (`recency_weights.deliver_ne`: calibrador da solar sobre os resíduos do próprio braço, grade densa de 99 níveis, recorte [0, capacidade SIGA do dia de emissão]).

- **P** = produção; reproduz o cache `operational_d1_preds_sol_b_mnwp.parquet` **bit a bit** (q0.1, q0.5, q0.9 crus; |Δ| máx. 0, nenhuma linha faltante; `recency_weights.equality_ne`), senão o estudo para (P roda sozinho primeiro).
- **K** (primário) = P + as 12 colunas.
- **Kp** (placebo, a regra da H90) = K com as 12 colunas permutadas entre dias de emissão dentro de cada mês-calendário (`sol_twostage.placebo_days`, semente 0: as 24 horas e as 12 colunas de um dia vêm juntas do dia doador), no treino e na previsão. As colunas de produção não são permutadas. **Declarado:** as `ine_cs` mudam pouco dentro do mês, então K contra Kp mede sobretudo o `kt` do próprio dia; e o doador pode ser um dia posterior a D no mesmo mês, o que só pode ajudar Kp (placebo conservador, como lido na revisão da H90).
- **Kh** (descritivo, a pergunta da I17: Ineichen ou só a razão?) = P + 9 colunas `hau_kt_<nwp>_<s>` = a mesma razão com o céu claro de **Haurwitz por sítio** (`Location(lat, lon).get_clearsky(t + 30 min, model="haurwitz")`, o modelo da produção, sítio a sítio) e o mesmo piso g0. Kh não decide nada.

### H113a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, intervalo e grade densa finitos, e `clearsky_ghi` > 0 (as horas de sol, `pit_recal.scored_rows`). Métricas de cada braço por `pit_recal.describe_arm` (CRPS completo da grade densa; q50 = mediana da grade), comparações por `ne_solar_kt.compare`.

- **Primária:** ganho relativo do **CRPS completo** de K contra P, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** K contra Kp; RMSE do q50 de K contra P (`models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** Kp contra P; Kh contra P e K contra Kh; a importância (ganho) das 12 colunas no último ajuste de K.
- **Métricas padrão contra o ONS (descritivas):** NMAE e NRMSE do q50 de P, K, Kp e Kh e do `val_previsao` e `val_programado` do ONS em % da capacidade SIGA da data-alvo, só nas horas de sol pontuadas, em todas, com corte e sem corte (corte do NE > 1 % da capacidade; o realizado do dia-alvo, estratificação depois do fato), com IC 95 % das diferenças K − P, K − ONS `prog`, P − ONS `prog` e K − Kh, pelas funções de `standard_metrics.py` (`ne_ons`, `siga_capacity`, `cut_state`, `score`). O `val_programado` sai depois da emissão das 13:00, com informação que a emissão não tem.

#### Portão G113 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_solar_ineichen.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra P:** ganho de K contra P com limite inferior do IC 95 % > 0;
2. **Placebo:** ganho de CRPS completo de K contra Kp com limite inferior do IC 95 % > 0;
3. **2026 (item 6):** estimativa pontual do ganho de CRPS de K contra P em 2026-01-01..2026-10-12 ≥ 0 (o IC é reportado);
4. **RMSE do q50:** ganho pontual de K contra P ≥ 0;
5. **Calibração:** cobertura do intervalo entregue de 80 % de K em **0,80 ± 0,02** e desvio máximo do PIT de K ≤ o de P + 0,01;
6. **Igualdade:** P reproduz o cache de produção bit a bit.

Se G113 vale, a variante é **candidata a sombra** `sol_ineichen` (rótulo máximo; declarar é decisão do Tier 1). Se não vale, fica **descritiva**.

### Vazamento e oráculo: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_solar_ineichen.py`:

1. **Oráculo do Ineichen, à mão.** Fórmula de Ineichen & Perez (2002) como o pvlib a implementa: `GHI = cg1 · I0 · cos z · exp(−cg2 · AM · (fh1 + fh2 · (T_L − 1)))`, `cg1 = 5,09e−5 · h + 0,868`, `cg2 = 3,92e−5 · h + 0,0387`, `fh1 = exp(−h/8000)`, `fh2 = exp(−h/1250)`. Com z = 0, AM = 1, T_L = 3, h = 0, I0 = 1364: `0,868 · 1364 · exp(−0,1161)` = **1054,17 W/m²**; com h = 390 m, o valor à mão correspondente. E a função do estudo, em juazeiro no meio da hora-alvo mais próxima do meio-dia solar de um dia em que a declinação ≈ a latitude (zênite < 1°), dá a fórmula à mão com cos z ≈ 1, a massa de ar da pressão de 390 m, I0 do dia e a T_L do arquivo, com tolerância de 0,5 % (o Haurwitz, a altitude 0 ou o início da hora em vez do meio saem dela).
2. **As colunas são pontuais:** a linha de (D, h) só lê o próprio `target_time` e as colunas `_next` da própria linha; corromper o NWP de todos os outros dias de emissão não muda as colunas de D.
3. **Envenenamento do futuro no walk-forward, tolerância zero.** Num mundo solar sintético, corromper o realizado depois do corte de observação do mês e as features (inclusive as `_next`) das emissões posteriores ao mês deixa os quantis crus de K e de Kp desse mês idênticos; corromper o NWP de um dia de emissão dentro do mês muda K (controle positivo).
4. **A produção fica intacta:** P é `operational_d1.walk_forward` bit a bit, rodar o estudo não altera o quadro, K é o quadro de produção com as 12 colunas, Kp é `placebo_days` de K sobre as 12 colunas, Kh tem as 9 razões de Haurwitz.
5. **Sem colisão:** uma lista de features de P que já contenha uma das colunas novas faz `describe` parar.
6. **Rede:** `describe` passa pela guarda sem rede (que recusa toda conexão) antes de ler qualquer dado.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a produção da solar do NE (P). K só entraria na família de promoção se G113 valesse **e** vencesse P em 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G113; os descritivos (Kp contra P, Kh, a importância, as métricas contra o ONS); qualquer variante derivada depois de ver o resultado (outro piso, a média da hora em vez do meio, outros sítios, só o Ineichen sem o `kt`, só o `kt`, a coluna sem `_next`, outra turbidez, o `kt` como alvo): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, `scripts/shadow*.py`, `train_shadow.py`, workflows, a emissão ou o site. Não declara sombra. Não acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_solar_ineichen.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_solar_ineichen.py --stage describe` em 2026-10-25. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se K vira candidata a sombra (portão G113), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_solar_ineichen.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.

### Insumos e verificações

- pvlib 0.16.1, `LinkeTurbidities.h5` sha256 `34c7e4c0bf86…`, `Altitude.h5` sha256 `d3cad4677889…`; altitude dos sítios juazeiro 390 m, petrolina 390 m, caetite 922 m; piso g0 = 50 W/m².
- As 12 colunas: 100.00 % finitas desde o início do arquivo de NWP (2024-03-01, as linhas do treino) e 100.00 % na janela; nas horas de sol da janela, a mediana do Ineichen médio dos sítios sobre o Haurwitz de produção é 0,954, o máximo do Ineichen 1105 W/m².
- P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00 → reproduz. Nenhuma coluna nova já estava em P.
- 7738 horas pontuadas (`clearsky_ghi` > 0) em 646 dias de emissão; 60 features em P, 72 em K e Kp, 69 em Kh.
- Proveniência: código `0be9861c0e37` (script sem alteração local: vale), lightgbm 4.7.0, pandas 3.0.6, numpy 2.5.4, `OMP_NUM_THREADS` = 3.
- Carga média (1, 5, 15 min) no início 5.8, 4.8, 3.7 e no fim 6.9, 5.4, 4.0.

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| K | 499.6 | 951.3 | 0,488 | 0,800 | 0,800 | 2302 | 0,0121 |
| Kp | 500.2 | 949.0 | 0,484 | 0,798 | 0,798 | 2302 | 0,0103 |
| Kh | 497.0 | 943.0 | 0,485 | 0,799 | 0,799 | 2249 | 0,0108 |

| comparação | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 (IC 95 %) | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |
|---|---|---|---|---|---|
| K vs P | -0,93 % [-2,03; -0,06] | -1,45 % [-2,69; -0,27] | -2,04 % [-3,77; -0,54] | +0,42 % [-0,61; +1,25] | -0,31 % [-1,41; +0,76] |
| K vs Kp | +0,11 % [-0,80; +0,86] | -0,23 % [-1,19; +0,65] | -0,27 % [-1,73; +0,87] | +0,59 % [-0,58; +1,69] | +0,44 % [-0,66; +1,48] |
| Kp vs P | -1,05 % [-1,94; -0,17] | -1,22 % [-2,17; -0,30] | -1,76 % [-2,96; -0,42] | -0,17 % [-1,67; +1,09] | -0,76 % [-2,27; +0,76] |
| Kh vs P | -0,39 % [-1,08; +0,22] | -0,57 % [-1,35; +0,19] | -0,74 % [-1,61; +0,14] | +0,04 % [-0,95; +0,79] | -0,28 % [-1,54; +0,69] |
| K vs Kh | -0,54 % [-1,45; +0,26] | -0,88 % [-1,86; +0,04] | -1,29 % [-2,91; -0,07] | +0,39 % [-0,48; +1,36] | -0,03 % [-1,03; +1,06] |

### Portão G113

- 1 K contra P com IC 95 % > 0: não vale
- 2 K contra Kp (placebo do mês) com IC 95 % > 0: não vale
- 3 item 6: ganho de K contra P em 2026 ≥ 0: vale
- 4 RMSE do q50 de K contra P ≥ 0: não vale
- 5 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01: vale
- 6 P bit a bit com o cache: vale

**Resultado de G113:** **não vale** → descritiva. Nada é declarado por este estudo.

<!-- G113 {"family": false, "holds": false, "items": {"1_vs_P": false, "2_placebo": false, "3_2026": true, "4_rmse": false, "5_calib": true, "6_equality": true}, "label": "descritiva"} -->

### Checagem do item 6 da política (contra a produção, P)

Recorte 2026-01-01..2026-10-12: K contra P CRPS +0,42 % [-0,61; +1,25], RMSE -0,31 % [-1,41; +0,76]. Entraria na família: não.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, só horas de sol pontuadas)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.

| horas | dias | métrica | P | K | Kp | Kh | ONS prev | ONS prog | K − P | K − prog | P − prog | K − Kh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 6,71 [6,41; 7,05] | 6,80 [6,46; 7,18] | 6,79 [6,47; 7,14] | 6,74 [6,41; 7,08] | 12,67 [11,72; 13,63] | 5,96 [5,70; 6,30] | +0,09 [+0,00; +0,18] | +0,84 [+0,49; +1,12] | +0,76 [+0,40; +1,02] | +0,06 [-0,01; +0,14] |
| todas | 644 | NRMSE | 9,03 [8,58; 9,52] | 9,18 [8,67; 9,77] | 9,14 [8,66; 9,67] | 9,09 [8,60; 9,60] | 18,22 [16,99; 19,38] | 8,07 [7,68; 8,54] | +0,15 [+0,04; +0,29] | +1,12 [+0,65; +1,52] | +0,96 [+0,50; +1,33] | +0,10 [-0,00; +0,21] |
| com corte | 618 | NMAE | 7,62 [7,23; 8,04] | 7,70 [7,28; 8,19] | 7,69 [7,28; 8,12] | 7,63 [7,24; 8,07] | 16,17 [15,10; 17,21] | 6,73 [6,38; 7,19] | +0,07 [-0,01; +0,18] | +0,96 [+0,49; +1,37] | +0,89 [+0,40; +1,29] | +0,07 [-0,01; +0,15] |
| com corte | 618 | NRMSE | 9,88 [9,34; 10,47] | 10,05 [9,46; 10,74] | 10,00 [9,44; 10,63] | 9,94 [9,38; 10,55] | 21,28 [20,04; 22,39] | 8,86 [8,35; 9,45] | +0,17 [+0,05; +0,33] | +1,20 [+0,58; +1,73] | +1,03 [+0,42; +1,52] | +0,12 [+0,02; +0,23] |
| sem corte | 626 | NMAE | 4,45 [3,99; 4,83] | 4,57 [4,08; 4,98] | 4,56 [4,10; 4,93] | 4,52 [4,05; 4,90] | 3,95 [3,65; 4,26] | 4,02 [3,70; 4,35] | +0,12 [+0,00; +0,25] | +0,54 [+0,22; +0,81] | +0,43 [+0,13; +0,68] | +0,05 [-0,06; +0,18] |
| sem corte | 626 | NRMSE | 6,43 [5,89; 6,85] | 6,53 [5,98; 6,97] | 6,53 [5,98; 6,95] | 6,51 [5,96; 6,90] | 5,52 [5,15; 5,90] | 5,64 [5,24; 6,05] | +0,10 [-0,06; +0,30] | +0,89 [+0,45; +1,26] | +0,79 [+0,33; +1,15] | +0,02 [-0,11; +0,21] |

Horas por estado de corte: com 5518, sem 2220, sem dado 0.

### Descritivas (não decidem)

Importância (ganho, três quantis) no último ajuste de K (mês 2026-10-01, 72 colunas): as 12 novas somam 4.9 %; `ine_cs_juazeiro` 2.5 % (5ª), `ine_cs_petrolina` 1.5 % (8ª), `ine_cs_caetite` 0.7 % (12ª), `ine_kt_gfs_juazeiro` 0.0 % (53ª), `ine_kt_gfs_petrolina` 0.0 % (58ª), `ine_kt_gfs_caetite` 0.0 % (56ª), `ine_kt_ifs_juazeiro` 0.0 % (50ª), `ine_kt_ifs_petrolina` 0.0 % (60ª), `ine_kt_ifs_caetite` 0.0 % (47ª), `ine_kt_icon_juazeiro` 0.0 % (44ª), `ine_kt_icon_petrolina` 0.0 % (59ª), `ine_kt_icon_caetite` 0.1 % (39ª). As oito maiores: `same_hour_d1` 73.7 %, `nwp_ifs_shortwave_radiation_next_juazeiro` 3.2 %, `doy_sin` 3.2 %, `same_hour_d7` 3.0 %, `ine_cs_juazeiro` 2.5 %, `nwp_icon_shortwave_radiation_next_juazeiro` 2.0 %, `clearsky_ghi` 2.0 %, `ine_cs_petrolina` 1.5 %.

Ganho pontual de K contra P por ano: 2025 -2,04 %, 2026 +0,42 %.

### Leitura e ressalvas (escritas depois dos números; não decidem)

- **2ª execução** (commit `0be9861`, só a linha da fração finita mudou, item 5 do desvio): `gate.json` igual campo a campo à 1ª (todos os braços, comparações, métricas padrão, importância e portão; fora a carga, a checagem das colunas e a proveniência), e o documento igual salvo essas três linhas. P reproduz os números de P da H104 e da H109 (CRPS 495,0 MW, RMSE 937,6 MW; NMAE 7,62 % com corte e 4,45 % sem corte).
- **Como feature, o índice de claridade previsto também não ajuda.** K perde de P no período (−0,93 % [−2,03; −0,06], RMSE −1,45 % [−2,69; −0,27]), sobretudo em 2025 (−2,04 %); 2026 fica em +0,42 % [−0,61; +1,25], dentro do ruído. A perda é bem menor que a da H95 (alvo, −4,62 %), mas o sinal é o mesmo.
- **O dia não acrescenta nada:** K contra o placebo Kp dá +0,11 % [−0,80; +0,86], e Kp perde de P quase o mesmo que K (−1,05 % [−1,94; −0,17]). A perda vem de ter as colunas, não do que elas dizem sobre o dia. No último ajuste as 9 `ine_kt` somam ~0,2 % da importância e as 3 `ine_cs` 4,7 % (a 5ª, a 8ª e a 12ª colunas). As `ine_cs` são uma função suave da hora, do dia do ano e do sítio que P já tem por `clearsky_ghi`, `hour` e `doy_*`; a leitura mais simples é que o LightGBM gasta divisões nelas. O índice de claridade previsto já está, para as árvores, nas colunas cruas `_next` e no `clearsky_ghi`.
- **Ineichen contra Haurwitz (a pergunta da I17):** Kh contra P −0,39 % [−1,08; +0,22] e K contra Kh −0,54 % [−1,45; +0,26]. O Ineichen não ganha do Haurwitz como base da razão nesta receita. Nas horas de sol, o Ineichen médio dos sítios fica em mediana 0,954 do Haurwitz de produção.
- **A distância para o ONS não muda:** NMAE de K − P +0,09 pp [+0,00; +0,18] em todas as horas de sol; com corte 7,70 % contra 6,73 % do `prog`, sem corte 4,57 % contra 3,95 % (`prev`) e 4,02 % (`prog`).
- Uma variante derivada daqui (só o `kt`, sem as `ine_cs`; a média da hora; outro piso) seria outro nome e outro registro. Pelo que se viu (placebo igual a K, `kt` sem importância), não há motivo para registrar uma.

## Desvio do pré-registro

Escrito em 2026-10-25, **antes** de qualquer número desta hipótese (nenhum braço rodou com dado real). A seção "## Pré-registro" não muda (sha256 `d0c40239e04a…98ca6e0`, commit aece219). São leituras que o texto deixou ao código e acréscimos de teste; nenhuma muda o método, os braços, as métricas ou o portão.

1. **Hora do registro.** O texto diz "13:20 UTC"; o commit aece219 é de 2026-10-25 13:18:44 UTC (o texto arredondou para depois). Nada foi calculado entre os dois.
2. **Insumo descritivo a mais** (não é número de acurácia): `describe` relata a fração finita das 12 colunas e, nas horas de sol da janela, a mediana da razão entre o Ineichen médio dos sítios e o `clearsky_ghi` de produção e o máximo do Ineichen, para conferir as colunas.
3. **Testes acrescentados** além dos exigidos: os nomes das colunas `_next` de produção são conferidos literalmente; a hora sem fuso é recusada; `kt` é 0 à noite e finito em todo o quadro; Kp mexe só nas 12 colunas e preserva o conjunto de valores de cada mês; a guarda sem rede deixa o pvlib calcular (só dados embutidos).
4. **Mutantes** (cada um deixa `tests/experiments/test_ne_solar_ineichen.py` vermelho; o código foi restaurado depois, 12 testes verdes): M1 início da hora em vez do meio (1 falha); M2 Haurwitz nas colunas de K (1); M3 altitude 0 (1); M4 sem o piso g0 (2); M5 Kp = K (1); M6 Kp permutado no quadro inteiro, não dentro do mês (2); M7 `kt` sobre a coluna sem `_next` (5); M8 P treinado no quadro de K (1); M9 `describe` sem a guarda de rede (1); M10 sem a checagem de colisão (1); M11 item 2 do portão contra P (1); M12 `kt` lendo o NWP do dia de emissão seguinte (3).
5. **Escrito depois da 1ª execução** (2026-10-25): a linha de insumos "fração finita das 12 colunas" contava o quadro inteiro desde 2019, e as linhas anteriores ao arquivo de NWP não têm NWP, o que deu 50,81 %. O commit `0be9861` passou a contar desde `NWP_TRAIN_START` (as linhas do treino) e na janela, e deu 100 % nas duas. Só a linha do relatório mudou, nada no método, nos braços ou no portão. A 2ª execução deu os mesmos resultados campo a campo.
