# Eólica do NE com os índices regionais da H50, o plano de corte do ONS e a média de sementes (H100)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `scripts/experiments/ne_wind_union.py` (H97: `points_frame`, `align`, `match`, `standard`), `scripts/experiments/ne_regularization.py` (H98: `overrides`, o braço RB), `scripts/experiments/ne_ensemble_control.py` (`walk_forward_with`, `holm`), `scripts/experiments/ne_per_nwp.py` (`combine`), `scripts/experiments/plan_cut_state.py` e `scripts/experiments/ne_wind_combo.py` (H81/H82: `plan_columns`, `Serie`, `ne_codes`, `attach`) e os documentos `ne_wind_union.md`, `ne_regularization.md`, `ne_nwp_points.md`, `plan_cut_state.md` e `ne_ens_mos_plan.md`. Os números dessas hipóteses já publicados foram vistos (abaixo); nenhum modelo com os 9 índices e as 4 colunas do plano juntos foi ajustado, e nenhum número de nenhum braço abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H100a**, retrospectiva e de desenvolvimento, que decide só se as variantes viram **candidatas a sombra**. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

Números dos documentos, período 2025-01-01..2026-10-12, CRPS completo da eólica do NE:

- **H50** (`ne_nwp_points.md`, sombra `ne_points`): os 9 índices regionais de vento dos três NWPs determinísticos em 18 pontos (braço A).
- **H97** (`ne_wind_union.md`): o ensemble (H76 + H90) não acrescenta aos índices: EGA contra A +0,80 % [−1,45; +3,02]. Em NMAE, EGA fica em 4,16 % sem corte contra 4,40 % do `val_programado` do ONS, e em 4,65 % com corte contra 3,24 %. A maior distância que sobra está nas horas **com corte**.
- **H81** (`plan_cut_state.md`): as 4 colunas do plano de corte do ONS de D, V contra P +2,57 %. **H96** (`ne_ens_mos_plan.md`): o plano somado ao ensemble ganhou +2,28 % e reduziu o NMAE com corte em 0,21 ponto, sem mexer nas horas sem corte.
- **H98** (`ne_regularization.md`): na eólica do NE, a regularização escolhida em 2024, R = (`subsample` 1,0; `colsample_bytree` 0,7; `min_child_samples` 40), e a média de 4 sementes dela, RB: RB contra P +1,76 % [+1,14; +2,40], RB contra R +0,96 % [+0,43; +1,50] (descritivos lá).

A combinação que falta testar é **índices + plano**: a meteorologia regional que venceu o ensemble (A) com a fonte que carrega o corte (o plano), e por cima a média de sementes. Consequência, declarada antes: as quatro fontes usaram este período, e o portão G100 é **necessário, nunca suficiente**.

### Hipóteses

- **H100-V:** somar as 4 colunas do plano de D aos 9 índices (AV contra A) reduz o CRPS completo da D+1, com informação do próprio dia (placebo).
- **H100-B:** a média de 4 sementes do LightGBM com a regularização R da H98 sobre AV (AVB contra AV) reduz o CRPS completo.

### Série

`ne_eol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3.

### Dados e colunas (todas reusadas, nenhuma reescrita)

- **Quadro dos pontos:** `ne_wind_union.points_frame` (o de H50 e H97: lacunas de NWP descartadas, dias de emissão ≥ `NWP_TRAIN_START`), com os 9 índices `ne_nwp_points.index_features`.
- **As 4 do plano:** `plan_cut_state.plan_columns` da série NE eólica (`plan_cut_state.Serie("ne_eol", plan_cut_state.ne_codes("eol"), scale)`, `scale` do quadro dos pontos por dia de emissão, como em `ne_wind_combo.real_world`), juntadas por `plan_cut_state.attach`; o plano de D do consolidado (`dat_programacao` = D); dia sem plano válido deixa as 4 NaN.
- **Regularização R e sementes:** os parâmetros de R da H98 para a eólica do NE, fixos (escolhidos em 2024 pela H98, **não** reescolhidos aqui): `colsample_bytree` = 0,7, `min_child_samples` = 40 (com `subsample` 1,0, que é o de produção), via `ne_regularization.overrides`; sementes `random_state` 0, 1, 2 e 3; a média é `ne_per_nwp.combine` com pesos 1/4 (média dos quantis brutos por nível, depois ordenados).
- **Treino, calibrador e recorte:** os de produção (`operational_d1.walk_forward`, refit mensal desde `NWP_TRAIN_START`, `mondrian_median_aci`, recorte em [0, capacidade SIGA do dia de emissão], `ne_ifs_ens.deliver`).
- **Ordem das colunas no modelo:** as de A (as de produção e depois os 9 índices) e depois as 4 do plano.
- **Sem rede:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network`.

Parâmetros livres escolhidos com dados neste estudo: **0**; os de R vêm da H98 (escolhidos em 2024).

### Braços

- **P** = produção, no quadro de produção; reproduz `operational_d1_preds_eol_b_mnwp.parquet` bit a bit (q0.1, q0.5, q0.9), senão o estudo para.
- **A** = P + os 9 índices, no quadro dos pontos; reproduz o braço A gravado pela H50 (`operational_d1_preds_points_A.parquet`) bit a bit, senão o estudo para.
- **AV** = A + as 4 do plano (o braço da H100-V).
- **AVp** (placebo) = AV com as 4 colunas do plano permutadas entre dias de emissão dentro de cada mês-calendário (`sol_twostage.placebo_days`, semente 0, as 24 horas e as 4 colunas de um dia juntas), no treino e na previsão.
- **AVB** = a média de 4 sementes do LightGBM de AV com a regularização R (o braço da H100-B).
- **AVR** (descritivo) = AV com a regularização R, semente 0. Separa, dentro de AVB contra AV, a regularização (AVR contra AV) da média de sementes (AVB contra AVR).

### H100a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**. Linhas pontuadas: as que **todos** os braços entregam, com realizado, q50, intervalo e grade densa finitos (`ne_wind_union.align`, já que P está no quadro de produção e os outros no dos pontos).

- **Família F100 (Holm em forma de intervalo, m = 2, α = 0,05; `ne_ensemble_control.holm`):** H1 = AV contra A, H2 = AVB contra AV, ganho de CRPS completo, IC de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0) nos níveis 1 − 0,05/2 e 1 − 0,05.
- **Secundárias:** AV contra AVp (IC 95 %); RMSE do q50 de AV contra A e de AVB contra AV (`models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** todos os braços contra P; AVR contra AV e AVB contra AVR; AV contra A por tercil de `plan_sin_dia`; a importância das 4 colunas do plano no último ajuste de AV.
- **Métricas padrão contra o ONS (descritivas, a pergunta que motiva):** NMAE e NRMSE do q50 de P, A, AV e AVB e do `val_programado` em % da capacidade SIGA da data-alvo, em todas as horas e por estado de corte (com corte: corte do NE > 1 % da capacidade), com IC 95 % das diferenças AV − A, AVB − AV e AVB − ONS, pelas funções de `standard_metrics.py` (`ne_ons`, `siga_capacity`, `cut_state`, `score`). O `val_programado` sai ~7 h depois da emissão das 13:00, com informação que a emissão não tem.

#### Portão G100 (duas células; cada uma vira candidata a sombra?)

Calculado por `scripts/experiments/ne_wind_points_plan.py --stage describe`, a criar depois do commit deste registro.

**Célula V (AV):** vale se, ao mesmo tempo,

1. H1 rejeitada pela F100 (AV contra A) **e** ganho pontual ≥ **1,0 %**;
2. AV contra AVp com limite inferior do IC 95 % > 0;
3. ganho pontual de AV contra A > 0 em 2025 e ≥ 0 em 2026;
4. ganho pontual do RMSE do q50 de AV contra A ≥ 0;
5. cobertura entregue de AV em 0,80 ± 0,03 e PIT de AV ≤ PIT de A + 0,01;
6. igualdade: P e A reproduzem as gravações (acima).

**Célula B (AVB):** vale se, ao mesmo tempo,

1. H2 rejeitada pela F100 (AVB contra AV) **e** ganho pontual ≥ **0,5 %**;
2. ganho pontual de AVB contra AV ≥ 0 em 2025 e em 2026;
3. ganho pontual do RMSE do q50 de AVB contra AV ≥ 0;
4. cobertura entregue de AVB em 0,80 ± 0,03 e PIT de AVB ≤ PIT de AV + 0,01;
5. as 4 sementes de AVB não dão quantis idênticos (senão a média não existe);
6. igualdade, como na célula V.

Leitura: V e B valem → candidata `ne_points_plan_bag` (AVB); só V → candidata `ne_points_plan` (AV); só B → a média de sementes ajuda sobre AV, mas o plano não se sustenta sobre os índices, e a candidata, se existir, é registro novo; nenhuma → descritiva. Nada é declarado por este estudo; o resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

#### Ressalva do plano (herdada da H81 e da H96, declarada antes)

As 4 colunas vêm do **consolidado**, e cerca de 5 % dos arquivos do plano foram regravados pelo ONS depois de começado o dia-alvo (`plan_cut_state.md`, "Ressalva"). A paridade consolidado × cópia ao vivo (`data/ons_forecast/`, desde 2026-10-18) não foi medida. Qualquer ganho de AV sobre A depende dessas colunas, e nenhuma sombra com o plano deve ser declarada antes dessa paridade (≥ 30 dias, ~2026-11-17).

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_wind_points_plan.py`:

1. **Envenenamento do futuro, tolerância zero.** Corromper o realizado, o NWP e os planos de dias posteriores ao corte de produção do primeiro dia D de um mês deixa as 4 colunas e os quantis de AV e de AVB (brutos, intervalo e grade densa) de todos os dias de emissão até D **idênticos**; corromper o plano de D os muda.
2. **Controle vermelho permanente.** Uma versão que lê o plano de D+1 é apanhada pelo teste 1.
3. **Junção.** AV tem as linhas, a ordem e o índice do quadro dos pontos, e as 4 colunas são as que `plan_columns` devolve.
4. **Placebo.** AVp permuta só as 4 colunas do plano, dias inteiros dentro do mês; o resto fica idêntico.
5. **Sementes e regularização.** AVB é a média com pesos 1/4 dos quatro LightGBMs com `random_state` 0..3 e os parâmetros de R; o membro de semente 0 é AVR bit a bit; uma versão com as quatro sementes iguais falha.
6. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** P é `operational_d1.walk_forward` bit a bit; rodar o estudo não altera os quadros nem os planos.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_points`** (o braço A). AV (ou AVB) só entraria na família de promoção se a sua célula valesse **e** vencesse A no recorte 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G100; os descritivos (contra P, AVR, os tercis, a importância, as métricas contra o ONS); qualquer variante derivada depois de ver o resultado (outra regularização, outro número de sementes, o ensemble junto, outra leitura do plano, o plano de D+1, as usinas, a solar): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a emissão ou o site. Não declara sombra. Não baixa dado nem acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_wind_points_plan.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_wind_points_plan.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se as variantes viram candidatas a sombra (portão G100), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_wind_points_plan.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

Insumos: o quadro de produção (67703 linhas) e o dos pontos da H50 (22631 linhas, 289 descartadas por lacuna de NWP), o realizado até 2026-10-12 23:00:00-03:00, o plano do ONS do consolidado (746 arquivos), a capacidade SIGA e o calibrador de produção. R = (1.0, 0.7, 40) da H98, sementes (0, 1, 2, 3). Load médio de 1 / 5 / 15 min no início e no fim: [4.27, 4.6, 4.07] / [6.2, 5.69, 4.7].

### Verificações

- **Igualdade:** P contra o cache de produção 17622 linhas, 0 faltantes, |Δ| máx. 0.00e+00; A contra `operational_d1_preds_points_A.parquet` 17622 linhas, 0 faltantes, |Δ| máx. 0.00e+00 → reproduzem.
- Horas pontuadas: 15414 em 646 dias (2025-01-01..2026-10-11), as mesmas nos seis braços (linhas brutas: {'P': 17622, 'A': 17622, 'AV': 17622, 'AVp': 17622, 'AVR': 17622, 'AVB': 17622}). Dias da janela sem o plano de D: 2. Sementes de AVB idênticas: não.

### Braços

| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | — | 0.803 | 5032 | 0.614 | 0.0380 |
| A | 994.4 | 1918.0 | +11.35 % [+6.12; +15.47] | 0.799 | 4376 | 0.623 | 0.0408 |
| AV | 960.6 | 1820.9 | +14.37 % [+9.38; +18.35] | 0.801 | 4264 | 0.615 | 0.0357 |
| AVp | 973.0 | 1841.3 | — | 0.800 | 4339 | 0.609 | 0.0307 |
| AVR | 948.1 | 1786.4 | — | 0.798 | 4230 | 0.605 | 0.0336 |
| AVB | 944.5 | 1783.0 | +15.80 % [+10.67; +19.69] | 0.798 | 4204 | 0.606 | 0.0348 |

| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| AV vs A | +3.40 % [+2.21; +4.48] | +5.06 % [+3.69; +6.51] | +3.08 % [+1.70; +4.61] | +3.86 % [+1.75; +5.86] |
| AVB vs AV | +1.67 % [+0.96; +2.44] | +2.08 % [+1.21; +2.99] | +1.97 % [+0.97; +3.08] | +1.23 % [+0.16; +2.35] |
| AV vs AVp | +1.27 % [-0.10; +2.61] | +1.11 % [-0.66; +2.87] | +0.20 % [-1.68; +2.08] | +2.79 % [+1.14; +4.48] |
| AV vs P | +14.37 % [+9.38; +18.35] | +13.57 % [+8.06; +18.36] | +13.31 % [+5.97; +19.29] | +15.85 % [+10.72; +20.48] |
| A vs P | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |
| AVB vs P | +15.80 % [+10.67; +19.69] | +15.37 % [+9.57; +20.15] | +15.02 % [+7.53; +21.05] | +16.89 % [+12.02; +21.38] |
| AVB vs A | +5.01 % [+3.80; +6.29] | +7.03 % [+5.48; +8.73] | +4.99 % [+3.59; +6.64] | +5.05 % [+2.63; +7.41] |
| AVp vs A | +2.15 % [+0.92; +3.45] | +4.00 % [+2.59; +5.36] | +2.88 % [+1.11; +4.79] | +1.10 % [-0.51; +2.33] |
| AVR vs AV | +1.29 % [+0.59; +2.11] | +1.89 % [+1.03; +2.91] | +1.88 % [+0.84; +2.98] | +0.44 % [-0.62; +1.71] |
| AVB vs AVR | +0.38 % [-0.12; +0.85] | +0.19 % [-0.26; +0.67] | +0.09 % [-0.51; +0.74] | +0.80 % [+0.11; +1.45] |

Família F100 (Holm em forma de intervalo, m = 2): limites inferiores do ganho de CRPS a 97,5 % e a 95 %: AV vs A +2.08 % / +2.21 % → rejeitada; AVB vs AV +0.87 % / +0.96 % → rejeitada.

### Portão G100

Célula V (AV): 1 H1 rejeitada pela F100 e ganho ≥ 1,0 % vale; 2 AV contra AVp com IC 95 % > 0 **não vale**; 3 contra A > 0 em 2025 e ≥ 0 em 2026 vale; 4 RMSE do q50 contra A ≥ 0 vale; 5 cobertura 0,80 ± 0,03 e PIT ≤ A + 0,01 vale; 6 igualdade (P e A) vale.

Célula B (AVB): 1 H2 rejeitada pela F100 e ganho ≥ 0,5 % vale; 2 contra AV ≥ 0 em 2025 e em 2026 vale; 3 RMSE do q50 contra AV ≥ 0 vale; 4 cobertura 0,80 ± 0,03 e PIT ≤ AV + 0,01 vale; 5 sementes não idênticas vale; 6 igualdade (P e A) vale.

**Resultado de G100:** célula V **não vale**, célula B vale → só B: registro novo. Nada é declarado por este estudo; com o plano, nenhuma sombra antes da paridade consolidado × cópia ao vivo.

<!-- G100 {"B": {"1_family": true, "2_years": true, "3_rmse": true, "4_calib": true, "5_seeds": true, "6_equality": true}, "V": {"1_family": true, "2_placebo": false, "3_years": true, "4_rmse": true, "5_calib": true, "6_equality": true}, "family": {"AV": false, "AVB": false}, "holds_B": true, "holds_V": false, "label": "s\u00f3 B: registro novo"} -->

### Checagem do item 6 da política (contra a `ne_points`, A)

Recorte 2026-01-01..2026-10-12 (281 dias): AV contra A CRPS +3.86 % [+1.75; +5.86], RMSE +6.35 % [+3.37; +9.11]; AVB contra A CRPS +5.05 % [+2.63; +7.41], RMSE +7.62 % [+4.44; +10.81]. Entraria na família: AV não, AVB não.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE AV | NMAE AVB | NMAE ONS prog | AV − A | AVB − AV | AVB − ONS | NRMSE AVB | NRMSE ONS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 4.37 % | 4.27 % | 3.61 % | -0.20 pp [-0.27; -0.14] | -0.11 pp [-0.14; -0.07] | +0.66 pp [+0.38; +0.99] | 5.60 % | 4.75 % |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 4.44 % | 4.33 % | 3.24 % | -0.27 pp [-0.35; -0.20] | -0.11 pp [-0.15; -0.07] | +1.09 pp [+0.75; +1.50] | 5.78 % | 4.26 % |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 4.23 % | 4.14 % | 4.40 % | -0.06 pp [-0.13; +0.00] | -0.10 pp [-0.15; -0.05] | -0.27 pp [-0.52; +0.01] | 5.21 % | 5.67 % |

Horas por estado de corte: com 10464, sem 4950, sem dado 0.

### Descritivas (não decidem)

AV contra A por tercil de `plan_sin_dia` (cortes 0.046 e 0.148):

- baixo (216 dias): CRPS +1.54 % [-0.60; +3.65], RMSE +1.75 % [-0.73; +4.27].
- médio (214 dias): CRPS +1.71 % [+0.37; +2.96], RMSE +2.70 % [+1.28; +4.19].
- alto (214 dias): CRPS +6.52 % [+4.46; +9.22], RMSE +8.72 % [+5.99; +12.63].
- sem plano (2 dias): CRPS -1.76 % [-2.44; -1.17], RMSE +0.19 % [-4.39; +4.23].

Importância no último ajuste de AV (mês 2026-10-01, 73 colunas): os 9 índices somam 30.6 %; `plan_ret_h` 1.0 % (posição 26), `plan_sin_h` 1.1 % (posição 22), `plan_sin_dia` 1.2 % (posição 17), `plan_ser_dia` 1.2 % (posição 18); as oito maiores: `same_hour_d1` 22.2 %, `nwp_ifs_wind_speed_100m_idx_s` 9.5 %, `nwp_ifs_wind_speed_100m_idx_n` 5.5 %, `nwp_wind_speed_100m_idx_s` 4.4 %, `nwp_icon_wind_speed_100m_idx_n` 4.0 %, `same_hour_d7` 3.5 %, `dow` 3.4 %, `doy_sin` 3.0 %.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão (o código e os testes só rodaram no mundo sintético da H82, com um índice sintético no lugar dos da H50), no mesmo commit do código. A seção "## Pré-registro" não muda (sha256 `0dcf4f91f0b8…19fc9c0`). São leituras que o texto deixou ao código; nenhuma muda o método, as métricas, os braços ou o portão.

1. **R.** `ne_regularization.overrides((1,0; 0,7; 40))` = {`colsample_bytree`: 0,7, `min_child_samples`: 40}; `subsample` 1,0 não muda nada. Cada membro de AVB é `ne_ensemble_control.walk_forward_with` com esses parâmetros e `random_state` k; o de semente 0 é AVR.
2. **Linhas pontuadas.** `ne_wind_union.align`: as linhas (dia de emissão, hora) que os seis braços entregam com realizado, q50, intervalo e grade densa finitos, na janela (P no quadro de produção, os outros no dos pontos).
3. **F100.** Os limites inferiores do ganho de CRPS de cada hipótese aos níveis 1 − 0,05/2 e 1 − 0,05 (`algo_gate.block_skill_ci`), lidos pelo `ne_ensemble_control.holm` (a forma de intervalo da H97 e da H98).
4. **Controle vermelho do plano de D+1.** "Apanhado pelo teste 1" = as 4 colunas **ou** os quantis de algum dia até D diferem (o teste 1 exige os dois idênticos). No mundo sintético o LightGBM leve não muda os quantis daquele dia com o plano trocado, mas as colunas mudam; a mesma forma da H82.
5. **Métricas padrão.** `standard_metrics.score` nas linhas pontuadas com o `val_programado` (`standard_metrics.ne_ons`), capacidade de `standard_metrics.siga_capacity` da data-alvo, estado de corte por `standard_metrics.cut_state`; IC das diferenças só com ≥ 30 dias.
6. **Tercis do plano.** `plan_sin_dia` das horas pontuadas, tercis sobre as horas com plano; sem plano num grupo à parte.

## Leitura do resultado (2026-10-24, depois do número)

Descritiva; não muda o método nem o portão.

1. **Determinismo contra uma execução anterior.** Uma segunda execução (16:33–16:38 BRT) gravou os 12 arquivos de braços e grades densas byte a byte iguais aos da primeira (16:28–16:33) e a mesma seção "Resultado" (fora a linha do load); no `gate.json` só diferem `info.load_start` e `info.load_end`.
2. **Célula V (o plano sobre os índices) não vale, pelo placebo.** AV ganha de A +3,40 % [+2,21; +4,48] e a F100 rejeita H1, mas AV contra AVp fica em +1,27 % [−0,10; +2,61]: o placebo sozinho ganha de A +2,15 % [+0,92; +3,45]. O valor do plano **do dia** sobre os índices não se estabelece; boa parte do ganho vem do nível do mês, e isto contra um placebo que conhece o regime do mês inteiro, inclusive dias posteriores a D (conservador). Descritivos: em 2026 AV contra AVp +2,79 % [+1,14; +4,48] e, no tercil alto de `plan_sin_dia`, AV contra A +6,52 %.
3. **Célula B vale para o tratamento composto, e o ganho é da regularização, não da média.** AVB contra AV +1,67 % [+0,96; +2,44]; a decomposição pré-registrada atribui quase tudo à regularização R (AVR contra AV +1,29 % [+0,59; +2,11]); a média de 4 sementes sobre R não se estabelece a 95 % (AVB contra AVR +0,38 % [−0,12; +0,85]). A frase do pré-registro para "só B" ("a média de sementes ajuda sobre AV") deve ser lida assim. Um registro novo que nasça daqui deve testar **R sobre os índices**, não a média.
4. **Contra o `val_programado` do ONS, o ONS ainda vence.** NMAE de AVB 4,27 % contra 3,61 % (+0,66 pp [+0,38; +0,99]); com corte 4,33 % contra 3,24 % (+1,09 pp [+0,75; +1,50]); sem corte 4,14 % contra 4,40 %, −0,27 pp [−0,52; +0,01], **empate** (o IC contém 0). Ressalvas: o `val_programado` do alvo D+1 é o plano de D+1 (~19 h de D, ~7 h depois da emissão), a mesma fonte das 4 colunas um dia depois; o estado de corte é o realizado do dia-alvo (estratificação depois do fato). Os n diferem entre "todas" (15 366, só as horas com o `val_programado`) e a contagem por estado (15 414, todas as pontuadas).
5. **Revisão independente (fable-advisor, 2026-10-24).** Sem vazamento (o plano de D, o quadro dos pontos, R e as sementes, a troca e a restauração de `D1QuantileModel` em `walk_forward_with`, o alinhamento entre os dois quadros). Pedidos aplicados: as leituras 2 a 4 acima.
