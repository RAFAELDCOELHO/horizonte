# Multiplicidade das comparações da eólica do NE no desenvolvimento (H118)

**Descritivo, sem pré-registro, sem poder de veredito.** Nada aqui promove, rebaixa ou muda o veredito de um estudo; a política do ledger continua valendo (item 1: só o placar prospectivo promove). Gerado por `scripts/experiments/ne_wind_multiplicity.py`; todo número sai de código que lê os documentos de `docs/results/`, sem rede e sem rodar modelo.

## Ressalvas

* **Aproximação normal do IC de bloco.** O p-valor não foi calculado pelos estudos para todas as contas; aqui ele é aproximado a partir do IC 95 % de bloco móvel de 7 dias de cada documento: `se = (hi − lo) / (2 · 1,96)`, `z = estimativa / se`, `p = 1 − Φ(z)` (unilateral, ganho > 0). Supõe a distribuição do ganho simétrica e normal; ignora o viés do bootstrap. É uma ordem de grandeza, não o p do teste DM-HLN.
* **As comparações não são independentes.** Todas usam a mesma janela e os mesmos dados, e várias dividem braços (por exemplo, A é o denominador de H101, H103, H107, H108 e H100). Holm vale sob qualquer dependência. Benjamini–Hochberg só garante o FDR sob independência ou dependência positiva (PRDS); aqui a dependência é, em geral, positiva, mas isso não foi demonstrado, então o BH deve ser lido como indicativo.
* **A janela já foi usada por todos.** Cada estudo viu os mesmos dias de emissão (2025-01-01..2026-10-12); os braços entraram por terem passado ou falhado uns nos outros, de modo que o conjunto é condicionado a seleção anterior. A tabela não desfaz isso.
* **Só o prospectivo decide** (item 1 da política; emissões a partir de 2026-10-13, n ≥ 90 dias).
* **Rejeitar não é promover.** Estudo cujo portão do próprio documento não valeu (por exemplo, H84 e H98) pode aparecer como "rejeita" aqui porque o portão exigia mais do que IC > 0 (ganho mínimo, placebo, 2026, RMSE, calibração). A coluna do veredito original manda; esta tabela só mede quanto da evidência sobre o CRPS sobrevive à multiplicidade. Em H57 o documento registra que, estendendo pós-hoc a grade de regularização da referência, o ganho da eólica do NE vira empate (+2,10 % [−0,54; +4,98]).
* **Família escolhida a posteriori.** A seleção das células e a escolha da primária de cada estudo foram feitas lendo os pré-registros, depois dos resultados; a lista é a tabela `CELLS` do script, com a citação do pré-registro conferida literalmente contra o documento.

## Resumo

* **Família das primárias:** m = 26 comparações (uma ou mais por estudo, de 24 estudos nesta lista), **14** sobrevivem a Holm (FWER 0,05) e **18** a BH (FDR 0,05).
* **Família ampliada (primárias + contas de portão + placebos):** m = 56, **31** em Holm e **40** em BH.

## Seleção

Estudos com a série `eol` (eólica agregada do NE) no ledger, data ≥ 2026-10-18 e seção "## Resultado" com a tabela da comparação. A comparação primária é o ganho relativo do CRPS completo (99 níveis) de uma receita contra a referência do estudo, com IC 95 % de bloco de 7 dias; quando o estudo declara família de Holm própria, entram as hipóteses da família (H94: F5 e F6; H100: H1 e H2). Papéis: `primary` entra nas duas tabelas; `gate` (conta de portão que não é placebo: controle ou referência adicional) e `placebo` entram só na família ampliada. Contas de portão que existem apenas em texto corrido, sem linha de tabela, ficaram de fora (por exemplo, EG contra EGp na H90 e E contra Ep na H76). O IC usado é sempre o de 95 % (coluna `CRPS (IC 95 %)`), mesmo onde o estudo corrigiu por Holm com IC de nível maior.

### Fora da família

| H | estudo | motivo |
|---|---|---|
| H52 | `ramp_phase.md` | primária é a mudança do RMSE de rampa do q50 deslocado, não ganho de CRPS completo de um modelo sobre uma referência |
| H56 | `ne_wind_ensemble.md` | primária é o ganho de RMSE do q50 (o CRPS completo é secundário); sem placebo |
| H60 | `ne_bias_hl.md` | sombra prospectiva, sem número no período (n = 0 dias) |
| H61 | `ons_compare_ne.md` | compara a produção com a previsão oficial do ONS (RMSE, escala de skill própria), não duas receitas nossas |
| H65 | `ons_potential_ne.md` | idem H61, sobre o potencial; a variante implantável (lag2) não ganha |
| H66 | `ne_scale_const.md` | primária (H66-P) só prospectiva, ainda não lida; o portão G não vale |
| H67 | `ne_scale_hl.md` | primária (H67-P) só prospectiva, ainda não lida; o portão G não vale |
| H68 | `ons_night_blend.md` | primária só prospectiva; o ganho do portão G68 (C contra P) está em texto, não em linha de tabela |
| H79 | `day_scenarios.md` | primária é o CRPS da energia diária (19 níveis), outra métrica e outra janela |

Diagnósticos e tabelas sem comparação (H62, H63, H72, H89, H92, H112, H117) e as séries solares e das usinas (`sol`, `caci`, `malh`) também ficam fora.

## Tabela 1: família das primárias (m = 26)

Ordenada por p. `Holm` = rejeita a nula com FWER 0,05 (p ajustado ≤ 0,05); `BH` = rejeita com FDR 0,05.

| H | estudo | comparação | papel | estimativa (IC 95 %) | p aprox. | Holm | BH | veredito original do estudo |
|---|---|---|---|---|---|---|---|---|
| H94 | `ne_ensemble_control.md` | B vs P | primary | +2,08 % [+1,58; +2,64] | 7.24e-15 | rejeita | rejeita | G94: S não vale, B vale |
| H93 | `ne_bottom_up.md` | U vs P | primary | +13,93 % [+9,50; +18,11] | 1.13e-10 | rejeita | rejeita | G93 vale |
| H100 | `ne_wind_points_plan.md` | AV vs A | primary | +3,40 % [+2,21; +4,48] | 2.16e-09 | rejeita | rejeita | G100: célula V não vale, célula B vale |
| H111 | `ne_wind_full_v2.md` | ACV vs AC | primary | +2,44 % [+1,61; +3,35] | 1.93e-08 | rejeita | rejeita | G111 vale |
| H82 | `ne_wind_combo.md` | EV | primary | +4,96 % [+3,27; +6,81] | 1.98e-08 | rejeita | rejeita | G82 vale |
| H57 | `strong_baseline.md` | NE eólica | primary | +8,56 % [+5,46; +11,80] | 6.03e-08 | rejeita | rejeita | P acima da referência forte (regra de leitura) |
| H103 | `ne_points_reg_bag.md` | AB8 vs A | primary | +2,14 % [+1,35; +2,96] | 9.42e-08 | rejeita | rejeita | G103 vale |
| H108 | `ne_points_cut.md` | AC vs A | primary | +3,41 % [+2,16; +4,74] | 1.10e-07 | rejeita | rejeita | G108 vale |
| H100 | `ne_wind_points_plan.md` | AVB vs AV | primary | +1,67 % [+0,96; +2,44] | 4.86e-06 | rejeita | rejeita | G100: célula V não vale, célula B vale |
| H90 | `ne_ens_members.md` | EG | primary | +5,18 % [+2,91; +7,51] | 5.07e-06 | rejeita | rejeita | G90 vale |
| H81 | `plan_cut_state.md` | NE eólica | primary | +2,57 % [+1,38; +3,76] | 1.15e-05 | rejeita | rejeita | G81 vale |
| H102 | `ne_net_load.md` | AL vs A | primary | +2,12 % [+1,06; +3,04] | 1.35e-05 | rejeita | rejeita | G102 não vale |
| H96 | `ne_ens_mos_plan.md` | EG | primary | +2,28 % [+1,20; +3,46] | 3.83e-05 | rejeita | rejeita | G96 vale |
| H84 | `recency_weights.md` | W vs P | primary | +1,45 % [+0,70; +2,25] | 1.23e-04 | rejeita | rejeita | G84 não vale |
| H76 | `ne_ifs_ens.md` | E | primary | +2,04 % [+0,52; +3,71] | 0.0061 | não | rejeita | G76 vale |
| H101 | `ne_points_reg.md` | AR vs A | primary | +1,10 % [+0,16; +1,98] | 0.0089 | não | rejeita | G101 vale |
| H98 | `ne_regularization.md` | R vs P | primary | +0,81 % [+0,01; +1,63] | 0.0250 | não | rejeita | G98 não vale |
| H107 | `ne_gefs_potential.md` | AG vs A | primary | +1,67 % [-0,14; +3,45] | 0.0341 | não | rejeita | G107 não vale |
| H97 | `ne_wind_union.md` | EGA contra A | primary | +0,80 % [-1,45; +3,02] | 0.2415 | não | não | G97 não vale |
| H94 | `ne_ensemble_control.md` | S vs P | primary | +0,43 % [-0,89; +1,75] | 0.2616 | não | não | G94: S não vale, B vale |
| H85 | `nwp_disagreement.md` | X vs P | primary | +0,09 % [-0,49; +0,77] | 0.3897 | não | não | G85 não vale |
| H91 | `ne_per_nwp.md` | C vs P | primary | +0,10 % [-1,30; +1,30] | 0.4401 | não | não | G91 não vale |
| H105 | `ne_gefs_premodel.md` | G vs P | primary | -0,33 % [-3,38; +2,22] | 0.5913 | não | não | G105 não vale |
| H83 | `pit_recal.md` | RB vs B | primary | -0,33 % [-1,07; +0,36] | 0.8172 | não | não | G83 não vale |
| H115 | `ne_wind_vincent.md` | V4 vs ACV | primary | -1,85 % [-2,87; -0,84] | 0.9998 | não | não | G115 não vale |
| H88 | `leaf_cdf.md` | L vs P | primary | -36,66 % [-43,18; -30,40] | 1.0000 | não | não | G88 não vale |

m = 26; Holm rejeita 14; BH rejeita 18.

## Tabela 2: família ampliada (m = 56)

Primárias + contas de portão + placebos. A rejeição de um placebo contra o seu braço (por exemplo, `AC vs AC1`) significa que o braço real supera o placebo; não é um achado novo, é a conta de portão do estudo.

| H | estudo | comparação | papel | estimativa (IC 95 %) | p aprox. | Holm | BH | veredito original do estudo |
|---|---|---|---|---|---|---|---|---|
| H91 | `ne_per_nwp.md` | C vs Cp | placebo | +18,59 % [+14,70; +22,21] | 1.46e-22 | rejeita | rejeita | G91 não vale |
| H94 | `ne_ensemble_control.md` | B vs P | primary | +2,08 % [+1,58; +2,64] | 7.24e-15 | rejeita | rejeita | G94: S não vale, B vale |
| H115 | `ne_wind_vincent.md` | V4 vs VA | gate | +1,70 % [+1,28; +2,15] | 9.31e-15 | rejeita | rejeita | G115 não vale |
| H88 | `leaf_cdf.md` | L vs Lp | placebo | +0,39 % [+0,29; +0,50] | 1.67e-13 | rejeita | rejeita | G88 não vale |
| H93 | `ne_bottom_up.md` | U vs P | primary | +13,93 % [+9,50; +18,11] | 1.13e-10 | rejeita | rejeita | G93 vale |
| H97 | `ne_wind_union.md` | EGA contra P | gate | +12,06 % [+7,99; +15,67] | 3.74e-10 | rejeita | rejeita | G97 não vale |
| H100 | `ne_wind_points_plan.md` | AV vs A | primary | +3,40 % [+2,21; +4,48] | 2.16e-09 | rejeita | rejeita | G100: célula V não vale, célula B vale |
| H82 | `ne_wind_combo.md` | E | gate | +2,97 % [+1,97; +4,07] | 1.48e-08 | rejeita | rejeita | G82 vale |
| H111 | `ne_wind_full_v2.md` | ACV vs AC | primary | +2,44 % [+1,61; +3,35] | 1.93e-08 | rejeita | rejeita | G111 vale |
| H82 | `ne_wind_combo.md` | EV | primary | +4,96 % [+3,27; +6,81] | 1.98e-08 | rejeita | rejeita | G82 vale |
| H57 | `strong_baseline.md` | NE eólica | primary | +8,56 % [+5,46; +11,80] | 6.03e-08 | rejeita | rejeita | P acima da referência forte (regra de leitura) |
| H103 | `ne_points_reg_bag.md` | AB8 vs A | primary | +2,14 % [+1,35; +2,96] | 9.42e-08 | rejeita | rejeita | G103 vale |
| H108 | `ne_points_cut.md` | AC vs A | primary | +3,41 % [+2,16; +4,74] | 1.10e-07 | rejeita | rejeita | G108 vale |
| H111 | `ne_wind_full_v2.md` | ACV vs ACVp | placebo | +2,44 % [+1,48; +3,43] | 4.67e-07 | rejeita | rejeita | G111 vale |
| H111 | `ne_wind_full_v2.md` | ACV vs ACVp3 | placebo | +2,25 % [+1,32; +3,23] | 1.94e-06 | rejeita | rejeita | G111 vale |
| H93 | `ne_bottom_up.md` | U vs Up | placebo | +9,31 % [+5,03; +12,99] | 2.27e-06 | rejeita | rejeita | G93 vale |
| H100 | `ne_wind_points_plan.md` | AVB vs AV | primary | +1,67 % [+0,96; +2,44] | 4.86e-06 | rejeita | rejeita | G100: célula V não vale, célula B vale |
| H90 | `ne_ens_members.md` | EG | primary | +5,18 % [+2,91; +7,51] | 5.07e-06 | rejeita | rejeita | G90 vale |
| H82 | `ne_wind_combo.md` | EVp | placebo | +3,92 % [+2,25; +5,80] | 7.50e-06 | rejeita | rejeita | G82 vale |
| H81 | `plan_cut_state.md` | NE eólica | primary | +2,57 % [+1,38; +3,76] | 1.15e-05 | rejeita | rejeita | G81 vale |
| H97 | `ne_wind_union.md` | EGA contra EG | gate | +7,26 % [+3,52; +10,29] | 1.31e-05 | rejeita | rejeita | G97 não vale |
| H102 | `ne_net_load.md` | AL vs A | primary | +2,12 % [+1,06; +3,04] | 1.35e-05 | rejeita | rejeita | G102 não vale |
| H103 | `ne_points_reg_bag.md` | AB8 vs ABp8 | placebo | +1,03 % [+0,59; +1,59] | 2.70e-05 | rejeita | rejeita | G103 vale |
| H96 | `ne_ens_mos_plan.md` | EG | primary | +2,28 % [+1,20; +3,46] | 3.83e-05 | rejeita | rejeita | G96 vale |
| H96 | `ne_ens_mos_plan.md` | EGVp | placebo | +2,15 % [+0,99; +3,23] | 8.41e-05 | rejeita | rejeita | G96 vale |
| H84 | `recency_weights.md` | W vs P | primary | +1,45 % [+0,70; +2,25] | 1.23e-04 | rejeita | rejeita | G84 não vale |
| H96 | `ne_ens_mos_plan.md` | EGVm | placebo | +2,85 % [+1,25; +4,46] | 2.50e-04 | rejeita | rejeita | G96 vale |
| H108 | `ne_points_cut.md` | AC vs AC1 | placebo | +2,13 % [+0,84; +3,38] | 5.06e-04 | rejeita | rejeita | G108 vale |
| H83 | `pit_recal.md` | RB vs P | gate | +3,17 % [+1,26; +5,26] | 9.46e-04 | rejeita | rejeita | G83 não vale |
| H108 | `ne_points_cut.md` | AC vs AC3 | placebo | +1,83 % [+0,58; +2,91] | 0.0010 | rejeita | rejeita | G108 vale |
| H96 | `ne_ens_mos_plan.md` | EV | gate | +2,51 % [+0,83; +4,07] | 0.0012 | rejeita | rejeita | G96 vale |
| H82 | `ne_wind_combo.md` | V | gate | +2,45 % [+0,86; +4,23] | 0.0022 | não | rejeita | G82 vale |
| H81 | `plan_cut_state.md` | NE eólica | placebo | +1,70 % [+0,45; +2,84] | 0.0026 | não | rejeita | G81 vale |
| H101 | `ne_points_reg.md` | AR vs ARp | placebo | +1,21 % [+0,33; +2,07] | 0.0032 | não | rejeita | G101 vale |
| H76 | `ne_ifs_ens.md` | E | primary | +2,04 % [+0,52; +3,71] | 0.0061 | não | rejeita | G76 vale |
| H101 | `ne_points_reg.md` | AR vs A | primary | +1,10 % [+0,16; +1,98] | 0.0089 | não | rejeita | G101 vale |
| H84 | `recency_weights.md` | W vs Wp | placebo | +0,91 % [+0,09; +1,78] | 0.0174 | não | rejeita | G84 não vale |
| H98 | `ne_regularization.md` | R vs P | primary | +0,81 % [+0,01; +1,63] | 0.0250 | não | rejeita | G98 não vale |
| H100 | `ne_wind_points_plan.md` | AV vs AVp | placebo | +1,27 % [-0,10; +2,61] | 0.0331 | não | rejeita | G100: célula V não vale, célula B vale |
| H107 | `ne_gefs_potential.md` | AG vs A | primary | +1,67 % [-0,14; +3,45] | 0.0341 | não | rejeita | G107 não vale |
| H83 | `pit_recal.md` | RB vs H | gate | +1,41 % [-0,37; +3,28] | 0.0650 | não | não | G83 não vale |
| H102 | `ne_net_load.md` | AL vs ALp | placebo | +0,60 % [-0,42; +1,46] | 0.1055 | não | não | G102 não vale |
| H97 | `ne_wind_union.md` | EGA contra A | primary | +0,80 % [-1,45; +3,02] | 0.2415 | não | não | G97 não vale |
| H94 | `ne_ensemble_control.md` | S vs P | primary | +0,43 % [-0,89; +1,75] | 0.2616 | não | não | G94: S não vale, B vale |
| H97 | `ne_wind_union.md` | EGA contra EGAp | placebo | +0,66 % [-1,39; +2,78] | 0.2675 | não | não | G97 não vale |
| H85 | `nwp_disagreement.md` | X vs P | primary | +0,09 % [-0,49; +0,77] | 0.3897 | não | não | G85 não vale |
| H107 | `ne_gefs_potential.md` | AG vs AGp | placebo | +0,19 % [-1,42; +1,95] | 0.4125 | não | não | G107 não vale |
| H91 | `ne_per_nwp.md` | C vs P | primary | +0,10 % [-1,30; +1,30] | 0.4401 | não | não | G91 não vale |
| H105 | `ne_gefs_premodel.md` | G vs P | primary | -0,33 % [-3,38; +2,22] | 0.5913 | não | não | G105 não vale |
| H98 | `ne_regularization.md` | R vs Rp | placebo | -0,13 % [-1,10; +0,89] | 0.6011 | não | não | G98 não vale |
| H105 | `ne_gefs_premodel.md` | G vs Gp | placebo | -0,56 % [-3,44; +2,18] | 0.6520 | não | não | G105 não vale |
| H83 | `pit_recal.md` | RB vs B | primary | -0,33 % [-1,07; +0,36] | 0.8172 | não | não | G83 não vale |
| H85 | `nwp_disagreement.md` | X vs Xp | placebo | -0,31 % [-1,01; +0,33] | 0.8178 | não | não | G85 não vale |
| H107 | `ne_gefs_potential.md` | AG vs AC | gate | -1,80 % [-3,50; -0,28] | 0.9858 | não | não | G107 não vale |
| H115 | `ne_wind_vincent.md` | V4 vs ACV | primary | -1,85 % [-2,87; -0,84] | 0.9998 | não | não | G115 não vale |
| H88 | `leaf_cdf.md` | L vs P | primary | -36,66 % [-43,18; -30,40] | 1.0000 | não | não | G88 não vale |

m = 56; Holm rejeita 31; BH rejeita 40.

## Citações do pré-registro

Cada trecho abaixo foi conferido literalmente contra o documento ao gerar esta página.

* H57 · NE eólica (primary): «**Primária:** CRPS completo (grade alinhada de 99 níveis» (`strong_baseline.md`)
* H76 · E (primary): «de E contra P, `1 − CRPS_E / CRPS_P`, IC 95 % de bloco móvel de 7 dias» (`ne_ifs_ens.md`)
* H81 · NE eólica (primary): «de V contra P, `1 − CRPS_V / CRPS_P`» (`plan_cut_state.md`)
* H81 · NE eólica (placebo): «**Vp** (placebo) = V com as mesmas 4 colunas **permutadas entre os dias de emissão» (`plan_cut_state.md`)
* H82 · EV (primary): «de EV contra P, `1 − CRPS_EV / CRPS_P`» (`ne_wind_combo.md`)
* H82 · E (gate): «**EVp** (placebo) = EV com as 16 colunas» (`ne_wind_combo.md`)
* H82 · V (gate): «**EVp** (placebo) = EV com as 16 colunas» (`ne_wind_combo.md`)
* H82 · EVp (placebo): «**EVp** (placebo) = EV com as 16 colunas» (`ne_wind_combo.md`)
* H83 · RB vs B (primary): «`ne_eol` = **RB contra B**» (`pit_recal.md`)
* H83 · RB vs P (gate): «RB contra P» (`pit_recal.md`)
* H83 · RB vs H (gate): «RB contra H» (`pit_recal.md`)
* H84 · W vs P (primary): «de W contra P, `1 − CRPS_W / CRPS_P`» (`recency_weights.md`)
* H84 · W vs Wp (placebo): «**Wp** (placebo) = W com os pesos **embaralhados» (`recency_weights.md`)
* H85 · X vs P (primary): «de X contra P» (`nwp_disagreement.md`)
* H85 · X vs Xp (placebo): «**Xp** (placebo) = X com todas as colunas M e R permutadas» (`nwp_disagreement.md`)
* H88 · L vs P (primary): «de L contra P, `1 − CRPS_L / CRPS_P`» (`leaf_cdf.md`)
* H88 · L vs Lp (placebo): «**Lp** (placebo) = L com a forma de **outra linha**» (`leaf_cdf.md`)
* H90 · EG (primary): «de EG contra P, `1 − CRPS_EG / CRPS_P`» (`ne_ens_members.md`)
* H91 · C vs P (primary): «de C contra P, `1 − CRPS_C / CRPS_P`» (`ne_per_nwp.md`)
* H91 · C vs Cp (placebo): «**Cp** (placebo) = C com Mg, Mi e Mc trocados» (`ne_per_nwp.md`)
* H93 · U vs P (primary): «de U contra P, `1 − CRPS_U / CRPS_P`» (`ne_bottom_up.md`)
* H93 · U vs Up (placebo): «**Up** (placebo) = U com os pontos trocados entre os quatro estados» (`ne_bottom_up.md`)
* H94 · S vs P (primary): «F5: S contra P, `ne_eol`» (`ne_ensemble_control.md`)
* H94 · B vs P (primary): «F6: B contra P, `ne_eol`» (`ne_ensemble_control.md`)
* H96 · EG (primary): «de EGV contra EG, `1 − CRPS_EGV / CRPS_EG`» (`ne_ens_mos_plan.md`)
* H96 · EV (gate): «de EGV contra EG, `1 − CRPS_EGV / CRPS_EG`» (`ne_ens_mos_plan.md`)
* H96 · EGVp (placebo): «**EGVp** (placebo do plano) = EGV com as 4 colunas do plano» (`ne_ens_mos_plan.md`)
* H96 · EGVm (placebo): «**EGVm** (placebo da curva) = EGV com as 5 `mos_*` permutadas» (`ne_ens_mos_plan.md`)
* H97 · EGA contra A (primary): «Quatro hipóteses nulas, todas no CRPS completo de EGA: **(a)** contra A» (`ne_wind_union.md`)
* H97 · EGA contra EG (gate): «**(b)** contra EG» (`ne_wind_union.md`)
* H97 · EGA contra P (gate): «**(c)** contra P» (`ne_wind_union.md`)
* H97 · EGA contra EGAp (placebo): «**(d)** contra EGAp» (`ne_wind_union.md`)
* H98 · R vs P (primary): «F1: R contra P, `ne_eol`» (`ne_regularization.md`)
* H98 · R vs Rp (placebo): «F3: R contra Rp, `ne_eol`» (`ne_regularization.md`)
* H100 · AV vs A (primary): «H1 = AV contra A, H2 = AVB contra AV» (`ne_wind_points_plan.md`)
* H100 · AVB vs AV (primary): «H1 = AV contra A, H2 = AVB contra AV» (`ne_wind_points_plan.md`)
* H100 · AV vs AVp (placebo): «**AVp** (placebo) = AV com as 4 colunas do plano permutadas» (`ne_wind_points_plan.md`)
* H101 · AR vs A (primary): «**Primária:** ganho relativo do **CRPS completo** de AR contra A» (`ne_points_reg.md`)
* H101 · AR vs ARp (placebo): «**ARp** (placebo da escolha) = A com Rp» (`ne_points_reg.md`)
* H102 · AL vs A (primary): «**Primária (m = 1):** ganho de CRPS completo de AL contra A» (`ne_net_load.md`)
* H102 · AL vs ALp (placebo): «**ALp** (placebo, regra da H90) = AL com a **carga**» (`ne_net_load.md`)
* H103 · AB8 vs A (primary): «**Primária:** ganho relativo do **CRPS completo** de AB8 contra A» (`ne_points_reg_bag.md`)
* H103 · AB8 vs ABp8 (placebo): «**ABp8** (placebo da escolha)» (`ne_points_reg_bag.md`)
* H105 · G vs P (primary): «**Primária:** ganho de CRPS completo de G contra P» (`ne_gefs_premodel.md`)
* H105 · G vs Gp (placebo): «**Gp** (placebo, regra da H90) = G com as três colunas» (`ne_gefs_premodel.md`)
* H107 · AG vs A (primary): «**Primária:** ganho relativo do **CRPS completo** de AG contra A» (`ne_gefs_potential.md`)
* H107 · AG vs AC (gate): «**AGp** (placebo) = AG com as 3 colunas novas» (`ne_gefs_potential.md`)
* H107 · AG vs AGp (placebo): «**AGp** (placebo) = AG com as 3 colunas novas» (`ne_gefs_potential.md`)
* H108 · AC vs A (primary): «**Primária:** ganho relativo do **CRPS completo** de AC contra A» (`ne_points_cut.md`)
* H108 · AC vs AC1 (placebo): «**AC1** (placebo 1)» (`ne_points_cut.md`)
* H108 · AC vs AC3 (placebo): «**AC3** (placebo 2)» (`ne_points_cut.md`)
* H111 · ACV vs AC (primary): «**Primária:** ganho relativo do **CRPS completo** de ACV contra AC» (`ne_wind_full_v2.md`)
* H111 · ACV vs ACVp (placebo): «**ACVp** (placebo 1)» (`ne_wind_full_v2.md`)
* H111 · ACV vs ACVp3 (placebo): «**ACVp3** (placebo 2)» (`ne_wind_full_v2.md`)
* H115 · V4 vs ACV (primary): «**Primária:** ganho relativo do **CRPS completo** de V4 contra ACV» (`ne_wind_vincent.md`)
* H115 · V4 vs VA (gate): «**VA** (controle)» (`ne_wind_vincent.md`)

## Decisões em aberto para o autor

* Esta família (primárias da eólica do NE no desenvolvimento) deve virar uma regra da política do ledger (por exemplo, uma tabela de multiplicidade refeita a cada estudo novo, ou um limiar de p fixado antes de abrir a janela)? Não decidido aqui.
* Se virar regra: a família é só a eólica do NE ou inclui solar e usinas; entram os placebos; qual correção (Holm para FWER ou BH para FDR) e com que nível.
* O tratamento de comparações que compartilham o mesmo braço (A em H100, H101, H103, H107, H108) e de estudos de portão que já usaram Holm dentro de si.

