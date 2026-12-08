# Log de validação do torneio B: todas as variantes

Gerado por `scripts/experiments/sota_b.py --stage log` a partir de `data/processed/sota_b/log.jsonl` (45 registros: 21 de modelos, 17 de calibração, nenhum omitido; um id repetido é uma reexecução idêntica). Validação: dias de emissão 2024-06-01..2024-12-29, walk-forward igual ao de produção. Todo candidato passa pela MESMA correção de viés (hora, k=14, beta=0,5) e pelo mesmo calibrador conformal da produção; `vs prod` compara com a cadeia de produção (LightGBM regularizado + viés), ganhos relativos, IC 99 % em blocos de 7 dias, `elegível` = regra do protocolo.

## Protocolo declarado antes de rodar qualquer candidato

- **selection**: validation targets 2024-03-06..2024-12-31; issue days 2024-06-01..2024-12-29 scored; candidates share the production bias correction (hour,14,0.5) and conformal chain
- **eligible**: RMSE gain > 0 in both plants, pooled 99 % CI (7-day blocks) > 0, pooled pinball gain >= 0 (advanced_d1 rule), measured on the chain
- **finalists**: at most 2 eligible non-ACI candidates by pooled gain; Bonferroni 1-0.05/m on the finalist family; none eligible -> none run
- **aci**: own criterion: mean absolute deviation of the 30-day rolling coverage from 0.80 smaller in both plants and interval score not significantly worse (paired 7-day-block CI)
- **win**: per plant: RMSE gain CI > 0 (corrected), raw pinball not worse (CI upper >= 0), calibrated coverage in (0.75, 0.85)

## Candidatos 1, 2 e 4 (e mistura): modelos de q10/q50/q90

RMSE e pinball (MW) são da cadeia (com viés). `topo 10 %` = RMSE do q50 nas horas com vento previsto médio no decil superior (candidato v produção), Cacimbas / Malhadinha.

| onda | id | família | descrição | RMSE caci / malh | pinball caci / malh | ganho RMSE agregado [IC 99 %] | ganho pinball | por usina (RMSE) | topo 10 % (cand v prod) | elegível | s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w1_emos | emos_cn_a_iso | emos | EMOS/NGR censored normal, form a, isotonic power curve per NWP | 19.731 / 5.027 | 4.942 / 1.262 | -4.97 % [-8.32, -2.26] | -8.55 % | -3.2 / -6.7 | 25.02 v 24.40 / 6.03 v 5.90 | não | 2 |
| w1_emos | emos_cn_a_iso | emos | EMOS/NGR censored normal, form a, isotonic power curve per NWP | 19.731 / 5.027 | 4.942 / 1.262 | -4.97 % [-8.32, -2.26] | -8.55 % | -3.2 / -6.7 | 25.02 v 24.40 / 6.03 v 5.90 | não | 0 |
| w1_emos | emos_cn_b_iso | emos | EMOS/NGR censored normal, form b, isotonic power curve per NWP | 19.651 / 5.113 | 4.856 / 1.266 | -5.67 % [-9.04, -2.59] | -7.77 % | -2.8 / -8.5 | 24.53 v 24.40 / 6.14 v 5.90 | não | 3 |
| w1_emos | emos_cn_c_iso | emos | EMOS/NGR censored normal, form c, isotonic power curve per NWP | 19.087 / 4.813 | 4.627 / 1.180 | -1.01 % [-3.69, +1.30] | -1.57 % | +0.1 / -2.1 | 24.17 v 24.40 / 5.75 v 5.90 | não | 10 |
| w1_emos | emos_tn_a_iso | emos | EMOS/NGR truncated normal, form a, isotonic power curve per NWP | 19.920 / 5.076 | 4.893 / 1.264 | -5.98 % [-10.19, -2.83] | -8.11 % | -4.2 / -7.7 | 25.85 v 24.40 / 6.21 v 5.90 | não | 2 |
| w1_emos | emos_tn_b_iso | emos | EMOS/NGR truncated normal, form b, isotonic power curve per NWP | 19.854 / 5.127 | 4.836 / 1.266 | -6.34 % [-10.12, -2.92] | -7.57 % | -3.9 / -8.8 | 25.17 v 24.40 / 6.16 v 5.90 | não | 2 |
| w1_emos | emos_tn_c_iso | emos | EMOS/NGR truncated normal, form c, isotonic power curve per NWP | 19.212 / 4.781 | 4.612 / 1.174 | -0.99 % [-4.05, +1.49] | -1.13 % | -0.5 / -1.5 | 25.05 v 24.40 / 5.75 v 5.90 | não | 4 |
| w1_emos | emos_cn_b_phys | emos | EMOS/NGR censored normal, form b, generic cubic turbine curve per NWP | 20.430 / 5.351 | 5.150 / 1.344 | -10.24 % [-14.59, -5.66] | -14.35 % | -6.9 / -13.6 | 26.74 v 24.40 / 6.84 v 5.90 | não | 2 |
| w2_hybrid | hyb_iso_off_feat | hybrid | isotonic power curve of the mean wind; LightGBM on the residual + curve as featu | 19.258 / 4.657 | 4.608 / 1.167 | +0.20 % [-1.31, +1.55] | -0.77 % | -0.8 / +1.2 | 24.92 v 24.40 / 5.95 v 5.90 | não | 4 |
| w2_hybrid | hyb_iso_off | hybrid | isotonic power curve of the mean wind; LightGBM on the residual | 19.207 / 4.698 | 4.593 / 1.174 | -0.11 % [-1.72, +1.30] | -0.93 % | -0.5 / +0.3 | 24.80 v 24.40 / 6.03 v 5.90 | não | 4 |
| w2_hybrid | hyb_iso_feat | hybrid | isotonic power curve of the mean wind; LightGBM on the target + curve as feature | 19.233 / 4.735 | 4.588 / 1.164 | -0.56 % [-1.12, +0.00] | -0.46 % | -0.6 / -0.5 | 24.57 v 24.40 / 5.97 v 5.90 | não | 4 |
| w2_hybrid | hyb_phys_off_feat | hybrid | cubic physical power curve of the mean wind; LightGBM on the residual + curve as | 19.700 / 4.901 | 4.657 / 1.197 | -3.54 % [-6.96, -1.11] | -2.62 % | -3.1 / -4.0 | 25.00 v 24.40 / 6.02 v 5.90 | não | 4 |
| w2_hybrid | hyb_phys_off | hybrid | cubic physical power curve of the mean wind; LightGBM on the residual | 20.110 / 4.969 | 4.817 / 1.221 | -5.34 % [-8.78, -2.76] | -5.40 % | -5.2 / -5.5 | 25.16 v 24.40 / 5.99 v 5.90 | não | 2 |
| w2_hybrid | hyb_phys_feat | hybrid | cubic physical power curve of the mean wind; LightGBM on the target + curve as f | 19.156 / 4.715 | 4.572 / 1.162 | -0.15 % [-0.58, +0.21] | -0.20 % | -0.2 / -0.1 | 24.54 v 24.40 / 5.86 v 5.90 | não | 3 |
| w1b_emos | emos_cn_d_iso | emos | EMOS/NGR censored normal, form d, isotonic power curve per NWP | 18.994 / 4.796 | 4.576 / 1.172 | -0.58 % [-3.47, +1.67] | -0.64 % | +0.6 / -1.8 | 24.35 v 24.40 / 5.72 v 5.90 | não | 18 |
| w1c_blend | blend_cn_c_iso_w0.25 | blend | quantile average: 0.75 production LightGBM + 0.25 emos_cn_c_iso | 18.955 / 4.662 | 4.509 / 1.134 | +0.94 % [+0.45, +1.44] | +1.70 % | +0.8 / +1.1 | 24.17 v 24.40 / 5.76 v 5.90 | sim | 0 |
| w1c_blend | blend_cn_c_iso_w0.5 | blend | quantile average: 0.5 production LightGBM + 0.5 emos_cn_c_iso | 18.898 / 4.661 | 4.507 / 1.133 | +1.09 % [+0.03, +2.14] | +1.80 % | +1.1 / +1.1 | 24.05 v 24.40 / 5.68 v 5.90 | sim | 0 |
| w1c_blend | blend_cn_d_iso_w0.25 | blend | quantile average: 0.75 production LightGBM + 0.25 emos_cn_d_iso | 18.935 / 4.659 | 4.502 / 1.133 | +1.02 % [+0.48, +1.56] | +1.83 % | +0.9 / +1.1 | 24.20 v 24.40 / 5.75 v 5.90 | sim | 0 |
| w1c_blend | blend_cn_d_iso_w0.5 | blend | quantile average: 0.5 production LightGBM + 0.5 emos_cn_d_iso | 18.855 / 4.655 | 4.484 / 1.129 | +1.28 % [+0.14, +2.36] | +2.21 % | +1.3 / +1.2 | 24.13 v 24.40 / 5.67 v 5.90 | sim | 0 |
| w4_pooled | pool_pf | pooled | one LightGBM for both plants, production recipe, with plant features (capacity,  | 19.009 / 4.752 | 4.577 / 1.167 | -0.16 % [-1.11, +0.87] | -0.44 % | +0.5 / -0.9 | 24.28 v 24.40 / 5.98 v 5.90 | não | 9 |
| w4_pooled | pool_nopf | pooled | one LightGBM for both plants, production recipe, no plant features | 19.027 / 4.755 | 4.601 / 1.170 | -0.23 % [-1.24, +0.82] | -0.83 % | +0.4 / -0.9 | 24.26 v 24.40 / 6.00 v 5.90 | não | 9 |

Sem o viés (modelo cru contra o modelo cru de produção), mesmos candidatos:

| id | ganho RMSE agregado [IC 99 %] | ganho pinball | por usina (RMSE) |
|---|---|---|---|
| emos_cn_a_iso | -19.90 % [-25.89, -14.15] | -24.51 % | -13.8 / -25.9 |
| emos_cn_a_iso | -19.90 % [-25.89, -14.15] | -24.51 % | -13.8 / -25.9 |
| emos_cn_b_iso | -16.36 % [-24.10, -9.88] | -20.65 % | -9.4 / -23.3 |
| emos_cn_c_iso | -5.36 % [-11.77, -0.84] | -7.29 % | -1.6 / -9.2 |
| emos_tn_a_iso | -21.40 % [-27.56, -15.66] | -24.31 % | -14.9 / -27.9 |
| emos_tn_b_iso | -17.70 % [-26.02, -10.75] | -20.90 % | -10.8 / -24.6 |
| emos_tn_c_iso | -5.21 % [-11.47, -0.75] | -6.59 % | -1.9 / -8.6 |
| emos_cn_b_phys | -24.11 % [-33.34, -15.15] | -30.12 % | -17.9 / -30.3 |
| hyb_iso_off_feat | -0.56 % [-1.85, +0.62] | -2.99 % | -1.4 / +0.2 |
| hyb_iso_off | -0.62 % [-1.99, +0.69] | -3.24 % | -1.0 / -0.3 |
| hyb_iso_feat | -0.88 % [-1.41, -0.29] | -0.58 % | -1.1 / -0.7 |
| hyb_phys_off_feat | -3.37 % [-5.19, -1.74] | -2.97 % | -2.8 / -4.0 |
| hyb_phys_off | -5.23 % [-7.45, -3.26] | -5.83 % | -5.6 / -4.9 |
| hyb_phys_feat | -0.24 % [-0.67, +0.25] | -0.45 % | -0.4 / -0.1 |
| emos_cn_d_iso | -4.49 % [-10.75, -0.14] | -5.86 % | -0.2 / -8.8 |
| blend_cn_c_iso_w0.25 | +0.46 % [-0.77, +1.40] | +0.46 % | +0.7 / +0.2 |
| blend_cn_c_iso_w0.5 | -0.32 % [-2.97, +1.70] | -0.78 % | +0.7 / -1.3 |
| blend_cn_d_iso_w0.25 | +0.56 % [-0.68, +1.52] | +0.79 % | +0.9 / +0.2 |
| blend_cn_d_iso_w0.5 | -0.03 % [-2.73, +1.98] | -0.03 % | +1.2 / -1.3 |
| pool_pf | -0.63 % [-1.66, +0.32] | -1.33 % | +1.6 / -2.9 |
| pool_nopf | -0.62 % [-1.77, +0.58] | -1.80 % | +1.7 / -3.0 |

## Candidato 3: calibradores online sobre a cadeia de produção (q50 intacto)

MAD = média de |cobertura móvel de 30 dias − 0,80| (janelas inteiramente no período avaliado); IS = interval score do intervalo de 80 % (Winkler, MW); `IC IS` = IC 95 % da variação relativa do IS (blocos de 7 dias); `ganho MAD` = MAD(prod) − MAD(cand) com IC 95 % (bloco móvel de 30 dias); `inf` = o calibrador emitiu intervalo ilimitado (alfa de ACI ≤ 0).

| id | descrição | usina | MAD cand / prod (pp) | ganho MAD [IC 95 %] (pp) | cobertura | IS cand (var.) | IC IS | vitória |
|---|---|---|---|---|---|---|---|---|
| static | no ACI (gamma 0), 60 scores/hour | cacimbas | 2.04 / 2.08 | +0.04 [-0.12, +0.40] | 0.810 | 63.23 (-0.19 %) | [-0.54, +0.16] | não |
| static | no ACI (gamma 0), 60 scores/hour | malhadinha | 3.80 / 3.54 | -0.26 [-0.68, +0.20] | 0.828 | 16.30 (-0.16 %) | [-0.61, +0.35] | não |
| aci_g0.01 | ACI gamma 0.01, 60 scores/hour | cacimbas | 1.97 / 2.08 | +0.11 [-0.28, +0.40] | 0.814 | 63.36 (+0.01 %) | [-0.27, +0.32] | sim |
| aci_g0.01 | ACI gamma 0.01, 60 scores/hour | malhadinha | 2.97 / 3.54 | +0.57 [+0.13, +1.09] | 0.815 | 16.33 (-0.02 %) | [-0.41, +0.32] | sim |
| static | no ACI (gamma 0), 60 scores/hour | cacimbas | 2.04 / 2.08 | +0.04 [-0.12, +0.40] | 0.810 | 63.23 (-0.19 %) | [-0.54, +0.16] | não |
| static | no ACI (gamma 0), 60 scores/hour | malhadinha | 3.80 / 3.54 | -0.26 [-0.68, +0.20] | 0.828 | 16.30 (-0.16 %) | [-0.61, +0.35] | não |
| aci_g0.002 | ACI gamma 0.002, 60 scores/hour | cacimbas | 2.31 / 2.08 | -0.23 [-0.32, -0.10] | 0.817 | 63.29 (-0.09 %) | [-0.23, +0.05] | não |
| aci_g0.002 | ACI gamma 0.002, 60 scores/hour | malhadinha | 4.01 / 3.54 | -0.47 [-0.90, +0.10] | 0.831 | 16.33 (-0.03 %) | [-0.24, +0.22] | não |
| aci_g0.01 | ACI gamma 0.01, 60 scores/hour | cacimbas | 1.97 / 2.08 | +0.11 [-0.28, +0.40] | 0.814 | 63.36 (+0.01 %) | [-0.27, +0.32] | sim |
| aci_g0.01 | ACI gamma 0.01, 60 scores/hour | malhadinha | 2.97 / 3.54 | +0.57 [+0.13, +1.09] | 0.815 | 16.33 (-0.02 %) | [-0.41, +0.32] | sim |
| aci_g0.02 | ACI gamma 0.02, 60 scores/hour | cacimbas | 1.62 / 2.08 | +0.46 [-0.15, +0.84] | 0.811 | 63.53 (+0.28 %) | [-0.19, +0.76] | sim |
| aci_g0.02 | ACI gamma 0.02, 60 scores/hour | malhadinha | 2.55 / 3.54 | +0.99 [+0.22, +1.86] | 0.810 | 16.37 (+0.26 %) | [-0.69, +1.06] | sim |
| aci_g0.05 | ACI gamma 0.05, 60 scores/hour | cacimbas | 1.29 / 2.08 | +0.79 [+0.18, +1.45] | 0.807 | inf (+inf %) | [+nan, +nan] | não |
| aci_g0.05 | ACI gamma 0.05, 60 scores/hour | malhadinha | 2.39 / 3.54 | +1.15 [+0.18, +2.03] | 0.809 | inf (+inf %) | [+nan, +nan] | não |
| aci_w30 | ACI gamma 0.005, 30 scores/hour | cacimbas | 1.99 / 2.08 | +0.09 [-0.38, +0.35] | 0.817 | 64.18 (+1.32 %) | [+0.05, +2.61] | não |
| aci_w30 | ACI gamma 0.005, 30 scores/hour | malhadinha | 2.37 / 3.54 | +1.18 [+0.28, +2.36] | 0.823 | 16.52 (+1.18 %) | [-0.54, +2.87] | não |
| aci_w120 | ACI gamma 0.005, 120 scores/hour | cacimbas | 2.90 / 2.08 | -0.82 [-1.56, +0.18] | 0.816 | 64.89 (+2.42 %) | [+0.69, +4.22] | não |
| aci_w120 | ACI gamma 0.005, 120 scores/hour | malhadinha | 3.81 / 3.54 | -0.27 [-1.11, +0.50] | 0.829 | 16.28 (-0.29 %) | [-1.79, +1.25] | não |
| agaci | AgACI: 7 ACI experts (gamma 0.001..0.1), EWA-aggregated offsets, 60 sc | cacimbas | 2.58 / 2.08 | -0.50 [-0.79, -0.40] | 0.824 | 63.29 (-0.09 %) | [-0.36, +0.18] | não |
| agaci | AgACI: 7 ACI experts (gamma 0.001..0.1), EWA-aggregated offsets, 60 sc | malhadinha | 3.80 / 3.54 | -0.26 [-0.55, +0.29] | 0.830 | 16.33 (-0.03 %) | [-0.31, +0.25] | não |
| pid_p0.02 | conformal PID, quantile tracker eta 0.02 | cacimbas | 1.78 / 2.08 | +0.31 [-0.03, +0.68] | 0.808 | 63.30 (-0.08 %) | [-0.43, +0.27] | sim |
| pid_p0.02 | conformal PID, quantile tracker eta 0.02 | malhadinha | 3.54 / 3.54 | +0.01 [-1.00, +0.69] | 0.811 | 16.33 (-0.02 %) | [-0.57, +0.59] | sim |
| pid_p0.05 | conformal PID, quantile tracker eta 0.05 | cacimbas | 1.55 / 2.08 | +0.53 [-0.02, +0.97] | 0.807 | 63.49 (+0.22 %) | [-0.33, +0.80] | sim |
| pid_p0.05 | conformal PID, quantile tracker eta 0.05 | malhadinha | 3.25 / 3.54 | +0.29 [-1.07, +1.47] | 0.803 | 16.41 (+0.48 %) | [-0.26, +1.25] | sim |
| pid_p0.1 | conformal PID, quantile tracker eta 0.1 | cacimbas | 1.46 / 2.08 | +0.62 [+0.05, +1.07] | 0.806 | 63.75 (+0.64 %) | [-0.35, +1.67] | não |
| pid_p0.1 | conformal PID, quantile tracker eta 0.1 | malhadinha | 3.11 / 3.54 | +0.44 [-0.83, +1.50] | 0.800 | 16.50 (+1.01 %) | [+0.12, +1.92] | não |
| pid_p0.2 | conformal PID, quantile tracker eta 0.2 | cacimbas | 1.91 / 2.08 | +0.17 [-0.39, +0.70] | 0.803 | 64.30 (+1.51 %) | [+0.06, +2.87] | não |
| pid_p0.2 | conformal PID, quantile tracker eta 0.2 | malhadinha | 2.66 / 3.54 | +0.89 [-0.21, +1.77] | 0.799 | 16.62 (+1.78 %) | [+0.60, +3.02] | não |
| pid_pi0.5 | conformal PID, tracker eta 0.05 + saturated integrator K_I 0.5 | cacimbas | 1.47 / 2.08 | +0.61 [+0.09, +1.09] | 0.804 | 64.54 (+1.87 %) | [+0.56, +3.22] | não |
| pid_pi0.5 | conformal PID, tracker eta 0.05 + saturated integrator K_I 0.5 | malhadinha | 2.27 / 3.54 | +1.27 [+0.12, +2.37] | 0.804 | 16.58 (+1.51 %) | [+0.27, +2.81] | não |
| pid_pi1.0 | conformal PID, tracker eta 0.05 + saturated integrator K_I 1.0 | cacimbas | 1.53 / 2.08 | +0.55 [-0.12, +1.26] | 0.799 | 67.21 (+6.10 %) | [+4.00, +8.23] | não |
| pid_pi1.0 | conformal PID, tracker eta 0.05 + saturated integrator K_I 1.0 | malhadinha | 2.08 / 3.54 | +1.46 [+0.29, +2.50] | 0.800 | 17.15 (+5.00 %) | [+2.81, +7.18] | não |
| aci_g0.02 | ACI gamma 0.02, 60 scores/hour | cacimbas | 1.62 / 2.08 | +0.46 [-0.15, +0.84] | 0.811 | 63.53 (+0.28 %) | [-0.19, +0.76] | sim |
| aci_g0.02 | ACI gamma 0.02, 60 scores/hour | malhadinha | 2.55 / 3.54 | +0.99 [+0.22, +1.86] | 0.810 | 16.37 (+0.26 %) | [-0.69, +1.06] | sim |

## Notas (esclarecimentos datados, depois do protocolo)

- 2026-10-14T20:41:07Z: Esclarecimento do protocolo: com mais de um candidato elegivel da mesma familia (as 4 misturas), vai ao teste final apenas o de maior ganho agregado por familia, para nao testar duas variantes quase identicas. Decidido depois de ver a validacao e antes do teste final; sem efeito pratico (so a familia mistura foi elegivel).
- 2026-10-14T20:41:08Z: Correcao no teste final: o bloco de ACI da primeira execucao do estagio final usou, sem querer, um periodo que incluia o aquecimento 2024-10..12 (argumento padrao start avaliado na definicao da funcao). Os finalistas ja estavam em selected.json (aci_g0.02, pid_p0.05); so a avaliacao foi refeita (estagio final_post) com start=2025-01-01. O bloco de modelo nao foi afetado. Nada foi reselecionado.

## Teste final

Registrado em `docs/results/sota_tournament_b_final.json` e `docs/results/sota_tournament_b_final_post.json` (correção do bloco de ACI); resumo e tabelas em `docs/results/sota_tournament_b.md`.

## Estudo de usina nova (último registro)

Ver `docs/results/sota_tournament_b.md`; o bruto está em `data/processed/sota_b/log.jsonl` (registro `newplant`).
