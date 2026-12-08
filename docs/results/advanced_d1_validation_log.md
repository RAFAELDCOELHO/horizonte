# Log de validação (2024) do D+1 por usina: todas as variantes

Gerado por `scripts/experiments/advanced_d1.py --stage log` a partir de `data/processed/advanced_d1/validation_log.jsonl` (220 registros, nenhum omitido). Seleção: dias de emissão 2024-06-01..2024-12-29, RMSE do q50 e pinball bruto médio (q10/q50/q90); ganhos relativos sobre a referência da linha (`vs`); IC 99 % por bootstrap em blocos de 7 dias; `elegível` = regra do docstring.
Registros sem `linhas` são da 1ª passada (quadro de 7164 linhas por usina), refeita com 7158 linhas depois de incluir o candidato `d1ws` (6 linhas a menos); os dois conjuntos ficam no log.

| onda | id | descrição | vs | RMSE caci / malh | pinball caci / malh | ganho RMSE agregado [IC 99 %] | ganho pinball | por usina (RMSE) | elegível | linhas |
|---|---|---|---|---|---|---|---|---|---|---|
| w0 | v0_prod | production: GFS+IFS+ICON, default LightGBM | — | 20.571 / 5.105 | 5.054 / 1.304 | — | — | — | — |  |
| w1 | g_ext_raw | raw extra variables (ws10, wd100, wd10, p, RH) x 3 models | v0_prod | 20.833 / 5.062 | 5.163 / 1.284 | -0.22 % [-1.71, +1.31] | -0.31 % | -1.3 / +0.8 | não |  |
| w1 | g_dir | sin/cos wind direction 100 m x 3 models | v0_prod | 20.660 / 5.029 | 5.165 / 1.294 | +0.53 % [-0.99, +2.29] | -0.70 % | -0.4 / +1.5 | não |  |
| w1 | g_shear | 10-100 m shear exponent x 3 models | v0_prod | 20.506 / 5.034 | 5.106 / 1.288 | +0.86 % [-0.16, +1.94] | +0.10 % | +0.3 / +1.4 | não |  |
| w1 | g_veer | veer 10-100 m (sin of direction change) x 3 models | v0_prod | 20.735 / 5.013 | 5.057 / 1.274 | +0.50 % [-0.97, +2.49] | +1.13 % | -0.8 / +1.8 | não |  |
| w1 | g_rho | air density from T,p,RH x 3 models | v0_prod | 20.842 / 5.068 | 5.162 / 1.289 | -0.30 % [-1.27, +0.74] | -0.47 % | -1.3 / +0.7 | não |  |
| w1 | g_pw | density-scaled capped cube of wind (power proxy) x 3 + mean | v0_prod | 20.730 / 5.060 | 5.152 / 1.298 | +0.05 % [-0.90, +1.25] | -0.71 % | -0.8 / +0.9 | não |  |
| w1 | g_v3 | capped cube of wind, no density, x 3 + mean | v0_prod | 20.783 / 5.045 | 5.141 / 1.281 | +0.07 % [-0.80, +0.97] | +0.02 % | -1.0 / +1.2 | não |  |
| w1 | g_dis | multi-model wind mean/std/min/max | v0_prod | 20.743 / 5.104 | 5.119 / 1.292 | -0.41 % [-1.74, +0.82] | -0.19 % | -0.8 / +0.0 | não |  |
| w1 | g_lag1 | wind 100 m at +-1 h x 3 models | v0_prod | 20.645 / 5.000 | 5.092 / 1.284 | +0.84 % [-0.28, +2.29] | +0.39 % | -0.4 / +2.0 | não |  |
| w1 | g_lag3 | wind 100 m at +-1,2,3 h x 3 models | v0_prod | 21.179 / 5.123 | 5.092 / 1.296 | -1.66 % [-3.47, +0.59] | -0.07 % | -3.0 / -0.4 | não |  |
| w1 | g_trend | wind slope/curvature/window mean+max x 3 models | v0_prod | 20.802 / 5.026 | 5.090 / 1.274 | +0.21 % [-1.39, +2.03] | +0.78 % | -1.1 / +1.5 | não |  |
| w1 | g_nb_raw_gfs | 8 neighbour cells (0.25 deg) wind 100 m, GFS raw | v0_prod | 20.728 / 5.081 | 5.111 / 1.285 | -0.15 % [-1.76, +1.81] | +0.17 % | -0.8 / +0.5 | não |  |
| w1 | g_nb_raw | 8 neighbour cells wind 100 m, 3 models raw | v0_prod | 20.674 / 5.144 | 5.126 / 1.318 | -0.63 % [-3.73, +2.49] | -1.24 % | -0.5 / -0.8 | não |  |
| w1 | g_nb_agg | 3x3 mean/std/max/min + E-W/N-S gradient, 3 models | v0_prod | 20.848 / 5.065 | 5.053 / 1.289 | -0.28 % [-2.16, +1.87] | +0.58 % | -1.3 / +0.8 | não |  |
| w1 | g_cut | ONS cut state (7) + calendar flags (6), lag 1 d | v0_prod | 21.044 / 5.075 | 5.153 / 1.303 | -0.86 % [-3.10, +1.02] | -0.93 % | -2.3 / +0.6 | não |  |
| w1 | g_cut_state | ONS cut state only (7), lag 1 d | v0_prod | 21.109 / 5.031 | 5.137 / 1.298 | -0.59 % [-2.29, +1.18] | -0.57 % | -2.6 / +1.4 | não |  |
| w1 | g_cut_cal | calendar flags only (6) | v0_prod | 20.843 / 5.073 | 5.129 / 1.300 | -0.35 % [-1.61, +1.04] | -0.59 % | -1.3 / +0.6 | não |  |
| w2 | hp00 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 300, "min_child_sa | v0_prod | 20.497 / 5.080 | 5.208 / 1.342 | +0.42 % [-1.00, +1.83] | -2.98 % | +0.4 / +0.5 | não |  |
| w2 | hp01 | random search {"num_leaves": 4, "learning_rate": 0.02, "n_estimators": 800, "min_child_sam | v0_prod | 20.339 / 4.974 | 4.790 / 1.218 | +1.85 % [+0.01, +4.17] | +5.91 % | +1.1 / +2.6 | sim |  |
| w2 | hp02 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 500, "min_child_sa | v0_prod | 20.499 / 5.117 | 5.178 / 1.353 | +0.05 % [-1.17, +1.46] | -3.11 % | +0.4 / -0.2 | não |  |
| w2 | hp03 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 100, "min_child_sa | v0_prod | 20.417 / 5.057 | 4.995 / 1.281 | +0.84 % [-0.63, +1.99] | +1.49 % | +0.8 / +0.9 | não |  |
| w2 | hp04 | random search {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 800, "min_child_sa | v0_prod | 20.742 / 5.051 | 5.284 / 1.361 | +0.11 % [-0.63, +0.77] | -4.43 % | -0.8 / +1.1 | não |  |
| w2 | hp05 | random search {"num_leaves": 15, "learning_rate": 0.02, "n_estimators": 200, "min_child_sa | v0_prod | 20.466 / 4.985 | 4.845 / 1.237 | +1.43 % [-0.03, +2.92] | +4.65 % | +0.5 / +2.4 | não |  |
| w2 | hp06 | random search {"num_leaves": 4, "learning_rate": 0.02, "n_estimators": 100, "min_child_sam | v0_prod | 20.816 / 5.215 | 5.121 / 1.336 | -1.68 % [-6.91, +2.60] | -1.86 % | -1.2 / -2.2 | não |  |
| w2 | hp07 | random search {"num_leaves": 31, "learning_rate": 0.08, "n_estimators": 200, "min_child_sa | v0_prod | 20.712 / 5.084 | 5.146 / 1.299 | -0.13 % [-0.99, +0.91] | -0.70 % | -0.7 / +0.4 | não |  |
| w2 | hp08 | random search {"num_leaves": 7, "learning_rate": 0.05, "n_estimators": 800, "min_child_sam | v0_prod | 20.732 / 5.096 | 4.968 / 1.290 | -0.31 % [-1.65, +1.27] | +1.38 % | -0.8 / +0.2 | não |  |
| w2 | hp09 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 100, "min_child_sam | v0_prod | 20.763 / 4.985 | 4.817 / 1.212 | +0.70 % [-0.84, +2.49] | +5.89 % | -0.9 / +2.3 | não |  |
| w2 | hp10 | random search {"num_leaves": 7, "learning_rate": 0.03, "n_estimators": 300, "min_child_sam | v0_prod | 20.545 / 4.994 | 4.789 / 1.224 | +1.15 % [-0.41, +3.15] | +5.68 % | +0.1 / +2.2 | não |  |
| w2 | hp11 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 200, "min_child_sa | v0_prod | 20.127 / 4.996 | 4.860 / 1.246 | +2.15 % [+0.77, +3.53] | +4.15 % | +2.2 / +2.1 | sim |  |
| w2 | hp12 | random search {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 300, "min_child_sa | v0_prod | 20.509 / 5.123 | 5.108 / 1.316 | -0.02 % [-1.15, +1.03] | -1.00 % | +0.3 / -0.3 | não |  |
| w2 | hp13 | random search {"num_leaves": 63, "learning_rate": 0.03, "n_estimators": 200, "min_child_sa | v0_prod | 20.117 / 4.982 | 4.796 / 1.231 | +2.31 % [+0.55, +3.86] | +5.35 % | +2.2 / +2.4 | sim |  |
| w2 | hp14 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 300, "min_child_sam | v0_prod | 20.660 / 5.149 | 4.922 / 1.276 | -0.65 % [-2.27, +1.36] | +2.40 % | -0.4 / -0.9 | não |  |
| w2 | hp15 | random search {"num_leaves": 63, "learning_rate": 0.02, "n_estimators": 100, "min_child_sa | v0_prod | 20.346 / 5.053 | 4.887 / 1.254 | +1.05 % [-2.47, +3.67] | +3.57 % | +1.1 / +1.0 | não |  |
| w2 | hp16 | random search {"num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800, "min_child_sa | v0_prod | 20.697 / 5.055 | 5.092 / 1.311 | +0.18 % [-1.04, +1.47] | -0.63 % | -0.6 / +1.0 | não |  |
| w2 | hp17 | random search {"num_leaves": 4, "learning_rate": 0.05, "n_estimators": 300, "min_child_sam | v0_prod | 20.261 / 4.926 | 4.753 / 1.209 | +2.51 % [+0.39, +4.81] | +6.64 % | +1.5 / +3.5 | sim |  |
| w2 | hp18 | random search {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 800, "min_child_sa | v0_prod | 20.617 / 5.097 | 5.376 / 1.371 | -0.04 % [-0.87, +0.94] | -5.75 % | -0.2 / +0.2 | não |  |
| w2 | hp19 | random search {"num_leaves": 4, "learning_rate": 0.08, "n_estimators": 800, "min_child_sam | v0_prod | 21.047 / 5.086 | 4.994 / 1.261 | -0.98 % [-3.21, +2.03] | +2.26 % | -2.3 / +0.4 | não |  |
| w2 | hp20 | random search {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 500, "min_child_sa | v0_prod | 20.330 / 5.054 | 4.864 / 1.266 | +1.09 % [-0.27, +2.54] | +3.36 % | +1.2 / +1.0 | não |  |
| w2 | hp21 | random search {"num_leaves": 63, "learning_rate": 0.02, "n_estimators": 300, "min_child_sa | v0_prod | 20.600 / 5.075 | 5.051 / 1.280 | +0.22 % [-0.60, +1.08] | +0.95 % | -0.1 / +0.6 | não |  |
| w2 | hp22 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 500, "min_child_sam | v0_prod | 20.352 / 5.021 | 4.876 / 1.265 | +1.35 % [+0.13, +2.64] | +3.26 % | +1.1 / +1.6 | sim |  |
| w2 | hp23 | random search {"num_leaves": 31, "learning_rate": 0.03, "n_estimators": 300, "min_child_sa | v0_prod | 20.614 / 5.036 | 5.049 / 1.278 | +0.56 % [-0.49, +1.68] | +1.07 % | -0.2 / +1.3 | não |  |
| w2 | hp24 | random search {"num_leaves": 4, "learning_rate": 0.03, "n_estimators": 200, "min_child_sam | v0_prod | 20.260 / 4.962 | 4.797 / 1.225 | +2.15 % [-0.23, +4.90] | +5.58 % | +1.5 / +2.8 | não |  |
| w2 | hp25 | random search {"num_leaves": 63, "learning_rate": 0.02, "n_estimators": 100, "min_child_sa | v0_prod | 20.515 / 5.143 | 5.102 / 1.307 | -0.24 % [-3.60, +2.47] | -0.59 % | +0.3 / -0.8 | não |  |
| w2 | hp26 | random search {"num_leaves": 31, "learning_rate": 0.08, "n_estimators": 800, "min_child_sa | v0_prod | 21.226 / 5.035 | 5.467 / 1.372 | -0.91 % [-1.99, +0.34] | -6.70 % | -3.2 / +1.4 | não |  |
| w2 | hp27 | random search {"num_leaves": 63, "learning_rate": 0.08, "n_estimators": 800, "min_child_sa | v0_prod | 20.656 / 5.069 | 5.506 / 1.386 | +0.14 % [-1.28, +1.57] | -7.60 % | -0.4 / +0.7 | não |  |
| w2 | hp28 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 200, "min_child_sam | v0_prod | 20.319 / 5.014 | 4.795 / 1.224 | +1.50 % [-0.08, +3.12] | +5.62 % | +1.2 / +1.8 | não |  |
| w2 | hp29 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 800, "min_child_sam | v0_prod | 20.917 / 5.051 | 5.226 / 1.328 | -0.31 % [-1.13, +0.64] | -2.60 % | -1.7 / +1.1 | não |  |
| w2 | hp30 | random search {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 500, "min_child_sa | v0_prod | 20.877 / 5.037 | 5.125 / 1.290 | -0.08 % [-1.26, +1.40] | -0.16 % | -1.5 / +1.3 | não |  |
| w2 | hp31 | random search {"num_leaves": 4, "learning_rate": 0.08, "n_estimators": 500, "min_child_sam | v0_prod | 20.929 / 5.058 | 4.924 / 1.260 | -0.41 % [-2.45, +2.36] | +2.97 % | -1.7 / +0.9 | não |  |
| w2 | hp32 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 200, "min_child_sa | v0_prod | 20.678 / 5.040 | 5.080 / 1.286 | +0.38 % [-0.48, +1.46] | +0.45 % | -0.5 / +1.3 | não |  |
| w2 | hp33 | random search {"num_leaves": 15, "learning_rate": 0.08, "n_estimators": 800, "min_child_sa | v0_prod | 20.992 / 5.049 | 5.321 / 1.359 | -0.48 % [-1.66, +0.89] | -4.76 % | -2.0 / +1.1 | não |  |
| w2 | hp34 | random search {"num_leaves": 31, "learning_rate": 0.02, "n_estimators": 500, "min_child_sa | v0_prod | 20.536 / 5.039 | 5.016 / 1.278 | +0.73 % [-0.16, +1.88] | +1.39 % | +0.2 / +1.3 | não |  |
| w2 | hp35 | random search {"num_leaves": 63, "learning_rate": 0.02, "n_estimators": 300, "min_child_sa | v0_prod | 20.181 / 5.010 | 4.792 / 1.230 | +1.87 % [+0.70, +3.22] | +5.43 % | +1.9 / +1.8 | sim |  |
| w2 | hp36 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 200, "min_child_sam | v0_prod | 20.829 / 5.009 | 4.901 / 1.242 | +0.31 % [-1.22, +2.34] | +3.89 % | -1.3 / +1.9 | não |  |
| w2 | hp37 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 300, "min_child_sam | v0_prod | 20.521 / 4.964 | 4.869 / 1.229 | +1.50 % [+0.38, +2.82] | +4.73 % | +0.2 / +2.8 | sim |  |
| w2 | hp38 | random search {"num_leaves": 4, "learning_rate": 0.05, "n_estimators": 300, "min_child_sam | v0_prod | 20.998 / 4.955 | 4.817 / 1.209 | +0.43 % [-2.03, +3.67] | +6.00 % | -2.1 / +2.9 | não |  |
| w2 | hp39 | random search {"num_leaves": 63, "learning_rate": 0.08, "n_estimators": 500, "min_child_sa | v0_prod | 20.793 / 5.085 | 5.152 / 1.324 | -0.34 % [-1.67, +1.01] | -1.72 % | -1.1 / +0.4 | não |  |
| w2 | hp40 | random search {"num_leaves": 4, "learning_rate": 0.05, "n_estimators": 200, "min_child_sam | v0_prod | 20.418 / 4.971 | 4.777 / 1.219 | +1.68 % [-0.61, +4.40] | +6.02 % | +0.7 / +2.6 | não |  |
| w2 | hp41 | random search {"num_leaves": 4, "learning_rate": 0.08, "n_estimators": 300, "min_child_sam | v0_prod | 20.754 / 5.002 | 4.816 / 1.230 | +0.56 % [-1.55, +3.39] | +5.20 % | -0.9 / +2.0 | não |  |
| w2 | hp42 | random search {"num_leaves": 15, "learning_rate": 0.08, "n_estimators": 500, "min_child_sa | v0_prod | 20.687 / 5.082 | 5.140 / 1.318 | -0.06 % [-1.16, +1.08] | -1.37 % | -0.6 / +0.4 | não |  |
| w2 | hp43 | random search {"num_leaves": 4, "learning_rate": 0.02, "n_estimators": 200, "min_child_sam | v0_prod | 20.137 / 5.001 | 4.839 / 1.252 | +2.07 % [-0.68, +4.55] | +4.12 % | +2.1 / +2.0 | não |  |
| w2 | hp44 | random search {"num_leaves": 15, "learning_rate": 0.03, "n_estimators": 800, "min_child_sa | v0_prod | 20.817 / 5.040 | 5.035 / 1.289 | +0.04 % [-1.18, +1.44] | +0.78 % | -1.2 / +1.3 | não |  |
| w2 | hp45 | random search {"num_leaves": 4, "learning_rate": 0.02, "n_estimators": 800, "min_child_sam | v0_prod | 20.764 / 4.983 | 4.839 / 1.213 | +0.73 % [-1.45, +3.44] | +5.64 % | -0.9 / +2.4 | não |  |
| w2 | hp46 | random search {"num_leaves": 15, "learning_rate": 0.03, "n_estimators": 200, "min_child_sa | v0_prod | 20.735 / 5.025 | 4.892 / 1.234 | +0.38 % [-0.86, +1.77] | +4.29 % | -0.8 / +1.6 | não |  |
| w2 | hp47 | random search {"num_leaves": 31, "learning_rate": 0.02, "n_estimators": 200, "min_child_sa | v0_prod | 20.351 / 4.987 | 4.795 / 1.212 | +1.69 % [-0.05, +3.33] | +6.09 % | +1.1 / +2.3 | não |  |
| w0 | v0_prod | production: GFS+IFS+ICON, default LightGBM | — | 20.679 / 5.048 | 5.074 / 1.303 | — | — | — | — | 7158 |
| w1 | g_ext_raw | raw extra variables (ws10, wd100, wd10, p, RH) x 3 models | v0_prod | 20.693 / 5.014 | 5.115 / 1.282 | +0.30 % [-1.26, +2.29] | +0.39 % | -0.1 / +0.7 | não | 7158 |
| w1 | g_dir | sin/cos wind direction 100 m x 3 models | v0_prod | 20.597 / 5.071 | 5.141 / 1.295 | -0.03 % [-1.11, +1.31] | -0.38 % | +0.4 / -0.5 | não | 7158 |
| w1 | g_shear | 10-100 m shear exponent x 3 models | v0_prod | 20.675 / 5.115 | 5.060 / 1.297 | -0.66 % [-1.68, +0.38] | +0.37 % | +0.0 / -1.3 | não | 7158 |
| w1 | g_veer | veer 10-100 m (sin of direction change) x 3 models | v0_prod | 20.826 / 5.058 | 5.096 / 1.288 | -0.46 % [-1.46, +0.72] | +0.36 % | -0.7 / -0.2 | não | 7158 |
| w1 | g_rho | air density from T,p,RH x 3 models | v0_prod | 20.619 / 5.072 | 5.153 / 1.296 | -0.09 % [-1.03, +0.94] | -0.53 % | +0.3 / -0.5 | não | 7158 |
| w1 | g_pw | density-scaled capped cube of wind (power proxy) x 3 + mean | v0_prod | 20.926 / 5.029 | 5.132 / 1.287 | -0.40 % [-1.88, +1.19] | +0.05 % | -1.2 / +0.4 | não | 7158 |
| w1 | g_v3 | capped cube of wind, no density, x 3 + mean | v0_prod | 20.738 / 5.078 | 5.108 / 1.298 | -0.43 % [-1.47, +0.74] | -0.17 % | -0.3 / -0.6 | não | 7158 |
| w1 | g_dis | multi-model wind mean/std/min/max | v0_prod | 20.570 / 5.057 | 5.107 / 1.289 | +0.17 % [-0.96, +1.27] | +0.19 % | +0.5 / -0.2 | não | 7158 |
| w1 | g_lag1 | wind 100 m at +-1 h x 3 models | v0_prod | 20.784 / 5.057 | 5.092 / 1.288 | -0.34 % [-1.76, +1.37] | +0.39 % | -0.5 / -0.2 | não | 7158 |
| w1 | g_lag3 | wind 100 m at +-1,2,3 h x 3 models | v0_prod | 21.284 / 5.133 | 5.120 / 1.298 | -2.30 % [-4.99, +0.76] | -0.28 % | -2.9 / -1.7 | não | 7158 |
| w1 | g_trend | wind slope/curvature/window mean+max x 3 models | v0_prod | 20.780 / 5.037 | 5.144 / 1.276 | -0.14 % [-1.56, +1.53] | +0.32 % | -0.5 / +0.2 | não | 7158 |
| w1 | g_d1ws | NWP wind 100 m at the same hour of D-1 (-24 h) x 3 models | v0_prod | 20.808 / 5.054 | 5.114 / 1.301 | -0.37 % [-1.38, +0.79] | -0.33 % | -0.6 / -0.1 | não | 7158 |
| w1 | g_nb_raw_gfs | 8 neighbour cells (0.25 deg) wind 100 m, GFS raw | v0_prod | 20.539 / 5.116 | 5.036 / 1.286 | -0.34 % [-2.00, +1.34] | +1.01 % | +0.7 / -1.3 | não | 7158 |
| w1 | g_nb_raw | 8 neighbour cells wind 100 m, 3 models raw | v0_prod | 20.587 / 5.060 | 5.107 / 1.308 | +0.11 % [-2.81, +2.75] | -0.53 % | +0.4 / -0.2 | não | 7158 |
| w1 | g_nb_agg | 3x3 mean/std/max/min + E-W/N-S gradient, 3 models | v0_prod | 20.828 / 5.152 | 5.057 / 1.313 | -1.39 % [-3.99, +1.01] | -0.22 % | -0.7 / -2.1 | não | 7158 |
| w1 | g_cut | ONS cut state (7) + calendar flags (6), lag 1 d | v0_prod | 20.748 / 5.068 | 5.130 / 1.306 | -0.37 % [-1.80, +0.87] | -0.69 % | -0.3 / -0.4 | não | 7158 |
| w1 | g_cut_state | ONS cut state only (7), lag 1 d | v0_prod | 20.997 / 4.996 | 5.191 / 1.301 | -0.25 % [-1.86, +1.30] | -1.10 % | -1.5 / +1.0 | não | 7158 |
| w1 | g_cut_cal | calendar flags only (6) | v0_prod | 20.645 / 5.072 | 5.122 / 1.302 | -0.15 % [-1.10, +0.85] | -0.43 % | +0.2 / -0.5 | não | 7158 |
| w2 | hp00 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 300, "min_child_sa | v0_prod | 20.514 / 5.053 | 5.183 / 1.331 | +0.35 % [-1.35, +1.81] | -2.14 % | +0.8 / -0.1 | não | 7158 |
| w2 | hp01 | random search {"num_leaves": 4, "learning_rate": 0.02, "n_estimators": 800, "min_child_sam | v0_prod | 20.416 / 4.942 | 4.786 / 1.214 | +1.69 % [-0.35, +4.33] | +6.26 % | +1.3 / +2.1 | não | 7158 |
| w2 | hp02 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 500, "min_child_sa | v0_prod | 20.605 / 5.097 | 5.221 / 1.350 | -0.30 % [-1.76, +1.33] | -3.25 % | +0.4 / -1.0 | não | 7158 |
| w2 | hp03 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 100, "min_child_sa | v0_prod | 20.585 / 5.053 | 5.051 / 1.280 | +0.18 % [-0.68, +0.94] | +1.10 % | +0.5 / -0.1 | não | 7158 |
| w2 | hp04 | random search {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 800, "min_child_sa | v0_prod | 20.515 / 5.054 | 5.286 / 1.359 | +0.34 % [-0.50, +1.32] | -4.24 % | +0.8 / -0.1 | não | 7158 |
| w2 | hp05 | random search {"num_leaves": 15, "learning_rate": 0.02, "n_estimators": 200, "min_child_sa | v0_prod | 20.448 / 5.019 | 4.846 / 1.239 | +0.84 % [-0.70, +2.39] | +4.68 % | +1.1 / +0.6 | não | 7158 |
| w2 | hp06 | random search {"num_leaves": 4, "learning_rate": 0.02, "n_estimators": 100, "min_child_sam | v0_prod | 20.818 / 5.241 | 5.115 / 1.339 | -2.25 % [-7.53, +1.92] | -1.78 % | -0.7 / -3.8 | não | 7158 |
| w2 | hp07 | random search {"num_leaves": 31, "learning_rate": 0.08, "n_estimators": 200, "min_child_sa | v0_prod | 20.834 / 5.124 | 5.115 / 1.323 | -1.13 % [-2.27, +0.10] | -1.18 % | -0.7 / -1.5 | não | 7158 |
| w2 | hp08 | random search {"num_leaves": 7, "learning_rate": 0.05, "n_estimators": 800, "min_child_sam | v0_prod | 20.686 / 5.070 | 4.951 / 1.285 | -0.24 % [-1.75, +1.62] | +1.90 % | -0.0 / -0.4 | não | 7158 |
| w2 | hp09 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 100, "min_child_sam | v0_prod | 20.885 / 5.012 | 4.852 / 1.224 | -0.15 % [-2.04, +2.13] | +5.21 % | -1.0 / +0.7 | não | 7158 |
| w2 | hp10 | random search {"num_leaves": 7, "learning_rate": 0.03, "n_estimators": 300, "min_child_sam | v0_prod | 20.538 / 5.007 | 4.789 / 1.226 | +0.74 % [-0.83, +2.69] | +5.76 % | +0.7 / +0.8 | não | 7158 |
| w2 | hp11 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 200, "min_child_sa | v0_prod | 20.289 / 4.984 | 4.844 / 1.250 | +1.58 % [+0.33, +2.94] | +4.30 % | +1.9 / +1.3 | sim | 7158 |
| w2 | hp12 | random search {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 300, "min_child_sa | v0_prod | 20.438 / 5.087 | 5.119 / 1.326 | +0.20 % [-1.23, +1.65] | -1.32 % | +1.2 / -0.8 | não | 7158 |
| w2 | hp13 | random search {"num_leaves": 63, "learning_rate": 0.03, "n_estimators": 200, "min_child_sa | v0_prod | 20.222 / 5.001 | 4.817 / 1.235 | +1.57 % [+0.03, +3.06] | +5.14 % | +2.2 / +0.9 | sim | 7158 |
| w2 | hp14 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 300, "min_child_sam | v0_prod | 20.617 / 5.099 | 4.907 / 1.266 | -0.35 % [-2.21, +1.53] | +3.06 % | +0.3 / -1.0 | não | 7158 |
| w2 | hp15 | random search {"num_leaves": 63, "learning_rate": 0.02, "n_estimators": 100, "min_child_sa | v0_prod | 20.340 / 5.036 | 4.879 / 1.252 | +0.94 % [-2.28, +3.44] | +3.87 % | +1.6 / +0.2 | não | 7158 |
| w2 | hp16 | random search {"num_leaves": 63, "learning_rate": 0.03, "n_estimators": 800, "min_child_sa | v0_prod | 20.526 / 5.071 | 5.074 / 1.320 | +0.15 % [-1.08, +1.47] | -0.65 % | +0.7 / -0.4 | não | 7158 |
| w2 | hp17 | random search {"num_leaves": 4, "learning_rate": 0.05, "n_estimators": 300, "min_child_sam | v0_prod | 20.266 / 4.940 | 4.760 / 1.207 | +2.07 % [+0.01, +4.46] | +6.77 % | +2.0 / +2.1 | sim | 7158 |
| w2 | hp18 | random search {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 800, "min_child_sa | v0_prod | 20.729 / 5.118 | 5.352 / 1.383 | -0.82 % [-1.74, +0.10] | -5.83 % | -0.2 / -1.4 | não | 7158 |
| w2 | hp19 | random search {"num_leaves": 4, "learning_rate": 0.08, "n_estimators": 800, "min_child_sam | v0_prod | 20.920 / 5.150 | 4.971 / 1.275 | -1.60 % [-3.74, +1.20] | +2.08 % | -1.2 / -2.0 | não | 7158 |
| w2 | hp20 | random search {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 500, "min_child_sa | v0_prod | 20.350 / 5.058 | 4.852 / 1.267 | +0.70 % [-0.54, +2.19] | +3.57 % | +1.6 / -0.2 | não | 7158 |
| w2 | hp21 | random search {"num_leaves": 63, "learning_rate": 0.02, "n_estimators": 300, "min_child_sa | v0_prod | 20.589 / 5.049 | 5.065 / 1.274 | +0.21 % [-0.69, +1.07] | +1.18 % | +0.4 / -0.0 | não | 7158 |
| w2 | hp22 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 500, "min_child_sam | v0_prod | 20.423 / 5.040 | 4.885 / 1.252 | +0.70 % [-0.69, +2.30] | +3.80 % | +1.2 / +0.2 | não | 7158 |
| w2 | hp23 | random search {"num_leaves": 31, "learning_rate": 0.03, "n_estimators": 300, "min_child_sa | v0_prod | 20.570 / 4.987 | 5.043 / 1.272 | +0.87 % [-0.12, +1.93] | +1.49 % | +0.5 / +1.2 | não | 7158 |
| w2 | hp24 | random search {"num_leaves": 4, "learning_rate": 0.03, "n_estimators": 200, "min_child_sam | v0_prod | 20.255 / 4.967 | 4.801 / 1.225 | +1.82 % [-0.56, +4.56] | +5.67 % | +2.0 / +1.6 | não | 7158 |
| w2 | hp25 | random search {"num_leaves": 63, "learning_rate": 0.02, "n_estimators": 100, "min_child_sa | v0_prod | 20.354 / 5.164 | 5.083 / 1.313 | -0.37 % [-3.82, +2.26] | -0.49 % | +1.6 / -2.3 | não | 7158 |
| w2 | hp26 | random search {"num_leaves": 31, "learning_rate": 0.08, "n_estimators": 800, "min_child_sa | v0_prod | 20.737 / 5.101 | 5.411 / 1.375 | -0.66 % [-1.87, +0.49] | -6.10 % | -0.3 / -1.0 | não | 7158 |
| w2 | hp27 | random search {"num_leaves": 63, "learning_rate": 0.08, "n_estimators": 800, "min_child_sa | v0_prod | 20.958 / 5.146 | 5.605 / 1.403 | -1.64 % [-3.48, -0.25] | -9.07 % | -1.3 / -1.9 | não | 7158 |
| w2 | hp28 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 200, "min_child_sam | v0_prod | 20.340 / 5.000 | 4.790 / 1.220 | +1.30 % [-0.26, +3.05] | +5.97 % | +1.6 / +1.0 | não | 7158 |
| w2 | hp29 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 800, "min_child_sam | v0_prod | 20.852 / 5.046 | 5.171 / 1.316 | -0.40 % [-1.62, +1.27] | -1.47 % | -0.8 / +0.0 | não | 7158 |
| w2 | hp30 | random search {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 500, "min_child_sa | v0_prod | 21.000 / 5.052 | 5.172 / 1.296 | -0.82 % [-2.25, +1.08] | -0.73 % | -1.6 / -0.1 | não | 7158 |
| w2 | hp31 | random search {"num_leaves": 4, "learning_rate": 0.08, "n_estimators": 500, "min_child_sam | v0_prod | 20.603 / 5.012 | 4.857 / 1.247 | +0.54 % [-1.17, +2.71] | +4.29 % | +0.4 / +0.7 | não | 7158 |
| w2 | hp32 | random search {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 200, "min_child_sa | v0_prod | 20.820 / 5.050 | 5.097 / 1.298 | -0.36 % [-1.46, +0.95] | -0.03 % | -0.7 / -0.0 | não | 7158 |
| w2 | hp33 | random search {"num_leaves": 15, "learning_rate": 0.08, "n_estimators": 800, "min_child_sa | v0_prod | 20.883 / 5.054 | 5.364 / 1.346 | -0.56 % [-2.06, +1.15] | -4.52 % | -1.0 / -0.1 | não | 7158 |
| w2 | hp34 | random search {"num_leaves": 31, "learning_rate": 0.02, "n_estimators": 500, "min_child_sa | v0_prod | 20.643 / 5.041 | 5.054 / 1.274 | +0.16 % [-0.97, +1.23] | +1.29 % | +0.2 / +0.1 | não | 7158 |
| w2 | hp35 | random search {"num_leaves": 63, "learning_rate": 0.02, "n_estimators": 300, "min_child_sa | v0_prod | 20.246 / 4.987 | 4.817 / 1.230 | +1.66 % [+0.44, +2.90] | +5.32 % | +2.1 / +1.2 | sim | 7158 |
| w2 | hp36 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 200, "min_child_sam | v0_prod | 20.880 / 5.032 | 4.914 / 1.247 | -0.33 % [-1.91, +1.57] | +3.73 % | -1.0 / +0.3 | não | 7158 |
| w2 | hp37 | random search {"num_leaves": 7, "learning_rate": 0.08, "n_estimators": 300, "min_child_sam | v0_prod | 20.296 / 5.003 | 4.835 / 1.237 | +1.37 % [+0.06, +2.69] | +4.88 % | +1.9 / +0.9 | sim | 7158 |
| w2 | hp38 | random search {"num_leaves": 4, "learning_rate": 0.05, "n_estimators": 300, "min_child_sam | v0_prod | 21.014 / 4.971 | 4.845 / 1.213 | -0.04 % [-2.52, +3.13] | +5.70 % | -1.6 / +1.5 | não | 7158 |
| w2 | hp39 | random search {"num_leaves": 63, "learning_rate": 0.08, "n_estimators": 500, "min_child_sa | v0_prod | 20.548 / 5.066 | 5.123 / 1.337 | +0.14 % [-1.55, +2.12] | -1.79 % | +0.6 / -0.4 | não | 7158 |
| w2 | hp40 | random search {"num_leaves": 4, "learning_rate": 0.05, "n_estimators": 200, "min_child_sam | v0_prod | 20.504 / 5.013 | 4.809 / 1.222 | +0.77 % [-1.75, +3.35] | +5.71 % | +0.8 / +0.7 | não | 7158 |
| w2 | hp41 | random search {"num_leaves": 4, "learning_rate": 0.08, "n_estimators": 300, "min_child_sam | v0_prod | 20.646 / 5.015 | 4.800 / 1.236 | +0.41 % [-1.80, +2.94] | +5.26 % | +0.2 / +0.7 | não | 7158 |
| w2 | hp42 | random search {"num_leaves": 15, "learning_rate": 0.08, "n_estimators": 500, "min_child_sa | v0_prod | 20.718 / 5.067 | 5.142 / 1.328 | -0.28 % [-1.43, +1.11] | -1.63 % | -0.2 / -0.4 | não | 7158 |
| w2 | hp43 | random search {"num_leaves": 4, "learning_rate": 0.02, "n_estimators": 200, "min_child_sam | v0_prod | 20.171 / 5.006 | 4.850 / 1.253 | +1.64 % [-1.06, +4.09] | +4.11 % | +2.5 / +0.8 | não | 7158 |
| w2 | hp44 | random search {"num_leaves": 15, "learning_rate": 0.03, "n_estimators": 800, "min_child_sa | v0_prod | 20.838 / 5.079 | 5.032 / 1.293 | -0.69 % [-2.18, +1.19] | +0.80 % | -0.8 / -0.6 | não | 7158 |
| w2 | hp45 | random search {"num_leaves": 4, "learning_rate": 0.02, "n_estimators": 800, "min_child_sam | v0_prod | 20.716 / 4.994 | 4.828 / 1.211 | +0.45 % [-1.94, +3.39] | +5.95 % | -0.2 / +1.1 | não | 7158 |
| w2 | hp46 | random search {"num_leaves": 15, "learning_rate": 0.03, "n_estimators": 200, "min_child_sa | v0_prod | 20.788 / 5.048 | 4.888 / 1.232 | -0.26 % [-1.69, +1.28] | +4.54 % | -0.5 / +0.0 | não | 7158 |
| w2 | hp47 | random search {"num_leaves": 31, "learning_rate": 0.02, "n_estimators": 200, "min_child_sa | v0_prod | 20.371 / 4.986 | 4.796 / 1.209 | +1.35 % [-0.20, +2.86] | +6.33 % | +1.5 / +1.2 | não | 7158 |
| w2b | es_l4_lr0.05 | early stopping (last 28 d), leaves 4, lr 0.05 | v0_prod | 20.074 / 4.935 | 4.729 / 1.204 | +2.59 % [+0.50, +4.96] | +7.18 % | +2.9 / +2.2 | sim | 7158 |
| w2b | es_l4_lr0.1 | early stopping (last 28 d), leaves 4, lr 0.1 | v0_prod | 20.294 / 4.938 | 4.788 / 1.225 | +2.02 % [-0.15, +4.40] | +5.78 % | +1.9 / +2.2 | não | 7158 |
| w2b | es_l7_lr0.05 | early stopping (last 28 d), leaves 7, lr 0.05 | v0_prod | 20.212 / 4.963 | 4.752 / 1.223 | +1.97 % [+0.11, +4.01] | +6.22 % | +2.3 / +1.7 | sim | 7158 |
| w2b | es_l7_lr0.1 | early stopping (last 28 d), leaves 7, lr 0.1 | v0_prod | 20.156 / 5.054 | 4.728 / 1.233 | +1.20 % [-0.52, +2.90] | +6.09 % | +2.5 / -0.1 | não | 7158 |
| w3 | ens5_tuned | tuned config, mean of 5 bagged seeds | es_l4_lr0.05 | 20.247 / 4.927 | 4.743 / 1.203 | -0.35 % [-0.80, +0.15] | -0.09 % | -0.9 / +0.2 | não | 7158 |
| w3 | ens5_default | default LightGBM params, mean of 5 bagged seeds | es_l4_lr0.05 | 20.523 / 5.025 | 5.035 / 1.284 | -2.03 % [-4.19, +0.09] | -6.57 % | -2.2 / -1.8 | não | 7158 |
| w3 | ens3_tuned | tuned config, mean of 3 bagged seeds | es_l4_lr0.05 | 20.212 / 4.920 | 4.742 / 1.204 | -0.19 % [-0.60, +0.25] | -0.11 % | -0.7 / +0.3 | não | 7158 |
| w1 | t_g_ext_raw | raw extra variables (ws10, wd100, wd10, p, RH) x 3 models | es_l4_lr0.05 | 20.378 / 4.944 | 4.774 / 1.208 | -0.85 % [-2.27, +0.51] | -0.64 % | -1.5 / -0.2 | não | 7158 |
| w1 | t_g_dir | sin/cos wind direction 100 m x 3 models | es_l4_lr0.05 | 20.250 / 4.988 | 4.730 / 1.218 | -0.98 % [-2.05, +0.16] | -0.57 % | -0.9 / -1.1 | não | 7158 |
| w1 | t_g_shear | 10-100 m shear exponent x 3 models | es_l4_lr0.05 | 20.163 / 4.987 | 4.727 / 1.213 | -0.75 % [-1.51, -0.01] | -0.34 % | -0.4 / -1.1 | não | 7158 |
| w1 | t_g_veer | veer 10-100 m (sin of direction change) x 3 models | es_l4_lr0.05 | 20.250 / 4.907 | 4.757 / 1.229 | -0.16 % [-0.77, +0.55] | -1.30 % | -0.9 / +0.6 | não | 7158 |
| w1 | t_g_rho | air density from T,p,RH x 3 models | es_l4_lr0.05 | 20.122 / 4.948 | 4.764 / 1.220 | -0.25 % [-1.12, +0.50] | -1.04 % | -0.2 / -0.3 | não | 7158 |
| w1 | t_g_pw | density-scaled capped cube of wind (power proxy) x 3 + mean | es_l4_lr0.05 | 20.359 / 4.936 | 4.784 / 1.206 | -0.72 % [-1.31, -0.10] | -0.65 % | -1.4 / -0.0 | não | 7158 |
| w1 | t_g_v3 | capped cube of wind, no density, x 3 + mean | es_l4_lr0.05 | 20.381 / 4.918 | 4.792 / 1.207 | -0.60 % [-1.12, -0.02] | -0.77 % | -1.5 / +0.3 | não | 7158 |
| w1 | t_g_dis | multi-model wind mean/std/min/max | es_l4_lr0.05 | 20.339 / 4.974 | 4.791 / 1.219 | -1.06 % [-1.67, -0.42] | -1.29 % | -1.3 / -0.8 | não | 7158 |
| w1 | t_g_lag1 | wind 100 m at +-1 h x 3 models | es_l4_lr0.05 | 20.189 / 4.925 | 4.768 / 1.207 | -0.18 % [-0.94, +0.80] | -0.53 % | -0.6 / +0.2 | não | 7158 |
| w1 | t_g_lag3 | wind 100 m at +-1,2,3 h x 3 models | es_l4_lr0.05 | 20.501 / 4.926 | 4.807 / 1.209 | -0.97 % [-2.15, +0.32] | -1.04 % | -2.1 / +0.2 | não | 7158 |
| w1 | t_g_trend | wind slope/curvature/window mean+max x 3 models | es_l4_lr0.05 | 20.256 / 4.980 | 4.805 / 1.214 | -0.91 % [-1.74, -0.11] | -1.20 % | -0.9 / -0.9 | não | 7158 |
| w1 | t_g_d1ws | NWP wind 100 m at the same hour of D-1 (-24 h) x 3 models | es_l4_lr0.05 | 20.159 / 4.942 | 4.769 / 1.212 | -0.29 % [-0.75, +0.07] | -0.76 % | -0.4 / -0.1 | não | 7158 |
| w1 | t_g_nb_raw_gfs | 8 neighbour cells (0.25 deg) wind 100 m, GFS raw | es_l4_lr0.05 | 20.374 / 4.902 | 4.801 / 1.207 | -0.41 % [-1.68, +0.85] | -0.87 % | -1.5 / +0.7 | não | 7158 |
| w1 | t_g_nb_raw | 8 neighbour cells wind 100 m, 3 models raw | es_l4_lr0.05 | 20.595 / 4.962 | 4.803 / 1.218 | -1.57 % [-3.03, -0.08] | -1.36 % | -2.6 / -0.6 | não | 7158 |
| w1 | t_g_nb_agg | 3x3 mean/std/max/min + E-W/N-S gradient, 3 models | es_l4_lr0.05 | 20.530 / 5.020 | 4.759 / 1.234 | -2.00 % [-3.94, -0.21] | -1.56 % | -2.3 / -1.7 | não | 7158 |
| w1 | t_g_cut | ONS cut state (7) + calendar flags (6), lag 1 d | es_l4_lr0.05 | 20.758 / 4.935 | 4.853 / 1.211 | -1.71 % [-3.72, -0.24] | -1.61 % | -3.4 / -0.0 | não | 7158 |
| w1 | t_g_cut_state | ONS cut state only (7), lag 1 d | es_l4_lr0.05 | 20.644 / 4.935 | 4.827 / 1.211 | -1.43 % [-3.40, +0.09] | -1.32 % | -2.8 / -0.0 | não | 7158 |
| w1 | t_g_cut_cal | calendar flags only (6) | es_l4_lr0.05 | 20.130 / 4.935 | 4.745 / 1.205 | -0.15 % [-0.44, +0.03] | -0.19 % | -0.3 / -0.0 | não | 7158 |
| w4_bias | bias_hour_k3_b0.5 | recent q50 error of the hour, mean of last 3 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.696 / 4.829 | 4.774 / 1.205 | +2.02 % [-2.88, +7.93] | -0.52 % | +1.9 / +2.2 | não |  |
| w4_bias | bias_hour_k3_b1.0 | recent q50 error of the hour, mean of last 3 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 21.627 / 5.329 | 5.362 / 1.359 | -7.86 % [-15.34, +1.60] | -13.12 % | -7.7 / -8.0 | não |  |
| w4_bias | bias_hour_k7_b0.5 | recent q50 error of the hour, mean of last 7 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.208 / 4.698 | 4.612 / 1.164 | +4.56 % [+0.75, +8.88] | +2.91 % | +4.3 / +4.8 | sim |  |
| w4_bias | bias_hour_k7_b1.0 | recent q50 error of the hour, mean of last 7 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.877 / 4.867 | 4.860 / 1.228 | +1.18 % [-4.35, +7.61] | -2.38 % | +1.0 / +1.4 | não |  |
| w4_bias | bias_hour_k14_b0.5 | recent q50 error of the hour, mean of last 14 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.113 / 4.712 | 4.563 / 1.160 | +4.66 % [+1.05, +8.36] | +3.59 % | +4.8 / +4.5 | sim |  |
| w4_bias | bias_hour_k14_b1.0 | recent q50 error of the hour, mean of last 14 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.298 / 4.778 | 4.678 / 1.194 | +3.52 % [-2.27, +9.39] | +0.95 % | +3.9 / +3.2 | não |  |
| w4_bias | bias_day_k3_b0.5 | recent q50 error of the day, mean of last 3 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.625 / 4.874 | 4.733 / 1.207 | +1.73 % [-0.57, +4.67] | -0.17 % | +2.2 / +1.2 | não |  |
| w4_bias | bias_day_k3_b1.0 | recent q50 error of the day, mean of last 3 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 20.057 / 5.063 | 5.014 / 1.292 | -1.26 % [-5.35, +3.29] | -6.66 % | +0.1 / -2.6 | não |  |
| w4_bias | bias_day_k7_b0.5 | recent q50 error of the day, mean of last 7 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.463 / 4.817 | 4.661 / 1.183 | +2.72 % [+0.71, +5.00] | +1.60 % | +3.0 / +2.4 | sim |  |
| w4_bias | bias_day_k7_b1.0 | recent q50 error of the day, mean of last 7 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.496 / 4.872 | 4.796 / 1.221 | +2.08 % [-1.01, +5.44] | -1.41 % | +2.9 / +1.3 | não |  |
| w4_bias | bias_day_k14_b0.5 | recent q50 error of the day, mean of last 14 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.455 / 4.823 | 4.640 / 1.181 | +2.68 % [+0.59, +4.70] | +1.91 % | +3.1 / +2.3 | sim |  |
| w4_bias | bias_day_k14_b1.0 | recent q50 error of the day, mean of last 14 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.368 / 4.842 | 4.719 / 1.207 | +2.70 % [-0.71, +5.94] | -0.02 % | +3.5 / +1.9 | não |  |
| w4_bias | bias_hour_k3_b0.35 | recent q50 error of the hour, mean of last 3 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.547 / 4.791 | 4.691 / 1.185 | +2.76 % [-0.89, +7.11] | +1.19 % | +2.6 / +2.9 | não |  |
| w4_bias | bias_hour_k3_b0.5 | recent q50 error of the hour, mean of last 3 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.696 / 4.829 | 4.774 / 1.205 | +2.02 % [-2.88, +7.93] | -0.52 % | +1.9 / +2.2 | não |  |
| w4_bias | bias_hour_k3_b0.7 | recent q50 error of the hour, mean of last 3 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 20.232 / 4.966 | 4.955 / 1.253 | -0.71 % [-6.95, +6.70] | -4.42 % | -0.8 / -0.6 | não |  |
| w4_bias | bias_hour_k3_b1.0 | recent q50 error of the hour, mean of last 3 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 21.627 / 5.329 | 5.362 / 1.359 | -7.86 % [-15.34, +1.60] | -13.12 % | -7.7 / -8.0 | não |  |
| w4_bias | bias_hour_k7_b0.35 | recent q50 error of the hour, mean of last 7 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.306 / 4.725 | 4.604 / 1.162 | +4.03 % [+1.15, +7.30] | +3.06 % | +3.8 / +4.2 | sim |  |
| w4_bias | bias_hour_k7_b0.5 | recent q50 error of the hour, mean of last 7 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.208 / 4.698 | 4.612 / 1.164 | +4.56 % [+0.75, +8.88] | +2.91 % | +4.3 / +4.8 | sim |  |
| w4_bias | bias_hour_k7_b0.7 | recent q50 error of the hour, mean of last 7 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.297 / 4.719 | 4.672 / 1.179 | +4.12 % [-0.61, +9.51] | +1.63 % | +3.9 / +4.4 | não |  |
| w4_bias | bias_hour_k7_b1.0 | recent q50 error of the hour, mean of last 7 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.877 / 4.867 | 4.860 / 1.228 | +1.18 % [-4.35, +7.61] | -2.38 % | +1.0 / +1.4 | não |  |
| w4_bias | bias_hour_k14_b0.35 | recent q50 error of the hour, mean of last 14 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.281 / 4.748 | 4.579 / 1.163 | +3.87 % [+1.20, +6.65] | +3.30 % | +4.0 / +3.8 | sim |  |
| w4_bias | bias_hour_k14_b0.5 | recent q50 error of the hour, mean of last 14 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.113 / 4.712 | 4.563 / 1.160 | +4.66 % [+1.05, +8.36] | +3.59 % | +4.8 / +4.5 | sim |  |
| w4_bias | bias_hour_k14_b0.7 | recent q50 error of the hour, mean of last 14 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.054 / 4.705 | 4.581 / 1.167 | +4.87 % [+0.31, +9.45] | +3.13 % | +5.1 / +4.6 | sim |  |
| w4_bias | bias_hour_k14_b1.0 | recent q50 error of the hour, mean of last 14 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.298 / 4.778 | 4.678 / 1.194 | +3.52 % [-2.27, +9.39] | +0.95 % | +3.9 / +3.2 | não |  |
| w4_bias | bias_hour_k21_b0.35 | recent q50 error of the hour, mean of last 21 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.343 / 4.769 | 4.587 / 1.164 | +3.50 % [+1.09, +5.77] | +3.17 % | +3.6 / +3.4 | sim |  |
| w4_bias | bias_hour_k21_b0.5 | recent q50 error of the hour, mean of last 21 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.179 / 4.734 | 4.566 / 1.159 | +4.27 % [+0.84, +7.40] | +3.59 % | +4.5 / +4.1 | sim |  |
| w4_bias | bias_hour_k21_b0.7 | recent q50 error of the hour, mean of last 21 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.099 / 4.719 | 4.572 / 1.162 | +4.61 % [-0.04, +8.72] | +3.39 % | +4.9 / +4.4 | não |  |
| w4_bias | bias_hour_k21_b1.0 | recent q50 error of the hour, mean of last 21 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.241 / 4.761 | 4.643 / 1.183 | +3.83 % [-2.31, +9.58] | +1.77 % | +4.2 / +3.5 | não |  |
| w4_bias | bias_hour_k30_b0.35 | recent q50 error of the hour, mean of last 30 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.433 / 4.796 | 4.600 / 1.168 | +3.01 % [+0.71, +4.98] | +2.88 % | +3.2 / +2.8 | sim |  |
| w4_bias | bias_hour_k30_b0.5 | recent q50 error of the hour, mean of last 30 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.287 / 4.767 | 4.578 / 1.163 | +3.66 % [+0.43, +6.50] | +3.30 % | +3.9 / +3.4 | sim |  |
| w4_bias | bias_hour_k30_b0.7 | recent q50 error of the hour, mean of last 30 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.214 / 4.753 | 4.580 / 1.164 | +3.98 % [-0.55, +7.94] | +3.24 % | +4.3 / +3.7 | não |  |
| w4_bias | bias_hour_k30_b1.0 | recent q50 error of the hour, mean of last 30 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.334 / 4.784 | 4.639 / 1.181 | +3.37 % [-2.95, +8.65] | +1.90 % | +3.7 / +3.0 | não |  |
| w4_bias | bias_day_k3_b0.35 | recent q50 error of the day, mean of last 3 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.665 / 4.865 | 4.699 / 1.197 | +1.73 % [+0.03, +3.88] | +0.63 % | +2.0 / +1.4 | sim |  |
| w4_bias | bias_day_k3_b0.5 | recent q50 error of the day, mean of last 3 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.625 / 4.874 | 4.733 / 1.207 | +1.73 % [-0.57, +4.67] | -0.17 % | +2.2 / +1.2 | não |  |
| w4_bias | bias_day_k3_b0.7 | recent q50 error of the day, mean of last 3 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.696 / 4.922 | 4.818 / 1.233 | +1.07 % [-1.91, +4.81] | -2.15 % | +1.9 / +0.3 | não |  |
| w4_bias | bias_day_k3_b1.0 | recent q50 error of the day, mean of last 3 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 20.057 / 5.063 | 5.014 / 1.292 | -1.26 % [-5.35, +3.29] | -6.66 % | +0.1 / -2.6 | não |  |
| w4_bias | bias_day_k7_b0.35 | recent q50 error of the day, mean of last 7 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.576 / 4.834 | 4.658 / 1.182 | +2.26 % [+0.74, +3.94] | +1.66 % | +2.5 / +2.0 | sim |  |
| w4_bias | bias_day_k7_b0.5 | recent q50 error of the day, mean of last 7 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.463 / 4.817 | 4.661 / 1.183 | +2.72 % [+0.71, +5.00] | +1.60 % | +3.0 / +2.4 | sim |  |
| w4_bias | bias_day_k7_b0.7 | recent q50 error of the day, mean of last 7 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.402 / 4.819 | 4.693 / 1.192 | +2.85 % [+0.34, +5.69] | +0.90 % | +3.3 / +2.4 | sim |  |
| w4_bias | bias_day_k7_b1.0 | recent q50 error of the day, mean of last 7 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.496 / 4.872 | 4.796 / 1.221 | +2.08 % [-1.01, +5.44] | -1.41 % | +2.9 / +1.3 | não |  |
| w4_bias | bias_day_k14_b0.35 | recent q50 error of the day, mean of last 14 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.583 / 4.842 | 4.648 / 1.182 | +2.16 % [+0.61, +3.64] | +1.78 % | +2.4 / +1.9 | sim |  |
| w4_bias | bias_day_k14_b0.5 | recent q50 error of the day, mean of last 14 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.455 / 4.823 | 4.640 / 1.181 | +2.68 % [+0.59, +4.70] | +1.91 % | +3.1 / +2.3 | sim |  |
| w4_bias | bias_day_k14_b0.7 | recent q50 error of the day, mean of last 14 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.360 / 4.815 | 4.653 / 1.186 | +2.99 % [+0.34, +5.66] | +1.56 % | +3.6 / +2.4 | sim |  |
| w4_bias | bias_day_k14_b1.0 | recent q50 error of the day, mean of last 14 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.368 / 4.842 | 4.719 / 1.207 | +2.70 % [-0.71, +5.94] | -0.02 % | +3.5 / +1.9 | não |  |
| w4_bias | bias_day_k21_b0.35 | recent q50 error of the day, mean of last 21 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.641 / 4.851 | 4.661 / 1.184 | +1.93 % [+0.57, +3.14] | +1.58 % | +2.2 / +1.7 | sim |  |
| w4_bias | bias_day_k21_b0.5 | recent q50 error of the day, mean of last 21 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.532 / 4.833 | 4.656 / 1.182 | +2.39 % [+0.47, +4.08] | +1.69 % | +2.7 / +2.1 | sim |  |
| w4_bias | bias_day_k21_b0.7 | recent q50 error of the day, mean of last 21 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.456 / 4.823 | 4.669 / 1.186 | +2.67 % [+0.13, +5.01] | +1.38 % | +3.1 / +2.3 | sim |  |
| w4_bias | bias_day_k21_b1.0 | recent q50 error of the day, mean of last 21 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.475 / 4.840 | 4.731 / 1.204 | +2.45 % [-1.06, +5.62] | +0.01 % | +3.0 / +1.9 | não |  |
| w4_bias | bias_day_k30_b0.35 | recent q50 error of the day, mean of last 30 days, x0.35, on es_l4_lr0.05 | es_l4_lr0.05 | 19.717 / 4.864 | 4.676 / 1.187 | +1.61 % [+0.25, +2.74] | +1.29 % | +1.8 / +1.4 | sim |  |
| w4_bias | bias_day_k30_b0.5 | recent q50 error of the day, mean of last 30 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 19.631 / 4.848 | 4.674 / 1.186 | +1.98 % [+0.05, +3.61] | +1.36 % | +2.2 / +1.8 | sim |  |
| w4_bias | bias_day_k30_b0.7 | recent q50 error of the day, mean of last 30 days, x0.7, on es_l4_lr0.05 | es_l4_lr0.05 | 19.580 / 4.840 | 4.688 / 1.189 | +2.19 % [-0.66, +4.44] | +1.05 % | +2.5 / +1.9 | não |  |
| w4_bias | bias_day_k30_b1.0 | recent q50 error of the day, mean of last 30 days, x1.0, on es_l4_lr0.05 | es_l4_lr0.05 | 19.623 / 4.856 | 4.748 / 1.205 | +1.92 % [-2.26, +5.04] | -0.22 % | +2.2 / +1.6 | não |  |
| w3b | lin_w0.15 | (1-0.15) tuned LightGBM + 0.15 L1 linear quantile regression | es_l4_lr0.05 | 19.981 / 4.914 | 4.713 / 1.189 | +0.44 % [-0.18, +1.16] | +0.81 % | +0.5 / +0.4 | não | 7158 |
| w3b | lin_w0.3 | (1-0.3) tuned LightGBM + 0.3 L1 linear quantile regression | es_l4_lr0.05 | 19.980 / 4.912 | 4.717 / 1.183 | +0.47 % [-0.65, +1.77] | +1.03 % | +0.5 / +0.5 | não | 7158 |
| w3b | lin_w0.5 | (1-0.5) tuned LightGBM + 0.5 L1 linear quantile regression | es_l4_lr0.05 | 20.123 / 4.938 | 4.758 / 1.186 | -0.15 % [-1.73, +1.81] | +0.44 % | -0.2 / -0.1 | não | 7158 |
| w3b | lin_w1.0 | (1-1.0) tuned LightGBM + 1.0 L1 linear quantile regression | es_l4_lr0.05 | 21.168 / 5.142 | 5.048 / 1.246 | -4.83 % [-7.66, -1.48] | -5.12 % | -5.5 / -4.2 | não | 7158 |
| w4_bias | v0_prod__bias_hour_k14_b0.5 | recent q50 error of the hour, mean of last 14 days, x0.5, on v0_prod | v0_prod | 19.864 / 4.863 | 4.913 / 1.239 | +3.80 % [+0.37, +7.59] | +4.04 % | +3.9 / +3.7 | sim |  |
| w4_bias | plc30_bias_hour_k14_b0.5 | recent q50 error of the hour, mean of last 14 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 20.276 / 4.953 | 4.784 / 1.204 | -0.69 % [-4.19, +1.85] | -0.57 % | -1.0 / -0.4 | não |  |
| w4_bias | plc90_bias_hour_k14_b0.5 | recent q50 error of the hour, mean of last 14 days, x0.5, on es_l4_lr0.05 | es_l4_lr0.05 | 21.052 / 5.095 | 4.973 / 1.252 | -4.06 % [-6.85, -2.05] | -4.56 % | -4.9 / -3.2 | não |  |
| w6_selected | SELECTED | tuned LightGBM (4 leaves, early stopping) + same-hour 14-day bias correction x0.5 vs produ | v0_prod | 19.113 / 4.712 | 4.563 / 1.160 | +7.12 % [+4.04, +10.21] | +10.51 % | +7.6 / +6.7 | sim |  |

## Item 5: 11 quantis (q05..q95), CRPS e cruzamento

| modelo | usina | CRPS q05-q95 (MW) | RMSE | pinball3 | linhas com cruzamento antes de ordenar |
|---|---|---|---|---|---|
| q11_default | cacimbas | 10.953 | 20.572 | 5.036 | 5936 de 6552 |
| q11_default | malhadinha | 2.751 | 5.013 | 1.290 | 6164 de 6552 |
| q11_tuned | cacimbas | 10.524 | 20.058 | 4.726 | 1721 de 6552 |
| q11_tuned | malhadinha | 2.628 | 4.929 | 1.201 | 2584 de 6552 |
