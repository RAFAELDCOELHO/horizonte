# Prospective D+1 scoreboard (locked forecasts vs realized ONS)

44 issues on file, ONS published through 2026-11-26 23:00:00-03:00.
Skill = 1 − RMSE(q50)/RMSE(persistence, same hour D-1). CRPS over the
published q10/q50/q90 (τ ∈ [0.1, 0.9]) as a fraction of capacity, using the
mesma normalização do backtest (referência fixa do NE: SOL 8000 MW, EOL 30000 MW).
Solar coverage and median count daytime hours only.
mediana (P y ≤ q50): share of hours with y <= the published q50 (ideal 0.5),
shown only from the same issue-day count.
A first honest number needs ≥ 30 scored issue days.

eol: served by another recipe from the issue of 2026-11-04 on (retroactive proof); scored days per recipe: production 21, ne_points 20, production_fallback 1. The row pools them.
```
                                      eol                  sol
n_issues                               41                   41
n_hours                               984                  984
first_issue           2026-10-13 00:00:00  2026-10-13 00:00:00
last_issue            2026-11-24 00:00:00  2026-11-24 00:00:00
skill_vs_persistence               0.5705               0.4459
mae_mw                          1653.2766             542.6359
crps                               0.0317               0.0395
crpss_vs_persistence               0.7382               0.5975
coverage_q10_q90                   0.7602               0.7523
width                              0.1437                0.358
enough_issues                        True                 True
mediana (P y ≤ q50)                0.5742               0.5816
```

Scored issues served by the last-resort climatology: 2026-10-25 eol; 2026-11-08 eol; 2026-10-25 sol; 2026-11-08 sol.
Without those issues (the model alone; descriptive, not the record):
```
                                      eol                  sol
n_issues                               40                   40
n_hours                               960                  960
first_issue           2026-10-13 00:00:00  2026-10-13 00:00:00
last_issue            2026-11-24 00:00:00  2026-11-24 00:00:00
skill_vs_persistence                0.656               0.4558
mae_mw                          1483.9937              534.973
crps                               0.0283                0.039
crpss_vs_persistence               0.7608               0.6034
coverage_q10_q90                   0.7708               0.7596
width                              0.1404               0.3563
enough_issues                        True                 True
mediana (P y ≤ q50)                0.5656               0.5904
```
