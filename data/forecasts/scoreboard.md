# Prospective D+1 scoreboard (locked forecasts vs realized ONS)

51 issues on file, ONS published through 2026-12-04 23:00:00-03:00.
Skill = 1 − RMSE(q50)/RMSE(persistence, same hour D-1). CRPS over the
published q10/q50/q90 (τ ∈ [0.1, 0.9]) as a fraction of capacity, using the
mesma normalização do backtest (referência fixa do NE: SOL 8000 MW, EOL 30000 MW).
Solar coverage and median count daytime hours only.
mediana (P y ≤ q50): share of hours with y <= the published q50 (ideal 0.5),
shown only from the same issue-day count.
A first honest number needs ≥ 30 scored issue days.

eol: served by another recipe from the issue of 2026-11-04 on (retroactive proof); scored days per recipe: production 21, ne_points 27, production_fallback 1. The row pools them.
```
                                      eol                  sol
n_issues                               48                   48
n_hours                              1152                 1152
first_issue           2026-10-13 00:00:00  2026-10-13 00:00:00
last_issue            2026-12-03 00:00:00  2026-12-03 00:00:00
skill_vs_persistence               0.5636               0.4653
mae_mw                          1624.5991             525.3823
crps                               0.0311               0.0384
crpss_vs_persistence               0.7282               0.6136
coverage_q10_q90                   0.7613               0.7628
width                              0.1427               0.3647
enough_issues                        True                 True
mediana (P y ≤ q50)                0.5868               0.5962
```

Scored issues served by the last-resort climatology: 2026-10-25 eol; 2026-11-08 eol; 2026-10-25 sol; 2026-11-08 sol.
Without those issues (the model alone; descriptive, not the record):
```
                                      eol                  sol
n_issues                               47                   47
n_hours                              1128                 1128
first_issue           2026-10-13 00:00:00  2026-10-13 00:00:00
last_issue            2026-12-03 00:00:00  2026-12-03 00:00:00
skill_vs_persistence               0.6408               0.4741
mae_mw                          1479.9183             518.4935
crps                               0.0281               0.0379
crpss_vs_persistence               0.7482               0.6188
coverage_q10_q90                   0.7704               0.7692
width                              0.1398               0.3635
enough_issues                        True                 True
mediana (P y ≤ q50)                0.5798               0.6039
```
