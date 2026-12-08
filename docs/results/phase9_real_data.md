> Legado da fase de pesquisa; não descreve o serviço atual.
>
> Scope: 2019–2024 results with NASA POWER weather taken at the forecast
> origin hour (a reanalysis-quality hindcast, not a forecast; only the ONI
> features are lagged). The operational service uses NWP and is evaluated in
> `docs/results/operational_d1.md`. The test period of the point ablation and
> of the conformal study is the single year 2024.

# Phase 9 — real-data walk-forward skill scores (feature ablation)

Expanding-window walk-forward backtest on the real ONS + NASA POWER
backfill (2019–2024; test period = 2024). Values are **skill score
vs persistence** per horizon (higher is better; persistence is 0 by
definition; negative = worse than persistence). ERA5 analysis-only fields
are excluded throughout (leakage gate).

The LightGBM rows share one learner and differ only in features, so
each row isolates what a feature family buys:

- `lgbm_weather` — site-matched NASA POWER weather + calendar only. A static
  weather→power regression with no memory of recent output; it cannot see
  the current generation persistence trivially uses, so it loses at short
  horizons. This is *why* the first cut scored below persistence.
- `lgbm_ar` — adds autoregressive target lags (1h, 2h, 3h, 6h, 12h, 24h, 48h, 168h),
  each strictly in the past (leakage-gated). Recovers short-horizon skill.
- `lgbm_ar_enso` — adds the ENSO/ONI teleconnection lags (3–6 months); the
  incremental contribution shows mainly at the longer horizons.
- `lgbm_ar_enso_wide` — same AR+ENSO features but over **all five** NE sites
  (Option-1 ablation), not just the tech-matched three. Tests whether the
  extra spatial structure helps or just adds noise.

```
=== ne_sol — NE Solar Generation ===
model             h1     h6     h12    h24    h48    h72    
persistence       0.00   0.00   0.00   0.00   0.00   0.00   
climatology       -1.12  0.43   0.56   -1.33  -1.00  -0.94  
lgbm_weather      -1.15  0.43   0.55   -1.40  -1.06  -0.99  
lgbm_ar           0.44   0.71   0.82   0.09   0.12   0.13   
lgbm_ar_enso      0.41   0.63   0.82   0.07   0.03   -0.00  
lgbm_ar_enso_wide 0.40   0.63   0.82   0.06   0.00   -0.01  
  sites: juazeiro, petrolina, caetite
  range: 2019-01-01 00:00:00-03:00 .. 2024-12-31 20:00:00-03:00
  n_hours: 52605 of 52605 hourly steps (0.0% dropped by inner join)

=== ne_eol — NE Wind Generation ===
model             h1     h6     h12    h24    h48    h72    
persistence       0.00   0.00   0.00   0.00   0.00   0.00   
climatology       -4.93  -0.34  -0.01  -1.06  -0.55  -0.37  
lgbm_weather      -4.64  -0.29  0.03   -1.07  -0.62  -0.45  
lgbm_ar           -0.13  0.49   0.57   0.02   0.06   0.11   
lgbm_ar_enso      -0.18  0.43   0.55   -0.04  -0.02  -0.00  
lgbm_ar_enso_wide -0.19  0.42   0.55   -0.06  -0.01  0.00   
  sites: fortaleza, mossoro, caetite
  range: 2019-01-01 00:00:00-03:00 .. 2024-12-31 20:00:00-03:00
  n_hours: 52605 of 52605 hourly steps (0.0% dropped by inner join)
```

## Table 2 — ENSO regime split

`lgbm_ar_enso` only, skill vs persistence per ENSO regime (h1 dropped —
autoregressive lags dominate one-hour-ahead, so ENSO is irrelevant there).
Regimes are assigned by the ONI of each forecast target's month: La Niña
(ONI <= -0.5), neutral (-0.5 < ONI < +0.5), El Niño (ONI >= +0.5). The
walk-forward trains on 2019 and tests 2020–2024, spanning the 2020–2022 La
Niña and the 2023–2024 El Niño, so all three regimes are populated.

```
=== Table 2 — ENSO Regime Split (lgbm_ar_enso, ne_eol) ===
regime        h6     h12    h24    h48    h72    
la_nina       0.31   0.35   -0.06  -0.01  -0.00  
neutral       0.46   0.55   0.01   0.03   0.05   
el_nino       0.39   0.44   -0.08  0.05   0.09   
  test target-hours per regime (>= 2020): la_nina=18984h, neutral=13893h, el_nino=10968h

=== Table 2 — ENSO Regime Split (lgbm_ar_enso, ne_sol) ===
regime        h6     h12    h24    h48    h72    
la_nina       0.76   0.87   -0.02  -0.01  -0.01  
neutral       0.70   0.82   0.09   0.11   0.09   
el_nino       0.75   0.84   0.10   0.18   0.19   
  test target-hours per regime (>= 2020): la_nina=18984h, neutral=13893h, el_nino=10968h
```

## Table 3 — probabilistic scores (CRPS, coverage, interval width)

Distributional skill over the 2020–2024 walk-forward (quarterly refit),
h1 dropped. `CRPS` is lower-is-better (a point forecast's CRPS equals its
MAE); `cover` is the empirical coverage of the central 10/90 interval
(calibrated ≈ 0.80); `width` is that interval's mean width (sharpness,
lower is better at equal coverage). The point model `lgbm_ar_enso` emits no
interval, so its coverage/width are `—`.

**CRPS scales differ across rows.** `quantile_lgbm` is scored by
`crps_quantile` with τ = 0.1/0.5/0.9, which integrates the pinball loss over
the central 80 % (τ ∈ [0.1, 0.9]) only (“CRPS central 80 %”). `climatology` is
the full CRPS of its empirical sample, and `lgbm_ar_enso` is the MAE (the full
CRPS of a point forecast). The central-80 % value is lower than the full CRPS
of the same forecast: about 20 % lower for a point forecast (0.8 × MAE) and
about 18 % lower for a Gaussian predictive distribution scored at the
three levels 0.1/0.5/0.9 (7 % on a dense grid of levels). The CRPS rows of
`quantile_lgbm` are therefore not directly comparable with the other two.
Table 4b inherits the same mismatch (central-80 % model over full-CRPS
climatology), so its absolute skill values are inflated.

```
=== Table 3 — Probabilistic (ne_sol) ===
metric model          h6     h12    h24    h48    h72    
CRPS   climatology    0.056  0.056  0.056  0.056  0.056  
CRPS   lgbm_ar_enso   0.043  0.026  0.026  0.031  0.033  
CRPS   quantile_lgbm  0.048  0.024  0.025  0.028  0.029  
cover  climatology    0.374  0.374  0.373  0.371  0.369  
cover  lgbm_ar_enso   —      —      —      —      —      
cover  quantile_lgbm  0.521  0.609  0.563  0.565  0.570  
width  climatology    0.066  0.066  0.065  0.065  0.065  
width  lgbm_ar_enso   —      —      —      —      —      
width  quantile_lgbm  0.046  0.036  0.036  0.036  0.038  

=== Table 3 — Probabilistic (ne_eol) ===
metric model          h6     h12    h24    h48    h72    
CRPS   climatology    0.076  0.076  0.076  0.076  0.076  
CRPS   lgbm_ar_enso   0.044  0.050  0.059  0.076  0.082  
CRPS   quantile_lgbm  0.033  0.034  0.037  0.048  0.052  
cover  climatology    0.479  0.479  0.478  0.477  0.477  
cover  lgbm_ar_enso   —      —      —      —      —      
cover  quantile_lgbm  0.506  0.514  0.526  0.514  0.500  
width  climatology    0.174  0.174  0.174  0.174  0.173  
width  lgbm_ar_enso   —      —      —      —      —      
width  quantile_lgbm  0.087  0.098  0.117  0.155  0.165  
```

## Table 4 — probabilistic ENSO regime split

`quantile_lgbm` CRPS per ENSO regime (same regimes and walk-forward as
Table 2). The question: does the predictive distribution sharpen more in
El Niño than La Niña — i.e. does the ENSO signal help probabilistically?

```
=== Table 4 — ENSO Regime Split · CRPS (quantile_lgbm, ne_sol) ===
regime        h6     h12    h24    h48    h72    
la_nina       0.0264 0.0156 0.0162 0.0187 0.0194 
neutral       0.0567 0.0287 0.0296 0.0320 0.0328 
el_nino       0.0726 0.0325 0.0338 0.0378 0.0417 

=== Table 4 — ENSO Regime Split · CRPS (quantile_lgbm, ne_eol) ===
regime        h6     h12    h24    h48    h72    
la_nina       0.0256 0.0281 0.0316 0.0401 0.0427 
neutral       0.0388 0.0388 0.0420 0.0542 0.0574 
el_nino       0.0369 0.0382 0.0416 0.0551 0.0616 
```

## Table 4b — probabilistic ENSO regime split, CRPS *skill*

The raw Table 4 CRPS conflates model skill with regime difficulty (a noisier
regime has higher CRPS for everyone). Table 4b normalizes it into a skill
score `1 - CRPS_model / CRPS_climatology`, where the climatology baseline is
scored on the **same** per-regime targets (both models train on the full
window). Positive = the quantile model beats the regime's climatology; higher
in El Niño than La Niña would mean the ENSO features earn their keep in the
anomalous regime.

```
=== Table 4b — ENSO Regime Split · CRPS skill vs climatology (quantile_lgbm, ne_sol) ===
regime        h6     h12    h24    h48    h72    
la_nina       0.307  0.592  0.577  0.511  0.496  
neutral       0.136  0.563  0.549  0.514  0.502  
el_nino       0.023  0.564  0.546  0.495  0.444  

=== Table 4b — ENSO Regime Split · CRPS skill vs climatology (quantile_lgbm, ne_eol) ===
regime        h6     h12    h24    h48    h72    
la_nina       0.579  0.538  0.480  0.341  0.299  
neutral       0.574  0.574  0.539  0.405  0.371  
el_nino       0.551  0.536  0.495  0.332  0.253  
```

## Table 5 — conformal calibration coverage

The raw 10/90 quantile interval under-covers badly (target 0.80). EnbPI
conformal (Xu & Xie 2021) re-widens it from residuals on a **temporally
held-out** calibration block: train < 2023, calibrate on 2023, test 2024
(single split, not walk-forward — a random split would leak future information
and void the guarantee). `conformal static` freezes the interval at the 2023
residual scale; `conformal online` updates the residual window as 2024 unfolds,
tracking the year-over-year drift (capacity growth + ENSO regime shift) that
leaves the static band still under-covering. Online lands at 0.776–0.781
(solar) and 0.729–0.752 (wind), close to but below the 0.80 target. The raw
0.20–0.45 (solar) and 0.24–0.29 (wind) coverage comes from the 2024 test year
only.

```
=== Table 5 — Coverage (ne_sol; train<2023, cal 2023, test 2024; target 0.80) ===
interval          h6     h12    h24    h48    h72    
raw 10/90         0.203  0.448  0.385  0.412  0.359  
conformal static  0.671  0.679  0.670  0.672  0.692  
conformal online  0.776  0.781  0.779  0.776  0.781  

=== Table 5 — Coverage (ne_eol; train<2023, cal 2023, test 2024; target 0.80) ===
interval          h6     h12    h24    h48    h72    
raw 10/90         0.267  0.275  0.276  0.285  0.244  
conformal static  0.615  0.646  0.666  0.658  0.645  
conformal online  0.729  0.734  0.744  0.752  0.747  
```

## ENSO context (2024 test period)

La Niña transitioned to El Niño in mid-2023, so the test year opens in
El Niño conditions and relaxes toward neutral — material for interpreting
the ENSO-lag features.

```
2024-01: +1.92 (El Niño)
2024-02: +1.62 (El Niño)
2024-03: +1.26 (El Niño)
2024-04: +0.82 (El Niño)
2024-05: +0.49 (neutral)
2024-06: +0.22 (neutral)
2024-07: +0.08 (neutral)
2024-08: -0.07 (neutral)
2024-09: -0.17 (neutral)
2024-10: -0.21 (neutral)
2024-11: -0.30 (neutral)
2024-12: -0.42 (neutral)
```
