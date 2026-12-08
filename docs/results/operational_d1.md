# Operational D+1 forecast — walk-forward results

Generated 2026-10-14 by `scripts/operational_d1.py`.
Issue D 13:00 BRT; target D+1 00:00–23:00 hourly; observations ≤ D-1 23:00.
Monthly refit, expanding window; scored on issue days ≥ 2025-01-01.
(a) trains from 2019; (b) adds GFS previous-runs NWP and trains from
2024-03 (archive start of wind_speed_100m).
Skill = 1 − RMSE/RMSE(operational persistence = same hour D-1, age 48 h);
95% CI from a day-block bootstrap (1000 draws).
CRPS in units of the ANEEL reference capacity (SOL 8000 MW, EOL 30000 MW,
same normalization as the paper), integrated over τ ∈ [0.1, 0.9] exactly
like the paper's quantile CRPS; point baselines are scored by the same
function (= 0.8 × MAE), so CRPSS is like-for-like.
Coverage = central q10–q90 interval after online conformal calibration
(`mondrian_median_aci`: Mondrian per target hour, median residuals, finite-
sample ranks, ACI γ=0.005; 60 scores/hour, updated only with targets
already observed — see the calibration study below); solar coverage
counts daytime hours only (clear-sky GHI > 0). Solar production uses
`mondrian_median_aci_sunrise`: same, with scores at 05–06 h divided by
the model's own q10–q90 spread, so the sunrise ramp (Aug–Nov) is covered.

## ne_sol

646 issue days, 15414 target hours (2025-01-02 00:00:00-03:00 .. 2026-10-12 23:00:00-03:00).

| model | skill vs persist. (95% CI) | CRPS | CRPSS | cover raw | cover conformal | width |
|---|---|---|---|---|---|---|
| persistence | 0.000 | 0.0599 | 0.000 | — | — | — |
| climatology | -0.042 | 0.0623 | -0.039 | — | — | — |
| smart_persistence | -0.229 | 0.0775 | -0.294 | — | — | — |
| model_a | 0.265 (0.234, 0.296) | 0.0326 | 0.456 | 0.760 | 0.795 | 0.3358 |
| model_b | 0.433 (0.402, 0.461) | 0.0263 | 0.561 | 0.739 | 0.800 | 0.2805 |
| model_b_gfs | 0.419 (0.388, 0.447) | 0.0268 | 0.552 | 0.737 | 0.799 | 0.2913 |

## ne_eol

646 issue days, 15414 target hours (2025-01-02 00:00:00-03:00 .. 2026-10-12 23:00:00-03:00).

| model | skill vs persist. (95% CI) | CRPS | CRPSS | cover raw | cover conformal | width |
|---|---|---|---|---|---|---|
| persistence | 0.000 | 0.0672 | 0.000 | — | — | — |
| climatology | -0.149 | 0.0828 | -0.232 | — | — | — |
| model_a | 0.144 (0.106, 0.180) | 0.0439 | 0.346 | 0.715 | 0.796 | 0.2211 |
| model_b | 0.384 (0.354, 0.414) | 0.0321 | 0.523 | 0.613 | 0.803 | 0.1677 |
| model_b_gfs | 0.317 (0.284, 0.347) | 0.0354 | 0.474 | 0.617 | 0.800 | 0.1854 |

## Delivery table — paper h6 vs operational D+1

| source | metric | paper h6 (old ref.) | (a) no NWP | (b) + NWP |
|---|---|---|---|---|
| ne_sol | skill vs persistence | 0.63 | 0.265 | 0.433 |
| ne_sol | CRPS | 0.048 | 0.0326 | 0.0263 |
| ne_sol | coverage q10–q90 (conformal) | 0.776 | 0.795 | 0.800 |
| ne_eol | skill vs persistence | 0.43 | 0.144 | 0.384 |
| ne_eol | CRPS | 0.033 | 0.0439 | 0.0321 |
| ne_eol | coverage q10–q90 (conformal) | 0.729 | 0.796 | 0.803 |

## Interval calibration study — model (b), q10–q90 target 0.80 ± 0.02

All calibrators issue day by day and only see scores of targets observed
by D-1 23:00 (`models.d1.conformalize`); window = 60 scores per group.
Width in units of the ANEEL reference capacity; solar = daytime hours.
Horizon is 25 + target hour (cutoff D-1 23:00 → D+1 HH), so slicing by
horizon is the same as slicing by hour; the NWP version (day1 00–08 h,
day2 09–23 h) is also a function of the hour.

### Where the original calibrator under-covers

- ne_sol by hour (= horizon 25+h): 5:0.66 6:0.76 7:0.77 8:0.77 9:0.76 10:0.77 11:0.77 12:0.74 13:0.74 14:0.74 15:0.78 16:0.78 17:0.71
- ne_sol by predicted level (q0.5/scale): <0.1:0.72 0.1–0.3:0.75 0.3–0.5:0.77 0.5–0.7:0.74 >0.7:0.78
- ne_sol by issue quarter: 2025Q1:0.74 2025Q2:0.81 2025Q3:0.76 2025Q4:0.73 2026Q1:0.74 2026Q2:0.80 2026Q3:0.73 2026Q4:0.71
- ne_eol by hour (= horizon 25+h): 0:0.78 1:0.78 2:0.77 3:0.78 4:0.77 5:0.77 6:0.77 7:0.76 8:0.76 9:0.77 10:0.76 11:0.75 12:0.74 13:0.75 14:0.76 15:0.78 16:0.76 17:0.77 18:0.79 19:0.75 20:0.77 21:0.75 22:0.77 23:0.78
- ne_eol by predicted level (q0.5/scale): <0.1:0.89 0.1–0.3:0.79 0.3–0.5:0.72 0.5–0.7:0.76 >0.7:0.81
- ne_eol by issue quarter: 2025Q1:0.74 2025Q2:0.80 2025Q3:0.80 2025Q4:0.69 2026Q1:0.78 2026Q2:0.80 2026Q3:0.77 2026Q4:0.72

### Methods

| method | description | ne_sol cover | ne_sol width | ne_eol cover | ne_eol width | worst hour sol/eol | quarter range sol / eol |
|---|---|---|---|---|---|---|---|
| current | original: EnbPI median residual, window/hour, empirical quantile | 0.756 | 0.2561 | 0.767 | 0.1520 | 0.66 / 0.74 | 0.71–0.81 / 0.69–0.80 |
| global | EnbPI median residual pooled over all hours | 0.501 | 0.1561 | 0.681 | 0.1413 | 0.39 / 0.62 | 0.43–0.55 / 0.61–0.74 |
| mondrian_median | Mondrian/hour, median residual, finite-sample ranks | 0.785 | 0.2737 | 0.797 | 0.1635 | 0.68 / 0.78 | 0.76–0.83 / 0.73–0.84 |
| mondrian_cqr | Mondrian/hour, CQR score on the model's q10/q90 | 0.811 | 0.3242 | 0.804 | 0.1764 | 0.80 / 0.79 | 0.78–0.84 / 0.69–0.83 |
| aci_cqr | ACI (γ=0.005) over Mondrian CQR | 0.811 | 0.3245 | 0.804 | 0.1773 | 0.80 / 0.79 | 0.78–0.85 / 0.69–0.83 |
| mondrian_median_aci | ACI (γ=0.005) over Mondrian median residual | 0.796 | 0.2795 | 0.803 | 0.1677 | 0.74 / 0.79 | 0.77–0.84 / 0.73–0.83 |
| mondrian_median_aci_sunrise | mondrian_median_aci with spread-normalised scores at the sunrise hours | 0.800 | 0.2805 | 0.802 | 0.1684 | 0.79 / 0.79 | 0.78–0.84 / 0.74–0.83 |

### Findings

- The original calibrator was **already per hour** (one EnbPI window per
  target hour), so "global → Mondrian by hour" is not what fixes it; a truly
  pooled window is far worse (0.50 sol / 0.67 eol) because night/edge hours
  and noon share one residual scale.
- Under-coverage by hour is almost flat in solar mid-day (~0.75) and worst at
  sunrise/sunset (05 h, 17 h — tiny MW, steep ramps); wind is flat over hours
  (0.74–0.79) — hour heterogeneity is not the main cause.
- Two real causes: (1) the empirical 10/90 % quantile of 60 residuals sits
  inside the conformal ranks (finite-sample correction alone: +3 pp sol,
  +3 pp eol); (2) drift — coverage swings 0.69–0.81 between quarters (wet
  season onset, wind season), which a 60-day window follows with lag. ACI
  fixes (2) online.
- By predicted level, wind under-covers in mid-range (0.3–0.5: 0.71) and
  over-covers at high output (>0.7: 0.82). CQR adapts to that through the
  model's own q10/q90, but at equal coverage it is **wider** (sol +13 %,
  eol +3 %) because it adds the same offset to both tails; hour × level
  Mondrian groups are too sparse (unbounded intervals) — rejected.
- `mondrian_median_aci` reaches 0.80 ± 0.02 on both sources at the same width
  the original calibrator needs when widened by an oracle sweep on the test
  set (sol: per-tail α=0.08 → 0.797 cover, width 0.2926) — i.e. no width
  beyond what the target coverage requires. γ was fixed a priori; sensitivity
  (γ ∈ {0.005, 0.01} for ACI-median, {0.002 … 0.02} for ACI-CQR) moved
  coverage by < 0.01.

**Recommendation: `mondrian_median_aci`** — it is the only method that lands
inside 0.80 ± 0.02 on both sources at the minimum width needed for that
coverage, and it stays calibrated under the seasonal drift the fixed window
lags behind. Residual weakness found here: solar sunrise hour (05 h) stays
under-covered (near-zero MW; CQR covers it better at +13 % width). Fixed since by
`mondrian_median_aci_sunrise` (H45, in production for solar): in the Aug–Nov ramp
the 05 h coverage went from 0.61 to 0.83 (2025) and from 0.57 to 0.86 (2026), now
slightly above the 0.80 target, for +0.4 % daytime width
(`scripts/experiments/sunrise_coverage.py`).


## Assumptions and evidence (anti-leakage)

**ONS latency.** At ~12:40 BRT on D the newest `geracao_usina_2` hour is
D-1 23:00 (user measurement; on 2026-10-13 the backfill ended exactly at
2026-10-12 23:00). Features use only observations ≤ D-1 23:00; the dataset
builder emits per-feature provenance and `assert_point_in_time` fails closed.
`tests/data/test_operational.py` fails if any feature timestamp > D-1 23:00,
and a future-poisoning test proves features are invariant to data after the
cutoff (a deliberately injected leak was caught by 4 tests).

**NWP run timing (Open-Meteo Previous Runs, `gfs_global`).** Docs only say
`_previous_dayN` is "predicted N×24 h before valid time". Measured on
2026-10-13 against the Single Runs API (`&run=`): 1524/1524 values (4 vars ×
2 sites × 4 days × day1/day2) equal the run initialized at
`floor_6h(V_utc) − N·24 h`. Assumed availability: init + 8 h (NOMADS posts
~3.5–5 h after init). Hence, for issue D 13:00 BRT (16:00 UTC):
`_previous_day1` for target hours 00–08 BRT (runs D 00z/06z), `_previous_day2`
for 09–23 BRT (runs D-1 12z/18z, D 00z). The selection is identical for any
delay in (4 h, 10 h]. ECMWF IFS was first rejected (interpolated 3-hourly steps made
the run mapping look unverifiable); it was later measured and added with ICON, where
it wins (`docs/results/multi_nwp.md`, `docs/results/multi_nwp_extend.md`; the table
rows `model_b` / `model_b_gfs` say which). Archive: radiation/cloud from ~2024-01-20,
`wind_speed_100m` from ~2024-03-01 → model (b) trains from 2024-03, not 2024-01.
Schema: pydantic v2 at the API boundary; `cloud_cover` accepts ±1 (≈0.05 % of
live values are 101/−1) and is clipped to [0, 100].

**ENSO / ONI publication.** ONI centred on month m needs month m+1 SST; live
`oni.ascii.txt` had JAS 2026 (m = Aug) with Last-Modified 2026-10-03. Assumed
publication: 15th of m+2 (conservative). The existing paper pipeline (lags 3–6
on the row month) **respects this**: 0 rows use an unpublished ONI, minimum
margin 16 days (lag 3). Counterfactual: lag 2 would leak on 46 % of rows, lag 1
on 100 %. Caveat: the backtest uses today's ONI vintage (ERSSTv5 revisions and
5-year base-period updates are retroactive) — a small look-ahead that cannot be
removed without archived vintages. The operational path uses its own cache
(`data/operational/oni.parquet`); the DVC-tracked paper
cache is untouched.

**Capacity.** 2026-09 NE SOL peaked at 9788 MW, above the 2024 ANEEL reference
(8000 MW ×1.05), which would abort ingestion; the operational backfill uses a
14 000 MW sanity ceiling (reference JSON untouched). Models learn `y / scale`
with `scale` = trailing 365-day max at the cutoff, so trees never extrapolate
past seen capacity.

**Comparability with the paper h6.** Not like-for-like: paper h6 is 6 h after
the latest observation (operationally impossible here — the real lead is
25–48 h), skill is vs 6 h naive persistence, test year 2024, coverage over all
hours. The paper's own h6 CRPS (0.048) is anomalous next to its h12 (0.024).

**Findings.** Smart persistence (GHI clear-sky index) loses to plain
persistence: the fleet's mean profile is a tracker/curtailment plateau peaking
13–14 h, while clear-sky GHI peaks ~11:30 — a GHI-shaped reference is the wrong
shape.

**Known gaps.** `last_obs` has no age feature (stale on long ONS gaps; 0 gaps
2019–2026 today). Climatology is fit once on < 2025 (slightly weaker baseline
than the monthly-refit models). ONS backfill values are consolidated; live
values may be preliminary and later revised.
