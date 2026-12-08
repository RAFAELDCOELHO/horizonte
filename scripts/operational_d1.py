#!/usr/bin/env python
"""Operational D+1 forecast: NWP cache → issue-anchored dataset → walk-forward.

Issue at D 13:00 BRT, target D+1 00:00–23:00 hourly, observations up to D-1
23:00 (see ``data.operational``). Stages:

1. ``ons`` — backfill ONS 2025+ (``pipeline.backfill_ons``) gated against the
   official ANEEL SIGA capacity (2026 peaks exceed the 2024 reference JSON).
2. ``nwp`` — Open-Meteo previous-runs (GFS), 5 sites, 2024 → today, cached in
   ``data/raw/open_meteo/gfs_global/``.
3. ``evaluate`` — monthly-refit walk-forward from 2024-10 (conformal warm-up),
   scored from 2025-01-01; writes ``docs/results/operational_d1.md``.

    PYTHONPATH=src:scripts python scripts/operational_d1.py --stage all
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from pipeline import backfill_ons

from data.config import Settings
from data.contracts import FORTALEZA_TZ
from data.features import ENSO_LAG_MONTHS, enso_lag_column
from data.io import read_parquet, write_parquet_atomic, write_text_atomic
from data.locations import NE_LOCATIONS
from data.merge import TECH_SITES
from data.operational import (
    NWP_FEATURE_PREFIX,
    assert_point_in_time,
    build_d1_frame,
    clearsky_ghi,
    obs_cutoff,
)
from data.sources.aneel_siga import ne_capacity_mw
from data.sources.enso import fetch_oni
from data.sources.ons import load_capacity_reference
from data.sources.open_meteo import NWP_MODEL, load_nwp
from evaluation.metrics import rmse, skill_score
from evaluation.probabilistic import coverage_rate, crps_quantile
from evaluation.promotion import gate_candidate, summary_line, write_card
from models.d1 import (
    QUANTILES,
    AdaptiveCQR,
    ClimatologyD1,
    D1QuantileModel,
    MedianResidualConformal,
    MondrianCQR,
    MondrianMedian,
    block_bootstrap_skill,
    conformalize,
    smart_persistence,
)

logger = logging.getLogger("operational_d1")
T = TypeVar("T")

ONS_YEARS = (2025, 2026)
# Git-tracked operational state (DVC has no remote, so CI can't `dvc pull`).
OPERATIONAL_DIR = Path("data/operational")
ONS_STORE = OPERATIONAL_DIR / "ons_hourly.parquet"  # timestamp, ne_sol, ne_eol (MW)
ONI_CACHE = OPERATIONAL_DIR / "oni.parquet"
MODELS_DIR = OPERATIONAL_DIR / "models"  # {tech}.json.gz, monthly refit
# Immutable copy of every refit, {tech|plant_id}_{sha12}.json.gz: the live
# artifact is overwritten each month, the forecast log only keeps its sha256.
ARCHIVE_DIR = MODELS_DIR / "archive"
# Verdict of scripts/experiments/multi_nwp_extend.py: the NWPs beyond GFS each
# promoted target (week lead, morning horizon, NE tech) runs on. Absent = GFS only.
NWP_VARIANTS_JSON = OPERATIONAL_DIR / "nwp_variants.json"
# Archive gaps (IFS wind starts 2024-03-07, a few ICON hours are null) are dropped
# from training/backtest; more than this share means a stale cache, not a gap.
MAX_DROPPED_SHARE = 0.03
# The extra NWPs of the multi-NWP model (docs/results/multi_nwp.md); a test pins it
# to ``plants_d1.EXTRA_NWP_MODELS`` (importing that here would be circular).
MULTI_NWP_MODELS: tuple[str, ...] = ("ecmwf_ifs025", "icon_global")


def nwp_extra_models(
    target: str, *key: str, path: Path | None = None
) -> tuple[str, ...]:
    """Extra NWPs (beyond GFS) the production model of ``target`` was promoted with.

    ``target``: ``"week"`` (key = plant id, lead), ``"morning"`` (plant id, horizon) or
    ``"ne"`` (tech). A missing file, target or key means GFS only -- a new plant or
    lead never silently inherits another's verdict.
    """
    path = NWP_VARIANTS_JSON if path is None else path
    if not path.exists():
        return ()
    node: Any = json.loads(path.read_text()).get(target, {})
    for part in key:
        node = node.get(part, {}) if isinstance(node, dict) else {}
    return tuple(node) if isinstance(node, list) else ()


def calib_seed_path(tech: str) -> Path:
    """Backtest out-of-sample quantiles that seed the live calibrator."""
    return OPERATIONAL_DIR / f"calib_seed_{tech}.parquet"


def load_store_generation(tech: str) -> pd.Series:
    store = pd.read_parquet(ONS_STORE)
    return store.set_index("timestamp")[f"ne_{tech}"].dropna().astype(float)


def ingest_gate_reference(
    day: pd.Timestamp | None = None, *, settings: Settings | None = None
) -> dict[str, Any]:
    """Capacity reference for the ONS ingestion gate (generation > capacity = reject).

    NE SOL/EOL are the ANEEL SIGA capacity in operation at ``day`` (default: now);
    ``validate_against_capacity`` then allows ``data.sources.ons.CAPACITY_TOLERANCE``
    (x1.05) on top. One value gates the whole file, so history is checked against
    today's (larger) capacity -- a loose ceiling, not a per-date one. The committed
    ``aneel_ne_capacity.json`` (paper normalization) is left untouched.
    """
    ref = load_capacity_reference(settings=settings)
    day = pd.Timestamp.now(FORTALEZA_TZ) if day is None else day
    return {**ref, "NE": {**ref["NE"], **ne_capacity_mw(day)}}


OBS_YEARS = tuple(range(2019, 2027))
NWP_FIRST_YEAR = 2024


def nwp_years(now: pd.Timestamp | None = None) -> tuple[int, ...]:
    """NWP cache years: archive start to the current UTC-3 year, never a fixed list."""
    now = pd.Timestamp.now(FORTALEZA_TZ) if now is None else now
    return tuple(range(NWP_FIRST_YEAR, now.year + 1))


NWP_TRAIN_START = pd.Timestamp("2024-03-01")  # wind_speed_100m archive start
WARMUP_START = pd.Timestamp("2024-10-01")  # conformal warm-up, not scored
TEST_START = pd.Timestamp("2025-01-01")
CONFORMAL_WINDOW = 60  # residuals per target hour (~2 months)
ALPHA = 0.10  # central 80% interval, q10–q90
ACI_GAMMA = 0.005  # Gibbs & Candès default, fixed a priori (not tuned on test)
# Chosen by the calibration study in the report: hits 0.80 ± 0.02 on both
# sources at the width of the oracle-widened original calibrator.
RECOMMENDED = "mondrian_median_aci"
CALIBRATION_METHODS: dict[str, str] = {
    "current": "original: EnbPI median residual, window/hour, empirical quantile",
    "global": "EnbPI median residual pooled over all hours",
    "mondrian_median": "Mondrian/hour, median residual, finite-sample ranks",
    "mondrian_cqr": "Mondrian/hour, CQR score on the model's q10/q90",
    "aci_cqr": "ACI (γ=0.005) over Mondrian CQR",
    "mondrian_median_aci": "ACI (γ=0.005) over Mondrian median residual",
    "mondrian_median_aci_sunrise": (
        "mondrian_median_aci with spread-normalised scores at the sunrise hours"
    ),
}
SUNRISE_HOURS = (5, 6)  # scripts/experiments/sunrise_coverage.py
# Production calibrator per source. Solar adds sunrise normalisation: at 05h
# in the Aug–Nov ramp it lifted coverage 0.61→0.83 (2025) and 0.57→0.86 (2026)
# for +0.4 % daytime width.
CALIBRATOR = {"sol": "mondrian_median_aci_sunrise", "eol": RECOMMENDED}


def make_calibrator(method: str) -> Any:
    """Fresh calibrator by name (all see only scores observed before issue)."""
    w = CONFORMAL_WINDOW
    if method == "current":
        return MedianResidualConformal(w, alpha=ALPHA)
    if method == "global":
        return MedianResidualConformal(w, alpha=ALPHA, by_hour=False)
    if method == "mondrian_median":
        return MondrianMedian(w, miscoverage=2 * ALPHA)
    if method == "mondrian_cqr":
        return MondrianCQR(w, miscoverage=2 * ALPHA)
    if method == "aci_cqr":
        return AdaptiveCQR(w, miscoverage=2 * ALPHA, gamma=ACI_GAMMA)
    if method == "mondrian_median_aci":
        return MondrianMedian(w, miscoverage=2 * ALPHA, gamma=ACI_GAMMA)
    if method == "mondrian_median_aci_sunrise":
        return MondrianMedian(
            w, miscoverage=2 * ALPHA, gamma=ACI_GAMMA, normalised_hours=SUNRISE_HOURS
        )
    raise ValueError(f"unknown calibration method {method!r}")


# Paper h6 reference (docs/results/phase9_real_data.md, test 2024; origin-based
# h6 = 6 h after the latest observation — not achievable operationally).
# skill: Table 1 lgbm_ar_enso; crps: Table 3 quantile_lgbm; cover: Table 5 online.
PAPER_H6 = {
    "sol": {"skill": 0.63, "crps": 0.048, "cover": 0.776},
    "eol": {"skill": 0.43, "crps": 0.033, "cover": 0.729},
}

ASSUMPTIONS = """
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
"""

CALIBRATION_FINDINGS = """### Findings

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
lags behind. Residual weakness: solar sunrise hour (05 h) stays under-covered
(near-zero MW; CQR covers it better at +13 % width).
"""

BASE_FEATURES = [
    "hour",
    "clearsky_ghi",
    "doy_sin",
    "doy_cos",
    "dow",
    "hol_today",
    "last_obs",
    "mean_24h",
    "same_hour_d1",
    "same_hour_d7",
    "kt_d1",
    *[enso_lag_column(lag) for lag in ENSO_LAG_MONTHS],
]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def stage_ons(settings: Settings) -> None:
    ref = ingest_gate_reference(settings=settings)
    backfill_ons(settings, ONS_YEARS, capacity_ref=ref)


def nwp_root(settings: Settings) -> Path:
    return settings.raw_dir / "open_meteo" / NWP_MODEL


def stage_nwp(settings: Settings) -> pd.DataFrame:
    return load_nwp(NE_LOCATIONS, nwp_years(), root=nwp_root(settings))


def stage_nwp_extra(
    settings: Settings, models: Sequence[str] = MULTI_NWP_MODELS
) -> dict[str, pd.DataFrame]:
    """Previous-runs cache of the extra NWPs at the five NE sites (versions 1, 2)."""
    return {
        model: load_nwp(
            NE_LOCATIONS,
            nwp_years(),
            root=settings.raw_dir / "open_meteo" / model,
            model=model,
        )
        for model in models
    }


def load_generation(settings: Settings, tech: str) -> pd.Series:
    root = settings.raw_dir / "ons" / f"ne_{tech}"
    frames = [
        read_parquet(root / f"{year}.parquet")
        for year in OBS_YEARS
        if (root / f"{year}.parquet").exists()
    ]
    frame = pd.concat(frames).drop_duplicates("timestamp").sort_values("timestamp")
    return frame.set_index("timestamp")["generation_mw"].astype(float)


def build_frames(
    settings: Settings,
    tech: str,
    nwp: pd.DataFrame,
    *,
    gen: pd.Series | None = None,
    extra_nwp: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """``(frame, features a, features b)``; ``extra_nwp`` ({model: frame}) adds the
    other NWPs' columns to ``features b`` (``docs/results/multi_nwp_extend.md``)."""
    gen = load_generation(settings, tech) if gen is None else gen
    oni = fetch_oni(cache_path=ONI_CACHE)
    sites = TECH_SITES[tech]
    first_day = gen.index.min().tz_localize(None).normalize() + pd.Timedelta(days=8)
    last_day = gen.index.max().tz_localize(None).normalize() - pd.Timedelta(days=1)
    days = pd.date_range(first_day, last_day, freq="D")
    grid = pd.date_range(
        gen.index.min(), gen.index.max() + pd.Timedelta(days=2), freq="1h"
    )
    cs = clearsky_ghi(sites, grid)
    frame, prov = build_d1_frame(
        gen, days, clearsky=cs, oni=oni, nwp=nwp, nwp_sites=sites, extra_nwp=extra_nwp
    )
    assert_point_in_time(frame, prov)  # fail closed before any training
    nwp_cols = [c for c in frame.columns if c.startswith(NWP_FEATURE_PREFIX)]
    logger.info(
        "%s: %d rows, %d issue days, obs up to %s",
        tech,
        len(frame),
        len(days),
        gen.index.max(),
    )
    return frame, BASE_FEATURES, [*BASE_FEATURES, *nwp_cols]


# --------------------------------------------------------------------------- #
# Walk-forward
# --------------------------------------------------------------------------- #


def assert_nwp_complete(train: pd.DataFrame, features: list[str]) -> None:
    """Fail closed: LightGBM would train on NaN NWP rows without a word.

    Checks the rows that carry a target, from the NWP archive start. A stale
    ``nwp_years`` or a gap in the cache shows up here, not as a worse model.
    """
    cols = [f for f in features if f.startswith(NWP_FEATURE_PREFIX)]
    window = train[(train["issue_date"] >= NWP_TRAIN_START) & train["y"].notna()]
    gaps = window[window[cols].isna().any(axis=1)] if cols else window.iloc[0:0]
    if not gaps.empty:
        raise RuntimeError(
            f"NWP features have NaN in the training window ({len(gaps)} of "
            f"{len(window)} rows, first issue date {gaps['issue_date'].min().date()}); "
            "refusing to train -- reload the NWP cache (nwp_years / --stage nwp)"
        )


KEPT_FILE = "kept.json"


def kept_month(
    trained_through: str, models_dir: Path | None = None
) -> pd.Timestamp | None:
    """Latest refit month whose candidate the promotion gate rejected while the artifact
    trained through ``trained_through`` stayed active (``kept.json``), else ``None``.
    A rejected refit is a decision, not a missed refit: ``check_model_age`` and
    ``refit_due`` count the kept artifact as refit for that month."""
    path = (models_dir or MODELS_DIR) / KEPT_FILE
    try:
        months = json.loads(path.read_text())["confirmed"]
        return pd.Timestamp(months[str(trained_through)])
    except (OSError, ValueError, KeyError):
        return None


def check_model_age(label: str, trained_through: str, day: pd.Timestamp) -> None:
    """Refuse an artifact whose monthly refit was missed for over a month.

    Issue day ``day`` expects ``trained_through`` = obs_cutoff(first of its month).
    One refit behind (the refit job has not run yet) only warns; older than
    obs_cutoff(first of the previous month) means a refit was skipped: refuse.
    """
    trained = pd.Timestamp(trained_through)
    kept = kept_month(trained_through)  # the gate re-confirmed this artifact
    if kept is not None:
        trained = max(trained, obs_cutoff(kept))
    month = pd.Timestamp(day).normalize().replace(day=1)
    due, floor = obs_cutoff(month), obs_cutoff(month - pd.DateOffset(months=1))
    if trained < floor:
        raise RuntimeError(
            f"{label}: artifact trained through {trained} is older than {floor}; "
            "the monthly refit was missed for over a month -- "
            f"run the refit for {month:%Y-%m}"
        )
    if trained < due:
        logger.warning(
            "%s: artifact trained through %s, expected %s for %s -- "
            "monthly refit overdue",
            label,
            trained,
            due,
            month.date(),
        )


def assert_publishable(label: str, issued: pd.DataFrame) -> None:
    """No NaN / infinite q10-q50-q90 ever reaches the locked forecast log."""
    if not np.isfinite(issued[["q10", "q50", "q90"]].to_numpy(float)).all():
        raise RuntimeError(f"{label}: non-finite quantiles in the interval -- refusing")


def assert_fresh_run_share(
    frame: pd.DataFrame, observed: pd.Series, label: str = ""
) -> None:
    """Refuse a training frame whose fresh NWP run is missing in too many rows.

    ``frame["older_run_used"]`` marks the rows rescued by the older run (no NaN left),
    so a cache truncated only in the fresh run would train a quietly older-run model.
    Above ``MAX_DROPPED_SHARE`` of the ``observed`` rows it raises; a live issue never
    goes through here (it only logs a WARNING).
    """
    used = observed & frame.get("older_run_used", False)
    share = used.sum() / max(observed.sum(), 1)
    if share > MAX_DROPPED_SHARE:
        raise RuntimeError(
            f"{label}: the fresh NWP run is missing in {share:.1%} of the observed "
            f"rows (older run used; > {MAX_DROPPED_SHARE:.0%}); reload the NWP caches "
            "(--stage nwp)"
        )


def drop_nwp_gaps(
    frame: pd.DataFrame, features: Sequence[str], *, label: str = ""
) -> tuple[pd.DataFrame, int]:
    """Drop the observed rows (from ``NWP_TRAIN_START``) an NWP archive has holes in.

    Returns ``(frame, rows dropped)``. Raises when the dropped share exceeds
    ``MAX_DROPPED_SHARE``: a whole stale or truncated cache must not pass for "a few
    gaps". Rows without a target (the live issue day) are never dropped here.

    The same limit applies to the rows the fresh run had a hole in, which
    ``build_d1_frame`` rescues with the older run (``frame["older_run_used"]``): they
    leave no NaN, so a cache truncated only in the fresh run would otherwise train a
    quietly older-run model. In training that is refused above the limit; on the live
    day a fallback (a one-off hole at the source) only logs a WARNING, never blocks.
    """
    cols = [f for f in features if f.startswith(NWP_FEATURE_PREFIX)]
    fallback = frame.get("older_run_used", pd.Series(False, index=frame.index))
    observed = frame["y"].notna() & (frame["issue_date"] >= NWP_TRAIN_START)
    gaps = observed & frame[cols].isna().any(axis=1)
    share = gaps.sum() / max(observed.sum(), 1)
    if share > MAX_DROPPED_SHARE:
        raise RuntimeError(
            f"{label}: NWP archive gaps in {share:.1%} of the observed rows "
            f"(> {MAX_DROPPED_SHARE:.0%}); reload the NWP caches (--stage nwp)"
        )
    assert_fresh_run_share(frame, observed, label)
    if (live := (frame["y"].isna() & fallback).sum()) > 0:
        logger.warning("%s: %d live rows took the older NWP run", label, live)
    if gaps.any():
        logger.info("%s: dropping %d rows with NWP archive gaps", label, gaps.sum())
    return frame[~gaps], int(gaps.sum())


def warn_older_run_used(label: str, frame: pd.DataFrame) -> None:
    """WARNING when a live row took the older NWP run; never blocks the issue."""
    if "older_run_used" in frame and (n := int(frame["older_run_used"].sum())):
        logger.warning("%s: %d live rows took the older NWP run", label, n)


def frame_or_fallback(
    label: str,
    model: D1QuantileModel,
    fallback: D1QuantileModel | None,
    live: Mapping[str, pd.DataFrame | None] | None,
    build: Callable[[Mapping[str, pd.DataFrame] | None], pd.DataFrame],
) -> tuple[D1QuantileModel, pd.DataFrame]:
    """The model to issue with and its frame, the multi-NWP way or the GFS-only way.

    ``model.meta["nwp_extra"]`` names the extra NWPs it was trained on (none = a GFS-
    only artifact). ``live``: the live runs of those models (``None`` = the fetch
    failed); ``build(extra)`` builds the issue frame (``extra=None``: GFS only). If a
    needed run is missing, or any of the model's features has a gap, the GFS-only
    twin ``fallback`` is used and a WARNING is logged; without a twin the issue
    fails. Features are never filled in silently. A frame with rows on the older NWP
    run (``older_run_used``) only logs a WARNING: the live issue is never blocked.
    """
    wanted = list(model.meta.get("nwp_extra", []))
    if wanted:
        got = {m: (live or {}).get(m) for m in wanted}
        absent = [m for m, run in got.items() if run is None]
        reason = f"live {absent} unavailable" if absent else ""
        if not absent:
            frame = build(got)  # type: ignore[arg-type]
            missing = [f for f in model.features if f not in frame.columns]
            if missing:
                raise RuntimeError(
                    f"{label}: artifact expects missing features {missing}"
                )
            gaps = frame[model.features].isna().any()
            if not gaps.any():
                warn_older_run_used(label, frame)
                return model, frame
            reason = f"live NWP gaps in {list(gaps[gaps].index)[:4]}"
        if fallback is None:
            raise RuntimeError(
                f"{label}: {reason} and there is no GFS-only fallback artifact "
                "-- refusing to issue"
            )
        logger.warning(
            "%s: %s -- issuing with the GFS-only fallback model", label, reason
        )
        model = fallback
    frame = build(None)
    warn_older_run_used(label, frame)
    return model, frame


# --------------------------------------------------------------------------- #
# Last resort (the issue always goes out) and the regime flag
# --------------------------------------------------------------------------- #

# ``served_by`` (also ``model_sha256`` and ``calibrator``) of a row issued by the last
# resort: the empirical climatology of the last year, hour x month (+-1 month), from
# the ONS series alone. Backtest 2025-01..2026-10 (654 days, CRPS/capacity, central
# 80 % CRPS; scripts/experiments/last_resort_crps.py): sol 0.0357, eol 0.0462, against
# 0.0444 and 0.0507 for D-1 persistence + empirical error quantiles, and 0.0871 / 0.0852
# for the climatology of the whole history (capacity growth makes old years too low).
LAST_RESORT = "climatology"
LAST_RESORT_WINDOW = pd.Timedelta(days=365)
# Retries run 13:15..18:15 BRT (forecast-daily.yml); only the last slot may fall back.
# An earlier run still fails loudly, so a late ONS / Open-Meteo has the day to recover:
# the log is written once and a climatology row would lock the day.
LAST_RESORT_HOUR = 18
REGIME_OK = "ok"  # ``regime_flag`` of a row whose input is inside the training support
REGIME_NO_REFERENCE = "sem_referencia"  # no drift reference file: nothing to compare
REGIME_NO_DATA = "sem_dados"  # no PSI could be computed (no NWP rows, too few values)
REGIME_PSI = "psi:"  # + the variables above their PSI threshold, joined by "+"


def last_resort_allowed(now: pd.Timestamp) -> bool:
    """Whether a run at ``now`` (BRT) is the last slot of the day."""
    return now.hour >= LAST_RESORT_HOUR


def last_resort_quantiles(
    gen: pd.Series, target_time: pd.DatetimeIndex, cutoff: pd.Timestamp
) -> pd.DataFrame:
    """Empirical q0.1 / q0.5 / q0.9 of ``gen`` (MW) for each target hour: the last
    ``LAST_RESORT_WINDOW`` up to ``cutoff``, same hour of day, target month and its two
    neighbours. Raises when an hour has no history (nothing honest to emit)."""
    gen = gen.astype(float).dropna()
    window = gen[(gen.index <= cutoff) & (gen.index > cutoff - LAST_RESORT_WINDOW)]
    cols = [f"q{t}" for t in QUANTILES]
    out = pd.DataFrame(np.nan, index=target_time, columns=cols)
    for month in sorted(set(target_time.month)):
        near = {(month - 2) % 12 + 1, month, month % 12 + 1}
        pool = window[window.index.month.isin(near)]
        if pool.empty:
            continue  # stays NaN: refused below
        table = pool.groupby(pool.index.hour).quantile(list(QUANTILES)).unstack()
        table.columns = cols
        pick = target_time.month == month
        out.loc[pick, cols] = table.reindex(target_time[pick].hour).to_numpy()
    if out.isna().any().any():
        raise RuntimeError(
            f"last resort: no ONS history in the last {LAST_RESORT_WINDOW.days} days "
            f"for hours {sorted(set(target_time[out.isna().any(axis=1)].hour))}"
        )
    return out


def last_resort_frame(
    day: pd.Timestamp,
    gen: pd.Series,
    clearsky: pd.Series,
    issued_at: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """The 24 rows of D+1 for one series in the columns of a normal issue (less the
    ids: the caller inserts ``tech`` / ``plant_id``), from ``gen`` alone: no NWP, no
    model, no calibrator. ``clearsky``: clear-sky GHI at the target hours.
    ``issued_at`` defaults to now (a replay passes the log's)."""
    cutoff = obs_cutoff(day)
    gen = gen.astype(float).dropna()
    gen = gen[gen.index <= cutoff]  # nothing after D-1 23:00, ever
    first = pd.Timestamp(day).tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=1)
    target = pd.date_range(first, periods=24, freq="1h")
    q = last_resort_quantiles(gen, target, cutoff)
    hours = np.arange(24)
    return pd.DataFrame(
        {
            "issue_date": day,
            "issued_at": pd.Timestamp.now(tz="UTC") if issued_at is None else issued_at,
            "hour": hours,
            "target_time": target,
            "horizon_h": 25 + hours,  # from D-1 23:00, as a normal issue
            "q10": q["q0.1"].to_numpy(),
            "q50": q["q0.5"].to_numpy(),
            "q90": q["q0.9"].to_numpy(),
            "raw_q10": q["q0.1"].to_numpy(),
            "raw_q90": q["q0.9"].to_numpy(),
            "persistence": gen.reindex(target - pd.Timedelta(hours=48)).to_numpy(),
            "clearsky_ghi": clearsky.reindex(target).to_numpy(float),
            "nwp_version": 0,  # no NWP run read
            "model_sha256": LAST_RESORT,
            "model_trained_through": str(gen.index.max()),
            "calibrator": LAST_RESORT,
            "served_by": LAST_RESORT,
        }
    )


def alert_last_resort(day: pd.Timestamp, scope: str, fallen: Mapping[str, str]) -> None:
    """Tell the channels (Slack / e-mail) that part of the issue came from the last
    resort. ``fallen``: series -> why the normal path failed. Never raises."""
    import notify

    why = "\n".join(f"{k}: {v}" for k, v in sorted(fallen.items()))
    logger.error("LAST RESORT %s %s:\n%s", scope, day.date(), why)
    notify.send(
        f"D+1 {scope} de {day:%Y-%m-%d} saiu pelo último recurso (climatologia)",
        "A previsão normal falhou e a emissão usou a climatologia do último ano "
        "(hora do dia x mês, quantis empíricos), sem modelo nem previsão do tempo. "
        f"Causa por série:\n{why}",
    )


def regime_flag(
    reference: Mapping[str, Any] | None,
    nwp: pd.DataFrame,
    sites: Sequence[str],
    variables: Sequence[str],
    day: pd.Timestamp,
) -> str:
    """``regime_flag`` of one series: ``REGIME_PSI`` + the variables whose PSI of D+1
    against the reference of the target month is above the input monitor's threshold
    (``DRIFT_THRESHOLD``: the input is outside the training support, the forecast is
    an extrapolation), else ``REGIME_OK``. A field of the log: no number reads it."""
    from evaluation import input_monitor as im

    if reference is None:
        return REGIME_NO_REFERENCE
    found = im.emission_psi(reference, nwp, sites, variables, day)
    over = [v for v, x in found.items() if x == x and x > im.DRIFT_THRESHOLD[v]]
    if over:
        return REGIME_PSI + "+".join(over)
    return REGIME_OK if any(x == x for x in found.values()) else REGIME_NO_DATA


def guarded(
    allowed: bool,
    what: str,
    fn: Callable[[], T],
    default: Callable[[], T],
    fallen: dict[str, str],
) -> T:
    """``fn()``; if it fails and the last resort is ``allowed``, note why in ``fallen``
    and take ``default()`` (the issue goes on without that input). Otherwise it raises,
    as it always did."""
    try:
        return fn()
    except (Exception, SystemExit) as exc:  # noqa: BLE001 -- see the docstring
        if not allowed:
            raise
        logger.error("%s failed (%r): going on without it (last resort)", what, exc)
        fallen[f"entrada {what}"] = repr(exc)
        return default()


def empty_nwp() -> pd.DataFrame:
    """An NWP frame with no rows (the live fetch failed and the last resort runs)."""
    return pd.DataFrame(
        {
            "location_id": pd.Series([], dtype="str"),
            "timestamp": pd.DatetimeIndex([], tz=FORTALEZA_TZ),
        }
    )


def archive_model(
    src: Path,
    archive_dir: Path,
    name: str,
    digest: str,
    protect: Iterable[str] = (),
) -> Path:
    """Copy an artifact to ``archive_dir/{name}_{sha12}.json.gz``; never overwrite.
    Then keep only the ``ARCHIVE_KEEP`` newest of ``name`` (this copy, and any sha in
    ``protect``, always stay)."""
    dest = Path(archive_dir) / f"{name}_{digest[:12]}.json.gz"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    prune_archive(archive_dir, names={name}, protect={digest, *protect})
    return dest


ARCHIVE_KEEP = 12  # artifacts kept per model name (~1 refit a month: a year of history)
_ARCHIVED = re.compile(r"^(?P<name>.+)_(?P<sha>[0-9a-f]{12})\.(?:json\.gz|npz|json)$")


def _archived_at(path: Path) -> float:
    """When an archived artifact was made, from its own content (``created_at``, else
    ``trained_through``): a fresh git checkout gives every file the same mtime."""
    try:
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(z["__meta__"].item())
        else:
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt") as f:
                meta = json.load(f)
            meta = meta.get("meta", meta)
        return pd.Timestamp(
            meta.get("created_at") or meta["trained_through"]
        ).timestamp()
    except (OSError, ValueError, KeyError):
        return path.stat().st_mtime


def prune_archive(
    archive_dir: Path,
    *,
    names: set[str] | None = None,
    keep: int = ARCHIVE_KEEP,
    protect: Iterable[str] = (),
    dry_run: bool = False,
) -> list[Path]:
    """Delete all but the ``keep`` newest artifacts of each model name in
    ``archive_dir`` (``{name}_{sha12}.{json.gz|npz|json}``; ``names`` limits which
    names). A file whose sha12 is in ``protect`` (the active artifact, whatever the
    current manifest references) is never deleted; files that do not match the naming
    are never touched. Returns what was (``dry_run``: would be) deleted. History stays
    in git; this only bounds the working tree."""
    groups: dict[str, list[tuple[float, Path]]] = {}
    for path in Path(archive_dir).glob("*") if Path(archive_dir).is_dir() else ():
        m = _ARCHIVED.match(path.name)
        if m and (names is None or m["name"] in names):
            groups.setdefault(m["name"], []).append((_archived_at(path), path))
    keep_sha = {p[:12] for p in protect}
    doomed = []
    for files in groups.values():
        newest_first = sorted(files, key=lambda t: (t[0], t[1].name), reverse=True)
        for _, path in newest_first[keep:]:
            if _ARCHIVED.match(path.name)["sha"] not in keep_sha:
                doomed.append(path)
    for path in doomed:
        if not dry_run:
            path.unlink()
            logger.info("archive: pruned %s (keeping the newest %d)", path.name, keep)
    return sorted(doomed)


KEPT_HISTORY = 24


def _record_kept(
    models_root: Path,
    meta: dict[str, Any],
    month: pd.Timestamp,
    name: str,
    candidate: str,
    decision: dict[str, Any],
) -> None:
    """Write the rejection into ``kept.json``: ``confirmed[trained_through of the
    active artifact] = month`` (what ``kept_month`` reads) plus a short audit trail."""
    path = Path(models_root) / KEPT_FILE
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        doc = {}
    confirmed = doc.setdefault("confirmed", {})
    key = decision["active_trained_through"]
    confirmed[key] = max(str(month.date()), confirmed.get(key, ""))
    doc["history"] = [
        *doc.get("history", []),
        {
            "month": str(month.date()),
            "name": name,
            "candidate_sha256": candidate,
            "active_sha256": decision["active_sha256"],
            "reason": decision["reason"],
            "created_at": meta["created_at"],
        },
    ][-KEPT_HISTORY:]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(doc, indent=1, sort_keys=True) + "\n")


def refit_artifact(
    model: D1QuantileModel,
    meta: dict[str, Any],
    path: Path,
    archive_dir: Path,
    name: str,
    *,
    frame: pd.DataFrame,
    fit_shadow: Callable[[pd.Timestamp], D1QuantileModel],
    month: pd.Timestamp,
    tech: str,
    seed_path: Path | None = None,
    force: bool = False,
) -> str:
    """Promotion gate, then publish one refit artifact; returns the sha256 of the
    artifact that is *in place* afterwards (the candidate's, or the active one's).

    Promoted: ``path`` is overwritten and the copy archived, as before. Rejected:
    ``path`` is not touched, the candidate goes only to ``archive_dir`` (its meta says
    ``promotion.decision = "rejected"``) and ``kept.json`` records that the active
    artifact stays, so a rejection is not read as a missed refit. Either way the model
    card ``<archive_dir>/../cards/<name>_<sha12>.md`` is written. A rejection is a
    valid result: it warns (``::warning::``) and the run goes on.

    ``seed_path``: the product's calibration seed parquet, if it has one (it warms the
    calibrator the gate measures coverage with, like the live issue).
    """
    path, archive_dir = Path(path), Path(archive_dir)
    decision = gate_candidate(
        active_path=path,
        frame=frame,
        fit_shadow=fit_shadow,
        cutoff=obs_cutoff(month),
        make_calibrator=lambda: make_calibrator(CALIBRATOR[tech]),
        solar=tech == "sol",
        archive_dir=archive_dir,
        name=name,
        seed=pd.read_parquet(seed_path)
        if seed_path is not None and Path(seed_path).exists()
        else None,
        force=force,
    )
    meta = {**meta, "name": name, "promotion": decision}
    if decision["decision"] == "promoted":
        digest = model.save(path, meta=meta)
        archive_model(path, archive_dir, name, digest)
        in_place = digest
    else:
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / path.name
            digest = model.save(candidate, meta=meta)
            archive_model(
                candidate,
                archive_dir,
                name,
                digest,
                protect=[decision["active_sha256"]],
            )
        in_place = decision["active_sha256"]
        _record_kept(archive_dir.parent, meta, month, name, digest, decision)
    write_card(archive_dir.parent / "cards", name, digest, model.features, model.meta)
    line = summary_line(month, name, decision)
    if decision["decision"] == "rejected":
        print(f"::warning::{line}: {decision['reason']}", flush=True)
    else:
        logger.info(line)
    if summary := os.environ.get("REFIT_SUMMARY_FILE"):
        with open(summary, "a") as f:
            f.write(line + "\n")
    logger.info("refit %s: candidate %s, in place %s", name, digest[:12], in_place[:12])
    return in_place


def fit_month_model(
    frame: pd.DataFrame,
    features: list[str],
    train_start: pd.Timestamp,
    month: pd.Timestamp,
) -> D1QuantileModel:
    """The model used for issue days in ``month``: only targets observed by the
    cutoff of the month's first issue day (D-1 23:00 = last hour of the previous
    month). Shared by the backtest walk-forward and the monthly production refit.
    """
    cutoff = obs_cutoff(month)
    train = frame[
        (frame["issue_date"] >= train_start) & (frame["target_time"] <= cutoff)
    ]
    logger.info(
        "  fit for %s: %d rows (targets <= %s)", month.date(), len(train), cutoff
    )
    assert_nwp_complete(train, features)
    return D1QuantileModel(features).fit(train)


def walk_forward(
    frame: pd.DataFrame, features: list[str], train_start: pd.Timestamp
) -> pd.DataFrame:
    """Monthly refit; returns test rows with raw q0.1/q0.5/q0.9 (no calibration)."""
    out = []
    last_month = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        model = fit_month_model(frame, features, train_start, month)
        out.append(pd.concat([test, model.predict(test)], axis=1))
        logger.info("  %s: test %d", month.date(), len(test))
    return pd.concat(out)


def cached_walk_forward(
    settings: Settings,
    name: str,
    frame: pd.DataFrame,
    features: list[str],
    train_start: pd.Timestamp,
    *,
    recompute: bool,
) -> pd.DataFrame:
    """Walk-forward quantiles, cached so calibrators can be compared cheaply.

    The cache is valid for the same last issue date *and* the same feature list
    (sha256 stored in the parquet metadata): a changed feature set recomputes.
    """
    path = settings.processed_dir / f"operational_d1_preds_{name}.parquet"
    key = hashlib.sha256(json.dumps(list(features)).encode()).hexdigest()[:16]
    if path.exists() and not recompute:
        cached = pd.read_parquet(path)
        stamp, cached.attrs = cached.attrs.get("features_sha"), {}
        if stamp == key and cached["issue_date"].max() == frame["issue_date"].max():
            return cached
    preds = walk_forward(frame, features, train_start)
    stamped = preds.copy()
    stamped.attrs = {"features_sha": key}
    stamped.to_parquet(path)
    return preds


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _point_crps(y: np.ndarray, point: np.ndarray) -> float:
    """Point forecast scored by the *same* quantile CRPS as the models.

    ``crps_quantile`` integrates the pinball loss over τ ∈ [0.1, 0.9] only, so a
    point forecast scores 0.8 × MAE; comparing that to a full MAE would flatter
    the quantile models by ~20%.
    """
    stacked = np.repeat(point[:, None], len(QUANTILES), axis=1)
    return crps_quantile(y, stacked, QUANTILES)


def score(
    tech: str,
    frame: pd.DataFrame,
    preds: dict[str, pd.DataFrame],
    *,
    capacity: float | None = None,
) -> dict:
    """Skill / CRPS / coverage table rows; ``capacity`` (MW) normalises CRPS and
    width -- default the paper's NE reference, per-plant callers pass their own."""
    if capacity is None:
        capacity = load_capacity_reference()["NE"][tech.upper()]  # paper normalization
    tz = frame["target_time"].dt.tz
    clim = ClimatologyD1().fit(
        frame[frame["target_time"] < pd.Timestamp(TEST_START).tz_localize(tz)]
    )

    base = frame[frame["issue_date"] >= TEST_START].copy()
    base["persistence"] = base["same_hour_d1"]
    base["climatology"] = clim.predict(base)
    base["smart_persistence"] = smart_persistence(base)
    for name, pred in preds.items():
        for col in ("q0.1", "q0.5", "q0.9", "conf_lo", "conf_hi"):
            base[f"{name}_{col}"] = pred[col].reindex(base.index)
    point_models = ["persistence", "climatology"]
    if tech == "sol":
        point_models.append("smart_persistence")
    ok = base["y"].notna()
    for name in point_models:
        ok &= base[name].notna()
    for name in preds:
        ok &= base[f"{name}_q0.5"].notna()
    base = base[ok]

    y = base["y"].to_numpy()
    ref = base["persistence"].to_numpy()
    ref_rmse, ref_crps = rmse(y, ref), _point_crps(y, ref) / capacity
    day_ids = base["issue_date"].to_numpy()
    daytime = (
        (base["clearsky_ghi"] > 0).to_numpy()
        if tech == "sol"
        else np.ones(len(base), dtype=bool)
    )

    rows: dict[str, dict] = {}
    for name in point_models:
        pred = base[name].to_numpy()
        crps = _point_crps(y, pred) / capacity
        rows[name] = {
            "skill": skill_score(rmse(y, pred), ref_rmse),
            "crps": crps,
            "crpss": skill_score(crps, ref_crps),
        }
    for name in preds:
        q = base[[f"{name}_q{t}" for t in QUANTILES]].to_numpy()
        crps = crps_quantile(y, q, QUANTILES) / capacity
        point, lo, hi = block_bootstrap_skill(y, q[:, 1], ref, day_ids)
        conf_lo = base[f"{name}_conf_lo"].to_numpy()
        conf_hi = base[f"{name}_conf_hi"].to_numpy()
        mask = daytime & ~np.isnan(conf_lo)
        rows[name] = {
            "skill": point,
            "skill_ci": (lo, hi),
            "crps": crps,
            "crpss": skill_score(crps, ref_crps),
            "cover_raw": coverage_rate(y[daytime], q[daytime, 0], q[daytime, 2]),
            "cover": coverage_rate(y[mask], conf_lo[mask], conf_hi[mask]),
            "width": float(np.mean(conf_hi[mask] - conf_lo[mask]) / capacity),
        }
    return {
        "n_hours": len(base),
        "n_days": base["issue_date"].nunique(),
        "range": (base["target_time"].min(), base["target_time"].max()),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Interval calibration study (coverage diagnostics + method comparison)
# --------------------------------------------------------------------------- #


def _scored(tech: str, calibrated: pd.DataFrame) -> pd.DataFrame:
    """Test rows with an issued interval; solar keeps daytime hours only."""
    c = calibrated[
        (calibrated["issue_date"] >= TEST_START)
        & calibrated["y"].notna()
        & calibrated["conf_lo"].notna()
    ]
    if tech == "sol":
        c = c[c["clearsky_ghi"] > 0]
    capacity = load_capacity_reference()["NE"][tech.upper()]
    return c.assign(
        covered=(c["y"] >= c["conf_lo"]) & (c["y"] <= c["conf_hi"]),
        width=(c["conf_hi"] - c["conf_lo"]) / capacity,
        band=pd.cut(
            c["q0.5"] / c["scale"],
            [-np.inf, 0.1, 0.3, 0.5, 0.7, np.inf],
            labels=["<0.1", "0.1–0.3", "0.3–0.5", "0.5–0.7", ">0.7"],
        ),
        quarter=c["issue_date"].dt.to_period("Q").astype(str),
    )


def coverage_slices(tech: str, calibrated: pd.DataFrame) -> dict[str, pd.Series]:
    c = _scored(tech, calibrated)
    return {
        "hour (= horizon 25+h)": c.groupby("hour")["covered"].mean(),
        "predicted level (q0.5/scale)": c.groupby("band", observed=True)[
            "covered"
        ].mean(),
        "issue quarter": c.groupby("quarter")["covered"].mean(),
    }


def calibration_study(tech: str, raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in CALIBRATION_METHODS:
        c = _scored(tech, conformalize(raw, make_calibrator(method)))
        by_hour = c.groupby("hour")["covered"].mean()
        by_quarter = c.groupby("quarter")["covered"].mean()
        rows.append(
            {
                "method": method,
                "cover": c["covered"].mean(),
                "width": c["width"].mean(),
                "worst_hour": by_hour.min(),
                "quarter_min": by_quarter.min(),
                "quarter_max": by_quarter.max(),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def render_calibration(
    study: dict[str, pd.DataFrame], slices: dict[str, dict[str, pd.Series]]
) -> str:
    lines = [
        "## Interval calibration study — model (b), q10–q90 target 0.80 ± 0.02",
        "",
        "All calibrators issue day by day and only see scores of targets observed",
        "by D-1 23:00 (`models.d1.conformalize`); window = 60 scores per group.",
        "Width in units of the ANEEL reference capacity; solar = daytime hours.",
        "Horizon is 25 + target hour (cutoff D-1 23:00 → D+1 HH), so slicing by",
        "horizon is the same as slicing by hour; the NWP version (day1 00–08 h,",
        "day2 09–23 h) is also a function of the hour.",
        "",
        "### Where the original calibrator under-covers",
        "",
    ]
    for tech, by in slices.items():
        for name, series in by.items():
            cells = " ".join(f"{k}:{v:.2f}" for k, v in series.items())
            lines.append(f"- ne_{tech} by {name}: {cells}")
    lines += [
        "",
        "### Methods",
        "",
        "| method | description | ne_sol cover | ne_sol width | ne_eol cover | "
        "ne_eol width | worst hour sol/eol | quarter range sol / eol |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for method, text in CALIBRATION_METHODS.items():
        sol, eol = study["sol"].loc[method], study["eol"].loc[method]
        lines.append(
            f"| {method} | {text} | {sol['cover']:.3f} | {sol['width']:.4f} | "
            f"{eol['cover']:.3f} | {eol['width']:.4f} | "
            f"{sol['worst_hour']:.2f} / {eol['worst_hour']:.2f} | "
            f"{sol['quarter_min']:.2f}–{sol['quarter_max']:.2f} / "
            f"{eol['quarter_min']:.2f}–{eol['quarter_max']:.2f} |"
        )
    return "\n".join(lines) + "\n\n" + CALIBRATION_FINDINGS


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _f(value: float | None, digits: int = 3) -> str:
    if value is None or np.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


def render(results: dict[str, dict]) -> str:
    lines = [
        "# Operational D+1 forecast — walk-forward results",
        "",
        f"Generated {pd.Timestamp.now(FORTALEZA_TZ).date().isoformat()} by "
        "`scripts/operational_d1.py`.",
        "Issue D 13:00 BRT; target D+1 00:00–23:00 hourly; observations ≤ D-1 23:00.",
        "Monthly refit, expanding window; scored on issue days ≥ 2025-01-01.",
        "(a) trains from 2019; (b) adds GFS previous-runs NWP and trains from",
        "2024-03 (archive start of wind_speed_100m).",
        "Skill = 1 − RMSE/RMSE(operational persistence = same hour D-1, age 48 h);",
        "95% CI from a day-block bootstrap (1000 draws).",
        "CRPS in units of the ANEEL reference capacity (SOL 8000 MW, EOL 30000 MW,",
        "same normalization as the paper), integrated over τ ∈ [0.1, 0.9] exactly",
        "like the paper's quantile CRPS; point baselines are scored by the same",
        "function (= 0.8 × MAE), so CRPSS is like-for-like.",
        "Coverage = central q10–q90 interval after online conformal calibration",
        f"(`{RECOMMENDED}`: Mondrian per target hour, median residuals, finite-",
        "sample ranks, ACI γ=0.005; 60 scores/hour, updated only with targets",
        "already observed — see the calibration study below); solar coverage",
        "counts daytime hours only (clear-sky GHI > 0). Solar production uses",
        "`mondrian_median_aci_sunrise`: same, with scores at 05–06 h divided by",
        "the model's own q10–q90 spread, so the sunrise ramp (Aug–Nov) is covered.",
        "",
    ]
    for tech, res in results.items():
        lo, hi = res["range"]
        lines += [
            f"## ne_{tech}",
            "",
            f"{res['n_days']} issue days, {res['n_hours']} target hours "
            f"({lo} .. {hi}).",
            "",
            "| model | skill vs persist. (95% CI) | CRPS | CRPSS | "
            "cover raw | cover conformal | width |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, row in res["rows"].items():
            ci = row.get("skill_ci")
            skill = _f(row["skill"]) + (f" ({_f(ci[0])}, {_f(ci[1])})" if ci else "")
            lines.append(
                f"| {name} | {skill} | {_f(row['crps'], 4)} | {_f(row['crpss'])} | "
                f"{_f(row.get('cover_raw'))} | {_f(row.get('cover'))} | "
                f"{_f(row.get('width'), 4)} |"
            )
        lines.append("")
    lines += [
        "## Delivery table — paper h6 vs operational D+1",
        "",
        "| source | metric | paper h6 (old ref.) | (a) no NWP | (b) + NWP |",
        "|---|---|---|---|---|",
    ]
    for tech, res in results.items():
        a, b, p = res["rows"]["model_a"], res["rows"]["model_b"], PAPER_H6[tech]
        lines += [
            f"| ne_{tech} | skill vs persistence | {p['skill']:.2f} | "
            f"{_f(a['skill'])} | {_f(b['skill'])} |",
            f"| ne_{tech} | CRPS | {p['crps']:.3f} | {_f(a['crps'], 4)} | "
            f"{_f(b['crps'], 4)} |",
            f"| ne_{tech} | coverage q10–q90 (conformal) | {p['cover']:.3f} | "
            f"{_f(a['cover'])} | {_f(b['cover'])} |",
        ]
    return "\n".join(lines) + "\n"


def _write_seed(tech: str, raw: pd.DataFrame) -> None:
    """Out-of-sample raw quantiles of the production walk-forward: the live seed."""
    seed = calib_seed_path(tech)
    seed.parent.mkdir(parents=True, exist_ok=True)
    cols = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
    write_parquet_atomic(raw[cols].reset_index(drop=True), seed, index=None)


def _multi_frames(
    settings: Settings,
    tech: str,
    nwp: pd.DataFrame,
    extra_all: Mapping[str, pd.DataFrame],
    models: Sequence[str],
    *,
    gen: pd.Series | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Frame + features of the multi-NWP model ``models`` (archive-gap rows dropped)."""
    frame, _, feats = build_frames(
        settings, tech, nwp, gen=gen, extra_nwp={m: extra_all[m] for m in models}
    )
    frame, _ = drop_nwp_gaps(frame, feats, label=f"ne_{tech}")
    return frame, feats


def stage_evaluate(settings: Settings, *, recompute: bool = False) -> str:
    nwp = stage_nwp(settings)
    results: dict[str, dict] = {}
    studies: dict[str, pd.DataFrame] = {}
    slices: dict[str, dict[str, pd.Series]] = {}
    wanted = {m for tech in ("sol", "eol") for m in nwp_extra_models("ne", tech)}
    extra_all = stage_nwp_extra(settings, sorted(wanted)) if wanted else {}
    for tech in ("sol", "eol"):
        frame, feats_a, feats_b = build_frames(settings, tech, nwp)
        logger.info("%s model (a): %d features", tech, len(feats_a))
        start_a = frame["issue_date"].min()
        raw_a = cached_walk_forward(
            settings, f"{tech}_a", frame, feats_a, start_a, recompute=recompute
        )
        logger.info("%s model (b): %d features", tech, len(feats_b))
        raw_gfs = cached_walk_forward(
            settings, f"{tech}_b", frame, feats_b, NWP_TRAIN_START, recompute=recompute
        )
        models = nwp_extra_models("ne", tech)
        preds = {"model_a": conformalize(raw_a, make_calibrator(CALIBRATOR[tech]))}
        raw_b = raw_gfs
        if models:  # production = GFS + the promoted extras; GFS-only is the reference
            frame_x, feats_x = _multi_frames(settings, tech, nwp, extra_all, models)
            logger.info("%s model (b, %s): %d features", tech, models, len(feats_x))
            raw_b = cached_walk_forward(
                settings,
                f"{tech}_b_mnwp",
                frame_x,
                feats_x,
                NWP_TRAIN_START,
                recompute=recompute,
            )
        preds["model_b"] = conformalize(raw_b, make_calibrator(CALIBRATOR[tech]))
        if models:
            preds["model_b_gfs"] = conformalize(
                raw_gfs, make_calibrator(CALIBRATOR[tech])
            )
        _write_seed(tech, raw_b)
        results[tech] = score(tech, frame, preds)
        studies[tech] = calibration_study(tech, raw_b)
        slices[tech] = coverage_slices(
            tech, conformalize(raw_b, make_calibrator("current"))
        )
    report = "\n".join(
        [render(results), render_calibration(studies, slices), ASSUMPTIONS]
    )
    out = Path("docs") / "results" / "operational_d1.md"
    out.write_text(report)
    logger.info("wrote %s", out)
    return report


def stage_refit(
    settings: Settings,
    *,
    month: pd.Timestamp | None = None,
    models_dir: Path = MODELS_DIR,
    archive_dir: Path | None = None,
    force_promote: bool = False,
) -> None:
    """Monthly production refit of model (b) on data up to the previous month.

    Each artifact passes the promotion gate (``refit_artifact``) before it replaces
    the active one; ``force_promote`` overrides a rejection (recorded in the meta).

    A tech promoted to the multi-NWP model (``nwp_variants.json``) gets two artifacts:
    ``<tech>.json.gz`` (GFS + extras, ``meta["nwp_extra"]``) and ``<tech>_gfs.json.gz``,
    the GFS-only twin the daily issue falls back to when a live extra run is missing.
    """
    if month is None:
        today = pd.Timestamp.now(tz="America/Fortaleza").tz_localize(None)
        month = today.normalize().replace(day=1)
    nwp = stage_nwp(settings)
    wanted = {m for tech in ("sol", "eol") for m in nwp_extra_models("ne", tech)}
    extra_all = stage_nwp_extra(settings, sorted(wanted)) if wanted else {}
    for tech in ("sol", "eol"):
        gen = load_store_generation(tech)
        models = nwp_extra_models("ne", tech)
        variants = [(False, models), *([(True, ())] if models else [])]
        for fallback, used in variants:
            if used:
                frame, feats_b = _multi_frames(
                    settings, tech, nwp, extra_all, used, gen=gen
                )
            else:
                frame, _, feats_b = build_frames(settings, tech, nwp, gen=gen)
            model = fit_month_model(frame, feats_b, NWP_TRAIN_START, month)
            meta = {
                "tech": tech,
                "model": "b (LGBM quantile + "
                + ("GFS + IFS + ICON" if used else "GFS")
                + " previous-runs NWP)",
                "nwp_extra": list(used),
                "issue_month": str(month.date()),
                "trained_through": str(obs_cutoff(month)),
                "train_start": str(NWP_TRAIN_START.date()),
                "calibrator": CALIBRATOR[tech],
                "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
            }
            name = f"{tech}_gfs" if fallback else tech
            refit_artifact(
                model,
                meta,
                models_dir / f"{name}.json.gz",
                archive_dir or models_dir / "archive",
                name,
                frame=frame,
                fit_shadow=partial(fit_month_model, frame, feats_b, NWP_TRAIN_START),
                month=month,
                tech=tech,
                seed_path=calib_seed_path(tech),
                force=force_promote,
            )


def stage_bootstrap(settings: Settings) -> None:
    """One-time: compact ONS store + calibrator seed from the backtest cache."""
    OPERATIONAL_DIR.mkdir(parents=True, exist_ok=True)
    store = None
    for tech in ("sol", "eol"):
        series = load_generation(settings, tech).rename(f"ne_{tech}")
        store = series.to_frame() if store is None else store.join(series, how="outer")
        name = f"{tech}_b_mnwp" if nwp_extra_models("ne", tech) else f"{tech}_b"
        preds = pd.read_parquet(
            settings.processed_dir / f"operational_d1_preds_{name}.parquet"
        )
        seed = preds[["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]]
        write_parquet_atomic(
            seed.reset_index(drop=True), calib_seed_path(tech), index=None
        )
        logger.info("seed %s: %d rows", calib_seed_path(tech), len(seed))
    assert store is not None
    write_parquet_atomic(
        store.rename_axis("timestamp").reset_index(), ONS_STORE, index=None
    )
    logger.info("store %s: %d hours, last %s", ONS_STORE, len(store), store.index.max())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("ons", "nwp", "evaluate", "all", "bootstrap", "refit"),
        default="all",
    )
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="--stage refit: promote the candidates even if the gate rejects them",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="recompute cached walk-forward preds (not --stage refit)",
    )
    # Old spelling of --recompute, kept for scripts; hidden so it is not
    # mistaken for ``--stage refit`` (the monthly production refit).
    parser.add_argument(
        "--refit", dest="recompute", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    if args.stage in ("ons", "all"):
        stage_ons(settings)
    if args.stage == "nwp":
        nwp = stage_nwp(settings)
        nulls = nwp.isna().mean().round(3)
        logger.info("NWP rows %d; null share:\n%s", len(nwp), nulls)
    if args.stage == "bootstrap":
        stage_bootstrap(settings)
    if args.stage == "refit":
        stage_refit(settings, force_promote=args.force_promote)
    if args.stage in ("evaluate", "all"):
        print(stage_evaluate(settings, recompute=args.recompute))
    return 0


if __name__ == "__main__":
    sys.exit(main())
