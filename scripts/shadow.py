#!/usr/bin/env python
"""Shadow forecasts: variants issued and locked with production, never served.

A *variant* (``config/shadow.toml``) is a candidate forecast built in the SAME run as
the production issue, from the SAME input snapshot (``replay_inputs``) and the same raw
model output, and written once to
``data/forecasts/shadow/<variant>/D+1_<D>.parquet`` with the production schema plus a
``variant`` column. Nothing public reads that directory (the
site, the digest, the watchdog and the public scoreboard glob ``data/forecasts/D+1_*``,
flat); only the update_manifest lists it and this module's scoreboard reads it.
The watchdog (``scripts/ops_watchdog.py``) only checks that each active variant's
file of the day exists, never a number.

    ne_bias   NE with ``models.d1.recent_bias_correct`` (the plants' recipe: 14 days,
              beta 0.5, per hour) between the model and the conformal calibrator. The
              conformal of the variant recalibrates on ITS residuals, so its history is
              the backtest seed + production logs recomputed with the correction, and,
              for every day the variant has a log, that log (what it really emitted).
    ne_level  NE with the level-scaled conformal (``models.d1.HeteroscedasticMedian``
              + ``level_scale``, variant (a) of docs/results/conformal_level.md, floor
              0.15, no ramp group) and NO bias correction: same raw model output, only
              the calibrator changes. It needs the capacity at issue per row: ``scale``,
              the trailing 365-day peak at the observation cutoff
              (``data.operational``), recomputed here from the snapshot's generation,
              history rows included (it equals the cache's ``scale`` column). Its
              history is the seed + production logs (same raw), and the variant's own
              log where it has one.
    ne_aifs   NE WIND only (techs = ["eol"]): the ECMWF AIFS as a 4th NWP
              (docs/results/aifs_d1.md). It has an artifact of its own,
              ``data/operational/models/shadow/eol_aifs.json.gz`` (production's recipe
              and eol features + the AIFS columns, trained from 2025-02-19; see
              ``scripts/train_shadow.py``), run on the frame built from the snapshot's
              GFS/IFS/ICON/AIFS. The AIFS is fetched once per emission (one grouped
              request set) and recorded in the snapshot; if it is missing or has a
              hole at issue time the variant is NOT issued that day (``::warning::``),
              the NWP is never filled in. Same calibrator as production, on the history
              ``eol_aifs_seed.parquet`` (the experiment's walk-forward raw quantiles of
              this very model; production's history is another model's and is not used)
              + the variant's own logs.

    ne_ens    NE WIND only (techs = ["eol"]): production's recipe plus the 12 columns
              of the ECMWF IFS ENS 100 m wind (mean, p10, p90, sd of the 51 members at
              Fortaleza, Mossoro and Caetite) of the dynamical.org
              (docs/results/ne_ifs_ens.md, H76b; descriptive, family = false). Artifact
              of its own, ``shadow/eol_ens.json.gz`` (``scripts/train_shadow.py
              --variant ne_ens``), seed ``eol_ens_seed.parquet`` (arm E of H76a).
              Emitted by :func:`emit_ens` (``shadow.py emit-ens``), NOT by
              ``forecast_daily``: the dynamical.org dependencies are installed only by
              that step. It rebuilds production's issue from its snapshot, reads the
              00 UTC run of D at that moment and logs the 12 columns, the source, the
              run, the store's snapshot and the grid points in the shadow's own log
              (which is also the refit's feature history, ``shadow_ens.history``). No
              complete run of D at the emission: no issue, never filled in later.
              Same calibrator as production on its own history (seed + own logs).

    ne_ens_mos NE WIND only: ``ne_ens`` plus the 5 ``mos_*`` columns of H90 (arm EG of
              docs/results/ne_ens_members.md): the month's power curve (the study's
              monotone LightGBM, carried in the artifact's ``meta["mos_curve"]``)
              applied to each of the 51 members of the same 00 UTC run of D, the three
              sites of a member together; mean, p10, p50, p90 and sd of the 51
              generations. Artifact ``shadow/eol_ens_mos.json.gz`` (``train_shadow.py
              --variant ne_ens_mos``: the H90 cross-fit for the training rows, the
              curve of all the fit rows for the issue month), seed
              ``eol_ens_mos_seed.parquet`` (arm EG's walk-forward). Emitted by
              :func:`emit_ens` with ``ne_ens``, from the same single read of the run;
              its log adds the 5 columns and the 153
              member winds ``w_<site>_<member>`` (the refit's history,
              ``shadow_ens.wind_history``). No complete run: no issue, as ``ne_ens``.

    plan_cut_state NE WIND only (techs = ["eol"], in the Holm family by H81's rule):
              production's recipe plus the 4 columns of the ONS plan of D
              (``plan_ret_h``, ``plan_sin_h``, ``plan_sin_dia``, ``plan_ser_dia``; arm V
              of docs/results/plan_cut_state.md, H81b), by the study's own
              ``plan_columns`` on the live copy ``data/ons_forecast/<D>.csv.xz`` read at
              the emission (inline, with production: the copy of D is committed ~20:30
              of D-1). Absent, or its ``source`` header not D's: the 4 columns NaN, the
              variant still issued (the day counts), never another day nor D+1, never
              filled in. Artifact ``shadow/eol_plan.json.gz``, seed
              ``eol_plan_seed.parquet`` (arm V's walk-forward, cut before ``start``).
              The log adds the 4 columns and the file's identification
              (:data:`PLAN_LOG_COLS`), which a replay reads back; never backfilled.

    ne_wind_combo NE WIND only (techs = ["eol"], DESCRIPTIVE: family = false): arm EV of
              docs/results/ne_wind_combo.md (H82b), production's recipe plus the 12
              IFS ENS columns of ``ne_ens`` and then the 4 plan columns of
              ``plan_cut_state``. Artifact ``shadow/eol_combo.json.gz``, seed
              ``eol_combo_seed.parquet`` (arm EV's walk-forward, cut before
              ``start``). Emitted by :func:`emit_ens` with ``ne_ens``, from the same
              single read of the run (no complete run: no issue); the live copy of the
              plan as ``plan_cut_state`` (absent: the 4 columns NaN, still issued).
              Its log carries ``ne_ens``' columns and the plan's.

    ne_points NE WIND only (techs = ["eol"]): production's recipe plus 9 regional wind
              indices (GFS, IFS, ICON x 3 regions) weighted by the capacity of 18 SIGA
              wind-farm points (docs/results/ne_nwp_points.md, H50). Artifact of its
              own, ``shadow/eol_points.json.gz`` (trained from 2024-03-01, see
              ``scripts/train_shadow.py --variant ne_points``), seed
              ``eol_points_seed.parquet`` (the experiment's walk-forward of arm A). The
              18 points are fetched once per emission and model (one grouped request
              set each, 30 requests, ~540 weighted calls) and recorded in the snapshot
              as ``points:<model>``; with a run missing or a hole at issue time the
              variant is NOT issued that day (``::warning::``), nothing is filled.
              Same calibrator as production on its own history (seed + own logs).

    ne_points_reg_bag NE WIND only (techs = ["eol"], DESCRIPTIVE: family = false):
              ne_points' recipe with H98's regularization R (colsample_bytree 0.7,
              min_child_samples 40) at the 8 seeds 0..7, the 1/8 mean of their
              quantiles, each row sorted (docs/results/ne_points_reg_bag.md, H103).
              Artifact ``shadow/eol_points_reg_bag.json.gz``: the seed-0 model, with the
              boosters of seeds 1..7 in ``meta["bag_members"]`` (one file: archive,
              rollback by sha and the age check work as for any artifact; see
              :class:`BagModel`); seed ``eol_points_reg_bag_seed.parquet`` (the bag's
              walk-forward over the refit frame, cut the day before ``start``). Reads
              the same snapshot as ne_points (the 18 points' runs are fetched once for
              both); with a run missing or a hole, not issued, as ne_points.

    sol_points NE SOLAR only (techs = ["sol"]): the arm A of
              docs/results/ne_solar_points.md (H53), tested prospectively as H55:
              production's recipe plus 27 regional indices (GHI, next-label GHI and
              cloud of GFS, IFS, ICON x 3 regions) weighted by the capacity of 12 SIGA
              UFV points. Artifact of its own,
              ``shadow/sol_points.json.gz`` (trained from 2024-03-01, see
              ``scripts/train_shadow.py --variant sol_points``), seed
              ``sol_points_seed.parquet`` (the H53 walk-forward of arm A). The 12 points
              are fetched once per emission and model (one grouped request set each,
              30 requests, ~360 weighted calls) and recorded in the snapshot as
              ``sol_points:<model>``; with a run missing or a hole at issue time the
              variant is NOT issued that day (``::warning::``), nothing is filled. Same
              calibrator as production on its own history (seed + own logs). Primary
              metric: the daytime full CRPS (the scoreboard masks ``clearsky_ghi > 0``).

    sol_per_nwp NE SOLAR only (techs = ["sol"]): arm C of docs/results/ne_per_nwp.md
              (H91): the 1/4 mean of the raw quantiles of production's recipe P and of
              three one-NWP models (GFS, IFS, ICON: production's non-NWP features plus
              that model's columns only, ``ne_per_nwp.split_features``), each row
              sorted (``ne_per_nwp.combine``), production's calibrator on top. Artifact
              ``shadow/sol_per_nwp.json.gz``: P, with the three one-NWP models (their
              features and boosters) in ``meta["bag_members"]`` (:class:`BagModel`);
              seed ``sol_per_nwp_seed.parquet`` (arm C's walk-forward over the refit
              frame, cut the day before ``start``). Production's NWPs only: no extra
              fetch, the frame is production's own issue frame.

    ne_bias_hl NE WIND only (techs = ["eol"]): the bias of the raw median estimated per
              (block of 6 target hours x class of the row's own forecast level) over
              the last 60 issue days (D-2 .. D-61, the ONS cut-off), shrunk to the
              global bias of the window, times a beta chosen on the 2025 training year
              (docs/results/ne_bias_hl.md, H60; :func:`hl_bias_correct`). The rest
              is ``ne_bias``: the shift moves q10/q50/q90, the conformal recalibrates on
              the corrected residuals, the variant's own logs replace the recomputed
              history. No model of its own: it fits in this module and the registry.
              ``versus = "ne_bias"`` in the registry adds a second scoreboard cell, the
              variant against ``ne_bias`` instead of production.

    plants_cqr  (``scope = "plants"``) the WIND of the two plants with the per-hour CQR
              calibrator of docs/results/plant_conformal_width.md variant (b) instead of
              the median-residual one: same raw model output, bias correction, ensemble
              mix and stop discount as production, only the calibrator changes
              (pre-registered in docs/results/plants_cqr_shadow.md, H49). Emitted by
              ``forecast_plants.run`` from the plants' snapshot to the same flat
              ``shadow/plants_cqr/D+1_<D>.parquet`` (a variant has one scope, so the
              path needs no scope). Its history is the production calibration history
              (seed + production logs) and, for every day the variant has a log, that
              log. Its primary metric is the interval score; see :func:`scoreboard`.

A shadow can fail (:func:`emit` prints ``::warning::`` and returns): it runs after the
production log is on disk and catches everything.

    python scripts/shadow.py backfill     # shadow for logged issues with a snapshot
    python scripts/shadow.py scoreboard   # docs/results/shadow_scoreboard.md

The scoreboard follows ``config/eval_protocol.toml``: prospective issue days only
(written before their first target hour, all 24 targets published), full CRPS on the
aligned 99-level distribution, DM-HLN on the daily loss differential, Holm over the
active variants x series (the NE aggregates and, for ``scope = "plants"``, each plant),
and "ainda não significativo" below ``promotion.min_days``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tempfile
import tomllib
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import replay_inputs as ri
from operational_d1 import (
    ACI_GAMMA,
    ALPHA,
    CALIBRATOR,
    CONFORMAL_WINDOW,
    LAST_RESORT,
    MODELS_DIR,
    ONS_STORE,
    SUNRISE_HOURS,
    assert_publishable,
    check_model_age,
    make_calibrator,
)

from data import serving
from data.io import write_parquet_once
from data.operational import SCALE_MIN_HOURS, SCALE_WINDOW, obs_cutoff
from data.outages import Outage, apply_outages, fill_outage_defaults
from data.plants import Plant
from evaluation.probabilistic import (
    DENSE_LEVELS,
    aligned_quantiles,
    coverage_rate,
    crps_dense_per_obs,
    dense_walk_forward,
    interval_score,
    realign_to_served,
)
from evaluation.protocol import PROTOCOL_PATH, load_protocol, sha256_of
from evaluation.significance import dm_test_by_day, holm_adjust
from models.d1 import (
    D1QuantileModel,
    HeteroscedasticMedian,
    MondrianMedian,
    block_bootstrap_skill,
    conformalize,
    level_scale,
    recent_bias_correct,
)

logger = logging.getLogger("shadow")

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "config" / "shadow.toml"
FORECAST_DIR = Path("data/forecasts")
SHADOW_SUBDIR = "shadow"
OUT_PATH = ROOT / "docs" / "results" / "shadow_scoreboard.md"
STATUSES = ("active", "retired")
SCOPES = ("ne", "plants")
#: the metric whose DM-HLN p-value a variant puts in the Holm family
PRIMARIES = ("crps", "interval_score")
PLANTS_LOG_DIR = Path("data/forecasts/plants")
TECHS = ("sol", "eol")
# The artifact, seed, archive and cards of the shadow models live one level below the
# production ones (``data/operational/models/shadow/``): nothing that globs the models
# directory flat can pick them up.
SHADOW_MODEL_DIR = "shadow"
AIFS_NWP = "ecmwf_aifs025_single"
AIFS_MODEL = "eol_aifs"
#: variant -> Open-Meteo models its artifact reads (the snapshot must carry them all)
SHADOW_NWP: dict[str, tuple[str, ...]] = {
    "ne_aifs": ("ecmwf_ifs025", "icon_global", AIFS_NWP),
    "ne_points": ("ecmwf_ifs025", "icon_global"),
    "sol_points": ("ecmwf_ifs025", "icon_global"),
    "ne_scale_hl": ("ecmwf_ifs025", "icon_global"),
    "ne_ens": ("ecmwf_ifs025", "icon_global"),  # production's: no extra fetch
    "ne_ens_mos": ("ecmwf_ifs025", "icon_global"),  # production's: no extra fetch
    "ne_points_reg_bag": ("ecmwf_ifs025", "icon_global"),  # ne_points' own
    "sol_per_nwp": ("ecmwf_ifs025", "icon_global"),  # production's: no extra fetch
    "ne_chronos_c9": ("ecmwf_ifs025", "icon_global"),  # the issue frame of its indices
    "plan_cut_state": ("ecmwf_ifs025", "icon_global"),  # production's: no extra fetch
    "ne_wind_combo": ("ecmwf_ifs025", "icon_global"),  # production's: no extra fetch
}
#: variant -> Open-Meteo models of which the snapshot must carry the 18 wind-farm points
#: of docs/results/ne_nwp_points.md (``extra["points:<model>"]``)
SHADOW_POINTS: dict[str, tuple[str, ...]] = {
    "ne_points": ("gfs_global", "ecmwf_ifs025", "icon_global"),
    # the same models: ``wanted_points`` is a set, so the 18 points are fetched once
    "ne_points_reg_bag": ("gfs_global", "ecmwf_ifs025", "icon_global"),
    "ne_chronos_c9": ("gfs_global", "ecmwf_ifs025", "icon_global"),  # H126's covariates
}
POINTS_PREFIX = "points:"
#: the same for the 12 UFV points of ``sol_points`` (docs/results/ne_solar_points.md,
#: H55; ``extra["sol_points:<model>"]``)
SHADOW_SOLAR_POINTS: dict[str, tuple[str, ...]] = {
    "sol_points": ("gfs_global", "ecmwf_ifs025", "icon_global"),
}
SOLAR_POINTS_PREFIX = "sol_points:"
#: variant -> the artifact (``<models>/shadow/<name>.json.gz``) and its seed it runs
SHADOW_ARTIFACT: dict[str, str] = {
    "ne_aifs": AIFS_MODEL,
    "ne_points": "eol_points",
    "sol_points": "sol_points",
    "ne_scale_hl": "eol_scale_hl",
    "ne_ens": "eol_ens",
    "ne_ens_mos": "eol_ens_mos",
    "ne_points_reg_bag": "eol_points_reg_bag",
    "sol_per_nwp": "sol_per_nwp",
    # no artifact (zero-shot, pinned weights): only the seed and the covariate table
    "ne_chronos_c9": "eol_chronos_c9",
    "plan_cut_state": "eol_plan",
    "ne_wind_combo": "eol_combo",
}
#: variant with an artifact (``ne_c9_a_blend``: a seed) of its own -> the one tech it is
#: issued for. Being here does not make a variant servable: the blend's inputs are
#: written after the served log is locked, so ``serve`` would fall back to P for it.
OWN_TECH: dict[str, str] = {
    "ne_aifs": "eol",
    "ne_points": "eol",
    "sol_points": "sol",
    "ne_scale_hl": "eol",
    "ne_ens": "eol",
    "ne_ens_mos": "eol",
    "ne_points_reg_bag": "eol",
    "sol_per_nwp": "sol",
    "ne_chronos_c9": "eol",
    "ne_c9_a_blend": "eol",  # no artifact: the two inputs' logs and seeds
    "plan_cut_state": "eol",
    "ne_wind_combo": "eol",
}
#: ``ne_c9_a_blend`` (docs/results/ne_c9_a_blend_shadow.md, H134): H129's rule, the
#: weight ``BLEND_W`` of C9 on the raw quantiles of the two locked logs of one issue
#: ``BLEND_INPUTS`` = (A, C9); never refit. Its issuer reads those logs, so it gets the
#: forecast root (``build_rows``: the variants of ``READS_SHADOW_LOGS``).
BLEND_INPUTS = ("ne_points", "ne_chronos_c9")
BLEND_W = 0.5
READS_SHADOW_LOGS = frozenset({"ne_c9_a_blend"})
#: NE variants never emitted inline by ``forecast_daily`` (production's step cannot
#: import their live input), only by :func:`emit_ens` in a step of their own, after the
#: production issue: the dynamical.org IFS ENS of ``ne_ens`` (H76b), ``ne_ens_mos``
#: (H90) and ``ne_wind_combo`` (H82b), one read of the run for all
LATE_NE_VARIANTS = frozenset({"ne_ens", "ne_ens_mos", "ne_wind_combo"})
#: NE variants with the 4 columns of the ONS plan of D (docs/results/plan_cut_state.md,
#: H81b), read from the live copy ``data/ons_forecast/<D>.csv.xz`` as it is at the
#: emission (absent, unreadable, or its ``source`` header not D's: the 4 columns NaN,
#: still issued, never filled in), recorded in the log, which a replay reads back; never
#: backfilled
PLAN_VARIANTS = frozenset({"plan_cut_state", "ne_wind_combo"})
#: the identification of the live plan file in the log ("" where there is no file)
PLAN_LOG_COLS = [
    "plan_status",  # ok | missing | unreadable | other_day (header names another day)
    "plan_day",  # the programming day the ``source`` header names
    "plan_source",
    "plan_last_modified",
    "plan_sha256",  # of the file the ONS served (the archive's header)
    "plan_file_sha256",  # of the archived copy read here
]
HISTORY_COLS = ["issue_date", "hour", "target_time", "q0.1", "q0.5", "q0.9"]
# The plants' recipe, copied here on purpose: a change of ``models.d1.WIND_BIAS`` must
# not silently change a variant whose logs are already locked (a test pins it).
NE_BIAS = {"mode": "hour", "k": 14, "beta": 0.5}
# ne_bias_hl (docs/results/ne_bias_hl.md, H60), copied on purpose like NE_BIAS (a test
# pins every value). ``k``/``lam``/``block`` were fixed a priori; ``beta`` and ``cuts``
# (MW, the terciles of the raw q0.5) come from the 2025 training year.
NE_BIAS_HL: dict[str, Any] = {
    "k": 60,
    "lam": 48.0,
    "block": 6,
    "beta": 0.75,
    "cuts": (10439.0, 15127.0),
}
# Floor of ``level_scale`` of ne_level, fixed a priori (docs/results/conformal_level.md)
# (copied on purpose, like NE_BIAS: a test pins it).
LEVEL_FLOOR = 0.15
LABELS = {"sol": "NE solar", "eol": "NE eólica"}
# plants_cqr (docs/results/plants_cqr_shadow.md): the "own grid" CRPS divides each past
# residual by the band the variant delivered, with the edge floor of H48 (c): 2 % of the
# capacity, fixed a priori like the rest.
OWN_GRID_FLOOR = 0.02
COVERAGE_BAND = 0.03  # acceptance: coverage of the 80 % interval in 0.80 +- 0.03
MIN_DAYS_FOR_DM = (
    10  # as scripts/eval_report.py: below this the HAC variance has no support
)
FAR = pd.Timestamp("2100-01-01")


class RegistryError(ValueError):
    """``config/shadow.toml`` is malformed."""


@dataclass(frozen=True)
class Variant:
    name: str
    scope: str
    description: str
    start: pd.Timestamp  # first issue day
    status: str  # active | retired
    techs: tuple[str, ...] = TECHS  # the series it is issued and scored for
    primary: str = "crps"  # the metric of its Holm p-value
    versus: str | None = None  # a second scoreboard cell, against this variant's log
    family: bool = True  # False: scored and shown, but outside the Holm family


def load_registry(path: Path | str = REGISTRY_PATH) -> list[Variant]:
    data = tomllib.loads(Path(path).read_text())
    out: list[Variant] = []
    for i, raw in enumerate(data.get("variant", [])):
        missing = [
            k
            for k in ("name", "scope", "description", "start", "status")
            if k not in raw
        ]
        if missing:
            raise RegistryError(f"variant #{i}: missing {missing}")
        if raw["scope"] not in SCOPES:
            raise RegistryError(
                f"{raw['name']}: scope {raw['scope']!r} not in {SCOPES}"
            )
        if raw["status"] not in STATUSES:
            raise RegistryError(
                f"{raw['name']}: status {raw['status']!r} not in {STATUSES}"
            )
        techs = tuple(raw.get("techs", TECHS))
        if not techs or not set(techs) <= set(TECHS):
            raise RegistryError(f"{raw['name']}: techs {list(techs)} not in {TECHS}")
        primary = raw.get("primary", "crps")
        if primary not in PRIMARIES:
            raise RegistryError(
                f"{raw['name']}: primary {primary!r} not in {PRIMARIES}"
            )
        family = raw.get("family", True)
        if not isinstance(family, bool):
            raise RegistryError(f"{raw['name']}: family {family!r} is not a boolean")
        out.append(
            Variant(
                str(raw["name"]),
                raw["scope"],
                str(raw["description"]),
                pd.Timestamp(str(raw["start"])),
                raw["status"],
                techs,
                primary,
                raw.get("versus"),
                family,
            )
        )
    if len({v.name for v in out}) != len(out):
        raise RegistryError("duplicate variant name")
    by_name = {v.name: v for v in out}
    for v in out:
        if v.versus is not None and not (
            v.versus != v.name
            and v.versus in by_name
            and v.scope == by_name[v.versus].scope == "ne"
        ):
            raise RegistryError(
                f"{v.name}: versus {v.versus!r} must be another declared 'ne' variant"
            )
    return out


def active(
    registry: Sequence[Variant], day: pd.Timestamp, scope: str | None = None
) -> list[Variant]:
    """Variants to issue for ``day``: status active and started (``scope``: only the
    variants of that scope, each emission issues its own)."""
    return [
        v
        for v in registry
        if v.status == "active"
        and v.start <= pd.Timestamp(day)
        and (scope is None or v.scope == scope)
    ]


def shadow_path(day: pd.Timestamp, variant: str, root: Path = FORECAST_DIR) -> Path:
    """``<root>/shadow/<variant>/D+1_<D>.parquet``."""
    return (
        Path(root)
        / SHADOW_SUBDIR
        / variant
        / f"D+1_{pd.Timestamp(day):%Y-%m-%d}.parquet"
    )


def shadow_root_of(log_dir: Path) -> Path:
    """Where ``shadow/`` lives for a plants log directory: ``data/forecasts`` for the
    real log (``data/forecasts/plants``), the directory itself for any other (a replay,
    a test), like ``forecast_plants.inputs_dir_of``."""
    real = PLANTS_LOG_DIR
    return real.parent if Path(log_dir).resolve() == real.resolve() else Path(log_dir)


def warn(message: str) -> None:
    print(f"::warning::{message}", flush=True)
    logger.warning(message)


def wanted_nwp(
    day: pd.Timestamp, registry: Sequence[Variant] | None = None
) -> list[str]:
    """Open-Meteo models the shadow variants active on ``day`` read. Never raises: a
    broken registry only means no extra fetch (``emit`` reports it)."""
    try:
        variants = active(load_registry() if registry is None else registry, day)
    except Exception:  # noqa: BLE001 -- the shadow must never stop the issue
        return []
    return sorted({m for v in variants for m in SHADOW_NWP.get(v.name, ())})


def wanted_points(
    day: pd.Timestamp,
    registry: Sequence[Variant] | None = None,
    table: Mapping[str, tuple[str, ...]] = SHADOW_POINTS,
) -> list[str]:
    """Open-Meteo models of which the variants active on ``day`` read their points
    (``table``: ``SHADOW_POINTS``, the 18 wind farms, or ``SHADOW_SOLAR_POINTS``, the
    12 UFV). Never raises, like :func:`wanted_nwp`."""
    try:
        variants = active(load_registry() if registry is None else registry, day)
    except Exception:  # noqa: BLE001 -- the shadow must never stop the issue
        return []
    return sorted({m for v in variants for m in table.get(v.name, ())})


# --------------------------------------------------------------------------- #
# ne_bias
# --------------------------------------------------------------------------- #


def hl_bias_correct(
    preds: pd.DataFrame,
    capacity: float,
    *,
    k: int = NE_BIAS_HL["k"],
    lam: float = NE_BIAS_HL["lam"],
    beta: float = NE_BIAS_HL["beta"],
    cuts: Sequence[float] = NE_BIAS_HL["cuts"],
    block: int = NE_BIAS_HL["block"],
) -> pd.DataFrame:
    """``ne_bias_hl``: shift q10/q50/q90 by ``beta`` x the bias of the row's cell.

    Same contract as :func:`models.d1.recent_bias_correct` (``preds``: one row per issue
    day and hour, ``issue_date, hour, y, q0.1, q0.5, q0.9``, ``y`` NaN where not yet
    observed; sorted result with the caller's index; quantiles in [0, capacity],
    ordered; the same function serves the daily issue and the backtest). Issue day D
    reads the errors ``y - q0.5`` of the issue days D-2 .. D-k-1 (targets observed at
    the ONS cut-off). A cell is (``block`` target hours) x (class of the row's raw
    q0.5 against ``cuts``, in MW): its bias is ``(S_c + lam m_g) / (N_c + lam)`` with
    ``S_c``, ``N_c`` the sum of errors and the count of the cell in the window and
    ``m_g`` the mean over the whole window (an empty cell takes ``m_g``; an empty
    window shifts nothing).
    Unobserved hours are skipped, never filled."""
    out = preds.sort_values(["issue_date", "hour"])  # keeps the caller's index
    classes = len(cuts) + 1
    level = np.minimum(
        np.digitize(out["q0.5"].to_numpy(float), np.asarray(cuts, float)), classes - 1
    )
    cell = (out["hour"].to_numpy(int) // block) * classes + level
    n_cells = (24 // block) * classes
    day = pd.DatetimeIndex(out["issue_date"])
    pos = np.asarray((day - day.min()).days)
    err = (out["y"] - out["q0.5"]).to_numpy(float)
    seen = np.isfinite(err)
    n_days = int(pos.max()) + 1
    total, count = (np.zeros((n_days, n_cells)) for _ in range(2))
    np.add.at(total, (pos[seen], cell[seen]), err[seen])
    np.add.at(count, (pos[seen], cell[seen]), 1.0)
    # the window of day i is the days i-k-1 .. i-2: prefix sums C[j] = days < j
    prefix = [
        np.vstack([np.zeros(n_cells), np.cumsum(a, axis=0)]) for a in (total, count)
    ]
    i = np.arange(n_days)
    hi, lo = np.clip(i - 1, 0, n_days), np.clip(i - k - 1, 0, n_days)
    s_win, n_win = (c[hi] - c[lo] for c in prefix)
    n_all = n_win.sum(axis=1)
    m_g = np.where(n_all > 0, s_win.sum(axis=1) / np.maximum(n_all, 1.0), 0.0)
    m_cell = (s_win + lam * m_g[:, None]) / (n_win + lam)
    shift = beta * m_cell[pos, cell]
    cols = ["q0.1", "q0.5", "q0.9"]
    moved = np.clip(out[cols].to_numpy(float) + shift[:, None], 0.0, capacity)
    out[cols] = np.sort(moved, axis=1)
    return out


def _ne_bias_corrector(preds: pd.DataFrame, capacity: float) -> pd.DataFrame:
    return recent_bias_correct(preds, capacity, **NE_BIAS)


def _correct(
    prod_history: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    today: pd.DataFrame | None = None,
    corrector: Callable[[pd.DataFrame, float], pd.DataFrame] = _ne_bias_corrector,
) -> pd.DataFrame:
    """``corrector`` (``recent_bias_correct`` for ne_bias) over the production raw
    history (+ today's raw rows, y NaN): the daily issue and the backtest are the same
    function on the whole series."""
    hist = prod_history[HISTORY_COLS].copy()
    hist["y"] = gen.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy()
    both = hist if today is None else pd.concat([hist, today], ignore_index=True)
    return corrector(both.reset_index(drop=True), capacity)


def _as_history(log: pd.DataFrame) -> pd.DataFrame:
    """A forecast log's rows as calibration-history rows (pre-conformal quantiles)."""
    renamed = log.rename(columns={"raw_q10": "q0.1", "q50": "q0.5", "raw_q90": "q0.9"})
    return renamed[HISTORY_COLS]


def own_history(
    tech: str,
    day: pd.Timestamp,
    prod_history: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    own: pd.DataFrame,
    fixed: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The variant's calibration history before ``day``, with ``y``: production's raw
    history recomputed with the correction, except on days the variant has its own log
    (``own``: its earlier log rows), where the log is used as emitted."""
    fixed = _correct(prod_history, gen, capacity) if fixed is None else fixed
    past = fixed[fixed["issue_date"] < day][HISTORY_COLS]
    if len(own):
        mine = _as_history(own[own["tech"] == tech])
        mine = mine[mine["issue_date"] < day]
        past = pd.concat(
            [past[~past["issue_date"].isin(mine["issue_date"])], mine],
            ignore_index=True,
        )
    past = past.drop_duplicates(["issue_date", "hour"], keep="last").copy()
    past["y"] = gen.reindex(pd.DatetimeIndex(past["target_time"])).to_numpy()
    return past.sort_values(["issue_date", "hour"]).reset_index(drop=True)


def _issue_corrected(  # noqa: PLR0913
    corrector: Callable[[pd.DataFrame, float], pd.DataFrame],
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,
    own: pd.DataFrame,
    name: str,
    issued_at: pd.Timestamp | None,
) -> pd.DataFrame:
    prod_rows = prod_rows.reset_index(drop=True)
    today = pd.DataFrame(
        {
            "issue_date": day,
            "hour": prod_rows["hour"].to_numpy(),
            "target_time": prod_rows["target_time"].to_numpy(),
            "y": np.nan,
            **{c: raw[c].to_numpy() for c in ("q0.1", "q0.5", "q0.9")},
        }
    )
    fixed = _correct(prod_history, gen, capacity, today, corrector)
    mine = fixed[fixed["issue_date"] == day].set_index("hour").loc[prod_rows["hour"]]
    today_fixed = pd.DataFrame(
        {
            "issue_date": day,
            "hour": prod_rows["hour"].to_numpy(),
            "target_time": prod_rows["target_time"].to_numpy(),
            "y": np.nan,
            **{c: mine[c].to_numpy() for c in ("q0.1", "q0.5", "q0.9")},
        }
    )
    past = own_history(tech, day, prod_history, gen, capacity, own, fixed)
    calibrated = conformalize(
        pd.concat([past, today_fixed], ignore_index=True),
        make_calibrator(CALIBRATOR[tech]),
    )
    interval = calibrated[calibrated["issue_date"] == day]
    clip = {"lower": 0.0, "upper": capacity}
    out = prod_rows.copy()
    out["q10"] = interval["conf_lo"].clip(**clip).to_numpy()
    out["q50"] = today_fixed["q0.5"].clip(**clip).to_numpy()
    out["q90"] = interval["conf_hi"].clip(**clip).to_numpy()
    out["raw_q10"] = today_fixed["q0.1"].to_numpy()
    out["raw_q90"] = today_fixed["q0.9"].to_numpy()
    if issued_at is not None:
        out["issued_at"] = issued_at
    out["variant"] = name
    assert_publishable(f"{name}/{tech}", out)
    return out


def issue_ne_bias(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,
    own: pd.DataFrame,
    *,
    name: str = "ne_bias",
    issued_at: pd.Timestamp | None = None,
    **_ctx: object,  # inputs/models_dir/model_sha256: only ne_aifs reads them
) -> pd.DataFrame:
    """One tech's rows of the variant: production's rows with the bias-corrected,
    re-calibrated quantiles (``prod_rows``: that tech's production rows; ``raw``: the
    model output before any correction, same order; ``own``: the variant's earlier log
    rows, any tech)."""
    return _issue_corrected(
        _ne_bias_corrector, tech, day, prod_rows, raw, gen, capacity, prod_history,
        own, name, issued_at,
    )  # fmt: skip


def issue_ne_bias_hl(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,
    own: pd.DataFrame,
    *,
    name: str = "ne_bias_hl",
    issued_at: pd.Timestamp | None = None,
    **_ctx: object,
) -> pd.DataFrame:
    """:func:`issue_ne_bias` with the per-cell correction :func:`hl_bias_correct` (the
    history is recomputed with it, too). Same arguments."""
    return _issue_corrected(
        hl_bias_correct, tech, day, prod_rows, raw, gen, capacity, prod_history, own,
        name, issued_at,
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# ne_level
# --------------------------------------------------------------------------- #


def level_calibrator(tech: str) -> HeteroscedasticMedian:
    """Production's calibrator of ``tech`` (same window, alpha, ACI, sunrise hours) with
    the level-scaled score; reads the ``scale`` column of the rows it sees."""
    kw: dict = {"miscoverage": 2 * ALPHA, "gamma": ACI_GAMMA}
    if tech == "sol":
        kw["normalised_hours"] = SUNRISE_HOURS
    return HeteroscedasticMedian(
        CONFORMAL_WINDOW, score_scale=level_scale("scale", LEVEL_FLOOR), **kw
    )


def _scale(gen: pd.Series, days: Sequence[pd.Timestamp]) -> np.ndarray:
    """Trailing 365-day peak of ``gen`` at each issue day's observation cutoff: the
    ``scale`` column of the model frame (``data.operational._daily_features``)."""
    peak = gen.rolling(SCALE_WINDOW, min_periods=SCALE_MIN_HOURS).max()
    unique = pd.DatetimeIndex(pd.Series(days).unique())
    at_cutoff = pd.Series(
        peak.reindex(pd.DatetimeIndex([obs_cutoff(d) for d in unique])).to_numpy(),
        index=unique,
    )
    return at_cutoff.reindex(pd.DatetimeIndex(days)).to_numpy(float)


def issue_ne_level(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,
    own: pd.DataFrame,
    *,
    name: str = "ne_level",
    issued_at: pd.Timestamp | None = None,
    **_ctx: object,
) -> pd.DataFrame:
    """One tech's rows of the variant: production's rows (same median, same raw
    quantiles) with the interval from the level-scaled conformal. Same arguments as
    :func:`issue_ne_bias`."""
    prod_rows = prod_rows.reset_index(drop=True)
    today = pd.DataFrame(
        {
            "issue_date": day,
            "hour": prod_rows["hour"].to_numpy(),
            "target_time": prod_rows["target_time"].to_numpy(),
            "y": np.nan,
            **{c: raw[c].to_numpy() for c in ("q0.1", "q0.5", "q0.9")},
        }
    )
    past = own_history(
        tech, day, prod_history, gen, capacity, own, prod_history[HISTORY_COLS]
    )
    both = pd.concat([past, today], ignore_index=True)
    both["scale"] = _scale(gen, both["issue_date"])
    calibrated = conformalize(both, level_calibrator(tech))
    interval = calibrated[calibrated["issue_date"] == day]
    clip = {"lower": 0.0, "upper": capacity}
    out = prod_rows.copy()
    out["q10"] = interval["conf_lo"].clip(**clip).to_numpy()
    out["q90"] = interval["conf_hi"].clip(**clip).to_numpy()
    if issued_at is not None:
        out["issued_at"] = issued_at
    out["variant"] = name
    assert_publishable(f"{name}/{tech}", out)
    return out


# --------------------------------------------------------------------------- #
# ne_aifs
# --------------------------------------------------------------------------- #


def shadow_seed(variant: str, models_dir: Path | str = MODELS_DIR) -> pd.DataFrame:
    """The calibration history of a variant with a model of its own: the raw
    out-of-sample quantiles of that model (the walk-forward of its experiment), written
    once by train_shadow.py. ``ne_c9_a_blend``: the blend of its two inputs' seeds."""
    if variant in READS_SHADOW_LOGS:
        a, c = (shadow_seed(v, models_dir) for v in BLEND_INPUTS)
        return blend_quantiles(a, c, BLEND_W)
    path = (
        Path(models_dir) / SHADOW_MODEL_DIR / f"{SHADOW_ARTIFACT[variant]}_seed.parquet"
    )
    return pd.read_parquet(path)[HISTORY_COLS]


def aifs_seed(models_dir: Path | str = MODELS_DIR) -> pd.DataFrame:
    """The seed of ne_aifs (walk-forward of docs/results/aifs_d1.md)."""
    return shadow_seed("ne_aifs", models_dir)


BAG_MEMBERS_KEY = "bag_members"


class BagModel:
    """An artifact that carries several seeds of one recipe (``ne_points_reg_bag``,
    docs/results/ne_points_reg_bag.md, H103): the file is the seed-0
    :class:`D1QuantileModel`, and ``meta["bag_members"]`` holds the boosters of the
    other seeds. ``predict`` is the equal-weight mean of the members' quantiles, each
    row then sorted: ``ne_per_nwp.combine``, the operation of the H103 walk-forward
    (a test pins the equality). ``features`` and ``meta`` are the file's, so the age
    check, the log's ``model_sha256`` and the replay by sha see one artifact. A member
    payload may carry its own ``features`` (``sol_per_nwp``, H91: the one-NWP models
    read a subset of the file's columns); without them it reads the file's."""

    def __init__(
        self, members: Sequence[D1QuantileModel], meta: dict[str, Any]
    ) -> None:
        self.members = list(members)
        self.features = self.members[0].features
        self.meta = meta

    @classmethod
    def from_artifact(cls, model: D1QuantileModel) -> D1QuantileModel | BagModel:
        """``model`` itself when it carries no bag; else the bag it carries."""
        payloads = model.meta.get(BAG_MEMBERS_KEY)
        if not payloads:
            return model
        import lightgbm as lgb

        members = [model]
        for payload in payloads:
            member = D1QuantileModel(
                payload.get("features", model.features), quantiles=model.quantiles
            )
            member._models = {
                float(q): lgb.Booster(model_str=text)
                for q, text in payload["boosters"].items()
            }
            members.append(member)
        return cls(members, model.meta)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        preds = [m.predict(frame) for m in self.members]
        cols = list(preds[0].columns)
        weights = np.asarray([1 / len(preds)] * len(preds), float)
        stacked = np.stack([p[cols].to_numpy(float) for p in preds])
        mean = np.sort(np.tensordot(weights, stacked, axes=1), axis=1)
        return pd.DataFrame(mean, index=preds[0].index, columns=cols)


def _shadow_model(
    models_dir: Path,
    day: pd.Timestamp,
    sha256: str | None,
    artifact: str = AIFS_MODEL,
) -> D1QuantileModel | BagModel:
    """The shadow artifact: the active file at an emission, the one whose sha256 the
    log recorded (active or ``shadow/archive``) at a replay."""
    base = Path(models_dir) / SHADOW_MODEL_DIR
    if sha256 is not None:
        found = ri.load_by_sha(base, base / "archive", (artifact,), sha256)[0]
        return BagModel.from_artifact(found)
    model = D1QuantileModel.load(base / f"{artifact}.json.gz")
    # ponytail: no monthly refit of the shadow yet; after 2 months this refuses (as
    # production does), so run `scripts/train_shadow.py --month <1st>` every month.
    check_model_age(artifact, model.meta["trained_through"], day)
    return BagModel.from_artifact(model)


def _assert_frame(
    name: str,
    frame: pd.DataFrame,
    model: D1QuantileModel,
    prod_rows: pd.DataFrame,
    allow_nan: Sequence[str] = (),
) -> None:
    """Nothing is issued from a frame with a missing or NaN feature, or whose hours are
    not production's. ``allow_nan``: features NaN by the variant's own rule (the plan
    columns of a day without the live copy, H81b), read natively by LightGBM."""
    missing = [f for f in model.features if f not in frame.columns]
    checked = [f for f in model.features if f not in allow_nan]
    nan = frame[checked].isna().any() if not missing else None
    if missing or nan.any():
        bad = missing or list(nan[nan].index)[:4]
        raise RuntimeError(f"{name}: NaN/missing features {bad} -- not issuing")
    if not (frame["hour"].to_numpy() == prod_rows["hour"].to_numpy()).all():
        raise RuntimeError(f"{name}: frame hours differ from production's")


def _issue_own_model(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    own: pd.DataFrame,
    *,
    name: str,
    build: Callable[[D1QuantileModel], pd.DataFrame],
    issued_at: pd.Timestamp | None,
    models_dir: Path,
    model_sha256: str | None,
    allow_nan: Sequence[str] = (),
) -> pd.DataFrame:
    """One tech's rows of a variant that has an artifact and a seed of its own:
    the artifact on the frame ``build(model)`` makes from the snapshot, production's
    calibrator on the variant's own history. ``build`` raises (so nothing is written)
    when the snapshot lacks an input the artifact reads."""
    import forecast_daily as fd

    if tech != OWN_TECH[name]:
        raise ValueError(f"{name}: {OWN_TECH[name]} only, not {tech!r}")
    model = _shadow_model(models_dir, day, model_sha256, SHADOW_ARTIFACT[name])
    frame = build(model)
    prod_rows = prod_rows.reset_index(drop=True)
    _assert_frame(name, frame, model, prod_rows, allow_nan)
    mine = model.predict(frame)
    today = pd.DataFrame(
        {
            "issue_date": day,
            "hour": frame["hour"].to_numpy(),
            "target_time": frame["target_time"].to_numpy(),
            "y": np.nan,
            **{c: mine[c].to_numpy() for c in ("q0.1", "q0.5", "q0.9")},
        }
    )
    seed = shadow_seed(name, models_dir)
    past = own_history(tech, day, seed, gen, capacity, own, seed)
    calibrated = conformalize(
        pd.concat([past, today], ignore_index=True),
        make_calibrator(CALIBRATOR[tech]),
    )
    interval = calibrated[calibrated["issue_date"] == day]
    clip = {"lower": 0.0, "upper": capacity}
    out = prod_rows.copy()
    out["q10"] = interval["conf_lo"].clip(**clip).to_numpy()
    out["q50"] = mine["q0.5"].clip(**clip).to_numpy()
    out["q90"] = interval["conf_hi"].clip(**clip).to_numpy()
    out["raw_q10"] = mine["q0.1"].to_numpy()
    out["raw_q90"] = mine["q0.9"].to_numpy()
    out["nwp_version"] = fd.nwp_version_of(frame)
    out["model_sha256"] = model.meta["sha256"]
    out["model_trained_through"] = model.meta["trained_through"]
    out["served_by"] = "shadow"
    if issued_at is not None:
        out["issued_at"] = issued_at
    out["variant"] = name
    assert_publishable(f"{name}/{tech}", out)
    return out


def issue_ne_aifs(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "ne_aifs",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """One tech's rows (wind) of the variant: the AIFS model on the snapshot's frame,
    production's calibrator on the shadow's own history. Raises (so nothing is written)
    when the snapshot lacks any NWP the artifact reads or the frame has a hole. Nothing
    here is AIFS-specific (the NWPs are the artifact's ``nwp_extra``): ``sol_per_nwp``
    issues through it too, on production's own NWPs."""
    import forecast_daily as fd

    def build(model: D1QuantileModel) -> pd.DataFrame:
        wanted = list(model.meta["nwp_extra"])
        extra = {m: inputs.extra.get(m) for m in wanted}
        absent = [m for m, f in extra.items() if f is None]
        if absent:
            raise RuntimeError(
                f"{name}: {absent} absent from the snapshot (fetch failed)"
            )
        return fd.issue_frame(tech, day, gen, inputs.nwp, inputs.oni, extra)

    return _issue_own_model(
        tech, day, prod_rows, gen, capacity, own, name=name, build=build,
        issued_at=issued_at, models_dir=models_dir, model_sha256=model_sha256,
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# ne_ens (docs/results/ne_ifs_ens.md, H76b): the 12 IFS ENS columns of the dynamical.org
# --------------------------------------------------------------------------- #


def issue_ne_ens(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "ne_ens",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """One tech's rows (wind) of the variant: production's recipe plus the 12 columns of
    the 00 UTC run of D (``inputs.ens``, :class:`shadow_ens.WithEns`: read at the
    emission, or from the log at a replay), production's calibrator on the variant's own
    history. Without the run there is no ``inputs.ens``: raises, nothing is written and
    nothing is filled in. The log carries the 12 columns, the source, the run, the
    store's snapshot and the grid points."""
    return _issue_ens(
        tech, day, prod_rows, gen, capacity, own, name=name, issued_at=issued_at,
        inputs=inputs, models_dir=models_dir, model_sha256=model_sha256, mos=False,
    )  # fmt: skip


def issue_ne_ens_mos(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "ne_ens_mos",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """``ne_ens_mos`` (docs/results/ne_ens_members.md, H90, arm EG):
    :func:`issue_ne_ens` plus the 5 ``mos_*`` columns, the artifact's curve of the
    month applied to the 51 member winds of the same run (``inputs.ens.winds``). The
    log adds the 5 columns and the member winds ``w_<site>_<member>``. No run, or a run
    without member winds: raises, nothing is written."""
    return _issue_ens(
        tech, day, prod_rows, gen, capacity, own, name=name, issued_at=issued_at,
        inputs=inputs, models_dir=models_dir, model_sha256=model_sha256, mos=True,
    )  # fmt: skip


def issue_ne_wind_combo(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "ne_wind_combo",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """``ne_wind_combo`` (docs/results/ne_wind_combo.md, H82b, arm EV): production's
    recipe plus the 12 columns of the same run as ``ne_ens`` (``inputs.ens``) and the
    4 plan columns of D (the live copy, as ``plan_cut_state``). No run: raises, nothing
    is written. The run but no live copy of D: issued with the 4 columns NaN. The log
    carries ``ne_ens``' columns and the plan's."""
    return _issue_ens(
        tech, day, prod_rows, gen, capacity, own, name=name, issued_at=issued_at,
        inputs=inputs, models_dir=models_dir, model_sha256=model_sha256, mos=False,
        plan=True,
    )  # fmt: skip


def _issue_ens(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    gen: pd.Series,
    capacity: float,
    own: pd.DataFrame,
    *,
    name: str,
    issued_at: pd.Timestamp | None,
    inputs: Any,  # noqa: ANN401 -- shadow_ens.WithEns (or a snapshot without the run)
    models_dir: Path,
    model_sha256: str | None,
    mos: bool,
    plan: bool = False,
) -> pd.DataFrame:
    """``plan``: ``ne_wind_combo`` (H82b), the 4 plan columns of D after the 12 (the
    live copy at the emission, NaN without it: still issued, with the run)."""
    import forecast_daily as fd
    import shadow_ens as se

    ens = getattr(inputs, "ens", None)
    logged: dict[str, pd.DataFrame] = {}
    got: dict[str, PlanInput] = {}

    def build(model: D1QuantileModel) -> pd.DataFrame:
        if ens is None:
            raise RuntimeError(f"{name}: no live run of D (not issuing; no fill-in)")
        if mos and ens.winds is None:
            raise RuntimeError(f"{name}: no member winds of the run (not issuing)")
        wanted = list(model.meta["nwp_extra"])
        extra = {m: inputs.extra.get(m) for m in wanted}
        absent = [m for m, f in extra.items() if f is None]
        if absent:
            raise RuntimeError(
                f"{name}: {absent} absent from the snapshot (fetch failed)"
            )
        frame = fd.issue_frame(tech, day, gen, inputs.nwp, inputs.oni, extra)
        cols = ens.columns.set_index("hour").reindex(frame["hour"])
        for c in se.ens_cols():
            frame[c] = cols[c].to_numpy(float)
        if mos:
            at = pd.Index(ens.columns["hour"]).get_indexer(frame["hour"])
            if (at < 0).any():
                raise RuntimeError(f"{name}: target hours without member winds")
            winds = ens.winds[at]
            g = se.mos_frame(se.curve_of(model), winds, frame["hour"].to_numpy(int))
            for c in se.mos_cols():
                frame[c] = g[c].to_numpy(float)
            logged["mos"] = g.assign(hour=frame["hour"].to_numpy()).set_index("hour")
            logged["winds"] = (
                pd.DataFrame(winds.reshape(len(winds), -1), columns=se.wind_cols())
                .assign(hour=frame["hour"].to_numpy())
                .set_index("hour")
            )
        return _attach_plan(frame, day, inputs, got) if plan else frame

    out = _issue_own_model(
        tech, day, prod_rows, gen, capacity, own, name=name, build=build,
        issued_at=issued_at, models_dir=models_dir, model_sha256=model_sha256,
        allow_nan=plan_cols() if plan else (),
    )  # fmt: skip
    cols = ens.columns.set_index("hour").loc[out["hour"], se.ens_cols()]
    for c in se.ens_cols():
        out[c] = cols[c].to_numpy(float)
    if mos:
        extra_cols = pd.concat([logged["mos"], logged["winds"]], axis=1)
        out = pd.concat(
            [out, extra_cols.loc[out["hour"]].reset_index(drop=True)], axis=1
        )
    for c, v in ens.log_values().items():
        out[c] = v
    return _log_plan(out, got["plan"]) if plan else out


# --------------------------------------------------------------------------- #
# plan_cut_state (docs/results/plan_cut_state.md, H81b): the 4 columns of the ONS plan
# of D, from the live copy data/ons_forecast/<D>.csv.xz as it is at the emission
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PlanInput:
    """What the issue reads: the 4 columns per target hour (``hour`` + the study's
    ``COLS``) and the live file they came from (the log columns :data:`PLAN_LOG_COLS`;
    "" where there is no file)."""

    columns: pd.DataFrame
    status: str  # ok | missing | unreadable | other_day
    day: str
    source: str
    last_modified: str
    sha256: str
    file_sha256: str

    def log_values(self) -> dict[str, str]:
        values = (
            self.status,
            self.day,
            self.source,
            self.last_modified,
            self.sha256,
            self.file_sha256,
        )
        return dict(zip(PLAN_LOG_COLS, values, strict=True))


class WithPlan:
    """The snapshot (or :class:`shadow_ens.WithEns`) plus the plan input a replay
    reads back from the log."""

    def __init__(self, inputs: Any, plan: PlanInput) -> None:  # noqa: ANN401
        self._inputs = inputs
        self.plan = plan

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(self._inputs, name)


def _plan_module():  # noqa: ANN202 -- the study owns the columns, the reader, the mapping
    return _experiment_module("plan_cut_state")


def plan_cols() -> list[str]:
    return list(_plan_module().COLS)


def plan_input(day: pd.Timestamp, scale: float) -> PlanInput:
    """At the emission, the live copy of day D and no other, through the study's own
    ``plan_columns(..., "live")`` (the NE wind points of the frozen mapping, ``scale``
    of D as the capacity of the 1 % floor). No file: the 4 columns NaN ("missing"); a
    file that cannot be read (not xz, cut short, not the archive's table): NaN
    ("unreadable", its sha256 kept), the pre-registration's "sem ela"
    (plan_cut_state.md, "Dado ao vivo"); a ``source`` header that does not name D: NaN
    ("other_day"). Never another day's plan, never D+1's."""
    import hashlib
    import lzma

    pcs = _plan_module()
    day = pd.Timestamp(day)
    path = pcs.live_path(day)
    if not path.exists():  # checked first: a copy written meanwhile is not read
        nan = pd.DataFrame({"hour": np.arange(24), **dict.fromkeys(pcs.COLS, np.nan)})
        return PlanInput(nan, "missing", "", "", "", "", "")
    blob = path.read_bytes()
    serie = pcs.Serie("ne_eol", pcs.ne_codes("eol"), float(scale))
    try:
        got, has = pcs.plan_columns([day], {"ne_eol": serie}, "live")
        meta, _ = pcs.read_day(path)
    except (lzma.LZMAError, EOFError, ValueError, KeyError):  # ValueError: decode, csv
        nan = pd.DataFrame({"hour": np.arange(24), **dict.fromkeys(pcs.COLS, np.nan)})
        sha = hashlib.sha256(blob).hexdigest()
        return PlanInput(nan, "unreadable", "", "", "", "", sha)
    source = meta.get("source", "")
    named = re.search(r"PROGRAMACAO_X_PREVISAO_(\d{4})_(\d{2})_(\d{2})\.csv$", source)
    return PlanInput(
        got["ne_eol"][["hour", *pcs.COLS]].reset_index(drop=True),
        "ok" if bool(has[day]) else "other_day",
        "-".join(named.groups()) if named else "",
        source,
        meta.get("last_modified", ""),
        meta.get("sha256", ""),
        hashlib.sha256(blob).hexdigest(),
    )


def plan_from_log(logged: pd.DataFrame) -> PlanInput:
    """The plan input as the log recorded it (a replay never reads the file)."""
    first = logged.iloc[0]
    return PlanInput(
        logged[["hour", *plan_cols()]].reset_index(drop=True),
        *(str(first[c]) for c in PLAN_LOG_COLS),
    )


def _attach_plan(
    frame: pd.DataFrame,
    day: pd.Timestamp,
    inputs: Any,  # noqa: ANN401 -- the snapshot, WithEns or WithPlan
    got: dict[str, PlanInput],
) -> pd.DataFrame:
    """The 4 columns of the plan of D on the issue frame: the log's at a replay
    (``inputs.plan``), else the live copy read now with the frame's ``scale`` of D."""
    plan = getattr(inputs, "plan", None)
    if plan is None:
        scale = frame["scale"].unique()
        if len(scale) != 1:
            raise RuntimeError(f"issue frame of {day:%Y-%m-%d} has no single scale")
        plan = plan_input(day, float(scale[0]))
    got["plan"] = plan
    cols = plan.columns.set_index("hour").reindex(frame["hour"])
    for c in plan_cols():
        frame[c] = cols[c].to_numpy(float)
    return frame


def _log_plan(out: pd.DataFrame, plan: PlanInput) -> pd.DataFrame:
    cols = plan.columns.set_index("hour").reindex(out["hour"])
    for c in plan_cols():
        out[c] = cols[c].to_numpy(float)
    for c, v in plan.log_values().items():
        out[c] = v
    return out


def _snapshot_frame(
    name: str,
    tech: str,
    day: pd.Timestamp,
    gen: pd.Series,
    inputs: Any,  # noqa: ANN401
    model: D1QuantileModel,
) -> pd.DataFrame:
    """Production's issue frame from the snapshot with the NWPs the artifact reads;
    raises when the snapshot lacks one (the fetch failed)."""
    import forecast_daily as fd

    extra = {m: inputs.extra.get(m) for m in model.meta["nwp_extra"]}
    absent = [m for m, f in extra.items() if f is None]
    if absent:
        raise RuntimeError(f"{name}: {absent} absent from the snapshot (fetch failed)")
    return fd.issue_frame(tech, day, gen, inputs.nwp, inputs.oni, extra)


def issue_plan_cut_state(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "plan_cut_state",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """One tech's rows (wind) of the variant: production's recipe plus the 4 plan
    columns of D (arm V of H81a), production's calibrator on the variant's own history.
    The plan columns may be NaN (no live copy of D at the emission): the variant is
    still issued. The log carries the 4 columns and the file's identification."""
    got: dict[str, PlanInput] = {}

    def build(model: D1QuantileModel) -> pd.DataFrame:
        frame = _snapshot_frame(name, tech, day, gen, inputs, model)
        return _attach_plan(frame, day, inputs, got)

    out = _issue_own_model(
        tech, day, prod_rows, gen, capacity, own, name=name, build=build,
        issued_at=issued_at, models_dir=models_dir, model_sha256=model_sha256,
        allow_nan=plan_cols(),
    )  # fmt: skip
    return _log_plan(out, got["plan"])


# --------------------------------------------------------------------------- #
# ne_scale_hl (docs/results/ne_scale_hl.md, H67): descriptive, outside the Holm family
# --------------------------------------------------------------------------- #


def _experiment_module(name: str):  # noqa: ANN202 -- the experiment owns its constants
    """``scripts/experiments/<name>.py`` imported on demand (it pulls the experiment
    harness, which the emission does not)."""
    import importlib
    import sys

    path = str(Path(__file__).resolve().parent / "experiments")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(name)


def scale_hl_corrector(preds: pd.DataFrame, capacity: float) -> pd.DataFrame:
    """:func:`hl_bias_correct` with the cuts and beta that ``ne_scale_hl`` chose on the
    2025 training (``ne_scale_hl.FROZEN``, read from the experiment, never copied); K,
    lambda and the hour block are the H60's defaults."""
    fixed = _experiment_module("ne_scale_hl").frozen()
    return hl_bias_correct(preds, capacity, cuts=fixed["cuts"], beta=fixed["beta"])


def scale_hl_history(seed: pd.DataFrame, own: pd.DataFrame, tech: str) -> pd.DataFrame:
    """The raw history the correction of ``ne_scale_hl`` reads: the constant-scale
    model's walk-forward ``seed`` on the days the variant has no log, and the raw
    columns of its own log (``base_q10/50/90``, before the correction) on the days it
    has one."""
    mine = own[own["tech"] == tech] if len(own) else own
    if not len(mine):
        return seed[HISTORY_COLS].copy()
    logged = mine.rename(
        columns={"base_q10": "q0.1", "base_q50": "q0.5", "base_q90": "q0.9"}
    )[HISTORY_COLS]
    kept = seed[~seed["issue_date"].isin(logged["issue_date"])][HISTORY_COLS]
    return pd.concat([kept, logged], ignore_index=True)


def issue_ne_scale_hl(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "ne_scale_hl",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """One tech's rows (wind) of the variant: the production recipe with ``scale`` set
    to the artifact's constant (``meta["scale_const"]``), then the H60 per-cell
    correction on its raw median and production's calibrator on the corrected
    history. The raw quantiles, the constant and production's own scale go to the log,
    so that the correction and the scoreboard can be replayed from it. Raises (so
    nothing is written) when the snapshot lacks an NWP the artifact reads or the
    frame has a hole."""
    import forecast_daily as fd

    if tech != OWN_TECH[name]:
        raise ValueError(f"{name}: {OWN_TECH[name]} only, not {tech!r}")
    model = _shadow_model(models_dir, day, model_sha256, SHADOW_ARTIFACT[name])
    wanted = list(model.meta["nwp_extra"])
    extra = {m: inputs.extra.get(m) for m in wanted}
    absent = [m for m, f in extra.items() if f is None]
    if absent:
        raise RuntimeError(f"{name}: {absent} absent from the snapshot (fetch failed)")
    frame = fd.issue_frame(tech, day, gen, inputs.nwp, inputs.oni, extra)
    prod_rows = prod_rows.reset_index(drop=True)
    _assert_frame(name, frame, model, prod_rows)
    const = float(model.meta["scale_const"])
    mine = model.predict(frame.assign(scale=const))
    history = scale_hl_history(shadow_seed(name, models_dir), own, tech)
    out = _issue_corrected(
        scale_hl_corrector, tech, day, prod_rows, mine, gen, capacity, history, own,
        name, issued_at,
    )  # fmt: skip
    out["base_q10"] = mine["q0.1"].to_numpy()
    out["base_q50"] = mine["q0.5"].to_numpy()
    out["base_q90"] = mine["q0.9"].to_numpy()
    out["c_fit"] = const
    out["scale_prod"] = frame["scale"].to_numpy(float)
    out["nwp_version"] = fd.nwp_version_of(frame)
    out["model_sha256"] = model.meta["sha256"]
    out["model_trained_through"] = model.meta["trained_through"]
    out["served_by"] = "shadow"
    return out


# --------------------------------------------------------------------------- #
# ne_points (docs/results/ne_nwp_points.md, H50)
# --------------------------------------------------------------------------- #


def _points_module():  # noqa: ANN202 -- the experiment module owns POINTS and the index
    """``scripts/experiments/ne_nwp_points.py`` (pinned points, ``regional_index``),
    imported on demand: it pulls the experiment harness, which the emission does not."""
    import sys

    path = str(Path(__file__).resolve().parent / "experiments")
    if path not in sys.path:
        sys.path.insert(0, path)
    import ne_nwp_points

    return ne_nwp_points


def point_locations() -> list:
    """The 18 points of ``ne_points`` as ``Location`` objects (what the fetch asks)."""
    return _points_module().locations()


def point_indices(extra: Mapping[str, pd.DataFrame | None]) -> dict[str, pd.DataFrame]:
    """``{model: regional index frame}`` from the snapshot's ``points:<model>`` frames;
    raises when one is absent (fetch failed): the variant is then not issued."""
    pts = _points_module()
    out = {}
    for model in pts.MODELS:
        frame = extra.get(f"{POINTS_PREFIX}{model}")
        if frame is None:
            raise RuntimeError(
                f"ne_points: {POINTS_PREFIX}{model} absent (fetch failed)"
            )
        out[model] = pts.regional_index(frame)
    return out


def issue_ne_points(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "ne_points",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """One tech's rows (wind) of the variant: production's recipe plus the 9 regional
    wind indices of the 18 SIGA wind-farm points, from the snapshot's live runs of the
    points (never filled: a missing run or a hole means no row today)."""
    import forecast_daily as fd

    pts = _points_module()

    def build(model: D1QuantileModel) -> pd.DataFrame:
        wanted = list(model.meta["nwp_extra"])
        extra = {m: inputs.extra.get(m) for m in wanted}
        absent = [m for m, f in extra.items() if f is None]
        if absent:
            raise RuntimeError(
                f"{name}: {absent} absent from the snapshot (fetch failed)"
            )
        idx = point_indices(inputs.extra)
        return fd.issue_frame(
            tech, day, gen, inputs.nwp, inputs.oni, extra, specs=pts.index_specs(idx)
        )

    return _issue_own_model(
        tech, day, prod_rows, gen, capacity, own, name=name, build=build,
        issued_at=issued_at, models_dir=models_dir, model_sha256=model_sha256,
    )  # fmt: skip


def blend_quantiles(a: pd.DataFrame, c: pd.DataFrame, w: float) -> pd.DataFrame:
    """``w * c + (1 - w) * a`` on the raw quantiles of the (issue_date, hour) rows both
    have (H129's ``blend``), each row sorted so the quantiles never cross; the
    target_time must agree."""
    q = ["q0.1", "q0.5", "q0.9"]
    m = a[HISTORY_COLS].merge(
        c[HISTORY_COLS], on=["issue_date", "hour"], suffixes=("_a", "_c")
    )
    tt_a, tt_c = (pd.DatetimeIndex(m[f"target_time_{k}"]) for k in ("a", "c"))
    if not (tt_a == tt_c).all():
        raise ValueError("blend: the two inputs disagree on target_time")
    mixed = w * m[[f"{x}_c" for x in q]].to_numpy(float) + (1.0 - w) * m[
        [f"{x}_a" for x in q]
    ].to_numpy(float)
    out = m[["issue_date", "hour", "target_time_a"]].rename(
        columns={"target_time_a": "target_time"}
    )
    out[q] = np.sort(mixed, axis=1)
    return out.sort_values(["issue_date", "hour"]).reset_index(drop=True)


def issue_ne_c9_a_blend(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not an input
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "ne_c9_a_blend",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,  # noqa: ARG001 -- it reads the two logs, not the snapshot
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,  # noqa: ARG001 -- no model
    shadow_root: Path = FORECAST_DIR,
) -> pd.DataFrame:
    """``ne_c9_a_blend`` (docs/results/ne_c9_a_blend_shadow.md, H134): H129's blend of
    the raw quantiles of the ``ne_points`` and ``ne_chronos_c9`` logs of ``day``, then
    production's calibrator on the blend's seed plus its own logs. Nothing is invented:
    a missing input log, other hours, a NaN quantile or an input issued after this
    clock raises (so no row is written)."""
    if tech != OWN_TECH[name]:
        raise ValueError(f"{name}: {OWN_TECH[name]} only, not {tech!r}")
    prod_rows = prod_rows.sort_values("hour").reset_index(drop=True)
    clock = pd.Timestamp(
        issued_at if issued_at is not None else prod_rows["issued_at"].max()
    )
    if pd.isna(clock):  # NaT > t is False: no clock would let any input in
        raise RuntimeError(f"{name}: no issue clock (NaT)")
    logs, shas = {}, []
    for v in BLEND_INPUTS:
        path = shadow_path(day, v, shadow_root)
        if not path.exists():
            raise RuntimeError(f"{name}: no {v} log for {day:%Y-%m-%d}")
        log = pd.read_parquet(path)
        log = log[log["tech"] == tech].sort_values("hour").reset_index(drop=True)
        stamps = pd.to_datetime(log["issued_at"])
        if stamps.isna().any() or stamps.max() > clock:  # max() skips NaT
            raise RuntimeError(f"{name}: the {v} log has no clock or a later one")
        if not (log["hour"].to_numpy() == prod_rows["hour"].to_numpy()).all():
            raise RuntimeError(f"{name}: the {v} log's hours differ from production's")
        hist = _as_history(log)
        if not np.isfinite(hist[["q0.1", "q0.5", "q0.9"]].to_numpy(float)).all():
            raise RuntimeError(f"{name}: a NaN quantile in the {v} log")
        logs[v] = hist
        shas.append(sha256_of(path))
    today = blend_quantiles(*(logs[v] for v in BLEND_INPUTS), BLEND_W)
    today["y"] = np.nan
    seed = shadow_seed(name, models_dir)
    past = own_history(tech, day, seed, gen, capacity, own, seed)
    calibrated = conformalize(
        pd.concat([past, today[[*HISTORY_COLS, "y"]]], ignore_index=True),
        make_calibrator(CALIBRATOR[tech]),
    )
    interval = calibrated[calibrated["issue_date"] == day]
    clip = {"lower": 0.0, "upper": capacity}
    out = prod_rows.copy()
    out["q10"] = interval["conf_lo"].clip(**clip).to_numpy()
    out["q50"] = today["q0.5"].clip(**clip).to_numpy()
    out["q90"] = interval["conf_hi"].clip(**clip).to_numpy()
    out["raw_q10"] = today["q0.1"].to_numpy()
    out["raw_q90"] = today["q0.9"].to_numpy()
    out["model_sha256"] = "blend:" + "+".join(s[:16] for s in shas)  # the two inputs
    out["model_trained_through"] = "blend (no model)"
    out["served_by"] = "shadow"
    if issued_at is not None:
        out["issued_at"] = issued_at
    out["variant"] = name
    assert_publishable(f"{name}/{tech}", out)
    return out


def issue_ne_chronos(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "ne_chronos_c9",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """``ne_chronos_c9`` (docs/results/ne_chronos_shadow.md, H126): Chronos-2 zero-shot
    with ne_points' 9 indices as covariates, in a child process (``shadow_chronos``)."""
    import shadow_chronos as sc

    return sc.issue(
        tech, day, prod_rows, gen, capacity, own, name=name, issued_at=issued_at,
        inputs=inputs, models_dir=models_dir, model_sha256=model_sha256,
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# sol_points (docs/results/ne_solar_points.md, H55)
# --------------------------------------------------------------------------- #


def _solar_points_module():  # noqa: ANN202 -- the experiment module owns POINTS and the index
    """``scripts/experiments/ne_solar_points.py`` (pinned points, ``regional_index``),
    imported on demand like :func:`_points_module`."""
    import sys

    path = str(Path(__file__).resolve().parent / "experiments")
    if path not in sys.path:
        sys.path.insert(0, path)
    import ne_solar_points

    return ne_solar_points


def solar_point_locations() -> list:
    """The 12 points of ``sol_points`` as ``Location`` objects (what the fetch asks)."""
    return _solar_points_module().locations()


def solar_point_indices(
    extra: Mapping[str, pd.DataFrame | None],
) -> dict[str, pd.DataFrame]:
    """``{model: regional index frame}`` from the snapshot's ``sol_points:<model>``
    frames; raises when one is absent (fetch failed): the variant is then not issued."""
    pts = _solar_points_module()
    out = {}
    for model in pts.MODELS:
        frame = extra.get(f"{SOLAR_POINTS_PREFIX}{model}")
        if frame is None:
            raise RuntimeError(
                f"sol_points: {SOLAR_POINTS_PREFIX}{model} absent (fetch failed)"
            )
        out[model] = pts.regional_index(frame)
    return out


def issue_sol_points(
    tech: str,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    raw: pd.DataFrame,  # noqa: ARG001 -- production's raw output: not this model's
    gen: pd.Series,
    capacity: float,
    prod_history: pd.DataFrame,  # noqa: ARG001 -- another model's: not this one's
    own: pd.DataFrame,
    *,
    name: str = "sol_points",
    issued_at: pd.Timestamp | None = None,
    inputs: object = None,
    models_dir: Path = MODELS_DIR,
    model_sha256: str | None = None,
) -> pd.DataFrame:
    """One tech's rows (solar) of the variant: production's recipe plus the 27 regional
    GHI/cloud indices of the 12 SIGA UFV points, from the snapshot's live runs of the
    points (never filled: a missing run or a hole means no row today)."""
    import forecast_daily as fd

    pts = _solar_points_module()

    def build(model: D1QuantileModel) -> pd.DataFrame:
        wanted = list(model.meta["nwp_extra"])
        extra = {m: inputs.extra.get(m) for m in wanted}
        absent = [m for m, f in extra.items() if f is None]
        if absent:
            raise RuntimeError(
                f"{name}: {absent} absent from the snapshot (fetch failed)"
            )
        idx = solar_point_indices(inputs.extra)
        return fd.issue_frame(
            tech, day, gen, inputs.nwp, inputs.oni, extra, specs=pts.index_specs(idx)
        )

    return _issue_own_model(
        tech, day, prod_rows, gen, capacity, own, name=name, build=build,
        issued_at=issued_at, models_dir=models_dir, model_sha256=model_sha256,
    )  # fmt: skip


#: ``(table, snapshot key prefix, locations)`` of every variant that reads live points:
#: what ``forecast_daily`` fetches (one grouped request set per model) and records
POINT_SETS = (
    (SHADOW_POINTS, POINTS_PREFIX, point_locations),
    (SHADOW_SOLAR_POINTS, SOLAR_POINTS_PREFIX, solar_point_locations),
)


# --------------------------------------------------------------------------- #
# plants_cqr (scope "plants")
# --------------------------------------------------------------------------- #


class PlantsCQR:
    """The per-hour CQR of docs/results/plant_conformal_width.md variant (b):
    ``models.d1.MondrianCQR(60, miscoverage=0.2)`` with H48's common guard
    (``lo <= q50 <= hi``, ``lo >= 0``). No ACI, no tuning.

    It also keeps what the two CRPS grids need: the window of the last 60 median
    residuals of each hour (``_residuals``, ``_spread``: what ``dense_walk_forward``
    reads
    for the production-shaped grid) and the window of the same residuals divided by the
    half-width this variant delivered on each row (``_norm``: the variant's own
    grid)."""

    def __init__(self, capacity: float) -> None:
        self.inner = make_calibrator("mondrian_cqr")
        self._floor = OWN_GRID_FLOOR * float(capacity)
        self._residuals: dict[int, deque[float]] = {}
        self._norm: dict[int, deque[float]] = {}

    def update(self, rows: pd.DataFrame) -> None:
        self.inner.update(rows)
        q50 = rows["q0.5"].to_numpy(float)
        resid = rows["y"].to_numpy(float) - q50
        norm = np.full(len(rows), np.nan)
        if {"conf_lo", "conf_hi"} <= set(rows.columns):
            up = np.maximum(rows["conf_hi"].to_numpy(float) - q50, self._floor)
            down = np.maximum(q50 - rows["conf_lo"].to_numpy(float), self._floor)
            with np.errstate(invalid="ignore"):
                norm = resid / np.where(resid >= 0, up, down)
        window = self.inner._window  # noqa: SLF001
        for hour, r, n in zip(rows["hour"].to_numpy(int), resid, norm, strict=True):
            # ``hour`` is the calibrator's group: the target hour here, the
            # (block, class) group of :class:`PlantsCutband`
            if np.isfinite(r):
                self._residuals.setdefault(int(hour), deque(maxlen=window)).append(r)
            if np.isfinite(n):
                self._norm.setdefault(int(hour), deque(maxlen=window)).append(n)

    def _spread(self, rows: pd.DataFrame) -> np.ndarray:  # noqa: ARG002 -- no sunrise
        return np.ones(len(rows))

    def _keys(self, rows: pd.DataFrame) -> np.ndarray:
        """The group of each row (NaN: none): the target hour."""
        return rows["hour"].to_numpy(float)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.inner.interval(rows)
        q50 = rows["q0.5"].to_numpy(float)
        lo, hi = np.minimum(lo, q50), np.maximum(hi, q50)
        lo = np.where(np.isnan(lo), np.nan, np.clip(lo, 0.0, None))
        return lo, np.fmax(hi, lo)


class _OwnGrid:
    """Calibrator wrapper that records the variant's own aligned 99-level grid: the
    window of band-normalised residuals of the row's hour, warped by
    ``aligned_quantiles`` so 0.1 / 0.5 / 0.9 are the delivered ``lo`` / q50 / ``hi``."""

    def __init__(self, inner: PlantsCQR) -> None:
        self.inner = inner
        self.aligned: list[pd.DataFrame] = []
        self.offsets: list[pd.DataFrame] = []

    def update(self, rows: pd.DataFrame) -> None:
        self.inner.update(rows)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.inner.interval(rows)
        offsets = np.vstack(
            [
                np.quantile(np.fromiter(self.inner._norm[int(h)], float), DENSE_LEVELS)
                if np.isfinite(h) and self.inner._norm.get(int(h))
                else np.full(len(DENSE_LEVELS), np.nan)
                for h in self.inner._keys(rows)
            ]
        )
        grid = aligned_quantiles(
            rows["q0.5"].to_numpy(float), offsets, lo, hi, DENSE_LEVELS
        )
        self.aligned.append(pd.DataFrame(grid, index=rows.index, columns=DENSE_LEVELS))
        self.offsets.append(
            pd.DataFrame(offsets, index=rows.index, columns=DENSE_LEVELS)
        )
        return lo, hi


def _own_grid_pass(
    raw: pd.DataFrame, calibrator: PlantsCQR
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``(conformalized, own_grid, offsets)``: :func:`own_grid_walk_forward` plus
    the window offsets the grid was warped from (its shape), reindexed to ``raw``."""
    recorder = _OwnGrid(calibrator)
    out = conformalize(raw, recorder)
    return (
        out.reindex(raw.index),
        pd.concat(recorder.aligned).reindex(raw.index),
        pd.concat(recorder.offsets).reindex(raw.index),
    )


def own_grid_walk_forward(
    raw: pd.DataFrame, calibrator: PlantsCQR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(conformalized, own_grid)``: the walk-forward pass of ``calibrator`` and the
    variant's own aligned grid, both reindexed to ``raw`` (unique index)."""
    conf, grid, _ = _own_grid_pass(raw, calibrator)
    return conf, grid


def _issue_plants_band(  # noqa: PLR0913
    plant: Plant,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    pre: pd.DataFrame,
    gen: pd.Series,
    cal: pd.DataFrame,
    own: pd.DataFrame,
    outages: Sequence[Outage],
    calibrator: object,
    *,
    name: str,
    issued_at: pd.Timestamp | None,
    pclass: pd.Series | None = None,
) -> pd.DataFrame:
    """Production's rows of one plant with the interval of ``calibrator``, replayed
    over production's calibration history (``cal``, seed + logs) with the variant's own
    log rows where it has them. ``pclass``: the class of each issue day (a column of
    the calibrator's rows, ``plants_cutband``). The stop discount is applied again, on
    the new interval, with the same function production uses."""
    prod_rows = prod_rows.reset_index(drop=True)
    pre = pre.reset_index(drop=True)
    cap = plant.capacity_mw
    gen = gen[gen.index <= obs_cutoff(day)].dropna()
    past = cal[cal["issue_date"] < day][HISTORY_COLS]
    if len(own):
        from forecast_plants import logged_history

        mine = logged_history(own[own["issue_date"] < day], plant.id)
        past = pd.concat(
            [past[~past["issue_date"].isin(mine["issue_date"])], mine],
            ignore_index=True,
        )
    past = past.drop_duplicates(["issue_date", "hour"], keep="last").copy()
    past["y"] = gen.reindex(pd.DatetimeIndex(past["target_time"])).to_numpy()
    today = pd.DataFrame(
        {
            "issue_date": day,
            "hour": pre["hour"].to_numpy(),
            "target_time": pre["target_time"].to_numpy(),
            "y": np.nan,
            **{c: pre[c].to_numpy() for c in ("q0.1", "q0.5", "q0.9")},
        }
    )
    both = pd.concat([past.sort_values(["issue_date", "hour"]), today])
    both["issue_date"] = pd.to_datetime(both["issue_date"]).astype("datetime64[ns]")
    both = both.reset_index(drop=True)
    if pclass is not None:
        both["pclass"] = both["issue_date"].map(pclass).astype(float)
    calibrated = conformalize(both, calibrator)
    interval = calibrated[calibrated["issue_date"] == pd.Timestamp(day)]
    # production's rows before the stop discount: undiscounted median, no outage cols
    free = prod_rows.drop(
        columns=["outage_mw", "available_mw", "raw_q50"], errors="ignore"
    )
    if "raw_q50" in prod_rows.columns:
        free["q50"] = prod_rows["raw_q50"].to_numpy()
    free["q10"] = interval["conf_lo"].clip(0, cap).to_numpy()
    free["q90"] = interval["conf_hi"].clip(0, cap).to_numpy()
    out = apply_outages(free, outages, plant)
    if issued_at is not None:
        out["issued_at"] = issued_at
    out["variant"] = name
    assert_publishable(f"{name}/{plant.id}", out)
    return out


def issue_plants_cqr(
    plant: Plant,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    pre: pd.DataFrame,
    gen: pd.Series,
    cal: pd.DataFrame,
    own: pd.DataFrame,
    outages: Sequence[Outage],
    *,
    name: str = "plants_cqr",
    issued_at: pd.Timestamp | None = None,
    forecast_root: Path | None = None,  # noqa: ARG001 -- the issuers' common signature
) -> pd.DataFrame:
    """One plant's rows of the variant: production's rows with the interval from the
    per-hour CQR. ``prod_rows``: that plant's production rows; ``pre``: what
    production's
    calibrator was fed (``hour``, ``target_time``, ``q0.1/0.5/0.9``, after bias and
    ensemble); ``cal``: production's calibration history (seed + logs, no ``y``);
    ``own``: the variant's earlier log rows (any plant). The stop discount is applied
    again, on the CQR interval, with the same function production uses."""
    return _issue_plants_band(
        plant, day, prod_rows, pre, gen, cal, own, outages,
        PlantsCQR(plant.capacity_mw), name=name, issued_at=issued_at,
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# plants_cutband (scope "plants", H74, docs/results/plants_cutband.md)
# --------------------------------------------------------------------------- #

#: Fixed a priori by the pre-registration (a test pins every value): block of target
#: hours, residuals per (block, class) group, residuals a group needs to issue, issue
#: days of the moving terciles (D-60 .. D-1) and the values they need, and the window
#: of the descriptive arm V0 (block only).
CUTBAND: dict[str, int] = {
    "block": 6,
    "window": 120,
    "min_resid": 30,
    "tercile_days": 60,
    "min_tercile": 30,
    "v0_window": 360,
}
#: issue days from this one on read the P(corte) of the written JSON; before it, the
#: walk-forward of the H18 backtest (the seed)
PCUT_JSON_FROM = pd.Timestamp("2026-10-13")
#: the seed: H18's point-in-time walk-forward P(corte) per plant and issue day, written
#: by ``scripts/experiments/plants_cutband.py --stage seed`` (versioned: the daily run
#: has no ``data/processed``)
PCUT_SEED_PATH = MODELS_DIR / SHADOW_MODEL_DIR / "plants_cutband_pcut.parquet"
CURTAILMENT_SUBDIR = "curtailment"  # <forecast root>/curtailment/D+1_<D>.json (H18)
#: plants variants that need what is issued AFTER the plants' issue (the P(corte) of D):
#: never emitted inline by ``forecast_plants``, only by :func:`emit_late_plants`
LATE_PLANT_VARIANTS = frozenset({"plants_cutband"})
#: the variant's own log columns (production's schema + these + ``variant``)
PCUT_COLUMNS = ("pcut", "pcut_c1", "pcut_c2", "pcut_class", "pcut_source")
CLASS_LABELS = ("T1", "T2", "T3")


def pcut_seed_from_backtest(
    backtest: pd.DataFrame, verdict: Mapping[str, Mapping]
) -> pd.DataFrame:
    """The seed of the P(corte): per plant and issue day before :data:`PCUT_JSON_FROM`,
    ``p_logit`` (the emitted model) where H18's verdict is ``use_model``, else
    ``p_clim``. Never the label nor the realised cut."""
    parts = []
    for pid, rows in backtest.groupby("plant_id", sort=True):
        use = bool(verdict.get(pid, {}).get("use_model", False))
        parts.append(
            pd.DataFrame(
                {
                    "plant_id": pid,
                    "issue_date": pd.to_datetime(rows["issue_date"]).astype(
                        "datetime64[ns]"
                    ),
                    "p": rows["p_logit" if use else "p_clim"].astype(float),
                    "source": "modelo" if use else "climatologia",
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    out = out[out["issue_date"] < PCUT_JSON_FROM]
    return out.sort_values(["plant_id", "issue_date"]).reset_index(drop=True)


def pcut_history(
    plant_id: str, through: pd.Timestamp, forecast_root: Path
) -> pd.DataFrame:
    """The P(corte) of ``plant_id`` known on each issue day up to ``through``
    (index ``issue_date``; ``p``, ``source``): the seed before :data:`PCUT_JSON_FROM`,
    the written JSON (``probability`` as recorded, any ``source``) from it on. A day
    without JSON, or without the plant in it, has no row (never filled in)."""
    seed = pd.read_parquet(PCUT_SEED_PATH)
    seed = seed[
        (seed["plant_id"] == plant_id)
        & (seed["issue_date"] < PCUT_JSON_FROM)
        & (seed["issue_date"] <= through)
    ]
    rows = []
    for path in sorted((Path(forecast_root) / CURTAILMENT_SUBDIR).glob("D+1_*.json")):
        day = pd.Timestamp(path.stem.removeprefix("D+1_"))
        if day < PCUT_JSON_FROM or day > through:
            continue
        for plant in json.loads(path.read_text()).get("plants", []):
            if (
                plant.get("plant_id") == plant_id
                and plant.get("probability") is not None
            ):
                rows.append((day, float(plant["probability"]), plant.get("source")))
    live = pd.DataFrame(rows, columns=["issue_date", "p", "source"])
    out = pd.concat([seed[["issue_date", "p", "source"]], live], ignore_index=True)
    out["issue_date"] = pd.to_datetime(out["issue_date"]).astype("datetime64[ns]")
    return out.set_index("issue_date").sort_index()


def cut_classes(p: pd.Series) -> pd.DataFrame:
    """Per issue day D with a P(corte): ``c1``, ``c2`` = the 1/3 and 2/3 quantiles
    (numpy's linear interpolation) of the P of the days D-60 .. D-1 that have one, with
    at least 30 values, and ``pclass`` 0/1/2 (T1: P < c1, T2: c1 <= P < c2,
    T3: P >= c2).
    NaN where undefined. Point in time by construction: day D reads only P before D."""
    p = p.dropna().sort_index()
    days = pd.DatetimeIndex(p.index)
    values = p.to_numpy(float)
    out = pd.DataFrame(
        {"p": values, "c1": np.nan, "c2": np.nan, "pclass": np.nan}, index=days
    )
    out.index.name = "issue_date"
    first = days.searchsorted(days - pd.Timedelta(days=CUTBAND["tercile_days"]))
    for i, lo in enumerate(first):
        window = values[lo:i]
        if len(window) < CUTBAND["min_tercile"]:
            continue
        c1, c2 = np.quantile(window, [1 / 3, 2 / 3])
        out.iloc[i, 1:] = (
            c1,
            c2,
            0.0 if values[i] < c1 else 1.0 if values[i] < c2 else 2.0,
        )
    return out


def plant_classes(plant_id: str, through: pd.Timestamp, forecast_root: Path):  # noqa: ANN201
    """``(history, classes)`` of :func:`pcut_history` and :func:`cut_classes`."""
    hist = pcut_history(plant_id, through, forecast_root)
    return hist, cut_classes(hist["p"])


class PlantsCutband(PlantsCQR):
    """H74: production's plants calibrator (``MondrianMedian`` with ACI,
    ``mondrian_median_aci``: miscoverage 0.2, gamma 0.005, the same ranks and guard)
    with ONE change, the group key: (target hour // 6, class of the issue day's
    P(corte)) = 12 groups instead of the 24 hours, window 120 residuals per group, ACI
    per group. ``by_class=False`` is the descriptive arm V0 (4 block groups).

    Rows carry ``pclass`` (0/1/2, NaN = the day has no class: it feeds no group and has
    no band). A day whose groups do not all hold ``min_resid`` residuals has no band
    (never production instead). The own-grid windows of :class:`PlantsCQR` are kept
    per group, so the variant's CRPS reads the window of the row's group."""

    def __init__(
        self,
        capacity: float,
        *,
        by_class: bool = True,
        window: int | None = None,
        min_resid: int | None = None,
    ) -> None:
        self.inner = MondrianMedian(
            CUTBAND["window"] if window is None else window,
            miscoverage=2 * ALPHA,
            gamma=ACI_GAMMA,
        )
        self._floor = OWN_GRID_FLOOR * float(capacity)
        self._residuals = {}
        self._norm = {}
        self._by_class = by_class
        self._min = CUTBAND["min_resid"] if min_resid is None else min_resid

    def _keys(self, rows: pd.DataFrame) -> np.ndarray:
        block = (rows["hour"].to_numpy(int) // CUTBAND["block"]).astype(float)
        if not self._by_class:
            return block
        return block * 3 + rows["pclass"].to_numpy(float)

    def update(self, rows: pd.DataFrame) -> None:
        keys = self._keys(rows)
        ok = np.isfinite(keys)
        super().update(rows[ok].assign(hour=keys[ok].astype(int)))

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        keys = self._keys(rows)
        if not np.isfinite(keys).all() or any(
            len(self.inner._residuals.get(int(k), ())) < self._min  # noqa: SLF001
            for k in set(keys.tolist())
        ):
            return np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        return super().interval(rows.assign(hour=keys.astype(int)))


def issue_plants_cutband(
    plant: Plant,
    day: pd.Timestamp,
    prod_rows: pd.DataFrame,
    pre: pd.DataFrame,
    gen: pd.Series,
    cal: pd.DataFrame,
    own: pd.DataFrame,
    outages: Sequence[Outage],
    *,
    name: str = "plants_cutband",
    issued_at: pd.Timestamp | None = None,
    forecast_root: Path = FORECAST_DIR,
) -> pd.DataFrame:
    """One plant's rows of ``plants_cutband``: production's rows with the interval of
    :class:`PlantsCutband`, the class of each day from the P(corte) known on it
    (seed, then the JSON of ``<forecast_root>/curtailment``). Raises (no emission) when
    the day has no P(corte), fewer than 30 values for its terciles or a group with
    fewer than 30 residuals."""
    hist, classes = plant_classes(plant.id, pd.Timestamp(day), forecast_root)
    day = pd.Timestamp(day)
    if day not in classes.index or np.isnan(classes.loc[day, "pclass"]):
        raise RuntimeError(
            f"{name}/{plant.id} {day:%Y-%m-%d}: no P(corte) of the day, or fewer than "
            f"{CUTBAND['min_tercile']} values for its terciles"
        )
    out = _issue_plants_band(
        plant, day, prod_rows, pre, gen, cal, own, outages,
        PlantsCutband(plant.capacity_mw), name=name, issued_at=issued_at,
        pclass=classes["pclass"],
    )  # fmt: skip
    row = classes.loc[day]
    out["pcut"] = float(row["p"])
    out["pcut_c1"] = float(row["c1"])
    out["pcut_c2"] = float(row["c2"])
    out["pcut_class"] = CLASS_LABELS[int(row["pclass"])]
    out["pcut_source"] = hist.loc[day, "source"]
    return out


@dataclass(frozen=True)
class Recipe:
    """How the scoreboard rebuilds a variant's series from the production history."""

    calibrator: Callable[[str, float], object]  # (tech, capacity) -> fresh calibrator
    correct: bool  # recent_bias_correct before the calibrator
    scaled: bool  # rows carry the ``scale`` column
    own_seed: bool = False  # history = the shadow model's seed, not production's
    own_grid: bool = (
        False  # CRPS on the variant's own grid (plants_cqr), else production's
    )
    hl: bool = False  # hl_bias_correct (ne_bias_hl) before the calibrator
    scale_hl: bool = False  # ne_scale_hl: the seed + the log's raw columns, then its hl
    cutband: bool = False  # plants_cutband: the rows carry the class of their day


RECIPES = {
    "ne_bias": Recipe(lambda t, c: make_calibrator(CALIBRATOR[t]), True, False),
    "ne_level": Recipe(lambda t, c: level_calibrator(t), False, True),
    "ne_bias_hl": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, hl=True
    ),
    "ne_aifs": Recipe(lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True),
    "ne_points": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
    "sol_points": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
    "plants_cqr": Recipe(lambda t, c: PlantsCQR(c), False, False, own_grid=True),
    "plants_cutband": Recipe(
        lambda t, c: PlantsCutband(c), False, False, own_grid=True, cutband=True
    ),
    "ne_scale_hl": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True, scale_hl=True
    ),
    "ne_ens": Recipe(lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True),
    "ne_ens_mos": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
    "ne_points_reg_bag": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
    "sol_per_nwp": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
    "ne_chronos_c9": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
    "ne_c9_a_blend": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
    "plan_cut_state": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
    "ne_wind_combo": Recipe(
        lambda t, c: make_calibrator(CALIBRATOR[t]), False, False, True
    ),
}


#: variant name -> per-tech issuer (same signature as :func:`issue_ne_bias`)
BUILDERS: dict[str, Callable[..., pd.DataFrame]] = {
    "ne_bias": issue_ne_bias,
    "ne_level": issue_ne_level,
    "ne_bias_hl": issue_ne_bias_hl,
    "ne_aifs": issue_ne_aifs,
    "ne_points": issue_ne_points,
    "sol_points": issue_sol_points,
    "ne_scale_hl": issue_ne_scale_hl,
    "ne_ens": issue_ne_ens,
    "ne_ens_mos": issue_ne_ens_mos,
    "ne_points_reg_bag": issue_ne_points,  # the same frame; the artifact is the bag
    # production's own frame (the artifact's ``nwp_extra``, no extra input), the
    # generic own-model issuer; the artifact is P + the three one-NWP models
    "sol_per_nwp": issue_ne_aifs,
    "ne_chronos_c9": issue_ne_chronos,
    "ne_c9_a_blend": issue_ne_c9_a_blend,
    "plan_cut_state": issue_plan_cut_state,
    "ne_wind_combo": issue_ne_wind_combo,
}
#: variant name -> per-plant issuer (same signature as :func:`issue_plants_cqr`)
PLANT_BUILDERS: dict[str, Callable[..., pd.DataFrame]] = {
    "plants_cqr": issue_plants_cqr,
    "plants_cutband": issue_plants_cutband,
}


# --------------------------------------------------------------------------- #
# Emission, replay, backfill
# --------------------------------------------------------------------------- #


def _own_logs(variant_dir: Path, day: pd.Timestamp) -> pd.DataFrame:
    parts = [
        pd.read_parquet(p)
        for p in sorted(Path(variant_dir).glob("D+1_*.parquet"))
        if p.name < f"D+1_{day:%Y-%m-%d}.parquet"
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def build_rows(
    variant: Variant,
    day: pd.Timestamp,
    forecast: pd.DataFrame,
    raw_by_tech: Mapping[str, pd.DataFrame],
    gen_by_tech: Mapping[str, pd.Series],
    capacity_by_tech: Mapping[str, float],
    histories: Mapping[str, pd.DataFrame],
    variant_dir: Path,
    *,
    issued_at: pd.Timestamp | Mapping[str, pd.Timestamp] | None = None,
    inputs=None,  # noqa: ANN001 -- the decoded snapshot (ne_aifs reads its NWP)
    models_dir: Path = MODELS_DIR,
    model_sha256: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """All techs' rows of ``variant`` for ``day``; ``forecast``: production's rows.
    ``issued_at``: one clock, or one per tech (a replay takes them from the log);
    ``None`` = production's own, i.e. the same moment as the issue.
    ``model_sha256``: per tech, the artifact the log recorded (a replay)."""
    issuer = BUILDERS[variant.name]
    own = _own_logs(variant_dir, day)
    # a variant built from other variants' logs reads them under the same root
    extra = (
        {"shadow_root": Path(variant_dir).parents[1]}
        if variant.name in READS_SHADOW_LOGS
        else {}
    )
    parts = []
    for tech in [t for t in forecast["tech"].unique() if t in variant.techs]:
        parts.append(
            issuer(
                tech,
                day,
                forecast[forecast["tech"] == tech],
                raw_by_tech[tech],
                gen_by_tech[tech],
                capacity_by_tech[tech],
                histories[tech],
                own,
                name=variant.name,
                issued_at=issued_at.get(tech)
                if isinstance(issued_at, Mapping)
                else issued_at,
                inputs=inputs,
                models_dir=models_dir,
                model_sha256=(model_sha256 or {}).get(tech),
                **extra,
            )
        )
    return pd.concat(parts, ignore_index=True)


def _gen_and_capacity(inputs) -> tuple[dict, dict]:  # noqa: ANN001
    techs = list(inputs.meta["capacity_mw"])
    gens = {t: inputs.series[f"ne_{t}"].dropna() for t in techs}
    return gens, dict(inputs.meta["capacity_mw"])


def emit(
    day: pd.Timestamp,
    inputs,  # noqa: ANN001 -- replay_inputs.Inputs (the decoded snapshot)
    forecast: pd.DataFrame,
    raw_by_tech: Mapping[str, pd.DataFrame],
    histories: Mapping[str, pd.DataFrame],
    root: Path = FORECAST_DIR,
    *,
    issued_at: pd.Timestamp | None = None,
    registry: Sequence[Variant] | None = None,
    models_dir: Path = MODELS_DIR,
    late: bool = False,
) -> dict[str, str]:
    """Issue every active variant of ``day`` next to production. Never raises: a
    failure is a ``::warning::`` and the variant is simply missing that day. ``late``:
    only the :data:`LATE_NE_VARIANTS` (:func:`emit_ens`), else everything but them."""
    status: dict[str, str] = {}
    try:
        variants = [
            v
            for v in active(
                load_registry() if registry is None else registry, day, "ne"
            )
            if (v.name in LATE_NE_VARIANTS) == late
        ]
        gens, caps = _gen_and_capacity(inputs)
    except Exception as exc:  # noqa: BLE001 -- the shadow must never stop the issue
        warn(f"shadow {day:%Y-%m-%d}: registry/inputs unusable: {exc!r}")
        return status
    for variant in variants:
        try:
            vdir = shadow_path(day, variant.name, root).parent
            rows = build_rows(
                variant,
                day,
                forecast,
                raw_by_tech,
                gens,
                caps,
                histories,
                vdir,
                issued_at=issued_at,
                inputs=inputs,
                models_dir=models_dir,
            )
            vdir.mkdir(parents=True, exist_ok=True)
            wrote = write_parquet_once(rows, shadow_path(day, variant.name, root))
            status[variant.name] = "written" if wrote else "exists"
        except Exception as exc:  # noqa: BLE001
            warn(f"shadow {variant.name} {day:%Y-%m-%d} not issued: {exc!r}")
            status[variant.name] = f"failed: {exc!r}"
    return status


def replay_all(
    day: pd.Timestamp,
    out: Path,
    inputs,  # noqa: ANN001
    forecast: pd.DataFrame,
    raw_by_tech: Mapping[str, pd.DataFrame],
    histories: Mapping[str, pd.DataFrame],
    log_dir: Path,
    *,
    registry: Sequence[Variant] | None = None,
    models_dir: Path = MODELS_DIR,
) -> dict[str, bool]:
    """Re-issue every variant that has a log for ``day`` into ``out/shadow/...`` and
    compare it with the log bit for bit (a variant with no log that day is skipped)."""
    result: dict[str, bool] = {}
    gens, caps = _gen_and_capacity(inputs)
    for variant in load_registry() if registry is None else registry:
        path = shadow_path(day, variant.name, log_dir)
        if variant.scope != "ne" or not path.exists() or variant.name not in BUILDERS:
            continue
        try:
            logged = pd.read_parquet(path)
            clock = logged.groupby("tech")["issued_at"].first().to_dict()
            shas = logged.groupby("tech")["model_sha256"].first().to_dict()
            if variant.name in LATE_NE_VARIANTS:  # its input is in its own log
                import shadow_ens as se

                v_inputs = se.WithEns(inputs, se.ens_from_log(logged))
            else:
                v_inputs = inputs
            if variant.name in PLAN_VARIANTS:  # the plan it read is in its own log
                v_inputs = WithPlan(v_inputs, plan_from_log(logged))
            rows = build_rows(
                variant,
                day,
                forecast,
                raw_by_tech,
                gens,
                caps,
                histories,
                path.parent,
                issued_at=clock,
                inputs=v_inputs,
                models_dir=models_dir,
                model_sha256=shas,
            )
            target = shadow_path(day, variant.name, out)
            target.parent.mkdir(parents=True, exist_ok=True)
            from data.io import write_parquet_atomic

            write_parquet_atomic(rows, target)
            bad = ri.compare_exact(rows, logged, ["tech", "hour"])
            result[variant.name] = not bad
            if bad:
                logger.error(
                    "shadow %s %s NOT bit for bit: %s differ",
                    variant.name,
                    day.date(),
                    bad,
                )
            else:
                logger.info(
                    "shadow %s %s is bit for bit equal to the log",
                    variant.name,
                    day.date(),
                )
        except Exception:  # noqa: BLE001 -- reported, never hidden
            logger.exception("shadow %s %s: replay failed", variant.name, day.date())
            result[variant.name] = False
    return result


def emit_ens(
    day: pd.Timestamp,
    root: Path = FORECAST_DIR,
    *,
    models_dir: Path | None = None,
    inputs_dir: Path | None = None,
    now: pd.Timestamp | None = None,
    registry: Sequence[Variant] | None = None,
    fetch: Callable[[pd.Timestamp], Any] | None = None,
    require_exact: bool = True,
) -> dict[str, str]:
    """Issue the :data:`LATE_NE_VARIANTS` of ``day`` (``ne_ens``, H76b; ``ne_ens_mos``,
    H90; one read of the run for both): production's
    issue is rebuilt from its snapshot (it must reproduce the log bit for bit, else
    nothing is issued), the 00 UTC run of D is read from the dynamical.org NOW, and the
    variant is stamped ``issued_at`` = ``now``, which must be before the first target
    hour (D+1 00:00 BRT). Without a complete run there is no issue that day: never
    filled in later, never another run. Never raises (a ``::warning::``) and never
    touches production's log; returns ``{variant: status}``. ``require_exact=False``
    only for :func:`rehearse_ens` (it writes nowhere locked): an inexact production
    replay is then a warning, not a stop."""
    import forecast_daily as fd
    import shadow_ens as se

    from data.contracts import FORTALEZA_TZ

    day = pd.Timestamp(day)
    clock = now
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    status: dict[str, str] = {}
    try:
        root = Path(root)
        todo = [
            v
            for v in active(
                load_registry() if registry is None else registry, day, "ne"
            )
            if v.name in LATE_NE_VARIANTS
            and not shadow_path(day, v.name, root).exists()
        ]
        if not todo:
            return status
        if not fd.forecast_path(day, root).exists():
            warn(f"shadow ens {day:%Y-%m-%d}: production has no log; not issued")
            return status
        if now >= (day + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ):
            warn(f"shadow ens {day:%Y-%m-%d}: the target day has started; not issued")
            return status
        kwargs = {
            k: v
            for k, v in (("models_dir", models_dir), ("inputs_dir", inputs_dir))
            if v is not None
        }
        sink: dict = {}
        with tempfile.TemporaryDirectory() as tmp:
            _, exact = fd.replay(
                day, Path(tmp), log_dir=root, sink=sink, shadows=False, **kwargs
            )
        if exact is not True and require_exact:
            warn(f"shadow ens {day:%Y-%m-%d}: production replay not exact; skipped")
            return status
        if exact is not True:
            warn(f"shadow ens rehearsal {day:%Y-%m-%d}: production replay not exact")
            status["production_replay"] = "not exact"
        live = (fetch or se.fetch_live)(day)
        if live is None:
            warn(
                f"shadow ens {day:%Y-%m-%d}: the 00 UTC run of D is absent or "
                "incomplete at the emission; not issued (never filled in)"
            )
            return {v.name: "no run" for v in todo}
        if clock is None:  # stamped after the read: never before the data it holds
            now = pd.Timestamp.now(tz="UTC")
            if now >= (day + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ):
                warn(f"shadow ens {day:%Y-%m-%d}: target day started; not issued")
                return status
        prod = sink["forecast"]
        keys = prod[prod["tech"] == "eol"][["issue_date", "hour", "target_time"]]
        inputs = se.WithEns(sink["inputs"], se.ens_input(live, keys))
        status.update(
            emit(
                day,
                inputs,
                sink["forecast"],
                sink["raw"],
                sink["histories"],
                root,
                issued_at=now,
                registry=todo,
                models_dir=models_dir or MODELS_DIR,
                late=True,
            )
        )
    except (Exception, SystemExit) as exc:  # noqa: BLE001 -- the shadow stops nothing
        warn(f"shadow ens {day:%Y-%m-%d}: not issued: {exc!r}")
    return status


def rehearse_ens(
    day: pd.Timestamp,
    out: Path,
    root: Path = FORECAST_DIR,
    run_file: Path | None = None,
    now: pd.Timestamp | None = None,
    *,
    models_dir: Path | None = None,
    registry: Sequence[Variant] | None = None,
) -> dict[str, str]:
    """A rehearsal of :func:`emit_ens` for a past ``day``, written only into ``out``: a
    copy of production's log of ``day`` (with, on a served day, P's rows and the served
    recipe's earlier logs) and of the late variants' logs before it go there, the
    run is the stored file ``run_file`` (else the live store), the clock is
    ``now`` (default 13:00 BRT of ``day``) and every late variant counts as started. The
    locked logs of ``root`` are only read. A production replay that is not bit for bit
    (another platform) is reported in the status (``production_replay``), not a stop:
    the variant is built from the replayed production, as at the emission."""
    import dataclasses
    import shutil

    import forecast_daily as fd
    import shadow_ens as se

    from data.contracts import FORTALEZA_TZ

    day, out, root = pd.Timestamp(day), Path(out), Path(root)
    if out.resolve() == root.resolve():
        raise SystemExit("a rehearsal never writes into the locked logs")
    out.mkdir(parents=True, exist_ok=True)
    src = fd.forecast_path(day, root)
    if src.exists():
        shutil.copy2(src, fd.forecast_path(day, out))
        # a day another recipe served (config/serving.toml): P's rows and the served
        # recipe's earlier logs, which the production replay reads, go along
        log = pd.read_parquet(src)
        if serving.served_techs(log):
            legacy = serving.legacy_path(src)
            target = serving.legacy_path(fd.forecast_path(day, out))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(legacy, target)
            recipes = log.loc[log["tech"].isin(serving.served_techs(log)), "recipe"]
            for name in sorted(set(recipes)):
                for f in sorted((root / "shadow" / name).glob("D+1_*.parquet")):
                    if f.name < shadow_path(day, name, root).name:
                        (out / "shadow" / name).mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, out / "shadow" / name / f.name)
    reg = [
        dataclasses.replace(v, start=min(v.start, day))
        for v in (load_registry() if registry is None else registry)
        if v.name in LATE_NE_VARIANTS
    ]
    for v in reg:
        for f in sorted((root / "shadow" / v.name).glob("D+1_*.parquet")):
            if f.name < shadow_path(day, v.name, root).name:
                (out / "shadow" / v.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out / "shadow" / v.name / f.name)
    noon = (day + pd.Timedelta(hours=13)).tz_localize(FORTALEZA_TZ)
    clock = noon.tz_convert("UTC") if now is None else pd.Timestamp(now)
    if clock.tz is None:
        clock = clock.tz_localize("UTC")
    fetch = None if run_file is None else (lambda d: se.archived_run(run_file, d))
    return emit_ens(
        day,
        out,
        models_dir=models_dir,
        inputs_dir=root / "inputs",  # the locked snapshots, read where they are
        now=clock,
        registry=reg,
        fetch=fetch,
        require_exact=False,  # e.g. 1-ulp clearsky_ghi off the runner's platform
    )


def backfill(
    root: Path = FORECAST_DIR,
    *,
    models_dir: Path | None = None,
    inputs_dir: Path | None = None,
    now: pd.Timestamp | None = None,
    registry: Sequence[Variant] | None = None,
) -> list[str]:
    """Shadow for logged issues that have an input snapshot and no shadow yet.

    Each one is rebuilt through the replay (it must reproduce the production log bit for
    bit, else it is skipped) and stamped ``issued_at`` = now: a backfill is never passed
    off as an issue-time lock (the scoreboard counts only issues written before their
    first target hour, so a backfill counts only if done before that hour). Days without
    a snapshot are left alone. Returns the issue days written."""
    import forecast_daily as fd

    root = Path(root)
    registry = load_registry() if registry is None else registry
    done: list[str] = []
    for path in sorted(root.glob("D+1_*.parquet")):
        day = pd.Timestamp(path.stem.removeprefix("D+1_"))
        todo = [
            v
            for v in active(registry, day, "ne")
            # never issued after the fact: the IFS ENS run and the live copy of the
            # plan of D (H81b) are what the emission read, not what is there now
            if v.name not in LATE_NE_VARIANTS | PLAN_VARIANTS
            and not shadow_path(day, v.name, root).exists()
        ]
        if not todo:
            continue
        logged = pd.read_parquet(path)
        if "inputs_sha256" not in logged or logged["inputs_sha256"].isna().all():
            logger.info("%s: no input snapshot, no shadow (not invented)", path.name)
            continue
        sink: dict = {}
        with tempfile.TemporaryDirectory() as tmp:
            kwargs = {"models_dir": models_dir} if models_dir else {}
            _, exact = fd.replay(
                day,
                Path(tmp),
                log_dir=root,
                inputs_dir=inputs_dir,
                sink=sink,
                shadows=False,
                **kwargs,
            )
        if exact is not True:
            warn(
                f"shadow backfill {day:%Y-%m-%d}: production replay not exact; skipped"
            )
            continue
        stamp = pd.Timestamp.now(tz="UTC") if now is None else now
        status = emit(
            day,
            sink["inputs"],
            sink["forecast"],
            sink["raw"],
            sink["histories"],
            root,
            issued_at=stamp,
            registry=todo,
            models_dir=models_dir or MODELS_DIR,
        )
        if any(s == "written" for s in status.values()):
            done.append(f"{day:%Y-%m-%d}")
    return done


# --------------------------------------------------------------------------- #
# Emission, replay, backfill: the plants
# --------------------------------------------------------------------------- #


def _plant_rows(
    variant: Variant,
    day: pd.Timestamp,
    inputs,  # noqa: ANN001 -- replay_inputs.Inputs (the decoded snapshot)
    forecast: pd.DataFrame,
    pre: Mapping[str, pd.DataFrame],
    cal: Mapping[str, pd.DataFrame],
    variant_dir: Path,
    *,
    issued_at: pd.Timestamp | Mapping[str, pd.Timestamp] | None = None,
) -> pd.DataFrame | None:
    """All the plants' rows of ``variant`` for ``day`` (``None``: no plant of the
    variant's techs in this issue). ``forecast``: production's rows of the plants of
    this emission; ``issued_at``: one clock or one per plant (a replay takes them from
    the log), ``None`` = production's own."""
    issuer = PLANT_BUILDERS[variant.name]
    own = _own_logs(variant_dir, day)
    outages = [Outage.model_validate(d) for d in inputs.meta["outages"]]
    parts = []
    for plant_id in forecast["plant_id"].unique():
        plant = Plant.model_validate(inputs.meta["plants"][plant_id])
        if plant.tech not in variant.techs:
            continue
        parts.append(
            issuer(
                plant,
                day,
                forecast[forecast["plant_id"] == plant_id],
                pre[plant_id],
                inputs.series[plant_id],
                cal[plant_id],
                own,
                outages,
                name=variant.name,
                issued_at=issued_at.get(plant_id)
                if isinstance(issued_at, Mapping)
                else issued_at,
                forecast_root=Path(variant_dir).parents[1],
            )
        )
    if not parts:
        return None
    rows = fill_outage_defaults(pd.concat(parts, ignore_index=True))
    extra = [c for c in PCUT_COLUMNS if c in rows.columns]
    return rows[[*forecast.columns, *extra, "variant"]]  # production's schema + name


def emit_plants(
    day: pd.Timestamp,
    inputs,  # noqa: ANN001 -- replay_inputs.Inputs (the plants' snapshot)
    forecast: pd.DataFrame,
    pre: Mapping[str, pd.DataFrame],
    cal: Mapping[str, pd.DataFrame],
    log_dir: Path = PLANTS_LOG_DIR,
    *,
    issued_at: pd.Timestamp | None = None,
    registry: Sequence[Variant] | None = None,
    late: bool = False,
) -> dict[str, str]:
    """Issue every active plants variant of ``day`` next to production
    (``<shadow root>/shadow/<variant>/D+1_<D>.parquet``). Never raises: a failure is a
    ``::warning::`` and the variant is simply missing that day. The day's file is
    write-once, so a plant appended to the day's log later has none (not invented).
    ``late``: only the :data:`LATE_PLANT_VARIANTS` (:func:`emit_late_plants`), else
    only the others (the inline emission and the backfill)."""
    status: dict[str, str] = {}
    try:
        root = shadow_root_of(log_dir)
        variants = [
            v
            for v in active(
                load_registry() if registry is None else registry, day, "plants"
            )
            if (v.name in LATE_PLANT_VARIANTS) == late
        ]
    except Exception as exc:  # noqa: BLE001 -- the shadow must never stop the issue
        warn(f"shadow {day:%Y-%m-%d}: registry unusable: {exc!r}")
        return status
    for variant in variants:
        try:
            target = shadow_path(day, variant.name, root)
            rows = _plant_rows(
                variant,
                day,
                inputs,
                forecast,
                pre,
                cal,
                target.parent,
                issued_at=issued_at,
            )
            if rows is None:
                status[variant.name] = "no plant of its techs"
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            wrote = write_parquet_once(rows, target)
            status[variant.name] = "written" if wrote else "exists"
        except Exception as exc:  # noqa: BLE001
            warn(f"shadow {variant.name} {day:%Y-%m-%d} not issued: {exc!r}")
            status[variant.name] = f"failed: {exc!r}"
    return status


def replay_plants(
    day: pd.Timestamp,
    out: Path,
    *,
    inputs,  # noqa: ANN001
    forecast: pd.DataFrame,
    pre: Mapping[str, pd.DataFrame],
    cal: Mapping[str, pd.DataFrame],
    log_dir: Path,
    registry: Sequence[Variant] | None = None,
) -> dict[str, bool]:
    """Re-issue, from one snapshot, the plants variants that have a log for ``day`` into
    ``out/shadow/...`` and compare with the log bit for bit. A variant with no log that
    day, or whose log has none of this snapshot's plants, is skipped."""
    from data.io import write_parquet_atomic

    result: dict[str, bool] = {}
    root = shadow_root_of(log_dir)
    for variant in load_registry() if registry is None else registry:
        path = shadow_path(day, variant.name, root)
        if (
            variant.scope != "plants"
            or not path.exists()
            or variant.name not in PLANT_BUILDERS
        ):
            continue
        try:
            logged = pd.read_parquet(path)
            mine = logged[logged["plant_id"].isin(forecast["plant_id"])]
            if mine.empty:
                continue
            clock = mine.groupby("plant_id")["issued_at"].first().to_dict()
            rows = _plant_rows(
                variant,
                day,
                inputs,
                forecast[forecast["plant_id"].isin(mine["plant_id"])],
                pre,
                cal,
                path.parent,
                issued_at=clock,
            )
            target = shadow_path(day, variant.name, Path(out))
            target.parent.mkdir(parents=True, exist_ok=True)
            write_parquet_atomic(rows, target)
            bad = ri.compare_exact(rows, mine, ["plant_id", "hour"])
            result[variant.name] = not bad
            if bad:
                logger.error(
                    "shadow %s %s NOT bit for bit: %s differ",
                    variant.name,
                    day.date(),
                    bad,
                )
            else:
                logger.info(
                    "shadow %s %s is bit for bit equal to the log",
                    variant.name,
                    day.date(),
                )
        except Exception:  # noqa: BLE001 -- reported, never hidden
            logger.exception("shadow %s %s: replay failed", variant.name, day.date())
            result[variant.name] = False
    return result


def backfill_plants(
    log_dir: Path = PLANTS_LOG_DIR,
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    inputs_dir: Path | None = None,
    now: pd.Timestamp | None = None,
    registry: Sequence[Variant] | None = None,
) -> list[str]:
    """Plants shadow for logged issues that have an input snapshot and no shadow yet.

    Like :func:`backfill`: each day is rebuilt through the plants replay (it must
    reproduce the production log bit for bit, else it is skipped) and stamped
    ``issued_at`` = now, so it counts on the scoreboard only if done before the first
    target hour. Days without a snapshot are left alone. Returns the issue days
    written."""
    import forecast_plants as fp

    log_dir = Path(log_dir)
    root = shadow_root_of(log_dir)
    registry = load_registry() if registry is None else registry
    kwargs = {
        k: v
        for k, v in (
            ("cache_dir", cache_dir),
            ("models_dir", models_dir),
            ("inputs_dir", inputs_dir),
        )
        if v is not None
    }
    done: list[str] = []
    for path in sorted(log_dir.glob("D+1_*.parquet")):
        day = pd.Timestamp(path.stem.removeprefix("D+1_"))
        todo = [
            v
            for v in active(registry, day, "plants")
            if not shadow_path(day, v.name, root).exists()
        ]
        if not todo:
            continue
        logged = pd.read_parquet(path)
        if "inputs_sha256" not in logged or logged["inputs_sha256"].isna().all():
            logger.info("%s: no input snapshot, no shadow (not invented)", path.name)
            continue
        sink: dict = {}
        with tempfile.TemporaryDirectory() as tmp:
            _, exact = fp.replay(day, Path(tmp), log_dir=log_dir, sink=sink, **kwargs)
        if exact is not True:
            warn(
                f"shadow backfill {day:%Y-%m-%d}: production replay not exact; skipped"
            )
            continue
        stamp = pd.Timestamp.now(tz="UTC") if now is None else now
        written = False
        for group in sink["groups"]:
            status = emit_plants(
                day,
                group["inputs"],
                group["forecast"],
                group["pre"],
                group["cal"],
                log_dir,
                issued_at=stamp,
                registry=todo,
            )
            written |= any(s == "written" for s in status.values())
        if written:
            done.append(f"{day:%Y-%m-%d}")
    return done


def emit_late_plants(
    day: pd.Timestamp,
    log_dir: Path = PLANTS_LOG_DIR,
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    inputs_dir: Path | None = None,
    now: pd.Timestamp | None = None,
    registry: Sequence[Variant] | None = None,
) -> dict[str, str]:
    """Issue the :data:`LATE_PLANT_VARIANTS` of ``day`` (``plants_cutband`` needs the
    P(corte) of D, issued after the plants' log): the plants' issue is rebuilt from its
    snapshot (it must reproduce the log bit for bit, else nothing is issued) and the
    variant is emitted stamped ``issued_at`` = ``now``, which must be before the first
    target hour (D+1 00:00 BRT): after it nothing is issued, never filled in later.
    Never raises (a failure is a ``::warning::``); returns ``{variant: status}``."""
    import forecast_plants as fp

    from data.contracts import FORTALEZA_TZ

    day = pd.Timestamp(day)
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    status: dict[str, str] = {}
    try:
        log_dir = Path(log_dir)
        root = shadow_root_of(log_dir)
        todo = [
            v
            for v in active(
                load_registry() if registry is None else registry, day, "plants"
            )
            if v.name in LATE_PLANT_VARIANTS
            and not shadow_path(day, v.name, root).exists()
        ]
        if not todo:
            return status
        if now >= (day + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ):
            warn(f"shadow late {day:%Y-%m-%d}: the target day has started; not issued")
            return status
        kwargs = {
            k: v
            for k, v in (
                ("cache_dir", cache_dir),
                ("models_dir", models_dir),
                ("inputs_dir", inputs_dir),
            )
            if v is not None
        }
        sink: dict = {}
        with tempfile.TemporaryDirectory() as tmp:
            _, exact = fp.replay(day, Path(tmp), log_dir=log_dir, sink=sink, **kwargs)
        if exact is not True:
            warn(f"shadow late {day:%Y-%m-%d}: production replay not exact; skipped")
            return status
        for group in sink["groups"]:
            for name, state in emit_plants(
                day,
                group["inputs"],
                group["forecast"],
                group["pre"],
                group["cal"],
                log_dir,
                issued_at=now,
                registry=todo,
                late=True,
            ).items():
                if state == "written" or name not in status:
                    status[name] = state
    except Exception as exc:  # noqa: BLE001 -- the shadow never stops anything
        warn(f"shadow late {day:%Y-%m-%d}: not issued: {exc!r}")
    return status


# --------------------------------------------------------------------------- #
# Scoreboard
# --------------------------------------------------------------------------- #


def _log_rows(
    directory: Path,
    column: str,
    value: str,
    start: pd.Timestamp,
    *,
    p_only: bool = False,
) -> pd.DataFrame:
    """The log files of ``directory``, the rows with ``log[column] == value`` issued
    from ``start`` on (``column``: ``tech`` for the NE logs, ``plant_id`` for the
    plants'). ``p_only``: the production recipe's rows of the NE production logs,
    also on the days another recipe was served (``serving.p_rows``): every cell's
    incumbent stays P, whatever ``config/serving.toml`` serves."""
    paths = sorted(Path(directory).glob("D+1_*.parquet"))
    parts = [
        serving.p_rows(pd.read_parquet(p), p) if p_only else pd.read_parquet(p)
        for p in paths
    ]
    if not parts:
        return pd.DataFrame()
    log = pd.concat(parts, ignore_index=True)
    log = log[
        (log[column] == value) & (pd.to_datetime(log["issue_date"]) >= start)
    ].copy()
    log["issue_date"] = pd.to_datetime(log["issue_date"]).astype("datetime64[ns]")
    return log


def _locked(log: pd.DataFrame) -> pd.Series:
    """Rows written before their issue's first target hour (the protocol's lock)."""
    first = log.groupby("issue_date")["target_time"].transform("min")
    return log["issued_at"] < first


def _frame(
    raw: pd.DataFrame,
    tech: str,
    calibrator: object | None = None,
    *,
    own_grid: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Replayed conformal interval and aligned dense quantiles of ``raw`` rows
    (production's calibrator unless ``calibrator`` is given; ``own_grid``: the
    variant's own grid, see :class:`PlantsCQR`, instead of the residual-window one)."""
    frame, aligned, _ = _replay(raw, tech, calibrator, own_grid=own_grid)
    return frame, aligned


def _replay(
    raw: pd.DataFrame,
    tech: str,
    calibrator: object | None = None,
    *,
    own_grid: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """:func:`_frame` plus the offsets the aligned grid was warped from (its shape,
    ``window - q50``; the own grid's normalised residual quantiles), so the grid can
    be re-aligned to the served band (:func:`_served`)."""
    raw = raw.reset_index(drop=True).copy()
    raw["issue_date"] = pd.to_datetime(raw["issue_date"]).astype("datetime64[ns]")
    if own_grid:
        conf, aligned, offsets = _own_grid_pass(raw, calibrator)
        shape = offsets.to_numpy()
    else:
        conf, aligned, window = dense_walk_forward(
            raw, make_calibrator(CALIBRATOR[tech]) if calibrator is None else calibrator
        )
        shape = window.to_numpy() - raw["q0.5"].to_numpy(float)[:, None]
    raw["conf_lo"], raw["conf_hi"] = conf["conf_lo"], conf["conf_hi"]
    return raw, aligned.to_numpy(), shape


def _served(
    dense: np.ndarray,
    offsets: np.ndarray,
    frame: pd.DataFrame,
    rows: pd.DataFrame,
    at: str,
) -> np.ndarray:
    """``dense`` with the rows of a locked log (``rows``, at the positions
    ``rows[at]`` of ``frame``) re-aligned to the band SERVED in that log
    (``f10``/``f90``), not to the one replayed today (since 2026-10-25, the user's
    decision; H112): a refit rewrites the seed and the ONS revises the realized. Rows
    without a finite served band keep the replay; the replayed band stays in
    ``frame``'s ``conf_lo``/``conf_hi`` for the replay check."""
    lo, hi = np.full(len(frame), np.nan), np.full(len(frame), np.nan)
    at_ = rows[at].to_numpy()
    lo[at_], hi[at_] = rows["f10"].to_numpy(float), rows["f90"].to_numpy(float)
    grid, _ = realign_to_served(dense, frame["q0.5"].to_numpy(float), offsets, lo, hi)
    return grid


@dataclass(frozen=True)
class _Series:
    """What a scoreboard cell scores: an NE aggregate (``plant`` is ``None``, ``key``
    the
    tech) or one plant (``key`` its id)."""

    key: str
    tech: str
    gen: pd.Series
    cap: float
    plant: Plant | None = None
    cache_dir: Path | None = None


def _dm(
    loss_var: np.ndarray,
    loss_prod: np.ndarray,
    days: np.ndarray,
    cap: float,
    metric: Mapping,
) -> dict:
    res = dm_test_by_day(
        loss_var,
        loss_prod,
        days,
        lag=int(metric["dm_hac_lag_days"]),
        horizon=int(metric["dm_horizon"]),
    )
    return {
        "n": res.n,
        "mean_diff_cap": res.mean_diff / cap,
        "stat": res.stat,
        "p": res.p_value,
    }


def _cell(  # noqa: PLR0913, PLR0915
    series: _Series,
    variant: Variant,
    root: Path,
    protocol: Mapping,
    models_dir: Path = MODELS_DIR,
    base: Variant | None = None,
) -> dict:
    """One scoreboard cell: ``variant`` against production, or against the log of
    ``base`` (another NE shadow, ``Variant.versus``; the "prod" columns hold it)."""
    import forecast_daily as fd
    import forecast_plants as fp

    tech, cap, gen, plant = series.tech, series.cap, series.gen, series.plant
    start = pd.Timestamp(protocol["holdout"]["prospective"]["start"])
    metric = protocol["metric"]
    shadow_dir = Path(root) / SHADOW_SUBDIR / variant.name
    if plant is None:
        prod_log = (
            _log_rows(root, "tech", series.key, start, p_only=True)
            if base is None
            else _log_rows(
                Path(root) / SHADOW_SUBDIR / base.name, "tech", series.key, start
            )
        )
        shad_log = _log_rows(shadow_dir, "tech", series.key, start)
    else:
        prod_log = _log_rows(Path(root) / "plants", "plant_id", plant.id, start)
        shad_log = _log_rows(shadow_dir, "plant_id", plant.id, start)
    cell: dict = {
        "n_days": 0,
        "n_late": 0,
        "dm": None,
        "dm_is": None,
        "dm_mse": None,
        "p_holm": np.nan,
        "check_prod_mw": np.nan,
        "check_var_mw": np.nan,
        "check_prod_by_day": {},
        "check_var_by_day": {},
    }
    if prod_log.empty or shad_log.empty:
        return cell
    if plant is None:
        hist = fd._calibration_history(tech, FAR, root)  # noqa: SLF001 -- same history as the issue
        as_history = _as_history
    else:
        hist = fp._calibration_history(  # noqa: SLF001
            plant, FAR, series.cache_dir, Path(root) / "plants"
        )
        as_history = lambda log: fp.logged_history(log, plant.id)  # noqa: E731
    hist["y"] = gen.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy()

    def build(who: Variant, log: pd.DataFrame) -> tuple:
        """The variant's replayed frame and aligned quantiles: its recipe's history
        (+ correction) with its own log where it has one."""
        recipe = RECIPES[who.name]
        fixed = hist.reset_index(drop=True)
        if recipe.own_seed:  # another model: production's history is not its history
            fixed = shadow_seed(who.name, models_dir)
        if recipe.scale_hl:  # the correction reads the model's raw history, y from gen
            fixed = scale_hl_history(fixed, log, tech)
            fixed["y"] = gen.reindex(pd.DatetimeIndex(fixed["target_time"])).to_numpy()
            fixed = scale_hl_corrector(fixed, cap)
        elif recipe.correct:
            fixed = recent_bias_correct(fixed, cap, **NE_BIAS)
        elif recipe.hl:
            fixed = hl_bias_correct(fixed, cap)
        mine = as_history(log)
        if recipe.cutband:  # the class of each day, from the P(corte) known on it
            _, classes = plant_classes(plant.id, FAR, Path(root))
            fixed["pclass"] = pd.to_datetime(fixed["issue_date"]).map(classes["pclass"])
            mine = mine.assign(
                pclass=pd.to_datetime(mine["issue_date"]).map(classes["pclass"])
            )
        fixed = pd.concat(
            [
                fixed[~pd.to_datetime(fixed["issue_date"]).isin(mine["issue_date"])],
                mine,
            ],
            ignore_index=True,
        )
        fixed["y"] = gen.reindex(pd.DatetimeIndex(fixed["target_time"])).to_numpy()
        fixed = fixed.sort_values(["issue_date", "hour"]).reset_index(drop=True)
        if recipe.scaled:
            fixed["scale"] = _scale(gen, fixed["issue_date"])
        frame_, dense_, offsets_ = _replay(
            fixed, tech, recipe.calibrator(tech, cap), own_grid=recipe.own_grid
        )
        return frame_, dense_, offsets_, recipe, fixed

    if base is None:
        prod_frame, prod_dense, prod_offsets = _replay(hist, tech)
    else:
        prod_frame, prod_dense, prod_offsets, _, _ = build(base, prod_log)
    var_frame, var_dense, var_offsets, recipe, fixed = build(variant, shad_log)
    if recipe.own_grid:  # descriptive: the same variant on production's grid shape
        _, shape_dense, shape_offsets = _replay(
            fixed, tech, recipe.calibrator(tech, cap)
        )
    shad_ok = shad_log[_locked(shad_log)]
    cell["n_late"] = int(
        shad_log["issue_date"].nunique() - shad_ok["issue_date"].nunique()
    )
    prod_ok = prod_log[_locked(prod_log)]
    days = sorted(set(shad_ok["issue_date"]) & set(prod_ok["issue_date"]))
    key = ["issue_date", "hour"]
    p = prod_frame.assign(_i=np.arange(len(prod_frame))).merge(
        prod_log[[*key, "clearsky_ghi", "q10", "q90"]].rename(
            columns={"q10": "f10", "q90": "f90"}
        ),
        on=key,
    )
    v = var_frame.assign(_j=np.arange(len(var_frame))).merge(
        shad_log[[*key, "q10", "q90"]].rename(columns={"q10": "f10", "q90": "f90"}),
        on=key,
    )
    # the CRPS is scored on the band each log SERVED, the grid re-aligned to it
    prod_dense = _served(prod_dense, prod_offsets, prod_frame, p, "_i")
    var_dense = _served(var_dense, var_offsets, var_frame, v, "_j")
    if recipe.own_grid:
        shape_dense = _served(shape_dense, shape_offsets, var_frame, v, "_j")
    both = p.merge(
        v[[*key, "_j", "conf_lo", "conf_hi", "q0.5", "f10", "f90"]],
        on=key,
        suffixes=("", "_v"),
    )
    both = both[both["issue_date"].isin(days) & both["y"].notna()]
    both = both[
        np.isfinite(prod_dense[both["_i"].to_numpy()]).all(axis=1)
        & np.isfinite(var_dense[both["_j"].to_numpy()]).all(axis=1)
    ]
    # no partial days: all 24 target hours, less the hours of a scheduled stop (they are
    # left out of the calibration history, hence out of both frames)
    stopped = (
        (prod_log["outage_mw"].fillna(0) > 0).groupby(prod_log["issue_date"]).sum()
        if "outage_mw" in prod_log
        else pd.Series(0, index=prod_log["issue_date"].unique())
    )
    expected = 24 - both["issue_date"].map(stopped).fillna(0)
    both = both[both.groupby("issue_date")["hour"].transform("count") == expected]
    if tech == "sol":
        both = both[both["clearsky_ghi"] > 0]
    if both.empty:
        return cell
    y = both["y"].to_numpy(float)
    crps_p = crps_dense_per_obs(y, prod_dense[both["_i"].to_numpy()])
    crps_v = crps_dense_per_obs(y, var_dense[both["_j"].to_numpy()])
    alpha = float(metric["interval_alpha"])
    is_p = interval_score(y, both["f10"], both["f90"], alpha)
    is_v = interval_score(y, both["f10_v"], both["f90_v"], alpha)
    q50_p, q50_v = both["q0.5"].to_numpy(float), both["q0.5_v"].to_numpy(float)
    day_label = both["issue_date"].to_numpy()
    n_days = int(both["issue_date"].nunique())
    skill, lo, hi = block_bootstrap_skill(y, q50_v, q50_p, day_label)
    from night_blend import crps_block_skill

    # (skill, low, high) of the full CRPS, 1 - variant/reference, 95 % block CI; read by
    # scripts/weekly_digest.py (the abandonment rules, docs/results/ne_scale_hl.md)
    cell["crps_skill"] = crps_block_skill(crps_v, crps_p, day_label)
    rmse = lambda q: float(np.sqrt(np.mean((y - q) ** 2)))  # noqa: E731
    cell.update(
        n_days=n_days,
        n_hours=len(both),
        crps_prod=float(crps_p.mean()) / cap,
        crps_var=float(crps_v.mean()) / cap,
        d_crps_pct=100.0 * (crps_v.mean() / crps_p.mean() - 1.0),
        is_prod=float(is_p.mean()) / cap,
        is_var=float(is_v.mean()) / cap,
        d_is_pct=100.0 * (is_v.mean() / is_p.mean() - 1.0),
        rmse_prod=rmse(q50_p),
        rmse_var=rmse(q50_v),
        rmse_d_pct=-100.0 * skill,
        rmse_ci=(-100.0 * hi, -100.0 * lo),
        cov_prod=coverage_rate(y, both["f10"], both["f90"]),
        cov_var=coverage_rate(y, both["f10_v"], both["f90_v"]),
    )
    if recipe.own_grid:
        crps_shape = crps_dense_per_obs(y, shape_dense[both["_j"].to_numpy()])
        cell["crps_shape_var"] = float(crps_shape.mean()) / cap
        cell["d_crps_shape_pct"] = 100.0 * (crps_shape.mean() / crps_p.mean() - 1.0)
    if n_days >= MIN_DAYS_FOR_DM:
        cell["dm"] = _dm(crps_v, crps_p, day_label, cap, metric)
        cell["dm_is"] = _dm(is_v, is_p, day_label, cap, metric)
        # confirmatory (H60): the squared error of the delivered median
        cell["dm_mse"] = _dm((y - q50_v) ** 2, (y - q50_p) ** 2, day_label, cap, metric)
    # replayed conformal interval vs the interval written in the locked files
    for tag, frame_, log in (("prod", p, prod_ok), ("var", v, shad_ok)):
        if "served_by" in log:  # a climatology day issued no conformal: none to replay
            log = log[log["served_by"] != LAST_RESORT]  # noqa: PLW2901
        sel = frame_[
            frame_["issue_date"].isin(log["issue_date"]) & frame_["conf_lo"].notna()
        ]
        # the files hold the interval clipped to [0, capacity at the issue] (the SIGA
        # one for the NE, as forecast_daily does; the plant's own for a plant), not to
        # the fixed reference capacity (the old way, kept as ``_ref_mw``: it flagged up
        # to 1858 MW of pure clipping)
        top = sel["issue_date"].map(_issue_caps(series, sel["issue_date"].unique()))
        gap = np.maximum(
            (sel["conf_lo"].clip(0, top) - sel["f10"]).abs(),
            (np.minimum(sel["conf_hi"], top) - sel["f90"]).abs(),
        )
        gap_ref = np.maximum(
            (sel["conf_lo"].clip(0, cap) - sel["f10"]).abs(),
            (sel["conf_hi"].clip(0, cap) - sel["f90"]).abs(),
        )
        cell[f"check_{tag}_mw"] = float(gap.max()) if len(gap) else np.nan
        cell[f"check_{tag}_ref_mw"] = float(gap_ref.max()) if len(gap) else np.nan
        cell[f"check_{tag}_by_day"] = {
            pd.Timestamp(d): (float(g), _has_snapshot(log, d))
            for d, g in gap.groupby(sel["issue_date"]).max().items()
        }
    cell["check_cap"] = cap
    return cell


def _issue_caps(series: _Series, days: Iterable) -> dict[pd.Timestamp, float]:
    """Capacity each issue day's interval was clipped to: the plant's, or the NE SIGA
    capacity in operation on the day, read from the local cache only (no refresh);
    the reference capacity when there is no cache."""
    if series.plant is not None:
        return {pd.Timestamp(d): float(series.plant.capacity_mw) for d in days}
    from data.sources.aneel_siga import SIGA_CACHE, ne_capacity_mw

    if not Path(SIGA_CACHE).is_file():
        return {pd.Timestamp(d): float(series.cap) for d in days}
    snapshot = pd.read_parquet(SIGA_CACHE)["snapshot"].iloc[0]
    return {
        pd.Timestamp(d): float(ne_capacity_mw(d, today=snapshot)[series.tech.upper()])
        for d in days
    }


def _has_snapshot(log: pd.DataFrame, day: pd.Timestamp) -> bool:
    """The emission of ``day`` recorded the hash of its input snapshot (exact replay
    possible); the earlier ones were replayed with today's seed, calibrator and ONS."""
    if "inputs_sha256" not in log:
        return False
    return bool(log.loc[log["issue_date"] == day, "inputs_sha256"].notna().any())


def _replayed(
    result: Mapping,
) -> dict[tuple[str, str, pd.Timestamp], tuple[float, bool, float]]:
    """``{(log, series, issue day): (gap MW, had a snapshot, capacity)}`` of every
    replayed emission. A "A vs B" cell contributes only A's log (B's is checked in its
    own)."""
    out: dict = {}
    for (name, key), c in result["cells"].items():
        for tag in ("prod", "var"):
            if tag == "prod" and " vs " in name:
                continue
            who = "produção" if tag == "prod" else name.split(" vs ")[0]
            for day, (gap, snap) in c.get(f"check_{tag}_by_day", {}).items():
                out[(who, key, day)] = (gap, snap, c["check_cap"])
    return out


def replay_gaps(
    result: Mapping,
) -> dict[tuple[str, str, pd.Timestamp], tuple[float, bool]]:
    """``{(log, series, issue day): (gap MW, had a snapshot)}`` of the emissions whose
    replayed interval is farther from the logged one than ``REPLAY_TOL_CAP`` x the
    capacity."""
    return {
        k: (gap, snap)
        for k, (gap, snap, cap) in _replayed(result).items()
        if gap > REPLAY_TOL_CAP * cap
    }


def _ne_log(tech: str, day: pd.Timestamp, root: Path) -> pd.DataFrame:
    """Production's (P's) rows of ``tech`` in the NE log of ``day``."""
    path = Path(root) / f"D+1_{day:%Y-%m-%d}.parquet"
    log = serving.p_rows(pd.read_parquet(path), path)
    return log[log["tech"] == tech]


def _own_inputs(log: pd.DataFrame, day: pd.Timestamp, root: Path) -> ri.Inputs | None:
    """The input snapshot whose hash the emission ``log`` recorded, if it is kept."""
    sha = log["inputs_sha256"].dropna().unique() if "inputs_sha256" in log else []
    snap = ri.locate(Path(root) / "inputs", day, sha[0]) if len(sha) == 1 else None
    return None if snap is None else ri.load(snap, sha[0])


def _day_snapshot(
    series: _Series, day: pd.Timestamp, root: Path
) -> tuple[pd.DataFrame, ri.Inputs] | None:
    """Production's logged rows of ``series`` on ``day`` and the input snapshot whose
    hash they recorded (the one the day's shadows were issued from); ``None`` without
    it."""
    if series.plant is None:
        log = _ne_log(series.tech, day, root)
    else:
        log = pd.read_parquet(Path(root) / "plants" / f"D+1_{day:%Y-%m-%d}.parquet")
        log = log[log["plant_id"] == series.key]
    inputs = _own_inputs(log, day, root)
    return None if inputs is None else (log, inputs)


def _variant_gap(  # noqa: PLR0913
    series: _Series,
    variant: Variant,
    day: pd.Timestamp,
    root: Path,
    protocol: Mapping,
    models_dir: Path = MODELS_DIR,
) -> float:
    """Largest gap between ``variant``'s logged band of ``day`` and its replay with the
    realized that the day's snapshot holds (today's after it). The variant's history is
    built from locked logs, seeds and P(corte) files, so the realized is the input a
    later ONS revision changes. NaN without the snapshot."""
    import forecast_plants as fp

    found = _day_snapshot(series, day, root)
    if found is None:
        return np.nan
    name = series.key if series.plant else f"ne_{series.tech}"
    read = fp._consumed(found[1].series[name], day).astype(float)  # noqa: SLF001
    gen = read.combine_first(series.gen)
    cell = _cell(replace(series, gen=gen), variant, root, protocol, models_dir)
    return float(cell["check_var_by_day"].get(day, (np.nan, False))[0])


def _emission_gap(series: _Series, day: pd.Timestamp, root: Path) -> float:
    """Largest gap between production's logged band of ``day`` and the conformal
    rebuilt from the emission's own inputs: the ONS of its snapshot and the
    calibration history whose hash it recorded (the seed it read, kept next to the
    snapshots, when a refit rewrote the one on disk). NaN when those inputs cannot be
    rebuilt. The model's raw quantiles are the log's (the snapshot replay of
    ``forecast_daily`` / ``forecast_plants`` checks them bit for bit)."""
    import forecast_daily as fd
    import forecast_plants as fp

    nxt = day + pd.Timedelta(days=1)  # the history through ``day``: its own rows last
    if series.plant is None:
        name, seeds = (
            f"ne_{series.tech}",
            ri.stored_seeds(Path(root) / "inputs", series.tech),
        )
        history = lambda seed: fd._calibration_history(series.tech, nxt, root, seed)  # noqa: E731, SLF001
    else:
        name, seeds = series.key, []
        history = lambda _: fp._calibration_history(  # noqa: E731, SLF001
            series.plant, nxt, series.cache_dir, Path(root) / "plants"
        )
    found = _day_snapshot(series, day, root)
    if found is None:
        return np.nan
    log, inputs = found
    want = inputs.meta["history_sha256"][
        series.plant.id if series.plant else series.tech
    ]
    want = want["cal"] if series.plant else want
    for seed in [None, *seeds]:
        hist = history(seed)
        if ri.table_sha256(hist[hist["issue_date"] < day]) == want:
            break
    else:
        return np.nan
    read = fp._consumed(inputs.series[name], day)  # noqa: SLF001
    hist = hist.assign(y=read.reindex(pd.DatetimeIndex(hist["target_time"])).to_numpy())
    conf = conformalize(hist, make_calibrator(CALIBRATOR[series.tech]))
    cap = (
        series.plant.capacity_mw
        if series.plant
        else inputs.meta["capacity_mw"][series.tech]
    )
    both = conf[conf["issue_date"] == day].merge(log[["hour", "q10", "q90"]], on="hour")
    if both.empty:
        return np.nan
    return float(
        np.maximum(
            (both["conf_lo"].clip(0, cap) - both["q10"]).abs(),
            (both["conf_hi"].clip(0, cap) - both["q90"]).abs(),
        ).max(skipna=False)  # an hour not rebuilt is NaN: no pass
    )


def emission_gaps(
    result: Mapping,
    series: Mapping[str, _Series],
    root: Path,
    protocol: Mapping | None = None,
    models_dir: Path = MODELS_DIR,
) -> dict[tuple[str, str, pd.Timestamp], float]:
    """:func:`_emission_gap` of every production emission from ``REPLAY_STRICT_FROM``
    on that has a snapshot, within the tolerance or not: a band that its own inputs do
    not rebuild diverged, however small the gap with today's ONS (~0.5 s a day and
    series). A shadow emission is rebuilt the same way (:func:`_variant_gap`) only
    when today's gap is above the tolerance, the one that would fail (a whole cell
    replay each), and did not read an implausible ONS (``result["implausible"]``: a
    FALHA by its cause, that no rebuild turns into a revision). An emission whose
    inputs cannot be read is NaN, never a crash of the board: a FALHA when today's gap
    is above the tolerance too."""
    out = {}
    above, bad = replay_gaps(result), result.get("implausible", {})
    variants = {v.name: v for v in result.get("variants", ())}
    for (who, key, day), (_, snap, _) in _replayed(result).items():
        if not snap or day < REPLAY_STRICT_FROM:
            continue
        k = (who, key, day)
        if who != "produção" and (k not in above or who not in variants or k in bad):
            continue
        try:
            out[(who, key, day)] = (
                _emission_gap(series[key], day, root)
                if who == "produção"
                else _variant_gap(
                    series[key],
                    variants[who],
                    day,
                    root,
                    protocol or load_protocol(),
                    models_dir,
                )
            )
        except Exception as exc:  # noqa: BLE001 -- unreadable inputs: a FALHA, not a crash
            logger.warning("%s %s: emission not rebuilt: %r", key, day.date(), exc)
            out[(who, key, day)] = np.nan
    return out


def implausible_inputs(
    result: Mapping, series: Mapping[str, _Series], root: Path
) -> dict[tuple[str, str, pd.Timestamp], list[tuple[str, pd.Timestamp, float]]]:
    """``forecast_daily.implausible_days`` of the ONS that each NE emission (production
    or shadow) from ``REPLAY_STRICT_FROM`` on read (the snapshot its log recorded), for
    its own tech's column: a partial ONS file read as data (11-14..16) rebuilds exactly
    from the snapshot, so the exact replay alone tells it as a revision. The shadows
    record production's snapshot, so they read the same file."""
    import forecast_daily as fd

    out = {}
    for (who, key, day), (_, snap, _) in _replayed(result).items():
        if not snap or day < REPLAY_STRICT_FROM:
            continue
        if (s := series[key]).plant:  # the plants' ONS is no NE store: not checked
            continue
        try:
            if who == "produção":
                log = _ne_log(s.tech, day, root)
            else:
                log = pd.read_parquet(
                    Path(root) / "shadow" / who / f"D+1_{day:%Y-%m-%d}.parquet"
                )
                log = log[log["tech"] == s.tech] if "tech" in log else log
            inputs = _own_inputs(log, day, root)
        except Exception as exc:  # noqa: BLE001 -- unreadable: emission_gaps fails it
            logger.warning("%s %s: snapshot not read: %r", key, day.date(), exc)
            continue
        if inputs is None:
            continue
        store = fd._store_frame(inputs.series)  # noqa: SLF001
        bad = [b for b in fd.implausible_days(store, day) if b[0] == f"ne_{s.tech}"]
        if bad:
            out[(who, key, day)] = bad
    return out


def _revised(result: Mapping) -> dict[tuple[str, str, pd.Timestamp], float]:
    """The gaps that the emission's own inputs rebuild exactly: the ONS revised the
    realized after the issue, the emission is reproducible. Not one that read an
    implausible ONS (:func:`implausible_inputs`): that one is a FALHA."""
    gaps, bad = replay_gaps(result), result.get("implausible", {})
    return {
        k: g
        for k, g in result.get("exact", {}).items()
        if k in gaps and k not in bad and np.isfinite(g) and g <= EXACT_TOL_MW
    }


def _diverged(result: Mapping) -> dict[tuple[str, str, pd.Timestamp], float]:
    """The emissions that their own inputs rebuild to another band."""
    return {
        k: g
        for k, g in result.get("exact", {}).items()
        if np.isfinite(g) and g > EXACT_TOL_MW
    }


def replay_failures(result: Mapping) -> list[str]:
    """The emissions from ``REPLAY_STRICT_FROM`` on that the run must fail: a gap of
    :func:`replay_gaps` that the emission's own inputs do not explain, and any band
    that its own inputs rebuild to another one (:func:`emission_gaps`), within the
    tolerance or not; and any that read an implausible ONS
    (:func:`implausible_inputs`)."""
    revised, exact, every = _revised(result), result.get("exact", {}), _replayed(result)
    bad = result.get("implausible", {})
    above = {k for k in replay_gaps(result) if k[2] >= REPLAY_STRICT_FROM}
    failed = (above - revised.keys() - bad.keys()) | _diverged(result).keys()
    lines = [
        (
            k,
            f"{every[k][0]:.1f} MW"
            + (
                f" (com as entradas da emissão: {_f(exact[k], 3)} MW)"
                if k in exact
                else ""
            ),
        )
        for k in failed
    ]
    lines += [
        (
            k,
            "entrada implausível na emissão: "
            + "; ".join(
                f"{col} {d:%Y-%m-%d} a {r:.0%} da mediana dos 7 dias anteriores"
                for col, d, r in b
            ),
        )
        for k, b in bad.items()
    ]
    return [f"{w} / {key} {day:%Y-%m-%d}: {m}" for (w, key, day), m in sorted(lines)]


def _verdict(cell: Mapping, alpha: float, min_days: int, primary: str = "crps") -> str:
    """The pre-registered reading of one cell. ``crps``: the protocol's rule (CRPS
    DM-HLN, Holm). ``interval_score`` (``plants_cqr``,
    docs/results/plants_cqr_shadow.md):
    the interval score decides, and a better one is accepted only with the coverage in
    0.80 +- 0.03 and a CRPS (the variant's own grid) not significantly worse."""
    n = cell["n_days"]
    if primary == "crps":
        if n < min_days or cell["dm"] is None:
            return f"ainda não significativo (n={n})"
        if cell["p_holm"] < alpha:
            better = cell["dm"]["mean_diff_cap"] < 0
            return "significativo: a variante é " + ("melhor" if better else "pior")
        return "não significativo"
    if n < min_days or cell["dm_is"] is None:
        return f"ainda não significativo (n={n})"
    if cell["p_holm"] >= alpha:
        return "não significativo"
    if cell["dm_is"]["mean_diff_cap"] >= 0:
        return "significativo: a variante é pior"
    if abs(cell["cov_var"] - 0.80) > COVERAGE_BAND + 1e-9:
        return "interval score melhor, mas a cobertura sai de 0,80 ± 0,03"
    crps_worse = (
        cell["dm"] is not None
        and cell["dm"]["mean_diff_cap"] > 0
        and cell["p_holm_crps"] < alpha
    )
    if crps_worse:
        return "interval score melhor, mas o CRPS na grade própria é pior"
    return "significativo: a variante é melhor"


def scoreboard(  # noqa: PLR0913
    root: Path,
    gen: Mapping[str, pd.Series],
    protocol: Mapping,
    registry: Sequence[Variant],
    capacity: Mapping[str, float],
    *,
    techs: Sequence[str] = TECHS,
    models_dir: Path = MODELS_DIR,
    plants: Sequence[Plant] = (),
    plant_gen: Mapping[str, pd.Series] | None = None,
    cache_dir: Path | None = None,
) -> dict:
    """``{"cells": {(variant, series): metrics}, ...}`` for every active variant, over
    the series it is declared for: the NE techs (``series`` = the tech) and, for
    ``scope = "plants"``, each of ``plants`` of its techs (``series`` = the plant id).
    The Holm family is exactly those cells; each contributes the p-value of its
    variant's primary metric (CRPS, or the interval score for ``plants_cqr``)."""
    promo = protocol["promotion"]
    variants = [v for v in registry if v.status == "active"]
    cells: dict[tuple[str, str], dict] = {}
    series_of: dict[str, _Series] = {}
    for variant in variants:
        if variant.scope == "ne":
            todo = [
                _Series(t, t, gen[t], float(capacity[t]))
                for t in techs
                if t in variant.techs
            ]
        else:
            todo = [
                _Series(
                    p.id,
                    p.tech,
                    (plant_gen or {}).get(p.id, pd.Series(dtype=float)),
                    float(p.capacity_mw),
                    p,
                    cache_dir,
                )
                for p in plants
                if p.tech in variant.techs
            ]
        by_all = {v.name: v for v in registry}
        for series in todo:
            series_of[series.key] = series
            cell = _cell(series, variant, Path(root), protocol, models_dir)
            cell["primary"] = variant.primary
            cell["in_family"] = variant.family
            cells[(variant.name, series.key)] = cell
            if variant.versus and variant.scope == "ne":
                # H60: the same variant against another shadow's log, one more
                # declared comparison of the family
                vs = _cell(
                    series, variant, Path(root), protocol, models_dir,
                    by_all[variant.versus],
                )  # fmt: skip
                vs["primary"] = variant.primary
                vs["in_family"] = variant.family
                cells[(f"{variant.name} vs {variant.versus}", series.key)] = vs

    def primary_p(cell: Mapping) -> float:
        test = cell["dm_is"] if cell["primary"] == "interval_score" else cell["dm"]
        return test["p"] if test else 1.0  # untested = 1

    # the Holm family: the declared cells of the variants with ``family = true``; a
    # descriptive variant (``family = false``) is scored and shown, never counted
    members = [k for k, c in cells.items() if c["in_family"]]
    # protocol v3: m is declared and a missing cell counts as p = 1; a retired family
    # variant (an abandonment rule) keeps its declared cells, so the survivors'
    # correction never gets lighter
    m = len(members) + sum(
        len([t for t in techs if t in v.techs]) * (2 if v.versus else 1)
        if v.scope == "ne"
        else len([p for p in plants if p.tech in v.techs])
        for v in registry
        if v.status != "active" and v.family
    )
    holm = dict(
        zip(
            members,
            holm_adjust([primary_p(cells[k]) for k in members], m=m) if members else [],
            strict=True,
        )
    )
    # the interval-score variants' second family: CRPS "not worse", Holm over its cells
    crps_keys = [k for k in members if cells[k]["primary"] == "interval_score"]
    holm_crps = dict(
        zip(
            crps_keys,
            holm_adjust(
                [cells[k]["dm"]["p"] if cells[k]["dm"] else 1.0 for k in crps_keys]
            ),
            strict=True,
        )
    )
    for key, cell in cells.items():
        cell["p_holm"] = float(holm.get(key, np.nan))
        cell["p_holm_crps"] = float(holm_crps.get(key, np.nan))
        cell["family"] = len(members)
        cell["verdict"] = (
            _verdict(
                cell, float(promo["alpha"]), int(promo["min_days"]), cell["primary"]
            )
            if cell["in_family"]
            else f"descritiva, fora do Holm (n={cell['n_days']})"
        )
    labels = {**LABELS, **{p.id: p.id for p in plants}}
    result = {
        "cells": cells,
        "variants": variants,
        "techs": list(techs),
        "labels": labels,
        "holm_m": m,
    }
    result["implausible"] = implausible_inputs(result, series_of, Path(root))
    result["exact"] = emission_gaps(result, series_of, Path(root), protocol, models_dir)
    return result


def _f(x: float | None, d: int = 3) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


# below it the comparison columns say "sem leitura" (one day is not a rate)
MIN_READING_DAYS = 7
# The replayed conformal interval vs the logged one (the "Verificações" of the board).
# On the day the ONS store has not been revised since the issue the two agree to the
# last digit; the gaps of the older issues have known causes (``_REPLAY_CAUSES``), so
# they are a warning with their count. From ``REPLAY_STRICT_FROM`` on, a gap above
# ``REPLAY_TOL_CAP`` x capacity (ONS revisions seen so far: <= 1.3 %) fails the run.
REPLAY_TOL_CAP = 0.03
REPLAY_STRICT_FROM = pd.Timestamp("2026-10-22")
# Rebuilt from its own snapshot an emission reproduces its band to the last digit
# (every production day 10-17..11-06, NE and plants); above this it diverged.
EXACT_TOL_MW = 1e-6
_REPLAY_CAUSES = {
    False: "sem snapshot das entradas (emitidas antes de 2026-10-17): o placar "
    "recalcula com a semente, o calibrador e o ONS de hoje, e a semente foi "
    "regravada pela recalibração de 2026-10-14 (a NE solar também trocou de "
    "calibrador de 10-13 para 10-14)",
    True: "com snapshot: o placar recalcula com o ONS de hoje, e o ONS revisou o "
    "gerado depois da emissão (com o ONS sem revisão, 2026-10-21, a diferença é 0)",
}
NO_READING = f"n < {MIN_READING_DAYS}: sem leitura"


def render_replay_check(result: Mapping) -> str:
    """The warning/failure lines that open the "Verificações" section."""
    known = {k: v for k, v in replay_gaps(result).items() if k[2] < REPLAY_STRICT_FROM}
    lines: list[str] = []
    if known or replay_failures(result):
        lines += [
            "**Aviso**: o intervalo conformal reproduzido não bate com o gravado em "
            f"{len(known)} emissões antigas (log x série x dia) acima de "
            f"{REPLAY_TOL_CAP:.0%} da capacidade. Causas conhecidas: "
            + "; ".join(
                f"{sum(1 for _, s in known.values() if s is snap)} {why}"
                for snap, why in _REPLAY_CAUSES.items()
            )
            + f". Desde {REPLAY_STRICT_FROM:%Y-%m-%d} uma diferença assim reprova o "
            "placar.",
            "",
        ]
        lines += [f"**FALHA**: {m}" for m in replay_failures(result)]
    if revised := _revised(result):
        lines += [
            "",
            f"**Revisão do ONS**: em {len(revised)} emissões desde "
            f"{REPLAY_STRICT_FROM:%Y-%m-%d} o intervalo refeito com o ONS de hoje se "
            f"afasta do gravado mais que {REPLAY_TOL_CAP:.0%} da capacidade, e refeito "
            "com as entradas da própria emissão (o ONS do snapshot e o histórico com "
            "o hash que ela gravou) é o gravado: o ONS revisou o gerado depois da "
            "emissão. Não reprovam o placar.",
            "",
            *(
                f"- {who} / {key} {day:%Y-%m-%d}: "
                f"{replay_gaps(result)[(who, key, day)][0]:.1f} MW com o ONS de hoje, "
                f"{g:.3f} MW com as entradas da emissão"
                for (who, key, day), g in sorted(revised.items())
            ),
            "",
        ]
    n_prod = sum(k[0] == "produção" for k in result.get("exact", {}))
    lines += [
        "A diferença recorta o intervalo reproduzido na capacidade do dia da emissão "
        "(a SIGA no NE, a da usina nas usinas), como a emissão faz; o caminho antigo, "
        "recortado na capacidade de referência, vai entre parênteses. Um dia servido "
        "pela climatologia (sem modelo, sem conformal) fica fora: não há intervalo "
        "conformal a reproduzir. Desde "
        f"{REPLAY_STRICT_FROM:%Y-%m-%d} toda emissão da produção com snapshot "
        f"({n_prod} hoje) é também refeita com as próprias "
        "entradas, e reprova se não voltar ao gravado, ainda que dentro da tolerância. "
        "Uma emissão de sombra acima da tolerância "
        f"({len(result.get('exact', {})) - n_prod} hoje) é refeita com o realizado do "
        "snapshot do dia, e reprova se não voltar ao gravado.",
        "",
    ]
    if lost := sorted(k for k, g in result.get("exact", {}).items() if np.isnan(g)):
        lines += [  # within the tolerance they pass: listed, so a hole cannot grow
            "**Sem reconstrução**: "
            + ", ".join(f"{w} / {k} {d:%Y-%m-%d}" for w, k, d in lost)
            + " (as entradas da própria emissão não as refazem; dentro da tolerância "
            "não reprovam).",
            "",
        ]
    return "\n".join(lines)


def render(result: Mapping, protocol: Mapping, *, today: str) -> str:  # noqa: PLR0915
    promo, pro = protocol["promotion"], protocol["holdout"]["prospective"]
    labels = result.get("labels", LABELS)
    m = result.get(
        "holm_m", sum(c.get("in_family", True) for c in result["cells"].values())
    )
    lines = [
        "# Placar das previsões-sombra",
        "",
        f"Gerado em {today} por `scripts/shadow.py scoreboard`. Protocolo "
        f"`config/eval_protocol.toml` v{protocol['protocol']['version']} "
        f"(sha256 `{sha256_of(PROTOCOL_PATH)[:12]}`).",
        "",
        "Uma variante-sombra é emitida e travada junto com a produção (mesmo "
        "snapshot de insumos, mesmo modelo cru) e nunca é servida. Aqui ela é "
        "comparada com a produção só no holdout prospectivo: dias de emissão a "
        f"partir de {pro['start']}, gravados antes da primeira hora-alvo, com as "
        "24 horas-alvo publicadas, e só os dias em que produção e variante têm "
        "emissão. Métrica primária: CRPS completo (99 níveis) da distribuição "
        "alinhada ao entregue; a das variantes que declaram outra no registro "
        "(`plants_cqr`: o interval score de α = 0,2 do intervalo entregue, "
        "`docs/results/plants_cqr_shadow.md`) é a que está na coluna "
        '"primária". Teste: Diebold-Mariano com variância HAC e '
        "correção HLN sobre a diferença diária da métrica; Holm sobre as "
        f"{m} comparações declaradas (variantes ativas × "
        "séries declaradas de cada uma: os agregados do NE e cada usina), cada "
        "uma com o p da métrica primária da sua variante; "
        f"α = {promo['alpha']}; exige n ≥ {promo['min_days']} dias. "
        f"Enquanto n < {promo['min_days']}, nada aqui promove coisa alguma.",
        "",
        "Faixa pontuada = a servida no log travado (desde 2026-10-25, decisão do "
        "usuário): o interval score e a cobertura usam o q10/q90 gravado em cada "
        "log (produção e variante), e a grade densa do CRPS é realinhada a essa "
        "faixa com a forma da janela (em `plants_cqr`, a da grade própria). A faixa "
        "refeita hoje (um refit reescreve a semente, o ONS revisa o realizado) só "
        "alimenta a verificação da reprodução.",
        "",
        "## Variantes",
        "",
        "| variante | escopo | séries | início | status | primária | descrição |",
        "|---|---|---|---|---|---|---|",
    ]
    for v in result["variants"]:
        lines.append(
            f"| `{v.name}` | {v.scope} | {', '.join(v.techs)} | {v.start:%Y-%m-%d} "
            f"| {v.status}{'' if v.family else ' (descritiva, fora do Holm)'} "
            f"| {v.primary} | {v.description} |"
        )
    lines += [
        "",
        "## Resultado",
        "",
        "Δ = variante − produção (negativo = a variante é melhor); nas linhas "
        '"`A vs B`" (H60) a referência é o log da sombra B, não a produção (as '
        'colunas "prod." mostram B). CRPS e interval '
        "score (IS, α = 0,2) em fração da capacidade de referência (a do NE, ou a "
        "da usina); RMSE da mediana entregue, em MW; "
        "IC 95 % do RMSE por bootstrap de blocos de 7 dias. O CRPS de `plants_cqr` "
        "está na grade alinhada aos quantis próprios da variante; o da produção, na "
        "grade do protocolo.",
        "",
        "| variante | série | dias (n) | CRPS prod. | CRPS var. | Δ CRPS % "
        "| IS prod. | IS var. | Δ IS % "
        "| RMSE prod. | RMSE var. | Δ RMSE % [IC 95 %] | cob. prod. | cob. var. "
        "| DM-HLN (CRPS) | p (CRPS) | p (IS) | p (MSE) | primária "
        f"| p Holm (m={m}) | veredito |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    few: list[str] = []  # the raw numbers of the cells with 0 < n < MIN_READING_DAYS
    for (name, key), c in result["cells"].items():
        dm, dm_is = c["dm"], c["dm_is"]
        prime = dm_is if c["primary"] == "interval_score" else dm  # the primary test
        ci = c.get("rmse_ci")
        d_rmse = (
            "—"
            if ci is None
            else f"{_f(c['rmse_d_pct'], 2)} [{_f(ci[0], 2)}; {_f(ci[1], 2)}]"
        )
        cols = {  # the comparison readings; a few days is not a reading
            "Δ CRPS %": _f(c.get("d_crps_pct"), 2),
            "Δ IS %": _f(c.get("d_is_pct"), 2),
            "Δ RMSE % [IC 95 %]": d_rmse,
            "cob. prod.": _f(c.get("cov_prod"), 3),
            "cob. var.": _f(c.get("cov_var"), 3),
        }
        if 0 < c["n_days"] < MIN_READING_DAYS:
            few.append(
                f"- `{name}` / {labels[key]} (n = {c['n_days']}): "
                + "; ".join(f"{k} {v}" for k, v in cols.items())
            )
            cols = dict.fromkeys(cols, NO_READING)
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{name}`",
                    labels[key],
                    str(c["n_days"]),
                    _f(c.get("crps_prod"), 4),
                    _f(c.get("crps_var"), 4),
                    cols["Δ CRPS %"],
                    _f(c.get("is_prod"), 4),
                    _f(c.get("is_var"), 4),
                    cols["Δ IS %"],
                    _f(c.get("rmse_prod"), 1),
                    _f(c.get("rmse_var"), 1),
                    cols["Δ RMSE % [IC 95 %]"],
                    cols["cob. prod."],
                    cols["cob. var."],
                    "—" if dm is None else _f(dm["stat"], 2),
                    "—" if dm is None else _f(dm["p"], 4),
                    "—" if dm_is is None else _f(dm_is["p"], 4),
                    "—" if c["dm_mse"] is None else _f(c["dm_mse"]["p"], 4),
                    "interval score" if c["primary"] == "interval_score" else "CRPS",
                    "—" if prime is None else _f(c["p_holm"], 4),
                    c["verdict"],
                ]
            )
            + " |"
        )
    if few:
        lines += [
            "",
            f"Células com n < {MIN_READING_DAYS} não têm leitura (poucos dias não dão "
            "uma taxa: uma cobertura de 0,231 com n = 1 são 3 horas de sol). Os "
            "números, só para auditoria, não para leitura:",
            "",
            *few,
        ]
    lines += ["", "## Verificações", ""]
    lines += render_replay_check(result).split("\n")
    for (name, key), c in result["cells"].items():
        extra = ""
        if "crps_shape_var" in c:
            extra = (
                " CRPS da variante com a grade de forma da produção (descritivo, a do "
                f"H48): {_f(c['crps_shape_var'], 4)} ({_f(c['d_crps_shape_pct'], 2)} % "
                "contra a produção)."
            )
        lines.append(
            f"- `{name}` / {labels[key]}: maior diferença entre o intervalo "
            "conformal reproduzido e o gravado: produção "
            f"{_f(c['check_prod_mw'], 3)} MW, variante {_f(c['check_var_mw'], 3)} "
            f"MW (recorte na referência: {_f(c.get('check_prod_ref_mw'), 3)} / "
            f"{_f(c.get('check_var_ref_mw'), 3)} MW); emissões da variante fora do "
            f"prazo (gravadas depois da primeira hora-alvo, não contam): {c['n_late']}."
            + extra
        )
    lines.append("")
    return "\n".join(lines)


def _gen_from_store() -> dict[str, pd.Series]:
    store = pd.read_parquet(ONS_STORE)
    return {
        t: store.set_index("timestamp")[f"ne_{t}"].dropna().astype(float)
        for t in ("sol", "eol")
    }


def _plants_from_config() -> tuple[list[Plant], dict[str, pd.Series]]:
    from data.plants import PLANT_CACHE_DIR, load_plant_series, load_plants

    plants = load_plants(Path("config/plants.toml"), None)
    return plants, {
        p.id: load_plant_series(p, PLANT_CACHE_DIR).astype(float).dropna()
        for p in plants
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backfill", help="shadow for logged issues that have a snapshot")
    late = sub.add_parser(
        "emit-late", help="issue the plants variants that read the P(corte) of D"
    )
    late.add_argument("--date", type=pd.Timestamp, default=None)
    ens = sub.add_parser(
        "emit-ens", help="issue the NE variants that read the IFS ENS run of D (ne_ens)"
    )
    ens.add_argument("--date", type=pd.Timestamp, default=None)
    ens.add_argument("--root", type=Path, default=FORECAST_DIR)
    ens.add_argument(
        "--rehearse",
        type=Path,
        default=None,
        help="rehearsal of a past day: write into this directory (a copy of the "
        "production log and of the earlier shadow logs), never into --root",
    )
    ens.add_argument(
        "--run-file", type=Path, default=None, help="rehearsal: the stored run of D"
    )
    ens.add_argument(
        "--now", type=pd.Timestamp, default=None, help="rehearsal: the clock (UTC)"
    )
    board = sub.add_parser("scoreboard", help="write docs/results/shadow_scoreboard.md")
    board.add_argument("--out", type=Path, default=OUT_PATH)
    board.add_argument("--root", type=Path, default=FORECAST_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.cmd == "emit-late":
        day = args.date or pd.Timestamp.now("UTC-03:00").normalize().tz_localize(None)
        print(f"shadow late {day:%Y-%m-%d}: {emit_late_plants(day) or 'nothing to do'}")
        return 0
    if args.cmd == "emit-ens":
        day = args.date or pd.Timestamp.now("UTC-03:00").normalize().tz_localize(None)
        if args.rehearse is not None:
            status = rehearse_ens(
                day, args.rehearse, args.root, args.run_file, args.now
            )
            print(f"shadow ens rehearsal {day:%Y-%m-%d} -> {args.rehearse}: {status}")
            return 0
        print(
            f"shadow ens {day:%Y-%m-%d}: {emit_ens(day, args.root) or 'nothing to do'}"
        )
        return 0
    if args.cmd == "backfill":
        done = backfill()
        print(f"shadow backfill (NE): {done or 'nothing to do'}")
        done = backfill_plants()
        print(f"shadow backfill (plants): {done or 'nothing to do'}")
        return 0
    from data.plants import PLANT_CACHE_DIR
    from evaluation.prospective import reference_capacity

    protocol = load_protocol()
    plants, plant_gen = _plants_from_config()
    result = scoreboard(
        args.root,
        _gen_from_store(),
        protocol,
        load_registry(),
        reference_capacity(),
        plants=plants,
        plant_gen=plant_gen,
        cache_dir=PLANT_CACHE_DIR,
    )
    text = render(
        result, protocol, today=pd.Timestamp.now("UTC-03:00").date().isoformat()
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    logger.info("wrote %s", args.out)
    if failures := replay_failures(result):
        logger.error("replayed interval != logged one: %s", "; ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
