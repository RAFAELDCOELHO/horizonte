#!/usr/bin/env python
"""Train the artifact of a shadow variant with a model of its own (ne_aifs, ne_points,
sol_points).

``ne_points`` (docs/results/ne_nwp_points.md, H50) is the production recipe plus the
9 capacity-weighted regional wind indices of the 18 SIGA wind-farm points, trained from
the NWP archive start (2024-03-01); its index cache is the committed
``data/operational/nwp_cache/<model>/idx_<region>`` (``ne_nwp_points.sync_index`` brings
it up to date: 3 models x 18 points, only the open months), its seed the experiment's
walk-forward of arm A. ``--variant`` picks one (default ``ne_aifs``); the text below
describes ``ne_aifs``, ``ne_points`` follows it with ``eol_points`` for ``eol_aifs``.

``sol_points`` (docs/results/ne_solar_points.md, arm A of H53, tested as H55) is the
production NE SOLAR recipe plus the 27 capacity-weighted regional GHI/cloud indices
of the 12 SIGA UFV points, trained from 2024-03-01 like ``ne_points``; its index cache
is the committed ``data/operational/nwp_cache/<model>/sidx_<region>``
(``ne_solar_points.sync_index``: 3 models x 12 points, only the open months), its
seed the H53 walk-forward of arm A (``operational_d1_preds_solpts_h53_A.parquet``),
its artifact ``sol_points`` (``shadow/sol_points.json.gz``). The calibrator and the
promotion gate are the solar ones.

``ne_scale_hl`` (docs/results/ne_scale_hl.md, H67, DESCRIPTIVE: outside the Holm
family) is the production NE wind recipe (GFS + IFS + ICON, no new input) fitted with a
CONSTANT ``scale`` per fit: ``c_fit`` = the production ``scale`` of the training row of
the latest issue day (``ne_scale_const.fit_month``), recorded in the artifact meta as
``scale_const``; trained from 2024-03-01, artifact ``shadow/eol_scale_hl.json.gz``. Its
seed is the walk-forward of that very recipe over the same frame
(``ne_scale_const.walk_forward``), written once, cut the day before the variant's
``start``. It has no promotion gate: the gate scores a candidate with the rolling
``scale`` of the frame, which is not what this model is served with; a bad refit is
caught by ``assert_nwp_complete`` and by the replay.

``ne_ens`` (docs/results/ne_ifs_ens.md, H76b, DESCRIPTIVE: outside the Holm family) is
the production NE wind recipe (GFS + IFS + ICON) plus the 12 IFS ENS columns of the
dynamical.org (arm E of H76a), trained from 2024-03-01 with the production calibrator;
artifact ``shadow/eol_ens.json.gz``, seed the arm E walk-forward of H76a
(``data/processed/ne_ifs_ens/arm_E.parquet``, written once). The refit needs no
dynamical.org dependency and no ``data/raw/ifs_ens``: the features of every issue day
come from ``shadow_ens.history`` (the committed history file plus the shadow's logs).

``ne_ens_mos`` (docs/results/ne_ens_members.md, H90, arm EG) is ``ne_ens`` plus the 5
``mos_*`` columns of the member-by-member power curve: for the month M, the study's own
``month_columns`` (the training rows cross-fitted over 5 contiguous blocks of issue
days), then ``fit_month_model`` on production's features + 12 + 5, exactly what the
H90 walk-forward fits for M; the curve M's own issue days get (fitted on all M's fit
rows, ``shadow_ens.fit_month_curve``) is stored in the artifact as
``meta["mos_curve"]``. The member winds come from ``shadow_ens.wind_history`` (the
committed ``members.parquet`` plus the shadow's logs), so the refit needs neither
``data/raw/ifs_ens`` nor the dynamical.org. Seed: arm EG's walk-forward
(``data/processed/ne_ens_members/arm_EG.parquet``, written once). No promotion gate,
as ``ne_scale_hl``: the gate scores the candidate and the active artifact on one frame,
and the ``mos_*`` column of a row depends on the month's curve (a training row's is
out-of-fold, an issue row's is the full curve), so no single frame carries what each
version was served with; a bad refit is caught by ``assert_nwp_complete``, by the
replay and by the scoreboard.

``ne_points_reg_bag`` (docs/results/ne_points_reg_bag.md, H103, arm AB8, DESCRIPTIVE)
is ``ne_points``' recipe (the same frame and features) with H98's regularization R
(``colsample_bytree`` 0.7, ``min_child_samples`` 40) at the 8 seeds 0..7: for the month
M, eight ``fit_month_model`` fits that differ only in ``random_state``, exactly what the
H103 walk-forward fits for M (``ne_ensemble_control.walk_forward_with``). One artifact,
``shadow/eol_points_reg_bag.json.gz``: the seed-0 model with the boosters of seeds 1..7
in ``meta["bag_members"]`` (``shadow.BagModel`` serves the 1/8 quantile mean). Seed: the
bag's own walk-forward over the refit frame, cut the day before ``start``, written once
(as ``ne_scale_hl``'s). No promotion gate: the gate loads the active artifact as one
model, which here would be the seed-0 member alone, not what is served; a bad refit is
caught by ``assert_nwp_complete``, by the replay and by the scoreboard.

``sol_per_nwp`` (docs/results/ne_per_nwp.md, H91, arm C) is the NE SOLAR production
frame (GFS + IFS + ICON, ``operational_d1._multi_frames``: no new input) with four fits
per month M: production's own ``fit_month_model`` (P) and the same on the three one-NWP
feature lists of ``ne_per_nwp.split_features`` (GFS, IFS, ICON), exactly what the H91
walk-forward fits for M. One artifact, ``shadow/sol_per_nwp.json.gz``: P, with the
features and boosters of the three one-NWP models in ``meta["bag_members"]``
(``shadow.BagModel`` serves the 1/4 quantile mean, each row sorted). Seed: arm C's
walk-forward over the refit frame, cut the day before ``start``, written once. No
promotion gate, as ``ne_points_reg_bag`` (the gate would load P alone).

``plan_cut_state`` (docs/results/plan_cut_state.md, H81b, in the Holm family) is the
production NE wind recipe (GFS + IFS + ICON) plus the 4 columns of the ONS plan of D
(arm V of H81a: ``plan_cut_state.COLS`` by the study's own ``plan_columns``, the NE wind
points of the frozen mapping, the frame's ``scale`` of the issue day as the capacity of
the 1 % floor), trained from 2024-03-01 with the production calibrator; artifact
``shadow/eol_plan.json.gz``, seed arm V's walk-forward
(``data/processed/plan_cut_state/arm_ne_eol_V.parquet``, cut the day before ``start``,
written once). The refit needs no ``data/raw``: the columns of every issue day up to the
last consolidated file are the committed, frozen ``data/operational/plan_cut_state/
ne_eol_cols.parquet`` (``--build-plan-history``, written once from the consolidated plan
of ``data/raw/ons_programacao/xprev``), and after it the live copies
``data/ons_forecast/<D>.csv.xz`` through ``plan_columns(..., "live")`` (H81's parity:
zero difference in 37 days). A day without a file has the 4 columns NaN, never filled.

``ne_wind_combo`` (docs/results/ne_wind_combo.md, H82b, DESCRIPTIVE) is arm EV of H82a:
the production NE wind recipe plus the 12 IFS ENS columns of ``ne_ens`` and then the 4
plan columns of ``plan_cut_state`` (that order), trained from 2024-03-01 with the
production calibrator; artifact ``shadow/eol_combo.json.gz``, seed arm EV's walk-forward
(``data/processed/ne_wind_combo/arm_EV.parquet``, cut the day before ``start``, written
once). The 12 come from ``shadow_ens.history`` (the committed file plus the logs of
``ne_ens`` and of this shadow, which record the same run), the 4 from
:func:`plan_history`, as for the two shadows of each source: no new data.

``ne_aifs`` (docs/results/aifs_d1.md): the production NE wind recipe
(``operational_d1.fit_month_model``: same features, hyperparameters and ``obs_cutoff``
rule, ONS store as the target) plus the 5 AIFS columns per site, trained from the AIFS
archive start (2025-02-19). Inputs, none of them needing ``data/raw`` (the CI runner
has none): the ONS store and ONI (committed), GFS/IFS/ICON from ``data/raw`` if the
job already fetched them (the production refit does), else fetched; the AIFS from the
committed incremental cache ``data/operational/nwp_cache`` (``scripts/nwp_cache.py``:
only the previous and the current month are refetched, 5 requests a month). Output,
one level below the production models so nothing that globs
``data/operational/models`` flat can see it::

    <models>/shadow/eol_aifs.json.gz        the artifact (its sha256 is in the log)
    <models>/shadow/eol_aifs_seed.parquet   calibration history (written once)
    <models>/shadow/archive/                every version that ever served
    <models>/shadow/cards/                  model cards, as production's

(``<models>`` = ``data/operational/models``.) The seed is the experiment's own
walk-forward (``data/processed/aifs_d1/ne_eol_A.parquet``: raw q10/q50/q90 of this
very model, out of sample); it is the shadow's calibration history before its own
logs exist. Production's history is another model's and is not used. The artifact goes
through the production promotion gate
(``operational_d1.refit_artifact``) whenever one is already in place.

    PYTHONPATH=src:scripts python scripts/train_shadow.py [--month 2026-10-01]
                                                          [--force-promote]

``--month`` defaults to the month of the production ``eol`` artifact, so that both have
the same ``obs_cutoff``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Mapping
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))

import aifs_d1 as ex  # noqa: E402 -- TRAIN_START, OUT_DIR: the pre-registered values
import ne_nwp_points as points  # noqa: E402 -- the points, the index cache and its sync
import ne_per_nwp  # noqa: E402 -- H91: the one-NWP feature lists (split_features, NWP)
import ne_scale_const as scale_const  # noqa: E402 -- H66/H67: the constant-scale fit
import ne_solar_points as solar  # noqa: E402 -- the same for the 12 UFV points (H53/H55)
import nwp_cache  # noqa: E402
import plan_cut_state as pcs  # noqa: E402 -- H81: the 4 plan columns, reader, mapping
import shadow_ens  # noqa: E402 -- ne_ens: the 12 IFS ENS columns (history file + logs)
from multi_nwp_extend import read_cache  # noqa: E402
from operational_d1 import (  # noqa: E402
    CALIBRATOR,
    MODELS_DIR,
    NWP_TRAIN_START,
    WARMUP_START,
    _multi_frames,
    archive_model,
    assert_nwp_complete,
    build_frames,
    drop_nwp_gaps,
    fit_month_model,
    load_store_generation,
    nwp_years,
    refit_artifact,
)
from shadow import (  # noqa: E402
    AIFS_NWP,
    BAG_MEMBERS_KEY,
    HISTORY_COLS,
    OWN_TECH,
    SHADOW_ARTIFACT,
    SHADOW_MODEL_DIR,
    SHADOW_NWP,
    BagModel,
    _scale,
    load_registry,
)

from data.config import Settings  # noqa: E402
from data.locations import NE_LOCATIONS  # noqa: E402
from data.merge import TECH_SITES  # noqa: E402
from data.operational import obs_cutoff  # noqa: E402
from data.sources.open_meteo import NWP_MODEL, load_nwp  # noqa: E402
from evaluation.promotion import write_card  # noqa: E402
from models.d1 import D1QuantileModel  # noqa: E402

logger = logging.getLogger("train_shadow")

VARIANT = "ne_aifs"
TECH = "eol"
TRAIN_START = ex.TRAIN_START
AIFS_CACHE = Path("data/operational/nwp_cache")
AIFS_FIRST = date(2025, 2, 1)  # month of the AIFS wind archive start (2025-02-18)
POINTS_VARIANT = "ne_points"
SOLAR_VARIANT = "sol_points"
SCALE_HL_VARIANT = "ne_scale_hl"
ENS_VARIANT = "ne_ens"
MOS_VARIANT = "ne_ens_mos"
BAG_VARIANT = "ne_points_reg_bag"
#: H98's R for the NE wind (docs/results/ne_regularization.md), fixed by H103
BAG_PARAMS = {"colsample_bytree": 0.7, "min_child_samples": 40}
BAG_SEEDS = tuple(range(8))  # registered in docs/results/ne_points_reg_bag.md
PER_NWP_VARIANT = "sol_per_nwp"
PLAN_VARIANT = "plan_cut_state"
COMBO_VARIANT = "ne_wind_combo"
#: the frozen consolidated history of the 4 plan columns (``--build-plan-history``)
PLAN_HISTORY_PATH = Path("data/operational/plan_cut_state/ne_eol_cols.parquet")
VARIANTS = (
    VARIANT,
    POINTS_VARIANT,
    SOLAR_VARIANT,
    SCALE_HL_VARIANT,
    ENS_VARIANT,
    MOS_VARIANT,
    BAG_VARIANT,
    PER_NWP_VARIANT,
    PLAN_VARIANT,
    COMBO_VARIANT,
)
POINTS_TRAIN_START = NWP_TRAIN_START  # the wind_speed_100m archive start, as production


def raw_or_fetched(settings: Settings, model: str) -> pd.DataFrame:
    """The ``data/raw`` cache of ``model`` as it is (the production refit just wrote it
    in the same CI job); fetched, all years, only when a site has none."""
    root = settings.raw_dir / "open_meteo" / model
    if all(any((root / loc.location_id).glob("*.parquet")) for loc in NE_LOCATIONS):
        return read_cache(settings, model, list(NE_LOCATIONS))
    return load_nwp(NE_LOCATIONS, nwp_years(), root=root, model=model)


def nwp_inputs(
    settings: Settings, aifs_cache: Path = AIFS_CACHE
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """GFS and the shadow's extra NWPs ``{model: frame}``; the AIFS is synced first."""
    locations = list(NE_LOCATIONS)
    nwp_cache.sync(aifs_cache, AIFS_NWP, locations, first=AIFS_FIRST)
    extra = {
        m: nwp_cache.read(aifs_cache, m, locations)
        if m == AIFS_NWP
        else raw_or_fetched(settings, m)
        for m in SHADOW_NWP[VARIANT]
    }
    return raw_or_fetched(settings, NWP_MODEL), extra


def window_frame(
    settings: Settings, gen: pd.Series, aifs_cache: Path = AIFS_CACHE
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows (issue day >= ``TRAIN_START``, no NWP archive hole) and features:
    GFS + the shadow's extra NWPs."""
    gfs, extra = nwp_inputs(settings, aifs_cache)
    frame, _, feats = build_frames(settings, TECH, gfs, gen=gen, extra_nwp=extra)
    window = frame[frame["issue_date"] >= TRAIN_START]
    window, _ = drop_nwp_gaps(window, feats, label=f"ne_{TECH}_aifs")
    return window.reset_index(drop=True), feats


def publish(
    frame: pd.DataFrame,
    feats: list[str],
    month: pd.Timestamp,
    models_dir: Path = MODELS_DIR,
    *,
    seed: pd.DataFrame | None = None,
    force: bool = False,
    variant: str = VARIANT,
    wind: np.ndarray | None = None,
) -> str:
    """Fit the month's model on ``frame`` and publish it (gate, archive, card) under
    ``<models_dir>/shadow``; ``seed`` is written once if there is none. Returns the
    sha256 of the artifact in place. ``wind``: ``ne_ens_mos``'s member winds per row of
    ``frame`` (``[row, site, member]``)."""
    artifact = SHADOW_ARTIFACT[variant]
    tech = OWN_TECH[variant]
    train_start = TRAIN_START if variant == VARIANT else POINTS_TRAIN_START
    root = Path(models_dir) / SHADOW_MODEL_DIR
    root.mkdir(parents=True, exist_ok=True)
    seed_path = root / f"{artifact}_seed.parquet"
    if seed is not None and not seed_path.exists():
        seed[HISTORY_COLS].reset_index(drop=True).to_parquet(seed_path)
    if variant == SCALE_HL_VARIANT:
        return publish_scale_hl(frame, feats, month, root, variant=variant)
    if variant == MOS_VARIANT:
        if wind is None:
            raise ValueError(f"{variant}: the member winds are required")
        return publish_mos(frame, feats, wind, month, root, variant=variant)
    if variant == BAG_VARIANT:
        return publish_bag(frame, feats, month, root, variant=variant)
    if variant == PER_NWP_VARIANT:
        return publish_per_nwp(frame, feats, month, root, variant=variant)
    model = fit_month_model(frame, feats, train_start, month)
    meta = {
        "tech": tech,
        "variant": variant,
        "model": "b (LGBM quantile + GFS + IFS + ICON + AIFS previous-runs NWP)",
        "nwp_extra": list(SHADOW_NWP[variant]),
        "issue_month": str(month.date()),
        "trained_through": str(obs_cutoff(month)),
        "train_start": str(train_start.date()),
        "calibrator": CALIBRATOR[tech],
        "experiment": "docs/results/aifs_d1.md",
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    if variant == ENS_VARIANT:
        meta.update(
            model="b (LGBM quantile + GFS + IFS + ICON, 3 sites + 12 IFS ENS wind "
            "columns of the dynamical.org)",
            experiment="docs/results/ne_ifs_ens.md",
            ens_columns=shadow_ens.ens_cols(),
        )
    if variant == PLAN_VARIANT:
        meta.update(
            model="b (LGBM quantile + GFS + IFS + ICON, 3 sites + the 4 columns of "
            "the ONS plan of D)",
            experiment="docs/results/plan_cut_state.md",
            plan_columns=list(pcs.COLS),
            plan_history=_file_sha(PLAN_HISTORY_PATH),
        )
    if variant == COMBO_VARIANT:
        meta.update(
            model="b (LGBM quantile + GFS + IFS + ICON, 3 sites + 12 IFS ENS wind "
            "columns of the dynamical.org + the 4 columns of the ONS plan of D)",
            experiment="docs/results/ne_wind_combo.md",
            ens_columns=shadow_ens.ens_cols(),
            plan_columns=list(pcs.COLS),
            plan_history=_file_sha(PLAN_HISTORY_PATH),
        )
    if variant == POINTS_VARIANT:
        meta.update(
            model="b (LGBM quantile + GFS + IFS + ICON, 3 sites + 9 regional wind "
            "indices of 18 SIGA wind-farm points)",
            experiment="docs/results/ne_nwp_points.md",
            points=[
                {"id": p.id, "region": p.region, "lat": p.lat, "lon": p.lon, "mw": p.mw}
                for p in points.POINTS
            ],
        )
    if variant == SOLAR_VARIANT:
        meta.update(
            model="b (LGBM quantile + GFS + IFS + ICON, 3 sites + 27 regional "
            "GHI/cloud indices of 12 SIGA UFV points)",
            experiment="docs/results/ne_solar_points.md",
            points=[
                {"id": p.id, "region": p.region, "lat": p.lat, "lon": p.lon, "mw": p.mw}
                for p in solar.POINTS
            ],
        )
    return refit_artifact(
        model,
        meta,
        root / f"{artifact}.json.gz",
        root / "archive",
        artifact,
        frame=frame,
        fit_shadow=partial(fit_month_model, frame, feats, train_start),
        month=month,
        tech=tech,
        seed_path=seed_path if seed_path.exists() else None,
        force=force,
    )


def publish_scale_hl(
    frame: pd.DataFrame,
    feats: list[str],
    month: pd.Timestamp,
    root: Path,
    *,
    variant: str = SCALE_HL_VARIANT,
) -> str:
    """Fit the month's constant-scale model and publish it under ``root`` (the shadow
    directory): the artifact (``meta["scale_const"]`` = ``c_fit``), a copy in
    ``archive/`` and the model card. No promotion gate (see the module docstring).
    Returns the artifact's sha256."""
    artifact = SHADOW_ARTIFACT[variant]
    model, const = scale_const.fit_month(frame, feats, month)
    meta = {
        "tech": OWN_TECH[variant],
        "variant": variant,
        "model": "b (LGBM quantile + GFS + IFS + ICON, constant scale per fit)",
        "nwp_extra": list(SHADOW_NWP[variant]),
        "scale_const": const,
        "issue_month": str(month.date()),
        "trained_through": str(obs_cutoff(month)),
        "train_start": str(POINTS_TRAIN_START.date()),
        "calibrator": CALIBRATOR[OWN_TECH[variant]],
        "experiment": "docs/results/ne_scale_hl.md",
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "name": artifact,
        "promotion": {
            "decision": "promoted",
            "reason": "sem portão: sombra descritiva, receita congelada",
        },
    }
    path = root / f"{artifact}.json.gz"
    digest = model.save(path, meta=meta)
    archive_model(path, root / "archive", artifact, digest)
    write_card(root / "cards", artifact, digest, model.features, model.meta)
    logger.info("refit %s: %s, scale_const %.1f", artifact, digest[:12], const)
    return digest


def publish_mos(
    frame: pd.DataFrame,
    feats: list[str],
    wind: np.ndarray,
    month: pd.Timestamp,
    root: Path,
    *,
    variant: str = MOS_VARIANT,
) -> str:
    """Fit month M of ``ne_ens_mos`` and publish it under ``root`` (the shadow
    directory): the H90 walk-forward's own fit of M (``month_columns``, then
    ``fit_month_model`` on ``feats`` + the 5 ``mos_*``) and, in ``meta["mos_curve"]``,
    the curve M's issue days are given. No promotion gate (module docstring). Returns
    the artifact's sha256."""
    import re

    mos = shadow_ens._mos()
    artifact = SHADOW_ARTIFACT[variant]
    cols, diag = mos.month_columns(frame, wind, month)
    fm = frame.copy()
    fm[mos.MOS_COLS] = cols
    model = fit_month_model(fm, [*feats, *mos.MOS_COLS], POINTS_TRAIN_START, month)
    curve = shadow_ens.fit_month_curve(frame, wind, month)
    text = re.sub(r"\[num_threads: -?\d+\]\n", "", curve.booster_.model_to_string())
    meta = {
        "tech": OWN_TECH[variant],
        "variant": variant,
        "model": "b (LGBM quantile + GFS + IFS + ICON, 3 sites + 12 IFS ENS wind "
        "columns + 5 member-by-member power-curve columns of the dynamical.org)",
        "nwp_extra": list(SHADOW_NWP[variant]),
        "issue_month": str(month.date()),
        "trained_through": str(obs_cutoff(month)),
        "train_start": str(POINTS_TRAIN_START.date()),
        "calibrator": CALIBRATOR[OWN_TECH[variant]],
        "experiment": "docs/results/ne_ens_members.md",
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "name": artifact,
        "ens_columns": shadow_ens.ens_cols(),
        "mos_columns": list(mos.MOS_COLS),
        "mos_curve": text,
        "mos_curve_params": dict(mos.CURVE_PARAMS),
        "mos_k_folds": mos.K_FOLDS,
        "mos_fit_rows": diag["fit_rows"],
        "mos_rmse_in": diag.get("rmse_in"),
        "mos_rmse_oof": diag.get("rmse_oof"),
        "promotion": {
            "decision": "promoted",
            "reason": "sem portão: as colunas mos_* dependem da curva do mês",
        },
    }
    path = root / f"{artifact}.json.gz"
    digest = model.save(path, meta=meta)
    archive_model(path, root / "archive", artifact, digest)
    write_card(root / "cards", artifact, digest, model.features, model.meta)
    logger.info(
        "refit %s: %s, curve fit rows %d", artifact, digest[:12], diag["fit_rows"]
    )
    return digest


def fit_bag_member(
    frame: pd.DataFrame, feats: list[str], month: pd.Timestamp, seed: int
) -> D1QuantileModel:
    """Month M's fit of one bag member: ``fit_month_model``'s rows and check, with R
    and ``random_state`` = ``seed`` (what ``walk_forward_with`` fits for M)."""
    cutoff = obs_cutoff(month)
    train = frame[
        (frame["issue_date"] >= POINTS_TRAIN_START) & (frame["target_time"] <= cutoff)
    ]
    assert_nwp_complete(train, feats)
    params = {**BAG_PARAMS, "random_state": seed}
    return D1QuantileModel(feats, params=params).fit(train)


def fit_bag(frame: pd.DataFrame, feats: list[str], month: pd.Timestamp) -> BagModel:
    """The 8 members of month M (seeds ``BAG_SEEDS``), served as their quantile mean."""
    return BagModel([fit_bag_member(frame, feats, month, k) for k in BAG_SEEDS], {})


def bag_seed(
    frame: pd.DataFrame,
    feats: list[str],
    variant: str = BAG_VARIANT,
    fit: Callable[[pd.DataFrame, list[str], pd.Timestamp], BagModel] | None = None,
) -> pd.DataFrame:
    """The bag's walk-forward over ``frame`` (monthly refit from ``WARMUP_START``, raw
    q0.1/q0.5/q0.9 out of sample), cut the day before the variant's ``start``.
    ``fit``: the month's bag (default :func:`fit_bag`; ``sol_per_nwp``:
    :func:`fit_per_nwp`)."""
    fit = fit_bag if fit is None else fit
    start = next(v.start for v in load_registry() if v.name == variant)
    parts = []
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty or month >= start:
            continue
        parts.append(pd.concat([test, fit(frame, feats, month).predict(test)], axis=1))
    walk = pd.concat(parts)
    return walk[walk["issue_date"] < start][HISTORY_COLS].reset_index(drop=True)


def publish_bag(
    frame: pd.DataFrame,
    feats: list[str],
    month: pd.Timestamp,
    root: Path,
    *,
    variant: str = BAG_VARIANT,
) -> str:
    """Fit month M of ``ne_points_reg_bag`` and publish it under ``root``: the seed-0
    member is the file, the boosters of the 7 others go in ``meta["bag_members"]``.
    No promotion gate (module docstring). Returns the artifact's sha256."""
    bag = fit_bag(frame, feats, month)
    artifact = SHADOW_ARTIFACT[variant]
    head, *rest = bag.members
    meta = {
        "tech": OWN_TECH[variant],
        "variant": variant,
        "model": "b (LGBM quantile + GFS + IFS + ICON, 3 sites + 9 regional wind "
        "indices of 18 SIGA wind-farm points; R = colsample 0.7, min_child 40; mean of "
        "8 seeds)",
        "nwp_extra": list(SHADOW_NWP[variant]),
        "issue_month": str(month.date()),
        "trained_through": str(obs_cutoff(month)),
        "train_start": str(POINTS_TRAIN_START.date()),
        "calibrator": CALIBRATOR[OWN_TECH[variant]],
        "experiment": "docs/results/ne_points_reg_bag.md",
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "name": artifact,
        "points": [
            {"id": p.id, "region": p.region, "lat": p.lat, "lon": p.lon, "mw": p.mw}
            for p in points.POINTS
        ],
        "bag_params": dict(BAG_PARAMS),
        "bag_seeds": list(BAG_SEEDS),
        BAG_MEMBERS_KEY: [
            {"random_state": k, "boosters": boosters(m)}
            for k, m in zip(BAG_SEEDS[1:], rest, strict=True)
        ],
        "promotion": {
            "decision": "promoted",
            "reason": "sem portão: o portão carregaria o artefato ativo como um modelo "
            "só (o membro de semente 0), não a média servida",
        },
    }
    path = root / f"{artifact}.json.gz"
    digest = head.save(path, meta=meta)
    archive_model(path, root / "archive", artifact, digest)
    write_card(root / "cards", artifact, digest, head.features, head.meta)
    logger.info("refit %s: %s, %d members", artifact, digest[:12], len(bag.members))
    return digest


def boosters(m: D1QuantileModel) -> dict[str, str]:
    """A member's booster texts, as :meth:`D1QuantileModel.save` writes them (without
    LightGBM's ``[num_threads: N]`` footer, so the sha depends on the trees only)."""
    import re

    return {
        str(q): re.sub(r"\[num_threads: -?\d+\]\n", "", b.booster_.model_to_string())
        for q, b in m._models.items()
    }


def per_nwp_lists(feats: list[str]) -> dict[str, list[str]]:
    """The one-NWP feature lists of H91 (``Mg``/``Mi``/``Mc``) over production's solar
    features ``feats``; fails unless they partition its NWP columns."""
    return ne_per_nwp.split_features(feats, TECH_SITES[OWN_TECH[PER_NWP_VARIANT]])


def fit_per_nwp(frame: pd.DataFrame, feats: list[str], month: pd.Timestamp) -> BagModel:
    """Month M of arm C of H91: production's fit (P) and the same fit on each one-NWP
    feature list, in the order P, Mg, Mi, Mc (what ``walk_forward`` fits for M)."""
    lists = per_nwp_lists(feats)
    members = [
        fit_month_model(frame, f, NWP_TRAIN_START, month)
        for f in (feats, *(lists[arm] for arm in ne_per_nwp.NWP))
    ]
    return BagModel(members, {})


def publish_per_nwp(
    frame: pd.DataFrame,
    feats: list[str],
    month: pd.Timestamp,
    root: Path,
    *,
    variant: str = PER_NWP_VARIANT,
) -> str:
    """Fit month M of ``sol_per_nwp`` and publish it under ``root``: P is the file, the
    three one-NWP models (arm, NWP, features, boosters) go in ``meta["bag_members"]``.
    No promotion gate (module docstring). Returns the artifact's sha256."""
    bag = fit_per_nwp(frame, feats, month)
    artifact = SHADOW_ARTIFACT[variant]
    head, *rest = bag.members
    meta = {
        "tech": OWN_TECH[variant],
        "variant": variant,
        "model": "b (LGBM quantile + GFS + IFS + ICON, 3 sites; 1/4 quantile mean "
        "with one LGBM per NWP: GFS, IFS, ICON)",
        "nwp_extra": list(SHADOW_NWP[variant]),
        "issue_month": str(month.date()),
        "trained_through": str(obs_cutoff(month)),
        "train_start": str(NWP_TRAIN_START.date()),
        "calibrator": CALIBRATOR[OWN_TECH[variant]],
        "experiment": "docs/results/ne_per_nwp.md",
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "name": artifact,
        BAG_MEMBERS_KEY: [
            {
                "arm": arm,
                "nwp": ne_per_nwp.NWP[arm],
                "features": m.features,
                "boosters": boosters(m),
            }
            for arm, m in zip(ne_per_nwp.NWP, rest, strict=True)
        ],
        "promotion": {
            "decision": "promoted",
            "reason": "sem portão: o portão carregaria o artefato ativo como um modelo "
            "só (o P), não a média servida",
        },
    }
    path = root / f"{artifact}.json.gz"
    digest = head.save(path, meta=meta)
    archive_model(path, root / "archive", artifact, digest)
    write_card(root / "cards", artifact, digest, head.features, head.meta)
    logger.info("refit %s: %s, %d members", artifact, digest[:12], len(bag.members))
    return digest


def per_nwp_window_frame(
    settings: Settings, gen: pd.Series
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows of ``sol_per_nwp`` and its features: exactly production's NE solar
    refit frame (``_multi_frames``: GFS + IFS + ICON, archive-gap rows dropped)."""
    models = SHADOW_NWP[PER_NWP_VARIANT]
    extra = {m: raw_or_fetched(settings, m) for m in models}
    tech = OWN_TECH[PER_NWP_VARIANT]
    gfs = raw_or_fetched(settings, NWP_MODEL)
    return _multi_frames(settings, tech, gfs, extra, models, gen=gen)


def scale_hl_window_frame(
    settings: Settings, gen: pd.Series
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows of ``ne_scale_hl`` (issue day >= the NWP archive start, no archive
    hole) and its features: exactly production's (GFS + IFS + ICON, no new input)."""
    extra = {m: raw_or_fetched(settings, m) for m in SHADOW_NWP[SCALE_HL_VARIANT]}
    frame, _, feats = build_frames(
        settings, TECH, raw_or_fetched(settings, NWP_MODEL), gen=gen, extra_nwp=extra
    )
    window = frame[frame["issue_date"] >= POINTS_TRAIN_START]
    window, _ = drop_nwp_gaps(window, feats, label="ne_eol_scale_hl")
    return window.reset_index(drop=True), feats


def scale_hl_seed(
    frame: pd.DataFrame, feats: list[str], variant: str = SCALE_HL_VARIANT
) -> pd.DataFrame:
    """The walk-forward of the recipe over ``frame`` (raw q0.1/q0.5/q0.9, out of
    sample), cut the day before the variant's ``start``: from there on the variant has
    its own log. The shadow's calibration and correction history before its logs
    exist."""
    start = next(v.start for v in load_registry() if v.name == variant)
    walk = scale_const.walk_forward(frame, feats)
    return walk[walk["issue_date"] < start][HISTORY_COLS].reset_index(drop=True)


def ens_window_frame(
    settings: Settings,
    gen: pd.Series,
    forecast_root: Path = shadow_ens.FORECAST_DIR,
    history_path: Path = shadow_ens.HISTORY_PATH,
    variants: tuple[str, ...] = (ENS_VARIANT,),
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows of ``ne_ens`` (issue day >= the NWP archive start, no archive hole)
    and its features: production's + the 12 IFS ENS columns (arm E of H76a). A day
    without a run has them NaN (as H76a), never filled in. ``variants``: whose logs
    extend the history file."""
    import ne_ifs_ens

    extra = {m: raw_or_fetched(settings, m) for m in SHADOW_NWP[ENS_VARIANT]}
    frame, _, feats = build_frames(
        settings, TECH, raw_or_fetched(settings, NWP_MODEL), gen=gen, extra_nwp=extra
    )
    window = frame[frame["issue_date"] >= POINTS_TRAIN_START]
    window, _ = drop_nwp_gaps(window, feats, label="ne_eol_ens")
    ens = shadow_ens.history(forecast_root, history_path, variants)
    ens["issue_date"] = ens["issue_date"].astype(window["issue_date"].dtype)
    window = ne_ifs_ens.attach(window.reset_index(drop=True), ens)
    return window, [*feats, *ne_ifs_ens.ENS_COLS]


def mos_window_frame(
    settings: Settings,
    gen: pd.Series,
    forecast_root: Path = shadow_ens.FORECAST_DIR,
    history_path: Path = shadow_ens.HISTORY_PATH,
    members_path: Path = shadow_ens.MEMBERS_PATH,
) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """``ne_ens``'s training rows and features (its history extended by both shadows'
    logs, which record the same run) and the member winds of each row (``[row, site,
    member]``, NaN on a day without a run)."""
    frame, feats = ens_window_frame(
        settings, gen, forecast_root, history_path, (ENS_VARIANT, MOS_VARIANT)
    )
    return frame, feats, shadow_ens.wind_history(frame, forecast_root, members_path)


def points_window_frame(
    settings: Settings,
    gen: pd.Series,
    cache: Path = points.CACHE,
    *,
    sync: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows of ``ne_points`` (issue day >= the NWP archive start, no archive
    hole) and its features: production's + the 9 regional indices. ``sync``: bring the
    committed index cache up to date first (only the open months are fetched)."""
    if sync:
        points.sync_index(cache)
    idx = {m: nwp_cache.read(cache, m, points.index_locations()) for m in points.MODELS}
    extra = {m: raw_or_fetched(settings, m) for m in points.EXTRA_MODELS}
    frame, _, feats = points.build_points_frame(
        settings, gen, raw_or_fetched(settings, NWP_MODEL), extra, idx
    )
    window = frame[frame["issue_date"] >= POINTS_TRAIN_START]
    window, _ = drop_nwp_gaps(window, feats, label="ne_eol_points")
    return window.reset_index(drop=True), feats


def solar_points_window_frame(
    settings: Settings,
    gen: pd.Series,
    cache: Path = solar.CACHE,
    *,
    sync: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows of ``sol_points`` (issue day >= the NWP archive start, no archive
    hole) and its features: production's + the 27 regional indices (arm A of H53).
    ``sync``: bring the committed index cache up to date first (only the open months
    are fetched)."""
    if sync:
        solar.sync_index(cache)
    idx = {m: nwp_cache.read(cache, m, solar.index_locations()) for m in solar.MODELS}
    extra = {m: raw_or_fetched(settings, m) for m in solar.EXTRA_MODELS}
    frame, _, feats = solar.build_frame(
        gen,
        raw_or_fetched(settings, NWP_MODEL),
        extra,
        solar.index_specs(idx),
        solar.index_features(),
    )
    window = frame[frame["issue_date"] >= POINTS_TRAIN_START]
    window, _ = drop_nwp_gaps(window, feats, label="ne_sol_points")
    return window.reset_index(drop=True), feats


def _file_sha(path: Path) -> dict[str, str | None]:
    import hashlib

    sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    return {"path": str(path), "sha256": sha}


def _ne_eol(scale: float | pd.Series) -> dict[str, pcs.Serie]:
    """The NE wind series of H81a: the mapped NE wind points, ``scale`` as capacity."""
    return {"ne_eol": pcs.Serie("ne_eol", pcs.ne_codes("eol"), scale)}


def build_plan_history(gen: pd.Series, out: Path = PLAN_HISTORY_PATH) -> pd.DataFrame:
    """The frozen history of ``plan_cut_state``: the 4 columns of every issue day from
    the first to the last consolidated file of ``data/raw/ons_programacao/xprev`` (a day
    without a valid file: NaN rows), by the study's ``plan_columns(..., "hist")`` with
    the ``scale`` of each issue day (``gen``: the ONS store's NE wind, the trailing
    365-day peak at the observation cut-off, the frame's own column). Written once."""
    files = sorted(pcs.HIST_DIR.glob("*.csv.gz"))
    if not files:
        raise SystemExit(f"no consolidated plan in {pcs.HIST_DIR}")
    first, last = (
        pd.Timestamp(f.name[:10].replace("_", "-")) for f in (files[0], files[-1])
    )
    days = list(pd.date_range(first, last))
    scale = pd.Series(_scale(gen, days), index=days)
    got, _ = pcs.plan_columns(days, _ne_eol(scale), "hist")
    res = got["ne_eol"]
    res["issue_date"] = res["issue_date"].astype("datetime64[us]")
    if Path(out).exists():
        raise SystemExit(f"{out} exists: the history is written once")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    return res


def plan_history(frame: pd.DataFrame, path: Path = PLAN_HISTORY_PATH) -> pd.DataFrame:
    """``issue_date``, ``hour`` and the 4 columns of every issue day of ``frame``: the
    frozen file up to its last day, then the live copies of the later days through the
    study's ``plan_columns(..., "live")`` with the frame's ``scale`` of the day."""
    frozen = pd.read_parquet(path)[["issue_date", "hour", *pcs.COLS]]
    last = frozen["issue_date"].max()
    later = [d for d in pd.DatetimeIndex(frame["issue_date"].unique()) if d > last]
    parts = [frozen]
    if later:
        scale = frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
        got, _ = pcs.plan_columns(sorted(later), _ne_eol(scale), "live")
        parts.append(got["ne_eol"])
    out = pd.concat(parts, ignore_index=True)
    out["issue_date"] = out["issue_date"].astype(frame["issue_date"].dtype)
    return out


def plan_window_frame(
    settings: Settings, gen: pd.Series, history_path: Path = PLAN_HISTORY_PATH
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows of ``plan_cut_state`` (issue day >= the NWP archive start, no
    archive hole) and its features: production's + the 4 plan columns (arm V of H81a),
    NaN on a day without a plan file, never filled in."""
    extra = {m: raw_or_fetched(settings, m) for m in SHADOW_NWP[PLAN_VARIANT]}
    frame, _, feats = build_frames(
        settings, TECH, raw_or_fetched(settings, NWP_MODEL), gen=gen, extra_nwp=extra
    )
    window = frame[frame["issue_date"] >= POINTS_TRAIN_START]
    window, _ = drop_nwp_gaps(window, feats, label="ne_eol_plan")
    window = window.reset_index(drop=True)
    return pcs.attach(window, plan_history(window, history_path)), [*feats, *pcs.COLS]


def combo_window_frame(
    settings: Settings,
    gen: pd.Series,
    forecast_root: Path = shadow_ens.FORECAST_DIR,
    history_path: Path = shadow_ens.HISTORY_PATH,
    plan_path: Path = PLAN_HISTORY_PATH,
) -> tuple[pd.DataFrame, list[str]]:
    """Training rows of ``ne_wind_combo`` and its features: ``ne_ens``' rows and
    features (its history extended by the logs of both shadows, which record the same
    run), then the 4 plan columns of :func:`plan_history` (arm EV of H82a)."""
    frame, feats = ens_window_frame(
        settings, gen, forecast_root, history_path, (ENS_VARIANT, COMBO_VARIANT)
    )
    return pcs.attach(frame, plan_history(frame, plan_path)), [*feats, *pcs.COLS]


def cut_seed(seed: pd.DataFrame, variant: str) -> pd.DataFrame:
    """A walk-forward seed cut the day before the variant's ``start`` (from there on the
    variant has its own logs), in the history format."""
    start = next(v.start for v in load_registry() if v.name == variant)
    return seed[seed["issue_date"] < start][HISTORY_COLS].reset_index(drop=True)


def production_month(models_dir: Path = MODELS_DIR) -> pd.Timestamp:
    meta: Mapping = D1QuantileModel.load(Path(models_dir) / f"{TECH}.json.gz").meta
    return pd.Timestamp(meta["issue_month"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", help="issue month (default: production eol's)")
    parser.add_argument("--force-promote", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS, default=VARIANT)
    parser.add_argument(
        "--seed-from",
        type=Path,
        help="walk-forward raw quantiles (default: the variant's experiment)",
    )
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--aifs-cache", type=Path, default=AIFS_CACHE)
    parser.add_argument("--points-cache", type=Path, default=points.CACHE)
    parser.add_argument("--solar-cache", type=Path, default=solar.CACHE)
    parser.add_argument(
        "--build-plan-history",
        action="store_true",
        help=f"write {PLAN_HISTORY_PATH} once from data/raw (plan_cut_state) and exit",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.build_plan_history:
        res = build_plan_history(load_store_generation(TECH))
        print(
            f"{PLAN_HISTORY_PATH}: {len(res)} rows, issue days "
            f"{res['issue_date'].min():%Y-%m-%d}..{res['issue_date'].max():%Y-%m-%d}"
        )
        return 0
    month = (
        pd.Timestamp(args.month) if args.month else production_month(args.models_dir)
    )
    settings = Settings()
    gen = load_store_generation(OWN_TECH[args.variant])
    wind = None
    if args.variant == MOS_VARIANT:
        frame, feats, wind = mos_window_frame(settings, gen)
        seed_from = args.seed_from or (
            settings.processed_dir / "ne_ens_members" / "arm_EG.parquet"
        )
    elif args.variant == SOLAR_VARIANT:
        frame, feats = solar_points_window_frame(settings, gen, args.solar_cache)
        seed_from = args.seed_from or (
            settings.processed_dir / "operational_d1_preds_solpts_h53_A.parquet"
        )
    elif args.variant == POINTS_VARIANT:
        frame, feats = points_window_frame(settings, gen, args.points_cache)
        seed_from = args.seed_from or (
            settings.processed_dir / "operational_d1_preds_points_A.parquet"
        )
    elif args.variant == BAG_VARIANT:
        # the ne_points step of the same job already synced the index cache: no second
        # fetch of the 18 points (a stale cache only drops the newest rows' indices)
        frame, feats = points_window_frame(settings, gen, args.points_cache, sync=False)
        seed_from = args.seed_from
    elif args.variant == SCALE_HL_VARIANT:
        frame, feats = scale_hl_window_frame(settings, gen)
        seed_from = args.seed_from
    elif args.variant == PER_NWP_VARIANT:
        frame, feats = per_nwp_window_frame(settings, gen)
        seed_from = args.seed_from
    elif args.variant == ENS_VARIANT:
        frame, feats = ens_window_frame(settings, gen)
        seed_from = args.seed_from or (
            settings.processed_dir / "ne_ifs_ens" / "arm_E.parquet"
        )
    elif args.variant == PLAN_VARIANT:
        frame, feats = plan_window_frame(settings, gen)
        seed_from = args.seed_from or (
            settings.processed_dir / "plan_cut_state" / "arm_ne_eol_V.parquet"
        )
    elif args.variant == COMBO_VARIANT:
        frame, feats = combo_window_frame(settings, gen)
        seed_from = args.seed_from or (
            settings.processed_dir / "ne_wind_combo" / "arm_EV.parquet"
        )
    else:
        frame, feats = window_frame(settings, gen, args.aifs_cache)
        seed_from = args.seed_from or ex.OUT_DIR / "ne_eol_A.parquet"
    seed = pd.read_parquet(seed_from) if seed_from and seed_from.exists() else None
    if args.variant in (PLAN_VARIANT, COMBO_VARIANT) and seed is not None:
        seed = cut_seed(seed, args.variant)
    seed_file = (
        Path(args.models_dir)
        / SHADOW_MODEL_DIR
        / f"{SHADOW_ARTIFACT[args.variant]}_seed.parquet"
    )
    if args.variant == SCALE_HL_VARIANT and seed is None and not seed_file.exists():
        seed = scale_hl_seed(frame, feats)
    if args.variant == BAG_VARIANT and seed is None and not seed_file.exists():
        seed = bag_seed(frame, feats)
    if args.variant == PER_NWP_VARIANT and seed is None and not seed_file.exists():
        seed = bag_seed(frame, feats, PER_NWP_VARIANT, fit=fit_per_nwp)
    sha = publish(
        frame,
        feats,
        month,
        args.models_dir,
        seed=seed,
        force=args.force_promote,
        variant=args.variant,
        wind=wind,
    )
    print(
        f"{args.variant}: {SHADOW_ARTIFACT[args.variant]} sha256 {sha} "
        f"(month {month.date()})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
