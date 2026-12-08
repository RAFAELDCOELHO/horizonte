#!/usr/bin/env python
"""Do STATE holidays improve the D+1 forecast (model b)?

Follow-up of ``holiday_d1.py`` (national ``hol_today`` is already in production).
Same protocol as model (b) (monthly-refit LightGBM quantile + GFS NWP, production
conformal calibrator, scored on issue days >= 2025-01-01). Caches use NEW names
(``state_holidays_d1_preds_*``); the production caches are only read.

Per plant (``config/plants.toml``, ``uf`` of the plant):

- ``b``           control = production recipe re-run here (``hol_today`` =
                  national); the production cache is only read, to report drift;
- ``b_state``     ``hol_today`` = national OR state holiday of the plant's UF;
- ``b_placebo*``  national flag kept, the STATE flag given to random days
                  (same marginal, no information): the noise floor.

NE aggregate (sol, eol): ``b_frac`` adds ``ne_state_frac`` = share of the 9 NE
states in a state holiday on the target day (``hol_today`` stays national), with
the same placebo.

Scores overall, on the state-holiday-only days (a state holiday that is not
national) and on the rest, paired against ``b`` with a day-block bootstrap.

    PYTHONPATH=src:scripts python scripts/experiments/state_holidays_d1.py
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import operational_d1 as od
import pandas as pd
from holiday_d1 import Paired, _delta, fmt, placebo_name, shuffle_days
from plants_d1 import plant_frame, stage_nwp

from data.config import Settings
from data.holidays_br import (
    national_holidays,
    ne_state_holiday_share,
    state_holiday_flag,
)
from data.plants import Plant, load_plant_series, load_plants
from data.sources.enso import fetch_oni
from models.d1 import conformalize

logger = logging.getLogger("state_holidays_d1")

PLACEBO_SEEDS = (0, 1, 2)
LINES: list[str] = []


def say(text: str = "") -> None:
    LINES.append(text)
    print(text)


def target_days(frame: pd.DataFrame) -> pd.Series:
    return frame["target_time"].dt.tz_localize(None).dt.normalize()


def read_baseline(settings: Settings, name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Production walk-forward cache (read-only)."""
    path = settings.processed_dir / f"operational_d1_preds_{name}_b.parquet"
    raw = pd.read_parquet(path)
    if raw["issue_date"].max() != frame["issue_date"].max():
        raise SystemExit(f"{path} is stale vs the frame; refit via plants_d1/od")
    return raw


def variant_preds(
    settings: Settings,
    key: str,
    frame: pd.DataFrame,
    feats: list[str],
    *,
    refit: bool,
) -> pd.DataFrame:
    path = settings.processed_dir / f"state_holidays_d1_preds_{key}.parquet"
    if path.exists() and not refit:
        cached = pd.read_parquet(path)
        if cached["issue_date"].max() == frame["issue_date"].max():
            return cached
    logger.info("%s: walk-forward (%d features)", key, len(feats))
    preds = od.walk_forward(frame, feats, od.NWP_TRAIN_START)
    preds.to_parquet(path)
    return preds


def run_variants(
    settings: Settings,
    label: str,
    tech: str,
    frame: pd.DataFrame,
    feats: list[str],
    variants: dict[str, tuple[pd.DataFrame, list[str]]],
    baseline: pd.DataFrame,
    capacity: float | None,
    *,
    refit: bool,
) -> tuple[dict, Paired]:
    # control: the production recipe re-run NOW in this study, so that the paired
    # Δ isolates the holiday column (the production cache can predate NWP revisions)
    control = variant_preds(settings, f"{label}_ctrl", frame, feats, refit=refit)
    drift = (control["q0.5"] - baseline["q0.5"]).abs().max()
    say(f"(control vs production cache: max |Δq50| = {drift:.4g} MW)\n")
    raw = {"b": control}
    for name, (fr, cols) in variants.items():
        raw[name] = variant_preds(settings, f"{label}_{name}", fr, cols, refit=refit)
    cal = od.make_calibrator(od.CALIBRATOR[tech])
    preds = {
        ("model_b" if n == "b" else n): conformalize(r, cal) for n, r in raw.items()
    }
    res = od.score(tech, frame, preds, capacity=capacity)
    paired = Paired(
        frame, {("b" if n == "model_b" else n): p for n, p in preds.items()}, tech=tech
    )
    return res, paired


def render(
    label: str, tech: str, res: dict, paired: Paired, state: str, only: pd.Series
):
    """Overall + state-holiday-only + rest table; returns the verdict inputs."""
    names = ["b", state, *(placebo_name(s) for s in PLACEBO_SEEDS)]
    only = only.reindex(paired.rows.index).fillna(False).to_numpy(dtype=bool)
    say(f"### {label} ({tech}): {res['n_days']} issue days, {res['n_hours']} hours\n")
    say(
        "| slice | days | skill b | skill variant | Δskill (paired 95% CI) | "
        "CRPS gain (95% CI) | placebo Δskill mean (min..max) |"
    )
    say("|---|---|---|---|---|---|---|")
    out = {}
    for slice_name, sel in (
        ("all", np.ones(len(only), dtype=bool)),
        ("state-holiday-only days", only),
        ("rest (no state-only holiday)", ~only),
    ):
        if sel.sum() == 0:
            continue
        s = paired.stats(sel, names)
        v = s[state]
        pl = np.array([s[placebo_name(k)]["d_skill"][0] for k in PLACEBO_SEEDS])
        g = v["crps_gain"]
        say(
            f"| {slice_name} | {s['b']['n_days']} | {fmt(s['b']['skill'])} | "
            f"{fmt(v['skill'])} | {_delta(v['d_skill'])} | "
            f"{100 * g[0]:+.1f}% ({100 * g[1]:+.1f}, {100 * g[2]:+.1f}) | "
            f"{pl.mean():+.3f} ({pl.min():+.3f}..{pl.max():+.3f}) |"
        )
        out[slice_name] = (v["d_skill"], pl.max(), s["b"]["n_days"])
    say()
    return out


MIN_SLICE_DAYS = 10  # post hoc guard: 4 days (2 per year, one weather) prove nothing


def verdict(label: str, out: dict) -> bool:
    """Promote only if the paired CI of the overall Δ is above 0 AND the point
    estimate beats every placebo seed (the CI alone is fooled by the noise
    floor), or the state-holiday slice (>= MIN_SLICE_DAYS days) is clearly up
    (CI above 0, above the placebo) without hurting the rest."""
    (_, lo, hi), pl_max, _ = out["all"]
    d_all = out["all"][0][0]
    rule_a = lo > 0 and d_all > pl_max
    sh, rest = (
        out.get("state-holiday-only days"),
        out.get("rest (no state-only holiday)"),
    )
    rule_b = False
    if sh is not None and rest is not None:
        (d_sh, lo_sh, _), pl_sh, n_sh = sh
        rule_b = (
            n_sh >= MIN_SLICE_DAYS and lo_sh > 0 and d_sh > pl_sh and rest[0][0] >= 0
        )
    say(
        f"Verdict {label}: overall CI above 0 and above placebo -> {rule_a}; "
        f"state-holiday slice (>= {MIN_SLICE_DAYS} days) clearly up, rest not "
        f"worse -> {rule_b}\n"
    )
    return rule_a or rule_b


def stage_plants(settings: Settings, plants: list[Plant], *, refit: bool) -> dict:
    nwp = stage_nwp(settings, plants)
    oni = fetch_oni(cache_path=od.ONI_CACHE)
    nat = pd.DatetimeIndex(pd.to_datetime(sorted(national_holidays(range(2023, 2029)))))
    verdicts = {}
    for plant in plants:
        frame, feats = plant_frame(plant, load_plant_series(plant), nwp, oni)
        days = target_days(frame)
        idx = pd.DatetimeIndex(days.unique())
        state_by_day = pd.Series(state_holiday_flag(idx, plant.uf), index=idx)
        state = days.map(state_by_day).to_numpy()
        is_nat = days.isin(nat).to_numpy()
        fr = frame.copy()
        fr["hol_today"] = (is_nat | (state == 1)).astype(int)
        fr["_nat"], fr["_state"] = is_nat.astype(int), state
        test = fr[fr["issue_date"] >= od.TEST_START]
        only = pd.Series((state == 1) & ~is_nat, index=frame.index)
        n_only = only[test.index].groupby(test["issue_date"]).first().sum()
        say(f"## {plant.id} ({plant.uf}): {int(n_only)} state-only days in test\n")
        variants = {"b_state": (fr, feats)}
        for seed in PLACEBO_SEEDS:
            # placebo: keep the national flag, give the state flag to random days
            pl = shuffle_days(fr, ["_state"], seed)
            pl["hol_today"] = pl["_nat"] | pl["_state"].astype(int)
            variants[placebo_name(seed)] = (pl, feats)
        res, paired = run_variants(
            settings,
            f"plant_{plant.id}_stateonly",
            plant.tech,
            frame,
            feats,
            variants,
            read_baseline(settings, f"plant_{plant.id}", frame),
            plant.capacity_mw,
            refit=refit,
        )
        out = render(plant.id, plant.tech, res, paired, "b_state", only)
        verdicts[plant.id] = verdict(plant.id, out)
    return verdicts


def stage_ne(settings: Settings, techs: tuple[str, ...], *, refit: bool) -> dict:
    nwp = od.stage_nwp(settings)
    verdicts = {}
    for tech in techs:
        frame, _, feats = od.build_frames(settings, tech, nwp)
        days = target_days(frame)
        idx = pd.DatetimeIndex(days.unique())
        share = pd.Series(ne_state_holiday_share(idx), index=idx)
        fr = frame.copy()
        fr["ne_state_frac"] = days.map(share).to_numpy()
        f2 = [*feats, "ne_state_frac"]
        nat = pd.DatetimeIndex(
            pd.to_datetime(sorted(national_holidays(range(2023, 2029))))
        )
        only = pd.Series(
            (fr["ne_state_frac"] > 0).to_numpy() & ~days.isin(nat).to_numpy(),
            index=frame.index,
        )
        say(f"## ne_{tech}\n")
        variants = {"b_frac": (fr, f2)}
        for seed in PLACEBO_SEEDS:
            variants[placebo_name(seed)] = (
                shuffle_days(fr, ["ne_state_frac"], seed),
                f2,
            )
        res, paired = run_variants(
            settings,
            f"ne_{tech}",
            tech,
            frame,
            feats,
            variants,
            read_baseline(settings, tech, frame),
            None,
            refit=refit,
        )
        out = render(f"ne_{tech}", tech, res, paired, "b_frac", only)
        verdicts[f"ne_{tech}"] = verdict(f"ne_{tech}", out)
    return verdicts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="recompute study caches")
    parser.add_argument("--only", choices=("plants", "ne"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    if args.only != "ne":
        stage_plants(settings, load_plants("config/plants.toml"), refit=args.refit)
    if args.only != "plants":
        stage_ne(settings, ("sol", "eol"), refit=args.refit)
    out = settings.processed_dir / "state_holidays_d1_report.md"
    out.write_text("\n".join(LINES) + "\n")
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
