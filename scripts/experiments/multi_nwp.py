#!/usr/bin/env python
"""Do other NWPs (ECMWF IFS, ICON, AIFS) improve the per-plant D+1 forecast?

Same protocol as ``scripts/plants_d1.py`` (issue D 13:00 BRT, target D+1 00-23 h,
obs <= D-1 23:00, monthly-refit LightGBM quantile, production conformal
calibrator, scored on issue days >= 2025-01-01): the only thing that changes is the
NWP feature set. Every model contributes the same 5 columns (4 variables + the
next-label shortwave), cut by *its own* run clock (``open_meteo.NWP_MODELS``).

Variants (all on the same rows: the ones where GFS, IFS and ICON are all present;
ECMWF IFS wind starts 2024-03-07 and ICON has a few gap hours):

- ``a``  GFS (production);
- ``b``  GFS + ECMWF IFS 0.25;
- ``c``  GFS + IFS + ICON global;
- ``d``  GFS + mean/std across (GFS, IFS, ICON) of each variable (disagreement as
         an uncertainty proxy);
- ``placebo``  GFS + the IFS columns with whole days shuffled (same marginals, no
         information): the noise floor of adding 5 columns;
- ``a_s`` / ``aifs`` (exploratory, own window, see below).

DECLARED BEFORE LOOKING AT ANY TEST RESULT (2026-10-14)
-------------------------------------------------------
Metric: gain = RMSE(q50 of a) - RMSE(q50 of variant), in MW, over all scored hours,
per plant; 95% CI from a paired day-block bootstrap (2000 draws, seed 0).
Eligible for promotion: b, c, d (three comparisons, no multiplicity correction; the
2025 vs 2026 split is reported as a robustness read, not gated).
Promote the variant with the best mean relative gain iff, in BOTH plants,
(1) the CI of the RMSE gain is entirely > 0, (2) the calibrated 80% coverage is in
[0.75, 0.85], and (3) the pinball loss (mean of the q10/q50/q90 raw losses) is not
significantly worse (CI of its gain not entirely < 0). Otherwise nothing changes.
``placebo`` and ``aifs`` are never eligible: AIFS wind history starts 2025-02-18 and
its 6-hourly output leaves 5 of 6 hours interpolated; it is scored from 2025-08-01
(>= 5 months of training), against ``a`` trained on the same rows (``a_s``) and
reported without conformal calibration (raw q10/q90), as an exploratory read only.

OUTCOME (same day): b, c and d all pass in both plants; c has the best mean
relative gain and is the production model since then. See docs/results/multi_nwp.md.

    PYTHONPATH=src:scripts python scripts/experiments/multi_nwp.py [--recompute]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from operational_d1 import (
    CALIBRATOR,
    ONI_CACHE,
    TEST_START,
    cached_walk_forward,
    fit_month_model,
    make_calibrator,
)
from plants_d1 import plant_frame

from data.config import Settings
from data.operational import nwp_feature_names
from data.plants import PLANT_CACHE_DIR, Plant, load_plant_series, load_plants
from data.sources.enso import fetch_oni
from data.sources.open_meteo import NWP_MODEL, load_nwp
from evaluation.metrics import rmse
from evaluation.probabilistic import coverage_rate, crps_quantile
from models.d1 import QUANTILES, block_bootstrap_skill, conformalize

logger = logging.getLogger("multi_nwp")

IFS, ICON, AIFS = "ecmwf_ifs025", "icon_global", "ecmwf_aifs025_single"
N_BOOT = 2000
COVER_RANGE = (0.75, 0.85)
AIFS_FIRST_MONTH = pd.Timestamp("2025-08-01")
AIFS_TRAIN_START = pd.Timestamp("2025-02-19")  # wind_speed_100m of AIFS: 2025-02-18
REPORT = Path("data/processed/multi_nwp_report.md")
RESULTS = Path("data/processed/multi_nwp_results.json")
ELIGIBLE = ("b", "c", "d")


def load_models(settings: Settings, plants: list[Plant]) -> dict[str, pd.DataFrame]:
    locations = [p.location for p in plants]
    years = range(2024, pd.Timestamp.now().year + 1)
    out = {}
    for model in (NWP_MODEL, IFS, ICON, AIFS):
        root = settings.raw_dir / "open_meteo" / model
        out[model] = load_nwp(locations, list(years), root=root, model=model)
    return out


def spread_columns(frame: pd.DataFrame, site: str) -> list[str]:
    """Mean and std across (GFS, IFS, ICON) of each of the 5 NWP columns."""
    sets = [nwp_feature_names(site, m) for m in (NWP_MODEL, IFS, ICON)]
    added = []
    for i, gfs_name in enumerate(sets[0]):
        stack = frame[[s[i] for s in sets]].to_numpy()
        base = gfs_name.replace(f"_{site}", "").removeprefix("nwp_")
        frame[f"nwp_mm_mean_{base}_{site}"] = stack.mean(axis=1)
        frame[f"nwp_mm_std_{base}_{site}"] = stack.std(axis=1)
        added += [f"nwp_mm_mean_{base}_{site}", f"nwp_mm_std_{base}_{site}"]
    return added


def shuffle_days(
    frame: pd.DataFrame, columns: list[str], seed: int = 0
) -> pd.DataFrame:
    """``columns`` with whole issue days swapped (same hour, another day).

    Only days with all 24 hours are swapped (the few incomplete ones keep their own
    values), so the placebo has the real marginals and no information.
    """
    day = frame["issue_date"]
    full = day.map(day.value_counts()) == 24
    days = np.array(sorted(day[full].unique()))
    shuffled = days[np.random.default_rng(seed).permutation(len(days))]
    source = dict(zip(days, shuffled, strict=True))
    keyed = frame.set_index(["issue_date", "hour"])[columns]
    rows = frame[full]
    picked = pd.MultiIndex.from_arrays([rows["issue_date"].map(source), rows["hour"]])
    out = frame[columns].copy()
    out.loc[rows.index] = keyed.loc[picked].to_numpy()
    return out.add_suffix("_plc")


def build(plant: Plant, nwps: dict[str, pd.DataFrame], oni: pd.Series):
    gen = load_plant_series(plant, PLANT_CACHE_DIR)
    extra = {m: f for m, f in nwps.items() if m != NWP_MODEL}
    frame, base_feats = plant_frame(plant, gen, nwps[NWP_MODEL], oni, extra_nwp=extra)
    site = plant.id
    base = [f for f in base_feats if not f.startswith("nwp_")]
    gfs = nwp_feature_names(site, NWP_MODEL)
    ifs, icon, aifs = (nwp_feature_names(site, m) for m in (IFS, ICON, AIFS))
    complete = frame[[*gfs, *ifs, *icon]].notna().all(axis=1) & frame["y"].notna()
    spread = spread_columns(frame, site)
    rows = frame[complete].reset_index(drop=True)
    placebo = shuffle_days(rows, ifs)
    rows = pd.concat([rows, placebo], axis=1)
    variants = {
        "a": [*base, *gfs],
        "b": [*base, *gfs, *ifs],
        "c": [*base, *gfs, *ifs, *icon],
        "d": [*base, *gfs, *spread],
        "placebo": [*base, *gfs, *placebo.columns],
    }
    aifs_ok = frame[[*gfs, *aifs]].notna().all(axis=1)
    return rows, frame, variants, aifs, aifs_ok


def run_variants(settings, plant, rows, variants, recompute):
    logger.info("%s: %d rows with every NWP present", plant.id, len(rows))
    raw = {}
    for name, feats in variants.items():
        start = time.time()
        raw[name] = cached_walk_forward(
            settings,
            f"mnwp_{plant.id}_{name}",
            rows,
            feats,
            pd.Timestamp("2024-03-01"),
            recompute=recompute,
        )
        logger.info("  %s walk-forward %.0fs", name, time.time() - start)
    return raw


def run_aifs(plant, frame, variants, aifs, aifs_ok):
    """Exploratory: own window, raw quantiles, no conformal."""
    rows = frame[aifs_ok & frame["y"].notna()].reset_index(drop=True)
    out = {}
    for name, feats in (
        ("a_s", variants["a"]),
        ("aifs", [*variants["a"], *aifs]),
    ):
        parts = []
        for month in pd.date_range(
            AIFS_FIRST_MONTH, rows["issue_date"].max(), freq="MS"
        ):
            test = rows[rows["issue_date"].dt.to_period("M") == month.to_period("M")]
            if test.empty:
                continue
            model = fit_month_model(rows, feats, AIFS_TRAIN_START, month)
            parts.append(pd.concat([test, model.predict(test)], axis=1))
        out[name] = pd.concat(parts)
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def pinball(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-row mean over q10/q50/q90 of the check loss."""
    taus = np.asarray(QUANTILES)
    diff = y[:, None] - q
    return np.where(diff >= 0, diff * taus, -diff * (1 - taus)).mean(axis=1)


def paired(blocks: np.ndarray, loss_a: np.ndarray, loss_b: np.ndarray, *, root: bool):
    """Gain of b over a (loss_a - loss_b), paired day-block bootstrap.

    ``loss`` is a per-row loss (squared error when ``root``: gain in RMSE units).
    """
    unique, inverse = np.unique(blocks, return_inverse=True)
    n = np.bincount(inverse)
    sa, sb = np.bincount(inverse, loss_a), np.bincount(inverse, loss_b)
    agg = np.sqrt if root else (lambda x: x)
    point = agg(sa.sum() / n.sum()) - agg(sb.sum() / n.sum())
    draws = np.random.default_rng(0).integers(0, len(unique), (N_BOOT, len(unique)))
    boot = agg(sa[draws].sum(1) / n[draws].sum(1)) - agg(
        sb[draws].sum(1) / n[draws].sum(1)
    )
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def scored(raw: pd.DataFrame) -> pd.DataFrame:
    return raw[(raw["issue_date"] >= TEST_START) & raw["y"].notna()]


def evaluate(plant: Plant, raws: dict[str, pd.DataFrame], *, calibrate: bool) -> dict:
    """Metrics per variant + paired gains vs ``a`` (first key)."""
    names = list(raws)
    cal = {}
    for name, raw in raws.items():
        cal[name] = (
            conformalize(raw, make_calibrator(CALIBRATOR[plant.tech]))
            if calibrate
            else raw.assign(conf_lo=raw["q0.1"], conf_hi=raw["q0.9"])
        )
    keys = [r.set_index(["issue_date", "hour"]).index for r in cal.values()]
    common = keys[0]
    for k in keys[1:]:
        common = common.intersection(k)
    frames = {
        n: c.set_index(["issue_date", "hour"]).loc[common].reset_index()
        for n, c in cal.items()
    }
    frames = {n: scored(f) for n, f in frames.items()}
    ref = frames[names[0]]
    blocks = ref["issue_date"].to_numpy()
    y = ref["y"].to_numpy()
    persistence = ref["same_hour_d1"].to_numpy()
    out = {
        "n_hours": len(ref),
        "n_days": int(ref["issue_date"].nunique()),
        "variants": {},
    }
    for name in names:
        f = frames[name]
        q = f[["q0.1", "q0.5", "q0.9"]].to_numpy()
        skill, slo, shi = block_bootstrap_skill(y, q[:, 1], persistence, blocks)
        entry = {
            "rmse": rmse(y, q[:, 1]),
            "skill": skill,
            "skill_ci": [slo, shi],
            "pinball": float(pinball(y, q).mean()),
            "crps_mw": crps_quantile(y, q, QUANTILES),
            "cover": coverage_rate(y, f["conf_lo"].to_numpy(), f["conf_hi"].to_numpy()),
            "cover_raw": coverage_rate(y, q[:, 0], q[:, 2]),
            "width_mw": float(np.mean(f["conf_hi"] - f["conf_lo"])),
        }
        if name != names[0]:
            qa = ref[["q0.1", "q0.5", "q0.9"]].to_numpy()
            d_rmse = paired(blocks, (y - qa[:, 1]) ** 2, (y - q[:, 1]) ** 2, root=True)
            d_pin = paired(blocks, pinball(y, qa), pinball(y, q), root=False)
            ref_rmse = rmse(y, qa[:, 1])
            entry["gain_rmse"] = d_rmse
            entry["gain_rmse_rel"] = [100 * g / ref_rmse for g in d_rmse]
            entry["gain_pinball"] = d_pin
            by_year = {}
            for year in (2025, 2026):
                m = (ref["issue_date"].dt.year == year).to_numpy()
                by_year[year] = float(rmse(y[m], qa[m, 1]) - rmse(y[m], q[m, 1]))
            entry["gain_rmse_by_year"] = by_year
        out["variants"][name] = entry
    return out


# --------------------------------------------------------------------------- #
# Verdict + report
# --------------------------------------------------------------------------- #


def verdict(results: dict[str, dict]) -> dict:
    """Apply the criterion declared in the module docstring."""
    table = {}
    for variant in ELIGIBLE:
        checks = {}
        for plant_id, res in results.items():
            v = res["main"]["variants"][variant]
            lo = v["gain_rmse"][1]
            checks[plant_id] = {
                "rmse_gain_ci_gt0": lo > 0,
                "cover_in_range": COVER_RANGE[0] <= v["cover"] <= COVER_RANGE[1],
                "pinball_not_worse": v["gain_pinball"][2] >= 0,
                "gain_rel": v["gain_rmse_rel"][0],
            }
        ok = all(
            c["rmse_gain_ci_gt0"] and c["cover_in_range"] and c["pinball_not_worse"]
            for c in checks.values()
        )
        table[variant] = {
            "pass": ok,
            "mean_gain_rel": float(np.mean([c["gain_rel"] for c in checks.values()])),
            "plants": checks,
        }
    winners = [v for v, t in table.items() if t["pass"]]
    best = max(winners, key=lambda v: table[v]["mean_gain_rel"]) if winners else None
    return {"variants": table, "promote": best}


def f(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def render(results: dict[str, dict], plants: list[Plant], decision: dict) -> str:
    lines = ["# Multi-NWP D+1 por usina (experimento)", ""]
    for plant in plants:
        res = results[plant.id]
        main = res["main"]
        lines += [
            f"## {plant.id} ({plant.capacity_mw:g} MW), {main['n_days']} dias, "
            f"{main['n_hours']} horas",
            "",
            "| variante | RMSE q50 (MW) | skill vs persist. (IC95) | "
            "ganho RMSE vs a, MW (IC95) | ganho % | ganho pinball (IC95) | "
            "CRPS (MW) | cobertura 80 % (bruta) | largura (MW) | "
            "ganho 2025 / 2026 (MW) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, v in main["variants"].items():
            gain = pct = pin = yr = "—"
            if "gain_rmse" in v:
                g = v["gain_rmse"]
                gain = f"{g[0]:+.3f} ({g[1]:+.3f}, {g[2]:+.3f})"
                pct = f"{v['gain_rmse_rel'][0]:+.1f} %"
                p = v["gain_pinball"]
                pin = f"{p[0]:+.4f} ({p[1]:+.4f}, {p[2]:+.4f})"
                by = v["gain_rmse_by_year"]
                yr = f"{by[2025]:+.3f} / {by[2026]:+.3f}"
            lines.append(
                f"| {name} | {f(v['rmse'])} | {f(v['skill'])} "
                f"({f(v['skill_ci'][0])}, {f(v['skill_ci'][1])}) | {gain} | {pct} | "
                f"{pin} | {f(v['crps_mw'])} | {f(v['cover'])} ({f(v['cover_raw'])}) | "
                f"{f(v['width_mw'], 2)} | {yr} |"
            )
        lines.append("")
        aifs = res.get("aifs")
        if aifs:
            lines += [
                f"Exploratório AIFS ({plant.id}), desde 2025-08, quantis brutos, "
                f"{aifs['n_days']} dias:",
                "",
                "| variante | RMSE q50 (MW) | ganho RMSE vs a_s (IC95) | pinball |",
                "|---|---|---|---|",
            ]
            for name, v in aifs["variants"].items():
                g = v.get("gain_rmse")
                gtxt = f"{g[0]:+.3f} ({g[1]:+.3f}, {g[2]:+.3f})" if g else "—"
                lines.append(
                    f"| {name} | {f(v['rmse'])} | {gtxt} | {f(v['pinball'], 4)} |"
                )
            lines.append("")
    lines += ["## Veredito", "", "```json", json.dumps(decision, indent=1), "```", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/plants.toml"))
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    plants = load_plants(args.config)
    nwps = load_models(settings, plants)
    oni = fetch_oni(cache_path=ONI_CACHE)
    results: dict[str, dict] = {}
    for plant in plants:
        rows, frame, variants, aifs, aifs_ok = build(plant, nwps, oni)
        raw = run_variants(settings, plant, rows, variants, args.recompute)
        results[plant.id] = {"main": evaluate(plant, raw, calibrate=True)}
        results[plant.id]["aifs"] = evaluate(
            plant, run_aifs(plant, frame, variants, aifs, aifs_ok), calibrate=False
        )
    decision = verdict(results)
    text = render(results, plants, decision)
    REPORT.write_text(text)
    RESULTS.write_text(json.dumps({"results": results, "decision": decision}, indent=1))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
