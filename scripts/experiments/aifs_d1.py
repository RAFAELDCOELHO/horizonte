#!/usr/bin/env python
"""Does the ECMWF AIFS, as a 4th NWP on top of GFS + IFS + ICON, improve the D+1?

The hypothesis, arms, windows, calibration, metrics and the success criterion were
committed BEFORE any data was fetched or run: ``docs/results/aifs_d1.md`` section
"Pre-registro". This script only applies them; the result is development evidence
(the 2025-26 period was seen by many studies), promotion needs the prospective score.

Harness reused as it is: ``plants_d1.plant_frame`` / ``operational_d1.build_frames``
(point-in-time gate), ``plants_d1.fit_plant_model`` (wind recipe) and
``operational_d1.fit_month_model`` (NE), ``plants_d1.apply_bias``,
``models.d1.conformalize`` with the production calibrator, ``block_bootstrap_skill``
(7-day moving blocks). New here: the AIFS columns, the matched training window
(2025-02-19, the AIFS wind archive start), the Holm correction and the verdict.

    PYTHONPATH=src:scripts python scripts/experiments/aifs_d1.py --stage fetch
    PYTHONPATH=src:scripts python scripts/experiments/aifs_d1.py --stage evaluate \
        [--recompute] [--series ne_eol ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from multi_nwp import shuffle_days
from multi_nwp_extend import read_cache
from operational_d1 import (
    CALIBRATOR,
    ONI_CACHE,
    build_frames,
    cached_walk_forward,
    drop_nwp_gaps,
    fit_month_model,
    make_calibrator,
)
from plants_d1 import (
    EXTRA_NWP_MODELS,
    apply_bias,
    cached_plant_walk_forward,
    complete_rows,
    fit_plant_model,
    plant_frame,
    recipe,
)

from data.config import Settings
from data.locations import NE_LOCATIONS
from data.merge import TECH_SITES
from data.operational import nwp_feature_names
from data.plants import PLANT_CACHE_DIR, Plant, load_plant_series, load_plants
from data.sources.enso import fetch_oni
from data.sources.open_meteo import NWP_MODEL, load_nwp
from evaluation.metrics import rmse
from evaluation.probabilistic import coverage_rate, crps_quantile
from models.d1 import QUANTILES, block_bootstrap_skill, conformalize

logger = logging.getLogger("aifs_d1")

AIFS = "ecmwf_aifs025_single"
SERIES = ("ne_eol", "ne_sol", "cacimbas", "malhadinha")
WIND_SERIES = ("ne_eol", "cacimbas", "malhadinha")
SOLAR_SERIES = ("ne_sol",)

# Pre-registered (docs/results/aifs_d1.md). Do not change after seeing a result.
TRAIN_START = pd.Timestamp("2025-02-19")  # AIFS wind_speed_100m archive: 2025-02-18
WF_START = pd.Timestamp("2025-05-01")  # first walk-forward month (calibrator warm-up)
TEST_FROM = pd.Timestamp("2025-09-01")  # first scored issue day
GAIN_MIN = 0.02
ALPHA_ONE_SIDED = 0.025  # == a two-sided 95 % interval excluding 0, before Holm
N_P = 10_000  # bootstrap draws for the one-sided p-values (Holm)
BLOCK_DAYS = 7
COVER_RANGE = (0.75, 0.85)
OUT_DIR = Path("data/processed/aifs_d1")
RESULTS = Path("data/processed/aifs_d1_results.json")
REPORT = Path("data/processed/aifs_d1_report.md")


# --------------------------------------------------------------------------- #
# Statistics (pure, unit-tested in tests/experiments/test_aifs_d1.py)
# --------------------------------------------------------------------------- #


def block_draws(n_days: int, n_boot: int, *, seed: int = 0, width: int = BLOCK_DAYS):
    """Day indices of ``n_boot`` moving-block resamples, the exact scheme of
    ``models.d1.block_bootstrap_skill`` (same generator calls, so ``n_boot=1000``
    reproduces its interval)."""
    width = max(1, min(int(width), n_days // 2))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // width)
    starts = rng.integers(0, n_days - width + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(width)).reshape(n_boot, -1)[:, :n_days]


def day_sums(days: np.ndarray, *losses: np.ndarray) -> list[np.ndarray]:
    """Per-day sums of each row-wise loss (days sorted chronologically)."""
    _, inverse = np.unique(days, return_inverse=True)
    return [np.bincount(inverse, weights=loss) for loss in losses]


def gain_draws(
    days: np.ndarray, loss_arm: np.ndarray, loss_ref: np.ndarray, *, root: bool, n_boot
) -> np.ndarray:
    """Bootstrap draws of ``1 - L(arm)/L(ref)``; ``root``: losses are squared errors
    and the gain is in RMSE terms, otherwise (CRPS) in mean-loss terms."""
    a, r = day_sums(days, loss_arm, loss_ref)
    draws = block_draws(len(a), n_boot)
    ratio = a[draws].sum(axis=1) / r[draws].sum(axis=1)
    return 1.0 - (np.sqrt(ratio) if root else ratio)


def one_sided_p(draws: np.ndarray) -> float:
    """P(gain <= 0) with the +1 correction, so a p-value is never exactly 0."""
    return float((1 + np.sum(draws <= 0)) / (1 + len(draws)))


def holm(p: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (family = the keys of ``p``)."""
    order = sorted(p, key=lambda k: p[k])
    m, running, out = len(order), 0.0, {}
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[key]))
        out[key] = running
    return out


def crps_rows(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise 3-point central CRPS (trapezoid over the sorted q10/q50/q90, x2);
    its mean is ``crps_quantile(y, q, QUANTILES)``."""
    taus = np.asarray(QUANTILES, dtype=float)
    q = np.sort(np.asarray(q, dtype=float), axis=1)
    diff = y[:, None] - q
    loss = np.where(diff >= 0, diff * taus, -diff * (1 - taus))
    return 2.0 * ((loss[:, 1:] + loss[:, :-1]) / 2 * np.diff(taus)).sum(axis=1)


def verdict(series: Mapping[str, Mapping]) -> dict:
    """The pre-registered rule, applied mechanically.

    ``series[name]`` needs ``gain`` (point), ``ci`` (lo, hi), ``p_holm``. A wind
    series passes if gain >= 2 % and p_holm <= 0.025; the solar one is a guard
    (its CI must not lie entirely below 0).
    """
    wind = {s: v for s, v in series.items() if s in WIND_SERIES}
    passed = {
        s: bool(v["gain"] >= GAIN_MIN and v["p_holm"] <= ALPHA_ONE_SIDED)
        for s, v in wind.items()
    }
    solar = {s: v for s, v in series.items() if s in SOLAR_SERIES}
    solar_ok = all(v["ci"][1] >= 0 for v in solar.values())
    solar_worse = any(v["ci"][1] < 0 for v in solar.values())
    excluded = [s for s, v in wind.items() if v["ci"][1] < GAIN_MIN]
    if sum(passed.values()) >= 2 and len(wind) == 3 and solar_ok:
        label = "candidato a sombra prospectiva"
    elif solar_worse or len(excluded) >= 2:
        label = "rejeitado"
    else:
        label = "inconclusivo"
    return {
        "verdict": label,
        "wind_passed": passed,
        "n_wind_passed": int(sum(passed.values())),
        "solar_not_worse": bool(solar_ok),
        "wind_ci_upper_below_2pct": excluded,
    }


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def fetch(settings: Settings, plants: list[Plant]) -> dict:
    """AIFS previous-runs (versions 1, 2) at the plants and the five NE sites.

    Years 2024..now (2024 is all null: the archive starts 2025-02; kept so the
    cache has the same layout as the other models). Returns a coverage report."""
    years = list(range(2024, pd.Timestamp.now().year + 1))
    root = settings.raw_dir / "open_meteo" / AIFS
    locations = [*NE_LOCATIONS, *[p.location for p in plants]]
    frame = load_nwp(locations, years, root=root, model=AIFS)
    report: dict = {}
    for loc_id, g in frame.groupby("location_id"):
        ts = pd.to_datetime(g["timestamp"], utc=True)
        entry = {}
        for var in ("wind_speed_100m", "shortwave_radiation"):
            col = f"{var}_previous_day1"
            ok = g[col].notna()
            entry[var] = {
                "first_non_null": str(ts[ok].min()) if ok.any() else None,
                "last_non_null": str(ts[ok].max()) if ok.any() else None,
                "non_null_since_2025_02_19": float(
                    g.loc[ts >= pd.Timestamp("2025-02-19", tz="UTC"), col]
                    .notna()
                    .mean()
                ),
            }
        report[str(loc_id)] = entry
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fetch_report.json").write_text(json.dumps(report, indent=1))
    return report


@dataclass
class Series:
    name: str
    tech: str
    plant: Plant | None
    capacity: float | None
    frame: pd.DataFrame  # every row, all four NWPs' columns
    frame_p: pd.DataFrame  # every row, GFS + IFS + ICON only (the production frame)
    feats_p: list[str]  # production: base + GFS + IFS + ICON
    feats_a: list[str]  # p + AIFS


def load_series(
    name: str, settings: Settings, plants: Mapping[str, Plant], oni: pd.Series
) -> Series:
    """The frame of a series with GFS, IFS, ICON and AIFS columns, read from the
    local caches as they are (the production loaders re-download the current year)."""
    if name in plants:
        plant = plants[name]
        sites, tech, locs = [plant.id], plant.tech, [plant.location]
    else:
        plant, tech = None, name.removeprefix("ne_")
        sites, locs = list(TECH_SITES[tech]), list(NE_LOCATIONS)
    gfs = read_cache(settings, NWP_MODEL, locs)
    extra = {m: read_cache(settings, m, locs) for m in (*EXTRA_NWP_MODELS, AIFS)}

    def make(models: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
        sub = {m: extra[m] for m in models}
        if plant is not None:
            gen = load_plant_series(plant, PLANT_CACHE_DIR)
            return plant_frame(plant, gen, gfs, oni, extra_nwp=sub)
        frame, _, feats = build_frames(settings, tech, gfs, extra_nwp=sub)
        return frame, feats

    frame, feats = make((*EXTRA_NWP_MODELS, AIFS))
    # P_longo is the production frame itself: without AIFS, so that the AIFS archive
    # start does not count as "older run used" in the production gap checks.
    frame_p, feats_p = make(EXTRA_NWP_MODELS)
    aifs_cols = {c for s in sites for c in nwp_feature_names(s, AIFS)}
    assert aifs_cols <= set(feats), "AIFS columns missing from the frame"
    assert feats_p == [f for f in feats if f not in aifs_cols], "feature mismatch"
    return Series(
        name, tech, plant, plant.capacity_mw if plant else None,
        frame, frame_p, feats_p, feats,
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# Walk-forward (matched window)
# --------------------------------------------------------------------------- #


def walk_window(s: Series, frame: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Monthly refit from ``WF_START``, training only on rows >= ``TRAIN_START``
    (``frame`` is already cut there). Raw q0.1/q0.5/q0.9, no bias, no calibration."""
    out = []
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WF_START, last, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        if s.plant is not None:
            model = fit_plant_model(frame, feats, month, s.plant)
        else:
            model = fit_month_model(frame, feats, TRAIN_START, month)
        out.append(pd.concat([test, model.predict(test)], axis=1))
    return pd.concat(out)


def cached_window(
    name: str,
    s: Series,
    frame: pd.DataFrame,
    feats: list[str],
    *,
    recompute: bool,
) -> pd.DataFrame:
    """``walk_window`` cached under ``data/processed/aifs_d1/`` (key: features +
    last issue day + the recipe)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{s.name}_{name}.parquet"
    blob = json.dumps([feats, str(frame["issue_date"].max()), recipe_of(s)])
    key = hashlib.sha256(blob.encode()).hexdigest()[:16]
    if path.exists() and not recompute:
        cached = pd.read_parquet(path)
        stamp, cached.attrs = cached.attrs.get("key"), {}
        if stamp == key:
            return cached
    start = time.time()
    preds = walk_window(s, frame, feats)
    logger.info("  %s/%s walk-forward %.0fs", s.name, name, time.time() - start)
    stamped = preds.copy()
    stamped.attrs = {"key": key}
    stamped.to_parquet(path)
    return preds


def recipe_of(s: Series) -> dict | None:
    return recipe(s.plant) if s.plant is not None else None


def finish(s: Series, raw: pd.DataFrame) -> pd.DataFrame:
    """Production post-processing: wind recipe bias correction (plants), then the
    production conformal calibrator. ``q0.5`` of the result is the scored median."""
    if s.plant is not None:
        rec = recipe(s.plant)
        raw = apply_bias(s.plant, raw, rec["bias"] if rec else None)
    return conformalize(raw, make_calibrator(CALIBRATOR[s.tech]))


def build_arms(
    s: Series, settings: Settings, *, recompute: bool
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Calibrated predictions of P, A, placebo (same rows) and P_longo."""
    cols = [f for f in s.feats_a if f.startswith("nwp_")]
    window = s.frame[s.frame["issue_date"] >= TRAIN_START]
    if s.plant is not None:
        window = complete_rows(window, s.feats_a)
    else:
        window, _ = drop_nwp_gaps(window, s.feats_a, label=s.name)
    n_before = int(s.frame["issue_date"].ge(TRAIN_START).sum())
    window = window.reset_index(drop=True)
    aifs_cols = [c for c in cols if c not in s.feats_p]
    placebo = shuffle_days(window, aifs_cols)
    window = pd.concat([window, placebo], axis=1)
    feats_plc = [*s.feats_p, *placebo.columns]
    info = {"rows_window": len(window), "rows_dropped": n_before - len(window)}
    raws = {
        "P": cached_window("P", s, window, s.feats_p, recompute=recompute),
        "A": cached_window("A", s, window, s.feats_a, recompute=recompute),
        "placebo": cached_window("placebo", s, window, feats_plc, recompute=recompute),
    }
    arms = {k: finish(s, r) for k, r in raws.items()}
    # P_longo: production as it is today (training from 2024-03-01), same rows scored.
    full = s.frame_p
    if s.plant is not None:
        full = complete_rows(full, s.feats_p)
        raw_full = cached_plant_walk_forward(
            settings, f"aifs_{s.name}_plong", full, s.feats_p, s.plant,
            recompute=recompute,
        )  # fmt: skip
    else:
        full, _ = drop_nwp_gaps(full, s.feats_p, label=f"{s.name}_plong")
        raw_full = cached_walk_forward(
            settings, f"aifs_{s.name}_plong", full, s.feats_p,
            pd.Timestamp("2024-03-01"), recompute=recompute,
        )  # fmt: skip
    arms["P_longo"] = finish(s, raw_full)
    return arms, info


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def scored_rows(arms: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The same (issue day, hour) rows for every arm: scored period, observed target,
    an issued interval in every arm."""
    keyed = {}
    for k, a in arms.items():
        a = a[(a["issue_date"] >= TEST_FROM) & a["y"].notna() & a["conf_lo"].notna()]
        keyed[k] = a.set_index(["issue_date", "hour"])
    common = keyed["P"].index
    for a in keyed.values():
        common = common.intersection(a.index)
    return {k: a.loc[common].sort_index() for k, a in keyed.items()}


def arm_metrics(a: pd.DataFrame, tech: str) -> dict:
    y = a["y"].to_numpy()
    q = a[["q0.1", "q0.5", "q0.9"]].to_numpy()
    mask = (
        (a["clearsky_ghi"] > 0).to_numpy() if tech == "sol" else np.ones(len(a), bool)
    )
    lo, hi = a["conf_lo"].to_numpy(), a["conf_hi"].to_numpy()
    return {
        "rmse": float(rmse(y, q[:, 1])),
        "crps3": float(crps_quantile(y, q, QUANTILES)),
        "cover": float(coverage_rate(y[mask], lo[mask], hi[mask])),
        "cover_raw": float(coverage_rate(y[mask], q[mask, 0], q[mask, 2])),
        "width": float(np.mean(hi[mask] - lo[mask])),
    }


def gain_vs(
    rows: Mapping[str, pd.DataFrame], arm: str, ref: str, *, with_p: bool = False
) -> dict:
    a, r = rows[arm], rows[ref]
    y = a["y"].to_numpy()
    days = a.index.get_level_values(0).to_numpy()
    point, lo, hi = block_bootstrap_skill(
        y, a["q0.5"].to_numpy(), r["q0.5"].to_numpy(), days
    )
    out = {"gain": float(point), "ci": [float(lo), float(hi)]}
    q = ["q0.1", "q0.5", "q0.9"]
    ca, cr = crps_rows(y, a[q].to_numpy()), crps_rows(y, r[q].to_numpy())
    out["crps_gain"] = float(1 - ca.mean() / cr.mean())
    cd = gain_draws(days, ca, cr, root=False, n_boot=1000)
    out["crps_ci"] = [float(v) for v in np.percentile(cd, [2.5, 97.5])]
    if with_p:
        sq_a, sq_r = (y - a["q0.5"].to_numpy()) ** 2, (y - r["q0.5"].to_numpy()) ** 2
        out["p_one_sided"] = one_sided_p(
            gain_draws(days, sq_a, sq_r, root=True, n_boot=N_P)
        )
    halves = {}
    split = pd.Timestamp("2026-03-01")
    for label, m in (
        ("2025-09..2026-02", days < split.to_datetime64()),
        ("2026-03..", days >= split.to_datetime64()),
    ):
        if m.sum() > 24 * 30:
            p2, lo2, hi2 = block_bootstrap_skill(
                y[m], a["q0.5"].to_numpy()[m], r["q0.5"].to_numpy()[m], days[m]
            )
            halves[label] = [float(p2), float(lo2), float(hi2)]
    out["halves"] = halves
    return out


def evaluate_series(s: Series, settings: Settings, *, recompute: bool) -> dict:
    arms, info = build_arms(s, settings, recompute=recompute)
    rows = scored_rows(arms)
    days = rows["P"].index.get_level_values(0)
    res = {
        **info,
        "n_hours": int(len(rows["P"])),
        "n_days": int(days.nunique()),
        "first_day": str(days.min().date()),
        "last_day": str(days.max().date()),
        "arms": {k: arm_metrics(v, s.tech) for k, v in rows.items()},
        "vs_P": {
            "A": gain_vs(rows, "A", "P", with_p=True),
            "placebo": gain_vs(rows, "placebo", "P"),
            "P_longo": gain_vs(rows, "P_longo", "P"),
        },
        "A_vs_P_longo": gain_vs(rows, "A", "P_longo"),
    }
    return res


def decide(results: Mapping[str, dict]) -> dict:
    p = {k: r["vs_P"]["A"]["p_one_sided"] for k, r in results.items()}
    adjusted = holm(p)
    table = {
        k: {
            "gain": r["vs_P"]["A"]["gain"],
            "ci": r["vs_P"]["A"]["ci"],
            "p": p[k],
            "p_holm": adjusted[k],
        }
        for k, r in results.items()
    }
    return {"series": table, **verdict(table)}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def render(results: Mapping[str, dict], decision: Mapping) -> str:
    lines = ["# AIFS D+1 (experimento)", ""]
    labels = {
        "P": "P, produção (GFS+IFS+ICON)",
        "A": "A, P + AIFS",
        "placebo": "placebo (AIFS com dias embaralhados)",
        "P_longo": "P_longo (produção, treino desde 2024-03)",
    }
    for name, r in results.items():
        lines += [
            f"## {name}: {r['n_days']} dias ({r['first_day']} a {r['last_day']}), "
            f"{r['n_hours']} horas; linhas da janela {r['rows_window']}, "
            f"fora por buraco {r['rows_dropped']}",
            "",
            "| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | "
            "CRPS 3 pts (MW) | ganho CRPS vs P (IC 95 %) | cobertura 80 % (bruta) | "
            "largura (MW) |",
            "|---|---|---|---|---|---|---|",
        ]
        for arm, m in r["arms"].items():
            g = r["vs_P"].get(arm)
            gain = crps = "—"
            if g:
                gain = (
                    f"{100 * g['gain']:+.2f} % ({100 * g['ci'][0]:+.2f}, "
                    f"{100 * g['ci'][1]:+.2f})"
                )
                crps = (
                    f"{100 * g['crps_gain']:+.2f} % ({100 * g['crps_ci'][0]:+.2f}, "
                    f"{100 * g['crps_ci'][1]:+.2f})"
                )
            lines.append(
                f"| {labels[arm]} | {m['rmse']:.3f} | {gain} | {m['crps3']:.3f} | "
                f"{crps} | {m['cover']:.3f} ({m['cover_raw']:.3f}) | {m['width']:.1f} |"
            )
        a = r["vs_P"]["A"]
        v = r["A_vs_P_longo"]
        halves = "; ".join(f"{k}: {100 * h[0]:+.2f} %" for k, h in a["halves"].items())
        d = decision["series"][name]
        lines += [
            "",
            f"A vs P: p unilateral {d['p']:.4f}, ajustado por Holm {d['p_holm']:.4f}; "
            f"por metade do teste: {halves}. "
            f"A vs P_longo: {100 * v['gain']:+.2f} % "
            f"({100 * v['ci'][0]:+.2f}, {100 * v['ci'][1]:+.2f}).",
            "",
        ]
    lines += ["## Veredito", "", "```json", json.dumps(decision, indent=1), "```", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fetch", "evaluate"), required=True)
    parser.add_argument("--config", type=Path, default=Path("config/plants.toml"))
    parser.add_argument("--series", nargs="+", choices=SERIES, default=list(SERIES))
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    plants = {p.id: p for p in load_plants(args.config)}
    if args.stage == "fetch":
        report = fetch(settings, list(plants.values()))
        print(json.dumps(report, indent=1))
        return 0
    oni = fetch_oni(cache_path=ONI_CACHE)
    results: dict[str, dict] = {}
    for name in args.series:
        logger.info("series %s", name)
        s = load_series(name, settings, plants, oni)
        results[name] = evaluate_series(s, settings, recompute=args.recompute)
    decision = decide(results)
    text = render(results, decision)
    REPORT.write_text(text)
    RESULTS.write_text(json.dumps({"results": results, "decision": decision}, indent=1))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
