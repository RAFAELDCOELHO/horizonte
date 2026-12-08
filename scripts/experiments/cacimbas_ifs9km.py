#!/usr/bin/env python
"""Does the 9 km ECMWF IFS (Open-Meteo ``ecmwf_ifs``) improve the Cacimbas D+1? (H58)

The hypothesis, arms, windows, hole policy, metrics and the decision rule were frozen
BEFORE any 9 km value was downloaded: ``docs/results/cacimbas_ifs9km.md``, section
"Pre-registro" (sha256 and UTC time in "Resultado"). This script only applies them. The
result is development evidence (the 2026 period was seen by many studies); promotion
needs the prospective shadow (>= 90 days).

Arms (same rows, same recipe, same hyper-parameters, same calibration, no re-tuning):
P = GFS + IFS 0.25 + ICON (production LightGBM member), A = GFS + IFS 9 km + ICON (the
9 km replaces the 0.25), B = P + the 9 km as a 4th NWP, placebo = P + the 9 km columns
with whole days shuffled. P_longo (production as it is, training since 2024-03) is
informative.

Harness reused as it is: ``plants_d1.plant_frame`` (point-in-time gate and the
older-run fallback for holes), ``plants_d1.fit_plant_model`` / ``apply_bias`` (wind
recipe), ``evaluation.probabilistic.dense_walk_forward`` (production calibrator and the
99-level grid of the full CRPS), ``models.d1.block_bootstrap_skill`` (7-day blocks) and
the statistics of ``aifs_d1``. New here: the 9 km model registration, the fetch with a
quota budget, the short matched window, the quarter check and the verdict.

    PYTHONPATH=src:scripts python scripts/experiments/cacimbas_ifs9km.py --stage fetch
    PYTHONPATH=src:scripts python scripts/experiments/cacimbas_ifs9km.py \
        --stage evaluate
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from aifs_d1 import crps_rows, gain_draws, holm, one_sided_p
from multi_nwp import shuffle_days
from multi_nwp_extend import read_cache
from operational_d1 import CALIBRATOR, ONI_CACHE, make_calibrator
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
from data.io import write_parquet
from data.plants import PLANT_CACHE_DIR, Plant, load_plant_series, load_plants
from data.sources import open_meteo as om
from data.sources.enso import fetch_oni
from evaluation.metrics import rmse
from evaluation.probabilistic import (
    DENSE_LEVELS,
    coverage_rate,
    crps_dense_per_obs,
    dense_walk_forward,
    pit_values,
    reliability,
)
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("cacimbas_ifs9km")

PLANT_ID = "cacimbas"
MODEL9 = "ecmwf_ifs"  # Open-Meteo ECMWF IFS, 9 km
TAG9 = "ifs9"  # feature tag: nwp_ifs9_<var>_<site> (the 0.25 deg one is nwp_ifs_...)

# Pre-registered (docs/results/cacimbas_ifs9km.md). Do not change after a result.
TRAIN_START = pd.Timestamp("2025-10-01")  # first day of the 9 km previous-runs archive
WF_START = pd.Timestamp("2026-01-01")  # first walk-forward month (not scored)
TEST_FROM = pd.Timestamp("2026-04-01")  # first scored issue day
GAIN_MIN = 0.02  # RMSE of the q50
ALPHA_ONE_SIDED = 0.025  # == a two-sided 95 % interval excluding 0, after Holm
N_P = 10_000
COVER_RANGE = (0.77, 0.83)  # 0.80 +- 0.03
PLACEBO_MAX = 0.01
MIN_QUARTER_DAYS = 60
MAX_DROPPED_SHARE = 0.03  # rows still with a hole after the fallback (production limit)
MAX_OLDER_SHARE = 0.10  # rows where the 9 km fresh run had a hole (production: 3 %)
ARMS = ("A", "B")  # Holm family, m = 2
QUOTA_BUDGET = 300  # weighted Open-Meteo calls allowed before the 00:15 UTC reset
OUT_DIR = Path("data/processed/cacimbas_ifs9km")


# --------------------------------------------------------------------------- #
# Model registration and fetch (quota-aware)
# --------------------------------------------------------------------------- #


def register_model() -> None:
    """Teach the production feature/run-clock tables about the 9 km model, in this
    process only (idempotent). Same 8 h publication rule as the other NWPs (measured
    6.7 h for ``ecmwf_ifs``, which fits)."""
    om.NWP_MODELS.setdefault(MODEL9, TAG9)
    om.MODEL_AVAILABILITY_DELAY.setdefault(MODEL9, om.NWP_AVAILABILITY_DELAY)


def request_weight(n_days: int, n_columns: int) -> float:
    """Open-Meteo weighted-call cost of one request: ``max(days/14, 1) *
    max(columns/10, 1)`` (documented rule; a lower bound is the number of calls)."""
    return max(n_days / 14, 1.0) * max(n_columns / 10, 1.0)


def fetch_windows(
    today: date,
    first: date = date(2025, 10, 1),  # == TRAIN_START
) -> list[tuple[int, date, date]]:
    """(year, start, end) per cache file: from ``first`` through ``today + 2`` (a live
    D+1 issue needs valid times up to D+2), one file per year like ``load_nwp``."""
    end = today + timedelta(days=2)
    out = []
    for year in range(first.year, end.year + 1):
        start, stop = max(date(year, 1, 1), first), min(date(year, 12, 31), end)
        if start <= stop:
            out.append((year, start, stop))
    return out


def cache_file(settings: Settings, location_id: str, year: int) -> Path:
    return settings.raw_dir / "open_meteo" / MODEL9 / location_id / f"{year}.parquet"


def fetch(
    settings: Settings,
    plant: Plant,
    *,
    budget: float = QUOTA_BUDGET,
    today: date | None = None,
) -> dict:
    """Previous-runs (versions 1, 2; the 4 recipe variables) of the 9 km at the plant
    only. Existing year files are kept (no refetch). Refuses to start a plan whose
    estimated weight exceeds ``budget``; returns the spend."""
    from datetime import UTC, datetime

    today = today or datetime.now(UTC).date()
    n_cols = len(om.NWP_VARIABLES) * len(om.NWP_VERSIONS)
    plan = [
        (y, s, e)
        for y, s, e in fetch_windows(today)
        if not cache_file(settings, plant.id, y).exists()
    ]
    weights = [request_weight((e - s).days + 1, n_cols) for _, s, e in plan]
    if sum(weights) > budget:
        raise RuntimeError(f"planned weight {sum(weights):.1f} exceeds budget {budget}")
    spent = 0.0
    for (year, start, end), weight in zip(plan, weights, strict=True):
        frame = om.fetch_previous_runs(
            plant.location, pd.Timestamp(start), pd.Timestamp(end), model=MODEL9
        )
        path = cache_file(settings, plant.id, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(frame, path)
        spent += weight
        logger.info("fetched %s %s..%s weight %.1f", MODEL9, start, end, weight)
    return {
        "calls": len(plan),
        "weight": spent,
        "files": [str(cache_file(settings, plant.id, y)) for y, _, _ in plan],
    }


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested in tests/experiments/test_cacimbas_ifs9km.py)
# --------------------------------------------------------------------------- #


def arm_features(feats_all: list[str], site: str) -> dict[str, list[str]]:
    """Feature lists of the arms from the 4-NWP list: A drops the 0.25 deg IFS columns
    (``nwp_ifs_``) and keeps the 9 km ones (``nwp_ifs9_``); P drops the 9 km ones."""
    is9 = lambda c: c.startswith("nwp_ifs9_")  # noqa: E731
    is25 = lambda c: c.startswith("nwp_ifs_")  # noqa: E731
    assert any(map(is9, feats_all)) and any(map(is25, feats_all)), "NWP columns missing"
    return {
        "P": [c for c in feats_all if not is9(c)],
        "A": [c for c in feats_all if not is25(c)],
        "B": list(feats_all),
        "ifs9": [c for c in feats_all if is9(c)],
    }


def hole_shares(
    window: pd.DataFrame, older_p: pd.Series, nwp_cols: list[str]
) -> tuple[pd.Series, dict]:
    """Rows to drop (observed target and a hole left in any NWP column after the
    older-run fallback) and the two shares of the observed rows: dropped, and rescued by
    the older run because of the 9 km (rescued in the 4-NWP frame, not in the 3-NWP
    one)."""
    observed = window["y"].notna()
    gaps = observed & window[nwp_cols].isna().any(axis=1)
    n_obs = max(int(observed.sum()), 1)
    older9 = (
        observed
        & window["older_run_used"]
        & ~older_p.reindex(window.index).fillna(False)
    )
    return gaps, {
        "observed_rows": int(observed.sum()),
        "dropped_rows": int(gaps.sum()),
        "dropped_share": float(gaps.sum() / n_obs),
        "older_run_9km_rows": int(older9.sum()),
        "older_run_9km_share": float(older9.sum() / n_obs),
    }


def data_ok(info: Mapping) -> bool:
    return bool(
        info["dropped_share"] <= MAX_DROPPED_SHARE
        and info["older_run_9km_share"] <= MAX_OLDER_SHARE
    )


def quarter_gains(days: np.ndarray, y, q_arm, q_ref) -> dict[str, dict]:
    """RMSE gain of the arm per calendar quarter of the issue day, with the day count
    (``gated``: the quarter has >= ``MIN_QUARTER_DAYS`` scored days)."""
    y, q_arm, q_ref = (np.asarray(v, float) for v in (y, q_arm, q_ref))
    label = pd.PeriodIndex(pd.to_datetime(days), freq="Q").astype(str).to_numpy()
    out = {}
    for lab in sorted(set(label)):
        m = label == lab
        n_days = int(len(np.unique(days[m])))
        gain = 1 - rmse(y[m], q_arm[m]) / rmse(y[m], q_ref[m])
        out[lab] = {
            "gain": float(gain),
            "days": n_days,
            "gated": n_days >= MIN_QUARTER_DAYS,
        }
    return out


def arm_passes(r: Mapping) -> dict[str, bool]:
    """The pre-registered conditions of one arm (A or B) against P."""
    quarters = [v for v in r["quarters"].values() if v["gated"]]
    return {
        "rmse": bool(r["gain"] >= GAIN_MIN and r["p_holm"] <= ALPHA_ONE_SIDED),
        "crps_full": bool(r["crps_gain"] > 0 and r["crps_ci"][0] > 0),
        "coverage": bool(COVER_RANGE[0] <= r["cover"] <= COVER_RANGE[1]),
        "quarters": bool(len(quarters) > 0 and all(v["gain"] > 0 for v in quarters)),
        "placebo": bool(r["placebo_gain"] <= PLACEBO_MAX),
    }


def verdict(res: Mapping[str, Mapping], *, data: bool = True) -> dict:
    """The pre-registered rule, applied mechanically (descriptive: development period).

    passou  : an arm meets every condition (-> candidate to a prospective shadow; if
              both do, the larger RMSE gain, A when they are within 0.5 point: it is
              cheaper);
    rejeitada: neither arm passes and the 95 % CI of both RMSE gains lies below 2 %;
    inconclusiva: the rest (and, if the data guards fail, inconclusiva por dados).
    """
    if not data:
        return {"verdict": "inconclusiva por dados", "passed": {}, "winner": None}
    conds = {a: arm_passes(res[a]) for a in ARMS}
    passed = [a for a in ARMS if all(conds[a].values())]
    if passed:
        winner = max(passed, key=lambda a: res[a]["gain"])
        if len(passed) == 2 and res["B"]["gain"] - res["A"]["gain"] < 0.005:
            winner = "A"
        return {"verdict": "passou", "passed": conds, "winner": winner}
    if all(res[a]["ci"][1] < GAIN_MIN for a in ARMS):
        return {"verdict": "rejeitada", "passed": conds, "winner": None}
    return {"verdict": "inconclusiva", "passed": conds, "winner": None}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def load_frames(
    settings: Settings, plant: Plant, oni: pd.Series, nwp9: pd.DataFrame | None = None
):
    """(window of the 4-NWP frame, feature lists, info). ``nwp9``: override of the 9 km
    cache (the stand-in dry run); by default the cache read as it is."""
    register_model()
    loc = [plant.location]
    gfs = read_cache(settings, om.NWP_MODEL, loc)
    extra = {m: read_cache(settings, m, loc) for m in EXTRA_NWP_MODELS}
    nine = nwp9 if nwp9 is not None else read_cache(settings, MODEL9, loc)
    gen = load_plant_series(plant, PLANT_CACHE_DIR)
    frame_b, feats_b = plant_frame(
        plant, gen, gfs, oni, extra_nwp={**extra, MODEL9: nine}
    )
    frame_p, feats_p = plant_frame(plant, gen, gfs, oni, extra_nwp=extra)
    feats = arm_features(feats_b, plant.id)
    assert feats["P"] == feats_p, "P features differ from the production frame"
    window = frame_b[frame_b["issue_date"] >= TRAIN_START]
    nwp_cols = [c for c in feats_b if c.startswith("nwp_")]
    gaps, info = hole_shares(window, frame_p["older_run_used"], nwp_cols)
    window = window[~gaps].reset_index(drop=True)
    return window, feats, info, frame_p


# --------------------------------------------------------------------------- #
# Walk-forward (matched short window)
# --------------------------------------------------------------------------- #


def walk_window(plant: Plant, frame: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Monthly refit from ``WF_START``, training only on rows >= ``TRAIN_START`` (the
    frame is already cut there); raw q0.1/q0.5/q0.9, no bias, no calibration."""
    out = []
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WF_START, last, freq="MS"):
        test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
        if test.empty:
            continue
        model = fit_plant_model(frame, feats, month, plant)
        out.append(pd.concat([test, model.predict(test)], axis=1))
    return pd.concat(out)


def finish(plant: Plant, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Production post-processing: the wind recipe's 14-day bias, then the production
    calibrator through ``dense_walk_forward`` (also the aligned 99-level grid)."""
    rec = recipe(plant)
    raw = apply_bias(plant, raw, rec["bias"] if rec else None)
    out, aligned, _ = dense_walk_forward(raw, make_calibrator(CALIBRATOR[plant.tech]))
    return out, aligned


def scored(
    arms: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> dict[str, pd.DataFrame]:
    """The same (issue day, hour) rows for every arm: scored period, observed target,
    an issued interval and a full grid in every arm. Dense levels sit in columns."""
    keyed = {}
    for name, (conf, aligned) in arms.items():
        a = conf.join(aligned.add_prefix("d"))
        ok = (a["issue_date"] >= TEST_FROM) & a["y"].notna() & a["conf_lo"].notna()
        ok &= aligned.notna().all(axis=1)
        keyed[name] = a[ok].set_index(["issue_date", "hour"])
    common = keyed["P"].index
    for a in keyed.values():
        common = common.intersection(a.index)
    return {k: a.loc[common].sort_index() for k, a in keyed.items()}


def dense_of(a: pd.DataFrame) -> np.ndarray:
    return a[[f"d{lv}" for lv in DENSE_LEVELS]].to_numpy(dtype=float)


def arm_metrics(a: pd.DataFrame) -> dict:
    y = a["y"].to_numpy()
    lo, hi = a["conf_lo"].to_numpy(), a["conf_hi"].to_numpy()
    pit = pit_values(y, dense_of(a))
    return {
        "rmse": float(rmse(y, a["q0.5"].to_numpy())),
        "crps_full": float(crps_dense_per_obs(y, dense_of(a)).mean()),
        "cover": float(coverage_rate(y, lo, hi)),
        "cover_raw": float(
            coverage_rate(y, a["q0.1"].to_numpy(), a["q0.9"].to_numpy())
        ),
        "width": float(np.mean(hi - lo)),
        "reliability_10_50_90": [float(v) for v in reliability(pit, [0.1, 0.5, 0.9])],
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
    ca, cr = crps_dense_per_obs(y, dense_of(a)), crps_dense_per_obs(y, dense_of(r))
    out["crps_gain"] = float(1 - ca.mean() / cr.mean())
    cd = gain_draws(days, ca, cr, root=False, n_boot=1000)
    out["crps_ci"] = [float(v) for v in np.percentile(cd, [2.5, 97.5])]
    q = ["q0.1", "q0.5", "q0.9"]
    c3a, c3r = crps_rows(y, a[q].to_numpy()), crps_rows(y, r[q].to_numpy())
    out["crps3_gain"] = float(1 - c3a.mean() / c3r.mean())
    if with_p:
        sq_a, sq_r = (y - a["q0.5"].to_numpy()) ** 2, (y - r["q0.5"].to_numpy()) ** 2
        out["p_one_sided"] = one_sided_p(
            gain_draws(days, sq_a, sq_r, root=True, n_boot=N_P)
        )
    out["quarters"] = quarter_gains(days, y, a["q0.5"].to_numpy(), r["q0.5"].to_numpy())
    return out


def evaluate(
    settings: Settings,
    plant: Plant,
    oni: pd.Series,
    *,
    standin: bool,
    recompute: bool,
    waive_guards: bool = False,
) -> dict:
    """``waive_guards``: POST-HOC run (outside the pre-registered verdict): the two hole
    guards are reported but do not stop the study; the output goes to ``posthoc/``."""
    out_dir = OUT_DIR / ("standin" if standin else "posthoc" if waive_guards else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    nwp9 = None
    if standin:  # DRY RUN ONLY: the 0.25 deg cache posing as the 9 km one
        nwp9 = read_cache(settings, "ecmwf_ifs025", [plant.location])
        ts = pd.to_datetime(nwp9["timestamp"], utc=True)
        nwp9 = nwp9[ts >= pd.Timestamp("2025-09-30", tz="UTC")]
    window, feats, info, frame_p = load_frames(settings, plant, oni, nwp9)
    info["rows_window"] = len(window)
    info["guards_waived"] = bool(waive_guards)
    if not data_ok(info) and not waive_guards:
        return {"info": info, "decision": verdict({}, data=False)}
    placebo = shuffle_days(window, feats["ifs9"])
    window = pd.concat([window, placebo], axis=1)
    feats_plc = [*feats["P"], *placebo.columns]
    arms_raw = {}
    for name, fl in (
        ("P", feats["P"]),
        ("A", feats["A"]),
        ("B", feats["B"]),
        ("placebo", feats_plc),
    ):
        path = out_dir / f"{name}.parquet"
        if path.exists() and not recompute:
            arms_raw[name] = pd.read_parquet(path)
            continue
        t0 = time.time()
        arms_raw[name] = walk_window(plant, window, fl)
        arms_raw[name].to_parquet(path)
        logger.info("  %s walk-forward %.0fs", name, time.time() - t0)
    arms = {k: finish(plant, r) for k, r in arms_raw.items()}
    # P_longo: production as it is (training since 2024-03), informative.
    full = complete_rows(frame_p, feats["P"])
    raw_full = cached_plant_walk_forward(
        settings,
        f"ifs9km_{plant.id}_plong{'_standin' if standin else ''}",
        full,
        feats["P"],
        plant,
        recompute=recompute,
    )
    arms["P_longo"] = finish(plant, raw_full)
    rows = scored(arms)
    days = rows["P"].index.get_level_values(0)
    res: dict = {
        "info": info,
        "n_hours": int(len(rows["P"])),
        "n_days": int(days.nunique()),
        "first_day": str(days.min().date()),
        "last_day": str(days.max().date()),
        "arms": {k: arm_metrics(v) for k, v in rows.items()},
    }
    vs = {a: gain_vs(rows, a, "P", with_p=True) for a in ARMS}
    adj = holm({a: vs[a]["p_one_sided"] for a in ARMS})
    plc = gain_vs(rows, "placebo", "P")
    for a in ARMS:
        vs[a].update(
            p=vs[a]["p_one_sided"],
            p_holm=adj[a],
            cover=res["arms"][a]["cover"],
            placebo_gain=plc["gain"],
        )
    res["vs_P"] = {**vs, "placebo": plc, "P_longo": gain_vs(rows, "P_longo", "P")}
    res["A_vs_P_longo"] = gain_vs(rows, "A", "P_longo")
    res["B_vs_P_longo"] = gain_vs(rows, "B", "P_longo")
    res["B_vs_A"] = gain_vs(rows, "B", "A")
    res["decision"] = verdict({a: vs[a] for a in ARMS})
    return res


def render(res: Mapping) -> str:
    if "arms" not in res:
        return json.dumps(res, indent=1)
    lab = {
        "P": "P (GFS+IFS0,25+ICON)",
        "A": "A (9 km no lugar)",
        "B": "B (+9 km)",
        "placebo": "placebo (B embaralhado)",
        "P_longo": "P_longo (treino desde 2024-03)",
    }
    lines = [
        f"# Cacimbas, IFS 9 km: {res['n_days']} dias "
        f"({res['first_day']} a {res['last_day']}), "
        f"{res['n_hours']} horas",
        "",
        json.dumps(res["info"]),
        "",
        "| braco | RMSE q50 (MW) | ganho RMSE vs P (IC 95 %) | CRPS completo (MW) "
        "| ganho CRPS vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, m in res["arms"].items():
        g = res["vs_P"].get(arm)
        gain = crps = "—"
        if g:
            lo, hi = g["ci"]
            gain = f"{100 * g['gain']:+.2f} % ({100 * lo:+.2f}; {100 * hi:+.2f})"
            clo, chi = g["crps_ci"]
            crps = f"{100 * g['crps_gain']:+.2f} % ({100 * clo:+.2f}; {100 * chi:+.2f})"
        lines.append(
            f"| {lab[arm]} | {m['rmse']:.3f} | {gain} | {m['crps_full']:.3f} "
            f"| {crps} | "
            f"{m['cover']:.3f} ({m['cover_raw']:.3f}) | {m['width']:.1f} |"
        )
    lines += [
        "",
        "```json",
        json.dumps(
            {k: v for k, v in res.items() if k not in ("arms", "info")}, indent=1
        ),
        "```",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fetch", "evaluate"), required=True)
    parser.add_argument("--config", type=Path, default=Path("config/plants.toml"))
    parser.add_argument("--budget", type=float, default=QUOTA_BUDGET)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument(
        "--standin", action="store_true", help="dry run: IFS 0.25 as the 9 km"
    )
    parser.add_argument(
        "--waive-guards",
        action="store_true",
        help="POST-HOC: score even if a hole guard trips",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    register_model()
    settings = Settings()
    plant = {p.id: p for p in load_plants(args.config)}[PLANT_ID]
    if args.stage == "fetch":
        print(json.dumps(fetch(settings, plant, budget=args.budget), indent=1))
        return 0
    oni = fetch_oni(cache_path=ONI_CACHE)
    res = evaluate(
        settings,
        plant,
        oni,
        standin=args.standin,
        recompute=args.recompute,
        waive_guards=args.waive_guards,
    )
    out_dir = OUT_DIR / (
        "standin" if args.standin else "posthoc" if args.waive_guards else ""
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    text = render(res)
    (out_dir / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
