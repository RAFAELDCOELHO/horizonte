#!/usr/bin/env python
# ruff: noqa: E501  (markdown table rows)
"""Does GFS + ECMWF IFS + ICON (multi-NWP) beat GFS alone on the week, the morning
update and the Nordeste system? (extends ``multi_nwp.py``, which settled the D+1.)

Protocol of each target is the production one (``plants_week``, ``plants_morning``,
``operational_d1``): same dataset builder, point-in-time gate, monthly-refit LightGBM
quantile model with the D+1 hyper-parameters, production conformal calibrator, scored
on issue days >= 2025-01-01. The ONLY thing that changes between the two variants is
the NWP feature set; nothing is tuned on the test period. Both variants are trained
and scored on the SAME rows (those where every NWP the multi variant uses is present),
so every comparison is paired.

DECLARED BEFORE LOOKING AT ANY ACCURACY RESULT OF THESE TARGETS (2026-10-14)
---------------------------------------------------------------------------
The 2025-01..2026-10 test period has been looked at many times by other studies, so
the decision rule below is fixed here and is applied mechanically.

Variants. ``gfs`` = the target's current production features. ``multi`` = GFS plus
every extra NWP model *eligible* for that unit (no other multi variant is a candidate;
no choice among variants is made on the test period). Eligibility is about the archive,
not accuracy: a model is used at a unit iff (i) the ``_previous_dayN`` versions the
unit uses (``k, k+1`` for week lead ``k``; ``1, 2`` for the morning and the NE
system) map to the run ``floor_6h(V) - N days`` -- measured against the Single Runs
API, see ``docs/results/multi_nwp_extend.md`` (``MAPPED_UP_TO``) -- and (ii) both
versions are non-null in >= 99 % of the hours since 2024-03-01. Models that fail are
left out of that unit (week: the leads where nothing is eligible are not tested).

Unit. week: plant x lead k in 2..6 (lead 1 is the official D+1, already multi-NWP);
morning: plant x horizon (today, tomorrow); ne: tech (sol, eol).

Gain. ``block_bootstrap_skill(y, q50_multi, q50_gfs, blocks)`` = 1 - RMSE(multi) /
RMSE(gfs) with a 95 % CI (1000 draws, seed 0) resampling whole blocks of days. week:
the error is the DAILY energy (sum of the 24 hourly q50 on complete days, MWh) and the
block is the calendar week of the target day (daily wind energy is autocorrelated, so
7-day blocks are the primary, more conservative CI; the day-block CI is also reported);
morning and ne: the hourly error, one block per issue day.

Coverage. week: share of test days inside the daily 10/90 residual band
(``plants_week.band_coverage``); morning and ne: share of test hours inside the
conformal-calibrated 80 % interval (``mondrian_median_aci``; solar: daytime hours).

Decision (per unit). PROMOTE ``multi`` iff the CI of the gain is entirely > 0 AND the
coverage of ``multi`` is in [0.75, 0.85]. Otherwise ``gfs`` stays. Pinball loss, the
hourly RMSE (week), the 2025 / 2026 split and the persistence / climatology skill are
reported as information only. Units are decided separately and all are reported (ten
week units + four morning + two NE: no multiplicity correction, so a lone
borderline pass among many is weak evidence; the two plants share one wind complex).
For the week the "useful" rule per lead and the maintenance block are recomputed
afterwards by ``plants_week --stage evaluate`` with the winning models.

    PYTHONPATH=src:scripts python scripts/experiments/multi_nwp_extend.py \
        [--target week|morning|ne|all] [--recompute] [--write-decision]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from operational_d1 import (
    CALIBRATOR,
    NWP_TRAIN_START,
    NWP_VARIANTS_JSON,
    ONI_CACHE,
    TEST_START,
    build_frames,
    cached_walk_forward,
    drop_nwp_gaps,
    make_calibrator,
)
from plants_d1 import EXTRA_NWP_MODELS
from plants_morning import HORIZONS, morning_frame
from plants_week import (
    ISSUE_LEADS,
    band_coverage,
    daily_table,
    lead_metrics,
    week_frame,
)

from data.config import Settings
from data.locations import NE_LOCATIONS
from data.merge import TECH_SITES
from data.operational import nwp_feature_names
from data.plants import PLANT_CACHE_DIR, Plant, load_plant_series, load_plants
from data.sources.enso import fetch_oni
from data.sources.open_meteo import NWP_MODEL, nwp_column
from evaluation.metrics import rmse
from evaluation.probabilistic import coverage_rate
from models.d1 import (
    QUANTILES,
    ClimatologyD1,
    block_bootstrap_skill,
    conformalize,
)

logger = logging.getLogger("multi_nwp_extend")

COVER_RANGE = (0.75, 0.85)
MIN_NON_NULL = 0.99
# Highest ``_previous_dayN`` that was measured to be the run floor_6h(V) - N days for
# every run cycle (Single Runs API, 2026-10-14; docs/results/multi_nwp_extend.md
# section 1). The 06z/18z runs are short (ICON 120 h, IFS 144 h): past that horizon
# the previous-runs archive still has a value (from another run) but the Single Runs
# API has none, so the live issue could not reproduce the training feature.
MAPPED_UP_TO = {"ecmwf_ifs025": 5, "icon_global": 4}
REPORT = Path("data/processed/multi_nwp_extend_report.md")
RESULTS = "data/processed/multi_nwp_extend_results_{}.json"  # one file per target
CRITERION = (
    "promote multi iff the 95 % block-bootstrap CI of 1 - RMSE(multi)/RMSE(gfs) is "
    "entirely > 0 and the 80 % coverage of multi is in [0.75, 0.85]"
)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def read_cache(
    settings: Settings, model: str, locations: list, *, week: bool = False
) -> pd.DataFrame:
    """The NWP caches as they are (no refetch: the production loaders re-download the
    current year on every call, which the free API tier rate-limits)."""
    root = settings.raw_dir / "open_meteo" / (f"{model}_week" if week else model)
    parts = [
        pd.read_parquet(path)
        for loc in locations
        for path in sorted((root / loc.location_id).glob("*.parquet"))
    ]
    if not parts:
        raise FileNotFoundError(f"no cache under {root}: run the nwp stage first")
    return pd.concat(parts, ignore_index=True)


def non_null_share(frame: pd.DataFrame, versions: tuple[int, ...]) -> float:
    """Share of non-null values of the unit's versions since NWP_TRAIN_START."""
    ts = pd.to_datetime(frame["timestamp"], utc=True)
    keep = (ts >= NWP_TRAIN_START.tz_localize("America/Fortaleza")).to_numpy()
    cols = [nwp_column(v, n) for v in ("wind_speed_100m", "shortwave_radiation")
            for n in versions]  # fmt: skip
    # The archive's own end (the days not yet published) is not a gap.
    sub = frame.loc[keep, cols]
    last = sub.notna().any(axis=1)[::-1].idxmax()
    return float(sub.loc[:last].notna().to_numpy().mean())


def eligible(
    extra: Mapping[str, pd.DataFrame], plant_id: str, versions: tuple[int, ...]
) -> tuple[str, ...]:
    """Declared rule: mapping measured up to the versions used and >= 99 % non-null."""
    out = []
    for model in EXTRA_NWP_MODELS:
        frame = extra[model]
        frame = frame[frame["location_id"] == plant_id]
        if MAPPED_UP_TO.get(model, 0) >= max(versions) and (
            non_null_share(frame, versions) >= MIN_NON_NULL
        ):
            out.append(model)
    return tuple(out)


def gfs_features(feats: list[str], sites: tuple[str, ...]) -> list[str]:
    keep = {n for s in sites for n in nwp_feature_names(s, NWP_MODEL)}
    return [f for f in feats if not f.startswith("nwp_") or f in keep]


def pinball(y: np.ndarray, q: np.ndarray) -> float:
    taus = np.asarray(QUANTILES)
    diff = y[:, None] - q
    return float(np.where(diff >= 0, diff * taus, -diff * (1 - taus)).mean())


def gain(
    y: np.ndarray, multi: np.ndarray, base: np.ndarray, blocks: np.ndarray
) -> dict:
    point, lo, hi = block_bootstrap_skill(y, multi, base, blocks)
    return {
        "gain": float(point),
        "ci": [float(lo), float(hi)],
        "rmse_gfs": float(rmse(y, base)),
        "rmse_multi": float(rmse(y, multi)),
    }


def decide(g: dict, cover: float) -> dict:
    ok_gain, ok_cover = g["ci"][0] > 0, COVER_RANGE[0] <= cover <= COVER_RANGE[1]
    return {"gain_ci_gt0": bool(ok_gain), "cover_in_range": bool(ok_cover),
            "promote": bool(ok_gain and ok_cover)}  # fmt: skip


def walk(
    settings: Settings,
    name: str,
    frame: pd.DataFrame,
    feats: list[str],
    recompute: bool,
) -> pd.DataFrame:
    start = time.time()
    raw = cached_walk_forward(
        settings, name, frame, feats, NWP_TRAIN_START, recompute=recompute
    )
    logger.info("  %s walk-forward %.0fs", name, time.time() - start)
    return raw


def walk_pair(
    settings: Settings,
    tag: str,
    frame: pd.DataFrame,
    feats: list[str],
    sites: tuple[str, ...],
    recompute: bool,
) -> dict[str, pd.DataFrame]:
    """The paired walk-forwards of one unit: GFS-only and multi-NWP, same rows."""
    return {
        "gfs": walk(settings, f"mnx_{tag}_gfs", frame, gfs_features(feats, sites), recompute),
        "multi": walk(settings, f"mnx_{tag}_multi", frame, feats, recompute),
    }  # fmt: skip


# --------------------------------------------------------------------------- #
# week
# --------------------------------------------------------------------------- #


def week_unit(
    settings: Settings,
    plant: Plant,
    gen: pd.Series,
    nwp: pd.DataFrame,
    extra: Mapping[str, pd.DataFrame],
    oni: pd.Series,
    lead: int,
    recompute: bool,
) -> dict:
    models = eligible(extra, plant.id, (lead, lead + 1))
    if not models:
        return {"eligible": [], "note": "no extra NWP is eligible at this lead"}
    frame, feats, dropped = week_frame(
        plant, gen, nwp, oni, lead, {m: extra[m] for m in models}
    )
    raw = walk_pair(
        settings, f"{plant.id}_week_d{lead}", frame, feats, (plant.id,), recompute
    )
    tz = frame["target_time"].dt.tz
    clim = ClimatologyD1().fit(
        frame[frame["target_time"] < pd.Timestamp(TEST_START).tz_localize(tz)]
    )
    daily = {k: daily_table(r, clim.predict(r)) for k, r in raw.items()}
    days = daily["gfs"].index.intersection(daily["multi"].index)
    days = days[days >= TEST_START]
    g, m = daily["gfs"].loc[days], daily["multi"].loc[days]
    ok = g["clim"].notna() & m["clim"].notna()
    g, m = g[ok], m[ok]
    y = g["y"].to_numpy()
    target = pd.DatetimeIndex(g["target_date"])
    weeks = target.to_period("W").astype(str).to_numpy()
    primary = gain(y, m["q50"].to_numpy(), g["q50"].to_numpy(), weeks)
    by_day = gain(y, m["q50"].to_numpy(), g["q50"].to_numpy(), target.to_numpy())
    # the band of a month uses the residual history before it: the full tables
    cover = {k: float(band_coverage(daily[k], TEST_START)) for k in daily}
    metrics = {k: lead_metrics(daily[k]) for k in daily}
    hourly = {}
    for k in raw:
        r = raw[k]
        hourly[k] = r[(r["issue_date"] >= TEST_START) & r["y"].notna()].set_index(
            ["issue_date", "hour"]
        )
    idx = hourly["gfs"].index.intersection(hourly["multi"].index)
    hg, hm = hourly["gfs"].loc[idx], hourly["multi"].loc[idx]
    yh = hg["y"].to_numpy()
    year = np.asarray(pd.DatetimeIndex(g.index).year)
    return {
        "eligible": list(models),
        "n_days": int(len(g)),
        "rows_dropped": dropped,
        "daily_energy_gain_weekblocks": primary,
        "daily_energy_gain_dayblocks": by_day,
        "cover": cover,
        "decision": decide(primary, cover["multi"]),
        "hourly_gain_mw": gain(
            yh,
            hm["q0.5"].to_numpy(),
            hg["q0.5"].to_numpy(),
            idx.get_level_values(0).to_numpy(),
        ),
        "pinball_mw": {
            "gfs": pinball(yh, hg[["q0.1", "q0.5", "q0.9"]].to_numpy()),
            "multi": pinball(yh, hm[["q0.1", "q0.5", "q0.9"]].to_numpy()),
        },
        "gain_by_year_mwh": {
            str(yr): float(
                rmse(y[year == yr], g["q50"].to_numpy()[year == yr])
                - rmse(y[year == yr], m["q50"].to_numpy()[year == yr])
            )
            for yr in (2025, 2026)
        },
        "skill_clim": {k: metrics[k][0]["skill_clim"] for k in metrics},
        "skill_clim_ci": {k: metrics[k][0]["skill_clim_ci"] for k in metrics},
        "useful": {k: metrics[k][0]["useful"] for k in metrics},
        "mean_day_mwh": float(y.mean()),
    }


def run_week(settings, plants, oni, recompute) -> dict:
    locs = [p.location for p in plants]
    nwp = read_cache(settings, NWP_MODEL, locs, week=True)
    extra = {m: read_cache(settings, m, locs, week=True) for m in EXTRA_NWP_MODELS}
    out: dict = {}
    for plant in plants:
        gen = load_plant_series(plant, PLANT_CACHE_DIR)
        out[plant.id] = {}
        for lead in ISSUE_LEADS:
            logger.info("week %s D+%d", plant.id, lead)
            out[plant.id][str(lead)] = week_unit(
                settings, plant, gen, nwp, extra, oni, lead, recompute
            )
    return out


# --------------------------------------------------------------------------- #
# morning
# --------------------------------------------------------------------------- #


def hourly_unit(
    raw: Mapping[str, pd.DataFrame],
    tech: str,
    *,
    daytime_only: bool,
) -> dict:
    """Paired hourly comparison of two walk-forwards: gain, coverage, pinball."""
    cal = {
        k: conformalize(r, make_calibrator(CALIBRATOR[tech])) for k, r in raw.items()
    }
    rows = {}
    for k, c in cal.items():
        c = c[(c["issue_date"] >= TEST_START) & c["y"].notna()]
        rows[k] = c.set_index(["issue_date", "hour"])
    idx = rows["gfs"].index.intersection(rows["multi"].index)
    a, b = rows["gfs"].loc[idx], rows["multi"].loc[idx]
    y = a["y"].to_numpy()
    days = idx.get_level_values(0).to_numpy()
    mask = (a["clearsky_ghi"] > 0).to_numpy() if daytime_only else np.ones(len(a), bool)
    primary = gain(y, b["q0.5"].to_numpy(), a["q0.5"].to_numpy(), days)
    cover = {
        k: float(
            coverage_rate(
                y[mask], v["conf_lo"].to_numpy()[mask], v["conf_hi"].to_numpy()[mask]
            )
        )
        for k, v in (("gfs", a), ("multi", b))
    }
    year = np.asarray(pd.DatetimeIndex(idx.get_level_values(0)).year)
    return {
        "n_days": int(pd.Index(days).nunique()),
        "n_hours": int(len(y)),
        "gain": primary,
        "cover": cover,
        "decision": decide(primary, cover["multi"]),
        "pinball": {
            k: pinball(y, v[["q0.1", "q0.5", "q0.9"]].to_numpy())
            for k, v in (("gfs", a), ("multi", b))
        },
        "gain_by_year": {
            str(yr): float(
                rmse(y[year == yr], a["q0.5"].to_numpy()[year == yr])
                - rmse(y[year == yr], b["q0.5"].to_numpy()[year == yr])
            )
            for yr in (2025, 2026)
        },
        "skill_persist": {
            k: float(
                1
                - rmse(y, v["q0.5"].to_numpy()) / rmse(y, v["same_hour_d1"].to_numpy())
            )
            for k, v in (("gfs", a), ("multi", b))
        },
    }


def run_morning(settings, plants, oni, recompute) -> dict:
    locs = [p.location for p in plants]
    nwp = read_cache(settings, NWP_MODEL, locs)
    extra = {m: read_cache(settings, m, locs) for m in EXTRA_NWP_MODELS}
    out: dict = {}
    for plant in plants:
        gen = load_plant_series(plant, PLANT_CACHE_DIR)
        models = eligible(extra, plant.id, (1, 2))
        out[plant.id] = {}
        for horizon in HORIZONS:
            logger.info("morning %s %s", plant.id, horizon)
            if not models:
                out[plant.id][horizon] = {"eligible": []}
                continue
            frame, feats, dropped = morning_frame(
                plant, gen, nwp, oni, horizon, extra_nwp={m: extra[m] for m in models}
            )
            raw = walk_pair(
                settings,
                f"{plant.id}_morning_{horizon}",
                frame,
                feats,
                (plant.id,),
                recompute,
            )
            unit = hourly_unit(raw, plant.tech, daytime_only=False)
            out[plant.id][horizon] = {
                "eligible": list(models),
                "rows_dropped": dropped,
                **unit,
            }
    return out


# --------------------------------------------------------------------------- #
# ne
# --------------------------------------------------------------------------- #


def run_ne(settings, oni, recompute) -> dict:
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_NWP_MODELS}
    out: dict = {}
    for tech in ("sol", "eol"):
        sites = TECH_SITES[tech]
        models = tuple(
            m
            for m in EXTRA_NWP_MODELS
            if all(
                non_null_share(extra[m][extra[m]["location_id"] == s], (1, 2))
                >= MIN_NON_NULL
                for s in sites
            )
        )
        if not models:
            out[tech] = {"eligible": []}
            continue
        logger.info("ne %s", tech)
        frame, _, feats = build_frames(
            settings, tech, nwp, extra_nwp={m: extra[m] for m in models}
        )
        frame, dropped = drop_nwp_gaps(frame, feats, label=f"ne_{tech}")
        raw = walk_pair(settings, f"ne_{tech}", frame, feats, sites, recompute)
        unit = hourly_unit(raw, tech, daytime_only=tech == "sol")
        out[tech] = {"eligible": list(models), "rows_dropped": dropped, **unit}
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _ci(x: list[float], d: int = 3, pct: bool = True) -> str:
    f = (lambda v: f"{100 * v:+.1f}") if pct else (lambda v: f"{v:+.{d}f}")
    return f"{f(x[0])}, {f(x[1])}"


def render(results: dict) -> str:
    lines = ["# Multi-NWP: semana, manhã e sistema NE (experimento)", "",
             f"Critério declarado antes: {CRITERION}.", ""]  # fmt: skip
    if "week" in results:
        lines += [
            "## Semana (energia diária, MWh; blocos = semana-calendário do dia-alvo)",
            "",
            "| usina | lead | NWP extra | dias | RMSE gfs / multi (MWh) | ganho % (IC 95 % sem.) | "
            "IC por dia | ganho horário % (IC) | cobertura gfs / multi | "
            "ganho 2025 / 2026 (MWh) | pinball gfs / multi (MW) | veredito |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for pid, per in results["week"].items():
            for lead, u in per.items():
                if not u.get("eligible"):
                    lines.append(
                        f"| {pid} | D+{lead} | — | — | — | — | — | — | — | — | — | GFS (sem NWP elegível) |"
                    )
                    continue
                g, d, h = (
                    u["daily_energy_gain_weekblocks"],
                    u["daily_energy_gain_dayblocks"],
                    u["hourly_gain_mw"],
                )
                lines.append(
                    f"| {pid} | D+{lead} | {'+'.join(u['eligible'])} | {u['n_days']} | "
                    f"{g['rmse_gfs']:.1f} / {g['rmse_multi']:.1f} | "
                    f"{100 * g['gain']:+.2f} ({_ci(g['ci'])}) | ({_ci(d['ci'])}) | "
                    f"{100 * h['gain']:+.2f} ({_ci(h['ci'])}) | "
                    f"{u['cover']['gfs']:.3f} / {u['cover']['multi']:.3f} | "
                    f"{u['gain_by_year_mwh']['2025']:+.1f} / {u['gain_by_year_mwh']['2026']:+.1f} | "
                    f"{u['pinball_mw']['gfs']:.3f} / {u['pinball_mw']['multi']:.3f} | "
                    f"{'**multi**' if u['decision']['promote'] else 'GFS'} |"
                )
        lines.append("")
    for key, title, unit in (
        ("morning", "Manhã (RMSE horário, MW; blocos = dia de emissão)", "horizonte"),
        ("ne", "Sistema Nordeste (RMSE horário, MW; blocos = dia de emissão)", "tech"),
    ):
        if key not in results:
            continue
        lines += [
            f"## {title}",
            "",
            f"| alvo | {unit} | NWP extra | dias | horas | RMSE gfs / multi (MW) | "
            "ganho % (IC 95 %) | cobertura gfs / multi | ganho 2025 / 2026 (MW) | "
            "pinball gfs / multi | skill vs persist. gfs / multi | veredito |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        rows = (
            [(pid, h, u) for pid, per in results[key].items() for h, u in per.items()]
            if key == "morning"
            else [("ne", t, u) for t, u in results[key].items()]
        )
        for pid, h, u in rows:
            if not u.get("eligible"):
                lines.append(
                    f"| {pid} | {h} | — | — | — | — | — | — | — | — | — | GFS (sem NWP elegível) |"
                )
                continue
            g = u["gain"]
            lines.append(
                f"| {pid} | {h} | {'+'.join(u['eligible'])} | {u['n_days']} | {u['n_hours']} | "
                f"{g['rmse_gfs']:.3f} / {g['rmse_multi']:.3f} | "
                f"{100 * g['gain']:+.2f} ({_ci(g['ci'])}) | "
                f"{u['cover']['gfs']:.3f} / {u['cover']['multi']:.3f} | "
                f"{u['gain_by_year']['2025']:+.3f} / {u['gain_by_year']['2026']:+.3f} | "
                f"{u['pinball']['gfs']:.4f} / {u['pinball']['multi']:.4f} | "
                f"{u['skill_persist']['gfs']:.3f} / {u['skill_persist']['multi']:.3f} | "
                f"{'**multi**' if u['decision']['promote'] else 'GFS'} |"
            )
        lines.append("")
    return "\n".join(lines)


def decision_payload(results: dict) -> dict:
    """``nwp_variants.json``: the extra NWPs of every decided unit (``[]`` = GFS)."""
    out: dict = {"criterion": CRITERION, "decided": str(pd.Timestamp.now().date())}

    def models(u: dict) -> list[str]:
        return u.get("eligible", []) if u.get("decision", {}).get("promote") else []

    if "week" in results:
        out["week"] = {
            pid: {lead: models(u) for lead, u in per.items()}
            for pid, per in results["week"].items()
        }
    if "morning" in results:
        out["morning"] = {
            pid: {h: models(u) for h, u in per.items()}
            for pid, per in results["morning"].items()
        }
    if "ne" in results:
        out["ne"] = {t: models(u) for t, u in results["ne"].items()}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/plants.toml"))
    parser.add_argument(
        "--target", choices=("week", "morning", "ne", "all"), default="all"
    )
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--write-decision", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    plants = load_plants(args.config)
    oni = fetch_oni(cache_path=ONI_CACHE)
    todo = ("week", "morning", "ne") if args.target == "all" else (args.target,)
    for target in todo:
        start = time.time()
        if target == "week":
            out = run_week(settings, plants, oni, args.recompute)
        elif target == "morning":
            out = run_morning(settings, plants, oni, args.recompute)
        else:
            out = run_ne(settings, oni, args.recompute)
        logger.info("%s done in %.0fs", target, time.time() - start)
        Path(RESULTS.format(target)).write_text(json.dumps(out, indent=1))
    results = {
        t: json.loads(Path(RESULTS.format(t)).read_text())
        for t in ("week", "morning", "ne")
        if Path(RESULTS.format(t)).exists()
    }
    text = render(results)
    REPORT.write_text(text)
    print(text)
    if args.write_decision:
        NWP_VARIANTS_JSON.write_text(
            json.dumps(decision_payload(results), indent=1) + "\n"
        )
        logger.info("wrote %s", NWP_VARIANTS_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
