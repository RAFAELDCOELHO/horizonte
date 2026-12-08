#!/usr/bin/env python
"""Does the plants' wind ensemble also improve the NE aggregate wind D+1? (H56)

The plants run ``0.2 x LightGBM + 0.8 x mean(Analog Ensemble, N-HiTS, TFT)``, every
member with its own 14-day recent-bias correction (``models.d1_ensemble``,
``plants_d1``). The NE aggregate (``operational_d1``, series ``eol``) runs the LightGBM
alone. This applies the plants' recipe to the NE series, with no re-tuning, and scores
it against production.

The hypothesis, arms, windows, metrics and the decision rule were frozen BEFORE any
accuracy number of this study existed: ``docs/results/ne_wind_ensemble.md``, section
"Pre-registro" (H56). This script only applies them. The result is development
evidence (2025-01..2026-10-12 was seen by many studies); promotion needs the
prospective shadow (>= 90 days).

Reused as it is: ``operational_d1.build_frames`` / ``drop_nwp_gaps`` (point-in-time
gate), the production walk-forward cache (``eol_b_mnwp``, arm P),
``plants_d1.ensemble_walk_forward`` / ``apply_bias`` / ``mix_with_members`` (the
members are fitted by ``models.d1_ensemble.fit_predict_month``, the function the
monthly refit and the daily issue of the plants use), the production calibrator through
``evaluation.probabilistic.dense_walk_forward`` and the 7-day block bootstrap of
``ne_nwp_points``. New here: the pseudo-site the members read, the arms, the verdict.

    PYTHONPATH=src:scripts python scripts/experiments/ne_wind_ensemble.py [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from aifs_d1 import holm
from multi_nwp_extend import read_cache
from ne_nwp_points import EXTRA_MODELS, arm_metrics, finish, gain_vs, scored
from operational_d1 import (
    NWP_TRAIN_START,
    _multi_frames,
    cached_walk_forward,
    load_generation,
    nwp_extra_models,
)
from plants_d1 import apply_bias, ensemble_walk_forward, mix_with_members

from data.config import Settings
from data.locations import NE_LOCATIONS
from data.merge import TECH_SITES
from data.sources.open_meteo import NWP_MODEL
from evaluation.metrics import rmse
from models import d1_ensemble as de
from models.d1 import WIND_BIAS

logger = logging.getLogger("ne_wind_ensemble")

PID = "ne_eol"  # the pseudo-site the members read: columns ``<variable>_ne_eol``
SIGA = Path("data/operational/aneel_siga_ne.parquet")
OUT_DIR = Path("data/processed/ne_wind_ensemble")
RESULTS = OUT_DIR / "results.json"
REPORT = OUT_DIR / "report.md"

# Pre-registered (docs/results/ne_wind_ensemble.md). Do not change after a result.
GAIN_MIN = 0.015  # RMSE of the q50, E against P
ALPHA_ONE_SIDED = 0.025  # == a two-sided 95 % interval excluding 0
COVER_RANGE = (0.77, 0.83)  # 0.80 +- 0.03
BIAS = dict(WIND_BIAS)  # the plants' recipe (14 days, beta 0.5, per hour)
ARMS = ("P", "B", "E")  # production, production + bias, the ensemble
HOLM_FAMILY = ("E_vs_P", "E_vs_B")  # m = 2


def siga_capacity(path: Path = SIGA) -> float:
    """NE wind capacity (MW) of the last day of the ANEEL SIGA snapshot: the upper clip
    of the corrections and of the members (slack: the observed peak is ~23 GW)."""
    return float(pd.read_parquet(path)["EOL"].iloc[-1])


def site_mean_columns(
    frame: pd.DataFrame, sites: Sequence[str], pid: str = PID
) -> pd.DataFrame:
    """The columns the members read for ``pid``, as the plain mean of the same column
    over ``sites``. One missing site makes the mean NaN (nothing is filled in)."""
    suffix = f"_{pid}"
    out = {}
    for name in de.nn_cov_cols(pid):
        if not name.endswith(suffix):
            continue  # calendar columns are already per row
        base = name[: -len(suffix)]
        out[name] = frame[[f"{base}_{s}" for s in sites]].mean(axis=1, skipna=False)
    return pd.DataFrame(out, index=frame.index)


def plant_like(capacity: float, pid: str = PID) -> SimpleNamespace:
    """What ``plants_d1`` reads of a ``Plant`` (``id``, ``tech``, ``capacity_mw``)."""
    return SimpleNamespace(id=pid, tech="eol", capacity_mw=capacity)


def build_inputs(
    settings: Settings,
) -> tuple[pd.DataFrame, list[str], pd.Series]:
    """``(frame, production features, generation)`` of the NE wind with the pseudo-site
    columns added. Frame and features are the production multi-NWP ones."""
    gen = load_generation(settings, "eol")
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_MODELS}
    models = nwp_extra_models("ne", "eol")
    if set(models) != set(EXTRA_MODELS):
        raise RuntimeError(f"NE wind production NWPs changed: {models}")
    frame, feats = _multi_frames(settings, "eol", nwp, extra, models, gen=gen)
    sites = list(TECH_SITES["eol"])
    return frame.join(site_mean_columns(frame, sites)), feats, gen


def mix_arms(
    plant: SimpleNamespace,
    prod_raw: pd.DataFrame,
    members: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Raw (pre-calibrator) frames of the arms. P: production. B: production with the
    plants' bias correction. E: the plants' mixture over B and the members, each member
    with its own correction (``plants_d1.mix_with_members``, rows without a member keep
    B). E2 (descriptive): the same without the TFT."""
    base = apply_bias(plant, prod_raw, BIAS)
    mixed = {"P": prod_raw, "B": base}
    for name, used in (("E", de.MEMBERS), ("E2", ("ae", "nhits"))):
        mixed[name] = mix_with_members(
            plant, base, {n: members[n] for n in used}, BIAS, None, write_history=False
        )
    return mixed


def member_rmse(
    plant: SimpleNamespace,
    base: pd.DataFrame,
    members: Mapping[str, pd.DataFrame],
    rows: pd.MultiIndex,
) -> dict[str, float]:
    """RMSE (MW) of each bias-corrected member's q50 on the scored (day, hour) rows;
    rows the member cannot serve are left out of both numbers (descriptive)."""
    meta = base[["issue_date", "hour", "target_time", "y"]]
    out = {}
    for name, raw in members.items():
        full = apply_bias(
            plant, pd.concat([meta, raw.reindex(base.index)], axis=1), BIAS
        )
        full = full.set_index(["issue_date", "hour"]).reindex(rows)
        ok = full["q0.5"].notna()
        out[name] = float(rmse(full.loc[ok, "y"], full.loc[ok, "q0.5"]))
        out[f"{name}_n"] = int(ok.sum())
    return out


def verdict(res: Mapping) -> dict:
    """The pre-registered rule, applied mechanically."""
    ep, eb = res["vs"]["E_vs_P"], res["vs"]["E_vs_B"]
    p_holm = holm({k: res["vs"][k]["p_one_sided"] for k in HOLM_FAMILY})
    cover = res["arms"]["E"]["cover"]
    checks = {
        "gain_vs_P_ge_1_5pct": bool(ep["gain"] >= GAIN_MIN),
        "vs_P_ci_excludes_0_and_p_holm": bool(
            ep["ci"][0] > 0 and p_holm["E_vs_P"] <= ALPHA_ONE_SIDED
        ),
        "vs_B_ci_excludes_0_and_p_holm": bool(
            eb["ci"][0] > 0 and p_holm["E_vs_B"] <= ALPHA_ONE_SIDED
        ),
        "crps_full_not_worse_than_P": bool(ep["crps_gain"] >= 0),
        "coverage_in_range": bool(COVER_RANGE[0] <= cover <= COVER_RANGE[1]),
        "gain_vs_P_positive_each_year": bool(
            len(ep["halves"]) == 2 and all(h[0] > 0 for h in ep["halves"].values())
        ),
    }
    if all(checks.values()):
        label = "candidato a sombra prospectiva"
    elif ep["ci"][1] < GAIN_MIN:
        label = "rejeitado"
    else:
        label = "inconclusivo"
    return {"verdict": label, "checks": checks, "p_holm": p_holm}


def run_members(
    settings: Settings,
    plant: SimpleNamespace,
    frame: pd.DataFrame,
    feats: list[str],
    gen: pd.Series,
    *,
    workers: int,
    recompute: bool,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """The members' walk-forward (cached per month) with wall and CPU cost."""
    t0, c0 = time.perf_counter(), resource.getrusage(resource.RUSAGE_CHILDREN)
    members = ensemble_walk_forward(
        settings, plant, frame, feats, gen, workers=workers, recompute=recompute
    )
    c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cost = {
        "wall_s": time.perf_counter() - t0,
        "children_cpu_s": (c1.ru_utime + c1.ru_stime) - (c0.ru_utime + c0.ru_stime),
        "workers": workers,
    }
    return members, cost


def evaluate(settings: Settings, *, workers: int, recompute: bool) -> dict:
    cap = siga_capacity()
    plant = plant_like(cap)
    frame, feats, gen = build_inputs(settings)
    prod_raw = cached_walk_forward(
        settings, "eol_b_mnwp", frame, feats, NWP_TRAIN_START, recompute=False
    )
    members, cost = run_members(
        settings, plant, frame, feats, gen, workers=workers, recompute=recompute
    )
    raws = mix_arms(plant, prod_raw, members)
    rows = scored({k: finish(raws[k]) for k in ("P", "B", "E", "E2")})
    days = rows["P"].index.get_level_values(0)
    served = members["ae"].reindex(prod_raw.index)["q0.5"].notna()
    res = {
        "capacity_mw": cap,
        "n_hours": int(len(rows["P"])),
        "n_days": int(days.nunique()),
        "first_day": str(days.min().date()),
        "last_day": str(days.max().date()),
        "n_features_production": len(feats),
        "member_served_share": float(
            served.loc[prod_raw["issue_date"] >= "2025-01-01"].mean()
        ),
        "cost": cost,
        "arms": {k: arm_metrics(v) for k, v in rows.items()},
        "vs": {
            "E_vs_P": gain_vs(rows, "E", "P", with_p=True),
            "E_vs_B": gain_vs(rows, "E", "B", with_p=True),
            "B_vs_P": gain_vs(rows, "B", "P"),
            "E2_vs_P": gain_vs(rows, "E2", "P"),
            "E2_vs_B": gain_vs(rows, "E2", "B"),
        },
        "members_rmse": member_rmse(plant, prod_raw, members, rows["P"].index),
    }
    res["decision"] = verdict(res)
    return res


def render(res: Mapping) -> str:
    labels = {
        "P": "P, produção (LightGBM, GFS+IFS+ICON)",
        "B": "B, P com correção de viés (14 d, beta 0,5)",
        "E": "E, 0,2 B + 0,8 média(AE, N-HiTS, TFT)",
        "E2": "E2, 0,2 B + 0,8 média(AE, N-HiTS) (descritivo)",
    }
    refs = {"P": None, "B": "B_vs_P", "E": "E_vs_P", "E2": "E2_vs_P"}
    lines = [
        "# NE eólica: conjunto das usinas (experimento H56)",
        "",
        f"{res['n_days']} dias ({res['first_day']} a {res['last_day']}), "
        f"{res['n_hours']} horas; capacidade (teto) {res['capacity_mw']:.1f} MW.",
        "",
        "| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS completo (MW) | "
        "ganho CRPS completo vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, m in res["arms"].items():
        g = res["vs"].get(refs[arm] or "")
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
            f"| {labels[arm]} | {m['rmse']:.3f} | {gain} | {m['crps_full']:.3f} | "
            f"{crps} | {m['cover']:.3f} ({m['cover_raw']:.3f}) | {m['width']:.1f} |"
        )
    lines += [
        "",
        "| comparação | ganho de RMSE (IC 95 %) | p unilateral | CRPS completo "
        "| por ano |",
        "|---|---|---|---|---|",
    ]
    for key in ("E_vs_P", "E_vs_B", "B_vs_P", "E2_vs_P", "E2_vs_B"):
        g = res["vs"][key]
        halves = "; ".join(
            f"{k}: {100 * h[0]:+.2f} % ({100 * h[1]:+.2f}, {100 * h[2]:+.2f})"
            for k, h in g["halves"].items()
        )
        p = f"{g['p_one_sided']:.4f}" if "p_one_sided" in g else "—"
        lines.append(
            f"| {key} | {100 * g['gain']:+.2f} % ({100 * g['ci'][0]:+.2f}, "
            f"{100 * g['ci'][1]:+.2f}) | {p} | {100 * g['crps_gain']:+.2f} % "
            f"({100 * g['crps_ci'][0]:+.2f}, {100 * g['crps_ci'][1]:+.2f}) | {halves} |"
        )
    c = res["cost"]
    lines += [
        "",
        f"Custo dos membros: {c['wall_s'] / 60:.1f} min de relógio com {c['workers']} "
        f"processos, {c['children_cpu_s'] / 60:.1f} min de CPU somados (zero se os "
        f"meses vieram do cache). Linhas atendidas por membros (2025+): "
        f"{100 * res['member_served_share']:.1f} %.",
        "",
        "RMSE dos membros com viés (MW): "
        + ", ".join(
            f"{n} {res['members_rmse'][n]:.1f} (n {res['members_rmse'][n + '_n']})"
            for n in de.MEMBERS
        ),
        "",
        "## Veredito",
        "",
        "```json",
        json.dumps(res["decision"], indent=1),
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    res = evaluate(Settings(), workers=args.workers, recompute=args.recompute)
    text = render(res)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    RESULTS.write_text(json.dumps(res, indent=1))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
