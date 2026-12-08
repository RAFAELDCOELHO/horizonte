#!/usr/bin/env python
"""H85a: disagreement between NWP models and between runs as uncertainty features.

Pre-registered in ``docs/results/nwp_disagreement.md`` (section "Pré-registro", commit
de7bd34, before any code). Development data only: the gate G85 decides whether the
columns become a candidate shadow, never a promotion.

* ``--stage describe``: arms P (production, recomputed and checked bit for bit against the
  production caches), M (model disagreement), R (run revision), X = M + R (primary) and Xp
  (X with every column permuted between issue days within the calendar month) on the issue
  days 2025-01-01..2026-10-12, gate G85 and the descriptives, written to the
  "## Resultado" section of the doc.

    PYTHONPATH=src:scripts python scripts/experiments/nwp_disagreement.py --stage describe

Only local caches. The columns use values the production frame already holds (M) or the
cached ``previous_day1`` / ``previous_day2`` of the hours whose scheduled run is version 1
(R); nothing is fetched.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from algo_gate import (
    CELLS,
    CONTROL,
    CONTROL_MIN,
    COVER,
    GAIN_MIN,
    LABEL,
    block_skill_ci,
    jsonable,
    num,
    pct,
    pt,
    write_result,
    yes,
)
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward
from pit_recal import compare, describe_arm, scored_rows
from sol_twostage import placebo_days

from data.operational import _at, _map_days, issue_time
from data.sources.open_meteo import NWP_MODEL, select_version

logger = logging.getLogger("nwp_disagreement")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "nwp_disagreement.md"
OUT_DIR = ROOT / "data" / "processed" / "nwp_disagreement"
PREREG_SHA = "0f138ce47d14"
SERIES = (*CELLS, CONTROL)
ARMS = ("P", "M", "R", "X", "Xp")
MODELS = (NWP_MODEL, "ecmwf_ifs025", "icon_global")
TAGS = {NWP_MODEL: "", "ecmwf_ifs025": "ifs_", "icon_global": "icon_"}
SITES = {
    "ne_eol": ("fortaleza", "mossoro", "caetite"),
    "ne_sol": ("juazeiro", "petrolina", "caetite"),
}
VARIABLES = {
    "ne_eol": ("wind_speed_100m",),
    "ne_sol": ("shortwave_radiation", "cloud_cover"),
    "cacimbas": ("wind_speed_100m",),
    "malhadinha": ("wind_speed_100m",),
}


def sites_of(series_id: str) -> tuple[str, ...]:
    return SITES.get(series_id, (series_id,))


# --------------------------------------------------------------------------- #
# The columns
# --------------------------------------------------------------------------- #


def model_columns(
    frame: pd.DataFrame, variables: Sequence[str], sites: Sequence[str]
) -> pd.DataFrame:
    """M: per variable and site, the std (ddof 0) and the range of the three models'
    values already in ``frame`` (the run each model's rule selects), NaN if one is NaN;
    plus the mean over sites of the std when there is more than one site."""
    out: dict[str, np.ndarray] = {}
    for v in variables:
        sds = []
        for s in sites:
            arr = np.column_stack(
                [frame[f"nwp_{TAGS[m]}{v}_{s}"].to_numpy(float) for m in MODELS]
            )
            sd = arr.std(axis=1)
            out[f"dis_sd_{v}_{s}"] = sd
            out[f"dis_rng_{v}_{s}"] = arr.max(axis=1) - arr.min(axis=1)
            sds.append(sd)
        if len(sites) > 1:
            out[f"dis_sd_{v}_mean"] = np.mean(sds, axis=0)
    return pd.DataFrame(out, index=frame.index)


def fresh_rows(frame: pd.DataFrame) -> np.ndarray:
    """Rows whose scheduled run is version 1 in all three models (the hours whose
    previous run, version 2, is in the local cache)."""
    issue = _map_days(frame["issue_date"], issue_time)
    fresh = np.ones(len(frame), bool)
    for m in MODELS:
        fresh &= select_version(frame["target_time"], issue, 1, m).to_numpy() == 1
    return fresh


def run_columns(
    frame: pd.DataFrame,
    nwp_by_model: Mapping[str, pd.DataFrame],
    variables: Sequence[str],
    sites: Sequence[str],
) -> pd.DataFrame:
    """R: per variable and site, the mean over the three models of ``|d|`` and of ``d``,
    ``d = previous_day1 - previous_day2`` at the target hour, only on the rows where the
    scheduled run is version 1 in all three models (NaN elsewhere, and NaN if any of the
    six values is missing)."""
    valid = frame["target_time"]
    fresh = fresh_rows(frame)
    out: dict[str, np.ndarray] = {}
    for v in variables:
        for s in sites:
            diffs = []
            for m in MODELS:
                tab = nwp_by_model[m]
                tab = tab[tab["location_id"] == s].set_index("timestamp")
                diffs.append(
                    _at(tab[f"{v}_previous_day1"], valid)
                    - _at(tab[f"{v}_previous_day2"], valid)
                )
            d = np.column_stack(diffs)
            out[f"rev_abs_{v}_{s}"] = np.where(fresh, np.abs(d).mean(axis=1), np.nan)
            out[f"rev_sgn_{v}_{s}"] = np.where(fresh, d.mean(axis=1), np.nan)
    return pd.DataFrame(out, index=frame.index)


def disagreement_columns(
    series_id: str, frame: pd.DataFrame, nwp_by_model: Mapping[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variables, sites = VARIABLES[series_id], sites_of(series_id)
    return (
        model_columns(frame, variables, sites),
        run_columns(frame, nwp_by_model, variables, sites),
    )


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def ne_inputs(series_id: str) -> dict[str, Any]:
    from operational_d1 import nwp_extra_models, stage_nwp, stage_nwp_extra
    from recency_weights import ne_world

    from data.config import Settings

    tech = "sol" if series_id == "ne_sol" else "eol"
    world = ne_world(tech)
    settings = Settings()
    nwp = stage_nwp(settings)
    models = nwp_extra_models("ne", tech)
    extra = stage_nwp_extra(settings, sorted(models))
    world["nwp_by_model"] = {NWP_MODEL: nwp, **extra}
    return world


def arm_frames(
    frame: pd.DataFrame, cols_m: pd.DataFrame, cols_r: pd.DataFrame
) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    """The training frame and the added columns of each arm (P adds none)."""
    m, r = list(cols_m.columns), list(cols_r.columns)
    both = pd.concat([frame, cols_m, cols_r], axis=1)
    return {
        "P": (frame, []),
        "M": (pd.concat([frame, cols_m], axis=1), m),
        "R": (pd.concat([frame, cols_r], axis=1), r),
        "X": (both, [*m, *r]),
        "Xp": (placebo_days(both, [*m, *r]), [*m, *r]),
    }


def run_ne(series_id: str) -> dict[str, Any]:
    from eval_report import specs
    from recency_weights import deliver_ne, equality_ne

    world = ne_inputs(series_id)
    frame, feats, tech = world["frame"], world["feats"], world["tech"]
    cols_m, cols_r = disagreement_columns(series_id, frame, world["nwp_by_model"])
    arms = arm_frames(frame, cols_m, cols_r)
    delivered, raws = {}, {}
    for kind in ARMS:
        logger.info("%s: arm %s", series_id, kind)
        fr, cols = arms[kind]
        raws[kind] = walk_forward(fr, [*feats, *cols], NWP_TRAIN_START)
        delivered[kind] = deliver_ne(raws[kind], world["capacity"], tech)
    eq = {"P_vs_cache": equality_ne(raws["P"], tech)}
    last_month = frame["issue_date"].max().to_period("M").to_timestamp()
    fr, cols = arms["X"]
    model = fit_month_model(fr, [*feats, *cols], NWP_TRAIN_START, last_month)
    spec = next(s for s in specs() if s.id == series_id)
    return finish(
        series_id, spec, delivered, eq, arms, cols_m, cols_r, importance(model, cols)
    )


def run_plant(plant_id: str) -> dict[str, Any]:
    import plants_d1
    import plants_obs_wind as pw
    from eval_report import specs
    from operational_d1 import ONI_CACHE
    from recency_weights import deliver_plant

    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    plant = plants[plant_id]
    nwp = plants_d1.stage_nwp(settings, [plant])
    extra = plants_d1.stage_nwp_extra(settings, [plant])
    oni = fetch_oni(cache_path=ONI_CACHE)
    frame, feats, gen = pw.production_frame(plant, settings, nwp, extra, oni)
    members = pw.cached_members(settings, plant, frame, feats, gen)
    cols_m, cols_r = disagreement_columns(plant_id, frame, {NWP_MODEL: nwp, **extra})
    arms = arm_frames(frame, cols_m, cols_r)
    delivered, last = {}, None
    for kind in ARMS:
        logger.info("%s: arm %s", plant_id, kind)
        fr, cols = arms[kind]
        raw = pw.walk_forward(fr, [*feats, *cols], plant)
        delivered[kind] = deliver_plant(raw, plant, members)
        if kind == "X":
            last = raw.attrs.get("model")
    eq = {"P_vs_cache": pw.reproduces_caches(plant, delivered["P"])}
    spec = next(s for s in specs() if s.id == plant_id)
    imp = importance(last, arms["X"][1]) if last is not None else {}
    return finish(plant_id, spec, delivered, eq, arms, cols_m, cols_r, imp)


def importance(model: Any, cols: Sequence[str]) -> dict[str, float]:
    """Share of the total split gain (summed over the three boosters) of each added
    column and of the groups M and R, in the last fit of X."""
    names = model.features
    total = np.zeros(len(names))
    for booster in model._models.values():  # noqa: SLF001
        total += booster.booster_.feature_importance("gain")
    share = total / total.sum()
    by = dict(zip(names, share, strict=True))
    return {
        "M": float(sum(by[c] for c in cols if c.startswith("dis_"))),
        "R": float(sum(by[c] for c in cols if c.startswith("rev_"))),
        **{c: float(by[c]) for c in cols},
    }


# --------------------------------------------------------------------------- #
# Scoring and gate
# --------------------------------------------------------------------------- #


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    keep = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[keep], b[keep]).statistic)


def finish(  # noqa: PLR0913
    series_id: str,
    spec: Any,
    delivered: dict[str, pd.DataFrame],
    eq: dict[str, Any],
    arms: dict[str, tuple[pd.DataFrame, list[str]]],
    cols_m: pd.DataFrame,
    cols_r: pd.DataFrame,
    imp: dict[str, float],
) -> dict[str, Any]:
    rows = delivered["P"][["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    world = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    for v in delivered.values():  # same rows, same order in every arm
        assert (
            v[["issue_date", "hour"]].to_numpy()
            == rows[["issue_date", "hour"]].to_numpy()
        ).all()
    ok = scored_rows(world, grids)
    d = {k: describe_arm(k, world, grids[k], ok) for k in ARMS}
    cmp = {
        "X vs P": compare(d["X"], d["P"]),
        "X vs Xp": compare(d["X"], d["Xp"]),
        "M vs P": compare(d["M"], d["P"]),
        "R vs P": compare(d["R"], d["P"]),
        "M vs X": compare(d["M"], d["X"]),
        "R vs X": compare(d["R"], d["X"]),
        "Xp vs P": compare(d["Xp"], d["P"]),
    }
    # descriptives: rank correlation of the disagreement with the absolute error of P,
    # and X vs P by tercile of the disagreement (the series' main std column)
    var, sites = VARIABLES[series_id][0], sites_of(series_id)
    main_col = f"dis_sd_{var}_mean" if len(sites) > 1 else f"dis_sd_{var}_{sites[0]}"
    main = cols_m[main_col].reindex(rows.index).to_numpy(float)
    main_ok = main[ok]
    err = np.abs(d["P"]["y"] - d["P"]["q50"]) / spec.capacity
    desc: dict[str, Any] = {
        "main_column": main_col,
        "spearman_abs_err": spearman(main_ok, err),
        "r_defined_share": float(
            np.isfinite(cols_r.reindex(rows.index).to_numpy(float)[ok])
            .all(axis=1)
            .mean()
        ),
        "terciles": {},
    }
    finite = np.isfinite(main_ok)
    cuts = np.quantile(main_ok[finite], [1 / 3, 2 / 3])
    for label, sel in (
        ("baixa", finite & (main_ok <= cuts[0])),
        ("média", finite & (main_ok > cuts[0]) & (main_ok <= cuts[1])),
        ("alta", finite & (main_ok > cuts[1])),
    ):
        desc["terciles"][label] = list(
            block_skill_ci(
                d["X"]["crps_row"][sel], d["P"]["crps_row"][sel], d["P"]["days"][sel]
            )
        )
    res: dict[str, Any] = {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "equality": eq,
        "n_cols": {
            "M": cols_m.shape[1],
            "R": cols_r.shape[1],
        },
        "importance": imp,
        "desc": desc,
        "arms": {
            n: {
                k: v
                for k, v in a.items()
                if k
                in ("crps", "rmse", "p_le", "cover", "cover_grid", "width", "pit_dev")
            }
            for n, a in d.items()
        },
        "cmp": cmp,
    }
    eq_ok = bool(eq["P_vs_cache"]["ok"])
    if series_id == CONTROL:
        c = cmp["X vs P"]["crps95"]
        res["control"] = {
            "point": c[0],
            "ci95": c[1:],
            "holds": bool(c[0] >= CONTROL_MIN and c[2] > 0),
        }
    else:
        res["gate"] = gate_cell(d, cmp, eq_ok)
    return res


def gate_cell(d: dict[str, Any], cmp: dict[str, Any], eq_ok: bool) -> dict[str, Any]:
    x = cmp["X vs P"]
    items = {
        "1_crps": bool(x["crps"][0] >= GAIN_MIN and x["crps"][1] > 0),
        "2_placebo": bool(cmp["X vs Xp"]["crps"][1] > 0),
        "3_years": bool(x["crps_2025"][0] > 0 and x["crps_2026"][0] > 0),
        "4_rmse": bool(x["rmse"][0] >= 0),
        "5_cover": bool(COVER[0] <= d["X"]["cover"] <= COVER[1]),
        "5_pit": bool(d["X"]["pit_dev"] <= d["P"]["pit_dev"] + 0.01),
        "7_equality": eq_ok,
    }
    return {"items": items, "holds_cell": all(items.values())}


def verdict(results: dict[str, Any]) -> dict[str, Any]:
    control = results[CONTROL]["control"]["holds"]
    cells = {s: bool(control and results[s]["gate"]["holds_cell"]) for s in CELLS}
    return {"control_holds": control, "cells": cells, "any": any(cells.values())}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_crps": "1 CRPS de X contra P ≥ 1,0 % e IC > 0",
    "2_placebo": "2 X contra Xp com IC > 0",
    "3_years": "3 ganho > 0 em 2025 e 2026",
    "4_rmse": "4 RMSE do q50 ≥ 0",
    "5_cover": "5 cobertura 0,80 ± 0,03",
    "5_pit": "5 PIT não pior que P + 0,01",
    "7_equality": "7 igualdade (P)",
}


def render(results: dict[str, Any], v: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    out = ["## Resultado", ""]
    out.append(
        f"Gerado por `scripts/experiments/nwp_disagreement.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se as colunas viram candidata a sombra "
        "(portão G85), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. "
        "Os testes do pré-registro (`tests/experiments/test_nwp_disagreement.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        'As leituras que o texto deixou ao código estão em "Desvio do pré-registro".'
    )
    out += ["", "### Verificações", ""]
    for s in SERIES:
        r = results[s]
        pc = r["equality"]["P_vs_cache"]
        extra = (
            f"{pc['rows']} linhas, {pc['missing']} faltantes, max |Δ| = {pc['max_abs']:.2e}"
            if "rows" in pc
            else ", ".join(
                f"{k}: {x['max_abs']:.2e} (faltantes {x['missing']})"
                for k, x in pc.items()
                if isinstance(x, dict)
            )
        )
        out.append(
            f"- {LABEL[s]}: {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão; colunas M {r['n_cols']['M']} e R {r['n_cols']['R']}; "
            f"colunas R definidas em {100 * r['desc']['r_defined_share']:.1f} % das horas pontuadas; P contra o cache de produção: {extra}."
        )
    out += [
        "",
        "### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n in ARMS:
            a = r["arms"][n]
            out.append(
                f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
            )
        out.append("")
    out += [
        "### Ganhos de CRPS completo (IC 98,33 % de bloco de 7 dias; IC de 95 % ao lado) e de RMSE do q50 (IC 95 %)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| comparação | CRPS (98,33 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for label, c in r["cmp"].items():
            out.append(
                f"| {label} | {pct(c['crps'])} | {pct(c['crps95'])} | {pt(c['crps_2025'][0])} | {pt(c['crps_2026'][0])} | {pct(c['rmse'])} | {pt(c['rmse_2025'][0])} | {pt(c['rmse_2026'][0])} |"
            )
        out.append("")
    out += [
        "### Descritivas (não decidem)",
        "",
        "| série | coluna | Spearman(coluna, \\|y − q50\\| / capacidade) | X contra P, desacordo baixo | médio | alto | importância de M | importância de R |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in SERIES:
        r = results[s]
        t = r["desc"]["terciles"]
        out.append(
            f"| {LABEL[s]} | `{r['desc']['main_column']}` | {num(r['desc']['spearman_abs_err'])} | {pct(t['baixa'])} | {pct(t['média'])} | {pct(t['alta'])} | {pt(r['importance'].get('M', float('nan')))} | {pt(r['importance'].get('R', float('nan')))} |"
        )
    out.append("")
    out += [
        "### Portão G85",
        "",
        "| item | " + " | ".join(LABEL[s] for s in CELLS) + " |",
        "|---|" + "---|" * len(CELLS),
    ]
    for key, label in NAMES.items():
        out.append(
            f"| {label} | "
            + " | ".join(yes(results[s]["gate"]["items"][key]) for s in CELLS)
            + " |"
        )
    ctl = results[CONTROL]["control"]
    out.append(
        f"| 6 controle (Malhadinha: X contra P {pt(ctl['point'])}, IC 95 % [{pt(ctl['ci95'][0])}; {pt(ctl['ci95'][1])}]) | "
        + " | ".join(yes(v["control_holds"]) for _ in CELLS)
        + " |"
    )
    out.append("")
    for s in CELLS:
        c = results[s]["cmp"]["X vs P"]
        out.append(
            f"- {LABEL[s]}: X contra P, CRPS {pct(c['crps'])}; **G85 {yes(v['cells'][s])}**."
        )
    out.append("")
    if v["any"]:
        held = ", ".join(LABEL[s] for s in CELLS if v["cells"][s])
        out.append(
            f"**Resultado de G85:** **vale** em {held}: X é **candidata a sombra** na célula (rótulo máximo; nada declarado). Nas demais, fica descritiva."
        )
    else:
        out.append(
            "**Resultado de G85:** **não vale** em nenhuma célula: X fica **descritiva**, nada é emitido nem declarado."
        )
    out += [
        "",
        f"<!-- G85 {json.dumps(jsonable({'holds': v['any'], 'cells': v['cells'], 'control': v['control_holds']}), sort_keys=True)} -->",
        "",
    ]
    out += [
        "### Família de Holm (relato)",
        "",
        "Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, X contra P (a entrada pede G85 e os dois limites inferiores, de CRPS completo e de RMSE do q50, > 0):",
        "",
    ]
    for s in CELLS:
        c = results[s]["cmp"]["X vs P"]
        entra = bool(
            v["cells"][s] and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0
        )
        out.append(
            f"- {LABEL[s]}: CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])} → {'entra' if entra else 'não entra'} na família."
        )
    out.append("")
    return "\n".join(out)


def describe() -> int:
    results = {}
    for s in SERIES:
        results[s] = run_ne(s) if s.startswith("ne_") else run_plant(s)
        logger.info("%s done", s)
    v = verdict(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable({"results": results, "verdict": v}), indent=1, default=float
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(results, v, pd.Timestamp.now("UTC-03:00").date().isoformat()),
    )
    logger.info("G85: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe",), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
