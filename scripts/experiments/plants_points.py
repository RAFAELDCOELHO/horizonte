#!/usr/bin/env python
"""H106a: the plants (Cacimbas; Malhadinha the control) with H50's 9 regional 100 m
wind indices in the LightGBM and the members' weight chosen month by month on the past.

Pre-registered in ``docs/results/plants_points.md`` (section "Pré-registro", sha256
``3c9bc294daf8...af8c34``, commit 055b829, before any code). Development data only: the
gate G106 decides whether the variant becomes a shadow candidate, never a promotion.

Nothing of the sources is rewritten: the indices are H50's (``ne_nwp_points``:
``POINTS``, ``index_specs``, ``index_features``, ``read_index``), put in the plant frame
by production's ``plants_d1.plant_frame`` (point-in-time gate); the plant recipe, the
mixture (``plants_ens_mos.mix``) and the delivery are production's.

* the dilution of H86/H99 is met by the members' weight ``w_M`` chosen for every month M
  on a fixed grid with the out-of-sample forecasts of issue days >= 2024-10-01 whose
  target is <= ``obs_cutoff(M)`` (expanding window; < 28 issue days -> 0.8), mean
  pinball of q0.1/q0.5/q0.9 of the bias-corrected mixture, per plant, arm and month;
* arms: P = production (w 0.8), Pw = P's LightGBM with w_M, Q = P + the 9 indices with
  w_M (the primary), Qp = Q with the indices of another issue day of the same month,
  w_M; descriptive Q8 (w 0.8), P_L and Q_L (the LightGBM alone).

    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 python scripts/experiments/plants_points.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import ne_nwp_points as npts
import numpy as np
import pandas as pd
import plants_d1
import plants_ens_mos as h99
import plants_ifs_ens as h86
import plants_obs_wind as pw
from algo_gate import jsonable, write_result
from operational_d1 import CALIBRATOR, WARMUP_START, make_calibrator
from pit_recal import Q50, scored_rows
from sol_twostage import placebo_days

from data.operational import obs_cutoff
from evaluation.probabilistic import dense_walk_forward, pinball_by_level
from models import d1_ensemble as de

logger = logging.getLogger("plants_points")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plants_points.md"
OUT_DIR = ROOT / "data" / "processed" / "plants_points"
PREREG_SHA = "3c9bc294daf8"

PLANTS = ("cacimbas", "malhadinha")
CELL, CONTROL = "cacimbas", "malhadinha"
WINDOW = pw.WINDOW
IDX = npts.index_features()
SELECT_START = WARMUP_START  # 2024-10-01: the first out-of-sample forecasts
MIN_DAYS = 28
W_GRID = h99.W_GRID
W_PROD = h99.W_PROD
Q3 = de.Q3
TAUS = de.TAUS
COVER = (0.77, 0.83)
CONTROL_LO = -0.005
NAN_MAX = 0.03
COMPARISONS = {
    "Q vs P": ("Q", "P"),
    "Q vs Qp": ("Q", "Qp"),
    "Q vs Pw": ("Q", "Pw"),
    "Pw vs P": ("Pw", "P"),
    "Q8 vs P": ("Q8", "P"),
    "Qp vs P": ("Qp", "P"),
    "Q_L vs P_L": ("Q_L", "P_L"),
}
STD_METHODS = ("P", "Q", "Qp", "prev", "prog")
STD_PAIRS = [("Q", "P"), ("Q", "prev"), ("Q", "prog"), ("P", "prog")]


# --------------------------------------------------------------------------- #
# The 9 indices in the plant frame
# --------------------------------------------------------------------------- #


def index_columns(
    plant: Any,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    extra: Mapping[str, pd.DataFrame],
    idx: Mapping[str, pd.DataFrame],
    **kw: Any,
) -> pd.DataFrame:
    """``(issue_date, hour, *IDX)`` built by production's ``plants_d1.plant_frame`` with
    H50's index blocks (its point-in-time gate included)."""
    frame, _ = plants_d1.plant_frame(
        plant, gen, nwp, oni, extra_nwp=extra, nwp_specs=npts.index_specs(idx), **kw
    )
    missing = set(IDX) - set(frame.columns)
    if missing:
        raise RuntimeError(f"index columns missing from the plant frame: {missing}")
    return frame[["issue_date", "hour", *IDX]]


def attach(frame: pd.DataFrame, cols: pd.DataFrame) -> pd.DataFrame:
    """The production frame (its rows, unchanged) with the 9 index columns joined by
    (issue day, hour); a missing index stays NaN."""
    got = frame[["issue_date", "hour"]].merge(
        cols, on=["issue_date", "hour"], how="left", validate="one_to_one"
    )
    out = frame.copy()
    out[IDX] = got[IDX].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# LightGBM arms
# --------------------------------------------------------------------------- #


def walk_forward(frame: pd.DataFrame, feats: list[str], plant: Any) -> pd.DataFrame:
    """``plants_obs_wind.walk_forward`` (the production plant walk-forward: monthly
    refit, ``WIND_PARAMS``, early stopping, training from 2024-03-01, no target after
    the month's cut); the 9 indices may be NaN (no NWP-gap check on them)."""
    with mock.patch.object(pw, "OBS_COLS", IDX):
        return pw.walk_forward(frame, feats, plant)


def raw_arms(
    frame: pd.DataFrame,
    feats: list[str],
    plant: Any,
    cols: pd.DataFrame,
    arms: Sequence[str] = ("P", "Q", "Qp"),
) -> dict[str, pd.DataFrame]:
    """LightGBM walk-forward of each arm (before bias and mixture)."""
    fq = attach(frame, cols)
    out: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        out["P"] = walk_forward(frame, feats, plant)
    if "Q" in arms:
        out["Q"] = walk_forward(fq, [*feats, *IDX], plant)
    if "Qp" in arms:
        out["Qp"] = walk_forward(placebo_days(fq, IDX), [*feats, *IDX], plant)
    return out


# --------------------------------------------------------------------------- #
# The members' weight month by month, the mixture, delivery
# --------------------------------------------------------------------------- #


def months_of(frame: pd.DataFrame) -> pd.Series:
    return frame["issue_date"].dt.to_period("M").dt.to_timestamp()


def tie_break(loss: Mapping[float, float]) -> float:
    """The lowest loss; ties -> closest to 0.8 (rounded distance), then the smaller."""
    best = min(loss.values())
    ties = [w for w, v in loss.items() if v == best]
    return sorted(ties, key=lambda w: (round(abs(w - W_PROD), 6), w))[0]


def choose_w_monthly(
    raw: pd.DataFrame, plant: Any, members: Mapping[str, pd.DataFrame]
) -> dict[pd.Timestamp, dict[str, Any]]:
    """The registered rule, for every month M of ``raw``: the w of ``W_GRID`` with the
    lowest mean pinball of q0.1/q0.5/q0.9 of the bias-corrected mixture over the rows
    with y and finite mixtures, issue day >= 2024-10-01 and target <= ``obs_cutoff(M)``;
    fewer than ``MIN_DAYS`` issue days -> 0.8."""
    bias = plants_d1.recipe(plant)["bias"]
    final = plants_d1.apply_bias(plant, raw, bias)
    q = {w: h99.mix(plant, final, members, bias, w)[Q3].to_numpy(float) for w in W_GRID}
    y = final["y"].to_numpy(float)
    finite = np.isfinite(y) & np.all(
        [np.isfinite(v).all(axis=1) for v in q.values()], axis=0
    )
    day = final["issue_date"]
    out: dict[pd.Timestamp, dict[str, Any]] = {}
    for month in sorted(months_of(final).unique()):
        month = pd.Timestamp(month)
        sel = (
            finite
            & (day >= SELECT_START).to_numpy()
            & (final["target_time"] <= obs_cutoff(month)).to_numpy()
        )
        n_days = int(day[sel].nunique())
        if n_days < MIN_DAYS:
            out[month] = {"w": W_PROD, "loss": {}, "days": n_days}
            continue
        loss = {
            w: float(np.mean(pinball_by_level(y[sel], v[sel], TAUS)))
            for w, v in q.items()
        }
        out[month] = {"w": tie_break(loss), "loss": loss, "days": n_days}
    return out


def mix_monthly(
    plant: Any,
    final: pd.DataFrame,
    members: Mapping[str, pd.DataFrame],
    bias: dict | None,
    w_by_month: Mapping[pd.Timestamp, float],
) -> pd.DataFrame:
    """``plants_ens_mos.mix`` (production's mixture with the members' weight as a
    parameter) with each issue month's own weight."""
    month = months_of(final)
    unknown = set(month.unique()) - set(w_by_month)
    if unknown:
        raise ValueError(f"no weight for months {sorted(unknown)}")
    out = final.copy()
    for w in sorted(set(w_by_month.values())):
        rows = month.isin([m for m, v in w_by_month.items() if v == w]).to_numpy()
        mixed = h99.mix(plant, final, members, bias, w)
        out.loc[rows, Q3] = mixed.loc[rows, Q3]
    return out


def deliver(
    raw: pd.DataFrame,
    plant: Any,
    members: Mapping[str, pd.DataFrame],
    w_by_month: Mapping[pd.Timestamp, float],
) -> pd.DataFrame:
    """``plants_ens_mos.deliver`` with the monthly weights: LightGBM -> 14-day bias ->
    mixture -> production calibrator -> [0, capacity]."""
    bias = plants_d1.recipe(plant)["bias"]
    final = mix_monthly(
        plant, plants_d1.apply_bias(plant, raw, bias), members, bias, w_by_month
    )
    out, grid, _ = dense_walk_forward(final, make_calibrator(CALIBRATOR[plant.tech]))
    cap = plant.capacity_mw
    res = final[["issue_date", "hour", "target_time", "y", *Q3]].copy()
    res["clearsky_ghi"] = np.nan
    res["conf_lo"] = out["conf_lo"].reindex(res.index).clip(0, cap).to_numpy()
    res["conf_hi"] = out["conf_hi"].reindex(res.index).clip(0, cap).to_numpy()
    res.attrs = {"dense": grid.reindex(res.index).to_numpy(), "raw": raw}
    return res


def deliver_all(
    raws: dict[str, pd.DataFrame], plant: Any, members: Mapping[str, pd.DataFrame]
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Every delivered arm and the monthly weights chosen for Pw, Q and Qp."""
    source = {"Pw": "P", "Q": "Q", "Qp": "Qp"}
    chosen = {
        k: choose_w_monthly(raws[r], plant, members)
        for k, r in source.items()
        if r in raws
    }
    out = {"P": h99.deliver(raws["P"], plant, members, W_PROD)}
    for k, c in chosen.items():
        out[k] = deliver(
            raws[source[k]], plant, members, {m: v["w"] for m, v in c.items()}
        )
    if "Q" in raws:
        out["Q8"] = h99.deliver(raws["Q"], plant, members, W_PROD)
        out["Q_L"] = h99.deliver(raws["Q"], plant, {}, W_PROD)
    out["P_L"] = h99.deliver(raws["P"], plant, {}, W_PROD)
    return out, chosen


def mixture_equality(
    raw: pd.DataFrame, plant: Any, members: Mapping[str, pd.DataFrame]
) -> dict[str, Any]:
    """Item 7: w = 0.8 in every month is ``plants_d1.mix_with_members`` bit for bit."""
    bias = plants_d1.recipe(plant)["bias"]
    final = plants_d1.apply_bias(plant, raw, bias)
    mine = mix_monthly(
        plant, final, members, bias, dict.fromkeys(months_of(final).unique(), W_PROD)
    )
    prod = plants_d1.mix_with_members(
        plant, final, members, bias, None, write_history=False
    )
    same = np.array_equal(
        mine[Q3].to_numpy(float), prod[Q3].to_numpy(float), equal_nan=True
    )
    return {"ok": bool(same), "rows": int(len(final))}


# --------------------------------------------------------------------------- #
# Scoring, standard metrics, gate
# --------------------------------------------------------------------------- #


def scored_mask(delivered: dict[str, pd.DataFrame], spec: Any) -> np.ndarray:
    rows = delivered["P"][["issue_date", "hour", "target_time", "y"]].assign(
        clearsky_ghi=np.nan
    )
    world = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    return scored_rows(world, {k: v.attrs["dense"] for k, v in delivered.items()})


def score(delivered: dict[str, pd.DataFrame], spec: Any) -> dict[str, Any]:
    """``plants_ens_mos.score`` (same rows in every arm, full CRPS, RMSE of the grid's
    median, coverage, PIT) with this study's comparisons."""
    with mock.patch.object(h99, "COMPARISONS", COMPARISONS):
        return h99.score(delivered, spec)


def nan_share(fq: pd.DataFrame, rows: pd.Index) -> dict[str, float]:
    """Share of NaN of each index column over the scored rows."""
    return {c: float(fq.loc[rows, c].isna().mean()) for c in IDX}


def standard(
    delivered: dict[str, pd.DataFrame], ok: np.ndarray, plant: Any
) -> dict[str, Any]:
    """NMAE / NRMSE in % of the capacity (``standard_metrics``) of P, Q, Qp and the ONS
    ``prev``/``prog`` on the scored rows where the ONS exists: all hours, with cut and
    without cut (ONS cut > 1 % of the capacity)."""
    import standard_metrics as sm

    ons, cut, info = sm.plant_ons(plant.id)
    base = delivered["P"][ok]
    tt = pd.DatetimeIndex(base["target_time"])
    df = pd.DataFrame(
        {
            "day": base["issue_date"].to_numpy(),
            "y": base["y"].to_numpy(float),
            "cap": float(plant.capacity_mw),
            **{k: delivered[k].attrs["dense"][ok][:, Q50] for k in ("P", "Q", "Qp")},
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    none = np.empty((len(df), 0))
    cap_ref = float(plant.capacity_mw)
    out: dict[str, Any] = {
        "info": info,
        "todas": sm.score(df, none, list(STD_METHODS), cap_ref, pairs=STD_PAIRS),
    }
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(
            df[sel], none[sel], list(STD_METHODS), cap_ref, pairs=STD_PAIRS
        )
    return out


def gate(results: dict[str, Any], equality: dict[str, Any]) -> dict[str, Any]:
    """G106 items 1-7: the Cacimbas cell, the Malhadinha control, equality."""
    c = results[CELL]
    qp, qpl = c["cmp"]["Q vs P"], c["cmp"]["Q vs Qp"]
    m = results[CONTROL]["cmp"]["Q vs P"]
    items = {
        "1_crps": bool(qp["crps95"][1] > 0),
        "2_placebo": bool(qpl["crps95"][1] > 0),
        "3_2026": bool(qp["crps95_2026"][0] >= 0),
        "4_rmse": bool(qp["rmse"][0] >= 0),
        "5_cover": bool(COVER[0] <= c["arms"]["Q"]["cover"] <= COVER[1]),
        "6_control": bool(
            m["crps95"][0] >= 0
            and m["rmse"][0] >= 0
            and m["crps95"][1] >= CONTROL_LO
            and m["rmse"][1] >= CONTROL_LO
        ),
        "7_equality": bool(
            all(v["ok"] for v in equality.values())
            and all(max(r["nan"].values()) <= NAN_MAX for r in results.values())
        ),
    }
    holds = all(items.values())
    holm = bool(qp["crps95_2026"][1] > 0 and qp["rmse_2026"][1] > 0)
    return {"items": items, "holds": holds, "family": bool(holds and holm)}


def importance(model: Any) -> dict[str, Any]:
    gain: dict[str, float] = {}
    for m in model._models.values():
        b = m.booster_
        for f, g in zip(b.feature_name(), b.feature_importance("gain"), strict=True):
            gain[f] = gain.get(f, 0.0) + float(g)
    total = sum(gain.values()) or 1.0
    rank = sorted(gain, key=lambda f: gain[f], reverse=True)
    return {
        "share": {c: gain.get(c, 0.0) / total for c in IDX},
        "rank": {c: rank.index(c) + 1 if c in rank else None for c in IDX},
        "n": len(gain),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _pc(t: Sequence[float]) -> str:
    return f"{100 * t[0]:.2f} [{100 * t[1]:.2f}; {100 * t[2]:.2f}]"


def _pp(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


ITEMS = {
    "1_crps": "1 CRPS de Q contra P com IC > 0 (Cacimbas)",
    "2_placebo": "2 Q contra Qp com IC > 0",
    "3_2026": "3 item 6: Q contra P em 2026 ≥ 0",
    "4_rmse": "4 RMSE da mediana de Q contra P ≥ 0",
    "5_cover": "5 cobertura de Q 0,80 ± 0,03",
    "6_control": "6 controle Malhadinha (Q contra P: pontual ≥ 0 e limite inferior ≥ −0,5 %, CRPS e RMSE)",
    "7_equality": "7 igualdade (P = caches de produção, mistura bit a bit, NaN ≤ 3 %)",
}
ARM_ORDER = ("P", "Pw", "Q", "Qp", "Q8", "P_L", "Q_L")
STD_LABEL = {"todas": "todas as horas", "com": "com corte", "sem": "sem corte"}


def _weights_line(chosen: Mapping[str, Any]) -> str:
    parts = []
    for k, c in chosen.items():
        ws = [v["w"] for m, v in sorted(c.items()) if m >= WINDOW[0]]
        vals, counts = np.unique(ws, return_counts=True)
        hist = ", ".join(f"{v:.1f}×{n}" for v, n in zip(vals, counts, strict=True))
        parts.append(f"{k}: {hist} (mês de 2026-10: {c[max(c)]['w']:.1f})")
    return "; ".join(parts)


def _std_table(block: dict | None) -> list[str]:
    if block is None:
        return ["(sem linhas)"]
    lines = [
        f"{block['n_hours']} horas em {block['n_days']} dias.",
        "",
        "| método | NMAE % cap. | NRMSE % cap. |",
        "|---|---|---|",
    ]
    ci = block["ci"] or {}
    for m in STD_METHODS:
        if m in ci:
            lines.append(f"| {m} | {_pc(ci[m]['nmae'])} | {_pc(ci[m]['nrmse'])} |")
        else:
            p = block["point"][m]
            lines.append(
                f"| {m} | {100 * p['nmae_cap']:.2f} | {100 * p['nrmse_cap']:.2f} |"
            )
    for a, b in STD_PAIRS:
        k = f"{a}-{b}"
        if k in ci:
            lines.append(
                f"| {a} − {b} (pp) | {_pp(ci[k]['nmae'])} | {_pp(ci[k]['nrmse'])} |"
            )
    return lines


def render(results: dict, equality: dict, verdict: dict, today: str) -> str:
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/plants_points.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G106), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_plants_points.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número.",
        "",
        "Insumos: os 9 índices do cache versionado `data/operational/nwp_cache/<modelo>/idx_<r>/` (H50), o quadro de produção "
        "das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção (`plants_obs_wind.cached_members`), "
        "o calibrador `mondrian_median_aci` e o cache do ONS de `ons_compare` (métricas padrão). Versões: "
        + ", ".join(f"{k} {v}" for k, v in results[CELL]["versions"].items())
        + ".",
        "",
        "### Verificações e pesos escolhidos",
        "",
    ]
    for pid in PLANTS:
        r, eq = results[pid], equality[pid]
        nan = max(r["nan"].values())
        lines.append(
            f"- {pid.capitalize()}: {r['n_rows']} horas pontuadas em {r['n_days']} dias, as mesmas em todos os braços; P contra os "
            f"caches de produção → {'reproduz' if eq['caches']['ok'] else '**defeito**'} "
            f"({json.dumps({k: v for k, v in eq['caches'].items() if k != 'ok'}, default=float)}); mistura com w = 0,8 em todos os "
            f"meses contra `mix_with_members` → {'bit a bit' if eq['mixture']['ok'] else '**defeito**'}; maior fração de NaN de um "
            f"índice nas linhas pontuadas {100 * nan:.2f} %. Pesos dos membros por mês pontuado ({_weights_line(r['w'])})."
        )
    for pid in PLANTS:
        r = results[pid]
        lines += [
            "",
            f"**{pid.capitalize()}** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|",
        ]
        for k in ARM_ORDER:
            a = r["arms"][k]
            lines.append(
                f"| {k} | {a['crps']:.3f} | {a['rmse']:.3f} | {a['p_le']:.3f} | {a['cover']:.3f} | {a['width']:.1f} | {a['pit_dev']:.4f} |"
            )
        lines += [
            "",
            "| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |",
            "|---|---|---|---|---|---|",
        ]
        for name, c in r["cmp"].items():
            lines.append(
                f"| {name} | {_pct(c['crps95'])} | {_pct(c['crps95_2025'])} | {_pct(c['crps95_2026'])} | {_pct(c['rmse'])} | {_pct(c['rmse_2026'])} |"
            )
        imp = r["importance"]
        lines += [
            "",
            f"Importância no último ajuste de Q ({imp['n']} colunas): "
            + ", ".join(
                f"`{c.removeprefix('nwp_')}` {100 * imp['share'][c]:.1f} % (posição {imp['rank'][c]})"
                for c in IDX
            )
            + ".",
            "",
            f"Métricas padrão, {pid.capitalize()} (q50 = mediana da grade entregue; capacidade {r['capacity']:.1f} MW; IC de bloco de 7 dias):",
        ]
        for state in ("todas", "com", "sem"):
            lines += [
                "",
                f"*{STD_LABEL[state]}*",
                "",
                *_std_table(r["standard"][state]),
            ]
    lines += ["", "### Portão G106", "", "| item | vale? |", "|---|---|"]
    lines += [f"| {ITEMS[k]} | {_yes(v)} |" for k, v in verdict["items"].items()]
    c26 = results[CELL]["cmp"]["Q vs P"]
    lines += [
        "",
        "**Resultado de G106:** "
        + (
            "**vale**: a variante Q é **candidata a sombra** na Cacimbas (nada é declarado por este estudo)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**, nada é emitido nem declarado."
        ),
        "",
        f"<!-- G106 {json.dumps(verdict, sort_keys=True)} -->",
        "",
        "### Família de Holm (relato)",
        "",
        f"Recorte 2026, Cacimbas, Q contra P: CRPS {_pct(c26['crps95_2026'])}, RMSE {_pct(c26['rmse_2026'])} → "
        + ("entraria na família." if verdict["family"] else "não entra na família."),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def versions() -> dict[str, str]:
    import lightgbm

    return {
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "lightgbm": lightgbm.__version__,
    }


def run_plant(
    plant: Any,
    idx: Mapping[str, pd.DataFrame],
    settings: Any,
    oni: Any,
    reuse: bool = False,
) -> tuple[dict, dict]:
    from eval_report import specs

    nwp = plants_d1.stage_nwp(settings, [plant])
    extra = plants_d1.stage_nwp_extra(settings, [plant])
    frame, feats, gen = pw.production_frame(plant, settings, nwp, extra, oni)
    members = pw.cached_members(settings, plant, frame, feats, gen)
    # item 7 first: P against the production caches; stop before any arm with indices
    p_raw = walk_forward(frame, feats, plant)
    eq: dict[str, Any] = {
        "caches": pw.reproduces_caches(
            plant, h99.deliver(p_raw, plant, members, W_PROD)
        ),
        "mixture": mixture_equality(p_raw, plant, members),
    }
    eq["ok"] = bool(eq["caches"]["ok"] and eq["mixture"]["ok"])
    logger.info("%s: equality %s", plant.id, eq)
    if not eq["ok"]:
        raise SystemExit(f"{plant.id}: P does not reproduce production: {eq}")
    cols = index_columns(plant, gen, nwp, oni, extra, idx)
    saved = OUT_DIR / f"{plant.id}_raws.pkl"  # the walk-forwards, for a re-render
    if reuse and saved.exists():
        raws = pd.read_pickle(saved)
        pd.testing.assert_frame_equal(raws["P"], p_raw)
    else:
        raws = {"P": p_raw, **raw_arms(frame, feats, plant, cols, ("Q", "Qp"))}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(raws, saved)
    delivered, chosen = deliver_all(raws, plant, members)
    spec = next(s for s in specs() if s.id == plant.id)
    res = score(delivered, spec)
    ok = scored_mask(delivered, spec)
    res["nan"] = nan_share(attach(frame, cols), delivered["P"].index[ok])
    if max(res["nan"].values()) > NAN_MAX:
        raise SystemExit(f"{plant.id}: an index is NaN in > 3 % of rows: {res['nan']}")
    res["w"] = chosen
    res["importance"] = importance(raws["Q"].attrs["model"])
    res["standard"] = standard(delivered, ok, plant)
    res["capacity"] = float(plant.capacity_mw)
    res["versions"] = versions()
    return res, eq


def describe(reuse: bool = False) -> int:
    from operational_d1 import ONI_CACHE

    h86.offline()

    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    oni = fetch_oni(cache_path=ONI_CACHE)
    idx = npts.read_index(ROOT / npts.CACHE)
    results, equality = {}, {}
    for pid in PLANTS:
        results[pid], equality[pid] = run_plant(plants[pid], idx, settings, oni, reuse)
        logger.info("%s done", pid)
    v = gate(results, equality)
    dump = {
        pid: {
            **r,
            "w": {
                k: {str(m.date()): c for m, c in ch.items()} for k, ch in r["w"].items()
            },
        }
        for pid, r in results.items()
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable({"results": dump, "equality": equality, "verdict": v}),
            indent=1,
            default=float,
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(results, equality, v, pd.Timestamp.now("UTC-03:00").date().isoformat()),
    )
    logger.info("G106: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.add_argument(
        "--reuse", action="store_true", help="re-render from the saved walk-forwards"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe(args.reuse)


if __name__ == "__main__":
    raise SystemExit(main())
