#!/usr/bin/env python
"""H100a: the NE wind with H50's 9 regional point indices, the ONS plan of D (H81) and
the 4-seed average of H98's regularization R.

Pre-registered in ``docs/results/ne_wind_points_plan.md`` (section "Pré-registro",
sha256 ``0dcf4f91f0b8...19fc9c0``, commit eedb484, before any code). Development data
only: the gate G100 decides whether the variants become shadow candidates.

Nothing of the sources is rewritten: H50's points frame and A (``ne_wind_union``),
H81's plan columns (``plan_cut_state``), H98's R (``ne_regularization.overrides``) and
the seed average (``ne_per_nwp.combine``).

* arms: P = production (production frame); A = P + 9 indices (points frame, bit for bit
  with H50's stored A); AV = A + the 4 plan columns; AVp = AV with the 4 from a donor day
  of the same month (seed 0); AVR = AV with R, seed 0 (descriptive); AVB = the mean of
  AV with R at seeds 0..3; every arm delivered by ``ne_ifs_ens.deliver``;
* F100 = Holm m = 2 in interval form over AV vs A and AVB vs AV (full CRPS).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_wind_points_plan.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ne_ifs_ens as ens
import ne_wind_union as union
import numpy as np
import pandas as pd
import plan_cut_state as plan
from algo_gate import block_skill_ci, jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from ne_ensemble_control import holm, walk_forward_with
from ne_per_nwp import combine
from ne_regularization import overrides
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward
from sol_twostage import placebo_days

from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("ne_wind_points_plan")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_wind_points_plan.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_wind_points_plan"
PREREG_SHA = "0dcf4f91f0b8"

WINDOW = union.WINDOW
ITEM6 = union.ITEM6
YEARS = (2025, 2026)
COVER = (0.77, 0.83)
ALPHA = 0.05
Q = union.Q
PLAN_COLS = list(plan.COLS)
R_COMBO = (1.0, 0.7, 40)  # H98's R for the NE wind (subsample, colsample, min_child)
R_PARAMS = overrides(R_COMBO)
SEEDS = (0, 1, 2, 3)
ARMS = ("P", "A", "AV", "AVp", "AVR", "AVB")
FAMILY = (("AV", "A"), ("AVB", "AV"))  # F100, m = 2
PAIRS = (
    *FAMILY,
    ("AV", "AVp"),
    ("AV", "P"),
    ("A", "P"),
    ("AVB", "P"),
    ("AVB", "A"),
    ("AVp", "A"),
    ("AVR", "AV"),
    ("AVB", "AVR"),
)
STD_METHODS = ("P", "A", "AV", "AVB")
STD_PAIRS = [("AV", "A"), ("AVB", "AV"), ("AVB", "prog"), ("AV", "prog"), ("A", "prog")]


@dataclass
class World:
    """``frame``/``feats``: the production NE wind frame; ``frame_a``/``feats_a``: H50's
    points frame and A's features; ``capacity``: SIGA MW by issue day; ``series``: the NE
    wind points of the plan and the ``scale`` by issue day."""

    frame: pd.DataFrame
    feats: list[str]
    frame_a: pd.DataFrame
    feats_a: list[str]
    capacity: pd.Series
    series: plan.Serie


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def plan_frame(w: World) -> tuple[pd.DataFrame, pd.Series]:
    """The points frame with the 4 plan columns of D joined by (issue day, hour); the
    rows, order and index are the points frame's. ``has``: day with a valid plan."""
    days = list(pd.DatetimeIndex(sorted(w.frame_a["issue_date"].unique())))
    cols, has = plan.plan_columns(days, {w.series.id: w.series})
    out = plan.attach(w.frame_a, cols[w.series.id])
    if len(out) != len(w.frame_a) or not out.index.equals(w.frame_a.index):
        raise ValueError("the join changed the rows of the points frame")
    return out, has


def seed_members(fav: pd.DataFrame, feats: list[str]) -> list[pd.DataFrame]:
    """AV's LightGBM with H98's R at each seed of ``SEEDS`` (production walk-forward)."""
    return [
        walk_forward_with(fav, feats, {**R_PARAMS, "random_state": k}) for k in SEEDS
    ]


def run(w: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    fav, has = plan_frame(w)
    feats_v = [*w.feats_a, *PLAN_COLS]
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(w.frame, w.feats, NWP_TRAIN_START)
    if "A" in arms:
        raws["A"] = walk_forward(w.frame_a, w.feats_a, NWP_TRAIN_START)
    if "AV" in arms:
        raws["AV"] = walk_forward_with(fav, feats_v, None)
    if "AVp" in arms:
        raws["AVp"] = walk_forward_with(placebo_days(fav, PLAN_COLS), feats_v, None)
    identical = None
    if "AVR" in arms or "AVB" in arms:
        members = seed_members(fav, feats_v)
        identical = all(m[Q].equals(members[0][Q]) for m in members[1:])
        if "AVR" in arms:
            raws["AVR"] = members[0]
        if "AVB" in arms:
            avb = members[0].copy()
            avb[Q] = combine(
                [m[Q].to_numpy(float) for m in members], [1 / len(SEEDS)] * len(SEEDS)
            )
            raws["AVB"] = avb
    return {
        "fav": fav,
        "has_plan": has,
        "seeds_identical": identical,
        "raw": raws,
        "arms": {k: ens.deliver(r, w.capacity) for k, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    return {
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
        "crps": list(block_skill_ci(crps[a][s], crps[ref][s], days[s])),
    }


def evaluate(out: dict[str, Any], ons: Any = None) -> dict[str, Any]:
    rows = union.align(out["arms"])
    keys = rows.pop("_keys")
    days, y = keys["day"], rows["P"]["y"]
    q50 = {k: v["q50"] for k, v in rows.items()}
    crps = {k: crps_dense_per_obs(y, v["dense"]) for k, v in rows.items()}
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(len(y)),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "raw_rows": {k: int(len(r)) for k, r in out["raw"].items()},
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "pairs": {f"{a}_{r}": _gains(y, days, q50, crps, a, r) for a, r in PAIRS},
        "seeds_identical": out["seeds_identical"],
    }
    m = len(FAMILY)
    res["holm_lower"] = {
        f"{a}_{r}": [
            block_skill_ci(crps[a], crps[r], days, alpha=ALPHA / (m - j))[1]
            for j in range(m)
        ]
        for a, r in FAMILY
    }
    res["holm"] = holm(res["holm_lower"])
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            "days": int(len(np.unique(days[d.year == yr]))),
            **{
                f"{a}_{r}": _gains(y, days, q50, crps, a, r, np.asarray(d.year == yr))
                for a, r in PAIRS
            },
        }
        for yr in YEARS
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "hours": int(s6.sum()),
        **{f"{a}_A": _gains(y, days, q50, crps, a, "A", s6) for a in ("AV", "AVB")},
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, v in rows.items():
        res["coverage"][k] = float(((y >= v["lo"]) & (y <= v["hi"])).mean())
        res["below"][k] = float((y <= v["q50"]).mean())
        res["width"][k] = float((v["hi"] - v["lo"]).mean())
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, v["dense"])))
    # AV vs A by tercile of plan_sin_dia (the scored hours)
    fav = out["fav"]
    look = fav.set_index(["issue_date", "hour"])["plan_sin_dia"]
    sd = look.reindex(pd.MultiIndex.from_arrays([days, keys["hour"]])).to_numpy(float)
    fin = np.isfinite(sd)
    c1, c2 = np.quantile(sd[fin], [1 / 3, 2 / 3])
    res["by_plan"] = {"cuts": [float(c1), float(c2)]}
    for name, s in (
        ("baixo", sd <= c1),
        ("médio", (sd > c1) & (sd <= c2)),
        ("alto", sd > c2),
        ("sem plano", ~fin),
    ):
        if s.sum() > 1:
            res["by_plan"][name] = {
                "days": int(len(np.unique(days[s]))),
                **_gains(y, days, q50, crps, "AV", "A", s),
            }
    win = (fav["issue_date"] >= WINDOW[0]) & (fav["issue_date"] <= WINDOW[1])
    no_plan = ~out["has_plan"].astype(bool)
    res["no_plan_days"] = int(
        no_plan.reindex(pd.DatetimeIndex(fav.loc[win, "issue_date"].unique()))
        .fillna(True)
        .sum()
    )
    res["standard"] = standard(rows, days, ons) if ons is not None else None
    return res


def standard(
    rows: dict[str, dict[str, np.ndarray]],
    days: np.ndarray,
    ons: Any,
    methods: Sequence[str] = STD_METHODS,
    pairs: Sequence[tuple[str, str]] = tuple(STD_PAIRS),
) -> dict:
    """NMAE / NRMSE % of the SIGA capacity of the target date, the arms and the ONS
    ``val_programado`` on the scored rows that have it: all hours, with cut, without cut
    (``standard_metrics``' own functions). ``ons`` = (prog series, cut series)."""
    import standard_metrics as sm

    prog, cut = ons
    tt = rows["P"]["target_time"]
    df = pd.DataFrame(
        {
            "day": days,
            "y": rows["P"]["y"],
            "cap": sm.siga_capacity(pd.Series(tt), "eol"),
            **{k: rows[k]["q50"] for k in methods},
            "prog": prog.reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    cols = [*methods, "prog"]
    none = np.empty((len(df), 0))
    out: dict[str, Any] = {"todas": sm.score(df, none, cols, np.nan, pairs=list(pairs))}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], cols, np.nan, pairs=list(pairs))
    out["horas"] = {
        k: int((df["cut_state"] == k).sum()) for k in ("com", "sem", "desconhecido")
    }
    return out


def importance(w: World, fav: pd.DataFrame) -> dict[str, Any]:
    """Gain share of the 4 plan columns in AV's last monthly fit (``fit_month_model``)."""
    last = fav["issue_date"].max().to_period("M").to_timestamp()
    feats = [*w.feats_a, *PLAN_COLS]
    model = fit_month_model(fav, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    return {
        "month": str(last.date()),
        "n": len(feats),
        "plan": {c: share[c] for c in PLAN_COLS},
        "plan_rank": {c: 1 + ranked.index(c) for c in PLAN_COLS},
        "idx_total": float(sum(share[c] for c in union.IDX_COLS if c in share)),
        "top": [(c, share[c]) for c in ranked[:8]],
    }


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    """G100: cell V (AV) and cell B (AVB); ``family``: each cell holds and beats A in the
    2026 cut with CI > 0 in CRPS and RMSE."""
    pr, by, h = res["pairs"], res["by_year"], res["holm"]
    lo, hi = COVER
    cov, pit = res["coverage"], res["pit_dev"]
    v = {
        "1_family": h["AV_A"] is not None and pr["AV_A"]["crps"][0] >= 0.01,
        "2_placebo": pr["AV_AVp"]["crps"][1] > 0,
        "3_years": by["2025"]["AV_A"]["crps"][0] > 0
        and by["2026"]["AV_A"]["crps"][0] >= 0,
        "4_rmse": pr["AV_A"]["rmse"][0] >= 0,
        "5_calib": lo <= cov["AV"] <= hi and pit["AV"] <= pit["A"] + 0.01,
        "6_equality": bool(eq["ok"]),
    }
    b = {
        "1_family": h["AVB_AV"] is not None and pr["AVB_AV"]["crps"][0] >= 0.005,
        "2_years": all(by[k]["AVB_AV"]["crps"][0] >= 0 for k in ("2025", "2026")),
        "3_rmse": pr["AVB_AV"]["rmse"][0] >= 0,
        "4_calib": lo <= cov["AVB"] <= hi and pit["AVB"] <= pit["AV"] + 0.01,
        "5_seeds": res["seeds_identical"] is False,
        "6_equality": bool(eq["ok"]),
    }
    v = {k: bool(x) for k, x in v.items()}
    b = {k: bool(x) for k, x in b.items()}
    i6 = res["item6"]
    fam = {
        a: all(i6[f"{a}_A"][m][1] > 0 for m in ("crps", "rmse")) for a in ("AV", "AVB")
    }
    hv, hb = all(v.values()), all(b.values())
    label = (
        "ne_points_plan_bag (AVB)"
        if hv and hb
        else "ne_points_plan (AV)"
        if hv
        else "só B: registro novo"
        if hb
        else "descritiva"
    )
    return {
        "V": v,
        "B": b,
        "holds_V": hv,
        "holds_B": hb,
        "label": label,
        "family": {"AV": hv and fam["AV"], "AVB": hv and hb and fam["AVB"]},
    }


def equality(out: dict[str, Any]) -> dict[str, Any]:
    """P (raw) against the production cache and A (raw) against H50's stored arm A."""
    res = {
        "P": union.match(out["raw"]["P"], pd.read_parquet(ens.CACHE_P), Q),
        "A": union.match(out["raw"]["A"], pd.read_parquet(union.POINTS_A), Q),
    }
    res["ok"] = all(x["ok"] for x in res.values())
    return res


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _pp(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} pp [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


V_TEXT = {
    "1_family": "1 H1 rejeitada pela F100 e ganho ≥ 1,0 %",
    "2_placebo": "2 AV contra AVp com IC 95 % > 0",
    "3_years": "3 contra A > 0 em 2025 e ≥ 0 em 2026",
    "4_rmse": "4 RMSE do q50 contra A ≥ 0",
    "5_calib": "5 cobertura 0,80 ± 0,03 e PIT ≤ A + 0,01",
    "6_equality": "6 igualdade (P e A)",
}
B_TEXT = {
    "1_family": "1 H2 rejeitada pela F100 e ganho ≥ 0,5 %",
    "2_years": "2 contra AV ≥ 0 em 2025 e em 2026",
    "3_rmse": "3 RMSE do q50 contra AV ≥ 0",
    "4_calib": "4 cobertura 0,80 ± 0,03 e PIT ≤ AV + 0,01",
    "5_seeds": "5 sementes não idênticas",
    "6_equality": "6 igualdade (P e A)",
}


def _std_lines(s: dict | None) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    lines = [
        "| horas | n horas (dias) | NMAE P | NMAE A | NMAE AV | NMAE AVB | NMAE ONS prog | AV − A | AVB − AV | AVB − ONS | NRMSE AVB | NRMSE ONS |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        b = s.get(key)
        if not b:
            continue
        pt, ci = b["point"], b["ci"] or {}

        def diff(name: str, ci=ci) -> str:  # noqa: ANN001
            return _pp(ci[name]["nmae"]) if name in ci else "—"

        lines.append(
            f"| {label} | {b['n_hours']} ({b['n_days']}) | "
            + " | ".join(
                f"{100 * pt[m]['nmae_cap']:.2f} %" for m in (*STD_METHODS, "prog")
            )
            + f" | {diff('AV-A')} | {diff('AVB-AV')} | {diff('AVB-prog')} | "
            f"{100 * pt['AVB']['nrmse_cap']:.2f} % | {100 * pt['prog']['nrmse_cap']:.2f} % |"
        )
    h = s["horas"]
    lines += [
        "",
        f"Horas por estado de corte: com {h['com']}, sem {h['sem']}, sem dado {h['desconhecido']}.",
    ]
    return lines


def render(
    res: dict, verdict: dict, eq: dict, imp: dict, info: dict, today: str
) -> str:  # noqa: PLR0915
    pr, by, i6, hl = res["pairs"], res["by_year"], res["item6"], res["holm_lower"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_wind_points_plan.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se as variantes viram candidatas a "
        "sombra (portão G100), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_ne_wind_points_plan.py`) passaram, vistos vermelhos com defeito injetado e "
        "depois verdes, antes de qualquer número.",
        "",
        f"Insumos: o quadro de produção ({info['rows_prod']} linhas) e o dos pontos da H50 ({info['rows_points']} linhas, "
        f"{info['dropped']} descartadas por lacuna de NWP), o realizado até {info['y_last']}, o plano do ONS do consolidado "
        f"({info['plan_files']} arquivos), a capacidade SIGA e o calibrador de produção. R = {R_COMBO} da H98, sementes {SEEDS}. "
        "Load médio de 1 / 5 / 15 min no início e no fim: "
        f"{info.get('load_start')} / {info.get('load_end')}.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade:** P contra o cache de produção {eq['P']['rows']} linhas, {eq['P']['missing']} faltantes, |Δ| máx. "
        f"{eq['P']['max_abs']:.2e}; A contra `operational_d1_preds_points_A.parquet` {eq['A']['rows']} linhas, {eq['A']['missing']} "
        f"faltantes, |Δ| máx. {eq['A']['max_abs']:.2e} → {'reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias ({res['first_day']}..{res['last_day']}), as mesmas nos seis "
        f"braços (linhas brutas: {res['raw_rows']}). Dias da janela sem o plano de D: {res['no_plan_days']}. Sementes de AVB idênticas: "
        f"{'sim' if res['seeds_identical'] else 'não'}.",
        "",
        "### Braços",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |",
        "|---|---|---|---|---|---|---|---|",
        f"| P | {res['crps']['P']:.1f} | {res['rmse']['P']:.1f} | — | {res['coverage']['P']:.3f} | {res['width']['P']:.0f} | "
        f"{res['below']['P']:.3f} | {res['pit_dev']['P']:.4f} |",
    ]
    vs_p = {"A": "A_P", "AV": "AV_P", "AVB": "AVB_P"}
    for k in ARMS[1:]:
        g = _pct(pr[vs_p[k]]["crps"]) if k in vs_p else "—"
        lines.append(
            f"| {k} | {res['crps'][k]:.1f} | {res['rmse'][k]:.1f} | {g} | {res['coverage'][k]:.3f} | "
            f"{res['width'][k]:.0f} | {res['below'][k]:.3f} | {res['pit_dev'][k]:.4f} |"
        )
    lines += [
        "",
        "| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |",
        "|---|---|---|---|---|",
    ]
    for a, r in PAIRS:
        k = f"{a}_{r}"
        lines.append(
            f"| {a} vs {r} | {_pct(pr[k]['crps'])} | {_pct(pr[k]['rmse'])} | {_pct(by['2025'][k]['crps'])} | {_pct(by['2026'][k]['crps'])} |"
        )
    lines += [
        "",
        "Família F100 (Holm em forma de intervalo, m = 2): limites inferiores do ganho de CRPS a 97,5 % e a 95 %: "
        + "; ".join(
            f"{k.replace('_', ' vs ')} {100 * v[0]:+.2f} % / {100 * v[1]:+.2f} % → "
            + ("rejeitada" if res["holm"][k] is not None else "mantida")
            for k, v in hl.items()
        )
        + ".",
        "",
        "### Portão G100",
        "",
        "Célula V (AV): "
        + "; ".join(f"{V_TEXT[k]} {_yes(x)}" for k, x in verdict["V"].items())
        + ".",
        "",
        "Célula B (AVB): "
        + "; ".join(f"{B_TEXT[k]} {_yes(x)}" for k, x in verdict["B"].items())
        + ".",
        "",
        f"**Resultado de G100:** célula V {_yes(verdict['holds_V'])}, célula B {_yes(verdict['holds_B'])} → {verdict['label']}. "
        "Nada é declarado por este estudo; com o plano, nenhuma sombra antes da paridade consolidado × cópia ao vivo.",
        "",
        f"<!-- G100 {json.dumps(jsonable(verdict), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a `ne_points`, A)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias): AV contra A CRPS {_pct(i6['AV_A']['crps'])}, RMSE "
        f"{_pct(i6['AV_A']['rmse'])}; AVB contra A CRPS {_pct(i6['AVB_A']['crps'])}, RMSE {_pct(i6['AVB_A']['rmse'])}. "
        f"Entraria na família: AV {'sim' if verdict['family']['AV'] else 'não'}, AVB {'sim' if verdict['family']['AVB'] else 'não'}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos "
        "percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão.",
        "",
        *_std_lines(res["standard"]),
        "",
        "### Descritivas (não decidem)",
        "",
        f"AV contra A por tercil de `plan_sin_dia` (cortes {res['by_plan']['cuts'][0]:.3f} e {res['by_plan']['cuts'][1]:.3f}):",
        "",
    ]
    for name, x in res["by_plan"].items():
        if name != "cuts":
            lines.append(
                f"- {name} ({x['days']} dias): CRPS {_pct(x['crps'])}, RMSE {_pct(x['rmse'])}."
            )
    lines += [
        "",
        f"Importância no último ajuste de AV (mês {imp['month']}, {imp['n']} colunas): os 9 índices somam {100 * imp['idx_total']:.1f} %; "
        + ", ".join(
            f"`{c}` {100 * imp['plan'][c]:.1f} % (posição {imp['plan_rank'][c]})"
            for c in PLAN_COLS
        )
        + "; as oito maiores: "
        + ", ".join(f"`{c}` {100 * x:.1f} %" for c, x in imp["top"])
        + ".",
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    gate_write_result(DOC, PREREG_SHA, text)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def real_world() -> tuple[World, dict[str, Any]]:
    import standard_metrics as sm
    from ne_solar_ens import offline
    from operational_d1 import load_generation
    from recency_weights import ne_world

    from data.config import Settings

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    offline()
    sm._forbid_network()
    w = ne_world("eol")
    window, _, feats_a, dropped = union.points_frame()
    y = load_generation(Settings(), "eol")
    scale = window.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    series = plan.Serie("ne_eol", plan.ne_codes("eol"), scale)
    info = {
        "y_last": str(y.index.max()),
        "rows_prod": int(len(w["frame"])),
        "rows_points": int(len(window)),
        "dropped": int(dropped),
        "plan_files": len(list(plan.HIST_DIR.glob("*.csv.gz"))),
    }
    world = World(
        frame=w["frame"],
        feats=w["feats"],
        frame_a=window,
        feats_a=list(feats_a),
        capacity=w["capacity"],
        series=series,
    )
    return world, info


def describe() -> int:
    import standard_metrics as sm

    w, info = real_world()
    info["load_start"] = [round(x, 2) for x in os.getloadavg()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pre = run(w, arms=("P", "A"))
    eq = equality(pre)
    logger.info("equality %s", eq)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(jsonable(eq), indent=1))
        raise SystemExit(f"P or A does not reproduce its recording: {eq}")
    out = run(w)
    for k in ("P", "A"):
        pd.testing.assert_frame_equal(out["raw"][k], pre["raw"][k], check_exact=True)
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(out, (series["prog"], cut))
    verdict = gate(res, eq)
    imp = importance(w, out["fav"])
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {
                    "results": res,
                    "equality": eq,
                    "verdict": verdict,
                    "importance": imp,
                    "info": info,
                }
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        render(
            res,
            verdict,
            eq,
            imp,
            info,
            pd.Timestamp.now("UTC-03:00").date().isoformat(),
        )
    )
    logger.info("G100: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
