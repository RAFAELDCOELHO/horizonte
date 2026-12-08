#!/usr/bin/env python
"""H96a: the NE wind with the member-by-member curve (H90) and the ONS plan of D (H81).

Pre-registered in ``docs/results/ne_ens_mos_plan.md`` (section "Pré-registro", sha256
``221ec7f43609...c01a43a``, commit ddab3db, before any code). Development data only: the
gate G96 decides whether the variant becomes a shadow candidate, never a promotion.

Nothing of the three sources is rewritten: the 12 IFS ENS columns and the 4 plan
columns come from ``ne_wind_combo.source_columns`` (H76 / H81 code), the 5 ``mos_*``
from ``ne_ens_members.month_columns`` (H90, refitted for each month).

* arms: P = production, EG = P + 12 + 5 (H90a), EV = P + 12 + 4 (H82a), EGV = P + 12 +
  5 + 4 (the primary), EGVp = EGV with the 4 plan columns shuffled between issue days
  within the month, EGVm = EGV with the 5 ``mos_*`` shuffled (seed 0); production
  calibrator and the [0, SIGA capacity of D] clip on all of them;
* descriptive: NMAE / NRMSE in % of the SIGA capacity against the ONS ``val_programado``
  by cut state, through ``standard_metrics``' own functions.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts nice -n 15 \\
        python scripts/experiments/ne_ens_mos_plan.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ne_ens_members as mos
import ne_ifs_ens as ens
import ne_wind_combo as combo
import numpy as np
import pandas as pd
import plan_cut_state as plan
from algo_gate import pit_max_dev
from algo_gate import write_result as gate_write_result
from night_blend import crps_block_skill
from operational_d1 import NWP_TRAIN_START, WARMUP_START, fit_month_model, walk_forward
from sol_twostage import placebo_days

from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("ne_ens_mos_plan")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_ens_mos_plan.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_ens_mos_plan"
ARM_FILES = {
    "EG": ROOT / "data" / "processed" / "ne_ens_members" / "arm_EG.parquet",
    "EV": ROOT / "data" / "processed" / "ne_wind_combo" / "arm_EV.parquet",
}
PREREG_SHA = "221ec7f43609"

World = combo.World
ENS_COLS = combo.ENS_COLS
PLAN_COLS = combo.PLAN_COLS
MOS_COLS = mos.MOS_COLS
ALL_COLS = [*ENS_COLS, *MOS_COLS, *PLAN_COLS]
ARM_COLS = {
    "EG": [*ENS_COLS, *MOS_COLS],
    "EV": [*ENS_COLS, *PLAN_COLS],
    "EGV": ALL_COLS,
    "EGVp": ALL_COLS,
    "EGVm": ALL_COLS,
}
SHUFFLED = {"EGVp": PLAN_COLS, "EGVm": MOS_COLS}
MOS_ARMS = ("EG", "EGV", "EGVp", "EGVm")
ARMS = ("P", "EG", "EV", "EGV", "EGVp", "EGVm")
PAIRS = (
    ("EG", "P"),
    ("EV", "P"),
    ("EGV", "P"),
    ("EGVp", "P"),
    ("EGVm", "P"),
    ("EGV", "EG"),
    ("EGV", "EV"),
    ("EGV", "EGVp"),
    ("EGV", "EGVm"),
)
WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
ITEM6 = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-12"))
GAIN_MIN = 0.01
COVER = (0.77, 0.83)
POINT_ARMS = ("P", "EG", "EV", "EGV")


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def run(world: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Raw and delivered arms, the frame with the 21 columns (``mos_*`` of each row's
    scored month) and the curve diagnostics."""
    e, p, has = combo.source_columns(world)
    fev = combo.combine(world.frame, e, p)
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    if "EV" in arms:
        raws["EV"] = walk_forward(fev, [*world.feats, *ARM_COLS["EV"]], NWP_TRAIN_START)
    wanted = [a for a in MOS_ARMS if a in arms]
    scored = pd.DataFrame(np.nan, index=fev.index, columns=MOS_COLS)
    diags: list[dict[str, Any]] = []
    if wanted:
        wind = mos.member_winds(ens.member_speeds(world.raw), world.frame)
        parts: dict[str, list[pd.DataFrame]] = {a: [] for a in wanted}
        last = fev["issue_date"].max().to_period("M").to_timestamp()
        for month in pd.date_range(WARMUP_START, last, freq="MS"):
            is_test = fev["issue_date"].dt.to_period("M") == month.to_period("M")
            if not is_test.any():
                continue
            cols, diag = mos.month_columns(fev, wind, month)
            diags.append(diag)
            fm = fev.copy()
            fm[MOS_COLS] = cols
            scored.loc[is_test] = cols[is_test.to_numpy()]
            for a in wanted:
                frame_a = placebo_days(fm, SHUFFLED[a]) if a in SHUFFLED else fm
                model = fit_month_model(
                    frame_a, [*world.feats, *ARM_COLS[a]], NWP_TRAIN_START, month
                )
                test = frame_a[is_test]
                parts[a].append(pd.concat([test, model.predict(test)], axis=1))
            logger.info(
                "  %s: test %d, curve %s", month.date(), int(is_test.sum()), diag
            )
        raws.update({a: pd.concat(v) for a, v in parts.items()})
    return {
        "fe": pd.concat([fev, scored], axis=1),
        "has_plan": has,
        "raw": raws,
        "diags": diags,
        "arms": {k: ens.deliver(r, world.capacity) for k, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    if len(y[s]) < 2:
        return {"rmse": [float("nan")] * 3, "crps": [float("nan")] * 3}
    return {
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
        "crps": list(crps_block_skill(crps[a][s], crps[ref][s], days[s])),
    }


def scored_mask(arms: dict[str, pd.DataFrame]) -> np.ndarray:
    p = arms["P"]
    ok = (
        (p["issue_date"] >= WINDOW[0]) & (p["issue_date"] <= WINDOW[1])
    ).to_numpy() & p["y"].notna().to_numpy()
    for a in arms.values():
        assert a.index.equals(p.index)
        for c in ("q0.5", "conf_lo", "conf_hi"):
            ok &= np.isfinite(a[c].to_numpy(float))
        ok &= np.isfinite(a.attrs["dense"]).all(axis=1)
    return ok


def evaluate(out: dict[str, Any], ons: dict[str, Any] | None = None) -> dict[str, Any]:
    arms = out["arms"]
    p = arms["P"]
    ok = scored_mask(arms)
    y = p["y"].to_numpy(float)[ok]
    days = p["issue_date"].to_numpy()[ok]
    q50 = {k: a["q0.5"].to_numpy(float)[ok] for k, a in arms.items()}
    crps = {k: crps_dense_per_obs(y, a.attrs["dense"][ok]) for k, a in arms.items()}
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(ok.sum()),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "pairs": {f"{a}_{r}": _gains(y, days, q50, crps, a, r) for a, r in PAIRS},
    }
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            "days": int(len(np.unique(days[d.year == yr]))),
            **{
                f"{a}_{r}": _gains(y, days, q50, crps, a, r, np.asarray(d.year == yr))
                for a, r in PAIRS
            },
        }
        for yr in (2025, 2026)
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "hours": int(s6.sum()),
        **{
            f"EGV_{r}": _gains(y, days, q50, crps, "EGV", r, s6)
            for r in ("EG", "EV", "P")
        },
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, a in arms.items():
        lo, hi = a["conf_lo"].to_numpy(float)[ok], a["conf_hi"].to_numpy(float)[ok]
        res["coverage"][k] = float(np.mean((y >= lo) & (y <= hi)))
        res["below"][k] = float(np.mean(y <= q50[k]))
        res["width"][k] = float(np.mean(hi - lo))
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, a.attrs["dense"][ok])))
    fe = out["fe"].reindex(p.index)
    sd = fe["plan_sin_dia"].to_numpy(float)[ok]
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
                **_gains(y, days, q50, crps, "EGV", "EG", s),
            }
    full = out["fe"]
    in_win = (full["issue_date"] >= WINDOW[0]) & (full["issue_date"] <= WINDOW[1])
    no_run = full[ENS_COLS].isna().all(axis=1).groupby(full["issue_date"]).all()
    no_plan = ~out["has_plan"].astype(bool)
    win_days = pd.DatetimeIndex(full.loc[in_win, "issue_date"].unique())
    res["missing"] = {
        "no_run_days": int(no_run.reindex(win_days).fillna(True).sum()),
        "no_plan_days": int(no_plan.reindex(win_days).fillna(True).sum()),
        "scored_hours_no_plan": int((~fin).sum()),
    }
    res["curve_last"] = out["diags"][-1] if out["diags"] else {}
    res["vs_ons"] = ons
    return res


def importance(world: World, out: dict[str, Any]) -> dict[str, Any]:
    """Gain share of the 21 columns in EGV's last monthly fit (the three quantile boosters
    summed), refitted on that month's frame exactly as ``run`` fits it."""
    fev = out["fe"].drop(columns=MOS_COLS)
    last = fev["issue_date"].max().to_period("M").to_timestamp()
    wind = mos.member_winds(ens.member_speeds(world.raw), world.frame)
    cols, _ = mos.month_columns(fev, wind, last)
    fm = fev.copy()
    fm[MOS_COLS] = cols
    feats = [*world.feats, *ALL_COLS]
    model = fit_month_model(fm, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for m in model._models.values():
        gain += m.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=lambda c: share[c], reverse=True)
    return {
        "month": str(last.date()),
        "n": len(feats),
        "ens_total": float(sum(share[c] for c in ENS_COLS)),
        "mos_total": float(sum(share[c] for c in MOS_COLS)),
        "plan_total": float(sum(share[c] for c in PLAN_COLS)),
        "top": [(c, share[c]) for c in ranked[:8]],
    }


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    """G96 items 1-8 for EGV; ``family``: G96 holds and the four limits (CRPS and RMSE of
    EGV against EG and EV) of the 2026 cut are above 0."""
    pr, by = res["pairs"], res["by_year"]
    lo, hi = COVER
    items = {
        "1_crps_vs_EG": pr["EGV_EG"]["crps"][0] >= GAIN_MIN
        and pr["EGV_EG"]["crps"][1] > 0,
        "2_vs_EV": pr["EGV_EV"]["crps"][1] > 0,
        "3_placebo_plan": pr["EGV_EGVp"]["crps"][1] > 0,
        "4_placebo_mos": pr["EGV_EGVm"]["crps"][1] > 0,
        "5_years": by["2025"]["EGV_EG"]["crps"][0] > 0
        and by["2026"]["EGV_EG"]["crps"][0] >= 0
        and all(by[k]["EGV_EV"]["crps"][0] >= 0 for k in ("2025", "2026")),
        "6_rmse": pr["EGV_EG"]["rmse"][0] >= 0 and pr["EGV_EV"]["rmse"][0] >= 0,
        "7_calib": lo <= res["coverage"]["EGV"] <= hi
        and res["pit_dev"]["EGV"] <= res["pit_dev"]["P"] + 0.01,
        "8_equality": bool(eq["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    i6 = res["item6"]
    return {
        "items": items,
        "holds": holds,
        "family": bool(
            holds
            and all(
                i6[f"EGV_{r}"][m][1] > 0 for r in ("EG", "EV") for m in ("crps", "rmse")
            )
        ),
    }


# --------------------------------------------------------------------------- #
# Standard metrics against the ONS val_programado (descriptive, H89's functions)
# --------------------------------------------------------------------------- #


def ons_rows(
    arms: dict[str, pd.DataFrame],
    ok: np.ndarray,
    prog: pd.Series,
    cut: pd.Series,
    cap: np.ndarray,
) -> pd.DataFrame:
    """The scored rows with y, the SIGA capacity of the target date, the q50 of each arm,
    the ONS ``val_programado`` and the cut state of the target hour."""
    import standard_metrics as sm

    p = arms["P"]
    tt = pd.DatetimeIndex(p["target_time"])[ok]
    rows = pd.DataFrame(
        {
            "day": p["issue_date"].to_numpy()[ok],
            "y": p["y"].to_numpy(float)[ok],
            "cap": np.asarray(cap, float)[ok],
            **{k: arms[k]["q0.5"].to_numpy(float)[ok] for k in POINT_ARMS},
            "prog": prog.reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    rows["cut_state"] = sm.cut_state(rows["cut"], rows["cap"])
    return rows


def vs_ons(rows: pd.DataFrame) -> dict[str, Any]:
    """``standard_metrics.score`` (NMAE / NRMSE of capacity, 7-day block CIs of EGV - ONS
    and EGV - EG) on all hours and per cut state, rows with the ONS only."""
    import standard_metrics as sm

    methods = [*POINT_ARMS, "prog"]
    pairs = [("EGV", "prog"), ("EGV", "EG"), ("P", "prog")]
    none = np.empty((len(rows), 0))
    out: dict[str, Any] = {"todas": sm.score(rows, none, methods, 1.0, pairs=pairs)}
    for state in ("com", "sem"):
        sel = (rows["cut_state"] == state).to_numpy()
        out[state] = sm.score(rows[sel], none[sel], methods, 1.0, pairs=pairs)
    out["horas"] = {
        k: int((rows["cut_state"] == k).sum()) for k in ("com", "sem", "desconhecido")
    }
    return out


# --------------------------------------------------------------------------- #
# Equality (item 8)
# --------------------------------------------------------------------------- #


def equality(
    p_raw: pd.DataFrame,
    arms: dict[str, pd.DataFrame],
    cache_p: pd.DataFrame,
    files: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    eq = {
        "P": plan.equality_with_tol(p_raw, cache_p),
        "EG": combo.arm_equality(arms["EG"], files["EG"]),
        "EV": combo.arm_equality(arms["EV"], files["EV"]),
    }
    eq["ok"] = all(eq[k]["ok"] for k in ("P", "EG", "EV"))
    eq["max_abs"] = max(eq[k]["max_abs"] for k in ("P", "EG", "EV"))
    return eq


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _pp(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} pp [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


ITEM_TEXT = {
    "1_crps_vs_EG": "1 (CRPS contra EG ≥ 1 % e IC > 0)",
    "2_vs_EV": "2 (contra EV com IC > 0)",
    "3_placebo_plan": "3 (contra EGVp com IC > 0)",
    "4_placebo_mos": "4 (contra EGVm com IC > 0)",
    "5_years": "5 (contra EG > 0 em 2025 e ≥ 0 em 2026; contra EV ≥ 0 nos dois)",
    "6_rmse": "6 (RMSE do q50 contra EG e EV ≥ 0)",
    "7_calib": "7 (cobertura 0,80 ± 0,03 e PIT ≤ P + 0,01)",
    "8_equality": "8 (igualdade)",
}


def _ons_lines(v: dict[str, Any] | None) -> list[str]:
    if not v:
        return [
            "Sem o `val_programado` nas linhas pontuadas: esta descritiva fica sem número."
        ]
    lines = [
        "| horas | n horas (dias) | NMAE P | NMAE EG | NMAE EV | NMAE EGV | NMAE ONS prog | EGV − ONS (NMAE) | EGV − EG (NMAE) | NRMSE EGV | NRMSE ONS | EGV − ONS (NRMSE) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in (("todas", "todas"), ("com", "com corte"), ("sem", "sem corte")):
        s = v.get(key)
        if not s:
            lines.append(f"| {label} | 0 | — | — | — | — | — | — | — | — | — | — |")
            continue
        pt, ci = s["point"], s["ci"] or {}
        diff = ci.get("EGV-prog", {})
        dg = ci.get("EGV-EG", {})
        lines.append(
            f"| {label} | {s['n_hours']} ({s['n_days']}) | "
            + " | ".join(
                f"{100 * pt[m]['nmae_cap']:.2f} %" for m in (*POINT_ARMS, "prog")
            )
            + f" | {_pp(diff['nmae']) if diff else '—'} | {_pp(dg['nmae']) if dg else '—'} | "
            f"{100 * pt['EGV']['nrmse_cap']:.2f} % | {100 * pt['prog']['nrmse_cap']:.2f} % | {_pp(diff['nrmse']) if diff else '—'} |"
        )
    h = v["horas"]
    lines += [
        "",
        f'Horas por estado de corte nas linhas pontuadas com o ONS: com {h["com"]}, sem {h["sem"]}, sem dado de corte {h["desconhecido"]} (só entram em "todas").',
    ]
    return lines


def render(
    res: dict, verdict: dict, eq: dict, imp: dict, info: dict, today: str
) -> str:  # noqa: PLR0915
    pr, by, i6 = res["pairs"], res["by_year"], res["item6"]
    ms, cl = res["missing"], res["curve_last"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_ens_mos_plan.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G96), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.",
        "",
        f"Insumos: o quadro de produção da eólica do NE (GFS + IFS + ICON, caches de NWP lidos offline), o realizado de "
        f"`data/raw/ons/ne_eol` (até {info['y_last']}), o IFS ENS de `data/raw/ifs_ens/runs/` ({info['runs']} corridas 00 UTC de "
        f"{info['first_run']} a {info['last_run']}, {info['members']} membros), o plano de corte do ONS do consolidado "
        f"(`data/raw/ons_programacao/xprev/`, {info['plan_files']} arquivos), a capacidade SIGA do dia de emissão e o calibrador "
        "`mondrian_median_aci`. Os testes de vazamento do pré-registro (`tests/experiments/test_ne_ens_mos_plan.py`) passaram, "
        "vistos vermelhos antes e verdes depois, antes deste número.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade (item 8), tolerância 0:** P contra o cache de produção: {eq['P']['rows']} linhas, {eq['P']['missing']} faltantes, "
        f"maior |Δq50| {eq['P']['max_abs']:.2e} MW; EG contra `arm_EG.parquet` da H90a: {eq['EG']['rows_common']} linhas em comum, "
        f"maior |Δq50| {eq['EG']['max_abs']:.2e} MW (conf_lo {eq['EG']['conf_lo']:.1e}, conf_hi {eq['EG']['conf_hi']:.1e}); EV contra "
        f"`arm_EV.parquet` da H82a: {eq['EV']['rows_common']} linhas em comum, maior |Δq50| {eq['EV']['max_abs']:.2e} MW (conf_lo "
        f"{eq['EV']['conf_lo']:.1e}, conf_hi {eq['EV']['conf_hi']:.1e}) → {'reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias de emissão ({res['first_day']}..{res['last_day']}), as mesmas nos seis braços.",
        f"- Dias da janela sem a corrida do IFS ENS: {ms['no_run_days']}; sem o plano de D: {ms['no_plan_days']}; horas pontuadas sem o plano: {ms['scored_hours_no_plan']}.",
        "",
        "### Portão G96",
        "",
        "Ganho = 1 − CRPS_braço / CRPS_ref (CRPS completo, 99 níveis, distribuição alinhada e recortada) ou 1 − RMSE_braço / "
        "RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). PIT = desvio máximo do histograma de 10 "
        "classes para 0,10.",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| P | {res['crps']['P']:.1f} | {res['rmse']['P']:.1f} | — | — | {res['coverage']['P']:.3f} | {res['width']['P']:.0f} | "
        f"{res['below']['P']:.3f} | {res['pit_dev']['P']:.4f} |",
    ]
    for k in ARMS[1:]:
        lines.append(
            f"| {k} | {res['crps'][k]:.1f} | {res['rmse'][k]:.1f} | {_pct(pr[f'{k}_P']['crps'])} | {_pct(pr[f'{k}_P']['rmse'])} | "
            f"{res['coverage'][k]:.3f} | {res['width'][k]:.0f} | {res['below'][k]:.3f} | {res['pit_dev'][k]:.4f} |"
        )
    lines += [
        "",
        "EGV contra cada referência (CRPS completo; RMSE do q50), total e por ano:",
        "",
        "| referência | CRPS total | RMSE total | CRPS 2025 | CRPS 2026 |",
        "|---|---|---|---|---|",
    ]
    for r in ("EG", "EV", "EGVp", "EGVm", "P"):
        k = f"EGV_{r}"
        lines.append(
            f"| {r} | {_pct(pr[k]['crps'])} | {_pct(pr[k]['rmse'])} | {_pct(by['2025'][k]['crps'])} | {_pct(by['2026'][k]['crps'])} |"
        )
    lines += [
        "",
        f"({by['2025']['days']} dias em 2025 e {by['2026']['days']} em 2026.)",
        "",
        "Itens de EGV: "
        + "; ".join(f"{ITEM_TEXT[k]} {_yes(v)}" for k, v in verdict["items"].items())
        + ".",
        "",
        "**Resultado de G96:** "
        + (
            "**vale**: a variante EGV é **candidata a sombra** `ne_wind_full` (declarar é decisão do Tier 1, por commit à parte, "
            "com o seu próprio registro prospectivo e as condições de start das fontes ao vivo)."
            if verdict["holds"]
            else "**não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada."
        ),
        "",
        f"<!-- G96 {json.dumps({'holds': verdict['holds'], 'items': verdict['items'], 'family': verdict['family']})} -->",
        "",
        "### Checagem do item 6 da política (família de Holm)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias, {i6['hours']} horas), EGV contra EG: CRPS "
        f"{_pct(i6['EGV_EG']['crps'])}, RMSE {_pct(i6['EGV_EG']['rmse'])}; contra EV: CRPS {_pct(i6['EGV_EV']['crps'])}, RMSE "
        f"{_pct(i6['EGV_EV']['rmse'])}; contra P (descritivo): CRPS {_pct(i6['EGV_P']['crps'])}. "
        + (
            "G96 vale e os quatro limites inferiores ficam acima de 0: entraria na família."
            if verdict["family"]
            else "A entrada pede G96 e os quatro limites inferiores > 0; não se cumpre: seria descritiva (`family = false`)."
        ),
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo, nas horas pontuadas que têm o `val_programado`; corte = corte "
        "do NE na hora-alvo > 1 % da capacidade. Diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = "
        "EGV erra menos). O `val_programado` sai cerca de 7 h depois da emissão das 13:00 e carrega informação que a emissão não tem.",
        "",
        *_ons_lines(res["vs_ons"]),
        "",
        "### Descritivas (não decidem)",
        "",
        f"Ganho de EGV contra EG por tercil de `plan_sin_dia` nas horas pontuadas (cortes {res['by_plan']['cuts'][0]:.3f} e "
        f"{res['by_plan']['cuts'][1]:.3f}):",
        "",
    ]
    for name, v in res["by_plan"].items():
        if name != "cuts":
            lines.append(
                f"- {name} ({v['days']} dias): CRPS {_pct(v['crps'])}, RMSE {_pct(v['rmse'])}."
            )
    eg, ev, egv = (pr[f"{k}_P"]["crps"][0] for k in ("EG", "EV", "EGV"))
    lines += [
        "",
        f"Aditividade (ganho pontual de CRPS contra P): EG {100 * eg:+.2f} %, EV {100 * ev:+.2f} %, EGV {100 * egv:+.2f} %.",
        "",
        f"Curva do último mês ({cl.get('month', '—')}): RMSE de `mos_mean` contra `y / scale` dentro da amostra "
        f"{cl.get('rmse_in', float('nan')):.4f}, fora da dobra {cl.get('rmse_oof', float('nan')):.4f}.",
        "",
        f"Importância (ganho, somado nos três quantis) no último ajuste de EGV (mês {imp['month']}, {imp['n']} colunas): as 12 do IFS "
        f"ENS somam {100 * imp['ens_total']:.1f} %, as 5 `mos_*` {100 * imp['mos_total']:.1f} %, as 4 do plano "
        f"{100 * imp['plan_total']:.1f} %; as oito maiores: "
        + ", ".join(f"`{c}` {100 * x:.1f} %" for c, x in imp["top"])
        + ".",
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    """``algo_gate.write_result`` on this doc (sha of the pre-registration checked)."""
    gate_write_result(DOC, PREREG_SHA, text)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def real_world() -> tuple[World, dict[str, Any]]:
    from ne_solar_ens import offline

    offline()
    return combo.real_world()


def ons_reference(arms: dict[str, pd.DataFrame], ok: np.ndarray) -> dict[str, Any]:
    import standard_metrics as sm

    series, cut, _ = sm.ne_ons("eol")
    cap = sm.siga_capacity(arms["P"]["target_time"], "eol")
    return vs_ons(ons_rows(arms, ok, series["prog"], cut, cap))


def describe() -> int:
    world, info = real_world()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_raw = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    cache_p = pd.read_parquet(ens.CACHE_P)
    eq_p = plan.equality_with_tol(p_raw, cache_p)
    logger.info("P equality %s", eq_p)
    if not eq_p["ok"]:
        raise SystemExit(f"P does not reproduce the production cache: {eq_p}")
    pre = run(world, arms=("EG", "EV"))
    eq = equality(
        p_raw,
        {**pre["arms"]},
        cache_p,
        {k: pd.read_parquet(f) for k, f in ARM_FILES.items()},
    )
    logger.info("equality %s", eq)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(eq, indent=1, default=float))
        raise SystemExit(f"P, EG or EV does not reproduce its recording: {eq}")
    out = run(world)
    pd.testing.assert_frame_equal(out["raw"]["P"], p_raw, check_exact=True)
    for k in ("EG", "EV"):
        pd.testing.assert_frame_equal(out["raw"][k], pre["raw"][k], check_exact=True)
    res = evaluate(out, ons_reference(out["arms"], scored_mask(out["arms"])))
    verdict = gate(res, eq)
    imp = importance(world, out)
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    out["fe"][["issue_date", "hour", *ALL_COLS]].to_parquet(OUT_DIR / "cols.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            {
                "results": res,
                "equality": eq,
                "verdict": verdict,
                "importance": imp,
                "diags": out["diags"],
                "info": info,
            },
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
    logger.info("G96: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
