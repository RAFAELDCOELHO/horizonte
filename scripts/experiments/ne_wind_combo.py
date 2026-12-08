#!/usr/bin/env python
"""H82a: the NE wind with the 12 IFS ENS columns (H76) and the 4 ONS plan-cut columns
(H81) together (shadow ``ne_wind_combo``, arm EV).

Pre-registered in ``docs/results/ne_wind_combo.md`` (section "Pré-registro", sha256
``6e713878abff...e9623``, commit 1ae26ce, before any code); the readings the text left
to the code are in its "Desvio do pré-registro" section, committed before any number.
Development data only: the gate G82 decides whether the combination becomes a shadow,
never a promotion.

Nothing of the two sources is rewritten: the 12 columns come from ``ne_ifs_ens`` and
the 4 from ``plan_cut_state`` (imported); this study only joins them.

* arms (production recipe, ``operational_d1.walk_forward`` + the production delivery):
  P = production, E = P + the 12 IFS ENS columns, V = P + the 4 plan columns,
  EV = P + the 16 columns, EVp = EV with the 16 columns permuted between issue days
  within each calendar month (one permutation for the 16 columns and the 24 hours,
  seed 0);
* gate G82: seven items, EV against P, E and V (full CRPS, 7-day block CI), the q50
  RMSE, both years, the placebo, the 80 % coverage and the bit-for-bit equality of P, E
  and V with the production cache and the arms of the H76a and H81a.

    PYTHONPATH=src:scripts python scripts/experiments/ne_wind_combo.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ne_ifs_ens as ens
import numpy as np
import pandas as pd
import plan_cut_state as plan
from night_blend import crps_block_skill
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward
from sol_twostage import placebo_days, prereg_sha
from strong_baseline import ALPHA_PRIMARY

from evaluation.probabilistic import crps_dense_per_obs
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("ne_wind_combo")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_wind_combo.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_wind_combo"
STRONG_DIR = ROOT / "data" / "processed" / "strong_baseline"
ARM_FILES = {
    "E": ROOT / "data" / "processed" / "ne_ifs_ens" / "arm_E.parquet",
    "V": ROOT / "data" / "processed" / "plan_cut_state" / "arm_ne_eol_V.parquet",
}
GATE_FILES = {
    "E": ROOT / "data" / "processed" / "ne_ifs_ens" / "gate.json",
    "V": ROOT / "data" / "processed" / "plan_cut_state" / "gate.json",
}
PREREG_SHA = "6e713878abff"
HEADER = "## Resultado"
DEVIATION = "## Desvio do pré-registro"

ENS_COLS = ens.ENS_COLS
PLAN_COLS = plan.COLS
EV_COLS = [*ENS_COLS, *PLAN_COLS]
SD_COLS = ens.SD_COLS
ARMS = ("P", "E", "V", "EV", "EVp")
WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
ITEM6 = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-12"))
GAIN_MIN = 0.02
COVER = (0.77, 0.83)
EQ_COLS = ("q0.5", "q0.1", "q0.9", "conf_lo", "conf_hi")  # q0.5 is the registered one


@dataclass
class World:
    """``frame``/``feats``: the production NE wind D+1 frame (archive-gap rows dropped)
    and feature list; ``raw``: the stored IFS ENS; ``capacity``: SIGA NE wind MW by issue
    day (the clip); ``series``: the NE wind points of the plan and the ``scale``."""

    frame: pd.DataFrame
    feats: list[str]
    raw: pd.DataFrame
    capacity: pd.Series
    series: plan.Serie


# --------------------------------------------------------------------------- #
# The 16 columns and the arms
# --------------------------------------------------------------------------- #


def combine(
    frame: pd.DataFrame, ens_cols: pd.DataFrame, plan_cols: pd.DataFrame
) -> pd.DataFrame:
    """The production frame with the 12 IFS ENS columns and then the 4 plan columns
    joined by (issue day, hour) by the sources' own ``attach``; the rows, their order
    and the index are the frame's, the names of the 16 are new and the keys unique."""
    if len(set(EV_COLS)) != 16 or set(EV_COLS) & set(frame.columns):
        raise ValueError(
            "the 16 column names collide with each other or with the frame"
        )
    for name, cols in (("IFS ENS", ens_cols), ("plan", plan_cols)):
        if cols.duplicated(["issue_date", "hour"]).any():
            raise ValueError(f"{name} columns repeat a (issue day, hour) key")
    out = plan.attach(ens.attach(frame, ens_cols), plan_cols)
    if len(out) != len(frame) or not out.index.equals(frame.index):
        raise ValueError("the join changed the rows of the production frame")
    return out


def placebo(frame: pd.DataFrame) -> pd.DataFrame:
    """EVp: the 16 columns of every (issue day, hour) from the same hour of one donor day
    of the same month; one permutation (seed 0) for all 16 columns and 24 hours."""
    return placebo_days(frame, EV_COLS)


def source_columns(
    world: World,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """The 12 IFS ENS columns (run of D, leads 27..51 h) and the 4 plan columns (plan of
    D) of every issue day of the frame, by the sources' own constructors; ``has_plan``:
    whether the day had a valid plan file."""
    days = list(pd.DatetimeIndex(sorted(world.frame["issue_date"].unique())))
    e = ens.ens_features(ens.member_speeds(world.raw), world.frame)
    cols, has = plan.plan_columns(days, {world.series.id: world.series})
    return e, cols[world.series.id], has


def run(world: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Raw and delivered arms, the 16 columns and the frame that carries them."""
    e, p, has = source_columns(world)
    fev = combine(world.frame, e, p)
    frames = {
        "E": (ens.attach(world.frame, e), [*world.feats, *ENS_COLS]),
        "V": (plan.attach(world.frame, p), [*world.feats, *PLAN_COLS]),
        "EV": (fev, [*world.feats, *EV_COLS]),
        "EVp": (placebo(fev), [*world.feats, *EV_COLS]),
    }
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    for k, (data, feats) in frames.items():
        if k in arms:
            raws[k] = walk_forward(data, feats, NWP_TRAIN_START)
    return {
        "ens": e,
        "plan": p,
        "has_plan": has,
        "fev": fev,
        "raw": raws,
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


def _vs(y, days, q50, crps, a: str, refs: Sequence[str], sel=None) -> dict:  # noqa: ANN001
    return {r: _gains(y, days, q50, crps, a, r, sel) for r in refs}


def importance(world: World, fev: pd.DataFrame) -> dict[str, Any]:
    """Gain share of the 16 columns in EV's last monthly fit (the three quantile boosters
    summed); the fit is ``fit_month_model`` of the last month, as in ``walk_forward``."""
    last = fev["issue_date"].max().to_period("M").to_timestamp()
    feats = [*world.feats, *EV_COLS]
    model = fit_month_model(fev, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for m in model._models.values():
        gain += m.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=lambda c: share[c], reverse=True)
    return {
        "month": str(last.date()),
        "n": len(feats),
        "ens_total": float(sum(share[c] for c in ENS_COLS)),
        "plan_total": float(sum(share[c] for c in PLAN_COLS)),
        "cols": {c: share[c] for c in EV_COLS},
        "rank": {c: 1 + ranked.index(c) for c in EV_COLS},
        "top": [(c, share[c]) for c in ranked[:8]],
    }


def vs_reference(
    out: dict[str, Any],
    ref: pd.DataFrame,
    capacity: pd.Series,
    ok: np.ndarray,
    arms: Sequence[str] = ("P", "E", "V", "EV"),
) -> dict[str, Any] | None:
    """H57's R (linear quantile regression per hour) scored like the arms: its quantiles go
    through the production calibrator and the [0, capacity] clip (descriptive). ``None``
    when it does not cover the scored rows."""
    p = out["arms"]["P"]
    keyed = p[["issue_date", "hour", "target_time", "y"]].merge(
        ref[["issue_date", "hour", *ens.Q]], on=["issue_date", "hour"], how="left"
    )
    keyed.index = p.index
    if not keyed[ens.Q].notna().all(axis=1)[ok].all():
        return None
    r = ens.deliver(keyed, capacity)
    if not np.isfinite(r.attrs["dense"][ok]).all():
        return None
    y, days = p["y"].to_numpy(float)[ok], p["issue_date"].to_numpy()[ok]
    rq = r["q0.5"].to_numpy(float)[ok]
    cr = crps_dense_per_obs(y, r.attrs["dense"][ok])
    return {
        k: {
            "rmse": list(
                block_bootstrap_skill(
                    y, out["arms"][k]["q0.5"].to_numpy(float)[ok], rq, days
                )
            ),
            "crps": list(
                crps_block_skill(
                    crps_dense_per_obs(y, out["arms"][k].attrs["dense"][ok]), cr, days
                )
            ),
        }
        for k in arms
    }


def evaluate(
    out: dict[str, Any],
    imp: dict[str, Any] | None = None,
    ref: pd.DataFrame | None = None,
    capacity: pd.Series | None = None,
) -> dict[str, Any]:  # noqa: PLR0915
    arms = out["arms"]
    p = arms["P"]
    in_window = (
        (p["issue_date"] >= WINDOW[0]) & (p["issue_date"] <= WINDOW[1])
    ).to_numpy() & p["y"].notna().to_numpy()
    ok = in_window.copy()
    for a in arms.values():
        assert a.index.equals(p.index)
        ok &= np.isfinite(a["q0.5"].to_numpy(float))
        ok &= np.isfinite(a.attrs["dense"]).all(axis=1)
    y = p["y"].to_numpy(float)[ok]
    days = p["issue_date"].to_numpy()[ok]
    q50 = {k: a["q0.5"].to_numpy(float)[ok] for k, a in arms.items()}
    crps = {k: crps_dense_per_obs(y, a.attrs["dense"][ok]) for k, a in arms.items()}
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(ok.sum()),
        "dropped_hours": int(in_window.sum() - ok.sum()),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "vs_P": {
            k: _gains(y, days, q50, crps, k, "P") for k in ("E", "V", "EV", "EVp")
        },
        "EV_vs": _vs(y, days, q50, crps, "EV", ["P", "E", "V", "EVp"]),
    }
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            "days": int(len(np.unique(days[d.year == yr]))),
            "vs_P": {
                k: _gains(y, days, q50, crps, k, "P", d.year == yr)
                for k in ("E", "V", "EV", "EVp")
            },
            "EV_vs": _vs(
                y, days, q50, crps, "EV", ["P", "E", "V", "EVp"], d.year == yr
            ),
        }
        for yr in (2025, 2026)
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "hours": int(s6.sum()),
        "EV_vs": _vs(y, days, q50, crps, "EV", ["P", "E", "V"], s6),
    }
    blk = p["hour"].to_numpy(int)[ok] // 6
    res["coverage"], res["below"], res["width"] = {}, {}, {}
    for k, a in arms.items():
        lo, hi = a["conf_lo"].to_numpy(float)[ok], a["conf_hi"].to_numpy(float)[ok]
        per = {
            "coverage": (y >= lo) & (y <= hi),
            "below": y <= q50[k],
            "width": hi - lo,
        }
        for name, v in per.items():
            res[name][k] = [float(v.mean())] + [
                float(v[blk == b].mean()) if (blk == b).any() else float("nan")
                for b in range(4)
            ]
    fev = out["fev"].reindex(p.index)
    # by tercile of the forecast spread (mean ens_sd of the three sites over the day)
    spread = fev.groupby("issue_date")[SD_COLS].mean().mean(axis=1)
    sp_days = spread.reindex(pd.DatetimeIndex(np.unique(days))).dropna()
    t1, t2 = np.quantile(sp_days.to_numpy(), [1 / 3, 2 / 3])
    sp = spread.reindex(d).to_numpy(float)
    res["by_spread"] = _terciles(
        y, days, q50, crps, sp, (t1, t2), "baixa", "média", "alta"
    )
    res["by_spread"]["cuts"] = [float(t1), float(t2)]
    # by tercile of plan_sin_dia (over the scored hours)
    sd = fev["plan_sin_dia"].to_numpy(float)[ok]
    fin = np.isfinite(sd)
    c1, c2 = np.quantile(sd[fin], [1 / 3, 2 / 3])
    res["by_plan"] = _terciles(
        y, days, q50, crps, sd, (c1, c2), "baixo", "médio", "alto"
    )
    res["by_plan"]["cuts"] = [float(c1), float(c2)]
    # source availability
    res["missing"] = _missing(out, fev, ok)
    res["importance"] = imp
    res["vs_R"] = (
        vs_reference(out, ref, capacity, ok)
        if ref is not None and capacity is not None
        else None
    )
    return res


def _terciles(y, days, q50, crps, v, cuts, low: str, mid: str, high: str) -> dict:  # noqa: ANN001
    t1, t2 = cuts
    res: dict[str, Any] = {}
    for name, s in (
        (low, v <= t1),
        (mid, (v > t1) & (v <= t2)),
        (high, v > t2),
        ("sem fonte", ~np.isfinite(v)),
    ):
        if s.sum() > 0:
            res[name] = {
                "days": int(len(np.unique(days[s]))),
                **_gains(y, days, q50, crps, "EV", "P", s),
            }
    return res


def _missing(out: dict[str, Any], fev: pd.DataFrame, ok: np.ndarray) -> dict[str, Any]:
    """Issue days without the IFS ENS run, without the plan, and without both."""
    full = out["fev"]
    no_run = full[ENS_COLS].isna().all(axis=1).groupby(full["issue_date"]).all()
    no_plan = ~out["has_plan"].astype(bool)
    days = pd.DatetimeIndex(no_run.index)
    inwin = (days >= WINDOW[0]) & (days <= WINDOW[1])
    both = no_run & no_plan.reindex(no_run.index).fillna(True)
    scored = fev[ok]
    return {
        "window_days": int(inwin.sum()),
        "no_run_window": int(no_run[inwin].sum()),
        "no_plan_window": int(no_plan.reindex(no_run.index)[inwin].sum()),
        "no_both_window": int(both[inwin].sum()),
        "scored_hours_no_run": int(scored[ENS_COLS].isna().all(axis=1).sum()),
        "scored_hours_no_plan": int(scored[PLAN_COLS].isna().all(axis=1).sum()),
        "partial_ens_rows": int(
            (
                full[ENS_COLS].isna().any(axis=1) & ~full[ENS_COLS].isna().all(axis=1)
            ).sum()
        ),
        "no_run_days": [str(x.date()) for x in days[no_run.to_numpy() & inwin]],
        "no_plan_days": [
            str(x.date())
            for x in days[no_plan.reindex(no_run.index).to_numpy() & inwin]
        ],
    }


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    """G82 items 1-7 for EV; ``family``: G82 holds and the six limits (CRPS and RMSE of EV
    against P, E and V) of the 2026 cut are above 0."""
    g, by = res["EV_vs"], res["by_year"]
    lo, hi = COVER
    items = {
        "1_crps_vs_P": bool(g["P"]["crps"][0] >= GAIN_MIN and g["P"]["crps"][1] > 0),
        "2_vs_sources": bool(g["E"]["crps"][1] > 0 and g["V"]["crps"][1] > 0),
        "3_rmse_vs_P": bool(g["P"]["rmse"][1] > 0),
        "4_years": bool(
            all(by[k]["EV_vs"]["P"]["crps"][0] > 0 for k in ("2025", "2026"))
        ),
        "5_placebo": bool(g["EVp"]["crps"][1] > 0),
        "6_cover": bool(lo <= res["coverage"]["EV"][0] <= hi),
        "7_equality": bool(eq["ok"]),
    }
    holds = all(items.values())
    i6 = res["item6"]["EV_vs"]
    return {
        "items": items,
        "holds": holds,
        "family": bool(
            holds
            and all(i6[r][m][1] > 0 for r in ("P", "E", "V") for m in ("crps", "rmse"))
        ),
    }


# --------------------------------------------------------------------------- #
# Equality with the caches and the arms of the H76a and H81a (item 7)
# --------------------------------------------------------------------------- #


def arm_equality(arm: pd.DataFrame, file: pd.DataFrame) -> dict[str, Any]:
    """The delivered arm against a recorded arm on the (issue day, hour) rows they share:
    the largest absolute difference of q0.5 (the registered one) and of the other
    columns, a one-sided NaN counting as infinite; tolerance exactly 0."""
    keys = ["issue_date", "hour"]
    m = arm[[*keys, *EQ_COLS]].merge(
        file[[*keys, *EQ_COLS]], on=keys, how="inner", suffixes=("_s", "_f")
    )
    out: dict[str, Any] = {
        "rows_common": int(len(m)),
        "rows_only_study": int(len(arm) - len(m)),
        "rows_only_file": int(len(file) - len(m)),
    }
    for c in EQ_COLS:
        a, b = m[f"{c}_s"].to_numpy(float), m[f"{c}_f"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        d = np.where(both_nan, 0.0, np.abs(a - b))
        d = np.where(np.isnan(d), np.inf, d)
        out[c] = float(d.max()) if len(d) else float("nan")
    out["max_abs"] = out["q0.5"]
    out["ok"] = bool(out["rows_common"] > 0 and out["max_abs"] <= plan.EQ_TOL)
    return out


def equality_all(
    p_raw: pd.DataFrame,
    arms: dict[str, pd.DataFrame],
    cache_p: pd.DataFrame,
    files: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    eq = {
        "P": plan.equality_with_tol(p_raw, cache_p),
        "E": arm_equality(arms["E"], files["E"]),
        "V": arm_equality(arms["V"], files["V"]),
    }
    eq["ok"] = all(eq[k]["ok"] for k in ("P", "E", "V"))
    eq["max_abs"] = max(eq[k]["max_abs"] for k in ("P", "E", "V"))
    return eq


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


def _blocks(v: Sequence[float], fmt: str = "{:.3f}") -> str:
    return fmt.format(v[0]) + "; " + " / ".join(fmt.format(x) for x in v[1:])


def render(res: dict, verdict: dict, eq: dict, info: dict, today: str) -> str:  # noqa: PLR0915
    it, g, by = verdict["items"], res["EV_vs"], res["by_year"]
    ms, imp, i6 = res["missing"], res["importance"], res["item6"]["EV_vs"]
    refs = ("P", "E", "V", "EVp")
    lines = [
        HEADER,
        "",
        f"Gerado por `scripts/experiments/ne_wind_combo.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a combinação vira sombra "
        "(portão G82), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. As leituras que o "
        'texto deixou ao código estão em "Desvio do pré-registro", gravado antes de qualquer número. Os testes de vazamento '
        "do pré-registro (`tests/scripts/test_ne_wind_combo.py`: corrida e prazos do IFS ENS, plano de D, envenenamento com "
        "tolerância zero das duas fontes ao mesmo tempo, controles vermelhos por fonte, junção e placebo único, modelos sem o "
        "mês pontuado e produção intacta) passaram, vistos vermelhos com defeito injetado e depois verdes, antes deste número.",
        "",
        f"Insumos: o quadro de produção da eólica do NE (GFS + IFS + ICON), o realizado de `data/raw/ons/ne_eol` (até {info['y_last']}), "
        f"o IFS ENS da dynamical.org ({info['runs']} corridas 00 UTC de {info['first_run']} a {info['last_run']}, {info['members']} membros), "
        f"o plano de corte do ONS do consolidado (`data/raw/ons_programacao/xprev/`, {info['plan_files']} arquivos) com o mapeamento "
        "congelado (`config/ons_ne_mapping.csv`), a capacidade SIGA do dia de emissão e o calibrador `mondrian_median_aci`.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade (item 7), tolerância 0:** P contra `operational_d1_preds_eol_b_mnwp.parquet` ({eq['P']['first']}..{eq['P']['last']}): "
        f"{eq['P']['rows']} linhas, {eq['P']['missing']} faltantes, maior |Δq50| = {eq['P']['max_abs']:.2e} MW; "
        f"E contra `arm_E.parquet` da H76a: {eq['E']['rows_common']} linhas em comum (só no estudo {eq['E']['rows_only_study']}, só no arquivo {eq['E']['rows_only_file']}), "
        f"maior |Δq50| = {eq['E']['max_abs']:.2e} MW (q0.1 {eq['E']['q0.1']:.1e}, q0.9 {eq['E']['q0.9']:.1e}, conf_lo {eq['E']['conf_lo']:.1e}, conf_hi {eq['E']['conf_hi']:.1e}); "
        f"V contra `arm_ne_eol_V.parquet` da H81a: {eq['V']['rows_common']} linhas em comum (só no estudo {eq['V']['rows_only_study']}, só no arquivo {eq['V']['rows_only_file']}), "
        f"maior |Δq50| = {eq['V']['max_abs']:.2e} MW (q0.1 {eq['V']['q0.1']:.1e}, q0.9 {eq['V']['q0.9']:.1e}, conf_lo {eq['V']['conf_lo']:.1e}, conf_hi {eq['V']['conf_hi']:.1e}) "
        f"→ {'reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias de emissão ({res['first_day']}..{res['last_day']}), as mesmas nos cinco braços "
        f"(realizado, q50 e grade densa finitos em todos; {res['dropped_hours']} horas da janela com realizado ficaram de fora por isso). "
        f"As H76a e H81a pontuaram {info['n_hours_E']} e {info['n_hours_V']} horas.",
        f"- **Dias sem a corrida** do IFS ENS: {ms['no_run_window']} de {ms['window_days']} na janela ({', '.join(ms['no_run_days']) or 'nenhum'}); "
        f"**sem o plano de D**: {ms['no_plan_window']} ({', '.join(ms['no_plan_days']) or 'nenhum'}); sem nenhum dos dois: {ms['no_both_window']}. "
        f"Horas pontuadas com as 12 colunas NaN: {ms['scored_hours_no_run']}; com as 4 NaN: {ms['scored_hours_no_plan']}; "
        f"linhas do quadro com só parte das 12 colunas NaN: {ms['partial_ens_rows']}.",
        "",
        "### Portão G82",
        "",
        "Ganho = 1 − CRPS_braço / CRPS_ref (CRPS completo, 99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_ref do "
        "q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura, largura e P(y ≤ q50) do intervalo "
        "de 80 % calibrado e recortado.",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | CRPS 2025 vs P | CRPS 2026 vs P | cobertura 80 % | largura (MW) | P(y ≤ q50) |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| P | {res['crps']['P']:.1f} | {res['rmse']['P']:.1f} | — | — | — | — | {res['coverage']['P'][0]:.3f} | {res['width']['P'][0]:.0f} | {res['below']['P'][0]:.3f} |",
    ]
    for k in ("E", "V", "EV", "EVp"):
        lines.append(
            f"| {k} | {res['crps'][k]:.1f} | {res['rmse'][k]:.1f} | {_pct(res['vs_P'][k]['crps'])} | {_pct(res['vs_P'][k]['rmse'])} | "
            f"{_pct(by['2025']['vs_P'][k]['crps'])} | {_pct(by['2026']['vs_P'][k]['crps'])} | {res['coverage'][k][0]:.3f} | "
            f"{res['width'][k][0]:.0f} | {res['below'][k][0]:.3f} |"
        )
    lines += [
        "",
        "EV contra cada referência (CRPS completo; RMSE do q50), total e por ano:",
        "",
        "| referência | CRPS total | RMSE total | CRPS 2025 | CRPS 2026 | RMSE 2025 | RMSE 2026 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in refs:
        lines.append(
            f"| {r} | {_pct(g[r]['crps'])} | {_pct(g[r]['rmse'])} | {_pct(by['2025']['EV_vs'][r]['crps'])} | {_pct(by['2026']['EV_vs'][r]['crps'])} | "
            f"{_pct(by['2025']['EV_vs'][r]['rmse'])} | {_pct(by['2026']['EV_vs'][r]['rmse'])} |"
        )
    lines += [
        "",
        f"({by['2025']['days']} dias em 2025 e {by['2026']['days']} em 2026.)",
        "",
        "| item | critério | EV | resultado |",
        "|---|---|---|---|",
        f"| 1 | ganho de CRPS de EV contra P ≥ 2 % e IC > 0 | {_pct(g['P']['crps'])} | {_yes(it['1_crps_vs_P'])} |",
        f"| 2 | EV contra E e contra V com IC > 0 | E {_pct(g['E']['crps'])}; V {_pct(g['V']['crps'])} | {_yes(it['2_vs_sources'])} |",
        f"| 3 | ganho de RMSE do q50 contra P com IC > 0 | {_pct(g['P']['rmse'])} | {_yes(it['3_rmse_vs_P'])} |",
        f"| 4 | ganho de CRPS pontual > 0 em 2025 e em 2026 | 2025 {100 * by['2025']['EV_vs']['P']['crps'][0]:+.2f} %; 2026 {100 * by['2026']['EV_vs']['P']['crps'][0]:+.2f} % | {_yes(it['4_years'])} |",
        f"| 5 | EV contra o placebo EVp com IC > 0 | {_pct(g['EVp']['crps'])} | {_yes(it['5_placebo'])} |",
        f"| 6 | cobertura de 80 % de EV em 0,80 ± 0,03 | {res['coverage']['EV'][0]:.3f} | {_yes(it['6_cover'])} |",
        f"| 7 | P, E e V reproduzem os caches e os braços (|Δq50| 0) | {eq['max_abs']:.2e} MW | {_yes(it['7_equality'])} |",
        "",
        "**Resultado de G82:** "
        + (
            "**vale**: `ne_wind_combo` pode ser declarada em `config/shadow.toml` (H82b), por commit à parte, depois de G82 gravado "
            "e das duas condições de start das fontes (`ne_ens` e `plan_cut_state`)."
            if verdict["holds"]
            else "**não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada, e o rótulo "
            'máximo é "candidata a sombra" não exercida.'
        ),
        "",
        f"<!-- G82 {json.dumps({'holds': verdict['holds'], 'items': verdict['items'], 'family': verdict['family']})} -->",
        "",
        "### Família de Holm (relato)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({res['item6']['days']} dias, {res['item6']['hours']} horas), EV contra P, E e V (CRPS completo; RMSE do q50): "
        + "; ".join(
            f"{r} {_pct(i6[r]['crps'])}; {_pct(i6[r]['rmse'])}" for r in ("P", "E", "V")
        )
        + ". "
        + (
            "G82 vale e os seis limites inferiores ficam acima de 0: `ne_wind_combo` entraria na família (m = 11 → 12, ou 12 → 13 se a célula da `plan_cut_state` já estiver declarada)."
            if verdict["family"]
            else "A entrada pede G82 e os seis limites inferiores > 0, e isso não se cumpre: a sombra, se existir, fica descritiva (`family = false`) e m não muda."
        ),
        "",
        "### Descritivas (não decidem)",
        "",
        "Cobertura do intervalo de 80 %, largura média (MW) e P(y ≤ q50), total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):",
        "",
        "| braço | cobertura (total; blocos) | largura (total; blocos) | P(y ≤ q50) (total; blocos) |",
        "|---|---|---|---|",
    ]
    for k in ARMS:
        lines.append(
            f"| {k} | {_blocks(res['coverage'][k])} | {_blocks(res['width'][k], '{:.0f}')} | {_blocks(res['below'][k])} |"
        )
    e, v, ev = (
        res["vs_P"]["E"]["crps"][0],
        res["vs_P"]["V"]["crps"][0],
        res["vs_P"]["EV"]["crps"][0],
    )
    lines += [
        "",
        f"Aditividade (ganho pontual de CRPS contra P): E {100 * e:+.2f} %, V {100 * v:+.2f} %, E + V {100 * (e + v):+.2f} %, EV {100 * ev:+.2f} %. "
        f"RMSE do q50 de EV contra E: {_pct(g['E']['rmse'])}; contra V: {_pct(g['V']['rmse'])}.",
    ]
    for name, key, label in (
        ("by_spread", "cuts", "`ens_sd` médio dos três sítios no dia"),
        ("by_plan", "cuts", "`plan_sin_dia` nas horas pontuadas"),
    ):
        grp = res[name]
        lines += [
            "",
            f"Ganho de EV contra P por tercil de {label} (cortes {grp[key][0]:.3f} e {grp[key][1]:.3f}):",
            "",
        ]
        for tname, x in grp.items():
            if tname != key:
                lines.append(
                    f"- {tname} ({x['days']} dias): CRPS {_pct(x['crps'])}, RMSE {_pct(x['rmse'])}."
                )
    lines += [
        "",
        f"Importância (ganho, somado nos três quantis) no último ajuste de EV (mês {imp['month']}, {imp['n']} colunas): as 12 do IFS ENS somam "
        f"{100 * imp['ens_total']:.1f} % e as 4 do plano {100 * imp['plan_total']:.1f} %; por coluna: "
        + ", ".join(
            f"`{c}` {100 * x:.1f} % (posição {imp['rank'][c]})"
            for c, x in imp["cols"].items()
        )
        + "; as oito maiores: "
        + ", ".join(f"`{c}` {100 * x:.1f} %" for c, x in imp["top"])
        + ".",
        "",
        "Contra a referência forte R da H57 (regressão quantílica linear por hora, `alpha` 1e-3, cache `data/processed/strong_baseline/ne_eol_a0.001_*.parquet`; passa pelo calibrador de produção e pelo recorte [0, capacidade]): "
        + (
            "; ".join(
                f"{k} CRPS {_pct(x['crps'])}, RMSE {_pct(x['rmse'])}"
                for k, x in res["vs_R"].items()
            )
            + "."
            if res.get("vs_R")
            else "o cache de R não cobre as linhas pontuadas, então esta descritiva fica sem número."
        ),
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    """Replace the "## Resultado" section; the pre-registration (sha checked first) and
    the "## Desvio do pré-registro" section after it stay as they are."""
    doc = DOC.read_text()
    if not prereg_sha(doc).startswith(PREREG_SHA):
        raise SystemExit("the pre-registration text changed: refusing to write")
    start = doc.index("\n" + HEADER) + 1
    tail = doc[doc.index(DEVIATION) :] if DEVIATION in doc else ""
    DOC.write_text(
        doc[:start] + text.rstrip("\n") + "\n" + ("\n" + tail if tail else "")
    )


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def real_world() -> tuple[World, dict[str, Any]]:
    """The H76a world (production frame, IFS ENS, SIGA capacity) plus the NE wind series
    of the H81a (mapped points; ``scale`` of the frame as the capacity of the day)."""
    w, info = ens.real_world()
    scale = w.frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    series = plan.Serie("ne_eol", plan.ne_codes("eol"), scale)
    info = {
        **info,
        "plan_files": len(list(plan.HIST_DIR.glob("*.csv.gz"))),
        **{f"n_hours_{k}": _recorded_hours(k) for k in ("E", "V")},
    }
    return (
        World(
            frame=w.frame, feats=w.feats, raw=w.raw, capacity=w.capacity, series=series
        ),
        info,
    )


def strong_reference() -> pd.DataFrame | None:
    """H57's R of the NE wind (primary alpha) from its cache, if there is one."""
    hits = sorted(STRONG_DIR.glob(f"ne_eol_a{ALPHA_PRIMARY:g}_*.parquet"))
    return pd.read_parquet(hits[-1]) if hits else None


def _recorded_hours(arm: str) -> int:
    res = json.loads(GATE_FILES[arm].read_text())["results"]
    return int(res["n_hours"] if arm == "E" else res["ne_eol"]["n_hours"])


def describe() -> int:
    world, info = real_world()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_raw = walk_forward(world.frame, world.feats, NWP_TRAIN_START)
    cache_p = pd.read_parquet(ens.CACHE_P)
    eq_p = plan.equality_with_tol(p_raw, cache_p)
    logger.info("P equality %s", eq_p)
    if not eq_p["ok"]:
        (OUT_DIR / "equality.json").write_text(
            json.dumps(eq_p, indent=1, default=float)
        )
        raise SystemExit(
            f"P does not reproduce the production cache: {eq_p} -- the study stops"
        )
    out = run(world)
    pd.testing.assert_frame_equal(out["raw"]["P"], p_raw, check_exact=True)
    eq = equality_all(
        p_raw,
        out["arms"],
        cache_p,
        {k: pd.read_parquet(f) for k, f in ARM_FILES.items()},
    )
    logger.info("equality %s", eq)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(eq, indent=1, default=float))
        raise SystemExit(
            f"P, E and V do not reproduce the caches: {eq} -- the study stops"
        )
    imp = importance(world, out["fev"])
    res = evaluate(out, imp, strong_reference(), world.capacity)
    verdict = gate(res, eq)
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    out["fev"][["issue_date", "hour", *EV_COLS]].to_parquet(OUT_DIR / "cols.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            {"results": res, "equality": eq, "verdict": verdict, "info": info},
            indent=1,
            default=float,
        )
    )
    write_result(
        render(res, verdict, eq, info, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G82: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
