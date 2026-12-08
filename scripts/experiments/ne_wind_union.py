#!/usr/bin/env python
"""H97a: the NE wind with H50's 9 regional point indices and the IFS ENS columns of
H76 (12) + H90 (5) in one model.

Pre-registered in ``docs/results/ne_wind_union.md`` (section "Pré-registro", commit
7a54961, before any code). Development data only: the gate G97 decides whether the
union becomes a shadow candidate, never a promotion.

* P = production; A = P + H50's 9 indices on H50's points frame (bit for bit with
  H50's stored arm A); EG = H90's arm (``ne_ens_members.mos_walk_forward``, bit for bit
  with H90a's stored arm); EGA = P + 9 + 12 + 5 on the points frame (the primary);
  EGAp = EGA with the 17 ensemble columns from a donor day of the same month (seed 0);
* every arm delivered by ``ne_ifs_ens.deliver`` (production calibrator, [0, SIGA]);
* F97 = Holm m = 4 in interval form over EGA vs A, EG, P and EGAp (full CRPS).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_wind_union.py --stage describe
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

import numpy as np
import pandas as pd
from algo_gate import block_skill_ci, jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from ne_ens_members import MOS_COLS, member_winds, month_columns, mos_walk_forward
from ne_ensemble_control import holm
from ne_ifs_ens import (
    CACHE_P,
    ENS_COLS,
    World,
    attach,
    deliver,
    ens_features,
    member_speeds,
)
from ne_nwp_points import index_features
from operational_d1 import NWP_TRAIN_START, WARMUP_START, fit_month_model, walk_forward
from sol_twostage import placebo_days

from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import QUANTILES, block_bootstrap_skill

logger = logging.getLogger("ne_wind_union")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_wind_union.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_wind_union"
POINTS_A = ROOT / "data" / "processed" / "operational_d1_preds_points_A.parquet"
H90_DIR = ROOT / "data" / "processed" / "ne_ens_members"
PREREG_SHA = "2bda6bfbee98"

WINDOW = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
ITEM6 = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-12"))
YEARS = (2025, 2026)
COVER = (0.78, 0.82)  # 0.80 +- 0.02
ALPHA = 0.05
Q = [f"q{q}" for q in QUANTILES]
KEYS = ["issue_date", "hour"]
ARMS = ("P", "A", "EG", "EGA", "EGAp")
UNION_ARMS = ("EGA", "EGAp")
IDX_COLS = index_features()  # H50's 9 regional indices
ENSEMBLE_COLS = [*ENS_COLS, *MOS_COLS]  # the 17 the placebo moves
FAMILY = (("EGA", "A"), ("EGA", "EG"), ("EGA", "P"), ("EGA", "EGAp"))  # F97, m = 4
PAIRS = (*FAMILY, ("A", "P"), ("EG", "P"), ("EGAp", "P"), ("EGAp", "A"), ("A", "EG"))


@dataclass
class Union:
    """``world``: production frame, its features, the stored IFS ENS and the SIGA
    capacity of each issue day; ``frame_a`` / ``feats_a``: H50's points frame (its
    archive-gap rows dropped, issue days >= NWP_TRAIN_START) and A's feature list."""

    world: World
    frame_a: pd.DataFrame
    feats_a: list[str]


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def union_walk_forward(
    fe: pd.DataFrame,
    feats: list[str],
    wind: np.ndarray,
    arms: dict[str, bool],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[dict[str, Any]]]:
    """H90's monthly loop (``mos_walk_forward``) with the 17 ensemble columns on top of
    ``feats``: each month's frame gets ``month_columns``; ``arms[name]`` True = the 17
    columns taken from ``placebo_days``' donor day. Returns the raw arms, the scored-month
    ``mos_*`` of every row and the curve diagnostics."""
    out: dict[str, list[pd.DataFrame]] = {a: [] for a in arms}
    scored = pd.DataFrame(np.nan, index=fe.index, columns=MOS_COLS)
    diags = []
    last_month = fe["issue_date"].max().to_period("M").to_timestamp()
    for month in pd.date_range(WARMUP_START, last_month, freq="MS"):
        is_test = fe["issue_date"].dt.to_period("M") == month.to_period("M")
        if not is_test.any():
            continue
        cols, diag = month_columns(fe, wind, month)
        diags.append(diag)
        fm = fe.copy()
        fm[MOS_COLS] = cols
        scored.loc[is_test] = cols[is_test.to_numpy()]
        for a, shuffle in arms.items():
            frame_a = placebo_days(fm, ENSEMBLE_COLS) if shuffle else fm
            model = fit_month_model(
                frame_a, [*feats, *ENSEMBLE_COLS], NWP_TRAIN_START, month
            )
            test = frame_a[is_test]
            out[a].append(pd.concat([test, model.predict(test)], axis=1))
        logger.info("  %s: test %d, curve %s", month.date(), int(is_test.sum()), diag)
    return {a: pd.concat(v) for a, v in out.items()}, scored, diags


def run(u: Union, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Raw and delivered arms, the points frame with the 17 columns (scored-month
    ``mos_*``) and the curve diagnostics of the union arms."""
    w = u.world
    speeds = member_speeds(w.raw)
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(w.frame, w.feats, NWP_TRAIN_START)
    if "A" in arms:
        raws["A"] = walk_forward(u.frame_a, u.feats_a, NWP_TRAIN_START)
    if "EG" in arms:
        fe = attach(w.frame, ens_features(speeds, w.frame))
        wind = member_winds(speeds, w.frame)
        raws["EG"] = mos_walk_forward(fe, w.feats, wind, ("EG",))[0]["EG"]
    fa = attach(u.frame_a, ens_features(speeds, u.frame_a))
    scored = pd.DataFrame(np.nan, index=fa.index, columns=MOS_COLS)
    diags: list[dict[str, Any]] = []
    wanted = {a: a == "EGAp" for a in UNION_ARMS if a in arms}
    if wanted:
        wind_a = member_winds(speeds, u.frame_a)
        union, scored, diags = union_walk_forward(fa, u.feats_a, wind_a, wanted)
        raws.update(union)
    return {
        "fe": pd.concat([fa, scored], axis=1),
        "raw": raws,
        "diags": diags,
        "arms": {k: deliver(r, w.capacity) for k, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Equality
# --------------------------------------------------------------------------- #


def match(mine: pd.DataFrame, ref: pd.DataFrame, cols: Sequence[str]) -> dict[str, Any]:
    """Max |diff| of ``cols`` on (issue_date, hour), outer join: a row missing on either
    side counts as missing; NaN on both sides is equal (the calibrator's warm-up rows),
    NaN on one side only is an infinite difference."""
    m = ref[[*KEYS, *cols]].merge(
        mine[[*KEYS, *cols]],
        on=KEYS,
        how="outer",
        suffixes=("_r", "_m"),
        indicator=True,
    )
    missing = int((m["_merge"] != "both").sum())
    worst = 0.0
    for c in cols:
        a, b = m[f"{c}_r"].to_numpy(float), m[f"{c}_m"].to_numpy(float)
        d = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
        worst = max(worst, float(np.nan_to_num(d, nan=np.inf).max(initial=0.0)))
    return {
        "rows": int(len(m)),
        "missing": missing,
        "max_abs": worst,
        "ok": bool(len(m) and missing == 0 and worst == 0.0),
    }


def dense_match(
    mine: pd.DataFrame, ref: pd.DataFrame, ref_dense: np.ndarray
) -> dict[str, Any]:
    """Max |diff| of the dense grid, row by (issue_date, hour)."""
    ki = pd.MultiIndex.from_frame(mine[KEYS])
    kr = pd.MultiIndex.from_frame(ref[KEYS])
    pos = ki.get_indexer(kr)
    if (pos < 0).any() or len(ki) != len(kr):
        return {"ok": False, "max_abs": float("inf")}
    a, b = mine.attrs["dense"][pos], ref_dense
    d = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))  # NaN = NaN, as match
    worst = float(np.nan_to_num(d, nan=np.inf).max())
    return {"ok": worst == 0.0, "max_abs": worst}


def equality(out: dict[str, Any]) -> dict[str, Any]:
    """P (raw) against the production cache, A (raw) against H50's stored arm A, EG
    (delivered: quantiles, interval and dense grid) against H90a's stored arm EG."""
    eg_ref = pd.read_parquet(H90_DIR / "arm_EG.parquet")
    res = {
        "P": match(out["raw"]["P"], pd.read_parquet(CACHE_P), Q),
        "A": match(out["raw"]["A"], pd.read_parquet(POINTS_A), Q),
        "EG": match(out["arms"]["EG"], eg_ref, [*Q, "conf_lo", "conf_hi"]),
        "EG_dense": dense_match(
            out["arms"]["EG"], eg_ref, np.load(H90_DIR / "dense_EG.npy")
        ),
    }
    res["ok"] = all(v["ok"] for v in res.values())
    return res


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def align(arms: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    """Every delivered arm on the scored rows all of them have: window, observed y,
    finite q50, interval and dense grid in every arm (P's key order)."""
    keyed = {}
    for k, a in arms.items():
        ok = ((a["issue_date"] >= WINDOW[0]) & (a["issue_date"] <= WINDOW[1])).to_numpy(
            copy=True
        )
        ok &= a["y"].notna().to_numpy()
        for c in ("q0.5", "conf_lo", "conf_hi"):
            ok &= np.isfinite(a[c].to_numpy(float))
        ok &= np.isfinite(a.attrs["dense"]).all(axis=1)
        keyed[k] = (pd.MultiIndex.from_frame(a.loc[ok, KEYS]), np.flatnonzero(ok))
    common = keyed["P"][0]
    for idx, _ in keyed.values():
        common = common.intersection(idx, sort=False)
    common = common.sort_values()
    out = {}
    for k, a in arms.items():
        idx, rows = keyed[k]
        pos = rows[idx.get_indexer(common)]
        out[k] = {
            "y": a["y"].to_numpy(float)[pos],
            "q50": a["q0.5"].to_numpy(float)[pos],
            "lo": a["conf_lo"].to_numpy(float)[pos],
            "hi": a["conf_hi"].to_numpy(float)[pos],
            "dense": a.attrs["dense"][pos],
            "target_time": pd.DatetimeIndex(a["target_time"]).take(pos),
        }
    y = out["P"]["y"]
    for k, v in out.items():  # the realised is the same series in every arm
        assert np.array_equal(v["y"], y), k
    out["_keys"] = {
        "day": common.get_level_values(0).to_numpy(),
        "hour": common.get_level_values(1).to_numpy(int),
    }
    return out


def _gains(y, days, q50, crps, a: str, ref: str, sel=None) -> dict:  # noqa: ANN001
    s = slice(None) if sel is None else sel
    return {
        "rmse": list(block_bootstrap_skill(y[s], q50[a][s], q50[ref][s], days[s])),
        "crps": list(block_skill_ci(crps[a][s], crps[ref][s], days[s])),
    }


def evaluate(out: dict[str, Any], u: Union) -> dict[str, Any]:
    rows = align(out["arms"])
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
        **{
            f"EGA_{r}": _gains(y, days, q50, crps, "EGA", r, s6)
            for r in ("A", "EG", "P")
        },
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, v in rows.items():
        res["coverage"][k] = float(((y >= v["lo"]) & (y <= v["hi"])).mean())
        res["below"][k] = float((y <= v["q50"]).mean())
        res["width"][k] = float((v["hi"] - v["lo"]).mean())
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, v["dense"])))
    g = {k: res["pairs"][f"{k}_P"]["crps"][0] for k in ("A", "EG", "EGA")}
    res["additivity"] = {
        "EGA": g["EGA"],
        "product": 1 - (1 - g["A"]) * (1 - g["EG"]),
        "max": max(g["A"], g["EG"]),
    }
    res["standard"] = standard(rows, days)
    res["importance"] = importance(out, u)
    fe = out["fe"]
    in_window = (
        (fe["issue_date"] >= WINDOW[0]) & (fe["issue_date"] <= WINDOW[1])
    ).to_numpy()
    res["no_run_hours"] = int(
        np.isnan(fe.loc[in_window, ENSEMBLE_COLS].to_numpy()).any(axis=1).sum()
    )
    return res


def standard(rows: dict[str, dict[str, np.ndarray]], days: np.ndarray) -> dict:
    """NMAE / NRMSE % of the capacity at the time, every arm and the ONS on the scored
    rows where the ONS exists: all hours, with cut and without cut (``standard_metrics``)."""
    import standard_metrics as sm

    ons, cut, info = sm.ne_ons("eol")
    tt = rows["P"]["target_time"]
    df = pd.DataFrame(
        {
            "day": days,
            "y": rows["P"]["y"],
            "cap": sm.siga_capacity(pd.Series(tt), "eol"),
            **{k: v["q50"] for k, v in rows.items()},
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*ARMS, "prev", "prog"]
    pairs = [
        ("EGA", "A"),
        ("EGA", "EG"),
        ("EGA", "P"),
        ("EGA", "prev"),
        ("EGA", "prog"),
        ("A", "prog"),
    ]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, np.nan, pairs=pairs)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, np.nan, pairs=pairs)
    return out


def importance(out: dict[str, Any], u: Union) -> dict[str, Any]:
    """Gain share of the idx / ens / mos groups in EGA's last monthly fit (the three
    quantile boosters summed), refitted exactly as ``union_walk_forward`` fits it."""
    fe = out["fe"].drop(columns=MOS_COLS)
    last = fe["issue_date"].max().to_period("M").to_timestamp()
    wind = member_winds(member_speeds(u.world.raw), u.frame_a)
    cols, _ = month_columns(fe, wind, last)
    fm = fe.copy()
    fm[MOS_COLS] = cols
    feats = [*u.feats_a, *ENSEMBLE_COLS]
    model = fit_month_model(fm, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "month": str(last.date()),
        "n": len(feats),
        "idx": float(sum(share[c] for c in IDX_COLS)),
        "ens": float(sum(share[c] for c in ENS_COLS)),
        "mos": float(sum(share[c] for c in MOS_COLS)),
        "top": ranked[:8],
    }


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    """G97 items 1-5 and the promotion-family check (against A)."""
    pr, i6 = res["pairs"], res["item6"]
    items = {
        "1_family": all(v is not None for v in res["holm"].values()),
        "2_item6": i6["EGA_A"]["crps"][0] >= 0,
        "3_rmse": pr["EGA_A"]["rmse"][0] >= 0 and pr["EGA_EG"]["rmse"][0] >= 0,
        "4_calib": COVER[0] <= res["coverage"]["EGA"] <= COVER[1]
        and res["pit_dev"]["EGA"] <= res["pit_dev"]["A"] + 0.01,
        "5_equality": bool(eq["ok"]),
    }
    holds = all(items.values())
    return {
        "items": items,
        "holds": holds,
        "family": holds and i6["EGA_A"]["crps"][1] > 0 and i6["EGA_A"]["rmse"][1] > 0,
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]".replace(
        ".", ","
    )


def _f(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


LEVELS = ("98,75 %", "98,33 %", "97,5 %", "95 %")
ITEM_TEXT = {
    "1_family": "1 (F97: EGA contra A, EG, P e EGAp, as quatro rejeitadas no Holm)",
    "2_item6": "2 (item 6: EGA contra A em 2026 ≥ 0)",
    "3_rmse": "3 (RMSE do q50 contra A e contra EG ≥ 0)",
    "4_calib": "4 (cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01)",
    "5_equality": "5 (igualdades P, A e EG)",
}
NAMES = {"prev": "ONS `val_previsao`", "prog": "ONS `val_programado`"}


def _std_table(block: dict | None) -> list[str]:
    if block is None:
        return ["(sem linhas)", ""]
    ci = block["ci"]
    lines = [
        f"{block['n_days']} dias, {block['n_hours']} horas.",
        "",
        "| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] |",
        "|---|---|---|",
    ]
    for m in [*ARMS, "prev", "prog"]:
        if ci is None:
            p = block["point"][m]
            nm, nr = _f(100 * p["nmae_cap"], 2), _f(100 * p["nrmse_cap"], 2)
        else:
            nm = _pct([x for x in ci[m]["nmae"]]).replace("+", "")
            nr = _pct([x for x in ci[m]["nrmse"]]).replace("+", "")
        lines.append(f"| {NAMES.get(m, m)} | {nm} | {nr} |")
    if ci is not None:
        lines += [
            "",
            "Diferenças (pontos percentuais da capacidade, IC 95 %; negativo = o primeiro erra menos):",
            "",
        ]
        for k, v in ci.items():
            if "-" in k:
                a, b = k.split("-")
                lines.append(
                    f"- {NAMES.get(a, a)} − {NAMES.get(b, b)}: NMAE {_pct(v['nmae']).replace(' %', ' pp')}, NRMSE {_pct(v['nrmse']).replace(' %', ' pp')}."
                )
    return [*lines, ""]


def render(res: dict, verdict: dict, eq: dict, info: dict, today: str) -> str:
    pr, by, i6, imp = res["pairs"], res["by_year"], res["item6"], res["importance"]
    st, ad = res["standard"], res["additivity"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_wind_union.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a união vira candidata a "
        "sombra (portão G97), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Caches de "
        "NWP lidos como estão (`NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline`) e toda conexão de rede recusada "
        "(`standard_metrics._forbid_network`). Os testes do pré-registro (`tests/experiments/test_ne_wind_union.py`) "
        "passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade P** (crus contra `operational_d1_preds_eol_b_mnwp.parquet`): {eq['P']['rows']} linhas, "
        f"{eq['P']['missing']} faltantes, |Δ| máx. {eq['P']['max_abs']:.1e}.",
        f"- **Igualdade A** (crus contra o A da H50, `operational_d1_preds_points_A.parquet`): {eq['A']['rows']} linhas, "
        f"{eq['A']['missing']} faltantes, |Δ| máx. {eq['A']['max_abs']:.1e}.",
        f"- **Igualdade EG** (entregue contra `ne_ens_members/arm_EG.parquet` da H90a, quantis e intervalo): "
        f"{eq['EG']['rows']} linhas, {eq['EG']['missing']} faltantes, |Δ| máx. {eq['EG']['max_abs']:.1e}; grade densa "
        f"contra `dense_EG.npy`: |Δ| máx. {eq['EG_dense']['max_abs']:.1e} → "
        f"{'as três reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- Quadros: produção {info['rows_prod']} linhas ({info['feats_p']} features), pontos {info['rows_points']} linhas "
        f"({info['feats_a']} features; {info['dropped']} linhas tiradas por lacuna, como na H50); as features de P são as "
        f"mesmas nos dois quadros: {'sim' if info['same_p_feats'] else '**não**'}. EGA tem {info['feats_a'] + len(ENSEMBLE_COLS)} "
        "features.",
        f"- Linhas cruas por braço: {', '.join(f'{k} {v}' for k, v in res['raw_rows'].items())}. Horas pontuadas: "
        f"{res['n_hours']} em {res['n_days']} dias de emissão ({res['first_day']}..{res['last_day']}), as mesmas nos cinco "
        f"braços. Linhas do quadro dos pontos na janela com alguma das 17 colunas NaN: {res['no_run_hours']}.",
        f"- IFS ENS: {info['runs']} corridas 00 UTC de {info['first_run']} a {info['last_run']}, {info['members']} membros; "
        f"realizado até {info['y_last']}.",
        "- Determinismo contra a execução anterior (quantis crus de `data/processed/ne_wind_union/raw_*.parquet`), "
        "|Δ| máx. por braço: "
        + (
            ", ".join(f"{k} {v:.1e}" for k, v in info["rerun_max_abs"].items())
            if info.get("rerun_max_abs")
            else "sem execução anterior"
        )
        + ". Carga média (1, 5, 15 min) no início "
        + " / ".join(_f(x) for x in info["load_start"])
        + " e no fim "
        + " / ".join(_f(x) for x in info["load_end"])
        + " (máquina compartilhada: emissão e outras frentes ao lado).",
        "",
        "### Braços",
        "",
        "Ganho = 1 − CRPS_braço / CRPS_ref (CRPS completo, 99 níveis, distribuição alinhada e recortada) ou 1 − RMSE_braço / "
        "RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura, largura e P(y ≤ q50) do "
        "intervalo de 80 % entregue; PIT = desvio máximo do histograma de 10 classes para 0,10.",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | CRPS vs P | RMSE vs P | CRPS 2025 vs P | CRPS 2026 vs P | cobertura | largura (MW) | P(y ≤ q50) | PIT |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in ARMS:
        vs = (
            ["—"] * 4
            if k == "P"
            else [
                _pct(pr[f"{k}_P"]["crps"]),
                _pct(pr[f"{k}_P"]["rmse"]),
                _pct(by["2025"][f"{k}_P"]["crps"]),
                _pct(by["2026"][f"{k}_P"]["crps"]),
            ]
        )
        lines.append(
            f"| {k} | {_f(res['crps'][k])} | {_f(res['rmse'][k])} | {' | '.join(vs)} | {_f(res['coverage'][k], 3)} | "
            f"{res['width'][k]:.0f} | {_f(res['below'][k], 3)} | {_f(res['pit_dev'][k], 4)} |"
        )
    lines += [
        "",
        "### Família F97 (Holm, m = 4, forma de intervalos, CRPS completo)",
        "",
        "| hipótese | ganho [IC 95 %] | limite inferior nos níveis 98,75 / 98,33 / 97,5 / 95 % | 2025 | 2026 | RMSE q50 [IC 95 %] | rejeitada no passo |",
        "|---|---|---|---|---|---|---|",
    ]
    for a, r in FAMILY:
        key = f"{a}_{r}"
        step = res["holm"][key]
        lines.append(
            f"| {a} contra {r} | {_pct(pr[key]['crps'])} | "
            + " / ".join(_f(100 * x, 2) for x in res["holm_lower"][key])
            + f" | {_pct(by['2025'][key]['crps'])} | {_pct(by['2026'][key]['crps'])} | {_pct(pr[key]['rmse'])} | "
            + ("não" if step is None else f"{step + 1} ({LEVELS[step]})")
            + " |"
        )
    lines += [
        "",
        "Descritivas: "
        + "; ".join(
            f"{a} contra {r} CRPS {_pct(pr[f'{a}_{r}']['crps'])}, RMSE {_pct(pr[f'{a}_{r}']['rmse'])}"
            for a, r in PAIRS[len(FAMILY) :]
        )
        + ".",
        "",
        "Itens de G97: "
        + "; ".join(f"{ITEM_TEXT[k]} {_yes(v)}" for k, v in verdict["items"].items())
        + ".",
        "",
        "**Resultado de G97:** "
        + (
            "**vale**: EGA é **candidata a sombra** (rótulo máximo; declarar é decisão do Tier 1, por commit à parte, com o "
            "seu próprio registro prospectivo)."
            if verdict["holds"]
            else "**não vale**: a união fica **descritiva**, nada é emitido, nenhuma sombra é declarada."
        ),
        "",
        f"<!-- G97 {json.dumps({'holds': verdict['holds'], 'items': verdict['items'], 'family': verdict['family']})} -->",
        "",
        "### Checagem do item 6 da política (família de Holm da promoção)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias, {i6['hours']} horas), EGA contra A (a `ne_points`, "
        f"incumbente fixada): CRPS {_pct(i6['EGA_A']['crps'])}, RMSE do q50 {_pct(i6['EGA_A']['rmse'])}; EGA contra EG "
        f"(descritivo): CRPS {_pct(i6['EGA_EG']['crps'])}; EGA contra P (descritivo): CRPS {_pct(i6['EGA_P']['crps'])}. "
        + (
            "G97 vale e os dois IC contra A ficam acima de 0: entraria na família (m → m + 1)."
            if verdict["family"]
            else "A entrada pede G97 e os dois IC contra A > 0; não se cumpre: descritiva (`family = false`), m não muda."
        ),
        "",
        "### Descritivas (não decidem)",
        "",
        f"Soma dos ganhos (CRPS completo contra P): EGA {_f(100 * ad['EGA'], 2)} %; se os erros "
        f"relativos de A e EG se multiplicassem, {_f(100 * ad['product'], 2)} %; o maior dos dois sozinho, "
        f"{_f(100 * ad['max'], 2)} %.",
        "",
        f"Importância (ganho, somado nos três quantis) no último ajuste de EGA (mês {imp['month']}, {imp['n']} colunas): os 9 "
        f"índices {_f(100 * imp['idx'])} %, as 12 colunas da H76 {_f(100 * imp['ens'])} %, as 5 `mos_*` {_f(100 * imp['mos'])} %; "
        "as oito maiores: "
        + ", ".join(f"`{c}` {_f(100 * v)} %" for c, v in imp["top"])
        + ".",
        "",
        "### Definição padrão (NMAE e NRMSE em % da capacidade SIGA no momento; descritiva)",
        "",
        f"Mediana entregue de cada braço e ONS nas horas pontuadas em que o ONS existe (cobertura mínima do mapeamento "
        f"{_f(st['info']['cobertura_mw_minima'], 3)}; último dia do ONS {st['info']['ultimo_dia_xprev']}). Corte = corte do "
        "ONS > 1 % da capacidade.",
        "",
    ]
    for label, key in (
        ("Todas as horas", "todas"),
        ("Horas com corte", "com"),
        ("Horas sem corte", "sem"),
    ):
        lines += [f"**{label}.**", "", *_std_table(st[key])]
    return "\n".join(lines)


def write_result(text: str) -> None:
    """``algo_gate.write_result`` on this doc (sha of the pre-registration checked)."""
    gate_write_result(DOC, PREREG_SHA, text)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def points_frame() -> tuple[pd.DataFrame, list[str], list[str], int]:
    """H50's points frame, step by step as ``ne_nwp_points.evaluate`` builds it:
    ``(window, features of P, features of A, rows dropped)``."""
    from multi_nwp_extend import read_cache
    from ne_nwp_points import EXTRA_MODELS, build_points_frame, read_index
    from operational_d1 import drop_nwp_gaps, load_generation

    from data.config import Settings
    from data.locations import NE_LOCATIONS
    from data.sources.open_meteo import NWP_MODEL

    settings = Settings()
    gen = load_generation(settings, "eol")
    nwp = read_cache(settings, NWP_MODEL, list(NE_LOCATIONS))
    extra = {m: read_cache(settings, m, list(NE_LOCATIONS)) for m in EXTRA_MODELS}
    frame, feats_p, feats_a = build_points_frame(
        settings, gen, nwp, extra, read_index()
    )
    window, dropped = drop_nwp_gaps(frame, feats_a, label="ne_eol_points")
    window = window[window["issue_date"] >= NWP_TRAIN_START].reset_index(drop=True)
    return window, feats_p, feats_a, dropped


def real_union() -> tuple[Union, dict[str, Any]]:
    import standard_metrics as sm
    from ne_ifs_ens import load_raw
    from ne_solar_ens import offline
    from operational_d1 import load_generation
    from recency_weights import ne_world

    from data.config import Settings

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    offline()
    sm._forbid_network()
    w = ne_world("eol")
    raw, meta = load_raw()
    window, feats_p, feats_a, dropped = points_frame()
    y = load_generation(Settings(), "eol")
    inits = pd.DatetimeIndex(sorted(raw["init_time"].unique()))
    info = {
        **meta,
        "y_last": str(y.index.max()),
        "runs": len(inits),
        "first_run": str(inits.min().date()),
        "last_run": str(inits.max().date()),
        "members": int(raw["member"].nunique()),
        "rows_prod": int(len(w["frame"])),
        "rows_points": int(len(window)),
        "dropped": int(dropped),
        "feats_p": len(w["feats"]),
        "feats_a": len(feats_a),
        "same_p_feats": list(feats_p) == list(w["feats"]),
    }
    world = World(frame=w["frame"], feats=w["feats"], raw=raw, capacity=w["capacity"])
    return Union(world=world, frame_a=window, feats_a=list(feats_a)), info


def describe() -> int:
    u, info = real_union()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    info["load_start"] = os.getloadavg()
    first = run(u, arms=("P", "A", "EG"))
    eq = equality(first)
    logger.info("equality %s", eq)
    if not eq["ok"]:
        (OUT_DIR / "equality.json").write_text(json.dumps(jsonable(eq), indent=1))
        raise SystemExit(
            f"P, A or EG does not reproduce its record: {eq} -- the study stops"
        )
    union = run(u, arms=UNION_ARMS)
    out = {
        "fe": union["fe"],
        "diags": union["diags"],
        "raw": {**first["raw"], **union["raw"]},
        "arms": {**first["arms"], **union["arms"]},
    }
    info["load_end"] = os.getloadavg()
    res = evaluate(out, u)
    verdict = gate(res, eq)
    rerun = {}
    for k, r in out["raw"].items():  # determinism against the previous execution
        path = OUT_DIR / f"raw_{k}.parquet"
        new = r[[*KEYS, *Q]].reset_index(drop=True)
        if path.exists():
            old = pd.read_parquet(path)
            same = old[KEYS].equals(new[KEYS])
            rerun[k] = (
                float(np.abs(old[Q].to_numpy() - new[Q].to_numpy()).max())
                if same
                else float("inf")
            )
        new.to_parquet(path)
    info["rerun_max_abs"] = rerun
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {
                    "results": res,
                    "equality": eq,
                    "verdict": verdict,
                    "info": info,
                    "diags": out["diags"],
                }
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        render(res, verdict, eq, info, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G97: %s; determinism %s", verdict, rerun)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
