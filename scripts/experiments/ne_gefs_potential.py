#!/usr/bin/env python
"""H107a: the NE wind with the potential forecast by a long-history GEFS pre-model and
the curtailment regime, on top of H50's regional points (A, ``ne_points``).

Pre-registered in ``docs/results/ne_gefs_potential.md`` (section "Pré-registro", sha256
``da82b18a31ab...3687bd6``, commit 8df2ddf, before any code). Development data only.

* pre-model: H105's wind pre-model (``ne_gefs_premodel``: GEFS member-mean 100 m wind at
  the three sites and the calendar), fitted once on the OBSERVED POTENTIAL (realised +
  the ONS curtailment of the hour, ``data.sources.ons_curtailment``) of issue days
  2021-10-01..2023-12-30, targets <= 2023-12-31 23:00 BRT; its median over ``scale`` is
  ``gefs_pot_q50``;
* the cut regime known at 13:00 of D: ``cut_frac_last`` (day D-1) and ``cut_frac_30d``
  (D-30..D-1), publication lag 1 (2 for the descriptive AGl2), point-in-time checked;
* arms: P, A, AC = A + the 2 cut columns, AG = A + the 3 new columns (the primary), AGp =
  AG with the 3 from a donor day of the month, AGl2 = AG with the cut read at lag 2.

    PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_gefs_potential.py --stage fetch
    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_gefs_potential.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ne_gefs_premodel as h105
import ne_ifs_ens as ens
import ne_points_reg as h101
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward
from sol_twostage import placebo_days

from data.sources import ons_curtailment as oc
from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import D1QuantileModel

logger = logging.getLogger("ne_gefs_potential")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_gefs_potential.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_gefs_potential"
CUT_ROOT = ROOT / "data" / "raw" / "ons_curtailment"
MANIFEST = CUT_ROOT / "h107_fetch_manifest.json"
PREREG_SHA = "da82b18a31ab"

FETCH_MONTHS = pd.period_range("2021-10", "2024-01", freq="M")  # not on disk before
PRE_FIRST_ISSUE = pd.Timestamp("2021-10-01")  # the cut dataset starts in 2021-10
PRE_LAST_ISSUE = pd.Timestamp("2023-12-30")
PRE_LAST_TARGET = h105.TRAIN_LAST_TARGET  # 2023-12-31 23:00 BRT
PRE_FEATS = list(h105.PRE_FEATS["eol"])
GEFS_COLS = list(h105.WS_COLS)
POT_COL = "gefs_pot_q50"
CUT_COLS = ["cut_frac_last", "cut_frac_30d"]
NEW_COLS = [POT_COL, *CUT_COLS]
TRAIL_DAYS = 30
WINDOW = union.WINDOW
ITEM6 = union.ITEM6
COVER = (0.78, 0.82)
Q = union.Q
ARMS = ("P", "A", "AC", "AG", "AGp", "AGl2")
PAIRS = (
    ("AG", "A"),
    ("AG", "AGp"),
    ("AG", "AC"),
    ("AC", "A"),
    ("AGp", "A"),
    ("AGl2", "AG"),
    ("AGl2", "A"),
    ("A", "P"),
    ("AG", "P"),
)
STD_METHODS = ("P", "A", "AC", "AG")
STD_PAIRS = (("AG", "A"), ("AG", "prog"), ("A", "prog"), ("AC", "A"))
_gains = h101._gains


# --------------------------------------------------------------------------- #
# Fetch (the ONS public bucket only)
# --------------------------------------------------------------------------- #


def fetch(months: Sequence[pd.Period] = FETCH_MONTHS, root: Path = CUT_ROOT) -> dict:
    """Download the missing monthly wind curtailment files (``ons_curtailment``), each
    once, and write a manifest with sha256, size and download time."""
    h105.refuse_open_meteo()
    entries = {}
    t0 = time.time()
    for m in months:
        path = oc.month_path(root, "eol", m)
        existed = path.exists()
        started = time.time()
        oc.download_month("eol", m, root)
        entries[str(m)] = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "downloaded": not existed,
            "seconds": round(time.time() - started, 1),
        }
        logger.info("%s: %s", m, entries[str(m)])
    manifest = {
        "url_example": oc.month_url("eol", months[0]),
        "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "wall_s": round(time.time() - t0, 1),
        "months": entries,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST.name).write_text(json.dumps(manifest, indent=1))
    return manifest


# --------------------------------------------------------------------------- #
# The potential and the pre-model
# --------------------------------------------------------------------------- #


def potential(frame: pd.DataFrame, hourly: pd.DataFrame) -> pd.Series:
    """``y + cut_mw`` of each row's target hour; NaN where the hour has no cut."""
    cut = hourly["cut_mw"][~hourly.index.duplicated()]
    tt = pd.DatetimeIndex(frame["target_time"])
    return pd.Series(
        frame["y"].to_numpy(float) + cut.reindex(tt).to_numpy(float), index=frame.index
    )


def premodel_rows(frame: pd.DataFrame, y_pot: pd.Series) -> pd.Series:
    """Training mask: issues 2021-10-01..2023-12-30, targets <= 2023-12-31 23:00, y and
    the potential finite, scale > 0, the three GEFS winds finite."""
    return (
        (frame["issue_date"] >= PRE_FIRST_ISSUE)
        & (frame["issue_date"] <= PRE_LAST_ISSUE)
        & (frame["target_time"] <= PRE_LAST_TARGET)
        & frame["y"].notna()
        & y_pot.notna()
        & (frame["scale"] > 0)
        & frame[GEFS_COLS].notna().all(axis=1)
    )


def fit_potential(frame: pd.DataFrame, y_pot: pd.Series) -> D1QuantileModel:
    """H105's wind pre-model fitted on the potential (``y`` replaced by ``y_pot`` on the
    training rows only)."""
    ok = premodel_rows(frame, y_pot)
    train = frame[ok].copy()
    train["y"] = y_pot[ok].to_numpy(float)
    return D1QuantileModel(PRE_FEATS).fit(train)


def potential_column(model: D1QuantileModel, frame: pd.DataFrame) -> pd.Series:
    """The pre-model's median over the row's ``scale``; NaN without the GEFS winds."""
    out = pd.Series(np.nan, index=frame.index, name=POT_COL)
    ok = frame[GEFS_COLS].notna().all(axis=1) & (frame["scale"] > 0)
    if ok.any():
        q50 = model.predict(frame[ok])["q0.5"].to_numpy(float)
        out[ok] = q50 / frame.loc[ok, "scale"].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# The cut regime known at 13:00 of D
# --------------------------------------------------------------------------- #


def cut_columns(
    hourly: pd.DataFrame, issue_days: pd.DatetimeIndex, *, lag_days: int = 1
) -> pd.DataFrame:
    """Per issue day: ``cut_frac_last`` (``ons_curtailment.curtailment_features``) and
    ``cut_frac_30d`` (cut over potential summed over the 30 days ending at D - lag), the
    newest day read checked by ``assert_curtailment_point_in_time``."""
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(issue_days).normalize().unique()))
    # the guard never accepts less than production's publication lag, whatever is asked
    bound = max(lag_days, oc.PUBLICATION_LAG_DAYS)
    feat, prov = oc.curtailment_features(hourly, days, lag_days=lag_days)
    oc.assert_curtailment_point_in_time(feat["issue_date"], prov, lag_days=bound)
    last_day = feat.groupby("issue_date")["cut_frac_last"].first()
    daily = oc._daily_table(hourly)
    daily.index = daily.index.tz_localize(None)
    full = daily[["cut", "pot"]].reindex(
        pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    )
    roll = full.rolling(TRAIL_DAYS, min_periods=TRAIL_DAYS).sum()
    newest = days - pd.Timedelta(days=lag_days)
    r = roll.reindex(newest)
    trail = (r["cut"] / r["pot"]).where(r["pot"] > 0).to_numpy()
    stamp = pd.Series(daily["last_ts"].reindex(newest).to_numpy(), index=days)
    oc.assert_curtailment_point_in_time(
        pd.Series(days),
        pd.DataFrame({"cut_frac_30d": stamp.to_numpy()}),
        lag_days=bound,
    )
    return pd.DataFrame(
        {
            "issue_date": days,
            "cut_frac_last": last_day.reindex(days).to_numpy(),
            "cut_frac_30d": trail,
        }
    )


def attach_cut(frame: pd.DataFrame, cut: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with the two cut columns joined by issue day (rows and index kept)."""
    got = frame[["issue_date"]].merge(cut, on="issue_date", how="left")
    out = frame.copy()
    out[CUT_COLS] = got[CUT_COLS].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def build(w: h100.World, raw: pd.DataFrame, hourly: pd.DataFrame) -> dict[str, Any]:
    """The pre-model, its column on the points frame and the cut columns (lags 1, 2)."""
    prod = w.frame
    g_prod = h105.gefs_features(raw, prod)
    fp = prod.copy()
    fp[GEFS_COLS] = g_prod[GEFS_COLS].to_numpy(float)
    y_pot = potential(fp, hourly)
    model = fit_potential(fp, y_pot)
    fa = w.frame_a.copy()
    g_a = h105.gefs_features(raw, fa)
    fa[GEFS_COLS] = g_a[GEFS_COLS].to_numpy(float)
    pot = potential_column(model, fa)
    days = pd.DatetimeIndex(fa["issue_date"].unique())
    base = w.frame_a.copy()
    base[POT_COL] = pot.to_numpy(float)
    ag = attach_cut(base, cut_columns(hourly, days, lag_days=1))
    ag2 = attach_cut(base, cut_columns(hourly, days, lag_days=2))
    ac = attach_cut(w.frame_a, cut_columns(hourly, days, lag_days=1))
    train = premodel_rows(fp, y_pot)
    cut_frac = (y_pot - fp["y"]) / y_pot
    return {
        "model": model,
        "frames": {"AC": ac, "AG": ag, "AGl2": ag2},
        "pot_mw": pot * fa["scale"],
        "fa": fa,
        "pre": {
            "train_rows": int(train.sum()),
            "train_days": int(fp.loc[train, "issue_date"].nunique()),
            "first_target": str(fp.loc[train, "target_time"].min()),
            "last_target": str(fp.loc[train, "target_time"].max()),
            "hours_cut_gt_1pct": float((cut_frac[train] > 0.01).mean()),
        },
    }


def run(
    w: h100.World, raw: pd.DataFrame, hourly: pd.DataFrame, arms: Sequence[str] = ARMS
) -> dict[str, Any]:
    b = build(w, raw, hourly)
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(w.frame, w.feats, NWP_TRAIN_START)
    if "A" in arms:
        raws["A"] = walk_forward(w.frame_a, w.feats_a, NWP_TRAIN_START)
    if "AC" in arms:
        raws["AC"] = walk_forward(
            b["frames"]["AC"], [*w.feats_a, *CUT_COLS], NWP_TRAIN_START
        )
    feats_g = [*w.feats_a, *NEW_COLS]
    if "AG" in arms:
        raws["AG"] = walk_forward(b["frames"]["AG"], feats_g, NWP_TRAIN_START)
    if "AGp" in arms:
        raws["AGp"] = walk_forward(
            placebo_days(b["frames"]["AG"], NEW_COLS), feats_g, NWP_TRAIN_START
        )
    if "AGl2" in arms:
        raws["AGl2"] = walk_forward(b["frames"]["AGl2"], feats_g, NWP_TRAIN_START)
    return {
        **b,
        "raw": raws,
        "arms": {k: ens.deliver(r, w.capacity) for k, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def evaluate(
    out: dict[str, Any], hourly: pd.DataFrame, ons: Any = None
) -> dict[str, Any]:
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
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "pairs": {f"{a}_{r}": _gains(y, days, q50, crps, a, r) for a, r in PAIRS},
        "pre": out["pre"],
    }
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            f"{a}_{r}": _gains(y, days, q50, crps, a, r, np.asarray(d.year == yr))
            for a, r in PAIRS
        }
        for yr in (2025, 2026)
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "AG_A": _gains(y, days, q50, crps, "AG", "A", s6),
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, v in rows.items():
        res["coverage"][k] = float(((y >= v["lo"]) & (y <= v["hi"])).mean())
        res["below"][k] = float((y <= v["q50"]).mean())
        res["width"][k] = float((v["hi"] - v["lo"]).mean())
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, v["dense"])))
    # the pre-model alone as a forecast of the potential (MW), on the scored hours
    fa = out["fa"]
    look = pd.Series(
        out["pot_mw"].to_numpy(float),
        index=pd.MultiIndex.from_frame(fa[["issue_date", "hour"]]),
    )
    pot_mw = look.reindex(pd.MultiIndex.from_arrays([days, keys["hour"]])).to_numpy(
        float
    )
    cut = (
        hourly["cut_mw"][~hourly.index.duplicated()]
        .reindex(rows["P"]["target_time"])
        .to_numpy(float)
    )
    y_pot = y + cut
    fin = np.isfinite(pot_mw) & np.isfinite(y_pot)
    res["premodel_scored"] = {
        "hours": int(fin.sum()),
        "rmse_vs_potential_mw": float(
            np.sqrt(np.mean((pot_mw[fin] - y_pot[fin]) ** 2))
        ),
        "rmse_vs_realised_mw": float(np.sqrt(np.mean((pot_mw[fin] - y[fin]) ** 2))),
        "bias_vs_potential_mw": float(np.mean(pot_mw[fin] - y_pot[fin])),
    }
    res["standard"] = (
        h100.standard(rows, days, ons, methods=STD_METHODS, pairs=STD_PAIRS)
        if ons is not None
        else None
    )
    return res


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    pr = res["pairs"]
    lo, hi = COVER
    items = {
        "1_crps": pr["AG_A"]["crps"][1] > 0,
        "2_placebo": pr["AG_AGp"]["crps"][1] > 0,
        "3_over_cut": pr["AG_AC"]["crps"][1] > 0,
        "4_2026": res["item6"]["AG_A"]["crps"][0] >= 0,
        "5_rmse": pr["AG_A"]["rmse"][0] >= 0,
        "6_calib": lo <= res["coverage"]["AG"] <= hi
        and res["pit_dev"]["AG"] <= res["pit_dev"]["A"] + 0.01,
        "7_equality": bool(eq["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    i6 = res["item6"]["AG_A"]
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0),
    }


def importance(w: h100.World, frame: pd.DataFrame) -> dict[str, Any]:
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    feats = [*w.feats_a, *NEW_COLS]
    model = fit_month_model(frame, feats, NWP_TRAIN_START, last)
    gain = np.zeros(len(feats))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(feats, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    return {
        "month": str(last.date()),
        "n": len(feats),
        "new": {c: share[c] for c in NEW_COLS},
        "rank": {c: 1 + ranked.index(c) for c in NEW_COLS},
        "top": [(c, share[c]) for c in ranked[:8]],
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _pct(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} % [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _pp(t: Sequence[float]) -> str:
    return f"{100 * t[0]:+.2f} pp [{100 * t[1]:+.2f}; {100 * t[2]:+.2f}]"


def _yes(b: bool) -> str:
    return "vale" if b else "**não vale**"


ITEMS = {
    "1_crps": "1 AG contra A com IC 95 % > 0",
    "2_placebo": "2 AG contra AGp com IC 95 % > 0",
    "3_over_cut": "3 AG contra AC com IC 95 % > 0",
    "4_2026": "4 2026 contra A pontual ≥ 0",
    "5_rmse": "5 RMSE do q50 contra A ≥ 0",
    "6_calib": "6 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01",
    "7_equality": "7 igualdade (P e A)",
}


def _std_lines(s: dict | None) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    lines = [
        "| horas | n horas (dias) | NMAE P | NMAE A | NMAE AC | NMAE AG | NMAE ONS prog | AG − A | AC − A | AG − ONS |",
        "|---|---|---|---|---|---|---|---|---|---|",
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
            + f" | {diff('AG-A')} | {diff('AC-A')} | {diff('AG-prog')} |"
        )
    return lines


def render(
    res: dict, verdict: dict, eq: dict, imp: dict, info: dict, today: str
) -> str:
    pr, by, i6, pre, ps = (
        res["pairs"],
        res["by_year"],
        res["item6"],
        res["pre"],
        res["premodel_scored"],
    )
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_gefs_potential.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G107), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_ne_gefs_potential.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número. Caches de NWP lidos como estão e toda conexão recusada.",
        "",
        f"Insumos: o quadro de produção e o dos pontos da H50 ({info['rows_points']} linhas), o realizado até {info['y_last']}, o "
        f"GEFS da H105 ({info['gefs_runs']} corridas), o corte do ONS de {info['cut_first']} a {info['cut_last']} "
        f"(manifesto do download: {info['fetched_months']} meses baixados, {info['fetched_mb']:.0f} MB), a capacidade SIGA e o "
        f"calibrador de produção. Load médio de 1 / 5 / 15 min no início e no fim: {info.get('load_start')} / {info.get('load_end')}.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade:** P contra o cache de produção {eq['P']['rows']} linhas, |Δ| máx. {eq['P']['max_abs']:.2e}; A contra "
        f"`operational_d1_preds_points_A.parquet` {eq['A']['rows']} linhas, |Δ| máx. {eq['A']['max_abs']:.2e} → "
        f"{'reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- **Pré-modelo do potencial:** {pre['train_rows']} linhas de treino em {pre['train_days']} dias de emissão, alvos "
        f"{pre['first_target']}..{pre['last_target']}; horas de treino com corte > 1 % do potencial: {100 * pre['hours_cut_gt_1pct']:.1f} %. "
        f"Sozinho, nas horas pontuadas ({ps['hours']}): RMSE da mediana contra o potencial {ps['rmse_vs_potential_mw']:.0f} MW "
        f"(viés {ps['bias_vs_potential_mw']:+.0f} MW), contra o realizado {ps['rmse_vs_realised_mw']:.0f} MW.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias ({res['first_day']}..{res['last_day']}), as mesmas em todos os braços.",
        "",
        "### Braços",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in ARMS:
        lines.append(
            f"| {k} | {res['crps'][k]:.1f} | {res['rmse'][k]:.1f} | {res['coverage'][k]:.3f} | {res['width'][k]:.0f} | "
            f"{res['below'][k]:.3f} | {res['pit_dev'][k]:.4f} |"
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
        "### Portão G107",
        "",
        "; ".join(f"{ITEMS[k]} {_yes(v)}" for k, v in verdict["items"].items()) + ".",
        "",
        "**Resultado de G107:** "
        + (
            "**vale**: AG é **candidata a sombra** `ne_points_gefs_pot` (declarar é decisão do Tier 1, depois de medir a pontualidade do GEFS)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**."
        ),
        "",
        f"<!-- G107 {json.dumps(jsonable(verdict), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a `ne_points`, A)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias): AG contra A CRPS {_pct(i6['AG_A']['crps'])}, RMSE "
        f"{_pct(i6['AG_A']['rmse'])} → {'entraria na família' if verdict['family'] else 'não entra na família'}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, "
        "estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra "
        "menos). O `val_programado` sai ~7 h depois da emissão das 13:00.",
        "",
        *_std_lines(res["standard"]),
        "",
        "### Descritivas (não decidem)",
        "",
        f"Importância no último ajuste de AG (mês {imp['month']}, {imp['n']} colunas): "
        + ", ".join(
            f"`{c}` {100 * imp['new'][c]:.1f} % (posição {imp['rank'][c]})"
            for c in NEW_COLS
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


def load_cut(root: Path = CUT_ROOT) -> pd.DataFrame:
    last = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M")
    return oc.load_hourly("eol", root, pd.period_range("2021-10", last, freq="M"))


def describe() -> int:
    import standard_metrics as sm

    w, info = h100.real_world()  # offline guards, NEML_NWP_OFFLINE required
    info["load_start"] = [round(x, 2) for x in os.getloadavg()]
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"months": {}}
    info["fetched_months"] = sum(
        1 for m in manifest["months"].values() if m["downloaded"]
    )
    info["fetched_mb"] = sum(m["bytes"] for m in manifest["months"].values()) / 1e6
    raw, meta = ens.load_raw(h105.RUNS_DIR)
    info["gefs_runs"] = meta["files"]
    hourly = load_cut()
    info["cut_first"], info["cut_last"] = (
        str(hourly.index.min()),
        str(hourly.index.max()),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pre = h101.run(w, arms=("P", "A"))
    eq = h101.equality(pre)
    logger.info("equality %s", eq)
    if not eq["ok"]:
        raise SystemExit(f"P or A does not reproduce its recording: {eq}")
    out = run(w, raw, hourly)
    for k in ("P", "A"):
        pd.testing.assert_frame_equal(out["raw"][k], pre["raw"][k], check_exact=True)
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(out, hourly, (series["prog"], cut))
    verdict = gate(res, eq)
    imp = importance(w, out["frames"]["AG"])
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    out["frames"]["AG"][["issue_date", "hour", *NEW_COLS]].to_parquet(
        OUT_DIR / "cols.parquet"
    )
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {
                    "results": res,
                    "equality": eq,
                    "verdict": verdict,
                    "importance": imp,
                    "info": info,
                    "manifest": manifest,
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
    logger.info("G107: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("fetch", "describe"), required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.stage == "fetch":
        fetch()
        return 0
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
