#!/usr/bin/env python
"""H110a: the plants (Cacimbas; Malhadinha the control) with the cut regime of the plant
and of the NE in a location stage after the production mixture.

Pre-registered in ``docs/results/plants_cut.md`` (section "Pré-registro", sha256
``b42b250b1135...09945c``, commit 1b9fe89, before any code). Development data only: the
gate G110 decides whether the variant becomes a shadow candidate, never a promotion.

* the stage: for every month M, a median LightGBM (``WIND_PARAMS``, 300 trees) of the
  normalised residual ``(y - m50) / C`` of the bias-corrected production mixture (w 0.8)
  on ``hour``, ``m50 / C`` and the arm's cut columns, trained on the rows with issue day
  >= 2024-10-01 and target <= ``obs_cutoff(M)`` (< 60 issue days -> no shift); its
  ``C * r`` is added to q0.1/q0.5/q0.9 before the production calibrator;
* the cut columns known at 13:00 of D: the plant's ``pcut_d1`` / ``pcut_30d`` (mean cut
  / capacity over the 24 / 720 hours to D-1 23:00) and H108's NE ``cut_frac_last`` /
  ``cut_frac_30d``; the placebos take the 4 columns of H108's donor issue days;
* arms: P (production), R (the primary), R1 / R3 (placebos), descriptive R0 (the stage
  without the cut), Rpl, Rne, Q8 (the 4 columns in the LightGBM), P_L, Q_L.

    NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 python scripts/experiments/plants_cut.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import lightgbm as lgb
import ne_gefs_potential as h107
import ne_points_cut as h108
import numpy as np
import pandas as pd
import plants_d1
import plants_ens_mos as h99
import plants_ifs_ens as h86
import plants_obs_wind as pw
import plants_points as h106
from algo_gate import jsonable, write_result
from operational_d1 import CALIBRATOR, WARMUP_START, make_calibrator
from pit_recal import Q50

from data import cut_features as cf
from data.operational import obs_cutoff
from data.sources import ons_curtailment as oc
from evaluation.probabilistic import dense_walk_forward
from models import d1

logger = logging.getLogger("plants_cut")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "plants_cut.md"
OUT_DIR = ROOT / "data" / "processed" / "plants_cut"
PREREG_SHA = "b42b250b1135"

PLANTS = ("cacimbas", "malhadinha")
CELL, CONTROL = PLANTS
WINDOW = pw.WINDOW
Q3 = h99.Q3
W_PROD = h99.W_PROD
PLANT_COLS = ["pcut_d1", "pcut_30d"]
NE_COLS = list(h107.CUT_COLS)
CUT4 = [*PLANT_COLS, *NE_COLS]
BASE = ["hour", "m50_frac"]
STAGE_FEATS = {
    "R0": BASE,
    "R": [*BASE, *CUT4],
    "R1": [*BASE, *CUT4],
    "R3": [*BASE, *CUT4],
    "Rpl": [*BASE, *PLANT_COLS],
    "Rne": [*BASE, *NE_COLS],
}
STAGE_PARAMS: dict[str, Any] = {
    **{
        k: d1._PARAMS[k]
        for k in (
            "random_state",
            "n_jobs",
            "deterministic",
            "force_row_wise",
            "verbose",
        )
    },
    **d1.WIND_PARAMS,
    "n_estimators": 300,
    "objective": "quantile",
    "alpha": 0.5,
}
MIN_STAGE_DAYS = 60
COVER = (0.77, 0.83)
PIT_SLACK = 0.01
CONTROL_LO = -0.005
COMPARISONS = {
    "R vs P": ("R", "P"),
    "R vs R1": ("R", "R1"),
    "R vs R3": ("R", "R3"),
    "R0 vs P": ("R0", "P"),
    "R vs R0": ("R", "R0"),
    "Rpl vs P": ("Rpl", "P"),
    "Rne vs P": ("Rne", "P"),
    "R1 vs P": ("R1", "P"),
    "R3 vs P": ("R3", "P"),
    "Q8 vs P": ("Q8", "P"),
    "Q_L vs P_L": ("Q_L", "P_L"),
}
ARM_ORDER = ("P", "R", "R1", "R3", "R0", "Rpl", "Rne", "Q8", "P_L", "Q_L")
STD_METHODS = ("P", "R", "Q8", "prev", "prog")
STD_PAIRS = [("R", "P"), ("R", "prev"), ("R", "prog"), ("P", "prog")]


# --------------------------------------------------------------------------- #
# The cut columns known at 13:00 of D
# --------------------------------------------------------------------------- #


def plant_cut_columns(
    cut: pd.Series, capacity: float, issue_days: pd.DatetimeIndex, *, lag_days: int = 1
) -> pd.DataFrame:
    """Per issue day D: the mean of cut / capacity over the 24 and the 720 hours that
    end at ``obs_cutoff(D)`` (D-1 23:00; one day earlier per extra lag day), NaN when
    an hour is missing; the newest hour read is checked by the point-in-time guard."""
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(issue_days).normalize().unique()))
    share = cut.astype(float) / capacity
    share = share.reindex(
        pd.date_range(share.index.min(), share.index.max(), freq="1h")
    )
    read_at = pd.DatetimeIndex([obs_cutoff(d) for d in days]) - pd.Timedelta(
        days=lag_days - 1
    )
    oc.assert_curtailment_point_in_time(
        pd.Series(days),
        pd.DataFrame({c: read_at for c in PLANT_COLS}),
        lag_days=max(lag_days, oc.PUBLICATION_LAG_DAYS),
    )
    return pd.DataFrame(
        {
            "issue_date": days,
            "pcut_d1": cf._at(share.rolling(24, min_periods=24).mean(), read_at),
            "pcut_30d": cf._at(share.rolling(720, min_periods=720).mean(), read_at),
        }
    )


def cut_frame(
    cut: pd.Series,
    capacity: float,
    ne_hourly: pd.DataFrame,
    issue_days: pd.DatetimeIndex,
    donor: Callable[[pd.Timestamp], pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """The 4 columns per issue day D, of D itself or (``donor``) of the issue day
    ``donor(D)``, in which case nothing newer than D - 31 days is read."""
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(issue_days).normalize().unique()))
    if donor is None:
        plant = plant_cut_columns(cut, capacity, days)
        ne = h107.cut_columns(ne_hourly, days, lag_days=1)
    else:
        src = pd.DatetimeIndex([donor(d) for d in days])
        read_at = pd.DatetimeIndex([obs_cutoff(d) for d in src])
        oc.assert_curtailment_point_in_time(
            pd.Series(days),
            pd.DataFrame({c: read_at for c in PLANT_COLS}),
            lag_days=h108.PAST_LAG,
        )
        at = plant_cut_columns(cut, capacity, src).set_index("issue_date")
        plant = at.reindex(src)[PLANT_COLS].reset_index(drop=True)
        plant.insert(0, "issue_date", days)
        ne = h108.past_columns(ne_hourly, days, donor)
    out = plant.merge(ne, on="issue_date", how="left", validate="one_to_one")
    return out[["issue_date", *CUT4]]


def attach(
    frame: pd.DataFrame, cols: pd.DataFrame, names: Sequence[str]
) -> pd.DataFrame:
    """``frame`` (rows and index kept) with the per-day columns joined by issue day."""
    got = frame[["issue_date"]].merge(
        cols[["issue_date", *names]],
        on="issue_date",
        how="left",
        validate="many_to_one",
    )
    out = frame.copy()
    out[list(names)] = got[list(names)].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# The mixture, the stage, delivery
# --------------------------------------------------------------------------- #


def mixed(
    raw: pd.DataFrame, plant: Any, members: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """The production mixture before the calibrator: LightGBM -> 14-day bias -> w 0.8."""
    bias = plants_d1.recipe(plant)["bias"]
    return h99.mix(plant, plants_d1.apply_bias(plant, raw, bias), members, bias, W_PROD)


def stage_shift(
    final: pd.DataFrame, plant: Any, cols: pd.DataFrame | None, feats: Sequence[str]
) -> tuple[pd.Series, dict[str, Any]]:
    """The registered stage: the shift in MW of every row of ``final``, month by month."""
    cap = float(plant.capacity_mw)
    x = final[["issue_date", "hour", "target_time", "y"]].copy()
    x["m50_frac"] = final["q0.5"].to_numpy(float) / cap
    extra = [f for f in feats if f not in BASE]
    if extra:
        x = attach(x, cols, extra)
    r = (final["y"].to_numpy(float) - final["q0.5"].to_numpy(float)) / cap
    ok = np.isfinite(r) & np.isfinite(x["m50_frac"].to_numpy())
    month = h106.months_of(final)
    shift = pd.Series(0.0, index=final.index)
    info: dict[str, Any] = {"days": {}, "model": None}
    for m in sorted(month.unique()):
        m = pd.Timestamp(m)
        train = (
            ok
            & (final["issue_date"] >= WARMUP_START).to_numpy()
            & (final["target_time"] <= obs_cutoff(m)).to_numpy()
        )
        n_days = int(final.loc[train, "issue_date"].nunique())
        info["days"][m] = n_days
        if n_days < MIN_STAGE_DAYS:
            continue
        model = lgb.LGBMRegressor(**STAGE_PARAMS).fit(
            x.loc[train, list(feats)], r[train]
        )
        rows = (month == m).to_numpy()
        shift[rows] = cap * model.predict(x.loc[rows, list(feats)])
        info["model"] = model
    return shift, info


def calibrate(
    final: pd.DataFrame, raw: pd.DataFrame, plant: Any, shift: pd.Series | None = None
) -> pd.DataFrame:
    """``plants_ens_mos.deliver`` from the mixture on, with the stage's shift added to
    the 3 quantiles first (the same shift in each)."""
    final = final.copy()
    if shift is not None:
        add = shift.reindex(final.index).to_numpy(float)[:, None]
        final[Q3] = final[Q3].to_numpy(float) + add
    out, grid, _ = dense_walk_forward(final, make_calibrator(CALIBRATOR[plant.tech]))
    cap = plant.capacity_mw
    res = final[["issue_date", "hour", "target_time", "y", *Q3]].copy()
    res["clearsky_ghi"] = np.nan
    res["conf_lo"] = out["conf_lo"].reindex(res.index).clip(0, cap).to_numpy()
    res["conf_hi"] = out["conf_hi"].reindex(res.index).clip(0, cap).to_numpy()
    res.attrs = {"dense": grid.reindex(res.index).to_numpy(), "raw": raw}
    if shift is not None:
        res.attrs["shift"] = shift.reindex(res.index).to_numpy(float)
    return res


def deliver_all(
    raws: Mapping[str, pd.DataFrame],
    plant: Any,
    members: Mapping[str, pd.DataFrame],
    cols: Mapping[str, pd.DataFrame],
    arms: Sequence[str] = ARM_ORDER,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Every delivered arm; ``cols``: "real", "d1", "d3" -> the 4 columns per day."""
    out: dict[str, pd.DataFrame] = {"P": h99.deliver(raws["P"], plant, members, W_PROD)}
    final = mixed(raws["P"], plant, members)
    source = {"R": "real", "R1": "d1", "R3": "d3", "Rpl": "real", "Rne": "real"}
    stages: dict[str, Any] = {}
    for k in ("R", "R1", "R3", "R0", "Rpl", "Rne"):
        if k not in arms:
            continue
        shift, info = stage_shift(
            final, plant, cols.get(source.get(k, "real")), STAGE_FEATS[k]
        )
        out[k] = calibrate(final, raws["P"], plant, shift)
        stages[k] = info
    if "Q" in raws:
        if "Q8" in arms:
            out["Q8"] = h99.deliver(raws["Q"], plant, members, W_PROD)
        if "Q_L" in arms:
            out["Q_L"] = h99.deliver(raws["Q"], plant, {}, W_PROD)
    if "P_L" in arms:
        out["P_L"] = h99.deliver(raws["P"], plant, {}, W_PROD)
    return out, stages


def zero_shift_equality(
    raw: pd.DataFrame, plant: Any, members: Mapping[str, pd.DataFrame]
) -> dict[str, Any]:
    """Item 8: the delivery with a zero shift in every month is P bit for bit."""
    p = h99.deliver(raw, plant, members, W_PROD)
    final = mixed(raw, plant, members)
    z = calibrate(final, raw, plant, pd.Series(0.0, index=final.index))
    same = all(
        np.array_equal(p[c].to_numpy(float), z[c].to_numpy(float), equal_nan=True)
        for c in [*Q3, "conf_lo", "conf_hi"]
    ) and np.array_equal(p.attrs["dense"], z.attrs["dense"], equal_nan=True)
    return {"ok": bool(same), "rows": int(len(p))}


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def score(delivered: dict[str, pd.DataFrame], spec: Any) -> dict[str, Any]:
    with mock.patch.object(h99, "COMPARISONS", COMPARISONS):
        return h99.score(delivered, spec)


def standard(
    delivered: dict[str, pd.DataFrame], ok: np.ndarray, plant: Any
) -> dict[str, Any]:
    """NMAE / NRMSE in % of the capacity of P, R, Q8 and the ONS ``prev``/``prog`` on
    the scored rows where the ONS exists, all hours / with cut / without cut; and R's
    mean |shift| in MW by cut state."""
    import standard_metrics as sm

    ons, cut, info = sm.plant_ons(plant.id)
    base = delivered["P"][ok]
    tt = pd.DatetimeIndex(base["target_time"])
    df = pd.DataFrame(
        {
            "day": base["issue_date"].to_numpy(),
            "y": base["y"].to_numpy(float),
            "cap": float(plant.capacity_mw),
            **{k: delivered[k].attrs["dense"][ok][:, Q50] for k in ("P", "R", "Q8")},
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    shift = np.abs(delivered["R"].attrs["shift"][ok])
    none = np.empty((len(df), 0))
    cap_ref = float(plant.capacity_mw)
    out: dict[str, Any] = {
        "info": info,
        "todas": sm.score(df, none, list(STD_METHODS), cap_ref, pairs=STD_PAIRS),
        "shift_mw": {"todas": float(np.mean(shift))},
    }
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(
            df[sel], none[sel], list(STD_METHODS), cap_ref, pairs=STD_PAIRS
        )
        out["shift_mw"][state] = float(np.mean(shift[sel])) if sel.any() else None
    return out


def gate(results: dict[str, Any], equality: dict[str, Any]) -> dict[str, Any]:
    """G110 items 1-8: the Cacimbas cell, the Malhadinha control, equality."""
    c = results[CELL]
    rp, r1, r3 = (c["cmp"][k] for k in ("R vs P", "R vs R1", "R vs R3"))
    m = results[CONTROL]["cmp"]["R vs P"]
    arm = c["arms"]["R"]
    items = {
        "1_crps": bool(rp["crps95"][1] > 0),
        "2_month": bool(r1["crps95"][1] > 0),
        "3_quarter": bool(r3["crps95"][1] > 0),
        "4_2026": bool(rp["crps95_2026"][0] >= 0),
        "5_rmse": bool(rp["rmse"][0] >= 0),
        "6_calib": bool(
            COVER[0] <= arm["cover"] <= COVER[1]
            and arm["pit_dev"] <= c["arms"]["P"]["pit_dev"] + PIT_SLACK
        ),
        "7_control": bool(
            m["crps95"][0] >= 0
            and m["rmse"][0] >= 0
            and m["crps95"][1] >= CONTROL_LO
            and m["rmse"][1] >= CONTROL_LO
        ),
        "8_equality": bool(all(v["ok"] for v in equality.values())),
    }
    holds = all(items.values())
    holm = bool(rp["crps95_2026"][1] > 0 and rp["rmse_2026"][1] > 0)
    return {"items": items, "holds": holds, "family": bool(holds and holm)}


def importance(model: Any) -> dict[str, float]:
    if model is None:
        return {}
    b = model.booster_
    gain = dict(zip(b.feature_name(), b.feature_importance("gain"), strict=True))
    total = float(sum(gain.values())) or 1.0
    return {f: float(g) / total for f, g in gain.items()}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

_pct, _pc, _pp, _yes = h106._pct, h106._pc, h106._pp, h106._yes
STD_LABEL = h106.STD_LABEL
ITEMS = {
    "1_crps": "1 CRPS de R contra P com IC > 0 (Cacimbas)",
    "2_month": "2 R contra R1 (doador do mês anterior) com IC > 0",
    "3_quarter": "3 R contra R3 (doador de 3 meses antes) com IC > 0",
    "4_2026": "4 R contra P em 2026 ≥ 0",
    "5_rmse": "5 RMSE da mediana de R contra P ≥ 0",
    "6_calib": "6 cobertura de R 0,80 ± 0,03 e PIT ≤ P + 0,01",
    "7_control": "7 controle Malhadinha (R contra P: pontual ≥ 0 e limite inferior ≥ −0,5 %, CRPS e RMSE)",
    "8_equality": "8 igualdade (P = caches de produção; deslocamento zero = P bit a bit)",
}


def _std_table(block: dict | None) -> list[str]:
    with (
        mock.patch.object(h106, "STD_METHODS", STD_METHODS),
        mock.patch.object(h106, "STD_PAIRS", STD_PAIRS),
    ):
        return h106._std_table(block)


def render(results: dict, equality: dict, verdict: dict, today: str) -> str:
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/plants_cut.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G110), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_plants_cut.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número.",
        "",
        "Insumos: o quadro de produção das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção "
        "(`plants_obs_wind.cached_members`), o corte por usina e o do NE dos arquivos mensais do ONS em `data/raw/ons_curtailment/`, "
        "o calibrador `mondrian_median_aci` e o cache do ONS de `ons_compare` (métricas padrão). Versões: "
        + ", ".join(f"{k} {v}" for k, v in results[CELL]["versions"].items())
        + f". Load médio no início e no fim: {results[CELL].get('load')}.",
        "",
        "### Verificações",
        "",
    ]
    for pid in PLANTS:
        r, eq = results[pid], equality[pid]
        lines.append(
            f"- {pid.capitalize()}: {r['n_rows']} horas pontuadas em {r['n_days']} dias, as mesmas em todos os braços; P contra os "
            f"caches de produção → {'reproduz' if eq['caches']['ok'] else '**defeito**'} "
            f"({json.dumps({k: v for k, v in eq['caches'].items() if k != 'ok'}, default=float)}); entrega com deslocamento zero → "
            f"{'P bit a bit' if eq['zero']['ok'] else '**defeito**'}; meses com a etapa ativa em R: {r['stage_months']}; "
            f"NaN nas 4 colunas de corte das linhas pontuadas: {json.dumps(r['nan'], default=float)}."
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
        sh = r["standard"]["shift_mw"]
        lines += [
            "",
            "Importância (ganho) no último ajuste da etapa de R: "
            + ", ".join(
                f"`{f}` {100 * g:.1f} %"
                for f, g in sorted(imp.items(), key=lambda t: -t[1])
            )
            + f". Deslocamento médio |C · r̂| de R nas linhas pontuadas: {sh['todas']:.2f} MW (com corte "
            + (f"{sh['com']:.2f}" if sh.get("com") is not None else "—")
            + ", sem corte "
            + (f"{sh['sem']:.2f}" if sh.get("sem") is not None else "—")
            + ").",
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
    lines += ["", "### Portão G110", "", "| item | vale? |", "|---|---|"]
    lines += [f"| {ITEMS[k]} | {_yes(v)} |" for k, v in verdict["items"].items()]
    c26 = results[CELL]["cmp"]["R vs P"]
    lines += [
        "",
        "**Resultado de G110:** "
        + (
            "**vale**: a variante R é **candidata a sombra** `plants_cut` na Cacimbas (nada é declarado por este estudo)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**, nada é emitido nem declarado."
        ),
        "",
        f"<!-- G110 {json.dumps(verdict, sort_keys=True)} -->",
        "",
        "### Família de Holm (relato)",
        "",
        f"Recorte 2026, Cacimbas, R contra P: CRPS {_pct(c26['crps95_2026'])}, RMSE {_pct(c26['rmse_2026'])} → "
        + ("entraria na família." if verdict["family"] else "não entra na família."),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def run_plant(
    plant: Any, settings: Any, oni: Any, ne_hourly: pd.DataFrame
) -> tuple[dict, dict]:
    import os

    from eval_report import specs

    nwp = plants_d1.stage_nwp(settings, [plant])
    extra = plants_d1.stage_nwp_extra(settings, [plant])
    frame, feats, _gen = pw.production_frame(plant, settings, nwp, extra, oni)
    members = pw.cached_members(settings, plant, frame, feats, _gen)
    # item 8 first: P against the production caches, the zero shift; stop otherwise
    p_raw = pw.walk_forward(frame, feats, plant)
    eq: dict[str, Any] = {
        "caches": pw.reproduces_caches(
            plant, h99.deliver(p_raw, plant, members, W_PROD)
        ),
        "zero": zero_shift_equality(p_raw, plant, members),
    }
    eq["ok"] = bool(eq["caches"]["ok"] and eq["zero"]["ok"])
    logger.info("%s: equality %s", plant.id, eq)
    if not eq["ok"]:
        raise SystemExit(f"{plant.id}: P does not reproduce production: {eq}")
    cut = cf.load_cut_hourly(plant)
    days = pd.DatetimeIndex(frame["issue_date"].unique())
    cols = {
        "real": cut_frame(cut, plant.capacity_mw, ne_hourly, days),
        "d1": cut_frame(cut, plant.capacity_mw, ne_hourly, days, h108.donor_1),
        "d3": cut_frame(cut, plant.capacity_mw, ne_hourly, days, h108.donor_3),
    }
    q_raw = pw.walk_forward(attach(frame, cols["real"], CUT4), [*feats, *CUT4], plant)
    delivered, stages = deliver_all({"P": p_raw, "Q": q_raw}, plant, members, cols)
    spec = next(s for s in specs() if s.id == plant.id)
    res = score(delivered, spec)
    ok = h106.scored_mask(delivered, spec)
    scored = attach(frame, cols["real"], CUT4).loc[delivered["P"].index[ok]]
    res["nan"] = {c: float(scored[c].isna().mean()) for c in CUT4}
    res["stage_months"] = sum(
        1 for n in stages["R"]["days"].values() if n >= MIN_STAGE_DAYS
    )
    res["importance"] = importance(stages["R"]["model"])
    res["standard"] = standard(delivered, ok, plant)
    res["capacity"] = float(plant.capacity_mw)
    res["versions"] = h106.versions()
    res["load"] = [round(x, 2) for x in os.getloadavg()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, a in delivered.items():
        np.save(OUT_DIR / f"{plant.id}_dense_{k}.npy", a.attrs["dense"])
        rows = a.drop(columns=["clearsky_ghi"]).copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"{plant.id}_arm_{k}.parquet")
    return res, eq


def describe() -> int:
    from operational_d1 import ONI_CACHE

    h86.offline()

    from data.config import Settings
    from data.plants import load_plants
    from data.sources.enso import fetch_oni

    settings = Settings()
    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    oni = fetch_oni(cache_path=ONI_CACHE)
    ne_hourly = h107.load_cut()
    results, equality = {}, {}
    for pid in PLANTS:
        results[pid], equality[pid] = run_plant(plants[pid], settings, oni, ne_hourly)
        logger.info("%s done", pid)
    v = gate(results, equality)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable({"results": results, "equality": equality, "verdict": v}),
            indent=1,
            default=float,
        )
    )
    write_result(
        DOC,
        PREREG_SHA,
        render(results, equality, v, pd.Timestamp.now("UTC-03:00").date().isoformat()),
    )
    logger.info("G110: %s", v)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
