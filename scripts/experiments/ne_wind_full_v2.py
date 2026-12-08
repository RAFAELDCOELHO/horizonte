#!/usr/bin/env python
"""H111a: the NE wind with the realised curtailment AND the ONS plan of D on top of H50's
regional points (ACV, H108's best descriptive arm, now the primary), against AC and two
strictly-past placebos of the plan.

Pre-registered in ``docs/results/ne_wind_full_v2.md`` (section "Pré-registro", sha256
``fac3e9809c70...aca13c``, commit e6db6e8, before any code). Development data only.

* AC = A + ``cut_frac_last`` + ``cut_frac_30d`` (lag 1), H108's control;
* ACV = AC + H100's 4 plan columns of D (the plan of D, out at ~17-21 h of D-1);
* ACVp / ACVp3 = ACV with only the 4 plan columns swapped for those of the issue day
  ``ne_points_cut.donor_1(D)`` / ``donor_3(D)``: no plan newer than D - 30 days is read.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_wind_full_v2.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ne_gefs_potential as h107
import ne_ifs_ens as ens
import ne_points_cut as h108
import ne_points_reg as h101
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
import plan_cut_state as plan
from algo_gate import jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward

from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.forecasting import LeakageError

logger = logging.getLogger("ne_wind_full_v2")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_wind_full_v2.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_wind_full_v2"
PREREG_SHA = "fac3e9809c70"

CUT_COLS = h108.CUT_COLS
PLAN_COLS = h108.PLAN_COLS
MIN_GAP_DAYS = h108.MIN_GAP_DAYS  # the plan donor is at least this far before D
WINDOW = union.WINDOW
ITEM6 = union.ITEM6
COVER = h108.COVER
Q = union.Q
ARMS = ("P", "A", "AC", "ACV", "ACVp", "ACVp3")
DONORS = {"ACVp": h108.donor_1, "ACVp3": h108.donor_3}
PAIRS = (
    ("ACV", "AC"),
    ("ACV", "ACVp"),
    ("ACV", "ACVp3"),
    ("ACV", "A"),
    ("AC", "A"),
    ("ACVp", "AC"),
    ("ACVp3", "AC"),
    ("A", "P"),
    ("ACV", "P"),
)
STD_METHODS = ("P", "A", "AC", "ACV")
STD_PAIRS = (("ACV", "AC"), ("ACV", "prog"), ("AC", "prog"), ("ACV", "A"))
# H108's arms table (docs/results/ne_points_cut.md, "Resultado"), the printed digits
H108_HOURS, H108_DAYS = 15414, 646
H108_TABLE = {
    "AC": {
        "crps": 960.5,
        "rmse": 1812.9,
        "coverage": 0.799,
        "width": 4285,
        "below": 0.587,
        "pit_dev": 0.0271,
    },
    "ACV": {
        "crps": 937.0,
        "rmse": 1748.2,
        "coverage": 0.799,
        "width": 4184,
        "below": 0.580,
        "pit_dev": 0.0253,
    },
}
DIGITS = {"crps": 1, "rmse": 1, "coverage": 3, "width": 0, "below": 3, "pit_dev": 4}
_gains = h101._gains


# --------------------------------------------------------------------------- #
# The plan placebo: the 4 plan columns of a strictly-past donor issue day
# --------------------------------------------------------------------------- #


def past_plan(
    w: h100.World,
    issue_days: Sequence[pd.Timestamp],
    donor: Callable[[pd.Timestamp], pd.Timestamp],
) -> pd.DataFrame:
    """Per issue day D and target hour: the 4 plan columns ACV has on the issue day
    ``donor(D)`` (the plan of that day, its capacity), relabelled to D. A donor closer
    than ``MIN_GAP_DAYS`` to D is refused."""
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(issue_days).normalize().unique()))
    src = pd.DatetimeIndex([donor(d) for d in days])
    gap = (days - src).days
    if (gap < MIN_GAP_DAYS).any():
        bad = days[gap < MIN_GAP_DAYS][0]
        raise LeakageError(f"plan donor of {bad.date()} is < {MIN_GAP_DAYS} days back")
    uniq = list(pd.DatetimeIndex(sorted(src.unique())))
    cols, _ = plan.plan_columns(uniq, {w.series.id: w.series})
    keyed = cols[w.series.id].set_index(["issue_date", "hour"])[PLAN_COLS]
    hours = np.tile(np.arange(24), len(days))
    got = keyed.reindex(
        pd.MultiIndex.from_arrays([np.repeat(src.to_numpy(), 24), hours])
    ).to_numpy(float)
    out = pd.DataFrame({"issue_date": np.repeat(days.to_numpy(), 24), "hour": hours})
    out[PLAN_COLS] = got
    return out


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def frames(
    w: h100.World, hourly: pd.DataFrame, arms: Sequence[str] = ARMS
) -> dict[str, pd.DataFrame]:
    """AC and ACV are H108's frames; a placebo is the points frame with the donor's plan
    columns and D's own cut columns, built the way H108 builds ACV."""
    out = {k: v for k, v in h108.frames(w, hourly, ("AC", "ACV")).items() if k in arms}
    days = list(pd.DatetimeIndex(sorted(w.frame_a["issue_date"].unique())))
    lag1 = None
    for k, donor in DONORS.items():
        if k not in arms:
            continue
        if lag1 is None:
            lag1 = h107.cut_columns(hourly, pd.DatetimeIndex(days), lag_days=1)
        fp = plan.attach(w.frame_a, past_plan(w, days, donor))
        if not fp.index.equals(w.frame_a.index):
            raise ValueError("the join changed the rows of the points frame")
        out[k] = h107.attach_cut(fp, lag1)
    return out


def feats(w: h100.World, arm: str) -> list[str]:
    return h108.feats(w, "AC" if arm == "AC" else "ACV")


def run(
    w: h100.World,
    hourly: pd.DataFrame,
    arms: Sequence[str] = ARMS,
    pre: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``pre``: an earlier run of P and A (``ne_points_reg.run``) reused as is."""
    fr = frames(w, hourly, arms)
    raws: dict[str, pd.DataFrame] = dict(pre["raw"]) if pre else {}
    if "P" in arms and "P" not in raws:
        raws["P"] = walk_forward(w.frame, w.feats, NWP_TRAIN_START)
    if "A" in arms and "A" not in raws:
        raws["A"] = walk_forward(w.frame_a, w.feats_a, NWP_TRAIN_START)
    for k in ARMS[2:]:
        if k in arms:
            raws[k] = walk_forward(fr[k], feats(w, k), NWP_TRAIN_START)
    raws = {k: raws[k] for k in ARMS if k in raws and k in arms}
    return {
        "frames": fr,
        "raw": raws,
        "arms": {k: ens.deliver(r, w.capacity) for k, r in raws.items()},
    }


# --------------------------------------------------------------------------- #
# Scoring, gate
# --------------------------------------------------------------------------- #


def by_tercile(
    y: np.ndarray,
    days: np.ndarray,
    q50: dict,
    crps: dict,
    sd: np.ndarray,
) -> dict[str, Any]:
    """ACV against AC by tercile of ``plan_sin_dia`` (cuts on the finite scored rows),
    plus the rows without a plan (the same reading as H81)."""
    out: dict[str, Any] = {}
    fin = np.isfinite(sd)
    if fin.any():
        t1, t2 = np.quantile(sd[fin], [1 / 3, 2 / 3])
        out["cuts"] = [float(t1), float(t2)]
        for name, s in (
            ("baixo", fin & (sd <= t1)),
            ("médio", fin & (sd > t1) & (sd <= t2)),
            ("alto", fin & (sd > t2)),
        ):
            out[name] = {
                "days": int(len(np.unique(days[s]))),
                **_gains(y, days, q50, crps, "ACV", "AC", s),
            }
    if (~fin).sum() >= 2:
        s = ~fin
        out["sem plano"] = {
            "days": int(len(np.unique(days[s]))),
            **_gains(y, days, q50, crps, "ACV", "AC", s),
        }
    return out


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
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "pairs": {f"{a}_{r}": _gains(y, days, q50, crps, a, r) for a, r in PAIRS},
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
        "ACV_AC": _gains(y, days, q50, crps, "ACV", "AC", s6),
        "ACV_A": _gains(y, days, q50, crps, "ACV", "A", s6),
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, v in rows.items():
        res["coverage"][k] = float(((y >= v["lo"]) & (y <= v["hi"])).mean())
        res["below"][k] = float((y <= v["q50"]).mean())
        res["width"][k] = float((v["hi"] - v["lo"]).mean())
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, v["dense"])))
    sd = (
        out["frames"]["ACV"]
        .set_index(["issue_date", "hour"])["plan_sin_dia"]
        .reindex(pd.MultiIndex.from_arrays([keys["day"], keys["hour"]]))
        .to_numpy(float)
    )
    res["by_tercile"] = by_tercile(y, days, q50, crps, sd)
    res["standard"] = (
        h100.standard(rows, days, ons, methods=STD_METHODS, pairs=STD_PAIRS)
        if ons is not None
        else None
    )
    return res


def reproduces_h108(res: dict[str, Any]) -> dict[str, Any]:
    """AC and ACV against H108's arms table at its printed digits, same scored hours."""
    diffs = {
        arm: {
            m: {"mine": round(res[m][arm], DIGITS[m]), "h108": ref}
            for m, ref in table.items()
        }
        for arm, table in H108_TABLE.items()
    }
    same_rows = res["n_hours"] == H108_HOURS and res["n_days"] == H108_DAYS
    ok = same_rows and all(
        v["mine"] == v["h108"] for t in diffs.values() for v in t.values()
    )
    return {"rows": same_rows, "table": diffs, "ok": bool(ok)}


def gate(
    res: dict[str, Any], eq: dict[str, Any], rep: dict[str, Any]
) -> dict[str, Any]:
    pr = res["pairs"]
    lo, hi = COVER
    items = {
        "1_control": pr["ACV_AC"]["crps"][1] > 0,
        "2_month": pr["ACV_ACVp"]["crps"][1] > 0,
        "3_quarter": pr["ACV_ACVp3"]["crps"][1] > 0,
        "4_base": pr["ACV_A"]["crps"][1] > 0,
        "5_2026": res["item6"]["ACV_AC"]["crps"][0] >= 0,
        "6_rmse": pr["ACV_AC"]["rmse"][0] >= 0,
        "7_coverage": lo <= res["coverage"]["ACV"] <= hi,
        "8_pit": res["pit_dev"]["ACV"] <= res["pit_dev"]["AC"] + 0.01,
        "9_equality": bool(eq["ok"]) and bool(rep["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    i6 = res["item6"]["ACV_A"]
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0),
    }


def importance(w: h100.World, frame: pd.DataFrame) -> dict[str, Any]:
    last = frame["issue_date"].max().to_period("M").to_timestamp()
    fs = feats(w, "ACV")
    model = fit_month_model(frame, fs, NWP_TRAIN_START, last)
    gain = np.zeros(len(fs))
    for mdl in model._models.values():
        gain += mdl.booster_.feature_importance("gain")
    share = dict(zip(fs, (gain / (gain.sum() or 1.0)).tolist(), strict=True))
    ranked = sorted(share, key=share.get, reverse=True)
    new = [*PLAN_COLS, *CUT_COLS]
    return {
        "month": str(last.date()),
        "n": len(fs),
        "new": {c: share[c] for c in new},
        "rank": {c: 1 + ranked.index(c) for c in new},
        "top": [(c, share[c]) for c in ranked[:8]],
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

_pct, _pp, _yes = h107._pct, h107._pp, h107._yes

ITEMS = {
    "1_control": "1 ACV contra AC com IC 95 % > 0",
    "2_month": "2 ACV contra ACVp com IC 95 % > 0",
    "3_quarter": "3 ACV contra ACVp3 com IC 95 % > 0",
    "4_base": "4 ACV contra A com IC 95 % > 0",
    "5_2026": "5 2026 contra AC pontual ≥ 0",
    "6_rmse": "6 RMSE do q50 contra AC ≥ 0",
    "7_coverage": "7 cobertura 0,80 ± 0,02",
    "8_pit": "8 PIT ≤ AC + 0,01",
    "9_equality": "9 igualdade (P e A bit a bit; AC e ACV = H108)",
}


def _std_lines(s: dict | None) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    lines = [
        "| horas | n horas (dias) | NMAE P | NMAE A | NMAE AC | NMAE ACV | NMAE ONS prog | ACV − AC | ACV − ONS | AC − ONS | ACV − A |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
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
            + f" | {diff('ACV-AC')} | {diff('ACV-prog')} | {diff('AC-prog')} | {diff('ACV-A')} |"
        )
    return lines


def _tercile_lines(t: dict) -> list[str]:
    if "cuts" not in t:
        return ["Sem `plan_sin_dia` finito nas linhas pontuadas."]
    lines = [
        f"Cortes nos tercis de `plan_sin_dia`: {t['cuts'][0]:.4f} e {t['cuts'][1]:.4f}.",
        "",
        "| tercil | dias | CRPS ACV vs AC | RMSE ACV vs AC |",
        "|---|---|---|---|",
    ]
    for k in ("baixo", "médio", "alto", "sem plano"):
        if k in t:
            lines.append(
                f"| {k} | {t[k]['days']} | {_pct(t[k]['crps'])} | {_pct(t[k]['rmse'])} |"
            )
    return lines


def render(
    res: dict,
    verdict: dict,
    eq: dict,
    rep: dict,
    imp: dict,
    info: dict,
    today: str,
) -> str:
    pr, by, i6 = res["pairs"], res["by_year"], res["item6"]
    rep_cells = "; ".join(
        f"{arm} " + ", ".join(f"{m} {v['mine']} ({v['h108']})" for m, v in t.items())
        for arm, t in rep["table"].items()
    )
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_wind_full_v2.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G111), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os itens 1 e 4 "
        "(ACV contra AC e contra A) já tinham sido vistos na H108. Os testes do pré-registro (`tests/experiments/test_ne_wind_full_v2.py`) "
        "passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão e "
        "toda conexão recusada.",
        "",
        f"Insumos: o quadro de produção e o dos pontos da H50 ({info['rows_points']} linhas), o realizado até {info['y_last']}, o "
        f"corte do ONS de {info['cut_first']} a {info['cut_last']}, {info['plan_files']} arquivos do plano do ONS, a capacidade "
        f"SIGA e o calibrador de produção. Load médio de 1 / 5 / 15 min no início e no fim: {info.get('load_start')} / "
        f"{info.get('load_end')}.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade:** P contra o cache de produção {eq['P']['rows']} linhas, |Δ| máx. {eq['P']['max_abs']:.2e}; A contra "
        f"`operational_d1_preds_points_A.parquet` {eq['A']['rows']} linhas, |Δ| máx. {eq['A']['max_abs']:.2e} → "
        f"{'reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- **AC e ACV contra a tabela da H108** (meu valor (H108), no dígito impresso; horas pontuadas iguais: {_yes(rep['rows'])}): "
        f"{rep_cells} → {'reproduzem' if rep['ok'] else '**não reproduzem**'}.",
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
        "### Portão G111",
        "",
        "; ".join(f"{ITEMS[k]} {_yes(v)}" for k, v in verdict["items"].items()) + ".",
        "",
        "**Resultado de G111:** "
        + (
            "**vale**: ACV é **candidata a sombra** `ne_wind_full_v2` (declarar é decisão do Tier 1, junto da `plan_cut_state` e da `ne_points_cut`, depois da paridade do plano e da pontualidade do corte)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**."
        ),
        "",
        f"<!-- G111 {json.dumps(jsonable(verdict), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a `ne_points`, A)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias): ACV contra A CRPS {_pct(i6['ACV_A']['crps'])}, RMSE "
        f"{_pct(i6['ACV_A']['rmse'])}; ACV contra AC CRPS {_pct(i6['ACV_AC']['crps'])}, RMSE {_pct(i6['ACV_AC']['rmse'])} → "
        f"{'entraria na família (m = 12 → 13)' if verdict['family'] else 'não entra na família (m continua 12)'}.",
        "",
        "### Ganho por tercil do corte planejado (descritivo)",
        "",
        *_tercile_lines(res["by_tercile"]),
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
        f"Importância no último ajuste de ACV (mês {imp['month']}, {imp['n']} colunas): "
        + ", ".join(
            f"`{c}` {100 * imp['new'][c]:.1f} % (posição {imp['rank'][c]})"
            for c in imp["new"]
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


def describe() -> int:
    import standard_metrics as sm

    w, info = h100.real_world()  # offline guards, NEML_NWP_OFFLINE required
    info["load_start"] = [round(x, 2) for x in os.getloadavg()]
    hourly = h107.load_cut()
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
    out = run(w, hourly, pre=pre)
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(out, (series["prog"], cut))
    rep = reproduces_h108(res)
    logger.info("H108 reproduction %s", rep)
    verdict = gate(res, eq, rep)
    imp = importance(w, out["frames"]["ACV"])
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
                    "h108": rep,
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
            rep,
            imp,
            info,
            pd.Timestamp.now("UTC-03:00").date().isoformat(),
        )
    )
    logger.info("G111: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
