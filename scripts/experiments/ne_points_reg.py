#!/usr/bin/env python
"""H101a: the NE wind with H50's 9 regional point indices (A, the ``ne_points`` recipe)
and H98's regularization R, chosen in 2024 and fixed.

Pre-registered in ``docs/results/ne_points_reg.md`` (section "Pré-registro", sha256
``0e18bea5be02...2074e8c``, commit 99b4123, before any code). Development data only: the
gate G101 decides whether the variant becomes a shadow candidate, never a promotion.

* arms: P = production (alignment and descriptives); A = H50's recipe (bit for bit with
  its stored arm); AR = A with R (colsample 0.7, min_child 40), seed 0, the primary;
  ARp = A with H98's drawn grid point Rp (0.8, 1.0, 40), the choice placebo; AB = the
  mean of AR at seeds 0..3 (descriptive); all delivered by ``ne_ifs_ens.deliver``.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_points_reg.py --stage describe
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

import ne_ifs_ens as ens
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import block_skill_ci, jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from ne_ensemble_control import walk_forward_with
from ne_per_nwp import combine
from ne_regularization import overrides
from operational_d1 import NWP_TRAIN_START, walk_forward

from evaluation.probabilistic import crps_dense_per_obs, pit_values
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("ne_points_reg")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_points_reg.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_points_reg"
PREREG_SHA = "0e18bea5be02"

WINDOW = union.WINDOW
ITEM6 = union.ITEM6
YEARS = (2025, 2026)
COVER = (0.78, 0.82)
Q = union.Q
R_COMBO = (1.0, 0.7, 40)  # H98's pick for the NE wind
RP_COMBO = (0.8, 1.0, 40)  # H98's drawn grid point (the choice placebo)
R_PARAMS = overrides(R_COMBO)
RP_PARAMS = overrides(RP_COMBO)
SEEDS = (0, 1, 2, 3)
ARMS = ("P", "A", "AR", "ARp", "AB")
PAIRS = (
    ("AR", "A"),
    ("AR", "ARp"),
    ("ARp", "A"),
    ("AB", "AR"),
    ("AB", "A"),
    ("A", "P"),
    ("AR", "P"),
)
STD_METHODS = ("P", "A", "AR", "AB")
STD_PAIRS = (("AR", "A"), ("AR", "prog"), ("A", "prog"), ("AB", "AR"))

World = h100.World


def run(w: World, arms: Sequence[str] = ARMS) -> dict[str, Any]:
    raws: dict[str, pd.DataFrame] = {}
    if "P" in arms:
        raws["P"] = walk_forward(w.frame, w.feats, NWP_TRAIN_START)
    if "A" in arms:
        raws["A"] = walk_forward(w.frame_a, w.feats_a, NWP_TRAIN_START)
    if "ARp" in arms:
        raws["ARp"] = walk_forward_with(
            w.frame_a, w.feats_a, {**RP_PARAMS, "random_state": 0}
        )
    identical = None
    if "AR" in arms or "AB" in arms:
        members = [
            walk_forward_with(w.frame_a, w.feats_a, {**R_PARAMS, "random_state": k})
            for k in (SEEDS if "AB" in arms else SEEDS[:1])
        ]
        if "AR" in arms:
            raws["AR"] = members[0]
        if "AB" in arms:
            identical = all(m[Q].equals(members[0][Q]) for m in members[1:])
            ab = members[0].copy()
            ab[Q] = combine(
                [m[Q].to_numpy(float) for m in members], [1 / len(SEEDS)] * len(SEEDS)
            )
            raws["AB"] = ab
    return {
        "raw": raws,
        "seeds_identical": identical,
        "arms": {k: ens.deliver(r, w.capacity) for k, r in raws.items()},
    }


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
        "rmse": {k: float(np.sqrt(np.mean((y - v) ** 2))) for k, v in q50.items()},
        "crps": {k: float(v.mean()) for k, v in crps.items()},
        "pairs": {f"{a}_{r}": _gains(y, days, q50, crps, a, r) for a, r in PAIRS},
        "seeds_identical": out["seeds_identical"],
    }
    d = pd.DatetimeIndex(days)
    res["by_year"] = {
        str(yr): {
            f"{a}_{r}": _gains(y, days, q50, crps, a, r, np.asarray(d.year == yr))
            for a, r in PAIRS
        }
        for yr in YEARS
    }
    s6 = np.asarray((d >= ITEM6[0]) & (d <= ITEM6[1]))
    res["item6"] = {
        "days": int(len(np.unique(days[s6]))),
        "AR_A": _gains(y, days, q50, crps, "AR", "A", s6),
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k, v in rows.items():
        res["coverage"][k] = float(((y >= v["lo"]) & (y <= v["hi"])).mean())
        res["below"][k] = float((y <= v["q50"]).mean())
        res["width"][k] = float((v["hi"] - v["lo"]).mean())
        res["pit_dev"][k] = float(pit_max_dev(pit_values(y, v["dense"])))
    res["standard"] = (
        h100.standard(rows, days, ons, methods=STD_METHODS, pairs=STD_PAIRS)
        if ons is not None
        else None
    )
    return res


def gate(res: dict[str, Any], eq: dict[str, Any]) -> dict[str, Any]:
    pr, by = res["pairs"], res["by_year"]
    lo, hi = COVER
    items = {
        "1_crps": pr["AR_A"]["crps"][1] > 0,
        "2_choice": pr["AR_ARp"]["crps"][0] >= 0,
        "3_years": by["2025"]["AR_A"]["crps"][0] > 0
        and by["2026"]["AR_A"]["crps"][0] >= 0,
        "4_rmse": pr["AR_A"]["rmse"][0] >= 0,
        "5_calib": lo <= res["coverage"]["AR"] <= hi
        and res["pit_dev"]["AR"] <= res["pit_dev"]["A"] + 0.01,
        "6_equality": bool(eq["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    i6 = res["item6"]["AR_A"]
    return {
        "items": items,
        "holds": holds,
        "choice_informs": bool(pr["AR_ARp"]["crps"][1] > 0),
        "family": bool(holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0),
    }


def equality(out: dict[str, Any]) -> dict[str, Any]:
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


ITEMS = {
    "1_crps": "1 AR contra A com IC 95 % > 0",
    "2_choice": "2 AR contra ARp pontual ≥ 0",
    "3_years": "3 contra A > 0 em 2025 e ≥ 0 em 2026",
    "4_rmse": "4 RMSE do q50 contra A ≥ 0",
    "5_calib": "5 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01",
    "6_equality": "6 igualdade (P e A)",
}


def _std_lines(s: dict | None) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    lines = [
        "| horas | n horas (dias) | NMAE P | NMAE A | NMAE AR | NMAE AB | NMAE ONS prog | AR − A | AR − ONS | NRMSE AR | NRMSE ONS |",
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
            + f" | {diff('AR-A')} | {diff('AR-prog')} | {100 * pt['AR']['nrmse_cap']:.2f} % | {100 * pt['prog']['nrmse_cap']:.2f} % |"
        )
    return lines


def render(res: dict, verdict: dict, eq: dict, info: dict, today: str) -> str:
    pr, by, i6 = res["pairs"], res["by_year"], res["item6"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_points_reg.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G101), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_ne_points_reg.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número.",
        "",
        f"Insumos: o quadro de produção e o dos pontos da H50 ({info['rows_points']} linhas), o realizado até {info['y_last']}, a "
        f"capacidade SIGA e o calibrador de produção. R = {R_COMBO}, Rp = {RP_COMBO} (da H98), sementes {SEEDS}.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade:** P contra o cache de produção {eq['P']['rows']} linhas, {eq['P']['missing']} faltantes, |Δ| máx. "
        f"{eq['P']['max_abs']:.2e}; A contra `operational_d1_preds_points_A.parquet` {eq['A']['rows']} linhas, {eq['A']['missing']} "
        f"faltantes, |Δ| máx. {eq['A']['max_abs']:.2e} → {'reproduzem' if eq['ok'] else '**defeito**'}.",
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias ({res['first_day']}..{res['last_day']}), as mesmas em todos os "
        f"braços. Sementes de AB idênticas: {'sim' if res['seeds_identical'] else 'não'}.",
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
        "### Portão G101",
        "",
        "; ".join(f"{ITEMS[k]} {_yes(v)}" for k, v in verdict["items"].items()) + ".",
        "",
        "**Resultado de G101:** "
        + (
            "**vale**: AR é **candidata a sombra** `ne_points_reg` (declarar é decisão do Tier 1)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**."
        )
        + " Leitura da escolha: "
        + (
            "a escolha de 2024 informa (AR contra ARp com IC > 0)."
            if verdict["choice_informs"]
            else "regularização genérica (AR contra ARp sem IC > 0)."
        ),
        "",
        f"<!-- G101 {json.dumps(jsonable(verdict), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a `ne_points`, A)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias): AR contra A CRPS {_pct(i6['AR_A']['crps'])}, RMSE "
        f"{_pct(i6['AR_A']['rmse'])} → {'entraria na família' if verdict['family'] else 'não entra na família'}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, "
        "estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra "
        "menos). O `val_programado` sai ~7 h depois da emissão das 13:00.",
        "",
        *_std_lines(res["standard"]),
        "",
    ]
    return "\n".join(lines)


def write_result(text: str) -> None:
    gate_write_result(DOC, PREREG_SHA, text)


def describe() -> int:
    import standard_metrics as sm

    w, info = h100.real_world()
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
    for k, a in out["arms"].items():
        np.save(OUT_DIR / f"dense_{k}.npy", a.attrs["dense"])
        rows = a.copy()
        rows.attrs = {}
        rows.to_parquet(OUT_DIR / f"arm_{k}.parquet")
    (OUT_DIR / "gate.json").write_text(
        json.dumps(
            jsonable(
                {"results": res, "equality": eq, "verdict": verdict, "info": info}
            ),
            indent=1,
            default=float,
        )
    )
    write_result(
        render(res, verdict, eq, info, pd.Timestamp.now("UTC-03:00").date().isoformat())
    )
    logger.info("G101: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
