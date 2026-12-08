#!/usr/bin/env python
"""H103a: the NE wind with H50's 9 regional point indices (A, ``ne_points``) and H98's
regularization R averaged over 8 fixed seeds, against A and the same average of H98's
drawn grid point Rp.

Pre-registered in ``docs/results/ne_points_reg_bag.md`` (section "Pré-registro", sha256
``3345abeb9541...9c3b8d``, commit 2b6d531, before any code). Development data only.

* arms: P = production (alignment, descriptives); A = H50's recipe (bit for bit with its
  stored arm); AB8 = the 1/8 quantile mean of A with R at seeds 0..7 (the primary);
  ABp8 = the same with Rp; AR0 = AB8's seed-0 member (H101's AR, checked against its
  stored arm when cached); all delivered by ``ne_ifs_ens.deliver``;
* the cost: wall time of every walk-forward (``nice -n 15``, a shared machine).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        python scripts/experiments/ne_points_reg_bag.py --stage describe
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ne_ifs_ens as ens
import ne_points_reg as h101
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import block_skill_ci, jsonable, pit_max_dev
from algo_gate import write_result as gate_write_result
from ne_ensemble_control import walk_forward_with
from ne_per_nwp import combine
from operational_d1 import NWP_TRAIN_START, walk_forward

from evaluation.probabilistic import crps_dense_per_obs, pit_values

logger = logging.getLogger("ne_points_reg_bag")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_points_reg_bag.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_points_reg_bag"
H101_AR = ROOT / "data" / "processed" / "ne_points_reg" / "arm_AR.parquet"
PREREG_SHA = "3345abeb9541"

WINDOW = union.WINDOW
ITEM6 = union.ITEM6
COVER = (0.78, 0.82)
Q = union.Q
SEEDS = tuple(range(8))
R_PARAMS = h101.R_PARAMS
RP_PARAMS = h101.RP_PARAMS
PAIRS = (
    ("AB8", "A"),
    ("AB8", "ABp8"),
    ("ABp8", "A"),
    ("AB8", "AR0"),
    ("AR0", "A"),
    ("A", "P"),
    ("AB8", "P"),
)
STD_METHODS = ("P", "A", "AB8")
STD_PAIRS = (("AB8", "A"), ("AB8", "prog"), ("A", "prog"))

World = h100.World
_gains = h101._gains


def members(
    w: World, params: dict[str, Any], seeds: Sequence[int]
) -> tuple[list[pd.DataFrame], list[float]]:
    """A's walk-forward with ``params`` at each seed, and the wall time of each."""
    out, wall = [], []
    for k in seeds:
        t0 = time.perf_counter()
        out.append(
            walk_forward_with(w.frame_a, w.feats_a, {**params, "random_state": k})
        )
        wall.append(time.perf_counter() - t0)
    return out, wall


def mean_of(ms: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The 1/len quantile mean of the members (raw quantiles, each row then sorted)."""
    out = ms[0].copy()
    out[Q] = combine([m[Q].to_numpy(float) for m in ms], [1 / len(ms)] * len(ms))
    return out


def run(w: World, arms: Sequence[str] = ("P", "A", "AB8", "ABp8")) -> dict[str, Any]:
    raws: dict[str, pd.DataFrame] = {}
    cost: dict[str, Any] = {}
    for name, frame, feats in (("P", w.frame, w.feats), ("A", w.frame_a, w.feats_a)):
        if name in arms:
            t0 = time.perf_counter()
            raws[name] = walk_forward(frame, feats, NWP_TRAIN_START)
            cost[name] = time.perf_counter() - t0
    member_raw: dict[str, list[pd.DataFrame]] = {}
    for name, params in (("AB8", R_PARAMS), ("ABp8", RP_PARAMS)):
        if name in arms:
            ms, wall = members(w, params, SEEDS)
            member_raw[name] = ms
            raws[name] = mean_of(ms)
            cost[name] = wall
    if "AB8" in member_raw:
        raws["AR0"] = member_raw["AB8"][0]
    identical = {
        k: all(m[Q].equals(ms[0][Q]) for m in ms[1:]) for k, ms in member_raw.items()
    }
    delivered = {k: ens.deliver(r, w.capacity) for k, r in raws.items()}
    halves = {}
    if "AB8" in member_raw:
        ms = member_raw["AB8"]
        seen = [m for k, m in zip(SEEDS, ms, strict=True) if k < 4]  # seen in H101
        new = [m for k, m in zip(SEEDS, ms, strict=True) if k >= 4]
        halves = {
            **({"AB_0_3": ens.deliver(mean_of(seen), w.capacity)} if seen else {}),
            **({"AB_4_7": ens.deliver(mean_of(new), w.capacity)} if new else {}),
            **{
                f"AR{k}": ens.deliver(m, w.capacity)
                for k, m in zip(SEEDS, ms, strict=True)
            },
        }
    return {
        "raw": raws,
        "arms": delivered,
        "extra": halves,
        "seeds_identical": identical,
        "cost": cost,
    }


def evaluate(out: dict[str, Any], ons: Any = None) -> dict[str, Any]:
    allarms = {**out["arms"], **out["extra"]}
    rows = union.align(allarms)
    keys = rows.pop("_keys")
    days, y = keys["day"], rows["P"]["y"]
    q50 = {k: v["q50"] for k, v in rows.items()}
    crps = {k: crps_dense_per_obs(y, v["dense"]) for k, v in rows.items()}
    res: dict[str, Any] = {
        "n_days": int(len(np.unique(days))),
        "n_hours": int(len(y)),
        "first_day": str(pd.Timestamp(days.min()).date()),
        "last_day": str(pd.Timestamp(days.max()).date()),
        "rmse": {
            k: float(np.sqrt(np.mean((y - v) ** 2)))
            for k, v in q50.items()
            if k in out["arms"]
        },
        "crps": {k: float(v.mean()) for k, v in crps.items() if k in out["arms"]},
        "pairs": {f"{a}_{r}": _gains(y, days, q50, crps, a, r) for a, r in PAIRS},
        "seeds_identical": out["seeds_identical"],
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
        "AB8_A": _gains(y, days, q50, crps, "AB8", "A", s6),
    }
    res["seeds"] = {
        k: list(block_skill_ci(crps[k], crps["A"], days)) for k in out["extra"]
    }
    res["coverage"], res["below"], res["width"], res["pit_dev"] = {}, {}, {}, {}
    for k in out["arms"]:
        v = rows[k]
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
    pr = res["pairs"]
    lo, hi = COVER
    items = {
        "1_crps": pr["AB8_A"]["crps"][1] > 0,
        "2_choice": pr["AB8_ABp8"]["crps"][1] > 0,
        "3_2026": res["item6"]["AB8_A"]["crps"][0] >= 0,
        "4_rmse": pr["AB8_A"]["rmse"][0] >= 0,
        "5_calib": lo <= res["coverage"]["AB8"] <= hi
        and res["pit_dev"]["AB8"] <= res["pit_dev"]["A"] + 0.01,
        "6_seeds": res["seeds_identical"].get("AB8") is False,
        "7_equality": bool(eq["ok"]),
    }
    items = {k: bool(v) for k, v in items.items()}
    holds = all(items.values())
    i6 = res["item6"]["AB8_A"]
    return {
        "items": items,
        "holds": holds,
        "family": bool(holds and i6["crps"][1] > 0 and i6["rmse"][1] > 0),
    }


def equality(out: dict[str, Any]) -> dict[str, Any]:
    res = {
        "P": union.match(out["raw"]["P"], pd.read_parquet(ens.CACHE_P), Q),
        "A": union.match(out["raw"]["A"], pd.read_parquet(union.POINTS_A), Q),
    }
    res["ok"] = all(x["ok"] for x in res.values())
    if H101_AR.exists() and "AR0" in out["arms"]:
        ref = pd.read_parquet(H101_AR)
        res["AR0_vs_H101"] = union.match(
            out["arms"]["AR0"], ref, [*Q, "conf_lo", "conf_hi"]
        )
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
    "1_crps": "1 AB8 contra A com IC 95 % > 0",
    "2_choice": "2 AB8 contra ABp8 com IC 95 % > 0",
    "3_2026": "3 2026 contra A pontual ≥ 0",
    "4_rmse": "4 RMSE do q50 contra A ≥ 0",
    "5_calib": "5 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01",
    "6_seeds": "6 sementes não idênticas",
    "7_equality": "7 igualdade (P e A)",
}


def _std_lines(s: dict | None) -> list[str]:
    if not s:
        return ["Sem o `val_programado` nas linhas pontuadas: sem número."]
    lines = [
        "| horas | n horas (dias) | NMAE P | NMAE A | NMAE AB8 | NMAE ONS prog | AB8 − A | AB8 − ONS | NRMSE AB8 | NRMSE ONS |",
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
            + f" | {diff('AB8-A')} | {diff('AB8-prog')} | {100 * pt['AB8']['nrmse_cap']:.2f} % | {100 * pt['prog']['nrmse_cap']:.2f} % |"
        )
    return lines


def render(
    res: dict, verdict: dict, eq: dict, out_cost: dict, info: dict, today: str
) -> str:
    pr, by, i6 = res["pairs"], res["by_year"], res["item6"]
    eq_ar = eq.get("AR0_vs_H101")
    cost = out_cost
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_points_reg_bag.py --stage describe` em {today}. Período de **desenvolvimento** "
        f"(dias de emissão {WINDOW[0].date()}..{WINDOW[1].date()}): estes números decidem só se a variante vira candidata a "
        "sombra (portão G103), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do "
        "pré-registro (`tests/experiments/test_ne_points_reg_bag.py`) passaram, vistos vermelhos com defeito injetado e depois "
        "verdes, antes de qualquer número.",
        "",
        "### Verificações",
        "",
        f"- **Igualdade:** P contra o cache de produção {eq['P']['rows']} linhas, |Δ| máx. {eq['P']['max_abs']:.2e}; A contra "
        f"`operational_d1_preds_points_A.parquet` {eq['A']['rows']} linhas, |Δ| máx. {eq['A']['max_abs']:.2e} → "
        f"{'reproduzem' if eq['ok'] else '**defeito**'}. AR0 contra o AR gravado pela H101: "
        + (
            f"{eq_ar['rows']} linhas, |Δ| máx. {eq_ar['max_abs']:.2e} ({'igual' if eq_ar['ok'] else '**diferente**'})."
            if eq_ar
            else "arquivo da H101 ausente."
        ),
        f"- Horas pontuadas: {res['n_hours']} em {res['n_days']} dias ({res['first_day']}..{res['last_day']}). Membros idênticos: "
        f"AB8 {'sim' if res['seeds_identical'].get('AB8') else 'não'}, ABp8 {'sim' if res['seeds_identical'].get('ABp8') else 'não'}.",
        "",
        "### Braços",
        "",
        "| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in ("P", "A", "AB8", "ABp8", "AR0"):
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
        "Cada semente de R e as duas metades da média contra A (CRPS completo, IC 95 %; descritivo; as sementes 0..3 foram vistas na H101): "
        + "; ".join(f"{k} {_pct(v)}" for k, v in res["seeds"].items())
        + ".",
        "",
        "### Portão G103",
        "",
        "; ".join(f"{ITEMS[k]} {_yes(v)}" for k, v in verdict["items"].items()) + ".",
        "",
        "**Resultado de G103:** "
        + (
            "**vale**: AB8 é **candidata a sombra** `ne_points_reg_bag` (declarar é decisão do Tier 1, que pesa também o custo)."
            if verdict["holds"]
            else "**não vale**: a variante fica **descritiva**."
        ),
        "",
        f"<!-- G103 {json.dumps(jsonable(verdict), sort_keys=True)} -->",
        "",
        "### Checagem do item 6 da política (contra a `ne_points`, A)",
        "",
        f"Recorte {ITEM6[0].date()}..{ITEM6[1].date()} ({i6['days']} dias): AB8 contra A CRPS {_pct(i6['AB8_A']['crps'])}, RMSE "
        f"{_pct(i6['AB8_A']['rmse'])} → {'entraria na família' if verdict['family'] else 'não entra na família'}.",
        "",
        "### Custo (descritivo, `nice -n 15` numa máquina compartilhada; ordem de grandeza, não benchmark)",
        "",
        f"Tempo de parede do walk-forward inteiro (25 refits mensais): P {cost['P']:.0f} s, A {cost['A']:.0f} s; membros de AB8 "
        + ", ".join(f"{x:.0f}" for x in cost["AB8"])
        + f" s (soma {sum(cost['AB8']):.0f} s, {sum(cost['AB8']) / cost['A']:.1f}× A); membros de ABp8 "
        + ", ".join(f"{x:.0f}" for x in cost["ABp8"])
        + f" s (soma {sum(cost['ABp8']):.0f} s). Por refit mensal, AB8 custa ~{sum(cost['AB8']) / 25:.0f} s contra ~{cost['A'] / 25:.1f} s de A. "
        f"Load médio de 1 / 5 / 15 min: início {info.get('load_start')}, fim {info.get('load_end')}.",
        "",
        "### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)",
        "",
        "NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, "
        "estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (positivo = AB8 erra mais). "
        "O `val_programado` sai ~7 h depois da emissão das 13:00.",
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
    eq = equality(out)
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(out, (series["prog"], cut))
    verdict = gate(res, eq)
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
                    "cost": out["cost"],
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
            out["cost"],
            info,
            pd.Timestamp.now("UTC-03:00").date().isoformat(),
        )
    )
    logger.info("G103: %s", verdict)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("describe",), required=True)
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
