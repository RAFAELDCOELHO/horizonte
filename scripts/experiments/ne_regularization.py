#!/usr/bin/env python
"""H98a: does the NE production LightGBM gain from more regularization, chosen on 2024
only? An 18-point grid (subsample x colsample_bytree x min_child_samples) scored by the
full delivered CRPS on the 2024 validation; the pick R tested once on 2025-01-01..
2026-10-12 against production P and a grid point drawn at random (placebo Rp), plus the
descriptive RB (R with 4 seeds, quantile mean) and Rh (the H94 point 0.8 / 0.5 / 20).

Pre-registered in ``docs/results/ne_regularization.md`` (section "Pré-registro",
commit ba711b4, before any code). Development data only: nothing here promotes.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        <main>/.venv/bin/python scripts/experiments/ne_regularization.py --stage describe

Nothing in ``src/`` changes; local caches only, every socket connection refused.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import ne_ensemble_control as ec
import numpy as np
import operational_d1 as od
import pandas as pd
from algo_gate import LABEL, block_skill_ci, jsonable, num, pct, pt, write_result, yes
from ne_per_nwp import Q, combine, compare

from evaluation.probabilistic import crps_dense_per_obs

logger = logging.getLogger("ne_regularization")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_regularization.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_regularization"
PREREG_SHA = "bce6c49ac830"
SERIES = ("ne_eol", "ne_sol")
TECH = {"ne_eol": "eol", "ne_sol": "sol"}

# The grid (pre-registration, "A receita", item 2): subsample x colsample x min_child
SUBSAMPLE = (1.0, 0.8, 0.6)
COLSAMPLE = (1.0, 0.7, 0.5)
MIN_CHILD = (20, 40)  # production, 2x production
GRID: list[tuple[float, float, int]] = list(
    itertools.product(SUBSAMPLE, COLSAMPLE, MIN_CHILD)
)
PROD = GRID[0]
H94_POINT = (0.8, 0.5, 20)
RB_SEEDS = (0, 1, 2, 3)
SEED_PLACEBO = 98

# The 2024 validation
VAL_FIT_START = pd.Timestamp("2024-04-01")  # first monthly fit of the validation
VAL_SCORE_START = pd.Timestamp("2024-06-01")  # after the 2-month conformal warm-up
VAL_END = pd.Timestamp("2024-12-30")  # last issue day read (targets <= 2024-12-31)

COVER = (0.78, 0.82)
ALPHA = 0.05
# F98: (id, series, candidate, reference), Holm m = 4 in interval form
FAMILY = (
    ("F1", "ne_eol", "R", "P"),
    ("F2", "ne_sol", "R", "P"),
    ("F3", "ne_eol", "R", "Rp"),
    ("F4", "ne_sol", "R", "Rp"),
)
M = len(FAMILY)
HOLM_ALPHAS = tuple(ALPHA / (M - j) for j in range(M))  # 0.05/4 ... 0.05/1
ARMS = ("P", "R", "RB", "Rp", "Rh")
PAIRS = (
    ("R", "P"),
    ("R", "Rp"),
    ("RB", "P"),
    ("RB", "R"),
    ("Rh", "P"),
    ("Rh", "R"),
    ("Rp", "P"),
)
STD_PAIRS = [("R", "P"), ("RB", "P"), ("R", "Rp"), ("P", "prev")]


# --------------------------------------------------------------------------- #
# Grid, walk-forward, selection, placebo (pure; tested in
# tests/experiments/test_ne_regularization.py)
# --------------------------------------------------------------------------- #


def overrides(combo: Sequence[float]) -> dict[str, Any]:
    """``_PARAMS`` keys a grid point changes (production = ``{}``); bagging needs
    ``subsample_freq`` = 1 or LightGBM does not sample rows."""
    sub, col, mcs = combo
    out: dict[str, Any] = {}
    if sub < 1:
        out |= {"subsample": sub, "subsample_freq": 1}
    if col < 1:
        out["colsample_bytree"] = col
    if mcs != PROD[2]:
        out["min_child_samples"] = int(mcs)
    return out


def walk_from(
    frame: pd.DataFrame,
    feats: list[str],
    params: dict[str, Any] | None,
    start: pd.Timestamp,
) -> pd.DataFrame:
    """``operational_d1.walk_forward`` itself (with ``D1QuantileModel(params=...)``,
    ``ne_ensemble_control.walk_forward_with``) whose first monthly fit is ``start``
    instead of production's ``WARMUP_START``."""
    with mock.patch.object(od, "WARMUP_START", start):
        return ec.walk_forward_with(frame, feats, params)


def validation(
    frame: pd.DataFrame,
    feats: list[str],
    capacity: pd.Series,
    tech: str,
    grid: Sequence[tuple[float, float, int]] = GRID,
    end: pd.Timestamp = VAL_END,
) -> dict[str, Any]:
    """Full delivered CRPS of every grid point on the 2024 validation and the pick
    (lowest mean; ties -> first in grid order). Reads only issue days <= ``end``."""
    from recency_weights import deliver_ne

    val = frame[frame["issue_date"] <= end]
    t0 = time.perf_counter()
    raws = [walk_from(val, feats, overrides(g), VAL_FIT_START) for g in grid]
    keys = raws[0][["issue_date", "hour"]].to_numpy()
    for r in raws:
        assert (r[["issue_date", "hour"]].to_numpy() == keys).all()
    delivered = [deliver_ne(r, capacity, tech) for r in raws]
    wall = time.perf_counter() - t0
    rows = delivered[0]
    ok = np.array((rows["issue_date"] >= VAL_SCORE_START) & rows["y"].notna())
    for d in delivered:
        ok &= np.isfinite(d.attrs["dense"]).all(axis=1)
        ok &= d[["conf_lo", "conf_hi"]].notna().all(axis=1).to_numpy()
    if tech == "sol":
        ok &= np.asarray(rows["clearsky_ghi"] > 0)
    y = rows["y"].to_numpy(float)[ok]
    crps = [
        float(crps_dense_per_obs(y, d.attrs["dense"][ok]).mean()) for d in delivered
    ]
    return {
        "grid": [list(g) for g in grid],
        "crps": crps,
        "best": int(np.argmin(crps)),
        "n_rows": int(ok.sum()),
        "n_days": int(rows.loc[ok, "issue_date"].nunique()),
        "first_day": str(rows.loc[ok, "issue_date"].min().date()),
        "last_day": str(rows.loc[ok, "issue_date"].max().date()),
        "wall_s": wall,
    }


def placebo(n_grid: int, best: int, seed: int = SEED_PLACEBO) -> int:
    """Grid index drawn uniformly among the points other than production (0) and R."""
    candidates = [i for i in range(n_grid) if i not in (0, best)]
    return candidates[int(np.random.default_rng(seed).integers(len(candidates)))]


def capacity_of(days: pd.DatetimeIndex, tech: str) -> pd.Series:
    """SIGA capacity of each issue day (``recency_weights.ne_world``'s rule, any day)."""
    from data.sources.aneel_siga import SIGA_CACHE, ne_capacity_mw

    snapshot = pd.read_parquet(SIGA_CACHE)["snapshot"].iloc[0]
    key = "SOL" if tech == "sol" else "EOL"
    return pd.Series([ne_capacity_mw(d, today=snapshot)[key] for d in days], index=days)


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def run_series(series_id: str) -> dict[str, Any]:
    from eval_report import specs
    from pit_recal import describe_arm, scored_rows
    from recency_weights import deliver_ne, equality_ne, ne_world

    tech = TECH[series_id]
    world = ne_world(tech)
    frame, feats = world["frame"], world["feats"]
    load = {"start": os.getloadavg()}
    val_days = pd.DatetimeIndex(
        frame.loc[
            (frame["issue_date"] >= VAL_FIT_START) & (frame["issue_date"] <= VAL_END),
            "issue_date",
        ].unique()
    )
    logger.info("%s: 2024 validation, %d grid points", series_id, len(GRID))
    val = validation(frame, feats, capacity_of(val_days, tech), tech)
    best = val["best"]
    rp = placebo(len(GRID), best)
    combo = {"R": GRID[best], "Rp": GRID[rp], "Rh": H94_POINT}
    logger.info("%s: R = %s, Rp = %s", series_id, combo["R"], combo["Rp"])
    raws: dict[str, pd.DataFrame] = {}
    cost: dict[str, dict] = {}
    raws["P"], cost["P"] = ec.timed(frame, feats)
    for arm in ("R", "Rp", "Rh"):
        raws[arm], cost[arm] = ec.timed(frame, feats, overrides(combo[arm]))
    for k in RB_SEEDS[1:]:
        name = f"R{k}"
        raws[name], cost[name] = ec.timed(
            frame, feats, {**overrides(combo["R"]), "random_state": k}
        )
    load["end"] = os.getloadavg()
    keys = raws["P"][["issue_date", "hour"]].to_numpy()
    for k, r in raws.items():
        assert (r[["issue_date", "hour"]].to_numpy() == keys).all(), k
    members = ["R", *(f"R{k}" for k in RB_SEEDS[1:])]
    rb = raws["P"].copy()
    rb[Q] = combine([raws[m][Q].to_numpy(float) for m in members], [1 / 4] * 4)
    raws["RB"] = rb
    rb_identical = all(raws[m][Q].equals(raws["R"][Q]) for m in members)
    delivered = {k: deliver_ne(raws[k], world["capacity"], tech) for k in ARMS}
    spec = next(s for s in specs() if s.id == series_id)
    rows = delivered["P"][["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    w = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    ok = scored_rows(w, grids)
    d = {k: describe_arm(k, w, grids[k], ok) for k in ARMS}
    cmp = {f"{a} vs {b}": compare(d[a], d[b]) for a, b in PAIRS}
    for a, b in PAIRS:  # lower bounds at the Holm levels of F98 (m = 4)
        cmp[f"{a} vs {b}"]["holm_lower"] = [
            block_skill_ci(d[a]["crps_row"], d[b]["crps_row"], d[a]["days"], alpha=al)[
                1
            ]
            for al in HOLM_ALPHAS
        ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, r in raws.items():
        r[["issue_date", "hour", *Q]].to_parquet(
            OUT_DIR / f"raw_{series_id}_{k}.parquet"
        )
    with mock.patch.object(
        ec, "STD_PAIRS", STD_PAIRS
    ):  # ec.standard, this study's pairs
        standard = ec.standard(
            rows[ok], {k: d[k]["q50"] for k in ARMS}, tech, spec.capacity
        )
    return {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "validation": val,
        "pick": {"R": best, "Rp": rp, "Rh": GRID.index(H94_POINT)},
        "combo": {k: list(v) for k, v in combo.items()},
        "rb_identical": bool(rb_identical),
        "equality": equality_ne(raws["P"], tech),
        "arms": {
            n: {
                k: v
                for k, v in a.items()
                if k
                in ("crps", "rmse", "p_le", "cover", "cover_grid", "width", "pit_dev")
            }
            for n, a in d.items()
        },
        "cmp": cmp,
        "cost": cost,
        "load": load,
        "standard": standard,
    }


def gate(results: dict[str, Any]) -> dict[str, Any]:
    """F98 (Holm m = 4), G98 per series and the reading of the choice."""
    lower = {f: results[s]["cmp"][f"{a} vs {b}"]["holm_lower"] for f, s, a, b in FAMILY}
    rejected = ec.holm(lower)
    g98: dict[str, Any] = {}
    reading: dict[str, str] = {}
    for f, s, _a, b in FAMILY:
        r = results[s]
        if b == "Rp":
            reading[s] = "informa" if rejected[f] is not None else "sorteio"
            continue
        c = r["cmp"]["R vs P"]
        items = {
            "1_crps": bool(r["pick"]["R"] != 0 and rejected[f] is not None),
            "2_2026": bool(c["crps_2026"][0] >= 0),
            "3_rmse": bool(c["rmse"][0] >= 0),
            "4_cover": bool(COVER[0] <= r["arms"]["R"]["cover"] <= COVER[1]),
            "5_placebo": bool(r["cmp"]["R vs Rp"]["crps95"][0] >= 0),
            "6_equality": bool(r["equality"]["ok"]),
        }
        g98[s] = {"items": items, "holds": all(items.values())}
    return {"rejected": rejected, "g98": g98, "reading": reading}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

G98_NAMES = {
    "1_crps": "1 R ≠ produção e R contra P rejeitada em F98",
    "2_2026": "2 item 6: ganho em 2026 ≥ 0",
    "3_rmse": "3 RMSE da mediana ≥ 0",
    "4_cover": "4 cobertura 0,80 ± 0,02",
    "5_placebo": "5 R contra Rp ≥ 0",
    "6_equality": "6 P bit a bit com o cache",
}
READING = {
    "informa": "a escolha de 2024 informa (R contra Rp rejeitada na F98)",
    "sorteio": "a escolha de 2024 não se distingue de um sorteio na grade",
}


def _combo(c: Sequence[float]) -> str:
    return f"({num(c[0], 1)}; {num(c[1], 1)}; {int(c[2])})"


def render(results: dict[str, Any], g: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    out = ["## Resultado", ""]
    out.append(
        f"Gerado por `scripts/experiments/ne_regularization.py --stage describe` em {today}. A escolha usa só os dias de emissão "
        f"de 2024 (≤ {VAL_END.date()}); o teste é o período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números "
        "**não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro "
        "(`tests/experiments/test_ne_regularization.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        "Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada. Combinações escritas como "
        "(`subsample`; `colsample_bytree`; `min_child_samples`); a de produção é (1,0; 1,0; 20)."
    )
    out += ["", "### Verificações", ""]
    for s in SERIES:
        r = results[s]
        e = r["equality"]
        v = r["validation"]
        out.append(
            f"- {LABEL[s]}: teste com {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão; validação com {v['n_rows']} horas "
            f"em {v['n_days']} dias de emissão ({v['first_day']}..{v['last_day']}). P contra o cache de produção: {e['rows']} linhas, "
            f"{e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e} (**{yes(e['ok'])}**). "
            f"RB com as quatro sementes idênticas a R: {'sim' if r['rb_identical'] else 'não'}."
        )
    out += [
        "",
        "### A escolha em 2024 (validação; seleção, não teste)",
        "",
        "CRPS completo entregue médio (MW) nas mesmas linhas para as 18 combinações, e o ganho contra a de produção.",
        "",
    ]
    for s in SERIES:
        v = results[s]["validation"]
        pick = results[s]["pick"]
        tag = {pick["R"]: "**R**", pick["Rp"]: "Rp"}
        tag[pick["Rh"]] = (tag.get(pick["Rh"], "") + " Rh").strip()
        base = v["crps"][0]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| # | combinação | CRPS 2024 | ganho contra a produção | braço |",
            "|---|---|---|---|---|",
        ]
        for i, (c, x) in enumerate(zip(v["grid"], v["crps"], strict=True)):
            out.append(
                f"| {i} | {_combo(c)} | {x:.1f} | {pt(1 - x / base)} | {tag.get(i, '')} |"
            )
        out.append("")
    out += [
        "### Braços no teste (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        out += [
            f"**{LABEL[s]}** (R = {_combo(r['combo']['R'])}, Rp = {_combo(r['combo']['Rp'])}, Rh = {_combo(r['combo']['Rh'])})",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|",
        ]
        for n in ARMS:
            a = r["arms"][n]
            out.append(
                f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
            )
        out.append("")
    out += [
        "### Ganhos de CRPS completo (IC 95 % de bloco de 7 dias; limite inferior no primeiro nível do Holm, 98,75 %) e de RMSE da mediana (IC 95 %)",
        "",
    ]
    for s in SERIES:
        out += [
            f"**{LABEL[s]}**",
            "",
            "| comparação | CRPS (95 %) | lim. inf. 98,75 % | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, c in results[s]["cmp"].items():
            out.append(
                f"| {label} | {pct(c['crps95'])} | {pt(c['holm_lower'][0])} | {pt(c['crps_2025'][0])} | {pt(c['crps_2026'][0])} | {pct(c['rmse'])} | {pt(c['rmse_2026'][0])} |"
            )
        out.append("")
    out += [
        "### Família F98 (Holm, m = 4, forma de intervalos)",
        "",
        "| id | série | comparação | CRPS (95 %) | limites inferiores nos níveis 0,05/4 … 0,05/1 | rejeitada |",
        "|---|---|---|---|---|---|",
    ]
    for f, s, a, b in FAMILY:
        c = results[s]["cmp"][f"{a} vs {b}"]
        step = g["rejected"][f]
        out.append(
            f"| {f} | {LABEL[s]} | {a} contra {b} | {pct(c['crps95'])} | "
            + " / ".join(pt(x) for x in c["holm_lower"])
            + f" | {'sim (passo ' + str(step + 1) + ')' if step is not None else 'não'} |"
        )
    out += [""]
    for s in SERIES:
        out.append(f"- **Leitura da escolha, {LABEL[s]}:** {READING[g['reading'][s]]}.")
    out += [
        "",
        f"<!-- H98 {json.dumps({'g98': {s: v['holds'] for s, v in g['g98'].items()}, 'reading': g['reading'], 'rejected': {k: v is not None for k, v in g['rejected'].items()}}, sort_keys=True)} -->",
        "",
        "### Portão G98 (R como candidata a sombra)",
        "",
        "| item | " + " | ".join(LABEL[s] for s in g["g98"]) + " |",
        "|---|" + "---|" * len(g["g98"]),
    ]
    for key, label in G98_NAMES.items():
        out.append(
            f"| {label} | "
            + " | ".join(yes(v["items"][key]) for v in g["g98"].values())
            + " |"
        )
    out.append(
        "| **G98** | "
        + " | ".join(f"**{yes(v['holds'])}**" for v in g["g98"].values())
        + " |"
    )
    out += ["", "### Família de Holm da promoção (relato)", ""]
    for s, v in g["g98"].items():
        c = results[s]["cmp"]["R vs P"]
        entra = bool(v["holds"] and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0)
        out.append(
            f"- {LABEL[s]} R: 2026 CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])} → {'entra' if entra else 'não entra'} na família."
        )
    out += [
        "",
        "### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS",
        "",
        "Mediana da grade de cada braço, horas pontuadas em que o ONS existe (solar: `clearsky_ghi` > 0), capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias, pontos percentuais.",
        "",
    ]
    arms = (*ARMS, "prev", "prog")
    diffs = [f"{a}-{b}" for a, b in STD_PAIRS]
    for s in SERIES:
        st = results[s]["standard"]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| horas | dias | métrica | "
            + " | ".join(arms)
            + " | "
            + " | ".join(x.replace("-", " − ") for x in diffs)
            + " |",
            "|---|---|---|" + "---|" * (len(arms) + len(diffs)),
        ]
        for state, name in (
            ("todas", "todas"),
            ("com", "com corte"),
            ("sem", "sem corte"),
        ):
            b = st[state]
            if not b:
                continue
            for k, kn in (("nmae", "NMAE"), ("nrmse", "NRMSE")):
                cells = [ec._pp(b, m, k) for m in arms] + [
                    ec._pp(b, p, k, sign=True) for p in diffs
                ]
                out.append(
                    f"| {name} | {b['n_days']} | {kn} | " + " | ".join(cells) + " |"
                )
        out.append("")
    out += [
        "### Custo (tempo de treino)",
        "",
        "Tempo de parede de cada walk-forward de teste (um ajuste por mês, três boosters em paralelo, `n_jobs` = 1 cada) e da grade inteira de 2024 (18 walk-forwards de 9 ajustes mais a entrega) com `nice -n 15` numa máquina compartilhada; ordem de grandeza, não benchmark. R1..R3 são os membros extras de RB.",
        "",
        "| série | braço | ajustes | total (s) | por ajuste (s) |",
        "|---|---|---|---|---|",
    ]
    for s in SERIES:
        out.append(
            f"| {LABEL[s]} | grade de 2024 (18 × 9) | 162 | {results[s]['validation']['wall_s']:.0f} | — |"
        )
        for arm, c in results[s]["cost"].items():
            out.append(
                f"| {LABEL[s]} | {arm} | {c['fits']} | {c['wall_s']:.0f} | {c['per_fit_s']:.1f} |"
            )
    out.append("")
    for s in SERIES:
        ld = results[s]["load"]
        out.append(
            f"- {LABEL[s]}: carga média (1, 5, 15 min) no início {', '.join(f'{x:.1f}' for x in ld['start'])} e no fim {', '.join(f'{x:.1f}' for x in ld['end'])}."
        )
    out.append("")
    return "\n".join(out)


def describe() -> int:
    import standard_metrics as sm

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (NWP caches only)")
    sm._forbid_network()
    results = {s: run_series(s) for s in SERIES}
    g = gate(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gate.json").write_text(
        json.dumps(jsonable({"results": results, "gate": g}), indent=1, default=float)
    )
    return rerender()


def rerender() -> int:
    """The "Resultado" section from the saved ``gate.json`` (no refit)."""
    saved = json.loads((OUT_DIR / "gate.json").read_text())
    g = saved["gate"]
    today = pd.Timestamp.now("UTC-03:00").date().isoformat()
    write_result(DOC, PREREG_SHA, render(saved["results"], g, today))
    logger.info("H98: G98 %s; F98 %s", g["g98"], g["rejected"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe", "render"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return describe() if args.stage == "describe" else rerender()


if __name__ == "__main__":
    raise SystemExit(main())
