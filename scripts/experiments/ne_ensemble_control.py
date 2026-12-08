#!/usr/bin/env python
"""H94a: is the NE solar gain of the per-NWP quantile average (H91) per-NWP information
or plain ensemble diversity? C (P + one LightGBM per NWP) against ensembles of the same
size without the per-NWP split: S (random partition of the same NWP columns) and B
(row/column bagging with different seeds), plus the descriptive S' (second partition)
and B8 (P + 7 bagged members).

Pre-registered in ``docs/results/ne_ensemble_control.md`` (section "Pré-registro",
commit 9a51a0a, before any code). Development data only: nothing here promotes.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        <main>/.venv/bin/python scripts/experiments/ne_ensemble_control.py --stage describe

Nothing in ``src/`` changes; local caches only, every socket connection refused.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import operational_d1 as od
import pandas as pd
from algo_gate import LABEL, block_skill_ci, jsonable, num, pct, pt, write_result, yes
from ne_per_nwp import Q, combine, compare, split_features
from operational_d1 import NWP_TRAIN_START, walk_forward

from data.operational import NWP_FEATURE_PREFIX

logger = logging.getLogger("ne_ensemble_control")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_ensemble_control.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_ensemble_control"
H91_DIR = OUT_DIR / "h91"  # H91's raw quantiles and gate.json, copied from its branch
PREREG_SHA = "6f452d8f6f39"
SERIES = ("ne_sol", "ne_eol")
SEED_S, SEED_S2 = 94, 95
BAG = {"subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5}
N_EXTRA, N_B8 = 3, 7
COVER = (0.78, 0.82)
ALPHA = 0.05
# F94: (id, series, candidate, reference), Holm m = 6 in interval form
FAMILY = (
    ("F1", "ne_sol", "C", "S"),
    ("F2", "ne_sol", "C", "B"),
    ("F3", "ne_sol", "S", "P"),
    ("F4", "ne_sol", "B", "P"),
    ("F5", "ne_eol", "S", "P"),
    ("F6", "ne_eol", "B", "P"),
)
H91_SHA = {
    "gate.json": "ac31db729ad5ae67e656fbe43c6ded6a42b1896a90c173b7e35cdff668174218",
    "raw_ne_eol_C.parquet": "775820cf4e8d4ed8be38a772c9adef2faeeb6bc007e7e6508f7cb16054fc717a",
    "raw_ne_eol_Mc.parquet": "a7427590631a3e8d2badd3ece30ba18d0dac21239ef799b574ce9fe476eb923c",
    "raw_ne_eol_Mg.parquet": "43af38225abf68570d6c2ad68fe2e1d3d88ecda98f611fbbd37190246d780cb6",
    "raw_ne_eol_Mi.parquet": "d696baac039646af847d9b46ea26de3f68da8ba338b5a4b6602cdbbcb7fb9e47",
    "raw_ne_eol_P.parquet": "5900c9acaab3577bd433d57f56a601bb76e4a6a6adea0edd1f160faace7d95a6",
    "raw_ne_sol_C.parquet": "5b9d84fb9680237b85ec6000e28aac1fd3fe377c39338e17210eb3d8f5046faa",
    "raw_ne_sol_Mc.parquet": "1a4ed21acee8ea8936c00978df692201a42e122d815601f4f226087a2cdaaab8",
    "raw_ne_sol_Mg.parquet": "9eed6a35d307cd316a9ad59456ae35e38a759c727493cbf809c7498639f7bb73",
    "raw_ne_sol_Mi.parquet": "352ffbbd872688036d1bf88aa64ba48b40262b86fd7eb1779fabfe7821e64656",
    "raw_ne_sol_P.parquet": "205f553aabea410b70628e6af015273d3cf1e6c1878ced741ac1ab8e410c45df",
}
ENSEMBLES = {
    "C": ["P", "Mg", "Mi", "Mc"],
    "S": ["P", "S1", "S2", "S3"],
    "B": ["P", "B1", "B2", "B3"],
    "S'": ["P", "S'1", "S'2", "S'3"],
    "B8": ["P", *(f"B{k}" for k in range(1, N_B8 + 1))],
}
MEMBERS_SCORED = ("Mg", "Mi", "Mc", "S1", "S2", "S3", "B1", "B2", "B3")
SCORED = ("P", *ENSEMBLES, *MEMBERS_SCORED)


# --------------------------------------------------------------------------- #
# Members, walk-forward, Holm (pure; tested in tests/experiments/test_ne_ensemble_control.py)
# --------------------------------------------------------------------------- #


def subspace_lists(feats: Sequence[str], seed: int) -> list[list[str]]:
    """Random partition of P's ``nwp_*`` columns into ``N_EXTRA`` equal blocks
    (``default_rng(seed).permutation(sorted(N))``); each member = the non-NWP features
    + its block, in P's order."""
    nwp = [f for f in feats if f.startswith(NWP_FEATURE_PREFIX)]
    base = [f for f in feats if not f.startswith(NWP_FEATURE_PREFIX)]
    if len(nwp) % N_EXTRA:
        raise ValueError(f"{len(nwp)} NWP columns do not split in {N_EXTRA} blocks")
    perm = np.random.default_rng(seed).permutation(sorted(nwp))
    size = len(nwp) // N_EXTRA
    blocks = [set(perm[k * size : (k + 1) * size]) for k in range(N_EXTRA)]
    return [[*base, *(f for f in nwp if f in b)] for b in blocks]


def bag_params(k: int) -> dict[str, Any]:
    """``_PARAMS`` overrides of the bagged member ``Bk``."""
    return {**BAG, "random_state": k}


def walk_forward_with(
    frame: pd.DataFrame, feats: list[str], params: dict[str, Any] | None = None
) -> pd.DataFrame:
    """``operational_d1.walk_forward`` itself, with ``D1QuantileModel(params=params)``
    in its monthly fit (``fit_month_model``); ``params`` empty = production."""
    if not params:
        return walk_forward(frame, feats, NWP_TRAIN_START)
    original = od.D1QuantileModel
    od.D1QuantileModel = functools.partial(original, params=params)  # type: ignore[misc]
    try:
        return walk_forward(frame, feats, NWP_TRAIN_START)
    finally:
        od.D1QuantileModel = original  # type: ignore[misc]


def holm(lower: dict[str, Sequence[float]]) -> dict[str, int | None]:
    """Holm step-down in interval form. ``lower[h][j]`` = lower bound of h's CI at
    level ``1 - ALPHA / (m - j)``; with j rejected so far, every remaining h with
    ``lower[h][j] > 0`` is rejected. Returns the step of each rejection (None = kept)."""
    m = len(lower)
    out: dict[str, int | None] = dict.fromkeys(lower)
    j = 0
    while j < m:
        new = [h for h in lower if out[h] is None and lower[h][j] > 0]
        if not new:
            break
        for h in new:
            out[h] = j
        j += len(new)
    return out


def match(raw: pd.DataFrame, ref: pd.DataFrame) -> dict[str, Any]:
    """Raw q0.1/q0.5/q0.9 of ``raw`` against ``ref`` on (issue_date, hour)."""
    keys = ["issue_date", "hour"]
    m = ref[[*keys, *Q]].merge(
        raw[[*keys, *Q]], on=keys, how="outer", suffixes=("_r", "_x")
    )
    diffs = [(m[f"{q}_r"] - m[f"{q}_x"]).abs() for q in Q]
    worst = float(max(d.max() for d in diffs))
    missing = int(max(d.isna().sum() for d in diffs))
    return {
        "rows": int(len(m)),
        "missing": missing,
        "max_abs": worst,
        "ok": bool(missing == 0 and worst == 0.0),
    }


def mean_corr(err: pd.DataFrame, members: Sequence[str]) -> dict[str, float]:
    """Mean pairwise correlation of the raw-median errors: extra-extra and P-extra."""
    c = err[list(members)].corr()
    extras = [m for m in members if m != "P"]
    return {
        "extra": float(
            np.mean([c.loc[a, b] for a, b in itertools.combinations(extras, 2)])
        ),
        "p_extra": float(np.mean([c.loc["P", e] for e in extras])),
    }


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_h91_copies() -> None:
    for name, sha in H91_SHA.items():
        if _sha(H91_DIR / name) != sha:
            raise SystemExit(f"H91 copy {name}: sha256 differs")


def timed(frame: pd.DataFrame, feats: list[str], params: dict | None = None):
    t0 = time.perf_counter()
    raw = walk_forward_with(frame, feats, params)
    wall = time.perf_counter() - t0
    fits = int(raw["issue_date"].dt.to_period("M").nunique())
    return raw, {
        "wall_s": wall,
        "fits": fits,
        "per_fit_s": wall / fits,
        "n_feats": len(feats),
    }


def run_series(series_id: str) -> dict[str, Any]:
    from eval_report import specs
    from pit_recal import describe_arm, scored_rows
    from recency_weights import deliver_ne, equality_ne, ne_world

    from data.merge import TECH_SITES

    tech = "sol" if series_id == "ne_sol" else "eol"
    world = ne_world(tech)
    frame, feats = world["frame"], world["feats"]
    lists = {
        **split_features(feats, TECH_SITES[tech]),
        **{f"S{k + 1}": f for k, f in enumerate(subspace_lists(feats, SEED_S))},
        **{f"S'{k + 1}": f for k, f in enumerate(subspace_lists(feats, SEED_S2))},
    }
    raws: dict[str, pd.DataFrame] = {}
    cost: dict[str, dict] = {}
    load = {"start": os.getloadavg()}
    raws["P"], cost["P"] = timed(frame, feats)
    for name, f in lists.items():
        logger.info("%s: member %s", series_id, name)
        raws[name], cost[name] = timed(frame, f)
    for k in range(1, N_B8 + 1):
        logger.info("%s: member B%d", series_id, k)
        raws[f"B{k}"], cost[f"B{k}"] = timed(frame, feats, bag_params(k))
    load["end"] = os.getloadavg()
    keys = raws["P"][["issue_date", "hour"]].to_numpy()
    for k, r in raws.items():  # same rows, same order in every member
        assert (r[["issue_date", "hour"]].to_numpy() == keys).all(), k
    q = {k: r[Q].to_numpy(float) for k, r in raws.items()}
    for name, members in ENSEMBLES.items():
        raw = raws["P"].copy()
        raw[Q] = combine([q[m] for m in members], [1 / len(members)] * len(members))
        raws[name] = raw
    h91 = {
        m: match(raws[m], pd.read_parquet(H91_DIR / f"raw_{series_id}_{m}.parquet"))
        for m in ("P", "Mg", "Mi", "Mc", "C")
    }
    delivered = {k: deliver_ne(raws[k], world["capacity"], tech) for k in SCORED}
    spec = next(s for s in specs() if s.id == series_id)
    rows = delivered["P"][["issue_date", "hour", "target_time", "y", "clearsky_ghi"]]
    grids = {k: v.attrs["dense"] for k, v in delivered.items()}
    w = {
        "frame": rows,
        "spec": spec,
        "conf": {k: v[["conf_lo", "conf_hi"]] for k, v in delivered.items()},
    }
    ok = scored_rows(w, grids)
    d = {k: describe_arm(k, w, grids[k], ok) for k in SCORED}
    pairs = [
        ("C", "P"), ("S", "P"), ("B", "P"), ("C", "S"), ("C", "B"),
        ("S'", "P"), ("S", "S'"), ("C", "S'"), ("B8", "P"), ("B8", "B"), ("C", "B8"),
        *((m, "P") for m in MEMBERS_SCORED),
    ]  # fmt: skip
    cmp = {f"{a} vs {b}": compare(d[a], d[b]) for a, b in pairs}
    for a, b in pairs:  # the lower bounds at the Holm levels of F94 (m = 6)
        cmp[f"{a} vs {b}"]["holm_lower"] = [
            block_skill_ci(
                d[a]["crps_row"], d[b]["crps_row"], d[a]["days"], alpha=ALPHA / (6 - j)
            )[1]
            for j in range(6)
        ]
    y_ok = raws["P"]["y"].to_numpy(float)[ok]
    err = pd.DataFrame({m: y_ok - q[m][ok, 1] for m in raws if m not in ENSEMBLES})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, r in raws.items():
        r[["issue_date", "hour", *Q]].to_parquet(
            OUT_DIR / f"raw_{series_id}_{k.replace(chr(39), 'p')}.parquet"
        )
    return {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "lists": {
            k: [c for c in v if c.startswith(NWP_FEATURE_PREFIX)]
            for k, v in lists.items()
        },
        "equality": equality_ne(raws["P"], tech),
        "h91": h91,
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
        "corr": {n: mean_corr(err, m) for n, m in ENSEMBLES.items()},
        "cost": cost,
        "load": load,
        "standard": standard(
            rows[ok], {k: d[k]["q50"] for k in ("P", *ENSEMBLES)}, tech, spec.capacity
        ),
    }


def standard(
    rows: pd.DataFrame, q50: dict[str, np.ndarray], tech: str, cap_ref: float
) -> dict:
    """NMAE / NRMSE % of the capacity at the time, every ensemble and the ONS on the same
    rows (where the ONS exists), all, with cut and without cut (``standard_metrics``);
    ``ne_per_nwp.standard`` with this study's arms and pairs."""
    import standard_metrics as sm

    ons, cut, info = sm.ne_ons(tech)
    tt = pd.DatetimeIndex(rows["target_time"])
    df = pd.DataFrame(
        {
            "day": rows["issue_date"].to_numpy(),
            "y": rows["y"].to_numpy(float),
            "cap": sm.siga_capacity(rows["target_time"], tech),
            **q50,
            "prev": ons["prev"].reindex(tt).to_numpy(float),
            "prog": ons["prog"].reindex(tt).to_numpy(float),
            "cut": cut[~cut.index.duplicated()].reindex(tt).to_numpy(float),
        }
    )
    df["cut_state"] = sm.cut_state(df["cut"], df["cap"])
    methods = [*q50, "prev", "prog"]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, cap_ref, pairs=STD_PAIRS)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, cap_ref, pairs=STD_PAIRS)
    return out


STD_PAIRS = [("C", "P"), ("S", "P"), ("B", "P"), ("C", "S"), ("C", "B"), ("P", "prev")]


def gate(results: dict[str, Any], c_crps_h91: dict[str, float]) -> dict[str, Any]:
    """F94 (Holm m = 6), the attribution reading (NE solar) and G94 for S and B."""
    lower = {f: results[s]["cmp"][f"{a} vs {b}"]["holm_lower"] for f, s, a, b in FAMILY}
    rejected = holm(lower)
    repro = {
        s: bool(
            results[s]["equality"]["ok"]
            and all(results[s]["h91"][m]["ok"] for m in ("Mg", "Mi", "Mc", "C"))
            and abs(results[s]["arms"]["C"]["crps"] / c_crps_h91[s] - 1) <= 1e-9
        )
        for s in SERIES
    }
    sol = results["ne_sol"]["cmp"]
    c2026 = {r: sol[f"C vs {r}"]["crps_2026"][0] >= 0 for r in ("S", "B")}
    if not repro["ne_sol"]:
        reading = "defeito"
    elif (
        rejected["F1"] is not None
        and rejected["F2"] is not None
        and all(c2026.values())
    ):
        reading = "nwp"
    elif any(
        rejected[f] is not None and sol[f"{a} vs P"]["crps_2026"][0] >= 0
        for f, a in (("F3", "S"), ("F4", "B"))
    ):
        reading = "conjunto"
    else:
        reading = "inconclusivo"
    g94: dict[str, Any] = {}
    for f, s, a, b in FAMILY:
        if b != "P":
            continue
        c = results[s]["cmp"][f"{a} vs P"]
        items = {
            "1_crps": rejected[f] is not None,
            "2_2026": bool(c["crps_2026"][0] >= 0),
            "3_rmse": bool(c["rmse"][0] >= 0),
            "4_cover": bool(COVER[0] <= results[s]["arms"][a]["cover"] <= COVER[1]),
            "5_equality": bool(results[s]["equality"]["ok"]),
        }
        g94[f"{s}:{a}"] = {"items": items, "holds": all(items.values())}
    return {
        "rejected": rejected,
        "repro": repro,
        "c_2026": c2026,
        "reading": reading,
        "g94": g94,
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

READING = {
    "nwp": "**informação por NWP**: C ganha de S e de B com IC > 0 na família F94 e em 2026",
    "conjunto": "**não se distingue de conjunto**: um conjunto genérico do mesmo tamanho já ganha de P, e C não ganha dele com IC > 0",
    "inconclusivo": "**inconclusivo**: C não ganha de S e B com IC > 0, e nem S nem B ganham de P com IC > 0",
    "defeito": "**defeito do estudo**: uma reprodução (P ou C) falhou; a leitura não é feita",
}
G94_NAMES = {
    "1_crps": "1 CRPS contra P, rejeitada em F94",
    "2_2026": "2 item 6: ganho em 2026 ≥ 0",
    "3_rmse": "3 RMSE da mediana ≥ 0",
    "4_cover": "4 cobertura 0,80 ± 0,02",
    "5_equality": "5 P bit a bit com o cache",
}


def _pp(block: dict | None, m: str, k: str, sign: bool = False) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][m][k]
    f = "+.2f" if sign else ".2f"
    return f"{100 * v[0]:{f}} [{100 * v[1]:{f}}; {100 * v[2]:{f}}]".replace(".", ",")


def render(results: dict[str, Any], g: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    out = ["## Resultado", ""]
    out.append(
        f"Gerado por `scripts/experiments/ne_ensemble_control.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. "
        "Os testes do pré-registro (`tests/experiments/test_ne_ensemble_control.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        "Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada."
    )
    out += ["", "### Verificações", ""]
    for s in SERIES:
        r = results[s]
        e = r["equality"]
        h = r["h91"]
        out.append(
            f"- {LABEL[s]}: {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão. P contra o cache de produção: {e['rows']} linhas, "
            f"{e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e}. Contra os quantis crus gravados pela H91: "
            + "; ".join(
                f"{m} {h[m]['rows']} linhas, {h[m]['missing']} faltantes, max |Δ| = {h[m]['max_abs']:.2e}"
                for m in h
            )
            + f". CRPS entregue de C {r['arms']['C']['crps']:.4f} MW contra {g['c_crps_h91'][s]:.4f} do `gate.json` da H91; reprodução **{yes(g['repro'][s])}**."
        )
    out += [
        "",
        "Partições sorteadas (colunas NWP de cada membro, sem o prefixo `nwp_`; as 15 não-NWP vão em todos):",
        "",
    ]
    for s in SERIES:
        for name in ("S1", "S2", "S3", "S'1", "S'2", "S'3"):
            cols = [
                c.removeprefix(NWP_FEATURE_PREFIX) for c in results[s]["lists"][name]
            ]
            out.append(f"- {LABEL[s]} {name}: " + ", ".join(f"`{c}`" for c in cols))
    out += [
        "",
        "### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|",
        ]
        for n in SCORED:
            a = r["arms"][n]
            out.append(
                f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
            )
        out += [
            "",
            "Correlação média dos erros da mediana crua (y − q0.5) entre os membros: "
            + "; ".join(
                f"{n}: extra–extra {num(c['extra'], 3)}, P–extra {num(c['p_extra'], 3)}"
                for n, c in r["corr"].items()
            )
            + ".",
            "",
        ]
    out += [
        "### Ganhos de CRPS completo (IC 95 % de bloco de 7 dias; limite inferior no primeiro nível do Holm, 99,17 %) e de RMSE da mediana (IC 95 %)",
        "",
    ]
    for s in SERIES:
        out += [
            f"**{LABEL[s]}**",
            "",
            "| comparação | CRPS (95 %) | lim. inf. 99,17 % | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, c in results[s]["cmp"].items():
            out.append(
                f"| {label} | {pct(c['crps95'])} | {pt(c['holm_lower'][0])} | {pt(c['crps_2025'][0])} | {pt(c['crps_2026'][0])} | {pct(c['rmse'])} | {pt(c['rmse_2026'][0])} |"
            )
        out.append("")
    out += [
        "### Família F94 (Holm, m = 6, forma de intervalos)",
        "",
        "| id | série | comparação | CRPS (95 %) | limites inferiores nos níveis 0,05/6 … 0,05/1 | rejeitada |",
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
    out += [
        "",
        f"Item 6 da atribuição (NE solar, 2026 ≥ 0): C contra S {yes(g['c_2026']['S'])}, C contra B {yes(g['c_2026']['B'])}.",
        "",
        f"**Leitura de atribuição (NE solar):** {READING[g['reading']]}.",
        "",
        f"<!-- H94 {json.dumps({'reading': g['reading'], 'rejected': {k: v is not None for k, v in g['rejected'].items()}}, sort_keys=True)} -->",
        "",
        "### Portão G94 (S e B como candidatos a sombra)",
        "",
        "| item | "
        + " | ".join(f"{LABEL[k.split(':')[0]]} {k.split(':')[1]}" for k in g["g94"])
        + " |",
        "|---|" + "---|" * len(g["g94"]),
    ]
    for key, label in G94_NAMES.items():
        out.append(
            f"| {label} | "
            + " | ".join(yes(v["items"][key]) for v in g["g94"].values())
            + " |"
        )
    out.append(
        "| **G94** | "
        + " | ".join(f"**{yes(v['holds'])}**" for v in g["g94"].values())
        + " |"
    )
    out += ["", "### Família de Holm da promoção (relato)", ""]
    for k, v in g["g94"].items():
        s, a = k.split(":")
        c = results[s]["cmp"][f"{a} vs P"]
        entra = bool(v["holds"] and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0)
        out.append(
            f"- {LABEL[s]} {a}: 2026 CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])} → {'entra' if entra else 'não entra'} na família."
        )
    out += [
        "",
        "### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS",
        "",
        "Mediana da grade de cada braço, horas pontuadas em que o ONS existe (solar: `clearsky_ghi` > 0), capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias, pontos percentuais.",
        "",
    ]
    arms = ("P", *ENSEMBLES, "prev", "prog")
    diffs = [f"{a}-{b}" for a, b in STD_PAIRS]
    for s in SERIES:
        st = results[s]["standard"]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| horas | dias | métrica | "
            + " | ".join(arms)
            + " | "
            + " | ".join(d.replace("-", " − ") for d in diffs)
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
                cells = [_pp(b, m, k) for m in arms] + [
                    _pp(b, p, k, sign=True) for p in diffs
                ]
                out.append(
                    f"| {name} | {b['n_days']} | {kn} | " + " | ".join(cells) + " |"
                )
        out.append("")
    out += [
        "### Custo (tempo de treino)",
        "",
        "Tempo de parede do walk-forward inteiro (um ajuste por mês, três boosters em paralelo, `n_jobs` = 1 cada) com `nice -n 15` numa máquina compartilhada; ordem de grandeza, não benchmark.",
        "",
        "| série | membro | features | ajustes | total (s) | por ajuste (s) |",
        "|---|---|---|---|---|---|",
    ]
    for s in SERIES:
        for arm, c in results[s]["cost"].items():
            out.append(
                f"| {LABEL[s]} | {arm} | {c['n_feats']} | {c['fits']} | {c['wall_s']:.0f} | {c['per_fit_s']:.1f} |"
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
    check_h91_copies()
    h91 = json.loads((H91_DIR / "gate.json").read_text())["results"]
    c_crps = {s: float(h91[s]["arms"]["C"]["crps"]) for s in SERIES}
    results = {s: run_series(s) for s in SERIES}
    g = {**gate(results, c_crps), "c_crps_h91": c_crps}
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
    logger.info("H94 reading: %s; F94 %s", g["reading"], g["rejected"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe", "render"), required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return describe() if args.stage == "describe" else rerender()


if __name__ == "__main__":
    raise SystemExit(main())
