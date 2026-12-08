#!/usr/bin/env python
"""H91a: one LightGBM per NWP (GFS, IFS, ICON) and the quantile average with the joint
production model, NE wind and NE solar.

Pre-registered in ``docs/results/ne_per_nwp.md`` (section "Pré-registro", commit
fbe9683, before any code). Development data only: the gate G91 decides whether the
combination becomes a candidate shadow, never a promotion.

* ``--stage describe``: arms P (production, checked bit for bit against the production
  cache), Mg / Mi / Mc (one NWP each, the production non-NWP features), C (equal-weight
  mean of the raw q0.1/q0.5/q0.9 of P, Mg, Mi, Mc, sorted, production conformal on top),
  C3 (Mg, Mi, Mc only), Cw (weights chosen on the out-of-sample 2024-Q4 only) and Cp
  (placebo: Mg/Mi/Mc trained on the NWP columns of D-7), issue days 2025-01-01..2026-10-12,
  gate G91 (Holm m = 2), the standard-definition table against the ONS and the cost.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_per_nwp.py --stage describe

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

import numpy as np
import pandas as pd
from algo_gate import (
    LABEL,
    block_skill_ci,
    by_year,
    jsonable,
    num,
    pct,
    pt,
    write_result,
    yes,
)
from operational_d1 import NWP_TRAIN_START, WARMUP_START, walk_forward

from data.operational import NWP_FEATURE_PREFIX, nwp_feature_names
from evaluation.probabilistic import pinball_by_level
from models.d1 import block_bootstrap_skill

logger = logging.getLogger("ne_per_nwp")
ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "results" / "ne_per_nwp.md"
OUT_DIR = ROOT / "data" / "processed" / "ne_per_nwp"
PREREG_SHA = "cc6197e5fb41"
SERIES = ("ne_eol", "ne_sol")
NWP = {"Mg": "gfs_global", "Mi": "ecmwf_ifs025", "Mc": "icon_global"}
PLACEBO_LAG = 7  # days: the placebo members see the NWP columns of D - 7
Q = ["q0.1", "q0.5", "q0.9"]
LEVELS = np.array([0.1, 0.5, 0.9])
ALPHA = 0.05 / 2  # Holm / Bonferroni over the 2 decisive series (97.5 % CI)
COVER = (0.78, 0.82)  # 0.80 +- 0.02
STEPS = 20  # Cw simplex grid in twentieths (step 0.05)
CW_DAYS = (pd.Timestamp("2024-10-01"), pd.Timestamp("2024-12-31"))
SCORED = ("P", "Mg", "Mi", "Mc", "C", "C3", "Cw", "Cp")
MEMBERS = ("P", "Mg", "Mi", "Mc")


# --------------------------------------------------------------------------- #
# Features, placebo, combination (pure; tested in tests/experiments/test_ne_per_nwp.py)
# --------------------------------------------------------------------------- #


def split_features(feats: Sequence[str], sites: Sequence[str]) -> dict[str, list[str]]:
    """The feature list of each one-NWP arm: P's non-NWP features plus only that
    model's ``nwp_*`` columns at ``sites``. Fails unless the three NWP parts are
    disjoint and together are exactly P's NWP columns."""
    nwp = [f for f in feats if f.startswith(NWP_FEATURE_PREFIX)]
    base = [f for f in feats if not f.startswith(NWP_FEATURE_PREFIX)]
    out: dict[str, list[str]] = {}
    for arm, model in NWP.items():
        names = {n for s in sites for n in nwp_feature_names(s, model)}
        out[arm] = [*base, *(f for f in nwp if f in names)]
    parts = [c for arm in NWP for c in out[arm][len(base) :]]
    if len(parts) != len(set(parts)) or sorted(parts) != sorted(nwp):
        raise ValueError("the one-NWP feature lists do not partition P's NWP columns")
    return out


def shift_nwp(
    frame: pd.DataFrame, cols: Sequence[str], lag: int = PLACEBO_LAG
) -> pd.DataFrame:
    """``frame`` with ``cols`` of row (D, h) replaced by those of row (D - lag, h) (the
    last issue day <= D - lag present in the frame, same hour): only the past."""
    cols = list(cols)
    key = frame.set_index(["issue_date", "hour"])[cols]
    days = pd.date_range(frame["issue_date"].min(), frame["issue_date"].max(), freq="D")
    full = key.reindex(
        pd.MultiIndex.from_product([days, range(24)], names=["issue_date", "hour"])
    )
    full = full.groupby(level="hour").ffill()
    source = pd.MultiIndex.from_arrays(
        [frame["issue_date"] - pd.Timedelta(days=lag), frame["hour"]]
    )
    out = frame.copy()
    out[cols] = full.reindex(source).to_numpy()
    return out


def placebo_frame(frame: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """The shifted frame without the rows that have no source day (all before the
    walk-forward starts; fails loud otherwise)."""
    out = shift_nwp(frame, cols)
    missing = out[list(cols)].isna().any(axis=1)
    if (missing & (out["issue_date"] >= WARMUP_START)).any():
        raise RuntimeError("placebo: shifted NWP missing on a walk-forward row")
    return out[~missing]


def combine(members: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """``sum_j w_j q^j`` per row and level (members ``(n, 3)`` raw MW quantiles), then
    each row sorted (q0.1 <= q0.5 <= q0.9)."""
    w = np.asarray(weights, float)
    if len(w) != len(members) or (w < 0).any() or not np.isclose(w.sum(), 1.0):
        raise ValueError(f"weights must be >= 0 and sum to 1, got {w}")
    stacked = np.stack([np.asarray(m, float) for m in members])
    return np.sort(np.tensordot(w, stacked, axes=1), axis=1)


def simplex(n: int, steps: int = STEPS) -> np.ndarray:
    """Every weight vector of ``n`` multiples of ``1/steps`` summing to 1, in
    lexicographic ascending order."""
    rows = [
        (*head, steps - sum(head))
        for head in itertools.product(range(steps + 1), repeat=n - 1)
        if sum(head) <= steps
    ]
    return np.array(rows, float) / steps


def pinball(y: np.ndarray, q: np.ndarray) -> float:
    """Mean pinball loss over rows and the three levels."""
    return float(np.mean(pinball_by_level(y, q, LEVELS)))


def choose_weights(
    members: Sequence[np.ndarray], y: np.ndarray, sel: np.ndarray
) -> np.ndarray:
    """The simplex vector with the lowest pinball on the rows ``sel`` (first on ties)."""
    grid = simplex(len(members))
    ms = [np.asarray(m, float)[sel] for m in members]
    losses = [pinball(np.asarray(y, float)[sel], combine(ms, w)) for w in grid]
    return grid[int(np.argmin(losses))]


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #


def timed_walk_forward(
    frame: pd.DataFrame, feats: list[str]
) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    raw = walk_forward(frame, feats, NWP_TRAIN_START)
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
    lists = split_features(feats, TECH_SITES[tech])
    raws: dict[str, pd.DataFrame] = {}
    cost: dict[str, dict] = {}
    load = {"start": os.getloadavg()}
    raws["P"], cost["P"] = timed_walk_forward(frame, feats)
    for arm in NWP:
        logger.info("%s: arm %s", series_id, arm)
        raws[arm], cost[arm] = timed_walk_forward(frame, lists[arm])
        nwp_cols = [c for c in lists[arm] if c.startswith(NWP_FEATURE_PREFIX)]
        logger.info("%s: placebo %s'", series_id, arm)
        raws[arm + "'"], cost[arm + "'"] = timed_walk_forward(
            placebo_frame(frame, nwp_cols), lists[arm]
        )
    load["end"] = os.getloadavg()
    keys = raws["P"][["issue_date", "hour"]].to_numpy()
    for k, r in raws.items():  # same rows, same order in every member
        assert (r[["issue_date", "hour"]].to_numpy() == keys).all(), k
    q = {k: r[Q].to_numpy(float) for k, r in raws.items()}
    y = raws["P"]["y"].to_numpy(float)
    day = raws["P"]["issue_date"]
    sel = (day >= CW_DAYS[0]) & (day <= CW_DAYS[1]) & raws["P"]["y"].notna()
    if tech == "sol":
        sel &= raws["P"]["clearsky_ghi"] > 0
    w_cw = choose_weights([q[m] for m in MEMBERS], y, sel.to_numpy())
    combos = {
        "C": combine([q[m] for m in MEMBERS], [0.25] * 4),
        "C3": combine([q["Mg"], q["Mi"], q["Mc"]], [1 / 3] * 3),
        "Cw": combine([q[m] for m in MEMBERS], w_cw),
        "Cp": combine([q["P"], q["Mg'"], q["Mi'"], q["Mc'"]], [0.25] * 4),
    }
    for name, values in combos.items():
        raw = raws["P"].copy()
        raw[Q] = values
        raws[name] = raw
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
    pairs = {
        "C vs P": ("C", "P"),
        "C vs Cp": ("C", "Cp"),
        "Cp vs P": ("Cp", "P"),
        "Mg vs P": ("Mg", "P"),
        "Mi vs P": ("Mi", "P"),
        "Mc vs P": ("Mc", "P"),
        "C3 vs P": ("C3", "P"),
        "C3 vs C": ("C3", "C"),
        "Cw vs P": ("Cw", "P"),
        "Cw vs C": ("Cw", "C"),
    }
    cmp = {k: compare(d[a], d[b]) for k, (a, b) in pairs.items()}
    err = pd.DataFrame({m: y[ok] - q[m][ok, 1] for m in MEMBERS})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for k, r in raws.items():
        r[["issue_date", "hour", *Q]].to_parquet(
            OUT_DIR / f"raw_{series_id}_{k.replace(chr(39), 'p')}.parquet"
        )
    return {
        "n_rows": int(ok.sum()),
        "n_days": int(len(np.unique(d["P"]["days"]))),
        "n_feats": {k: len(v) for k, v in {"P": feats, **lists}.items()},
        "equality": equality_ne(raws["P"], tech),
        "weights_cw": dict(zip(MEMBERS, w_cw.tolist(), strict=True)),
        "cw_rows": int(sel.sum()),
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
        "err_corr": err.corr().round(3).to_dict(),
        "cost": cost,
        "load": load,
        "standard": standard(
            rows[ok], {k: d[k]["q50"] for k in SCORED}, tech, spec.capacity
        ),
    }


def compare(cand: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """CRPS gain with the 97.5 % and 95 % CIs, RMSE gain (95 %), and the yearly ones."""
    days = cand["days"]
    out: dict[str, Any] = {
        "crps": list(
            block_skill_ci(cand["crps_row"], ref["crps_row"], days, alpha=ALPHA)
        ),
        "crps95": list(block_skill_ci(cand["crps_row"], ref["crps_row"], days)),
        "rmse": list(block_bootstrap_skill(cand["y"], cand["q50"], ref["q50"], days)),
    }
    for year, s in by_year(days).items():
        out[f"crps_{year}"] = list(
            block_skill_ci(
                cand["crps_row"][s], ref["crps_row"][s], days[s], alpha=ALPHA
            )
        )
        out[f"crps95_{year}"] = list(
            block_skill_ci(cand["crps_row"][s], ref["crps_row"][s], days[s])
        )
        out[f"rmse_{year}"] = list(
            block_bootstrap_skill(cand["y"][s], cand["q50"][s], ref["q50"][s], days[s])
        )
    return out


def standard(
    rows: pd.DataFrame, q50: dict[str, np.ndarray], tech: str, cap_ref: float
) -> dict:
    """NMAE / NRMSE % of the capacity at the time, every arm and the ONS on the same
    rows (where the ONS exists), all, with cut and without cut (``standard_metrics``)."""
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
    methods = [*SCORED, "prev", "prog"]
    pairs = [("C", "P"), ("C", "prev"), ("C", "prog"), ("P", "prev")]
    none = np.empty((len(df), 0))
    out = {"info": info, "todas": sm.score(df, none, methods, cap_ref, pairs=pairs)}
    for state in ("com", "sem"):
        sel = (df["cut_state"] == state).to_numpy()
        out[state] = sm.score(df[sel], none[sel], methods, cap_ref, pairs=pairs)
    return out


def gate(results: dict[str, Any]) -> dict[str, Any]:
    """G91 per series; item 1 by Holm (both at 97.5 %; if one passes, the other at 95 %)."""
    at975 = {s: results[s]["cmp"]["C vs P"]["crps"][1] > 0 for s in SERIES}
    out: dict[str, Any] = {}
    for s in SERIES:
        r = results[s]
        c = r["cmp"]["C vs P"]
        other = any(at975[o] for o in SERIES if o != s)
        items = {
            "1_crps": bool(at975[s] or (other and c["crps95"][1] > 0)),
            "2_placebo": bool(r["cmp"]["C vs Cp"]["crps"][1] > 0),
            "3_2026": bool(c["crps_2026"][0] >= 0),
            "4_rmse": bool(c["rmse"][0] >= 0),
            "5_cover": bool(COVER[0] <= r["arms"]["C"]["cover"] <= COVER[1]),
            "6_equality": bool(r["equality"]["ok"]),
        }
        out[s] = {
            "items": items,
            "holds": all(items.values()),
            "holm_level": "97,5 %" if at975[s] or not other else "95 %",
        }
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

NAMES = {
    "1_crps": "1 CRPS de C contra P, IC > 0 (Holm)",
    "2_placebo": "2 C contra Cp, IC 97,5 % > 0",
    "3_2026": "3 item 6: ganho em 2026 ≥ 0",
    "4_rmse": "4 RMSE da mediana ≥ 0",
    "5_cover": "5 cobertura 0,80 ± 0,02",
    "6_equality": "6 P bit a bit com o cache",
}


def _pp(block: dict | None, m: str, k: str) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][m][k]
    return f"{100 * v[0]:.2f} [{100 * v[1]:.2f}; {100 * v[2]:.2f}]".replace(".", ",")


def _dpp(block: dict | None, pair: str, k: str) -> str:
    if not block or not block.get("ci"):
        return "—"
    v = block["ci"][pair][k]
    return f"{100 * v[0]:+.2f} [{100 * v[1]:+.2f}; {100 * v[2]:+.2f}]".replace(".", ",")


def render(results: dict[str, Any], g: dict[str, Any], today: str) -> str:  # noqa: PLR0915
    out = ["## Resultado", ""]
    out.append(
        f"Gerado por `scripts/experiments/ne_per_nwp.py --stage describe` em {today}. Período de **desenvolvimento** "
        "(dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a combinação vira candidata a sombra "
        "(portão G91), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. "
        "Os testes do pré-registro (`tests/experiments/test_ne_per_nwp.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. "
        "Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada."
    )
    out += ["", "### Verificações", ""]
    for s in SERIES:
        r = results[s]
        e = r["equality"]
        nf = r["n_feats"]
        out.append(
            f"- {LABEL[s]}: {r['n_rows']} horas pontuadas em {r['n_days']} dias de emissão; P contra o cache de produção: "
            f"{e['rows']} linhas, {e['missing']} faltantes, max |Δ| = {e['max_abs']:.2e}; features: P {nf['P']}, Mg {nf['Mg']}, Mi {nf['Mi']}, Mc {nf['Mc']}."
        )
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
            "| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for n in SCORED:
            a = r["arms"][n]
            out.append(
                f"| {n} | {a['crps']:.1f} | {a['rmse']:.1f} | {num(a['p_le'])} | {num(a['cover'])} | {num(a['cover_grid'])} | {a['width']:.0f} | {num(a['pit_dev'], 4)} |"
            )
        wc = r["weights_cw"]
        out += [
            "",
            f"Pesos de Cw (escolhidos em {r['cw_rows']} horas de 2024-10-01..2024-12-31): "
            + ", ".join(f"{k} {num(v, 2)}" for k, v in wc.items())
            + ".",
            "",
            "Correlação dos erros da mediana crua (y − q0.5) nas horas pontuadas: "
            + "; ".join(
                f"{a}–{b} {num(r['err_corr'][a][b], 3)}"
                for a, b in itertools.combinations(MEMBERS, 2)
            )
            + ".",
            "",
        ]
    out += [
        "### Ganhos de CRPS completo (IC 97,5 % de bloco de 7 dias; IC de 95 % ao lado) e de RMSE da mediana (IC 95 %)",
        "",
    ]
    for s in SERIES:
        r = results[s]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| comparação | CRPS (97,5 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for label, c in r["cmp"].items():
            out.append(
                f"| {label} | {pct(c['crps'])} | {pct(c['crps95'])} | {pt(c['crps_2025'][0])} | {pt(c['crps_2026'][0])} | {pct(c['rmse'])} | {pt(c['rmse_2025'][0])} | {pt(c['rmse_2026'][0])} |"
            )
        out.append("")
    out += [
        "### Portão G91",
        "",
        "| item | " + " | ".join(LABEL[s] for s in SERIES) + " |",
        "|---|" + "---|" * len(SERIES),
    ]
    for key, label in NAMES.items():
        out.append(
            f"| {label} | " + " | ".join(yes(g[s]["items"][key]) for s in SERIES) + " |"
        )
    out.append("")
    for s in SERIES:
        c = results[s]["cmp"]["C vs P"]
        out.append(
            f"- {LABEL[s]}: C contra P, CRPS {pct(c['crps'])} (IC 97,5 %), {pct(c['crps95'])} (IC 95 %), nível de Holm {g[s]['holm_level']}; **G91 {yes(g[s]['holds'])}**."
        )
    held = [s for s in SERIES if g[s]["holds"]]
    out.append("")
    if held:
        out.append(
            f"**Resultado de G91:** **vale** em {', '.join(LABEL[s] for s in held)}: a combinação C é **candidata a sombra** ali (rótulo máximo; nada declarado). Nas demais, fica descritiva."
        )
    else:
        out.append(
            "**Resultado de G91:** **não vale** em nenhuma série: a combinação fica **descritiva**, nada é emitido nem declarado."
        )
    out += [
        "",
        f"<!-- G91 {json.dumps(jsonable({s: g[s]['holds'] for s in SERIES}), sort_keys=True)} -->",
        "",
    ]
    out += [
        "### Família de Holm da promoção (relato)",
        "",
        "Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, C contra P (a entrada pede G91 e os dois limites inferiores, de CRPS completo e de RMSE da mediana, > 0):",
        "",
    ]
    for s in SERIES:
        c = results[s]["cmp"]["C vs P"]
        entra = bool(
            g[s]["holds"] and c["crps95_2026"][1] > 0 and c["rmse_2026"][1] > 0
        )
        out.append(
            f"- {LABEL[s]}: CRPS {pct(c['crps95_2026'])}, RMSE {pct(c['rmse_2026'])} → {'entra' if entra else 'não entra'} na família."
        )
    out += [
        "",
        "### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS",
        "",
        "Mediana da grade de cada braço, horas pontuadas em que o ONS existe (solar: `clearsky_ghi` > 0), capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias.",
        "",
    ]
    for s in SERIES:
        st = results[s]["standard"]
        out += [
            f"**{LABEL[s]}**",
            "",
            "| horas | dias | métrica | P | C | Mg | Mi | Mc | C3 | Cw | ONS prev | ONS prog | C − P | C − prev | C − prog | P − prev |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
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
                cells = [
                    _pp(b, m, k)
                    for m in ("P", "C", "Mg", "Mi", "Mc", "C3", "Cw", "prev", "prog")
                ]
                diffs = [_dpp(b, p, k) for p in ("C-P", "C-prev", "C-prog", "P-prev")]
                out.append(
                    f"| {name} | {b['n_days']} | {kn} | "
                    + " | ".join(cells + diffs)
                    + " |"
                )
        out.append("")
    out += [
        "### Custo (tempo de treino)",
        "",
        "Tempo de parede do walk-forward inteiro (um ajuste por mês, três boosters em paralelo, `n_jobs` = 1 cada) com `nice -n 15` numa máquina compartilhada com a produção e outras frentes; ordem de grandeza, não benchmark.",
        "",
        "| série | braço | features | ajustes | total (s) | por ajuste (s) |",
        "|---|---|---|---|---|---|",
    ]
    for s in SERIES:
        for arm, c in results[s]["cost"].items():
            out.append(
                f"| {LABEL[s]} | {arm} | {c['n_feats']} | {c['fits']} | {c['wall_s']:.0f} | {c['per_fit_s']:.1f} |"
            )
    for s in SERIES:
        ld = results[s]["load"]
        cost = results[s]["cost"]
        extra = sum(cost[a]["per_fit_s"] for a in NWP)
        out.append("")
        out.append(
            f"- {LABEL[s]}: carga média (1, 5, 15 min) no início {', '.join(f'{x:.1f}' for x in ld['start'])} e no fim {', '.join(f'{x:.1f}' for x in ld['end'])}; "
            f"os três modelos por NWP somam {extra:.1f} s por ajuste mensal contra {cost['P']['per_fit_s']:.1f} s do P ({extra / cost['P']['per_fit_s']:.2f}×)."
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
    write_result(
        DOC,
        PREREG_SHA,
        render(results, g, pd.Timestamp.now("UTC-03:00").date().isoformat()),
    )
    logger.info("G91: %s", {s: g[s]["holds"] for s in SERIES})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--stage", choices=("describe",), required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return describe()


if __name__ == "__main__":
    raise SystemExit(main())
