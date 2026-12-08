#!/usr/bin/env python
"""H129: blend of the Chronos-2 C9 and the ne_points A raw quantiles (docs/results/ne_c9_a_blend.md).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_c9_a_blend.py

The pre-registration (commit 4086e32, text only) fixes everything here: the arms A, C9
(H123's caches, nothing recomputed), M_w = w C9 + (1 - w) A per raw quantile and the
placebo Mp_w (C9 of the same hour of D-7), all through H123's production delivery; w
from {0.25, 0.5, 0.75} by the smallest full CRPS on the 2025 issue days (a tie goes to
the smaller w); gate G129 on 2026-01-01..2026-10-11. No network, no Chronos, no refit.
Only the "## Resultado" section of the doc is rewritten.
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import os
from typing import Any

import ne_ifs_ens as ens
import ne_points_linear_qr as h122
import ne_tsfm_chronos2 as h123
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
import strong_baseline as sb
from algo_gate import block_skill_ci, jsonable

from evaluation.probabilistic import crps_dense_per_obs, pit_uniformity, pit_values
from models.d1 import block_bootstrap_skill

ROOT = h123.ROOT
DOC = ROOT / "docs" / "results" / "ne_c9_a_blend.md"
OUT = ROOT / "data" / "processed" / "ne_c9_a_blend.json"
C9_CACHE = h123.OUT_DIR / "C9_8920ba36bed4.parquet"  # H123, generated at 0b6f24b
KEYS = ["issue_date", "hour"]
LEVELS = ["q0.1", "q0.5", "q0.9"]
GRID = (0.25, 0.5, 0.75)
DEV = (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
GATE = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-11"))
PLACEBO_LAG = pd.Timedelta(days=7)
COVERAGE = (0.78, 0.82)
PIT_LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)


def blend(a: pd.DataFrame, c: pd.DataFrame, w: float) -> pd.DataFrame:
    """``w * c + (1 - w) * a`` per raw quantile on ``a``'s rows (same keys, same order),
    sorted across the levels so the quantiles never cross."""
    if not a[KEYS].reset_index(drop=True).equals(c[KEYS].reset_index(drop=True)):
        raise ValueError("the two raw arms are not on the same rows")
    q = w * c[LEVELS].to_numpy(float) + (1.0 - w) * a[LEVELS].to_numpy(float)
    out = a.copy()
    out[LEVELS] = np.sort(q, axis=1)
    return out


def lagged(c: pd.DataFrame, lag: pd.Timedelta = PLACEBO_LAG) -> pd.DataFrame:
    """The placebo's C9: each row gets the raw quantiles of the same hour ``lag`` issue
    days before (NaN where that row does not exist)."""
    past = c[[*KEYS, *LEVELS]].copy()
    past["issue_date"] = past["issue_date"] + lag
    out = c[[col for col in c.columns if col not in LEVELS]].merge(
        past, on=KEYS, how="left"
    )
    return out[c.columns]


def pick_weight(crps_2025: dict[float, float]) -> float:
    """Smallest mean CRPS on 2025, rounded to the 4th decimal; a tie goes to the
    smaller w (the one closer to the served recipe)."""
    return min(sorted(crps_2025), key=lambda w: round(crps_2025[w], 4))


def gate(res: dict[str, Any]) -> dict[str, bool]:
    """G129's five items on the 2026 rows (the pre-registration's text)."""
    g = res["gate"]
    items = {
        "1_crps": g["M_A"]["crps"][1] > 0,
        "2_median": abs(g["below"]["M"][0] - 0.5) < abs(g["below"]["A"][0] - 0.5),
        "3_coverage": COVERAGE[0] <= g["coverage"]["M"][0] <= COVERAGE[1],
        "4_no_month_worse": all(m["crps"][2] >= 0 for m in g["months"].values()),
        "5_placebo": g["M_Mp"]["crps"][1] > 0,
    }
    items["passes"] = all(items.values())
    return items


def _arms_rows(arms: dict[str, pd.DataFrame]) -> tuple[dict, np.ndarray]:
    rows = union.align(arms)
    keys = rows.pop("_keys")
    return rows, keys["day"]


def evaluate(arms: dict[str, pd.DataFrame], ons: Any) -> dict[str, Any]:
    rows, days = _arms_rows(arms)
    y = rows["P"]["y"]
    crps = {k: crps_dense_per_obs(y, v["dense"]) for k, v in rows.items()}
    dd = pd.DatetimeIndex(days)
    dev = (dd >= DEV[0]) & (dd <= DEV[1])
    gt = (dd >= GATE[0]) & (dd <= GATE[1])
    res: dict[str, Any] = {
        "n_hours": int(len(y)),
        "n_days": int(len(np.unique(days))),
        "dev_days": int(len(np.unique(days[dev]))),
        "gate_days": int(len(np.unique(days[gt]))),
        "grid_2025": {str(w): float(crps[f"M{w}"][dev].mean()) for w in GRID},
    }
    w = pick_weight({w: res["grid_2025"][str(w)] for w in GRID})
    res["w"] = w
    m, mp = f"M{w}", f"Mp{w}"

    def summary(sel: np.ndarray) -> dict[str, Any]:
        def skill(x: str, r: str, s: np.ndarray = sel) -> dict:
            return {"crps": list(block_skill_ci(crps[x][s], crps[r][s], days[s]))}

        out: dict[str, Any] = {
            "crps": {k: float(crps[k][sel].mean()) for k in ("A", "C9", m, mp)},
            "below": {
                k: h122.mean_ci(y[sel] <= rows[x]["q50"][sel], days[sel])
                for k, x in (("A", "A"), ("C9", "C9"), ("M", m))
            },
            "coverage": {
                k: h122.mean_ci(
                    (y[sel] >= rows[x]["lo"][sel]) & (y[sel] <= rows[x]["hi"][sel]),
                    days[sel],
                )
                for k, x in (("A", "A"), ("C9", "C9"), ("M", m))
            },
            "M_A": skill(m, "A"),
            "M_Mp": skill(m, mp),
            "M_C9": skill(m, "C9"),
        }
        return out

    res["dev"] = summary(dev)
    res["gate"] = summary(gt)
    months = sorted(set(dd[gt].to_period("M")))
    res["gate"]["months"] = {
        str(p): {
            "crps": list(
                block_skill_ci(
                    crps[m][s := (gt & (dd.to_period("M") == p))],
                    crps["A"][s],
                    days[s],
                )
            )
        }
        for p in months
    }
    res["items"] = gate(res)
    # H134 (ne_c9_a_blend_shadow.md): policy item 6 on the same 2026 rows, M against
    # the two incumbent shadows, full CRPS and RMSE of the q50 (7-day block CI > 0)
    res["item6"] = {
        ref: {
            "crps": list(block_skill_ci(crps[m][gt], crps[ref][gt], days[gt])),
            "rmse": list(
                block_bootstrap_skill(
                    y[gt], rows[m]["q50"][gt], rows[ref]["q50"][gt], days[gt]
                )
            ),
        }
        for ref in ("C9", "A")
    }
    res["item6"]["holds"] = all(
        v[k][1] > 0 for v in res["item6"].values() for k in ("crps", "rmse")
    )
    # descriptive, added after the result (judge r5, residual 2): the formal PIT test of
    # the delivered arms on the 2026 rows and the median calibration month by month
    res["pit_2026"] = (
        {
            k: {
                key: v
                for key, v in pit_uniformity(
                    pit_values(y[gt], rows[x]["dense"][gt]), days[gt], levels=PIT_LEVELS
                ).items()
                if key in ("ks", "ks_p_block", "chi2_p_block")
            }
            for k, x in (("A", "A"), ("C9", "C9"), ("M", m))
        }
        if res["gate_days"] >= 7
        else {}
    )  # the test needs one block of days (the unit tests have 4)
    res["median_by_month"] = {
        str(per): {
            k: float(np.mean(y[s] <= rows[x]["q50"][s]))
            for k, x in (("A", "A"), ("C9", "C9"), ("M", m))
        }
        for per in months
        if (s := (gt & (dd.to_period("M") == per))).any()
    }
    if ons is None:  # the unit tests: no ONS series
        return res
    res["standard"] = h100.standard(
        {**rows, "M": rows[m]},
        days,
        ons,
        methods=["A", "C9", "M"],
        pairs=[("M", "A"), ("M", "prog"), ("A", "prog"), ("C9", "prog")],
    )
    return res


def _pct(x: list[float]) -> str:
    return f"{100 * x[0]:+.2f} % [{100 * x[1]:+.2f}; {100 * x[2]:+.2f}]"


def _ci(x: list[float]) -> str:
    return f"{x[0]:.3f} [{x[1]:.3f}; {x[2]:.3f}]"


def render(res: dict[str, Any], info: dict[str, Any]) -> str:
    w, items, g, d = res["w"], res["items"], res["gate"], res["dev"]
    yes = {True: "vale", False: "não vale"}
    lines = [
        "## Resultado",
        "",
        "Gerado por `scripts/experiments/ne_c9_a_blend.py` no commit "
        f"`{info['git']['head'][:12]}` (árvore suja: {info['git']['dirty']}). "
        f"Horas pontuadas {res['n_hours']} em {res['n_days']} dias "
        f"({res['dev_days']} de 2025, {res['gate_days']} no portão). "
        f"Carga (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        "### O peso (2025)",
        "",
        "| w | CRPS completo de M_w em 2025 (MW) |",
        "|---|---|",
        *[f"| {k} | {v:.1f} |" for k, v in res["grid_2025"].items()],
        "",
        f"**w = {w}**. Em 2025, M contra A: CRPS {_pct(d['M_A']['crps'])}; "
        f"M contra o placebo: {_pct(d['M_Mp']['crps'])}.",
        "",
        "### Portão G129 (2026-01-01..2026-10-11)",
        "",
        "| item | número | vale? |",
        "|---|---|---|",
        f"| 1. CRPS completo, M contra A, IC > 0 | {_pct(g['M_A']['crps'])} "
        f"| {yes[items['1_crps']]} |",
        f"| 2. mediana mais perto de 0,5 que A | M {_ci(g['below']['M'])}; "
        f"A {_ci(g['below']['A'])} | {yes[items['2_median']]} |",
        f"| 3. cobertura de 80 % de M em [0,78; 0,82] | {_ci(g['coverage']['M'])} "
        f"| {yes[items['3_coverage']]} |",
        "| 4. nenhum mês com M contra A inteiro < 0 | "
        + "; ".join(f"{k}: {_pct(v['crps'])}" for k, v in g["months"].items())
        + f" | {yes[items['4_no_month_worse']]} |",
        f"| 5. M contra o placebo (C9 de D−7), IC > 0 | {_pct(g['M_Mp']['crps'])} "
        f"| {yes[items['5_placebo']]} |",
        "",
        f"**G129 {'vale' if items['passes'] else 'não vale'}.**",
        "",
        "### Descritivo (fora do portão)",
        "",
        "| braço | CRPS 2025 (MW) | CRPS 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 |",
        "|---|---|---|---|---|",
        *[
            f"| {k} | {d['crps'][x]:.1f} | {g['crps'][x]:.1f} | "
            f"{_ci(g['below'][k]) if k in g['below'] else '—'} | "
            f"{_ci(g['coverage'][k]) if k in g['coverage'] else '—'} |"
            for k, x in (("A", "A"), ("C9", "C9"), ("M", f"M{w}"), ("Mp", f"Mp{w}"))
        ],
        "",
        f"- M contra C9: 2025 {_pct(d['M_C9']['crps'])}; 2026 {_pct(g['M_C9']['crps'])}.",
        "",
        "### PIT e mediana por mês em 2026 (descritivo, depois do resultado: resíduo 2 da r5)",
        "",
        "| braço | KS do PIT | p (bloco de 7 dias) | p do χ² (bloco) |",
        "|---|---|---|---|",
        *[
            f"| {k} | {v['ks']:.3f} | {v['ks_p_block']:.3f} | {v['chi2_p_block']:.3f} |"
            for k, v in res["pit_2026"].items()
        ],
        "",
        "| mês | P(y ≤ q50) A | C9 | M |",
        "|---|---|---|---|",
        *[
            f"| {mo} | {v['A']:.3f} | {v['C9']:.3f} | {v['M']:.3f} |"
            for mo, v in res["median_by_month"].items()
        ],
        "",
        "### Item 6 da política para a sombra (H134, `ne_c9_a_blend_shadow.md`)",
        "",
        "Nas mesmas linhas de 2026, a combinação contra as duas sombras incumbentes; entra na família só se as quatro contas tiverem IC > 0.",
        "",
        "| contra | CRPS completo | RMSE do q50 |",
        "|---|---|---|",
        *[
            f"| {lab} | {_pct(res['item6'][k]['crps'])} | {_pct(res['item6'][k]['rmse'])} |"
            for k, lab in (("C9", "`ne_chronos_c9` (C9)"), ("A", "`ne_points` (A)"))
        ],
        "",
        f"**Item 6 {'vale' if res['item6']['holds'] else 'não vale'}**: a sombra é "
        f"{'declarada na família de Holm' if res['item6']['holds'] else 'descritiva (`family = false`)'}.",
        f"- Métricas padrão contra o ONS e o resto dos números: `{OUT.name}` "
        "(em `data/processed/`, fora do git).",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    import standard_metrics as sm

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (local caches only)")
    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": h122.git_state(),
    }
    world, winfo = h100.real_world()  # offline: refuses the network
    info.update(winfo)
    frame, feats_a = world.frame_a, world.feats_a
    feats_p = [c for c in feats_a if "_idx_" not in c]
    raw_p, raw_a = pd.read_parquet(ens.CACHE_P), pd.read_parquet(union.POINTS_A)
    for name, raw, feats in (("P", raw_p, feats_p), ("A", raw_a, feats_a)):
        check = h122.check_cache(raw, frame, feats)
        if not check["ok"]:
            raise SystemExit(f"the stored {name} does not match H50's frame: {check}")
    c9 = h122.qr_raw(frame, pd.read_parquet(C9_CACHE))
    a = raw_a[c9.columns.intersection(raw_a.columns)][list(c9.columns)]
    raws = {"P": raw_p, "A": raw_a, "C9": c9}
    c9_past = lagged(c9)
    keep = c9_past[LEVELS].notna().all(axis=1).to_numpy()
    for w in GRID:
        raws[f"M{w}"] = blend(a, c9, w)
        raws[f"Mp{w}"] = blend(a[keep], c9_past[keep], w)
    arms = {
        k: ens.deliver(r.reset_index(drop=True), world.capacity)
        for k, r in raws.items()
    }
    series, cut, _ = sm.ne_ons("eol")
    res = evaluate(arms, (series["prog"], cut))
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    OUT.write_text(
        json.dumps(jsonable({"results": res, "info": info}), indent=1, default=float)
    )
    text = render(res, info)
    sb.write_doc(text, doc=DOC)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
