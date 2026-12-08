#!/usr/bin/env python
"""H135: the C9 + ne_points blend with a C9 weight per month group (docs/results/ne_c9_a_blend_season.md).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_c9_a_blend_season.py

Fixed by the pre-registration (ae148de) and its deviation (508ba58): the arms and the
delivery are H129's; the month groups come from M's 2025 P(y <= q50) by target month
(> 0.55 = high); each group's weight is the one of the single-weight arms M_w (w in
GRID) with the smallest full CRPS on that group's 2025 rows (a tie on the 4th decimal
goes to the w nearest 0.5, then to the smaller); S = those two weights, its own
delivery; gate G135 on 2026 against M (w = 0.5). Offline; nothing is refit.
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import os
from typing import Any

import ne_c9_a_blend as hb
import ne_ifs_ens as ens
import ne_points_linear_qr as h122
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
import strong_baseline as sb
from algo_gate import block_skill_ci, jsonable

from evaluation.probabilistic import crps_dense_per_obs, pit_uniformity, pit_values
from models.d1 import block_bootstrap_skill

ROOT = hb.ROOT
DOC = ROOT / "docs" / "results" / "ne_c9_a_blend_season.md"
OUT = ROOT / "data" / "processed" / "ne_c9_a_blend_season.json"
GRID = (0.25, 0.5, 0.75, 1.0)
HIGH = 0.55  # a month is in the high group when M's 2025 P(y <= q50) exceeds it
M_W = 0.5  # H129's M


def blend_by_row(a: pd.DataFrame, c: pd.DataFrame, w: np.ndarray) -> pd.DataFrame:
    """``w * c + (1 - w) * a`` per row (``w`` one weight per row), sorted per row."""
    if not a[hb.KEYS].reset_index(drop=True).equals(c[hb.KEYS].reset_index(drop=True)):
        raise ValueError("the two raw arms are not on the same rows")
    w = np.asarray(w, float)[:, None]
    q = w * c[hb.LEVELS].to_numpy(float) + (1.0 - w) * a[hb.LEVELS].to_numpy(float)
    out = a.copy()
    out[hb.LEVELS] = np.sort(q, axis=1)
    return out


def month_groups(below_by_month: dict[int, float]) -> tuple[set[int], set[int]]:
    """``(high, rest)`` calendar months by M's 2025 P(y <= q50) (> ``HIGH`` = high)."""
    high = {m for m, v in below_by_month.items() if v > HIGH}
    return high, set(range(1, 13)) - high


def pick_weight(crps: dict[float, float]) -> float:
    """Smallest CRPS on the 4th decimal; a tie goes to the w nearest 0.5, then the
    smaller w."""
    return min(sorted(crps), key=lambda w: (round(crps[w], 4), abs(w - M_W), w))


def gate(g: dict[str, Any]) -> dict[str, bool]:
    """G135's five items on the 2026 rows (the pre-registration's text)."""
    items = {
        "1_crps": g["S_M"]["crps"][1] > 0,
        "2_median": abs(g["below"]["S"][0] - 0.5) < abs(g["below"]["M"][0] - 0.5),
        "3_median_high": abs(g["below_high"]["S"] - 0.5)
        < abs(g["below_high"]["M"] - 0.5),
        "4_coverage": hb.COVERAGE[0] <= g["coverage"]["S"][0] <= hb.COVERAGE[1],
        "5_no_month_worse": all(m["crps"][2] >= 0 for m in g["months"].values()),
    }
    items["passes"] = all(items.values())
    return items


def _months(rows: dict) -> np.ndarray:
    """The target month of each aligned row."""
    return pd.DatetimeIndex(rows["P"]["target_time"]).month.to_numpy()


def evaluate(rows: dict, days: np.ndarray, high: set[int], weights: dict) -> dict:
    """Scores on the aligned rows of every delivered arm (P, A, C9, M, S)."""
    y = rows["P"]["y"]
    crps = {k: crps_dense_per_obs(y, rows[k]["dense"]) for k in ("A", "C9", "M", "S")}
    dd = pd.DatetimeIndex(days)
    gt = (dd >= hb.GATE[0]) & (dd <= hb.GATE[1])
    in_high = np.isin(_months(rows), sorted(high))
    g: dict[str, Any] = {
        "days": int(len(np.unique(days[gt]))),
        "crps": {k: float(v[gt].mean()) for k, v in crps.items()},
        "S_M": {"crps": list(block_skill_ci(crps["S"][gt], crps["M"][gt], days[gt]))},
        "below": {
            k: h122.mean_ci(y[gt] <= rows[k]["q50"][gt], days[gt])
            for k in ("A", "M", "S")
        },
        "below_high": {
            k: float(np.mean(y[gt & in_high] <= rows[k]["q50"][gt & in_high]))
            for k in ("A", "M", "S")
        },
        "coverage": {
            k: h122.mean_ci(
                (y[gt] >= rows[k]["lo"][gt]) & (y[gt] <= rows[k]["hi"][gt]), days[gt]
            )
            for k in ("M", "S")
        },
    }
    months = sorted(set(dd[gt].to_period("M")))
    g["months"] = {
        str(p): {
            "crps": list(
                block_skill_ci(
                    crps["S"][s := (gt & (dd.to_period("M") == p))],
                    crps["M"][s],
                    days[s],
                )
            )
        }
        for p in months
    }
    g["descriptive"] = {
        ref: {
            "crps": list(block_skill_ci(crps["S"][gt], crps[ref][gt], days[gt])),
            "rmse": list(
                block_bootstrap_skill(
                    y[gt], rows["S"]["q50"][gt], rows[ref]["q50"][gt], days[gt]
                )
            ),
        }
        for ref in ("A", "C9")
    }
    if g["days"] >= 7:  # the formal PIT test needs one block of days
        g["pit"] = {
            k: {
                key: v
                for key, v in pit_uniformity(
                    pit_values(y[gt], rows[k]["dense"][gt]),
                    days[gt],
                    levels=hb.PIT_LEVELS,
                ).items()
                if key in ("ks", "ks_p_block", "chi2_p_block")
            }
            for k in ("A", "M", "S")
        }
    g["median_by_month"] = {
        str(p): {k: float(np.mean(y[s] <= rows[k]["q50"][s])) for k in ("A", "M", "S")}
        for p in months
        if (s := (gt & (dd.to_period("M") == p))).any()
    }
    return {"high": sorted(high), "weights": weights, "gate": g, "items": gate(g)}


def _pct(x: list[float]) -> str:
    return f"{100 * x[0]:+.2f} % [{100 * x[1]:+.2f}; {100 * x[2]:+.2f}]"


def render(res: dict, info: dict) -> str:
    g, it = res["gate"], res["items"]
    yes = {True: "vale", False: "não vale"}
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_c9_a_blend_season.py` no commit `{info['git']['head'][:12]}` (árvore suja: {info['git']['dirty']}). "
        f"Carga (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        "### Grupos e pesos (2025)",
        "",
        "| mês | P(y ≤ q50) de M em 2025 |",
        "|---|---|",
        *[f"| {m} | {v:.3f} |" for m, v in sorted(info["below_2025"].items())],
        "",
        f"G_alto = {res['high'] or '∅'}.",
    ]
    if res.get("void"):
        lines += [
            "",
            f"**Sem estrutura sazonal em 2025 ({res['void']}): o portão não roda.**",
        ]
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "| grupo | CRPS de M_w em 2025 por w | w escolhido |",
        "|---|---|---|",
        *[
            f"| {grp} | "
            + "; ".join(f"{w}: {c:.1f}" for w, c in info["grid_2025"][grp].items())
            + f" | {res['weights'][grp]} |"
            for grp in ("alto", "resto")
        ],
        "",
        f"### Portão G135 (2026-01-01..2026-10-11, {g['days']} dias)",
        "",
        "| item | número | vale? |",
        "|---|---|---|",
        f"| 1. CRPS completo, S contra M, IC > 0 | {_pct(g['S_M']['crps'])} | {yes[it['1_crps']]} |",
        f"| 2. mediana mais perto de 0,5 que M | S {g['below']['S'][0]:.3f}; M {g['below']['M'][0]:.3f} | {yes[it['2_median']]} |",
        f"| 3. idem nos meses de G_alto | S {g['below_high']['S']:.3f}; M {g['below_high']['M']:.3f} | {yes[it['3_median_high']]} |",
        f"| 4. cobertura de 80 % de S em [0,78; 0,82] | {g['coverage']['S'][0]:.3f} | {yes[it['4_coverage']]} |",
        "| 5. nenhum mês com S contra M inteiro < 0 | "
        + "; ".join(f"{k}: {_pct(v['crps'])}" for k, v in g["months"].items())
        + f" | {yes[it['5_no_month_worse']]} |",
        "",
        f"**G135 {'vale' if it['passes'] else 'não vale'}.**",
        "",
        "### Descritivo (fora do portão)",
        "",
        "| contra | CRPS completo | RMSE do q50 |",
        "|---|---|---|",
        *[
            f"| {ref} | {_pct(v['crps'])} | {_pct(v['rmse'])} |"
            for ref, v in g["descriptive"].items()
        ],
        "",
        "| braço | CRPS 2026 (MW) | P(y ≤ q50) 2026 | KS do PIT | p (bloco) |",
        "|---|---|---|---|---|",
        *[
            f"| {k} | {g['crps'][k]:.1f} | {g['below'][k][0]:.3f} | "
            + (
                f"{g['pit'][k]['ks']:.3f} | {g['pit'][k]['ks_p_block']:.3f} |"
                if "pit" in g
                else "— | — |"
            )
            for k in ("A", "M", "S")
        ],
        "",
        "| mês | P(y ≤ q50) A | M | S |",
        "|---|---|---|---|",
        *[
            f"| {mo} | {v['A']:.3f} | {v['M']:.3f} | {v['S']:.3f} |"
            for mo, v in g["median_by_month"].items()
        ],
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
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
    c9 = h122.qr_raw(frame, pd.read_parquet(hb.C9_CACHE))
    a = raw_a[list(c9.columns)]
    month = pd.DatetimeIndex(a["target_time"]).month.to_numpy()

    def deliver(raw: pd.DataFrame) -> pd.DataFrame:
        return ens.deliver(raw.reset_index(drop=True), world.capacity)

    raws = {"P": raw_p, "A": raw_a, "C9": c9}
    raws.update({f"M{w}": blend_by_row(a, c9, np.full(len(a), w)) for w in GRID})
    arms = {k: deliver(r) for k, r in raws.items()}
    rows = union.align(arms)
    keys = rows.pop("_keys")
    days = keys["day"]
    dd = pd.DatetimeIndex(days)
    dev = (dd >= hb.DEV[0]) & (dd <= hb.DEV[1])
    y = rows["P"]["y"]
    tm = _months(rows)
    m = rows[f"M{M_W}"]
    info["below_2025"] = {
        int(k): float(np.mean(y[dev & (tm == k)] <= m["q50"][dev & (tm == k)]))
        for k in range(1, 13)
        if (dev & (tm == k)).any()
    }
    high, rest = month_groups(info["below_2025"])
    res: dict[str, Any] = {"high": sorted(high)}
    if not high or not rest:
        res["void"] = "G_alto vazio" if not high else "G_alto com os 12 meses"
    else:
        crps = {w: crps_dense_per_obs(y, rows[f"M{w}"]["dense"]) for w in GRID}
        info["grid_2025"] = {}
        weights = {}
        for grp, months_g in (("alto", high), ("resto", rest)):
            sel = dev & np.isin(tm, sorted(months_g))
            info["grid_2025"][grp] = {w: float(crps[w][sel].mean()) for w in GRID}
            weights[grp] = pick_weight(info["grid_2025"][grp])
        w_row = np.where(
            np.isin(month, sorted(high)), weights["alto"], weights["resto"]
        )
        arms["S"] = deliver(blend_by_row(a, c9, w_row))
        arms["M"] = arms[f"M{M_W}"]
        rows = union.align({k: arms[k] for k in ("P", "A", "C9", "M", "S")})
        days = rows.pop("_keys")["day"]
        res = evaluate(rows, days, high, weights)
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
