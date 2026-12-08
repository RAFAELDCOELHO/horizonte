#!/usr/bin/env python
"""H136: H60/H124's per-cell correction on the raw quantiles of H129's blend M (Mh),
for M's seasonal median bias (docs/results/ne_m_season_bias.md).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_m_season_bias.py --stage train|gate

Fixed by the pre-registration (abf22d2, text only): M = 0.5 C9 + 0.5 A (H129), Mh =
``shadow.hl_bias_correct`` on M's raw quantiles with H60's rules (cuts = M's 2025
terciles, beta on the 2025 RMSE), the placebo Mhp (the error 28 days older) and Ah
(H124's frozen correction on A, descriptive), all through H129's delivery; gate G136
on 2026. ``--stage train`` prints the 2025 choices only; ``--stage gate`` needs them
frozen in ``FROZEN``. Offline, no refit, no Chronos.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import os
from typing import Any

import ne_bias_hl as hl
import ne_c9_a_blend as hb
import ne_ifs_ens as ens
import ne_points_bias as h124
import ne_points_linear_qr as h122
import ne_wind_union as union
import numpy as np
import pandas as pd
from algo_gate import block_skill_ci, jsonable, prereg_sha, write_result

from evaluation.probabilistic import crps_dense_per_obs, pit_uniformity, pit_values
from models.d1 import block_bootstrap_skill

ROOT = hb.ROOT
DOC = ROOT / "docs" / "results" / "ne_m_season_bias.md"
OUT = ROOT / "data" / "processed" / "ne_m_season_bias.json"
PREREG_SHA = "73e06c2c"  # algo_gate.prereg_sha of abf22d2
M_W = 0.5  # H129
LAG = 28  # the placebo's shift, days
AH = {"cuts": (10409.0, 15316.0), "beta": 0.75}  # H124's frozen choices for Ah
COVERAGE = hb.COVERAGE  # (0.78, 0.82)
# 2025 choices (cuts, beta) from --stage train, frozen before any 2026 number
FROZEN: dict[str, Any] | None = {  # --stage train, 2026-11-06 ~16:00 BRT, at 2220308
    "cuts": (10015.0, 14959.0),
    "n": 8760,
    "raw_rmse": 1665.1713142448732,
    "rmse": {
        "0.25": 1649.0791659529589,
        "0.5": 1642.0643637006851,
        "0.75": 1644.2430911063261,
        "1.0": 1655.579052756333,
    },
    "beta": 0.5,
}
ARMS = ("A", "C9", "M", "Mh", "Mhp", "Ah")


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def circular_draws(
    n_days: int, *, block: int = 7, n_boot: int = 1000, seed: int = 0
) -> np.ndarray:
    """Day indices of ``n_boot`` circular moving-block resamples: blocks of ``block``
    consecutive days that wrap around the end, so every day is drawn equally often."""
    width = max(1, min(block, n_days))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // width)
    starts = rng.integers(0, n_days, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(width)) % n_days
    return idx.reshape(n_boot, -1)[:, :n_days]


def circular_skill_ci(a: np.ndarray, ref: np.ndarray, days: np.ndarray) -> list[float]:
    """``1 - sum(a) / sum(ref)`` with a 95 % circular 7-day block CI (per-day sums)."""
    unique, inverse = np.unique(np.asarray(days), return_inverse=True)
    da, dr = (
        np.bincount(inverse, np.asarray(a, float)),
        np.bincount(inverse, np.asarray(ref, float)),
    )
    d = circular_draws(len(unique))
    skills = 1.0 - da[d].sum(axis=1) / dr[d].sum(axis=1)
    lo, hi = np.percentile(skills, [2.5, 97.5])
    return [float(1.0 - da.sum() / dr.sum()), float(lo), float(hi)]


def monthly_mad(below_by_month: dict[str, float]) -> float:
    """Mean over months (each weighs the same) of |P(y <= q50) - 0.5|."""
    return float(np.mean([abs(v - 0.5) for v in below_by_month.values()]))


def gate(g: dict[str, Any]) -> dict[str, Any]:
    """G136's six items on the 2026 rows (the pre-registration's text)."""
    items = {
        "1_crps": g["vs"]["Mh_M"]["crps"][1] > 0,
        "2_median": abs(g["below"]["Mh"][0] - 0.5) < abs(g["below"]["M"][0] - 0.5),
        "3_median_by_month": g["mad"]["Mh"] < g["mad"]["M"],
        "4_coverage": COVERAGE[0] <= g["coverage"]["Mh"][0] <= COVERAGE[1],
        "5_no_month_worse": all(m["crps"][2] >= 0 for m in g["months"].values()),
        "6_placebo": g["vs"]["Mh_Mhp"]["crps"][1] > 0,
    }
    failed = [k for k, ok in items.items() if not ok]
    return {
        "items": items,
        "passes": not failed,
        "first_failed": failed[0] if failed else None,
    }


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def load() -> dict[str, Any]:
    import ne_wind_points_plan as h100

    from evaluation.prospective import reference_capacity

    world, winfo = h100.real_world()  # offline: refuses the network
    frame, feats_a = world.frame_a, world.feats_a
    feats_p = [c for c in feats_a if "_idx_" not in c]
    raw_p, raw_a = pd.read_parquet(ens.CACHE_P), pd.read_parquet(union.POINTS_A)
    checks = {
        "P": h122.check_cache(raw_p, frame, feats_p),
        "A": h122.check_cache(raw_a, frame, feats_a),
    }
    if not all(c["ok"] for c in checks.values()):
        raise SystemExit(f"the stored P / A do not match H50's frame: {checks}")
    c9 = h122.qr_raw(frame, pd.read_parquet(hb.C9_CACHE))
    a = raw_a[list(c9.columns)].reset_index(drop=True)
    return {
        "world": world, "winfo": winfo, "checks": checks, "P": raw_p, "A": a, "C9": c9,
        "M": hb.blend(a, c9, M_W), "cap": float(reference_capacity()["eol"]),
        "sha": {"A": h124.sha256(union.POINTS_A), "C9": h124.sha256(hb.C9_CACHE), "P": h124.sha256(ens.CACHE_P)},
    }  # fmt: skip


def raw_arms(d: dict[str, Any], choice: dict[str, Any]) -> dict[str, pd.DataFrame]:
    import shadow

    m, a, cap = d["M"], d["A"], d["cap"]
    kw = {"cuts": tuple(choice["cuts"]), "beta": choice["beta"]}
    out = {
        "P": d["P"], "A": a, "C9": d["C9"], "M": m,
        "Mh": shadow.hl_bias_correct(m, cap, **kw).loc[m.index],
        "Mhp": h124.placebo_correct(m, cap, lag=LAG, **kw),
        "Ah": shadow.hl_bias_correct(a, cap, **AH).loc[a.index],
    }  # fmt: skip
    for k in ARMS:
        assert (
            out[k][hb.KEYS]
            .reset_index(drop=True)
            .equals(m[hb.KEYS].reset_index(drop=True))
        ), k
    return out


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def summary(
    rows: dict, crps: dict, days: np.ndarray, sel: np.ndarray
) -> dict[str, Any]:
    y = rows["P"]["y"]

    def vs(x: str, r: str) -> dict[str, list[float]]:
        return {
            "crps": list(block_skill_ci(crps[x][sel], crps[r][sel], days[sel])),
            "rmse": list(
                block_bootstrap_skill(
                    y[sel], rows[x]["q50"][sel], rows[r]["q50"][sel], days[sel]
                )
            ),
        }

    return {
        "days": int(len(np.unique(days[sel]))),
        "hours": int(sel.sum()),
        "crps": {k: float(crps[k][sel].mean()) for k in ARMS},
        "rmse": {
            k: float(np.sqrt(np.mean((y[sel] - rows[k]["q50"][sel]) ** 2)))
            for k in ARMS
        },
        "below": {
            k: h122.mean_ci(y[sel] <= rows[k]["q50"][sel], days[sel]) for k in ARMS
        },
        "coverage": {
            k: h122.mean_ci(
                (y[sel] >= rows[k]["lo"][sel]) & (y[sel] <= rows[k]["hi"][sel]),
                days[sel],
            )
            for k in ARMS
        },
        "vs": {f"Mh_{r}": vs("Mh", r) for r in ("M", "Mhp", "A", "C9", "Ah")},
    }


def evaluate(rows: dict, days: np.ndarray) -> dict[str, Any]:
    y = rows["P"]["y"]
    crps = {k: crps_dense_per_obs(y, rows[k]["dense"]) for k in ARMS}
    dd = pd.DatetimeIndex(days)
    dev = np.asarray((dd >= hb.DEV[0]) & (dd <= hb.DEV[1]))
    gt = np.asarray((dd >= hb.GATE[0]) & (dd <= hb.GATE[1]))
    target_month = (
        pd.DatetimeIndex(rows["P"]["target_time"]).tz_localize(None).to_period("M")
    )
    res: dict[str, Any] = {"n_hours": int(len(y)), "n_days": int(len(np.unique(days)))}
    res["dev"] = summary(rows, crps, days, dev)
    g = summary(rows, crps, days, gt)
    months = sorted(set(target_month[gt]))
    g["months"] = {}
    for p in months:
        s = gt & np.asarray(target_month == p)
        g["months"][str(p)] = {
            "hours": int(s.sum()),
            "crps": circular_skill_ci(crps["Mh"][s], crps["M"][s], days[s]),
            "below": {
                k: float(np.mean(y[s] <= rows[k]["q50"][s]))
                for k in ("A", "M", "Mh", "Mhp")
            },
            "bias": {k: float(np.mean(rows[k]["q50"][s] - y[s])) for k in ("M", "Mh")},
        }
    g["mad"] = {
        k: monthly_mad({p: v["below"][k] for p, v in g["months"].items()})
        for k in ("A", "M", "Mh", "Mhp")
    }
    if (
        g["days"] >= 7
    ):  # the formal PIT test needs one block of days (unit tests have fewer)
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
            for k in ("A", "M", "Mh", "Mhp")
        }
    res["gate"] = g
    res["verdict"] = gate(g)
    return res


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

ITEM_TEXT = {
    "1_crps": "1. CRPS completo, Mh contra M, IC > 0",
    "2_median": "2. mediana mais perto de 0,5 que M, no total",
    "3_median_by_month": "3. média mês a mês de |P(y ≤ q50) − 0,5| menor que a de M (mês-alvo)",
    "4_coverage": "4. cobertura de 80 % de Mh em [0,78; 0,82]",
    "5_no_month_worse": "5. nenhum mês-alvo com Mh contra M inteiro < 0 (bloco circular)",
    "6_placebo": "6. Mh contra o placebo Mhp, IC > 0",
}
LABEL = {
    "A": "A, `ne_points`", "C9": "C9, Chronos-2", "M": "M, H129 (0,5 · C9 + 0,5 · A)",
    "Mh": "Mh, correção por célula sobre M", "Mhp": "Mhp, placebo (erro de 28 dias antes)",
    "Ah": "Ah, a correção da H124 sobre A",
}  # fmt: skip


def _pct(x: list[float]) -> str:
    return f"{100 * x[0]:+.2f} % [{100 * x[1]:+.2f}; {100 * x[2]:+.2f}]"


def _ci(x: list[float]) -> str:
    return f"{x[0]:.3f} [{x[1]:.3f}; {x[2]:.3f}]"


def render(res: dict[str, Any], info: dict[str, Any]) -> str:
    g, dev, v = res["gate"], res["dev"], res["verdict"]
    ch = info["choice"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_m_season_bias.py --stage gate` no commit `{info['git']['head'][:12]}` "
        f"(árvore suja: {info['git']['dirty']}; worktree `{info['cwd']}`). Pré-registro sha256 `{info['prereg_sha']}`. "
        f"Caches sha256: A `{info['sha']['A'][:16]}…`, C9 `{info['sha']['C9'][:16]}…`, P `{info['sha']['P'][:16]}…`. "
        f"Horas pontuadas {res['n_hours']} em {res['n_days']} dias ({dev['days']} de 2025, {g['days']} no portão). "
        f"Carga (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        "### Escolhas de 2025 (`--stage train`, congeladas antes de qualquer número de 2026)",
        "",
        f"Cortes {ch['cuts'][0]:.0f} e {ch['cuts'][1]:.0f} MW (terços do q0.5 cru de M em 2025, {ch['n']} horas). "
        "RMSE do q50 de M corrigido em 2025 por β: "
        + "; ".join(f"{float(b):g}: {r:.1f}" for b, r in ch["rmse"].items())
        + f" (cru {ch['raw_rmse']:.1f}). **β = {ch['beta']:g}**.",
        "",
        "### Portão G136 (2026-01-01..2026-10-11)",
        "",
        "| item | número | vale? |",
        "|---|---|---|",
        f"| {ITEM_TEXT['1_crps']} | {_pct(g['vs']['Mh_M']['crps'])} | {'vale' if v['items']['1_crps'] else 'não vale'} |",
        f"| {ITEM_TEXT['2_median']} | Mh {_ci(g['below']['Mh'])}; M {_ci(g['below']['M'])} | {'vale' if v['items']['2_median'] else 'não vale'} |",
        f"| {ITEM_TEXT['3_median_by_month']} | Mh {g['mad']['Mh']:.3f}; M {g['mad']['M']:.3f} | {'vale' if v['items']['3_median_by_month'] else 'não vale'} |",
        f"| {ITEM_TEXT['4_coverage']} | {_ci(g['coverage']['Mh'])} | {'vale' if v['items']['4_coverage'] else 'não vale'} |",
        f"| {ITEM_TEXT['5_no_month_worse']} | "
        + "; ".join(f"{p}: {_pct(m['crps'])}" for p, m in g["months"].items())
        + f" | {'vale' if v['items']['5_no_month_worse'] else 'não vale'} |",
        f"| {ITEM_TEXT['6_placebo']} | {_pct(g['vs']['Mh_Mhp']['crps'])} | {'vale' if v['items']['6_placebo'] else 'não vale'} |",
        "",
        "**G136 vale.**"
        if v["passes"]
        else f"**G136 não vale** (primeiro item que falhou: {ITEM_TEXT[v['first_failed']]}).",
        "",
        "### Braços (descritivo)",
        "",
        "| braço | CRPS 2025 (MW) | CRPS 2026 (MW) | RMSE q50 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 |",
        "|---|---|---|---|---|---|",
        *[
            f"| {LABEL[k]} | {dev['crps'][k]:.1f} | {g['crps'][k]:.1f} | {g['rmse'][k]:.1f} | {_ci(g['below'][k])} | {_ci(g['coverage'][k])} |"
            for k in ARMS
        ],
        "",
        "| Mh contra | CRPS 2026 | RMSE q50 2026 | CRPS 2025 |",
        "|---|---|---|---|",
        *[
            f"| {r} | {_pct(g['vs'][f'Mh_{r}']['crps'])} | {_pct(g['vs'][f'Mh_{r}']['rmse'])} | {_pct(dev['vs'][f'Mh_{r}']['crps'])} |"
            for r in ("M", "Mhp", "A", "C9", "Ah")
        ],
        "",
        "### Mediana e viés por mês-alvo (2026)",
        "",
        "| mês | horas | P(y ≤ q50) A | M | Mh | Mhp | viés q50 − y M (MW) | Mh (MW) |",
        "|---|---|---|---|---|---|---|---|",
        *[
            f"| {p} | {m['hours']} | {m['below']['A']:.3f} | {m['below']['M']:.3f} | {m['below']['Mh']:.3f} | {m['below']['Mhp']:.3f} | "
            f"{m['bias']['M']:+.0f} | {m['bias']['Mh']:+.0f} |"
            for p, m in g["months"].items()
        ],
        f"| média de \\|P − 0,5\\| | | {g['mad']['A']:.3f} | {g['mad']['M']:.3f} | {g['mad']['Mh']:.3f} | {g['mad']['Mhp']:.3f} | | |",
        "",
    ]
    if "pit" in g:
        lines += [
            "### PIT entregue em 2026 (descritivo)",
            "",
            "| braço | KS | p (bloco) | p do χ² (bloco) |",
            "|---|---|---|---|",
            *[
                f"| {k} | {p['ks']:.3f} | {p['ks_p_block']:.3f} | {p['chi2_p_block']:.3f} |"
                for k, p in g["pit"].items()
            ],
            "",
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--stage", choices=("train", "gate"), required=True)
    args = ap.parse_args(argv)
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (local caches only)")
    sha = prereg_sha(DOC.read_text())
    if not sha.startswith(PREREG_SHA):
        raise SystemExit(f"the pre-registration changed: {sha[:12]}")
    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": h122.git_state(), "prereg_sha": sha, "cwd": ROOT.name,  # the folder name only: the scratchpad path has hex ids
    }  # fmt: skip
    d = load()
    info["sha"] = d["sha"]
    if args.stage == "train":
        choice = hl.train(d["M"], d["cap"])  # 2025 issue days only
        print(json.dumps(jsonable(choice), indent=1, default=float))
        return 0
    if FROZEN is None:
        raise SystemExit("freeze the --stage train choices in FROZEN first")
    info["choice"] = FROZEN
    arms = {
        k: ens.deliver(r.reset_index(drop=True), d["world"].capacity)
        for k, r in raw_arms(d, FROZEN).items()
    }
    rows, days = hb._arms_rows(arms)  # noqa: SLF001
    res = evaluate(rows, days)
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    OUT.write_text(
        json.dumps(jsonable({"results": res, "info": info}), indent=1, default=float)
    )
    text = render(res, info)
    write_result(DOC, PREREG_SHA, text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
