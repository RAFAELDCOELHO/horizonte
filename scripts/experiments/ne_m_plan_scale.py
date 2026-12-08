#!/usr/bin/env python
"""H145: H129's blend M scaled by the ONS planned cut of D on the NE wind
(docs/results/ne_m_plan_scale.md).

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_m_plan_scale.py

Fixed by the pre-registration (a375aed, text only): M's raw quantiles times
f_D = 1 - gamma_D * p_D, p_D = ``plan_ser_dia`` of D (known at D 13:00), gamma_D by
least squares without intercept (u = q50 - y on x = p * q50) over issue days
D-2..D-61, clipped to [0, 1] (fewer than 30 days -> 0); the placebos use a shuffled
plan (seed 0) and the plan of 28 days before, in the fit and in the factor; all through
H129's delivery; gate G145 on 2026. Offline, no refit.
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import os
from typing import Any

import ne_c9_a_blend as hb
import ne_ifs_ens as ens
import ne_points_linear_qr as h122
import numpy as np
import pandas as pd
from algo_gate import block_skill_ci, jsonable, prereg_sha, write_result
from ne_m_season_bias import circular_skill_ci

from evaluation.probabilistic import crps_dense_per_obs, pit_uniformity, pit_values
from models.d1 import block_bootstrap_skill

ROOT = hb.ROOT
DOC = ROOT / "docs" / "results" / "ne_m_plan_scale.md"
OUT = ROOT / "data" / "processed" / "ne_m_plan_scale.json"
PREREG_SHA = "0a716bbd"  # algo_gate.prereg_sha of a375aed
K = 60  # window D-2..D-61 (H60/H124/H136)
MIN_DAYS = 30
LAG = 28  # placebo 2
SEED = 0  # placebo 1
COVERAGE = hb.COVERAGE  # (0.78, 0.82)
H129_CRPS_2026 = {"A": 942.8, "M": 843.2}
H129_TOL = 0.05
TAU_H140 = 0.047974  # H140's published tau; the run recomputes it (tau_2025) and checks
CUT_FRAC = 0.01  # realized cut > 1 % of capacity (standard_metrics.cut_state)
ARMS = ("A", "C9", "M", "R", "Rs", "Rl")
PLAN_SPAN = (pd.Timestamp("2024-10-01"), pd.Timestamp("2026-10-11"))
PLAN_ARMS = ("R", "Rs", "Rl")

# --------------------------------------------------------------------------- #
# The method (tested by hand in tests/experiments/test_ne_m_plan_scale.py)
# --------------------------------------------------------------------------- #


def shuffled(p: pd.Series, seed: int = SEED) -> pd.Series:
    """Placebo 1: one permutation of the values over the days that have a plan."""
    has = p.dropna()
    out = p.copy()
    out[has.index] = has.to_numpy()[np.random.default_rng(seed).permutation(len(has))]
    return out


def lagged(p: pd.Series, lag: int = LAG) -> pd.Series:
    """Placebo 2: the value of ``lag`` calendar days before (NaN if that day is absent)."""
    idx = pd.DatetimeIndex(p.index)
    return pd.Series(p.reindex(idx - pd.Timedelta(days=lag)).to_numpy(), index=p.index)


def gammas(
    m: pd.DataFrame, p: pd.Series, *, k: int = K, min_days: int = MIN_DAYS
) -> pd.Series:
    """gamma_D per calendar issue day: sum(x u) / sum(x^2) over the rows of issue days
    D-2..D-k-1 with ``u = q0.5 - y`` and ``x = p_d * q0.5`` both finite; 0 with fewer
    than ``min_days`` such days or sum(x^2) = 0; clipped to [0, 1]."""
    issue = pd.DatetimeIndex(m["issue_date"])
    q50 = m["q0.5"].to_numpy(float)
    x = p.reindex(issue).to_numpy(float) * q50
    u = q50 - m["y"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(u)
    cal = pd.date_range(issue.min(), issue.max(), freq="D")
    per_day = (
        pd.DataFrame({"d": issue[ok], "xu": (x * u)[ok], "xx": (x * x)[ok]})
        .groupby("d")
        .sum()
        .reindex(cal, fill_value=0.0)
    )
    have = pd.Series(cal.isin(issue[ok]).astype(float), index=cal)

    def window(s: pd.Series) -> np.ndarray:  # the sum over D-k-1 .. D-2
        return s.rolling(k, min_periods=1).sum().shift(2).fillna(0.0).to_numpy()

    sxu, sxx, n = window(per_day["xu"]), window(per_day["xx"]), window(have)
    use = (n >= min_days) & (sxx > 0)
    g = np.where(use, sxu / np.where(sxx > 0, sxx, 1.0), 0.0)
    return pd.Series(np.clip(g, 0.0, 1.0), index=cal)


def scale(m: pd.DataFrame, p: pd.Series, gamma: pd.Series, cap: float) -> pd.DataFrame:
    """M's raw quantiles times ``1 - gamma_D * p_D`` (1 without a plan), clipped to
    [0, cap] and sorted across the levels."""
    issue = pd.DatetimeIndex(m["issue_date"])
    pr = p.reindex(issue).to_numpy(float)
    g = gamma.reindex(issue).fillna(0.0).to_numpy(float)
    f = np.where(np.isfinite(pr), 1.0 - g * pr, 1.0)
    out = m.copy()
    q = np.clip(f[:, None] * m[hb.LEVELS].to_numpy(float), 0.0, cap)
    out[hb.LEVELS] = np.sort(q, axis=1)
    return out


def arm(m: pd.DataFrame, p: pd.Series, cap: float) -> tuple[pd.DataFrame, pd.Series]:
    """One plan arm: the same signal in the fit and in the factor."""
    g = gammas(m, p)
    return scale(m, p, g, cap), g


def gate(res: dict[str, Any]) -> dict[str, Any]:
    """G145's six items (the pre-registration's text), the label and the first failure."""
    g = res["gate"]
    items = {
        "1_crps_R_vs_M": g["vs"]["R_M"]["crps"][1] > 0,
        "2_R_vs_shuffled": g["vs"]["R_Rs"]["crps"][1] > 0,
        "3_R_vs_lag28": g["vs"]["R_Rl"]["crps"][1] > 0,
        "4_no_target_month_worse": all(v["R_M"][2] >= 0 for v in g["months"].values()),
        "5_coverage": COVERAGE[0] <= g["coverage"]["R"][0] <= COVERAGE[1],
        "6_integrity": all(res["integrity"].values()),
    }
    failed = [k for k, ok in items.items() if not ok]
    if not failed:
        label = "candidata a sombra"
    elif g["vs"]["R_M"]["crps"][2] < 0:
        label = "rejeitada"
    else:
        label = "inconclusiva"
    return {
        "items": {k: bool(v) for k, v in items.items()},
        "label": label,
        "first_failed": failed[0] if failed else None,
    }


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _ks(pit: np.ndarray) -> float:
    from scipy import stats

    v = pit[np.isfinite(pit)]
    return float(stats.kstest(v, "uniform").statistic) if len(v) else float("nan")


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
        "vs": {f"R_{r}": vs("R", r) for r in ("M", "Rs", "Rl", "A")},
    }


def evaluate(
    rows: dict,
    days: np.ndarray,
    plan_day: pd.Series,
    cut: np.ndarray | None,
    tau: float = TAU_H140,
) -> dict[str, Any]:
    """``plan_day``: p per issue day (the real plan, for H140's regime); ``cut``: the
    realized cut state per row ("com", "sem", "desconhecido") or None."""
    y = rows["P"]["y"]
    crps = {k: crps_dense_per_obs(y, rows[k]["dense"]) for k in ARMS}
    dd = pd.DatetimeIndex(days)
    dev = np.asarray((dd >= hb.DEV[0]) & (dd <= hb.DEV[1]))
    gt = np.asarray((dd >= hb.GATE[0]) & (dd <= hb.GATE[1]))
    tt = pd.DatetimeIndex(rows["P"]["target_time"])
    month = (tt.tz_localize(None) if tt.tz is not None else tt).to_period("M")
    pit = {k: pit_values(y, rows[k]["dense"]) for k in ("A", "M", *PLAN_ARMS)}
    res: dict[str, Any] = {"n_hours": int(len(y)), "n_days": int(len(np.unique(days)))}
    res["dev"] = summary(rows, crps, days, dev)
    g = summary(rows, crps, days, gt)
    g["months"] = {}
    for per in sorted(set(month[gt])):
        s = gt & np.asarray(month == per)
        g["months"][str(per)] = {
            "hours": int(s.sum()),
            "R_M": circular_skill_ci(crps["R"][s], crps["M"][s], days[s]),
            "crps": {k: float(crps[k][s].mean()) for k in ("M", *PLAN_ARMS)},
            "rmse": {
                k: float(np.sqrt(np.mean((y[s] - rows[k]["q50"][s]) ** 2)))
                for k in ("M", *PLAN_ARMS)
            },
            "below": {
                k: float(np.mean(y[s] <= rows[k]["q50"][s])) for k in ("M", *PLAN_ARMS)
            },
            "ks": {k: _ks(pit[k][s]) for k in ("M", *PLAN_ARMS)},
        }
    if g["days"] >= 7:  # the formal PIT test needs one block of days (tests have fewer)
        g["pit"] = {
            k: {
                key: v
                for key, v in pit_uniformity(
                    pit[k][gt], days[gt], levels=hb.PIT_LEVELS
                ).items()
                if key in ("ks", "ks_p_block", "chi2_p_block")
            }
            for k in ("A", "M", *PLAN_ARMS)
        }
    p_row = dd.map(plan_day).to_numpy(float)
    reg = np.where(np.isnan(p_row), "sem plano", np.where(p_row > tau, "alto", "baixo"))
    g["tau"] = tau
    g["by_regime"] = {
        r: {
            "days": int(len(np.unique(days[s]))),
            "R_M": list(block_skill_ci(crps["R"][s], crps["M"][s], days[s])),
            "crps": {k: float(crps[k][s].mean()) for k in ("M", *PLAN_ARMS)},
            "below": {
                k: float(np.mean(y[s] <= rows[k]["q50"][s])) for k in ("M", *PLAN_ARMS)
            },
        }
        for r in ("alto", "baixo")
        if (s := gt & (reg == r)).any()
    }
    if cut is not None:
        g["by_realized_cut"] = {
            c: list(block_skill_ci(crps["R"][s], crps["M"][s], days[s]))
            for c in ("com", "sem")
            if (s := gt & (cut == c)).any()
        }
    res["gate"] = g
    return res


def gamma_summary(gam: dict[str, pd.Series]) -> dict[str, Any]:
    """Per plan arm and period: quantiles of gamma_D, the share at 0 and at 1, and the
    median per issue month."""
    out: dict[str, Any] = {}
    for name, g in gam.items():
        idx = pd.DatetimeIndex(g.index)
        out[name] = {}
        for per, (a, b) in (("2025", hb.DEV), ("2026", hb.GATE)):
            s = g[(idx >= a) & (idx <= b)]
            out[name][per] = {
                "q": {
                    str(q): float(s.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
                },
                "at_0": float((s == 0).mean()),
                "at_1": float((s == 1).mean()),
                "month_median": {
                    str(k): float(v)
                    for k, v in s.groupby(pd.DatetimeIndex(s.index).to_period("M"))
                    .median()
                    .items()
                },
            }
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

ITEM_TEXT = {
    "1_crps_R_vs_M": "1. CRPS completo, R contra M, IC > 0",
    "2_R_vs_shuffled": "2. R contra o placebo de plano embaralhado Rs, IC > 0",
    "3_R_vs_lag28": "3. R contra o placebo de plano de 28 dias antes Rl, IC > 0",
    "4_no_target_month_worse": "4. nenhum mês-alvo com R contra M inteiro < 0 (bloco circular)",
    "5_coverage": "5. cobertura de 80 % de R em [0,78; 0,82]",
    "6_integrity": "6. integridade (A e M = H129; γ̂ = 0 dá M bit a bit)",
}
LABEL = {
    "A": "A, `ne_points`", "C9": "C9, Chronos-2", "M": "M, H129",
    "R": "R, M × (1 − γ̂·p)", "Rs": "Rs, placebo (plano embaralhado)",
    "Rl": "Rl, placebo (plano de 28 dias antes)",
}  # fmt: skip


def _pct(x: list[float]) -> str:
    return f"{100 * x[0]:+.2f} % [{100 * x[1]:+.2f}; {100 * x[2]:+.2f}]"


def _ci(x: list[float]) -> str:
    return f"{x[0]:.3f} [{x[1]:.3f}; {x[2]:.3f}]"


def render(res: dict[str, Any], info: dict[str, Any]) -> str:
    g, dev, v = res["gate"], res["dev"], res["verdict"]
    yes = {True: "vale", False: "não vale"}
    it = v["items"]
    ig = res["integrity"]
    lines = [
        "## Resultado",
        "",
        f"Gerado por `scripts/experiments/ne_m_plan_scale.py` no commit `{info['git']['head'][:12]}` "
        f"(scripts/src sujos: {info['git']['dirty']}; pasta `{info['cwd']}`). Pré-registro sha256 `{info['prereg_sha']}`. "
        f"sha256 dos caches A `{info['sha']['A'][:16]}…`, sha256 C9 `{info['sha']['C9'][:16]}…`, sha256 P `{info['sha']['P'][:16]}…`. "
        f"Quantis crus de M dentro de [0; capacidade]: {info['m_raw_in_range']}. "
        f"Horas pontuadas {res['n_hours']} em {res['n_days']} dias ({dev['days']} de 2025, {g['days']} no portão). "
        f"Carga (1, 5, 15 min) no início {info['load_start']} e no fim {info['load_end']}.",
        "",
        "### Portão G145 (2026-01-01..2026-10-11)",
        "",
        "| item | número | vale? |",
        "|---|---|---|",
        f"| {ITEM_TEXT['1_crps_R_vs_M']} | {_pct(g['vs']['R_M']['crps'])} ({g['crps']['R']:.1f} contra {g['crps']['M']:.1f} MW) | {yes[it['1_crps_R_vs_M']]} |",
        f"| {ITEM_TEXT['2_R_vs_shuffled']} | {_pct(g['vs']['R_Rs']['crps'])} (Rs {g['crps']['Rs']:.1f} MW) | {yes[it['2_R_vs_shuffled']]} |",
        f"| {ITEM_TEXT['3_R_vs_lag28']} | {_pct(g['vs']['R_Rl']['crps'])} (Rl {g['crps']['Rl']:.1f} MW) | {yes[it['3_R_vs_lag28']]} |",
        f"| {ITEM_TEXT['4_no_target_month_worse']} | "
        + "; ".join(f"{p}: {_pct(m['R_M'])}" for p, m in g["months"].items())
        + f" | {yes[it['4_no_target_month_worse']]} |",
        f"| {ITEM_TEXT['5_coverage']} | {_ci(g['coverage']['R'])} | {yes[it['5_coverage']]} |",
        f"| {ITEM_TEXT['6_integrity']} | A {ig['A_crps_2026']:.2f} e M {ig['M_crps_2026']:.2f} MW; γ̂ = 0 é M: {ig['R0_is_M']} | {yes[it['6_integrity']]} |",
        "",
        f"**G145: {v['label']}**"
        + (
            "."
            if v["first_failed"] is None
            else f" (primeiro item que falhou: {ITEM_TEXT[v['first_failed']]})."
        ),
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
        "| R contra | CRPS 2026 | RMSE q50 2026 | CRPS 2025 | RMSE q50 2025 |",
        "|---|---|---|---|---|",
        *[
            f"| {r} | {_pct(g['vs'][f'R_{r}']['crps'])} | {_pct(g['vs'][f'R_{r}']['rmse'])} | {_pct(dev['vs'][f'R_{r}']['crps'])} | {_pct(dev['vs'][f'R_{r}']['rmse'])} |"
            for r in ("M", "Rs", "Rl", "A")
        ],
        "",
        "### γ̂ por braço (quantis 10/25/50/75/90; fração em 0 e em 1)",
        "",
        "| braço | período | q10 | q25 | q50 | q75 | q90 | em 0 | em 1 |",
        "|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {k} | {per} | "
            + " | ".join(
                f"{s['q'][q]:.3f}" for q in ("0.1", "0.25", "0.5", "0.75", "0.9")
            )
            + f" | {s['at_0']:.3f} | {s['at_1']:.3f} |"
            for k, by in res["gamma"].items()
            for per, s in by.items()
        ],
        "",
        "Mediana de γ̂ de R por mês de emissão de 2026: "
        + "; ".join(
            f"{p} {x:.3f}" for p, x in res["gamma"]["R"]["2026"]["month_median"].items()
        )
        + ".",
        "",
        "### Por mês-alvo (2026)",
        "",
        "| mês | horas | CRPS M | R | Rs | Rl | RMSE M | R | P(y ≤ q50) M | R | KS M | R |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *[
            f"| {p} | {m['hours']} | {m['crps']['M']:.1f} | {m['crps']['R']:.1f} | {m['crps']['Rs']:.1f} | {m['crps']['Rl']:.1f} | "
            f"{m['rmse']['M']:.1f} | {m['rmse']['R']:.1f} | {m['below']['M']:.3f} | {m['below']['R']:.3f} | {m['ks']['M']:.3f} | {m['ks']['R']:.3f} |"
            for p, m in g["months"].items()
        ],
        "",
        f"### Por regime de plano da H140 (τ = {g['tau']:.6f}, a mediana de 2025 do sinal, como lá) e por corte realizado (2026)",
        "",
        "| recorte | dias | R contra M (CRPS) | CRPS M | R | Rs | Rl | P(y ≤ q50) M | R |",
        "|---|---|---|---|---|---|---|---|---|",
        *[
            f"| regime {r} | {b['days']} | {_pct(b['R_M'])} | {b['crps']['M']:.1f} | {b['crps']['R']:.1f} | {b['crps']['Rs']:.1f} | {b['crps']['Rl']:.1f} | {b['below']['M']:.3f} | {b['below']['R']:.3f} |"
            for r, b in g["by_regime"].items()
        ],
        *[
            f"| horas {c} corte realizado | | {_pct(x)} | | | | | | |"
            for c, x in g.get("by_realized_cut", {}).items()
        ],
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


def main() -> int:
    import ne_m_season_bias as h136
    import plan_cut_state as plan
    import standard_metrics as sm

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (local caches only)")
    sha = prereg_sha(DOC.read_text())
    if not sha.startswith(PREREG_SHA):
        raise SystemExit(f"the pre-registration changed: {sha[:12]}")
    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": h122.git_state(), "prereg_sha": sha, "cwd": ROOT.name,
    }  # fmt: skip
    d = h136.load()  # offline world, the H129 caches with their sha256 checked
    info["sha"] = d["sha"]
    m, cap, world = d["M"], d["cap"], d["world"]
    q = m[hb.LEVELS].to_numpy(float)
    info["m_raw_in_range"] = bool(np.all((q >= 0) & (q <= cap)))
    issue_days = sorted(pd.DatetimeIndex(m["issue_date"]).unique())
    cols, _ = plan.plan_columns(issue_days, {"ne_eol": world.series})
    p = (
        cols["ne_eol"]
        .drop_duplicates("issue_date")
        .set_index("issue_date")["plan_ser_dia"]
    )
    has = pd.DatetimeIndex(p.dropna().index)
    if has.min() < PLAN_SPAN[0] or has.max() > PLAN_SPAN[1]:  # the permutation's span
        raise SystemExit(f"plan days outside {PLAN_SPAN}: {has.min()}..{has.max()}")
    signals = {"R": p, "Rs": shuffled(p), "Rl": lagged(p)}
    raws: dict[str, pd.DataFrame] = {"P": d["P"], "A": d["A"], "C9": d["C9"], "M": m}
    gam: dict[str, pd.Series] = {}
    for name, s in signals.items():
        raws[name], gam[name] = arm(m, s, cap)
    raws["R0"] = scale(m, p, gam["R"] * 0.0, cap)  # integrity: gamma forced to 0
    # H129's placebo Mp only so the scored rows are H129's (as in H140; deviation)
    c9_past = hb.lagged(d["C9"])
    keep = c9_past[hb.LEVELS].notna().all(axis=1).to_numpy()
    raws["Mp"] = hb.blend(d["A"][keep], c9_past[keep], 0.5)
    arms = {
        k: ens.deliver(r.reset_index(drop=True), world.capacity)
        for k, r in raws.items()
    }
    base = ("P", "A", "C9", "M", "Mp")
    _, days_base = hb._arms_rows({k: arms[k] for k in base})  # noqa: SLF001
    rows, days = hb._arms_rows(arms)  # noqa: SLF001
    if not np.array_equal(days, days_base):  # the new arms add or drop no row
        raise SystemExit("the plan arms changed the scored rows")
    _, cut_mw, _ = sm.ne_ons("eol")
    tt = pd.DatetimeIndex(rows["P"]["target_time"])
    cut_h = cut_mw[~cut_mw.index.duplicated()].reindex(tt).to_numpy(float)
    cap_d = pd.Series(days).map(world.capacity).to_numpy(float)
    cut = np.where(
        np.isnan(cut_h),
        "desconhecido",
        np.where(cut_h > CUT_FRAC * cap_d, "com", "sem"),
    )
    import ne_c9_a_blend_regime as h140

    tau = h140.tau_2025(p)
    info["tau"] = {"run": tau, "h140": TAU_H140, "same": abs(tau - TAU_H140) < 5e-7}
    res = evaluate(rows, days, p, cut, tau)
    dd = pd.DatetimeIndex(days)
    gt = np.asarray((dd >= hb.GATE[0]) & (dd <= hb.GATE[1]))
    y = rows["P"]["y"]
    got = {
        k: float(crps_dense_per_obs(y[gt], rows[k]["dense"][gt]).mean())
        for k in ("A", "M")
    }
    res["integrity"] = {
        "A_crps_2026": got["A"],
        "M_crps_2026": got["M"],
        "A_matches_H129": abs(got["A"] - H129_CRPS_2026["A"]) < H129_TOL,
        "M_matches_H129": abs(got["M"] - H129_CRPS_2026["M"]) < H129_TOL,
        "R0_is_M": all(
            np.array_equal(rows["R0"][k], rows["M"][k], equal_nan=True)
            for k in ("q50", "lo", "hi", "dense")
        ),
    }
    flags = ("A_matches_H129", "M_matches_H129", "R0_is_M")
    res["integrity"] = {
        k: (bool(v) if k in flags else v) for k, v in res["integrity"].items()
    }
    res["gamma"] = gamma_summary(gam)
    res["verdict"] = gate(
        {"gate": res["gate"], "integrity": {k: res["integrity"][k] for k in flags}}
    )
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
