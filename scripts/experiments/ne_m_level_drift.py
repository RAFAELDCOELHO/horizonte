#!/usr/bin/env python
"""H144: a DESCRIPTIVE diagnostic of the slow level shift of H129's blend M on the NE
wind (docs/results/ne_m_level_drift.md). No gate, no verdict.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_m_level_drift.py

Fixed by the plan (141a9fc, text only): the daily error e_D of M's raw q0.5, its ACF
(raw and month-of-year removed), its correlation with SIGA capacity, the ONS realized
cut, the ONS plan and the season (28-day circular block CI), and a level-only correction
(one cell, beta 1) for k in {7, 28, 60} and lag L in {0, 7, 14, 28, 56, 91}.
"""

# ruff: noqa: E501
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import numpy as np
import pandas as pd

ROOT = __import__("ne_c9_a_blend").ROOT
DOC = ROOT / "docs" / "results" / "ne_m_level_drift.md"
OUT = ROOT / "data" / "processed" / "ne_m_level_drift.json"
PLAN_SHA = "bd6df1d8"  # plan_sha of 141a9fc
KS = (7, 28, 60)
LAGS = (0, 7, 14, 28, 56, 91)
ACF_MAX = 120
ACF_AT = (1, 7, 14, 28, 56, 91)
BLOCK = 28
EVAL = {
    "2025": ("2025-03-04", "2025-12-31"),  # every (k, L) window inside the data
    "2026": ("2026-01-01", "2026-10-11"),  # seen by H136: description only
}


def plan_sha(doc: str) -> str:
    """sha256 of the text from ``## Plano`` up to before ``## Resultado``."""
    text = doc[doc.index("## Plano") : doc.index("\n## Resultado")]
    return hashlib.sha256(text.rstrip("\n").encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Pieces (tested by hand in tests/experiments/test_ne_m_level_drift.py)
# --------------------------------------------------------------------------- #


def daily_error(m: pd.DataFrame) -> pd.Series:
    """``e_D`` = mean over the 24 target hours of ``y - q0.5`` (MW), on a full daily
    calendar; a day without its 24 observed hours is NaN."""
    err = (m["y"] - m["q0.5"]).to_numpy(float)
    g = pd.DataFrame({"d": pd.DatetimeIndex(m["issue_date"]), "e": err})
    agg = g.groupby("d")["e"].agg(["mean", "count"])
    e = agg["mean"].where(agg["count"] == 24)
    return e.reindex(pd.date_range(e.index.min(), e.index.max(), freq="D"))


def acf(x: pd.Series, max_lag: int) -> np.ndarray:
    """Pairwise ACF on a daily calendar: lag L pairs the days D and D-L both present;
    the mean and variance are the series' own (one centring, as in the usual ACF)."""
    v = x.to_numpy(float)
    z = v - np.nanmean(v)
    var = np.nanmean(z**2)
    out = np.empty(max_lag + 1)
    for lag in range(max_lag + 1):
        a, b = z[lag:], z[: len(z) - lag]
        ok = np.isfinite(a) & np.isfinite(b)
        out[lag] = np.mean(a[ok] * b[ok]) / var
    return out


def acf_summary(r: np.ndarray, n: int) -> dict[str, Any]:
    band = 1.96 / np.sqrt(n)
    inside = np.nonzero(np.abs(r[1:]) < band)[0]
    below = np.nonzero(r[1:] < 1 / np.e)[0]
    return {
        "n": n,
        "band": float(band),
        "first_inside_band": int(inside[0] + 1) if len(inside) else None,
        "first_below_1_over_e": int(below[0] + 1) if len(below) else None,
        "at": {str(k): float(r[k]) for k in ACF_AT},
    }


def deseason(e: pd.Series) -> pd.Series:
    """``e_D`` minus the mean of its month of the year (all years pooled)."""
    return e - e.groupby(e.index.month).transform("mean")


def trailing(x: pd.Series, n: int = BLOCK) -> pd.Series:
    """Mean of the last ``n`` calendar days up to D (only the past), >= n/2 present."""
    return x.rolling(n, min_periods=n // 2).mean()


def corr_ci(
    a: pd.Series, b: pd.Series, *, n_boot: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """Pearson r with a 95 % circular block CI (blocks of BLOCK days)."""
    from ne_m_season_bias import circular_draws

    df = pd.concat([a, b], axis=1).dropna()
    x, y = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
    r = float(np.corrcoef(x, y)[0, 1])
    idx = circular_draws(len(x), block=BLOCK, n_boot=n_boot, seed=seed)
    boot = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"r": r, "ci": [float(lo), float(hi)], "n": len(x)}


def r2(y: pd.Series, blocks: dict[str, pd.DataFrame]) -> float:
    """OLS R^2 of ``y`` on an intercept plus the columns of ``blocks`` (common rows)."""
    x = pd.concat([y.rename("_y"), *blocks.values()], axis=1).dropna()
    a = np.column_stack([np.ones(len(x)), x.drop(columns="_y").to_numpy(float)])
    t = x["_y"].to_numpy(float)
    coef, *_ = np.linalg.lstsq(a, t, rcond=None)
    res = t - a @ coef
    return float(1 - res @ res / np.sum((t - t.mean()) ** 2))


def level_correct(m: pd.DataFrame, cap: float, *, k: int, lag: int) -> pd.DataFrame:
    """q0.5 + the mean ``y - q0.5`` of the issue days D-L-2 .. D-L-k-1: H60's corrector
    with one cell (``cuts=()``, ``block=24``) and beta 1 (lam is moot with one cell:
    the cell mean is the window mean), moved ``lag`` days by H124's placebo."""
    import ne_points_bias as h124

    kw = {"k": k, "lam": 1.0, "beta": 1.0, "cuts": (), "block": 24}
    return h124.placebo_correct(m, cap, lag=lag, **kw)


def bias_stats(m: pd.DataFrame, sel: np.ndarray) -> dict[str, float]:
    y, q = m["y"].to_numpy(float)[sel], m["q0.5"].to_numpy(float)[sel]
    ok = np.isfinite(y)
    err = y[ok] - q[ok]
    month = (
        pd.DatetimeIndex(m["issue_date"]).to_numpy()[sel][ok].astype("datetime64[M]")
    )
    monthly = pd.Series(err).groupby(month).mean()
    return {
        "bias": float(err.mean()),
        "monthly_abs_bias": float(monthly.abs().mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "below": float(np.mean(y[ok] <= q[ok])),
        "hours": int(ok.sum()),
    }


def removed(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {
        "bias": 1 - abs(after["bias"]) / abs(before["bias"]),
        "monthly_abs_bias": 1 - after["monthly_abs_bias"] / before["monthly_abs_bias"],
        "rmse_skill": 1 - after["rmse"] / before["rmse"],
    }


def monthly_ceiling(m: pd.DataFrame, sel: np.ndarray) -> pd.DataFrame:
    """In-sample ceiling: each month of the window minus its own mean error."""
    out = m.copy()
    d = pd.DatetimeIndex(out["issue_date"]).to_period("M")
    err = out["y"] - out["q0.5"]
    shift = err.where(sel).groupby(d).transform("mean").fillna(0.0)
    out["q0.5"] = out["q0.5"] + shift.where(sel, 0.0)
    return out


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #


def drivers(d: dict[str, Any], days: pd.DatetimeIndex) -> pd.DataFrame:
    import plan_cut_state as plan
    import standard_metrics as sm

    w = d["world"]
    cap = w.capacity.reindex(days).ffill()
    _, cut_mw, _ = sm.ne_ons("eol")
    cut_mw = cut_mw[~cut_mw.index.duplicated()]
    m = d["M"]
    tt = pd.DatetimeIndex(m["target_time"])
    cut_h = pd.Series(cut_mw.reindex(tt).to_numpy(float), index=m["issue_date"].values)
    cut_d = cut_h.groupby(level=0).mean().reindex(days)
    cols, _ = plan.plan_columns(list(days), {"ne_eol": w.series})
    pl = (
        cols["ne_eol"]
        .drop_duplicates("issue_date")
        .set_index("issue_date")["plan_ser_dia"]
        .reindex(days)
    )
    return pd.DataFrame(
        {
            "capacity_mw": cap,
            "capacity_growth_90d_mw": cap - cap.shift(90),
            "cut_realized_mw": cut_d,
            "plan_ser_dia": pl,
        },
        index=days,
    )


def run() -> dict[str, Any]:
    import ne_m_season_bias as h136
    import ne_points_linear_qr as h122

    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "git": h122.git_state(),
        "plan_sha": plan_sha(DOC.read_text()),
    }
    d = h136.load()
    info["sha"] = d["sha"]
    m, cap = d["M"].reset_index(drop=True), d["cap"]
    e = daily_error(m)
    days = e.index
    world_cap = d["world"].capacity.reindex(days).ffill()
    res: dict[str, Any] = {
        "days": int(e.notna().sum()),
        "first": str(days[0].date()),
        "last": str(days[-1].date()),
    }
    res["e_mean_mw"] = float(e.mean())
    res["e_pct_cap"] = float((e / world_cap).mean() * 100)
    n = int(e.notna().sum())
    res["acf"] = {
        "raw": acf(e, ACF_MAX).tolist(),
        "deseason": acf(deseason(e), ACF_MAX).tolist(),
    }
    res["acf_summary"] = {
        k: acf_summary(np.asarray(v), n) for k, v in res["acf"].items()
    }
    month_mean = e.groupby(e.index.month).agg(["mean", "count"])
    res["month_mean_mw"] = {
        str(i): [float(r["mean"]), int(r["count"])] for i, r in month_mean.iterrows()
    }
    drv = drivers(d, days)
    res["drivers_coverage"] = {c: int(drv[c].notna().sum()) for c in drv}
    res["corr"] = {
        c: {
            "daily": corr_ci(e, drv[c]),
            "trailing28": corr_ci(trailing(e), trailing(drv[c])),
        }
        for c in drv
    }
    month = pd.get_dummies(
        pd.Series(days.month, index=days), prefix="m", drop_first=True, dtype=float
    )
    blocks = {
        "mes": {"m": month},
        "corte": {"c": drv[["cut_realized_mw"]]},
        "capacidade": {"k": drv[["capacity_mw"]]},
        "plano": {"p": drv[["plan_ser_dia"]]},
        "todos": {
            "m": month,
            "c": drv[["cut_realized_mw"]],
            "k": drv[["capacity_mw"]],
            "p": drv[["plan_ser_dia"]],
        },
    }
    res["r2"] = {name: r2(e, b) for name, b in blocks.items()}
    issue = pd.DatetimeIndex(m["issue_date"])
    corr: dict[str, Any] = {}
    for period, (a, b) in EVAL.items():
        sel = np.asarray((issue >= a) & (issue <= b))
        base = bias_stats(m, sel)
        cells = {}
        for k in KS:
            for lag in LAGS:
                fixed = level_correct(m, cap, k=k, lag=lag)
                after = bias_stats(fixed, sel)
                cells[f"k{k}_L{lag}"] = {
                    "after": after,
                    "removed": removed(base, after),
                }
        ceil = bias_stats(monthly_ceiling(m, sel), sel)
        corr[period] = {
            "window": [a, b],
            "raw": base,
            "cells": cells,
            "ceiling": {"after": ceil, "removed": removed(base, ceil)},
        }
    res["level"] = corr
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    return {"results": res, "info": info}


def _p(x: float) -> str:
    return f"{x * 100:+.1f} %".replace(".", ",")


def _f(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def render(out: dict[str, Any]) -> str:
    r, info = out["results"], out["info"]
    s = r["acf_summary"]
    lines = [
        "## Resultado",
        "",
        "Gerado por `scripts/experiments/ne_m_level_drift.py` (números do código, nada calculado à mão). **Descritivo: sem portão e sem veredito.**",
        "",
        f"- Proveniência: HEAD `{info['git']['head'][:7]}` (scripts/src sujos: {info['git']['dirty']}), sha do plano `{info['plan_sha'][:12]}`, sha256 dos caches A `{info['sha']['A'][:8]}`, sha256 C9 `{info['sha']['C9'][:8]}`, sha256 P `{info['sha']['P'][:8]}`; load {info['load_start']} → {info['load_end']}.",
        f"- Dias com as 24 h: {r['days']} ({r['first']} a {r['last']}). Erro médio de M (y − q0.5 cru): {_f(r['e_mean_mw'])} MW ({_f(r['e_pct_cap'], 2)} % da capacidade SIGA).",
        "",
        "### 1. Escala de tempo (ACF de e_D)",
        "",
        "| série | n | banda ±1,96/√n | 1º lag na banda | 1º lag < 1/e | "
        + " | ".join(f"lag {k}" for k in ACF_AT)
        + " |",
        "|---|---|---|---|---|" + "---|" * len(ACF_AT),
    ]
    for name, label in (("raw", "e_D"), ("deseason", "e_D − média do mês do ano")):
        a = s[name]
        lines.append(
            f"| {label} | {a['n']} | {_f(a['band'], 3)} | {a['first_inside_band']} | {a['first_below_1_over_e']} | "
            + " | ".join(_f(a["at"][str(k)], 3) for k in ACF_AT)
            + " |"
        )
    lines += [
        "",
        "Média de e_D por mês do ano (MW; dias):",
        "",
        "| mês | " + " | ".join(r["month_mean_mw"]) + " |",
        "|---|" + "---|" * len(r["month_mean_mw"]),
        "| e_D | "
        + " | ".join(f"{_f(v[0], 0)} ({v[1]})" for v in r["month_mean_mw"].values())
        + " |",
    ]
    lines += [
        "",
        "### 2. O que acompanha o nível",
        "",
        "Pearson r com IC de 95 % (bootstrap circular, blocos de 28 dias). O corte realizado é do dia-alvo: descreve, não é feature.",
        "",
        "| candidato | dias | r diário [IC] | r das médias de 28 dias [IC] |",
        "|---|---|---|---|",
    ]
    for c, v in r["corr"].items():
        dd, tt = v["daily"], v["trailing28"]
        lines.append(
            f"| `{c}` | {dd['n']} | {_f(dd['r'], 3)} [{_f(dd['ci'][0], 3)}; {_f(dd['ci'][1], 3)}] | {_f(tt['r'], 3)} [{_f(tt['ci'][0], 3)}; {_f(tt['ci'][1], 3)}] |"
        )
    lines += [
        "",
        "R² de MQO de e_D (descritivo, sem p-valor): "
        + "; ".join(f"{k} {_f(v, 3)}" for k, v in r["r2"].items())
        + ".",
    ]
    lines += ["", "### 3. Correção só de nível por lag", ""]
    for period, v in r["level"].items():
        b = v["raw"]
        lines += [
            f"**{period}** (dias de emissão {v['window'][0]} a {v['window'][1]}{', já visto na H136' if period == '2026' else ''}). M cru: viés {_f(b['bias'])} MW, |viés do mês| médio {_f(b['monthly_abs_bias'])} MW, RMSE {_f(b['rmse'])} MW, P(y ≤ q0.5) {_f(b['below'], 3)}.",
            "",
            "| k | L | viés depois (MW) | viés tirado | |viés do mês| tirado | skill RMSE | P(y ≤ q0.5) |",
            "|---|---|---|---|---|---|---|",
        ]
        for key, c in v["cells"].items():
            k, lag = key[1:].split("_L")
            a, rm = c["after"], c["removed"]
            lines.append(
                f"| {k} | {lag} | {_f(a['bias'])} | {_p(rm['bias'])} | {_p(rm['monthly_abs_bias'])} | {_p(rm['rmse_skill'])} | {_f(a['below'], 3)} |"
            )
        c = v["ceiling"]
        lines += [
            f"| teto: média do próprio mês (na amostra) | — | {_f(c['after']['bias'])} | {_p(c['removed']['bias'])} | {_p(c['removed']['monthly_abs_bias'])} | {_p(c['removed']['rmse_skill'])} | {_f(c['after']['below'], 3)} |",
            "",
        ]
    return "\n".join(lines)


def main() -> int:
    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (local caches only)")
    sha = plan_sha(DOC.read_text())
    if not sha.startswith(PLAN_SHA):
        raise SystemExit(f"the plan changed: {sha[:12]}")
    out = run()
    from algo_gate import jsonable

    OUT.write_text(json.dumps(jsonable(out), indent=1, default=float))
    text = render(out)
    body = DOC.read_text()
    DOC.write_text(body[: body.index("## Resultado")] + text.rstrip("\n") + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
