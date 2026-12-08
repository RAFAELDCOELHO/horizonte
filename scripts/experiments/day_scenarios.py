#!/usr/bin/env python
"""H79a `day_scenarios`: the day's energy band from joint 24-hour scenarios, and gate G79.

Pre-registered in docs/results/day_scenarios.md (read the "Pré-registro" and the
"Desvio do pré-registro" first). Only local caches (no API).

Per series (``ne_sol``, ``ne_eol``, ``cacimbas``, ``malhadinha``) the hourly forecast is
the delivered 99-level distribution of ``eval_report.build_series_frame`` and, per
target day ``T`` of the development issues:

* **R**: ``daily_band`` as served (``band_table`` / ``energy_band`` / ``sold_quantiles``
  on the daily residuals ``sum(y) - sum(q50)``);
* **S**: empirical copula: the 24 PITs of each of the last 90 (>= 60) closed days
  ``<= T - 2`` applied to ``T``'s 99-level matrix, one scenario per past day;
* **Si**: the same with 1000 independent uniform PITs per hour (no dependence);
* **Sc**: full dependence, the sum of the hourly quantiles at 0.05..0.95.

``--stage describe`` writes ``data/processed/day_scenarios/<series>.parquet`` and
``summary.json`` and prints the tables of the "Resultado" section.

    PYTHONPATH=src:scripts python scripts/experiments/day_scenarios.py --stage describe
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from night_blend import crps_block_skill
from scipy.stats import norm

from evaluation.daily_band import (
    GAP_DAYS,
    SOLD_LEVELS,
    band_table,
    daily_energy,
    daily_residuals,
    energy_band,
    sold_quantiles,
)
from evaluation.probabilistic import DENSE_LEVELS, interval_score

logger = logging.getLogger("day_scenarios")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "processed" / "day_scenarios"
COPULA_DAYS = 90  # the most recent closed days with 24 PITs
COPULA_MIN = 60  # fewer: no S that day, the day leaves every arm
N_INDEP = 1000  # Si draws
ALPHA = 0.2  # interval score of the p10..p90 band
PIT_FLOOR, PIT_CEIL = 0.005, 0.995
LV = np.asarray(DENSE_LEVELS, float)  # 0.01..0.99
SOLD = np.asarray(SOLD_LEVELS, float) / 100  # 0.05..0.95
SOLD_IDX = np.array([int(np.flatnonzero(np.isclose(LV, p))[0]) for p in SOLD])
I10, I90 = list(SOLD_LEVELS).index(10), list(SOLD_LEVELS).index(90)
ARMS = ("R", "S", "Si", "Sc")
QCOLS = [f"p{p:02d}" for p in SOLD_LEVELS]


# --------------------------------------------------------------------------
# Hourly PITs and scenarios
# --------------------------------------------------------------------------


def pit(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``F(y)`` by linear interpolation between the 99 quantiles (levels 0.01..0.99).

    ``y`` equal to several quantiles (mass at a value): the midpoint of the tied levels
    (all 99 tied gives 0.5). Below q0.01: 0.005; above q0.99: 0.995. NaN where ``y``
    or a quantile is missing.
    """
    y = np.asarray(y, float)
    q = np.asarray(q, float)
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        yi, qi = y[i], q[i]
        if not (np.isfinite(yi) and np.isfinite(qi).all()):
            continue
        lo = int(np.searchsorted(qi, yi, "left"))
        hi = int(np.searchsorted(qi, yi, "right"))
        if hi > lo:  # tie with q[lo..hi-1]
            out[i] = 0.5 * (LV[lo] + LV[hi - 1])
        elif lo == 0:
            out[i] = PIT_FLOOR
        elif lo == len(LV):
            out[i] = PIT_CEIL
        else:
            w = (yi - qi[lo - 1]) / (qi[lo] - qi[lo - 1])
            out[i] = LV[lo - 1] + w * (LV[lo] - LV[lo - 1])
    return np.clip(out, PIT_FLOOR, PIT_CEIL)


def scenarios(u: np.ndarray, q_target: np.ndarray) -> np.ndarray:
    """Energy of each scenario: ``sum_h Q_{T,h}(u_kh)``, ``u`` (k, 24), ``q`` (24, 99).
    A PIT outside [0.01, 0.99] takes the border level (no extrapolation)."""
    u = np.clip(np.asarray(u, float), LV[0], LV[-1])
    x = np.column_stack([np.interp(u[:, h], LV, q_target[h]) for h in range(24)])
    return x.sum(axis=1)


def day_quantiles(energy: np.ndarray) -> np.ndarray:
    """The 19 quantiles p5..p95 of the scenario energies (numpy linear method)."""
    return np.quantile(energy, SOLD)


def hourly_arrays(
    rows: pd.DataFrame, dense: np.ndarray
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Target days (naive UTC-3 dates), realized ``(n, 24)`` and forecast ``(n, 24, 99)``."""
    t = pd.DatetimeIndex(rows["target_time"])
    day = t.normalize().tz_localize(None)
    days = pd.DatetimeIndex(np.unique(day))
    i, h = days.get_indexer(day), t.hour.to_numpy()
    y = np.full((len(days), 24), np.nan)
    q = np.full((len(days), 24, len(LV)), np.nan)
    y[i, h] = rows["y"].to_numpy(float)
    q[i, h] = np.asarray(dense, float)
    return days, y, q


def pit_frame(rows: pd.DataFrame, dense: np.ndarray) -> pd.DataFrame:
    """PIT per target day (rows) and hour (columns 0..23)."""
    days, y, q = hourly_arrays(rows, dense)
    p = pit(y.ravel(), q.reshape(-1, len(LV))).reshape(len(days), 24)
    return pd.DataFrame(p, index=days, columns=range(24))


def copula_window(
    pits: pd.DataFrame, target: pd.Timestamp, lag: int = GAP_DAYS
) -> pd.DataFrame | None:
    """The PITs of the last ``COPULA_DAYS`` complete days ``<= target - lag``, or None
    below ``COPULA_MIN``."""
    ok = pits.notna().all(axis=1) & (pits.index <= target - pd.Timedelta(days=lag))
    window = pits[ok].iloc[-COPULA_DAYS:]
    return window if len(window) >= COPULA_MIN else None


# --------------------------------------------------------------------------
# The four arms per target day
# --------------------------------------------------------------------------


def study(
    rows: pd.DataFrame, dense: np.ndarray, *, lag: int = GAP_DAYS
) -> pd.DataFrame:
    """R, S, Si and Sc for every scored target day (rows with ``phase == "dev"``).

    ``rows`` has ``target_time`` (tz-aware UTC-3), ``y``, ``q0.5`` and ``phase``, one row
    per target hour; ``dense`` is its ``(n, 99)`` delivered distribution. Only days
    with all four arms and 24 realized hours are returned. ``lag`` exists for the
    red-control test; the study runs with ``GAP_DAYS``.
    """
    t = pd.DatetimeIndex(rows["target_time"])
    y_h = pd.Series(rows["y"].to_numpy(float), index=t)
    q50_h = pd.Series(rows["q0.5"].to_numpy(float), index=t)
    resid = daily_residuals(q50_h, y_h)
    table = band_table(resid)
    y_day, q50_day = daily_energy(y_h), daily_energy(q50_h)
    days, _, q = hourly_arrays(rows, dense)
    pits = pit_frame(rows, dense)
    scored = pd.DatetimeIndex(
        np.unique(t[rows["phase"].to_numpy() == "dev"].normalize().tz_localize(None))
    )
    u_indep = np.random.default_rng(0).uniform(size=(N_INDEP, 24))
    out = []
    for target in scored:
        if target not in y_day.index or target not in q50_day.index:
            continue
        q_t = q[days.get_loc(target)]
        if not np.isfinite(q_t).all():
            continue
        window = copula_window(pits, target, lag)
        if window is None:
            continue
        q50 = float(q50_day[target])
        band = energy_band(table, target, q50)
        sold = sold_quantiles(resid, target, q50)
        if band is None or sold is None:
            continue
        arms = {
            "R": (np.asarray(sold["mwh"], float), band["q10_mwh"], band["q90_mwh"]),
            "S": day_quantiles(scenarios(window.to_numpy(), q_t)),
            "Si": day_quantiles(scenarios(u_indep, q_t)),
            "Sc": q_t[:, SOLD_IDX].sum(axis=0),
        }
        rec: dict[str, Any] = {
            "day": target,
            "y": float(y_day[target]),
            "q50": q50,
            "n_copula": len(window),
            "R_tail": band["tail"],
        }
        for arm, val in arms.items():
            qs, lo, hi = val if arm == "R" else (val, val[I10], val[I90])
            rec.update({f"{arm}_{c}": float(v) for c, v in zip(QCOLS, qs, strict=True)})
            rec[f"{arm}_lo"], rec[f"{arm}_hi"] = float(lo), float(hi)
        out.append(rec)
    return pd.DataFrame(out).set_index("day") if out else pd.DataFrame()


# --------------------------------------------------------------------------
# Metrics and the gate
# --------------------------------------------------------------------------


def crps19(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per day: mean over the 19 levels of ``2 * pinball``."""
    d = np.asarray(y, float)[:, None] - np.asarray(q, float)
    return 2.0 * np.where(d >= 0, d * SOLD, -d * (1.0 - SOLD)).mean(axis=1)


def losses(tab: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per arm: daily CRPS, interval score, hit and width."""
    y = tab["y"].to_numpy()
    out = {}
    for arm in ARMS:
        lo, hi = tab[f"{arm}_lo"].to_numpy(), tab[f"{arm}_hi"].to_numpy()
        out[arm] = pd.DataFrame(
            {
                "crps": crps19(y, tab[[f"{arm}_{c}" for c in QCOLS]].to_numpy()),
                "is": interval_score(y, lo, hi, ALPHA),
                "hit": ((y >= lo) & (y <= hi)).astype(float),
                "width": hi - lo,
            },
            index=tab.index,
        )
    return out


def gain(
    loss: Mapping[str, pd.DataFrame], arm: str, ref: str, col: str, sel=None
) -> list[float]:  # noqa: ANN001
    a, r = loss[arm][col], loss[ref][col]
    if sel is not None:
        a, r = a[sel], r[sel]
    return list(crps_block_skill(a.to_numpy(), r.to_numpy(), a.index.to_numpy()))


def correlations(pits: pd.DataFrame, days: pd.DatetimeIndex) -> dict[str, float]:
    """Mean Pearson correlation between hours of ``norm.ppf(PIT)``, per calendar
    quarter of the scored days, over the hour pairs with variance in both hours."""
    z = pd.DataFrame(norm.ppf(pits.loc[days]), index=days)
    out = {}
    for key, grp in [("all", z), *z.groupby(z.index.to_period("Q"))]:
        g = grp.loc[:, grp.std() > 0]
        if g.shape[1] < 2:
            continue
        c = np.corrcoef(g.to_numpy().T)
        out[str(key)] = float(c[np.triu_indices_from(c, 1)].mean())
    return out


def summarise(tab: pd.DataFrame, pits: pd.DataFrame, table: pd.DataFrame) -> dict:
    loss = losses(tab)
    years = tab.index.year
    res: dict[str, Any] = {
        "n_days": len(tab),
        "from": f"{tab.index.min():%Y-%m-%d}",
        "to": f"{tab.index.max():%Y-%m-%d}",
        "n_copula_min": int(tab["n_copula"].min()),
        "mean_energy": float(tab["y"].mean()),
        "arms": {
            a: {k: float(loss[a][k].mean()) for k in ("crps", "is", "hit", "width")}
            for a in ARMS
        },
        "gain_vs_R": {
            a: {c: gain(loss, a, "R", c) for c in ("crps", "is")}
            for a in ("S", "Si", "Sc")
        },
        "S_vs_Si": gain(loss, "S", "Si", "crps"),
        "years": {},
    }
    for yr in sorted(set(years)):
        sel = years == yr
        res["years"][str(yr)] = {
            "n_days": int(sel.sum()),
            "crps_gain_vs_R": {
                a: gain(loss, a, "R", "crps", sel) for a in ("S", "Si", "Sc")
            },
            "is_gain_S_vs_R": gain(loss, "S", "R", "is", sel),
            "S_vs_Si": gain(loss, "S", "Si", "crps", sel),
            "hit": {a: float(loss[a]["hit"][sel].mean()) for a in ARMS},
        }
    terc = pd.qcut(loss["S"]["width"], 3, labels=["estreita", "média", "larga"])
    res["S_hit_by_width_tercile"] = {
        str(k): {"hit": float(v.mean()), "n": int(len(v))}
        for k, v in loss["S"]["hit"].groupby(terc, observed=True)
    }
    y = tab["y"].to_numpy()
    sold_hit = (y >= tab["R_p10"].to_numpy()) & (y <= tab["R_p90"].to_numpy())
    last = table.loc[tab.index.max()]
    res["R_coverage"] = {
        "scored_days": float(loss["R"]["hit"].mean()),
        "band_table_365d_last_day": float(last["coverage"]),
        "sold_p10_p90": float(sold_hit.mean()),
        "tail_mean": float(tab["R_tail"].mean()),
    }
    res["pit_corr"] = correlations(pits, tab.index)
    return res


def gate(res: Mapping) -> dict[str, bool]:
    g = res["gain_vs_R"]["S"]["crps"]
    out = {
        "1_crps": g[0] >= 0.02 and g[1] > 0,
        "2_is": res["gain_vs_R"]["S"]["is"][0] > 0,
        "3_years": all(
            res["years"][y]["crps_gain_vs_R"]["S"][0] > 0 for y in ("2025", "2026")
        ),
        "4_dependence": res["S_vs_Si"][1] > 0,
        "5_coverage": abs(res["arms"]["S"]["hit"] - 0.80) <= 0.05,
    }
    out["G79"] = all(out.values())
    return out


def check_r(rows: pd.DataFrame, tab: pd.DataFrame) -> bool:
    """R of the study equals ``daily_band`` called afresh on the same input, bit for bit."""
    t = pd.DatetimeIndex(rows["target_time"])
    y_h = pd.Series(rows["y"].to_numpy(float), index=t)
    q50_h = pd.Series(rows["q0.5"].to_numpy(float), index=t)
    resid = daily_residuals(q50_h, y_h)
    table = band_table(resid)
    q50_day = daily_energy(q50_h)
    for day, row in tab.iterrows():
        band = energy_band(table, day, float(q50_day[day]))
        sold = sold_quantiles(resid, day, float(q50_day[day]))
        if band is None or sold is None:
            return False
        if (row["R_lo"], row["R_hi"]) != (band["q10_mwh"], band["q90_mwh"]):
            return False
        if row[[f"R_{c}" for c in QCOLS]].tolist() != list(sold["mwh"]):
            return False
    return True


# --------------------------------------------------------------------------
# Stage describe
# --------------------------------------------------------------------------


def _ci(v: list[float]) -> str:
    return f"{v[0] * 100:+.1f} % ({v[1] * 100:+.1f}; {v[2] * 100:+.1f})"


def render(results: Mapping[str, dict], gates: Mapping[str, dict]) -> str:
    lines = []
    for sid, r in results.items():
        lines.append(f"### {sid} ({r['n_days']} dias, {r['from']}..{r['to']})\n")
        lines.append(
            "| braço | CRPS (MWh) | interval score (MWh) | cobertura | largura (MWh) |"
        )
        lines.append("|---|---|---|---|---|")
        for a in ARMS:
            m = r["arms"][a]
            lines.append(
                f"| {a} | {m['crps']:.1f} | {m['is']:.1f} | {m['hit']:.3f} | {m['width']:.1f} |"
            )
        lines.append("")
        lines.append(
            "| contra R | ganho CRPS (IC 95 %) | ganho interval score (IC 95 %) |"
        )
        lines.append("|---|---|---|")
        for a in ("S", "Si", "Sc"):
            gr = r["gain_vs_R"][a]
            lines.append(f"| {a} | {_ci(gr['crps'])} | {_ci(gr['is'])} |")
        lines.append(f"\nS contra Si (CRPS): {_ci(r['S_vs_Si'])}\n")
        lines.append(
            "| ano | dias | S×R CRPS | Si×R CRPS | Sc×R CRPS | S×R IS | S×Si CRPS | cob. S | cob. R |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for yr, v in r["years"].items():
            c = v["crps_gain_vs_R"]
            lines.append(
                f"| {yr} | {v['n_days']} | {_ci(c['S'])} | {_ci(c['Si'])} | {_ci(c['Sc'])} | "
                f"{_ci(v['is_gain_S_vs_R'])} | {_ci(v['S_vs_Si'])} | {v['hit']['S']:.3f} | {v['hit']['R']:.3f} |"
            )
        t = r["S_hit_by_width_tercile"]
        rc = r["R_coverage"]
        lines.append(
            "\nCobertura de S por tercil da largura: "
            + "; ".join(f"{k} {v['hit']:.3f} (n {v['n']})" for k, v in t.items())
        )
        lines.append(
            f"\nCobertura de R: dias pontuados {rc['scored_days']:.3f}; `band_table` "
            f"(365 dias, último dia) {rc['band_table_365d_last_day']:.3f}; p10..p90 de "
            f"`sold_quantiles` {rc['sold_p10_p90']:.3f}; cauda média {rc['tail_mean']:.3f}"
        )
        pc = r["pit_corr"]
        lines.append(
            "\nCorrelação média entre horas de Φ⁻¹(PIT): "
            + "; ".join(f"{k} {v:.2f}" for k, v in pc.items())
        )
        g = gates[sid]
        lines.append(
            "\nG79: "
            + "; ".join(f"{k} {'sim' if v else 'não'}" for k, v in g.items())
            + "\n"
        )
    return "\n".join(lines)


def describe() -> None:
    import eval_report as er

    from evaluation.protocol import load_protocol

    protocol = load_protocol()
    wanted = list(protocol["series"]["ids"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results, gates = {}, {}
    for spec in sorted(
        (s for s in er.specs() if s.id in wanted), key=lambda s: wanted.index(s.id)
    ):
        logger.info("%s ...", spec.id)
        frame = er.build_series_frame(spec, protocol)
        keep = frame["phase"].isin(["warmup", "dev"]).to_numpy()
        rows = frame[keep].reset_index(drop=True)
        dense = frame.attrs["dense"][keep]
        tab = study(rows, dense)
        if not check_r(rows, tab):
            raise AssertionError(f"{spec.id}: R differs from daily_band")
        tab.to_parquet(OUT_DIR / f"{spec.id}.parquet")
        resid = daily_residuals(
            pd.Series(
                rows["q0.5"].to_numpy(float),
                index=pd.DatetimeIndex(rows["target_time"]),
            ),
            pd.Series(
                rows["y"].to_numpy(float), index=pd.DatetimeIndex(rows["target_time"])
            ),
        )
        results[spec.id] = summarise(tab, pit_frame(rows, dense), band_table(resid))
        results[spec.id]["R_matches_daily_band"] = True
        gates[spec.id] = gate(results[spec.id])
    # Malhadinha is the plants' control: a CRPS CI wholly below 0 there voids Cacimbas
    mal = results["malhadinha"]["gain_vs_R"]["S"]["crps"]
    gates["cacimbas"]["malhadinha_not_worse"] = mal[2] >= 0
    gates["cacimbas"]["G79"] = gates["cacimbas"]["G79"] and mal[2] >= 0
    (OUT_DIR / "summary.json").write_text(
        json.dumps({"results": results, "gates": gates}, indent=1, ensure_ascii=False)
    )
    print(render(results, gates))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["describe"], required=True)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    describe()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
