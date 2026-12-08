#!/usr/bin/env python
"""H140: M's weight by the ONS planned-cut regime of D. Pre-registration (text only,
committed before this code): ``docs/results/ne_c9_a_blend_regime.md``.

    OMP_NUM_THREADS=1 NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments \\
        nice -n 15 .venv/bin/python scripts/experiments/ne_c9_a_blend_regime.py

Regime from ``plan_ser_dia`` of NE wind (the plan of D, known at D 13:00), tau = its
2025 median; w per regime from the single-weight arms M_w on 2025; R and the
shuffled-label placebo Rp through H129's delivery; gate G140 on 2026. Writes the JSON;
the doc's result section is written by hand from it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import ne_c9_a_blend as h129
import ne_ifs_ens as ens
import ne_points_linear_qr as h122
import ne_wind_points_plan as h100
import ne_wind_union as union
import numpy as np
import pandas as pd
import plan_cut_state as plan
from algo_gate import block_skill_ci, jsonable
from ne_m_season_bias import circular_skill_ci

from evaluation.probabilistic import crps_dense_per_obs, pit_uniformity, pit_values

OUT = h129.ROOT / "data" / "processed" / "ne_c9_a_blend_regime.json"
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
W_M = 0.5
REGIMES = ("alto", "baixo")
NO_PLAN = "sem plano"
COVERAGE = (0.78, 0.82)
CUT_FRAC = 0.01  # realized cut > 1 % of capacity (standard_metrics.cut_state)
H129_CRPS_2026 = {"A": 942.8, "M": 843.2}
H129_TOL = 0.05


def regimes(signal: pd.Series, tau: float) -> pd.Series:
    """Per issue day: ``alto`` if the signal > tau, ``baixo`` if <= tau, ``sem plano``
    if it is NaN (no valid plan file)."""
    out = np.where(signal > tau, "alto", "baixo")
    return pd.Series(np.where(signal.isna(), NO_PLAN, out), index=signal.index)


def tau_2025(signal: pd.Series) -> float:
    """The median of the signal over the 2025 issue days (no y involved)."""
    idx = pd.DatetimeIndex(signal.index)
    return float(signal[(idx >= h129.DEV[0]) & (idx <= h129.DEV[1])].median())


def shuffled(labels: pd.Series, seed: int = 0) -> pd.Series:
    """Placebo labels: one permutation of the days with a plan, seed 0."""
    has = labels[labels != NO_PLAN]
    perm = np.random.default_rng(seed).permutation(len(has))
    out = labels.copy()
    out[has.index] = has.to_numpy()[perm]
    return out


def pick_w(crps: dict[float, float]) -> float:
    """Smallest CRPS rounded to the 4th decimal; a tie goes to the w closest to 0.5,
    then to the smaller one."""
    return min(
        sorted(crps, key=lambda w: (abs(w - W_M), w)), key=lambda w: round(crps[w], 4)
    )


def blend_rows(a: pd.DataFrame, c: pd.DataFrame, w: np.ndarray) -> pd.DataFrame:
    """``w * c + (1 - w) * a`` per row and raw quantile, sorted across the levels."""
    if (
        not a[h129.KEYS]
        .reset_index(drop=True)
        .equals(c[h129.KEYS].reset_index(drop=True))
    ):
        raise ValueError("the two raw arms are not on the same rows")
    w = np.asarray(w, float)[:, None]
    q = w * c[h129.LEVELS].to_numpy(float) + (1.0 - w) * a[h129.LEVELS].to_numpy(float)
    out = a.copy()
    out[h129.LEVELS] = np.sort(q, axis=1)
    return out


def row_weights(issue: pd.Series, labels: pd.Series, w: dict[str, float]) -> np.ndarray:
    lab = pd.DatetimeIndex(issue).map(labels).to_numpy()
    return np.array([w.get(x, W_M) for x in lab], float)


def gate(res: dict[str, Any]) -> dict[str, Any]:
    if not res["structure"]:
        return {"items": {}, "label": "sem estrutura em 2025 (portão não roda)"}
    g = res["gate"]
    items = {
        "1_crps_R_vs_M": g["R_M"][1] > 0,
        "2_R_vs_placebo": g["R_Rp"][1] > 0,
        "3_no_target_month_worse": all(v[2] >= 0 for v in g["months"].values()),
        "4_coverage": COVERAGE[0] <= g["cover"]["R"] <= COVERAGE[1],
        "5_integrity": all(res["integrity"].values()),
    }
    if all(items.values()):
        label = "candidata a sombra"
    elif g["R_M"][2] < 0:
        label = "rejeitada"
    else:
        label = "inconclusiva"
    return {"items": {k: bool(v) for k, v in items.items()}, "label": label}


def score(
    rows: dict[str, dict], days: np.ndarray, labels: pd.Series, tau: float,
    w: dict[str, float], cut: np.ndarray | None,
) -> dict[str, Any]:  # fmt: skip
    """``rows``: aligned delivered arms (A, C9, M, M_w for w in W_GRID, R, Rp);
    ``labels``: regime per issue day; ``cut``: realized cut state per row or None."""
    y = rows["A"]["y"]
    dd = pd.DatetimeIndex(days)
    dev = (dd >= h129.DEV[0]) & (dd <= h129.DEV[1])
    gt = (dd >= h129.GATE[0]) & (dd <= h129.GATE[1])
    reg = dd.map(labels).to_numpy()
    crps = {k: crps_dense_per_obs(y, v["dense"]) for k, v in rows.items()}
    tt = pd.DatetimeIndex(rows["A"]["target_time"])
    month = (
        tt.tz_localize(None).to_period("M") if tt.tz is not None else tt.to_period("M")
    )

    def skill(a: str, r: str, s: np.ndarray) -> list[float]:
        return list(block_skill_ci(crps[a][s], crps[r][s], days[s]))

    g: dict[str, Any] = {
        "crps": {k: float(crps[k][gt].mean()) for k in ("A", "C9", "M", "R", "Rp")},
        "R_M": skill("R", "M", gt),
        "R_Rp": skill("R", "Rp", gt),
        "R_A": skill("R", "A", gt),
        "cover": {
            k: float(
                np.mean((y[gt] >= rows[k]["lo"][gt]) & (y[gt] <= rows[k]["hi"][gt]))
            )
            for k in ("A", "M", "R")
        },
        "below_q50": {
            k: float(np.mean(y[gt] <= rows[k]["q50"][gt])) for k in ("A", "M", "R")
        },
        "months": {
            str(p): circular_skill_ci(crps["R"][s], crps["M"][s], days[s])
            for p in sorted(set(month[gt]))
            if (s := gt & (month == p)).any()
        },
        "by_regime": {
            r: {
                "n_days": int(len(np.unique(days[gt & (reg == r)]))),
                "crps": {
                    k: float(crps[k][gt & (reg == r)].mean())
                    for k in ("A", "C9", "M", "R")
                },
                "below_q50": {
                    k: float(
                        np.mean(y[gt & (reg == r)] <= rows[k]["q50"][gt & (reg == r)])
                    )
                    for k in ("A", "M", "R")
                },
            }
            for r in REGIMES
            if (gt & (reg == r)).any()
        },
    }
    if len(np.unique(days[gt])) >= 7:
        g["ks"] = {
            k: float(pit_uniformity(pit_values(y[gt], rows[k]["dense"][gt]), days[gt],
                                    levels=h129.PIT_LEVELS)["ks"])
            for k in ("M", "R")
        }  # fmt: skip
    if cut is not None:
        g["by_realized_cut"] = {
            s: skill("R", "M", gt & (cut == s))
            for s in ("com", "sem")
            if (gt & (cut == s)).any()
        }
    shares = {
        yr: {r: float(np.mean(labels[(pd.DatetimeIndex(labels.index).year == yr)] == r))
             for r in (*REGIMES, NO_PLAN)}
        for yr in (2025, 2026)
    }  # fmt: skip
    return {
        "n_hours": int(len(y)),
        "dev_days": int(len(np.unique(days[dev]))),
        "gate_days": int(len(np.unique(days[gt]))),
        "tau": tau,
        "regime_share": shares,
        "w": w,
        "structure": w["alto"] != w["baixo"],
        "gate": g,
    }


def choose(
    rows: dict[str, dict], days: np.ndarray, labels: pd.Series
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """w per regime from the single-weight arms on the 2025 rows of that regime."""
    y = rows["A"]["y"]
    dd = pd.DatetimeIndex(days)
    dev = (dd >= h129.DEV[0]) & (dd <= h129.DEV[1])
    reg = dd.map(labels).to_numpy()
    grid = {
        r: {
            w: float(crps_dense_per_obs(y[s], rows[f"M{w}"]["dense"][s]).mean())
            for w in W_GRID
        }
        for r in REGIMES
        if (s := dev & (reg == r)).any()
    }
    return {r: pick_w(v) for r, v in grid.items()}, grid


def _head() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def main() -> int:
    import standard_metrics as sm

    if os.environ.get("NEML_NWP_OFFLINE") != "1":
        raise SystemExit("run with NEML_NWP_OFFLINE=1 (local caches only)")
    info: dict[str, Any] = {
        "load_start": [round(x, 2) for x in os.getloadavg()],
        "code_sha": _head(),
    }
    world, _ = h100.real_world()  # offline: refuses the network
    frame, feats_a = world.frame_a, world.feats_a
    feats_p = [c for c in feats_a if "_idx_" not in c]
    raw_p, raw_a = pd.read_parquet(ens.CACHE_P), pd.read_parquet(union.POINTS_A)
    for name, raw, feats in (("P", raw_p, feats_p), ("A", raw_a, feats_a)):
        check = h122.check_cache(raw, frame, feats)
        if not check["ok"]:
            raise SystemExit(f"the stored {name} does not match H50's frame: {check}")
    c9 = h122.qr_raw(frame, pd.read_parquet(h129.C9_CACHE))
    a = raw_a[c9.columns.intersection(raw_a.columns)][list(c9.columns)]
    c9_past = h129.lagged(c9)
    keep = c9_past[h129.LEVELS].notna().all(axis=1).to_numpy()
    # the regime signal: plan_ser_dia of NE wind, the plan of D (one value per day)
    issue_days = sorted(pd.DatetimeIndex(a["issue_date"]).unique())
    cols, _ = plan.plan_columns(issue_days, {"ne_eol": world.series})
    signal = (
        cols["ne_eol"]
        .drop_duplicates("issue_date")
        .set_index("issue_date")["plan_ser_dia"]
    )
    tau = tau_2025(signal)
    labels = regimes(signal, tau)
    raws: dict[str, pd.DataFrame] = {
        "P": raw_p, "A": raw_a, "C9": c9,
        "Mp": h129.blend(a[keep], c9_past[keep], W_M),
        **{f"M{w}": h129.blend(a, c9, w) for w in W_GRID},
    }  # fmt: skip
    arms = {
        k: ens.deliver(r.reset_index(drop=True), world.capacity)
        for k, r in raws.items()
    }
    rows = union.align(arms)
    days = rows.pop("_keys")["day"]
    w, grid = choose(rows, days, labels)  # 2025 only, before R exists
    if w.get("alto") != w.get("baixo"):
        for name, lab in (("R", labels), ("Rp", shuffled(labels))):
            raws[name] = blend_rows(a, c9, row_weights(a["issue_date"], lab, w))
            arms[name] = ens.deliver(raws[name].reset_index(drop=True), world.capacity)
        # integrity: R with both weights at 0.5 is M bit for bit
        half = row_weights(a["issue_date"], labels, dict.fromkeys(REGIMES, W_M))
        r05 = blend_rows(a, c9, half).reset_index(drop=True)
        arms["R05"] = ens.deliver(r05, world.capacity)
    n_choice = len(days)
    rows = union.align(arms)
    days = rows.pop("_keys")["day"]
    info["rows_same_after_R"] = len(days) == n_choice
    series, cut_mw, _ = sm.ne_ons("eol")
    tt = pd.DatetimeIndex(rows["A"]["target_time"])
    cut_h = cut_mw[~cut_mw.index.duplicated()].reindex(tt).to_numpy(float)
    cap = pd.Series(days).map(world.capacity).to_numpy(float)
    cut = np.where(
        np.isnan(cut_h), "desconhecido", np.where(cut_h > CUT_FRAC * cap, "com", "sem")
    )
    rows["M"] = rows[f"M{W_M}"]
    if "R" not in rows:
        res = {"tau": tau, "w": w, "grid_2025": grid, "structure": False}
    else:
        res = score(rows, days, labels, tau, w, cut)
        res["grid_2025"] = grid
        gt = (pd.DatetimeIndex(days) >= h129.GATE[0]) & (
            pd.DatetimeIndex(days) <= h129.GATE[1]
        )
        y = rows["A"]["y"]

        def matches(k: str) -> bool:
            got = crps_dense_per_obs(y[gt], rows[k]["dense"][gt]).mean()
            return bool(abs(got - H129_CRPS_2026[k]) < H129_TOL)

        same = [
            np.array_equal(rows["R05"][k], rows["M"][k], equal_nan=True)
            for k in ("q50", "lo", "hi", "dense")
        ]
        res["integrity"] = {
            "A_matches_H129": matches("A"),
            "M_matches_H129": matches("M"),
            "R05_is_M": all(same),
        }
    res["decision"] = gate(res)
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    OUT.write_text(
        json.dumps(jsonable({"results": res, "info": info}), indent=1, default=float)
    )
    print(
        json.dumps(
            jsonable({k: res.get(k) for k in ("tau", "w", "decision")}),
            indent=1,
            default=float,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
