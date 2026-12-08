#!/usr/bin/env python
"""H137: is M's gain over A (H129) more than widening A alone? Pre-registration (text
only, committed before this code): ``docs/results/ne_c9_a_blend_widen.md``.

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \\
        .venv/bin/python scripts/experiments/ne_c9_a_blend_widen.py

The arms and rows are H129's (its caches and ``ne_ifs_ens.deliver``, w = 0.5 fixed);
the control S_s rescales A's delivered 99-level grid around its own median, s from a
fixed grid by the 2025 CRPS, then gate G137 on 2026. Writes the JSON only; the doc's
result section is written by hand from it.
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
from algo_gate import block_skill_ci, jsonable

from evaluation.probabilistic import crps_dense_per_obs, pit_uniformity, pit_values

OUT = h129.ROOT / "data" / "processed" / "ne_c9_a_blend_widen.json"
W = 0.5  # H129's weight, not re-chosen
S_GRID = (0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50, 1.75, 2.00)
I10, I50, I90 = 9, 49, 89  # levels 0.10 / 0.50 / 0.90 of the 99-level grid
H129_CRPS_2026 = {"A": 942.8, "M": 843.2}  # published, rounded to 0.1 MW
H129_TOL = 0.05


def widen(dense: np.ndarray, s: float, cap: np.ndarray) -> np.ndarray:
    """``m + s (q - m)`` per row, m = the grid's level 0.50, clipped to [0, cap]."""
    m = dense[:, I50 : I50 + 1]
    return np.clip(m + s * (dense - m), 0.0, np.asarray(cap, float)[:, None])


def pick_s(crps_2025: dict[float, float]) -> float:
    """Smallest 2025 CRPS rounded to the 4th decimal of MW; a tie goes to the s
    closest to 1 (at equal distance, the smaller one)."""
    return min(
        sorted(crps_2025, key=lambda s: (abs(s - 1), s)),
        key=lambda s: round(crps_2025[s], 4),
    )


def ks(y: np.ndarray, dense: np.ndarray, days: np.ndarray) -> float:
    return float(
        pit_uniformity(pit_values(y, dense), days, levels=h129.PIT_LEVELS)["ks"]
    )


def gate(res: dict[str, Any]) -> dict[str, Any]:
    g = res["gate"]
    items = {
        "1_crps_M_vs_S": g["M_S"][1] > 0,
        "2_ks_M_lower": g["ks"]["M"] < g["ks"]["S"],
        "3_integrity": all(res["integrity"].values()),
    }
    if all(items.values()):
        label = "o ganho de M não é só alargamento"
    elif g["M_S"][2] < 0:
        label = "alargamento explica o ganho de M"
    else:
        label = "não separado"
    return {"items": {k: bool(v) for k, v in items.items()}, "label": label}


def evaluate(
    rows: dict[str, dict], days: np.ndarray, cap: np.ndarray
) -> dict[str, Any]:
    """``rows``: H129's aligned arms A and M (``y``, ``q50``, ``lo``, ``hi``,
    ``dense``); ``cap``: the SIGA capacity of each row's issue day."""
    y = rows["A"]["y"]
    dd = pd.DatetimeIndex(days)
    dev = (dd >= h129.DEV[0]) & (dd <= h129.DEV[1])
    gt = (dd >= h129.GATE[0]) & (dd <= h129.GATE[1])
    crps_a = crps_dense_per_obs(y, rows["A"]["dense"])
    crps_m = crps_dense_per_obs(y, rows["M"]["dense"])
    # s* from 2025 only: 2026 of any S_s is computed after this line
    grid_2025 = {
        s: float(
            crps_dense_per_obs(
                y[dev], widen(rows["A"]["dense"][dev], s, cap[dev])
            ).mean()
        )
        for s in S_GRID
    }
    s_star = pick_s(grid_2025)
    dense_s = widen(rows["A"]["dense"], s_star, cap)
    crps_s = crps_dense_per_obs(y, dense_s)
    d1 = widen(rows["A"]["dense"], 1.0, cap)
    integrity = {
        "S1_is_A": bool(
            np.array_equal(d1, np.clip(rows["A"]["dense"], 0.0, cap[:, None]))
        ),
        "A_matches_H129": abs(crps_a[gt].mean() - H129_CRPS_2026["A"]) < H129_TOL,
        "M_matches_H129": abs(crps_m[gt].mean() - H129_CRPS_2026["M"]) < H129_TOL,
    }
    dense = {"A": rows["A"]["dense"], "S": dense_s, "M": rows["M"]["dense"]}
    crps = {"A": crps_a, "S": crps_s, "M": crps_m}

    def period(sel: np.ndarray) -> dict[str, Any]:
        def skill(a: str, r: str) -> list[float]:
            return list(block_skill_ci(crps[a][sel], crps[r][sel], days[sel]))

        out: dict[str, Any] = {
            "crps": {k: float(v[sel].mean()) for k, v in crps.items()},
            "M_S": skill("M", "S"),
            "S_A": skill("S", "A"),
            "M_A": skill("M", "A"),
            "cover": {
                k: float(np.mean((y[sel] >= d[sel, I10]) & (y[sel] <= d[sel, I90])))
                for k, d in dense.items()
            },
            "width_mw": {
                k: float(np.mean(d[sel, I90] - d[sel, I10])) for k, d in dense.items()
            },
            "below_q50": {
                k: float(np.mean(y[sel] <= d[sel, I50])) for k, d in dense.items()
            },
        }
        if len(np.unique(days[sel])) >= 7:
            out["ks"] = {k: ks(y[sel], d[sel], days[sel]) for k, d in dense.items()}
        out["share_of_M_gain"] = (
            out["S_A"][0] / out["M_A"][0] if out["M_A"][0] else None
        )
        return out

    res: dict[str, Any] = {
        "n_hours": int(len(y)),
        "dev_days": int(len(np.unique(days[dev]))),
        "gate_days": int(len(np.unique(days[gt]))),
        "grid_2025": {str(s): v for s, v in grid_2025.items()},
        "s_star": s_star,
        "integrity": integrity,
        "dev": period(dev),
        "gate": period(gt),
    }
    res["decision"] = gate(res)
    # descriptive, after the gate: 2026 CRPS of every s of the grid
    res["grid_2026"] = {
        str(s): float(
            crps_dense_per_obs(y[gt], widen(rows["A"]["dense"][gt], s, cap[gt])).mean()
        )
        for s in S_GRID
    }
    return res


def _head() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def main() -> int:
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
    # H129's rows: the align of P, A, C9, M and Mp (Mp drops the days without D-7)
    raws = {
        "P": raw_p,
        "A": raw_a,
        "C9": c9,
        "M": h129.blend(a, c9, W),
        "Mp": h129.blend(a[keep], c9_past[keep], W),
    }
    arms = {
        k: ens.deliver(r.reset_index(drop=True), world.capacity)
        for k, r in raws.items()
    }
    rows = union.align(arms)
    keys = rows.pop("_keys")
    days = keys["day"]
    cap = pd.Series(days).map(world.capacity).to_numpy(float)
    res = evaluate(rows, days, cap)
    info["load_end"] = [round(x, 2) for x in os.getloadavg()]
    OUT.write_text(
        json.dumps(jsonable({"results": res, "info": info}), indent=1, default=float)
    )
    print(
        json.dumps(
            jsonable(
                {
                    "decision": res["decision"],
                    "s_star": res["s_star"],
                    "gate": res["gate"],
                }
            ),
            indent=1,
            default=float,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
