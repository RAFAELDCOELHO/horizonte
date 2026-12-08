#!/usr/bin/env python
"""The night update (H68, 20:30 BRT) against the ONS ``val_programado`` in the standard
definition: NMAE in % of the capacity at the time, by cut state, issue year 2026 (out of
the 2025 choice of the frozen weights). Descriptive, no verdict: part of
``docs/results/external_benchmark.md`` ("Mesmo horário de informação").

    NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments \
        python scripts/experiments/night_vs_ons.py

Inputs (local only): the production D+1 cache (``y`` and the 13:00 q0.5), the night seed
``data/operational/night/seed_ne_<tech>.parquet`` (C's q0.5 with the frozen weights) and
the ONS series and cut of ``standard_metrics.ne_ons``.
"""

# ruff: noqa: E501
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import standard_metrics as sm

ROOT = Path(__file__).resolve().parents[2]
PREDS = "data/processed/operational_d1_preds_{tech}_b_mnwp.parquet"
NIGHT = "data/operational/night/seed_ne_{tech}.parquet"
YEAR = 2026
N_BOOT = 2000


def block_ci(diff: np.ndarray, days: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95 % CI of the mean of ``diff`` by bootstrap of contiguous 7-issue-day blocks."""
    ud = np.unique(days)
    blocks = [
        np.flatnonzero(np.isin(days, ud[i : i + 7])) for i in range(0, len(ud), 7)
    ]
    rng = np.random.default_rng(seed)
    means = [
        diff[
            np.concatenate(
                [blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]
            )
        ].mean()
        for _ in range(N_BOOT)
    ]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def series(tech: str) -> list[str]:
    p = pd.read_parquet(ROOT / PREDS.format(tech=tech))
    c = pd.read_parquet(ROOT / NIGHT.format(tech=tech))
    for d in (p, c):
        d["issue_date"] = pd.to_datetime(d["issue_date"]).dt.date.astype(str)
    m = p.merge(
        c[["issue_date", "hour", "q0.5"]].rename(columns={"q0.5": "night"}),
        on=["issue_date", "hour"],
    )
    tt = pd.to_datetime(m["target_time"])
    if tt.dt.tz is None:
        tt = tt.dt.tz_localize("America/Fortaleza")
    ons, cut, _ = sm.ne_ons(tech)
    prog = ons.reindex(tt)["prog"].to_numpy()
    cap = sm.siga_capacity(tt, tech)
    state = sm.cut_state(cut.reindex(tt).to_numpy(), cap)
    y, night, p13 = m["y"].to_numpy(), m["night"].to_numpy(), m["q0.5"].to_numpy()
    issue = pd.to_datetime(m["issue_date"])
    ok = np.isfinite(y) & np.isfinite(prog) & np.isfinite(night)
    ok &= (issue.dt.year == YEAR).to_numpy()
    if tech == "sol":
        ok &= tt.dt.hour.between(6, 17).to_numpy()  # sun hours, as standard_metrics
    days = issue.dt.date.to_numpy()
    lines = []
    for label, mask in (
        ("todas", ok),
        ("sem corte", ok & (state == "sem")),
        ("com corte", ok & (state == "com")),
    ):

        def nmae(f: np.ndarray, mask: np.ndarray = mask) -> float:
            return float(100 * np.mean(np.abs(y[mask] - f[mask]) / cap[mask]))

        diff = (np.abs(y - night) - np.abs(y - prog)) / cap * 100
        lo, hi = block_ci(diff[mask], days[mask])
        lines.append(
            f"| {tech} | {label} | {int(mask.sum())} | {nmae(p13):.2f} | {nmae(night):.2f} "
            f"| {nmae(prog):.2f} | {diff[mask].mean():+.2f} [{lo:+.2f}; {hi:+.2f}] |"
        )
    return lines


def main() -> int:
    sm._forbid_network()
    print(
        "| série | horas | n | 13:00 (P) | noite (C) | ONS prog | noite − prog (pp) [IC 95 %] |"
    )
    print("|---|---|---|---|---|---|---|")
    for tech in ("eol", "sol"):
        print("\n".join(series(tech)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
