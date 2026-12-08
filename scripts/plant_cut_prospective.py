#!/usr/bin/env python
"""Served plant D+1 error by hour block x cut state, on the prospective holdout (descriptive).

    PYTHONPATH=src:scripts python scripts/plant_cut_prospective.py [--start 2026-10-13] [--out F]

Reads the locked logs (``data/forecasts/plants/D+1_*.parquet``), keeps what the model served
(``served_by`` primary or a fallback; the old-schema logs of 13-16/10 have no column and count
as served; the last-resort climatology is left out) and joins the realized generation, the ONS
``cut_mw`` and ``prev_mw`` of the forecast cache. "With cut" = cut above 1 % of the capacity
(the definition of ``pit_by_cut_state.py`` and H71); potential = y + cut. CI 95 % by bootstrap
of issue days (seed 0). ``prev_mw`` is the ONS's latest revision, published after our issue:
a contrast, never a reference. Nothing here is a verdict; it writes no docs/results file.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data.plants import PLANT_CACHE_DIR, load_plant_series, load_plants
from data.sources.ons import load_forecast_cache

FORECASTS = Path("data/forecasts/plants")
LAST_RESORT = "climatology"
CUT_FRAC = 0.01
FREE, CUT, ALL = "sem corte", "com corte", "todas"
BLOCKS = {0: "00-05", 1: "06-11", 2: "12-17", 3: "18-23"}
RAMP = "18-19 h"


def served_rows(folder: Path, plant_id: str, start: str = "2026-10-13") -> pd.DataFrame:
    """The plant's rows of every locked log issued from ``start``, without the climatology."""
    parts = []
    for path in sorted(folder.glob("D+1_*.parquet")):
        log = pd.read_parquet(path)
        log = log[log["plant_id"] == plant_id]
        served = (
            log["served_by"] if "served_by" in log else pd.Series("primary", log.index)
        )
        parts.append(log[served != LAST_RESORT])
    rows = pd.concat(parts, ignore_index=True)
    return rows[pd.to_datetime(rows["issue_date"]) >= pd.Timestamp(start)]


def _cell(g: pd.DataFrame, rng: np.random.Generator, boot: int) -> dict:
    day_mean = g.groupby("issue_date")["e"].mean()
    draws = [
        day_mean.sample(len(day_mean), replace=True, random_state=rng).mean()
        for _ in range(boot)
    ]
    return {
        "days": int(g["issue_date"].nunique()),
        "hours": len(g),
        "bias": float(g["e"].mean()),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
        "bias_potential": float((g["e"] - g["cut"]).mean()),
        "cut": float(g["cut"].mean()),
        "coverage": float(((g["y"] >= g["q10"]) & (g["y"] <= g["q90"])).mean()),
        "p_lt_q10": float((g["y"] < g["q10"]).mean()),
        "p_gt_q90": float((g["y"] > g["q90"]).mean()),
        "p_le_q50": float((g["y"] <= g["q50"]).mean()),
        "ons_bias": float((g["prev"] - g["y"]).mean()),
    }


def cut_table(  # noqa: PLR0913
    rows: pd.DataFrame,
    y: pd.Series,
    cut: pd.Series,
    prev: pd.Series | None,
    capacity: float,
    boot: int = 4000,
) -> pd.DataFrame:
    """Cells (block, state), (block, all), (all, all) and the 18-19 h ramp; hours without y out."""
    d = rows.copy()
    t = pd.DatetimeIndex(d["target_time"])
    d["y"] = y.reindex(t).to_numpy(float)
    d["cut"] = cut.reindex(t).fillna(0.0).to_numpy(float)
    d["prev"] = prev.reindex(t).to_numpy(float) if prev is not None else np.nan
    d = d[d["y"].notna()]
    hour = pd.DatetimeIndex(d["target_time"]).hour
    d["block"] = [BLOCKS[h // 6] for h in hour]
    d["state"] = np.where(d["cut"] > CUT_FRAC * capacity, CUT, FREE)
    d["e"] = d["q50"] - d["y"]
    rng = np.random.default_rng(0)
    out = {(ALL, ALL): _cell(d, rng, boot)}
    for b, g in d.groupby("block"):
        out[(b, ALL)] = _cell(g, rng, boot)
    for (b, s), g in d.groupby(["block", "state"]):
        out[(b, s)] = _cell(g, rng, boot)
    ramp = d[np.isin(hour, (18, 19))]
    if len(ramp):
        out[(RAMP, ALL)] = _cell(ramp, rng, boot)
    return pd.DataFrame.from_dict(out, orient="index").rename_axis(["block", "state"])


def render(tables: dict[str, pd.DataFrame], start: str) -> str:
    lines = [
        f"# Erro servido das usinas por bloco × corte (emissões de {start} em diante, sem a climatologia)",
        "",
    ]
    for plant, tab in tables.items():
        lines += [
            f"## {plant}",
            "",
            "| bloco | estado | dias | h | q50 − y MW [IC 95 %] | q50 − potencial MW | corte médio MW "
            "| cob. 80 % | P(y<q10) | P(y>q90) | P(y≤q50) | ONS − y MW |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for (b, s), r in tab.iterrows():
            lines.append(
                f"| {b} | {s} | {int(r.days)} | {int(r.hours)} | {r.bias:+.2f} [{r.lo:+.2f}; {r.hi:+.2f}] "
                f"| {r.bias_potential:+.2f} | {r.cut:.2f} | {r.coverage:.3f} | {r.p_lt_q10:.3f} "
                f"| {r.p_gt_q90:.3f} | {r.p_le_q50:.3f} | {r.ons_bias:+.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2026-10-13")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    tables = {}
    for plant in load_plants():  # Cacimbas first, as config/plants.toml
        cache = load_forecast_cache(plant.id)
        tables[plant.id] = cut_table(
            served_rows(FORECASTS, plant.id, args.start),
            load_plant_series(plant, PLANT_CACHE_DIR).astype(float),
            cache["cut_mw"].astype(float),
            cache["prev_mw"].astype(float) if "prev_mw" in cache else None,
            float(plant.capacity_mw),
        )
    text = render(tables, args.start)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
