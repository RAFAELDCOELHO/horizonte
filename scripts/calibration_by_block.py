#!/usr/bin/env python
"""Descriptive calibration of the locked D+1 logs per series x 6-h block.

For Cacimbas, Malhadinha, the NE wind and the NE solar (daylight hours only,
``clearsky_ghi > 0``, like the scoreboard's coverage): coverage of the published
q10-q90 band (ideal 0.80), P(y <= q50) (ideal 0.50) and the two tails, y < q10 and
y >= q90 (ideal 0.10 each), with 95 % percentile CIs from a bootstrap over issue days
(hours of one day are not independent). Issues served by the last-resort climatology
are left out and listed: they are not the model's quantiles.

Read-only and descriptive: no verdict, no Holm family, nothing for the site. With
~13 issue days the percentile bootstrap is too narrow and ~20 cells are read at
once; a cell whose CI misses the ideal is a lead, not a finding.

    PYTHONPATH=src:scripts python scripts/calibration_by_block.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from forecast_daily import FORECAST_DIR
from operational_d1 import LAST_RESORT, ONS_STORE

from data.plants import PLANT_CACHE_DIR, load_plant_series, load_plants
from evaluation.prospective import join_realized

ORDER = ["cacimbas", "malhadinha", "eol", "sol"]
N_BOOT = 2000


def day_bootstrap(
    part: pd.DataFrame, col: str, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """``n_boot`` shares of ``col`` (0/1 per hour), resampling whole issue days."""
    g = part.groupby("issue_date")[col].agg(["sum", "count"])
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    return g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)


def last_resort_days(joined: pd.DataFrame) -> list[str]:
    if "served_by" not in joined.columns:
        return []
    clim = joined.loc[joined["served_by"] == LAST_RESORT, ["s", "issue_date"]]
    return [
        f"{s} {d:%Y-%m-%d}" for s, d in clim.drop_duplicates().itertuples(index=False)
    ]


def block_table(
    joined: pd.DataFrame, *, n_boot: int = N_BOOT, seed: int = 0
) -> pd.DataFrame:
    """One row per series (``s``) x 6-h block and per series overall ("todas")."""
    rng = np.random.default_rng(seed)
    j = joined.dropna(subset=["y", "q10", "q50", "q90"])
    if "served_by" in j.columns:
        j = j[j["served_by"] != LAST_RESORT]
    j = j[(j["s"] != "sol") | (j["clearsky_ghi"] > 0)]
    j = j.assign(
        cov=((j["y"] >= j["q10"]) & (j["y"] <= j["q90"])).astype(float),
        le50=(j["y"] <= j["q50"]).astype(float),
        below_q10=(j["y"] < j["q10"]).astype(float),
        above_q90=(j["y"] >= j["q90"]).astype(float),
        block=(j["hour"] // 6) * 6,
    )
    rows = []
    for s in sorted(j["s"].unique(), key=lambda s: (ORDER + [s]).index(s)):
        js = j[j["s"] == s]
        cells = [(f"{b:02d}–{b + 5:02d} h", p) for b, p in js.groupby("block")]
        for label, part in [*cells, ("todas", js)]:
            row = {
                "s": s,
                "block": label,
                "days": part["issue_date"].nunique(),
                "hours": len(part),
            }
            for col in ("cov", "le50"):
                lo, hi = np.percentile(
                    day_bootstrap(part, col, n_boot, rng), [2.5, 97.5]
                )
                row |= {col: part[col].mean(), f"{col}_lo": lo, f"{col}_hi": hi}
            row |= {c: part[c].mean() for c in ("below_q10", "above_q90")}
            rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    lines = [
        "| série | bloco | dias | h | cob. 80 % [IC] | P(y≤q50) [IC] | y<q10 | y≥q90 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples(index=False):
        lines.append(
            f"| {r.s} | {r.block} | {r.days} | {r.hours} | "
            f"{r.cov:.2f} [{r.cov_lo:.2f}; {r.cov_hi:.2f}] | "
            f"{r.le50:.2f} [{r.le50_lo:.2f}; {r.le50_hi:.2f}] | "
            f"{r.below_q10:.2f} | {r.above_q90:.2f} |"
        )
    return "\n".join(lines)


def load_joined(
    forecast_dir: Path = FORECAST_DIR, store: Path = ONS_STORE
) -> pd.DataFrame:
    plants = load_plants()
    f = pd.concat(
        pd.read_parquet(p)
        for p in sorted((forecast_dir / "plants").glob("D+1_*.parquet"))
    )
    real = {
        p.id: load_plant_series(p, PLANT_CACHE_DIR).astype(float).dropna()
        for p in plants
    }
    jp = join_realized(f, real, key="plant_id").rename(columns={"plant_id": "s"})
    f = pd.concat(
        pd.read_parquet(p) for p in sorted(forecast_dir.glob("D+1_*.parquet"))
    )
    ons = pd.read_parquet(store).set_index("timestamp")
    jn = join_realized(f, {t: ons[f"ne_{t}"].dropna() for t in ("sol", "eol")})
    return pd.concat([jp, jn.assign(s=jn["tech"])], ignore_index=True)


def main() -> int:
    joined = load_joined()
    print(to_markdown(block_table(joined)))
    out = last_resort_days(joined) or "nenhuma"
    print(f"\nFora da tabela (climatologia do último recurso): {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
