#!/usr/bin/env python
"""Sunrise/sunset coverage of the 80 % solar D+1 interval (read-only study).

Runs the production calibrator and a few candidate fixes through the leak-free
``models.d1.conformalize`` loop on the cached walk-forward predictions and
prints coverage / width per hour and per month. Nothing is written.

    PYTHONPATH=src:scripts python scripts/experiments/sunrise_coverage.py
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from operational_d1 import (
    ACI_GAMMA,
    ALPHA,
    CONFORMAL_WINDOW,
    TEST_START,
    load_capacity_reference,
    make_calibrator,
)

from data.config import Settings
from models.d1 import conformalize

EDGE = (5, 6, 7, 17, 18)
LONG_WINDOW_HOURS = (5, 6, 17, 18)
MIN_CELL = 30  # scores a (hour × clear-sky) cell needs before it is trusted


class KeyedMedian:
    """MondrianMedian + ACI with a custom cell key, score scale and window.

    Cell without ``MIN_CELL`` scores falls back to the plain hour window (same
    as production), so sparse cells never produce unbounded intervals.
    """

    def __init__(
        self,
        key: Callable[[pd.DataFrame], np.ndarray] | None = None,
        scale: Callable[[pd.DataFrame], np.ndarray] | None = None,
        window: Callable[[int], int] = lambda hour: CONFORMAL_WINDOW,
    ) -> None:
        self._key = key or (lambda r: r["hour"].to_numpy(int))
        self._scale = scale or (lambda r: np.ones(len(r)))
        self._window = window
        self._cell: dict[int, deque[float]] = {}
        self._hour: dict[int, deque[float]] = {}
        self._alpha: dict[int, float] = {}
        self.miscoverage = 2 * ALPHA

    def _push(self, store: dict, k: int, hour: int, value: float) -> None:
        store.setdefault(k, deque(maxlen=self._window(hour))).append(value)

    def update(self, rows: pd.DataFrame) -> None:
        keys, hours = self._key(rows), rows["hour"].to_numpy(int)
        y, med = rows["y"].to_numpy(float), rows["q0.5"].to_numpy(float)
        lo, hi = rows["conf_lo"].to_numpy(float), rows["conf_hi"].to_numpy(float)
        res = (y - med) / self._scale(rows)
        for k, h, v, a, b, r in zip(keys, hours, y, lo, hi, res, strict=True):
            if not np.isnan(v) and not np.isnan(a):
                self._alpha[k] = self._alpha.get(k, self.miscoverage) + ACI_GAMMA * (
                    self.miscoverage - float(v < a or v > b)
                )
            if not np.isnan(r):
                self._push(self._cell, int(k), int(h), float(r))
                self._push(self._hour, int(h), int(h), float(r))

    def _offsets(self, k: int, hour: int) -> tuple[float, float]:
        win = self._cell.get(k)
        if win is None or len(win) < MIN_CELL:
            win = self._hour.get(hour)
        if not win:
            return float("nan"), float("nan")
        ranked, n = np.sort(np.fromiter(win, float)), len(win)
        a = float(np.clip(self._alpha.get(k, self.miscoverage), 1e-9, 1.0))
        k_lo, k_hi = int(np.floor((n + 1) * a / 2)), int(np.ceil((n + 1) * (1 - a / 2)))
        return (
            float(ranked[k_lo - 1]) if k_lo >= 1 else -np.inf,
            float(ranked[k_hi - 1]) if k_hi <= n else np.inf,
        )

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        keys, hours = self._key(rows), rows["hour"].to_numpy(int)
        off = np.array(
            [self._offsets(int(k), int(h)) for k, h in zip(keys, hours, strict=True)]
        )
        s, med = self._scale(rows), rows["q0.5"].to_numpy(float)
        lo = np.minimum(med + off[:, 0] * s, med)
        hi = np.maximum(med + off[:, 1] * s, med)
        lo = np.where(np.isnan(lo), np.nan, np.clip(lo, 0.0, None))
        return lo, np.fmax(hi, lo)


def _cs_bin(rows: pd.DataFrame) -> np.ndarray:
    """hour*10 + clear-sky band (W/m² at the hour's midpoint: 0, ≤50, ≤200, >200)."""
    band = np.digitize(rows["clearsky_ghi"].to_numpy(float), [1e-9, 50.0, 200.0])
    return rows["hour"].to_numpy(int) * 10 + band


def _spread(rows: pd.DataFrame) -> np.ndarray:
    """Model's own q10–q90 width (MW), floored so the score stays finite."""
    return np.maximum(rows["q0.9"].to_numpy(float) - rows["q0.1"].to_numpy(float), 1.0)


CANDIDATES: dict[str, Callable[[], Any]] = {
    "base (mondrian_median_aci)": lambda: make_calibrator("mondrian_median_aci"),
    "A hour x clear-sky band": lambda: KeyedMedian(key=_cs_bin),
    "B spread-normalised score": lambda: KeyedMedian(scale=_spread),
    "C window 120 at edge hours": lambda: KeyedMedian(
        window=lambda h: 120 if h in LONG_WINDOW_HOURS else CONFORMAL_WINDOW
    ),
    "D = A + B": lambda: KeyedMedian(key=_cs_bin, scale=_spread),
    "E = B at hours 5,6 only (production)": lambda: make_calibrator(
        "mondrian_median_aci_sunrise"
    ),
}


def run(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for name, make in CANDIDATES.items():
        c = conformalize(raw, make())
        c = c[(c["issue_date"] >= TEST_START) & c["y"].notna() & c["conf_lo"].notna()]
        out[name] = c.assign(
            covered=(c["y"] >= c["conf_lo"]) & (c["y"] <= c["conf_hi"]),
            width=c["conf_hi"] - c["conf_lo"],
            below=c["y"] < c["conf_lo"],
            above=c["y"] > c["conf_hi"],
            month=c["issue_date"].dt.month,
        )
    return out


def summary(runs: dict[str, pd.DataFrame], capacity: float) -> pd.DataFrame:
    rows = []
    for name, c in runs.items():
        day = c[c["clearsky_ghi"] > 0]
        edge_ok = [abs(c[c["hour"] == h]["covered"].mean() - 0.8) <= 0.02 for h in EDGE]
        rows.append(
            {
                "method": name,
                "day cover": day["covered"].mean(),
                "day width %cap": day["width"].mean() / capacity * 100,
                "edge hours in 0.80±0.02": f"{sum(edge_ok)}/{len(EDGE)}",
                "finite": bool(np.isfinite(c["width"]).all()),
                "n": len(c),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def by_hour(runs: dict[str, pd.DataFrame], hours: tuple[int, ...]) -> pd.DataFrame:
    cells = {}
    for name, c in runs.items():
        g = c[c["hour"].isin(hours)].groupby("hour")
        official = c[(c["clearsky_ghi"] > 0) & c["hour"].isin(hours)].groupby("hour")
        cells[(name, "cover (all rows)")] = g["covered"].mean()
        cells[(name, "cover (cs>0)")] = official["covered"].mean()
        cells[(name, "width MW")] = g["width"].mean()
    cells[("-", "n all")] = next(iter(runs.values())).groupby("hour").size()
    cells[("-", "n cs>0")] = (
        next(iter(runs.values())).query("clearsky_ghi > 0").groupby("hour").size()
    )
    return pd.DataFrame(cells).loc[list(hours)]


def by_month(runs: dict[str, pd.DataFrame], hour: int) -> pd.DataFrame:
    cells = {}
    for name, c in runs.items():
        h = c[c["hour"] == hour].groupby("month")
        cells[(name, "cover")] = h["covered"].mean()
        cells[(name, "width")] = h["width"].mean()
    first = next(iter(runs.values()))
    h = first[first["hour"] == hour].groupby("month")
    cells[("-", "y mean")] = h["y"].mean()
    cells[("-", "|y-q50| mean")] = (
        first.assign(r=(first["y"] - first["q0.5"]).abs())
        .query("hour == @hour")
        .groupby("month")["r"]
        .mean()
    )
    cells[("-", "n")] = h.size()
    return pd.DataFrame(cells)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 50)
    path = Settings().processed_dir / "operational_d1_preds_sol_b.parquet"
    raw = pd.read_parquet(path)
    capacity = load_capacity_reference()["NE"]["SOL"]
    runs = run(raw)
    print("## Summary (test 2025-01-01+; day = clearsky_ghi > 0, as the report)")
    print(summary(runs, capacity).round(3).to_string())
    print("\n## By hour")
    print(by_hour(runs, EDGE).round(3).T.to_string())
    for hour in (5, 17):
        print(f"\n## By month, hour {hour}")
        print(by_month(runs, hour).round(2).T.to_string())
    season = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM"}
    season |= {6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
    print("\n## Edge-hour cover by season (all rows)")
    tab = {
        name: c[c["hour"].isin(EDGE)]
        .assign(season=lambda d: d["month"].map(season))
        .pivot_table(index="hour", columns="season", values="covered")
        for name, c in runs.items()
    }
    print(pd.concat(tab, axis=1).round(2).to_string())


if __name__ == "__main__":
    main()
