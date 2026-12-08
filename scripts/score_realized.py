#!/usr/bin/env python
"""Prospective scoreboard: join realized ONS to locked D+1 forecasts.

Reads every ``data/forecasts/D+1_*.parquet`` (read-only — forecasts are never
rewritten), joins the realized generation from the operational ONS store for
D+1 days that are fully published, and writes the cumulative scoreboard to
``data/forecasts/scoreboard.md`` (+ ``scoreboard.csv``). Run after
``forecast_daily.py`` (which refreshes the store). CRPS is normalized by the same
fixed NE reference as the backtest, and the files are rewritten only when their
content changes (no run timestamp: the date shown is the data's). It also writes
the per-plant live scoreboard to ``data/forecasts/plants/scoreboard.json`` (same
engine keyed by plant, CRPS over each plant's own capacity); the site builds the
identical payload (``evaluation.plant_scoreboard``).

    PYTHONPATH=src:scripts python scripts/score_realized.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from forecast_daily import FORECAST_DIR, TECHS
from operational_d1 import LAST_RESORT, ONS_STORE

from data import serving
from data.plants import (
    PLANT_CACHE_DIR,
    PLANTS_CONFIG,
    Plant,
    load_plant_series,
    load_plants,
)
from evaluation.plant_scoreboard import plants_scoreboard
from evaluation.prospective import (
    MIN_ISSUES,
    join_realized,
    median_reliability,
    normalization_note,
    reference_capacity,
    scoreboard,
)

logger = logging.getLogger("score_realized")


def _plants(config: Path, cache_dir: Path) -> tuple[list[Plant], dict[str, pd.Series]]:
    """Configured plants + their cached ONS series; none if the config is absent."""
    if not config.exists():
        return [], {}
    plants = load_plants(config)
    realized = {}
    for plant in plants:
        try:
            realized[plant.id] = load_plant_series(plant, cache_dir)
        except FileNotFoundError:
            logger.warning("no ONS cache for %s: realized stays empty", plant.id)
    return plants, realized

MEDIAN_COLUMN = "mediana (P y ≤ q50)"


def _write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def score_plants(plants_dir: Path, config: Path, cache: Path) -> None:
    """Write ``<plants_dir>/scoreboard.json`` (locked per-plant D+1 vs ONS)."""
    files = sorted(plants_dir.glob("D+1_*.parquet"))
    if not files:
        logger.info("no per-plant forecasts issued yet")
        return
    plants, realized = _plants(config, cache)
    metas = {p.id: {"tech": p.tech, "capacity_mw": p.capacity_mw} for p in plants}
    forecasts = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    board = plants_scoreboard(forecasts, realized, metas)
    _write_if_changed(
        plants_dir / "scoreboard.json",
        json.dumps(board, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
    )


def _last_resort_lines(joined: pd.DataFrame, capacity: dict[str, float]) -> list[str]:
    """Name the scored issues the last-resort climatology served and add the board
    without them (descriptive: the board above, what was served, is the record)."""
    if "served_by" not in joined.columns:
        return []
    clim = joined["served_by"] == LAST_RESORT
    if not clim.any():
        return []
    named = joined.loc[clim, ["issue_date", "tech"]].drop_duplicates()
    days = "; ".join(f"{d:%Y-%m-%d} {t}" for d, t in named.itertuples(index=False))
    lines = ["", f"Scored issues served by the last-resort climatology: {days}."]
    rest = joined[~clim]
    if not rest.empty:
        model = scoreboard(rest, capacity)
        model[MEDIAN_COLUMN] = median_reliability(rest)
        lines += [
            "Without those issues (the model alone; descriptive, not the record):",
            "```",
            model.round(4).T.to_string(),
            "```",
        ]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=FORECAST_DIR)
    parser.add_argument("--store", type=Path, default=ONS_STORE)
    parser.add_argument("--plants-dir", type=Path, default=None)
    parser.add_argument("--plants-config", type=Path, default=PLANTS_CONFIG)
    parser.add_argument("--plants-cache", type=Path, default=PLANT_CACHE_DIR)
    args = parser.parse_args(argv)
    directory = args.dir
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    score_plants(
        args.plants_dir or directory / "plants", args.plants_config, args.plants_cache
    )
    files = sorted(directory.glob("D+1_*.parquet"))
    if not files:
        logger.info("no forecasts issued yet")
        return 0
    forecasts = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    store = pd.read_parquet(args.store).set_index("timestamp")
    realized = {tech: store[f"ne_{tech}"].dropna() for tech in TECHS}
    joined = join_realized(forecasts, realized)
    capacity = reference_capacity()
    lines = [
        "# Prospective D+1 scoreboard (locked forecasts vs realized ONS)",
        "",
        f"{forecasts['issue_date'].nunique()} issues on file, "
        f"ONS published through {store.index.max()}.",
        "Skill = 1 − RMSE(q50)/RMSE(persistence, same hour D-1). CRPS over the",
        "published q10/q50/q90 (τ ∈ [0.1, 0.9]) as a fraction of capacity, using the",
        f"{normalization_note(capacity)}.",
        "Solar coverage and median count daytime hours only.",
        f"{MEDIAN_COLUMN}: share of hours with y <= the published q50 (ideal 0.5),",
        "shown only from the same issue-day count.",
        f"A first honest number needs ≥ {MIN_ISSUES} scored issue days.",
        "",
    ]
    if joined.empty:
        lines.append("No D+1 day fully published yet — nothing scored.")
    else:
        board = scoreboard(joined, capacity)
        board[MEDIAN_COLUMN] = median_reliability(joined)
        # a tech served by another recipe (config/serving.toml, the logs' ``recipe``):
        # the table pools both recipes; say so, with the day counts
        for tech, mix in serving.recipe_mix(joined).items():
            if mix["first_served"] is not None:
                counts = ", ".join(f"{k} {v}" for k, v in mix["days"].items())
                lines.append(
                    f"{tech}: served by another recipe from the issue of "
                    f"{mix['first_served']:%Y-%m-%d} on (retroactive proof); scored "
                    f"days per recipe: {counts}. The row pools them."
                )
        _write_if_changed(directory / "scoreboard.csv", board.to_csv())
        lines += ["```", board.round(4).T.to_string(), "```"]
        lines += _last_resort_lines(joined, capacity)
        if not board["enough_issues"].all():
            lines += ["", f"⚠ fewer than {MIN_ISSUES} issues — not yet meaningful."]
    _write_if_changed(directory / "scoreboard.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
