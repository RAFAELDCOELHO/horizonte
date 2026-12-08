"""Per-plant live scoreboard payload: locked D+1 vs realized ONS.

Copied verbatim from the service's page builder when this tree was exported (the
static site is not part of the public repository); scripts/score_realized.py is its
only caller."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pandas as pd

from evaluation.daily_band import bias_reading
from evaluation.prospective import (
    MIN_ISSUES,
    STABLE_DAYS,
    join_realized,
    rolling_history,
    rolling_scoreboard,
    scoreboard,
)

SCHEMA_VERSION = 1

WINDOWS = (30, 90)

LIVE_BIAS_DAYS = 30  # the window of the live scoreboard's headline


def _metric(value: Any) -> Any:
    """JSON-safe metric: floats keep 4 decimals (skill, coverage), NaN → null."""
    if hasattr(value, "item"):  # numpy scalar (bool/int/float32 NaN)
        value = value.item()
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    return value


def _records(frame: pd.DataFrame) -> list[dict]:
    return [
        {k: _metric(v) for k, v in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _live_bias(part: pd.DataFrame) -> dict | None:
    """Bias of the locked forecasts over the newest ``LIVE_BIAS_DAYS`` scored days.

    ``part``: ``join_realized`` rows of one series (whole days only). ``None`` below
    the seven days the bootstrap needs; the page then shows the day count only.
    """
    if part.empty:
        return None
    pairs = pd.DataFrame(
        {"y": part["y"].to_numpy(float), "q50": part["q50"].to_numpy(float)},
        index=pd.DatetimeIndex(part["target_time"]),
    ).dropna()
    reading = bias_reading(pairs, last_days=LIVE_BIAS_DAYS)
    return {**reading, "window_days": LIVE_BIAS_DAYS} if reading else None


def plants_scoreboard(
    forecasts: pd.DataFrame,
    realized: Mapping[str, pd.Series],
    metas: Mapping[str, dict],
) -> dict:
    """Live scoreboard per configured plant: locked D+1 vs realized ONS.

    Same engine as the NE board (``evaluation.prospective``) keyed by plant, with
    the CRPS normalized by the plant's own capacity. Deterministic (no run
    timestamp), so the file ``score_realized.py`` commits only changes with data.
    ``state``: ``empty`` (no day scored), ``accumulating`` (< ``MIN_ISSUES`` days)
    or ``ready``. Log rows of plants outside ``metas`` are ignored.
    """
    capacity = {pid: float(m["capacity_mw"]) for pid, m in metas.items()}
    frame = (
        forecasts[forecasts["plant_id"].isin(list(metas))]
        if not forecasts.empty
        else forecasts
    )
    joined = (
        join_realized(frame, realized, key="plant_id")
        if not frame.empty
        else pd.DataFrame()
    )
    cumulative = (
        scoreboard(joined, capacity, key="plant_id") if not joined.empty else None
    )
    windows = (
        rolling_scoreboard(joined, capacity, key="plant_id", windows=WINDOWS)
        if not joined.empty
        else pd.DataFrame(columns=["plant_id"])
    )
    history = (
        rolling_history(joined, key="plant_id")
        if not joined.empty
        else pd.DataFrame(columns=["plant_id"])
    )
    plants: dict[str, dict] = {}
    for pid, meta in metas.items():
        scored = cumulative is not None and pid in cumulative.index
        days = (
            int(cumulative.loc[pid, "n_issues"])
            if scored and cumulative is not None
            else 0
        )
        plants[pid] = {
            "tech": meta["tech"],
            "capacity_mw": meta["capacity_mw"],
            "scored_days": days,
            "first_day": None,
            "last_day": None,
            "state": (
                "empty"
                if not days
                else "ready"
                if days >= MIN_ISSUES
                else "accumulating"
            ),
            "windows": _records(
                windows[windows["plant_id"] == pid].drop(columns="plant_id")
            ),
            "history": _records(
                history[history["plant_id"] == pid].drop(columns="plant_id")
            ),
            "bias": _live_bias(joined[joined["plant_id"] == pid]) if scored else None,
        }
        if scored:
            part = joined[joined["plant_id"] == pid]
            days_scored = pd.DatetimeIndex(part["target_time"]).tz_localize(None)
            plants[pid]["first_day"] = f"{days_scored.min():%Y-%m-%d}"
            plants[pid]["last_day"] = f"{days_scored.max():%Y-%m-%d}"
    return {
        "schema_version": SCHEMA_VERSION,
        "min_issues": MIN_ISSUES,
        "stable_days": STABLE_DAYS,
        "windows": list(WINDOWS),
        "reference": "persistência operacional: mesma hora de D-1 (48 h antes)",
        "capacity_basis": "CRPS normalizado pela capacidade instalada de cada usina",
        "plants": plants,
    }
