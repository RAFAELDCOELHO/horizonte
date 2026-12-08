"""H132 (docs/results/ne_week_strong.md): the new pieces, against hand values."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_week_strong as h132  # noqa: E402


def _rows(n_days: int) -> pd.DataFrame:
    issue = np.repeat(pd.date_range("2025-01-01", periods=n_days), 24)
    return pd.DataFrame(
        {
            "issue_date": issue,
            "hour": np.tile(np.arange(24), n_days),
            "y": np.arange(24 * n_days, dtype=float),
            "f": np.where(np.arange(24 * n_days) % 2, np.nan, 1.0),
        }
    )


def test_daily_q50_sums_24_hours_and_drops_an_incomplete_day():
    raw = pd.DataFrame(
        {
            "issue_date": np.repeat(pd.to_datetime(["2025-01-01", "2025-01-02"]), 24),
            "q0.5": np.r_[np.full(24, 2.0), np.full(24, 1.0)],
        }
    )
    raw.loc[30, "q0.5"] = np.nan  # day 2 has 23 hours
    out = h132.daily_q50(raw)
    assert out.iloc[0] == 48.0 and np.isnan(out.iloc[1])


def test_the_cell_needs_all_three_conditions():
    assert h132.survives(0.01, 0.05, 0.01)
    assert not h132.survives(0.06, 0.05, 0.01)  # p Holm >= 0.05
    assert not h132.survives(0.01, -0.01, 0.01)  # loses to R 1e-3
    assert not h132.survives(0.01, 0.05, -0.001)  # loses to the best alpha
    assert not h132.survives(0.01, 0.0, 0.01)  # a tie is not a win


def test_check_cache_accepts_equal_nans_and_refuses_any_difference():
    frame = _rows(2)
    h132.check_cache(frame.copy(), frame, ["f"])  # NaN == NaN
    # the frame's training rows before WARMUP_START are not in the cache
    early = frame.assign(issue_date=frame["issue_date"] - pd.Timedelta(days=400))
    h132.check_cache(frame.copy(), pd.concat([early, frame]), ["f"])
    for change in ("y", "f", "hour"):
        cached = frame.copy()
        cached.loc[2, change] = 99.0
        with pytest.raises(RuntimeError):
            h132.check_cache(cached, frame, ["f"])
    with pytest.raises(RuntimeError):
        h132.check_cache(frame.iloc[:-1], frame, ["f"])


def test_the_cell_scores_the_named_forecast_not_w():
    days = pd.date_range("2025-01-01", periods=40)
    rng = np.random.default_rng(0)
    y = 100 + rng.normal(0, 10, 40)
    daily = pd.DataFrame(
        {"y": y, "q50": y + 1.0, "R": y + 2.0, "P1": y + 4.0, "target_date": days},
        index=days,
    )
    # W errs by 1, R by 2, P1 by 4: RMSE skill of W over R = 1/2, of R over P1 = 1/2
    assert h132._cell(daily, "q50", "R", 2)["skill"] == pytest.approx(0.5)
    assert h132._cell(daily, "R", "P1", 2)["skill"] == pytest.approx(0.5)
    assert h132._cell(daily, "q50", "P1", 2)["skill"] == pytest.approx(0.75)
