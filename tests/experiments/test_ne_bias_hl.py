"""scripts/experiments/ne_bias_hl.py: the training choices of H60 and the helpers.

The real run reads the local caches (scripts/experiments/README.md); here a synthetic
2025 where the median is 120 MW low in every cell."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_bias_hl as ex  # noqa: E402


def _preds(days: int = 150) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    issue = pd.date_range("2025-01-01", periods=days)
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    rows["target_time"] = rows["issue_date"] + pd.to_timedelta(24 + rows["hour"], "h")
    mid = rng.uniform(2000.0, 20000.0, len(rows))
    rows["q0.1"], rows["q0.5"], rows["q0.9"] = mid - 500, mid, mid + 500
    rows["y"] = mid + 120.0 + rng.normal(0, 30, len(rows))
    return rows


def test_terciles_are_whole_mw_and_split_in_thirds():
    q = np.arange(3000.0)
    c1, c2 = ex.terciles(q)
    assert (c1, c2) == (1000.0, 1999.0)
    assert np.mean(q < c1) == pytest.approx(1 / 3, abs=2e-3)


def test_choose_beta_takes_the_lowest_rmse_and_the_smaller_on_a_tie():
    assert ex.choose_beta({0.25: 5.0, 0.5: 3.0, 0.75: 4.0, 1.0: 3.5}) == 0.5
    assert ex.choose_beta({0.25: 3.0, 0.5: 3.0, 0.75: 4.0}) == 0.25


def test_rmse_and_p_le():
    assert ex.rmse(np.array([1.0, 3.0]), np.array([2.0, 2.0])) == 1.0
    assert ex.p_le(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])) == 2 / 3


def test_train_picks_a_grid_beta_on_the_2025_days_and_beats_no_correction():
    res = ex.train(_preds(), 30000.0)
    assert res["beta"] in ex.BETA_GRID
    assert res["beta"] == 1.0  # a constant 120 MW bias: the whole correction wins
    assert res["cuts"][0] < res["cuts"][1]
    assert all(v < res["raw_rmse"] for v in res["rmse"].values())
    assert res["n"] == 150 * 24


def test_train_ignores_the_days_after_2025():
    p = _preds(150)
    late = _preds(40)
    late["issue_date"] = late["issue_date"] + pd.Timedelta(days=400)
    late["target_time"] = late["target_time"] + pd.Timedelta(days=400)
    late["y"] = late["q0.5"] + 5000.0  # wildly biased, but after the training window
    both = pd.concat([p, late], ignore_index=True)
    a, b = ex.train(p, 30000.0), ex.train(both, 30000.0)
    assert (a["cuts"], a["beta"], a["n"]) == (b["cuts"], b["beta"], b["n"])
