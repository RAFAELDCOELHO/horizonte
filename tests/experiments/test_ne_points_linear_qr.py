"""H122 (docs/results/ne_points_linear_qr.md): the new pieces of the descriptive study,
against values computed by hand."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_points_linear_qr as h122  # noqa: E402


def test_interaction_is_the_difference_of_the_two_feature_gains():
    days = np.repeat(np.arange(20), 24)
    one = np.ones(len(days))
    # A/P = 1/2 -> gain 0.5; LA/LP = 3/4 -> gain 0.25; interaction 0.25 in every draw
    point, lo, hi = h122.interaction_ci(days, 1 * one, 2 * one, 3 * one, 4 * one)
    assert np.isclose(point, 0.25) and np.isclose(lo, 0.25) and np.isclose(hi, 0.25)


def test_mean_ci_brackets_the_share():
    days = np.repeat(np.arange(40), 24)
    x = (np.arange(len(days)) % 4 == 0).astype(float)  # 6 of 24 every day
    point, lo, hi = h122.mean_ci(x, days)
    assert np.isclose(point, 0.25) and np.isclose(lo, 0.25) and np.isclose(hi, 0.25)


def _frame() -> pd.DataFrame:
    issue = pd.to_datetime(["2024-09-30", "2024-10-01", "2024-10-01", "2024-10-02"])
    return pd.DataFrame(
        {
            "issue_date": issue,
            "hour": [0, 0, 1, 0],
            "y": [1.0, 2.0, np.nan, 4.0],
            "f": [9.0, np.nan, 5.0, 6.0],
        }  # fmt: skip
    )


def test_check_cache_needs_the_same_rows_and_values():
    frame = _frame()
    cache = frame.iloc[1:].copy()  # the walk-forward starts at the warm-up
    assert h122.check_cache(cache, frame, ["f"])["ok"]
    bad = cache.copy()
    bad.loc[bad.index[-1], "f"] = 6.5
    assert not h122.check_cache(bad, frame, ["f"])["ok"]
    assert not h122.check_cache(cache.iloc[:-1], frame, ["f"])["ok"]


def test_reading_follows_the_design():
    a = h122.ALPHA

    def res(feat, inter, model=(0.1, 0.05, 0.15)):  # noqa: ANN001, ANN202
        return {
            "pairs": {
                f"{h122.la(a)}_{h122.lp(a)}": {"crps": feat},
                "A_P": {"crps": model},
            },
            "interaction": {f"{a:g}": inter},
        }

    pos, zero = (0.1, 0.02, 0.2), (0.0, -0.02, 0.02)
    assert h122.reading(res(pos, zero), a) == "das features"
    assert h122.reading(res(pos, (0.05, 0.01, 0.1)), a).startswith("dos dois")
    assert h122.reading(res(zero, zero), a) == "do modelo"
