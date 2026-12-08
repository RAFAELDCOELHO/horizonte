"""scripts/experiments/median_reliability.py: the helpers and the claim it documents.

The warp of ``aligned_quantiles`` pins level 0.5 to the delivered q50, while the raw
window grid is re-centred on the median of the recent residuals: a biased q50 shows up
in P(y <= q50) of the aligned grid only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import median_reliability as ex  # noqa: E402

from evaluation.probabilistic import (  # noqa: E402
    DENSE_LEVELS,
    aligned_quantiles,
    predictive_quantiles,
)


def test_p_le_ignores_nan():
    y = np.array([1.0, 2.0, 3.0, np.nan])
    q = np.array([2.0, 2.0, 2.0, 2.0])
    assert ex.p_le(y, q) == 2 / 3


def test_aligned_median_keeps_the_bias_the_window_grid_removes():
    rng = np.random.default_rng(0)
    n = 4000
    q50 = np.full(n, 1000.0)
    y = q50 - 30 + rng.normal(0, 50, n)  # the served q50 is 30 MW too high
    lv = np.asarray(DENSE_LEVELS)
    window = np.quantile(y - q50, lv)[None, :].repeat(n, 0)
    lo, hi = q50 + np.quantile(y - q50, 0.1), q50 + np.quantile(y - q50, 0.9)
    dense = predictive_quantiles(q50, window)
    aligned = aligned_quantiles(q50, window, lo, hi, lv)
    i50 = int(np.flatnonzero(np.isclose(lv, 0.5))[0])
    assert i50 == ex.ALIGN_COL
    assert np.allclose(aligned[:, i50], q50)  # pinned to the delivered median
    assert ex.p_le(y, aligned[:, i50]) > 0.7  # y sits below it (Phi(0.6) = 0.73)
    assert abs(ex.p_le(y, dense[:, i50]) - 0.5) < 0.03  # window grid re-centred
    # the 10-90 interval stays calibrated either way
    assert abs(np.mean((y >= lo) & (y <= hi)) - 0.8) < 0.03


def test_table_bias_sign():
    df = pd.DataFrame({"y": [90.0, 95.0, 110.0, 80.0], "q0.5": [100.0] * 4})
    t = ex.table(df, pd.Series(["a", "a", "b", "b"]), {"P": ("q0.5", "")})
    assert t.loc["a", "P"] == 1.0 and t.loc["a", "bias_%"] == -7.5
    assert t.loc["b", "P"] == 0.5 and t.loc["b", "bias_%"] == -5.0
