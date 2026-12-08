"""H124 placebo, against oracles independent of the code (ne_points_bias.md).

``c_fit`` reading only training rows is pinned in ``test_ne_scale_const.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
ex = pytest.importorskip("ne_points_bias")
shadow = pytest.importorskip("shadow")


def _frame(n_days: int = 120, hours=(0, 7, 13, 20)) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    days = pd.date_range("2025-01-01", periods=n_days, freq="D")
    f = pd.DataFrame(
        [(d, h) for d in days for h in hours], columns=["issue_date", "hour"]
    )
    f["q0.5"] = rng.uniform(2000, 20000, len(f))
    f["q0.1"], f["q0.9"] = f["q0.5"] - 1500, f["q0.5"] + 1500
    f["y"] = f["q0.5"] + rng.normal(300, 800, len(f))
    f.loc[f.index[-8:], "y"] = np.nan  # today's rows are unobserved
    return f


def test_lag_zero_is_exactly_the_production_correction() -> None:
    f = _frame()
    kw = {"cuts": (8000.0, 14000.0), "beta": 0.75}
    got = ex.placebo_correct(f, 30000.0, lag=0, **kw)
    want = shadow.hl_bias_correct(f, 30000.0, **kw).loc[f.index]
    qs = ["q0.1", "q0.5", "q0.9"]
    pd.testing.assert_frame_equal(got[qs], want[qs])


def test_lag_28_reads_the_window_28_days_older_by_hand() -> None:
    # one hour, one class, ~no shrinkage: shift = beta x mean error of the window
    days = pd.date_range("2025-01-01", periods=101, freq="D")
    f = pd.DataFrame({"issue_date": days, "hour": 0, "q0.5": 1000.0})
    f["q0.1"], f["q0.9"] = 500.0, 1500.0
    f["y"] = f["q0.5"] + np.arange(101, dtype=float)  # error of issue day i = i
    kw = {"cuts": (1e9, 2e9), "beta": 0.5, "lam": 1e-9, "k": 60}
    got = ex.placebo_correct(f, 1e6, lag=28, **kw)
    # day 100: errors of issue days 100-28-61 .. 100-28-2 = 11 .. 70, mean 40.5
    assert got.loc[100, "q0.5"] == pytest.approx(1000.0 + 0.5 * 40.5)
    # without the lag the same day reads days 39 .. 98 (mean 68.5): the placebo differs
    plain = shadow.hl_bias_correct(f, 1e6, **kw)
    assert plain.loc[100, "q0.5"] == pytest.approx(1000.0 + 0.5 * 68.5)
    # a day whose lagged window is empty is not moved
    assert got.loc[20, "q0.5"] == pytest.approx(1000.0)


def test_placebo_keeps_the_callers_rows() -> None:
    f = _frame()
    got = ex.placebo_correct(f, 30000.0, cuts=(8000.0, 14000.0), beta=0.5)
    assert got[["issue_date", "hour"]].equals(f[["issue_date", "hour"]])
    np.testing.assert_array_equal(got["y"], f["y"])  # the observed y is kept
    assert (got["q0.1"] <= got["q0.5"]).all() and (got["q0.5"] <= got["q0.9"]).all()
