"""scripts/experiments/ne_median_bias.py: the cut-split correction.

Oracles: production's ``recent_bias_correct`` (the identity q50 - y = (q50 - T) + cut
collapses the split back to it when both windows are equal), a case computed by hand,
and point-in-time (what the issue cannot see must not move it).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_median_bias as ex  # noqa: E402

from models.d1 import recent_bias_correct  # noqa: E402


def _frame(n_days: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=n_days, freq="D")
    f = pd.DataFrame(
        [(d, h) for d in days for h in range(24)], columns=["issue_date", "hour"]
    )
    q50 = rng.uniform(5_000, 15_000, len(f))
    f["q0.5"] = q50
    f["q0.1"] = q50 - 2_000
    f["q0.9"] = q50 + 2_000
    f["y"] = q50 + rng.normal(-500, 1_500, len(f))
    f["cut"] = rng.uniform(0, 4_000, len(f))
    return f


@pytest.mark.parametrize("lag", [1, 2])
def test_equal_windows_is_recent_bias_correct(lag):
    f = _frame(40)
    f.loc[f.index[-48:], ["y", "cut"]] = np.nan  # not yet observed
    ours = ex.cut_split_correct(
        f, 30_000, beta=0.5, long_days=7, short_days=7, lag=lag, block=1
    )
    ref = recent_bias_correct(
        f.drop(columns="cut"), 30_000, k=7, beta=0.5, mode="hour", offset=lag - 1
    )
    cols = ["q0.1", "q0.5", "q0.9"]
    assert np.allclose(ours[cols].to_numpy(), ref[cols].to_numpy())


def test_split_windows_by_hand():
    days = pd.date_range("2025-01-01", periods=6, freq="D")
    f = pd.DataFrame(
        [(d, h) for d in days for h in range(24)], columns=["issue_date", "hour"]
    )
    i = (f["issue_date"] - days[0]).dt.days
    f["q0.5"], f["q0.1"], f["q0.9"] = 100.0, 50.0, 150.0
    f["y"], f["cut"] = 60.0, 10.0 * i  # gap q50 - y - cut = 40 - 10 i
    kw = {"long_days": 2, "short_days": 1, "lag": 2, "block": 6}
    out = ex.cut_split_correct(f, 1_000, beta=1.0, **kw)
    q50 = out.groupby("issue_date")["q0.5"].first().to_numpy()
    # day 5: level over issue days 1, 2 = 40 - 15 = 25; recent cut of day 2 = 20
    # day 3: level of day 0 = 40, recent cut of day 0 = 0; days 0..2 see nothing
    assert q50.tolist() == [100, 100, 100, 60, 100 - (35 + 10), 100 - (25 + 20)]
    placebo = ex.cut_split_correct(f, 1_000, beta=1.0, offset=1, **kw)
    # day 5 with the recent cut one day older (day 1 = 10): 100 - (25 + 10)
    assert placebo.groupby("issue_date")["q0.5"].first().iloc[5] == 65
    half = ex.cut_split_correct(f, 1_000, beta=0.5, **kw)
    assert half.groupby("issue_date")["q0.5"].first().iloc[5] == 100 - 0.5 * 45


@pytest.mark.parametrize("lag", [1, 2])
def test_point_in_time(lag):
    f = _frame(90, seed=1)
    d = f["issue_date"].max()
    out = ex.cut_split_correct(f, 30_000, beta=0.75, lag=lag)
    unseen = f["issue_date"] >= d - pd.Timedelta(days=lag)  # issue days D-lag .. D
    g = f.copy()
    g.loc[unseen, ["y", "cut"]] = g.loc[unseen, ["y", "cut"]] * 3 + 999
    moved = ex.cut_split_correct(g, 30_000, beta=0.75, lag=lag)
    last = out["issue_date"] == d
    assert np.allclose(out.loc[last, "q0.5"], moved.loc[last, "q0.5"])
    # and the newest day it may read does move it
    seen = f["issue_date"] == d - pd.Timedelta(days=lag + 1)
    h = f.copy()
    h.loc[seen, "cut"] += 5_000
    assert not np.allclose(
        out.loc[last, "q0.5"],
        ex.cut_split_correct(h, 30_000, beta=0.75, lag=lag).loc[last, "q0.5"],
    )


def test_keeps_index_order_and_clip():
    f = _frame(30).sample(frac=1.0, random_state=0)
    out = ex.cut_split_correct(f, 12_000, beta=1.0)
    assert sorted(out.index) == sorted(f.index)
    q = out[["q0.1", "q0.5", "q0.9"]].to_numpy()
    assert (q >= 0).all() and (q <= 12_000).all()
    assert (np.diff(q, axis=1) >= 0).all()
