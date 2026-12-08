"""Closed forms of ramp_phase.py: median shift, training-only choice, tolerance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ramp_phase as ex  # noqa: E402


def _day(issue: str, q: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"issue_date": pd.Timestamp(issue), "hour": np.arange(24), "q": q}
    )


def test_shift_q50_uses_the_same_issue_and_nan_outside_the_day() -> None:
    f = pd.concat(
        [_day("2025-01-01", np.arange(24.0)), _day("2025-01-02", 100 + np.arange(24.0))]
    )
    delayed = ex.shift_q50(f["issue_date"], f["hour"].to_numpy(), f["q"].to_numpy(), 2)
    assert delayed[5] == 3.0  # s > 0 delays: hour 5 gets hour 3
    assert np.isnan(delayed[1])  # hour -1 does not exist; day 2 is never borrowed
    assert np.isnan(delayed[24])
    advanced = ex.shift_q50(
        f["issue_date"], f["hour"].to_numpy(), f["q"].to_numpy(), -3
    )
    assert advanced[10] == 13.0 and np.isnan(advanced[22])
    same = ex.shift_q50(f["issue_date"], f["hour"].to_numpy(), f["q"].to_numpy(), 0)
    assert np.array_equal(same, f["q"].to_numpy())


def test_choose_shift_minimises_ramp_mse_and_breaks_ties_to_zero() -> None:
    shifts = ex.SHIFTS
    sq = np.ones((200, len(shifts)))
    ramp = np.ones(200, bool)
    assert ex.choose_shift(sq, ramp) == 0  # all tied: |s| smallest
    sq[:, shifts.index(2)] = 0.5
    assert ex.choose_shift(sq, ramp) == 2
    sq[:, shifts.index(-2)] = 0.5
    assert ex.choose_shift(sq, ramp) == -2  # tie 2 vs -2: smaller s wins
    # non-ramp rows are ignored
    sq2 = np.ones((200, len(shifts)))
    sq2[100:, shifts.index(1)] = 0.0
    ramp2 = np.arange(200) < 100
    assert ex.choose_shift(sq2, ramp2) == 0
    # too few ramp rows -> no shift
    assert ex.choose_shift(sq[:50], ramp[:50]) == 0


def test_tolerance_share_is_oracle_min_over_shifts_within_k() -> None:
    shifts = ex.SHIFTS
    sq = np.full((4, len(shifts)), 4.0)
    sq[:, shifts.index(0)] = 4.0
    sq[0, shifts.index(1)] = 1.0
    sq[1, shifts.index(-3)] = 0.0  # outside k = 2
    mask = np.ones(4, bool)
    assert ex.tolerance_share(sq, mask, 1) == 1 - (1 + 4 + 4 + 4) / 16
    assert ex.tolerance_share(sq, mask, 3) == 1 - (1 + 0 + 4 + 4) / 16
    assert ex.tolerance_share(sq, mask, 0) == 0.0


def test_ratio_ci_is_exact_on_a_constant_gain() -> None:
    days = np.repeat(pd.date_range("2025-01-01", periods=60), 4)
    base = np.ones(len(days))
    pct, lo, hi = ex.ratio_ci(days, 0.81 * base, base)  # RMSE ratio 0.9
    assert np.isclose(pct, -10.0) and np.isclose(lo, -10.0) and np.isclose(hi, -10.0)


def test_month_starts_cover_the_development_window() -> None:
    m = ex.month_starts(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-10-12"))
    assert m[0] == pd.Timestamp("2025-01-01", tz="-03:00") and len(m) == 22
