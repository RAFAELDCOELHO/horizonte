"""solar_live_coverage_diag: day clustering, episodes of low coverage, tolerance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import solar_live_coverage_diag as ex  # noqa: E402


def test_icc_is_one_when_a_day_is_all_or_nothing() -> None:
    day = pd.Series(np.repeat(np.arange(6), 4))
    flag = pd.Series(np.repeat([1, 0, 1, 0, 1, 1], 4))
    r = ex.icc_deff(flag, day)
    assert r["icc"] == pytest.approx(1.0)
    assert r["deff"] == pytest.approx(4.0)  # 4 hours per day, perfectly correlated


def test_icc_is_about_zero_when_hours_are_alternating_inside_each_day() -> None:
    day = pd.Series(np.repeat(np.arange(8), 4))
    flag = pd.Series(np.tile([1, 0, 1, 0], 8))
    assert ex.icc_deff(flag, day)["icc"] < 0.0 + 1e-9  # no day effect (<= 0)


def test_episodes_merge_overlapping_windows() -> None:
    idx = pd.to_datetime(
        ["2025-02-13", "2025-02-14", "2025-02-15", "2025-04-02", "2025-04-03"]
    )
    w = pd.Series([0.5, 0.44, 0.5, 0.5, 0.56], index=idx)
    got = ex.episodes(w, 0.55)
    assert got == [pd.Timestamp("2025-02-13"), pd.Timestamp("2025-04-02")]
    assert ex.episodes(w, 0.1) == []


def test_covered_tolerance_forgives_float_dust_at_night() -> None:
    y, lo, hi = np.array([0.0, 5.0]), np.array([9e-6, 7.0]), np.array([9e-6, 8.0])
    assert covered_list(y, lo, hi, 0.0) == [False, False]
    assert covered_list(y, lo, hi, 1.0) == [True, False]


def covered_list(y, lo, hi, tol) -> list[bool]:
    return [bool(v) for v in ex.covered(y, lo, hi, tol)]
