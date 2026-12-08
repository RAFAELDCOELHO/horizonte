"""H125 (docs/results/ne_week.md): the new pieces, against values computed by hand."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_week as h125  # noqa: E402


def _gen(daily_mw: list[float]) -> pd.Series:
    """Hourly MW, constant within each day, from 2025-01-01 (UTC-3)."""
    idx = pd.date_range("2025-01-01", periods=24 * len(daily_mw), freq="h", tz="-03:00")
    return pd.Series(np.repeat(daily_mw, 24), index=idx, dtype=float)


def test_p7_is_the_mean_of_the_seven_days_before_the_issue_day():
    gen = _gen([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])  # day energy = 24 x MW
    issue = pd.DatetimeIndex(["2025-01-08", "2025-01-10", "2025-01-07"])
    p7 = h125.p7_energy(gen, issue)
    # D = 01-08: days 01..07 = 24 x mean(1..7) = 96
    # D = 01-10: days 03..09 = 24 x mean(3..9) = 144
    assert p7.iloc[0] == 96.0 and p7.iloc[1] == 144.0
    assert np.isnan(p7.iloc[2])  # only 6 days known before 01-07


def test_p7_refuses_an_incomplete_day_and_never_reads_the_issue_day():
    gen = _gen([1, 1, 1, 1, 1, 1, 1, 100]).drop(
        pd.Timestamp("2025-01-03 05:00", tz="-03:00")
    )
    issue = pd.DatetimeIndex(["2025-01-08", "2025-01-09"])
    p7 = h125.p7_energy(gen, issue)
    assert np.isnan(p7.iloc[0])  # 01-03 has 23 hours
    gen = _gen([1, 1, 1, 1, 1, 1, 1, 100])
    assert h125.p7_energy(gen, pd.DatetimeIndex(["2025-01-08"])).iloc[0] == 24.0


def test_product_is_contiguous_from_d2():
    assert h125.product_leads({2: True, 3: True, 4: False, 5: True, 6: True}) == [2, 3]
    assert h125.product_leads({2: False, 3: True, 4: True, 5: True, 6: True}) == []
    assert h125.product_leads(dict.fromkeys(range(2, 7), True)) == [2, 3, 4, 5, 6]


def test_s7_is_the_same_weekday_one_week_before_the_target():
    gen = _gen([float(i) for i in range(1, 15)])  # day i+1 has energy 24 x i
    issue = pd.DatetimeIndex(["2025-01-10"])
    # k = 2: target 01-12, S7 = 01-05 (MW 5) -> 120; k = 6: target 01-16 -> 01-09 -> 216
    assert h125.s7_energy(gen, issue, 2).iloc[0] == 120.0
    assert h125.s7_energy(gen, issue, 6).iloc[0] == 216.0
