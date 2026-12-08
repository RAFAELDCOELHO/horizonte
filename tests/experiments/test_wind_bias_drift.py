"""scripts/experiments/wind_bias_drift.py: the helpers behind the diagnosis."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import wind_bias_drift as ex  # noqa: E402


def test_p_le_ignores_nan_and_is_the_share_at_or_below() -> None:
    y = np.array([1.0, 2.0, 3.0, np.nan])
    assert ex.p_le(y, np.array([2.0, 2.0, 2.0, 2.0])) == 2 / 3
    assert np.isnan(ex.p_le(np.array([np.nan]), np.array([1.0])))


# ``aneel_siga_ne.parquet`` is already CUMULATIVE (MW in operation
# from each date on): a day's capacity is the last row at or before it, never a sum.
CUM = pd.DataFrame(
    {"date": ["2020-01-01", "2024-06-01", "2026-01-01"], "EOL": [100.0, 150.0, 180.0]}
)


def test_install_capacity_is_the_last_cumulative_row_up_to_the_date() -> None:
    when = pd.Timestamp("2025-01-01", tz="America/Fortaleza")
    assert ex.install_capacity(CUM, when) == 150.0
    assert ex.install_capacity(CUM, pd.Timestamp("2026-10-01")) == 180.0
    assert ex.install_capacity(CUM, pd.Timestamp("2020-01-01")) == 100.0


def test_drift_regression_recovers_a_planted_slope() -> None:
    drift = np.linspace(-500, 2000, 20)
    month = pd.DataFrame({"cut_drift": drift, "err": 100 + 0.6 * drift})
    reg = ex.drift_regression(month)
    assert reg["slope"] == pytest.approx(0.6) and reg["intercept"] == pytest.approx(100)
    assert reg["r"] == pytest.approx(1.0) and reg["n"] == 20


def test_arms_table_reports_the_daytime_split() -> None:
    t = pd.date_range("2026-01-01", periods=48, freq="1h", tz="-03:00")
    y = np.full(48, 100.0)
    q = np.where((t.hour >= 6) & (t.hour <= 17), 120.0, 100.0)  # biased by day only
    arms = pd.DataFrame({"arm": "base", "target_time": t, "y": y, "q50": q})
    row = ex.arms_table(arms).loc["base"]
    assert row["P dia 06-17 (2025+)"] == 1.0 and row["P noite (2025+)"] == 1.0
    q2 = np.where((t.hour >= 6) & (t.hour <= 17), 80.0, 100.0)
    row = ex.arms_table(arms.assign(q50=q2)).loc["base"]
    assert row["P dia 06-17 (2025+)"] == 0.0 and row["P noite (2025+)"] == 1.0


def test_row_capacity_follows_each_rows_own_issue_day() -> None:
    days = pd.Series(
        pd.to_datetime(["2020-01-01", "2024-05-31", "2024-06-01", "2026-10-01"])
    )
    assert ex.row_capacity("scale_cap", days, CUM).tolist() == [
        100.0,
        100.0,
        150.0,
        180.0,
    ]
    lin = ex.row_capacity(
        "scale_lin", pd.Series(pd.to_datetime(["2024-10-01", "2026-10-01"])), CUM
    )
    assert lin[0] == pytest.approx(30300.0) and lin[1] == pytest.approx(32300.0, abs=5)
