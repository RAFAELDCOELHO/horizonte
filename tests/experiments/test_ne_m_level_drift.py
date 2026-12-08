"""H144 (docs/results/ne_m_level_drift.md): hand-made cases, descriptive pieces."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "scripts/experiments"):
    sys.path.insert(0, str(ROOT / p))

import ne_m_level_drift as ld  # noqa: E402


def _rows(errors_by_day: list[float], q: float = 100.0) -> pd.DataFrame:
    days = pd.date_range("2025-01-01", periods=len(errors_by_day), freq="D")
    out = []
    for d, e in zip(days, errors_by_day, strict=True):
        for h in range(24):
            out.append(
                {
                    "issue_date": d,
                    "hour": h,
                    "target_time": d + pd.Timedelta(days=1, hours=h),
                    "y": q + e,
                    "q0.1": q - 10,
                    "q0.5": q,
                    "q0.9": q + 10,
                }
            )
    return pd.DataFrame(out)


def test_daily_error_is_the_24h_mean_and_nan_without_24_hours() -> None:
    m = _rows([5.0, -3.0, 2.0])
    m = m.drop(index=30)  # day 2 loses an hour
    e = ld.daily_error(m)
    assert e.iloc[0] == 5.0 and np.isnan(e.iloc[1]) and e.iloc[2] == 2.0


def test_acf_by_hand() -> None:
    alt = pd.Series([1.0, -1.0] * 10, index=pd.date_range("2025-01-01", periods=20))
    r = ld.acf(alt, 2)
    # pairwise: the mean of the present pairs over the variance (no 1/n shrink)
    assert np.allclose(r, [1, -1, 1])
    gap = alt.copy()
    gap.iloc[5] = np.nan  # pairs touching the hole are dropped, not filled
    assert np.isfinite(ld.acf(gap, 3)).all()


def test_acf_summary_reads_the_first_lags() -> None:
    r = np.array([1.0, 0.9, 0.5, 0.3, 0.05] + [0.0] * 120)
    s = ld.acf_summary(r, 400)  # band 0.098
    assert s["first_inside_band"] == 4 and s["first_below_1_over_e"] == 3


def test_deseason_removes_each_month_mean() -> None:
    idx = pd.date_range("2025-01-01", "2025-02-28")
    e = pd.Series(np.where(idx.month == 1, 10.0, -4.0), index=idx)
    assert np.allclose(ld.deseason(e), 0)


def test_level_correct_by_lag_and_window() -> None:
    # error 0 for 40 days then +50: a k=7 window at lag 0 catches up 2 days after the
    # jump starts filling it (D-2 is the newest day read); at lag 28 it is 28 days late
    errs = [0.0] * 40 + [50.0] * 40
    m = _rows(errs)
    shift = {}
    for lag in (0, 28):
        fixed = ld.level_correct(m, 1e6, k=7, lag=lag)
        s = (fixed["q0.5"] - m["q0.5"]).groupby(m["issue_date"]).first()
        shift[lag] = s.to_numpy()
    assert shift[0][41] == 0 and np.isclose(shift[0][42], 50 / 7)
    assert np.isclose(shift[0][49], 50)  # window 40..46 all +50
    assert shift[28][49] == 0 and np.isclose(shift[28][77], 50)  # 28 days later


def test_bias_stats_and_removed() -> None:
    m = _rows([10.0] * 31 + [-20.0] * 28)
    sel = np.ones(len(m), bool)
    b = ld.bias_stats(m, sel)
    assert np.isclose(b["bias"], (10 * 31 - 20 * 28) / 59)
    assert np.isclose(b["monthly_abs_bias"], 15.0) and b["below"] == 28 * 24 / len(m)
    ceil = ld.bias_stats(ld.monthly_ceiling(m, sel), sel)
    assert np.isclose(ceil["bias"], 0) and np.isclose(ceil["rmse"], 0)
    assert np.isclose(ld.removed(b, ceil)["monthly_abs_bias"], 1.0)


def test_r2_by_hand() -> None:
    idx = pd.date_range("2025-01-01", periods=6)
    y = pd.Series([1.0, 2, 3, 4, 5, 6], index=idx)
    assert np.isclose(ld.r2(y, {"x": pd.DataFrame({"x": y * 2 + 1})}), 1.0)
