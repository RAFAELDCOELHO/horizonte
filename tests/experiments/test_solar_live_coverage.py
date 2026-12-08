"""solar_live_coverage: coverage anatomy, capacity counterfactual, envelope, blocks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import solar_live_coverage as ex  # noqa: E402


def test_coverage_stats_counts_above_below_and_bias() -> None:
    y = np.array([5.0, 20.0, 1.0, 10.0])
    lo, med, hi = np.full(4, 2.0), np.full(4, 6.0), np.full(4, 12.0)
    s = ex.coverage_stats(y, lo, med, hi)
    assert s["n"] == 4
    assert s["cobertura"] == 0.5  # 5 and 10 are inside [2, 12]
    assert s["acima"] == 0.25 and s["abaixo"] == 0.25
    assert s["vies_mw"] == pytest.approx(np.mean(y - med))
    assert s["vies_pct"] == pytest.approx(100 * np.mean(y - med) / np.mean(y))


def test_coverage_endpoints_count_as_covered() -> None:
    s = ex.coverage_stats(
        np.array([2.0, 12.0]),
        np.array([2.0] * 2),
        np.array([5.0] * 2),
        np.array([12.0] * 2),
    )
    assert s["cobertura"] == 1.0


def test_day_mask_is_clearsky_positive() -> None:
    df = pd.DataFrame({"clearsky_ghi": [0.0, 0.1, 500.0]})
    assert ex.day_mask(df).tolist() == [False, True, True]


def test_hour_block() -> None:
    assert [ex.hour_block(h) for h in (3, 5, 6, 7, 8, 15, 16, 17, 18, 20)] == [
        "noite", "nascer_por", "nascer_por", "borda", "nucleo", "nucleo",
        "borda", "nascer_por", "nascer_por", "noite",
    ]  # fmt: skip


def test_block_coverage_needs_consecutive_issue_days() -> None:
    d = pd.to_datetime(
        ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-05", "2026-01-06"]
    )
    ok = pd.Series([4, 4, 0, 4, 4])  # covered hours per issue day, 4 hours each
    n = pd.Series([4] * 5)
    b = ex.block_coverage(
        pd.DataFrame({"covered": ok.to_numpy(), "n": n.to_numpy()}, index=d), k=3
    )
    # only 01-01..01-03 is three consecutive days; windows over the gap are dropped
    assert list(b.index) == [pd.Timestamp("2026-01-01")]
    assert b.iloc[0] == pytest.approx(8 / 12)


def test_share_leq() -> None:
    assert ex.share_leq(0.5, np.array([0.1, 0.5, 0.9, 1.0])) == 0.5
    assert ex.share_leq(0.0, np.array([0.1])) == 0.0


def test_cap_asof_is_a_step_function_and_mean_cap_windows() -> None:
    a = pd.DataFrame(
        {"date": pd.to_datetime(["2026-01-01", "2026-01-11"]), "SOL": [100.0, 200.0]}
    )
    days = pd.to_datetime(["2025-12-31", "2026-01-05", "2026-01-11", "2026-03-01"])
    got = ex.cap_asof(a, days)
    assert got.iloc[1:].tolist() == [100.0, 200.0, 200.0]
    assert np.isnan(got.iloc[0])
    # mean over the 20 days before 2026-01-21 (01-01..01-20): 10 days at 100, 10 at 200
    assert ex.mean_cap(a, pd.Timestamp("2026-01-21"), 20) == pytest.approx(150.0)


def test_cap_counterfactual_coverage_rises_when_fleet_grew() -> None:
    y = np.array([110.0, 110.0])
    lo, hi = np.array([80.0, 80.0]), np.array([100.0, 100.0])
    assert (
        ex.cap_counterfactual_coverage(y, lo, hi, cap_ref=100.0, cap_live=100.0) == 0.0
    )
    assert (
        ex.cap_counterfactual_coverage(y, lo, hi, cap_ref=100.0, cap_live=121.0) == 1.0
    )


def test_envelope_uses_only_the_60_days_before_the_issue_day() -> None:
    idx = pd.date_range("2026-01-01", periods=24 * 10, freq="h", tz="America/Fortaleza")
    y = pd.Series(
        np.where(idx.hour == 12, np.arange(len(idx)) // 24 + 1.0, 0.0), index=idx
    )
    env = ex.envelope_table(y, days=5, q=1.0)
    # issue day 2026-01-08: window 01-03..01-07 -> hour 12 values 3..7, max 7
    assert env.loc[pd.Timestamp("2026-01-08"), 12] == 7.0
    # the issue day's own value (8) and later never leak in
    assert env.loc[pd.Timestamp("2026-01-07"), 12] == 6.0


def test_kt_class_cuts() -> None:
    got = ex.kt_class(np.array([0.1, 0.4, 0.74, 0.75, 1.1]))
    assert list(got) == ["baixo", "medio", "medio", "alto", "alto"]


def test_ceiling_stats() -> None:
    y = np.array([90.0, 110.0, 120.0])
    s = ex.ceiling_stats(y, np.full(3, 80.0), np.full(3, 115.0), 100.0)
    assert s["horas_y_acima_scale"] == 2
    assert s["cobertura_nelas"] == 0.5  # 110 is inside [80, 115], 120 is not
    assert s["max_y_sobre_scale"] == 1.2 and s["max_q90_sobre_scale"] == 1.15
