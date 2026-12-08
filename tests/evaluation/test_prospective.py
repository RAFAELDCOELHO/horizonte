"""Prospective scoreboard: realized joined to locked forecasts, never rewritten."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation.prospective import (
    MIN_ISSUES,
    join_realized,
    median_reliability,
    scoreboard,
)

TZ = "-03:00"


def _forecasts(n_days: int = 3, tech: str = "sol") -> pd.DataFrame:
    rows = []
    for d in range(n_days):
        issue = pd.Timestamp("2026-10-10") + pd.Timedelta(days=d)
        for hour in range(24):
            target = (issue + pd.Timedelta(hours=24 + hour)).tz_localize(TZ)
            rows.append(
                {
                    "issue_date": issue,
                    "tech": tech,
                    "hour": hour,
                    "target_time": target,
                    "q10": 90.0,
                    "q50": 100.0,
                    "q90": 110.0,
                    "persistence": 50.0,
                    "clearsky_ghi": 500.0 if 6 <= hour <= 17 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _realized(value: float, until: str) -> pd.Series:
    index = pd.date_range("2026-10-10", until, freq="1h", tz=TZ)
    return pd.Series(value, index=index)


def test_join_keeps_only_published_targets_and_does_not_mutate() -> None:
    forecasts = _forecasts()
    snapshot = forecasts.copy()
    # Published through 10-12 05:00: D=10-10 (targets 10-11) is complete,
    # D=10-11 (targets 10-12) only partially -> not scored yet.
    joined = join_realized(forecasts, {"sol": _realized(100.0, "2026-10-12 05:00")})
    assert joined["issue_date"].unique().tolist() == [pd.Timestamp("2026-10-10")]
    assert len(joined) == 24
    assert joined["y"].notna().all()
    pd.testing.assert_frame_equal(forecasts, snapshot)


def test_scoreboard_perfect_median_beats_persistence() -> None:
    joined = join_realized(_forecasts(), {"sol": _realized(100.0, "2026-10-20")})
    board = scoreboard(joined, {"sol": 8000.0})
    row = board.loc["sol"]
    assert row["n_issues"] == 3 and row["n_hours"] == 72
    assert row["skill_vs_persistence"] == pytest.approx(1.0)
    assert row["coverage_q10_q90"] == pytest.approx(1.0)
    assert row["crpss_vs_persistence"] > 0.5
    assert bool(row["enough_issues"]) is (3 >= MIN_ISSUES)


def test_scoreboard_solar_coverage_counts_daytime_only() -> None:
    realized = _realized(100.0, "2026-10-20")
    night = realized.index.hour.isin(range(0, 6)) | realized.index.hour.isin(
        range(18, 24)
    )
    realized[night] = 1e6  # night misses must not count for solar
    board = scoreboard(join_realized(_forecasts(), {"sol": realized}), {"sol": 8000.0})
    assert board.loc["sol", "coverage_q10_q90"] == pytest.approx(1.0)
    assert np.isfinite(board.loc["sol", "crps"])


def test_forecasts_issued_after_target_day_start_are_never_scored() -> None:
    forecasts = _forecasts(n_days=2)
    first = forecasts["issue_date"] == pd.Timestamp("2026-10-10")
    # D=10-10 locked on time (13:00 BRT = 16:00 UTC); D=10-11 written late,
    # after its target day (10-12) had already begun — a backfilled forecast.
    forecasts["issued_at"] = pd.Timestamp("2026-10-10 16:00", tz="UTC")
    forecasts.loc[~first, "issued_at"] = pd.Timestamp("2026-10-12 05:00", tz="UTC")
    joined = join_realized(forecasts, {"sol": _realized(100.0, "2026-10-20")})
    assert joined["issue_date"].unique().tolist() == [pd.Timestamp("2026-10-10")]


def test_rolling_scoreboard_reports_ci_and_counts_scored_days() -> None:
    from evaluation.prospective import rolling_scoreboard

    rng = np.random.default_rng(0)
    forecasts = _forecasts(n_days=40)
    realized = _realized(100.0, "2026-11-30")
    realized[:] = 100.0 + rng.normal(0, 5, len(realized))
    joined = join_realized(forecasts, {"sol": realized})
    board = rolling_scoreboard(joined, {"sol": 8000.0}, windows=(30, 90), n_boot=200)
    w30 = board[(board["tech"] == "sol") & (board["window_days"] == 30)].iloc[0]
    w90 = board[(board["tech"] == "sol") & (board["window_days"] == 90)].iloc[0]
    assert w30["n_days"] == 30 and w90["n_days"] == 40  # 90-day window not full
    assert w30["skill_ci_low"] < w30["skill"] < w30["skill_ci_high"]
    assert bool(w90["stable"]) is False  # < 90 scored days


def test_rolling_scoreboard_handles_missing_days_and_tiny_samples() -> None:
    from evaluation.prospective import rolling_scoreboard

    forecasts = _forecasts(n_days=5)
    forecasts = forecasts[forecasts["issue_date"] != pd.Timestamp("2026-10-12")]
    joined = join_realized(forecasts, {"sol": _realized(100.0, "2026-10-20")})
    board = rolling_scoreboard(joined, {"sol": 8000.0}, windows=(30,), n_boot=50)
    row = board.iloc[0]
    assert row["n_days"] == 4  # the missing issue simply isn't counted
    empty = rolling_scoreboard(joined.iloc[0:0], {"sol": 8000.0}, windows=(30,))
    assert empty.empty


def test_missing_forecast_hours_are_skipped_not_poisoning_the_window() -> None:
    from evaluation.prospective import rolling_scoreboard

    forecasts = _forecasts(n_days=5)
    forecasts.loc[forecasts.index[:2], "q50"] = np.nan  # 2 hours never forecast
    forecasts.loc[forecasts.index[30], "persistence"] = np.nan
    joined = join_realized(forecasts, {"sol": _realized(100.0, "2026-10-20")})
    row = rolling_scoreboard(joined, {"sol": 8000.0}, windows=(30,), n_boot=50).iloc[0]
    assert np.isfinite(row["skill"]) and np.isfinite(row["coverage_q10_q90"])
    board = scoreboard(joined, {"sol": 8000.0}).loc["sol"]
    assert np.isfinite(board["skill_vs_persistence"]) and board["n_hours"] == 117


def test_rolling_history_starts_after_min_days() -> None:
    from evaluation.prospective import rolling_history

    rng = np.random.default_rng(3)
    realized = _realized(100.0, "2026-11-30")
    realized[:] = 100.0 + rng.normal(0, 5, len(realized))
    joined = join_realized(_forecasts(n_days=12), {"sol": realized})
    hist = rolling_history(joined, window=30, min_days=7, n_boot=50)
    sol = hist[hist["tech"] == "sol"]
    assert len(sol) == 12 - 7 + 1
    assert sol["n_days"].tolist() == list(range(7, 13))


def test_last_history_point_equals_the_window_row_with_default_resampling() -> None:
    from evaluation.prospective import rolling_history, rolling_scoreboard

    rng = np.random.default_rng(5)
    realized = _realized(100.0, "2026-12-20")
    realized[:] = 100.0 + rng.normal(0, 5, len(realized))
    joined = join_realized(_forecasts(n_days=30), {"sol": realized})
    last = rolling_history(joined, window=30, min_days=7).iloc[-1]
    row = rolling_scoreboard(joined, {"sol": 8000.0}, windows=(30,)).iloc[0]
    assert last["n_days"] == row["n_days"]
    assert (last["skill"], last["ci_low"], last["ci_high"]) == (
        row["skill"],
        row["skill_ci_low"],
        row["skill_ci_high"],
    )


def test_reference_capacity_is_the_backtest_normalization() -> None:
    from data.sources.ons import load_capacity_reference
    from evaluation.prospective import NORMALIZATION_NOTE, reference_capacity

    ref = load_capacity_reference()["NE"]
    assert reference_capacity() == {"sol": ref["SOL"], "eol": ref["EOL"]}
    assert "mesma normalização do backtest" in NORMALIZATION_NOTE
    assert f"SOL {ref['SOL']:.0f} MW" in NORMALIZATION_NOTE


def _plant_forecasts(plants: dict[str, float], n_days: int = 10) -> pd.DataFrame:
    """Per-plant log: a ``plant_id`` column next to ``tech`` (wind here)."""
    frames = []
    for pid, level in plants.items():
        f = _forecasts(n_days=n_days, tech="eol")
        for col in ("q10", "q50", "q90", "persistence"):
            f[col] = f[col] / 100.0 * level
        frames.append(f.assign(plant_id=pid))
    return pd.concat(frames, ignore_index=True)


def test_scoreboard_can_be_keyed_by_plant_with_its_own_capacity_and_mae() -> None:
    from evaluation.prospective import rolling_scoreboard

    forecasts = _plant_forecasts({"a": 10.0, "b": 40.0})
    # plant a is forecast right (q50 = 10), plant b is 8 MW off (q50 = 40, real 32)
    realized = {"a": _realized(10.0, "2026-10-30"), "b": _realized(32.0, "2026-10-30")}
    joined = join_realized(forecasts, realized, key="plant_id")
    assert sorted(joined["plant_id"].unique()) == ["a", "b"]
    board = rolling_scoreboard(
        joined, {"a": 10.0, "b": 40.0}, key="plant_id", windows=(30,), n_boot=50
    ).set_index("plant_id")
    assert board.loc["a", "n_days"] == 10 == board.loc["b", "n_days"]
    assert board.loc["a", "mae_mw"] == pytest.approx(0.0)
    assert board.loc["b", "mae_mw"] == pytest.approx(8.0)
    # CRPS is normalized by each plant's own capacity (b: 8 MW error on 40 MW)
    assert board.loc["b", "crps"] > board.loc["a", "crps"]


def test_plant_history_and_cumulative_board_accept_the_key() -> None:
    from evaluation.prospective import rolling_history

    forecasts = _plant_forecasts({"a": 10.0})
    joined = join_realized(
        forecasts, {"a": _realized(9.0, "2026-10-30")}, key="plant_id"
    )
    hist = rolling_history(joined, key="plant_id", min_days=7, n_boot=30)
    assert hist["plant_id"].unique().tolist() == ["a"] and len(hist) == 4


def _median_joined(n_days: int, share_below: float) -> pd.DataFrame:
    """``share_below`` of the hours realize below the published q50 (y < 100)."""
    joined = join_realized(_forecasts(n_days), {"sol": _realized(100.0, "2026-12-30")})
    below = np.arange(len(joined)) < share_below * len(joined)
    joined["y"] = np.where(below, 90.0, 110.0)
    return joined


def test_median_reliability_is_the_share_of_hours_at_or_below_q50() -> None:
    joined = _median_joined(MIN_ISSUES, 0.65)
    got = median_reliability(joined)
    assert got.loc["sol"] == pytest.approx(0.65, abs=0.01)


def test_median_reliability_of_the_solar_counts_daytime_hours_only() -> None:
    # Night hours (clear-sky GHI 0) realize 0 MW, at or below any q50 >= 0: counting
    # them reads as a low median. The protocol masks solar to daytime
    # (config/eval_protocol.toml solar_mask), as the coverage already does. Oracle by
    # hand: every daytime hour (6..17 h) realizes above q50 -> 0.0 for the solar; the
    # wind has no mask, so its 12 night hours of 24 at y = 0 <= q50 read 0.5.
    realized = _realized(0.0, "2026-12-30")
    realized[(realized.index.hour >= 6) & (realized.index.hour <= 17)] = 110.0
    forecasts = pd.concat([_forecasts(MIN_ISSUES, t) for t in ("sol", "eol")])
    joined = join_realized(forecasts, {"sol": realized, "eol": realized})
    got = median_reliability(joined)
    assert got.loc["sol"] == 0.0
    assert got.loc["eol"] == 0.5


def test_median_reliability_is_withheld_below_the_issue_gate() -> None:
    joined = _median_joined(MIN_ISSUES - 1, 0.65)
    assert np.isnan(median_reliability(joined).loc["sol"])
