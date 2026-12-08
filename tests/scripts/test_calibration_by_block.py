"""calibration_by_block: the per-series x 6-h block calibration table, by hand."""

from __future__ import annotations

import calibration_by_block as cb
import numpy as np
import pandas as pd
import pytest


def _rows(
    series: str, day: str, ys: list[float], served: str = "primary"
) -> pd.DataFrame:
    """24 hours, band [10, 30] around q50 = 20; ``ys`` cycles over the hours."""
    issue = pd.Timestamp(day)
    return pd.DataFrame(
        {
            "s": series,
            "issue_date": issue,
            "hour": range(24),
            "y": [ys[h % len(ys)] for h in range(24)],
            "q10": 10.0,
            "q50": 20.0,
            "q90": 30.0,
            "clearsky_ghi": [500.0 if 6 <= h <= 17 else 0.0 for h in range(24)],
            "served_by": served,
        }
    )


def test_counts_match_a_hand_computation() -> None:
    # y cycles 5, 15, 25, 35: below q10, inside & <= q50, inside & > q50, above q90
    j = pd.concat(
        [
            _rows("eol", "2026-10-13", [5, 15, 25, 35]),
            _rows("eol", "2026-10-14", [5, 15, 25, 35]),
        ]
    )
    t = cb.block_table(j, n_boot=50).set_index(["s", "block"])
    whole = t.loc[("eol", "todas")]
    assert whole["days"] == 2 and whole["hours"] == 48
    assert whole["cov"] == pytest.approx(0.5)  # 15 and 25 inside [10, 30]
    assert whole["le50"] == pytest.approx(0.5)  # 5 and 15
    assert whole["below_q10"] == pytest.approx(0.25)
    assert whole["above_q90"] == pytest.approx(0.25)
    # identical days: every bootstrap draw gives the same share, the CI collapses
    assert whole["cov_lo"] == pytest.approx(0.5) and whole["cov_hi"] == pytest.approx(
        0.5
    )
    assert t.loc[("eol", "00–05 h"), "hours"] == 12


def test_solar_counts_daylight_only() -> None:
    t = cb.block_table(_rows("sol", "2026-10-13", [15]), n_boot=10).set_index(
        ["s", "block"]
    )
    assert t.loc[("sol", "todas"), "hours"] == 12  # clearsky_ghi > 0 from 06 to 17 h
    assert ("sol", "18–23 h") not in t.index


def test_last_resort_rows_stay_out_of_the_table() -> None:
    j = pd.concat(
        [
            _rows("eol", "2026-10-13", [15]),
            _rows("eol", "2026-10-14", [500], served="climatology"),
        ]
    )
    t = cb.block_table(j, n_boot=10).set_index(["s", "block"])
    assert t.loc[("eol", "todas"), "days"] == 1
    assert t.loc[("eol", "todas"), "cov"] == pytest.approx(1.0)
    assert cb.last_resort_days(j) == ["eol 2026-10-14"]


def test_bootstrap_resamples_days_not_hours() -> None:
    # day A all inside, day B all outside: with 2 days the draws are AA, AB, BA, BB,
    # so the share is 0, 0.5 or 1 and never anything an hour-level resample would give
    j = pd.concat([_rows("eol", "2026-10-13", [15]), _rows("eol", "2026-10-14", [50])])
    draws = cb.day_bootstrap(
        j.assign(v=(j["y"] <= 30).astype(float)), "v", 400, np.random.default_rng(0)
    )
    assert set(np.round(draws, 6)) <= {0.0, 0.5, 1.0}
