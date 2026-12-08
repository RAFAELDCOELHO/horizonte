"""scripts/plant_cut_prospective.py: served plant D+1 error by hour block x cut state."""

# ruff: noqa: E501
from __future__ import annotations

import numpy as np
import pandas as pd
import plant_cut_prospective as pc

TZ = "America/Fortaleza"


def _log(day: str, served_by: str | None, q50: float) -> pd.DataFrame:
    t = pd.date_range(
        pd.Timestamp(day, tz=TZ) + pd.Timedelta(days=1), periods=24, freq="h"
    )
    f = pd.DataFrame(
        {
            "issue_date": day,
            "plant_id": "cacimbas",
            "hour": np.arange(24),
            "target_time": t,
            "q10": q50 - 10.0,
            "q50": q50,
            "q90": q50 + 10.0,
        }
    )
    if served_by is not None:
        f["served_by"] = served_by
    return f


def test_served_rows_keep_old_schema_days_and_drop_the_climatology(tmp_path) -> None:  # noqa: ANN001
    _log("2026-10-13", None, 50.0).to_parquet(tmp_path / "D+1_2026-10-13.parquet")
    _log("2026-10-25", "climatology", 50.0).to_parquet(
        tmp_path / "D+1_2026-10-25.parquet"
    )
    _log("2026-10-26", "primary", 50.0).to_parquet(tmp_path / "D+1_2026-10-26.parquet")
    _log("2026-10-12", "primary", 50.0).to_parquet(tmp_path / "D+1_2026-10-12.parquet")
    rows = pc.served_rows(tmp_path, "cacimbas", start="2026-10-13")
    assert sorted(rows["issue_date"].unique()) == ["2026-10-13", "2026-10-26"]


def test_cell_numbers_by_hand() -> None:
    """Two days, q50 = 50, band 40..60. Day 1: y = 45 all day, a 20 MW cut at 06-11 h.
    Day 2: y = 65 all day, no cut. Values computed by hand, not by the formula."""
    rows = pd.concat(
        [_log("2026-11-01", "primary", 50.0), _log("2026-11-02", "primary", 50.0)]
    )
    t = pd.DatetimeIndex(rows["target_time"])
    y = pd.Series(np.where(t.day == 2, 45.0, 65.0), index=t)
    cut = pd.Series(
        np.where((t.day == 2) & (t.hour >= 6) & (t.hour < 12), 20.0, 0.0), index=t
    )
    tab = pc.cut_table(rows, y, cut, prev=None, capacity=100.0, boot=50)
    cell = tab.loc[("06-11", "com corte")]
    assert cell["days"] == 1 and cell["hours"] == 6
    assert cell["bias"] == 5.0  # 50 - 45
    assert cell["bias_potential"] == -15.0  # 50 - (45 + 20)
    assert cell["coverage"] == 1.0 and cell["p_le_q50"] == 1.0
    free = tab.loc[("06-11", "sem corte")]  # day 2, y = 65 above q90 = 60
    assert free["bias"] == -15.0 and free["coverage"] == 0.0 and free["p_gt_q90"] == 1.0
    whole = tab.loc[("todas", "todas")]
    assert whole["days"] == 2 and whole["hours"] == 48 and whole["bias"] == -5.0
    assert whole["p_le_q50"] == 0.5
    ramp = tab.loc[("18-19 h", "todas")]
    assert ramp["hours"] == 4 and ramp["bias"] == -5.0
    assert whole["lo"] <= whole["bias"] <= whole["hi"]


def test_an_hour_without_realized_is_left_out() -> None:
    rows = _log("2026-11-01", "primary", 50.0)
    t = pd.DatetimeIndex(rows["target_time"])
    y = pd.Series(50.0, index=t[:12])  # only the first 12 hours were published
    cut = pd.Series(10.0, index=t[:6])  # known for 6 of the 12 hours; unknown = no cut
    tab = pc.cut_table(rows, y, cut, prev=None, capacity=100.0, boot=10)
    assert tab.loc[("todas", "todas"), "hours"] == 12
    assert tab.loc[("todas", "todas"), "cut"] == 5.0  # 6 x 10 MW over 12 hours
    assert tab.loc[("todas", "todas"), "bias_potential"] == -5.0
