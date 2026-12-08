"""H123 (docs/results/ne_tsfm_chronos2.md): the Chronos-2 inputs see y only up to
D-1 23:00 and the covariates of the right issue day; D+1 lands on its own rows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_tsfm_chronos2 as h123  # noqa: E402

TZ = "-03:00"


def _world() -> tuple[pd.DataFrame, pd.Series]:
    """y = hours since the start; a frame of issue days 2024-10-01..03 whose feature
    ``f`` encodes the issue day and hour (issue day d, hour h -> 100 * d + h)."""
    t = pd.date_range("2023-08-01", "2024-10-05 23:00", freq="h", tz=TZ)
    y = pd.Series(np.arange(len(t), dtype=float), index=t)
    rows = []
    for d in pd.date_range("2024-09-30", "2024-10-03"):
        for h in range(24):
            tt = (d + pd.Timedelta(days=1, hours=h)).tz_localize(TZ)
            rows.append({"issue_date": d, "hour": h, "target_time": tt,
                         "y": y[tt], "f": 100.0 * d.day + h})  # fmt: skip
    return pd.DataFrame(rows), y


def test_context_ends_at_d_minus_1_2300_and_covariates_come_from_their_issue_day():
    frame, y = _world()
    cov = h123.covariate_series(frame, ["f"])
    inp = h123.day_input(y, cov, pd.Timestamp("2024-10-02"), ["f"])
    assert len(inp["target"]) == h123.CONTEXT
    assert inp["target"][-1] == y[pd.Timestamp("2024-10-01 23:00", tz=TZ)]
    fut = inp["future_covariates"]["f"]
    assert len(fut) == h123.HORIZON
    # D 00:00..23:00 from the issue of D-1 (10-01), D+1 from the issue of D (10-02)
    assert fut[0] == 100 * 1 + 0 and fut[23] == 100 * 1 + 23
    assert fut[24] == 100 * 2 + 0 and fut[47] == 100 * 2 + 23
    past = inp["past_covariates"]["f"]
    assert past[-1] == 100 * 30 + 23  # 10-01 23:00 is the issue of 09-30, hour 23
    assert np.isnan(past[0])  # before the frame starts


def test_walk_puts_the_last_24_steps_on_the_issue_rows(monkeypatch):
    frame, y = _world()
    monkeypatch.setattr(h123, "WARMUP_START", pd.Timestamp("2024-10-01"))

    def echo(inp):  # the quantiles are the future covariate, unsorted on purpose
        f = inp["future_covariates"]["f"]
        return np.stack([f + 1, f, f - 1])

    out = h123.chronos_walk(frame, y, ["f"], echo)
    days = list(pd.date_range("2024-10-01", "2024-10-03"))
    assert sorted(out["issue_date"].unique()) == days
    got = out.merge(frame, on=["issue_date", "hour"])
    assert np.array_equal(got["q0.5"], got["f"])  # issue d, hour h -> row (d, h)
    assert (got["q0.1"] < got["q0.5"]).all() and (got["q0.5"] < got["q0.9"]).all()


def test_a_gap_in_the_context_fails_loud():
    frame, y = _world()
    y = y.copy()
    y[pd.Timestamp("2024-09-15 05:00", tz=TZ)] = np.nan
    with pytest.raises(RuntimeError, match="gap"):
        cov = h123.covariate_series(frame, [])
        h123.day_input(y, cov, pd.Timestamp("2024-10-02"), [])


def test_arm_covariates_are_the_9_indices_and_the_9_points():
    places = ("fortaleza", "mossoro", "caetite", "idx_n", "idx_c", "idx_s")
    winds = [
        f"nwp{m}_wind_speed_100m_{p}" for m in ("", "_ifs", "_icon") for p in places
    ]
    feats = ["hour", *winds, "nwp_cloud_cover_fortaleza"]
    c = h123.arm_covariates(feats)
    assert c["C0"] == [] and len(c["C9"]) == 9 and len(c["C18"]) == 18
    assert all("_idx_" in x for x in c["C9"]) and c["C18"][:9] == c["C9"]
