"""H136 (docs/results/ne_m_season_bias.md): the new pieces, against hand-made cases."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))

import ne_m_season_bias as h136  # noqa: E402


def test_circular_draws_sample_the_edge_days_as_often_as_the_middle():
    d = h136.circular_draws(30, n_boot=2000)
    counts = np.bincount(d.ravel(), minlength=30)
    # each day is drawn n_boot * n_days / n_days = 2000 times on average
    assert counts.min() > 0.85 * counts.mean() and counts.max() < 1.15 * counts.mean()
    assert d.shape == (2000, 30) and d.max() == 29


def test_circular_ci_of_a_constant_ratio_is_that_ratio():
    days = np.repeat(np.arange(20), 24)
    ref = np.random.default_rng(1).uniform(1, 5, len(days))
    point, lo, hi = h136.circular_skill_ci(0.9 * ref, ref, days)
    assert np.allclose([point, lo, hi], 0.1)


def test_monthly_mad_by_hand():
    assert np.isclose(h136.monthly_mad({"a": 0.6, "b": 0.4, "c": 0.5}), 0.2 / 3)


def _g(**over) -> dict:
    g = {
        "vs": {
            "Mh_M": {"crps": [0.02, 0.01, 0.03]},
            "Mh_Mhp": {"crps": [0.03, 0.01, 0.05]},
        },
        "below": {"Mh": [0.52, 0.5, 0.55], "M": [0.55, 0.5, 0.6]},
        "mad": {"Mh": 0.04, "M": 0.07},
        "coverage": {"Mh": [0.80, 0.78, 0.82]},
        "months": {"2026-01": {"crps": [0.0, -0.01, 0.01]}},
    }
    for path, value in over.items():
        node = g
        *head, last = path.split("__")
        for k in head:
            node = node[k]
        node[last] = value
    return g


def test_gate_passes_when_all_six_hold_and_each_item_alone_fails_it():
    assert h136.gate(_g())["passes"]
    cases = {
        "1_crps": {"vs__Mh_M__crps": [0.02, 0.0, 0.03]},
        "2_median": {"below__Mh": [0.44, 0.4, 0.5]},
        "3_median_by_month": {"mad__Mh": 0.07},
        "4_coverage": {"coverage__Mh": [0.8201, 0.8, 0.84]},
        "5_no_month_worse": {"months__2026-01__crps": [-0.02, -0.03, -0.001]},
        "6_placebo": {"vs__Mh_Mhp__crps": [0.01, -0.001, 0.02]},
    }
    for item, over in cases.items():
        v = h136.gate(_g(**over))
        assert not v["passes"] and v["first_failed"] == item, item
    assert h136.gate(_g(coverage__Mh=[0.78, 0.77, 0.79]))["passes"]  # edge


def _rows(issue_days: list[str]) -> tuple[dict, np.ndarray]:
    days = np.repeat(pd.DatetimeIndex(issue_days).to_numpy(), 24)
    hours = np.tile(np.arange(24), len(issue_days))
    target = pd.DatetimeIndex(
        days + pd.to_timedelta(1, "D") + pd.to_timedelta(hours, "h")
    ).tz_localize("-03:00")
    rng = np.random.default_rng(0)
    y = rng.uniform(1000, 5000, len(days))
    out = {}
    for i, k in enumerate(("P", *h136.ARMS)):
        q50 = y + rng.normal(0, 300, len(y)) + 50 * i
        out[k] = {
            "y": y, "q50": q50, "lo": q50 - 800, "hi": q50 + 800,
            "dense": q50[:, None] + np.linspace(-1000, 1000, 99)[None, :],
            "target_time": target,
        }  # fmt: skip
    return out, days


def test_months_are_the_target_months_not_the_issue_months():
    rows, days = _rows(
        ["2025-03-01", "2025-03-02", "2026-01-30", "2026-01-31", "2026-02-01"]
    )
    res = h136.evaluate(rows, days)
    months = res["gate"]["months"]
    # issue 01-30 targets 01-31; issues 01-31 and 02-01 target February
    assert months["2026-01"]["hours"] == 24 and months["2026-02"]["hours"] == 48
    assert res["gate"]["days"] == 3 and res["dev"]["days"] == 2
    m = months["2026-02"]
    sel = np.asarray(pd.DatetimeIndex(rows["P"]["target_time"]).month == 2)
    want = float(np.mean(rows["P"]["y"][sel] <= rows["Mh"]["q50"][sel]))
    assert m["below"]["Mh"] == want
