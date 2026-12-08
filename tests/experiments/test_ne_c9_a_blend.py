"""H129 (docs/results/ne_c9_a_blend.md): the blend, the placebo's lag, the weight rule
and the gate, against values worked out by hand."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_c9_a_blend as hb  # noqa: E402


def _raw(days: list[str], q: list[list[float]]) -> pd.DataFrame:
    df = pd.DataFrame({"issue_date": pd.to_datetime(days), "hour": 0, "y": 1.0})
    df[hb.LEVELS] = np.asarray(q, float)
    return df


def test_the_blend_is_the_weighted_mean_of_the_raw_quantiles() -> None:
    a = _raw(["2025-01-01"], [[100.0, 200.0, 300.0]])
    c = _raw(["2025-01-01"], [[0.0, 100.0, 500.0]])
    got = hb.blend(a, c, 0.25)[hb.LEVELS].to_numpy()[0]
    # 0.25 * c + 0.75 * a, by hand
    assert got.tolist() == [75.0, 175.0, 350.0]


def test_crossed_quantiles_are_sorted_back() -> None:
    a = _raw(["2025-01-01"], [[100.0, 110.0, 120.0]])
    c = _raw(["2025-01-01"], [[300.0, 0.0, 10.0]])
    got = hb.blend(a, c, 0.5)[hb.LEVELS].to_numpy()[0]
    assert got.tolist() == [55.0, 65.0, 200.0]  # (200, 55, 65) sorted


def test_arms_on_different_rows_are_refused() -> None:
    a = _raw(["2025-01-01"], [[1.0, 2.0, 3.0]])
    c = _raw(["2025-01-02"], [[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError):
        hb.blend(a, c, 0.5)


def test_the_placebo_takes_the_same_hour_seven_issue_days_before() -> None:
    days = pd.date_range("2025-01-01", periods=10).strftime("%Y-%m-%d").tolist()
    c = _raw(days, [[d, d + 1, d + 2] for d in range(10)])
    got = hb.lagged(c)
    assert got[hb.LEVELS].iloc[:7].isna().all().all()  # no D-7 row in the frame
    assert got["q0.5"].iloc[7:].tolist() == [1.0, 2.0, 3.0]  # rows 0..2, 7 days on
    assert got["issue_date"].tolist() == c["issue_date"].tolist()


def test_the_weight_is_the_smallest_crps_and_a_tie_goes_to_the_smaller() -> None:
    assert hb.pick_weight({0.25: 10.2, 0.5: 10.1, 0.75: 10.3}) == 0.5
    assert hb.pick_weight({0.25: 10.10001, 0.5: 10.10004, 0.75: 11.0}) == 0.25


def _res(**over: object) -> dict:
    g = {
        "M_A": {"crps": [0.03, 0.01, 0.05]},
        "M_Mp": {"crps": [0.02, 0.005, 0.04]},
        "below": {"M": [0.52, 0.5, 0.55], "A": [0.62, 0.6, 0.66]},
        "coverage": {"M": [0.80, 0.78, 0.82]},
        "months": {"2026-01": {"crps": [0.01, -0.02, 0.04]}},
    }
    g.update(over)
    return {"gate": g}


def test_the_gate_passes_only_with_all_five_items() -> None:
    assert hb.gate(_res())["passes"] is True
    failing = {
        "1_crps": {"M_A": {"crps": [0.03, -0.001, 0.05]}},
        "2_median": {"below": {"M": [0.35, 0.3, 0.4], "A": [0.62, 0.6, 0.66]}},
        "3_coverage": {"coverage": {"M": [0.775, 0.76, 0.79]}},
        "4_no_month_worse": {"months": {"2026-02": {"crps": [-0.05, -0.08, -0.01]}}},
        "5_placebo": {"M_Mp": {"crps": [0.0, -0.01, 0.01]}},
    }
    for item, over in failing.items():
        got = hb.gate(_res(**over))
        assert got[item] is False and got["passes"] is False, item
        assert all(v for k, v in got.items() if k not in (item, "passes")), item


def _delivered(days: list[str], y: list[float], v: list[float]) -> pd.DataFrame:
    """A delivered arm whose every quantile is ``v``: its CRPS is |y - v| exactly."""
    d = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(days),
            "hour": 0,
            "target_time": pd.to_datetime(days) + pd.Timedelta(days=1),
            "y": np.asarray(y, float),
            "q0.5": np.asarray(v, float),
            "conf_lo": np.asarray(v, float) - 1.0,
            "conf_hi": np.asarray(v, float) + 1.0,
        }
    )
    d.attrs["dense"] = np.repeat(np.asarray(v, float)[:, None], 99, axis=1)
    return d


def test_evaluate_picks_w_on_2025_only_and_scores_m_against_a_with_the_right_sign() -> (
    None
):
    # 8 issue days: 4 in 2025, 4 in the 2026 gate; y = 100 everywhere
    days = [f"2025-03-0{i}" for i in range(1, 5)] + [
        f"2026-03-0{i}" for i in range(1, 5)
    ]
    y = [100.0] * 8
    err = {  # |error| per arm: 2025 then 2026
        "P": [50] * 8,
        "A": [40] * 8,
        "C9": [30] * 8,
        "M0.25": [20] * 4 + [1] * 4,  # the best in 2026, but not in 2025
        "M0.5": [10] * 4 + [5] * 4,  # the best in 2025: must be the one picked
        "M0.75": [15] * 4 + [2] * 4,
        "Mp0.25": [60] * 8,
        "Mp0.5": [80] * 8,
        "Mp0.75": [60] * 8,
    }
    arms = {k: _delivered(days, y, [100.0 + e for e in v]) for k, v in err.items()}
    res = hb.evaluate(arms, None)
    assert res["w"] == 0.5
    assert res["dev_days"] == 4 and res["gate_days"] == 4
    assert res["grid_2025"] == {"0.25": 20.0, "0.5": 10.0, "0.75": 15.0}
    g = res["gate"]
    assert g["crps"]["A"] == 40.0 and g["crps"]["M0.5"] == 5.0  # 2026 rows only
    assert g["M_A"]["crps"][0] == pytest.approx(1 - 5 / 40)  # positive = M better
    assert g["M_Mp"]["crps"][0] == pytest.approx(1 - 5 / 80)  # the placebo of w
    assert g["below"]["M"][0] == 1.0  # the q50 is above y on every row: y <= q50


def test_the_gate_edges_are_the_written_ones() -> None:
    # 1 and 5: the CI must be strictly above 0; a lower bound of exactly 0 fails
    assert hb.gate(_res(M_A={"crps": [0.03, 0.0, 0.05]}))["1_crps"] is False
    assert hb.gate(_res(M_Mp={"crps": [0.03, 0.0, 0.05]}))["5_placebo"] is False
    # 2: strictly closer to 0.5, on the point estimate (not the CI)
    tie = {"M": [0.38, 0.3, 0.6], "A": [0.62, 0.6, 0.66]}
    assert hb.gate(_res(below=tie))["2_median"] is False
    # 3: 0.78 and 0.82 are inside, on the point estimate
    for edge in (0.78, 0.82):
        got = hb.gate(_res(coverage={"M": [edge, 0.70, 0.90]}))
        assert got["3_coverage"] is True, edge
    assert hb.gate(_res(coverage={"M": [0.821, 0.80, 0.84]}))["3_coverage"] is False
    # 4: a month fails only when its whole CI is below 0 (upper bound < 0)
    month = {"2026-05": {"crps": [-0.05, -0.10, 0.0]}}
    assert hb.gate(_res(months=month))["4_no_month_worse"] is True
    month = {"2026-05": {"crps": [-0.05, -0.10, -0.0001]}}
    assert hb.gate(_res(months=month))["4_no_month_worse"] is False


def test_the_pit_and_monthly_median_path_runs_on_a_week_of_gate_days() -> None:
    """The descriptive added after the result (judge r5, residual 2) needs one block of
    gate days; with 8 days it runs, and its numbers are the hand-worked ones."""
    days = [f"2025-03-{i:02d}" for i in range(1, 9)] + [
        f"2026-{m:02d}-{d:02d}"
        for m, d in ((3, 1), (3, 2), (3, 3), (3, 4), (4, 1), (4, 2), (4, 3), (4, 4))
    ]
    y = [100.0] * 16

    def arm(offset: float | list[float]) -> pd.DataFrame:
        """q50 = 100 + offset, the grid from q50 - 10 to q50 + 10: y = 100 is above the
        whole grid when offset < -10 (PIT 1) and at its middle when offset = 0."""
        off = np.broadcast_to(np.asarray(offset, float), (16,))
        d = _delivered(days, y, list(100.0 + off))
        d.attrs["dense"] = np.linspace(-10, 10, 99)[None, :] + (100.0 + off)[:, None]
        return d

    arms = {k: arm(0.0) for k in ("P", "Mp0.25", "Mp0.5", "Mp0.75")}
    # M0.5 is the best in 2025 (1 MW off), so it is the M scored below
    arms.update({"M0.25": arm(3.0), "M0.75": arm(3.0), "M0.5": arm(-1.0)})
    # A is centred in 2025 and off only in 2026: a PIT over every row would give KS 0.5
    arms.update({"A": arm([0.0] * 8 + [-50.0] * 8), "C9": arm(5.0)})
    res = hb.evaluate(arms, None)
    assert res["w"] == 0.5
    assert res["gate_days"] == 8 and set(res["pit_2026"]) == {"A", "C9", "M"}
    # y above A's whole 99-level grid (0.01..0.99): its PIT sits at the top, KS ~ 0.99
    assert res["pit_2026"]["A"]["ks"] > 0.95
    assert res["pit_2026"]["M"]["ks"] < res["pit_2026"]["A"]["ks"]
    # P(y <= q50) by month: A's q50 (50) is below y, C9's (105) above, M's (99) below
    assert res["median_by_month"] == {
        "2026-03": {"A": 0.0, "C9": 1.0, "M": 0.0},
        "2026-04": {"A": 0.0, "C9": 1.0, "M": 0.0},
    }
