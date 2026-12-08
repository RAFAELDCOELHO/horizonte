"""H135 (docs/results/ne_c9_a_blend_season.md): the per-row blend, the month groups,
the weight rule and the gate, against values worked out by hand."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_c9_a_blend_season as hs  # noqa: E402


def _raw(q: list[list[float]]) -> pd.DataFrame:
    d = pd.DataFrame(
        {"issue_date": pd.to_datetime(["2025-01-01", "2025-07-01"]), "hour": 0}
    )
    d[["q0.1", "q0.5", "q0.9"]] = np.asarray(q, float)
    return d


def test_each_row_gets_its_own_weight_by_hand() -> None:
    a = _raw([[100, 200, 300], [100, 200, 300]])
    c = _raw([[0, 100, 500], [0, 100, 500]])
    got = hs.blend_by_row(a, c, np.array([0.5, 1.0]))[["q0.1", "q0.5", "q0.9"]]
    assert got.to_numpy().tolist() == [[50.0, 150.0, 400.0], [0.0, 100.0, 500.0]]
    with pytest.raises(ValueError):
        hs.blend_by_row(a, c.assign(hour=1), np.array([0.5, 0.5]))


def test_the_high_group_is_strictly_above_0_55() -> None:
    high, rest = hs.month_groups({1: 0.40, 4: 0.55, 5: 0.551, 7: 0.70})
    assert high == {5, 7}  # 0.55 itself is not high
    assert rest == set(range(1, 13)) - {5, 7}


def test_the_weight_tie_goes_to_the_one_nearest_0_5_then_the_smaller() -> None:
    assert hs.pick_weight({0.25: 10.0, 0.5: 9.0, 0.75: 11.0, 1.0: 12.0}) == 0.5
    assert hs.pick_weight({0.25: 9.00001, 0.5: 12.0, 0.75: 9.00004, 1.0: 12.0}) == 0.25
    tie = {0.25: 9.0, 0.5: 12.0, 0.75: 9.0, 1.0: 9.0}  # 0.25 and 0.75 equally near
    assert hs.pick_weight(tie) == 0.25
    assert hs.pick_weight({0.25: 12.0, 0.5: 12.0, 0.75: 9.0, 1.0: 9.0}) == 0.75


def _g(**over: object) -> dict:
    g = {
        "S_M": {"crps": [0.02, 0.005, 0.04]},
        "below": {"S": [0.52, 0.5, 0.55], "M": [0.55, 0.5, 0.6]},
        "below_high": {"S": 0.53, "M": 0.62},
        "coverage": {"S": [0.80, 0.78, 0.82]},
        "months": {"2026-05": {"crps": [0.01, -0.02, 0.03]}},
    }
    g.update(over)
    return g


def test_the_gate_passes_only_with_all_five_items() -> None:
    assert hs.gate(_g())["passes"] is True
    failing = {
        "1_crps": {"S_M": {"crps": [0.02, 0.0, 0.04]}},
        "2_median": {"below": {"S": [0.40, 0.35, 0.45], "M": [0.55, 0.5, 0.6]}},
        "3_median_high": {"below_high": {"S": 0.70, "M": 0.62}},
        "4_coverage": {"coverage": {"S": [0.821, 0.8, 0.84]}},
        "5_no_month_worse": {"months": {"2026-06": {"crps": [-0.05, -0.08, -0.001]}}},
    }
    for item, over in failing.items():
        got = hs.gate(_g(**over))
        assert got[item] is False and got["passes"] is False, item
        assert all(v for k, v in got.items() if k not in (item, "passes")), item


def test_a_crossed_row_comes_back_sorted() -> None:
    a = _raw([[100, 110, 120], [100, 110, 120]])
    c = _raw([[300, 0, 10], [300, 0, 10]])
    got = hs.blend_by_row(a, c, np.array([0.5, 0.5]))[["q0.1", "q0.5", "q0.9"]]
    assert got.to_numpy()[0].tolist() == [55.0, 65.0, 200.0]  # (200, 55, 65) sorted


def test_a_tie_with_0_5_goes_to_0_5() -> None:
    assert hs.pick_weight({0.25: 9.0, 0.5: 9.0, 0.75: 12.0, 1.0: 12.0}) == 0.5


def test_the_gate_edges_are_the_written_ones() -> None:
    month = {"2026-06": {"crps": [-0.05, -0.10, 0.0]}}  # upper bound 0: not all < 0
    assert hs.gate(_g(months=month))["5_no_month_worse"] is True
    for edge in (0.78, 0.82):
        assert hs.gate(_g(coverage={"S": [edge, 0.7, 0.9]}))["4_coverage"] is True


def _delivered(target: list[str], y: float, v: list[float]) -> pd.DataFrame:
    tt = pd.to_datetime(target).tz_localize("-03:00")
    d = pd.DataFrame(
        {
            "issue_date": (tt - pd.Timedelta(days=1)).tz_localize(None).normalize(),
            "hour": 0,
            "target_time": tt,
            "y": y,
            "q0.5": np.asarray(v, float),
            "conf_lo": np.asarray(v, float) - 1.0,
            "conf_hi": np.asarray(v, float) + 1.0,
        }
    )
    d.attrs["dense"] = np.repeat(np.asarray(v, float)[:, None], 99, axis=1)
    return d


def test_evaluate_by_hand_sign_and_the_high_months_by_target_month() -> None:
    """Targets 2026-05-01..08 (high, month 5) and 2026-06-01..08 (rest): S is 5 MW
    off everywhere, M 10 MW; S's q50 is below y in May and above in June."""
    import ne_wind_union as union

    target = [f"2026-05-0{i}" for i in range(1, 9)] + [
        f"2026-06-0{i}" for i in range(1, 9)
    ]
    s_v = [95.0] * 8 + [105.0] * 8  # y = 100
    arms = {
        "P": _delivered(target, 100.0, [100.0] * 16),
        "A": _delivered(target, 100.0, [130.0] * 16),
        "C9": _delivered(target, 100.0, [80.0] * 16),
        "M": _delivered(target, 100.0, [110.0] * 16),
        "S": _delivered(target, 100.0, s_v),
    }
    rows = union.align(arms)
    days = rows.pop("_keys")["day"]
    res = hs.evaluate(rows, days, {5}, {"alto": 0.75, "resto": 0.5})
    g = res["gate"]
    assert g["S_M"]["crps"][0] == pytest.approx(1 - 5 / 10)  # positive = S better
    assert g["below_high"] == {"A": 1.0, "M": 1.0, "S": 0.0}  # May targets only
    assert g["below"]["S"][0] == pytest.approx(0.5)
