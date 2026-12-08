"""H143 (docs/results/plant_rev_coverage.md): the revision signal, the scale rule, the
spread the calibrator reads, the conditioned jumps and the gate's reuse, against values
worked out by hand."""

# ruff: noqa: E501
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import plant_rev_coverage as h143  # noqa: E402

TZ = "-03:00"


def _frame(
    days: list[str], w: list[float], q50: list[float] | None = None, hour: int = 0
) -> pd.DataFrame:
    q50 = q50 or [50.0] * len(days)
    d = pd.to_datetime(days)
    return pd.DataFrame(
        {
            "issue_date": d,
            "hour": hour,
            "target_time": (d + pd.Timedelta(days=1, hours=hour)).tz_localize(TZ),
            "q0.5": q50,
            "q0.1": np.asarray(q50) - np.asarray(w) / 2,
            "q0.9": np.asarray(q50) + np.asarray(w) / 2,
        }
    )


def test_the_revision_is_today_d1_minus_yesterdays_d2_for_the_same_target() -> None:
    f = _frame(
        ["2025-03-02", "2025-03-03", "2025-03-04"], [10, 10, 10], q50=[50.0, 60.0, 70.0]
    )
    t = f["target_time"]
    d2 = pd.DataFrame(
        {
            # issued the day before each D+1 issue, for the same target: 45 and 66
            "issue_date": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-03-01"]),
            "target_time": [
                t[0],
                t[1],
                t[2],
            ],  # the 3rd was issued 3 days before: not D-1
            "q0.5": [45.0, 66.0, 1.0],
        }
    )
    r = h143.revision(f, d2)
    assert r[0] == 5.0 and r[1] == -6.0 and np.isnan(r[2])
    assert np.isnan(h143.revision(f, d2.iloc[:1])[1])  # no D+2 row: NaN, no fill
    with pytest.raises(RuntimeError, match="two issues"):
        h143.revision(f, pd.concat([d2, d2.iloc[:1]]))


def test_the_scale_rule_hand_worked() -> None:
    days = [
        "2025-03-01",
        "2025-03-02",
        "2025-03-03",
        "2025-03-04",
        "2025-03-05",
        "2025-03-07",
    ]
    f = _frame(days, [10, 14, 9, 9, 20, 30])
    r = np.array([5.0, 1.0, -10.0, 0.0, np.nan, 2.0])
    s, counts = h143.scale(f, r)
    # d1: first day -> w = 10; d2: step +4 > |r| 1 -> 11; d3: step -2 <= 10 -> w = 9;
    # d4: step 0 <= 0 -> 9; d5: no r -> w = 20; d7: no row on d6 -> w = 30
    assert s.tolist() == [10.0, 11.0, 9.0, 9.0, 20.0, 30.0]
    assert counts == {"reset": 2, "no_r": 1, "limited": 1, "followed": 2}


def test_the_scale_is_per_hour_and_infinite_revisions_give_the_width_bit_for_bit() -> (
    None
):
    a = _frame(["2025-03-01", "2025-03-02"], [10, 30], hour=0)
    b = _frame(["2025-03-01", "2025-03-02"], [7.3, 0.1], hour=5)
    f = pd.concat([b, a], ignore_index=True)  # interleaved hours, out of order
    s, _ = h143.scale(f, np.array([np.nan, 1.0, np.nan, 2.0]))
    assert s.tolist() == pytest.approx(
        [7.3, 6.3, 10.0, 12.0]
    )  # hour 5: 7.3 - 1; hour 0: 10 + 2
    w = (f["q0.9"] - f["q0.1"]).to_numpy()
    s_inf, _ = h143.scale(f, np.full(4, np.inf))
    assert np.array_equal(s_inf, w)


def test_the_spread_keeps_the_rows_own_quantiles_where_s_is_the_width() -> None:
    f = _frame(["2025-03-01", "2025-03-02"], [10, 14], q50=[50.0, 40.0])
    f.loc[1, "q0.1"] = 30.0  # an asymmetric row: q0.1 30, q0.9 47 (width 17)
    w = (f["q0.9"] - f["q0.1"]).to_numpy()
    got = h143.spread_rows(f, np.array([w[0], 11.0]))
    assert got.loc[0].tolist() == [f.loc[0, "q0.1"], f.loc[0, "q0.9"]]  # bit for bit
    assert got.loc[1].tolist() == [34.5, 45.5]  # 40 -/+ 5.5: width 11


def test_jumps_are_binned_by_the_revision_of_the_later_day() -> None:
    days = pd.to_datetime(
        ["2025-03-01", "2025-03-02", "2025-03-03", "2025-03-05"]
    ).to_numpy()
    hour = np.zeros(4, int)
    width = np.array([10.0, 12.0, 18.0, 30.0])  # jumps 2 (d2), 6 (d3); d5 has no d4
    absr = np.array([0.0, 0.5, 5.0, 9.0])
    edges = np.array([1.0, 2.0, 3.0, 4.0])  # |r| 0.5 -> bin 0, 5 -> bin 4
    got = h143.jumps_by_revision(days, hour, width, absr, edges)
    mean_w = width.mean()  # 17.5
    assert got[0] == pytest.approx(2 / mean_w) and got[4] == pytest.approx(6 / mean_w)
    assert all(np.isnan(got[i]) for i in (1, 2, 3))


def test_the_gate_is_h133s_for_nr_with_its_placebo() -> None:
    ok = {
        "ecc_ci": [0.01, 0.03],
        "crps_gain": 0.005,
        "crps_ci95": [0.001, 0.01],
        "instability_ratio": 1.0,
    }
    arm = {
        "ecc_hour": 0.006,
        "cover": 0.80,
        "ks": 0.03,
        "ecc_level_by_year": {"2025": 0.02, "2026": 0.02},
    }
    ref = {
        "ecc_hour": 0.006,
        "cover": 0.80,
        "ks": 0.04,
        "ecc_level_by_year": {"2025": 0.04, "2026": 0.04},
    }
    one = {
        "vs_P": {"NR": ok},
        "vs_placebo": {"NR": ok},
        "arms": {"NR": arm, "P": ref},
        "integrity": {"a": True},
    }
    res = {s: one for s in h143.h133.SERIES}
    g = h143.h133.gate(res, candidates=h143.CANDIDATES)
    assert set(g) == {"cacimbas/NR", "malhadinha/NR"}
    assert g["cacimbas/NR"]["label"] == "candidata a sombra"
    worse = {**ok, "instability_ratio": 1.06}  # item 7 alone
    res["cacimbas"] = {**one, "vs_P": {"NR": worse}}
    g = h143.h133.gate(res, candidates=h143.CANDIDATES)
    assert [k for k, v in g["cacimbas/NR"]["checks"].items() if not v] == [
        "7_band_not_less_stable"
    ]
    assert h143.CI_FAMILY == (1.25, 98.75)  # 97.5 %, Bonferroni m = 2


def test_the_arms_through_the_production_walk_forward() -> None:
    """40 issue days x 24 h of a synthetic plant: NR with |r| = inf is N bit for bit,
    and NR, its placebo and N are three different bands."""
    rng = np.random.default_rng(1)
    days = pd.date_range("2025-01-01", periods=40)
    f = pd.concat(
        [
            _frame(
                list(days.strftime("%Y-%m-%d")),
                list(rng.uniform(5, 30, 40)),
                list(rng.uniform(20, 60, 40)),
                hour=h,
            )
            for h in range(24)
        ],
        ignore_index=True,
    )
    f["y"] = f["q0.5"] + rng.normal(0, 8, len(f))
    r = rng.normal(0, 3, len(f))
    run, counts = h143.arms(f, r)
    same = h143.h133.same
    assert same(run["NRinf"], run["N"])
    assert not same(run["NR"], run["N"]) and not same(run["NRp"], run["NR"])
    assert counts["limited"] > 0 and counts["reset"] == 24  # the first day of each hour
