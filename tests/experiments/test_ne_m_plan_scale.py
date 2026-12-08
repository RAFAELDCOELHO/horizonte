"""H145 (docs/results/ne_m_plan_scale.md): hand-made cases for the plan scale."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "scripts/experiments"):
    sys.path.insert(0, str(ROOT / p))

import ne_m_plan_scale as ps  # noqa: E402

DAY0 = pd.Timestamp("2025-01-01")


def _m(q50: list[float], y: list[float]) -> pd.DataFrame:
    """One row per issue day (hour 0), q0.1/q0.9 at q50 -/+ 10."""
    d = pd.date_range(DAY0, periods=len(q50), freq="D")
    q = np.asarray(q50, float)
    return pd.DataFrame(
        {"issue_date": d, "hour": 0, "target_time": d + pd.Timedelta(days=1),
         "y": np.asarray(y, float), "q0.1": q - 10, "q0.5": q, "q0.9": q + 10}
    )  # fmt: skip


def _p(values: list[float]) -> pd.Series:
    return pd.Series(
        values, index=pd.date_range(DAY0, periods=len(values)), dtype=float
    )


def test_gamma_by_hand_three_rows() -> None:
    # (q50, y, p): u = q50 - y, x = p q50 -> (10, 10), (30, 40), (0, 50)
    m = _m([100, 200, 100, 100, 100], [90, 170, 100, np.nan, np.nan])
    p = _p([0.1, 0.2, 0.5, 0.0, 0.0])
    g = ps.gammas(m, p, k=60, min_days=1)
    assert g.iloc[0] == 0 and g.iloc[1] == 0  # nothing at D-2 yet
    assert np.isclose(g.iloc[2], 100 / 100)  # day 0 only: 10*10 / 10^2
    assert np.isclose(g.iloc[3], (100 + 1200) / (100 + 1600))  # days 0, 1
    assert np.isclose(g.iloc[4], (100 + 1200 + 0) / (100 + 1600 + 2500))  # days 0..2


def test_gamma_window_minimum_and_clip() -> None:
    n = 40
    m = _m([100.0] * n, [95.0] * n)  # u = 5, x = 10 -> gamma 0.5
    g = ps.gammas(m, _p([0.1] * n))
    assert g.iloc[30] == 0 and np.isclose(g.iloc[31], 0.5)  # 29 days, then 30 (D-2..)
    under = ps.gammas(_m([100.0] * n, [130.0] * n), _p([0.1] * n))  # gamma < 0
    over = ps.gammas(_m([100.0] * n, [0.0] * n), _p([0.1] * n))  # gamma = 10
    assert under.iloc[35] == 0 and over.iloc[35] == 1


def test_gamma_window_is_d2_to_d61_no_look_ahead() -> None:
    n = 100
    y = [95.0] * n
    base = ps.gammas(_m([100.0] * n, y), _p([0.1] * n))
    y2 = list(y)
    y2[79] = y2[80] = 0.0  # D-1 and D of D = 80 change ...
    y2[18] = 0.0  # ... and D-62, outside the window
    moved = ps.gammas(_m([100.0] * n, y2), _p([0.1] * n))
    assert moved.iloc[80] == base.iloc[80]
    y3 = list(y)
    y3[78] = 0.0  # D-2 is inside
    assert ps.gammas(_m([100.0] * n, y3), _p([0.1] * n)).iloc[80] > base.iloc[80]
    y4 = list(y)
    y4[19] = 0.0  # D-61 is inside
    assert ps.gammas(_m([100.0] * n, y4), _p([0.1] * n)).iloc[80] > base.iloc[80]


def test_scale_factor_clip_and_no_plan() -> None:
    m = _m([100.0, 100.0, 5.0], [0.0, 0.0, 0.0])
    p = _p([0.2, np.nan, 0.0])
    g = pd.Series([0.5, 0.5, 0.5], index=p.index)
    out = ps.scale(m, p, g, cap=1000.0)
    assert np.allclose(out.loc[0, ps.hb.LEVELS], [81.0, 90.0, 99.0])  # f = 0.9
    assert np.allclose(out.loc[1, ps.hb.LEVELS], [90.0, 100.0, 110.0])  # no plan
    assert out.loc[2, "q0.1"] == 0.0  # 5 - 10 clipped at 0
    assert (
        out.loc[0, "q0.9"] <= 1000 and ps.scale(m, p, g, cap=95.0)["q0.9"].max() == 95
    )


def test_gamma_zero_is_m_bit_for_bit() -> None:
    m = _m([100.0, 300.0, 50.0], [1.0, 2.0, 3.0])
    p = _p([0.3, 0.1, 0.9])
    out = ps.scale(m, p, pd.Series(0.0, index=p.index), cap=1000.0)
    pd.testing.assert_frame_equal(out, m)


def test_placebos() -> None:
    p = _p([0.1, np.nan, 0.3, 0.4, 0.5, 0.6])
    s = ps.shuffled(p)
    assert s.isna().equals(p.isna())  # the days without a plan stay without
    assert sorted(s.dropna()) == sorted(p.dropna()) and not s.equals(p)
    assert s.equals(ps.shuffled(p))  # one fixed permutation (seed 0)
    # the pre-registered draw: numpy's default_rng(0).permutation over the 5 plan days
    perm = np.random.default_rng(0).permutation(5)
    assert np.array_equal(s.dropna().to_numpy(), p.dropna().to_numpy()[perm])
    lag = ps.lagged(p, lag=2)
    assert lag.iloc[:2].isna().all() and lag.iloc[2] == 0.1 and np.isnan(lag.iloc[3])
    assert lag.iloc[5] == 0.4


def test_arm_uses_the_signal_in_fit_and_factor() -> None:
    n = 40
    m = _m([100.0] * n, [95.0] * n)
    p = _p([0.1] * n)
    raw, g = ps.arm(m, p, cap=1000.0)
    assert np.isclose(g.iloc[35], 0.5) and np.isclose(raw.loc[35, "q0.5"], 95.0)
    # a signal of 0 on every day: no fit (sum x^2 = 0) and no factor -> M
    raw0, g0 = ps.arm(m, _p([0.0] * n), cap=1000.0)
    assert (g0 == 0).all() and np.allclose(raw0["q0.5"], 100.0)
    # one day with p = 0.3: its own factor uses 0.3, and later fits read it
    p3 = _p([0.1] * 35 + [0.3] + [0.1] * 4)
    raw3, g3 = ps.arm(m, p3, cap=1000.0)
    assert np.isclose(g3.iloc[35], 0.5) and np.isclose(raw3.loc[35, "q0.5"], 85.0)
    # D = 37 reads days 0..35: 35 x (xu 50, xx 100) + (xu 150, xx 900)
    assert np.isclose(g3.iloc[37], (35 * 50 + 150) / (35 * 100 + 900))


def _res(**over: float) -> dict:
    base = {"rm": (1.0, 0.5, 1.5), "rs": (1.0, 0.2, 1.8), "rl": (1.0, 0.1, 1.9),
            "month": (0.5, -0.5, 1.0), "cover": 0.80}  # fmt: skip
    base.update(over)
    g = {
        "vs": {
            "R_M": {"crps": list(base["rm"])},
            "R_Rs": {"crps": list(base["rs"])},
            "R_Rl": {"crps": list(base["rl"])},
        },
        "months": {"2026-01": {"R_M": list(base["month"])}},
        "coverage": {"R": [base["cover"], 0.79, 0.81]},
    }
    return {"gate": g, "integrity": {"R0_is_M": over.get("ok", True)}}


@pytest.mark.parametrize(
    ("over", "first"),
    [
        ({"rm": (0.5, -0.1, 1.0)}, "1_crps_R_vs_M"),
        ({"rs": (0.5, -0.1, 1.0)}, "2_R_vs_shuffled"),
        ({"rl": (0.5, 0.0, 1.0)}, "3_R_vs_lag28"),
        ({"month": (-1.0, -2.0, -0.1)}, "4_no_target_month_worse"),
        ({"cover": 0.83}, "5_coverage"),
        ({"ok": False}, "6_integrity"),
    ],
)
def test_each_gate_item_fails_alone(over: dict, first: str) -> None:
    v = ps.gate(_res(**over))
    assert v["first_failed"] == first and v["label"] == "inconclusiva"
    assert sum(not x for x in v["items"].values()) == 1


def test_gate_labels() -> None:
    assert ps.gate(_res())["label"] == "candidata a sombra"
    assert ps.gate(_res(rm=(-1.0, -2.0, -0.01)))["label"] == "rejeitada"


def test_evaluate_and_render_smoke() -> None:
    """The scoring and the report run on a tiny delivered frame (not a number check)."""
    rng = np.random.default_rng(1)
    cal = pd.date_range("2025-06-01", periods=3).append(
        pd.date_range("2026-01-01", periods=4)
    )
    days = np.repeat(cal.to_numpy(), 24)
    n = len(days)
    y = rng.uniform(100, 200, n)
    tt = pd.DatetimeIndex(days) + pd.Timedelta(days=1)
    rows = {}
    for k in ("P", *ps.ARMS):
        mid = y + rng.normal(0, 10, n)
        dense = np.sort(mid[:, None] + np.linspace(-30, 30, 99)[None, :], axis=1)
        rows[k] = {"y": y, "q50": mid, "lo": mid - 20, "hi": mid + 20, "dense": dense,
                   "target_time": tt}  # fmt: skip
    p = pd.Series([0.05, 0.02, 0.1, 0.01, 0.1, np.nan, 0.2], index=cal)
    cut = np.where(np.arange(n) % 2 == 0, "com", "sem")
    res = ps.evaluate(rows, days, p, cut)
    res["integrity"] = {"A_crps_2026": 1.0, "M_crps_2026": 1.0, "R0_is_M": True}
    gam = pd.Series(0.2, index=pd.date_range("2025-01-01", "2026-10-11"))
    res["gamma"] = ps.gamma_summary({k: gam for k in ps.PLAN_ARMS})
    res["verdict"] = ps.gate(res)
    info = {"git": {"head": "0" * 40, "dirty": False}, "cwd": "x", "prereg_sha": "s",
            "sha": {"A": "a" * 64, "C9": "c" * 64, "P": "p" * 64},
            "m_raw_in_range": True, "load_start": [1, 1, 1],
            "load_end": [1, 1, 1]}  # fmt: skip
    text = ps.render(res, info)
    assert text.startswith("## Resultado") and "G145" in text and "regime alto" in text
