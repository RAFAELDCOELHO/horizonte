"""H79a (docs/results/day_scenarios.md): the leakage tests the pre-registration demands
before any number, plus the PIT rule of the deviation.

1. lag: S of T reads only PITs of days <= T - 2 (poisoning T-1, T and later leaves it
   unchanged; poisoning T-2 changes it);
2. permanent red control: a lag-1 version is caught by the check of test 1;
3. exact copula: past PITs all 0.5 give the sum of the q50; comonotone PITs give Sc;
4. incumbent intact: R is ``daily_band`` bit for bit on the same input.

Synthetic world only; the real run reads the local caches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import day_scenarios as ex  # noqa: E402

from evaluation.daily_band import (  # noqa: E402
    band_table,
    daily_energy,
    daily_residuals,
    energy_band,
    sold_quantiles,
)

N_DAYS = 220
WARMUP = 80
S_COLS = [f"S_{c}" for c in ex.QCOLS]


def _world(seed: int = 1) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    issue = pd.date_range("2024-10-01", periods=N_DAYS)
    target = pd.DatetimeIndex(
        [d + pd.Timedelta(days=1, hours=h) for d in issue for h in range(24)]
    ).tz_localize("UTC-03:00")
    n = len(target)
    common = np.repeat(rng.normal(0, 1, N_DAYS), 24)  # hours of a day err together
    q50 = 50 + 30 * np.sin(np.arange(n) / 24 * 2 * np.pi) ** 2 + rng.normal(0, 2, n)
    sd = 8 + rng.uniform(0, 4, n)
    dense = q50[:, None] + sd[:, None] * norm.ppf(ex.LV)[None, :]
    y = q50 + sd * (0.7 * common + 0.7 * rng.normal(0, 1, n))
    rows = pd.DataFrame(
        {
            "target_time": target,
            "y": y,
            "q0.5": q50,
            "phase": np.where(
                np.repeat(np.arange(N_DAYS), 24) < WARMUP, "warmup", "dev"
            ),
        }
    )
    return rows, dense


def _day(rows: pd.DataFrame) -> pd.Series:
    return pd.DatetimeIndex(rows["target_time"]).normalize().tz_localize(None)


def _poison(rows, dense, days, *, realized=True, forecast=True):  # noqa: ANN001, ANN202
    rows, dense = rows.copy(), dense.copy()
    hit = _day(rows).isin(days)
    if realized:
        rows.loc[hit, "y"] = rows.loc[hit, "y"] * 5 + 400
    if forecast:
        dense[hit] = dense[hit] * 3 + 200
        rows.loc[hit, "q0.5"] = dense[hit][:, 49]
    return rows, dense


_ROWS, _DENSE = _world()


def _s_and_window(rows, dense, target, lag):  # noqa: ANN001, ANN202
    tab = ex.study(rows, dense, lag=lag)
    window = ex.copula_window(ex.pit_frame(rows, dense), target, lag)
    return tab.loc[target, S_COLS].to_numpy(float), window


def _leaks(lag: int) -> bool:
    """True if S of T moves when the realized of T-1, T and later days, or the
    forecasts of T-1 and later days, are poisoned (the check of test 1)."""
    target = ex.study(_ROWS, _DENSE, lag=lag).index[60]
    s0, w0 = _s_and_window(_ROWS, _DENSE, target, lag)
    later = pd.date_range(target + pd.Timedelta(days=1), periods=N_DAYS)
    for days, kw in [
        ([target - pd.Timedelta(days=1)], {}),
        ([target], {"forecast": False}),
        (later, {}),
    ]:
        rows, dense = _poison(_ROWS, _DENSE, days, **kw)
        s1, w1 = _s_and_window(rows, dense, target, lag)
        if not (np.array_equal(s0, s1) and w0.equals(w1)):
            return True
    # T's own forecast is S's marginal: the PITs it picks must not move
    rows, dense = _poison(_ROWS, _DENSE, [target], realized=False)
    _, w1 = _s_and_window(rows, dense, target, lag)
    return not w0.equals(w1)


def test_1_lag_poisoning_the_future_does_not_move_s_and_t_minus_2_does():
    assert not _leaks(ex.GAP_DAYS)
    target = ex.study(_ROWS, _DENSE).index[60]
    s0, w0 = _s_and_window(_ROWS, _DENSE, target, ex.GAP_DAYS)
    rows, dense = _poison(
        _ROWS, _DENSE, [target - pd.Timedelta(days=2)], forecast=False
    )
    s1, w1 = _s_and_window(rows, dense, target, ex.GAP_DAYS)
    assert not np.array_equal(s0, s1)  # the test is not empty
    assert not w0.equals(w1)


def test_2_permanent_red_control_a_lag_1_version_is_caught():
    assert _leaks(1)


def test_3_exact_copula_constant_and_comonotone_pits():
    h = np.arange(24)[:, None]
    q = 10 + h + (5 + h / 3) * ex.LV[None, :]  # known linear marginals
    q50_sum = q[:, 49].sum()
    flat = ex.scenarios(np.full((70, 24), 0.5), q)
    np.testing.assert_allclose(flat, q50_sum, rtol=0, atol=1e-9)
    u = np.repeat((np.arange(81) / 80)[:, None], 24, axis=1)  # comonotone, 81 days
    sc = q[:, ex.SOLD_IDX].sum(axis=0)
    s = ex.day_quantiles(ex.scenarios(u, q))
    np.testing.assert_allclose(s, sc, rtol=0, atol=1e-9)
    # not empty: the same PITs shuffled per hour (no dependence) give a narrower S
    rng = np.random.default_rng(0)
    shuffled = np.column_stack([rng.permutation(u[:, k]) for k in range(24)])
    s_ind = ex.day_quantiles(ex.scenarios(shuffled, q))
    assert s_ind[-1] - s_ind[0] < 0.8 * (sc[-1] - sc[0])


def test_4_incumbent_is_daily_band_bit_for_bit():
    tab = ex.study(_ROWS, _DENSE)
    assert len(tab) > 50
    t = pd.DatetimeIndex(_ROWS["target_time"])
    y_h = pd.Series(_ROWS["y"].to_numpy(), index=t)
    q50_h = pd.Series(_ROWS["q0.5"].to_numpy(), index=t)
    resid = daily_residuals(q50_h, y_h)
    table = band_table(resid)
    q50_day = daily_energy(q50_h)
    for day, row in tab.iterrows():
        band = energy_band(table, day, float(q50_day[day]))
        sold = sold_quantiles(resid, day, float(q50_day[day]))
        assert (row["R_lo"], row["R_hi"]) == (band["q10_mwh"], band["q90_mwh"])
        assert row[[f"R_{c}" for c in ex.QCOLS]].tolist() == sold["mwh"]
        assert row["R_tail"] == band["tail"]
    assert ex.check_r(_ROWS, tab)


@pytest.mark.parametrize(
    ("y", "q", "want"),
    [
        (5.0, np.full(99, 5.0), 0.5),  # all tied: the registered 0.5
        (0.0, np.r_[np.zeros(30), np.linspace(1, 69, 69)], 0.155),  # tie 0.01..0.30
        (-1.0, np.linspace(0, 98, 99), 0.005),
        (99.0, np.linspace(0, 98, 99), 0.995),
        (10.5, np.linspace(0, 98, 99), 0.115),  # between q0.11 = 10 and q0.12 = 11
    ],
)
def test_pit_rule(y, q, want):  # noqa: ANN001
    assert ex.pit(np.array([y]), q[None, :])[0] == pytest.approx(want, abs=1e-12)


def test_gate_items():
    res = {
        "gain_vs_R": {"S": {"crps": [0.03, 0.01, 0.05], "is": [0.01, -0.1, 0.1]}},
        "years": {
            "2025": {"crps_gain_vs_R": {"S": [0.02, 0, 0]}},
            "2026": {"crps_gain_vs_R": {"S": [0.01, 0, 0]}},
        },
        "S_vs_Si": [0.05, 0.01, 0.1],
        "arms": {"S": {"hit": 0.83}},
    }
    assert ex.gate(res)["G79"]
    res["arms"]["S"]["hit"] = 0.86
    assert not ex.gate(res)["G79"]
