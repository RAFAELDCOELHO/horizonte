"""Hand-computed oracles for standard_metrics.py: NMAE / NRMSE / bias, pinball over
capacity, the 9-level indexing of the 99-level grid, the cut state and the block CI."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import standard_metrics as sm  # noqa: E402


def test_point_metrics_hand_oracle() -> None:
    # e = f - y = [2, -2, 3, 0]; cap = [100, 100, 200, 200]; mean y = 25
    y, f, cap = [10, 20, 30, 40], [12, 18, 33, 40], [100, 100, 200, 200]
    m = sm.point_metrics(y, f, cap)
    assert m["mae_mw"] == pytest.approx(7 / 4)  # (2 + 2 + 3 + 0) / 4
    assert m["rmse_mw"] == pytest.approx(np.sqrt(17 / 4))  # (4 + 4 + 9 + 0) / 4
    assert m["bias_mw"] == pytest.approx(3 / 4)
    # NMAE = (0.02 + 0.02 + 0.015 + 0) / 4 ; NRMSE = sqrt((4e-4 + 4e-4 + 2.25e-4) / 4)
    assert m["nmae_cap"] == pytest.approx(0.01375)
    assert m["nrmse_cap"] == pytest.approx(np.sqrt(0.00025625))
    assert m["nmae_mean"] == pytest.approx(1.75 / 25)
    assert m["nrmse_mean"] == pytest.approx(np.sqrt(4.25) / 25)


def test_pinball_cap_hand_oracle() -> None:
    # row 1 (cap 100): y=50, q=(40, 50, 70) at (0.1, 0.5, 0.9) -> losses 1, 0, 2
    # row 2 (cap 50):  y=0,  q=(0, 10, 20)                   -> losses 0, 5, 2
    # normalised: [0.01, 0, 0.02] and [0, 0.1, 0.04] -> mean 0.17 / 6
    q = [[40, 50, 70], [0, 10, 20]]
    got = sm.pinball_cap([50, 0], q, [100, 50], [0.1, 0.5, 0.9])
    assert got == pytest.approx(0.17 / 6)


def test_prob_metrics_picks_the_nine_deciles_of_the_dense_grid() -> None:
    # quantile function of U(0, 100): q_tau = 100 tau; y = 50, cap = 100.
    # pinball at tau = 0.1..0.9: 4, 6, 6, 4, 0, 4, 6, 6, 4 -> mean 40 / 9, / 100
    taus = np.arange(1, 100) / 100.0
    dense = (100.0 * taus)[None, :]
    got = sm.prob_metrics([50.0], dense, [100.0], cap_ref=200.0)
    assert got["pinball9_cap"] == pytest.approx(40 / 9 / 100)
    # CRPS of U(0, 100) at its centre: E|X - y| - E|X - X'| / 2 = 25 - 100 / 6
    assert got["crps_cap"] == pytest.approx((25 - 100 / 6) / 100, abs=2e-4)
    assert got["crps_cap_ref"] == pytest.approx(got["crps_cap"] / 2)
    # CRPS = 2 * integral of the pinball over tau, close to 2 x the 99-level mean
    assert got["crps_cap"] == pytest.approx(2 * got["pinball99_cap"], rel=0.02)


def test_cut_state() -> None:
    got = sm.cut_state([np.nan, 0.0, 1.0, 1.01], [100, 100, 100, 100])
    assert got.tolist() == ["desconhecido", "sem", "sem", "com"]


def test_level_ci_point_is_the_pooled_score_and_brackets_it() -> None:
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(40), 24)
    a = rng.normal(0, 0.05, days.size)
    b = a + rng.normal(0, 0.05, days.size)
    out = sm.level_ci(days, {"a": a, "b": b}, pairs=[("a", "b")])
    v, lo, hi = out["a"]["nmae"]
    assert v == pytest.approx(np.mean(np.abs(a)))
    assert lo < v < hi
    v, lo, hi = out["a-b"]["nrmse"]
    assert v == pytest.approx(np.sqrt(np.mean(a**2)) - np.sqrt(np.mean(b**2)))
    assert lo < v < hi < 0  # b adds independent noise: a errs less
    again = sm.level_ci(days, {"a": a, "b": b}, pairs=[("a", "b")])
    assert again == out  # seeded


def test_block_index_needs_a_full_block() -> None:
    with pytest.raises(ValueError):
        sm.block_index(6)
