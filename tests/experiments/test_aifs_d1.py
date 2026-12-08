"""Closed forms of scripts/experiments/aifs_d1.py: bootstrap, Holm, CRPS, verdict."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import aifs_d1 as ex  # noqa: E402

from evaluation.probabilistic import crps_quantile  # noqa: E402
from models.d1 import QUANTILES, block_bootstrap_skill  # noqa: E402


def _data(n_days: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(n_days), 24)
    y = rng.normal(50, 10, days.size)
    ref = y + rng.normal(0, 6, days.size)
    pred = y + rng.normal(0, 5, days.size)
    return days, y, pred, ref


def test_bootstrap_reproduces_the_production_interval():
    days, y, pred, ref = _data()
    draws = ex.gain_draws(days, (y - pred) ** 2, (y - ref) ** 2, root=True, n_boot=1000)
    _, lo, hi = block_bootstrap_skill(y, pred, ref, days)
    assert np.allclose(np.percentile(draws, [2.5, 97.5]), [lo, hi], rtol=1e-12)


def test_one_sided_p_is_small_for_a_real_gain_and_large_for_a_loss():
    days, y, pred, ref = _data()
    good = ex.gain_draws(days, (y - pred) ** 2, (y - ref) ** 2, root=True, n_boot=2000)
    bad = ex.gain_draws(days, (y - ref) ** 2, (y - pred) ** 2, root=True, n_boot=2000)
    assert ex.one_sided_p(good) < 0.01
    assert ex.one_sided_p(bad) > 0.99
    assert ex.one_sided_p(np.full(99, 0.1)) == 1 / 100  # never exactly 0


def test_holm_step_down_and_monotone():
    adj = ex.holm({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5})
    assert adj["a"] == 0.004
    assert adj["b"] == 0.06  # 3 * 0.02
    assert adj["c"] == 0.08  # max(0.06, 2 * 0.04)
    assert adj["d"] == 0.5
    assert ex.holm({"x": 0.9}) == {"x": 0.9}


def test_crps_rows_mean_is_the_harness_crps():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 500)
    q = np.sort(rng.normal(0, 1, (500, 3)), axis=1)
    assert np.isclose(
        ex.crps_rows(y, q).mean(), crps_quantile(y, q, QUANTILES), rtol=1e-12
    )
    crossed = q[:, ::-1]  # the harness sorts a crossed row
    assert np.isclose(ex.crps_rows(y, crossed).mean(), crps_quantile(y, q, QUANTILES))


def _series(gains, p_holm, cis, solar_ci=(-0.01, 0.01)):
    out = {
        s: {"gain": g, "p_holm": p, "ci": ci}
        for s, g, p, ci in zip(ex.WIND_SERIES, gains, p_holm, cis, strict=True)
    }
    out["ne_sol"] = {"gain": 0.0, "p_holm": 0.9, "ci": list(solar_ci)}
    return out


def test_verdict_candidate_needs_two_of_three_wind_and_a_safe_solar():
    v = ex.verdict(
        _series([0.03, 0.025, 0.001], [0.001, 0.01, 0.4], [(0.01, 0.05)] * 3)
    )
    assert v["verdict"] == "candidato a sombra prospectiva"
    assert v["n_wind_passed"] == 2
    # gain below 2 % or Holm p above 0.025 does not count
    v = ex.verdict(
        _series([0.03, 0.019, 0.03], [0.001, 0.001, 0.03], [(0.01, 0.05)] * 3)
    )
    assert v["n_wind_passed"] == 1 and v["verdict"] == "inconclusivo"
    # solar significantly worse (CI entirely below 0) blocks the candidate
    v = ex.verdict(
        _series([0.03, 0.03, 0.03], [0.001] * 3, [(0.01, 0.05)] * 3, (-0.05, -0.01))
    )
    assert v["verdict"] == "rejeitado" and not v["solar_not_worse"]


def test_verdict_rejected_when_the_data_exclude_a_2pct_gain_in_two_wind_series():
    v = ex.verdict(
        _series(
            [0.001, -0.002, 0.03],
            [0.4, 0.8, 0.001],
            [(-0.01, 0.015), (-0.02, 0.01), (0.01, 0.05)],
        )
    )
    assert v["verdict"] == "rejeitado"
    assert v["wind_ci_upper_below_2pct"] == ["ne_eol", "cacimbas"]
