"""PIT by group: a uniform PIT is flat, a biased one shows."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.probabilistic import DENSE_LEVELS, pit_summary, pit_values


def test_uniform_pit_is_flat_per_group() -> None:
    rng = np.random.default_rng(1)
    n = 20_000
    out = pit_summary(rng.uniform(size=n), np.repeat(["a", "b"], n // 2))
    assert list(out.index) == ["a", "b"]
    assert (out["n"] == n // 2).all()
    assert out["max_dev"].max() < 0.02
    assert out["p_le_q50"].sub(0.5).abs().max() < 0.02
    assert np.allclose(out[[f"b{i}" for i in range(1, 11)]].sum(axis=1), 1.0)


def test_biased_group_shows_in_its_bins_and_median() -> None:
    # y ~ N(0.6, 1) scored against a N(0, 1) forecast: the observation sits too high,
    # so PIT piles in the upper bins and P(y <= q50) falls below 0.5.
    from statistics import NormalDist

    nd = NormalDist()
    rng = np.random.default_rng(2)
    n = 6_000
    q = np.tile([nd.inv_cdf(t) for t in DENSE_LEVELS], (n, 1))
    ok = pit_values(rng.normal(0.0, 1.0, n), q)
    high = pit_values(rng.normal(0.6, 1.0, n), q)
    out = pit_summary(np.r_[ok, high], np.repeat(["calibrada", "enviesada"], n))
    good, bad = out.loc["calibrada"], out.loc["enviesada"]
    assert good["max_dev"] < 0.02
    assert bad["max_dev"] > 0.05
    assert bad["b10"] > bad["b1"]
    assert bad["p_le_q50"] < 0.4
    assert good["p_le_q50"] > 0.45
    assert bad["worst_bin"] == 10


def test_nan_pit_dropped_and_empty_group_rejected() -> None:
    out = pit_summary(np.array([0.05, np.nan, 0.55]), np.array(["a", "a", "a"]))
    assert out.loc["a", "n"] == 2
    with pytest.raises(ValueError):
        pit_summary(np.array([np.nan]), np.array(["a"]))
    with pytest.raises(ValueError):
        pit_summary(np.array([0.5, 0.5]), np.array(["a"]))
