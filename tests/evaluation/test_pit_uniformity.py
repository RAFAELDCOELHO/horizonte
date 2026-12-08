"""Formal PIT uniformity test with a day-block bootstrap (KS and chi-square)."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.probabilistic import pit_uniformity, reliability

LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _days(n_days: int, per_day: int = 24) -> np.ndarray:
    return np.repeat(np.arange(n_days), per_day)


def test_statistics_match_a_hand_computed_case() -> None:
    # 10 PITs at 0.05 and 10 at 0.95, ten bins: counts [10, 0 x 8, 10], expected 2
    # per bin -> chi2 = 2 * 8**2 / 2 + 8 * 2**2 / 2 = 80; the ECDF is 0.5 on
    # [0.05, 0.95), so sup |F - t| = 0.45 (at t = 0.05 and just below 0.95).
    pit = np.r_[np.full(10, 0.05), np.full(10, 0.95)]
    out = pit_uniformity(pit, np.arange(20) // 2, levels=LEVELS, block=2, n_boot=50)
    assert out["n"] == 20 and out["n_days"] == 10
    assert out["chi2"] == pytest.approx(80.0)
    assert out["ks"] == pytest.approx(0.45)
    assert out["ks_p_iid"] < 0.01 and out["chi2_p_iid"] < 1e-10


def test_uniform_iid_pit_is_not_rejected_and_reliability_is_the_diagonal() -> None:
    rng = np.random.default_rng(0)
    pit = rng.uniform(size=300 * 24)
    out = pit_uniformity(pit, _days(300), levels=LEVELS, block=7)
    assert out["ks_p_block"] > 0.05 and out["chi2_p_block"] > 0.05
    assert out["ks_p_iid"] > 0.05 and out["chi2_p_iid"] > 0.05
    np.testing.assert_allclose(out["reliability"], reliability(pit, LEVELS))
    assert np.all(out["rel_lo"] <= out["reliability"])
    assert np.all(out["reliability"] <= out["rel_hi"])
    # nine pointwise 95 % intervals may miss the diagonal once; the simultaneous
    # band must not
    assert np.max(np.abs(out["reliability"] - np.asarray(LEVELS))) <= out["band"]
    assert 0.0 < out["band"] < 0.05


def test_miscalibrated_pit_is_rejected_by_the_block_test() -> None:
    # a too-wide forecast puts the PIT in the middle: Beta(2, 2)
    rng = np.random.default_rng(1)
    out = pit_uniformity(rng.beta(2.0, 2.0, 300 * 24), _days(300), levels=LEVELS)
    assert out["ks_p_block"] < 0.01 and out["chi2_p_block"] < 0.01
    assert out["rel_hi"][0] < 0.1 and out["rel_lo"][-1] > 0.9


def test_day_clustered_but_uniform_pit_fools_the_iid_test_not_the_block_one() -> None:
    # every day draws one uniform centre; its 24 hours sit within +-0.02 of it. The
    # marginal is uniform, but there are only 300 independent values, not 7200:
    # the iid p-value rejects, the day-block bootstrap does not.
    rng = np.random.default_rng(2)
    centre = np.repeat(rng.uniform(size=300), 24)
    pit = (centre + rng.uniform(-0.02, 0.02, centre.size)) % 1.0
    out = pit_uniformity(pit, _days(300), levels=LEVELS, block=7)
    assert out["ks_p_iid"] < 0.01 and out["chi2_p_iid"] < 0.01
    assert out["ks_p_block"] > 0.05 and out["chi2_p_block"] > 0.05


def test_nan_is_dropped_and_too_few_days_raise() -> None:
    pit = np.r_[np.linspace(0.01, 0.99, 48), np.nan]
    out = pit_uniformity(pit, np.r_[_days(2), 1], levels=LEVELS, block=2, n_boot=20)
    assert out["n"] == 48
    with pytest.raises(ValueError, match="block"):
        pit_uniformity(pit, np.r_[_days(2), 1], levels=LEVELS, block=7)


def test_is_deterministic_in_the_seed() -> None:
    rng = np.random.default_rng(3)
    pit, days = rng.uniform(size=50 * 24), _days(50)
    a = pit_uniformity(pit, days, levels=LEVELS, seed=4)
    b = pit_uniformity(pit, days, levels=LEVELS, seed=4)
    assert a["ks_p_block"] == b["ks_p_block"]
    np.testing.assert_array_equal(a["rel_lo"], b["rel_lo"])


def test_persistence_between_days_widens_the_band_only_with_blocks() -> None:
    # uniform marginal, AR(1) 0.7 between days, 0.9 of the variance shared within
    # the day: resampling days iid (block=1) ignores the persistence and gives a
    # band too narrow; blocks of 7 days widen it (1.4-1.8x in seeds 0-5)
    from statistics import NormalDist

    rng = np.random.default_rng(0)
    z = np.empty(300)
    z[0] = rng.normal()
    for i in range(1, 300):
        z[i] = 0.7 * z[i - 1] + np.sqrt(1 - 0.49) * rng.normal()
    h = np.sqrt(0.9) * np.repeat(z, 24) + np.sqrt(0.1) * rng.normal(size=7200)
    pit = np.array([NormalDist().cdf(v) for v in h])
    iid = pit_uniformity(pit, _days(300), levels=LEVELS, block=1)
    blk = pit_uniformity(pit, _days(300), levels=LEVELS, block=7)
    assert blk["band"] > 1.3 * iid["band"]
    assert blk["ks_p_block"] > iid["ks_p_block"]


def test_pit_outside_the_unit_interval_raises() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        pit_uniformity(np.r_[-0.1, np.full(47, 0.5)], _days(2), levels=LEVELS, block=2)
