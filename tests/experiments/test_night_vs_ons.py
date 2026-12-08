import numpy as np
import pytest

night_vs_ons = pytest.importorskip("night_vs_ons")


def test_block_ci_brackets_a_constant_and_spreads_with_noise():
    days = np.repeat(np.arange(28), 3)
    lo, hi = night_vs_ons.block_ci(np.full(days.size, -0.5), days)
    assert lo == hi == -0.5  # every resample of a constant has the same mean
    diff = np.where(days < 14, -1.0, 1.0)  # half the blocks at -1, half at +1
    lo, hi = night_vs_ons.block_ci(diff, days)
    assert lo < 0 < hi
