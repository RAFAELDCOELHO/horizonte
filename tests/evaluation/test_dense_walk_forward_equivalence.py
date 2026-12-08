"""``dense_walk_forward`` (batched quantiles) == the per-call recorder, bit for bit.

The reference recorder is the original one: for every ``interval`` call it takes one
``np.quantile`` per hour window and builds the dense / aligned frames of that call.
The production one batches the windows of equal length and builds the frames once
over all rows; every value must be identical, in particular the 99 levels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from evaluation.probabilistic import (
    DENSE_LEVELS,
    aligned_quantiles,
    dense_walk_forward,
    predictive_quantiles,
)
from models.d1 import MondrianMedian, conformalize


class _ReferenceRecorder:
    def __init__(self, inner: Any, levels: np.ndarray) -> None:
        self.inner, self.levels = inner, levels
        self.chunks: list[pd.DataFrame] = []
        self.aligned: list[pd.DataFrame] = []

    def update(self, rows: pd.DataFrame) -> None:
        self.inner.update(rows)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.inner.interval(rows)
        hours = rows["hour"].to_numpy(int)
        table = {}
        for hour in np.unique(hours):
            window = self.inner._residuals.get(int(hour))
            table[int(hour)] = (
                np.quantile(np.fromiter(window, float), self.levels)
                if window
                else np.full(len(self.levels), np.nan)
            )
        offsets = np.vstack([table[int(h)] for h in hours])
        spread = self.inner._spread(rows)
        median = rows["q0.5"].to_numpy(float)
        dense = predictive_quantiles(median, offsets, spread=spread)
        aligned = aligned_quantiles(median, offsets, lo, hi, self.levels, spread=spread)
        self.chunks.append(pd.DataFrame(dense, index=rows.index, columns=self.levels))
        self.aligned.append(
            pd.DataFrame(aligned, index=rows.index, columns=self.levels)
        )
        return lo, hi


def _reference(raw: pd.DataFrame, calibrator: Any):  # noqa: ANN202
    recorder = _ReferenceRecorder(calibrator, np.asarray(DENSE_LEVELS, dtype=float))
    out = conformalize(raw, recorder)
    return (
        out.reindex(raw.index),
        pd.concat(recorder.aligned).reindex(raw.index),
        pd.concat(recorder.chunks).reindex(raw.index),
    )


def _raw(days: int = 50, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for issue in pd.date_range("2025-01-01", periods=days):
        for h in range(24):
            if issue.day % 7 == 0 and h in (3, 4):
                continue  # hours missing some days: windows of different lengths
            base = 50.0 + 20.0 * np.sin(h / 24 * 2 * np.pi)
            lead = int(rng.choice([1, 1, 1, 2]))
            tt = (issue + pd.Timedelta(days=lead, hours=h)).tz_localize("UTC-03:00")
            rows.append(
                {
                    "issue_date": issue,
                    "hour": h,
                    "target_time": tt,
                    "q0.1": base - 8,
                    "q0.5": base,
                    "q0.9": base + 8,
                    "y": base + rng.normal(scale=6.0),
                }
            )
    # shuffled but unique index: results must come back aligned to raw.index
    return (
        pd.DataFrame(rows)
        .sample(frac=1.0, random_state=seed)
        .sort_values("issue_date", kind="stable")
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gamma": 0.005},
        {"gamma": 0.005, "normalised_hours": (5, 6)},
        {"gamma": 0.0},
    ],
)
def test_dense_walk_forward_equals_the_per_call_recorder_bit_for_bit(
    kwargs: dict,
) -> None:
    raw = _raw()

    def make() -> MondrianMedian:
        return MondrianMedian(30, miscoverage=0.2, **kwargs)

    got = dense_walk_forward(raw, make())
    want = _reference(raw, make())
    for g, w in zip(got, want, strict=True):
        pd.testing.assert_frame_equal(g, w, check_exact=True)
    assert got[2].notna().any().any()  # not vacuous
