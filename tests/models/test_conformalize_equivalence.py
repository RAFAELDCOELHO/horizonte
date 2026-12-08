"""``conformalize`` (precomputed entry day) == the plain per-day loop, bit for bit.

The reference below is the original implementation (pending frame, boolean mask and
``pd.concat`` per day). The production one computes once the day each row enters the
calibrator; it must call ``update``/``interval`` with the same rows in the same
order, so every calibrator, stateful or not, returns the same frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from data.operational import obs_cutoff
from models.d1 import MondrianCQR, MondrianMedian, conformalize


def _reference(preds: pd.DataFrame, calibrator: Any) -> pd.DataFrame:
    out = []
    pending = preds.iloc[0:0]
    for day, rows in preds.groupby("issue_date", sort=True):
        known = pending["target_time"] <= obs_cutoff(day)
        if known.any():
            calibrator.update(pending[known])
            pending = pending[~known]
        lo, hi = calibrator.interval(rows)
        issued = rows.assign(conf_lo=lo, conf_hi=hi)
        out.append(issued)
        pending = pd.concat([pending, issued])
    return pd.concat(out)


class _Spy:
    """Forwards to the calibrator and logs every call with the rows' index labels."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[str, list[int]]] = []

    def update(self, rows: pd.DataFrame) -> None:
        self.calls.append(("update", rows.index.tolist()))
        self.inner.update(rows)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append(("interval", rows.index.tolist()))
        return self.inner.interval(rows)


def _preds(days: int = 45, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for issue in pd.date_range("2025-01-01", periods=days):
        for h in range(24):
            base = 50.0 + 20.0 * np.sin(h / 24 * 2 * np.pi)
            # lead 1 d for most rows, 2-3 d for some: targets enter on different days
            lead = int(rng.choice([1, 1, 1, 2, 3]))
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
    frame = pd.DataFrame(rows)
    # unordered input, a unique but shuffled index: the order of rows must be preserved
    return frame.sample(frac=1.0, random_state=seed).sort_values(
        "issue_date", kind="stable"
    )


CALIBRATORS = {
    "mondrian_cqr": lambda: MondrianCQR(window=60, miscoverage=0.2),
    "median_aci": lambda: MondrianMedian(60, miscoverage=0.2, gamma=0.005),
    "median_normalised": lambda: MondrianMedian(
        60, miscoverage=0.2, gamma=0.005, normalised_hours=(5, 6)
    ),
}


@pytest.mark.parametrize("name", CALIBRATORS)
def test_conformalize_equals_the_per_day_loop_bit_for_bit(name: str) -> None:
    preds = _preds()
    new_spy, ref_spy = _Spy(CALIBRATORS[name]()), _Spy(CALIBRATORS[name]())
    got = conformalize(preds, new_spy)
    want = _reference(preds, ref_spy)
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    assert new_spy.calls == ref_spy.calls  # same rows, same order, same sequence
    assert got["conf_lo"].notna().any()  # not vacuous


def test_conformalize_keeps_the_input_row_order_inside_a_day() -> None:
    preds = _preds(days=12)
    got = conformalize(preds, _Spy(CALIBRATORS["median_aci"]()))
    want = _reference(preds, CALIBRATORS["median_aci"]())
    assert got.index.tolist() == want.index.tolist()
