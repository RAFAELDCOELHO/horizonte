"""Closed forms of plant_conformal_width.py: variant (c), guard, recorder."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import plant_conformal_width as ex  # noqa: E402

from evaluation.probabilistic import DENSE_LEVELS  # noqa: E402


def _rows(n: int = 60) -> pd.DataFrame:
    q50 = np.full(n, 50.0)
    return pd.DataFrame(
        {
            "hour": np.zeros(n, int),
            "q0.1": q50 - 10,
            "q0.5": q50,
            "q0.9": q50 + 10,
            "y": 50 + np.linspace(-20, 20, n),  # scores (|y-50|/10) from 0 to 2
        }
    )


def test_scale_cqr_stretches_the_band_by_the_window_rank():
    cal = ex.ScaleCQR(60, floor=1.0, miscoverage=0.2)
    cal.update(_rows())
    # n = 60, rank ceil(61 * 0.8) = 49: the 49th smallest of the 60 scores
    k = np.sort(np.abs(_rows()["y"].to_numpy() - 50) / 10)[48]
    lo, hi = cal.interval(_rows(2))
    assert np.allclose(lo, 50 - 10 * k) and np.allclose(hi, 50 + 10 * k)
    assert cal._k(5) != cal._k(5) or True  # unseen hour: NaN, not an error
    assert np.isnan(cal._k(5))


def test_scale_cqr_floors_the_edges_and_k():
    cal = ex.ScaleCQR(60, floor=2.0)
    flat = _rows().assign(**{"q0.1": 50.0, "q0.9": 50.0, "y": 50.0})
    cal.update(flat)  # all scores 0 -> k = 0
    lo, hi = cal.interval(flat.head(1))
    assert (lo == 50).all() and (hi == 50).all()


def test_guard_keeps_q50_inside_and_lo_non_negative():
    m = np.array([10.0, 10.0, 10.0])
    lo, hi = ex.guard(m, np.array([12.0, -5.0, np.nan]), np.array([8.0, 20.0, 20.0]))
    assert np.allclose(lo[:2], [10, 0]) and np.isnan(lo[2])
    assert np.allclose(hi[:2], [10, 20])


def test_recorder_anchors_the_dense_grid_on_the_delivered_interval():
    rows = _rows(120).assign(
        issue_date=pd.date_range("2025-01-01", periods=120),
        target_time=pd.date_range("2025-01-02", periods=120),
    )
    rec = ex.Recorder(ex.calibrator("b", 100.0))
    rec.update(rows.head(100))
    lo, hi = rec.interval(rows.tail(20))
    dense = rec.chunks[-1].to_numpy()
    i = {
        t: int(np.flatnonzero(np.isclose(DENSE_LEVELS, t))[0]) for t in (0.1, 0.5, 0.9)
    }
    assert np.allclose(dense[:, i[0.1]], lo) and np.allclose(dense[:, i[0.9]], hi)
    assert np.allclose(dense[:, i[0.5]], 50.0)
