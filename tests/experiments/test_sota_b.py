"""Checks of the closed forms and calibrators in scripts/experiments/sota_b.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
sota_b = pytest.importorskip("sota_b")


def _numeric_crps(cdf, y, lo=-20.0, hi=20.0, n=400_001):
    x = np.linspace(lo, hi, n)
    return np.trapezoid((cdf(x) - (x >= y)) ** 2, x)


@pytest.mark.parametrize(
    "mu,sigma,y", [(0.3, 0.2, 0.0), (0.3, 0.2, 0.55), (0.9, 0.3, 1.0), (-0.2, 0.4, 0.1)]
)
def test_censored_normal_crps_matches_numeric(mu, sigma, y):
    from scipy.stats import norm

    def cdf(x):
        return np.where(x < 0, 0.0, np.where(x >= 1, 1.0, norm.cdf((x - mu) / sigma)))

    got = sota_b.crps_censored_normal(np.array([y]), np.array([mu]), np.array([sigma]))[
        0
    ]
    assert got == pytest.approx(_numeric_crps(cdf, y, -2, 3, 1_000_001), abs=2e-5)


@pytest.mark.parametrize(
    "mu,sigma,y", [(0.3, 0.2, 0.0), (0.3, 0.2, 0.55), (-0.1, 0.4, 0.3)]
)
def test_truncated_normal_crps_matches_numeric(mu, sigma, y):
    from scipy.stats import norm

    p0 = norm.cdf(-mu / sigma)

    def cdf(x):
        return np.where(x < 0, 0.0, (norm.cdf((x - mu) / sigma) - p0) / (1 - p0))

    got = sota_b.crps_truncated_normal(
        np.array([y]), np.array([mu]), np.array([sigma])
    )[0]
    assert got == pytest.approx(_numeric_crps(cdf, y, -2, 6, 1_000_001), abs=2e-5)


def test_emos_recovers_location_and_orders_quantiles():
    rng = np.random.default_rng(0)
    f = rng.uniform(0.1, 0.9, (4000, 3))
    y = np.clip(0.1 + 0.8 * f.mean(axis=1) + rng.normal(0, 0.05, 4000), 0, 1)
    hour = rng.integers(0, 24, 4000)
    for kind in ("cn", "tn"):
        model = sota_b.Emos(kind, "a").fit(f, hour, y)
        q = model.quantiles(f, hour)
        assert (np.diff(q, axis=1) >= 0).all()
        assert np.mean(np.abs(q[:, 1] - y)) < 0.05
        assert 0.7 < np.mean((y >= q[:, 0]) & (y <= q[:, 2])) < 0.9


def _preds(n_days=120, seed=0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n_days)
    rows = pd.DataFrame(
        [(d, h) for d in days for h in range(24)], columns=["issue_date", "hour"]
    )
    rows["target_time"] = (
        rows["issue_date"] + pd.to_timedelta(24 + rows["hour"], unit="h")
    ).dt.tz_localize("America/Fortaleza")
    rows["q0.5"] = 50.0
    rows["q0.1"], rows["q0.9"] = 40.0, 60.0
    rows["y"] = 50.0 + rng.normal(0, 8, len(rows))
    return rows


@pytest.mark.parametrize(
    "make",
    [
        lambda: sota_b.AgACI(60),
        lambda: sota_b.PidConformal(60, eta=0.05),
        lambda: sota_b.PidConformal(60, eta=0.05, ki=0.5),
    ],
)
def test_online_calibrators_reach_nominal_coverage_without_peeking(make):
    from models.d1 import conformalize

    rows = _preds()
    cal = conformalize(rows, make())
    late = cal[cal["issue_date"] >= "2024-03-01"].dropna(subset=["conf_lo"])
    hit = ((late["y"] >= late["conf_lo"]) & (late["y"] <= late["conf_hi"])).mean()
    assert 0.74 < hit < 0.88
    # the last 3 days' targets are not observed when they are issued: changing them
    # must not move any interval
    moved = rows.copy()
    moved.loc[
        moved["issue_date"] >= moved["issue_date"].max() - np.timedelta64(1, "D"), "y"
    ] += 1e3
    cal2 = conformalize(moved, make())
    np.testing.assert_allclose(cal["conf_hi"].to_numpy(), cal2["conf_hi"].to_numpy())
