"""Seasonal ENSO outlook: point-in-time ONI, CF construction, skill gating."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.operational import LeakageError, oni_publication_date
from models.seasonal import (
    assert_oni_published,
    build_frame,
    latest_published_oni,
    monthly_cf,
    outlook,
    skill_table,
)

CAP = {"SOL": 100.0, "EOL": 200.0}


def _oni(start: str = "2017-01", end: str = "2026-12", seed: int = 1) -> pd.Series:
    idx = pd.period_range(start, end, freq="M").to_timestamp("M").normalize()
    rng = np.random.default_rng(seed)
    return pd.Series(np.cumsum(rng.normal(0, 0.3, len(idx))).clip(-2, 2), index=idx)


def _cf(oni: pd.Series, beta: float, seed: int = 0) -> pd.DataFrame:
    """CF = seasonal base + beta * ONI(m-4) + noise, months 2019-01..2026-09."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("2019-01", "2026-09", freq="M")
    base = {m: 0.3 + 0.05 * np.sin(m / 12 * 2 * np.pi) for m in range(1, 13)}
    rows = {}
    for p in months:
        lagged = oni.loc[(p - 4).to_timestamp("M").normalize()]
        rows[p] = base[p.month] + beta * lagged + rng.normal(0, 0.01)
    s = pd.Series(rows)
    return pd.DataFrame({"sol": s, "eol": s * 1.5, "coverage": 1.0})


def test_monthly_cf_divides_by_dated_capacity() -> None:
    ts = pd.date_range(
        "2024-01-01", "2024-01-31 23:00", freq="h", tz="America/Fortaleza"
    )
    hourly = pd.DataFrame({"timestamp": ts, "ne_sol": 50.0, "ne_eol": 100.0})
    cf = monthly_cf(hourly, lambda d: CAP)
    assert cf.loc[pd.Period("2024-01"), "sol"] == pytest.approx(0.5)
    assert cf.loc[pd.Period("2024-01"), "eol"] == pytest.approx(0.5)


def test_monthly_cf_ignores_nan_hours_in_the_denominator_too() -> None:
    ts = pd.date_range(
        "2024-01-01", "2024-01-31 23:00", freq="h", tz="America/Fortaleza"
    )
    sol = np.full(len(ts), 50.0)
    sol[::10] = np.nan  # 10% of the rows present but unobserved
    hourly = pd.DataFrame({"timestamp": ts, "ne_sol": sol, "ne_eol": 100.0})
    cf = monthly_cf(hourly, lambda d: CAP)
    assert cf.loc[pd.Period("2024-01"), "sol"] == pytest.approx(0.5)  # not 0.45


def test_monthly_cf_drops_incomplete_month() -> None:
    ts = pd.date_range("2024-02-01", periods=24 * 10, freq="h", tz="America/Fortaleza")
    hourly = pd.DataFrame({"timestamp": ts, "ne_sol": 1.0, "ne_eol": 1.0})
    assert monthly_cf(hourly, lambda d: CAP).empty


def test_latest_published_oni_skips_unpublished_month() -> None:
    oni = _oni()
    # Aug-2026 ONI is published 2026-10-15: not usable on 2026-10-13, Jul-2026 is.
    center, _, published = latest_published_oni(oni, "2026-10-13")
    assert center == pd.Timestamp("2026-07-31")
    assert published <= pd.Timestamp("2026-10-13", tz=published.tz)
    center, _, _ = latest_published_oni(oni, "2026-10-15")
    assert center == pd.Timestamp("2026-08-31")


def test_assert_oni_published_raises_on_future_publication() -> None:
    future = oni_publication_date(pd.Timestamp("2026-08-31"))
    with pytest.raises(LeakageError):
        assert_oni_published(future, "2026-10-13")


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_backtest_frame_never_uses_unpublished_oni(horizon: int) -> None:
    oni = _oni()
    frame = build_frame(_cf(oni, 0.0), oni, horizon)
    assert len(frame) > 80
    assert (frame["oni_pub"] <= frame["issue"]).all()
    # lag from ONI centre to target month is horizon + 3 months
    lag = [
        (m - c.to_period("M")).n
        for m, c in zip(frame["month"], frame["oni_center"], strict=True)
    ]
    assert set(lag) == {horizon + 3}


def test_outlook_never_uses_unpublished_oni_even_if_it_is_extreme() -> None:
    oni = _oni()
    oni.loc[pd.Timestamp("2026-08-31")] = 50.0  # not yet published on 2026-10-13
    cf = _cf(oni, 0.05)
    out = outlook(cf, oni, "2026-10-13", lambda d: CAP)
    used = out["outlook"]["eol"]["2026-11"]["oni_used"]
    assert used["center_month"] == "2026-07"
    assert pd.Timestamp(used["published"]) <= pd.Timestamp(out["issue_date"])
    assert abs(used["value"]) < 5
    for tech in ("sol", "eol"):
        for entry in out["outlook"][tech].values():
            if "oni_used" in entry:
                assert pd.Timestamp(entry["oni_used"]["published"]) <= pd.Timestamp(
                    out["issue_date"]
                )


def test_enso_used_only_when_skill_is_significant() -> None:
    oni = _oni()
    strong = skill_table(_cf(oni, 0.05), oni)
    assert strong["enso_significant"].all()
    assert (strong["crpss"] > 0).all()
    noise = skill_table(_cf(oni, 0.0), oni)
    assert not noise["enso_significant"].any()

    out = outlook(_cf(oni, 0.0), oni, "2026-10-13", lambda d: CAP, skill=noise)
    entry = out["outlook"]["sol"]["2026-11"]
    assert entry["method"] == "climatology"
    assert entry["cf_expected"] == entry["cf_normal"]
    assert entry["cf_p10"] < entry["cf_expected"] < entry["cf_p90"]
    out = outlook(_cf(oni, 0.05), oni, "2026-10-13", lambda d: CAP, skill=strong)
    assert out["outlook"]["sol"]["2026-11"]["method"] == "enso"
    assert out["outlook"]["sol"]["quarter"]["months"] == [
        "2026-11",
        "2026-12",
        "2027-01",
    ]


def test_outlook_is_deterministic() -> None:
    oni = _oni()
    cf = _cf(oni, 0.02)
    a = outlook(cf, oni, "2026-10-13", lambda d: CAP)
    b = outlook(cf, oni, "2026-10-13", lambda d: CAP)
    assert a == b
