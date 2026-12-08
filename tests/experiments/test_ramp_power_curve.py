"""Closed forms of ramp_power_curve.py: model winds, phase sigma, scales, CI."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ramp_power_curve as ex  # noqa: E402

from evaluation.baselines import nwp_feature  # noqa: E402


def _raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "wind_speed_100m": 0.0,  # not a site column: ignored
            "nwp_wind_speed_100m_a": [36.0, 36.0],
            "nwp_wind_speed_100m_b": [72.0, 72.0],
            "nwp_wind_speed_100m_next_a": [999.0, 999.0],  # following hour: ignored
            "nwp_ifs_wind_speed_100m_a": [36.0, 36.0],
            "nwp_icon_wind_speed_100m_a": [36.0, 108.0],
        }
    )


def test_model_winds_are_site_means_in_ms_and_match_the_baseline_feature() -> None:
    w = ex.model_winds(_raw())
    assert w["nwp_"].tolist() == [15.0, 15.0]  # (36 + 72) / 2 km/h = 15 m/s
    assert w["nwp_icon_"].tolist() == [10.0, 30.0]
    assert np.allclose(w.mean(axis=1), nwp_feature(_raw(), "wind_speed_100m") / 3.6)


def test_sigma_phase_is_rate_times_tau_with_clamped_edges() -> None:
    hours = np.arange(24)
    v = 2.0 * hours  # 2 m/s per hour
    s = ex.sigma_phase(v, np.zeros(24, "datetime64[ns]"), hours)
    assert np.allclose(s, 2.0)  # slope 2 m/s/h x tau 1 h, also at the clamped edges
    s2 = ex.sigma_phase(v, np.zeros(24, "datetime64[ns]"), hours, tau=0.5)
    assert np.allclose(s2, 1.0)


def test_scales_floor_and_b_is_at_least_a() -> None:
    n = 24 * 90
    issue = np.repeat(pd.date_range("2025-01-01", periods=n // 24), 24)
    hour = np.tile(np.arange(24), n // 24)
    rng = np.random.default_rng(0)
    wind_kmh = rng.uniform(10, 50, n)
    raw = pd.DataFrame({"issue_date": issue, "hour": hour})
    for prefix, k in (("nwp_", 1.0), ("nwp_ifs_", 1.1), ("nwp_icon_", 0.9)):
        raw[f"{prefix}wind_speed_100m_x"] = wind_kmh * k
    cap = 100.0
    rows = pd.DataFrame(
        {
            "issue_date": issue,
            "hour": hour,
            "target_time": pd.DatetimeIndex(issue).tz_localize("-03:00")
            + pd.to_timedelta(hour + 24, "h"),
            "y": cap * np.clip((wind_kmh / 3.6 - 3) / 9, 0, 1),
            "cap": cap,
        }
    )
    out = ex.add_scales(rows, raw)
    ok = out["slope"].notna()
    assert ok.any() and out.loc[~ok, ["pc_a", "pc_b"]].isna().all().all()
    assert (out.loc[ok, ["pc_a", "pc_b"]] >= ex.FLOOR).all().all()
    assert (out.loc[ok, "pc_b"] >= out.loc[ok, "pc_a"]).all()
    assert (out.loc[ok, "pc_a"] > ex.FLOOR).any()  # the floor does not bind everywhere


def test_coverage_ci_point_estimates_and_delta() -> None:
    days = np.repeat(np.arange(30), 10)
    mask = np.tile(np.arange(10) < 5, 30)
    hit_b = np.tile(np.arange(10) % 2 == 0, 30)
    hit_v = np.ones(300, bool)
    c = ex.coverage_ci(days, hit_v, hit_b, mask)
    assert c["cov"] == 1.0 and np.isclose(c["delta"], 1 - 3 / 5)
    assert c["delta_lo"] <= c["delta"] <= c["delta_hi"]
