"""Pure parts of scripts/experiments/cacimbas_ifs9km.py: registration, quota, arms,
hole guards, quarter check and the pre-registered verdict (H58)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import cacimbas_ifs9km as ex  # noqa: E402

from data.operational import nwp_feature_names  # noqa: E402
from data.sources import open_meteo as om  # noqa: E402


@pytest.fixture
def registered():
    """The registration mutates the shared tables in place (that is how the production
    modules, which imported them by name, see it); undo it after the test."""
    ex.register_model()
    ex.register_model()  # idempotent
    yield om
    om.NWP_MODELS.pop(ex.MODEL9, None)
    om.MODEL_AVAILABILITY_DELAY.pop(ex.MODEL9, None)


def test_register_model_gives_distinct_columns_and_the_8h_rule(registered):
    nine = nwp_feature_names("cacimbas", ex.MODEL9)
    quarter = nwp_feature_names("cacimbas", "ecmwf_ifs025")
    assert nine[0] == "nwp_ifs9_shortwave_radiation_cacimbas"
    assert not set(nine) & set(quarter)
    assert not any(
        c.startswith("nwp_ifs_") for c in nine
    )  # the 0.25 prefix stays apart
    assert registered.MODEL_AVAILABILITY_DELAY[ex.MODEL9] == pd.Timedelta(hours=8)


def test_request_weight_follows_the_documented_rule():
    assert ex.request_weight(14, 8) == 1.0
    assert ex.request_weight(7, 8) == 1.0  # never below one call
    assert ex.request_weight(28, 8) == 2.0
    assert ex.request_weight(28, 20) == 4.0
    assert ex.request_weight(294, 8) == pytest.approx(21.0)


def test_fetch_windows_per_year_from_the_archive_start():
    win = ex.fetch_windows(date(2026, 10, 18))
    assert win == [
        (2025, date(2025, 10, 1), date(2025, 12, 31)),
        (2026, date(2026, 1, 1), date(2026, 10, 20)),
    ]
    assert (
        ex.fetch_windows(date(2025, 12, 31))[-1][0] == 2026
    )  # today + 2 crosses the year


def test_fetch_stays_inside_the_budget_and_skips_cached_years(tmp_path, monkeypatch):
    calls = []

    def fake(location, start, end, **kw):
        calls.append((start.date(), end.date(), kw["model"]))
        return pd.DataFrame(
            {"timestamp": [pd.Timestamp("2025-10-01", tz="UTC")], "location_id": ["c"]}
        )

    monkeypatch.setattr(ex.om, "fetch_previous_runs", fake)
    settings = SimpleNamespace(raw_dir=tmp_path)
    plant = SimpleNamespace(id="c", location=object())
    out = ex.fetch(settings, plant, budget=300, today=date(2026, 10, 18))
    assert out["calls"] == 2 and 27 < out["weight"] < 28  # 92 + 294 days, 8 columns
    assert {c[2] for c in calls} == {ex.MODEL9}
    assert (tmp_path / "open_meteo" / ex.MODEL9 / "c" / "2025.parquet").exists()
    calls.clear()
    assert ex.fetch(settings, plant, today=date(2026, 10, 18))["calls"] == 0  # cached
    assert calls == []
    with pytest.raises(RuntimeError, match="exceeds budget"):
        ex.fetch(
            SimpleNamespace(raw_dir=tmp_path / "x"),
            plant,
            budget=10,
            today=date(2026, 10, 18),
        )
    assert calls == []  # nothing is spent when the plan is over budget


def test_arm_features_swap_and_add():
    f = ["hour", "nwp_ifs_wind_c", "nwp_ifs9_wind_c", "nwp_icon_wind_c", "nwp_wind_c"]
    arms = ex.arm_features(f, "c")
    assert arms["P"] == ["hour", "nwp_ifs_wind_c", "nwp_icon_wind_c", "nwp_wind_c"]
    assert arms["A"] == ["hour", "nwp_ifs9_wind_c", "nwp_icon_wind_c", "nwp_wind_c"]
    assert arms["B"] == f and arms["ifs9"] == ["nwp_ifs9_wind_c"]
    with pytest.raises(AssertionError):
        ex.arm_features(["hour", "nwp_ifs_wind_c"], "c")


def test_hole_shares_count_dropped_and_9km_rescues():
    w = pd.DataFrame(
        {
            "y": [1.0, 1.0, 1.0, 1.0, np.nan],
            "nwp_ifs9_x": [1.0, np.nan, 1.0, 1.0, np.nan],
            "older_run_used": [False, False, True, True, False],
        }
    )
    older_p = pd.Series(
        [False, False, False, True, False]
    )  # row 3 was rescued without the 9 km too
    gaps, info = ex.hole_shares(w, older_p, ["nwp_ifs9_x"])
    assert gaps.tolist() == [False, True, False, False, False]  # unobserved row is kept
    assert info["observed_rows"] == 4 and info["dropped_rows"] == 1
    assert info["older_run_9km_rows"] == 1 and info["older_run_9km_share"] == 0.25
    assert not ex.data_ok(info)
    assert ex.data_ok({"dropped_share": 0.03, "older_run_9km_share": 0.10})
    assert not ex.data_ok({"dropped_share": 0.031, "older_run_9km_share": 0.0})


def test_quarter_gains_gate_short_quarters():
    days = np.repeat(pd.date_range("2026-04-01", "2026-10-14", freq="D").to_numpy(), 2)
    rng = np.random.default_rng(0)
    y = rng.normal(50, 10, days.size)
    ref = y + rng.normal(0, 6, days.size)
    arm = y + rng.normal(0, 3, days.size)
    q = ex.quarter_gains(days, y, arm, ref)
    assert set(q) == {"2026Q2", "2026Q3", "2026Q4"}
    assert q["2026Q2"]["days"] == 91 and q["2026Q2"]["gated"]
    assert q["2026Q4"]["days"] == 14 and not q["2026Q4"]["gated"]
    assert all(v["gain"] > 0 for v in q.values())


def _arm(**kw):
    base = {
        "gain": 0.03,
        "ci": [0.01, 0.05],
        "p_holm": 0.01,
        "crps_gain": 0.02,
        "crps_ci": [0.005, 0.03],
        "cover": 0.80,
        "placebo_gain": 0.0,
        "quarters": {
            "2026Q2": {"gain": 0.02, "days": 91, "gated": True},
            "2026Q3": {"gain": 0.04, "days": 92, "gated": True},
            "2026Q4": {"gain": -0.2, "days": 14, "gated": False},
        },
    }
    return {**base, **kw}


def test_arm_passes_each_condition_fails_alone():
    assert all(ex.arm_passes(_arm()).values())
    assert not ex.arm_passes(_arm(gain=0.0199))["rmse"]
    assert not ex.arm_passes(_arm(p_holm=0.026))["rmse"]
    assert not ex.arm_passes(_arm(crps_ci=[-0.001, 0.03]))["crps_full"]
    assert not ex.arm_passes(_arm(cover=0.76))["coverage"]
    assert ex.arm_passes(_arm(cover=0.83))["coverage"]
    assert not ex.arm_passes(_arm(placebo_gain=0.011))["placebo"]
    bad_q = {"2026Q2": {"gain": -0.01, "days": 91, "gated": True}}
    assert not ex.arm_passes(_arm(quarters=bad_q))["quarters"]
    short = {"2026Q4": {"gain": 0.1, "days": 14, "gated": False}}
    assert not ex.arm_passes(_arm(quarters=short))[
        "quarters"
    ]  # no gated quarter, no pass


def test_verdict_labels_and_winner():
    both = ex.verdict({"A": _arm(), "B": _arm(gain=0.034)})
    assert (
        both["verdict"] == "passou" and both["winner"] == "A"
    )  # within 0.5 pt: A is cheaper
    far = ex.verdict({"A": _arm(), "B": _arm(gain=0.05)})
    assert far["winner"] == "B"
    only_b = ex.verdict({"A": _arm(gain=0.0, ci=[-0.02, 0.02]), "B": _arm()})
    assert only_b["verdict"] == "passou" and only_b["winner"] == "B"
    no = {"gain": 0.005, "ci": [-0.01, 0.015]}
    assert ex.verdict({"A": _arm(**no), "B": _arm(**no)})["verdict"] == "rejeitada"
    wide = ex.verdict({"A": _arm(gain=0.01, ci=[-0.01, 0.03]), "B": _arm(**no)})
    assert wide["verdict"] == "inconclusiva"
    assert ex.verdict({}, data=False)["verdict"] == "inconclusiva por dados"


def test_scored_keeps_only_common_complete_rows():
    levels = ex.DENSE_LEVELS

    def arm(n_bad: int):
        idx = pd.date_range("2026-04-01", periods=3 * 24, freq="h")
        conf = pd.DataFrame(
            {
                "issue_date": idx.normalize(),
                "hour": idx.hour,
                "y": 1.0,
                "conf_lo": 0.0,
                "conf_hi": 2.0,
                "q0.1": 0.0,
                "q0.5": 1.0,
                "q0.9": 2.0,
            }
        )
        aligned = pd.DataFrame(np.ones((len(conf), len(levels))), columns=levels)
        aligned.iloc[:n_bad] = np.nan
        return conf, aligned

    rows = ex.scored({"P": arm(0), "A": arm(5)})
    assert len(rows["P"]) == len(rows["A"]) == 3 * 24 - 5
    assert rows["P"].index.equals(rows["A"].index)
    assert ex.dense_of(rows["P"]).shape == (3 * 24 - 5, 99)
