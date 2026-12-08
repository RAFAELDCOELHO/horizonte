"""scripts/experiments/ne_scale_const.py: the constant per fit of H66 and the gate G.

Synthetic frames; the real run reads the local caches (see the doc)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_scale_const as ex  # noqa: E402

TZ = "America/Fortaleza"
FEATURES = ["hour", "last_obs", "nwp_wind_speed_100m_a"]
FAST = {"n_estimators": 25, "min_child_samples": 5}


def _frame(days: int = 120, start: str = "2024-03-01") -> pd.DataFrame:
    rng = np.random.default_rng(3)
    issue = pd.date_range(start, periods=days)
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    rows["target_time"] = (
        rows["issue_date"] + pd.to_timedelta(24 + rows["hour"], "h")
    ).dt.tz_localize(TZ)
    wind = rng.uniform(0, 1, len(rows))
    rows["nwp_wind_speed_100m_a"] = wind * 40
    rows["scale"] = 20000.0 + 15.0 * (rows["issue_date"] - issue[0]).dt.days
    rows["last_obs"] = rows["scale"] * (0.2 + 0.6 * np.roll(wind, 24))
    rows["y"] = rows["scale"] * (0.1 + 0.7 * wind) + rng.normal(0, 200, len(rows))
    return rows


def test_c_fit_is_the_scale_of_the_latest_issue_day() -> None:
    train = _frame(40)
    assert ex.c_fit(train) == pytest.approx(float(train["scale"].iloc[-1]))
    shuffled = train.sample(frac=1.0, random_state=0)
    assert ex.c_fit(shuffled) == ex.c_fit(train)


def test_predictions_do_not_depend_on_the_constant() -> None:
    """c versus 2c: trees are invariant to a monotone feature scale and the quantile
    objective is equivariant to the target scale."""
    train, test = _frame(90), _frame(10, "2024-07-01")
    a, c = ex.fit_const(train, FEATURES, c=22000.0, params=FAST)
    b, c2 = ex.fit_const(train, FEATURES, c=44000.0, params=FAST)
    pa, pb = ex.predict_const(a, c, test), ex.predict_const(b, c2, test)
    assert (c, c2) == (22000.0, 44000.0)
    np.testing.assert_allclose(pa.to_numpy(), pb.to_numpy(), rtol=1e-6, atol=1e-3)


def test_the_served_scale_is_the_fit_constant_not_the_rolling_max() -> None:
    train, test = _frame(60), _frame(5, "2024-06-01")
    model, c = ex.fit_const(train, FEATURES, params=FAST)
    moved = test.assign(scale=test["scale"] * 3.0)  # the rolling max changed
    np.testing.assert_array_equal(
        ex.predict_const(model, c, test).to_numpy(),
        ex.predict_const(model, c, moved).to_numpy(),
    )


def test_c_fit_ignores_everything_after_the_cutoff() -> None:
    frame = _frame(120)
    month = pd.Timestamp("2024-05-01")
    cutoff = pd.Timestamp("2024-04-30 23:00", tz=TZ)
    _, c = ex.fit_month(frame, FEATURES, month, params=FAST)
    late = frame["target_time"] > cutoff
    poisoned = frame.copy()
    poisoned.loc[late, "scale"] = 1e9
    poisoned.loc[late, "y"] = 1e9
    _, c2 = ex.fit_month(poisoned, FEATURES, month, params=FAST)
    assert c == c2 < 1e6


def test_crps_block_skill_sees_a_planted_gain_and_a_tie() -> None:
    rng = np.random.default_rng(0)
    days = np.repeat(pd.date_range("2026-01-01", periods=90).to_numpy(), 24)
    ref = rng.uniform(900, 1100, len(days))
    better = ref * 0.97
    s, lo, hi = ex.crps_block_skill(better, ref, days)
    assert s == pytest.approx(0.03) and lo > 0
    s0, lo0, hi0 = ex.crps_block_skill(ref, ref, days)
    assert s0 == 0.0 and lo0 <= 0 <= hi0


def test_gate_needs_all_four_lower_bounds_above_zero() -> None:
    ok = {
        ("H", "RMSE"): (0.02, 0.005, 0.03),
        ("H", "CRPS"): (0.01, 0.001, 0.02),
        ("B", "RMSE"): (0.03, 0.01, 0.05),
        ("B", "CRPS"): (0.02, 0.002, 0.04),
    }
    assert ex.gate_passes(ok)
    bad = {**ok, ("H", "RMSE"): (0.015, -0.0003, 0.03)}
    assert not ex.gate_passes(bad)


def test_the_pre_registration_hash_matches_the_frozen_text() -> None:
    text = (ROOT / "docs" / "results" / "ne_scale_const.md").read_text("utf-8")
    a, b = text.index("## Pré-registro"), text.find("## Resultado")
    assert b >= 0
    assert (
        ex.preregistration_sha256(text)
        == hashlib.sha256(text[a:b].rstrip().encode("utf-8")).hexdigest()
    )
    assert ex.preregistration_sha256(text) in text[b:]
