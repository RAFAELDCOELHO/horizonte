"""scripts/experiments/recency_weights.py: the weights of H84, the weighted fit and its
leak tests (synthetic frames; the real run reads the local caches, see the doc)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import recency_weights as rw  # noqa: E402
from operational_d1 import NWP_TRAIN_START, walk_forward  # noqa: E402

from data.operational import obs_cutoff  # noqa: E402
from models import d1  # noqa: E402
from models.d1 import D1QuantileModel  # noqa: E402

TZ = "America/Fortaleza"
FEATURES = ["hour", "last_obs", "nwp_wind_speed_100m_a"]
ES = {"days": 30, "rounds": 10, "max": 60}


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 25)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _frame(days: int = 330, start: str = "2024-03-01", seed: int = 3) -> pd.DataFrame:
    """A drifting world: the wind-to-power slope grows with time, so the recent rows
    are the informative ones."""
    rng = np.random.default_rng(seed)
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
    t = (rows["issue_date"] - issue[0]).dt.days.to_numpy() / days
    rows["nwp_wind_speed_100m_a"] = wind * 40
    rows["scale"] = 20000.0
    rows["last_obs"] = rows["scale"] * (0.2 + 0.6 * np.roll(wind, 24))
    rows["y"] = rows["scale"] * (0.1 + (0.3 + 0.6 * t) * wind) + rng.normal(
        0, 150, len(rows)
    )
    return rows


def test_the_weight_is_mean_one_decreasing_with_age_and_halves_every_h() -> None:
    target = pd.Series(pd.date_range("2025-01-01", periods=1000, freq="D", tz=TZ))
    cutoff = pd.Timestamp("2027-01-01", tz=TZ)
    w = rw.recency_weights(target, cutoff, 365.0)
    assert w.mean() == pytest.approx(1.0)
    assert np.all(np.diff(w) > 0)  # later labels weigh more
    assert w[365] / w[0] == pytest.approx(
        2.0
    )  # one half-life younger: twice the weight
    other = rw.recency_weights(target, cutoff + pd.Timedelta(days=500), 365.0)
    np.testing.assert_allclose(w, other)  # the cutoff only shifts every age: it cancels
    w180 = rw.recency_weights(target, cutoff, 180.0)
    assert w180[365] / w180[0] == pytest.approx(2.0 ** (365 / 180))


def test_all_ones_weights_reproduce_the_plain_fit_bit_for_bit() -> None:
    frame = _frame(120)
    train, test = frame.iloc[: 24 * 100], frame.iloc[24 * 100 :]
    for es in (None, ES):
        plain = D1QuantileModel(FEATURES).fit(train, early_stopping=es)
        ones = rw.WeightedD1(FEATURES, weights=lambda u: np.ones(len(u))).fit(
            train, early_stopping=es
        )
        np.testing.assert_array_equal(
            plain.predict(test).to_numpy(), ones.predict(test).to_numpy()
        )
        none = rw.WeightedD1(FEATURES, weights=None).fit(train, early_stopping=es)
        np.testing.assert_array_equal(
            plain.predict(test).to_numpy(), none.predict(test).to_numpy()
        )


def test_the_p_arm_is_the_production_walk_forward() -> None:
    frame = _frame()
    mine = rw.walk_forward_ne(frame, FEATURES, "P")
    theirs = walk_forward(frame, FEATURES, NWP_TRAIN_START)
    pd.testing.assert_frame_equal(mine, theirs, check_exact=True)


def test_the_weights_change_the_fit_toward_the_recent_regime() -> None:
    frame = _frame()
    month = pd.Timestamp("2025-01-01")
    train = frame[
        (frame["issue_date"] >= NWP_TRAIN_START)
        & (frame["target_time"] <= obs_cutoff(month))
    ]
    test = frame[frame["issue_date"].dt.to_period("M") == month.to_period("M")]
    plain = D1QuantileModel(FEATURES).fit(train).predict(test)["q0.5"]
    weighted = rw.WeightedD1(FEATURES, weights=rw.weight_fn("W180", month)).fit(train)
    pred = weighted.predict(test)["q0.5"]
    assert not np.array_equal(plain.to_numpy(), pred.to_numpy())
    err = lambda p: float(np.mean((test["y"].to_numpy() - p.to_numpy()) ** 2))  # noqa: E731
    assert err(pred) < err(plain)  # the slope keeps growing: recent rows are right


def test_the_placebo_keeps_the_multiset_and_loses_the_order() -> None:
    frame = _frame(60)
    month = pd.Timestamp("2024-05-01")
    usable = frame[frame["target_time"] <= obs_cutoff(month)]
    w, wp = rw.weight_fn("W", month)(usable), rw.weight_fn("Wp", month)(usable)
    np.testing.assert_allclose(np.sort(w), np.sort(wp))
    assert not np.array_equal(w, wp)
    np.testing.assert_array_equal(wp, rw.weight_fn("Wp", month)(usable))  # determinism
    other = rw.weight_fn("Wp", pd.Timestamp("2024-06-01"))(usable)
    assert not np.array_equal(wp, other)  # the seed moves with the month
    assert rw.month_seed(pd.Timestamp("2025-01-01")) == 301


def _poison(frame: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """Everything the month's model must not see: the labels after the cutoff, and every
    column of the issue days after the month."""
    bad = frame.copy()
    bad.loc[bad["target_time"] > obs_cutoff(month), "y"] = 1e7
    after = bad["issue_date"] > month + pd.offsets.MonthEnd(0)
    bad.loc[after, ["y", "last_obs", "nwp_wind_speed_100m_a"]] = 1e7
    return bad


def _month_pred(frame: pd.DataFrame, month: pd.Timestamp, kind: str) -> np.ndarray:
    out = rw.walk_forward_ne(frame, FEATURES, kind)
    sel = out["issue_date"].dt.to_period("M") == month.to_period("M")
    return out.loc[sel, ["q0.1", "q0.5", "q0.9"]].to_numpy()


@pytest.mark.parametrize("kind", ["P", "W", "W180", "Wp"])
def test_the_model_of_a_month_ignores_everything_after_its_cutoff(kind: str) -> None:
    frame = _frame()
    month = pd.Timestamp("2024-12-01")
    np.testing.assert_array_equal(
        _month_pred(frame, month, kind), _month_pred(_poison(frame, month), month, kind)
    )


def test_the_poisoning_test_is_not_vacuous() -> None:
    """The red control: a walk-forward without the ``target_time <= cutoff`` filter (the
    labels of the pre-cutoff window and of the month itself leak in) is caught."""
    frame = _frame()
    month = pd.Timestamp("2024-12-01")

    def leaky(fr: pd.DataFrame) -> np.ndarray:
        train = fr[(fr["issue_date"] >= NWP_TRAIN_START) & (fr["issue_date"] < month)]
        test = fr[fr["issue_date"].dt.to_period("M") == month.to_period("M")]
        model = rw.WeightedD1(FEATURES, weights=rw.weight_fn("W", month)).fit(train)
        return model.predict(test).to_numpy()

    assert not np.array_equal(leaky(frame), leaky(_poison(frame, month)))


def test_the_gate_items_and_the_control_rule() -> None:
    cmp = {
        "W vs P": {
            "crps": [0.012, 0.002, 0.02],
            "crps_2025": [0.01, 0, 0],
            "crps_2026": [0.015, 0, 0],
            "rmse": [0.01, 0, 0],
        },
        "W vs Wp": {"crps": [0.01, 0.001, 0.02]},
    }
    d = {"W": {"cover": 0.80, "pit_dev": 0.02}, "P": {"pit_dev": 0.015}}
    assert rw.gate_cell(d, cmp, True)["holds_cell"] is True
    cmp["W vs P"]["crps"] = [0.009, 0.002, 0.02]  # below 1.0 %
    assert rw.gate_cell(d, cmp, True)["items"]["1_crps"] is False
    cmp["W vs P"]["crps"] = [0.012, 0.002, 0.02]
    cmp["W vs Wp"]["crps"] = [0.01, -0.001, 0.02]  # the placebo explains it
    assert rw.gate_cell(d, cmp, True)["items"]["2_placebo"] is False
    assert rw.gate_cell(d, cmp, False)["items"]["7_equality"] is False
