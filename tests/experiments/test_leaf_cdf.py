"""scripts/experiments/leaf_cdf.py: the leaf weights of H88 against a hand-computed
oracle, the placebo, and the leak tests (synthetic frames; the real run reads the local
caches, see the doc)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import leaf_cdf as lc  # noqa: E402
import plants_d1  # noqa: E402
import plants_obs_wind as pw  # noqa: E402
from operational_d1 import NWP_TRAIN_START  # noqa: E402
from operational_d1 import walk_forward as production_walk_forward  # noqa: E402

from data.operational import obs_cutoff  # noqa: E402
from models import d1  # noqa: E402
from models.d1 import D1QuantileModel, _design  # noqa: E402

TZ = "America/Fortaleza"
FEATURES = ["hour", "last_obs", "nwp_wind_speed_100m_a"]
ES = {"days": 30, "rounds": 10, "max": 60}


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 25)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _frame(days: int = 330, start: str = "2024-03-01", seed: int = 3) -> pd.DataFrame:
    """A wind-like world whose spread grows with the wind (heteroscedastic)."""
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
    rows["nwp_wind_speed_100m_a"] = wind * 40
    rows["scale"] = 20000.0
    rows["last_obs"] = rows["scale"] * (0.2 + 0.6 * np.roll(wind, 24))
    noise = rng.normal(0, 1, len(rows)) * (300 + 3000 * wind)
    rows["y"] = np.clip(rows["scale"] * (0.1 + 0.6 * wind) + noise, 0, None)
    return rows


# --------------------------------------------------------------------------- #
# The oracle (pre-registration, test 1)
# --------------------------------------------------------------------------- #


def test_two_trees_by_hand() -> None:
    """Hand-computed: Z = 1..6, tree 1 leaves [0,0,0,1,1,1], tree 2 [0,1,0,1,0,1];
    the test row is in leaf 0 of tree 1 (rows 0-2, 1/3 each) and leaf 1 of tree 2
    (rows 1, 3, 5, 1/3 each); averaged: [1/6, 1/3, 1/6, 1/6, 0, 1/6]."""
    train = np.array([[0, 0], [0, 1], [0, 0], [1, 1], [1, 0], [1, 1]])
    test = np.array([[0, 1]])
    w = lc.leaf_weights(train, test)
    np.testing.assert_allclose(w[0], [1 / 6, 1 / 3, 1 / 6, 1 / 6, 0, 1 / 6])
    z = np.array([1.0, 2, 3, 4, 5, 6])
    # F(1)=1/6, F(2)=1/2, F(3)=2/3, F(4)=F(5)=5/6, F(6)=1
    levels = np.array([0.1, 1 / 6, 0.17, 0.5, 0.51, 2 / 3, 0.8, 5 / 6, 0.84, 0.9])
    q = lc.weighted_quantiles(z, w, levels)
    np.testing.assert_array_equal(q[0], [1, 1, 2, 2, 3, 3, 4, 4, 6, 6])
    # the order of the training rows does not matter (Z sorted inside)
    perm = np.array([5, 3, 0, 4, 1, 2])
    wp = lc.leaf_weights(train[perm], test)
    np.testing.assert_array_equal(lc.weighted_quantiles(z[perm], wp, levels), q)


def test_a_leaf_without_training_rows_drops_out_of_the_average() -> None:
    train = np.array([[0, 0], [0, 1], [1, 1]])
    test = np.array([[0, 7]])  # leaf 7 of tree 2 holds no training row
    np.testing.assert_allclose(lc.leaf_weights(train, test)[0], [0.5, 0.5, 0.0])
    with pytest.raises(ValueError):
        lc.leaf_weights(train, np.array([[5, 7]]))


def test_the_weights_of_a_real_booster_match_a_plain_loop() -> None:
    frame = _frame(90)
    train, test = frame.iloc[: 24 * 80], frame.iloc[24 * 80 :]
    model = D1QuantileModel(FEATURES).fit(train)
    booster = model._models[0.5]
    lt = booster.predict(_design(train, FEATURES), pred_leaf=True)
    le = booster.predict(_design(test, FEATURES), pred_leaf=True)
    w = lc.leaf_weights(lt, le[:10])
    loop = np.zeros_like(w)
    for i in range(10):
        for t in range(lt.shape[1]):
            same = lt[:, t] == le[i, t]
            loop[i, same] += 1.0 / same.sum() / lt.shape[1]
    np.testing.assert_allclose(w, loop, atol=1e-15)
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    q = lc.leaf_quantiles(model, train, test)
    assert q.shape == (len(test), 99) and np.all(np.diff(q, axis=1) >= 0)
    assert np.all(q >= 0)
    z = (train["y"] / train["scale"]).to_numpy()
    np.testing.assert_array_equal(  # chunked == one block, in MW
        q[:10], lc.weighted_quantiles(z, w) * test["scale"].to_numpy()[:10, None]
    )


# --------------------------------------------------------------------------- #
# Placebo (test 4)
# --------------------------------------------------------------------------- #


def test_the_placebo_donor_is_another_row_of_the_same_month_and_hour() -> None:
    frame = _frame(70)
    donor = lc.derangement(frame["issue_date"], frame["hour"])
    month = frame["issue_date"].dt.to_period("M").to_numpy()
    assert np.all(donor != np.arange(len(frame)))  # no fixed point
    np.testing.assert_array_equal(month[donor], month)
    np.testing.assert_array_equal(frame["hour"].to_numpy()[donor], frame["hour"])
    assert sorted(donor) == list(range(len(frame)))  # a permutation
    np.testing.assert_array_equal(
        donor, lc.derangement(frame["issue_date"], frame["hour"])
    )


def _deliver(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    raw, leaf = lc.walk_forward(frame, FEATURES)
    cap = pd.Series(30000.0, index=pd.DatetimeIndex(frame["issue_date"].unique()))
    return raw, lc.deliver_ne(raw, leaf, cap, "eol")


def test_the_placebo_keeps_the_median_and_the_interval_of_l() -> None:
    raw, arms = _deliver(_frame())
    ok = np.isfinite(arms["L"]["grid"]).all(axis=1)
    assert ok.sum() > 1000
    lg, pg = arms["L"]["grid"][ok], arms["Lp"]["grid"][ok]
    np.testing.assert_array_equal(lg[:, lc.Q50], pg[:, lc.Q50])
    np.testing.assert_array_equal(lg[:, [lc.Q10, lc.Q90]], pg[:, [lc.Q10, lc.Q90]])
    pd.testing.assert_frame_equal(arms["L"]["conf"], arms["Lp"]["conf"])
    assert not np.array_equal(lg, pg)  # the shape is another row's
    # La keeps production's anchors, L0 is the raw leaf CDF
    np.testing.assert_array_equal(
        arms["La"]["grid"][ok][:, lc.Q50], arms["P"]["grid"][ok][:, lc.Q50]
    )
    assert arms["L0"]["conf"] is None


# --------------------------------------------------------------------------- #
# Production intact (test 5)
# --------------------------------------------------------------------------- #


def test_the_p_arm_is_the_production_walk_forward() -> None:
    frame = _frame()
    mine, _ = lc.walk_forward(frame, FEATURES)
    theirs = production_walk_forward(frame, FEATURES, NWP_TRAIN_START)
    pd.testing.assert_frame_equal(mine, theirs, check_exact=True)


def test_the_plant_p_arm_is_plants_obs_wind_walk_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(plants_d1, "WIND_EARLY_STOPPING", ES)
    frame = _frame()
    plant = SimpleNamespace(tech="eol", id="fake")
    rec = plants_d1.recipe(plant)
    mine, _ = lc.walk_forward(
        frame, FEATURES, params=rec["params"], early_stopping=rec["early_stopping"]
    )
    theirs = pw.walk_forward(frame, FEATURES, plant)
    theirs.attrs = {}
    pd.testing.assert_frame_equal(mine, theirs, check_exact=True)


# --------------------------------------------------------------------------- #
# Leaks (tests 2 and 3)
# --------------------------------------------------------------------------- #

DAY = pd.Timestamp("2024-12-11")  # a mid-month issue day


def _poison(frame: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Everything the issue of ``day`` must not see: the labels after its cutoff and
    every column of the later issue days."""
    bad = frame.copy()
    bad.loc[bad["target_time"] > obs_cutoff(day), "y"] = 1e7
    after = bad["issue_date"] > day
    bad.loc[after, ["y", "last_obs", "nwp_wind_speed_100m_a"]] = 1e7
    return bad


def _day_arms(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    raw, arms = _deliver(frame)
    sel = (raw["issue_date"] == DAY).to_numpy()
    out = {k: v["grid"][sel] for k, v in arms.items()}
    out["raw"] = raw.loc[sel, ["q0.1", "q0.5", "q0.9"]].to_numpy()
    return out


def test_the_issue_of_a_day_ignores_everything_after_its_cutoff() -> None:
    frame = _frame()
    clean, bad = _day_arms(frame), _day_arms(_poison(frame, DAY))
    for k in ("raw", "L0", "L", "La", "Lm", "P"):  # every arm that could be issued
        assert np.isfinite(clean[k]).all()
        np.testing.assert_array_equal(clean[k], bad[k], err_msg=k)
    # the placebo's donor may be a later day of the month (the pre-registered
    # derangement): its median and interval are L's, causal; only its shape is not
    anchors = [lc.Q10, lc.Q50, lc.Q90]
    np.testing.assert_array_equal(clean["Lp"][:, anchors], bad["Lp"][:, anchors])
    assert not np.array_equal(clean["Lp"], bad["Lp"])


def test_the_leaf_cdf_of_a_month_uses_only_the_labels_up_to_its_cutoff() -> None:
    """The month's model and neighbourhood: labels after ``obs_cutoff(month)`` and the
    later issue days poisoned, the raw quantiles and the leaf CDF of every row of the
    month do not move (the conformal, which uses the month's own labels day by day as
    production does, is covered by the day-level test above)."""
    frame = _frame()
    month = DAY.to_period("M").to_timestamp()
    bad = frame.copy()
    bad.loc[bad["target_time"] > obs_cutoff(month), "y"] = 1e7
    after = bad["issue_date"] > month + pd.offsets.MonthEnd(0)
    bad.loc[after, ["y", "last_obs", "nwp_wind_speed_100m_a"]] = 1e7

    def month_rows(fr: pd.DataFrame) -> np.ndarray:
        raw, leaf = lc.walk_forward(fr, FEATURES)
        sel = (raw["issue_date"].dt.to_period("M") == month.to_period("M")).to_numpy()
        return np.c_[raw.loc[sel, ["q0.1", "q0.5", "q0.9"]].to_numpy(), leaf[sel]]

    np.testing.assert_array_equal(month_rows(frame), month_rows(bad))


def test_the_poisoning_test_is_not_vacuous() -> None:
    """The red control: a neighbourhood made of every row of the frame with a label
    (the rows after the month's cutoff included) is caught by the poisoning."""
    frame = _frame()
    month = DAY.to_period("M").to_timestamp()

    def leaky(fr: pd.DataFrame) -> np.ndarray:
        train = fr[
            (fr["issue_date"] >= NWP_TRAIN_START)
            & (fr["target_time"] <= obs_cutoff(month))
        ]
        model = D1QuantileModel(FEATURES).fit(train)
        pool = fr[fr["issue_date"] >= NWP_TRAIN_START]  # the leak
        return lc.leaf_quantiles(model, pool, fr[fr["issue_date"] == DAY])

    assert not np.array_equal(leaky(frame), leaky(_poison(frame, DAY)))


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #


def test_the_gate_items() -> None:
    cmp = {
        "L vs P": {
            "crps": [0.012, 0.002, 0.02],
            "crps_2025": [0.01, 0, 0],
            "crps_2026": [0.015, 0, 0],
            "rmse": [0.0, 0, 0],
        },
        "L vs Lp": {"crps": [0.01, 0.001, 0.02]},
    }
    d = {"L": {"cover": 0.80, "pit_dev": 0.02}, "P": {"pit_dev": 0.015}}
    assert lc.gate_cell(d, cmp, True, 5.0)["holds_cell"] is True
    assert lc.gate_cell(d, cmp, True, 61.0)["items"]["8_cost"] is False
    assert lc.gate_cell(d, cmp, False, 5.0)["items"]["7_equality"] is False
    cmp["L vs Lp"]["crps"] = [0.01, -0.001, 0.02]  # another row's shape does as well
    assert lc.gate_cell(d, cmp, True, 5.0)["items"]["2_placebo"] is False
    cmp["L vs P"]["crps"] = [0.009, 0.002, 0.02]  # below 1.0 %
    assert lc.gate_cell(d, cmp, True, 5.0)["items"]["1_crps"] is False
