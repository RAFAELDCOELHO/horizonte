"""scripts/experiments/ne_per_nwp.py (H91): the feature split, the placebo shift, the
quantile average and the Cw weights against hand-computed oracles, the Holm gate and the
poison-the-future test of the walk-forward (synthetic frames; the real run reads the
local caches, see docs/results/ne_per_nwp.md)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_per_nwp as pn  # noqa: E402
from operational_d1 import BASE_FEATURES, NWP_TRAIN_START, walk_forward  # noqa: E402

from data.operational import nwp_feature_names, obs_cutoff  # noqa: E402
from models import d1  # noqa: E402
from models.d1 import D1QuantileModel  # noqa: E402

TZ = "America/Fortaleza"
GFS, IFS, ICON = (
    "nwp_wind_speed_100m_a",
    "nwp_ifs_wind_speed_100m_a",
    "nwp_icon_wind_speed_100m_a",
)


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 25)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _frame(days: int = 260, start: str = "2024-03-01", seed: int = 3) -> pd.DataFrame:
    """Three noisy views of one wind signal (one per NWP) and the power it makes."""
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
    for col in (GFS, IFS, ICON):
        rows[col] = 40 * (wind + rng.normal(0, 0.1, len(rows)))
    rows["scale"] = 20000.0
    rows["last_obs"] = rows["scale"] * (0.2 + 0.6 * np.roll(wind, 24))
    rows["y"] = rows["scale"] * (0.1 + 0.7 * wind) + rng.normal(0, 150, len(rows))
    rows["clearsky_ghi"] = 0.0
    return rows


# --------------------------------------------------------------------------- #
# 3. Oracle of the quantile average (hand-computed literals)
# --------------------------------------------------------------------------- #


def test_equal_weight_mean_of_four_members_matches_the_hand_computed_value() -> None:
    p = np.array([[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]])
    mg = np.array([[0.0, 40.0, 50.0], [4.0, 8.0, 12.0]])
    mi = np.array([[20.0, 20.0, 20.0], [0.0, 4.0, 4.0]])
    mc = np.array([[10.0, 0.0, 60.0], [0.0, 0.0, 8.0]])
    got = pn.combine([p, mg, mi, mc], [0.25] * 4)
    # row 1: (10+0+20+10)/4, (20+40+20+0)/4, (30+50+20+60)/4
    # row 2: (0+4+0+0)/4, (0+8+4+0)/4, (0+12+4+8)/4
    np.testing.assert_array_equal(got, [[10.0, 20.0, 40.0], [1.0, 3.0, 6.0]])


def test_weighted_mean_matches_the_hand_computed_value() -> None:
    a = np.array([[10.0, 20.0, 30.0]])
    b = np.array([[0.0, 40.0, 50.0]])
    np.testing.assert_allclose(pn.combine([a, b], [0.75, 0.25]), [[7.5, 25.0, 35.0]])


def test_crossed_combined_quantiles_come_out_sorted() -> None:
    a = np.array([[0.0, 10.0, 4.0]])  # a member whose q0.5 > q0.9
    b = np.array([[2.0, 2.0, 2.0]])
    # mean = (1, 6, 3) -> sorted (1, 3, 6)
    np.testing.assert_array_equal(pn.combine([a, b], [0.5, 0.5]), [[1.0, 3.0, 6.0]])


@pytest.mark.parametrize("weights", [[0.5, 0.6], [1.2, -0.2], [1.0]])
def test_bad_weights_are_refused(weights: list[float]) -> None:
    a = np.ones((1, 3))
    with pytest.raises(ValueError):
        pn.combine([a, a], weights)


# --------------------------------------------------------------------------- #
# 4. Oracle of the Cw weights
# --------------------------------------------------------------------------- #


def test_simplex_has_every_twentieth_vector_in_lexicographic_order() -> None:
    grid = pn.simplex(4)
    assert len(grid) == 1771  # C(23, 3)
    np.testing.assert_allclose(grid.sum(axis=1), 1.0)
    np.testing.assert_array_equal(grid[0], [0, 0, 0, 1])
    np.testing.assert_array_equal(grid[-1], [1, 0, 0, 0])
    assert any(np.allclose(w, 0.25) for w in grid)
    as_ints = [tuple(v) for v in np.rint(grid * 20).astype(int)]
    assert as_ints == sorted(as_ints)


def test_a_perfect_member_gets_all_the_weight_and_later_rows_do_not_matter() -> None:
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 100, 400)
    perfect = np.repeat(y[:, None], 3, axis=1)
    noisy = [perfect + rng.normal(0, 20, perfect.shape) for _ in range(3)]
    members = [noisy[0], noisy[1], perfect, noisy[2]]
    sel = np.arange(400) < 200  # "2024": the first half
    w = pn.choose_weights(members, y, sel)
    np.testing.assert_array_equal(w, [0, 0, 1, 0])
    poisoned = [m.copy() for m in members]
    poisoned[0][~sel] = perfect[~sel]  # after "2024" member 0 is the perfect one
    poisoned[2][~sel] = perfect[~sel] + 1e6  # and member 2 is garbage
    np.testing.assert_array_equal(pn.choose_weights(poisoned, y, sel), w)


def test_pinball_matches_the_hand_computed_value() -> None:
    y = np.array([10.0])
    q = np.array([[8.0, 10.0, 14.0]])
    # 0.1 * 2, 0, (1 - 0.9) * 4 -> mean (0.2 + 0 + 0.4) / 3
    assert pn.pinball(y, q) == pytest.approx(0.2)


# --------------------------------------------------------------------------- #
# 5. Feature partition
# --------------------------------------------------------------------------- #


def test_the_one_nwp_lists_partition_the_production_features() -> None:
    sites = ("x", "z")
    names = {
        m: [n for s in sites for n in nwp_feature_names(s, m)] for m in pn.NWP.values()
    }
    interleaved = [c for trio in zip(*names.values(), strict=True) for c in trio]
    feats = [*BASE_FEATURES, *interleaved]
    lists = pn.split_features(feats, sites)
    for arm, model in pn.NWP.items():
        assert lists[arm][: len(BASE_FEATURES)] == BASE_FEATURES
        assert sorted(lists[arm][len(BASE_FEATURES) :]) == sorted(names[model])
    union = {c for v in lists.values() for c in v}
    assert union == set(feats)
    with pytest.raises(ValueError):  # a column of a fourth NWP is not covered
        pn.split_features([*feats, "nwp_aifs_wind_speed_100m_x"], sites)


# --------------------------------------------------------------------------- #
# 2. The placebo only looks at the past
# --------------------------------------------------------------------------- #


def _day_frame(days: int = 30) -> pd.DataFrame:
    issue = pd.date_range("2024-03-01", periods=days)
    f = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    f[GFS] = (f["issue_date"] - issue[0]).dt.days * 100.0 + f["hour"]
    return f


def test_the_shifted_column_is_the_one_of_d_minus_7() -> None:
    f = _day_frame()
    out = pn.shift_nwp(f, [GFS])
    d = f["issue_date"] == pd.Timestamp("2024-03-20")
    np.testing.assert_array_equal(out.loc[d, GFS], 12 * 100.0 + np.arange(24))
    assert out.loc[f["issue_date"] < pd.Timestamp("2024-03-08"), GFS].isna().all()
    # a missing D - 7 falls back to the last earlier day in the frame
    gap = f[f["issue_date"] != pd.Timestamp("2024-03-13")]
    got = pn.shift_nwp(gap, [GFS])
    d = gap["issue_date"] == pd.Timestamp("2024-03-20")
    np.testing.assert_array_equal(got.loc[d, GFS], 11 * 100.0 + np.arange(24))


@pytest.mark.parametrize("lag, leaks", [(7, False), (-7, True)])
def test_poisoning_later_days_does_not_move_the_shifted_column(
    lag: int, leaks: bool
) -> None:
    """Red control: a shift of -7 days (the future) is caught."""
    f = _day_frame()
    day = pd.Timestamp("2024-03-15")
    clean = pn.shift_nwp(f, [GFS], lag=lag)
    poisoned = f.copy()
    poisoned.loc[poisoned["issue_date"] > day - pd.Timedelta(days=7), GFS] = -1.0
    poisoned.loc[poisoned["issue_date"] == day, GFS] = f.loc[
        f["issue_date"] == day, GFS
    ]
    dirty = pn.shift_nwp(poisoned, [GFS], lag=lag)
    rows = f["issue_date"] == day
    same = np.array_equal(clean.loc[rows, GFS], dirty.loc[rows, GFS])
    assert same is not leaks


# --------------------------------------------------------------------------- #
# 1. Poison the future: the month's predictions of every arm do not move
# --------------------------------------------------------------------------- #

MONTH = pd.Timestamp("2024-10-01")


def _poison(frame: pd.DataFrame) -> pd.DataFrame:
    """Labels after the month's cutoff and every column of the later issue months."""
    out = frame.copy()
    rng = np.random.default_rng(99)
    late_y = out["target_time"] > obs_cutoff(MONTH)
    out.loc[late_y, "y"] = rng.uniform(0, 4e4, int(late_y.sum()))
    later = out["issue_date"].dt.to_period("M") > MONTH.to_period("M")
    for col in ("last_obs", GFS, IFS, ICON):
        out.loc[later, col] = rng.uniform(-50, 50, int(later.sum()))
    return out


def _month_preds(frame: pd.DataFrame, feats: list[str], placebo: bool) -> np.ndarray:
    f = (
        pn.placebo_frame(frame, [c for c in feats if c.startswith("nwp_")])
        if placebo
        else frame
    )
    raw = walk_forward(f, feats, NWP_TRAIN_START)
    return raw.loc[
        raw["issue_date"].dt.to_period("M") == MONTH.to_period("M"), pn.Q
    ].to_numpy()


def test_poisoning_the_future_does_not_change_any_arm_or_the_combination() -> None:
    frame = _frame()
    poisoned = _poison(frame)
    arms = {
        "P": (["hour", "last_obs", GFS, IFS, ICON], False),
        "Mg": (["hour", "last_obs", GFS], False),
        "Mi": (["hour", "last_obs", IFS], False),
        "Mc'": (["hour", "last_obs", ICON], True),
    }
    clean = {k: _month_preds(frame, f, p) for k, (f, p) in arms.items()}
    dirty = {k: _month_preds(poisoned, f, p) for k, (f, p) in arms.items()}
    for k in arms:
        np.testing.assert_array_equal(clean[k], dirty[k], err_msg=k)
    np.testing.assert_array_equal(
        pn.combine(list(clean.values()), [0.25] * 4),
        pn.combine(list(dirty.values()), [0.25] * 4),
    )


def test_red_control_a_walk_forward_without_the_cutoff_is_caught() -> None:
    frame = _frame()
    poisoned = _poison(frame)
    feats = ["hour", "last_obs", GFS]

    def leaky(f: pd.DataFrame) -> np.ndarray:
        test = f[f["issue_date"].dt.to_period("M") == MONTH.to_period("M")]
        train = f[(f["issue_date"] >= NWP_TRAIN_START) & f["y"].notna()]  # no cutoff
        return D1QuantileModel(feats).fit(train).predict(test).to_numpy()

    assert not np.array_equal(leaky(frame), leaky(poisoned))


# --------------------------------------------------------------------------- #
# Holm gate
# --------------------------------------------------------------------------- #


def _results(lb975: dict[str, float], lb95: dict[str, float]) -> dict:
    out = {}
    for s in pn.SERIES:
        c = {
            "crps": [0.02, lb975[s], 0.04],
            "crps95": [0.02, lb95[s], 0.04],
            "crps_2026": [0.01, 0, 0],
            "rmse": [0.01, 0, 0],
        }
        out[s] = {
            "cmp": {"C vs P": c, "C vs Cp": {"crps": [0.02, 0.01, 0.03]}},
            "arms": {"C": {"cover": 0.80}},
            "equality": {"ok": True},
        }
    return out


def test_holm_tests_the_second_series_at_95_only_after_one_passes_at_97_5() -> None:
    g = pn.gate(
        _results(
            {"ne_eol": 0.001, "ne_sol": -0.001}, {"ne_eol": 0.002, "ne_sol": 0.001}
        )
    )
    assert g["ne_eol"]["holds"] and g["ne_sol"]["holds"]
    assert g["ne_sol"]["holm_level"] == "95 %"
    g = pn.gate(
        _results(
            {"ne_eol": -0.001, "ne_sol": -0.001}, {"ne_eol": 0.001, "ne_sol": 0.001}
        )
    )
    assert not g["ne_eol"]["holds"] and not g["ne_sol"]["holds"]
