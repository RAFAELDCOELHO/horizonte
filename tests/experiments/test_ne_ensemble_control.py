"""scripts/experiments/ne_ensemble_control.py (H94): the random partition, the bagging
walk-forward (production's own loop), the Holm step-down and the eight-member mean
against hand-computed oracles, the attribution reading, and the poison-the-future test
(synthetic frames; the real run reads the local caches, see
docs/results/ne_ensemble_control.md)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_ensemble_control as ec  # noqa: E402
import operational_d1 as od  # noqa: E402
from ne_per_nwp import NWP, combine  # noqa: E402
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
FEATS = ["hour", "last_obs", GFS, IFS, ICON]
MONTH = pd.Timestamp("2024-10-01")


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


def _month(raw: pd.DataFrame) -> np.ndarray:
    return raw.loc[
        raw["issue_date"].dt.to_period("M") == MONTH.to_period("M"), ec.Q
    ].to_numpy()


def _production_like_feats() -> tuple[list[str], dict[str, list[str]]]:
    sites = ("x", "y", "z")
    names = {
        m: [n for s in sites for n in nwp_feature_names(s, m)] for m in NWP.values()
    }
    interleaved = [c for trio in zip(*names.values(), strict=True) for c in trio]
    return [*BASE_FEATURES, *interleaved], names


# --------------------------------------------------------------------------- #
# 1. Poison the future
# --------------------------------------------------------------------------- #


def test_poisoning_the_future_moves_no_subspace_or_bagged_member_nor_the_mean() -> None:
    frame = _frame()
    poisoned = _poison(frame)
    s1 = ec.subspace_lists(FEATS, ec.SEED_S)[0]
    arms = {"P": (FEATS, None), "S1": (s1, None), "B1": (FEATS, ec.bag_params(1))}
    clean = {k: _month(ec.walk_forward_with(frame, f, p)) for k, (f, p) in arms.items()}
    dirty = {
        k: _month(ec.walk_forward_with(poisoned, f, p)) for k, (f, p) in arms.items()
    }
    for k in arms:
        np.testing.assert_array_equal(clean[k], dirty[k], err_msg=k)
    np.testing.assert_array_equal(
        combine(list(clean.values()), [1 / 3] * 3),
        combine(list(dirty.values()), [1 / 3] * 3),
    )


def test_red_control_a_walk_forward_without_the_cutoff_is_caught() -> None:
    frame = _frame()
    poisoned = _poison(frame)

    def leaky(f: pd.DataFrame) -> np.ndarray:
        test = f[f["issue_date"].dt.to_period("M") == MONTH.to_period("M")]
        train = f[(f["issue_date"] >= NWP_TRAIN_START) & f["y"].notna()]  # no cutoff
        model = D1QuantileModel(FEATS, params=ec.bag_params(1)).fit(train)
        return model.predict(test).to_numpy()

    assert not np.array_equal(leaky(frame), leaky(poisoned))


# --------------------------------------------------------------------------- #
# 2. The bagging loop is production's loop
# --------------------------------------------------------------------------- #


def test_no_params_is_the_production_walk_forward_bit_for_bit() -> None:
    frame = _frame(days=230)
    want = walk_forward(frame, FEATS, NWP_TRAIN_START)
    got = ec.walk_forward_with(frame, FEATS, {})
    pd.testing.assert_frame_equal(got, want)


def test_bagging_changes_the_forecast_reproducibly_per_seed() -> None:
    frame = _frame(days=230)
    p = ec.walk_forward_with(frame, FEATS)[ec.Q].to_numpy()
    b1 = ec.walk_forward_with(frame, FEATS, ec.bag_params(1))[ec.Q].to_numpy()
    b1_again = ec.walk_forward_with(frame, FEATS, ec.bag_params(1))[ec.Q].to_numpy()
    b2 = ec.walk_forward_with(frame, FEATS, ec.bag_params(2))[ec.Q].to_numpy()
    assert not np.array_equal(b1, p)
    np.testing.assert_array_equal(b1, b1_again)
    assert not np.array_equal(b1, b2)
    assert od.D1QuantileModel is D1QuantileModel  # the patch is undone


def test_bag_params_are_the_preregistered_ones() -> None:
    assert ec.bag_params(3) == {
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "random_state": 3,
    }


# --------------------------------------------------------------------------- #
# 3. Random partition
# --------------------------------------------------------------------------- #


def test_the_random_partition_has_three_disjoint_blocks_of_15_covering_the_nwp() -> (
    None
):
    feats, names = _production_like_feats()
    nwp = feats[len(BASE_FEATURES) :]
    lists = ec.subspace_lists(feats, ec.SEED_S)
    assert len(lists) == 3
    blocks = [m[len(BASE_FEATURES) :] for m in lists]
    for m, b in zip(lists, blocks, strict=True):
        assert m[: len(BASE_FEATURES)] == BASE_FEATURES
        assert len(b) == 15
        assert b == [c for c in nwp if c in set(b)]  # P's order
    assert sorted(c for b in blocks for c in b) == sorted(nwp)
    for b in blocks:
        assert all(set(b) != set(v) for v in names.values())
    assert ec.subspace_lists(feats, ec.SEED_S) == lists
    assert ec.subspace_lists(feats, ec.SEED_S2) != lists
    with pytest.raises(ValueError):
        ec.subspace_lists([*feats, "nwp_extra_x"], ec.SEED_S)


def test_the_partition_is_numpy_permutation_of_the_sorted_columns() -> None:
    feats = ["hour", "nwp_c", "nwp_a", "nwp_b"]
    # default_rng(94).permutation(["nwp_a", "nwp_b", "nwp_c"]), one column per block
    perm = list(np.random.default_rng(94).permutation(["nwp_a", "nwp_b", "nwp_c"]))
    assert ec.subspace_lists(feats, 94) == [["hour", c] for c in perm]


# --------------------------------------------------------------------------- #
# 4. Holm oracle
# --------------------------------------------------------------------------- #


def test_holm_rejects_step_by_step_with_hand_computed_bounds() -> None:
    lower = {
        "a": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],  # passes at 0.05/6 (step 0)
        "b": [-0.01, 0.001, 0.01, 0.02, 0.03, 0.04],  # only at 0.05/5 (step 1)
        "c": [-0.03, -0.02, -0.01, 0.001, 0.01, 0.02],  # needs 3 rejected: kept
        "d": [-0.1] * 6,
        "e": [-0.1] * 6,
        "f": [-0.1] * 6,
    }
    assert ec.holm(lower) == {
        "a": 0,
        "b": 1,
        "c": None,
        "d": None,
        "e": None,
        "f": None,
    }


def test_holm_rejects_nothing_when_no_bound_is_positive_at_the_strictest_level() -> (
    None
):
    lower = {k: [-0.001, 1, 1, 1, 1, 1] for k in "abcdef"}
    assert all(v is None for v in ec.holm(lower).values())


def test_holm_two_rejections_at_once_move_two_levels() -> None:
    lower = {
        "a": [0.01] * 6,
        "b": [0.01] * 6,
        "c": [-1, -1, 0.001, 1, 1, 1],  # passes at 0.05/4, after two rejections
        "d": [-1, -1, -1, -1, -1, 1],
        "e": [-1] * 6,
        "f": [-1] * 6,
    }
    got = ec.holm(lower)
    assert got == {"a": 0, "b": 0, "c": 2, "d": None, "e": None, "f": None}


# --------------------------------------------------------------------------- #
# 5. Eight-member mean oracle
# --------------------------------------------------------------------------- #


def test_eight_member_equal_weight_mean_matches_the_hand_computed_value() -> None:
    members = [np.array([[float(k), 2.0 * k, 8.0]]) for k in range(8)]
    # (0+1+..+7)/8 = 3.5, 2 * 3.5 = 7, 8 -> (3.5, 7, 8)
    np.testing.assert_array_equal(combine(members, [1 / 8] * 8), [[3.5, 7.0, 8.0]])


# --------------------------------------------------------------------------- #
# Reproduction check and attribution reading
# --------------------------------------------------------------------------- #


def test_match_reports_a_difference_and_a_missing_row() -> None:
    ref = pd.DataFrame(
        {"issue_date": pd.to_datetime(["2025-01-01"] * 2), "hour": [0, 1]}
        | {q: [1.0, 2.0] for q in ec.Q}
    )
    assert ec.match(ref.copy(), ref)["ok"]
    off = ref.copy()
    off.loc[1, "q0.9"] = 2.5
    got = ec.match(off, ref)
    assert not got["ok"] and got["max_abs"] == 0.5 and got["missing"] == 0
    got = ec.match(ref.iloc[:1], ref)
    assert not got["ok"] and got["missing"] == 1


def _stub(gains: dict[str, tuple[list[float], float]]) -> dict:
    """Per series, comparison -> (lower bounds at the 6 Holm levels, 2026 point)."""
    out = {}
    for s in ec.SERIES:
        cmp = {}
        for label in ("C vs S", "C vs B", "S vs P", "B vs P"):
            lower, y26 = gains.get(f"{s}:{label}", ([-1.0] * 6, -0.01))
            cmp[label] = {
                "holm_lower": lower,
                "crps_2026": [y26, 0, 0],
                "rmse": [0.01, 0, 0],
            }
        out[s] = {
            "cmp": cmp,
            "arms": {"C": {"crps": 10.0}, "S": {"cover": 0.8}, "B": {"cover": 0.8}},
            "equality": {"ok": True},
            "h91": {m: {"ok": True} for m in ("P", "Mg", "Mi", "Mc", "C")},
        }
    return out


C_H91 = {"ne_sol": 10.0, "ne_eol": 10.0}


def test_reading_nwp_conjunto_inconclusivo_and_defect() -> None:
    pos = ([0.01] * 6, 0.02)
    r = _stub({"ne_sol:C vs S": pos, "ne_sol:C vs B": pos})
    assert ec.gate(r, C_H91)["reading"] == "nwp"
    r = _stub({"ne_sol:C vs S": pos, "ne_sol:B vs P": pos})
    g = ec.gate(r, C_H91)
    assert g["reading"] == "conjunto"
    assert g["g94"]["ne_sol:B"]["holds"] and not g["g94"]["ne_sol:S"]["holds"]
    r = _stub({"ne_sol:C vs S": ([0.01] * 6, -0.001), "ne_sol:C vs B": pos})
    assert ec.gate(r, C_H91)["reading"] == "inconclusivo"  # item 6 fails
    r = _stub({"ne_sol:C vs S": pos, "ne_sol:C vs B": pos})
    r["ne_sol"]["h91"]["C"]["ok"] = False
    assert ec.gate(r, C_H91)["reading"] == "defeito"
    r = _stub({"ne_sol:C vs S": pos, "ne_sol:C vs B": pos})
    assert ec.gate(r, {"ne_sol": 10.1, "ne_eol": 10.0})["reading"] == "defeito"
