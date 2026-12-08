"""scripts/experiments/ne_regularization.py (H98): the grid, the 2024 selection (reads
only 2024 issue days), the shifted walk-forward (production's own loop), the placebo
draw, Holm with m = 4 and the four-seed mean against hand-computed oracles, the gate,
and the poison-the-future test (synthetic frames; the real run reads the local caches,
see docs/results/ne_regularization.md)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_regularization as nr  # noqa: E402
import operational_d1 as od  # noqa: E402
from ne_per_nwp import combine  # noqa: E402
from operational_d1 import NWP_TRAIN_START, fit_month_model, walk_forward  # noqa: E402

from data.operational import obs_cutoff  # noqa: E402
from models import d1  # noqa: E402
from models.d1 import D1QuantileModel  # noqa: E402

TZ = "America/Fortaleza"
GFS, IFS, ICON = (
    "nwp_wind_speed_100m_a",
    "nwp_ifs_wind_speed_100m_a",
    "nwp_icon_wind_speed_100m_a",
)
FEATS = ["hour", "last_obs", GFS, IFS, ICON]
COLS = ("last_obs", GFS, IFS, ICON)
MONTH = pd.Timestamp("2024-10-01")
REG = (0.6, 0.5, 40)  # a regularized grid point
SMALL_GRID = [nr.PROD, REG, (0.8, 1.0, 20)]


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


def _poison_month(frame: pd.DataFrame) -> pd.DataFrame:
    """Labels after MONTH's cutoff and every column of the later issue months."""
    out = frame.copy()
    rng = np.random.default_rng(99)
    late_y = out["target_time"] > obs_cutoff(MONTH)
    out.loc[late_y, "y"] = rng.uniform(0, 4e4, int(late_y.sum()))
    later = out["issue_date"].dt.to_period("M") > MONTH.to_period("M")
    for col in COLS:
        out.loc[later, col] = rng.uniform(-50, 50, int(later.sum()))
    return out


def _month(raw: pd.DataFrame, month: pd.Timestamp = MONTH) -> np.ndarray:
    return raw.loc[
        raw["issue_date"].dt.to_period("M") == month.to_period("M"), nr.Q
    ].to_numpy()


def _capacity(frame: pd.DataFrame) -> pd.Series:
    days = pd.DatetimeIndex(frame["issue_date"].unique())
    return pd.Series(30000.0, index=days)


# --------------------------------------------------------------------------- #
# 1. Poison the future (test walk-forward)
# --------------------------------------------------------------------------- #


def test_poisoning_the_future_moves_no_regularized_member() -> None:
    frame = _frame()
    poisoned = _poison_month(frame)
    for combo in (nr.PROD, REG):
        p = nr.overrides(combo)
        clean = _month(nr.ec.walk_forward_with(frame, FEATS, p))
        dirty = _month(nr.ec.walk_forward_with(poisoned, FEATS, p))
        np.testing.assert_array_equal(clean, dirty, err_msg=str(combo))


def test_red_control_a_walk_forward_without_the_cutoff_is_caught() -> None:
    frame = _frame()
    poisoned = _poison_month(frame)

    def leaky(f: pd.DataFrame) -> np.ndarray:
        test = f[f["issue_date"].dt.to_period("M") == MONTH.to_period("M")]
        train = f[(f["issue_date"] >= NWP_TRAIN_START) & f["y"].notna()]  # no cutoff
        model = D1QuantileModel(FEATS, params=nr.overrides(REG)).fit(train)
        return model.predict(test).to_numpy()

    assert not np.array_equal(leaky(frame), leaky(poisoned))


# --------------------------------------------------------------------------- #
# 2. The selection reads only 2024 issue days
# --------------------------------------------------------------------------- #


def _late_poison(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    rng = np.random.default_rng(7)
    late = out["issue_date"] >= pd.Timestamp("2024-12-31")
    for col in ("y", *COLS):
        out.loc[late, col] = rng.uniform(-5e4, 5e4, int(late.sum()))
    return out


def test_the_choice_reads_only_2024_issue_days() -> None:
    big = _frame(days=360)  # to 2025-02-23
    clean = big[big["issue_date"] <= pd.Timestamp("2025-01-20")]
    dirty = _late_poison(big)  # more rows, and every row from 2024-12-31 poisoned
    cap = _capacity(big)
    a = nr.validation(clean, FEATS, cap, "eol", SMALL_GRID)
    b = nr.validation(dirty, FEATS, cap, "eol", SMALL_GRID)
    assert a["crps"] == b["crps"] and a["best"] == b["best"]
    assert (a["first_day"], a["last_day"]) == ("2024-06-01", "2024-12-30")
    assert a["n_days"] == 213
    assert a["best"] == int(np.argmin(a["crps"]))
    assert len(set(a["crps"])) == len(SMALL_GRID)  # the grid points differ


def test_red_control_a_choice_that_scores_2025_is_caught() -> None:
    big = _frame(days=360)
    clean = big[big["issue_date"] <= pd.Timestamp("2025-01-20")]
    dirty = _late_poison(big)
    cap = _capacity(big)
    end = pd.Timestamp("2025-01-20")
    a = nr.validation(clean, FEATS, cap, "eol", SMALL_GRID[:2], end=end)
    b = nr.validation(dirty, FEATS, cap, "eol", SMALL_GRID[:2], end=end)
    assert a["crps"] != b["crps"]


# --------------------------------------------------------------------------- #
# 3. The shifted walk-forward is production's loop
# --------------------------------------------------------------------------- #


def test_walk_from_production_start_is_the_production_walk_forward() -> None:
    frame = _frame(days=230)
    want = walk_forward(frame, FEATS, NWP_TRAIN_START)
    got = nr.walk_from(frame, FEATS, {}, od.WARMUP_START)
    pd.testing.assert_frame_equal(got, want)
    assert od.WARMUP_START == pd.Timestamp("2024-10-01")  # the patch is undone


def test_walk_from_2024_04_fits_every_month_from_april_with_production_code() -> None:
    frame = _frame(days=230)
    got = nr.walk_from(frame, FEATS, {}, nr.VAL_FIT_START)
    months = got["issue_date"].dt.to_period("M").unique()
    assert str(months.min()) == "2024-04" and len(months) == 7  # 2024-04..2024-10
    april = pd.Timestamp("2024-04-01")
    test = frame[frame["issue_date"].dt.to_period("M") == april.to_period("M")]
    model = fit_month_model(frame, FEATS, NWP_TRAIN_START, april)
    np.testing.assert_array_equal(
        _month(got, april), model.predict(test)[nr.Q].to_numpy()
    )


def test_a_regularized_point_changes_the_forecast_reproducibly() -> None:
    frame = _frame(days=230)
    p = nr.walk_from(frame, FEATS, {}, nr.VAL_FIT_START)[nr.Q].to_numpy()
    r = nr.walk_from(frame, FEATS, nr.overrides(REG), nr.VAL_FIT_START)
    again = nr.walk_from(frame, FEATS, nr.overrides(REG), nr.VAL_FIT_START)
    assert not np.array_equal(r[nr.Q].to_numpy(), p)
    pd.testing.assert_frame_equal(r, again)
    assert od.D1QuantileModel is D1QuantileModel


# --------------------------------------------------------------------------- #
# 4. The grid
# --------------------------------------------------------------------------- #


def test_the_grid_is_the_preregistered_one() -> None:
    assert len(nr.GRID) == 18 and len(set(nr.GRID)) == 18
    assert nr.GRID[0] == nr.PROD == (1.0, 1.0, 20)
    assert nr.GRID[1] == (1.0, 1.0, 40) and nr.GRID[-1] == (0.6, 0.5, 40)
    assert nr.GRID.index(nr.H94_POINT) == 10
    assert nr.overrides(nr.PROD) == {}
    assert nr.overrides((0.8, 0.5, 20)) == {
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
    }
    assert nr.overrides((1.0, 0.7, 40)) == {
        "colsample_bytree": 0.7,
        "min_child_samples": 40,
    }
    allowed = {"subsample", "subsample_freq", "colsample_bytree", "min_child_samples"}
    for combo in nr.GRID:
        o = nr.overrides(combo)
        assert set(o) <= allowed
        assert ("subsample_freq" in o) == (combo[0] < 1)
        assert o.get("subsample_freq", 1) == 1


# --------------------------------------------------------------------------- #
# 5. The placebo draw
# --------------------------------------------------------------------------- #


def test_the_placebo_draw_matches_the_hand_oracle() -> None:
    # default_rng(98).integers(16) = integers(17) = 5, the 6th candidate of the list
    assert nr.placebo(18, 5) == 7  # [1, 2, 3, 4, 6, 7, ...][5]
    assert nr.placebo(18, 0) == 6  # [1, 2, ..., 17][5]
    assert nr.placebo(18, 10) == 6  # [1, ..., 9, 11, ...][5]
    for best in range(18):
        for seed in range(30):
            assert nr.placebo(18, best, seed) not in (0, best)
    assert nr.placebo(18, 5) == nr.placebo(18, 5)


# --------------------------------------------------------------------------- #
# 6. Holm (m = 4) and the four-seed mean
# --------------------------------------------------------------------------- #


def test_holm_with_four_hypotheses_and_hand_computed_bounds() -> None:
    lower = {
        "F1": [0.01, 0.02, 0.03, 0.04],  # passes at 0.05/4 (step 0)
        "F2": [-0.01, 0.001, 0.01, 0.02],  # only at 0.05/3 (step 1)
        "F3": [-0.03, -0.02, -0.01, 0.01],  # needs 3 rejections: kept
        "F4": [-0.1] * 4,
    }
    assert nr.ec.holm(lower) == {"F1": 0, "F2": 1, "F3": None, "F4": None}


def test_the_holm_levels_are_those_of_m_4() -> None:
    assert nr.HOLM_ALPHAS == pytest.approx((0.0125, 0.05 / 3, 0.025, 0.05))
    assert [f[0] for f in nr.FAMILY] == ["F1", "F2", "F3", "F4"]


def test_four_seed_equal_weight_mean_matches_the_hand_computed_value() -> None:
    members = [np.array([[float(k), 10.0 * k, 100.0]]) for k in (1, 2, 3, 6)]
    # (1+2+3+6)/4 = 3, 10 * 3 = 30, 100 -> (3, 30, 100)
    np.testing.assert_array_equal(combine(members, [0.25] * 4), [[3.0, 30.0, 100.0]])


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #


def _stub(
    vs_p: dict[str, tuple[list[float], float]],
    vs_rp: dict[str, tuple[list[float], float]],
    pick: int = 10,
) -> dict:
    out = {}
    for s in nr.SERIES:
        lower_p, y26 = vs_p.get(s, ([-1.0] * 4, -0.01))
        lower_rp, point_rp = vs_rp.get(s, ([-1.0] * 4, 0.001))
        out[s] = {
            "cmp": {
                "R vs P": {
                    "holm_lower": lower_p,
                    "crps_2026": [y26, 0, 0],
                    "rmse": [0.01, 0, 0],
                },
                "R vs Rp": {"holm_lower": lower_rp, "crps95": [point_rp, 0, 0]},
            },
            "arms": {"R": {"cover": 0.8}},
            "equality": {"ok": True},
            "pick": {"R": pick},
        }
    return out


def test_gate_items_and_the_reading() -> None:
    pos = ([0.01] * 4, 0.02)
    g = nr.gate(_stub({"ne_eol": pos}, {}))
    assert g["g98"]["ne_eol"]["holds"] and not g["g98"]["ne_sol"]["holds"]
    assert g["reading"] == {"ne_eol": "sorteio", "ne_sol": "sorteio"}
    g = nr.gate(_stub({"ne_eol": pos}, {"ne_eol": ([0.01] * 4, 0.01)}))
    assert g["reading"]["ne_eol"] == "informa"
    g = nr.gate(_stub({"ne_eol": pos}, {"ne_eol": ([-1.0] * 4, -0.001)}))
    assert not g["g98"]["ne_eol"]["items"]["5_placebo"]  # R worse than the draw
    g = nr.gate(_stub({"ne_eol": ([0.01] * 4, -0.001)}, {}))
    assert not g["g98"]["ne_eol"]["items"]["2_2026"]  # item 6
    g = nr.gate(_stub({"ne_eol": pos}, {}, pick=0))
    assert not g["g98"]["ne_eol"]["items"]["1_crps"]  # 2024 picked production
    r = _stub({"ne_eol": pos}, {})
    r["ne_eol"]["arms"]["R"]["cover"] = 0.77
    assert not nr.gate(r)["g98"]["ne_eol"]["holds"]
