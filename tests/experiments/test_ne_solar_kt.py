"""scripts/experiments/ne_solar_kt.py (H95): the clear-sky-index target transform
against hand-computed values (there and back), the placebo day, why the monotone
constraint cannot run (LightGBM refuses it in the quantile objective), the Holm
step-down in CI form and the poison-the-future test of every arm's walk-forward
(synthetic frames; the real run reads the local caches, docs/results/ne_solar_kt.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_solar_kt as kt  # noqa: E402
from operational_d1 import NWP_TRAIN_START, walk_forward  # noqa: E402

from data.merge import TECH_SITES  # noqa: E402
from data.operational import obs_cutoff  # noqa: E402
from models import d1  # noqa: E402
from models.d1 import D1QuantileModel  # noqa: E402

TZ = "America/Fortaleza"
SW = [
    "nwp_shortwave_radiation_a",
    "nwp_ifs_shortwave_radiation_a",
    "nwp_icon_shortwave_radiation_next_a",
]
OTHER = ["nwp_temperature_2m_a", "nwp_ifs_wind_speed_100m_a", "nwp_cloud_cover_a"]
FEATS = ["hour", "clearsky_ghi", "last_obs", *SW, *OTHER]
MONTH = pd.Timestamp("2024-10-01")


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 25)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _frame(days: int = 260, start: str = "2024-03-01", seed: int = 3) -> pd.DataFrame:
    """A clear-sky bell times a random clear-sky index, three noisy NWP views of it."""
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
    cs = np.clip(1000 * np.sin(np.pi * (rows["hour"] - 6) / 12), 0, None)
    rows["clearsky_ghi"] = cs
    index = rng.uniform(0.2, 1.0, len(rows))
    for col in SW:
        rows[col] = np.clip(cs * index * (1 + rng.normal(0, 0.1, len(rows))), 0, None)
    for col in OTHER:
        rows[col] = rng.uniform(0, 30, len(rows))
    rows["scale"] = 1000.0
    rows["last_obs"] = 500.0 + rng.normal(0, 20, len(rows))
    rows["y"] = np.clip(cs * index + rng.normal(0, 10, len(rows)), 0, None)
    return rows


# --------------------------------------------------------------------------- #
# 2. Oracle of the target transform (hand-computed literals, there and back)
# --------------------------------------------------------------------------- #


def test_the_factor_floors_at_g0_and_divides_by_1000() -> None:
    got = kt.kt_factor([0.0, 30.0, 50.0, 800.0, 1000.0])
    np.testing.assert_array_equal(got, [0.05, 0.05, 0.05, 0.8, 1.0])
    assert kt.G0 == 50.0


def test_the_target_and_the_way_back_match_the_hand_computed_values() -> None:
    c = np.array([0.05, 0.05, 0.05, 0.8, 1.0])
    y = np.array([0.0, 3.0, 10.0, 400.0, 900.0])
    scale = 1000.0
    # y / (scale * c): 0, 3 / 50, 10 / 50, 400 / 800, 900 / 1000
    np.testing.assert_allclose(
        kt.to_target(y, c) / scale, [0.0, 0.06, 0.2, 0.5, 0.9], rtol=1e-12
    )
    back = kt.from_target(np.repeat(kt.to_target(y, c)[:, None], 3, axis=1), c)
    np.testing.assert_allclose(back, np.repeat(y[:, None], 3, axis=1), rtol=1e-12)


def test_the_round_trip_is_bit_exact_with_power_of_two_factors() -> None:
    c = kt.kt_factor([250.0, 500.0, 1000.0])  # 0.25, 0.5, 1.0
    y = np.array([3.0, 7.0, 11.0])
    np.testing.assert_array_equal(kt.to_target(y, c), [12.0, 14.0, 11.0])
    np.testing.assert_array_equal(
        kt.from_target(kt.to_target(y, c)[:, None], c)[:, 0], y
    )


def _pure_clear_sky() -> tuple[pd.DataFrame, np.ndarray]:
    frame = _frame()
    c = kt.kt_factor(frame["clearsky_ghi"])
    frame["y"] = 0.7 * frame["scale"] * c  # the clear-sky index is 0.7 everywhere
    return frame, c


def test_k_returns_y_in_a_world_where_the_clear_sky_index_is_constant() -> None:
    frame, c = _pure_clear_sky()
    raw = kt.walk_forward_arm(frame, FEATS, factor=c)
    # LightGBM keeps labels in float32: 0.7 -> 0.69999999
    np.testing.assert_allclose(
        raw[kt.Q].to_numpy(), np.repeat(raw[["y"]], 3, 1), rtol=1e-6
    )


def test_red_control_without_the_multiplication_back_k_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, c = _pure_clear_sky()
    monkeypatch.setattr(kt, "from_target", lambda q, factor: np.asarray(q, float))
    raw = kt.walk_forward_arm(frame, FEATS, factor=c)
    assert not np.allclose(raw["q0.5"], raw["y"], rtol=1e-3)


def test_without_factor_and_params_the_arm_is_production_bit_for_bit() -> None:
    frame = _frame()
    ours = kt.walk_forward_arm(frame, FEATS)
    prod = walk_forward(frame, FEATS, NWP_TRAIN_START)
    pd.testing.assert_frame_equal(ours, prod)


# --------------------------------------------------------------------------- #
# 3. The placebo day
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "day, n, dest", [(1, 31, 16), (20, 31, 4), (15, 28, 1), (16, 30, 1)]
)
def test_the_placebo_day_is_half_a_month_away_inside_the_month(
    day: int, n: int, dest: int
) -> None:
    assert kt.placebo_day(day, n) == dest


def test_the_placebo_time_keeps_the_month_and_the_hour() -> None:
    tt = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", tz=TZ)
    got = kt.placebo_times(tt)
    assert (got.month == tt.month).all() and (got.hour == tt.hour).all()
    assert (got.day != tt.day).all()
    assert got[tt == pd.Timestamp("2025-01-01 07:00", tz=TZ)][0] == pd.Timestamp(
        "2025-01-16 07:00", tz=TZ
    )
    assert got[tt == pd.Timestamp("2025-02-15 10:00", tz=TZ)][0] == pd.Timestamp(
        "2025-02-01 10:00", tz=TZ
    )
    expected = [kt.placebo_day(t.day, t.days_in_month) for t in tt[::97]]
    assert list(got[::97].day) == expected


def test_the_placebo_factor_uses_the_production_clear_sky_and_differs_from_k() -> None:
    from data.operational import clearsky_ghi

    tt = pd.Series(pd.date_range("2025-03-01", "2025-03-31 23:00", freq="h", tz=TZ))
    sites = TECH_SITES["sol"]
    own = kt.kt_factor(clearsky_ghi(list(sites), pd.DatetimeIndex(tt)).to_numpy())
    plc = kt.placebo_factor(tt, sites)
    assert not np.allclose(own, plc)
    deep = tt.dt.hour.isin([0, 1, 2, 3, 21, 22, 23]).to_numpy()  # both on the floor
    assert (own[deep] == 0.05).all() and (plc[deep] == 0.05).all()
    np.testing.assert_allclose(  # the placebo of a row is the own factor of its day d'
        plc,
        kt.kt_factor(clearsky_ghi(list(sites), kt.placebo_times(tt)).to_numpy()),
    )


# --------------------------------------------------------------------------- #
# 4. The constraint (deviation: LightGBM refuses it in the quantile objective)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["basic", "intermediate", "advanced"])
def test_lightgbm_refuses_monotone_constraints_in_the_quantile_objective(
    method: str,
) -> None:
    """Why Mo, KMo, Mop and KpMop are not run (docs/results/ne_solar_kt.md, "Desvio do
    pré-registro"). If a LightGBM release accepts it, this goes red: Mo is testable."""
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    x = rng.uniform(size=(200, 2))
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.5,
        n_estimators=5,
        monotone_constraints=[1, 0],
        monotone_constraints_method=method,
        verbose=-1,
    )
    with pytest.raises(lgb.basic.LightGBMError, match="monotone_constraints"):
        model.fit(x, x[:, 0])


# --------------------------------------------------------------------------- #
# 5. Holm in CI form
# --------------------------------------------------------------------------- #


def test_holm_tests_the_rest_at_a_looser_level_only_after_one_passes() -> None:
    lower = {
        "K": {3: 0.01, 2: 0.01, 1: 0.01},
        "Mo": {3: -0.01, 2: 0.001, 1: 0.002},
        "KMo": {3: -0.1, 2: -0.1, 1: 0.003},
    }
    assert kt.holm(lower) == {"K": 3, "Mo": 2, "KMo": 1}
    lower["K"] = {3: -0.001, 2: 0.01, 1: 0.01}  # nobody passes at 98.33 %
    assert kt.holm(lower) == {"K": None, "Mo": None, "KMo": None}
    lower["K"][3] = 0.001
    lower["Mo"][2] = -0.001  # K passes; Mo only at 95 %, which needs two passes
    assert kt.holm(lower) == {"K": 3, "Mo": None, "KMo": None}


def test_k_alone_is_tested_at_98_33_and_the_gate_needs_every_item() -> None:
    def cmp(lb3: float, lb1: float = 0.001) -> dict:
        return {
            "crps_3": [0.02, lb3, 0.04],
            "crps_2": [0.02, lb1, 0.04],
            "crps_1": [0.02, lb1, 0.04],
            "crps95_2026": [0.01, 0.001, 0.02],
            "rmse": [0.01, 0, 0],
            "rmse_2026": [0.01, 0.001, 0.02],
        }

    def results(k_vs_p: dict, cover: float = 0.80, pit: float = 0.018) -> dict:
        return {
            "cmp": {"K vs P": k_vs_p, "K vs Kp": cmp(0.001)},
            "arms": {
                "P": {"cover": 0.80, "pit_dev": 0.008},
                "K": {"cover": cover, "pit_dev": pit},
            },
            "equality": {"ok": True},
        }

    g = kt.gate(results(cmp(0.001)))
    assert g["K"]["holds"] and g["K"]["family"] and g["K"]["holm_level"] == "98,33 %"
    # passing only at 95 % is not enough: Mo and KMo (m = 3) never pass
    assert not kt.gate(results(cmp(-0.001, 0.01)))["K"]["items"]["1_crps"]
    assert not kt.gate(results(cmp(0.001), cover=0.77))["K"]["holds"]
    assert not kt.gate(results(cmp(0.001), pit=0.0181))["K"]["items"]["6_pit"]
    r = results(cmp(0.001))
    r["cmp"]["K vs Kp"] = cmp(-0.001)
    assert not kt.gate(r)["K"]["items"]["2_placebo"]


# --------------------------------------------------------------------------- #
# 1. Poison the future: the month's predictions of every arm do not move
# --------------------------------------------------------------------------- #


def _poison(frame: pd.DataFrame) -> pd.DataFrame:
    """Labels after the month's cutoff and every column of the later issue months."""
    out = frame.copy()
    rng = np.random.default_rng(99)
    late_y = out["target_time"] > obs_cutoff(MONTH)
    out.loc[late_y, "y"] = rng.uniform(0, 2e3, int(late_y.sum()))
    later = out["issue_date"].dt.to_period("M") > MONTH.to_period("M")
    for col in ("last_obs", "clearsky_ghi", *SW, *OTHER):
        out.loc[later, col] = rng.uniform(0, 900, int(later.sum()))
    return out


def _month_preds(frame: pd.DataFrame, arm: str) -> np.ndarray:
    fk = kt.RECIPE[arm]
    factor = {
        None: None,
        "kt": kt.kt_factor(frame["clearsky_ghi"]),
        "kp": kt.placebo_factor(frame["target_time"], TECH_SITES["sol"]),
    }[fk]
    raw = kt.walk_forward_arm(frame, FEATS, factor=factor)
    return raw.loc[
        raw["issue_date"].dt.to_period("M") == MONTH.to_period("M"), kt.Q
    ].to_numpy()


@pytest.mark.parametrize("arm", ["P", "K", "Kp"])
def test_poisoning_the_future_does_not_change_the_month_of_any_arm(arm: str) -> None:
    frame = _frame()
    np.testing.assert_array_equal(
        _month_preds(frame, arm), _month_preds(_poison(frame), arm)
    )


def test_red_control_a_walk_forward_without_the_cutoff_is_caught() -> None:
    frame = _frame()
    poisoned = _poison(frame)

    def leaky(f: pd.DataFrame) -> np.ndarray:
        c = kt.kt_factor(f["clearsky_ghi"])
        work = f.assign(y=kt.to_target(f["y"], c))
        test = work[work["issue_date"].dt.to_period("M") == MONTH.to_period("M")]
        train = work[(work["issue_date"] >= NWP_TRAIN_START) & work["y"].notna()]
        return D1QuantileModel(FEATS).fit(train).predict(test).to_numpy()

    assert not np.array_equal(leaky(frame), leaky(poisoned))
