"""H75a (docs/results/plants_obs_wind.md): the leakage and equality tests the
pre-registration demands before any number (section "Vazamento", items 1-5).

1. point-in-time: the five features of D read only half hours <= D-1 23:30 and the NWP
   of the frame issued on D-2; a half hour of D in the file is ignored;
2. poisoning the future, zero tolerance: every file field after D-1 23:30 of the first
   day of a month, every NWP issued after D and every realised value after the
   production cut leave the features and V's quantiles of every issue day <= D
   identical; poisoning from D-2 changes them (the test is not empty);
3. permanent red control: a version that reads the half hours of D is caught by 2;
4. invalid wind flag: any value under a flagged row changes nothing; a window under
   the minimum of valid half hours is NaN, never a value;
5. P bit for bit: the study's walk-forward with the production feature list is
   ``plants_d1.plant_walk_forward`` (the code that wrote the production caches).

Synthetic world only; the real run reads the local caches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.plants import Plant
from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import plants_obs_wind as ex  # noqa: E402

PID = "p1"
CAP = 50.0
PLANT = Plant(
    id=PID, name=PID, tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=CAP, ons_names=["P1"],
)  # fmt: skip
WS = [f"nwp_wind_speed_100m_{PID}", f"nwp_ifs_wind_speed_100m_{PID}"]
WS.append(f"nwp_icon_wind_speed_100m_{PID}")
FEATS = ["hour", *WS]
LIGHT = {
    "params": {"num_leaves": 4, "n_estimators": 30, "learning_rate": 0.1},
    "early_stopping": {"days": 14, "rounds": 5, "max": 30},
    "bias": {"mode": "hour", "k": 14, "beta": 0.5},
}
D = pd.Timestamp("2024-12-01")  # first day of a month of the walk-forward


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)


def _units(start="2024-02-01", end="2025-01-05", seed=0) -> pd.DataFrame:
    """Two units' raw half-hourly rows (the columns ``unit_rows`` returns)."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, end, freq="30min", inclusive="left")
    parts = []
    for unit in ("U1", "U2"):
        n = len(ts)
        parts.append(
            pd.DataFrame(
                {
                    "ts": ts,
                    "unit": unit,
                    "ws": rng.uniform(3, 12, n),
                    "flag": np.where(rng.random(n) < 0.05, 1, 0),
                    "est": rng.uniform(5, 20, n),
                    "ver": rng.uniform(4, 20, n),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _frame(seed=1) -> pd.DataFrame:
    """A production-like D+1 frame (issue days 2024-03-01..2024-12-31)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-03-01", "2024-12-31")
    issue = np.repeat(days.to_numpy(), 24)
    hour = np.tile(np.arange(24), len(days))
    target = (
        pd.DatetimeIndex(issue) + pd.Timedelta(days=1) + pd.to_timedelta(hour, "h")
    ).tz_localize(FORTALEZA_TZ)
    frame = pd.DataFrame(
        {"issue_date": issue, "hour": hour, "target_time": target, "scale": CAP}
    )
    for c in WS:
        frame[c] = rng.uniform(3, 12, len(frame))
    frame["y"] = np.clip(
        3 * frame[WS].mean(axis=1) + rng.normal(0, 4, len(frame)), 0, CAP
    )
    return frame


def _hh(units: pd.DataFrame) -> pd.DataFrame:
    return ex.halfhourly(units, CAP)


def _features(units, frame):
    return ex.obs_features(_hh(units), frame, PID, CAP)


def _v(units, frame, kind="V"):
    return ex.arm(frame, FEATS, _hh(units), PLANT, kind)


# --------------------------------------------------------------------------- #
# 1. point-in-time
# --------------------------------------------------------------------------- #


def test_features_read_only_d_minus_1_and_the_d_minus_2_frame():
    units, frame = _units(), _frame()
    feat, prov = _features(units, frame)
    day = pd.Timestamp("2024-06-10")
    assert prov.loc[day, "obs_last"] <= pd.Timestamp(
        "2024-06-09 23:30", tz=FORTALEZA_TZ
    )
    assert prov.loc[day, "obs_first"] >= pd.Timestamp(
        "2024-06-09 00:00", tz=FORTALEZA_TZ
    )
    assert prov.loc[day, "nwp_issue"] == pd.Timestamp("2024-06-08")
    ex.assert_obs_point_in_time(prov)  # passes
    # a half hour of D (or later) in the file is ignored
    late = units.copy()
    of_d = late["ts"] >= day
    late.loc[of_d, ["ws", "est", "ver"]] = 7.0
    got, _ = _features(late, frame)
    pd.testing.assert_series_equal(got.loc[day], feat.loc[day])
    # the frame rows of D-1 and D (other NWP runs) are not read for D
    other = frame.copy()
    other.loc[other["issue_date"] >= day - pd.Timedelta(days=1), WS] = 99.0
    got, _ = _features(units, other)
    pd.testing.assert_series_equal(got.loc[day], feat.loc[day])


def test_provenance_past_the_cut_raises():
    feat, prov = _features(_units(), _frame())
    bad = prov.copy()
    bad.iloc[50, bad.columns.get_loc("obs_last")] += pd.Timedelta(minutes=30)
    with pytest.raises(LeakageError):
        ex.assert_obs_point_in_time(bad)
    bad = prov.copy()
    bad.iloc[50, bad.columns.get_loc("nwp_issue")] += pd.Timedelta(days=1)
    with pytest.raises(LeakageError):
        ex.assert_obs_point_in_time(bad)


def test_feature_values():
    """Hand-checked values on a tiny day: W, E and R as the registration defines."""
    day = pd.Timestamp("2024-06-09")  # D-1 of issue day 2024-06-10
    ts = pd.date_range(day, periods=48, freq="30min")
    units = pd.DataFrame(
        {"ts": ts, "unit": "U1", "ws": np.r_[np.full(36, 4.0), np.full(12, 10.0)],
         "flag": 0, "est": 6.0, "ver": 4.0}
    )  # fmt: skip
    frame = _frame()
    frame.loc[frame["issue_date"] == pd.Timestamp("2024-06-08"), WS] = 11.0
    feat, _ = _features(units, frame)
    row = feat.loc[pd.Timestamp("2024-06-10")]
    assert row["obs_ws_6h"] == pytest.approx(10.0)
    assert row["obs_ws_24h"] == pytest.approx((36 * 4 + 12 * 10) / 48)
    assert row["nwp_err_6h"] == pytest.approx(1.0)
    assert row["nwp_err_24h"] == pytest.approx((18 * 7 + 6 * 1) / 24)
    assert row["est_ver_24h"] == pytest.approx(1.5)
    # E is absent without the D-2 frame
    feat, _ = _features(units, frame[frame["issue_date"] != pd.Timestamp("2024-06-08")])
    assert (
        feat.loc[pd.Timestamp("2024-06-10"), ["nwp_err_6h", "nwp_err_24h"]].isna().all()
    )
    # R is absent under 1 % of capacity x 24 h verified
    tiny = units.assign(ver=0.01)
    feat, _ = _features(tiny, frame)
    assert np.isnan(feat.loc[pd.Timestamp("2024-06-10"), "est_ver_24h"])


def test_half_hour_above_capacity_is_dropped():
    day = pd.Timestamp("2024-06-09")
    ts = pd.date_range(day, periods=48, freq="30min")
    units = pd.DataFrame(
        {"ts": ts, "unit": "U1", "ws": 5.0, "flag": 0, "est": 6.0, "ver": 4.0}
    )
    units.loc[0, ["ws", "ver"]] = [30.0, 1.06 * CAP]
    hh = _hh(units)
    assert pd.Timestamp(day, tz=FORTALEZA_TZ) not in hh.index


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future (zero tolerance) and the permanent red control
# --------------------------------------------------------------------------- #


def _poison(units, frame, start: pd.Timestamp):
    """Every file field from ``start`` on; every NWP issued after ``start``'s day and
    every realised value after the production cut of that day."""
    units, frame = units.copy(), frame.copy()
    late = units["ts"] >= start
    units.loc[late, ["ws", "est", "ver"]] = 1e6
    units.loc[late, "flag"] = 1 - units.loc[late, "flag"]
    day = start.normalize()
    frame.loc[frame["issue_date"] > day, WS] = 1e3
    frame.loc[frame["target_time"] > plants_d1.obs_cutoff(day), "y"] = CAP
    return units, frame


def _same_through(a: pd.DataFrame, b: pd.DataFrame, day: pd.Timestamp) -> bool:
    ka, kb = a[a["issue_date"] <= day], b[b["issue_date"] <= day]
    cols = ["q0.1", "q0.5", "q0.9", "conf_lo", "conf_hi", *ex.OBS_COLS]
    cols = [c for c in cols if c in a]
    same = ka.index.equals(kb.index) and all(
        np.array_equal(ka[c].to_numpy(float), kb[c].to_numpy(float), equal_nan=True)
        for c in cols
    )
    ga = a.attrs["dense"][(a["issue_date"] <= day).to_numpy()]
    gb = b.attrs["dense"][(b["issue_date"] <= day).to_numpy()]
    return same and np.array_equal(ga, gb, equal_nan=True)


def _poison_check(builder=None) -> tuple[bool, bool]:
    """(identical after poisoning from D, changed after poisoning from D-2)."""
    units, frame = _units(), _frame()
    run = builder or _v
    base = run(units, frame)
    pu, pf = _poison(units, frame, D)
    after_d = _same_through(base, run(pu, pf), D)
    pu, pf = _poison(units, frame, D - pd.Timedelta(days=2))
    after_d2 = _same_through(base, run(pu, pf), D)
    return after_d, after_d2


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, same_early = _poison_check()
    assert same  # zero tolerance through D
    assert not same_early  # the test is not empty


def test_red_control_reading_the_half_hours_of_d_is_caught(monkeypatch):
    real = ex.obs_features

    def leaky(hh, *args, **kwargs):  # D's half hours dressed as D-1's
        return real(hh.set_axis(hh.index - pd.Timedelta(days=1)), *args, **kwargs)

    monkeypatch.setattr(ex, "obs_features", leaky)
    same, _ = _poison_check()
    assert not same


def test_vw_obeys_the_cut_too():
    """Vp is left out on purpose: it shuffles whole days within the calendar month by
    design (registered), so a day may carry a later day's columns; it is a placebo,
    never issued."""
    same, _ = _poison_check(lambda u, f: _v(u, f, "Vw"))
    assert same


# --------------------------------------------------------------------------- #
# 4. invalid wind flag
# --------------------------------------------------------------------------- #


def test_flagged_wind_never_changes_a_feature():
    units, frame = _units(), _frame()
    base, _ = _features(units, frame)
    for value in (1e6, -5.0, np.nan, 0.0):
        other = units.copy()
        other.loc[other["flag"] != 0, "ws"] = value
        got, _ = _features(other, frame)
        pd.testing.assert_frame_equal(got, base)


@pytest.mark.parametrize("flag", [1, -1, True, 2])
def test_any_true_flag_is_invalid(flag):
    day = pd.Timestamp("2024-06-09")
    ts = pd.date_range(day, periods=48, freq="30min")
    units = pd.DataFrame(
        {"ts": ts, "unit": "U1", "ws": 5.0, "flag": 0, "est": 6.0, "ver": 4.0}
    ).astype({"flag": object})
    units.loc[:9, ["ws", "flag"]] = [1e6, flag]
    assert _hh(units)["ws"].max() == 5.0


def test_window_under_the_minimum_is_nan():
    day = pd.Timestamp("2024-06-09")
    ts = pd.date_range(day, periods=48, freq="30min")
    units = pd.DataFrame(
        {"ts": ts, "unit": "U1", "ws": 5.0, "flag": 0, "est": 6.0, "ver": 4.0}
    )
    frame = _frame()
    # 6h window: 12 half hours, 7 flagged -> 5 valid < 6; 24h: 16 valid < 24
    units.loc[36:42, "flag"] = 1
    units.loc[:17, "ws"] = np.nan
    units.loc[18:24, "ws"] = 41.0
    row = _features(units, frame)[0].loc[pd.Timestamp("2024-06-10")]
    assert row[["obs_ws_6h", "obs_ws_24h", "nwp_err_6h", "nwp_err_24h"]].isna().all()
    units.loc[36, "flag"] = 0  # 6 valid -> a value
    row = _features(units, frame)[0].loc[pd.Timestamp("2024-06-10")]
    assert row["obs_ws_6h"] == 5.0 and np.isnan(row["obs_ws_24h"])


# --------------------------------------------------------------------------- #
# 5. P bit for bit, and the arms' shape
# --------------------------------------------------------------------------- #


def test_p_is_production_bit_for_bit():
    frame = _frame()
    mine = ex.walk_forward(frame, FEATS, PLANT)
    prod = plants_d1.plant_walk_forward(frame, FEATS, PLANT)
    pd.testing.assert_frame_equal(mine, prod, check_exact=True)
    p = ex.arm(frame, FEATS, _hh(_units()), PLANT, "P")
    want = plants_d1.apply_bias(PLANT, prod, LIGHT["bias"])
    np.testing.assert_array_equal(p["q0.5"].to_numpy(), want["q0.5"].to_numpy())


def test_placebo_permutes_whole_days_within_the_month():
    feat, _ = _features(_units(), _frame())
    perm = ex.placebo(feat)
    for _, g in feat.groupby(feat.index.to_period("M")):
        a = g.to_numpy()
        b = perm.loc[g.index].to_numpy()
        rows_a = sorted(map(tuple, np.nan_to_num(a, nan=-1)))
        rows_b = sorted(map(tuple, np.nan_to_num(b, nan=-1)))
        assert rows_a == rows_b  # same days (all five columns together), reshuffled
    assert not perm.equals(feat)
    pd.testing.assert_frame_equal(ex.placebo(feat), perm)  # seed 0, deterministic


def test_unit_mapping_matches_aneel_capacity():
    from data.plants import load_plants

    plants = {p.id: p for p in load_plants(ROOT / "config" / "plants.toml", None)}
    for pid, units in ex.UNITS.items():
        assert sum(units.values()) == pytest.approx(plants[pid].capacity_mw)
