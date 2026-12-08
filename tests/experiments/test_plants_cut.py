"""H110a (docs/results/plants_cut.md): the leakage tests the pre-registration asks
before any number (section "Vazamento", items 1-5), on H86's synthetic plant world
(issue days 2024-03-01..2024-12-31, walk-forward months 2024-10..12) with a synthetic
plant and NE curtailment.

1. the plant columns are the hand means of the 24 / 720 hours to D-1 23:00, the cut of D
   onward never reaches them, a lag-0 version is refused by the guard;
2. the placebo columns are the donor day's and never read the 30 days before D; a donor
   closer than that is refused;
3. the stage reads only its window, < 60 issue days -> no shift;
4. poisoning the future, zero tolerance on R's delivered quantiles;
5. P is production bit for bit, the zero shift is P bit for bit, the shift is the same
   in the 3 quantiles.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "scripts"))

import ne_gefs_potential as h107  # noqa: E402
import ne_points_cut as h108  # noqa: E402
import plants_cut as ex  # noqa: E402
import plants_ens_mos as h99  # noqa: E402
import plants_obs_wind as pw  # noqa: E402
from test_plants_ifs_ens import (  # noqa: E402
    CAP,
    FEATS,
    LIGHT,
    PLANT,
    WS,
    D,
    _frame,
    _member,
    _wind,
)

Q3 = ["q0.1", "q0.5", "q0.9"]
T = pd.Timestamp
DAY = T("2024-07-10")


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)


def _hours() -> pd.DatetimeIndex:
    return pd.date_range("2023-09-01", "2025-01-03 23:00", freq="1h").tz_localize(
        FORTALEZA_TZ
    )


def _plant_cut(from_: pd.Timestamp | None = None) -> pd.Series:
    """Hourly plant cut in MW: a daily regime times a midday bump."""
    idx = _hours()
    days = idx.normalize()
    regime = pd.Series(
        np.random.default_rng(7).uniform(0, 0.4, len(days.unique())),
        index=days.unique(),
    )
    bump = np.clip(np.sin(np.pi * (idx.hour.to_numpy() - 6) / 12), 0, None)
    cut = CAP * regime.reindex(days).to_numpy() * bump
    if from_ is not None:
        cut = np.where(idx >= from_.normalize().tz_localize(FORTALEZA_TZ), CAP, cut)
    return pd.Series(cut, index=idx, name="cut_mw")


def _ne_hourly(from_: pd.Timestamp | None = None) -> pd.DataFrame:
    idx = _hours()
    rng = np.random.default_rng(8)
    gen = rng.uniform(2000, 9000, len(idx))
    days = idx.normalize()
    share = pd.Series(rng.uniform(0, 0.3, len(days.unique())), index=days.unique())
    cut = gen * share.reindex(days).to_numpy()
    if from_ is not None:
        cut = np.where(idx >= from_.normalize().tz_localize(FORTALEZA_TZ), 1e5, cut)
    out = pd.DataFrame({"gen_mw": gen, "cut_mw": cut}, index=idx)
    out["potential_mw"] = out["gen_mw"] + out["cut_mw"]
    out["cut_frac"] = out["cut_mw"] / out["potential_mw"]
    out.index.name = "timestamp"
    return out




def test_the_stage_parameters_are_the_registered_ones():
    p = ex.STAGE_PARAMS
    assert (p["objective"], p["alpha"], p["n_estimators"]) == ("quantile", 0.5, 300)
    assert (p["num_leaves"], p["learning_rate"], p["min_child_samples"]) == (
        4,
        0.05,
        150,
    )
    assert (p["subsample"], p["subsample_freq"], p["reg_lambda"]) == (0.7, 1, 0.0)
    assert p["colsample_bytree"] == 1.0 and p["random_state"] == 0
    assert ex.MIN_STAGE_DAYS == 60
    assert ex.STAGE_FEATS["R"] == ["hour", "m50_frac", *ex.CUT4]
    assert ex.STAGE_FEATS["R0"] == ["hour", "m50_frac"]


# --------------------------------------------------------------------------- #
# 1. the plant columns
# --------------------------------------------------------------------------- #


def test_the_plant_columns_are_the_hand_means_and_point_in_time():
    cut = _plant_cut()
    got = ex.plant_cut_columns(cut, CAP, pd.DatetimeIndex([DAY])).iloc[0]
    end = T("2024-07-09 23:00", tz=FORTALEZA_TZ)
    day = cut[(cut.index > end - pd.Timedelta(hours=24)) & (cut.index <= end)]
    month = cut[(cut.index > end - pd.Timedelta(hours=720)) & (cut.index <= end)]
    assert len(day) == 24 and len(month) == 720
    assert got["pcut_d1"] == pytest.approx(day.mean() / CAP)
    assert got["pcut_30d"] == pytest.approx(month.mean() / CAP)
    poisoned = ex.plant_cut_columns(_plant_cut(from_=DAY), CAP, pd.DatetimeIndex([DAY]))
    pd.testing.assert_frame_equal(
        poisoned, ex.plant_cut_columns(cut, CAP, pd.DatetimeIndex([DAY]))
    )
    # the poison bites the day after
    nxt = pd.DatetimeIndex([DAY + pd.Timedelta(days=1)])
    assert not ex.plant_cut_columns(_plant_cut(from_=DAY), CAP, nxt).equals(
        ex.plant_cut_columns(cut, CAP, nxt)
    )


def test_red_control_a_lag_0_plant_column_is_refused():
    with pytest.raises(LeakageError):
        ex.plant_cut_columns(_plant_cut(), CAP, pd.DatetimeIndex([DAY]), lag_days=0)


# --------------------------------------------------------------------------- #
# 2. the placebo columns
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("donor", [h108.donor_1, h108.donor_3])
def test_the_placebo_columns_are_the_donors_and_never_read_the_last_30_days(donor):  # noqa: ANN001
    cut, ne = _plant_cut(), _ne_hourly()
    got = ex.cut_frame(cut, CAP, ne, pd.DatetimeIndex([DAY]), donor).iloc[0]
    want = ex.cut_frame(cut, CAP, ne, pd.DatetimeIndex([donor(DAY)])).iloc[0]
    assert got["issue_date"] == DAY
    for c in ex.CUT4:
        assert np.isfinite(want[c]) and got[c] == want[c]
    late = DAY - pd.Timedelta(days=30)
    poisoned = ex.cut_frame(
        _plant_cut(from_=late),
        CAP,
        _ne_hourly(from_=late),
        pd.DatetimeIndex([DAY]),
        donor,
    )
    pd.testing.assert_frame_equal(
        poisoned, ex.cut_frame(cut, CAP, ne, pd.DatetimeIndex([DAY]), donor)
    )
    real = ex.cut_frame(
        _plant_cut(from_=late), CAP, _ne_hourly(from_=late), pd.DatetimeIndex([DAY])
    ).iloc[0]
    assert real["pcut_30d"] != want["pcut_30d"]  # the poison bites the real columns


def test_red_control_a_donor_closer_than_30_days_is_refused():
    with pytest.raises(LeakageError):
        ex.cut_frame(
            _plant_cut(),
            CAP,
            _ne_hourly(),
            pd.DatetimeIndex([DAY]),
            lambda d: d - pd.Timedelta(days=10),
        )


def test_the_real_columns_are_h108s_on_the_ne():
    ne = _ne_hourly()
    days = pd.DatetimeIndex([DAY, DAY + pd.Timedelta(days=1)])
    got = ex.cut_frame(_plant_cut(), CAP, ne, days)
    want = h107.cut_columns(ne, days, lag_days=1)
    for c in ex.NE_COLS:
        np.testing.assert_array_equal(got[c].to_numpy(), want[c].to_numpy())


# --------------------------------------------------------------------------- #
# 3. the stage's window
# --------------------------------------------------------------------------- #


def _cols(frame: pd.DataFrame, from_: pd.Timestamp | None = None) -> dict:
    days = pd.DatetimeIndex(frame["issue_date"].unique())
    cut, ne = _plant_cut(from_), _ne_hourly(from_)
    return {
        "real": ex.cut_frame(cut, CAP, ne, days),
        "d1": ex.cut_frame(cut, CAP, ne, days, h108.donor_1),
        "d3": ex.cut_frame(cut, CAP, ne, days, h108.donor_3),
    }


def _final():
    frame = _frame(_wind())
    raw = pw.walk_forward(frame, FEATS, PLANT)
    members = _member(frame)
    return frame, raw, members, ex.mixed(raw, PLANT, members)


def test_the_stage_reads_only_its_window_and_needs_60_days():
    frame, _, _, final = _final()
    cols = _cols(frame)["real"]
    feats = ex.STAGE_FEATS["R"]
    base, info = ex.stage_shift(final, PLANT, cols, feats)
    dec = (final["issue_date"] >= T("2024-12-01")).to_numpy()
    # D+1: a target <= D-1 23:00 of the month's first day comes from an issue day
    # <= the month's first day - 2, so Nov reads Oct 1..30, Dec reads Oct 1..Nov 29
    assert info["days"][T("2024-11-01")] == 30  # < 60 -> no shift
    assert info["days"][T("2024-12-01")] == 60
    assert (base[~dec] == 0).all() and (base[dec] != 0).any()
    # outside the window (targets of December): nothing moves
    out = final.copy()
    out.loc[out["target_time"] > obs_cutoff(T("2024-12-01")), "y"] = CAP
    moved, _ = ex.stage_shift(out, PLANT, cols, feats)
    pd.testing.assert_series_equal(moved, base)
    # inside the window: December's shift moves
    inside = final.copy()
    inside.loc[inside["issue_date"].dt.month == 11, "y"] = CAP
    moved, _ = ex.stage_shift(inside, PLANT, cols, feats)
    assert not np.array_equal(moved[dec].to_numpy(), base[dec].to_numpy())


# --------------------------------------------------------------------------- #
# 4. poisoning the future
# --------------------------------------------------------------------------- #


def _run_r(start: pd.Timestamp | None = None) -> pd.DataFrame:
    frame = _frame(_wind())
    if start is not None:
        frame.loc[frame["target_time"] > obs_cutoff(start), "y"] = CAP
        frame.loc[frame["issue_date"] > start.normalize(), WS] = 1e3
    raw = pw.walk_forward(frame, FEATS, PLANT)
    out, _ = ex.deliver_all(
        {"P": raw}, PLANT, _member(frame), _cols(frame, start), arms=("P", "R")
    )
    return out["R"]


def _same_through(a: pd.DataFrame, b: pd.DataFrame, day: pd.Timestamp) -> bool:
    ka, kb = a["issue_date"] <= day, b["issue_date"] <= day
    same = all(
        np.array_equal(
            a.loc[ka, c].to_numpy(float), b.loc[kb, c].to_numpy(float), equal_nan=True
        )
        for c in [*Q3, "conf_lo", "conf_hi"]
    )
    return bool(
        same
        and np.array_equal(
            a.attrs["dense"][ka.to_numpy()],
            b.attrs["dense"][kb.to_numpy()],
            equal_nan=True,
        )
    )


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    clean = _run_r()
    assert (clean.attrs["shift"] != 0).any()
    assert _same_through(clean, _run_r(D), D)
    assert not _same_through(clean, _run_r(D - pd.Timedelta(days=2)), D)


# --------------------------------------------------------------------------- #
# 5. production intact
# --------------------------------------------------------------------------- #


def test_p_and_the_zero_shift_are_production_and_the_shift_is_one_for_all_quantiles():
    frame, raw, members, final = _final()
    assert ex.zero_shift_equality(raw, PLANT, members)["ok"]
    out, _ = ex.deliver_all({"P": raw}, PLANT, members, _cols(frame), arms=("P", "R"))
    prod = h99.deliver(raw, PLANT, members, ex.W_PROD)
    for c in [*Q3, "conf_lo", "conf_hi"]:
        np.testing.assert_array_equal(out["P"][c].to_numpy(), prod[c].to_numpy())
    shift = out["R"].attrs["shift"]
    for c in Q3:
        np.testing.assert_allclose(
            out["R"][c].to_numpy(float) - final[c].to_numpy(float), shift, atol=1e-9
        )


def test_the_stage_arms_use_their_own_columns():
    frame, raw, members, final = _final()
    cols = _cols(frame)
    out, stages = ex.deliver_all(
        {"P": raw}, PLANT, members, cols, arms=("P", "R", "R1", "R3", "R0")
    )
    for k, src in (("R", "real"), ("R1", "d1"), ("R3", "d3")):
        want, _ = ex.stage_shift(final, PLANT, cols[src], ex.STAGE_FEATS[k])
        np.testing.assert_array_equal(out[k].attrs["shift"], want.to_numpy())
    r0, _ = ex.stage_shift(final, PLANT, None, ex.STAGE_FEATS["R0"])
    np.testing.assert_array_equal(out["R0"].attrs["shift"], r0.to_numpy())
    assert not np.array_equal(out["R"].attrs["shift"], out["R1"].attrs["shift"])


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #


def _cmp(lo: float = 0.01, pt: float = 0.02) -> dict:
    t = (pt, lo, 0.05)
    return {"crps95": t, "crps95_2025": t, "crps95_2026": t, "rmse": t, "rmse_2026": t}


def _results(**over: dict) -> dict:
    cmp = {k: _cmp() for k in ex.COMPARISONS}
    arms = {
        "R": {"cover": 0.80, "pit_dev": 0.03},
        "P": {"cover": 0.80, "pit_dev": 0.03},
    }
    res = {
        ex.CELL: {"cmp": {**cmp, **over.get("cell", {})}, "arms": arms},
        ex.CONTROL: {"cmp": {**cmp, **over.get("control", {})}, "arms": arms},
    }
    return res


def test_the_gate_holds_only_when_every_item_holds():
    eq = {ex.CELL: {"ok": True}, ex.CONTROL: {"ok": True}}
    g = ex.gate(_results(), eq)
    assert g["holds"] and g["family"]
    assert not ex.gate(_results(cell={"R vs R1": _cmp(-0.001)}), eq)["items"]["2_month"]
    assert not ex.gate(_results(cell={"R vs R3": _cmp(-0.001)}), eq)["items"][
        "3_quarter"
    ]
    assert not ex.gate(_results(cell={"R vs P": _cmp(0.0)}), eq)["holds"]
    bad = _results(control={"R vs P": _cmp(-0.006, 0.001)})
    assert not ex.gate(bad, eq)["items"]["7_control"]
    ok = _results(control={"R vs P": _cmp(-0.004, 0.001)})
    assert ex.gate(ok, eq)["items"]["7_control"]
    r = _results()
    r[ex.CELL]["arms"]["R"] = {"cover": 0.80, "pit_dev": 0.05}
    assert not ex.gate(r, eq)["items"]["6_calib"]
    assert not ex.gate(_results(), {**eq, ex.CONTROL: {"ok": False}})["holds"]


def test_the_shift_has_the_sign_and_size_of_a_known_residual():
    """Added after the H110a numbers (sign check): with y = q0.5 + 5 MW in every row
    the stage of December learns r = 5 / C and shifts every December row by ~+5 MW."""
    frame, _, _, final = _final()
    known = final.copy()
    known["y"] = known["q0.5"] + 5.0
    shift, _ = ex.stage_shift(known, PLANT, None, ex.STAGE_FEATS["R0"])
    dec = (known["issue_date"] >= T("2024-12-01")).to_numpy()
    np.testing.assert_allclose(shift[dec].to_numpy(), 5.0, atol=0.05)
    assert (shift[~dec] == 0).all()
