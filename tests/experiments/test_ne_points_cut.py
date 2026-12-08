"""H108a (docs/results/ne_points_cut.md): the tests the pre-registration asks before any
number (section "Vazamento", items 1-5), on H82's synthetic world with H100's synthetic
regional index and plan files and H107's synthetic hourly curtailment.

1. the donor days are the hand values, always >= 30 (AC1) / 89 (AC3) days before D;
2. the placebo columns are AC's columns of the donor day and never read the 30 days
   before D; a donor closer than that is refused by the point-in-time guard;
3. poisoning the future in the walk-forward, zero tolerance on AC and AC1;
4. P and A are production and H50, the inputs stay, AC is H107's cut columns;
5. describe goes through H100's real_world (which refuses every connection) first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import operational_d1
import pandas as pd
import pytest

from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import ne_gefs_potential as h107  # noqa: E402
import ne_points_cut as ex  # noqa: E402
import ne_wind_points_plan as h100  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from test_ne_gefs_potential import _hourly  # noqa: E402
from test_ne_points_reg import _same_through  # noqa: E402
from test_ne_wind_combo import D, _base  # noqa: E402
from test_ne_wind_points_plan import _light, _w, dirs, use  # noqa: E402, F401

T = pd.Timestamp


@pytest.fixture(autouse=True)
def _light_each(monkeypatch: pytest.MonkeyPatch) -> None:
    _light(monkeypatch)


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


# --------------------------------------------------------------------------- #
# 1-2. donors and the placebo columns
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("day", "one", "three"),
    [
        ("2025-03-15", "2025-01-15", "2024-12-15"),  # Feb 15 is 28 days back
        ("2025-03-31", "2025-02-28", "2024-12-31"),
        ("2025-05-31", "2025-04-30", "2025-02-28"),
        ("2025-03-29", "2025-01-29", "2024-12-29"),  # Feb 28 is 29 days back
        ("2025-03-30", "2025-02-28", "2024-12-30"),  # Feb 28 is 30 days back
        ("2024-03-15", "2024-01-15", "2023-12-15"),  # leap year: Feb 15 is 29 days back
    ],
)
def test_the_donor_days_are_the_hand_values(day, one, three):  # noqa: ANN001
    d = T(day)
    assert ex.donor_1(d) == T(one)
    assert ex.donor_3(d) == T(three)


def test_the_donors_are_always_far_enough_back():
    for d in pd.date_range("2024-01-01", "2026-12-31"):
        assert 30 <= (d - ex.donor_1(d)).days <= 62
        assert (d - ex.donor_3(d)).days >= 89


@pytest.mark.parametrize("donor", [ex.donor_1, ex.donor_3])
def test_the_placebo_columns_are_ac_of_the_donor_and_never_read_the_last_30_days(
    base,  # noqa: ANN001
    donor,  # noqa: ANN001
):
    hourly = _hourly(base)
    day = T("2024-10-15")
    got = ex.past_columns(hourly, pd.DatetimeIndex([day]), donor).iloc[0]
    want = h107.cut_columns(hourly, pd.DatetimeIndex([donor(day)]), lag_days=1).iloc[0]
    assert got["issue_date"] == day
    for c in ex.CUT_COLS:
        assert np.isfinite(want[c])
        assert got[c] == want[c]
    poisoned = _hourly(base, from_=day - pd.Timedelta(days=30))
    pd.testing.assert_frame_equal(
        ex.past_columns(poisoned, pd.DatetimeIndex([day]), donor),
        ex.past_columns(hourly, pd.DatetimeIndex([day]), donor),
    )
    # the same poisoning reaches AC's own columns (the poison bites)
    ac = h107.cut_columns(poisoned, pd.DatetimeIndex([day]), lag_days=1).iloc[0]
    assert ac["cut_frac_30d"] != want["cut_frac_30d"]


def test_red_control_a_donor_closer_than_30_days_is_refused(base):  # noqa: ANN001
    with pytest.raises(LeakageError):
        ex.past_columns(
            _hourly(base),
            pd.DatetimeIndex([T("2024-10-15")]),
            lambda d: d - pd.Timedelta(days=10),
        )


def test_many_issue_days_map_to_their_own_donor(base):  # noqa: ANN001
    hourly = _hourly(base)
    days = pd.DatetimeIndex([T("2024-10-29"), T("2024-10-30"), T("2024-10-31")])
    got = ex.past_columns(hourly, days, ex.donor_1)
    assert list(got["issue_date"]) == list(days)
    for _, row in got.iterrows():
        one = ex.past_columns(hourly, pd.DatetimeIndex([row["issue_date"]]), ex.donor_1)
        assert row[ex.CUT_COLS].tolist() == one.iloc[0][ex.CUT_COLS].tolist()


# --------------------------------------------------------------------------- #
# 3. poisoning the future in the walk-forward
# --------------------------------------------------------------------------- #


def _run(b: dict, *, from_: pd.Timestamp | None = None) -> dict:
    arms = ("AC", "AC1")
    if from_ is None:
        return ex.run(_w(b), _hourly(b), arms=arms)
    w = _w(b, idx_from=from_, y_from=from_, nwp_from=from_)
    return ex.run(w, _hourly(b, from_=from_), arms=arms)


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does(base):  # noqa: ANN001
    clean = _run(base)
    late = _run(base, from_=D)
    assert _same_through(clean, late, D, "AC")
    assert _same_through(clean, late, D, "AC1")
    assert not _same_through(clean, _run(base, from_=D - pd.Timedelta(days=2)), D, "AC")


# --------------------------------------------------------------------------- #
# 4. production, the arms' frames
# --------------------------------------------------------------------------- #


def test_p_and_a_are_production_and_h50_and_the_inputs_stay(base):  # noqa: ANN001
    w = _w(base)
    snap = (w.frame.copy(), w.frame_a.copy())
    hourly = _hourly(base)
    out = ex.run(w, hourly, arms=("P", "A", "AC"))
    prod = operational_d1.walk_forward(w.frame, w.feats, operational_d1.NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    a = operational_d1.walk_forward(
        w.frame_a, w.feats_a, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["A"], a, check_exact=True)
    pd.testing.assert_frame_equal(w.frame, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(w.frame_a, snap[1], check_exact=True)
    days = pd.DatetimeIndex(w.frame_a["issue_date"].unique())
    want = h107.attach_cut(w.frame_a, h107.cut_columns(hourly, days, lag_days=1))
    pd.testing.assert_frame_equal(out["frames"]["AC"], want, check_exact=True)
    fr = ex.frames(w, hourly, arms=("AC1", "AC3", "ACl2"))
    for k, donor in (("AC1", ex.donor_1), ("AC3", ex.donor_3)):
        pc = h107.attach_cut(w.frame_a, ex.past_columns(hourly, days, donor))
        pd.testing.assert_frame_equal(fr[k], pc, check_exact=True)
    l2 = h107.attach_cut(w.frame_a, h107.cut_columns(hourly, days, lag_days=2))
    pd.testing.assert_frame_equal(fr["ACl2"], l2, check_exact=True)


def test_the_plan_arms_are_h100s_frame_plus_the_cut(base, use):  # noqa: ANN001, F811
    w = _w(base)
    hourly = _hourly(base)
    fr = ex.frames(w, hourly, arms=("AV", "ACV"))
    fav, _ = h100.plan_frame(w)
    pd.testing.assert_frame_equal(fr["AV"], fav, check_exact=True)
    days = pd.DatetimeIndex(w.frame_a["issue_date"].unique())
    want = h107.attach_cut(fav, h107.cut_columns(hourly, days, lag_days=1))
    pd.testing.assert_frame_equal(fr["ACV"], want, check_exact=True)
    assert ex.feats(w, "AV") == [*w.feats_a, *ex.PLAN_COLS]
    assert ex.feats(w, "ACV") == [*w.feats_a, *ex.PLAN_COLS, *ex.CUT_COLS]
    assert ex.feats(w, "AC3") == [*w.feats_a, *ex.CUT_COLS]


# --------------------------------------------------------------------------- #
# 5. network; gate; doc
# --------------------------------------------------------------------------- #


def test_describe_goes_through_the_offline_world_first(monkeypatch):  # noqa: ANN001
    class StopError(Exception):
        pass

    def stop() -> None:
        raise StopError

    monkeypatch.setattr(h100, "real_world", stop)
    monkeypatch.setattr(h107, "load_cut", lambda: pytest.fail("read data first"))
    with pytest.raises(StopError):
        ex.describe()


def _pair(lo: float, pt: float = 0.02) -> dict:
    return {"crps": (pt, lo, 0.05), "rmse": (pt, lo, 0.05)}


def _res(**over: dict) -> dict:
    pairs = {f"{a}_{r}": _pair(0.01) for a, r in ex.PAIRS}
    pairs.update(over)
    return {
        "pairs": pairs,
        "item6": {"days": 10, "AC_A": _pair(0.01)},
        "coverage": {"AC": 0.80, "A": 0.80},
        "pit_dev": {"AC": 0.03, "A": 0.03},
    }


def test_gate_items():
    ok = {"ok": True}
    g = ex.gate(_res(), ok)
    assert g["holds"] and g["family"]
    assert not ex.gate(_res(AC_AC1=_pair(-0.001)), ok)["items"]["2_month"]
    assert not ex.gate(_res(AC_AC3=_pair(-0.001)), ok)["items"]["3_quarter"]
    assert not ex.gate(_res(AC_A=_pair(0.0)), ok)["holds"]
    r = _res()
    r["coverage"]["AC"] = 0.83
    assert not ex.gate(r, ok)["items"]["6_calib"]
    assert not ex.gate(_res(), {"ok": False})["holds"]


def test_the_plan_reading_is_the_registered_rule():
    assert ex.plan_reading(_res(ACV_AC=_pair(0.001))["pairs"]) == "acrescenta"
    assert ex.plan_reading(_res(ACV_AC=_pair(0.0))["pairs"]) == "redundante"
    assert (
        ex.plan_reading(_res(ACV_AC=_pair(-0.01), AC_AV=_pair(-0.02, -0.001))["pairs"])
        == "inconclusivo"
    )


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
