"""H111a (docs/results/ne_wind_full_v2.md): the tests the pre-registration asks before
any number (section "Vazamento", items 1-5), on H82's synthetic world with H100's
synthetic regional index and plan files and H107's synthetic hourly curtailment.

1. the plan placebos carry the 4 plan columns ACV has on the donor issue day and D's own
   cut columns; a donor closer than 30 days is refused;
2. poisoning the plans from D - 29 days leaves the placebos' plan columns up to D alone;
3. poisoning the future in the walk-forward (realised, NWP, index and cut from D, plans
   from D+1), zero tolerance on ACV and the placebos; the plan of D and the cut of D-1
   are read (red controls);
4. P and A are production and H50, AC and ACV are H108's frames, the inputs stay;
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

import ne_points_cut as h108  # noqa: E402
import ne_points_reg as h101  # noqa: E402
import ne_wind_full_v2 as ex  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from test_ne_gefs_potential import _hourly  # noqa: E402
from test_ne_points_reg import _same_through  # noqa: E402
from test_ne_wind_combo import DAY, D, _base, _make_dirs  # noqa: E402
from test_ne_wind_points_plan import _light, _picker, _w  # noqa: E402

T = pd.Timestamp
RECENT = D - pd.Timedelta(days=29)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory) -> dict:  # noqa: ANN001
    """base / plans >= D+1 poisoned / plans >= D poisoned / plans >= D - 29 poisoned."""
    root = tmp_path_factory.mktemp("plans")
    return {
        name: _make_dirs(root / name, start)
        for name, start in (
            ("base", None),
            ("late", D + DAY),
            ("early", D),
            ("recent", RECENT),
        )
    }


@pytest.fixture(autouse=True)
def use(monkeypatch: pytest.MonkeyPatch, dirs: dict):  # noqa: ANN201
    """Every test reads the synthetic plan files (base unless it picks another)."""
    _light(monkeypatch)
    return _picker(monkeypatch, dirs)


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


def _rows(frame: pd.DataFrame, day: pd.Timestamp, cols: list[str]) -> pd.DataFrame:
    return frame.loc[frame["issue_date"] == day, ["hour", *cols]].set_index("hour")


# --------------------------------------------------------------------------- #
# 1-2. the plan placebos
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("arm", "donor"), [("ACVp", h108.donor_1), ("ACVp3", h108.donor_3)]
)
def test_the_placebo_has_the_donors_plan_and_its_own_cut(base, arm, donor):  # noqa: ANN001
    w, hourly = _w(base), _hourly(base)
    fr = ex.frames(w, hourly, arms=("ACV", arm))
    assert fr[arm].index.equals(w.frame_a.index)
    checked = 0
    for day in (T("2024-10-15"), T("2024-11-30"), D):
        got = _rows(fr[arm], day, ex.PLAN_COLS)
        want = _rows(fr["ACV"], donor(day), ex.PLAN_COLS).reindex(got.index)
        assert np.isfinite(want.to_numpy()).any()
        np.testing.assert_array_equal(got.to_numpy(), want.to_numpy())
        # the plan of D itself differs from the donor's (the swap does something)
        assert not np.array_equal(
            got.to_numpy(),
            _rows(fr["ACV"], day, ex.PLAN_COLS).to_numpy(),
            equal_nan=True,
        )
        pd.testing.assert_frame_equal(
            _rows(fr[arm], day, ex.CUT_COLS), _rows(fr["ACV"], day, ex.CUT_COLS)
        )
        checked += 1
    assert checked == 3
    others = [c for c in fr["ACV"].columns if c not in ex.PLAN_COLS]
    pd.testing.assert_frame_equal(fr[arm][others], fr["ACV"][others], check_exact=True)


def test_red_control_a_plan_donor_closer_than_30_days_is_refused(base):  # noqa: ANN001
    with pytest.raises(LeakageError):
        ex.past_plan(_w(base), [D], lambda d: d - pd.Timedelta(days=29))
    ex.past_plan(_w(base), [D], lambda d: d - pd.Timedelta(days=30))  # the edge is fine


def test_poisoning_the_last_29_days_of_plans_leaves_the_placebos_alone(base, use):  # noqa: ANN001
    w, hourly = _w(base), _hourly(base)
    arms = ("ACV", "ACVp", "ACVp3")
    clean = ex.frames(w, hourly, arms=arms)
    use("recent")
    late = ex.frames(w, hourly, arms=arms)
    for k in ("ACVp", "ACVp3"):
        a, b = clean[k], late[k]
        m = (a["issue_date"] <= D).to_numpy()
        assert np.array_equal(
            a.loc[m, ex.PLAN_COLS].to_numpy(float),
            b.loc[m, ex.PLAN_COLS].to_numpy(float),
            equal_nan=True,
        ), k
    # the same poisoning reaches ACV's own plan columns (the poison bites)
    m = (clean["ACV"]["issue_date"] == D).to_numpy()
    assert not np.array_equal(
        clean["ACV"].loc[m, ex.PLAN_COLS].to_numpy(float),
        late["ACV"].loc[m, ex.PLAN_COLS].to_numpy(float),
        equal_nan=True,
    )


# --------------------------------------------------------------------------- #
# 3. poisoning the future in the walk-forward
# --------------------------------------------------------------------------- #

WF_ARMS = ("ACV", "ACVp", "ACVp3")


@pytest.fixture(scope="module")
def poisoned(base, dirs) -> dict:  # noqa: ANN001
    mp = pytest.MonkeyPatch()
    try:
        _light(mp)
        pick = _picker(mp, dirs)
        clean = ex.run(_w(base), _hourly(base), arms=WF_ARMS)
        pick("late")  # the plans from D+1 (out ~19 h of D, after the issue)
        late = ex.run(
            _w(base, idx_from=D, y_from=D, nwp_from=D), _hourly(base, from_=D), WF_ARMS
        )
        pick("early")  # the plan of D too
        early_plan = ex.run(_w(base), _hourly(base), arms=("ACV",))
        pick("base")
        early_cut = ex.run(_w(base), _hourly(base, from_=D - DAY), arms=("ACV",))
        return {
            "clean": clean,
            "late": late,
            "early_plan": early_plan,
            "early_cut": early_cut,
        }
    finally:
        mp.undo()


@pytest.mark.parametrize("arm", WF_ARMS)
def test_poisoning_after_the_cut_changes_nothing(poisoned, arm):  # noqa: ANN001
    assert _same_through(poisoned["clean"], poisoned["late"], D, arm)
    # the new columns themselves, whether or not the light model splits on them (the
    # synthetic cut is noise it may ignore)
    a, b = poisoned["clean"]["frames"][arm], poisoned["late"]["frames"][arm]
    m = (a["issue_date"] <= D).to_numpy()
    assert (b["issue_date"] <= D).to_numpy().tolist() == m.tolist()
    cols = [*ex.PLAN_COLS, *ex.CUT_COLS]
    assert np.array_equal(
        a.loc[m, cols].to_numpy(float), b.loc[m, cols].to_numpy(float), equal_nan=True
    )


def test_red_control_the_plan_of_d_is_read(poisoned):  # noqa: ANN001
    assert not _same_through(poisoned["clean"], poisoned["early_plan"], D, "ACV")


def test_red_control_the_cut_of_d_minus_1_is_read(poisoned):  # noqa: ANN001
    a, b = poisoned["clean"]["frames"]["ACV"], poisoned["early_cut"]["frames"]["ACV"]
    m = (a["issue_date"] == D).to_numpy()
    assert not np.array_equal(
        a.loc[m, ex.CUT_COLS].to_numpy(float), b.loc[m, ex.CUT_COLS].to_numpy(float)
    )


# --------------------------------------------------------------------------- #
# 4. production, H108's frames
# --------------------------------------------------------------------------- #


def test_p_and_a_are_production_and_ac_acv_are_h108s_frames(base):  # noqa: ANN001
    w = _w(base)
    snap = (w.frame.copy(), w.frame_a.copy())
    hourly = _hourly(base)
    pre = h101.run(w, arms=("P", "A"))
    out = ex.run(w, hourly, arms=("P", "A", "AC", "ACV"), pre=pre)
    prod = operational_d1.walk_forward(w.frame, w.feats, operational_d1.NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    a = operational_d1.walk_forward(
        w.frame_a, w.feats_a, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["A"], a, check_exact=True)
    pd.testing.assert_frame_equal(w.frame, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(w.frame_a, snap[1], check_exact=True)
    ref = h108.frames(w, hourly, arms=("AC", "ACV"))
    for k in ("AC", "ACV"):
        pd.testing.assert_frame_equal(out["frames"][k], ref[k], check_exact=True)
        want = operational_d1.walk_forward(
            ref[k], h108.feats(w, k), operational_d1.NWP_TRAIN_START
        )
        pd.testing.assert_frame_equal(out["raw"][k], want, check_exact=True)
    assert list(out["raw"]) == ["P", "A", "AC", "ACV"]


def test_the_features_are_h108s(base):  # noqa: ANN001
    w = _w(base)
    assert ex.feats(w, "AC") == [*w.feats_a, *ex.CUT_COLS]
    for k in ("ACV", "ACVp", "ACVp3"):
        assert ex.feats(w, k) == [*w.feats_a, *ex.PLAN_COLS, *ex.CUT_COLS]


# --------------------------------------------------------------------------- #
# 5. network; gate; doc
# --------------------------------------------------------------------------- #


def test_describe_goes_through_the_offline_world_first(monkeypatch):  # noqa: ANN001
    class StopError(Exception):
        pass

    def stop() -> None:
        raise StopError

    import ne_gefs_potential as h107
    import ne_wind_points_plan as h100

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
        "item6": {"days": 10, "ACV_AC": _pair(0.01), "ACV_A": _pair(0.01)},
        "coverage": {"ACV": 0.80, "AC": 0.80},
        "pit_dev": {"ACV": 0.03, "AC": 0.03},
    }


def test_gate_items():
    ok, rep = {"ok": True}, {"ok": True}
    g = ex.gate(_res(), ok, rep)
    assert g["holds"] and g["family"]
    for pair, item in (
        ("ACV_AC", "1_control"),
        ("ACV_ACVp", "2_month"),
        ("ACV_ACVp3", "3_quarter"),
        ("ACV_A", "4_base"),
    ):
        got = ex.gate(_res(**{pair: _pair(0.0)}), ok, rep)
        assert not got["items"][item] and not got["holds"], item
    r = _res()
    r["item6"]["ACV_AC"] = _pair(-0.01, -0.001)
    assert not ex.gate(r, ok, rep)["items"]["5_2026"]
    r = _res(ACV_AC={"crps": (0.02, 0.01, 0.05), "rmse": (-0.001, -0.01, 0.01)})
    assert not ex.gate(r, ok, rep)["items"]["6_rmse"]
    r = _res()
    r["coverage"]["ACV"] = 0.83
    assert not ex.gate(r, ok, rep)["items"]["7_coverage"]
    r = _res()
    r["pit_dev"]["ACV"] = 0.0401
    assert not ex.gate(r, ok, rep)["items"]["8_pit"]
    assert not ex.gate(_res(), {"ok": False}, rep)["holds"]
    assert not ex.gate(_res(), ok, {"ok": False})["holds"]
    r = _res()
    r["item6"]["ACV_A"] = _pair(-0.001)
    g = ex.gate(r, ok, rep)
    assert g["holds"] and not g["family"]


def _table_res(**over: float) -> dict:
    res: dict = {"n_hours": ex.H108_HOURS, "n_days": ex.H108_DAYS}
    for m in ex.DIGITS:
        res[m] = {arm: t[m] for arm, t in ex.H108_TABLE.items()}
    for k, v in over.items():
        arm, m = k.split("__")
        res[m][arm] = v
    return res


def test_the_h108_reproduction_reads_the_printed_digits():
    assert ex.reproduces_h108(_table_res())["ok"]
    assert ex.reproduces_h108(_table_res(AC__crps=960.54))["ok"]  # prints 960.5
    assert not ex.reproduces_h108(_table_res(AC__crps=960.56))["ok"]
    assert not ex.reproduces_h108(_table_res(ACV__pit_dev=0.02536))["ok"]
    r = _table_res()
    r["n_hours"] -= 1
    assert not ex.reproduces_h108(r)["ok"]


def test_the_tercile_split_is_on_the_planned_cut_of_d():
    days = np.repeat(pd.date_range("2025-01-01", periods=12).to_numpy(), 2)
    sd = np.repeat([1.0, 2, 3, 4, 5, 6, 7, 8, 9, np.nan, np.nan, np.nan], 2)
    y = np.arange(24, dtype=float)
    q50 = {"ACV": y + 1.0, "AC": y + 2.0}
    crps = {"ACV": np.full(24, 1.0), "AC": np.full(24, 2.0)}
    got = ex.by_tercile(y, days, q50, crps, sd)
    assert got["cuts"] == [pytest.approx(11 / 3), pytest.approx(19 / 3)]
    groups = ("baixo", "médio", "alto", "sem plano")
    assert [got[k]["days"] for k in groups] == [3, 3, 3, 3]
    for k in groups:
        assert got[k]["crps"][0] == pytest.approx(0.5)  # 1 - 1/2, ACV against AC
        assert got[k]["rmse"][0] == pytest.approx(0.5)  # 1 - 1/2


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
