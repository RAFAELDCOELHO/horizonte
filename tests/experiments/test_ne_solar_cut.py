"""H109a (docs/results/ne_solar_cut.md): the tests the pre-registration asks before any
number (section "Vazamento", items 1-5), on a synthetic solar frame whose output is cut
by a slowly varying daily share, and the matching synthetic hourly curtailment.

1. the placebo columns are SC's columns of H108's donor day and never read the 30 days
   before D; a donor closer than that is refused by the point-in-time guard;
2. poisoning the future in the walk-forward, zero tolerance on SC and SC1, and the
   positive control (the cut of the day before the month's last issue moves SC);
3. P is production bit for bit, the frame stays, SC / SCl2 / SCV are H107's columns
   (lag 1 / 2) and H81's attach;
4. a production feature list with a cut column stops the study;
5. describe goes through the no-network guard first, and the guard refuses connections.
Plus: the gate and the registered text.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_gefs_potential as h107  # noqa: E402
import ne_points_cut as h108  # noqa: E402
import ne_solar_cut as ex  # noqa: E402
import plan_cut_state as plan  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from operational_d1 import NWP_TRAIN_START, walk_forward  # noqa: E402

from data.contracts import FORTALEZA_TZ  # noqa: E402
from data.operational import obs_cutoff  # noqa: E402
from data.sources import open_meteo as om  # noqa: E402
from models import d1  # noqa: E402
from models.forecasting import LeakageError  # noqa: E402

T = pd.Timestamp
START = T("2024-03-01")
N_DAYS = 260  # issue days 2024-03-01..2024-11-15
MONTH = T("2024-10-01")
FEATS = ["hour", "clearsky_ghi", "nwp_ghi_x", "last_obs"]
QS = ["q0.1", "q0.5", "q0.9"]


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 20)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _cs(hours: np.ndarray) -> np.ndarray:
    return np.clip(np.sin(np.pi * (hours - 6) / 12), 0, None) * 1000.0


def _share() -> pd.Series:
    """Daily cut share, period 11 days: D-1 says something about D+1."""
    days = pd.date_range(START - pd.Timedelta(days=5), periods=N_DAYS + 10)
    t = np.arange(len(days))
    rng = np.random.default_rng(5)
    s = 0.3 + 0.25 * np.sin(2 * np.pi * t / 11) + rng.normal(0, 0.02, len(t))
    return pd.Series(np.clip(s, 0.0, 0.6), index=days)


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    issue = pd.date_range(START, periods=N_DAYS)
    f = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), N_DAYS),
        }
    )
    naive = f["issue_date"] + pd.to_timedelta(24 + f["hour"], "h")
    f["target_time"] = naive.dt.tz_localize(FORTALEZA_TZ)
    cs = _cs(f["hour"].to_numpy())
    f["clearsky_ghi"] = cs
    f["nwp_ghi_x"] = cs * rng.uniform(0.7, 1.0, len(f))
    f["last_obs"] = 500.0 + rng.normal(0, 20, len(f))
    s = _share().reindex(naive.dt.normalize()).to_numpy()
    f["y"] = np.clip(f["nwp_ghi_x"] * (1 - s) + rng.normal(0, 10, len(f)), 0, None)
    f["scale"] = 1000.0
    return f


def _hourly(from_: pd.Timestamp | None = None) -> pd.DataFrame:
    """The fleet's hourly curtailment from the same daily share (24 hours a day)."""
    idx = pd.date_range(START, periods=24 * (N_DAYS + 2), freq="h", tz=FORTALEZA_TZ)
    s = _share().reindex(idx.tz_localize(None).normalize()).to_numpy()
    gen = _cs(idx.hour.to_numpy()) * 0.85 * (1 - s)
    cut = gen * s / (1 - s)
    if from_ is not None:
        cut = np.where(idx >= from_.tz_localize(FORTALEZA_TZ), 1e4, cut)
    out = pd.DataFrame({"gen_mw": gen, "cut_mw": cut}, index=idx)
    out["potential_mw"] = out["gen_mw"] + out["cut_mw"]
    out["cut_frac"] = (out["cut_mw"] / out["potential_mw"]).where(
        out["potential_mw"] > 0
    )
    out.index.name = "timestamp"
    return out


def _plan_cols(frame: pd.DataFrame) -> pd.DataFrame:
    keys = frame[["issue_date", "hour"]].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(9)
    return keys.assign(**{c: rng.uniform(0, 1, len(keys)) for c in plan.COLS})


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _frame()


# --------------------------------------------------------------------------- #
# 1. the placebo columns
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("arm", "donor"), [("SC1", h108.donor_1), ("SC3", h108.donor_3)]
)
def test_the_placebo_columns_are_sc_of_the_donor_and_never_read_the_last_30_days(
    frame,  # noqa: ANN001
    arm,  # noqa: ANN001
    donor,  # noqa: ANN001
):
    day = T("2024-10-15")
    hourly = _hourly()
    fr = ex.frames(frame, hourly, arms=(arm, "SC"))
    got = fr[arm].loc[frame["issue_date"] == day, ex.CUT_COLS].drop_duplicates()
    assert len(got) == 1  # one value for the 24 hours of D
    want = h107.cut_columns(hourly, pd.DatetimeIndex([donor(day)]), lag_days=1)
    for c in ex.CUT_COLS:
        assert np.isfinite(want[c].iloc[0])
        assert got[c].iloc[0] == want[c].iloc[0]
    poisoned = ex.frames(frame, _hourly(from_=day - pd.Timedelta(days=30)), (arm, "SC"))
    sel = frame["issue_date"] <= day
    pd.testing.assert_frame_equal(poisoned[arm][sel], fr[arm][sel])
    # the same poisoning reaches SC's own columns (the poison bites)
    assert (
        not poisoned["SC"].loc[sel, ex.CUT_COLS].equals(fr["SC"].loc[sel, ex.CUT_COLS])
    )


def test_red_control_a_donor_closer_than_30_days_is_refused():
    with pytest.raises(LeakageError):
        h108.past_columns(
            _hourly(),
            pd.DatetimeIndex([T("2024-10-15")]),
            lambda d: d - pd.Timedelta(days=10),
        )


def test_sc_columns_are_finite_once_the_file_has_30_days(frame):  # noqa: ANN001
    fr = ex.frames(frame, _hourly(), arms=("SC",))["SC"]
    late = fr["issue_date"] >= START + pd.Timedelta(days=31)
    assert fr.loc[late, ex.CUT_COLS].notna().all().all()
    # the first issue day has no D-1 in the file: NaN, not a fallback
    assert fr.loc[fr["issue_date"] == START, ex.CUT_COLS].isna().all().all()


# --------------------------------------------------------------------------- #
# 2. poisoning the future in the walk-forward
# --------------------------------------------------------------------------- #


def _month(frame: pd.DataFrame, hourly: pd.DataFrame, arm: str) -> np.ndarray:
    raw = ex.run_arms(frame, FEATS, hourly, (arm,))["raw"][arm]
    sel = raw["issue_date"].dt.to_period("M") == MONTH.to_period("M")
    return raw.loc[sel, QS].to_numpy()


@pytest.mark.parametrize("arm", ["SC", "SC1"])
def test_poisoning_the_future_does_not_change_the_month(frame, arm):  # noqa: ANN001
    last_issue = MONTH + pd.offsets.MonthEnd(0)
    rng = np.random.default_rng(11)
    f = frame.copy()
    late_y = f["target_time"] > obs_cutoff(MONTH)
    f.loc[late_y, "y"] = rng.uniform(0, 2e3, int(late_y.sum()))
    later = f["issue_date"].dt.to_period("M") > MONTH.to_period("M")
    for col in ("last_obs", "nwp_ghi_x"):
        f.loc[later, col] = rng.uniform(0, 900, int(later.sum()))
    base = _month(frame, _hourly(), arm)
    np.testing.assert_array_equal(base, _month(f, _hourly(from_=last_issue), arm))


def test_positive_control_the_cut_of_the_eve_of_the_last_issue_moves_sc(frame):  # noqa: ANN001
    eve = MONTH + pd.offsets.MonthEnd(0) - pd.Timedelta(days=1)
    base = _month(frame, _hourly(), "SC")
    assert not np.array_equal(base, _month(frame, _hourly(from_=eve), "SC"))


# --------------------------------------------------------------------------- #
# 3. production, the arms' frames; 4. no cut column in P
# --------------------------------------------------------------------------- #


def test_p_is_production_and_the_arms_are_the_registered_frames(frame):  # noqa: ANN001
    snap = frame.copy()
    hourly = _hourly()
    pc = _plan_cols(frame)
    out = ex.run_arms(frame, FEATS, hourly, ("P", "SC"))
    prod = walk_forward(frame, FEATS, NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    fr = ex.frames(frame, hourly, ("SC", "SCl2", "SCV"), pc)
    pd.testing.assert_frame_equal(frame, snap, check_exact=True)
    days = pd.DatetimeIndex(frame["issue_date"].unique())
    sc = h107.attach_cut(frame, h107.cut_columns(hourly, days, lag_days=1))
    sc_raw = walk_forward(sc, [*FEATS, *ex.CUT_COLS], NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["SC"], sc_raw, check_exact=True)
    pd.testing.assert_frame_equal(fr["SC"], sc, check_exact=True)
    l2 = h107.attach_cut(frame, h107.cut_columns(hourly, days, lag_days=2))
    pd.testing.assert_frame_equal(fr["SCl2"], l2, check_exact=True)
    pd.testing.assert_frame_equal(fr["SCV"], plan.attach(sc, pc), check_exact=True)
    assert ex.feats(FEATS, "P") == FEATS
    assert ex.feats(FEATS, "SC3") == [*FEATS, *ex.CUT_COLS]
    assert ex.feats(FEATS, "SCV") == [*FEATS, *ex.CUT_COLS, *ex.PLAN_COLS]
    with pytest.raises(ValueError, match="plan"):
        ex.frames(frame, hourly, ("SCV",))


def test_a_production_cut_column_stops_the_study():
    ex.check_no_cut(FEATS)
    with pytest.raises(SystemExit, match="cut"):
        ex.check_no_cut([*FEATS, "cut_frac_7d"])


# --------------------------------------------------------------------------- #
# 5. network; gate; doc
# --------------------------------------------------------------------------- #


@pytest.fixture
def restore_network(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, getattr(socket, name))
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, getattr(socket.socket, name))
    monkeypatch.setattr(om, "load_or_fetch_year", om.load_or_fetch_year)


def test_describe_goes_through_the_guard_first(monkeypatch):  # noqa: ANN001
    class StopError(Exception):
        pass

    def stop() -> None:
        raise StopError

    monkeypatch.setattr(ex, "guard", stop)
    monkeypatch.setattr(ex, "run", lambda: pytest.fail("read data first"))
    monkeypatch.setattr(ex, "load_cut", lambda: pytest.fail("read data first"))
    with pytest.raises(StopError):
        ex.describe()


def test_the_guard_needs_offline_and_refuses_every_connection(
    restore_network,  # noqa: ANN001
    monkeypatch,  # noqa: ANN001
):
    monkeypatch.delenv("NEML_NWP_OFFLINE", raising=False)
    with pytest.raises(SystemExit, match="NEML_NWP_OFFLINE"):
        ex.guard()
    monkeypatch.setenv("NEML_NWP_OFFLINE", "1")
    ex.guard()
    with pytest.raises(RuntimeError, match="forbidden"):
        socket.create_connection(("ons-aws-prod-opendata.s3.amazonaws.com", 443))


def _cmp(lo: float, pt: float = 0.02) -> dict:
    t = [pt, lo, 0.05]
    return {
        "crps_1": t,
        "rmse": t,
        "crps95_2025": t,
        "crps95_2026": t,
        "rmse_2026": t,
    }


def _res(**over: dict) -> dict:
    cmp = {k: _cmp(0.01) for k in ex.PAIRS}
    cmp.update({k.replace("_", " "): v for k, v in over.items()})
    return {
        "cmp": cmp,
        "arms": {
            "SC": {"cover": 0.80, "pit_dev": 0.01},
            "P": {"cover": 0.80, "pit_dev": 0.01},
        },
        "equality": {"ok": True},
    }


def test_gate_items():
    g = ex.gate(_res())
    assert g["holds"] and g["family"] and g["label"] == "candidata"
    assert not ex.gate(_res(SC_vs_P=_cmp(0.0)))["items"]["1_vs_P"]
    assert not ex.gate(_res(SC_vs_SC1=_cmp(-0.001)))["items"]["2_month"]
    assert not ex.gate(_res(SC_vs_SC3=_cmp(-0.001)))["items"]["3_quarter"]
    assert not ex.gate(_res(SC_vs_P=_cmp(0.01, -0.001)))["items"]["4_2026"]
    r = _res()
    r["arms"]["SC"]["cover"] = 0.83
    assert not ex.gate(r)["items"]["6_calib"]
    r = _res()
    r["arms"]["SC"]["pit_dev"] = 0.0201
    assert not ex.gate(r)["items"]["6_calib"]
    r = _res()
    r["equality"]["ok"] = False
    g = ex.gate(r)
    assert not g["holds"] and g["label"] == "descritiva"


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
