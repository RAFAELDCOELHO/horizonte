"""H114a (docs/results/plants_ne_feature.md): the leakage tests the pre-registration
asks before any number (section "Vazamento", items 1-6).

1. the NE columns are the same issue's, by hand: q / NE capacity of the issue day;
   other issue days do not move them; a join on another issue day or another target
   time stops;
2. poisoning the future, zero tolerance: the realised after the production cut of D,
   the NWP and the NE columns of the issue days after D (to +1e3 and to -1e3) leave the
   attached NE columns and N's quantiles (raw, delivered, interval, dense grid) of every
   issue day <= D identical; from D-2 they move; a join reading D+1 is caught;
3. permanent red control: a walk-forward fitting its own month's targets is caught by 2;
4. placebo on the 3 NE columns only, by whole days of the same month;
5. P = the production plant walk-forward bit for bit; no fit sees a target of the
   scored month; N's fits carry the NE columns;
6. the gate holds only when every item holds.

Synthetic worlds only (H86's plant world); the real run reads the local caches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.operational import obs_cutoff

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import plants_ens_mos as h99  # noqa: E402
import plants_ne_feature as ex  # noqa: E402
import plants_obs_wind as pw  # noqa: E402
from sol_twostage import placebo_days  # noqa: E402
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
NE_CAP = 1000.0


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)




def _ne(frame: pd.DataFrame, seed: int = 5) -> pd.DataFrame:
    """A synthetic NE forecast of each (issue day, hour): the true wind at the target
    hour with less noise than the plant's NWP, as point in time as the NWP."""
    rng = np.random.default_rng(seed)
    true = _wind().reindex(pd.DatetimeIndex(frame["target_time"])).to_numpy()
    q50 = 100 * true + 20 * rng.normal(size=len(frame))
    out = frame[["issue_date", "hour", "target_time"]].copy()
    out["q0.1"], out["q0.5"], out["q0.9"] = 0.8 * q50, q50, 1.2 * q50
    return out.reset_index(drop=True)


def _cap(days: pd.Series) -> np.ndarray:
    """A capacity that changes with the issue day (catches a wrong day's capacity)."""
    return NE_CAP + pd.DatetimeIndex(days).day.to_numpy(float)


def _cols(frame: pd.DataFrame) -> pd.DataFrame:
    return ex.ne_columns(_ne(frame), _cap)


# --------------------------------------------------------------------------- #
# 1. the NE columns are the same issue's
# --------------------------------------------------------------------------- #


def test_the_ne_columns_are_q_over_the_issue_days_capacity_by_hand():
    frame = _frame(_wind())
    ne = _ne(frame)
    cols = ex.ne_columns(ne, _cap)
    row = 24 * 40 + 7  # issue day 2024-04-10, hour 7
    day = ne.loc[row, "issue_date"]
    assert cols.loc[row, "issue_date"] == day and cols.loc[row, "hour"] == 7
    for c, q in ex.NE_Q.items():
        assert cols.loc[row, c] == ne.loc[row, q] / (NE_CAP + day.day)
    # other issue days of the NE do not move D's columns
    other = ne["issue_date"] != day
    moved = ne.copy()
    moved.loc[other, Q3] = 1e6
    got = ex.ne_columns(moved, _cap)
    pd.testing.assert_frame_equal(got[~other.to_numpy()], cols[~other.to_numpy()])


def test_the_real_capacity_is_siga_eol_on_the_issue_day():
    import standard_metrics as sm

    days = pd.Series(pd.to_datetime(["2025-01-01", "2026-10-11"]))
    np.testing.assert_array_equal(ex.siga_eol(days), sm.siga_capacity(days, "eol"))
    assert (ex.siga_eol(days) > 20_000).all()


def test_a_missing_or_zero_capacity_and_duplicated_rows_stop():
    frame = _frame(_wind())
    ne = _ne(frame)
    with pytest.raises(ValueError, match="capacity"):
        ex.ne_columns(ne, lambda d: np.where(np.arange(len(d)) == 3, np.nan, 1.0))
    with pytest.raises(ValueError, match="duplicated"):
        ex.ne_columns(pd.concat([ne, ne.iloc[:1]]), _cap)


def test_attach_keeps_the_production_rows_and_leaves_a_missing_ne_row_nan():
    frame = _frame(_wind())
    cols = _cols(frame).iloc[24:]  # the first issue day has no NE forecast
    fn = ex.attach(frame, cols)
    assert fn.index.equals(frame.index)
    pd.testing.assert_frame_equal(fn[frame.columns], frame)
    assert fn.loc[frame.index[:24], ex.NE_COLS].isna().all().all()
    np.testing.assert_array_equal(
        fn.loc[frame.index[24:], ex.NE_COLS].to_numpy(float),
        cols[ex.NE_COLS].to_numpy(float),
    )


@pytest.mark.parametrize("shift", [1, -1])
def test_red_a_join_on_another_issue_day_is_caught(shift):
    frame = _frame(_wind())
    cols = _cols(frame)
    wrong = cols.assign(issue_date=cols["issue_date"] + pd.Timedelta(days=shift))
    with pytest.raises(RuntimeError, match="another target time"):
        ex.attach(frame, wrong)


def test_red_an_ne_row_with_another_target_time_stops():
    frame = _frame(_wind())
    cols = _cols(frame)
    cols.loc[100, "target_time"] = cols.loc[100, "target_time"] + pd.Timedelta(hours=1)
    with pytest.raises(RuntimeError, match="another target time"):
        ex.attach(frame, cols)


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future and the red control
# --------------------------------------------------------------------------- #


def _run_n(frame: pd.DataFrame, cols: pd.DataFrame) -> pd.DataFrame:
    raw = ex.raw_arms(frame, FEATS, PLANT, cols, ("N",))["N"]
    return h99.deliver(raw, PLANT, _member(frame), ex.W_PROD)


def _poisoned(
    start: pd.Timestamp, value: float = 1e3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both signs are used: one extreme can share the top (or bottom) leaf with a
    windy (or calm) real day, the pair cannot."""
    frame = _frame(_wind())
    cols = _cols(frame)
    frame.loc[frame["target_time"] > obs_cutoff(start), "y"] = CAP
    frame.loc[frame["issue_date"] > start.normalize(), WS] = value
    cols.loc[cols["issue_date"] > start.normalize(), ex.NE_COLS] = value
    return frame, cols


def _same_through(da: pd.DataFrame, db: pd.DataFrame, day: pd.Timestamp) -> bool:
    ra, rb = da.attrs["raw"], db.attrs["raw"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    same = all(
        np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
        for c in Q3
    )
    ka, kb = da["issue_date"] <= day, db["issue_date"] <= day
    for c in [*Q3, "conf_lo", "conf_hi"]:
        same &= np.array_equal(
            da.loc[ka, c].to_numpy(float), db.loc[kb, c].to_numpy(float), equal_nan=True
        )
    same &= np.array_equal(
        da.attrs["dense"][ka.to_numpy()],
        db.attrs["dense"][kb.to_numpy()],
        equal_nan=True,
    )
    return bool(same)


def _cols_same_through(a: tuple, b: tuple, day: pd.Timestamp) -> bool:
    """The attached NE columns of every issue day <= ``day`` (catches a join that
    reads a later issue day even where the model would not use it)."""
    fa, fb = ex.attach(*a), ex.attach(*b)
    ka, kb = fa["issue_date"] <= day, fb["issue_date"] <= day
    return np.array_equal(
        fa.loc[ka, ex.NE_COLS].to_numpy(float),
        fb.loc[kb, ex.NE_COLS].to_numpy(float),
        equal_nan=True,
    )


def _poison_check() -> tuple[bool, bool]:
    frame = _frame(_wind())
    world = (frame, _cols(frame))
    base = _run_n(*world)
    same = True
    for v in (1e3, -1e3):
        bad = _poisoned(D, v)
        same &= _cols_same_through(world, bad, D)
        same &= _same_through(base, _run_n(*bad), D)
    early = _poisoned(D - pd.Timedelta(days=2))
    moved = not _cols_same_through(world, early, D) and not _same_through(
        base, _run_n(*early), D
    )
    return bool(same), not moved


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, early = _poison_check()
    assert same
    assert not early


def test_red_a_join_reading_the_next_issue_day_is_caught_by_poisoning(monkeypatch):
    real = ex.attach

    def ahead(frame, cols):  # red: D gets the NE columns of D+1 (same hour)
        out = real(frame, cols)
        nxt = out.groupby("hour")[ex.NE_COLS].shift(-1)
        out[ex.NE_COLS] = nxt.fillna(out[ex.NE_COLS]).to_numpy(float)
        return out

    monkeypatch.setattr(ex, "attach", ahead)
    same, _ = _poison_check()
    assert not same


def test_red_control_a_walk_forward_fitting_its_own_month_is_caught(monkeypatch):
    def month_end(month):  # red: the training runs to the end of the scored month
        return obs_cutoff(month + pd.offsets.MonthBegin(1))

    monkeypatch.setattr(pw, "obs_cutoff", month_end)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 4-5. placebo, production intact, no fit of the scored month
# --------------------------------------------------------------------------- #


def test_the_placebo_moves_only_the_ne_columns_by_whole_days_within_the_month():
    frame = _frame(_wind())
    fn = ex.attach(frame, _cols(frame))
    plc = placebo_days(fn, ex.NE_COLS)
    other = [c for c in fn.columns if c not in ex.NE_COLS]
    pd.testing.assert_frame_equal(plc[other], fn[other])
    assert not np.array_equal(plc[ex.NE_COLS].to_numpy(), fn[ex.NE_COLS].to_numpy())
    key = fn.set_index(["issue_date", "hour"])[ex.NE_COLS]
    for day, rows in plc.groupby("issue_date"):
        donors = {
            d
            for d in fn["issue_date"].unique()
            if np.array_equal(
                key.loc[d].to_numpy(), rows.set_index("hour")[ex.NE_COLS].to_numpy()
            )
        }
        assert len(donors) == 1
        assert pd.Timestamp(donors.pop()).to_period("M") == day.to_period("M")


def test_p_is_the_production_plant_walk_forward_bit_for_bit():
    frame = _frame(_wind())
    mine = ex.raw_arms(frame, FEATS, PLANT, _cols(frame), ("P",))["P"]
    prod = pw.walk_forward(frame, FEATS, plant=PLANT)
    pd.testing.assert_frame_equal(mine, prod)


def test_no_fit_sees_a_target_of_the_scored_month(monkeypatch):
    seen = []
    real = pw.D1QuantileModel

    class Spy(real):
        def fit(self, train, **kw):
            seen.append(
                (train["issue_date"].min(), train["target_time"].max(), self.features)
            )
            return super().fit(train, **kw)

    monkeypatch.setattr(pw, "D1QuantileModel", Spy)
    frame = _frame(_wind())
    ex.raw_arms(frame, FEATS, PLANT, _cols(frame), ("N", "Np"))
    months = pd.date_range("2024-10-01", "2024-12-01", freq="MS")
    assert len(seen) == 2 * len(months)
    for (first, last, feats), month in zip(seen, [*months, *months], strict=True):
        assert first >= pd.Timestamp("2024-03-01")
        assert last <= obs_cutoff(month)
        assert set(ex.NE_COLS) <= set(feats)


def test_delivery_is_production_with_and_without_members():
    frame = _frame(_wind())
    raws = ex.raw_arms(frame, FEATS, PLANT, _cols(frame), ("P", "N"))
    members = _member(frame)
    out = ex.deliver_all(raws, PLANT, members)
    assert set(out) == {"P", "N", "P_L", "N_L"}
    ref = h99.deliver(raws["P"], PLANT, members, 0.8)
    pd.testing.assert_frame_equal(out["P"], ref)
    np.testing.assert_array_equal(out["P"].attrs["dense"], ref.attrs["dense"])
    alone = h99.deliver(raws["N"], PLANT, {}, 0.8)
    pd.testing.assert_frame_equal(out["N_L"], alone)


def test_the_standard_metrics_names_go_back_to_n():
    out = ex._rename_std(
        {
            "info": {"Q": "kept"},
            "todas": {
                "point": {"P": 1, "Q": 2, "Qp": 3},
                "ci": {"Q-P": 4, "Q-prog": 5, "Qp": 6},
            },
            "com": None,
        }
    )
    assert out["info"] == {"Q": "kept"} and out["com"] is None
    assert out["todas"]["point"] == {"P": 1, "N": 2, "Np": 3}
    assert out["todas"]["ci"] == {"N-P": 4, "N-prog": 5, "Np": 6}


# --------------------------------------------------------------------------- #
# 6. the gate
# --------------------------------------------------------------------------- #


def _cmp(g: float, lo: float, g26: float = 0.01, rmse: float = 0.01) -> dict:
    return {
        "crps95": [g, lo, g + 0.01],
        "crps95_2026": [g26, g26 - 0.01, g26 + 0.01],
        "rmse": [rmse, rmse - 0.01, rmse + 0.01],
        "rmse_2026": [rmse, rmse - 0.01, rmse + 0.01],
    }


def _results() -> tuple[dict, dict]:
    cell = {
        "cmp": {"N vs P": _cmp(0.02, 0.005), "N vs Np": _cmp(0.01, 0.001)},
        "arms": {"N": {"cover": 0.80}},
        "nan": dict.fromkeys(ex.NE_COLS, 0.0),
    }
    ctrl = {
        "cmp": {"N vs P": _cmp(0.001, -0.004)},
        "arms": {"N": {"cover": 0.80}},
        "nan": dict.fromkeys(ex.NE_COLS, 0.0),
    }
    return {ex.CELL: cell, ex.CONTROL: ctrl}, {p: {"ok": True} for p in ex.PLANTS}


def test_the_gate_holds_only_when_every_item_holds():
    assert ex.gate(*_results())["holds"]
    res, eq = _results()
    res[ex.CELL]["cmp"]["N vs P"] = _cmp(0.02, -0.001)
    assert ex.gate(res, eq)["items"]["1_crps"] is False
    res, eq = _results()
    res[ex.CELL]["cmp"]["N vs Np"] = _cmp(0.01, -0.001)
    assert not ex.gate(res, eq)["holds"]
    res, eq = _results()
    res[ex.CONTROL]["cmp"]["N vs P"] = _cmp(0.001, -0.006)
    assert ex.gate(res, eq)["items"]["6_control"] is False
    res, eq = _results()
    res[ex.CONTROL]["cmp"]["N vs P"] = _cmp(-0.0001, -0.003)
    assert ex.gate(res, eq)["items"]["6_control"] is False
    res, eq = _results()
    res[ex.CONTROL]["cmp"]["N vs P"] = _cmp(0.001, -0.004, rmse=-0.0001)
    assert ex.gate(res, eq)["items"]["6_control"] is False
    res, eq = _results()
    res[ex.CELL]["arms"]["N"]["cover"] = 0.84
    assert ex.gate(res, eq)["items"]["5_cover"] is False
    res, eq = _results()
    res[ex.CELL]["cmp"]["N vs P"] = _cmp(0.02, 0.005, g26=-0.001)
    assert ex.gate(res, eq)["items"]["3_2026"] is False
    res, eq = _results()
    res[ex.CELL]["cmp"]["N vs P"] = _cmp(0.02, 0.005, rmse=-0.001)
    assert ex.gate(res, eq)["items"]["4_rmse"] is False
    res, eq = _results()
    res[ex.CONTROL]["nan"][ex.NE_COLS[0]] = 0.031
    assert ex.gate(res, eq)["items"]["7_equality"] is False
    res, eq = _results()
    eq[ex.CELL]["ok"] = False
    assert not ex.gate(res, eq)["holds"]
