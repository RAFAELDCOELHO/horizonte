"""H90a (docs/results/ne_ens_members.md): the leakage tests the pre-registration demands
before any number (section "Vazamento: testes exigidos antes de qualquer número").

1. right run: the 5 columns of issue day D come only from the 00 UTC run of D;
2. poisoning the future, zero tolerance: corrupting the realised and every NWP of runs
   and hours after the production cut of the first day D of a month leaves the columns
   and EG's quantiles (raw, interval, dense grid) of every issue day <= D identical;
   poisoning from D-2 changes them (not empty);
3. permanent red control: a version that reads the 00 UTC run of D+1 is caught by 2;
4. member by member, sites together: the columns are statistics of the curve applied to
   each member with the three sites of the same member; the curve of the mean wind, or
   members shuffled between sites, fail;
5. cross-fitting: corrupting the labels of block k leaves block k's training columns
   unchanged (the others and the scored month move); the curve of all rows fails;
6. the models never see the scored month, and production stays intact.

Synthetic world only; the real run reads the local caches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import operational_d1
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from models import d1
from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import ne_ens_members as ex  # noqa: E402
import ne_ifs_ens as h76  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from test_ne_ifs_ens import D, _base, _ensemble, _keys, _poisoned, _world  # noqa: E402

DAY = pd.Timestamp("2024-07-10")
MONTH = pd.Timestamp("2024-11-01")


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)
    monkeypatch.setitem(ex.CURVE_PARAMS, "n_estimators", 20)
    monkeypatch.setitem(ex.CURVE_PARAMS, "min_child_samples", 50)


def _winds(raw: pd.DataFrame, days: list[pd.Timestamp]) -> np.ndarray:
    return ex.member_winds(ex.member_speeds(raw), _keys(days))


# --------------------------------------------------------------------------- #
# 1. the right run
# --------------------------------------------------------------------------- #


def test_member_winds_come_only_from_the_00utc_run_of_d():
    raw = _ensemble(_base())
    base = _winds(raw, [DAY])
    assert np.isfinite(base).all() and base.shape == (24, 3, 6)
    other = raw.copy()
    other.loc[other["init_time"] != DAY, ["u", "v"]] *= np.float32(3.0)
    np.testing.assert_array_equal(_winds(other, [DAY]), base)
    out = raw.copy()
    out.loc[(out["init_time"] == DAY) & out["lead_h"].isin([24, 54]), ["u", "v"]] *= (
        np.float32(3.0)
    )
    np.testing.assert_array_equal(_winds(out, [DAY]), base)
    inn = raw.copy()
    inn.loc[(inn["init_time"] == DAY) & (inn["lead_h"] == 51), ["u", "v"]] *= (
        np.float32(3.0)
    )
    moved = _winds(inn, [DAY])
    changed = [h for h in range(24) if not np.array_equal(moved[h], base[h])]
    assert changed == [22, 23]
    # the same interpolated winds as H76's statistics are computed from
    speeds = h76.member_speeds(raw)
    np.testing.assert_array_equal(base[5], h76.interpolate(speeds[DAY], 27 + 5))


def test_absent_run_leaves_nan_and_never_borrows_another():
    raw = _ensemble(_base())
    got = _winds(raw[raw["init_time"] != DAY], [DAY, DAY + pd.Timedelta(days=1)])
    assert np.isnan(got[:24]).all() and np.isfinite(got[24:]).all()


def test_reading_a_run_after_00utc_of_d_raises(monkeypatch):
    monkeypatch.setattr(ex, "run_for", lambda day: day + pd.Timedelta(days=1))
    with pytest.raises(LeakageError):
        _winds(_ensemble(_base()), [DAY])


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future (zero tolerance) and the permanent red control
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp) -> bool:
    fa, fb = a["fe"], b["fe"]
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    cols = [*ex.ENS_COLS, *ex.MOS_COLS]
    same = np.array_equal(
        fa.loc[ma, cols].to_numpy(float),
        fb.loc[mb, cols].to_numpy(float),
        equal_nan=True,
    )
    ra, rb = a["raw"]["EG"], b["raw"]["EG"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    same &= ra[ka].index.equals(rb[kb].index)
    for c in ex.Q:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    da, db = a["arms"]["EG"], b["arms"]["EG"]
    for c in ("q0.5", "conf_lo", "conf_hi"):
        same &= np.array_equal(
            da.loc[ka, c].to_numpy(float), db.loc[kb, c].to_numpy(float), equal_nan=True
        )
    same &= np.array_equal(
        da.attrs["dense"][ka.to_numpy()],
        db.attrs["dense"][kb.to_numpy()],
        equal_nan=True,
    )
    return bool(same)


def _poison_check() -> tuple[bool, bool]:
    b = _base()
    base = ex.run(_world(b), arms=("EG",))
    assert (
        np.isfinite(base["fe"].loc[base["fe"]["issue_date"] == D, ex.MOS_COLS])
        .all()
        .all()
    )
    same = _same_through(base, ex.run(_poisoned(b, D), arms=("EG",)), D)
    early = _same_through(
        base, ex.run(_poisoned(b, D - pd.Timedelta(days=2)), arms=("EG",)), D
    )
    return same, early


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, same_early = _poison_check()
    assert same
    assert not same_early


def test_red_control_reading_the_run_of_d_plus_1_is_caught(monkeypatch):
    real = ex.member_speeds

    def leaky(raw):  # the run of D+1 dressed as the run of D
        return {t - pd.Timedelta(days=1): a for t, a in real(raw).items()}

    monkeypatch.setattr(ex, "member_speeds", leaky)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 4. member by member, the three sites of the same member together
# --------------------------------------------------------------------------- #


class _Curve:
    """A known non-linear curve with a site interaction: w_f * w_m + w_c."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x[:, 0] * x[:, 1] + x[:, 2]


def _member_case() -> tuple[np.ndarray, np.ndarray]:
    # one row, two members: member 0 strong in Fortaleza and Mossoro, member 1 weak
    w = np.array([[[8.0, 2.0], [8.0, 2.0], [1.0, 3.0]]])  # [row, site, member]
    return w, np.array([5])


def _check_members(g: np.ndarray) -> None:
    st = ex.mos_stats(g)[0]
    # member 0: 8 * 8 + 1 = 65; member 1: 2 * 2 + 3 = 7
    assert st[0] == pytest.approx(36.0)
    assert st[2] == pytest.approx(36.0)
    assert st[4] == pytest.approx(29.0)
    assert st[1] == pytest.approx(7 + 0.1 * 58)


def test_curve_is_applied_to_each_member_with_its_own_sites():
    w, hour = _member_case()
    _check_members(ex.curve_members(_Curve(), w, hour))


def test_curve_of_the_mean_wind_fails_the_member_test():
    w, hour = _member_case()
    mean = np.repeat(w.mean(axis=2, keepdims=True), 2, axis=2)
    with pytest.raises(AssertionError):
        _check_members(ex.curve_members(_Curve(), mean, hour))


def test_members_shuffled_between_sites_fail_the_member_test():
    w, hour = _member_case()
    shuffled = w.copy()
    shuffled[:, 1, :] = shuffled[:, 1, ::-1]  # Mossoro's members swapped
    with pytest.raises(AssertionError):
        _check_members(ex.curve_members(_Curve(), shuffled, hour))


def test_design_keeps_member_and_hour_alignment():
    w = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    x = ex._design(w, np.array([7, 9]))
    assert x.shape == (8, 4)
    np.testing.assert_array_equal(x[5], [w[1, 0, 1], w[1, 1, 1], w[1, 2, 1], 9])


# --------------------------------------------------------------------------- #
# 5. cross-fitting
# --------------------------------------------------------------------------- #


def _month_world() -> tuple[pd.DataFrame, np.ndarray]:
    world = _world(_base())
    speeds = ex.member_speeds(world.raw)
    return world.frame, ex.member_winds(speeds, world.frame)


def _blocks_of(frame: pd.DataFrame, wind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cutoff = obs_cutoff(MONTH)
    train = (
        (frame["issue_date"] >= operational_d1.NWP_TRAIN_START)
        & (frame["target_time"] <= cutoff)
    ).to_numpy()
    fit = train & np.isfinite(wind).all(axis=(1, 2)) & frame["y"].notna().to_numpy()
    days = np.sort(frame.loc[fit, "issue_date"].unique())
    return train & np.isfinite(wind).all(axis=(1, 2)), np.array_split(days, ex.K_FOLDS)


def _cross_fit_check(columns=None) -> tuple[bool, bool, bool]:  # noqa: ANN001
    columns = columns or ex.month_columns
    frame, wind = _month_world()
    base, _ = columns(frame, wind, MONTH)
    train, blocks = _blocks_of(frame, wind)
    k = blocks[2]
    poisoned = frame.copy()
    in_k = poisoned["issue_date"].isin(k).to_numpy()
    poisoned.loc[in_k, "y"] = poisoned.loc[in_k, "y"] * 50 + 1e4
    got, _ = columns(poisoned, wind, MONTH)
    own = train & in_k
    others = train & ~in_k
    test = (frame["issue_date"].dt.to_period("M") == MONTH.to_period("M")).to_numpy()
    return (
        bool(np.array_equal(got[own], base[own])),
        bool(not np.allclose(got[others], base[others], equal_nan=True)),
        bool(not np.allclose(got[test], base[test], equal_nan=True)),
    )


def test_cross_fitting_keeps_each_blocks_labels_out_of_its_own_columns():
    own_same, others_move, test_moves = _cross_fit_check()
    assert own_same and others_move and test_moves


def test_red_control_the_curve_of_all_rows_on_training_rows_is_caught(monkeypatch):
    real = ex.month_columns

    def all_rows(frame, wind, month):  # red: training rows from the curve of all rows
        cols, diag = real(frame, wind, month)
        cutoff = obs_cutoff(month)
        train = (
            (frame["issue_date"] >= operational_d1.NWP_TRAIN_START)
            & (frame["target_time"] <= cutoff)
        ).to_numpy() & np.isfinite(wind).all(axis=(1, 2))
        fit = train & frame["y"].notna().to_numpy()
        hour = frame["hour"].to_numpy(int)
        target = (frame["y"] / frame["scale"]).to_numpy(float)
        curve = ex.fit_curve(wind[fit], hour[fit], target[fit])
        cols[train] = ex.mos_stats(ex.curve_members(curve, wind[train], hour[train]))
        return cols, diag

    monkeypatch.setattr(ex, "month_columns", all_rows)
    own_same, _, _ = _cross_fit_check(ex.month_columns)
    assert not own_same


def test_columns_are_nan_outside_training_and_scored_rows():
    frame, wind = _month_world()
    cols, diag = ex.month_columns(frame, wind, MONTH)
    test = (frame["issue_date"].dt.to_period("M") == MONTH.to_period("M")).to_numpy()
    after = (frame["issue_date"] > MONTH + pd.offsets.MonthEnd(0)).to_numpy()
    assert np.isnan(cols[after]).all()
    assert np.isfinite(cols[test]).all()
    assert diag["fit_rows"] > 0 and np.isfinite(diag["rmse_oof"])
    # statistics are ordered as registered
    fin = np.isfinite(cols).all(axis=1)
    assert (cols[fin, 1] <= cols[fin, 2]).all() and (cols[fin, 2] <= cols[fin, 3]).all()


# --------------------------------------------------------------------------- #
# 6. the models never see the scored month; production intact; placebo
# --------------------------------------------------------------------------- #


def test_fits_only_see_targets_before_the_month(monkeypatch):
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    ex.run(_world(_base()), arms=("P", "E", "G"))
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen) == 3 * len(months)
    for arm in range(3):
        for i, start in enumerate(starts):
            assert seen[arm * len(months) + i] < start


def test_p_and_e_are_production_and_h76_and_inputs_stay_untouched():
    world = _world(_base())
    snap = (world.frame.copy(), world.raw.copy(), list(world.feats))
    out = ex.run(world, arms=("P", "E"))
    prod = operational_d1.walk_forward(
        world.frame, world.feats, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    e76 = h76.run(world, arms=("E",))["raw"]["E"]
    pd.testing.assert_frame_equal(out["raw"]["E"], e76, check_exact=True)
    pd.testing.assert_frame_equal(world.frame, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(world.raw, snap[1], check_exact=True)
    assert world.feats == snap[2]


def test_placebo_shuffles_only_the_mos_columns(monkeypatch):
    calls: list[list[str]] = []
    real = ex.placebo_days

    def spy(rf, cols, seed=0):  # noqa: ANN001
        calls.append(list(cols))
        out = real(rf, cols, seed)
        keep = [c for c in rf.columns if c not in cols]
        pd.testing.assert_frame_equal(out[keep], rf[keep])
        return out

    monkeypatch.setattr(ex, "placebo_days", spy)
    out = ex.run(_world(_base()), arms=("EG", "EGp"))
    assert calls and all(c == ex.MOS_COLS for c in calls)
    assert not np.allclose(
        out["raw"]["EG"]["q0.5"].to_numpy(), out["raw"]["EGp"]["q0.5"].to_numpy()
    )


def test_equality_is_bit_for_bit(tmp_path, monkeypatch):
    keys = pd.DataFrame(
        {"issue_date": pd.to_datetime(["2025-01-01"] * 2), "hour": [0, 1]}
    )
    p = keys.assign(**{q: [1.0, 2.0] for q in ex.Q})
    e = keys.assign(**{"q0.5": [3.0, 4.0]})
    p.to_parquet(tmp_path / "p.parquet")
    e.to_parquet(tmp_path / "e.parquet")
    monkeypatch.setattr(ex, "CACHE_P", tmp_path / "p.parquet")
    monkeypatch.setattr(ex, "H76_ARM_E", tmp_path / "e.parquet")
    assert ex.equality(p, e)["ok"]
    bad = e.copy()
    bad.loc[1, "q0.5"] += 1e-9
    assert not ex.equality(p, bad)["ok"]
    assert not ex.equality(p.iloc[:1], e)["ok"]


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)


def test_result_goes_between_the_registration_and_the_deviation(tmp_path, monkeypatch):
    doc = tmp_path / "doc.md"
    doc.write_text(ex.DOC.read_text())
    monkeypatch.setattr(ex, "DOC", doc)
    ex.write_result("## Resultado\n\nprimeiro-resultado-h90\n")
    text = doc.read_text()
    assert prereg_sha(text).startswith(ex.PREREG_SHA)
    heads = [line for line in text.splitlines() if line.startswith("## ")]
    assert heads[:3] == ["## Pré-registro", "## Resultado", "## Desvio do pré-registro"]
    ex.write_result("## Resultado\n\nsegundo-resultado-h90\n")  # replaced, not appended
    again = doc.read_text()
    assert again.count("## Resultado\n") == 1 and "segundo-resultado-h90" in again
    assert "primeiro-resultado-h90" not in again
