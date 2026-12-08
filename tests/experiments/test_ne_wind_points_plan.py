"""H100a (docs/results/ne_wind_points_plan.md): the leakage tests the pre-registration
asks before any number (section "Vazamento", items 1-6), on H82's synthetic world with
a synthetic regional index standing in for H50's.

1. poisoning the future, zero tolerance: the realised after the production cut of D,
   the NWP and the index after D and the plans from D+1 leave the 4 plan columns and
   AV's and AVB's quantiles of every issue day <= D identical; the plan of D changes
   them;
2. permanent red control: reading the plan of D+1 is caught by 1;
3. join: AV keeps the points frame's rows, order and index, the 4 columns are
   ``plan_columns``';
4. placebo: AVp shuffles only the 4 plan columns;
5. seeds and regularization: AVB is the 1/4 mean of R at seeds 0..3, AVR the seed-0
   member, identical seeds are flagged;
6. P is production and no fit sees the scored month; the inputs stay untouched.
Plus: NMAE against the ONS by cut state on hand-computed rows, the gate cells.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import operational_d1
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from models import d1

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "scripts"))

import ne_ensemble_control  # noqa: E402
import ne_wind_points_plan as ex  # noqa: E402
import plan_cut_state  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from ne_per_nwp import combine  # noqa: E402
from test_ne_wind_combo import DAY, D, _base, _make_dirs, _world  # noqa: E402

IDX = "idx_synthetic"


def _light(mp: pytest.MonkeyPatch) -> None:
    mp.setitem(d1._PARAMS, "n_estimators", 15)
    mp.setitem(d1._PARAMS, "num_leaves", 7)


@pytest.fixture(autouse=True)
def _light_each(monkeypatch: pytest.MonkeyPatch) -> None:
    _light(monkeypatch)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory) -> dict:  # noqa: ANN001
    root = tmp_path_factory.mktemp("plans")
    return {
        name: _make_dirs(root / name, start)
        for name, start in (("base", None), ("late", D + DAY), ("early", D))
    }


def _picker(mp: pytest.MonkeyPatch, dirs: dict):  # noqa: ANN202
    def pick(name: str) -> None:
        mp.setattr(plan_cut_state, "HIST_DIR", dirs[name][0])
        mp.setattr(plan_cut_state, "LIVE_DIR", dirs[name][1])

    pick("base")
    return pick


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch, dirs: dict):  # noqa: ANN001, ANN201
    return _picker(monkeypatch, dirs)


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


def _w(b: dict, *, idx_from: pd.Timestamp | None = None, **poison) -> ex.World:  # noqa: ANN003
    """H82's world; the points frame is its frame plus a regional index known at issue
    (the NWP mean plus noise), corrupted for issue days after ``idx_from``."""
    cw = _world(b, **poison)
    fa = cw.frame.copy()
    noise = np.random.default_rng(11).normal(size=len(fa))
    fa[IDX] = (
        fa[["nwp_wind_speed_100m_w1", "nwp_ifs_wind_speed_100m_w1"]].mean(axis=1)
        + noise
    )
    if idx_from is not None:
        fa.loc[(fa["issue_date"] > idx_from.normalize()).to_numpy(), IDX] = 1e3
    return ex.World(
        frame=cw.frame,
        feats=cw.feats,
        frame_a=fa,
        feats_a=[*cw.feats, IDX],
        capacity=cw.capacity,
        series=cw.series,
    )


# --------------------------------------------------------------------------- #
# 1-2. poisoning and the red control
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp, arm: str) -> dict[str, bool]:
    fa, fb = a["fav"], b["fav"]
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    res = {
        "plan": bool(
            np.array_equal(
                fa.loc[ma, ex.PLAN_COLS].to_numpy(float),
                fb.loc[mb, ex.PLAN_COLS].to_numpy(float),
                equal_nan=True,
            )
        )
    }
    ra, rb = a["raw"][arm], b["raw"][arm]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    same = ra[ka].index.equals(rb[kb].index)
    for c in ex.Q:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    da, db = a["arms"][arm], b["arms"][arm]
    for c in ("q0.5", "conf_lo", "conf_hi"):
        same &= np.array_equal(
            da.loc[ka, c].to_numpy(float), db.loc[kb, c].to_numpy(float), equal_nan=True
        )
    same &= np.array_equal(
        da.attrs["dense"][ka.to_numpy()],
        db.attrs["dense"][kb.to_numpy()],
        equal_nan=True,
    )
    res["quantiles"] = bool(same)
    return res


def _late(pick, b: dict) -> dict:  # noqa: ANN001
    pick("base")
    clean = ex.run(_w(b), arms=("AV", "AVB"))
    pick("late")
    late = ex.run(_w(b, idx_from=D, y_from=D, nwp_from=D), arms=("AV", "AVB"))
    return {a: _same_through(clean, late, D, a) for a in ("AV", "AVB")}


@pytest.fixture(scope="module")
def poisoned(base, dirs) -> tuple[dict, dict]:  # noqa: ANN001
    mp = pytest.MonkeyPatch()
    try:
        _light(mp)
        pick = _picker(mp, dirs)
        late = _late(pick, base)
        pick("base")
        clean = ex.run(_w(base), arms=("AV",))
        pick("early")
        early = ex.run(_w(base), arms=("AV",))
        return late, _same_through(clean, early, D, "AV")
    finally:
        mp.undo()


def test_poisoning_after_the_cut_changes_nothing_in_av_nor_avb(poisoned):  # noqa: ANN001
    late, _ = poisoned
    assert late == {
        "AV": {"plan": True, "quantiles": True},
        "AVB": {"plan": True, "quantiles": True},
    }


def test_poisoning_the_plan_of_d_changes_its_columns_and_av(poisoned):  # noqa: ANN001
    _, early = poisoned
    assert not early["plan"] and not early["quantiles"]


def test_red_control_reading_the_plan_of_d_plus_1_is_caught(use, monkeypatch, base):  # noqa: ANN001
    real = plan_cut_state.read_plan

    def leaky(day, source="hist"):  # the plan of D+1 dressed as the plan of D
        return real(day + DAY, source)

    monkeypatch.setattr(plan_cut_state, "read_plan", leaky)
    same = _late(use, base)["AV"]
    assert not (same["plan"] and same["quantiles"])  # caught by test 1


# --------------------------------------------------------------------------- #
# 3-4. join and placebo
# --------------------------------------------------------------------------- #


def test_join_keeps_the_points_frame_and_the_plan_columns(use, base):  # noqa: ANN001
    w = _w(base)
    fav, has = ex.plan_frame(w)
    assert fav.index.equals(w.frame_a.index)
    pd.testing.assert_frame_equal(fav[list(w.frame_a.columns)], w.frame_a)
    days = list(pd.DatetimeIndex(sorted(w.frame_a["issue_date"].unique())))
    cols, _ = plan_cut_state.plan_columns(days, {w.series.id: w.series})
    want = plan_cut_state.attach(w.frame_a, cols[w.series.id])
    pd.testing.assert_frame_equal(fav, want, check_exact=True)
    assert fav[ex.PLAN_COLS].notna().any().all() and has.any()


def test_placebo_shuffles_only_the_plan_columns(use, base, monkeypatch):  # noqa: ANN001
    calls: list[list[str]] = []
    real = ex.placebo_days

    def spy(rf, cols, seed=0):  # noqa: ANN001
        calls.append(list(cols))
        out = real(rf, cols, seed)
        keep = [c for c in rf.columns if c not in cols]
        pd.testing.assert_frame_equal(out[keep], rf[keep])
        assert not out[list(cols)].equals(rf[list(cols)])
        return out

    monkeypatch.setattr(ex, "placebo_days", spy)
    out = ex.run(_w(base), arms=("AV", "AVp"))
    assert calls == [ex.PLAN_COLS]
    assert not np.allclose(out["raw"]["AV"]["q0.5"], out["raw"]["AVp"]["q0.5"])


# --------------------------------------------------------------------------- #
# 5. seeds and regularization
# --------------------------------------------------------------------------- #


def test_avb_is_the_mean_of_r_at_four_seeds_and_avr_the_first(use, base, monkeypatch):  # noqa: ANN001
    seen: list[dict | None] = []
    real = ex.walk_forward_with

    def spy(frame, feats, params=None):  # noqa: ANN001
        seen.append(params)
        return real(frame, feats, params)

    monkeypatch.setattr(ex, "walk_forward_with", spy)
    out = ex.run(_w(base), arms=("AVR", "AVB"))
    assert seen == [{**ex.R_PARAMS, "random_state": k} for k in ex.SEEDS]
    assert ex.R_PARAMS == {"colsample_bytree": 0.7, "min_child_samples": 40}
    fav, _ = ex.plan_frame(_w(base))
    feats = [*_w(base).feats_a, *ex.PLAN_COLS]
    members = [
        ne_ensemble_control.walk_forward_with(
            fav, feats, {**ex.R_PARAMS, "random_state": k}
        )
        for k in ex.SEEDS
    ]
    want = combine([m[ex.Q].to_numpy(float) for m in members], [0.25] * 4)
    np.testing.assert_array_equal(out["raw"]["AVB"][ex.Q].to_numpy(float), want)
    pd.testing.assert_frame_equal(out["raw"]["AVR"], members[0], check_exact=True)
    assert out["seeds_identical"] is False


def test_red_control_identical_seeds_are_flagged(use, base, monkeypatch):  # noqa: ANN001
    monkeypatch.setattr(ex, "SEEDS", (0, 0, 0, 0))
    assert ex.run(_w(base), arms=("AVB",))["seeds_identical"] is True


# --------------------------------------------------------------------------- #
# 6. production, scored month, inputs
# --------------------------------------------------------------------------- #


def test_p_is_production_no_fit_sees_the_month_and_inputs_stay(use, base, monkeypatch):  # noqa: ANN001
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    w = _w(base)
    snap = (w.frame.copy(), w.frame_a.copy(), list(w.feats_a))
    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    out = ex.run(w, arms=("P", "AV"))
    monkeypatch.undo()
    _light(monkeypatch)
    prod = operational_d1.walk_forward(w.frame, w.feats, operational_d1.NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen) == 2 * len(months)
    for k, t in enumerate(seen):
        assert t < starts[k % len(months)]
    pd.testing.assert_frame_equal(w.frame, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(w.frame_a, snap[1], check_exact=True)
    assert w.feats_a == snap[2]


# --------------------------------------------------------------------------- #
# Standard metrics, gate, document
# --------------------------------------------------------------------------- #


def test_nmae_against_the_ons_by_cut_state_is_the_hand_value():
    n = 4
    tt = pd.date_range("2025-01-02", periods=n, freq="1h", tz=FORTALEZA_TZ)
    y = np.array([100.0, 200.0, 300.0, 400.0])
    q = {
        "P": [110, 220, 330, 440],
        "A": [100, 210, 300, 390],
        "AV": [90, 200, 310, 400],
        "AVB": [105, 195, 300, 400],
    }
    rows = {
        k: {"y": y, "q50": np.asarray(v, float), "target_time": tt}
        for k, v in q.items()
    }
    prog = pd.Series([100.0, 180.0, 300.0, 380.0], index=tt)
    cut = pd.Series([0.0, 50.0, 0.0, 50.0], index=tt)
    days = np.repeat(np.datetime64("2025-01-01"), n)
    import standard_metrics as sm

    real = sm.siga_capacity
    sm.siga_capacity = lambda t, tech: np.full(len(t), 1000.0)
    try:
        res = ex.standard(rows, days, (prog, cut))
    finally:
        sm.siga_capacity = real
    # AVB errors 5, 5, 0, 0 MW; ONS 0, 20, 0, 20; with cut = hours 1 and 3
    assert res["todas"]["point"]["AVB"]["nmae_cap"] == pytest.approx(10 / 4 / 1000)
    assert res["com"]["point"]["AVB"]["nmae_cap"] == pytest.approx(5 / 2 / 1000)
    assert res["com"]["point"]["prog"]["nmae_cap"] == pytest.approx(20 / 1000)
    assert res["sem"]["point"]["A"]["nmae_cap"] == pytest.approx(0.0)
    assert res["horas"] == {"com": 2, "sem": 2, "desconhecido": 0}


def _res() -> dict:
    ok = {"rmse": [0.02, 0.01, 0.03], "crps": [0.02, 0.01, 0.03]}
    pairs = {f"{a}_{r}": dict(ok) for a, r in ex.PAIRS}
    return {
        "pairs": pairs,
        "by_year": {yr: {k: dict(ok) for k in pairs} for yr in ("2025", "2026")},
        "holm": {"AV_A": 0, "AVB_AV": 1},
        "coverage": {"A": 0.8, "AV": 0.8, "AVB": 0.8},
        "pit_dev": {"A": 0.03, "AV": 0.03, "AVB": 0.03},
        "seeds_identical": False,
        "item6": {"AV_A": dict(ok), "AVB_A": dict(ok)},
    }


def test_gate_cells_and_labels():
    eq = {"ok": True}
    g = ex.gate(_res(), eq)
    assert g["holds_V"] and g["holds_B"] and g["label"].startswith("ne_points_plan_bag")
    r = _res()
    r["holm"]["AV_A"] = None
    g = ex.gate(r, eq)
    assert not g["holds_V"] and g["holds_B"] and g["label"] == "só B: registro novo"
    r = _res()
    r["pairs"]["AVB_AV"] = {"rmse": [0.0, -0.01, 0.01], "crps": [0.004, 0.001, 0.01]}
    g = ex.gate(r, eq)
    assert g["holds_V"] and not g["holds_B"] and g["label"] == "ne_points_plan (AV)"
    r = _res()
    r["pairs"]["AV_AVp"] = {"rmse": [0.01, 0.0, 0.02], "crps": [0.01, -0.001, 0.02]}
    assert not ex.gate(r, eq)["V"]["2_placebo"]
    r = _res()
    r["seeds_identical"] = True
    assert not ex.gate(r, eq)["B"]["5_seeds"]
    assert not ex.gate(_res(), {"ok": False})["holds_V"]


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
