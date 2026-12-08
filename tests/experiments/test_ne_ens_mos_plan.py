"""H96a (docs/results/ne_ens_mos_plan.md): the leakage tests the pre-registration asks
before any number (section "Vazamento: testes exigidos antes de qualquer número").

1. poisoning the future of the three sources at once, zero tolerance: the realised
   after the production cut, every NWP and IFS ENS run of issue days after D and every
   plan from D+1 leave the 21 columns and EGV's quantiles of every issue day <= D
   identical; poisoning the IFS ENS from D-2, or the plan of D, changes them;
2. red controls per source: reading the 00 UTC run of D+1, or the plan of D+1, is caught
3. join: the rows, order and index are the production frame's, each source's columns
   are its own constructor's;
4. placebos: EGVp shuffles only the 4 plan columns, EGVm only the 5 ``mos_*``;
5. the models never see the scored month; P is production, EG is H90a's and EV is
   H82a's, bit for bit; the inputs stay untouched.
Plus: the NMAE against the ONS by cut state on hand-computed rows, the gate items.

Synthetic world only (H82's, imported); the real run reads the local caches.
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

import ne_ens_members  # noqa: E402
import ne_ens_mos_plan as ex  # noqa: E402
import ne_ifs_ens  # noqa: E402
import plan_cut_state  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from test_ne_wind_combo import DAY, D, _base, _make_dirs, _world  # noqa: E402


def _light(mp: pytest.MonkeyPatch) -> None:
    mp.setitem(d1._PARAMS, "n_estimators", 15)
    mp.setitem(d1._PARAMS, "num_leaves", 7)
    mp.setitem(ne_ens_members.CURVE_PARAMS, "n_estimators", 20)
    mp.setitem(ne_ens_members.CURVE_PARAMS, "min_child_samples", 50)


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


# --------------------------------------------------------------------------- #
# 1-2. poisoning the future of the three sources; red controls
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp) -> dict[str, bool]:
    fa, fb = a["fe"], b["fe"]
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    res = {
        name: bool(
            np.array_equal(
                fa.loc[ma, cols].to_numpy(float),
                fb.loc[mb, cols].to_numpy(float),
                equal_nan=True,
            )
        )
        for name, cols in (
            ("ens", ex.ENS_COLS),
            ("mos", ex.MOS_COLS),
            ("plan", ex.PLAN_COLS),
        )
    }
    ra, rb = a["raw"]["EGV"], b["raw"]["EGV"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    same = ra[ka].index.equals(rb[kb].index)
    for c in ne_ifs_ens.Q:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    da, db = a["arms"]["EGV"], b["arms"]["EGV"]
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


def _egv(pick, plans: str, b: dict, **poison) -> dict:  # noqa: ANN001, ANN003
    pick(plans)
    return ex.run(_world(b, **poison), arms=("EGV",))


def _late(pick, b: dict) -> dict[str, bool]:  # noqa: ANN001
    clean = _egv(pick, "base", b)
    late = _egv(pick, "late", b, y_from=D, nwp_from=D, ens_from=D)
    return _same_through(clean, late, D)


@pytest.fixture(scope="module")
def poisoned(base, dirs) -> tuple[dict, dict, dict]:  # noqa: ANN001
    mp = pytest.MonkeyPatch()
    try:
        _light(mp)
        pick = _picker(mp, dirs)
        clean = _egv(pick, "base", base)
        late = _egv(pick, "late", base, y_from=D, nwp_from=D, ens_from=D)
        early_ens = _egv(pick, "base", base, ens_from=D - 2 * DAY)
        early_plan = _egv(pick, "early", base)
        return (
            _same_through(clean, late, D),
            _same_through(clean, early_ens, D),
            _same_through(clean, early_plan, D),
        )
    finally:
        mp.undo()


def test_poisoning_after_the_cut_changes_nothing_in_the_21_columns_nor_in_egv(poisoned):  # noqa: ANN001
    late, _, _ = poisoned
    assert late == {"ens": True, "mos": True, "plan": True, "quantiles": True}


def test_poisoning_the_ifs_ens_from_d_minus_2_changes_its_columns_and_egv(poisoned):  # noqa: ANN001
    _, early, _ = poisoned
    assert not early["ens"] and not early["mos"] and early["plan"]
    assert not early["quantiles"]


def test_poisoning_the_plan_of_d_changes_its_columns_and_egv(poisoned):  # noqa: ANN001
    _, _, early = poisoned
    assert not early["plan"] and early["ens"] and early["mos"]
    assert not early["quantiles"]


def test_red_control_reading_the_00utc_run_of_d_plus_1_is_caught(
    use, monkeypatch, base
):  # noqa: ANN001
    real = ne_ifs_ens.member_speeds

    def leaky(raw):  # the run of D+1 dressed as the run of D
        return {t - DAY: a for t, a in real(raw).items()}

    monkeypatch.setattr(ne_ifs_ens, "member_speeds", leaky)
    same = _late(use, base)
    assert not (same["ens"] and same["mos"] and same["quantiles"])


def test_red_control_reading_the_plan_of_d_plus_1_is_caught(use, monkeypatch, base):  # noqa: ANN001
    real = plan_cut_state.read_plan

    def leaky(day, source="hist"):  # the plan of D+1 dressed as the plan of D
        return real(day + DAY, source)

    monkeypatch.setattr(plan_cut_state, "read_plan", leaky)
    same = _late(use, base)
    assert not same["plan"] and not same["quantiles"]


# --------------------------------------------------------------------------- #
# 3. join; 4. placebos
# --------------------------------------------------------------------------- #


def test_join_keeps_the_frame_and_each_sources_own_columns(use, base):  # noqa: ANN001
    world = _world(base)
    out = ex.run(world, arms=("EG",))
    fe = out["fe"]
    assert fe.index.equals(world.frame.index)
    assert list(fe.columns) == [
        *world.frame.columns,
        *ex.ENS_COLS,
        *ex.PLAN_COLS,
        *ex.MOS_COLS,
    ]
    e, p, _ = ex.combo.source_columns(world)
    want = ex.combo.combine(world.frame, e, p)
    pd.testing.assert_frame_equal(
        fe[want.columns], want, check_exact=True, check_dtype=False
    )
    month = pd.Timestamp("2024-12-01")
    wind = ne_ens_members.member_winds(ne_ifs_ens.member_speeds(world.raw), world.frame)
    cols, _ = ne_ens_members.month_columns(want, wind, month)
    sel = (fe["issue_date"].dt.to_period("M") == month.to_period("M")).to_numpy()
    np.testing.assert_array_equal(fe.loc[sel, ex.MOS_COLS].to_numpy(float), cols[sel])


def test_placebos_shuffle_only_their_own_columns(use, base, monkeypatch):  # noqa: ANN001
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
    out = ex.run(_world(base), arms=("EGV", "EGVp", "EGVm"))
    assert calls and set(map(tuple, calls)) == {
        tuple(ex.PLAN_COLS),
        tuple(ex.MOS_COLS),
    }
    for k in ("EGVp", "EGVm"):
        assert not np.allclose(
            out["raw"]["EGV"]["q0.5"].to_numpy(), out["raw"][k]["q0.5"].to_numpy()
        )


# --------------------------------------------------------------------------- #
# 5. scored month, production, H90a and H82a, inputs
# --------------------------------------------------------------------------- #


def test_fits_only_see_targets_before_the_month(use, base, monkeypatch):  # noqa: ANN001
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    ex.run(_world(base), arms=("P", "EV", "EGV"))
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen) == 3 * len(months)
    for arm in range(3):
        for i, start in enumerate(starts):
            assert seen[arm * len(months) + i] < start


def test_p_eg_ev_are_production_h90a_and_h82a_and_inputs_stay(use, base):  # noqa: ANN001
    world = _world(base)
    snap = (world.frame.copy(), world.raw.copy(), list(world.feats))
    out = ex.run(world, arms=("P", "EG", "EV"))
    prod = operational_d1.walk_forward(
        world.frame, world.feats, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    w76 = ne_ifs_ens.World(
        frame=world.frame, feats=world.feats, raw=world.raw, capacity=world.capacity
    )
    eg90 = ne_ens_members.run(w76, arms=("EG",))["raw"]["EG"]
    cols = [c for c in eg90.columns if c in out["raw"]["EG"].columns]
    assert set(eg90.columns) - set(cols) == set()
    pd.testing.assert_frame_equal(out["raw"]["EG"][cols], eg90, check_exact=True)
    ev82 = ex.combo.run(world, arms=("EV",))["raw"]["EV"]
    pd.testing.assert_frame_equal(out["raw"]["EV"], ev82, check_exact=True)
    pd.testing.assert_frame_equal(world.frame, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(world.raw, snap[1], check_exact=True)
    assert world.feats == snap[2]


# --------------------------------------------------------------------------- #
# Standard metrics against the ONS, gate, document
# --------------------------------------------------------------------------- #


def test_nmae_against_the_ons_by_cut_state_is_the_hand_value():
    n = 4
    tt = pd.date_range("2025-01-02", periods=n, freq="1h", tz=FORTALEZA_TZ)
    arm = pd.DataFrame(
        {
            "issue_date": pd.Timestamp("2025-01-01"),
            "target_time": tt,
            "y": [100.0, 200.0, 300.0, 400.0],
        }
    )
    q = {
        "P": [110, 220, 330, 440],
        "EG": [100, 210, 300, 390],
        "EV": [90, 200, 310, 400],
        "EGV": [105, 195, 300, 400],
    }
    arms = {k: arm.assign(**{"q0.5": np.asarray(v, float)}) for k, v in q.items()}
    prog = pd.Series([100.0, 180.0, 300.0, 380.0], index=tt)
    cut = pd.Series([0.0, 50.0, 0.0, 50.0], index=tt)  # hours 1 and 3 cut > 1 % of 1000
    rows = ex.ons_rows(arms, np.ones(n, bool), prog, cut, np.full(n, 1000.0))
    assert list(rows["cut_state"]) == ["sem", "com", "sem", "com"]
    res = ex.vs_ons(rows)
    # EGV errors 5, 5, 0, 0 MW; ONS 0, 20, 0, 20 MW; capacity 1000 MW
    assert res["todas"]["point"]["EGV"]["nmae_cap"] == pytest.approx(10 / 4 / 1000)
    assert res["com"]["point"]["EGV"]["nmae_cap"] == pytest.approx(5 / 2 / 1000)
    assert res["com"]["point"]["prog"]["nmae_cap"] == pytest.approx(20 / 1000)
    assert res["sem"]["point"]["prog"]["nmae_cap"] == pytest.approx(0.0)
    assert res["sem"]["point"]["P"]["nmae_cap"] == pytest.approx((10 + 30) / 2 / 1000)
    assert res["horas"] == {"com": 2, "sem": 2, "desconhecido": 0}


def _res(**over) -> dict:  # noqa: ANN003
    ok = {"rmse": [0.02, 0.01, 0.03], "crps": [0.02, 0.01, 0.03]}
    pairs = {f"{a}_{r}": ok for a, r in ex.PAIRS}
    by = {yr: {f"{a}_{r}": ok for a, r in ex.PAIRS} for yr in ("2025", "2026")}
    res = {
        "pairs": pairs,
        "by_year": by,
        "coverage": {"EGV": 0.80},
        "pit_dev": {"EGV": 0.03, "P": 0.03},
        "item6": {f"EGV_{r}": ok for r in ("EG", "EV", "P")},
    }
    for k, v in over.items():
        res["pairs"][k] = v
    return res


def test_gate_holds_and_each_item_flips():
    eq = {"ok": True}
    assert ex.gate(_res(), eq)["holds"] and ex.gate(_res(), eq)["family"]
    weak = {"rmse": [0.02, 0.01, 0.03], "crps": [0.005, 0.001, 0.01]}
    g = ex.gate(_res(EGV_EG=weak), eq)
    assert not g["items"]["1_crps_vs_EG"] and not g["holds"]
    zero = {"rmse": [0.02, 0.01, 0.03], "crps": [0.01, -0.001, 0.02]}
    for key, item in (
        ("EGV_EV", "2_vs_EV"),
        ("EGV_EGVp", "3_placebo_plan"),
        ("EGV_EGVm", "4_placebo_mos"),
    ):
        assert not ex.gate(_res(**{key: zero}), eq)["items"][item]
    assert not ex.gate(_res(), {"ok": False})["holds"]
    years = _res()
    years["by_year"]["2025"]["EGV_EG"] = {
        "rmse": [0.0] * 3,
        "crps": [-0.001, -0.01, 0.01],
    }
    assert not ex.gate(years, eq)["items"]["5_years"]
    rmse = {"rmse": [-0.001, -0.01, 0.01], "crps": [0.02, 0.01, 0.03]}
    assert not ex.gate(_res(EGV_EV=rmse), eq)["items"]["6_rmse"]
    cov = _res()
    cov["coverage"]["EGV"] = 0.84
    assert not ex.gate(cov, eq)["items"]["7_calib"]


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
