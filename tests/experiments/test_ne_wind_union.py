"""H97a (docs/results/ne_wind_union.md): the tests the pre-registration demands before
any number (section "Vazamento: testes exigidos antes de qualquer número").

1. poisoning the future, zero tolerance: the realised after the production cut of the
   first day D of a month, every deterministic NWP and regional index of the issue days
   after D and the ensemble runs after 00 UTC of D leave the 26 new columns and EGA's
   quantiles (raw, interval, dense grid) of every issue day <= D identical; poisoning
   from D-2 changes them (not empty);
2. permanent red control: reading the 00 UTC run of D+1 is caught by 1;
3. equalities: P, A and EG are their records' code bit for bit, the union loop without
   the indices on the production frame is H90's EG, and the equality checks refuse
   1e-9 and a missing row;
4. the placebo moves exactly the 17 ensemble columns and changes the forecast;
5. the fits never see the scored month, and the inputs stay untouched.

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
from models import d1

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import ne_ens_members as h90  # noqa: E402
import ne_wind_union as ex  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from test_ne_ifs_ens import D, _base, _poisoned, _world  # noqa: E402

IDX = ["nwp_wind_speed_100m_idx_a", "nwp_wind_speed_100m_idx_b"]
NEW = [*IDX, *ex.ENSEMBLE_COLS]


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)
    monkeypatch.setitem(h90.CURVE_PARAMS, "n_estimators", 20)
    monkeypatch.setitem(h90.CURVE_PARAMS, "min_child_samples", 50)


def _union(b: dict, world, poison_after: pd.Timestamp | None = None) -> ex.Union:  # noqa: ANN001
    """The points frame: production's rows minus three training days (a stand-in for
    ``drop_nwp_gaps``), plus two regional indices known at issue (corrupted for issue
    days after ``poison_after``)."""
    gap = pd.date_range("2024-05-03", "2024-05-05")
    fa = world.frame[~world.frame["issue_date"].isin(gap)].reset_index(drop=True)
    true = b["wind"].reindex(pd.DatetimeIndex(fa["target_time"])).to_numpy()
    noise = np.random.default_rng(11).normal(size=(len(fa), 2))
    fa[IDX[0]] = 1.1 * true + 0.6 * noise[:, 0]
    fa[IDX[1]] = 0.9 * true + 0.8 * noise[:, 1]
    if poison_after is not None:
        fa.loc[(fa["issue_date"] > poison_after).to_numpy(), IDX] = 1e3
    return ex.Union(world=world, frame_a=fa, feats_a=[*world.feats, *IDX])


def _clean() -> ex.Union:
    b = _base()
    return _union(b, _world(b))


def _dirty(start: pd.Timestamp) -> ex.Union:
    b = _base()
    return _union(b, _poisoned(b, start), poison_after=start.normalize())


# --------------------------------------------------------------------------- #
# 1-2. poisoning the future (zero tolerance) and the permanent red control
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp) -> bool:
    fa, fb = a["fe"], b["fe"]
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    same = np.array_equal(
        fa.loc[ma, NEW].to_numpy(float), fb.loc[mb, NEW].to_numpy(float), equal_nan=True
    )
    ra, rb = a["raw"]["EGA"], b["raw"]["EGA"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    same &= ra[ka].index.equals(rb[kb].index)
    for c in ex.Q:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    da, db = a["arms"]["EGA"], b["arms"]["EGA"]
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
    base = ex.run(_clean(), arms=("EGA",))
    fe = base["fe"]
    assert np.isfinite(fe.loc[fe["issue_date"] == D, NEW]).all().all()
    same = _same_through(base, ex.run(_dirty(D), arms=("EGA",)), D)
    early = _same_through(
        base, ex.run(_dirty(D - pd.Timedelta(days=2)), arms=("EGA",)), D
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
# 3. equalities
# --------------------------------------------------------------------------- #


def test_p_a_and_eg_are_their_records_code_bit_for_bit():
    u = _clean()
    w = u.world
    out = ex.run(u, arms=("P", "A", "EG"))
    start = operational_d1.NWP_TRAIN_START
    prod = operational_d1.walk_forward(w.frame, w.feats, start)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    a = operational_d1.walk_forward(u.frame_a, u.feats_a, start)
    pd.testing.assert_frame_equal(out["raw"]["A"], a, check_exact=True)
    eg = h90.run(w, arms=("EG",))
    pd.testing.assert_frame_equal(out["raw"]["EG"], eg["raw"]["EG"], check_exact=True)
    pd.testing.assert_frame_equal(out["arms"]["EG"], eg["arms"]["EG"], check_exact=True)
    np.testing.assert_array_equal(
        out["arms"]["EG"].attrs["dense"], eg["arms"]["EG"].attrs["dense"]
    )


def test_union_loop_without_indices_is_h90s_eg():
    w = _clean().world
    speeds = ex.member_speeds(w.raw)
    fe = ex.attach(w.frame, ex.ens_features(speeds, w.frame))
    wind = ex.member_winds(speeds, w.frame)
    mine, _, _ = ex.union_walk_forward(fe, w.feats, wind, {"EG": False})
    ref = h90.mos_walk_forward(fe, w.feats, wind, ("EG",))[0]
    pd.testing.assert_frame_equal(mine["EG"], ref["EG"], check_exact=True)


def test_equality_checks_are_bit_for_bit():
    keys = pd.DataFrame(
        {"issue_date": pd.to_datetime(["2025-01-01"] * 2), "hour": [0, 1]}
    )
    ref = keys.assign(**{q: [1.0, 2.0] for q in ex.Q})
    assert ex.match(ref.copy(), ref, ex.Q)["ok"]
    bad = ref.copy()
    bad.loc[1, "q0.5"] += 1e-9
    assert not ex.match(bad, ref, ex.Q)["ok"]
    assert not ex.match(ref.iloc[:1], ref, ex.Q)["ok"]
    assert not ex.match(ref, ref.iloc[:1], ex.Q)["ok"]
    dense = np.arange(6.0).reshape(2, 3)
    mine = ref.iloc[::-1].reset_index(drop=True)
    mine.attrs["dense"] = dense[::-1].copy()
    assert ex.dense_match(mine, ref, dense)["ok"]  # matched by key, not position
    mine.attrs["dense"] = mine.attrs["dense"] + np.array([[0, 0, 1e-9], [0, 0, 0]])
    assert not ex.dense_match(mine, ref, dense)["ok"]
    assert not ex.dense_match(mine.iloc[:1], ref, dense)["ok"]
    # NaN on both sides (the calibrator's warm-up) is equal; on one side only it is not
    nan_ref = ref.assign(conf_lo=[np.nan, 1.0])
    assert ex.match(nan_ref.copy(), nan_ref, ["conf_lo"])["ok"]
    assert not ex.match(nan_ref.assign(conf_lo=[0.0, 1.0]), nan_ref, ["conf_lo"])["ok"]
    assert not ex.match(nan_ref.assign(conf_lo=[np.nan, np.nan]), nan_ref, ["conf_lo"])[
        "ok"
    ]
    nan_dense = dense.copy()
    nan_dense[0] = np.nan
    same = ref.copy()
    same.attrs["dense"] = nan_dense.copy()
    assert ex.dense_match(same, ref, nan_dense)["ok"]
    same.attrs["dense"] = dense.copy()
    assert not ex.dense_match(same, ref, nan_dense)["ok"]


# --------------------------------------------------------------------------- #
# 4. placebo
# --------------------------------------------------------------------------- #


def test_placebo_moves_exactly_the_17_ensemble_columns(monkeypatch):
    calls: list[list[str]] = []
    real = ex.placebo_days

    def spy(rf, cols, seed=0):  # noqa: ANN001
        calls.append(list(cols))
        out = real(rf, cols, seed)
        keep = [c for c in rf.columns if c not in cols]
        pd.testing.assert_frame_equal(out[keep], rf[keep])
        assert not np.allclose(
            out[list(cols)].to_numpy(float),
            rf[list(cols)].to_numpy(float),
            equal_nan=True,
        )
        return out

    monkeypatch.setattr(ex, "placebo_days", spy)
    out = ex.run(_clean(), arms=("EGA", "EGAp"))
    assert calls and all(c == ex.ENSEMBLE_COLS for c in calls)
    assert len(ex.ENSEMBLE_COLS) == 17 and not set(IDX) & set(ex.ENSEMBLE_COLS)
    assert not np.allclose(
        out["raw"]["EGA"]["q0.5"].to_numpy(), out["raw"]["EGAp"]["q0.5"].to_numpy()
    )


# --------------------------------------------------------------------------- #
# 5. the fits never see the scored month; inputs untouched
# --------------------------------------------------------------------------- #


def test_fits_only_see_targets_before_the_month(monkeypatch):
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    u = _clean()
    snap = (u.frame_a.copy(), u.world.frame.copy(), u.world.raw.copy(), list(u.feats_a))
    ex.run(u, arms=("EGA",))
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    assert len(seen) == len(months)
    for got, start in zip(seen, months, strict=True):
        assert got < start.tz_localize(FORTALEZA_TZ)
    pd.testing.assert_frame_equal(u.frame_a, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(u.world.frame, snap[1], check_exact=True)
    pd.testing.assert_frame_equal(u.world.raw, snap[2], check_exact=True)
    assert u.feats_a == snap[3]


def test_align_keeps_common_finite_rows_matched_by_key():
    keys = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2025-01-02"] * 3),
            "hour": [0, 1, 2],
            "target_time": pd.date_range("2025-01-03", periods=3, freq="h", tz="UTC"),
            "y": [10.0, 20.0, 30.0],
        }
    )

    def arm(q, rows):  # noqa: ANN001, ANN202
        a = keys.iloc[rows].assign(**{"q0.5": q, "conf_lo": 0.0, "conf_hi": 50.0})
        a.attrs["dense"] = np.tile(np.asarray(q, float)[:, None], (1, 3))
        return a.reset_index(drop=True)

    p = arm([1.0, 2.0, 3.0], [0, 1, 2])
    other = arm([9.0, np.nan, 7.0], [2, 1, 0])  # reversed order, NaN on hour 1
    rows = ex.align({"P": p, "X": other})
    np.testing.assert_array_equal(rows["_keys"]["hour"], [0, 2])
    np.testing.assert_array_equal(rows["P"]["q50"], [1.0, 3.0])
    np.testing.assert_array_equal(rows["X"]["q50"], [7.0, 9.0])
    np.testing.assert_array_equal(rows["X"]["dense"][:, 0], [7.0, 9.0])


def test_scoring_runs_end_to_end_on_the_synthetic_world(monkeypatch):
    monkeypatch.setattr(
        ex, "WINDOW", (pd.Timestamp("2024-12-01"), D + pd.Timedelta(39, "D"))
    )
    monkeypatch.setattr(
        ex, "ITEM6", (pd.Timestamp("2024-12-15"), pd.Timestamp("2025-01-10"))
    )
    monkeypatch.setattr(ex, "YEARS", (2024, 2025))
    monkeypatch.setattr(ex, "standard", lambda rows, days: {"stub": True})
    monkeypatch.setattr(ex, "importance", lambda out, u: {"stub": True})
    u = _clean()
    out = ex.run(u)
    res = ex.evaluate(out, u)
    assert set(res["holm"]) == {f"{a}_{r}" for a, r in ex.FAMILY}
    assert res["n_hours"] > 24 * 20 and 0 < res["coverage"]["EGA"] < 1
    g = ex.gate(res, {"ok": True})
    assert set(g["items"]) == set(ex.ITEM_TEXT)


# --------------------------------------------------------------------------- #
# gate and the doc
# --------------------------------------------------------------------------- #


def _res(**over) -> dict:  # noqa: ANN003
    ok = {"rmse": [0.02, 0.01, 0.03], "crps": [0.02, 0.01, 0.03]}
    res = {
        "holm": {f"{a}_{r}": 0 for a, r in ex.FAMILY},
        "pairs": {"EGA_A": ok, "EGA_EG": ok},
        "item6": {"EGA_A": ok},
        "coverage": {"EGA": 0.80},
        "pit_dev": {"EGA": 0.04, "A": 0.035},
    }
    res.update(over)
    return res


def test_gate_needs_every_item():
    eq = {"ok": True}
    g = ex.gate(_res(), eq)
    assert g["holds"] and g["family"]
    one_kept = {**_res()["holm"], "EGA_EGAp": None}
    assert not ex.gate(_res(holm=one_kept), eq)["holds"]
    assert not ex.gate(_res(coverage={"EGA": 0.775}), eq)["holds"]
    assert not ex.gate(_res(pit_dev={"EGA": 0.046, "A": 0.035}), eq)["holds"]
    assert not ex.gate(_res(), {"ok": False})["holds"]
    neg = {"rmse": [-0.001, -0.01, 0.01], "crps": [0.01, -0.01, 0.02]}
    assert not ex.gate(_res(pairs={"EGA_A": neg, "EGA_EG": neg}), eq)["holds"]
    weak = {"rmse": [0.01, -0.01, 0.02], "crps": [0.01, -0.01, 0.02]}
    g = ex.gate(_res(item6={"EGA_A": weak}), eq)
    assert g["holds"] and not g["family"]


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)


def test_result_goes_after_the_registration(tmp_path, monkeypatch):
    doc = tmp_path / "doc.md"
    doc.write_text(ex.DOC.read_text())
    monkeypatch.setattr(ex, "DOC", doc)
    ex.write_result("## Resultado\n\nSENTINELA-1\n")
    ex.write_result("## Resultado\n\nSENTINELA-2\n")  # replaced, not appended
    text = doc.read_text()
    assert prereg_sha(text).startswith(ex.PREREG_SHA)
    assert text.count("## Resultado\n") == 1 and "SENTINELA-2" in text
    assert "SENTINELA-1" not in text
    heads = [line for line in text.splitlines() if line.startswith("## ")]
    assert heads[:3] == ["## Pré-registro", "## Resultado", "## Desvio do pré-registro"]
