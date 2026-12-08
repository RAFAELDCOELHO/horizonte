"""H101a (docs/results/ne_points_reg.md): the tests the pre-registration asks before any
number (section "Vazamento", items 1-3), on H82's synthetic world with H100's synthetic
regional index.

1. poisoning the future, zero tolerance: the realised after the production cut of D,
   the NWP and the index after D leave AR's quantiles of every issue day <= D identical;
   poisoning from D-2 changes them;
2. the parameters: AR = R, ARp = Rp, both seed 0; AB = 1/4 mean of R at seeds 0..3; the
   production parameters are not AR;
3. no fit sees the scored month; P is production; the production model is restored
   after each arm.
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
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import ne_ensemble_control  # noqa: E402
import ne_points_reg as ex  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from ne_per_nwp import combine  # noqa: E402
from test_ne_wind_combo import D, _base  # noqa: E402
from test_ne_wind_points_plan import _w  # noqa: E402


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


def _same_through(a: dict, b: dict, day: pd.Timestamp, arm: str = "AR") -> bool:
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
    return bool(same)


def test_poisoning_after_the_cut_changes_nothing_in_ar_and_before_it_does(base):  # noqa: ANN001
    clean = ex.run(_w(base), arms=("AR",))
    late = ex.run(_w(base, idx_from=D, y_from=D, nwp_from=D), arms=("AR",))
    early_day = D - pd.Timedelta(days=2)
    early = ex.run(
        _w(base, idx_from=early_day, y_from=early_day, nwp_from=early_day), arms=("AR",)
    )
    assert _same_through(clean, late, D)
    assert not _same_through(clean, early, D)


def test_the_parameters_of_each_arm(base, monkeypatch):  # noqa: ANN001
    seen: list[dict | None] = []
    real = ex.walk_forward_with

    def spy(frame, feats, params=None):  # noqa: ANN001
        seen.append(params)
        return real(frame, feats, params)

    monkeypatch.setattr(ex, "walk_forward_with", spy)
    w = _w(base)
    out = ex.run(w, arms=("ARp", "AR", "AB"))
    assert ex.R_PARAMS == {"colsample_bytree": 0.7, "min_child_samples": 40}
    assert ex.RP_PARAMS == {
        "subsample": 0.8,
        "subsample_freq": 1,
        "min_child_samples": 40,
    }
    assert seen == [
        {**ex.RP_PARAMS, "random_state": 0},
        *({**ex.R_PARAMS, "random_state": k} for k in ex.SEEDS),
    ]
    members = [
        ne_ensemble_control.walk_forward_with(
            w.frame_a, w.feats_a, {**ex.R_PARAMS, "random_state": k}
        )
        for k in ex.SEEDS
    ]
    pd.testing.assert_frame_equal(out["raw"]["AR"], members[0], check_exact=True)
    want = combine([m[ex.Q].to_numpy(float) for m in members], [0.25] * 4)
    np.testing.assert_array_equal(out["raw"]["AB"][ex.Q].to_numpy(float), want)
    assert out["seeds_identical"] is False
    prod = operational_d1.walk_forward(
        w.frame_a, w.feats_a, operational_d1.NWP_TRAIN_START
    )
    assert not out["raw"]["AR"][ex.Q].equals(prod[ex.Q])  # R is not production


def test_p_is_production_no_fit_sees_the_month_and_the_model_is_restored(
    base, monkeypatch
):  # noqa: ANN001
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    w = _w(base)
    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    out = ex.run(w, arms=("P", "A", "AR"))
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen) == 3 * len(months)
    for k, t in enumerate(seen):
        assert t < starts[k % len(months)]
    monkeypatch.setattr(d1.D1QuantileModel, "fit", real_fit)
    prod = operational_d1.walk_forward(w.frame, w.feats, operational_d1.NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    assert operational_d1.D1QuantileModel is d1.D1QuantileModel  # restored after AR
    again = operational_d1.walk_forward(
        w.frame_a, w.feats_a, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["A"], again, check_exact=True)


def _res() -> dict:
    ok = {"rmse": [0.02, 0.01, 0.03], "crps": [0.02, 0.01, 0.03]}
    pairs = {f"{a}_{r}": dict(ok) for a, r in ex.PAIRS}
    return {
        "pairs": pairs,
        "by_year": {yr: {k: dict(ok) for k in pairs} for yr in ("2025", "2026")},
        "coverage": {"AR": 0.80},
        "pit_dev": {"AR": 0.03, "A": 0.03},
        "item6": {"AR_A": dict(ok)},
    }


def test_gate_items_and_the_choice_reading():
    eq = {"ok": True}
    g = ex.gate(_res(), eq)
    assert g["holds"] and g["family"] and g["choice_informs"]
    r = _res()
    r["pairs"]["AR_A"] = {"rmse": [0.01, 0.0, 0.02], "crps": [0.01, -0.001, 0.02]}
    assert not ex.gate(r, eq)["items"]["1_crps"]
    r = _res()
    r["pairs"]["AR_ARp"] = {"rmse": [0.0, -0.01, 0.01], "crps": [-0.001, -0.01, 0.01]}
    g = ex.gate(r, eq)
    assert not g["items"]["2_choice"] and not g["choice_informs"]
    r = _res()
    r["pairs"]["AR_ARp"] = {"rmse": [0.0, -0.01, 0.01], "crps": [0.001, -0.01, 0.01]}
    g = ex.gate(r, eq)
    assert g["items"]["2_choice"] and not g["choice_informs"]  # generic regularization
    r = _res()
    r["coverage"]["AR"] = 0.825
    assert not ex.gate(r, eq)["items"]["5_calib"]
    assert not ex.gate(_res(), {"ok": False})["holds"]


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
