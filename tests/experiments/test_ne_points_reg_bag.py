"""H103a (docs/results/ne_points_reg_bag.md): the tests the pre-registration asks before
any number, on H82's synthetic world with H100's synthetic regional index.

1. poisoning the future, zero tolerance: AB8's quantiles of every issue day <= D stay
   identical when the realised, the NWP and the index after D are corrupted; from D-2
   they change;
2. seeds and parameters: AB8 = 1/8 mean of R at seeds 0..7, ABp8 the same with Rp, the
   seed-0 member is H101's AR bit for bit; identical seeds fail gate item 6;
3. no fit sees the scored month; P is production; the production model is restored.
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
import ne_points_reg  # noqa: E402
import ne_points_reg_bag as ex  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from ne_per_nwp import combine  # noqa: E402
from test_ne_points_reg import _same_through  # noqa: E402
from test_ne_wind_combo import D, _base  # noqa: E402
from test_ne_wind_points_plan import _w  # noqa: E402

FEW = (0, 1, 2)  # the synthetic tests use 3 of the 8 seeds (speed); the real run uses 8


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


def test_the_registered_seeds_are_0_to_7():
    assert ex.SEEDS == (0, 1, 2, 3, 4, 5, 6, 7)
    assert ex.R_PARAMS == {"colsample_bytree": 0.7, "min_child_samples": 40}
    assert ex.RP_PARAMS == {
        "subsample": 0.8,
        "subsample_freq": 1,
        "min_child_samples": 40,
    }


def test_poisoning_after_the_cut_changes_nothing_in_ab8_and_before_it_does(
    base, monkeypatch
):  # noqa: ANN001
    monkeypatch.setattr(ex, "SEEDS", FEW)
    clean = ex.run(_w(base), arms=("AB8",))
    late = ex.run(_w(base, idx_from=D, y_from=D, nwp_from=D), arms=("AB8",))
    e = D - pd.Timedelta(days=2)
    early = ex.run(_w(base, idx_from=e, y_from=e, nwp_from=e), arms=("AB8",))
    assert _same_through(clean, late, D, "AB8")
    assert not _same_through(clean, early, D, "AB8")


def test_ab8_and_abp8_are_the_seed_means_and_ar0_is_h101s_ar(base, monkeypatch):  # noqa: ANN001
    monkeypatch.setattr(ex, "SEEDS", FEW)
    w = _w(base)
    out = ex.run(w, arms=("AB8", "ABp8"))
    for arm, params in (("AB8", ex.R_PARAMS), ("ABp8", ex.RP_PARAMS)):
        ms = [
            ne_ensemble_control.walk_forward_with(
                w.frame_a, w.feats_a, {**params, "random_state": k}
            )
            for k in FEW
        ]
        want = combine([m[ex.Q].to_numpy(float) for m in ms], [1 / 3] * 3)
        np.testing.assert_array_equal(out["raw"][arm][ex.Q].to_numpy(float), want)
    ar = ne_points_reg.run(w, arms=("AR",))["raw"]["AR"]
    pd.testing.assert_frame_equal(out["raw"]["AR0"], ar, check_exact=True)
    assert out["seeds_identical"] == {"AB8": False, "ABp8": False}
    assert set(out["extra"]) == {"AB_0_3", "AR0", "AR1", "AR2"}  # no seed >= 4 here
    assert len(out["cost"]["AB8"]) == 3 and all(t > 0 for t in out["cost"]["AB8"])


def test_red_control_identical_seeds_fail_the_gate(base, monkeypatch):  # noqa: ANN001
    monkeypatch.setattr(ex, "SEEDS", (0, 0, 0))
    out = ex.run(_w(base), arms=("AB8",))
    assert out["seeds_identical"]["AB8"] is True
    res = _res()
    res["seeds_identical"] = out["seeds_identical"]
    assert not ex.gate(res, {"ok": True})["items"]["6_seeds"]


def test_p_is_production_no_fit_sees_the_month_and_the_model_is_restored(
    base, monkeypatch
):  # noqa: ANN001
    monkeypatch.setattr(ex, "SEEDS", (0,))
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    w = _w(base)
    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    out = ex.run(w, arms=("P", "A", "AB8"))
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen) == 3 * len(months)
    for k, t in enumerate(seen):
        assert t < starts[k % len(months)]
    monkeypatch.setattr(d1.D1QuantileModel, "fit", real_fit)
    prod = operational_d1.walk_forward(w.frame, w.feats, operational_d1.NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    assert operational_d1.D1QuantileModel is d1.D1QuantileModel
    again = operational_d1.walk_forward(
        w.frame_a, w.feats_a, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["A"], again, check_exact=True)


def _res() -> dict:
    ok = {"rmse": [0.02, 0.01, 0.03], "crps": [0.02, 0.01, 0.03]}
    return {
        "pairs": {f"{a}_{r}": dict(ok) for a, r in ex.PAIRS},
        "item6": {"AB8_A": dict(ok)},
        "coverage": {"AB8": 0.80},
        "pit_dev": {"AB8": 0.03, "A": 0.03},
        "seeds_identical": {"AB8": False, "ABp8": False},
    }


def test_gate_items():
    eq = {"ok": True}
    g = ex.gate(_res(), eq)
    assert g["holds"] and g["family"]
    bad = {"rmse": [0.0, -0.01, 0.01], "crps": [0.001, -0.001, 0.01]}
    for key, item in (("AB8_A", "1_crps"), ("AB8_ABp8", "2_choice")):
        r = _res()
        r["pairs"][key] = bad
        assert not ex.gate(r, eq)["items"][item]
    r = _res()
    r["item6"]["AB8_A"] = {"rmse": [0.0, -0.01, 0.01], "crps": [-0.001, -0.02, 0.01]}
    g = ex.gate(r, eq)
    assert not g["items"]["3_2026"] and not g["family"]
    r = _res()
    r["coverage"]["AB8"] = 0.825
    assert not ex.gate(r, eq)["items"]["5_calib"]
    assert not ex.gate(_res(), {"ok": False})["holds"]


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
