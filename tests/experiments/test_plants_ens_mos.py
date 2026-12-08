"""H99a (docs/results/plants_ens_mos.md): the leakage tests the pre-registration asks
before any number (section "Vazamento", items 1-6), on H86's synthetic plant world.

1. right run and member by member: the ``mos_*`` come only from the 00 UTC run of D and
   the curve is applied to each member's wind (the curve of the mean wind fails);
2. poisoning the future, zero tolerance: the realised after the production cut of D,
   the NWP after D and the runs after 00 UTC of D leave the 9 columns and EG's
   quantiles (raw, interval, dense grid) of every issue day <= D identical; poisoning
   from D-2 changes them;
3. permanent red control: reading the run of D+1 is caught by 2;
4. the weight choice reads only its window;
5. the mixture: w = 0.8 is ``plants_d1.mix_with_members`` bit for bit, w = 0 the
   corrected LightGBM;
6. placebo on the 5 ``mos_*`` only, no fit before 2024-04-01 nor of the scored month,
   P = the production plant walk-forward.

Synthetic world only; the real run reads the local caches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.operational import obs_cutoff
from models import d1

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import ne_ens_members as mos  # noqa: E402
import ne_ifs_ens as ne  # noqa: E402
import plants_ens_mos as ex  # noqa: E402
from test_plants_ifs_ens import (  # noqa: E402
    CAP,
    FEATS,
    LIGHT,
    PID,
    PLANT,
    WS,
    D,
    _ensemble,
    _frame,
    _member,
    _wind,
)

ARMS = ("P4", "EG", "EGp")


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)
    monkeypatch.setitem(mos.CURVE_PARAMS, "n_estimators", 20)
    monkeypatch.setitem(mos.CURVE_PARAMS, "min_child_samples", 50)


def _world() -> tuple[pd.DataFrame, pd.DataFrame]:
    wind = _wind()
    return _frame(wind), _ensemble(wind)


# --------------------------------------------------------------------------- #
# 1. right run, member by member, the module globals
# --------------------------------------------------------------------------- #


def test_plant_winds_come_only_from_the_run_of_d():
    frame, raw = _world()
    day = pd.Timestamp("2024-07-10")
    keys = frame[frame["issue_date"] == day]
    base = ex.plant_winds(raw, keys, PID)
    assert base.shape[1] == 1 and np.isfinite(base).all()
    other = raw.copy()
    other.loc[other["init_time"] != day, ["u", "v"]] *= np.float32(3.0)
    np.testing.assert_array_equal(ex.plant_winds(other, keys, PID), base)
    inn = raw.copy()
    inn.loc[inn["init_time"] == day, ["u", "v"]] *= np.float32(3.0)
    assert not np.array_equal(ex.plant_winds(inn, keys, PID), base)


class _Square:
    """A known non-linear curve: the member's wind squared."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x[:, 0] ** 2


def _mean_of_squares(monkeypatch: pytest.MonkeyPatch, honest: np.ndarray) -> bool:
    """Whether the scored month's ``mos_mean`` is the mean over members of the curve of
    each member's honest wind (the curve stubbed to w^2)."""
    frame, raw = _world()
    wind = ex.plant_winds(raw, frame, PID)
    monkeypatch.setattr(mos, "fit_curve", lambda *a, **k: _Square())
    month = pd.Timestamp("2024-11-01")
    cols, _ = ex.month_columns(frame, wind, month, PID, CAP)
    test = (frame["issue_date"].dt.to_period("M") == month.to_period("M")).to_numpy()
    return bool(np.allclose(cols[test, 0], (honest[test, 0, :] ** 2).mean(axis=1)))


def _honest() -> np.ndarray:
    frame, raw = _world()
    return ex.plant_winds(raw, frame, PID)


def test_the_curve_is_applied_to_each_members_wind(monkeypatch):
    assert _mean_of_squares(monkeypatch, _honest())


def test_red_control_the_curve_of_the_mean_wind_fails(monkeypatch):
    honest = _honest()
    real = mos.member_winds

    def mean_wind(speeds, keys):  # red: every member gets the ensemble-mean wind
        w = real(speeds, keys)
        return np.repeat(w.mean(axis=2, keepdims=True), w.shape[2], axis=2)

    monkeypatch.setattr(mos, "member_winds", mean_wind)
    assert not _mean_of_squares(monkeypatch, honest)


def test_the_module_globals_are_restored():
    before = (dict(ne.SITES), dict(mos.SITES), dict(mos.CURVE_PARAMS))
    with ex.one_site(PID):
        assert list(ne.SITES) == [PID] and list(mos.SITES) == [PID]
        assert mos.CURVE_PARAMS["monotone_constraints"] == [1, 0]
    assert (dict(ne.SITES), dict(mos.SITES), dict(mos.CURVE_PARAMS)) == before


def test_the_curve_label_is_y_over_capacity_clipped():
    frame, _ = _world()
    f = frame.copy()
    f.loc[f.index[:3], "y"] = [-5.0, CAP * 2, CAP / 2]
    cf = ex.curve_frame(f, CAP)
    np.testing.assert_array_equal(
        (cf["y"] / cf["scale"]).to_numpy()[:3], [0.0, 1.0, 0.5]
    )


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future and the red control
# --------------------------------------------------------------------------- #


def _run_eg(
    frame: pd.DataFrame, raw: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    arms = ex.raw_arms(frame, FEATS, PLANT, raw, ("EG",))
    return arms["fe"], ex.deliver(arms["raw"]["EG"], PLANT, _member(frame), ex.W_PROD)


def _poisoned(start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame, raw = _world()
    frame.loc[frame["target_time"] > obs_cutoff(start), "y"] = CAP
    frame.loc[frame["issue_date"] > start.normalize(), WS] = 1e3
    raw.loc[raw["init_time"] > start.normalize(), ["u", "v"]] = np.float32(300.0)
    return frame, raw


def _same_through(a: tuple, b: tuple, day: pd.Timestamp) -> bool:
    (fa, da), (fb, db) = a, b
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    same = np.array_equal(
        fa.loc[ma, ex.ALL_COLS].to_numpy(float),
        fb.loc[mb, ex.ALL_COLS].to_numpy(float),
        equal_nan=True,
    )
    ra, rb = da.attrs["raw"], db.attrs["raw"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    for c in ("q0.1", "q0.5", "q0.9"):
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    ka, kb = da["issue_date"] <= day, db["issue_date"] <= day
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
    base = _run_eg(*_world())
    same = _same_through(base, _run_eg(*_poisoned(D)), D)
    early = _same_through(base, _run_eg(*_poisoned(D - pd.Timedelta(days=2))), D)
    return same, early


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, early = _poison_check()
    assert same
    assert not early


def test_red_control_reading_the_run_of_d_plus_1_is_caught(monkeypatch):
    real = ne.member_speeds

    def leaky(raw):  # the run of D+1 dressed as the run of D
        return {t - pd.Timedelta(days=1): a for t, a in real(raw).items()}

    monkeypatch.setattr(ne, "member_speeds", leaky)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 4-5. the weight choice and the mixture
# --------------------------------------------------------------------------- #


def _p4() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    frame, raw = _world()
    p4 = ex.raw_arms(frame, FEATS, PLANT, raw, ("P4",))["raw"]["P4"]
    return frame, p4, _member(frame)


def test_the_weight_choice_reads_only_its_window(monkeypatch):
    monkeypatch.setattr(
        ex, "SELECT", (pd.Timestamp("2024-10-01"), pd.Timestamp("2024-11-30"))
    )
    frame, p4, members = _p4()
    base = ex.choose_w(p4, PLANT, members)
    assert set(base["loss"]) == set(ex.W_GRID) and base["w"] in ex.W_GRID
    late = (p4["issue_date"] > pd.Timestamp("2024-11-30")).to_numpy()
    bad = p4.copy()
    bad.loc[late, ["q0.1", "q0.5", "q0.9", "y"]] = 1e4
    bad_m = {k: v.copy() for k, v in members.items()}
    for v in bad_m.values():
        v.loc[v.index.isin(p4.index[late])] = 1e4
    after = ex.choose_w(bad, PLANT, bad_m)
    assert after["loss"] == base["loss"] and after["w"] == base["w"]
    inside = (
        (p4["issue_date"] >= "2024-11-01") & (p4["issue_date"] <= "2024-11-30")
    ).to_numpy()
    worse = p4.copy()
    worse.loc[inside, "q0.5"] = worse.loc[inside, "q0.5"] + 7.0
    assert ex.choose_w(worse, PLANT, members)["loss"] != base["loss"]


def test_the_weight_tie_goes_to_production_then_the_smaller(monkeypatch):
    frame, p4, members = _p4()
    monkeypatch.setattr(ex, "pinball_by_level", lambda y, q, taus: np.zeros(3))
    assert ex.choose_w(p4, PLANT, members)["w"] == ex.W_PROD
    # 0.7 and 0.9 tie at the minimum, both 0.1 from 0.8: the smaller wins
    losses = iter([1.0 if w not in (0.7, 0.9) else 0.0 for w in ex.W_GRID])
    monkeypatch.setattr(
        ex, "pinball_by_level", lambda y, q, taus: np.full(3, next(losses))
    )
    assert ex.choose_w(p4, PLANT, members)["w"] == 0.7


def test_the_mixture_at_production_weight_is_production_and_w0_is_the_lightgbm():
    frame, p4, members = _p4()
    bias = LIGHT["bias"]
    final = plants_d1.apply_bias(PLANT, p4, bias)
    prod = plants_d1.mix_with_members(
        PLANT, final, members, bias, None, write_history=False
    )
    mine = ex.mix(PLANT, final, members, bias, ex.W_PROD)
    pd.testing.assert_frame_equal(mine, prod, check_exact=True)
    zero = ex.mix(PLANT, final, members, bias, 0.0)
    np.testing.assert_array_equal(zero[ex.Q3].to_numpy(), final[ex.Q3].to_numpy())
    one = ex.mix(PLANT, final, members, bias, 1.0)
    assert not np.array_equal(one[ex.Q3].to_numpy(), final[ex.Q3].to_numpy())


# --------------------------------------------------------------------------- #
# 6. placebo, training start, production
# --------------------------------------------------------------------------- #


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
    frame, raw = _world()
    arms = ex.raw_arms(frame, FEATS, PLANT, raw, ("EG", "EGp"))
    assert calls and all(c == ex.MOS_COLS for c in calls)
    assert not np.allclose(
        arms["raw"]["EG"]["q0.5"].to_numpy(), arms["raw"]["EGp"]["q0.5"].to_numpy()
    )


def test_fits_start_in_april_and_never_see_the_scored_month(monkeypatch):
    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(
            (
                frame["issue_date"].min(),
                frame.loc[frame["y"].notna(), "target_time"].max(),
            )
        )
        return real_fit(self, frame, **kw)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    frame, raw = _world()
    ex.raw_arms(frame, FEATS, PLANT, raw, ("P4", "EG"))
    months = pd.date_range("2024-10-01", "2024-12-01", freq="MS")
    assert len(seen) == 2 * len(months)
    for k, (first, last) in enumerate(seen):
        assert first >= ex.ENS_START
        assert last <= obs_cutoff(months[k % len(months)])


def test_p_is_the_production_plant_walk_forward_bit_for_bit():
    frame, raw = _world()
    p = ex.raw_arms(frame, FEATS, PLANT, raw, ("P",))["raw"]["P"]
    prod = plants_d1.plant_walk_forward(frame, FEATS, PLANT)
    pd.testing.assert_frame_equal(p, prod, check_exact=True)


def test_delivered_arms_and_weights_are_wired(monkeypatch):
    frame, raw = _world()
    arms = ex.raw_arms(frame, FEATS, PLANT, raw, ARMS)
    out, chosen = ex.deliver_all(arms["raw"], PLANT, _member(frame))
    assert set(out) == {"P4", "EG", "P4w", "EGw", "EGwp", "P4_L", "EG_L"}
    assert set(chosen) == {"P4w", "EGw", "EGwp"}
    w = chosen["EGw"]["w"]
    again = ex.deliver(arms["raw"]["EG"], PLANT, _member(frame), w)
    np.testing.assert_array_equal(
        out["EGw"]["q0.5"].to_numpy(), again["q0.5"].to_numpy()
    )


# --------------------------------------------------------------------------- #
# Gate, document
# --------------------------------------------------------------------------- #


def _cmp(c: float, lo: float, r: float = 0.01, rlo: float = 0.0) -> dict:
    return {
        "crps95": [c, lo, c + 0.01],
        "crps95_2025": [c, lo, c + 0.01],
        "crps95_2026": [c, lo, c + 0.01],
        "rmse": [r, rlo, r + 0.01],
        "rmse_2026": [r, rlo, r + 0.01],
    }


def _results(e4=0.012, e4lo=0.001, mc=0.001, mlo=-0.004) -> dict:
    arm = {"cover": 0.80, "pit_dev": 0.03}
    cell = {
        "cmp": {
            "EGw vs P4w": _cmp(e4, e4lo),
            "EGw vs EGwp": _cmp(0.01, 0.002),
            "EGw vs P": _cmp(0.01, 0.002, 0.01, 0.001),
        },
        "arms": {"EGw": arm, "P": arm},
    }
    ctrl = {"cmp": {"EGw vs P": _cmp(mc, mlo, mc, mlo)}}
    return {"cacimbas": cell, "malhadinha": ctrl}


def test_the_gate_items_and_the_never_worse_control():
    ok = {"cacimbas": {"ok": True}, "malhadinha": {"ok": True}}
    assert ex.gate(_results(), ok)["holds"]
    assert not ex.gate(_results(e4=0.009), ok)["items"]["1_crps"]
    assert not ex.gate(_results(mc=-0.0001), ok)["items"]["7_control"]  # point < 0
    assert not ex.gate(_results(mlo=-0.006), ok)["items"]["7_control"]
    assert not ex.gate(_results(), {**ok, "malhadinha": {"ok": False}})["holds"]


