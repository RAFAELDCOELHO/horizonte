"""H78a (docs/results/sol_twostage.md): the leakage tests the pre-registration demands
before any number (section "Vazamento: testes exigidos antes de qualquer número").

1. point-in-time: the autoregressive columns over T and the cut-state columns of issue
   day D read only hours <= D-1 23:00; an hour of D in the cut file is ignored;
2. poisoning the future, zero tolerance: corrupting the realised, the cut and every NWP
   after the production cut of the first day D of a month leaves the columns and V's
   quantiles (raw, interval and dense grid) of every issue day <= D identical; poisoning
   from D-2 changes them (the test is not empty);
3. permanent red control: a version that reads the cut of D is caught by 2;
4. the fits of both stages used for month M only have realised targets before M;
5. production intact and replay: P is ``operational_d1.walk_forward`` bit for bit and
   the study leaves the production inputs untouched; V is exactly q(T) x r-hat from the
   logged columns, and a second run is identical (the shadow-log replay belongs to
   H78b, see "Desvio do pré-registro").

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
from data.operational import build_d1_frame, obs_cutoff
from models import d1
from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import sol_twostage as ex  # noqa: E402

D = pd.Timestamp("2024-12-01")  # first day of a month of the walk-forward
NWP = [
    "nwp_shortwave_radiation_s1",
    "nwp_cloud_cover_s1",
    "nwp_ifs_shortwave_radiation_s1",
]
WIND = ["nwp_wind_speed_100m_w1", "nwp_ifs_wind_speed_100m_w1"]


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)


def _hours(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="1h", inclusive="left").tz_localize(
        FORTALEZA_TZ
    )


def _base(seed: int = 0) -> dict:
    """Hourly sky, potential, cut, realised (2023-03-01..2025-01-12), daily weather."""
    rng = np.random.default_rng(seed)
    idx = _hours("2023-03-01", "2025-01-12")
    hour = idx.hour.to_numpy()
    cs = pd.Series(
        np.clip(np.sin(np.pi * (hour - 5.5) / 13), 0, None) * 1000, index=idx
    )
    days = idx.normalize()
    n_days = len(days.unique())
    sky = pd.Series(rng.uniform(0.4, 1.0, n_days), index=days.unique())
    wind = pd.Series(rng.uniform(3, 12, n_days), index=days.unique())
    k = sky.reindex(days).to_numpy()
    pot = cs.to_numpy() / 1000 * 900 * k * (1 + 0.1 * rng.normal(size=len(idx)))
    pot = np.clip(pot, 0, None)
    frac = np.clip(
        0.04 * wind.reindex(days).to_numpy() - 0.1 + 0.05 * rng.normal(size=len(idx)),
        0,
        0.6,
    )
    cut = pd.Series(pot * frac, index=idx)
    y = pd.Series(pot - cut.to_numpy(), index=idx)
    cut = cut[idx >= pd.Timestamp("2024-04-01").tz_localize(FORTALEZA_TZ)]
    oni = pd.Series(0.3, index=pd.date_range("2022-01-31", "2026-01-31", freq="ME"))
    return {
        "y": y,
        "cut": cut,
        "cs": cs,
        "oni": oni,
        "sky": sky,
        "wind": wind,
        "rng": rng,
    }


def _world(b: dict, *, y: pd.Series | None = None, cut: pd.Series | None = None,
           nwp_after: pd.Timestamp | None = None) -> ex.World:  # fmt: skip
    """The production-like frame built from ``y`` by the production builder, NWP columns
    known at issue (corrupted for issue days after ``nwp_after``), the wind block."""
    y = b["y"] if y is None else y
    days = pd.date_range("2024-03-01", "2025-01-10")
    frame, _ = build_d1_frame(y, days, clearsky=b["cs"], oni=b["oni"])
    target_day = frame["target_time"].dt.tz_localize(None).dt.normalize()
    sky = (
        b["sky"]
        .reindex(pd.DatetimeIndex(target_day).tz_localize(FORTALEZA_TZ))
        .to_numpy()
    )
    wind = (
        b["wind"]
        .reindex(pd.DatetimeIndex(target_day).tz_localize(FORTALEZA_TZ))
        .to_numpy()
    )
    noise = np.random.default_rng(7).normal(size=(len(frame), 5))
    frame[NWP[0]] = frame["clearsky_ghi"] * sky + 20 * noise[:, 0]
    frame[NWP[1]] = 100 * (1 - sky) + 5 * noise[:, 1]
    frame[NWP[2]] = frame["clearsky_ghi"] * sky + 30 * noise[:, 2]
    w = pd.DataFrame({"issue_date": frame["issue_date"], "hour": frame["hour"]})
    w[WIND[0]] = wind + noise[:, 3]
    w[WIND[1]] = wind + noise[:, 4]
    if nwp_after is not None:
        late = (frame["issue_date"] > nwp_after).to_numpy()
        frame.loc[late, NWP] = 1e3
        w.loc[late, WIND] = 1e3
    feats = [*operational_d1.BASE_FEATURES, *NWP]
    cap = pd.Series(5000.0, index=pd.DatetimeIndex(days))
    return ex.World(
        frame=frame, feats=feats, y=y, cut=b["cut"] if cut is None else cut,
        clearsky=b["cs"], oni=b["oni"], wind=w, capacity=cap,
    )  # fmt: skip


def _poisoned(b: dict, start: pd.Timestamp) -> ex.World:
    """Realised and cut after the production cut of ``start``, NWP issued after it."""
    cutoff = obs_cutoff(start)
    y, cut = b["y"].copy(), b["cut"].copy()
    y[y.index > cutoff] = 1e5
    cut[cut.index > cutoff] = 1e6
    return _world(b, y=y, cut=cut, nwp_after=start.normalize())


# --------------------------------------------------------------------------- #
# 1. point-in-time
# --------------------------------------------------------------------------- #


def _columns(world: ex.World) -> pd.DataFrame:
    """The study's columns of every row: AR over T and the cut state, keyed."""
    t, _ = ex.potential(world.y, world.cut)
    ft = ex.potential_frame(world, t)
    scale = world.frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    state, read = ex.retention_state(world.y, t, world.clearsky, scale)
    ex.assert_state_point_in_time(read)
    keyed = ft[["issue_date", "hour", *ex.AR_COLS]].merge(
        state, on=["issue_date", "hour"]
    )
    return keyed.set_index(["issue_date", "hour"]).sort_index()


def test_columns_read_only_up_to_d_minus_1_23h():
    b = _base()
    base = _columns(_world(b))
    for day in (pd.Timestamp("2024-06-15"), D):
        cut = b["cut"].copy()
        cut[cut.index >= obs_cutoff(day) + pd.Timedelta(hours=1)] *= (
            3.0  # hours of D on
        )
        got = _columns(_world(b, cut=cut))
        sel = got.index.get_level_values(0) <= day
        pd.testing.assert_frame_equal(got[sel], base[sel])
        # the hours of D-1 do enter
        cut = b["cut"].copy()
        d1_hours = (cut.index > obs_cutoff(day) - pd.Timedelta(days=1)) & (
            cut.index <= obs_cutoff(day)
        )
        cut[d1_hours] *= 3.0
        moved = _columns(_world(b, cut=cut)).loc[day]
        assert not moved[["ret_d1_day", "ret_7d"]].equals(
            base.loc[day][["ret_d1_day", "ret_7d"]]
        )


def test_state_reading_past_the_cut_raises():
    read = pd.Series(
        [obs_cutoff(D) + pd.Timedelta(hours=1)], index=pd.DatetimeIndex([D])
    )
    with pytest.raises(LeakageError):
        ex.assert_state_point_in_time(read)


def test_state_values_by_hand():
    idx = _hours("2024-06-01", "2024-06-10")
    cs = pd.Series(np.where((idx.hour >= 6) & (idx.hour <= 17), 500.0, 0.0), index=idx)
    t = pd.Series(np.where(cs > 0, 100.0, 0.0), index=idx)
    y = t * 0.8
    y[idx.normalize() == pd.Timestamp("2024-06-08").tz_localize(FORTALEZA_TZ)] *= 0.5
    t[
        (idx.normalize() == pd.Timestamp("2024-06-08").tz_localize(FORTALEZA_TZ))
        & (idx.hour == 12)
    ] = np.nan
    scale = pd.Series(1000.0, index=pd.DatetimeIndex([pd.Timestamp("2024-06-09")]))
    st, read = ex.retention_state(y, t, cs, scale)
    row = st.set_index("hour")
    assert row.loc[10, "ret_d1_hour"] == pytest.approx(0.4)
    assert np.isnan(row.loc[12, "ret_d1_hour"])  # T absent at 12 h of D-1
    assert np.isnan(row.loc[3, "ret_d1_hour"])  # night: T = 0 < 2 % of scale
    assert row.loc[0, "ret_d1_day"] == pytest.approx(0.4)
    # D-7..D-1 (06-02..06-08): six days at 0.8, one at 0.4, eleven hours on 06-08
    want = (6 * 12 * 80 + 11 * 40) / (6 * 12 * 100 + 11 * 100)
    assert row.loc[0, "ret_7d"] == pytest.approx(want)
    assert row.loc[10, "ret_7d_hour"] == pytest.approx((6 * 80 + 40) / 700)
    assert read.iloc[0] == obs_cutoff(pd.Timestamp("2024-06-09"))
    big = pd.Series(1e6, index=scale.index)  # every denominator under 2 % -> NaN
    assert ex.retention_state(y, t, cs, big)[0][list(ex.STATE)].isna().all().all()


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future (zero tolerance) and the permanent red control
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp) -> bool:
    ra, rb = a["raw"]["V"], b["raw"]["V"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    cols = [*ex.Q, "rhat", *[f"T_{q}" for q in ex.Q]]
    same = ra[ka].index.equals(rb[kb].index) and all(
        np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
        for c in cols
    )
    da, db = a["arms"]["V"], b["arms"]["V"]
    for c in ("q0.5", "conf_lo", "conf_hi"):
        same &= np.array_equal(
            da.loc[ka, c].to_numpy(float), db.loc[kb, c].to_numpy(float), equal_nan=True
        )
    same &= np.array_equal(
        da.attrs["dense"][ka.to_numpy()],
        db.attrs["dense"][kb.to_numpy()],
        equal_nan=True,
    )
    fa, fb = a["rf"], b["rf"]
    cols_rf = [c for c in a["cols"] if c in fa]
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    same &= np.array_equal(
        fa.loc[ma, cols_rf].to_numpy(float),
        fb.loc[mb, cols_rf].to_numpy(float),
        equal_nan=True,
    )
    return bool(same)


def _poison_check() -> tuple[bool, bool]:
    b = _base()
    base = ex.run(_world(b), arms=("V",))
    same = _same_through(base, ex.run(_poisoned(b, D), arms=("V",)), D)
    early = _same_through(
        base, ex.run(_poisoned(b, D - pd.Timedelta(days=2)), arms=("V",)), D
    )
    return same, early


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, same_early = _poison_check()
    assert same  # zero tolerance through D
    assert not same_early  # the test is not empty


def test_red_control_reading_the_cut_of_d_is_caught(monkeypatch):
    real = ex.retention_state

    def leaky(y, t, clearsky, scale):  # D's hours dressed as D-1's
        return real(y.shift(-24), t.shift(-24), clearsky, scale)

    monkeypatch.setattr(ex, "retention_state", leaky)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 4. the models never see the scored month
# --------------------------------------------------------------------------- #


def test_fits_of_both_stages_only_see_targets_before_the_month(monkeypatch):
    seen: dict[str, list[pd.Timestamp]] = {"q": [], "r": []}
    real_fit, real_ret = d1.D1QuantileModel.fit, ex.fit_retention

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen["q"].append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    def fit_ret(train, cols):  # noqa: ANN001
        used = train[
            (train["clearsky_ghi"] > 0) & train["y"].notna() & train["T"].notna()
        ]
        seen["r"].append(used["target_time"].max())
        return real_ret(train, cols)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    monkeypatch.setattr(ex, "fit_retention", fit_ret)
    world = _world(_base())
    ex.run(world, arms=("P", "V"))
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen["r"]) == len(months) and len(seen["q"]) == 2 * len(months)
    for i, start in enumerate(starts):
        assert seen["r"][i] < start
        assert seen["q"][i] < start  # stage 1 (first walk-forward)
        assert seen["q"][len(months) + i] < start  # P


# --------------------------------------------------------------------------- #
# 5. production intact and replay
# --------------------------------------------------------------------------- #


def test_p_is_production_and_inputs_stay_untouched():
    world = _world(_base())
    snap = (world.frame.copy(), world.y.copy(), world.cut.copy(), world.wind.copy())
    out = ex.run(world, arms=("P", "V"))
    prod = operational_d1.walk_forward(
        world.frame, world.feats, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    pd.testing.assert_frame_equal(world.frame, snap[0], check_exact=True)
    pd.testing.assert_series_equal(world.y, snap[1], check_exact=True)
    pd.testing.assert_series_equal(world.cut, snap[2], check_exact=True)
    pd.testing.assert_frame_equal(world.wind, snap[3], check_exact=True)


def test_replay_is_exact():
    world = _world(_base())
    a, b = ex.run(world, arms=("V", "Vp")), ex.run(world, arms=("V", "Vp"))
    for k in ("V", "Vp"):
        raw = a["raw"][k]
        for q in ex.Q:  # V is q(T) x r-hat from the logged columns, exactly
            np.testing.assert_array_equal(
                raw[q].to_numpy(), raw[f"T_{q}"].to_numpy() * raw["rhat"].to_numpy()
            )
        pd.testing.assert_frame_equal(raw, b["raw"][k], check_exact=True)
        again = ex.deliver(raw, world.capacity)
        pd.testing.assert_frame_equal(again, a["arms"][k], check_exact=True)
        np.testing.assert_array_equal(again.attrs["dense"], a["arms"][k].attrs["dense"])


# --------------------------------------------------------------------------- #
# The combination and the arms' shape
# --------------------------------------------------------------------------- #


def test_combination_keeps_order_and_is_one_at_night():
    stage1 = pd.DataFrame(
        {"q0.1": [10.0, 5.0, 0.0], "q0.5": [20.0, 8.0, 0.0], "q0.9": [30.0, 9.0, 1.0],
         "y": [25.0, 7.0, 0.0], "clearsky_ghi": [800.0, 100.0, 0.0]}
    )  # fmt: skip
    raw = ex.combine(stage1, pd.Series([1.4, 0.5, 0.2]), pd.Series([18.0, 3.0, 0.0]))
    np.testing.assert_array_equal(raw["rhat"], [1.0, 0.5, 1.0])
    np.testing.assert_array_equal(raw["q0.5"], [20.0, 4.0, 0.0])
    assert (np.diff(raw[ex.Q].to_numpy(), axis=1) >= 0).all()
    np.testing.assert_array_equal(raw["T"], [25.0, 7.0, 0.0])
    np.testing.assert_array_equal(raw["y"], [18.0, 3.0, 0.0])


def test_potential_clip_and_missing_cut():
    idx = _hours("2024-01-01", "2024-03-01")
    y = pd.Series(100.0, index=idx)
    cut = pd.Series(10.0, index=idx[24 * 40 :])
    cut.iloc[0] = 1e4  # file error -> clipped to 1.5 x scale
    t, n = ex.potential(y, cut)
    assert np.isnan(t.iloc[0]) and n == 1
    assert t.iloc[24 * 40] == 150.0 and t.iloc[24 * 40 + 1] == 110.0


def test_placebo_permutes_whole_days_within_the_month():
    world = _world(_base())
    t, _ = ex.potential(world.y, world.cut)
    scale = world.frame.drop_duplicates("issue_date").set_index("issue_date")["scale"]
    state, _ = ex.retention_state(world.y, t, world.clearsky, scale)
    wind, wcols = ex.wind_block(world.wind)
    rf = ex.retention_frame(world, ex.potential_frame(world, t)["y"], state, wind)
    cols = [*wcols, *ex.STATE]
    perm = ex.placebo_days(rf, cols)
    for _, g in rf.groupby(rf["issue_date"].dt.to_period("M")):
        a = np.nan_to_num(g[cols].to_numpy(float), nan=-1)
        p = np.nan_to_num(perm.loc[g.index, cols].to_numpy(float), nan=-1)
        assert sorted(map(tuple, a)) == sorted(map(tuple, p))
    by_day = perm.groupby("issue_date")[cols[0]].first()
    src = rf.groupby("issue_date")[cols[0]].first()
    assert (by_day != src).mean() > 0.5
    keep = [c for c in rf.columns if c not in cols]
    pd.testing.assert_frame_equal(perm[keep], rf[keep])
    pd.testing.assert_frame_equal(ex.placebo_days(rf, cols), perm)  # seed 0


def test_doc_keeps_the_registered_text():
    assert ex.prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
