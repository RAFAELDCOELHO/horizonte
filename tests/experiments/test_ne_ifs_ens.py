"""H76a (docs/results/ne_ifs_ens.md): the leakage tests the pre-registration demands
before any number (section "Vazamento: testes exigidos antes de qualquer número").

1. right run: the 12 columns of issue day D come only from the 00 UTC run of D and its
   leads 27..51 h; changing any other run (the 00 UTC run of D+1 included) or other
   leads changes nothing;
2. poisoning the future, zero tolerance: corrupting the realised and every NWP
   (deterministic and ensemble) of runs and hours after the production cut of the first
   day D of a month leaves the columns and E's quantiles (raw, interval and dense grid)
   of every issue day <= D identical; poisoning from D-2 changes them (not empty);
3. permanent red control: a version that reads the 00 UTC run of D+1 is caught by 2;
4. member by member: the statistics use each member's speed ``sqrt(u^2 + v^2)`` and the
   time interpolation member by member; the speed of the mean u and v fails;
5. the models never see the scored month, and production stays intact: P is
   ``operational_d1.walk_forward`` bit for bit and the study leaves its inputs as they
   were.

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

import ne_ifs_ens as ex  # noqa: E402

D = pd.Timestamp("2024-12-01")  # first day of a month of the walk-forward
NWP = ["nwp_wind_speed_100m_w1", "nwp_ifs_wind_speed_100m_w1"]
MEMBERS = 6


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)


def _hours(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="1h", inclusive="left").tz_localize(
        FORTALEZA_TZ
    )


def _base(seed: int = 0) -> dict:
    """Hourly wind (m/s) and NE wind generation (2023-03-01..2025-01-12)."""
    rng = np.random.default_rng(seed)
    idx = _hours("2023-03-01", "2025-01-12")
    days = idx.normalize()
    daily = pd.Series(rng.uniform(4, 12, len(days.unique())), index=days.unique())
    wind = daily.reindex(days).to_numpy() + 1.5 * np.sin(
        2 * np.pi * idx.hour.to_numpy() / 24
    )
    wind = pd.Series(wind + 0.5 * rng.normal(size=len(idx)), index=idx)
    y = pd.Series(np.clip(wind.to_numpy(), 0, None) ** 2 * 60.0, index=idx)
    cs = pd.Series(
        np.clip(np.sin(np.pi * (idx.hour.to_numpy() - 5.5) / 13), 0, None) * 1000,
        index=idx,
    )
    oni = pd.Series(0.3, index=pd.date_range("2022-01-31", "2026-01-31", freq="ME"))
    return {"y": y, "wind": wind, "cs": cs, "oni": oni, "rng": rng}


def _ensemble(b: dict, seed: int = 1) -> pd.DataFrame:
    """Daily 00 UTC runs 2024-04-01..2025-01-12, leads 24..54 h every 3 h, MEMBERS
    members, three sites: u, v around the true wind at the valid time."""
    rng = np.random.default_rng(seed)
    inits = pd.date_range("2024-04-01", "2025-01-12", freq="D")
    leads = np.arange(24, 55, 3)
    sites = list(ex.SITES)
    grid = pd.MultiIndex.from_product(
        [inits, sites, leads, range(MEMBERS)],
        names=["init_time", "site", "lead_h", "member"],
    ).to_frame(index=False)
    valid = (
        (grid["init_time"] + pd.to_timedelta(grid["lead_h"], "h"))
        .dt.tz_localize("UTC")
        .dt.tz_convert(FORTALEZA_TZ)
        .dt.floor("h")
    )
    true = b["wind"].reindex(pd.DatetimeIndex(valid)).to_numpy()
    true = np.where(np.isfinite(true), true, 8.0)
    speed = np.clip(true + rng.normal(scale=1.5, size=len(grid)), 0.1, None)
    angle = rng.uniform(0, 2 * np.pi, len(grid))
    grid["u"] = (speed * np.cos(angle)).astype("float32")
    grid["v"] = (speed * np.sin(angle)).astype("float32")
    return grid


def _world(
    b: dict,
    *,
    y: pd.Series | None = None,
    raw: pd.DataFrame | None = None,
    nwp_after: pd.Timestamp | None = None,
) -> ex.World:
    """The production-like frame built from ``y`` by the production builder, NWP columns
    known at issue (corrupted for issue days after ``nwp_after``), the ensemble."""
    y = b["y"] if y is None else y
    days = pd.date_range("2024-03-01", "2025-01-10")
    frame, _ = build_d1_frame(y, days, clearsky=b["cs"], oni=b["oni"])
    true = b["wind"].reindex(pd.DatetimeIndex(frame["target_time"])).to_numpy()
    noise = np.random.default_rng(7).normal(size=(len(frame), 2))
    frame[NWP[0]] = true + 1.0 * noise[:, 0]
    frame[NWP[1]] = true + 1.2 * noise[:, 1]
    if nwp_after is not None:
        frame.loc[(frame["issue_date"] > nwp_after).to_numpy(), NWP] = 1e3
    feats = [*operational_d1.BASE_FEATURES, *NWP]
    cap = pd.Series(1e5, index=pd.DatetimeIndex(days))
    return ex.World(
        frame=frame,
        feats=feats,
        raw=_ensemble(b) if raw is None else raw,
        capacity=cap,
    )


def _poisoned(b: dict, start: pd.Timestamp) -> ex.World:
    """Realised after the production cut of ``start``; deterministic NWP of the issue
    days after it; ensemble runs initialised after it (00 UTC of D+1 on)."""
    y = b["y"].copy()
    y[y.index > obs_cutoff(start)] = 1e5
    raw = _ensemble(b)
    late = raw["init_time"] > start.normalize()
    raw.loc[late, ["u", "v"]] = np.float32(300.0)
    return _world(b, y=y, raw=raw, nwp_after=start.normalize())


def _keys(days: list[pd.Timestamp]) -> pd.DataFrame:
    return ex.parity_keys(days)


# --------------------------------------------------------------------------- #
# 1. the right run and the right leads
# --------------------------------------------------------------------------- #


def _feats(raw: pd.DataFrame, days: list[pd.Timestamp]) -> pd.DataFrame:
    return ex.ens_features(ex.member_speeds(raw), _keys(days)).set_index(
        ["issue_date", "hour"]
    )


def test_columns_come_only_from_the_00utc_run_of_d_and_leads_27_to_51():
    raw = _ensemble(_base())
    day = pd.Timestamp("2024-07-10")
    base = _feats(raw, [day])
    assert base.notna().all().all() and len(base) == 24
    # every other run (D+1's included), scaled: nothing moves
    other = raw.copy()
    sel = other["init_time"] != day
    other.loc[sel, ["u", "v"]] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_feats(other, [day]), base, check_exact=True)
    # D's run outside 27..51 h: nothing moves
    out = raw.copy()
    sel = (out["init_time"] == day) & out["lead_h"].isin([24, 54])
    out.loc[sel, ["u", "v"]] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_feats(out, [day]), base, check_exact=True)
    # D's run at 27 h moves hour 0 (lead 27) and 1..2 (27..30), not hour 3 (30 h)
    inn = raw.copy()
    sel = (inn["init_time"] == day) & (inn["lead_h"] == 27)
    inn.loc[sel, ["u", "v"]] *= np.float32(3.0)
    moved = _feats(inn, [day])
    for h in (0, 1, 2):
        assert not np.allclose(moved.loc[(day, h)], base.loc[(day, h)])
    np.testing.assert_array_equal(moved.loc[(day, 3)], base.loc[(day, 3)])
    # D's run at 51 h moves only hours 22..23 (48..51 h)
    inn = raw.copy()
    sel = (inn["init_time"] == day) & (inn["lead_h"] == 51)
    inn.loc[sel, ["u", "v"]] *= np.float32(3.0)
    moved = _feats(inn, [day])
    changed = [
        h
        for h in range(24)
        if not np.array_equal(moved.loc[(day, h)], base.loc[(day, h)])
    ]
    assert changed == [22, 23]


def test_absent_run_leaves_nan_and_never_borrows_another():
    raw = _ensemble(_base())
    day = pd.Timestamp("2024-07-10")
    got = _feats(raw[raw["init_time"] != day], [day, day + pd.Timedelta(days=1)])
    assert got.loc[day].isna().all().all()
    assert got.loc[day + pd.Timedelta(days=1)].notna().all().all()


def test_reading_a_run_after_00utc_of_d_raises(monkeypatch):
    raw = _ensemble(_base())
    monkeypatch.setattr(ex, "run_for", lambda day: day + pd.Timedelta(days=1))
    with pytest.raises(LeakageError):
        _feats(raw, [pd.Timestamp("2024-07-10")])


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future (zero tolerance) and the permanent red control
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp) -> bool:
    fa, fb = a["fe"], b["fe"]
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    same = np.array_equal(
        fa.loc[ma, ex.ENS_COLS].to_numpy(float),
        fb.loc[mb, ex.ENS_COLS].to_numpy(float),
        equal_nan=True,
    )
    ra, rb = a["raw"]["E"], b["raw"]["E"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    same &= ra[ka].index.equals(rb[kb].index)
    for c in ex.Q:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    da, db = a["arms"]["E"], b["arms"]["E"]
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
    base = ex.run(_world(b), arms=("E",))
    same = _same_through(base, ex.run(_poisoned(b, D), arms=("E",)), D)
    early = _same_through(
        base, ex.run(_poisoned(b, D - pd.Timedelta(days=2)), arms=("E",)), D
    )
    return same, early


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, same_early = _poison_check()
    assert same  # zero tolerance through D
    assert not same_early  # the test is not empty


def test_red_control_reading_the_run_of_d_plus_1_is_caught(monkeypatch):
    real = ex.member_speeds

    def leaky(raw):  # the run of D+1 dressed as the run of D
        return {t - pd.Timedelta(days=1): a for t, a in real(raw).items()}

    monkeypatch.setattr(ex, "member_speeds", leaky)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 4. member by member
# --------------------------------------------------------------------------- #


def _synthetic_run(u27: list, v27: list, u30: list, v30: list) -> pd.DataFrame:
    """One run (2024-07-10), two members, the same values at the three sites; leads
    other than 27 and 30 h are copies of 30 h."""
    rows = []
    for site in ex.SITES:
        for lead in range(24, 55, 3):
            u, v = (u27, v27) if lead <= 27 else (u30, v30)
            for m in range(2):
                rows.append([pd.Timestamp("2024-07-10"), site, lead, m, u[m], v[m]])
    return pd.DataFrame(
        rows, columns=["init_time", "site", "lead_h", "member", "u", "v"]
    )


def _member_check(feats: pd.DataFrame) -> None:
    day = pd.Timestamp("2024-07-10")
    # 27 h (hour 0): member speeds 5 and 5 (opposite directions): mean 5, sd 0
    h0 = feats.loc[(day, 0)]
    assert h0["ens_mean_fortaleza"] == pytest.approx(5.0)
    assert h0["ens_sd_fortaleza"] == pytest.approx(0.0)
    assert h0["ens_p10_fortaleza"] == pytest.approx(5.0)
    # 28 h (hour 1): member 0 goes 5 -> 8, member 1 5 -> 2, each interpolated: 6 and 4
    h1 = feats.loc[(day, 1)]
    assert h1["ens_mean_fortaleza"] == pytest.approx(5.0)
    assert h1["ens_sd_fortaleza"] == pytest.approx(1.0)
    assert h1["ens_p10_fortaleza"] == pytest.approx(4.2)  # numpy linear quantile
    assert h1["ens_p90_fortaleza"] == pytest.approx(5.8)


def _raw_member_case() -> pd.DataFrame:
    return _synthetic_run([5.0, -5.0], [0.0, 0.0], [8.0, -2.0], [0.0, 0.0])


def test_statistics_use_each_members_speed_interpolated_member_by_member():
    _member_check(_feats(_raw_member_case(), [pd.Timestamp("2024-07-10")]))


def test_speed_of_the_mean_u_v_fails_the_member_test(monkeypatch):
    def mean_wind(raw):  # red version: the speed of the ensemble-mean u and v
        g = raw.groupby(["init_time", "site", "lead_h"], as_index=False)[["u", "v"]]
        m = g.mean()
        rep = raw[["init_time", "site", "lead_h", "member"]].merge(
            m, on=["init_time", "site", "lead_h"]
        )
        return real(rep)

    real = ex.member_speeds
    monkeypatch.setattr(ex, "member_speeds", mean_wind)
    with pytest.raises(AssertionError):
        _member_check(_feats(_raw_member_case(), [pd.Timestamp("2024-07-10")]))


# --------------------------------------------------------------------------- #
# 5. the models never see the scored month; production intact
# --------------------------------------------------------------------------- #


def test_fits_only_see_targets_before_the_month(monkeypatch):
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    ex.run(_world(_base()), arms=("P", "E", "Em", "Ep"))
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen) == 4 * len(months)
    for arm in range(4):
        for i, start in enumerate(starts):
            assert seen[arm * len(months) + i] < start


def test_p_is_production_and_inputs_stay_untouched():
    world = _world(_base())
    snap = (world.frame.copy(), world.raw.copy(), list(world.feats))
    out = ex.run(world, arms=("P", "E"))
    prod = operational_d1.walk_forward(
        world.frame, world.feats, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    pd.testing.assert_frame_equal(world.frame, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(world.raw, snap[1], check_exact=True)
    assert world.feats == snap[2]
    # E adds exactly the 12 columns
    assert list(out["fe"].columns) == [*world.frame.columns, *ex.ENS_COLS]


# --------------------------------------------------------------------------- #
# Placebo, parity, document
# --------------------------------------------------------------------------- #


def test_placebo_permutes_whole_days_within_the_month():
    world = _world(_base())
    fe = ex.attach(
        world.frame, ex.ens_features(ex.member_speeds(world.raw), world.frame)
    )
    cols = ex.ENS_COLS
    perm = ex.placebo_days(fe, cols)
    for _, g in fe.groupby(fe["issue_date"].dt.to_period("M")):
        a = np.nan_to_num(g[cols].to_numpy(float), nan=-1)
        p = np.nan_to_num(perm.loc[g.index, cols].to_numpy(float), nan=-1)
        assert sorted(map(tuple, a)) == sorted(map(tuple, p))
    by_day = perm.groupby("issue_date")[cols[0]].first()
    src = fe.groupby("issue_date")[cols[0]].first()
    assert (by_day.dropna() != src.reindex(by_day.dropna().index)).mean() > 0.5
    keep = [c for c in fe.columns if c not in cols]
    pd.testing.assert_frame_equal(perm[keep], fe[keep])


def test_parity_reads_forecasts_converts_kmh_and_splits_by_run(tmp_path):
    raw = _ensemble(_base())
    days = [pd.Timestamp("2024-07-10"), pd.Timestamp("2024-07-11")]
    dyn = _feats(raw, days)
    speeds = ex.member_speeds(raw)
    rows = []
    for k, day in enumerate(days):
        run = day if k == 0 else day + pd.Timedelta(hours=6)  # 00z, then 06z
        for kind in ("forecast", "stitched_history"):
            for site in ex.SITES:
                for h in range(24):
                    lead = 27 + h
                    w = ex.interpolate(speeds[day], lead)[list(ex.SITES).index(site)]
                    for m, val in enumerate(w):
                        rows.append(
                            {
                                "issue_date": day.date(),
                                "kind": kind,
                                "model": "ecmwf_ifs025",
                                "member": m,
                                "location_id": site,
                                "target_time": (
                                    day + pd.Timedelta(days=1, hours=h)
                                ).tz_localize(FORTALEZA_TZ),
                                "variable": "wind_speed_100m",
                                "value": np.float32(
                                    val * ex.KMH * (1 if kind == "forecast" else 9)
                                ),
                                "run_init": run.tz_localize("UTC").tz_convert(
                                    FORTALEZA_TZ
                                ),
                            }
                        )
        pd.DataFrame(rows).to_parquet(tmp_path / f"{day.date()}.parquet")
        rows = []
    om = ex.om_features(tmp_path)
    assert len(om) == 48
    got = om.set_index(["issue_date", "hour"])[ex.ENS_COLS]
    np.testing.assert_allclose(got.to_numpy(), dyn.to_numpy(), atol=1e-4)
    par = ex.parity(speeds, om)
    assert par["same"]["days"] == 1 and par["other"]["days"] == 1
    assert par["same"]["ens_mean_fortaleza"]["mae"] < 1e-4
    assert not par["holds"]  # one day < 7


def test_doc_keeps_the_registered_text():
    assert ex.prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
