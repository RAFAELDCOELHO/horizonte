"""H87a (docs/results/ne_solar_ens.md): the leakage tests the pre-registration demands
before any number (section "Vazamento: testes exigidos antes de qualquer número").

1. right run and right block: the columns of issue day D come only from the 00 UTC run
   of D and its block-end leads 30..51 h; changing lead 3b + 3 moves exactly the three
   hours of block b; reading the block that ends at the hour fails;
2. poisoning the future, zero tolerance: corrupting the realised and every NWP
   (deterministic and ensemble) after the production cut of the first day D of a month
   leaves E's columns and quantiles (raw, interval, dense grid) through D identical;
   poisoning from D-2 changes them (not empty);
3. permanent red control: reading the 00 UTC run of D+1 is caught by 2;
4. member by member and clear sky: the statistics are over the members (the sd of the
   members' mean fails); ``ens_kc`` = mean / the production clear sky averaged over the
   block's three hours at the point's sites, NaN with no clear sky, in [0, 1.2];
5. the models never see the scored month; P is ``operational_d1.walk_forward`` bit for
   bit and the study leaves its inputs as they were.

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
from data.operational import build_d1_frame, clearsky_ghi, obs_cutoff
from models import d1
from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_solar_ens as ex  # noqa: E402

D = pd.Timestamp("2024-12-01")  # first day of a month of the walk-forward
DAY = pd.Timestamp("2024-07-10")
NWP = ["nwp_shortwave_radiation_s1", "nwp_ifs_shortwave_radiation_s1"]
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
    """Hourly irradiance (W/m2) and NE solar generation (2023-03-01..2025-01-12)."""
    rng = np.random.default_rng(seed)
    idx = _hours("2023-03-01", "2025-01-12")
    days = idx.normalize()
    cloud = pd.Series(rng.uniform(0.3, 1.0, len(days.unique())), index=days.unique())
    cs = pd.Series(
        np.clip(np.sin(np.pi * (idx.hour.to_numpy() - 5.5) / 13), 0, None) * 1000,
        index=idx,
    )
    ghi = cs * cloud.reindex(days).to_numpy()
    y = pd.Series(ghi.to_numpy() * 8.0 + rng.normal(scale=50, size=len(idx)), index=idx)
    y = y.clip(lower=0).where(cs > 0, 0.0)
    oni = pd.Series(0.3, index=pd.date_range("2022-01-31", "2026-01-31", freq="ME"))
    return {"y": y, "ghi": ghi, "cs": cs, "oni": oni}


def _ensemble(b: dict, seed: int = 1) -> pd.DataFrame:
    """Daily 00 UTC runs 2024-04-01..2025-01-12, leads 24..54 h every 3 h, MEMBERS
    members, two points: the block mean (L - 3 h, L] of the true irradiance, noisy."""
    rng = np.random.default_rng(seed)
    inits = pd.date_range("2024-04-01", "2025-01-12", freq="D")
    leads = np.arange(24, 55, 3)
    grid = pd.MultiIndex.from_product(
        [inits, list(ex.POINTS), leads, range(MEMBERS)],
        names=["init_time", "point", "lead_h", "member"],
    ).to_frame(index=False)
    end = (
        (grid["init_time"] + pd.to_timedelta(grid["lead_h"], "h"))
        .dt.tz_localize("UTC")
        .dt.tz_convert(FORTALEZA_TZ)
    )
    true = np.mean(
        [
            b["ghi"]
            .reindex(pd.DatetimeIndex(end - pd.Timedelta(hours=k)))
            .to_numpy(float)
            for k in (1, 2, 3)
        ],
        axis=0,
    )
    true = np.where(np.isfinite(true), true, 300.0)
    grid["sw"] = np.clip(true + rng.normal(scale=60, size=len(grid)), 0, None).astype(
        "float32"
    )
    return grid


def _world(
    b: dict,
    *,
    y: pd.Series | None = None,
    raw: pd.DataFrame | None = None,
    nwp_after: pd.Timestamp | None = None,
) -> ex.World:
    y = b["y"] if y is None else y
    days = pd.date_range("2024-03-01", "2025-01-10")
    frame, _ = build_d1_frame(y, days, clearsky=b["cs"], oni=b["oni"])
    true = b["ghi"].reindex(pd.DatetimeIndex(frame["target_time"])).to_numpy()
    noise = np.random.default_rng(7).normal(size=(len(frame), 2))
    frame[NWP[0]] = np.clip(true + 80 * noise[:, 0], 0, None)
    frame[NWP[1]] = np.clip(true + 90 * noise[:, 1], 0, None)
    if nwp_after is not None:
        frame.loc[(frame["issue_date"] > nwp_after).to_numpy(), NWP] = 1e4
    feats = [*operational_d1.BASE_FEATURES, *NWP]
    cap = pd.Series(1e5, index=pd.DatetimeIndex(days))
    return ex.World(
        frame=frame, feats=feats, raw=_ensemble(b) if raw is None else raw, capacity=cap
    )


def _poisoned(b: dict, start: pd.Timestamp) -> ex.World:
    """Realised after the production cut of ``start``; deterministic NWP of the issue
    days after it; ensemble runs initialised after it (00 UTC of D+1 on)."""
    y = b["y"].copy()
    y[y.index > obs_cutoff(start)] = 1e5
    raw = _ensemble(b)
    raw.loc[raw["init_time"] > start.normalize(), "sw"] = np.float32(5000.0)
    return _world(b, y=y, raw=raw, nwp_after=start.normalize())


def _feats(raw: pd.DataFrame, days: list[pd.Timestamp]) -> pd.DataFrame:
    return ex.ens_features(ex.member_values(raw), ex.parity_keys(days)).set_index(
        ["issue_date", "hour"]
    )[ex.ENS_COLS]


# --------------------------------------------------------------------------- #
# 1. the right run and the right block
# --------------------------------------------------------------------------- #


def _moved_by(lead: int) -> list[int]:
    raw = _ensemble(_base())
    base = _feats(raw, [DAY])
    inn = raw.copy()
    sel = (inn["init_time"] == DAY) & (inn["lead_h"] == lead)
    inn.loc[sel, "sw"] = inn.loc[sel, "sw"] * np.float32(1.7) + np.float32(40.0)
    moved = _feats(inn, [DAY])
    return [
        h
        for h in range(24)
        if not np.array_equal(
            moved.loc[(DAY, h)].to_numpy(),
            base.loc[(DAY, h)].to_numpy(),
            equal_nan=True,
        )
    ]


def test_columns_come_only_from_the_00utc_run_of_d_and_its_block_leads():
    raw = _ensemble(_base())
    base = _feats(raw, [DAY])
    assert len(base) == 24
    assert (
        base.drop(columns=[c for c in ex.ENS_COLS if "_kc_" in c]).notna().all().all()
    )
    other = raw.copy()
    sel = other["init_time"] != DAY  # every other run, D+1's included
    other.loc[sel, "sw"] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_feats(other, [DAY]), base, check_exact=True)
    out = raw.copy()  # D's run outside the block-end leads 30..51 h
    sel = (out["init_time"] == DAY) & out["lead_h"].isin([24, 27, 54])
    out.loc[sel, "sw"] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_feats(out, [DAY]), base, check_exact=True)
    assert _moved_by(30) == [0, 1, 2]  # block (27, 30] = hours 00..02 of D+1
    assert _moved_by(42) == [12, 13, 14]
    assert _moved_by(51) == [21, 22, 23]


def test_red_block_that_ends_at_the_hour_fails(monkeypatch):
    monkeypatch.setattr(
        ex, "block_lead_arr", lambda lead: 3 * np.ceil(np.asarray(lead) / 3).astype(int)
    )
    assert _moved_by(42) != [12, 13, 14]


def test_absent_run_leaves_nan_and_never_borrows_another():
    raw = _ensemble(_base())
    nxt = DAY + pd.Timedelta(days=1)
    got = _feats(raw[raw["init_time"] != DAY], [DAY, nxt])
    assert got.loc[DAY].isna().all().all()
    assert got.loc[nxt, "ens_sw_mean_juazeiro"].notna().all()


def test_missing_member_leaves_the_point_nan_not_a_partial_statistic():
    raw = _ensemble(_base())
    drop = (
        (raw["init_time"] == DAY)
        & (raw["point"] == "caetite")
        & (raw["lead_h"] == 42)
        & (raw["member"] == 0)
    )
    got = _feats(raw[~drop], [DAY])
    cae = [c for c in ex.ENS_COLS if c.endswith("_caetite")]
    jua = [c for c in ex.ENS_COLS if c.endswith("_juazeiro")]
    assert got.loc[(DAY, 13), cae].isna().all()
    assert got.loc[(DAY, 13), jua].notna().all()
    assert got.loc[(DAY, 15), cae].notna().all()


def test_reading_a_run_after_00utc_of_d_raises(monkeypatch):
    raw = _ensemble(_base())
    monkeypatch.setattr(ex, "run_for", lambda day: day + pd.Timedelta(days=1))
    with pytest.raises(LeakageError):
        _feats(raw, [DAY])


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
    for c in ("q0.1", "q0.5", "q0.9"):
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
    real = ex.member_values

    def leaky(raw):  # the run of D+1 dressed as the run of D
        return {t - pd.Timedelta(days=1): a for t, a in real(raw).items()}

    monkeypatch.setattr(ex, "member_values", leaky)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 4. member by member, clear sky
# --------------------------------------------------------------------------- #


def _two_members(sw: tuple[float, float]) -> pd.DataFrame:
    rows = [
        [DAY, p, lead, m, sw[m]]
        for p in ex.POINTS
        for lead in range(24, 55, 3)
        for m in range(2)
    ]
    return pd.DataFrame(rows, columns=["init_time", "point", "lead_h", "member", "sw"])


def _member_check(f: pd.DataFrame) -> None:
    h = f.loc[(DAY, 12)]
    assert h["ens_sw_mean_juazeiro"] == pytest.approx(200.0)
    assert h["ens_sw_sd_juazeiro"] == pytest.approx(100.0)
    assert h["ens_sw_p10_juazeiro"] == pytest.approx(120.0)  # numpy linear quantile
    assert h["ens_sw_p90_juazeiro"] == pytest.approx(280.0)


def test_statistics_are_over_the_members():
    _member_check(_feats(_two_members((100.0, 300.0)), [DAY]))


def test_sd_of_the_members_mean_fails_the_member_test(monkeypatch):
    real = ex.member_values

    def mean_only(raw):  # red version: every member replaced by the ensemble mean
        return {
            t: np.repeat(a.mean(axis=2, keepdims=True), a.shape[2], axis=2)
            for t, a in real(raw).items()
        }

    monkeypatch.setattr(ex, "member_values", mean_only)
    with pytest.raises(AssertionError):
        _member_check(_feats(_two_members((100.0, 300.0)), [DAY]))


def test_clearsky_index_uses_the_block_hours_at_the_points_sites():
    f = _feats(_two_members((100.0, 300.0)), [DAY])
    noon = pd.Timestamp(DAY + pd.Timedelta(days=1, hours=12)).tz_localize(FORTALEZA_TZ)
    block = pd.date_range(noon, periods=3, freq="1h")  # hours 12..14: block (39, 42]
    for p, sites in (("juazeiro", ["juazeiro", "petrolina"]), ("caetite", ["caetite"])):
        cs = clearsky_ghi(sites, block).mean()
        for hour in (12, 13, 14):
            assert f.loc[(DAY, hour), f"ens_kc_{p}"] == pytest.approx(200.0 / cs)
    assert np.isnan(f.loc[(DAY, 0), "ens_kc_juazeiro"])
    assert np.isfinite(f.loc[(DAY, 0), "ens_sw_mean_juazeiro"])  # night: only kc NaN
    hot = _feats(_two_members((5000.0, 5000.0)), [DAY])
    assert hot.loc[(DAY, 12), "ens_kc_caetite"] == pytest.approx(1.2)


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
    assert list(out["fe"].columns) == [*world.frame.columns, *ex.ENS_COLS]
    assert len(ex.ENS_COLS) == 10 and len(ex.LEVEL_COLS) == 4


# --------------------------------------------------------------------------- #
# Placebo, windows, document
# --------------------------------------------------------------------------- #


def test_placebo_permutes_whole_days_within_the_month():
    world = _world(_base())
    fe = ex.attach(
        world.frame, ex.ens_features(ex.member_values(world.raw), world.frame)
    )
    cols = ex.ENS_COLS
    perm = ex.placebo_days(fe, cols)
    for _, g in fe.groupby(fe["issue_date"].dt.to_period("M")):
        a = np.nan_to_num(g[cols].to_numpy(float), nan=-1)
        p = np.nan_to_num(perm.loc[g.index, cols].to_numpy(float), nan=-1)
        assert sorted(map(tuple, a)) == sorted(map(tuple, p))
    keep = [c for c in fe.columns if c not in cols]
    pd.testing.assert_frame_equal(perm[keep], fe[keep])


def test_windows_of_four_emissions():
    days = np.repeat(pd.date_range("2025-01-01", periods=6).to_numpy(), 2)
    y = np.ones(12)
    lo = np.zeros(12)
    hi = np.array([2, 2, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2], float)  # day 2 uncovered
    d = {"P": {"days": days, "y": y, "lo": lo, "hi": hi}}
    w = ex.windows(d, "P")
    assert w["n"] == 3
    assert w["worst5_mean"] == pytest.approx(0.75)  # the two windows that hold day 2
    assert w["share_le_live"] == 0.0


def test_doc_keeps_the_registered_text():
    assert ex.prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)


def test_offline_reads_only_the_cache_and_refuses_the_network(monkeypatch, tmp_path):
    import socket
    from types import SimpleNamespace

    from data.sources import open_meteo as om

    monkeypatch.setattr(om, "load_or_fetch_year", om.load_or_fetch_year)
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    ex.offline()
    loc = SimpleNamespace(location_id="x")
    (tmp_path / "x").mkdir()
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "x" / "2026.parquet")
    # the current year is read from the cache, never refetched
    assert om.load_or_fetch_year(loc, 2026, root=tmp_path)["a"].tolist() == [1]
    with pytest.raises(SystemExit):
        om.load_or_fetch_year(loc, 2025, root=tmp_path)  # no cache: refuse
    with pytest.raises(SystemExit):
        socket.create_connection(("127.0.0.1", 9), timeout=1)
