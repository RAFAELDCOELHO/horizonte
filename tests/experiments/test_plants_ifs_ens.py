"""H86a (docs/results/plants_ifs_ens.md): the leakage and equality tests the
pre-registration demands before any number (section "Vazamento", items 1-6).

1. the right run: the 4 columns of D come only from the 00 UTC run of D, leads 27..51 h;
2. poisoning the future, zero tolerance: the realised value after the production cut of
   D, every deterministic NWP issued after D and every ensemble run after 00 UTC of D
   leave E's columns, quantiles and delivered grid of every issue day <= D identical;
   poisoning from D-2 changes them (the test is not empty);
3. permanent red control: a version reading the run of D+1 is caught by 2;
4. member by member: the speed of the mean u, v fails a synthetic member test;
5. training start: P4/E/Ep never fit a row issued before 2024-04-01, P is the production
   plant walk-forward bit for bit, no fit sees a target of the scored month;
6. placebo: whole days within the month, the multiset kept, deterministic.

Synthetic world only; the real run reads the local caches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from data.plants import Plant
from models import d1
from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_ifs_ens as ne  # noqa: E402
import plants_ifs_ens as ex  # noqa: E402
import plants_obs_wind as pw  # noqa: E402
from operational_d1 import NWP_TRAIN_START, WARMUP_START  # noqa: E402

PID = "p1"
CAP = 50.0
PLANT = Plant(
    id=PID, name=PID, tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=CAP, ons_names=["P1"],
)  # fmt: skip
WS = [f"nwp_wind_speed_100m_{PID}", f"nwp_ifs_wind_speed_100m_{PID}"]
FEATS = ["hour", *WS]
LIGHT = {
    "params": {"num_leaves": 4, "n_estimators": 30, "learning_rate": 0.1},
    "early_stopping": {"days": 14, "rounds": 5, "max": 30},
    "bias": {"mode": "hour", "k": 14, "beta": 0.5},
}
D = pd.Timestamp("2024-12-01")  # first day of a month of the walk-forward
MEMBERS = 6
DAY = pd.Timestamp("2024-07-10")


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)


def _wind(seed: int = 0) -> pd.Series:
    """The true hourly 100 m wind (m/s), 2024-03-01..2025-01-03 (UTC-3)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-03-01", "2025-01-03", freq="1h").tz_localize(FORTALEZA_TZ)
    days = idx.normalize()
    daily = pd.Series(rng.uniform(4, 12, len(days.unique())), index=days.unique())
    w = daily.reindex(days).to_numpy() + 1.5 * np.sin(2 * np.pi * idx.hour / 24)
    return pd.Series(w + 0.5 * rng.normal(size=len(idx)), index=idx)


def _frame(wind: pd.Series, seed: int = 1) -> pd.DataFrame:
    """A production-like plant D+1 frame (issue days 2024-03-01..2024-12-31)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-03-01", "2024-12-31")
    issue = np.repeat(days.to_numpy(), 24)
    hour = np.tile(np.arange(24), len(days))
    target = (
        pd.DatetimeIndex(issue) + pd.Timedelta(days=1) + pd.to_timedelta(hour, "h")
    ).tz_localize(FORTALEZA_TZ)
    frame = pd.DataFrame(
        {"issue_date": issue, "hour": hour, "target_time": target, "scale": CAP}
    )
    true = wind.reindex(pd.DatetimeIndex(target)).to_numpy()
    for k, c in enumerate(WS):
        frame[c] = true + (1.5 + k) * rng.normal(size=len(frame))
    frame["y"] = np.clip(3 * true + rng.normal(0, 3, len(frame)), 0, CAP)
    return frame


def _ensemble(wind: pd.Series, seed: int = 2) -> pd.DataFrame:
    """Daily 00 UTC runs 2024-04-01..2025-01-01, leads 24..54 h every 3 h, MEMBERS
    members at the plant: u, v around the true wind at the valid time."""
    rng = np.random.default_rng(seed)
    inits = pd.date_range("2024-04-01", "2025-01-01", freq="D")
    grid = pd.MultiIndex.from_product(
        [inits, [PID], np.arange(24, 55, 3), range(MEMBERS)],
        names=["init_time", "site", "lead_h", "member"],
    ).to_frame(index=False)
    valid = (
        (grid["init_time"] + pd.to_timedelta(grid["lead_h"], "h"))
        .dt.tz_localize("UTC")
        .dt.tz_convert(FORTALEZA_TZ)
    )
    true = wind.reindex(pd.DatetimeIndex(valid)).to_numpy()
    true = np.where(np.isfinite(true), true, 8.0)
    speed = np.clip(true + rng.normal(scale=1.0, size=len(grid)), 0.1, None)
    angle = rng.uniform(0, 2 * np.pi, len(grid))
    grid["u"] = (speed * np.cos(angle)).astype("float32")
    grid["v"] = (speed * np.sin(angle)).astype("float32")
    return grid


def _member(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """A point-in-time member: quantiles from the issue's own NWP columns only."""
    m = 3 * frame[WS].mean(axis=1).clip(0, None)
    return {"ae": pd.DataFrame({"q0.1": 0.7 * m, "q0.5": m, "q0.9": 1.3 * m})}


def _keys(days: list[pd.Timestamp]) -> pd.DataFrame:
    hours = np.tile(np.arange(24), len(days))
    issue = np.repeat(pd.DatetimeIndex(days).to_numpy(), 24)
    target = (
        pd.DatetimeIndex(issue) + pd.Timedelta(days=1) + pd.to_timedelta(hours, "h")
    ).tz_localize(FORTALEZA_TZ)
    return pd.DataFrame({"issue_date": issue, "hour": hours, "target_time": target})


def _feats(raw: pd.DataFrame, days: list[pd.Timestamp]) -> pd.DataFrame:
    return ex.plant_features(raw, _keys(days), PID).set_index(["issue_date", "hour"])


# --------------------------------------------------------------------------- #
# 1. the right run and the right leads
# --------------------------------------------------------------------------- #


def test_columns_come_only_from_the_00utc_run_of_d_and_leads_27_to_51():
    raw = _ensemble(_wind())
    base = _feats(raw, [DAY])
    assert list(base.columns) == ex.COLS
    assert base.notna().all().all() and len(base) == 24
    other = raw.copy()  # every other run (D+1's included), scaled: nothing moves
    other.loc[other["init_time"] != DAY, ["u", "v"]] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_feats(other, [DAY]), base, check_exact=True)
    out = raw.copy()  # D's run outside 27..51 h: nothing moves
    sel = (out["init_time"] == DAY) & out["lead_h"].isin([24, 54])
    out.loc[sel, ["u", "v"]] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_feats(out, [DAY]), base, check_exact=True)
    inn = raw.copy()  # D's run at 51 h moves only hours 22..23 (48..51 h)
    sel = (inn["init_time"] == DAY) & (inn["lead_h"] == 51)
    inn.loc[sel, ["u", "v"]] *= np.float32(3.0)
    moved = _feats(inn, [DAY])
    changed = [
        h
        for h in range(24)
        if not np.array_equal(moved.loc[(DAY, h)], base.loc[(DAY, h)])
    ]
    assert changed == [22, 23]


def test_other_sites_in_the_file_are_ignored_and_an_absent_run_is_nan():
    raw = _ensemble(_wind())
    noise = raw.assign(site="elsewhere", u=np.float32(99.0))
    both = pd.concat([raw, noise], ignore_index=True)
    pd.testing.assert_frame_equal(_feats(both, [DAY]), _feats(raw, [DAY]))
    got = _feats(raw[raw["init_time"] != DAY], [DAY, DAY + pd.Timedelta(days=1)])
    assert got.loc[DAY].isna().all().all()
    assert got.loc[DAY + pd.Timedelta(days=1)].notna().all().all()


def test_reading_a_run_after_00utc_of_d_raises(monkeypatch):
    monkeypatch.setattr(ne, "run_for", lambda day: day + pd.Timedelta(days=1))
    with pytest.raises(LeakageError):
        _feats(_ensemble(_wind()), [DAY])


def test_the_module_globals_are_restored_after_use():
    sites, cols = ne.SITES, ne.ENS_COLS
    _feats(_ensemble(_wind()), [DAY])
    ex.walk_forward(_frame(_wind()), FEATS, PLANT, ex.ENS_START)
    assert ne.SITES is sites and ne.ENS_COLS is cols
    assert pw.NWP_TRAIN_START == NWP_TRAIN_START and pw.OBS_COLS is not ex.COLS


# --------------------------------------------------------------------------- #
# 2-3. poisoning the future (zero tolerance) and the permanent red control
# --------------------------------------------------------------------------- #


def _run_e(frame: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ens = ex.plant_features(raw, frame, PID)
    raws = ex.raw_arms(frame, FEATS, PLANT, ens, ("E",))
    return ens, ex.deliver_all(raws, PLANT, _member(frame))["E"]


def _poisoned(start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    wind = _wind()
    frame, raw = _frame(wind), _ensemble(wind)
    frame.loc[frame["target_time"] > obs_cutoff(start), "y"] = CAP
    frame.loc[frame["issue_date"] > start.normalize(), WS] = 1e3
    raw.loc[raw["init_time"] > start.normalize(), ["u", "v"]] = np.float32(300.0)
    return frame, raw


def _same_through(a: tuple, b: tuple, day: pd.Timestamp) -> bool:
    (ea, da), (eb, db) = a, b
    ma, mb = ea["issue_date"] <= day, eb["issue_date"] <= day
    same = np.array_equal(
        ea.loc[ma, ex.COLS].to_numpy(float),
        eb.loc[mb, ex.COLS].to_numpy(float),
        equal_nan=True,
    )
    ka, kb = da["issue_date"] <= day, db["issue_date"] <= day
    same &= da[ka].index.equals(db[kb].index)
    for c in ("q0.1", "q0.5", "q0.9", "conf_lo", "conf_hi"):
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
    wind = _wind()
    base = _run_e(_frame(wind), _ensemble(wind))
    same = _same_through(base, _run_e(*_poisoned(D)), D)
    early = _same_through(base, _run_e(*_poisoned(D - pd.Timedelta(days=2))), D)
    return same, early


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, same_early = _poison_check()
    assert same  # zero tolerance through D
    assert not same_early  # the test is not empty


def test_red_control_reading_the_run_of_d_plus_1_is_caught(monkeypatch):
    real = ne.member_speeds

    def leaky(raw):  # the run of D+1 dressed as the run of D
        return {t - pd.Timedelta(days=1): a for t, a in real(raw).items()}

    monkeypatch.setattr(ne, "member_speeds", leaky)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 4. member by member
# --------------------------------------------------------------------------- #


def _member_run() -> pd.DataFrame:
    """One run, two members; 27 h: speeds 5 and 5 (opposite directions); 30 h and
    later: 8 and 2."""
    rows = []
    for lead in range(24, 55, 3):
        u = [5.0, -5.0] if lead <= 27 else [8.0, -2.0]
        for m in range(2):
            rows.append([DAY, PID, lead, m, u[m], 0.0])
    return pd.DataFrame(
        rows, columns=["init_time", "site", "lead_h", "member", "u", "v"]
    )


def _member_check(feats: pd.DataFrame) -> None:
    h0, h1 = feats.loc[(DAY, 0)], feats.loc[(DAY, 1)]
    assert h0["ens_mean"] == pytest.approx(5.0) and h0["ens_sd"] == pytest.approx(0.0)
    # 28 h: member 0 goes 5 -> 8 and member 1 5 -> 2, each interpolated: 6 and 4
    assert h1["ens_mean"] == pytest.approx(5.0) and h1["ens_sd"] == pytest.approx(1.0)
    assert h1["ens_p10"] == pytest.approx(4.2) and h1["ens_p90"] == pytest.approx(5.8)


def test_statistics_use_each_members_speed_interpolated_member_by_member():
    _member_check(_feats(_member_run(), [DAY]))


def test_speed_of_the_mean_u_v_fails_the_member_test(monkeypatch):
    real = ne.member_speeds

    def mean_wind(raw):  # red version: the speed of the ensemble-mean u and v
        keys = ["init_time", "site", "lead_h"]
        m = raw.groupby(keys, as_index=False)[["u", "v"]].mean()
        return real(raw[[*keys, "member"]].merge(m, on=keys))

    monkeypatch.setattr(ne, "member_speeds", mean_wind)
    with pytest.raises(AssertionError):
        _member_check(_feats(_member_run(), [DAY]))


# --------------------------------------------------------------------------- #
# 5. training start, the scored month, P bit for bit
# --------------------------------------------------------------------------- #


def test_training_start_and_no_fit_sees_the_scored_month(monkeypatch):
    seen: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        lab = frame[frame["y"].notna()]
        arm = "E" if "ens_mean" in self.features else "P"
        seen.append((arm, lab["issue_date"].min(), lab["target_time"].max()))
        return real_fit(self, frame, **kw)

    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    wind = _wind()
    frame = _frame(wind)
    ens = ex.plant_features(_ensemble(wind), frame, PID)
    for arms in (("P",), ("P4",), ("E",), ("Ep",)):
        seen.clear()
        ex.raw_arms(frame, FEATS, PLANT, ens, arms)
        months = pd.date_range(WARMUP_START, "2024-12-01", freq="MS")
        assert len(seen) == len(months)
        want = NWP_TRAIN_START if arms == ("P",) else ex.ENS_START
        for (_, first, last), month in zip(seen, months, strict=True):
            assert first == want
            assert last <= obs_cutoff(month)


def test_p_is_the_production_plant_walk_forward_bit_for_bit():
    frame = _frame(_wind())
    mine = ex.walk_forward(frame, FEATS, PLANT, NWP_TRAIN_START)
    prod = plants_d1.plant_walk_forward(frame, FEATS, PLANT)
    pd.testing.assert_frame_equal(mine.drop(columns=[]), prod, check_exact=True)
    p4 = ex.walk_forward(frame, FEATS, PLANT, ex.ENS_START)
    assert not np.array_equal(p4["q0.5"].to_numpy(), prod["q0.5"].to_numpy())


def test_the_lgbm_alone_arm_is_the_mixture_without_members():
    frame = _frame(_wind())
    raw = ex.walk_forward(frame, FEATS, PLANT, ex.ENS_START)
    out = ex.deliver_all({"P4": raw}, PLANT, _member(frame))
    bias = plants_d1.apply_bias(PLANT, raw, LIGHT["bias"])
    np.testing.assert_array_equal(
        out["P4_L"]["q0.5"].to_numpy(), bias["q0.5"].to_numpy()
    )
    assert not np.array_equal(out["P4"]["q0.5"].to_numpy(), bias["q0.5"].to_numpy())


# --------------------------------------------------------------------------- #
# 6. placebo, the gate, the grid point
# --------------------------------------------------------------------------- #


def test_the_placebo_moves_whole_days_within_the_month():
    from sol_twostage import placebo_days

    wind = _wind()
    frame = _frame(wind)
    fe = ex.attach(frame, ex.plant_features(_ensemble(wind), frame, PID))
    perm = placebo_days(fe, ex.COLS)
    month = fe["issue_date"].dt.to_period("M")
    for _, g in fe.groupby(month):
        a = sorted(
            map(tuple, np.nan_to_num(g[ex.COLS].to_numpy().reshape(-1, 24 * 4), nan=-1))
        )
        b = sorted(
            map(
                tuple,
                np.nan_to_num(
                    perm.loc[g.index, ex.COLS].to_numpy().reshape(-1, 24 * 4), nan=-1
                ),
            )
        )
        assert a == b  # the same day blocks (24 hours x 4 columns), reshuffled
    assert not perm[ex.COLS].equals(fe[ex.COLS])
    pd.testing.assert_frame_equal(placebo_days(fe, ex.COLS), perm)


def _cmp(crps: float, lo: float, rmse: float = 0.01, rlo: float = 0.0) -> dict:
    t = [crps, lo, crps + 0.01]
    r = [rmse, rlo, rmse + 0.01]
    return {"crps95": t, "crps95_2025": t, "crps95_2026": t, "rmse": r, "rmse_2026": r}


def _results(e4=0.012, e4lo=0.001, mlo=-0.004, mrlo=-0.004) -> dict:
    arm = {"cover": 0.80, "pit_dev": 0.02}
    cell = {
        "cmp": {
            "E vs P4": _cmp(e4, e4lo),
            "E vs Ep": _cmp(0.01, 0.001),
            "E vs P": _cmp(0.01, 0.0),
        },
        "arms": {"E": arm, "P4": arm},
    }
    ctrl = {"cmp": {"E vs P": _cmp(0.0, mlo, 0.0, mrlo)}}
    return {"cacimbas": cell, "malhadinha": ctrl}


def test_the_gate_items_and_the_control_rule():
    eq = {"cacimbas": {"ok": True}, "malhadinha": {"ok": True}}
    assert ex.gate(_results(), eq)["holds"]
    assert not ex.gate(_results(e4=0.009), eq)["holds"]  # below 1 %
    assert not ex.gate(_results(e4lo=0.0), eq)["holds"]  # CI touches 0
    assert not ex.gate(_results(mlo=-0.006), eq)["items"]["7_control"]
    assert not ex.gate(_results(mrlo=-0.006), eq)["items"]["7_control"]
    assert ex.gate(_results(mlo=-0.005), eq)["items"]["7_control"]
    eq["malhadinha"]["ok"] = False
    assert not ex.gate(_results(), eq)["holds"]


def test_both_plants_map_to_the_registered_grid_point():
    lat = np.arange(90, -90.01, -0.25)
    lon = np.arange(-180, 180, 0.25)
    pts = ex.plant_points(lat, lon, ex.plant_coords())
    for pid in ex.PLANTS:
        assert (pts[pid]["grid_lat"], pts[pid]["grid_lon"]) == (-4.0, -41.0)


def test_describe_runs_offline(monkeypatch, tmp_path):
    """No live Open-Meteo from this machine: the loader reads only its cache and every
    socket connect is refused (monkeypatch restores both after the test)."""
    import socket
    from types import SimpleNamespace

    from data.sources import open_meteo as om

    monkeypatch.setattr(om, "load_or_fetch_year", om.load_or_fetch_year)
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    ex.offline()
    loc = SimpleNamespace(location_id="nowhere")
    with pytest.raises(SystemExit, match="refusing to fetch"):
        om.load_or_fetch_year(loc, 2026, root=tmp_path)
    with pytest.raises(SystemExit, match="network access refused"):
        socket.create_connection(("127.0.0.1", 9))
