"""H116a (docs/results/plants_nce_index.md): the leakage tests the pre-registration asks
before any number (section "Vazamento", items 1-7).

1. the right run: the 3 columns of D come only from the 00 UTC run of D, leads 27..51 h;
   reading a run after 00 UTC of D raises;
2. the index by hand: nce_mean / nce_sd (ddof 0) / nce_grad (coast - serra) of known
   member means; ddof 1, a flipped gradient, the speed of the mean u, v and a point in
   the wrong group are caught; one NaN point makes the hour NaN;
3. poisoning the future, zero tolerance: the realised after the production cut of D,
   the deterministic NWP after D and the ensemble runs after 00 UTC of D (to 300 and to
   0 m/s) leave R's columns and quantiles (raw, delivered, interval, dense grid) of
   every issue day <= D identical; from D-2 they move;
4. permanent red controls: reading the run of D+1 and a walk-forward fitting its own
   month are caught by 3;
5. the placebo moves only the 3 columns, by whole days of the same month;
6. P = the production plant walk-forward bit for bit; no fit sees a target of the scored
   month; R's fits carry the 3 columns; the reused modules' globals are restored;
7. the gate holds only when every item holds.

Synthetic worlds only (H86's plant world); the real run reads the local caches.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import ne_ifs_ens as ne  # noqa: E402
import plants_ens_mos as h99  # noqa: E402
import plants_ifs_ens as h86  # noqa: E402
import plants_nce_index as ex  # noqa: E402
import plants_obs_wind as pw  # noqa: E402
from sol_twostage import placebo_days  # noqa: E402
from test_plants_ifs_ens import (  # noqa: E402
    CAP,
    FEATS,
    LIGHT,
    PLANT,
    WS,
    D,
    _frame,
    _keys,
    _member,
    _wind,
)

Q3 = ["q0.1", "q0.5", "q0.9"]
DAY = pd.Timestamp("2024-07-10")
MEMBERS = 4
FACTOR = {k: 0.8 + 0.04 * n for n, k in enumerate(ex.POINTS)}  # each point its own


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plants_d1, "recipe", lambda plant: LIGHT)




def _ensemble(wind: pd.Series, seed: int = 2) -> pd.DataFrame:
    """Daily 00 UTC runs 2024-04-01..2025-01-01, leads 24..54 h every 3 h, MEMBERS
    members at the 12 points: u, v around FACTOR[point] x the true wind."""
    rng = np.random.default_rng(seed)
    inits = pd.date_range("2024-04-01", "2025-01-01", freq="D")
    grid = pd.MultiIndex.from_product(
        [inits, list(ex.POINTS), np.arange(24, 55, 3), range(MEMBERS)],
        names=["init_time", "site", "lead_h", "member"],
    ).to_frame(index=False)
    valid = (
        (grid["init_time"] + pd.to_timedelta(grid["lead_h"], "h"))
        .dt.tz_localize("UTC")
        .dt.tz_convert(FORTALEZA_TZ)
    )
    true = wind.reindex(pd.DatetimeIndex(valid)).to_numpy()
    true = np.where(np.isfinite(true), true, 8.0) * grid["site"].map(FACTOR).to_numpy()
    speed = np.clip(true + rng.normal(scale=1.0, size=len(grid)), 0.1, None)
    angle = rng.uniform(0, 2 * np.pi, len(grid))
    grid["u"] = (speed * np.cos(angle)).astype("float32")
    grid["v"] = (speed * np.sin(angle)).astype("float32")
    return grid


def _idx(raw: pd.DataFrame, days: list[pd.Timestamp]) -> pd.DataFrame:
    return ex.nce_features(raw, _keys(days)).set_index(["issue_date", "hour"])


# --------------------------------------------------------------------------- #
# 1. the right run and the right leads
# --------------------------------------------------------------------------- #


def test_columns_come_only_from_the_00utc_run_of_d_and_leads_27_to_51():
    raw = _ensemble(_wind())
    base = _idx(raw, [DAY])
    assert list(base.columns) == ex.COLS
    assert base.notna().all().all() and len(base) == 24
    other = raw.copy()  # every other run (D+1's included), scaled: nothing moves
    other.loc[other["init_time"] != DAY, ["u", "v"]] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_idx(other, [DAY]), base, check_exact=True)
    out = raw.copy()  # D's run outside 27..51 h: nothing moves
    sel = (out["init_time"] == DAY) & out["lead_h"].isin([24, 54])
    out.loc[sel, ["u", "v"]] *= np.float32(3.0)
    pd.testing.assert_frame_equal(_idx(out, [DAY]), base, check_exact=True)
    inn = raw.copy()  # D's run at 51 h moves only hours 22..23 (48..51 h)
    sel = (inn["init_time"] == DAY) & (inn["lead_h"] == 51)
    inn.loc[sel, ["u", "v"]] *= np.float32(3.0)
    moved = _idx(inn, [DAY])
    changed = [
        h
        for h in range(24)
        if not np.array_equal(moved.loc[(DAY, h)], base.loc[(DAY, h)])
    ]
    assert changed == [22, 23]


def test_an_absent_run_is_nan_and_other_sites_are_ignored():
    raw = _ensemble(_wind())
    noise = raw[raw["site"] == "S1"].assign(site="elsewhere", u=np.float32(99.0))
    both = pd.concat([raw, noise], ignore_index=True)
    pd.testing.assert_frame_equal(_idx(both, [DAY]), _idx(raw, [DAY]))
    got = _idx(raw[raw["init_time"] != DAY], [DAY, DAY + pd.Timedelta(days=1)])
    assert got.loc[DAY].isna().all().all()
    assert got.loc[DAY + pd.Timedelta(days=1)].notna().all().all()


def test_reading_a_run_after_00utc_of_d_raises(monkeypatch):
    monkeypatch.setattr(ne, "run_for", lambda day: day + pd.Timedelta(days=1))
    with pytest.raises(LeakageError):
        _idx(_ensemble(_wind()), [DAY])


# --------------------------------------------------------------------------- #
# 2. the index by hand
# --------------------------------------------------------------------------- #

# member speeds a_k at point k: serra S1..S6 = 1..6, coast L1..L6 = 7..12
SPEED = {k: float(n + 1) for n, k in enumerate([*ex.SERRA, *ex.COAST])}
HAND = {
    "nce_mean": 6.5,  # mean of 1..12
    "nce_sd": np.sqrt(143 / 12),  # population sd of 1..12
    "nce_grad": 9.5 - 3.5,  # mean(7..12) - mean(1..6)
}


def _hand_run() -> pd.DataFrame:
    """One run, two members per point at speed a_k in opposite directions (the speed of
    their mean u, v is 0, the mean of their speeds a_k)."""
    rows = [
        [DAY, k, lead, m, (a if m == 0 else -a), 0.0]
        for k, a in SPEED.items()
        for lead in range(24, 55, 3)
        for m in range(2)
    ]
    return pd.DataFrame(
        rows, columns=["init_time", "site", "lead_h", "member", "u", "v"]
    )


def _hand_check(got: pd.DataFrame) -> None:
    for c, v in HAND.items():
        np.testing.assert_allclose(got[c].to_numpy(float), v, rtol=0, atol=1e-12)


def test_the_index_is_the_hand_value():
    assert ex.SERRA == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert ex.COAST == ["L1", "L2", "L3", "L4", "L5", "L6"]
    _hand_check(_idx(_hand_run(), [DAY]))


def _red(monkeypatch, fn) -> None:  # noqa: ANN001
    real = ex.index_columns
    monkeypatch.setattr(ex, "index_columns", lambda m: fn(real(m), m))
    with pytest.raises(AssertionError):
        _hand_check(_idx(_hand_run(), [DAY]))


def test_red_ddof_1_is_caught(monkeypatch):
    def ddof1(out, m):  # noqa: ANN001
        return out.assign(nce_sd=m[list(ex.POINTS)].to_numpy(float).std(1, ddof=1))

    _red(monkeypatch, ddof1)


def test_red_a_flipped_gradient_is_caught(monkeypatch):
    _red(monkeypatch, lambda out, m: out.assign(nce_grad=-out["nce_grad"]))


def test_red_a_point_in_the_wrong_group_is_caught(monkeypatch):
    monkeypatch.setattr(ex, "SERRA", [*ex.SERRA[:5], "L1"])
    monkeypatch.setattr(ex, "COAST", ["S6", *ex.COAST[1:]])
    with pytest.raises(AssertionError):
        _hand_check(_idx(_hand_run(), [DAY]))


def test_red_the_speed_of_the_mean_u_v_is_caught(monkeypatch):
    real = ne.member_speeds

    def mean_wind(raw):  # noqa: ANN001  red: the speed of the ensemble-mean u and v
        keys = ["init_time", "site", "lead_h"]
        m = raw.groupby(keys, as_index=False)[["u", "v"]].mean()
        return real(raw[[*keys, "member"]].merge(m, on=keys))

    monkeypatch.setattr(ne, "member_speeds", mean_wind)
    with pytest.raises(AssertionError):
        _hand_check(_idx(_hand_run(), [DAY]))


def test_one_nan_point_makes_the_hours_three_columns_nan():
    raw = _hand_run()
    hit = (raw["site"] == "L4") & (raw["lead_h"] == 30) & (raw["member"] == 1)
    raw.loc[hit, "u"] = np.nan
    got = _idx(raw, [DAY])
    nan_hours = [h for h in range(24) if got.loc[(DAY, h)].isna().all()]
    assert nan_hours == [1, 2, 3, 4, 5]  # leads 28..32 h read the 30 h value
    assert got.drop(index=[(DAY, h) for h in nan_hours]).notna().all().all()


# --------------------------------------------------------------------------- #
# 3-4. poisoning the future and the red controls
# --------------------------------------------------------------------------- #


def _run_r(frame: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = ex.nce_features(raw, frame)
    r = ex.raw_arms(frame, FEATS, PLANT, idx, None, ("R",))["R"]
    return idx, h99.deliver(r, PLANT, _member(frame), ex.W_PROD)


def _poisoned(start: pd.Timestamp, speed: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two extremes (300 and 0 m/s): one can share the top (or bottom) leaf with a
    windy (or calm) real day, the pair cannot."""
    wind = _wind()
    frame, raw = _frame(wind), _ensemble(wind)
    frame.loc[frame["target_time"] > obs_cutoff(start), "y"] = CAP
    frame.loc[frame["issue_date"] > start.normalize(), WS] = 10 * speed
    late = raw["init_time"] > start.normalize()
    raw.loc[late, "u"], raw.loc[late, "v"] = np.float32(speed), np.float32(0.0)
    return frame, raw


def _same_through(a: tuple, b: tuple, day: pd.Timestamp) -> bool:
    (ia, da), (ib, db) = a, b
    same = np.array_equal(
        ia.loc[ia["issue_date"] <= day, ex.COLS].to_numpy(float),
        ib.loc[ib["issue_date"] <= day, ex.COLS].to_numpy(float),
        equal_nan=True,
    )
    ra, rb = da.attrs["raw"], db.attrs["raw"]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    for c in Q3:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    ka, kb = da["issue_date"] <= day, db["issue_date"] <= day
    same &= da[ka].index.equals(db[kb].index)
    for c in [*Q3, "conf_lo", "conf_hi"]:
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
    base = _run_r(_frame(wind), _ensemble(wind))
    same = all(_same_through(base, _run_r(*_poisoned(D, s)), D) for s in (300.0, 0.0))
    early = _same_through(base, _run_r(*_poisoned(D - pd.Timedelta(days=2), 300.0)), D)
    return same, early


def test_poisoning_after_the_cut_changes_nothing_and_before_it_does():
    same, same_early = _poison_check()
    assert same  # zero tolerance through D
    assert not same_early  # the test is not empty


def test_red_control_reading_the_run_of_d_plus_1_is_caught(monkeypatch):
    real = ne.member_speeds

    def leaky(raw):  # noqa: ANN001  the run of D+1 dressed as the run of D
        return {t - pd.Timedelta(days=1): a for t, a in real(raw).items()}

    monkeypatch.setattr(ne, "member_speeds", leaky)
    same, _ = _poison_check()
    assert not same


def test_red_control_a_walk_forward_fitting_its_own_month_is_caught(monkeypatch):
    def month_end(month):  # noqa: ANN001  red: training to the end of the scored month
        return obs_cutoff(month + pd.offsets.MonthBegin(1))

    monkeypatch.setattr(pw, "obs_cutoff", month_end)
    same, _ = _poison_check()
    assert not same


# --------------------------------------------------------------------------- #
# 5-6. placebo, production intact, no fit of the scored month, globals restored
# --------------------------------------------------------------------------- #


def _world() -> tuple[pd.DataFrame, pd.DataFrame]:
    wind = _wind()
    frame = _frame(wind)
    return frame, ex.nce_features(_ensemble(wind), frame)


def test_the_placebo_moves_only_the_columns_by_whole_days_within_the_month():
    frame, idx = _world()
    fr = ex.attach(frame, idx)
    plc = placebo_days(fr, ex.COLS)
    other = [c for c in fr.columns if c not in ex.COLS]
    pd.testing.assert_frame_equal(plc[other], fr[other])
    assert not np.array_equal(
        plc[ex.COLS].to_numpy(), fr[ex.COLS].to_numpy(), equal_nan=True
    )
    key = fr.set_index(["issue_date", "hour"])[ex.COLS]
    for day, rows in plc[plc["issue_date"] >= "2024-04-01"].groupby("issue_date"):
        donors = {
            d
            for d in fr["issue_date"].unique()
            if np.array_equal(
                key.loc[d].to_numpy(),
                rows.set_index("hour")[ex.COLS].to_numpy(),
                equal_nan=True,
            )
        }
        assert len(donors) == 1
        assert pd.Timestamp(donors.pop()).to_period("M") == day.to_period("M")


def test_attach_keeps_the_rows_and_march_2024_is_nan():
    frame, idx = _world()
    fr = ex.attach(frame, idx)
    assert fr.index.equals(frame.index)
    pd.testing.assert_frame_equal(fr[frame.columns], frame)
    march = (fr["issue_date"] < "2024-04-01").to_numpy()
    assert fr.loc[march, ex.COLS].isna().all().all()
    assert fr.loc[~march, ex.COLS].notna().all().all()


def test_p_is_the_production_plant_walk_forward_bit_for_bit():
    frame, idx = _world()
    mine = ex.raw_arms(frame, FEATS, PLANT, idx, None, ("P",))["P"]
    prod = pw.walk_forward(frame, FEATS, plant=PLANT)
    pd.testing.assert_frame_equal(mine, prod)


def test_no_fit_sees_a_target_of_the_scored_month(monkeypatch):
    seen = []
    real = pw.D1QuantileModel

    class Spy(real):
        def fit(self, train, **kw):  # noqa: ANN001, ANN003
            seen.append(
                (train["issue_date"].min(), train["target_time"].max(), self.features)
            )
            return super().fit(train, **kw)

    monkeypatch.setattr(pw, "D1QuantileModel", Spy)
    frame, idx = _world()
    ex.raw_arms(frame, FEATS, PLANT, idx, None, ("R", "Rp"))
    months = pd.date_range("2024-10-01", "2024-12-01", freq="MS")
    assert len(seen) == 2 * len(months)
    for (first, last, feats), month in zip(seen, [*months, *months], strict=True):
        assert first >= pd.Timestamp("2024-03-01")
        assert last <= obs_cutoff(month)
        assert set(ex.COLS) <= set(feats)


def test_r_fits_the_real_columns_and_rp_the_placebo_ones(monkeypatch):
    seen = []
    real = pw.D1QuantileModel

    class Spy(real):
        def fit(self, train, **kw):  # noqa: ANN001, ANN003
            seen.append(train[["issue_date", "hour", *ex.COLS]].copy())
            return super().fit(train, **kw)

    monkeypatch.setattr(pw, "D1QuantileModel", Spy)
    frame, idx = _world()
    fr = ex.attach(frame, idx)
    plc = placebo_days(fr, ex.COLS)
    for arm, want in (("R", fr), ("Rp", plc)):
        seen.clear()
        ex.raw_arms(frame, FEATS, PLANT, idx, None, (arm,))
        got = seen[-1]
        np.testing.assert_array_equal(
            got[ex.COLS].to_numpy(float), want.loc[got.index, ex.COLS].to_numpy(float)
        )


def test_arm_e_carries_h86s_columns_and_needs_them(monkeypatch):
    frame, idx = _world()
    with pytest.raises(ValueError, match="H86"):
        ex.raw_arms(frame, FEATS, PLANT, idx, None, ("E",))
    seen = []
    real = pw.D1QuantileModel

    class Spy(real):
        def fit(self, train, **kw):  # noqa: ANN001, ANN003
            seen.append(self.features)
            return super().fit(train, **kw)

    monkeypatch.setattr(pw, "D1QuantileModel", Spy)
    ens86 = idx[["issue_date", "hour"]].assign(**{c: idx["nce_mean"] for c in h86.COLS})
    ex.raw_arms(frame, FEATS, PLANT, idx, ens86, ("E",))
    assert seen and all(set(h86.COLS) <= set(f) for f in seen)
    assert all(not set(ex.COLS) & set(f) for f in seen)


def test_the_module_globals_are_restored_after_use():
    sites, cols, obs = ne.SITES, ne.ENS_COLS, pw.OBS_COLS
    frame, idx = _world()
    ex.raw_arms(frame, FEATS, PLANT, idx, None, ("R",))
    assert ne.SITES is sites and ne.ENS_COLS is cols and pw.OBS_COLS is obs


def test_delivery_is_production_with_and_without_members():
    frame, idx = _world()
    raws = ex.raw_arms(frame, FEATS, PLANT, idx, None, ("P", "R"))
    members = _member(frame)
    out = ex.deliver_all(raws, PLANT, members)
    assert set(out) == {"P", "R", "P_L", "R_L"}
    ref = h99.deliver(raws["P"], PLANT, members, 0.8)
    pd.testing.assert_frame_equal(out["P"], ref)
    np.testing.assert_array_equal(out["P"].attrs["dense"], ref.attrs["dense"])
    pd.testing.assert_frame_equal(out["R_L"], h99.deliver(raws["R"], PLANT, {}, 0.8))


# --------------------------------------------------------------------------- #
# the download: exact grid points, listing and manifest
# --------------------------------------------------------------------------- #


def test_grid_points_are_exact_and_an_off_grid_point_stops(monkeypatch):
    lat = np.arange(90, -90.01, -0.25)
    lon = np.arange(-180, 180, 0.25)
    pts = ex.grid_points(lat, lon)
    for k, (la, lo) in ex.POINTS.items():
        assert lat[pts[k]["i"]] == la and lon[pts[k]["j"]] == lo
    monkeypatch.setitem(ex.POINTS, "S1", (-3.51, -41.0))
    with pytest.raises(SystemExit, match="S1"):
        ex.grid_points(lat, lon)


def test_check_inputs_stops_on_other_points_or_changed_files(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "2024-04-01.parquet").write_bytes(b"run")
    monkeypatch.setattr(ex, "RAW_DIR", tmp_path)
    monkeypatch.setattr(ex, "RUNS_DIR", runs)
    monkeypatch.setattr(ex, "MANIFEST", tmp_path / "manifest.json")
    pts = {
        k: {"grid_lat": la, "grid_lon": lo, "km": 0.0}
        for k, (la, lo) in ex.POINTS.items()
    }
    (tmp_path / "listing.json").write_text(json.dumps({"points": pts}))
    ex.write_manifest()
    assert ex.check_inputs()["points_ok"]
    (runs / "2024-04-01.parquet").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="manifest"):
        ex.check_inputs()
    ex.write_manifest()
    pts["L6"]["grid_lon"] = -40.0
    (tmp_path / "listing.json").write_text(json.dumps({"points": pts}))
    with pytest.raises(SystemExit, match="registry"):
        ex.check_inputs()


def test_the_standard_metrics_names_go_back_to_r():
    out = ex._rename_std(
        {
            "info": {"Q": "kept"},
            "todas": {
                "point": {"P": 1, "Q": 2, "Qp": 3},
                "ci": {"Q-P": 4, "Q-prog": 5, "Qp": 6},
            },
            "com": None,
        }
    )
    assert out["info"] == {"Q": "kept"} and out["com"] is None
    assert out["todas"]["point"] == {"P": 1, "R": 2, "Rp": 3}
    assert out["todas"]["ci"] == {"R-P": 4, "R-prog": 5, "Rp": 6}


# --------------------------------------------------------------------------- #
# 7. the gate
# --------------------------------------------------------------------------- #


def _cmp(g: float, lo: float, g26: float = 0.01, rmse: float = 0.01) -> dict:
    return {
        "crps95": [g, lo, g + 0.01],
        "crps95_2026": [g26, g26 - 0.01, g26 + 0.01],
        "rmse": [rmse, rmse - 0.004, rmse + 0.01],
        "rmse_2026": [rmse, rmse - 0.01, rmse + 0.01],
    }


def _results() -> tuple[dict, dict]:
    cell = {
        "cmp": {"R vs P": _cmp(0.02, 0.005), "R vs Rp": _cmp(0.01, 0.001)},
        "arms": {"R": {"cover": 0.80}},
        "nan": dict.fromkeys(ex.COLS, 0.0),
    }
    ctrl = {
        "cmp": {"R vs P": _cmp(-0.001, -0.004, rmse=-0.0005)},
        "arms": {"R": {"cover": 0.80}},
        "nan": dict.fromkeys(ex.COLS, 0.0),
    }
    return {ex.CELL: cell, ex.CONTROL: ctrl}, {p: {"ok": True} for p in ex.PLANTS}


def test_the_gate_holds_only_when_every_item_holds():
    assert ex.gate(*_results())["holds"]  # the control asks only the lower bound
    res, eq = _results()
    res[ex.CELL]["cmp"]["R vs P"] = _cmp(0.02, -0.001)
    assert ex.gate(res, eq)["items"]["1_crps"] is False
    res, eq = _results()
    res[ex.CELL]["cmp"]["R vs Rp"] = _cmp(0.01, -0.001)
    assert ex.gate(res, eq)["items"]["2_placebo"] is False
    res, eq = _results()
    res[ex.CELL]["cmp"]["R vs P"] = _cmp(0.02, 0.005, g26=-0.001)
    assert ex.gate(res, eq)["items"]["3_2026"] is False
    res, eq = _results()
    res[ex.CELL]["cmp"]["R vs P"] = _cmp(0.02, 0.005, rmse=-0.001)
    assert ex.gate(res, eq)["items"]["4_rmse"] is False
    res, eq = _results()
    res[ex.CELL]["arms"]["R"]["cover"] = 0.84
    assert ex.gate(res, eq)["items"]["5_cover"] is False
    res, eq = _results()
    res[ex.CONTROL]["cmp"]["R vs P"] = _cmp(0.001, -0.006)
    assert ex.gate(res, eq)["items"]["6_control"] is False
    res, eq = _results()
    res[ex.CONTROL]["cmp"]["R vs P"] = _cmp(0.001, -0.004, rmse=-0.002)
    assert ex.gate(res, eq)["items"]["6_control"] is False  # rmse lower -0.6 %
    res, eq = _results()
    res[ex.CONTROL]["nan"][ex.COLS[0]] = 0.031
    assert ex.gate(res, eq)["items"]["7_equality"] is False
    res, eq = _results()
    eq[ex.CELL]["ok"] = False
    assert not ex.gate(res, eq)["holds"]
    for k in ex.ITEMS:
        assert k in ex.gate(*_results())["items"]
