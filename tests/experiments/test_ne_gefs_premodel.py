"""H105a (docs/results/ne_gefs_premodel.md): the tests the pre-registration asks before
any number (section "Vazamento", items 1-8), on synthetic GEFS runs and a synthetic
wind frame (the real run reads data/raw/gefs/ and the production caches).

1. the pre-model never sees 2024: its rows end at 2023-12-31 23:00 BRT, and poisoning
   every label from 2024-01-01 and the GEFS of the issues from 2024-01-01 leaves the
   fitted pre-model (its trees and its predictions) identical;
2. permanent red control: training it up to the end of the frame is caught by 1;
3. poisoning the future through a walk-forward of G leaves the month identical;
4. only the 00 UTC run of D: later runs leave D's columns, the run of D moves them; a
   later run or a lead outside 27..50 h raises;
5. hand values: de-accumulation, blocks, wind interpolation, the 16-member rule, the
   division by the scale;
6. placebo: Gp moves only the three columns, whole days within the calendar month;
7. P is production bit for bit, and the study leaves the frame untouched;
8. network: describe refuses every connection, fetch the Open-Meteo hosts.
Plus: the Holm gate and the registered text.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_gefs_premodel as ex  # noqa: E402
import ne_solar_kt as kt  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from operational_d1 import NWP_TRAIN_START, walk_forward  # noqa: E402

from data.contracts import FORTALEZA_TZ  # noqa: E402
from data.operational import obs_cutoff  # noqa: E402
from models import d1  # noqa: E402
from models.forecasting import LeakageError  # noqa: E402

FEATS = ["hour", "doy_sin", "doy_cos", "last_obs"]
MONTH = pd.Timestamp("2024-10-01")
N_MEMBERS = 16
START = "2023-09-01"
DAYS = 455  # through 2024-11-28


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 20)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _raw(days: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    """One 00 UTC run per day, four points, leads 27..51 h, 16 members; the wind speed
    follows a 9-day cycle so the target can learn from it."""
    rng = np.random.default_rng(seed)
    sites = list(ex.POINTS)
    n_l, n_m, n_s = len(ex.LEADS), N_MEMBERS, len(sites)
    per = n_s * n_l * n_m
    t = np.arange(len(days))
    base = np.repeat(8 + 3 * np.sin(2 * np.pi * t / 9), per)
    return pd.DataFrame(
        {
            "init_time": np.repeat(days.to_numpy(), per),
            "site": np.tile(np.repeat(sites, n_l * n_m), len(days)),
            "lead_h": np.tile(np.repeat(ex.LEADS, n_m), len(days) * n_s),
            "member": np.tile(np.arange(n_m), len(days) * n_s * n_l),
            "u": base + rng.normal(0, 1, per * len(days)),
            "v": rng.normal(0, 1, per * len(days)),
            "sw": rng.uniform(0, 900, per * len(days)),
        }
    )


def _frame(raw: pd.DataFrame, days: int = DAYS, start: str = START) -> pd.DataFrame:
    """A wind frame whose y follows the mean GEFS wind of the target hour."""
    rng = np.random.default_rng(3)
    issue = pd.date_range(start, periods=days)
    f = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    naive = f["issue_date"] + pd.to_timedelta(24 + f["hour"], "h")
    f["target_time"] = naive.dt.tz_localize(FORTALEZA_TZ)
    doy = pd.DatetimeIndex(naive).dayofyear.to_numpy()
    f["doy_sin"], f["doy_cos"] = (
        np.sin(2 * np.pi * doy / 365),
        np.cos(2 * np.pi * doy / 365),
    )
    f["clearsky_ghi"] = 0.0
    g = ex.gefs_features(raw, f)
    f["scale"] = 10_000.0
    f["last_obs"] = 5_000.0 + rng.normal(0, 200, len(f))
    f["y"] = np.clip(
        600 * g[ex.WS_COLS].mean(axis=1).to_numpy() + rng.normal(0, 300, len(f)),
        0,
        None,
    )
    return f


@pytest.fixture(scope="module")
def world() -> tuple[pd.DataFrame, pd.DataFrame]:
    days = pd.date_range(START, periods=DAYS)
    raw = _raw(days)
    return raw, _frame(raw)


def _with_gefs(raw: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    g = ex.gefs_features(raw, frame)
    return ex.with_columns(frame, g[ex.WS_COLS].set_axis(frame.index))


# --------------------------------------------------------------------------- #
# 1-2. The pre-model never sees 2024
# --------------------------------------------------------------------------- #


def _poison_2024(
    raw: pd.DataFrame, fg: pd.DataFrame, seed: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    r, f = raw.copy(), fg.copy()
    late = r["init_time"] >= pd.Timestamp("2024-01-01")
    r.loc[late, ["u", "v", "sw"]] = rng.uniform(0, 40, (int(late.sum()), 3))
    late_y = f["target_time"] >= pd.Timestamp("2024-01-01", tz=FORTALEZA_TZ)
    f.loc[late_y, "y"] = rng.uniform(0, 3e4, int(late_y.sum()))
    late_i = f["issue_date"] >= pd.Timestamp("2024-01-01")
    f.loc[late_i, ex.WS_COLS] = rng.uniform(0, 40, (int(late_i.sum()), len(ex.WS_COLS)))
    return r, f


def _dump(model: d1.D1QuantileModel) -> list[str]:
    return [m.booster_.model_to_string() for m in model._models.values()]


def test_the_premodel_rows_end_before_2024(world) -> None:  # noqa: ANN001
    raw, frame = world
    rows = ex.premodel_rows(_with_gefs(raw, frame), "eol")
    assert rows["target_time"].max() <= ex.TRAIN_LAST_TARGET
    assert rows["target_time"].max() < pd.Timestamp("2024-01-01", tz=FORTALEZA_TZ)
    assert rows["issue_date"].min() >= ex.TRAIN_FIRST_ISSUE
    assert rows[ex.WS_COLS].notna().all().all() and (rows["scale"] > 0).all()


def test_poisoning_2024_leaves_the_premodel_identical(world) -> None:  # noqa: ANN001
    raw, frame = world
    fg = _with_gefs(raw, frame)
    _, fp = _poison_2024(raw, fg)
    clean, poisoned = ex.fit_premodel(fg, "eol"), ex.fit_premodel(fp, "eol")
    assert _dump(clean) == _dump(poisoned)
    pd.testing.assert_frame_equal(
        ex.pre_columns(clean, fg, "eol"), ex.pre_columns(poisoned, fg, "eol")
    )


def test_red_control_training_through_the_frame_end_is_caught(
    world, monkeypatch
) -> None:  # noqa: ANN001
    raw, frame = world
    fg = _with_gefs(raw, frame)
    _, fp = _poison_2024(raw, fg)
    monkeypatch.setattr(ex, "TRAIN_LAST_TARGET", fg["target_time"].max())
    clean, poisoned = ex.fit_premodel(fg, "eol"), ex.fit_premodel(fp, "eol")
    assert _dump(clean) != _dump(poisoned)


# --------------------------------------------------------------------------- #
# 3. Poisoning the future through a walk-forward of G
# --------------------------------------------------------------------------- #


def _month_preds(raw: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    fg = _with_gefs(raw, frame)
    fs = ex.with_columns(frame, ex.pre_columns(ex.fit_premodel(fg, "eol"), fg, "eol"))
    out = kt.walk_forward_arm(fs, [*FEATS, *ex.PRE_COLS])
    return out.loc[
        out["issue_date"].dt.to_period("M") == MONTH.to_period("M"), kt.Q
    ].to_numpy()


def test_poisoning_the_future_does_not_change_the_month_of_g(world) -> None:  # noqa: ANN001
    raw, frame = world
    last_issue = MONTH + pd.offsets.MonthEnd(0)
    rng = np.random.default_rng(11)
    r, f = raw.copy(), frame.copy()
    late = r["init_time"] > last_issue
    r.loc[late, ["u", "v", "sw"]] = rng.uniform(0, 40, (int(late.sum()), 3))
    late_y = f["target_time"] > obs_cutoff(MONTH)
    f.loc[late_y, "y"] = rng.uniform(0, 3e4, int(late_y.sum()))
    later = f["issue_date"].dt.to_period("M") > MONTH.to_period("M")
    f.loc[later, "last_obs"] = rng.uniform(0, 9e3, int(later.sum()))
    base = _month_preds(raw, frame)
    np.testing.assert_array_equal(base, _month_preds(r, f))
    # the run of the month's last issue day does move the month
    r2 = raw.copy()
    r2.loc[r2["init_time"] == last_issue, "u"] += 15.0
    assert not np.array_equal(base, _month_preds(r2, frame))


# --------------------------------------------------------------------------- #
# 4. Only the 00 UTC run of D
# --------------------------------------------------------------------------- #


def test_only_the_run_of_d_enters_the_columns_of_d(world) -> None:  # noqa: ANN001
    raw, frame = world
    day = pd.Timestamp("2024-05-10")
    keys = frame[frame["issue_date"] == day]
    base = ex.gefs_features(raw, keys)
    r = raw.copy()
    r.loc[r["init_time"] > day, ["u", "v", "sw"]] = 99.0
    pd.testing.assert_frame_equal(base, ex.gefs_features(r, keys))
    r.loc[r["init_time"] == day, ["u", "sw"]] += 5.0
    moved = ex.gefs_features(r, keys)
    assert not np.allclose(moved[ex.WS_COLS], base[ex.WS_COLS])
    assert not np.allclose(moved[ex.SW_COLS], base[ex.SW_COLS])


def test_a_later_run_or_a_lead_outside_the_window_raises(world, monkeypatch) -> None:  # noqa: ANN001
    raw, frame = world
    keys = frame[frame["issue_date"] == pd.Timestamp("2024-05-10")].copy()
    shifted = keys.assign(target_time=keys["target_time"] + pd.Timedelta(hours=1))
    with pytest.raises(LeakageError, match="leads"):
        ex.gefs_features(raw, shifted)
    import ne_ifs_ens

    monkeypatch.setattr(
        ne_ifs_ens,
        "run_for",
        lambda d: pd.Timestamp(d).normalize() + pd.Timedelta(days=1),
    )
    with pytest.raises(LeakageError, match="after 00 UTC"):
        ex.gefs_features(raw, keys)


def test_an_absent_run_leaves_the_day_nan(world) -> None:  # noqa: ANN001
    raw, frame = world
    day = pd.Timestamp("2024-05-10")
    keys = frame[frame["issue_date"] == day]
    got = ex.gefs_features(raw[raw["init_time"] != day], keys)
    assert got[[*ex.WS_COLS, *ex.SW_COLS]].isna().all().all()


# --------------------------------------------------------------------------- #
# 5. Hand values
# --------------------------------------------------------------------------- #


def test_sw_blocks_deaccumulate_the_six_hour_means_by_hand() -> None:
    # leads 27..51: 27 (03 UTC, 3 h), 30 (06 UTC, 6 h), 33 (09, 3 h), 36 (12, 6 h), ...
    v = np.array([[100.0, 200.0, 50.0, 80.0, 10.0, 20.0, 400.0, 300.0, 5.0]])[..., None]
    got = ex.sw_blocks(v)[0, :, 0]
    want = [
        2 * 200 - 100,  # 30: 6 h mean 00-06 -> 03-06
        50,  # 33
        2 * 80 - 50,  # 36
        10,  # 39
        max(2 * 20 - 10, 0),  # 42
        400,  # 45
        2 * 300 - 400,  # 48
        5,  # 51
    ]
    np.testing.assert_allclose(got, want)
    # a negative de-accumulation is clipped at 0
    v2 = np.array([300.0, 100.0, *[0.0] * 7]).reshape(1, 9, 1)
    assert ex.sw_blocks(v2)[0, 0, 0] == 0.0


def test_member_mean_needs_sixteen_finite_members() -> None:
    w = np.arange(20, dtype=float)
    assert ex.member_mean(w) == pytest.approx(9.5)
    w[:4] = np.nan  # 16 left
    assert ex.member_mean(w) == pytest.approx(np.mean(np.arange(4, 20)))
    w[4] = np.nan  # 15 left
    assert np.isnan(ex.member_mean(w))


def _one_run(day: pd.Timestamp, u: np.ndarray, sw: np.ndarray) -> pd.DataFrame:
    """A run with the same values at every point and member: ``u``, ``sw`` by lead."""
    sites = list(ex.POINTS)
    rows = [
        (day, s, lead, m, u[i], 0.0, sw[i])
        for s in sites
        for i, lead in enumerate(ex.LEADS)
        for m in range(N_MEMBERS)
    ]
    return pd.DataFrame(
        rows, columns=["init_time", "site", "lead_h", "member", "u", "v", "sw"]
    )


def test_the_columns_of_an_hour_by_hand() -> None:
    day = pd.Timestamp("2024-05-10")
    u = (
        np.arange(9, dtype=float) * 3.0
    )  # 0, 3, ..., 24 at leads 27..51: speed = lead - 27
    sw = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
    raw = _one_run(day, u, sw)
    hours = np.array([0, 1, 2, 5, 23])
    naive = day + pd.to_timedelta(24 + hours, "h")
    keys = pd.DataFrame(
        {
            "issue_date": day,
            "hour": hours,
            "target_time": pd.DatetimeIndex(naive).tz_localize(FORTALEZA_TZ),
        }
    )
    got = ex.gefs_features(raw, keys)
    lead = 27 + hours  # BRT hour h of D+1 is UTC h + 3 of D+1
    np.testing.assert_allclose(got["gefs_ws_fortaleza"], lead - 27.0)
    np.testing.assert_allclose(got["gefs_ws_caetite"], lead - 27.0)
    # hour [27, 28) -> block (27, 30], end 30 (06 UTC: 2 * 20 - 10); [28, 29), [29, 30)
    # too; [32, 33) -> block end 33 (09 UTC, a 3 h mean: 30); [50, 51) -> block end 51
    # (03 UTC: 90)
    np.testing.assert_allclose(got["gefs_sw_juazeiro"], [30.0, 30.0, 30.0, 30.0, 90.0])
    np.testing.assert_allclose(got["gefs_sw_caetite"], [30.0, 30.0, 30.0, 30.0, 90.0])


def test_pre_columns_are_the_sorted_quantiles_over_the_scale(world) -> None:  # noqa: ANN001
    raw, frame = world
    fg = _with_gefs(raw, frame)
    model = ex.fit_premodel(fg, "eol")
    cols = ex.pre_columns(model, fg, "eol")
    mw = model.predict(fg).to_numpy(float)
    np.testing.assert_allclose(cols.to_numpy(), mw / 10_000.0, rtol=0, atol=1e-15)
    assert (np.diff(cols.to_numpy(), axis=1) >= 0).all()
    hole = fg.copy()
    hole.loc[hole.index[:24], "gefs_ws_mossoro"] = np.nan
    assert ex.pre_columns(model, hole, "eol").iloc[:24].isna().all().all()


# --------------------------------------------------------------------------- #
# 6. Placebo, 7. production
# --------------------------------------------------------------------------- #


def test_the_placebo_moves_only_the_columns_whole_days_within_the_month(world) -> None:  # noqa: ANN001
    raw, frame = world
    fg = _with_gefs(raw, frame)
    fs = ex.with_columns(frame, ex.pre_columns(ex.fit_premodel(fg, "eol"), fg, "eol"))
    sp = ex.placebo(fs)
    other = [c for c in fs.columns if c not in ex.PRE_COLS]
    pd.testing.assert_frame_equal(sp[other], fs[other])
    assert not sp[ex.PRE_COLS].equals(fs[ex.PRE_COLS])
    by_day = {
        d: g.sort_values("hour")[ex.PRE_COLS].to_numpy()
        for d, g in fs.groupby("issue_date")
    }
    for day, g in sp.groupby("issue_date"):
        vals = g.sort_values("hour")[ex.PRE_COLS].to_numpy()
        donors = [
            d
            for d, v in by_day.items()
            if v.shape == vals.shape and np.array_equal(v, vals)
        ]
        assert donors, day  # the 24 hours of one donor day
        assert any(d.to_period("M") == pd.Timestamp(day).to_period("M") for d in donors)


def test_p_is_production_bit_for_bit_and_the_frame_stays(world) -> None:  # noqa: ANN001
    raw, frame = world
    snap = frame.copy()
    ours = kt.walk_forward_arm(frame, FEATS)
    prod = walk_forward(frame, FEATS, NWP_TRAIN_START)
    pd.testing.assert_frame_equal(ours, prod)
    fg = _with_gefs(raw, frame)
    ex.with_columns(frame, ex.pre_columns(ex.fit_premodel(fg, "eol"), fg, "eol"))
    pd.testing.assert_frame_equal(frame, snap)


def test_g0_takes_the_premodel_quantiles_times_the_scale(world) -> None:  # noqa: ANN001
    raw, frame = world
    fg = _with_gefs(raw, frame)
    fs = ex.with_columns(frame, ex.pre_columns(ex.fit_premodel(fg, "eol"), fg, "eol"))
    p = kt.walk_forward_arm(frame, FEATS)
    g0 = ex.g0_raw(p, fs)
    np.testing.assert_allclose(
        g0[kt.Q].to_numpy(), fs.loc[p.index, ex.PRE_COLS].to_numpy() * 10_000.0
    )
    pd.testing.assert_frame_equal(g0.drop(columns=kt.Q), p.drop(columns=kt.Q))


# --------------------------------------------------------------------------- #
# Gate, network, document
# --------------------------------------------------------------------------- #


def _res(lo975: float, lo95: float) -> dict:
    ok = [0.02, 0.01, 0.03]
    cmp = {
        "crps_2": [0.02, lo975, 0.04],
        "crps_1": [0.02, lo95, 0.04],
        "crps95_2026": ok,
        "rmse": ok,
        "rmse_2026": ok,
    }
    arm = {"cover": 0.80, "pit_dev": 0.03}
    return {
        "cmp": {"G vs P": cmp, "G vs Gp": {"crps_1": ok}},
        "arms": {"P": dict(arm), "G": dict(arm)},
        "equality": {"ok": True},
    }


def test_gate_holm_with_two_series() -> None:
    g = ex.gate({"eol": _res(0.01, 0.02), "sol": _res(-0.001, 0.001)})
    assert (
        g["cells"]["eol"]["holds"] and g["cells"]["sol"]["holds"]
    )  # step down to 95 %
    g = ex.gate({"eol": _res(-0.001, 0.02), "sol": _res(-0.001, 0.001)})
    assert not g["cells"]["eol"]["holds"] and not g["cells"]["sol"]["holds"]
    g = ex.gate({"eol": _res(0.01, 0.02), "sol": _res(-0.01, -0.001)})
    assert g["cells"]["eol"]["holds"] and not g["cells"]["sol"]["holds"]
    r = _res(0.01, 0.02)
    r["cmp"]["G vs Gp"]["crps_1"] = [0.01, -0.001, 0.02]
    assert not ex.gate({"eol": r, "sol": _res(0.01, 0.02)})["cells"]["eol"]["items"][
        "2_placebo"
    ]
    r = _res(0.01, 0.02)
    r["cmp"]["G vs P"]["crps95_2026"] = [-0.001, -0.01, 0.01]
    assert not ex.gate({"eol": r, "sol": _res(0.01, 0.02)})["cells"]["eol"]["holds"]
    r = _res(0.01, 0.02)
    r["arms"]["G"]["cover"] = 0.775
    assert not ex.gate({"eol": r, "sol": _res(0.01, 0.02)})["cells"]["eol"]["items"][
        "5_calib"
    ]
    r = _res(0.01, 0.02)
    r["arms"]["G"]["pit_dev"] = 0.041
    assert not ex.gate({"eol": r, "sol": _res(0.01, 0.02)})["cells"]["eol"]["items"][
        "5_calib"
    ]
    r = _res(0.01, 0.02)
    r["equality"]["ok"] = False
    assert not ex.gate({"eol": r, "sol": _res(0.01, 0.02)})["cells"]["eol"]["holds"]


@pytest.fixture
def restore_network(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, getattr(socket, name))
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, getattr(socket.socket, name))


def test_fetch_refuses_the_open_meteo_hosts(restore_network) -> None:  # noqa: ANN001
    ex.guard("fetch")
    for host in (
        "api.open-meteo.com",
        "previous-runs-api.open-meteo.com",
        "historical-forecast-api.open-meteo.com",
    ):
        with pytest.raises(RuntimeError, match="refused"):
            socket.getaddrinfo(host, 443)


def test_describe_refuses_every_connection(restore_network) -> None:  # noqa: ANN001
    ex.guard("describe")
    with pytest.raises(RuntimeError, match="forbidden"):
        socket.create_connection(("dynamical.org", 443))


def test_doc_keeps_the_registered_text() -> None:
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
