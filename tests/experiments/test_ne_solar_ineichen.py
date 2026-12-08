"""H113a (docs/results/ne_solar_ineichen.md): the tests the pre-registration asks before
any number (section "Vazamento e oráculo", items 1-6), on a synthetic solar frame whose
three NWPs at the three sites carry the target hour's irradiance.

1. the Ineichen oracle: the published formula by hand at zenith 0, and the study's
   clear sky at juazeiro at a target hour whose middle is ~0.7 deg from the zenith;
2. the columns are pointwise (a row reads its own target time and ``_next`` columns);
3. poisoning the future in the walk-forward, zero tolerance on K and Kp, and the
   positive control (an issue day's NWP inside the month moves K);
4. P is production bit for bit, the frame stays, K / Kp / Kh are the registered frames;
5. a production feature list with one of the new columns stops the study;
6. describe goes through the no-network guard first, and the guard refuses connections.
Plus: the gate and the registered text.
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

import ne_solar_ineichen as ex  # noqa: E402
import pvlib  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from operational_d1 import NWP_TRAIN_START, walk_forward  # noqa: E402
from sol_twostage import placebo_days  # noqa: E402

from data.contracts import FORTALEZA_TZ  # noqa: E402
from data.operational import obs_cutoff  # noqa: E402
from data.sources import open_meteo as om  # noqa: E402
from models import d1  # noqa: E402

T = pd.Timestamp
START = T("2024-03-01")
N_DAYS = 260  # issue days 2024-03-01..2024-11-15
MONTH = T("2024-10-01")
# production's names of the NWP mean over the target hour [t, t+1) (GFS has no tag)
NWP = [
    f"nwp_{tag}shortwave_radiation_next_{s}"
    for tag in ("", "ifs_", "icon_")
    for s in ("juazeiro", "petrolina", "caetite")
]
FEATS = ["hour", "clearsky_ghi", "last_obs", *NWP]
QS = ["q0.1", "q0.5", "q0.9"]


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 20)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _cs(hours: np.ndarray) -> np.ndarray:
    return np.clip(np.sin(np.pi * (hours - 6) / 12), 0, None) * 1000.0


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    issue = pd.date_range(START, periods=N_DAYS)
    f = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), N_DAYS),
        }
    )
    naive = f["issue_date"] + pd.to_timedelta(24 + f["hour"], "h")
    f["target_time"] = naive.dt.tz_localize(FORTALEZA_TZ)
    cs = _cs(f["hour"].to_numpy())
    f["clearsky_ghi"] = cs
    f["last_obs"] = 500.0 + rng.normal(0, 20, len(f))
    sky = np.repeat(rng.uniform(0.3, 1.0, N_DAYS), 24)  # the day's cloudiness
    for c in NWP:
        f[c] = cs * np.clip(sky + rng.normal(0, 0.05, len(f)), 0, None)
    f["y"] = np.clip(f[NWP].mean(axis=1) * 0.9 + rng.normal(0, 10, len(f)), 0, None)
    f["scale"] = 1000.0
    return f


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _frame()


# --------------------------------------------------------------------------- #
# 1. the Ineichen oracle
# --------------------------------------------------------------------------- #


def test_ineichen_formula_by_hand_at_zenith_zero():
    """Ineichen & Perez (2002) as pvlib implements it, zenith 0, air mass 1, T_L 3,
    I0 1364: h = 0 m -> 0.868 * 1364 * exp(-0.0387 * 3) = 1184.952 * 0.890386
    = 1054.17; h = 390 m -> cg1 = 0.887851, cg2 = 0.053988, fh1 = 0.952419,
    fh2 = 0.731982: 0.887851 * 1364 * exp(-0.053988 * (0.952419 + 2 * 0.731982))
    = 1211.029 * 0.877693 = 1062.91 W/m2."""
    z, am = np.array([0.0]), np.array([1.0])
    sea = pvlib.clearsky.ineichen(z, am, 3.0, altitude=0, dni_extra=1364.0)["ghi"]
    hill = pvlib.clearsky.ineichen(z, am, 3.0, altitude=390, dni_extra=1364.0)["ghi"]
    assert sea[0] == pytest.approx(1054.17, abs=0.01)
    assert hill[0] == pytest.approx(1062.91, abs=0.01)


def test_the_study_clear_sky_at_juazeiro_matches_the_hand_formula():
    """Target hour 2025-10-17 11:00 (UTC-3): its middle, 11:30, is ~0.7 deg from the
    zenith at juazeiro (declination ~ latitude), so cos z = 1 to 1e-4. Hand: altitude
    390 m (pvlib's map), absolute air mass = p / p0 = (1 - 2.25577e-5 * 390) ** 5.25588,
    I0 = 1366.1 * (1 + 0.033 cos(2 pi doy / 365)), T_L read from pvlib's file at that
    instant (data, not formula). Tolerance 0.5 %: the Haurwitz (+1.0 %), altitude 0
    (-1.7 %) and the start of the hour instead of its middle (-1.0 %) fall outside."""
    tt = pd.DatetimeIndex([T("2025-10-17 11:00")]).tz_localize(FORTALEZA_TZ)
    got = ex.site_clearsky(tt, "juazeiro", "ineichen")[0]
    mid = tt + pd.Timedelta(minutes=30)
    tl = pvlib.clearsky.lookup_linke_turbidity(mid, -9.41, -40.50).iloc[0]
    h = 390.0
    cg1, cg2 = 5.09e-5 * h + 0.868, 3.92e-5 * h + 0.0387
    fh1, fh2 = np.exp(-h / 8000), np.exp(-h / 1250)
    am = (1 - 2.25577e-5 * h) ** 5.25588
    i0 = 1366.1 * (1 + 0.033 * np.cos(2 * np.pi * mid[0].dayofyear / 365))
    hand = cg1 * i0 * np.exp(-cg2 * am * (fh1 + fh2 * (tl - 1)))
    assert 3.0 < tl < 6.0
    assert got == pytest.approx(hand, rel=0.005)
    hau = ex.site_clearsky(tt, "juazeiro", "haurwitz")[0]
    assert abs(hau / hand - 1) > 0.005  # the oracle tells the two models apart
    night = pd.DatetimeIndex([T("2025-10-17 00:00")]).tz_localize(FORTALEZA_TZ)
    assert ex.site_clearsky(night, "juazeiro", "ineichen")[0] == 0.0
    with pytest.raises(ValueError, match="aware"):
        ex.site_clearsky(tt.tz_localize(None), "juazeiro", "ineichen")


# --------------------------------------------------------------------------- #
# 2. the columns are pointwise
# --------------------------------------------------------------------------- #


def test_the_columns_are_the_registered_ratio_and_pointwise(frame):  # noqa: ANN001
    cols = ex.ineichen_columns(frame)
    assert list(cols.columns) == ex.NEW_COLS
    assert len(ex.NEW_COLS) == 12
    assert [ex.nwp_col(m, s) for m in ex.NWPS for s in ex.SITES] == NWP
    for s in ex.SITES:
        want = ex.site_clearsky(frame["target_time"], s, "ineichen")
        np.testing.assert_array_equal(cols[f"ine_cs_{s}"], want)
        for m in ex.NWPS:
            ratio = frame[ex.nwp_col(m, s)] / np.maximum(want, 50.0)
            np.testing.assert_array_equal(cols[f"ine_kt_{m}_{s}"], ratio)
    assert np.isfinite(cols.to_numpy()).all()
    night = frame["hour"] < 4
    assert (cols.loc[night, ex.KT_COLS] == 0).all().all()  # no clipping, no fill
    day = T("2024-10-15")
    rng = np.random.default_rng(1)
    other = frame["issue_date"] != day
    f = frame.copy()
    f.loc[other, NWP] = rng.uniform(0, 900, (int(other.sum()), len(NWP)))
    pd.testing.assert_frame_equal(
        ex.ineichen_columns(f)[~other], cols[~other], check_exact=True
    )


# --------------------------------------------------------------------------- #
# 3. poisoning the future in the walk-forward
# --------------------------------------------------------------------------- #


def _month(frame: pd.DataFrame, arm: str) -> np.ndarray:
    raw = ex.run_arms(frame, FEATS, (arm,))["raw"][arm]
    sel = raw["issue_date"].dt.to_period("M") == MONTH.to_period("M")
    return raw.loc[sel, QS].to_numpy()


@pytest.mark.parametrize("arm", ["K", "Kp"])
def test_poisoning_the_future_does_not_change_the_month(frame, arm):  # noqa: ANN001
    rng = np.random.default_rng(11)
    f = frame.copy()
    late_y = f["target_time"] > obs_cutoff(MONTH)
    f.loc[late_y, "y"] = rng.uniform(0, 2e3, int(late_y.sum()))
    later = f["issue_date"].dt.to_period("M") > MONTH.to_period("M")
    for col in ("last_obs", *NWP):
        f.loc[later, col] = rng.uniform(0, 900, int(later.sum()))
    np.testing.assert_array_equal(_month(frame, arm), _month(f, arm))


def test_positive_control_an_issue_day_inside_the_month_moves_k(frame):  # noqa: ANN001
    f = frame.copy()
    day = f["issue_date"] == T("2024-10-15")
    f.loc[day, NWP] = f.loc[day, NWP].to_numpy() * 0.1
    assert not np.array_equal(_month(frame, "K"), _month(f, "K"))


# --------------------------------------------------------------------------- #
# 4. production, the arms' frames; 5. no overlap with P
# --------------------------------------------------------------------------- #


def test_p_is_production_and_the_arms_are_the_registered_frames(frame):  # noqa: ANN001
    snap = frame.copy()
    out = ex.run_arms(frame, FEATS, ("P", "K"))
    prod = walk_forward(frame, FEATS, NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    pd.testing.assert_frame_equal(frame, snap, check_exact=True)
    k = pd.concat([frame, ex.ineichen_columns(frame)], axis=1)
    k_raw = walk_forward(k, [*FEATS, *ex.NEW_COLS], NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["K"], k_raw, check_exact=True)
    fr = ex.frames(frame, ("K", "Kp", "Kh"))
    pd.testing.assert_frame_equal(fr["K"], k, check_exact=True)
    pd.testing.assert_frame_equal(
        fr["Kp"], placebo_days(k, ex.NEW_COLS), check_exact=True
    )
    # the placebo moves only the 12 columns, inside each calendar month
    pd.testing.assert_frame_equal(fr["Kp"][FEATS], frame[FEATS], check_exact=True)
    assert not fr["Kp"][ex.KT_COLS].equals(k[ex.KT_COLS])
    month = frame["issue_date"].dt.to_period("M")
    for m in month.unique():
        sel = month == m
        got = np.sort(fr["Kp"].loc[sel, ex.KT_COLS[0]].to_numpy())
        np.testing.assert_array_equal(got, np.sort(k.loc[sel, ex.KT_COLS[0]]))
    s = ex.SITES[0]
    hau = ex.site_clearsky(frame["target_time"], s, "haurwitz")
    np.testing.assert_array_equal(
        fr["Kh"][f"hau_kt_ifs_{s}"],
        frame[ex.nwp_col("ifs", s)] / np.maximum(hau, 50.0),
    )
    assert ex.feats(FEATS, "P") == FEATS
    assert ex.feats(FEATS, "K") == ex.feats(FEATS, "Kp") == [*FEATS, *ex.NEW_COLS]
    assert ex.feats(FEATS, "Kh") == [*FEATS, *ex.HAU_COLS]


def test_a_production_column_with_a_new_name_stops_the_study():
    ex.check_no_overlap(FEATS)
    with pytest.raises(SystemExit, match="ine_kt_gfs_juazeiro"):
        ex.check_no_overlap([*FEATS, "ine_kt_gfs_juazeiro"])


# --------------------------------------------------------------------------- #
# 6. network; gate; doc
# --------------------------------------------------------------------------- #


@pytest.fixture
def restore_network(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, getattr(socket, name))
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, getattr(socket.socket, name))
    monkeypatch.setattr(om, "load_or_fetch_year", om.load_or_fetch_year)


def test_describe_goes_through_the_guard_first(monkeypatch):  # noqa: ANN001
    class StopError(Exception):
        pass

    def stop() -> None:
        raise StopError

    monkeypatch.setattr(ex, "guard", stop)
    monkeypatch.setattr(ex, "run", lambda: pytest.fail("read data first"))
    monkeypatch.setattr(ex, "provenance", lambda: pytest.fail("read data first"))
    with pytest.raises(StopError):
        ex.describe()


def test_the_guard_refuses_connections_and_pvlib_still_works(
    restore_network,  # noqa: ANN001
    monkeypatch,  # noqa: ANN001
):
    monkeypatch.delenv("NEML_NWP_OFFLINE", raising=False)
    with pytest.raises(SystemExit, match="NEML_NWP_OFFLINE"):
        ex.guard()
    monkeypatch.setenv("NEML_NWP_OFFLINE", "1")
    ex.guard()
    with pytest.raises(RuntimeError, match="forbidden"):
        socket.create_connection(("ons-aws-prod-opendata.s3.amazonaws.com", 443))
    tt = pd.DatetimeIndex([T("2025-10-17 11:00")]).tz_localize(FORTALEZA_TZ)
    assert ex.site_clearsky(tt, "caetite", "ineichen")[0] > 800  # bundled data only


def _cmp(lo: float, pt: float = 0.02) -> dict:
    t = [pt, lo, 0.05]
    return {
        "crps_1": t,
        "rmse": t,
        "crps95_2025": t,
        "crps95_2026": t,
        "rmse_2026": t,
    }


def _res(**over: dict) -> dict:
    cmp = {k: _cmp(0.01) for k in ex.PAIRS}
    cmp.update({k.replace("_", " "): v for k, v in over.items()})
    return {
        "cmp": cmp,
        "arms": {
            "K": {"cover": 0.80, "pit_dev": 0.01},
            "P": {"cover": 0.80, "pit_dev": 0.01},
        },
        "equality": {"ok": True},
    }


def test_gate_items():
    g = ex.gate(_res())
    assert g["holds"] and g["family"] and g["label"] == "candidata"
    assert not ex.gate(_res(K_vs_P=_cmp(0.0)))["items"]["1_vs_P"]
    assert not ex.gate(_res(K_vs_Kp=_cmp(-0.001)))["items"]["2_placebo"]
    assert not ex.gate(_res(K_vs_P=_cmp(0.01, -0.001)))["items"]["3_2026"]
    r = _res()
    r["cmp"]["K vs P"]["rmse"] = [-0.001, -0.01, 0.01]
    assert not ex.gate(r)["items"]["4_rmse"]
    r = _res()
    r["arms"]["K"]["cover"] = 0.83
    assert not ex.gate(r)["items"]["5_calib"]
    r = _res()
    r["arms"]["K"]["pit_dev"] = 0.0201
    assert not ex.gate(r)["items"]["5_calib"]
    r = _res()
    r["equality"]["ok"] = False
    g = ex.gate(r)
    assert not g["holds"] and g["label"] == "descritiva"


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
