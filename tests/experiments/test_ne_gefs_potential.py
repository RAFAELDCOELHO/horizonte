"""H107a (docs/results/ne_gefs_potential.md): the tests the pre-registration asks before
any number (section "Vazamento", items 1-7), on H82's synthetic world with H100's
synthetic regional index, the synthetic IFS ENS runs standing in for the GEFS and a
synthetic hourly curtailment.

1. the pre-model never sees a label after its window; a version trained to the end of
   the frame is caught;
2. the target is the potential y + cut_mw of the target hour (hand values);
3. the cut columns are point-in-time (D-1 at lag 1, D-2 at lag 2; lag 0 raises), the
   30-day trail is the hand sum;
4. poisoning the future in the walk-forward, zero tolerance on AG;
5. the placebo moves only the 3 new columns;
6. P is production and the inputs stay untouched;
7. fetch refuses the Open-Meteo hosts and writes a manifest.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import numpy as np
import operational_d1
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.sources import ons_curtailment as oc
from models import d1
from models.forecasting import LeakageError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "experiments"))

import ne_gefs_potential as ex  # noqa: E402
import ne_gefs_premodel as h105  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from test_ne_points_reg import _same_through  # noqa: E402
from test_ne_wind_combo import D, _base, _ensemble  # noqa: E402
from test_ne_wind_points_plan import _w  # noqa: E402

PRE = (pd.Timestamp("2024-04-01"), pd.Timestamp("2024-08-30"))  # synthetic window


@pytest.fixture(autouse=True)
def _light(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 15)
    monkeypatch.setitem(d1._PARAMS, "num_leaves", 7)
    monkeypatch.setattr(h105, "MIN_MEMBERS", 1)  # the synthetic runs have 6 members
    monkeypatch.setattr(ex, "PRE_FIRST_ISSUE", PRE[0])
    monkeypatch.setattr(ex, "PRE_LAST_ISSUE", PRE[1])
    monkeypatch.setattr(
        ex, "PRE_LAST_TARGET", pd.Timestamp("2024-08-31 23:00", tz=FORTALEZA_TZ)
    )


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


def _raw(b: dict, *, from_: pd.Timestamp | None = None) -> pd.DataFrame:
    raw = _ensemble(b)
    raw["sw"] = np.nan  # the GEFS layout: the solar column exists, unused for wind
    if from_ is not None:
        raw.loc[raw["init_time"] > from_.normalize(), ["u", "v"]] = np.float32(300.0)
    return raw


def _hourly(b: dict, *, from_: pd.Timestamp | None = None) -> pd.DataFrame:
    """A synthetic fleet curtailment: a daily cut share applied to the realised."""
    y = b["y"]
    days = y.index.normalize()
    share = pd.Series(
        np.random.default_rng(5).uniform(0, 0.3, len(days.unique())),
        index=days.unique(),
    )
    s = share.reindex(days).to_numpy()
    gen = y.to_numpy()
    cut = gen * s / (1 - s)
    if from_ is not None:
        cut = np.where(y.index >= from_.normalize().tz_localize(FORTALEZA_TZ), 1e4, cut)
    out = pd.DataFrame({"gen_mw": gen, "cut_mw": cut}, index=y.index)
    out["potential_mw"] = out["gen_mw"] + out["cut_mw"]
    out["cut_frac"] = (out["cut_mw"] / out["potential_mw"]).where(
        out["potential_mw"] > 0
    )
    out.index.name = "timestamp"
    return out


# --------------------------------------------------------------------------- #
# 1-2. the pre-model and its target
# --------------------------------------------------------------------------- #


def test_the_target_is_the_realised_plus_the_cut_of_the_target_hour(base):  # noqa: ANN001
    w = _w(base)
    hourly = _hourly(base)
    frame = w.frame.head(5).copy()
    y_pot = ex.potential(frame, hourly)
    tt = pd.DatetimeIndex(frame["target_time"])
    want = frame["y"].to_numpy() + hourly["cut_mw"].reindex(tt).to_numpy()
    np.testing.assert_allclose(y_pot.to_numpy(), want)
    gap = hourly.drop(index=tt[2])
    assert np.isnan(ex.potential(frame, gap).iloc[2])


def _fitted(b: dict, *, y_from=None, cut_from=None, raw_from=None):  # noqa: ANN001, ANN202
    w = _w(b, y_from=y_from) if y_from is not None else _w(b)
    raw = _raw(b, from_=raw_from)
    fp = w.frame.copy()
    fp[ex.GEFS_COLS] = h105.gefs_features(raw, fp)[ex.GEFS_COLS].to_numpy(float)
    y_pot = ex.potential(fp, _hourly(b, from_=cut_from))
    return ex.fit_potential(fp, y_pot), fp


def _trees(model) -> list[str]:  # noqa: ANN001
    return [m.booster_.model_to_string() for m in model._models.values()]


def test_the_premodel_never_sees_a_label_after_its_window(base):  # noqa: ANN001
    clean, fp = _fitted(base)
    after = pd.Timestamp("2024-09-01")
    poisoned, _ = _fitted(base, y_from=after, cut_from=after, raw_from=after)
    assert _trees(clean) == _trees(poisoned)
    np.testing.assert_array_equal(
        ex.potential_column(clean, fp).to_numpy(),
        ex.potential_column(poisoned, fp).to_numpy(),
    )


def test_red_control_a_premodel_trained_to_the_end_is_caught(base, monkeypatch):  # noqa: ANN001
    monkeypatch.setattr(ex, "PRE_LAST_ISSUE", pd.Timestamp("2026-12-31"))
    monkeypatch.setattr(
        ex, "PRE_LAST_TARGET", pd.Timestamp("2026-12-31 23:00", tz=FORTALEZA_TZ)
    )
    clean, _ = _fitted(base)
    after = pd.Timestamp("2024-09-01")
    poisoned, _ = _fitted(base, y_from=after, cut_from=after)
    assert _trees(clean) != _trees(poisoned)


def test_the_premodel_trains_on_the_potential_not_the_realised(base):  # noqa: ANN001
    _, fp = _fitted(base)
    hourly = _hourly(base)
    y_pot = ex.potential(fp, hourly)
    ok = ex.premodel_rows(fp, y_pot)
    assert ok.any() and (fp.loc[ok, "issue_date"] >= PRE[0]).all()
    assert (fp.loc[ok, "target_time"] <= ex.PRE_LAST_TARGET).all()
    assert (y_pot[ok] > fp.loc[ok, "y"]).mean() > 0.5  # the synthetic cut is positive
    model = ex.fit_potential(fp, y_pot)
    on_y = d1.D1QuantileModel(ex.PRE_FEATS).fit(fp[ok])
    assert _trees(model) != _trees(on_y)


# --------------------------------------------------------------------------- #
# 3. the cut columns
# --------------------------------------------------------------------------- #


def test_the_cut_columns_are_the_hand_values_and_point_in_time(base):  # noqa: ANN001
    hourly = _hourly(base)
    day = pd.Timestamp("2024-07-10")
    cols = ex.cut_columns(hourly, pd.DatetimeIndex([day]), lag_days=1).iloc[0]
    daily = hourly.groupby(hourly.index.floor("D"))[["cut_mw", "potential_mw"]].sum()
    daily.index = daily.index.tz_localize(None)
    last = daily.loc[day - pd.Timedelta(days=1)]
    assert cols["cut_frac_last"] == pytest.approx(last["cut_mw"] / last["potential_mw"])
    trail = daily.loc[day - pd.Timedelta(days=30) : day - pd.Timedelta(days=1)]
    assert len(trail) == 30
    assert cols["cut_frac_30d"] == pytest.approx(
        trail["cut_mw"].sum() / trail["potential_mw"].sum()
    )
    lag2 = ex.cut_columns(hourly, pd.DatetimeIndex([day]), lag_days=2).iloc[0]
    two = daily.loc[day - pd.Timedelta(days=2)]
    assert lag2["cut_frac_last"] == pytest.approx(two["cut_mw"] / two["potential_mw"])
    # the cut of D onward never reaches the columns of D
    poisoned = ex.cut_columns(
        _hourly(base, from_=day), pd.DatetimeIndex([day]), lag_days=1
    )
    pd.testing.assert_frame_equal(
        poisoned, ex.cut_columns(hourly, pd.DatetimeIndex([day]), lag_days=1)
    )


def test_red_control_lag_0_reads_the_day_of_issue_and_is_refused(base):  # noqa: ANN001
    with pytest.raises(LeakageError):
        ex.cut_columns(
            _hourly(base), pd.DatetimeIndex([pd.Timestamp("2024-07-10")]), lag_days=0
        )


# --------------------------------------------------------------------------- #
# 4. poisoning the future in the walk-forward
# --------------------------------------------------------------------------- #


def _run_ag(b: dict, *, from_: pd.Timestamp | None = None) -> dict:
    if from_ is None:
        w = _w(b)
        return ex.run(w, _raw(b), _hourly(b), arms=("AG",))
    w = _w(b, idx_from=from_, y_from=from_, nwp_from=from_)
    return ex.run(w, _raw(b, from_=from_), _hourly(b, from_=from_), arms=("AG",))


def test_poisoning_after_the_cut_changes_nothing_in_ag_and_before_it_does(base):  # noqa: ANN001
    clean = _run_ag(base)
    assert _same_through(clean, _run_ag(base, from_=D), D, "AG")
    assert not _same_through(
        clean, _run_ag(base, from_=D - pd.Timedelta(days=2)), D, "AG"
    )


# --------------------------------------------------------------------------- #
# 5-6. placebo, production
# --------------------------------------------------------------------------- #


def test_the_placebo_moves_only_the_three_new_columns(base, monkeypatch):  # noqa: ANN001
    calls: list[list[str]] = []
    real = ex.placebo_days

    def spy(rf, cols, seed=0):  # noqa: ANN001
        calls.append(list(cols))
        out = real(rf, cols, seed)
        keep = [c for c in rf.columns if c not in cols]
        pd.testing.assert_frame_equal(out[keep], rf[keep])
        return out

    monkeypatch.setattr(ex, "placebo_days", spy)
    out = ex.run(_w(base), _raw(base), _hourly(base), arms=("AG", "AGp"))
    assert calls == [ex.NEW_COLS]
    assert not np.allclose(out["raw"]["AG"]["q0.5"], out["raw"]["AGp"]["q0.5"])


def test_p_and_a_are_production_and_h50_and_the_inputs_stay(base):  # noqa: ANN001
    w = _w(base)
    snap = (w.frame.copy(), w.frame_a.copy())
    out = ex.run(w, _raw(base), _hourly(base), arms=("P", "A", "AC", "AG"))
    prod = operational_d1.walk_forward(w.frame, w.feats, operational_d1.NWP_TRAIN_START)
    pd.testing.assert_frame_equal(out["raw"]["P"], prod, check_exact=True)
    a = operational_d1.walk_forward(
        w.frame_a, w.feats_a, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["A"], a, check_exact=True)
    pd.testing.assert_frame_equal(w.frame, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(w.frame_a, snap[1], check_exact=True)
    assert set(ex.NEW_COLS) <= set(out["frames"]["AG"].columns)
    assert ex.POT_COL not in out["frames"]["AC"].columns


# --------------------------------------------------------------------------- #
# 7. fetch; gate; doc
# --------------------------------------------------------------------------- #


def test_fetch_refuses_open_meteo_and_writes_a_manifest(tmp_path, monkeypatch):  # noqa: ANN001
    def fake(tech, month, root, **k):  # noqa: ANN001, ANN202
        path = oc.month_path(root, tech, month)
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{month}".encode())
        return path

    monkeypatch.setattr(oc, "download_month", fake)
    real_gai = socket.getaddrinfo
    try:
        manifest = ex.fetch(pd.period_range("2021-10", "2021-11", freq="M"), tmp_path)
        with pytest.raises(RuntimeError):
            socket.getaddrinfo("archive-api.open-meteo.com", 443)
    finally:
        socket.getaddrinfo = real_gai
    assert set(manifest["months"]) == {"2021-10", "2021-11"}
    import hashlib

    assert (
        manifest["months"]["2021-10"]["sha256"]
        == hashlib.sha256(b"2021-10").hexdigest()
    )
    assert (tmp_path / ex.MANIFEST.name).exists()


def _res() -> dict:
    ok = {"rmse": [0.02, 0.01, 0.03], "crps": [0.02, 0.01, 0.03]}
    return {
        "pairs": {f"{a}_{r}": dict(ok) for a, r in ex.PAIRS},
        "item6": {"AG_A": dict(ok)},
        "coverage": {"AG": 0.80},
        "pit_dev": {"AG": 0.03, "A": 0.03},
    }


def test_gate_items():
    eq = {"ok": True}
    assert ex.gate(_res(), eq)["holds"]
    bad = {"rmse": [0.0, -0.01, 0.01], "crps": [0.001, -0.001, 0.01]}
    for key, item in (
        ("AG_A", "1_crps"),
        ("AG_AGp", "2_placebo"),
        ("AG_AC", "3_over_cut"),
    ):
        r = _res()
        r["pairs"][key] = bad
        assert not ex.gate(r, eq)["items"][item]
    r = _res()
    r["item6"]["AG_A"] = {"rmse": [0.0, -0.01, 0.01], "crps": [-0.001, -0.02, 0.01]}
    assert not ex.gate(r, eq)["items"]["4_2026"]
    r = _res()
    r["coverage"]["AG"] = 0.825
    assert not ex.gate(r, eq)["items"]["6_calib"]
    assert not ex.gate(_res(), {"ok": False})["holds"]


def test_doc_keeps_the_registered_text():
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
