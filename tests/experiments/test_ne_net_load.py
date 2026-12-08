"""H102a (docs/results/ne_net_load.md): the leakage tests the pre-registration asks
before any number (section "Vazamento", items 1-7), on H82's synthetic world with a
synthetic regional index standing in for H50's, a synthetic ONS load and synthetic q50.

1. poisoning the future, zero tolerance: the realised after the production cut of D,
   the NWP and the index after D, the load of target days >= D+2 and the q50 of issues
   after D leave the 5 columns and AL's quantiles of every issue day <= D identical;
   the load of D+1 changes them;
2. permanent red control: reading the load of D+2 as the load of D+1 is caught by 1;
3. the 13:00 cut: a load of D+1 available after D 13:00 does not enter;
4. hours and columns against hand values;
5. placebo: ALp moves only the load, whole days within the month, net recomputed;
6. A is production, no fit sees the scored month, the inputs stay untouched;
7. network: parity/describe refuse every connection, fetch every non-ONS host.
Plus: the parity helpers on hand rows, the gate, the registered text.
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
from models import d1

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "tests" / "scripts"))

import ne_net_load as ex  # noqa: E402
from test_ne_wind_combo import DAY, D, _base, _retention, _world  # noqa: E402

IDX = "idx_synthetic"
AREA_MW = {"NE": 10000.0, "SECO": 40000.0, "S": 12000.0, "N": 9000.0}


def _light(mp: pytest.MonkeyPatch) -> None:
    mp.setitem(d1._PARAMS, "n_estimators", 15)
    mp.setitem(d1._PARAMS, "num_leaves", 7)


@pytest.fixture(autouse=True)
def _light_each(monkeypatch: pytest.MonkeyPatch) -> None:
    _light(monkeypatch)


@pytest.fixture(scope="module")
def base() -> dict:
    return _base()


def _half(load_from: pd.Timestamp | None = None) -> pd.DataFrame:
    """API-like rows for target days 2024-02-25..2025-01-12: the NE load follows the
    retention that cuts H82's synthetic wind (so it is informative); target days from
    ``load_from`` on are corrupted."""
    days = pd.date_range("2024-02-25", "2025-01-12")
    ret = _retention().reindex(days - DAY).fillna(1.0).to_numpy()
    shape = 1.0 + 0.2 * np.sin(2 * np.pi * np.arange(48) / 48)
    rows = []
    for area, mw in AREA_MW.items():
        level = mw * (0.6 + 0.5 * ret) if area == "NE" else np.full(len(days), mw)
        for d, lv in zip(days, level, strict=True):
            rows.append(
                pd.DataFrame(
                    {
                        "area": area,
                        "din_instante": d
                        + pd.to_timedelta(30 * np.arange(1, 49), "min"),
                        "value": lv * shape,
                    }
                )
            )
    half = pd.concat(rows, ignore_index=True)
    if load_from is not None:
        start = half["din_instante"] - pd.Timedelta(minutes=30)
        half.loc[start >= load_from, "value"] = 1e6
    return half


def _w(
    b: dict,
    *,
    idx_from: pd.Timestamp | None = None,
    load_from: pd.Timestamp | None = None,
    q50_from: pd.Timestamp | None = None,
    **poison,  # noqa: ANN003
) -> ex.World:
    """H82's world; the points frame is its frame plus a regional index known at issue;
    q50 = the NWP mean (known at issue) times a constant, corrupted after
    ``q50_from``."""
    cw = _world(b, **poison)
    fa = cw.frame.copy()
    noise = np.random.default_rng(11).normal(size=len(fa))
    nwp = fa[["nwp_wind_speed_100m_w1", "nwp_ifs_wind_speed_100m_w1"]].mean(axis=1)
    fa[IDX] = nwp + noise
    if idx_from is not None:
        fa.loc[(fa["issue_date"] > idx_from.normalize()).to_numpy(), IDX] = 1e3
    q50 = fa[ex.KEYS].assign(q50_eol=nwp.to_numpy() * 500.0, q50_sol=300.0)
    if q50_from is not None:
        q50.loc[q50["issue_date"] > q50_from.normalize(), ["q50_eol", "q50_sol"]] = 1e5
    return ex.World(
        frame_a=fa,
        feats_a=[*cw.feats, IDX],
        capacity=cw.capacity,
        half=_half(load_from),
        q50=q50,
    )


# --------------------------------------------------------------------------- #
# 1-3. poisoning, the red control, the 13:00 cut
# --------------------------------------------------------------------------- #


def _same_through(a: dict, b: dict, day: pd.Timestamp, arm: str) -> dict[str, bool]:
    fa, fb = a["fal"], b["fal"]
    ma, mb = fa["issue_date"] <= day, fb["issue_date"] <= day
    res = {
        "load": bool(
            np.array_equal(
                fa.loc[ma, ex.LOAD_COLS].to_numpy(float),
                fb.loc[mb, ex.LOAD_COLS].to_numpy(float),
                equal_nan=True,
            )
        )
    }
    ra, rb = a["raw"][arm], b["raw"][arm]
    ka, kb = ra["issue_date"] <= day, rb["issue_date"] <= day
    same = ra[ka].index.equals(rb[kb].index)
    for c in ex.Q:
        same &= np.array_equal(
            ra.loc[ka, c].to_numpy(float), rb.loc[kb, c].to_numpy(float), equal_nan=True
        )
    da, db = a["arms"][arm], b["arms"][arm]
    for c in ("q0.5", "conf_lo", "conf_hi"):
        same &= np.array_equal(
            da.loc[ka, c].to_numpy(float), db.loc[kb, c].to_numpy(float), equal_nan=True
        )
    same &= np.array_equal(
        da.attrs["dense"][ka.to_numpy()],
        db.attrs["dense"][kb.to_numpy()],
        equal_nan=True,
    )
    res["quantiles"] = bool(same)
    return res


def _late(b: dict) -> dict:
    clean = ex.run(_w(b), arms=("AL",))
    late = ex.run(
        _w(b, idx_from=D, y_from=D, nwp_from=D, load_from=D + 2 * DAY, q50_from=D),
        arms=("AL",),
    )
    return _same_through(clean, late, D, "AL")


@pytest.fixture(scope="module")
def poisoned(base) -> tuple[dict, dict]:  # noqa: ANN001
    mp = pytest.MonkeyPatch()
    try:
        _light(mp)
        late = _late(base)
        clean = ex.run(_w(base), arms=("AL",))
        early = ex.run(_w(base, load_from=D + DAY), arms=("AL",))
        return late, _same_through(clean, early, D, "AL")
    finally:
        mp.undo()


def test_poisoning_after_the_cut_changes_nothing_in_al(poisoned):  # noqa: ANN001
    late, _ = poisoned
    assert late == {"load": True, "quantiles": True}


def test_poisoning_the_load_of_d_plus_1_changes_its_columns_and_al(poisoned):  # noqa: ANN001
    _, early = poisoned
    assert not early["load"] and not early["quantiles"]


def test_red_control_reading_the_load_of_d_plus_2_is_caught(monkeypatch, base):  # noqa: ANN001
    real = ex.hourly_load

    def leaky(half):  # noqa: ANN001, ANN202  # the load of D+2 dressed as D+1
        return real(half).shift(freq="-1D")

    monkeypatch.setattr(ex, "hourly_load", leaky)
    same = _late(base)
    assert not (same["load"] and same["quantiles"])  # caught by test 1


def test_a_load_published_after_13h_of_d_does_not_enter(monkeypatch, base):  # noqa: ANN001
    fal = ex.load_frame(_w(base))
    assert fal[ex.LOAD_COLS].notna().all(axis=1).mean() > 0.9
    monkeypatch.setattr(ex, "AVAILABLE_LAG", pd.Timedelta(hours=10))  # T-1 14:00
    late = ex.load_frame(_w(base))
    assert late[ex.LOAD_COLS].isna().all().all()


# --------------------------------------------------------------------------- #
# 4. hours and columns by hand
# --------------------------------------------------------------------------- #


def _mini(values: dict[str, list[float | None]]) -> ex.World:
    """Issue 2025-01-01, hours 0 and 1 of 2025-01-02; four half hours per area."""
    tt = pd.date_range("2025-01-02", periods=2, freq="1h", tz=FORTALEZA_TZ)
    frame = pd.DataFrame(
        {"issue_date": pd.Timestamp("2025-01-01"), "hour": [0, 1], "target_time": tt}
    )
    labels = pd.Timestamp("2025-01-02") + pd.to_timedelta([30, 60, 90, 120], "min")
    half = pd.concat(
        [
            pd.DataFrame({"area": a, "din_instante": labels, "value": v}).dropna()
            for a, v in values.items()
        ],
        ignore_index=True,
    )
    q50 = frame[ex.KEYS].assign(q50_eol=[1000.0, 2000.0], q50_sol=[10.0, np.nan])
    return ex.World(frame, [], pd.Series(dtype=float), half, q50)


def test_hours_sin_and_net_columns_are_the_hand_values():
    w = _mini(
        {
            "NE": [100.0, 200.0, 300.0, 500.0],
            "SECO": [1.0, 3.0, 5.0, 7.0],
            "S": [10.0, 10.0, 20.0, 20.0],
            "N": [0.0, 2.0, None, 4.0],  # hour 1 lacks a half hour
        }
    )
    f = ex.load_frame(w)
    # hour 0 = labels 00:30 and 01:00; hour 1 = 01:30 and 02:00
    np.testing.assert_array_equal(f["load_ne"], [150.0, 400.0])
    np.testing.assert_array_equal(f["load_sin"], [150 + 2 + 10 + 1, np.nan])
    np.testing.assert_array_equal(f["net_ne"], [150 - 1010.0, np.nan])
    np.testing.assert_array_equal(f["net_ne_min"], [-860.0, -860.0])
    np.testing.assert_array_equal(f["net_sin"], [163 - 1010.0, np.nan])
    assert f.index.equals(w.frame_a.index)


def test_net_min_is_the_minimum_of_each_target_day(base):  # noqa: ANN001
    f = ex.load_frame(_w(base))
    for day in (pd.Timestamp("2024-06-03"), pd.Timestamp("2024-11-20")):
        g = f[f["issue_date"] == day]
        assert len(g) == 24
        assert (g["net_ne_min"] == np.nanmin(g["net_ne"].to_numpy())).all()
    assert f.groupby("issue_date")["net_ne_min"].first().nunique() > 100


# --------------------------------------------------------------------------- #
# 5. placebo
# --------------------------------------------------------------------------- #


def test_placebo_moves_only_the_load_and_recomputes_net(base, monkeypatch):  # noqa: ANN001
    calls: list[list[str]] = []
    real = ex.placebo_days

    def spy(rf, cols, seed=0):  # noqa: ANN001
        calls.append(list(cols))
        return real(rf, cols, seed)

    monkeypatch.setattr(ex, "placebo_days", spy)
    fal = ex.load_frame(_w(base))
    p = ex.placebo(fal)
    assert calls == [ex.RAW_LOAD]
    keep = [c for c in fal.columns if c not in ex.LOAD_COLS]
    pd.testing.assert_frame_equal(p[keep], fal[keep])
    assert not np.allclose(p["load_ne"], fal["load_ne"], equal_nan=True)
    renew = fal["_q50_eol"] + fal["_q50_sol"]
    np.testing.assert_allclose(p["net_ne"], p["load_ne"] - renew)
    np.testing.assert_allclose(p["net_sin"], p["load_sin"] - renew)
    # whole days within the month: a day's 24 loads come from one donor day of the month
    donor = fal.set_index(["issue_date", "hour"])["load_ne"]
    for day, g in p.groupby("issue_date"):
        cand = [
            d
            for d in fal["issue_date"].unique()
            if pd.Timestamp(d).to_period("M") == pd.Timestamp(day).to_period("M")
            and np.array_equal(
                donor.loc[d].reindex(g["hour"]).to_numpy(), g["load_ne"].to_numpy()
            )
        ]
        assert cand, day
    out = ex.run(_w(base), arms=("AL", "ALp"))
    assert not np.allclose(out["raw"]["AL"]["q0.5"], out["raw"]["ALp"]["q0.5"])


# --------------------------------------------------------------------------- #
# 6. production, scored month, inputs
# --------------------------------------------------------------------------- #


def test_a_is_production_no_fit_sees_the_month_and_inputs_stay(base, monkeypatch):  # noqa: ANN001
    seen: list[pd.Timestamp] = []
    real_fit = d1.D1QuantileModel.fit

    def fit(self, frame, **kw):  # noqa: ANN001, ANN003
        seen.append(frame.loc[frame["y"].notna(), "target_time"].max())
        return real_fit(self, frame, **kw)

    w = _w(base)
    snap = (w.frame_a.copy(), w.half.copy(), w.q50.copy(), list(w.feats_a))
    monkeypatch.setattr(d1.D1QuantileModel, "fit", fit)
    out = ex.run(w, arms=("A", "AL"))
    monkeypatch.undo()
    _light(monkeypatch)
    prod = operational_d1.walk_forward(
        w.frame_a, w.feats_a, operational_d1.NWP_TRAIN_START
    )
    pd.testing.assert_frame_equal(out["raw"]["A"], prod, check_exact=True)
    months = pd.date_range(operational_d1.WARMUP_START, "2025-01-01", freq="MS")
    starts = [m.tz_localize(FORTALEZA_TZ) for m in months]
    assert len(seen) == 2 * len(months)
    for k, t in enumerate(seen):
        assert t < starts[k % len(months)]
    pd.testing.assert_frame_equal(w.frame_a, snap[0], check_exact=True)
    pd.testing.assert_frame_equal(w.half, snap[1], check_exact=True)
    pd.testing.assert_frame_equal(w.q50, snap[2], check_exact=True)
    assert w.feats_a == snap[3]


# --------------------------------------------------------------------------- #
# 7. network
# --------------------------------------------------------------------------- #


@pytest.fixture
def restore_network(monkeypatch: pytest.MonkeyPatch) -> None:
    from data.sources import open_meteo as om

    for name in ("getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, getattr(socket, name))
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, getattr(socket.socket, name))
    monkeypatch.setattr(om, "load_or_fetch_year", om.load_or_fetch_year)


def test_fetch_refuses_every_host_but_the_ons(restore_network):  # noqa: ANN001
    ex.guard("fetch")
    for host in ("api.open-meteo.com", "historical-forecast-api.open-meteo.com"):
        with pytest.raises(RuntimeError, match="refused"):
            socket.getaddrinfo(host, 443)
    with pytest.raises(RuntimeError, match="refused"):
        socket.create_connection(("127.0.0.1", 9))


def test_parity_and_describe_refuse_every_connection(restore_network):  # noqa: ANN001
    ex.guard("describe")
    with pytest.raises(RuntimeError, match="forbidden"):
        socket.create_connection(("apicarga.ons.org.br", 443))


# --------------------------------------------------------------------------- #
# Parity helpers, gate, document
# --------------------------------------------------------------------------- #


def test_dessem_patamar_maps_to_the_api_end_label_and_compare(tmp_path):  # noqa: ANN001
    p = tmp_path / "2025_01_02.csv"
    p.write_text(
        "din_programacaodia;num_patamar;cod_subsistema;val_demanda;val_ger_eolica\n"
        "2025-01-02;1;NE;100.0;5\n2025-01-02;2;NE;110.0;5\n2025-01-02;1;SE;400.0;0\n"
    )
    de = ex.read_dessem([p])
    assert set(de["area"]) == {"NE", "SECO"}
    assert de.loc[de["area"] == "NE", "din_instante"].tolist() == [
        pd.Timestamp("2025-01-02 00:30"),
        pd.Timestamp("2025-01-02 01:00"),
    ]
    api = de.assign(value=de["value"] + [0.0, 2.0, -1.0])
    c = ex.compare(de, api).set_index("area")
    assert c.loc["NE", "max"] == 2.0 and c.loc["NE", "n_diff"] == 1
    assert c.loc["SECO", "max"] == 1.0 and c.loc["NE", "n"] == 2


def test_s3_lead_hours_and_api_parse():
    xml = (
        "<Key>dataset/balanco_dessem_detalhe/BALANCO_DESSEM_DETALHE_2026_10_10.csv</Key>"
        "<LastModified>2026-10-09T19:18:22.000Z</LastModified>"
        "<Key>dataset/balanco_dessem_detalhe/BALANCO_DESSEM_DETALHE_2026_10_10.xlsx</Key>"
        "<LastModified>2026-10-09T19:18:34.000Z</LastModified>"
    )
    t = ex.s3_times(xml)
    assert len(t) == 1  # the csv only
    assert t["lead_h"].iloc[0] == pytest.approx(24 - 16 - 18 / 60 - 22 / 3600)
    raw = (
        b'[{"cod_areacarga":"NE","dat_referencia":"2026-10-10",'
        b'"din_referenciautc":"2026-10-10T03:30:00.000Z","val_cargaglobalprogramada":1.5}]'
    )
    h = ex.parse_api(raw, "NE")
    assert h["din_instante"].iloc[0] == pd.Timestamp("2026-10-10 00:30")
    assert ex.day_counts(h).to_dict() == {("NE", pd.Timestamp("2026-10-10")): 1}
    with pytest.raises(SystemExit):
        ex.parse_api(raw, "SECO")


def test_chunks_cover_the_span_without_overlap():
    from datetime import date

    c = ex.chunks(date(2024, 3, 1), date(2026, 10, 25))
    assert c[0][0] == date(2024, 3, 1) and c[-1][1] == date(2026, 10, 25)
    assert all((b - a).days + 1 <= ex.CHUNK_DAYS for a, b in c)
    assert all((c[k + 1][0] - c[k][1]).days == 1 for k in range(len(c) - 1))


def _res() -> dict:
    ok = {"rmse": [0.02, 0.01, 0.03], "crps": [0.02, 0.01, 0.03]}
    return {
        "pairs": {f"{a}_{r}": dict(ok) for a, r in ex.PAIRS},
        "coverage": {"A": 0.8, "AL": 0.8, "ALp": 0.8},
        "pit_dev": {"A": 0.03, "AL": 0.03, "ALp": 0.03},
        "item6": {"AL_A": dict(ok)},
    }


def test_gate_items_and_labels():
    eq = {"ok": True}
    g = ex.gate(_res(), eq)
    assert g["holds"] and g["label"] == "ne_net_load (AL)" and g["family"]
    r = _res()
    r["pairs"]["AL_ALp"] = {"rmse": [0.01, 0.0, 0.02], "crps": [0.01, -0.001, 0.02]}
    assert not ex.gate(r, eq)["items"]["2_placebo"]
    r = _res()
    r["pairs"]["AL_A"]["crps"] = [0.01, 0.0, 0.02]
    assert not ex.gate(r, eq)["items"]["1_vs_A"]
    r = _res()
    r["item6"]["AL_A"] = {"rmse": [0.01, -0.01, 0.03], "crps": [-0.001, -0.01, 0.01]}
    g = ex.gate(r, eq)
    assert not g["items"]["3_item6"] and not g["family"]
    r = _res()
    r["coverage"]["AL"] = 0.825
    assert not ex.gate(r, eq)["items"]["5_calib"]
    r = _res()
    r["pit_dev"]["AL"] = 0.041
    assert not ex.gate(r, eq)["items"]["5_calib"]
    assert not ex.gate(_res(), {"ok": False})["holds"]


