"""H104a (docs/results/ne_solar_obs.md): the tests the pre-registration asks before
any number (section "Vazamento", items 1-6), on synthetic plant rows and a synthetic
solar frame (the real run reads data/raw/ons_detail_sol/ and the production caches).

1. poisoning the future, zero tolerance: the half hours from D 00:00 on and the NWP of
   the issues >= D-1 leave the five columns of every issue <= D identical; the last
   sun hour of D-1 changes them; through a walk-forward of S, the month's quantiles
   stay identical when the labels after the cut, the later issue months and the plant
   rows from the month's last issue day on are corrupted;
2. permanent red control: reading the hours of D as if they were D-1 is caught by 1;
3. hand values: flags, range, weighted mean, the 50 % rule, hours, sun hours, kt and
   the per-model errors; the CEG core of the ONS and of the SIGA;
4. placebo: Sp moves only the five columns, whole days within the calendar month;
5. P is production bit for bit, and the study leaves the frame untouched;
6. network: parity / describe refuse every connection, fetch every non-ONS host.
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

import ne_solar_kt as kt  # noqa: E402
import ne_solar_obs as ex  # noqa: E402
from algo_gate import prereg_sha  # noqa: E402
from operational_d1 import NWP_TRAIN_START, walk_forward  # noqa: E402

from data.contracts import FORTALEZA_TZ  # noqa: E402
from data.merge import TECH_SITES  # noqa: E402
from data.operational import clearsky_ghi, obs_cutoff  # noqa: E402
from models import d1  # noqa: E402
from models.forecasting import LeakageError  # noqa: E402

SITES = TECH_SITES["sol"]
SW = [f"{pre}shortwave_radiation_next_{s}" for pre in ex.MODELS.values() for s in SITES]
FEATS = ["hour", "clearsky_ghi", "last_obs", *SW]
MONTH = pd.Timestamp("2024-10-01")
PLANTS = {
    "P1": ("UFV.RS.BA.000001-0.01", 100.0),
    "P2": ("UFV.RS.CE.000002-0.01", 300.0),
}
WEIGHTS = pd.Series({c[10:16]: w for c, w in PLANTS.values()})


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 20)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


def _cs(times: pd.DatetimeIndex) -> np.ndarray:
    return clearsky_ghi(list(SITES), times.tz_localize(FORTALEZA_TZ)).to_numpy(float)


def _plant_rows(start: str, days: int, seed: int = 0) -> pd.DataFrame:
    """Two plants, every half hour: a slowly varying daily clear-sky index (period of
    9 days, so D-1 says something about D+1) times the clear sky."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=48 * days, freq="30min")
    t = np.arange(days)
    k = np.repeat(
        np.clip(
            0.6 + 0.35 * np.sin(2 * np.pi * t / 9) + rng.normal(0, 0.05, days),
            0.05,
            1.0,
        ),
        48,
    )
    cs = _cs(ts)
    rows = []
    for pid, (ceg, _) in PLANTS.items():
        rows.append(
            pd.DataFrame(
                {
                    "id_subsistema": "NE",
                    "id_ons": pid,
                    "ceg": ceg,
                    "din_instante": ts,
                    "val_irradianciaverificado": np.clip(
                        cs * k * rng.uniform(0.9, 1.1, len(ts)), 0, None
                    ),
                    "flg_dadoirradianciainvalido": 0,
                    "flg_dadoirradianciasupervisaoinvalido": 0,
                    "nom_origemirradiancia": "Supervisão",
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _frame(
    rows: pd.DataFrame, days: int = 260, start: str = "2024-03-01"
) -> pd.DataFrame:
    """A solar frame whose y follows the plants' irradiance of the target day (so the
    columns of D-1 carry some persistence) and three noisy NWP views."""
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
    f["clearsky_ghi"] = _cs(pd.DatetimeIndex(naive))
    irr = (
        ex.hourly(ex.halfhourly(rows, WEIGHTS)[0])
        .reindex(pd.DatetimeIndex(naive))
        .to_numpy(float)
    )
    irr = np.nan_to_num(irr)
    for col in SW:
        f[col] = np.clip(irr * (1 + rng.normal(0, 0.15, len(f))), 0, None)
    f["scale"] = 1000.0
    f["last_obs"] = 500.0 + rng.normal(0, 20, len(f))
    f["y"] = np.clip(irr + rng.normal(0, 10, len(f)), 0, None)
    return f


# --------------------------------------------------------------------------- #
# 3. Hand values
# --------------------------------------------------------------------------- #


def test_ceg_core_matches_the_ons_and_the_siga_spellings(tmp_path: Path) -> None:
    s = pd.Series(
        [
            "UFV.RS.BA.049939-0.01",
            "UFV.RS.BA.049939-0.1",
            "EOL.CV.RN.012345-6.01",
            None,
            "bad",
        ]
    )
    assert ex.ceg_core(s).tolist()[:3] == ["049939", "049939", "012345"]
    assert ex.ceg_core(s).isna().tolist()[3:] == [True, True]
    csv = tmp_path / "siga.csv"
    csv.write_text(
        '"IdeNucleoCEG";"SigTipoGeracao";"DatInicioVigencia";"MdaPotenciaFiscalizadaKw"\n'
        '"049939";"UFV";"2022-04-29";"49999"\n'
        '"000111";"UFV";"2020-01-01";"1000"\n'
        '"000111";"UFV";"2024-01-01";"2500,5"\n'
        '"000222";"EOL";"2024-01-01";"9999"\n',
        encoding="utf-8",
    )
    w = ex.siga_weights(csv)
    assert w.to_dict() == {"049939": 49.999, "000111": 2.5005}


def _hh_rows(
    values: list[tuple[str, float | None, int, int]], ts: str = "2024-05-02 12:00"
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id_ons": [v[0] for v in values],
            "ceg": [
                PLANTS[v[0]][0] if v[0] in PLANTS else "UFV.RS.PI.999999-0.01"
                for v in values
            ],
            "din_instante": pd.Timestamp(ts),
            "val_irradianciaverificado": [v[1] for v in values],
            "flg_dadoirradianciainvalido": [v[2] for v in values],
            "flg_dadoirradianciasupervisaoinvalido": [v[3] for v in values],
        }
    )


def test_flags_and_range_drop_a_row() -> None:
    rows = _hh_rows(
        [
            ("P1", 500.0, 0, 0),
            ("P1", 500.0, 1, 0),
            ("P1", 500.0, 0, 1),
            ("P1", None, 0, 0),
            ("P1", -1.0, 0, 0),
            ("P1", 1500.0, 0, 0),
            ("P1", 1500.1, 0, 0),
        ]
    )
    assert ex.valid_rows(rows).tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
        False,
    ]


def test_weighted_mean_and_the_fifty_percent_rule() -> None:
    # P1 100 MW at 400, P2 300 MW at 800: (100*400 + 300*800) / 400 = 700
    hh, st = ex.halfhourly(
        _hh_rows([("P1", 400.0, 0, 0), ("P2", 800.0, 0, 0)]), WEIGHTS
    )
    assert hh.iloc[0] == 700.0
    assert st["matched"] == 2 and st["unmatched_plants"] == []
    # P2 invalid: valid weight 100 < 50 % of 400 -> NaN
    hh, _ = ex.halfhourly(_hh_rows([("P1", 400.0, 0, 0), ("P2", 800.0, 1, 0)]), WEIGHTS)
    assert np.isnan(hh.iloc[0])
    # P1 invalid: valid weight 300 >= 200 -> P2 alone
    hh, _ = ex.halfhourly(_hh_rows([("P1", 400.0, 0, 1), ("P2", 800.0, 0, 0)]), WEIGHTS)
    assert hh.iloc[0] == 800.0
    # an unmatched plant is left out of both weights
    hh, st = ex.halfhourly(_hh_rows([("P1", 400.0, 0, 0), ("PX", 0.0, 0, 0)]), WEIGHTS)
    assert hh.iloc[0] == 400.0 and st["unmatched_plants"] == ["PX"]


def test_the_hour_is_the_mean_of_its_two_half_hours() -> None:
    hh = pd.Series(
        [100.0, 300.0, np.nan, 50.0, np.nan, np.nan],
        index=pd.to_datetime(
            [
                "2024-05-02 10:00",
                "2024-05-02 10:30",
                "2024-05-02 11:00",
                "2024-05-02 11:30",
                "2024-05-02 12:00",
                "2024-05-02 12:30",
            ]
        ),
    )
    h = ex.hourly(hh)
    assert h.loc["2024-05-02 10:00"] == 200.0
    assert h.loc["2024-05-02 11:00"] == 50.0
    assert np.isnan(h.loc["2024-05-02 12:00"])


def _hand_world() -> tuple[pd.Series, pd.DataFrame, pd.DatetimeIndex, np.ndarray]:
    """Issue days 2024-05-03 and 2024-05-04 (D-1 = 05-02 and 05-03): the measured hour
    is 0.6 x clear sky on 05-02, and on 05-03 only on 3 of the sun hours; GFS = measured
    + 40, IFS = measured - 10, ICON absent."""
    hours = pd.date_range("2024-05-02", periods=48, freq="h")
    cs = _cs(hours)
    irr = pd.Series(0.6 * cs, index=hours)
    sun2 = np.flatnonzero(cs[24:] >= ex.SUN_G)
    irr.iloc[24 + sun2[3:]] = np.nan
    nwp = pd.DataFrame(
        {
            "issue": hours.normalize() - pd.Timedelta(days=1),
            "gfs": irr.to_numpy() + 40.0,
            "ifs": irr.to_numpy() - 10.0,
            "icon": np.nan,
        },
        index=hours,
    )
    return irr, nwp, pd.DatetimeIndex(["2024-05-03", "2024-05-04"]), cs


def test_the_five_columns_against_hand_values() -> None:
    irr, nwp, days, cs = _hand_world()
    f = ex.obs_features(irr, days, nwp, SITES)
    sun = cs[:24] >= ex.SUN_G
    assert 8 <= sun.sum() <= 14  # a May day in the NE
    d = f.loc["2024-05-03"]
    np.testing.assert_allclose(d["obs_kt_d1"], 0.6, rtol=1e-12)
    np.testing.assert_allclose(d["obs_irr_d1"], 0.6 * cs[:24][sun].mean(), rtol=1e-12)
    np.testing.assert_allclose(d["obs_err_gfs_d1"], 40.0, rtol=1e-12)
    np.testing.assert_allclose(d["obs_err_ifs_d1"], -10.0, rtol=1e-12)
    assert np.isnan(d["obs_err_icon_d1"])
    # 3 measured sun hours of 8+ on 05-03: under half -> the whole day is NaN
    assert f.loc["2024-05-04"].isna().all()


def test_night_hours_do_not_enter_and_half_the_sun_hours_is_enough() -> None:
    irr, nwp, days, cs = _hand_world()
    irr.iloc[np.flatnonzero(cs[:24] < ex.SUN_G)] = 5000.0  # night garbage
    sun = np.flatnonzero(cs[:24] >= ex.SUN_G)
    keep = sun[: int(np.ceil(len(sun) / 2))]
    irr.iloc[[i for i in sun if i not in keep]] = np.nan
    d = ex.obs_features(irr, days, nwp, SITES).loc["2024-05-03"]
    np.testing.assert_allclose(d["obs_kt_d1"], 0.6, rtol=1e-12)
    np.testing.assert_allclose(d["obs_irr_d1"], 0.6 * cs[keep].mean(), rtol=1e-12)


def test_an_nwp_row_of_another_issue_is_a_leak() -> None:
    irr, nwp, days, _ = _hand_world()
    nwp["issue"] = nwp.index.normalize()  # the issue of D-1 itself
    with pytest.raises(LeakageError):
        ex.obs_features(irr, days, nwp, SITES)


def test_nwp_table_takes_the_three_site_mean_of_next() -> None:
    f = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2024-05-01"]),
            "target_time": pd.DatetimeIndex(["2024-05-02 10:00"]).tz_localize(
                FORTALEZA_TZ
            ),
            **{c: [float(i)] for i, c in enumerate(SW)},
        }
    )
    t = ex.nwp_table(f, SITES)
    assert t.loc["2024-05-02 10:00", "gfs"] == 1.0  # (0 + 1 + 2) / 3
    assert t.loc["2024-05-02 10:00", "ifs"] == 4.0
    assert t.loc["2024-05-02 10:00", "icon"] == 7.0
    assert t.loc["2024-05-02 10:00", "issue"] == pd.Timestamp("2024-05-01")


# --------------------------------------------------------------------------- #
# 1 and 2. Poisoning the future (columns), and the permanent red control
# --------------------------------------------------------------------------- #


def _features(
    rows: pd.DataFrame, frame: pd.DataFrame, shift_days: int = 0
) -> pd.DataFrame:
    """The study's columns; ``shift_days = 1`` is the leaky reader (D read as D-1)."""
    days = pd.DatetimeIndex(sorted(frame["issue_date"].unique()))
    irr = ex.hourly(ex.halfhourly(rows, WEIGHTS)[0])
    nwp = ex.nwp_table(frame, SITES)
    if shift_days:
        irr = irr.set_axis(irr.index - pd.Timedelta(days=shift_days))
    return ex.obs_features(irr, days, nwp, SITES)


def _poison(
    rows: pd.DataFrame, frame: pd.DataFrame, day: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    r, f = rows.copy(), frame.copy()
    late = r["din_instante"] >= day
    r.loc[late, "val_irradianciaverificado"] = rng.uniform(0, 1400, int(late.sum()))
    later = f["issue_date"] >= day - pd.Timedelta(days=1)
    for col in SW:
        f.loc[later, col] = rng.uniform(0, 900, int(later.sum()))
    return r, f


@pytest.fixture(scope="module")
def world() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = _plant_rows("2024-02-28", 265)
    return rows, _frame(rows)


@pytest.mark.parametrize("day", ["2024-06-10", "2024-10-31"])
def test_poisoning_from_d_on_leaves_every_issue_through_d_identical(world, day) -> None:  # noqa: ANN001
    rows, frame = world
    d = pd.Timestamp(day)
    a = _features(rows, frame)
    b = _features(*_poison(rows, frame, d))
    pd.testing.assert_frame_equal(a.loc[:d], b.loc[:d])
    assert not a.loc[d + pd.Timedelta(days=1) :].equals(
        b.loc[d + pd.Timedelta(days=1) :]
    )


def test_the_last_sun_hour_of_d_minus_1_changes_the_columns_of_d(world) -> None:  # noqa: ANN001
    rows, frame = world
    d = pd.Timestamp("2024-06-10")
    hours = pd.date_range(d - pd.Timedelta(days=1), periods=24, freq="h")
    last_sun = hours[_cs(hours) >= ex.SUN_G][-1]
    r = rows.copy()
    sel = r["din_instante"].between(last_sun, last_sun + pd.Timedelta(minutes=30))
    r.loc[sel, "val_irradianciaverificado"] += 300.0
    a, b = _features(rows, frame), _features(r, frame)
    assert not np.allclose(a.loc[d].to_numpy(), b.loc[d].to_numpy(), equal_nan=True)
    pd.testing.assert_frame_equal(
        a.loc[: d - pd.Timedelta(days=1)], b.loc[: d - pd.Timedelta(days=1)]
    )


def test_red_control_reading_d_as_d_minus_1_is_caught(world) -> None:  # noqa: ANN001
    rows, frame = world
    d = pd.Timestamp("2024-06-10")
    a = _features(rows, frame, shift_days=1)
    b = _features(*_poison(rows, frame, d), shift_days=1)
    assert not a.loc[:d].equals(b.loc[:d])


# --------------------------------------------------------------------------- #
# 1. Poisoning the future through a walk-forward of S
# --------------------------------------------------------------------------- #


def _month_preds(rows: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    fs = ex.with_obs(frame, _features(rows, frame))
    raw = kt.walk_forward_arm(fs, [*FEATS, *ex.OBS_COLS])
    return raw.loc[
        raw["issue_date"].dt.to_period("M") == MONTH.to_period("M"), kt.Q
    ].to_numpy()


def test_poisoning_the_future_does_not_change_the_month_of_s(world) -> None:  # noqa: ANN001
    rows, frame = world
    last_issue = MONTH + pd.offsets.MonthEnd(0)
    rng = np.random.default_rng(11)
    r, f = rows.copy(), frame.copy()
    late = r["din_instante"] >= last_issue
    r.loc[late, "val_irradianciaverificado"] = rng.uniform(0, 1400, int(late.sum()))
    late_y = f["target_time"] > obs_cutoff(MONTH)
    f.loc[late_y, "y"] = rng.uniform(0, 2e3, int(late_y.sum()))
    later = f["issue_date"].dt.to_period("M") > MONTH.to_period("M")
    for col in ("last_obs", *SW):
        f.loc[later, col] = rng.uniform(0, 900, int(later.sum()))
    base = _month_preds(rows, frame)
    np.testing.assert_array_equal(base, _month_preds(r, f))
    # the plant rows of the day before the last issue day do move the month
    r2 = rows.copy()
    eve = r2["din_instante"].between(
        last_issue - pd.Timedelta(days=1), last_issue - pd.Timedelta(minutes=1)
    )
    r2.loc[eve, "val_irradianciaverificado"] *= 0.1
    assert not np.array_equal(base, _month_preds(r2, frame))


# --------------------------------------------------------------------------- #
# 4. Placebo, 5. production
# --------------------------------------------------------------------------- #


def test_the_placebo_moves_only_the_columns_whole_days_within_the_month(world) -> None:  # noqa: ANN001
    rows, frame = world
    feat = _features(rows, frame)
    fs = ex.with_obs(frame, feat)
    sp = ex.placebo(fs)
    other = [c for c in fs.columns if c not in ex.OBS_COLS]
    pd.testing.assert_frame_equal(sp[other], fs[other])
    assert not sp[ex.OBS_COLS].equals(fs[ex.OBS_COLS])
    lookup = {tuple(np.round(v, 9)): d for d, v in feat.dropna().iterrows()}
    for day, g in sp.groupby("issue_date"):
        vals = g[ex.OBS_COLS].drop_duplicates()
        assert len(vals) == 1  # the 24 hours share one donor
        v = vals.iloc[0]
        if v.isna().any():
            continue
        donor = lookup[tuple(np.round(v.to_numpy(float), 9))]
        assert donor.to_period("M") == pd.Timestamp(day).to_period("M")


def test_p_is_production_bit_for_bit_and_the_frame_stays(world) -> None:  # noqa: ANN001
    rows, frame = world
    snap = frame.copy()
    ours = kt.walk_forward_arm(frame, FEATS)
    prod = walk_forward(frame, FEATS, NWP_TRAIN_START)
    pd.testing.assert_frame_equal(ours, prod)
    ex.with_obs(frame, _features(rows, frame))
    pd.testing.assert_frame_equal(frame, snap)


# --------------------------------------------------------------------------- #
# Parity helper, gate, network, document
# --------------------------------------------------------------------------- #


def test_row_diff_counts_by_hand() -> None:
    a = _hh_rows([("P1", 400.0, 0, 0), ("P2", 800.0, 0, 0)])
    b = _hh_rows([("P1", 400.0, 0, 0), ("P2", 750.0, 1, 1)])
    d = ex.row_diff(a, b)
    assert d == {
        "rows_a": 2,
        "rows_b": 2,
        "both": 2,
        "irr_diff": 1,
        "flag_diff": 1,
        "max_abs": 50.0,
    }


def _res() -> dict:
    ci = [0.02, 0.01, 0.03]
    cmp = {"crps_1": ci, "crps95_2026": ci, "rmse": ci, "rmse_2026": ci}
    arm = {"cover": 0.80, "pit_dev": 0.03}
    return {
        "cmp": {"S vs P": dict(cmp), "S vs Sp": dict(cmp)},
        "arms": {"P": dict(arm), "S": dict(arm)},
        "equality": {"ok": True},
    }


def test_gate_items_and_labels() -> None:
    g = ex.gate(_res())
    assert g["holds"] and g["family"] and g["label"] == "candidata"
    r = _res()
    r["cmp"]["S vs Sp"]["crps_1"] = [0.01, -0.001, 0.02]
    assert not ex.gate(r)["items"]["2_placebo"] and not ex.gate(r)["holds"]
    r = _res()
    r["cmp"]["S vs P"]["crps95_2026"] = [0.01, -0.01, 0.03]
    assert ex.gate(r)["holds"] and not ex.gate(r)["family"]
    r = _res()
    r["arms"]["S"]["cover"] = 0.775
    assert not ex.gate(r)["items"]["5_calib"]
    r = _res()
    r["arms"]["S"]["pit_dev"] = 0.041
    assert not ex.gate(r)["items"]["5_calib"]
    r = _res()
    r["equality"]["ok"] = False
    assert not ex.gate(r)["holds"]


@pytest.fixture
def restore_network(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, getattr(socket, name))
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, getattr(socket.socket, name))


def test_fetch_refuses_every_host_but_the_ons(restore_network) -> None:  # noqa: ANN001
    ex.guard("fetch")
    for host in (
        "api.open-meteo.com",
        "historical-forecast-api.open-meteo.com",
        "dadosabertos.aneel.gov.br",
    ):
        with pytest.raises(RuntimeError, match="refused"):
            socket.getaddrinfo(host, 443)
    with pytest.raises(RuntimeError, match="refused"):
        socket.create_connection(("127.0.0.1", 9))


@pytest.mark.parametrize("stage", ["parity", "describe"])
def test_parity_and_describe_refuse_every_connection(restore_network, stage) -> None:  # noqa: ANN001
    ex.guard(stage)
    with pytest.raises(RuntimeError, match="forbidden"):
        socket.create_connection(("ons-aws-prod-opendata.s3.amazonaws.com", 443))


def test_doc_keeps_the_registered_text() -> None:
    assert prereg_sha(ex.DOC.read_text()).startswith(ex.PREREG_SHA)
