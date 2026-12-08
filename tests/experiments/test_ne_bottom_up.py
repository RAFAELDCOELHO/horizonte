"""scripts/experiments/ne_bottom_up.py (H93): the per-state series against hand-computed
oracles, the sum check, the points per state and the placebo swap, the bottom-up sum,
the ONS-only network guard, the gate, and the poison-the-future test of the per-state
walk-forward and its sum (synthetic frames; the real run reads the local caches, see
docs/results/ne_bottom_up.md)."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_bottom_up as bu  # noqa: E402
from ne_nwp_points import POINTS  # noqa: E402
from operational_d1 import NWP_TRAIN_START, walk_forward  # noqa: E402

from data.operational import obs_cutoff  # noqa: E402
from models import d1  # noqa: E402
from models.d1 import D1QuantileModel  # noqa: E402

TZ = "America/Fortaleza"


@pytest.fixture(autouse=True)
def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(d1._PARAMS, "n_estimators", 25)
    monkeypatch.setitem(d1._PARAMS, "min_child_samples", 5)


# --------------------------------------------------------------------------- #
# Per-state series (hand-computed literals)
# --------------------------------------------------------------------------- #


def _plant_rows() -> pd.DataFrame:
    """A plant-level ``geracao-usina-2`` excerpt: two hours, the second one in two
    half-hour instants, plus rows the production aggregate never takes."""
    rows = [
        # (instant, subsystem, state, modality, type, plant, MW)
        ("2024-03-01 00:00:00", "NE", "BA", "TIPO I", "EOLIELÉTRICA", "b1", 100.0),
        (
            "2024-03-01 00:00:00",
            "NE",
            "BA",
            "Conjunto de Usinas",
            "EOLIELÉTRICA",
            "b2",
            50.0,
        ),
        ("2024-03-01 00:00:00", "NE", "RN", "TIPO I", "EOLIELÉTRICA", "r1", 30.0),
        ("2024-03-01 00:00:00", "NE", "SE", "TIPO I", "EOLIELÉTRICA", "s1", -2.0),
        (
            "2024-03-01 00:00:00",
            "NE",
            "BA",
            "Pequenas Usinas (MMGD)",
            "EOLIELÉTRICA",
            "m",
            9.0,
        ),
        ("2024-03-01 00:00:00", "SE", "MG", "TIPO I", "EOLIELÉTRICA", "x", 7.0),
        ("2024-03-01 00:00:00", "NE", "BA", "TIPO I", "FOTOVOLTAICA", "f", 5.0),
        ("2024-03-01 01:00:00", "NE", "BA", "TIPO I", "EOLIELÉTRICA", "b1", 80.0),
        ("2024-03-01 01:30:00", "NE", "BA", "TIPO I", "EOLIELÉTRICA", "b1", 60.0),
        ("2024-03-01 01:00:00", "NE", "RN", "TIPO I", "EOLIELÉTRICA", "r1", 10.0),
        ("2024-03-01 01:30:00", "NE", "RN", "TIPO I", "EOLIELÉTRICA", "r1", 20.0),
    ]
    cols = ["din_instante", "id_subsistema", "id_estado", "cod_modalidadeoperacao",
            "nom_tipousina", "nom_usina", "val_geracao"]  # fmt: skip
    out = pd.DataFrame(rows, columns=cols)
    out["id_ons"], out["ceg"] = "-", "-"
    return out


def test_state_series_match_the_hand_computed_values() -> None:
    wide = bu.state_hourly(bu.ne_wind_rows(_plant_rows()))
    assert list(wide.columns) == ["BA", "RN", "SE"]
    # 00 h: BA 100 + 50 (MMGD, solar and the SE subsystem out); RN 30; SE -2 -> 0
    # 01 h: BA mean(80, 60) = 70; RN mean(10, 20) = 15; SE has no row -> NaN
    np.testing.assert_array_equal(wide["BA"].to_numpy(), [150.0, 70.0])
    np.testing.assert_array_equal(wide["RN"].to_numpy(), [30.0, 15.0])
    np.testing.assert_array_equal(wide["SE"].to_numpy(), [0.0, np.nan])
    assert str(wide.index.tz) == "UTC-03:00"
    assert wide.index[0] == pd.Timestamp("2024-03-01 00:00", tz="UTC-03:00")


def test_sum_of_states_against_the_production_aggregate() -> None:
    from data.sources import ons

    rows = _plant_rows()
    ref = {"NE": {"EOL": 1e6, "SOL": 1e6}}
    rec = ons.ingest_ons_frame(ons._normalize_frame(rows.copy()), ref, types=("EOL",))
    agg = pd.Series(
        [r.generation_mw for r in rec],
        index=pd.DatetimeIndex([r.timestamp for r in rec]),
    )
    res = bu.sum_check(bu.state_hourly(bu.ne_wind_rows(rows)), agg)
    # 00 h: aggregate 150 + 30 - 2 = 178, states 150 + 30 + 0 = 180 (SE clipped alone)
    # 01 h: 70 + 15 = 85 both
    assert agg.tolist() == [178.0, 85.0]
    assert res["over_tol"] == 1 and res["missing"] == 0
    assert res["max_abs"] == 2.0
    assert res["worst"][0]["sum"] == 180.0 and res["worst"][0]["agg"] == 178.0


def test_month_urls_takes_the_exact_monthly_file_and_fails_loud_on_a_gap() -> None:
    base = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/geracao_usina_2_ho/"
    urls = [base + f"GERACAO_USINA-2_2023_{m:02d}.csv" for m in (1, 10, 11)]
    urls += [base + "GERACAO_USINA-2_2023.csv", urls[0]]  # a yearly file, a duplicate
    got = bu.month_urls(urls, pd.period_range("2023-10", "2023-11", freq="M"))
    assert got == {"2023-10": urls[1], "2023-11": urls[2]}
    with pytest.raises(RuntimeError, match="2023_02"):
        bu.month_urls(urls, pd.period_range("2023-01", "2023-02", freq="M"))


# --------------------------------------------------------------------------- #
# Points per state and the placebo
# --------------------------------------------------------------------------- #

OWN = {
    "RN": ["wp01", "wp02", "wp03", "wp04", "wp06", "wp07"],
    "PB": ["wp05"],
    "PI": ["wp08", "wp09", "wp10", "wp11"],
    "BA": ["wp12", "wp13", "wp14", "wp15", "wp16", "wp17", "wp18"],
}


def test_each_cached_point_goes_to_its_state() -> None:
    assert bu.state_points(POINTS) == OWN


def test_placebo_rotates_the_points_and_no_state_keeps_its_own() -> None:
    got = bu.placebo_points(OWN)
    assert got == {"BA": OWN["RN"], "RN": OWN["PI"], "PI": OWN["PB"], "PB": OWN["BA"]}
    assert all(got[s] != OWN[s] for s in OWN)
    assert sorted(map(tuple, got.values())) == sorted(map(tuple, OWN.values()))


def test_placebo_refuses_an_order_that_is_not_the_states_with_points() -> None:
    with pytest.raises(ValueError, match="placebo order"):
        bu.placebo_points(OWN, ("BA", "RN", "PI"))


def test_point_features_are_the_100m_wind_of_the_three_nwps() -> None:
    assert bu.point_features(["wp05"]) == [
        "nwp_wind_speed_100m_wp05",
        "nwp_ifs_wind_speed_100m_wp05",
        "nwp_icon_wind_speed_100m_wp05",
    ]


# --------------------------------------------------------------------------- #
# Bottom-up sum and the U+P average (hand-computed literals)
# --------------------------------------------------------------------------- #


def _q(day: str, hours: list[int], vals: list[list[float]]) -> pd.DataFrame:
    out = pd.DataFrame({"issue_date": pd.Timestamp(day), "hour": hours})
    out[bu.Q] = np.array(vals, float)
    return out


def test_bottom_up_sums_each_level_on_the_rows_every_state_has() -> None:
    ba = _q("2025-01-01", [0, 1, 2], [[10, 20, 30], [1, 2, 3], [5, 5, 5]])
    rn = _q("2025-01-01", [0, 2], [[4, 6, 9], [0, 1, 2]])
    got = bu.bottom_up({"BA": ba, "RN": rn})
    assert got["hour"].tolist() == [0, 2]  # hour 1 has no RN row
    np.testing.assert_array_equal(got[bu.Q].to_numpy(), [[14, 26, 39], [5, 6, 7]])


def test_average_is_the_per_level_mean_sorted() -> None:
    a = _q("2025-01-01", [0], [[10, 20, 30]])
    b = _q("2025-01-01", [0], [[30, 0, 50]])
    # (10+30)/2 = 20, (20+0)/2 = 10, (30+50)/2 = 40 -> sorted 10, 20, 40
    np.testing.assert_array_equal(bu.average(a, b)[bu.Q].to_numpy(), [[10, 20, 40]])


def test_with_quantiles_keeps_the_aggregate_y_of_p() -> None:
    p = _q("2025-01-01", [0, 1], [[0, 0, 0], [0, 0, 0]])
    p["target_time"] = pd.Timestamp("2025-01-02", tz=TZ)
    p["y"], p["clearsky_ghi"] = [100.0, 200.0], 0.0
    u = _q("2025-01-01", [1], [[1, 2, 3]])
    got = bu.with_quantiles(p, u)
    assert got["y"].tolist() == [200.0]
    assert got[bu.Q].to_numpy().tolist() == [[1.0, 2.0, 3.0]]


# --------------------------------------------------------------------------- #
# Frame equality and the gate
# --------------------------------------------------------------------------- #


def test_frame_equality_counts_nan_as_equal_and_catches_one_change() -> None:
    f = _q("2025-01-01", [0, 1], [[1, 2, 3], [4, np.nan, 6]])
    f["y"], f["scale"] = [1.0, np.nan], 10.0
    assert bu.frame_equality(f, f.copy(), bu.Q)["ok"]
    g = f.copy()
    g.loc[1, "q0.9"] = 6.5
    res = bu.frame_equality(f, g, bu.Q)
    assert not res["ok"] and res["max_abs"] == 0.5
    h = f.copy()
    h.loc[1, "q0.5"] = 0.0  # NaN in production, a value in the rebuilt frame
    assert not bu.frame_equality(f, h, bu.Q)["ok"]


def _res(lb: float, lb_p: float, g26: float, rmse: float, cover: float) -> dict:
    c = {"crps95": [0.01, lb, 0.02], "crps95_2026": [g26, -1, 1], "rmse": [rmse, 0, 0]}
    return {
        "cmp": {"U vs P": c, "U vs Up": {"crps95": [0.01, lb_p, 0.02]}},
        "arms": {"U": {"cover": cover}},
        "equality": {"ok": True},
        "builder": {"ok": True},
    }


@pytest.mark.parametrize(
    ("args", "holds"),
    [
        ((0.001, 0.001, 0.0, 0.0, 0.80), True),
        ((-0.001, 0.001, 0.0, 0.0, 0.80), False),
        ((0.001, -0.001, 0.0, 0.0, 0.80), False),
        ((0.001, 0.001, -0.001, 0.0, 0.80), False),
        ((0.001, 0.001, 0.0, -0.001, 0.80), False),
        ((0.001, 0.001, 0.0, 0.0, 0.825), False),
    ],
)
def test_gate_needs_every_item(args: tuple, holds: bool) -> None:
    assert bu.gate(_res(*args))["holds"] is holds


# --------------------------------------------------------------------------- #
# Network guard: only the ONS hosts
# --------------------------------------------------------------------------- #


def test_only_the_ons_hosts_resolve_and_only_their_addresses_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list = []
    fake = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.5", 443))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: fake)
    monkeypatch.setattr(socket.socket, "connect", lambda self, a: seen.append(a))
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, a: 0)
    bu.allow_only()
    with pytest.raises(RuntimeError, match="refused"):
        socket.getaddrinfo("api.open-meteo.com", 443)
    s = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="refused"):
            s.connect(("203.0.113.5", 443))  # not resolved through an ONS host yet
        assert socket.getaddrinfo("dados.ons.org.br", 443) == fake
        s.connect(("203.0.113.5", 443))
        with pytest.raises(RuntimeError, match="refused"):
            s.connect(("198.51.100.1", 443))
        with pytest.raises(RuntimeError, match="refused"):
            s.connect_ex(("198.51.100.1", 443))
    finally:
        s.close()
    assert seen == [("203.0.113.5", 443)]


# --------------------------------------------------------------------------- #
# Poison the future: the month's per-state predictions and their sum do not move
# --------------------------------------------------------------------------- #

MONTH = pd.Timestamp("2024-10-01")
WIND = "nwp_wind_speed_100m_wp01"


def _frame(seed: int, level: float, days: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    issue = pd.date_range("2024-03-01", periods=days)
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    rows["target_time"] = (
        rows["issue_date"] + pd.to_timedelta(24 + rows["hour"], "h")
    ).dt.tz_localize(TZ)
    wind = rng.uniform(0, 1, len(rows))
    rows[WIND] = 40 * (wind + rng.normal(0, 0.1, len(rows)))
    rows["scale"] = level
    rows["last_obs"] = level * (0.2 + 0.6 * np.roll(wind, 24))
    rows["y"] = level * (0.1 + 0.7 * wind) + rng.normal(0, level / 100, len(rows))
    rows["clearsky_ghi"] = 0.0
    return rows


def _poison(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    rng = np.random.default_rng(99)
    late_y = out["target_time"] > obs_cutoff(MONTH)
    out.loc[late_y, "y"] = rng.uniform(0, 4e4, int(late_y.sum()))
    later = out["issue_date"].dt.to_period("M") > MONTH.to_period("M")
    for col in ("last_obs", WIND):
        out.loc[later, col] = rng.uniform(-50, 50, int(later.sum()))
    return out


def _month(raw: pd.DataFrame) -> pd.DataFrame:
    return raw[raw["issue_date"].dt.to_period("M") == MONTH.to_period("M")]


def test_poisoning_the_future_does_not_change_the_states_or_their_sum() -> None:
    feats = ["hour", "last_obs", WIND]
    frames = {"BA": _frame(1, 10000.0), "RN": _frame(2, 8000.0)}
    clean = {s: walk_forward(f, feats, NWP_TRAIN_START) for s, f in frames.items()}
    dirty = {
        s: walk_forward(_poison(f), feats, NWP_TRAIN_START) for s, f in frames.items()
    }
    for s in frames:
        np.testing.assert_array_equal(
            _month(clean[s])[bu.Q].to_numpy(),
            _month(dirty[s])[bu.Q].to_numpy(),
            err_msg=s,
        )
    np.testing.assert_array_equal(
        _month(bu.bottom_up(clean))[bu.Q].to_numpy(),
        _month(bu.bottom_up(dirty))[bu.Q].to_numpy(),
    )


def test_red_control_a_walk_forward_without_the_cutoff_is_caught() -> None:
    frame = _frame(1, 10000.0)
    feats = ["hour", "last_obs", WIND]

    def leaky(f: pd.DataFrame) -> np.ndarray:
        train = f[(f["issue_date"] >= NWP_TRAIN_START) & f["y"].notna()]  # no cutoff
        return D1QuantileModel(feats).fit(train).predict(_month(f)).to_numpy()

    assert not np.array_equal(leaky(frame), leaky(_poison(frame)))


@pytest.mark.parametrize(
    ("ua", "says"),
    [
        ([0.02, 0.001, 0.04], "acrescenta ao vento"),
        ([0.017, -0.001, 0.035], "não se distingue de 0"),
        ([-0.01, -0.03, 0.01], "é dos pontos"),
    ],
)
def test_attribution_reading_follows_u_against_a(ua: list[float], says: str) -> None:
    cmp = {k: {"crps95": [0.0, 0.0, 0.0]} for k in ("U0 vs P", "A vs P", "Up vs P")}
    cmp["U vs A"] = {"crps95": ua}
    assert says in bu.attribution(cmp)
