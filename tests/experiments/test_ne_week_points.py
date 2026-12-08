"""H139 (docs/results/ne_week_points.md): the fetch plan and its guards, the packed data
and its manifest, the pre-registered stop rules, the week indices, the daily arms and
the gate, against values worked out by hand (no network: the API is faked)."""

# ruff: noqa: E501
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_week_points as h139  # noqa: E402

TZ = h139.FORTALEZA_TZ
HOSTED = {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted"}


def test_the_plan_is_108_requests_and_its_weight_is_the_hand_worked_one() -> None:
    reqs = h139.plan()
    assert len(reqs) == 2 * 18 * 3 == len(set(reqs))
    # days per pair: 2024-03-01..12-31 = 306, 2025 = 365, 2026-01-01..10-13 = 286
    cost = h139.plan_cost()
    assert cost["days"] == 36 * (306 + 365 + 286)
    assert cost["calls"] == pytest.approx(36 * 957 / 14, abs=0.01)  # 2 460.86
    assert cost["probe_calls"] == 2.0  # 14 days, 7 columns: weight 1 each
    assert (
        h139.weighted_calls(
            pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-01-28").date()
        )
        == 2.0
    )
    assert h139.expected_hours() == 956 * 24  # 2024-03-01 00:00 .. 2026-10-12 23:00


@pytest.mark.parametrize(
    "env, ok",
    [
        (HOSTED, True),
        ({**HOSTED, "RUNNER_ENVIRONMENT": "self-hosted"}, False),  # a Mac runner
        ({**HOSTED, "OPEN_METEO_API_KEY": "x"}, False),  # keyless only
        ({**HOSTED, "NEML_NWP_OFFLINE": "1"}, False),
        ({}, False),  # the Mac
    ],
)
def test_only_a_keyless_github_hosted_runner_may_fetch(env, ok) -> None:  # noqa: ANN001
    assert h139.on_github_hosted_runner(env) is ok


def _fake_api(calls: list, *, drop: tuple | None = None, empty: bool = False):
    """``fetch_previous_runs`` faked: every GMT hour of [lo, hi] in UTC-3, value =
    version + 0.1 * month; ``drop`` = (point, local timestamp) left out."""

    def fake(loc, lo, hi, *, client, versions, model, variables):  # noqa: ANN001, ARG001
        calls.append((model, loc.location_id, lo.date(), hi.date()))
        t = pd.date_range(
            lo.tz_localize("UTC"),
            hi.tz_localize("UTC") + pd.Timedelta(hours=23),
            freq="h",
        )
        f = pd.DataFrame(
            {"timestamp": t.tz_convert(TZ), "location_id": loc.location_id}
        )
        for n in versions:
            v = np.nan if empty else n + 0.1 * f["timestamp"].dt.month.to_numpy()
            f[h139.nwp_column(variables[0], n)] = v
        if drop and loc.location_id == drop[0]:
            f = f[f["timestamp"] != drop[1]]
        return f

    return fake


def test_the_fetch_probes_then_packs_every_hour_with_a_checked_manifest(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    calls: list = []
    monkeypatch.setattr(h139.open_meteo, "fetch_previous_runs", _fake_api(calls))
    for k, v in HOSTED.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
    monkeypatch.delenv("NEML_NWP_OFFLINE", raising=False)
    man = h139.fetch_all(tmp_path)
    assert len(calls) == 2 + 108 and calls[0][1] == calls[1][1] == "wp01"  # probe first
    assert {c[0] for c in calls[:2]} == set(h139.MODELS)
    for meta in man["files"].values():
        assert meta["rows"] == 18 * 956 * 24
        assert meta["first"] == "2024-03-01 00:00:00-03:00"
        assert meta["last"] == "2026-10-12 23:00:00-03:00"
    got = h139.read_fetched(tmp_path)
    assert list(got["gfs_global"].columns[2:]) == [
        f"wind_speed_100m_previous_day{n}" for n in range(1, 8)
    ]
    with pytest.raises(SystemExit, match="never re-run"):  # a second run stops first
        h139.fetch_all(tmp_path)
    (tmp_path / "gfs_global.parquet").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="sha256"):
        h139.read_fetched(tmp_path)


def test_the_fetch_refuses_off_the_runner_an_empty_probe_and_a_missing_hour(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    calls: list = []
    monkeypatch.setattr(h139.open_meteo, "fetch_previous_runs", _fake_api(calls))
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    with pytest.raises(SystemExit, match="GitHub-hosted"):
        h139.fetch_all(tmp_path)
    assert calls == []  # no request from the Mac
    for k, v in HOSTED.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
    monkeypatch.delenv("NEML_NWP_OFFLINE", raising=False)
    monkeypatch.setattr(
        h139.open_meteo, "fetch_previous_runs", _fake_api(calls, empty=True)
    )
    with pytest.raises(SystemExit, match="probe"):
        h139.fetch_all(tmp_path)
    assert len(calls) == 2  # the probe only
    hole = ("wp07", pd.Timestamp("2025-06-01 12:00", tz=TZ))
    monkeypatch.setattr(
        h139.open_meteo, "fetch_previous_runs", _fake_api([], drop=hole)
    )
    with pytest.raises(RuntimeError, match="hours per point"):
        h139.fetch_all(tmp_path)
    assert not (tmp_path / "manifest.json").exists()


def _pts(n_hours: int, values: dict[str, list[float]]) -> pd.DataFrame:
    t = pd.date_range("2025-01-01", periods=n_hours, freq="h", tz=TZ)
    return pd.DataFrame({"location_id": "wp01", "timestamp": t, **values})


def test_fidelity_stops_above_one_in_a_thousand_hours_off_by_more_than_005() -> None:
    base = np.full(1000, 10.0)
    cached = _pts(
        1000,
        {"wind_speed_100m_previous_day1": base, "wind_speed_100m_previous_day2": base},
    )
    off = base.copy()
    off[:2] = 10.06  # 2 of 2 000 values: 0.1 %, still inside
    off[2] = 10.04  # inside the tolerance: not off
    fetched = _pts(
        1000,
        {"wind_speed_100m_previous_day1": off, "wind_speed_100m_previous_day2": base},
    )
    got = h139.fidelity(fetched, cached)
    assert got["n"] == 2000 and got["share_off"] == pytest.approx(0.001) and got["ok"]
    off[3] = 9.9
    fetched["wind_speed_100m_previous_day1"] = off
    assert not h139.fidelity(fetched, cached)["ok"]
    fetched["wind_speed_100m_previous_day2"] = np.nan  # NaN hours are not compared
    assert h139.fidelity(fetched, cached)["n"] == 1000


def test_nulls_of_versions_3_to_7_stop_above_3_percent_of_a_point() -> None:
    cols = {f"wind_speed_100m_previous_day{n}": np.ones(1000) for n in range(1, 8)}
    f = _pts(1000, cols)
    f.loc[:29, "wind_speed_100m_previous_day7"] = np.nan  # 3.0 %: inside
    f.loc[:99, "wind_speed_100m_previous_day1"] = np.nan  # v1 is not judged here
    assert h139.null_shares(f)["ok"]
    f.loc[:30, "wind_speed_100m_previous_day3"] = np.nan  # 31 of 1 000: 3.1 %
    assert not h139.null_shares(f)["ok"]


def test_the_week_index_keeps_versions_1_to_7_and_a_missing_point_makes_it_nan() -> (
    None
):
    t = pd.date_range("2025-01-01", periods=2, freq="h", tz=TZ)
    rows = []
    for p in h139.h50.POINTS:
        for i, ts in enumerate(t):
            v = np.nan if (p.id == "wp12" and i == 1) else 10.0  # wp12: region s
            rows.append(
                {
                    "timestamp": ts,
                    "location_id": p.id,
                    **{h139.nwp_column(h139.VAR, n): v + n for n in range(1, 8)},
                }
            )
    idx = h139.h50.regional_index(pd.DataFrame(rows), versions=h139.VERSIONS)
    cols = [h139.nwp_column(h139.VAR, n) for n in range(1, 8)]
    assert set(cols) <= set(idx.columns)
    by = idx.set_index(["location_id", "timestamp"])
    # every point equal: the weighted mean is that value, whatever the weights
    assert by.loc[("idx_n", t[1]), cols].tolist() == pytest.approx(
        [10.0 + n for n in range(1, 8)]
    )
    assert by.loc[("idx_s", t[0]), cols[-1]] == pytest.approx(17.0)
    assert by.loc[("idx_s", t[1]), cols].isna().all()  # no renormalisation


def _raw(days: pd.DatetimeIndex, q50: float, y: float = 100.0) -> pd.DataFrame:
    rows = [
        {"issue_date": d, "hour": h, "y": y, "q0.5": q50, "same_hour_d1": 100.0,
         "target_time": (d + pd.Timedelta(days=2, hours=h)).tz_localize(TZ)}
        for d in days for h in range(24)
    ]  # fmt: skip
    return pd.DataFrame(rows)


class _Clim:
    def predict(self, raw: pd.DataFrame) -> pd.Series:
        return pd.Series(50.0, index=raw.index)


def test_the_daily_arms_are_the_hand_worked_energies_on_wp_rows() -> None:
    days = pd.date_range("2025-01-10", periods=3)
    gen = pd.Series(
        100.0, index=pd.date_range("2025-01-01", "2025-01-13 23:00", freq="h", tz=TZ)
    )
    gen[gen.index.normalize() == pd.Timestamp("2025-01-05", tz=TZ)] = 50.0  # a calm day
    wp = _raw(days, 110.0)
    wp = wp.drop(
        index=wp.index[(wp["issue_date"] == days[2]) & (wp["hour"] == 5)]
    )  # a hole
    w = h139.on_rows(_raw(days, 90.0), wp, "W")
    b0 = h139.on_rows(_raw(days, 95.0), wp, "B0")
    got = h139.daily_arms(wp, w, b0, _Clim(), gen)
    assert list(got.index) == list(days[:2])  # the day with a hole is out of every arm
    row = got.iloc[0]
    assert (row["y"], row["q50"], row["W"], row["B0"]) == (
        2400.0,
        2640.0,
        2160.0,
        2280.0,
    )
    # P7 of issue 01-10: days 01-03..01-09, one of them (01-05) at 1 200 MWh
    assert (row["P1"], row["C"]) == (2400.0, 1200.0)
    assert row["P7"] == pytest.approx((6 * 2400 + 1200) / 7)
    assert got.iloc[1]["P7"] == pytest.approx((6 * 2400 + 1200) / 7)  # 01-04..01-10


def test_on_rows_needs_every_wp_row_and_the_same_y() -> None:
    days = pd.date_range("2025-01-10", periods=2)
    wp = _raw(days, 110.0)
    with pytest.raises(RuntimeError, match="lacks rows"):
        h139.on_rows(_raw(days[:1], 90.0), wp, "W")
    with pytest.raises(RuntimeError, match="y differs"):
        h139.on_rows(_raw(days, 90.0, y=101.0), wp, "W")


def _out(p: float = 1.0, skill: float = 0.1, cover: float = 0.8) -> dict:
    return {
        k: {
            "band_cover": cover,
            "refs": {r: {"p": p, "skill": skill} for r in h139.h125.REFS},
        }
        for k in h139.h125.GATE_LEADS
    }


def test_the_gate_is_holm_over_15_and_the_product_is_contiguous_from_d2() -> None:
    out = _out(p=0.001)  # 15 x 0.001 = 0.015 < 0.05 everywhere
    g = h139.gate(out)
    assert g["product"] == [2, 3, 4, 5, 6] and all(g["band"].values())
    assert out[2]["refs"]["P1"]["p_holm"] == pytest.approx(0.015)
    out = _out(p=0.001)
    out[4]["refs"]["C"]["skill"] = -0.01  # k = 4 fails: the product stops at D+3
    assert h139.gate(out)["product"] == [2, 3]
    out = _out(p=0.001)
    out[2]["refs"]["P7"]["p"] = 0.2  # k = 2 fails: no week at all
    assert h139.gate(out)["product"] == []
    # one small p and 14 at 1: Holm's first step is 15 x p (m = 15, not 1, not 30)
    for p, holds in ((0.003, True), (0.004, False)):
        out = _out(p=1.0)
        out[2]["refs"]["P1"]["p"] = p
        h139.gate(out)
        assert (out[2]["refs"]["P1"]["p_holm"] < 0.05) is holds, p
    g = h139.gate(_out(p=0.001, cover=0.75))
    assert all(g["band"].values())
    assert not any(h139.gate(_out(p=0.001, cover=0.851))["band"].values())


def test_the_stop_section_names_the_rule_and_no_model() -> None:
    text = h139.stop_section({"gfs_global": {"fidelity": {"ok": False}}})
    assert text.startswith("## Resultado") and "antes de qualquer modelo" in text
    assert json.loads(text.split("`")[1])["gfs_global"]["fidelity"]["ok"] is False


def test_wp_must_carry_the_six_index_features_named_by_hand() -> None:
    assert sorted(h139.index_features()) == sorted(
        f"nwp_{pre}wind_speed_100m_idx_{r}" for pre in ("", "ifs_") for r in "ncs"
    )


def test_pack_refuses_a_duplicated_hour(tmp_path) -> None:  # noqa: ANN001
    t = pd.date_range(*h139.WINDOW, freq="h")
    cols = {c: 1.0 for c in h139.COLUMNS}
    f = pd.concat(
        [
            pd.DataFrame({"location_id": p.id, "timestamp": t, **cols})
            for p in h139.h50.POINTS
        ],
        ignore_index=True,
    )
    h139.pack({"gfs_global": f}, tmp_path / "ok", {}, None)  # complete: packs
    dup = pd.concat([f, f.iloc[[5]]], ignore_index=True)  # one hour twice (a year seam)
    with pytest.raises(RuntimeError, match="hours per point"):
        h139.pack({"gfs_global": dup}, tmp_path / "dup", {}, None)


def test_the_result_table_prints_the_band_rule_and_the_relative_errors() -> None:
    out = _out(p=0.001, cover=0.9)
    for c in out.values():
        c.update(n_days=600, mean_mwh=200_000.0, rmse=20_000.0, mae=15_000.0, bias=-2_000.0,
                 hole_share=0.006, **{"from": "2025-01-01", "to": "2026-10-06"})  # fmt: skip
        for r in (*h139.h125.REFS, *h139.DESCRIPTIVE):
            c["refs"].setdefault(r, {"p": 0.5, "skill": 0.01})
            c["refs"][r].update(lo=-0.01, hi=0.03)
    text = h139.render(out, h139.gate(out), {})
    row = next(line for line in text.splitlines() if line.startswith("| 2 |"))
    assert "(10,00 %)" in row and "(7,50 %)" in row and "(-1,00 %)" in row
    assert "0,900 (não)" in row and row.endswith("| vale |")  # band out of [0.75; 0.85]
    assert "Produto pela regra do portão: **D+2..D+6**" in text
