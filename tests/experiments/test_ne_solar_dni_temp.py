"""H127 one-off fetch: only a GitHub-hosted runner fetches; the probe catches empty
columns; the pack and its manifest (docs/results/ne_solar_dni_temp.md)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
import ne_solar_dni_temp as ex  # noqa: E402  (a broken import must fail, not skip)
import ne_solar_points as sp  # noqa: E402

HOSTED = {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted"}
COLS = [f"{v}_previous_day{n}" for v in ex.VARS for n in (1, 2)]


@pytest.mark.parametrize(
    ("env", "ok"),
    [
        (HOSTED, True),
        ({}, False),  # the Mac
        ({**HOSTED, "RUNNER_ENVIRONMENT": "self-hosted"}, False),  # vars.RUNS_ON
        ({**HOSTED, "OPEN_METEO_API_KEY": "x"}, False),  # paid plan, not pre-registered
        ({**HOSTED, "NEML_NWP_OFFLINE": "1"}, False),
    ],
)
def test_only_a_keyless_github_hosted_runner_fetches(env: dict, ok: bool) -> None:
    assert ex.on_github_hosted_runner(env) is ok


def test_fetch_refuses_off_the_runner_before_any_request(monkeypatch) -> None:  # noqa: ANN001
    for k in (*HOSTED, "OPEN_METEO_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("network touched")

    monkeypatch.setattr(ex, "probe", boom)
    monkeypatch.setattr(sp, "fetch", boom)
    with pytest.raises(SystemExit, match="GitHub-hosted"):
        ex.fetch_all()


def test_empty_columns_are_the_missing_and_the_all_null_ones() -> None:
    f = pd.DataFrame({c: [1.0, 2.0] for c in COLS})
    assert ex.empty_columns(f) == []
    f["direct_normal_irradiance_previous_day2"] = np.nan
    f = f.drop(columns="wind_speed_10m_previous_day1")
    assert ex.empty_columns(f) == [
        "direct_normal_irradiance_previous_day2",
        "wind_speed_10m_previous_day1",
    ]
    f["temperature_2m_previous_day1"] = [np.nan, 30.0]  # one value is enough
    assert "temperature_2m_previous_day1" not in ex.empty_columns(f)


def _raw(root, skip: str | None = None) -> None:  # noqa: ANN001
    ts = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
    for m in sp.MODELS:
        for loc in sp.locations():
            if loc.location_id == skip:
                continue
            d = root / m / loc.location_id
            d.mkdir(parents=True)
            f = pd.DataFrame({"location_id": loc.location_id, "timestamp": ts[::-1]})
            for c in COLS:
                f[c] = [1.0, 2.0, 3.0, np.nan]  # one null in four
            f.to_parquet(d / "2025-01.parquet", index=False)


def test_pack_writes_one_file_per_model_and_a_true_manifest(tmp_path) -> None:  # noqa: ANN001
    _raw(tmp_path / "raw")
    out = tmp_path / "out"
    ex.pack(tmp_path / "raw", out, {"calls": 1.0}, "42")
    man = json.loads((out / "manifest.json").read_text())
    assert sorted(man["files"]) == sorted(f"{m}.parquet" for m in sp.MODELS)
    assert man["github_run_id"] == "42" and man["cost"] == {"calls": 1.0}
    for name, meta in man["files"].items():
        raw = (out / name).read_bytes()
        assert meta["sha256"] == hashlib.sha256(raw).hexdigest()
        assert meta["rows"] == 12 * 4
        assert meta["null_share"] == dict.fromkeys(COLS, 0.25)
        f = pd.read_parquet(out / name)
        assert f["timestamp"].is_monotonic_increasing is False  # 12 points stacked
        assert f.groupby("location_id")["timestamp"].is_monotonic_increasing.all()


def test_pack_refuses_a_model_with_a_point_missing(tmp_path) -> None:  # noqa: ANN001
    _raw(tmp_path / "raw", skip="sp07")
    with pytest.raises(RuntimeError, match="sp07"):
        ex.pack(tmp_path / "raw", tmp_path / "out", {}, None)


def test_the_runner_path_end_to_end_with_a_fake_api(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """probe -> 36 pairs -> pack, through the real fetch/sync/parse code; only the
    HTTP answer is fake. 3 probe requests + 36 pairs x one per calendar year."""
    from data.sources import open_meteo

    seen: list[dict] = []

    def fake_get_json(client, params, url):  # noqa: ANN001, ANN202
        assert url == open_meteo.PREVIOUS_RUNS_URL
        seen.append(params)
        hours = pd.date_range(
            params["start_date"], f"{params['end_date']} 23:00", freq="h"
        )
        cols = params["hourly"].split(",")
        assert sorted(cols) == sorted(COLS)
        return {
            "latitude": params["latitude"],
            "longitude": params["longitude"],
            "hourly": {
                "time": hours.strftime("%Y-%m-%dT%H:%M").tolist(),
                **{c: [10.0] * len(hours) for c in cols},
            },
        }

    for k, v in HOSTED.items():
        monkeypatch.setenv(k, v)
    for k in ("OPEN_METEO_API_KEY", "NEML_NWP_OFFLINE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(open_meteo, "_get_json", fake_get_json)
    monkeypatch.chdir(tmp_path)  # the H53 cost file is a relative path
    man = ex.fetch_all(tmp_path / "out")
    years = pd.Timestamp.now(tz="America/Fortaleza").year - sp.FIRST.year + 1
    assert len(seen) == 3 + 36 * years
    assert man["cost"]["requests"] == 36 * years and man["cost"]["sites"] == 36
    assert man["cost"]["pending_after"] == 0
    for meta in man["files"].values():
        assert meta["null_share"] == dict.fromkeys(COLS, 0.0)
        assert meta["first"].startswith("2024-02-29 21:00")  # 03-01 00 UTC in UTC-3
    with pytest.raises(SystemExit, match="already fetched"):
        ex.fetch_all(tmp_path / "out")


def _hosted(monkeypatch) -> None:  # noqa: ANN001
    for k, v in HOSTED.items():
        monkeypatch.setenv(k, v)
    for k in ("OPEN_METEO_API_KEY", "NEML_NWP_OFFLINE"):
        monkeypatch.delenv(k, raising=False)


def test_an_empty_probe_column_stops_before_the_download(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    _hosted(monkeypatch)
    monkeypatch.setattr(ex, "probe", lambda client: {"icon_global": ["x"]})

    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("downloaded after an empty probe")

    monkeypatch.setattr(sp, "fetch", boom)
    with pytest.raises(SystemExit, match="probe"):
        ex.fetch_all(tmp_path / "out")


def test_an_incomplete_fetch_writes_no_manifest(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    _hosted(monkeypatch)
    monkeypatch.setattr(ex, "probe", lambda client: dict.fromkeys(sp.MODELS, []))
    monkeypatch.setattr(sp, "fetch", lambda *a, **k: {"pending_after": 1})
    with pytest.raises(SystemExit, match="incomplete"):
        ex.fetch_all(tmp_path / "out")
    assert not (tmp_path / "out" / "manifest.json").exists()


def _window_step() -> str:
    import yaml

    wf = (
        Path(__file__).resolve().parents[2] / ".github/workflows/fetch-solar-points.yml"
    )
    steps = yaml.safe_load(wf.read_text())["jobs"]["fetch"]["steps"]
    return next(s["run"] for s in steps if s.get("name", "").startswith("Refuse"))




# --------------------------------------------------------------------------- #
# Offline evaluation
# --------------------------------------------------------------------------- #


def test_faiman_cell_temperature_by_hand() -> None:
    """30 degC, 800 W/m2, 18 km/h = 5 m/s: 30 + 800 / (25 + 6.84 * 5) = 43.5135."""
    ts = pd.Timestamp("2025-01-01 12:00", tz="America/Fortaleza")
    new = pd.DataFrame({"location_id": ["sp01"], "timestamp": [ts]})
    ghi = new.copy()
    for n in (1, 2):
        new[f"direct_normal_irradiance_previous_day{n}"] = 700.0
        new[f"temperature_2m_previous_day{n}"] = 30.0
        new[f"wind_speed_10m_previous_day{n}"] = 18.0
        ghi[f"shortwave_radiation_previous_day{n}"] = 800.0 if n == 1 else np.nan
    out = ex.point_features(new, ghi)
    assert out["tcell_previous_day1"].iloc[0] == pytest.approx(43.5135, abs=1e-4)
    assert np.isnan(out["tcell_previous_day2"].iloc[0])  # no GHI, nothing filled
    assert out["direct_normal_irradiance_previous_day1"].iloc[0] == 700.0


def _points_frame(var: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=5, freq="h", tz="America/Fortaleza")
    f = pd.DataFrame(
        [(p.id, t) for p in sp.POINTS for t in ts], columns=["location_id", "timestamp"]
    )
    for n in (1, 2):
        f[f"{var}_previous_day{n}"] = rng.uniform(0, 1000, len(f))
    return f


def test_regional_is_the_h53_index_for_the_h53_variables() -> None:
    """Oracle: ``ne_solar_points.regional_index``, the function H53 evaluated."""
    f = _points_frame("shortwave_radiation").merge(
        _points_frame("cloud_cover", 1), on=["location_id", "timestamp"]
    )
    ours = ex.regional(f, sp.VARS)
    ref = sp.regional_index(f)
    pd.testing.assert_frame_equal(ours, ref[ours.columns])


def test_one_missing_point_makes_its_region_nan() -> None:
    f = _points_frame("tcell")
    f.loc[f["location_id"].eq("sp09"), "tcell_previous_day1"] = np.nan  # region s
    out = ex.regional(f, ["tcell"]).set_index("location_id")
    assert out.loc["sidx_s", "tcell_previous_day1"].isna().all()
    assert out.loc["sidx_n", "tcell_previous_day1"].notna().all()
    assert out.loc["sidx_s", "tcell_previous_day2"].notna().all()


def test_a_point_missing_altogether_makes_its_region_nan() -> None:
    f = _points_frame("tcell")
    out = ex.regional(f[f["location_id"].ne("sp09")], ["tcell"])
    out = out.set_index("location_id")
    assert out.loc["sidx_s"].drop(columns="timestamp").isna().all().all()
    assert out.loc["sidx_c", "tcell_previous_day1"].notna().all()


def test_the_placebo_rotates_n_from_s_c_from_n_s_from_c() -> None:
    cols = ex.new_features()
    assert len(cols) == 27
    window = pd.DataFrame({c: [float(i)] for i, c in enumerate(cols)})
    out = ex.rotated(window)
    for m in sp.MODELS:
        for dst, src in (("n", "s"), ("c", "n"), ("s", "c")):
            d = sp.nwp_feature_names(sp.index_site(dst), m, ex.LOOKUPS)
            s = sp.nwp_feature_names(sp.index_site(src), m, ex.LOOKUPS)
            for a, b in zip(d, s, strict=True):
                assert out[f"{a}_rot"].iloc[0] == window[b].iloc[0]


def test_read_fetched_refuses_a_file_that_differs_from_the_manifest(tmp_path) -> None:  # noqa: ANN001
    _raw(tmp_path / "raw")
    out = tmp_path / "out"
    ex.pack(tmp_path / "raw", out, {}, None)
    assert set(ex.read_fetched(out)) == set(sp.MODELS)
    f = pd.read_parquet(out / "icon_global.parquet")
    f.iloc[0, 2] = -1.0
    f.to_parquet(out / "icon_global.parquet", index=False)
    with pytest.raises(RuntimeError, match="icon_global"):
        ex.read_fetched(out)


def test_evaluate_refuses_without_the_offline_flag(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.delenv("NEML_NWP_OFFLINE", raising=False)
    with pytest.raises(SystemExit, match="offline"):
        ex.evaluate(None)


def _res(**over) -> dict:  # noqa: ANN003
    same = {"same_keys": True, "max_abs": 0.0}
    res = {
        "vs_P": {"D": {"gain": 0.01, "crps_ci": [0.005, 0.03]}},
        "D_vs_Dp": {"crps_ci": [0.001, 0.02]},
        "arms": {"D": {"cover": 0.80}},
        "integrity": {"P_vs_h53_cache": same, "D_twice": dict(same)},
        "crps_by_year": {"D_vs_P": {"2026": [0.002, -0.01, 0.02]}},
    }
    for path, v in over.items():
        node = res
        *head, last = path.split("__")
        for k in head:
            node = node[k]
        node[last] = v
    return res


@pytest.mark.parametrize(
    ("over", "label", "failed"),
    [
        ({}, "candidata a sombra", None),
        ({"crps_by_year__D_vs_P__2026": [0.0, -0.1, 0.1]}, "candidata a sombra", None),
        ({"vs_P__D__crps_ci": [-0.001, 0.03]}, "inconclusiva", "1_crps_D_vs_P_ci_gt_0"),
        ({"vs_P__D__crps_ci": [-0.03, -0.001]}, "rejeitada", "1_crps_D_vs_P_ci_gt_0"),
        ({"D_vs_Dp__crps_ci": [0.0, 0.02]}, "inconclusiva", "2_crps_D_vs_Dp_ci_gt_0"),
        ({"vs_P__D__gain": -1e-6}, "inconclusiva", "3_rmse_D_vs_P_ge_0"),
        ({"arms__D__cover": 0.775}, "inconclusiva", "4_cover_D_in_band"),
        ({"arms__D__cover": 0.825}, "inconclusiva", "4_cover_D_in_band"),
        ({"integrity__D_twice__max_abs": 1e-12}, "inconclusiva", "5_integrity"),
        ({"integrity__P_vs_h53_cache__same_keys": False}, "inconclusiva",
         "5_integrity"),
        ({"crps_by_year__D_vs_P__2026": [-1e-6, -0.1, 0.1]}, "inconclusiva",
         "6_crps_2026_ge_0"),
    ],
)  # fmt: skip
def test_gate_g127_is_applied_mechanically(over: dict, label: str, failed) -> None:  # noqa: ANN001
    dec = ex.gate(_res(**over))
    assert dec["label"] == label
    assert [k for k, v in dec["checks"].items() if not v] == (
        [failed] if failed else []
    )
