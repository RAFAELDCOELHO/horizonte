"""scripts/experiments/ne_nwp_points.py: points, regional indices, cache, verdict."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_nwp_points as ex  # noqa: E402

from data.locations import NE_LOCATIONS  # noqa: E402
from data.operational import NWP_FEATURE_PREFIX  # noqa: E402


def _cache_frame(
    values: dict[str, tuple[float, float]], hours: int = 3
) -> pd.DataFrame:
    """Previous-runs frame, ``{point id: (day1, day2)}`` constant over ``hours``."""
    ts = pd.date_range("2026-01-01", periods=hours, freq="1h", tz="America/Fortaleza")
    parts = [
        pd.DataFrame(
            {
                "timestamp": ts,
                "location_id": pid,
                "wind_speed_100m_previous_day1": d1,
                "wind_speed_100m_previous_day2": d2,
            }
        )
        for pid, (d1, d2) in values.items()
    ]
    return pd.concat(parts, ignore_index=True)


def test_pinned_points_are_the_registered_ones():
    assert len(ex.POINTS) == ex.N_POINTS == 18
    assert [p.id for p in ex.POINTS] == [f"wp{i:02d}" for i in range(1, 19)]
    assert abs(sum(p.mw for p in ex.POINTS) - 19103.7) < 1e-6
    regions = {r: [p for p in ex.POINTS if p.region == r] for r in ex.REGIONS}
    assert [len(v) for v in regions.values()] == [7, 4, 7]
    for p in ex.POINTS:  # the region is the latitude rule, the location is in the box
        assert ex.region_of(p.lat) == p.region
        assert p.location.location_id == p.id
    assert {p.id for p in ex.POINTS}.isdisjoint(
        {loc.location_id for loc in NE_LOCATIONS}
    )


def test_regional_index_is_the_capacity_weighted_mean_per_version():
    values = {p.id: (float(i), 10.0 + i) for i, p in enumerate(ex.POINTS)}
    idx = ex.regional_index(_cache_frame(values))
    assert set(idx["location_id"]) == {"idx_n", "idx_c", "idx_s"}
    for region in ex.REGIONS:
        pts = [(i, p) for i, p in enumerate(ex.POINTS) if p.region == region]
        w = np.array([p.mw for _, p in pts])
        want1 = np.average([float(i) for i, _ in pts], weights=w)
        want2 = np.average([10.0 + i for i, _ in pts], weights=w)
        got = idx[idx["location_id"] == f"idx_{region}"]
        assert np.allclose(got["wind_speed_100m_previous_day1"], want1)
        assert np.allclose(got["wind_speed_100m_previous_day2"], want2)


def test_a_hole_in_one_point_makes_the_region_nan_and_nothing_else():
    values = {p.id: (5.0, 6.0) for p in ex.POINTS}
    frame = _cache_frame(values)
    hole = (frame["location_id"] == "wp08") & (frame.index % 3 == 1)  # region c, hour 1
    frame.loc[hole, "wind_speed_100m_previous_day1"] = np.nan
    idx = ex.regional_index(frame)
    c = idx[idx["location_id"] == "idx_c"].reset_index(drop=True)
    assert c["wind_speed_100m_previous_day1"].isna().tolist() == [False, True, False]
    assert (
        c["wind_speed_100m_previous_day2"].notna().all()
    )  # the other version is whole
    for region in ("n", "s"):  # not filled, not spread to the other regions
        assert idx[idx["location_id"] == f"idx_{region}"].notna().all().all()


def test_a_missing_point_is_a_nan_region_not_a_renormalised_mean():
    values = {p.id: (5.0, 5.0) for p in ex.POINTS if p.id != "wp01"}
    idx = ex.regional_index(_cache_frame(values))
    n = idx[idx["location_id"] == "idx_n"]
    assert n["wind_speed_100m_previous_day1"].isna().all()


def test_index_features_are_nine_and_prefixed_per_model():
    feats = ex.index_features()
    assert len(feats) == len(set(feats)) == 9
    assert all(f.startswith(NWP_FEATURE_PREFIX) for f in feats)
    assert "nwp_wind_speed_100m_idx_n" in feats  # GFS has no tag
    assert "nwp_ifs_wind_speed_100m_idx_c" in feats
    assert "nwp_icon_wind_speed_100m_idx_s" in feats


def test_write_index_uses_the_nwp_cache_layout(tmp_path):
    values = {p.id: (5.0, 6.0) for p in ex.POINTS}
    idx = ex.regional_index(_cache_frame(values))
    assert ex.write_index(tmp_path, "gfs_global", idx) == 3
    for region in ex.REGIONS:
        assert (tmp_path / "gfs_global" / f"idx_{region}" / "2026-01.parquet").exists()
    assert ex.write_index(tmp_path, "gfs_global", idx, {"2030-01"}) == 0
    # the committed cache reads back through nwp_cache with the index locations
    import nwp_cache

    back = nwp_cache.read(tmp_path, "gfs_global", ex.index_locations())
    assert len(back) == len(idx)


def test_select_points_applies_the_rule_to_a_siga_table():
    def row(name, uf, kw, lat, lon, entry, tipo="EOL", fase="Operação"):
        return {
            "NomEmpreendimento": name,
            "SigTipoGeracao": tipo,
            "DscFaseUsina": fase,
            "SigUFPrincipal": uf,
            "MdaPotenciaFiscalizadaKw": str(kw).replace(".", ","),
            "NumCoordNEmpreendimento": str(lat).replace(".", ","),
            "NumCoordEEmpreendimento": str(lon).replace(".", ","),
            "DatEntradaOperacao": entry,
            "DscMuninicpios": f"{name} - {uf}",
        }

    siga = pd.DataFrame(
        [
            row("a", "RN", 100000, -5.10, -36.10, "2015-01-01"),
            row("a2", "RN", 100000, -5.20, -36.00, "2020-01-01"),  # same 0.5 cell
            row("b", "BA", 50000, -11.0, -42.6, "2018-01-01"),
            row("late", "BA", 900000, -11.0, -42.6, "2025-01-01"),  # after the cut-off
            row("sun", "BA", 900000, -11.0, -41.0, "2015-01-01", tipo="UFV"),
            row("build", "BA", 900000, -12.0, -41.0, "2015-01-01", fase="Construção"),
            row("south", "RS", 900000, -30.0, -53.0, "2015-01-01"),
            row("zero", "CE", 0, -3.5, -39.5, "2015-01-01"),
        ]
    )
    got = ex.select_points(siga)
    assert [(p.region, p.uf) for p in got] == [("n", "RN"), ("s", "BA")]
    assert got[0].mw == 200.0 and got[1].mw == 50.0  # in MW, parks of the cell summed
    assert (got[0].lat, got[0].lon) == (-5.15, -36.05)  # weighted centroid, 2 decimals
    assert [p.id for p in got] == ["wp01", "wp02"]


def _result(gain, lo, hi, crps_gain, plc_gain, plc_lo, plc_hi, p):
    return {
        "vs_P": {
            "A": {
                "gain": gain,
                "ci": [lo, hi],
                "crps_gain": crps_gain,
                "p_one_sided": p,
            },
            "placebo": {"gain": plc_gain, "ci": [plc_lo, plc_hi]},
        }
    }


def test_verdict_passes_only_when_all_four_criteria_hold():
    ok = ex.verdict(_result(0.02, 0.005, 0.035, 0.01, 0.001, -0.004, 0.006, 0.001))
    assert ok["verdict"] == "candidato a sombra prospectiva"
    assert all(ok["checks"].values())
    cases = {
        "gain_ge_1_5pct": _result(0.012, 0.002, 0.03, 0.01, 0.0, -0.004, 0.004, 0.001),
        "ci_excludes_0_and_p_holm": _result(
            0.02, -0.001, 0.04, 0.01, 0.0, -0.004, 0.004, 0.2
        ),
        "placebo_approx_0": _result(
            0.02, 0.005, 0.035, 0.01, 0.007, 0.002, 0.012, 0.001
        ),
        "crps_full_not_worse": _result(
            0.02, 0.005, 0.035, -0.001, 0.0, -0.004, 0.004, 0.001
        ),
    }
    for failed, res in cases.items():
        out = ex.verdict(res)
        assert out["checks"][failed] is False, failed
        assert out["verdict"] != "candidato a sombra prospectiva", failed


def test_verdict_rejects_when_the_interval_excludes_the_threshold():
    out = ex.verdict(_result(0.004, -0.002, 0.010, 0.0, 0.0, -0.004, 0.004, 0.3))
    assert out["verdict"] == "rejeitado"  # upper limit 1.0 % < 1.5 %
    out = ex.verdict(_result(0.010, -0.004, 0.024, 0.0, 0.0, -0.004, 0.004, 0.2))
    assert out["verdict"] == "inconclusivo"  # 1.5 % still inside the interval


def test_the_older_fallback_run_is_kept_when_the_live_fetch_has_it():
    """Live snapshot (2026-10-18): GFS 100 m wind had a hole in version 2 at 09-14 h
    at the points while version 3 was whole. The production rule (``_add_nwp``) then
    takes version 3 of the same hour, so the index must carry that column too;
    a training cache without it keeps the old shape."""
    values = {p.id: (5.0, 6.0) for p in ex.POINTS}
    frame = _cache_frame(values)
    assert "wind_speed_100m_previous_day3" not in ex.regional_index(frame)
    frame["wind_speed_100m_previous_day3"] = 7.0
    frame.loc[frame.index % 3 == 1, "wind_speed_100m_previous_day2"] = np.nan
    idx = ex.regional_index(frame)
    for region in ex.REGIONS:
        got = idx[idx["location_id"] == f"idx_{region}"].reset_index(drop=True)
        assert got["wind_speed_100m_previous_day2"].isna().tolist() == [
            False, True, False,
        ]  # fmt: skip
        assert np.allclose(got["wind_speed_100m_previous_day3"], 7.0)
