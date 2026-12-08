"""scripts/experiments/ne_solar_points.py: points, regional GHI/cloud indices, fetch
plan, extra columns, verdict with the Holm family of H53 + H54."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ne_solar_points as ex  # noqa: E402

from data.locations import NE_LOCATIONS  # noqa: E402
from data.operational import NWP_FEATURE_PREFIX  # noqa: E402

GHI1, GHI2 = "shortwave_radiation_previous_day1", "shortwave_radiation_previous_day2"
CLD1, CLD2 = "cloud_cover_previous_day1", "cloud_cover_previous_day2"


def _cache_frame(values: dict[str, tuple[float, float, float, float]], hours: int = 3):
    """Previous-runs frame, ``{point id: (ghi d1, ghi d2, cloud d1, cloud d2)}``."""
    ts = pd.date_range("2026-01-01", periods=hours, freq="1h", tz="America/Fortaleza")
    parts = [
        pd.DataFrame(
            {
                "timestamp": ts,
                "location_id": pid,
                GHI1: v[0],
                GHI2: v[1],
                CLD1: v[2],
                CLD2: v[3],
            }
        )
        for pid, v in values.items()
    ]
    return pd.concat(parts, ignore_index=True)


def test_pinned_points_are_the_registered_ones():
    assert len(ex.POINTS) == ex.N_POINTS == 12
    assert [p.id for p in ex.POINTS] == [f"sp{i:02d}" for i in range(1, 13)]
    assert abs(sum(p.mw for p in ex.POINTS) - 4661.4) < 1e-6
    regions = {r: [p for p in ex.POINTS if p.region == r] for r in ex.REGIONS}
    assert [len(v) for v in regions.values()] == [5, 3, 4]
    for p in ex.POINTS:  # the region is the latitude rule, the location is in the box
        assert ex.region_of(p.lat) == p.region
        assert p.location.location_id == p.id
    assert {p.id for p in ex.POINTS}.isdisjoint(
        {loc.location_id for loc in NE_LOCATIONS}
    )


def test_regional_index_is_the_capacity_weighted_mean_per_variable_and_version():
    values = {
        p.id: (float(i), 100.0 + i, 2.0 * i, 50.0 + i) for i, p in enumerate(ex.POINTS)
    }
    idx = ex.regional_index(_cache_frame(values))
    assert set(idx["location_id"]) == {"sidx_n", "sidx_c", "sidx_s"}
    want_cols = {GHI1, GHI2, CLD1, CLD2}
    assert want_cols <= set(idx.columns)
    for region in ex.REGIONS:
        pts = [(i, p) for i, p in enumerate(ex.POINTS) if p.region == region]
        w = np.array([p.mw for _, p in pts])
        got = idx[idx["location_id"] == f"sidx_{region}"]
        for col, fn in (
            (GHI1, lambda i: float(i)),
            (GHI2, lambda i: 100.0 + i),
            (CLD1, lambda i: 2.0 * i),
            (CLD2, lambda i: 50.0 + i),
        ):
            want = np.average([fn(i) for i, _ in pts], weights=w)
            assert np.allclose(got[col], want), (region, col)


def test_a_hole_in_one_point_makes_the_region_nan_and_nothing_else():
    values = {p.id: (5.0, 6.0, 7.0, 8.0) for p in ex.POINTS}
    frame = _cache_frame(values)
    hole = (frame["location_id"] == "sp06") & (frame.index % 3 == 1)  # region c, hour 1
    frame.loc[hole, GHI1] = np.nan
    idx = ex.regional_index(frame)
    c = idx[idx["location_id"] == "sidx_c"].reset_index(drop=True)
    assert c[GHI1].isna().tolist() == [False, True, False]
    assert c[[GHI2, CLD1, CLD2]].notna().all().all()  # the other columns are whole
    for region in ("n", "s"):  # not filled, not spread to the other regions
        assert idx[idx["location_id"] == f"sidx_{region}"].notna().all().all()


def test_a_missing_point_is_a_nan_region_not_a_renormalised_mean():
    values = {p.id: (5.0, 5.0, 5.0, 5.0) for p in ex.POINTS if p.id != "sp09"}
    idx = ex.regional_index(_cache_frame(values))
    s = idx[idx["location_id"] == "sidx_s"]  # sp09 (Juazeiro) is region s
    assert s[GHI1].isna().all()


def test_the_older_fallback_run_is_kept_when_the_live_fetch_has_it():
    """Production (``_add_nwp``) takes the one-day-older run where the scheduled one has
    a hole, so the index must carry ``_previous_day3`` of GHI and cloud when the frame
    has it; a training cache without it keeps the old shape."""
    values = {p.id: (5.0, 6.0, 7.0, 8.0) for p in ex.POINTS}
    frame = _cache_frame(values)
    assert not [c for c in ex.regional_index(frame) if c.endswith("day3")]
    frame["shortwave_radiation_previous_day3"] = 9.0
    frame["cloud_cover_previous_day3"] = 11.0
    frame.loc[frame.index % 3 == 1, [GHI2, CLD2]] = np.nan
    idx = ex.regional_index(frame)
    for region in ex.REGIONS:
        got = idx[idx["location_id"] == f"sidx_{region}"].reset_index(drop=True)
        assert got[GHI2].isna().tolist() == [False, True, False]
        assert got[CLD2].isna().tolist() == [False, True, False]
        assert np.allclose(got["shortwave_radiation_previous_day3"], 9.0)
        assert np.allclose(got["cloud_cover_previous_day3"], 11.0)


def test_index_features_are_27_and_prefixed_per_model():
    feats = ex.index_features()
    assert (
        len(feats) == len(set(feats)) == 27
    )  # 3 regions x 3 NWPs x (ghi, next, cloud)
    assert all(f.startswith(NWP_FEATURE_PREFIX) for f in feats)
    assert "nwp_shortwave_radiation_sidx_n" in feats  # GFS has no tag
    assert "nwp_shortwave_radiation_next_sidx_c" in feats
    assert "nwp_ifs_cloud_cover_sidx_s" in feats
    assert "nwp_icon_shortwave_radiation_next_sidx_n" in feats


def test_h54_features_are_18_precip_and_dew_at_the_current_sites():
    feats = ex.extra_features()
    assert len(feats) == len(set(feats)) == 18  # 3 NWPs x 3 sites x 2 variables
    assert "nwp_precipitation_juazeiro" in feats
    assert "nwp_ifs_dew_point_2m_petrolina" in feats
    assert "nwp_icon_precipitation_caetite" in feats


def test_extra_variables_have_physical_ranges_for_the_validator():
    from data.sources.open_meteo import VARIABLE_RANGES

    for v in ex.EXTRA_VARIABLES:
        assert v in VARIABLE_RANGES


def test_select_points_applies_the_rule_to_a_siga_table():
    def row(name, uf, kw, lat, lon, entry, tipo="UFV", fase="Operação"):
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
            row("wind", "BA", 900000, -11.0, -41.0, "2015-01-01", tipo="EOL"),
            row("build", "BA", 900000, -12.0, -41.0, "2015-01-01", fase="Construção"),
            row("south", "RS", 900000, -30.0, -53.0, "2015-01-01"),
            row(
                "west", "PI", 900000, -10.0, -45.3, "2015-01-01"
            ),  # lon outside NE_BBOX
            row("zero", "CE", 0, -3.5, -39.5, "2015-01-01"),
            row(
                "sentinel", "CE", 10000, -3.6, -39.6, "1900-01-03"
            ),  # counts from start
        ]
    )
    got = ex.select_points(siga)
    assert [(p.region, p.uf) for p in got] == [("n", "RN"), ("n", "CE"), ("s", "BA")]
    assert [p.mw for p in got] == [200.0, 10.0, 50.0]  # MW, parks of the cell summed
    assert (got[0].lat, got[0].lon) == (-5.15, -36.05)  # weighted centroid, 2 decimals
    assert [p.id for p in got] == ["sp01", "sp02", "sp03"]


def test_pending_sites_skips_the_complete_ones(tmp_path):
    today = pd.Timestamp("2026-10-18").date()
    done = tmp_path / "gfs_global" / "sp01"
    done.mkdir(parents=True)
    (done / "2026-10.parquet").touch()  # the last month exists: the site is complete
    part = tmp_path / "gfs_global" / "sp02"
    part.mkdir(parents=True)
    (part / "2024-03.parquet").touch()  # interrupted: not complete
    locs = [p.location for p in ex.POINTS[:3]]
    todo = ex.pending_sites(tmp_path, ("gfs_global", "icon_global"), locs, today=today)
    assert ("gfs_global", "sp01") not in [(m, loc.location_id) for m, loc in todo]
    ids = [(m, loc.location_id) for m, loc in todo]
    assert ids == [
        ("gfs_global", "sp02"),
        ("gfs_global", "sp03"),
        ("icon_global", "sp01"),
        ("icon_global", "sp02"),
        ("icon_global", "sp03"),
    ]


def test_estimated_calls_follow_the_published_weight():
    # 2024-03-01..2026-10-20: per year chunk, max(1, columns/10) * max(1, days/14)
    calls = ex.estimated_calls(pd.Timestamp("2026-10-18").date(), n_variables=2)
    days = [306, 365, 293]  # 2024-03-01..12-31, 2025, 2026-01-01..10-20
    assert calls == pytest.approx(sum(max(1, d / 14) for d in days))
    assert 68 < calls < 70


def test_daytime_keeps_only_clearsky_hours():
    a = pd.DataFrame({"clearsky_ghi": [0.0, 5.0, 300.0], "y": [0.0, 1.0, 2.0]})
    out = ex.daytime({"P": a})
    assert out["P"]["y"].tolist() == [1.0, 2.0]


def _res(gain, lo, hi, crps_gain, plc_gain, plc_lo, plc_hi, p, cover=0.80, y25=0.01):
    return {
        "arms": {"A": {"cover": cover}},
        "vs_P": {
            "A": {
                "gain": gain,
                "ci": [lo, hi],
                "crps_gain": crps_gain,
                "p_one_sided": p,
                "halves": {"2025": [y25, -0.01, 0.03], "2026": [0.02, 0.0, 0.04]},
            },
            "placebo": {"gain": plc_gain, "ci": [plc_lo, plc_hi]},
        },
    }


OK = (0.02, 0.005, 0.035, 0.01, 0.001, -0.004, 0.006, 0.001)


def test_verdict_passes_only_when_all_six_criteria_hold():
    ok = ex.verdict(_res(*OK))
    assert ok["verdict"] == "candidato a sombra prospectiva"
    assert all(ok["checks"].values()) and len(ok["checks"]) == 6
    cases = {
        "gain_ge_1_5pct": _res(0.012, 0.002, 0.03, 0.01, 0.0, -0.004, 0.004, 0.001),
        "ci_excludes_0_and_p_holm": _res(
            0.02, -0.001, 0.04, 0.01, 0.0, -0.004, 0.004, 0.2
        ),
        "placebo_approx_0": _res(0.02, 0.005, 0.035, 0.01, 0.007, 0.002, 0.012, 0.001),
        "crps_full_not_worse": _res(
            0.02, 0.005, 0.035, -0.001, 0.0, -0.004, 0.004, 0.001
        ),
        "coverage_in_band": _res(*OK, cover=0.76),
        "both_years_positive": _res(*OK, y25=-0.002),
    }
    for failed, res in cases.items():
        out = ex.verdict(res)
        assert out["checks"][failed] is False, failed
        assert out["verdict"] != "candidato a sombra prospectiva", failed


def test_coverage_band_edges():
    assert ex.verdict(_res(*OK, cover=0.77))["checks"]["coverage_in_band"]
    assert ex.verdict(_res(*OK, cover=0.83))["checks"]["coverage_in_band"]
    assert not ex.verdict(_res(*OK, cover=0.834))["checks"]["coverage_in_band"]


def test_holm_family_of_two_doubles_the_smaller_p_and_a_missing_cell_is_one():
    # alone (the other hypothesis has no result yet: p = 1): adjusted = 2 * p
    out = ex.verdict(_res(*OK[:-1], 0.02), p_other=1.0)
    assert out["p_holm"] == pytest.approx(0.04)
    assert not out["checks"]["ci_excludes_0_and_p_holm"]  # 0.04 > 0.025
    out = ex.verdict(_res(*OK[:-1], 0.01), p_other=0.3)
    assert out["p_holm"] == pytest.approx(0.02)
    assert out["checks"]["ci_excludes_0_and_p_holm"]
    # the other has the smaller p: step-down takes the max with its adjusted value
    out = ex.verdict(_res(*OK[:-1], 0.011), p_other=0.0105)
    assert out["p_holm"] == pytest.approx(0.021)


def test_verdict_rejects_when_the_interval_excludes_the_threshold():
    out = ex.verdict(_res(0.004, -0.002, 0.010, 0.0, 0.0, -0.004, 0.004, 0.3))
    assert out["verdict"] == "rejeitado"  # upper limit 1.0 % < 1.5 %
    out = ex.verdict(_res(0.010, -0.004, 0.024, 0.0, 0.0, -0.004, 0.004, 0.2))
    assert out["verdict"] == "inconclusivo"  # 1.5 % still inside the interval
