"""Derived NWP features (candidate groups of docs/results/advanced_d1.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data import nwp_derived as nd
from data.operational import nwp_feature_names

SITE = "plant"
MODELS = ("gfs_global", "ecmwf_ifs025", "icon_global")


def _frame(**raw: float) -> pd.DataFrame:
    """One row; ``raw`` = {variable: value} written to every model's column."""
    frame = pd.DataFrame(index=[0])
    for model in MODELS:
        for variable, value in raw.items():
            frame[nd.col(model, variable, SITE)] = value
    return frame


def test_air_density_matches_the_standard_atmosphere() -> None:
    dry = nd.air_density(pd.Series([15.0]), pd.Series([1013.25]), pd.Series([0.0]))
    assert dry.iloc[0] == pytest.approx(1.225, abs=0.002)
    humid = nd.air_density(pd.Series([15.0]), pd.Series([1013.25]), pd.Series([100.0]))
    assert humid.iloc[0] < dry.iloc[0]  # water vapour is lighter than dry air
    plateau = nd.air_density(pd.Series([24.0]), pd.Series([920.0]), pd.Series([60.0]))
    assert 1.05 < plateau.iloc[0] < 1.12


def test_direction_group_is_a_unit_circle() -> None:
    frame = _frame(wind_direction_100m=90.0)
    cols = nd.add_group(frame, "dir", SITE, MODELS)
    assert len(cols) == 6
    sin, cos = (
        frame[nd.dname("gfs_global", "wd100sin", SITE)][0],
        frame[nd.dname("gfs_global", "wd100cos", SITE)][0],
    )
    assert (sin, round(cos, 12)) == (1.0, 0.0)


def test_shear_is_the_power_law_exponent_and_floors_calm_wind() -> None:
    frame = _frame(wind_speed_100m=20.0, wind_speed_10m=10.0)
    (name, *_) = nd.add_group(frame, "shear", SITE, MODELS)
    assert frame[name][0] == pytest.approx(np.log10(2.0))
    calm = _frame(wind_speed_100m=0.0, wind_speed_10m=0.0)
    nd.add_group(calm, "shear", SITE, MODELS)
    assert np.isfinite(calm[name]).all()


def test_power_proxy_saturates_at_the_cap_and_scales_with_density() -> None:
    fast = _frame(
        wind_speed_100m=80.0, temperature_2m=15.0, surface_pressure=1013.25,
        relative_humidity_2m=0.0,
    )  # fmt: skip
    cols = nd.add_group(fast, "pw", SITE, MODELS)
    assert fast[cols[0]][0] == pytest.approx(1.0, abs=0.01)  # 22 m/s > 12 m/s cap
    thin = fast.copy()
    for model in MODELS:
        thin[nd.col(model, nd.PRESSURE, SITE)] = 800.0
    nd.add_group(thin, "pw", SITE, MODELS)
    assert thin[cols[0]][0] < fast[cols[0]][0]


def test_disagreement_group_summarises_the_models() -> None:
    frame = pd.DataFrame(
        {
            nd.col(m, nd.WIND, SITE): [v]
            for m, v in zip(MODELS, (10.0, 20.0, 30.0), strict=True)
        }
    )
    nd.add_group(frame, "dis", SITE, MODELS)
    assert frame[nd.dname(None, "ws_mean", SITE)][0] == 20.0
    assert frame[nd.dname(None, "ws_min", SITE)][0] == 10.0
    assert frame[nd.dname(None, "ws_max", SITE)][0] == 30.0
    assert frame[nd.dname(None, "ws_std", SITE)][0] == pytest.approx(8.164966)


def test_neighbour_aggregates_use_the_centre_and_the_eight_cells() -> None:
    frame = pd.DataFrame(index=[0])
    for model in MODELS:
        frame[nd.col(model, nd.WIND, SITE)] = 10.0
        for tag in nd.NEIGHBOUR_TAGS:
            east = 30.0 if tag in ("ne", "e", "se") else 10.0
            frame[nd.col(model, nd.WIND, nd.neighbour_site(SITE, tag))] = east
    cols = nd.add_group(frame, "nb_agg", SITE, MODELS)
    assert len(cols) == 18
    gfs = "gfs_global"
    assert frame[nd.dname(gfs, "nb_max", SITE)][0] == 30.0
    assert frame[nd.dname(gfs, "nb_ew", SITE)][0] == 60.0  # east cells - west cells
    assert frame[nd.dname(gfs, "nb_ns", SITE)][0] == 0.0  # ne and se cancel
    assert len(nd.add_group(frame, "nb_raw", SITE, MODELS)) == 24


def test_neighbour_coordinates_step_a_quarter_degree() -> None:
    assert nd.neighbour_coords(-3.9, -41.0, "ne") == (-3.65, -40.75)
    assert nd.neighbour_coords(-3.9, -41.0, "sw") == (-4.15, -41.25)


def test_lag_and_d1_groups_name_columns_the_builder_writes() -> None:
    frame = pd.DataFrame(index=[0])
    for model in MODELS:
        for shift in (-24, -3, -2, -1, 0, 1, 2, 3):
            frame[nd.col(model, nd.WIND, SITE, nd._shift_name(shift))] = float(shift)
    assert len(nd.add_group(frame, "lag3", SITE, MODELS)) == 18
    assert len(nd.add_group(frame, "d1ws", SITE, MODELS)) == 3
    cols = nd.add_group(frame, "trend", SITE, MODELS)
    assert frame[nd.dname("gfs_global", "slope1", SITE)][0] == 1.0
    assert frame[nd.dname("gfs_global", "curv1", SITE)][0] == 0.0
    assert len(cols) == 15
    assert nd.col("gfs_global", nd.WIND, SITE, "_m24") in nwp_feature_names(
        SITE, "gfs_global", [("wind_speed_100m", "_m24", -24)]
    )
