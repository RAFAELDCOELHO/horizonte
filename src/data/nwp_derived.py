"""Physical / temporal / spatial features derived from the NWP columns of a D+1 frame.

Every function is pointwise on columns that already passed the point-in-time gate
(``data.operational.build_d1_frame``), so a derived column inherits the provenance of
its inputs; none of them reads any other row. Candidate groups of
``docs/results/advanced_d1.md``; the same function builds the training frame, the
backtest and the daily issue (no train/serve skew by construction).

Units: Open-Meteo wind in km/h, temperature in degC, pressure in hPa, humidity in %.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from data.operational import NWP_FEATURE_PREFIX, nwp_feature_names
from data.sources.open_meteo import NWP_MODEL, NWP_MODELS

WIND = "wind_speed_100m"
WIND10 = "wind_speed_10m"
DIR100 = "wind_direction_100m"
DIR10 = "wind_direction_10m"
PRESSURE = "surface_pressure"
HUMIDITY = "relative_humidity_2m"
TEMP = "temperature_2m"
RATED_MS = 12.0  # cap of the cube-law power proxy, fixed a priori (typical rated speed)
RHO_REF = 1.225  # kg/m3
NEIGHBOUR_STEP = 0.25  # degrees; the Open-Meteo NWP grids are 0.1-0.25 deg
NEIGHBOUR_TAGS: dict[str, tuple[float, float]] = {  # tag -> (dlat, dlon) in steps
    "nw": (1, -1),
    "n": (1, 0),
    "ne": (1, 1),
    "w": (0, -1),
    "e": (0, 1),
    "sw": (-1, -1),
    "s": (-1, 0),
    "se": (-1, 1),
}


def col(model: str, variable: str, site: str, suffix: str = "") -> str:
    """Name of the raw NWP column ``variable`` of ``model`` at ``site``."""
    return nwp_feature_names(site, model, [(variable, suffix, 0)])[0]


def dname(model: str | None, name: str, site: str) -> str:
    """Derived column name; ``model=None`` is a cross-model quantity."""
    tag = "mm" if model is None else (NWP_MODELS[model] or "gfs")
    return f"{NWP_FEATURE_PREFIX}{tag}_{name}_{site}"


def neighbour_site(site: str, tag: str) -> str:
    return f"{site}_{tag}"


def neighbour_coords(lat: float, lon: float, tag: str) -> tuple[float, float]:
    dlat, dlon = NEIGHBOUR_TAGS[tag]
    return round(lat + dlat * NEIGHBOUR_STEP, 5), round(lon + dlon * NEIGHBOUR_STEP, 5)


def _ms(kmh: pd.Series) -> pd.Series:
    return kmh / 3.6


def air_density(temp_c: pd.Series, pressure_hpa: pd.Series, rh: pd.Series) -> pd.Series:
    """Moist-air density (kg/m3) from T, p and RH (Magnus saturation pressure)."""
    kelvin = temp_c + 273.15
    e_hpa = rh.clip(0, 100) / 100 * 6.1078 * 10 ** (7.5 * temp_c / (temp_c + 237.3))
    dry = (pressure_hpa - e_hpa) * 100 / (287.058 * kelvin)
    return dry + e_hpa * 100 / (461.495 * kelvin)


def _each(
    frame: pd.DataFrame,
    site: str,
    models: Sequence[str],
    name: str,
    fn: Callable[[Callable[[str], pd.Series]], pd.Series],
) -> list[str]:
    """Write ``name`` per model from ``fn(get)``; ``get(var)`` reads a raw column."""
    added = []
    for model in models:
        new = dname(model, name, site)

        def get(var: str, m: str = model) -> pd.Series:
            return frame[col(m, var, site)]

        frame[new] = fn(get).to_numpy()
        added.append(new)
    return added


def g_dir(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """sin/cos of the 100 m wind direction (the circular variable made linear)."""
    out: list[str] = []
    for model in models:
        rad = np.deg2rad(frame[col(model, DIR100, site)])
        for fn_name, fn in (("wd100sin", np.sin), ("wd100cos", np.cos)):
            new = dname(model, fn_name, site)
            frame[new] = fn(rad)
            out.append(new)
    return out


def g_shear(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Power-law exponent between 10 m and 100 m wind."""
    return _each(
        frame,
        site,
        models,
        "shear",
        lambda get: (
            np.log(get(WIND).clip(lower=1) / get(WIND10).clip(lower=1)) / np.log(10.0)
        ),
    )


def g_veer(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """sin of the direction change between 10 m and 100 m."""
    return _each(
        frame,
        site,
        models,
        "veer",
        lambda get: np.sin(np.deg2rad(get(DIR100) - get(DIR10))),
    )


def g_rho(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Air density from the model's own T, p, RH."""
    return _each(
        frame,
        site,
        models,
        "rho",
        lambda get: air_density(get(TEMP), get(PRESSURE), get(HUMIDITY)),
    )


def g_pw(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Density-scaled capped cube of the 100 m wind (power proxy), per model + mean."""
    out = _each(
        frame,
        site,
        models,
        "pw",
        lambda get: (
            air_density(get(TEMP), get(PRESSURE), get(HUMIDITY))
            / RHO_REF
            * (_ms(get(WIND)).clip(upper=RATED_MS) / RATED_MS) ** 3
        ),
    )
    mean = dname(None, "pwmean", site)
    frame[mean] = frame[out].mean(axis=1)
    return [*out, mean]


def g_v3(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Capped cube of the wind without density (isolates the cube from rho)."""
    out = _each(
        frame,
        site,
        models,
        "v3",
        lambda get: (_ms(get(WIND)).clip(upper=RATED_MS) / RATED_MS) ** 3,
    )
    mean = dname(None, "v3mean", site)
    frame[mean] = frame[out].mean(axis=1)
    return [*out, mean]


def g_dis(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Consensus and spread of the 100 m wind across the models."""
    stack = frame[[col(m, WIND, site) for m in models]]
    names = {
        "ws_mean": stack.mean(axis=1),
        "ws_std": stack.std(axis=1, ddof=0),
        "ws_min": stack.min(axis=1),
        "ws_max": stack.max(axis=1),
    }
    for name, values in names.items():
        frame[dname(None, name, site)] = values
    return [dname(None, n, site) for n in names]


LAG_SHIFTS = (-3, -2, -1, 1, 2, 3)


def _shift_name(shift: int) -> str:
    return "" if shift == 0 else (f"_p{shift}" if shift > 0 else f"_m{-shift}")


def lag_columns(model: str, site: str, shifts: Sequence[int]) -> list[str]:
    return [col(model, WIND, site, _shift_name(s)) for s in shifts]


def g_lag1(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Raw 100 m wind one hour before/after the target hour (phase errors)."""
    return [c for m in models for c in lag_columns(m, site, (-1, 1))]


def g_lag3(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Raw 100 m wind at +-1, +-2, +-3 h."""
    return [c for m in models for c in lag_columns(m, site, LAG_SHIFTS)]


def g_d1ws(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """The NWP's own 100 m wind for the same clock hour of D-1 (24 h before the target),
    next to the observed ``same_hour_d1``: lets the model read yesterday's NWP error."""
    return [col(m, WIND, site, "_m24") for m in models]


def g_trend(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Slope / curvature / window mean and max of the 100 m wind around the hour."""
    out: list[str] = []
    for model in models:
        w = {s: frame[col(model, WIND, site, _shift_name(s))] for s in (-3, -1, 1, 3)}
        w[0] = frame[col(model, WIND, site)]
        stack = pd.concat(
            [frame[c] for c in lag_columns(model, site, LAG_SHIFTS)] + [w[0]], axis=1
        )
        new = {
            "slope1": (w[1] - w[-1]) / 2,
            "slope3": (w[3] - w[-3]) / 6,
            "curv1": w[1] + w[-1] - 2 * w[0],
            "win_mean": stack.mean(axis=1),
            "win_max": stack.max(axis=1),
        }
        for name, values in new.items():
            frame[dname(model, name, site)] = values
            out.append(dname(model, name, site))
    return out


def neighbour_columns(model: str, site: str) -> list[str]:
    return [col(model, WIND, neighbour_site(site, t)) for t in NEIGHBOUR_TAGS]


def g_nb_raw_gfs(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """The 8 neighbouring-cell 100 m winds of GFS, raw."""
    return neighbour_columns(NWP_MODEL, site)


def g_nb_raw(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """The 8 neighbouring-cell 100 m winds of every model, raw."""
    return [c for m in models for c in neighbour_columns(m, site)]


def g_nb_agg(frame: pd.DataFrame, site: str, models: Sequence[str]) -> list[str]:
    """Per model: mean/std/max/min over the 3x3 cells and the E-W / N-S gradients."""
    out: list[str] = []
    for model in models:
        cells = {
            t: frame[col(model, WIND, neighbour_site(site, t))] for t in NEIGHBOUR_TAGS
        }
        centre = frame[col(model, WIND, site)]
        stack = pd.concat([centre, *cells.values()], axis=1)
        new = {
            "nb_mean": stack.mean(axis=1),
            "nb_std": stack.std(axis=1, ddof=0),
            "nb_max": stack.max(axis=1),
            "nb_min": stack.min(axis=1),
            "nb_ew": (cells["e"] + cells["ne"] + cells["se"])
            - (cells["w"] + cells["nw"] + cells["sw"]),
            "nb_ns": (cells["n"] + cells["ne"] + cells["nw"])
            - (cells["s"] + cells["se"] + cells["sw"]),
        }
        for name, values in new.items():
            frame[dname(model, name, site)] = values
            out.append(dname(model, name, site))
    return out


GROUPS: dict[str, Callable[..., list[str]]] = {
    "dir": g_dir,
    "shear": g_shear,
    "veer": g_veer,
    "rho": g_rho,
    "pw": g_pw,
    "v3": g_v3,
    "dis": g_dis,
    "lag1": g_lag1,
    "lag3": g_lag3,
    "trend": g_trend,
    "d1ws": g_d1ws,
    "nb_raw_gfs": g_nb_raw_gfs,
    "nb_raw": g_nb_raw,
    "nb_agg": g_nb_agg,
}


def add_group(
    frame: pd.DataFrame, group: str, site: str, models: Sequence[str]
) -> list[str]:
    """Compute ``group`` in place; return the feature columns it contributes."""
    return GROUPS[group](frame, site, models)
