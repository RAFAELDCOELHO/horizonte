"""Materialize the model feature frame: site weather ⋈ subsystem generation.

The forecasting target is ONS subsystem generation (``ne_sol`` / ``ne_eol``); the
features are NASA POWER weather at the sites that physically drive that
generation. The join is **site-matched by technology**:

- ``sol`` → Juazeiro, Petrolina, Caetité (the São Francisco solar belt)
- ``eol`` → Fortaleza, Mossoró, Caetité (the wind corridor; Caetité has both)

Per-site weather is widened into ``{feature}_{location_id}`` columns and inner
-joined on ``timestamp`` (only hours where every assigned site reports). ENSO lags
and calendar terms are regional, added once. The target ``y`` is generation
normalized by installed capacity; autoregressive ``y_lag_{L}h`` columns
(:func:`data.features.add_target_lags`) carry the recent generation the short-term
models need to beat persistence, and are leakage-free (each references ``y`` at a
strictly earlier hour). Only NASA POWER feeds the frame, so no ERA5 analysis-only
column can leak in — :func:`assert_no_analysis_only_features` guards the result
regardless.

Two ablations feed Table 1: :func:`build_feature_frame` with
``style="per_site_wide"`` (Option-1 — all five sites widened, not just the
tech-matched three) and :func:`build_feature_frame_regional_mean` (Option-2 —
regional mean across the assigned sites).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pandas as pd

from data.config import Settings
from data.exceptions import SourceError
from data.features import add_clearsky_index, add_enso_lags, add_target_lags
from data.io import read_parquet
from data.sources.enso import fetch_oni
from data.sources.ons import load_capacity_reference
from models.forecasting import (
    add_calendar_features,
    assert_no_analysis_only_features,
    normalize_by_capacity,
    subsystem_capacity,
)

logger = logging.getLogger(__name__)

Tech = Literal["sol", "eol"]
Style = Literal["site_matched", "per_site_wide"]

# Site assignment (user spec): solar belt vs wind corridor; Caetité in both.
TECH_SITES: dict[str, tuple[str, ...]] = {
    "sol": ("juazeiro", "petrolina", "caetite"),
    "eol": ("fortaleza", "mossoro", "caetite"),
}

# All five NE sites, wind corridor first (per-site-wide ablation: every site's
# weather is a feature regardless of the target technology, so the model can find
# spatial structure the tech-matched split withholds).
ALL_SITES: tuple[str, ...] = (
    "fortaleza",
    "mossoro",
    "caetite",
    "juazeiro",
    "petrolina",
)

# Per-site weather measurements widened into ``{feature}_{location_id}`` columns.
SITE_WEATHER_COLUMNS: tuple[str, ...] = (
    "ghi_wm2",
    "clearsky_ghi_wm2",
    "temp_2m_c",
    "wind_speed_10m",
    "wind_speed_50m",
    "clearsky_index",
)


def target_location_id(tech: Tech) -> str:
    """ONS subsystem location id for a technology (``sol`` -> ``ne_sol``)."""
    return f"ne_{tech}"


def _present_weather_columns(weather: pd.DataFrame) -> list[str]:
    return [column for column in SITE_WEATHER_COLUMNS if column in weather.columns]


def _site_wide_weather(weather: pd.DataFrame, sites: Sequence[str]) -> pd.DataFrame:
    """Inner-join each site's weather into one row per timestamp, columns suffixed."""
    columns = _present_weather_columns(weather)
    per_site = []
    for site in sites:
        site_frame = weather[weather["location_id"] == site]
        wide = site_frame.set_index("timestamp")[columns].add_suffix(f"_{site}")
        per_site.append(wide)
    joined = pd.concat(per_site, axis=1, join="inner")
    return joined.sort_index()


def _regional_mean_weather(weather: pd.DataFrame, sites: Sequence[str]) -> pd.DataFrame:
    """Mean of each weather column across ``sites``, only where all sites report.

    An hour counts as complete from the data, not from the row count: a site that
    reports the hour with a NaN column (e.g. NASA ``-999``) would otherwise leave a
    mean of fewer sites. That column is NaN for the hour (never a partial mean).
    """
    columns = _present_weather_columns(weather)
    subset = weather[weather["location_id"].isin(sites)]
    grouped = subset.groupby("timestamp")
    mean = grouped[columns].mean().where(grouped[columns].count() == len(sites))
    complete = grouped["location_id"].nunique() == len(sites)
    return mean[complete.reindex(mean.index).fillna(False)].sort_index()


def _target_series(ons: pd.DataFrame, tech: Tech, capacity_ref: dict) -> pd.DataFrame:
    """Capacity-normalized target ``y`` per timestamp for the subsystem."""
    location = target_location_id(tech)
    subset = ons[ons["location_id"] == location]
    capacity = subsystem_capacity(location, capacity_ref)
    y = normalize_by_capacity(subset["generation_mw"].to_numpy(), capacity)
    return pd.DataFrame({"timestamp": subset["timestamp"].to_numpy(), "y": y})


def _assemble(
    weather_wide: pd.DataFrame,
    ons: pd.DataFrame,
    oni: pd.Series | None,
    tech: Tech,
    capacity_ref: dict,
) -> pd.DataFrame:
    """Add regional (ENSO + calendar) features and inner-join the target.

    ``oni=None`` skips the ENSO-lag features (e.g. when NOAA CPC is unreachable);
    the frame is still fully usable — weather + calendar features remain.
    """
    frame = weather_wide.reset_index()
    if oni is not None:
        frame = add_enso_lags(frame, oni)
    frame = add_calendar_features(frame)
    target = _target_series(ons, tech, capacity_ref)
    frame = frame.merge(target, on="timestamp", how="inner")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    # Autoregressive target lags: added after the join so ``y`` is present and the
    # rows are sorted/unique on timestamp, which the exact-time lag reindex needs.
    frame = add_target_lags(frame)
    assert_no_analysis_only_features(frame.columns)
    return frame


def build_feature_frame(
    weather: pd.DataFrame,
    ons: pd.DataFrame,
    oni: pd.Series | None,
    *,
    tech: Tech,
    capacity_ref: dict,
    style: Style = "site_matched",
) -> pd.DataFrame:
    """Per-site-wide feature frame for ``tech``.

    ``style="site_matched"`` (default) widens only the tech-matched sites
    (:data:`TECH_SITES`); ``style="per_site_wide"`` widens **all five** NE sites
    (:data:`ALL_SITES`), so the model can exploit spatial structure the site-matched
    split withholds — the Option-1 ablation for Table 1.
    """
    sites = ALL_SITES if style == "per_site_wide" else TECH_SITES[tech]
    weather = add_clearsky_index(weather)
    wide = _site_wide_weather(weather, sites)
    return _assemble(wide, ons, oni, tech, capacity_ref)


def build_feature_frame_regional_mean(
    weather: pd.DataFrame,
    ons: pd.DataFrame,
    oni: pd.Series | None,
    *,
    tech: Tech,
    capacity_ref: dict,
) -> pd.DataFrame:
    """Option-2 ablation: regional-mean weather across the same assigned sites."""
    weather = add_clearsky_index(weather)
    mean = _regional_mean_weather(weather, TECH_SITES[tech])
    return _assemble(mean, ons, oni, tech, capacity_ref)


# --------------------------------------------------------------------------- #
# Loaders — assemble the raw canonical frames written by the backfill.
# --------------------------------------------------------------------------- #


def _load_raw(
    root: Path, source: str, ids: Sequence[str], years: Sequence[int]
) -> pd.DataFrame:
    frames = []
    for identifier in ids:
        for year in years:
            path = root / "raw" / source / identifier / f"{year}.parquet"
            if path.exists():
                frames.append(read_parquet(path))
    if not frames:
        raise FileNotFoundError(
            f"no {source} parquet under {root / 'raw' / source} for {list(ids)} "
            f"years {list(years)}; run the backfill first"
        )
    return pd.concat(frames, ignore_index=True)


def load_weather(
    sites: Sequence[str], years: Sequence[int], *, settings: Settings | None = None
) -> pd.DataFrame:
    """Concatenate NASA POWER canonical parquets for ``sites`` × ``years``."""
    settings = settings or Settings()
    return _load_raw(settings.data_root, "nasa_power", sites, years)


def load_ons(
    tech: Tech, years: Sequence[int], *, settings: Settings | None = None
) -> pd.DataFrame:
    """Concatenate ONS canonical parquets for the subsystem target of ``tech``."""
    settings = settings or Settings()
    return _load_raw(settings.data_root, "ons", [target_location_id(tech)], years)


def load_and_build(
    tech: Tech,
    years: Sequence[int],
    *,
    settings: Settings | None = None,
    regional_mean: bool = False,
    style: Style = "site_matched",
) -> pd.DataFrame:
    """Load raw parquets and build the feature frame for ``tech`` end-to-end.

    ``style="per_site_wide"`` loads and widens all five NE sites; otherwise only
    the tech-matched sites. ``regional_mean`` (mutually exclusive with the wide
    style) averages the tech-matched sites into single columns.
    """
    settings = settings or Settings()
    sites = ALL_SITES if style == "per_site_wide" else TECH_SITES[tech]
    weather = load_weather(sites, years, settings=settings)
    ons = load_ons(tech, years, settings=settings)
    try:
        oni: pd.Series | None = fetch_oni(settings=settings)
    except SourceError as exc:
        logger.warning("ONI unavailable (%s); building without ENSO lags", exc)
        oni = None
    capacity_ref = load_capacity_reference(settings=settings)
    if regional_mean:
        return build_feature_frame_regional_mean(
            weather, ons, oni, tech=tech, capacity_ref=capacity_ref
        )
    return build_feature_frame(
        weather, ons, oni, tech=tech, capacity_ref=capacity_ref, style=style
    )


__all__ = [
    "Tech",
    "Style",
    "TECH_SITES",
    "ALL_SITES",
    "SITE_WEATHER_COLUMNS",
    "target_location_id",
    "build_feature_frame",
    "build_feature_frame_regional_mean",
    "load_weather",
    "load_ons",
    "load_and_build",
]
