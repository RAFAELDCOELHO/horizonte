"""Generation forecasting: feature prep, leakage gate, and baseline models.

Target: ``generation_mw`` (ONS NE solar/wind subsystem), normalized by installed
capacity. The model data contract is a tidy hourly frame with a tz-aware UTC-3
``timestamp`` column, a normalized target ``y``, and feature columns. Forecasters
expose ``fit(train)`` / ``predict(history, origins, horizons)`` and return a long
frame ``[origin, horizon, target_time, y_pred]`` so every model is comparable in
the walk-forward backtester.

Two baselines live here (the benchmarks every later model must beat):

- :class:`PersistenceForecaster` — ``forecast[t+h] = observed[t]``.
- :class:`ClimatologyForecaster` — ``forecast[t+h] = mean(same hour, same month)``
  over the training set, and exposes the empirical per-(hour, month) distribution
  for probabilistic (CRPS) scoring.

Leakage gate: ERA5 is reanalysis (``ERA5_ANALYSIS_ONLY=True``), so any ERA5-derived
column (``wind_speed_100m`` and the ``wind_shear_exponent`` computed from it) must
never enter the prediction-time feature set. :func:`assert_no_analysis_only_features`
enforces this; :func:`prediction_time_feature_columns` builds a provably clean set.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

# Shared LightGBM hyperparameters (deterministic; quiet training).
_LGBM_DEFAULTS: dict[str, Any] = {
    "n_estimators": 100,
    "num_leaves": 31,
    "learning_rate": 0.1,
    "min_child_samples": 20,
    "random_state": 0,
    "n_jobs": 1,
    "verbose": -1,
}


class LeakageError(ValueError):
    """Raised when an analysis-only feature reaches the prediction-time set."""


# ERA5-derived columns (ERA5 is reanalysis, ERA5_ANALYSIS_ONLY=True in
# data.sources.era5): unavailable at prediction time. wind_shear_exponent is
# derived from wind_speed_100m, which only ERA5 provides.
ANALYSIS_ONLY_FEATURES: tuple[str, ...] = ("wind_speed_100m", "wind_shear_exponent")

# Identity / provenance columns that are never model inputs.
_METADATA_COLUMNS = frozenset(
    {"timestamp", "location_id", "source", "dataset_version", "raw_uri", "ingested_at"}
)


def _local_wallclock(timestamps: ArrayLike) -> pd.Series:
    """UTC-3 wall-clock as a tz-naive datetime Series (order preserved)."""
    series = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True))
    if series.dt.tz is not None:
        series = series.dt.tz_localize(None)
    return series


# --------------------------------------------------------------------------- #
# Calendar + capacity feature prep
# --------------------------------------------------------------------------- #


def cyclic_encode(values: ArrayLike, period: float) -> tuple[ArrayLike, ArrayLike]:
    """Sine/cosine encoding of a periodic value (e.g. hour, day-of-year, month)."""
    array = np.asarray(values, dtype=float)
    radians = 2.0 * np.pi * (array / period)
    sin, cos = np.sin(radians), np.cos(radians)
    if array.ndim == 0:
        return float(sin), float(cos)
    return sin, cos


def add_calendar_features(
    frame: pd.DataFrame, *, timestamp_col: str = "timestamp"
) -> pd.DataFrame:
    """Add cyclic sin-cos columns for hour, day-of-year, and month."""
    out = frame.copy()
    local = _local_wallclock(out[timestamp_col])
    out["hour_sin"], out["hour_cos"] = cyclic_encode(local.dt.hour.to_numpy(), 24)
    out["doy_sin"], out["doy_cos"] = cyclic_encode(
        local.dt.dayofyear.to_numpy(), 365.25
    )
    out["month_sin"], out["month_cos"] = cyclic_encode(local.dt.month.to_numpy(), 12)
    return out


def normalize_by_capacity(generation_mw: ArrayLike, capacity_mw: float) -> ArrayLike:
    """Normalize generation (MW) by installed capacity (MW) into ~[0, 1]."""
    if capacity_mw <= 0:
        raise ValueError(f"capacity must be positive, got {capacity_mw}")
    return np.asarray(generation_mw, dtype=float) / capacity_mw


def denormalize_by_capacity(normalized: ArrayLike, capacity_mw: float) -> ArrayLike:
    """Invert :func:`normalize_by_capacity` back to MW."""
    return np.asarray(normalized, dtype=float) * capacity_mw


def subsystem_capacity(location_id: str, capacity_ref: dict) -> float:
    """ANEEL capacity (MW) for a subsystem ``location_id`` (``ne_eol`` / ``ne_sol``)."""
    subsystem, generation_type = location_id.split("_", 1)
    return float(capacity_ref[subsystem.upper()][generation_type.upper()])


# --------------------------------------------------------------------------- #
# Leakage gate
# --------------------------------------------------------------------------- #


def assert_no_analysis_only_features(columns: Sequence[str]) -> None:
    """Raise :class:`LeakageError` if any ERA5 analysis-only feature is present."""
    leaked = sorted(set(columns) & set(ANALYSIS_ONLY_FEATURES))
    if leaked:
        raise LeakageError(
            f"ERA5 analysis-only features in prediction-time set: {leaked}"
        )


def prediction_time_feature_columns(
    columns: Sequence[str], *, target: str = "y"
) -> list[str]:
    """Feature columns safe to use at prediction time (metadata/target/ERA5 dropped)."""
    drop = _METADATA_COLUMNS | set(ANALYSIS_ONLY_FEATURES) | {target}
    return [column for column in columns if column not in drop]


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #


def _forecast_rows(origins: pd.DatetimeIndex, horizons: Sequence[int]) -> pd.DataFrame:
    records = [
        (origin, int(h), origin + pd.Timedelta(hours=int(h)))
        for origin in origins
        for h in horizons
    ]
    return pd.DataFrame(records, columns=["origin", "horizon", "target_time"])


class PersistenceForecaster:
    """``forecast[t+h] = observed[t]`` — the reference benchmark for all models."""

    def fit(self, train: pd.DataFrame) -> PersistenceForecaster:
        return self

    def predict(
        self,
        history: pd.DataFrame,
        origins: pd.DatetimeIndex,
        horizons: Sequence[int],
    ) -> pd.DataFrame:
        observed = history.set_index("timestamp")["y"]
        rows = _forecast_rows(origins, horizons)
        rows["y_pred"] = rows["origin"].map(observed)
        return rows


class ClimatologyForecaster:
    """``forecast[t+h] = mean(y | same hour-of-day, same month)`` from training."""

    def __init__(self) -> None:
        self._mean: dict[tuple[int, int], float] = {}
        self._members: dict[tuple[int, int], np.ndarray] = {}
        self._global_mean: float = float("nan")

    def fit(self, train: pd.DataFrame) -> ClimatologyForecaster:
        local = _local_wallclock(train["timestamp"])
        grouped = pd.DataFrame(
            {
                "hour": local.dt.hour.to_numpy(),
                "month": local.dt.month.to_numpy(),
                "y": np.asarray(train["y"], dtype=float),
            }
        ).groupby(["hour", "month"])["y"]
        self._mean = {
            (int(hour), int(month)): float(value)
            for (hour, month), value in grouped.mean().items()
        }
        self._members = {
            (int(hour), int(month)): group.to_numpy()
            for (hour, month), group in grouped
        }
        self._global_mean = float(np.asarray(train["y"], dtype=float).mean())
        return self

    def _keys(self, timestamps: ArrayLike) -> list[tuple[int, int]]:
        local = _local_wallclock(timestamps)
        return list(
            zip(
                local.dt.hour.astype(int),
                local.dt.month.astype(int),
                strict=True,
            )
        )

    def predict(
        self,
        history: pd.DataFrame,
        origins: pd.DatetimeIndex,
        horizons: Sequence[int],
    ) -> pd.DataFrame:
        rows = _forecast_rows(origins, horizons)
        rows["y_pred"] = [
            self._mean.get(key, self._global_mean)
            for key in self._keys(rows["target_time"])
        ]
        return rows

    def predict_members(self, target_times: pd.DatetimeIndex) -> list[np.ndarray]:
        """Empirical (hour, month) sample for each target time, for CRPS scoring."""
        fallback = np.array([self._global_mean])
        return [self._members.get(key, fallback) for key in self._keys(target_times)]


# --------------------------------------------------------------------------- #
# LightGBM (primary short-term model)
# --------------------------------------------------------------------------- #


def _shifted_target(
    truth: pd.Series, origins: pd.DatetimeIndex, horizon: int
) -> pd.Series:
    """Target ``y`` at ``origin + horizon`` hours, indexed back by origin."""
    shifted = truth.reindex(origins + pd.Timedelta(hours=horizon))
    shifted.index = origins
    return shifted


def _resolve_features(explicit: list[str] | None, columns: Sequence[str]) -> list[str]:
    features = (
        list(explicit)
        if explicit is not None
        else prediction_time_feature_columns(columns)
    )
    assert_no_analysis_only_features(features)  # never train on ERA5 analysis-only
    return features


def _forecast_frame(
    origins: pd.DatetimeIndex, horizon: int, predictions: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "origin": origins,
            "horizon": int(horizon),
            "target_time": origins + pd.Timedelta(hours=int(horizon)),
            "y_pred": predictions.astype(float),
        }
    )


def _feature_matrix(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    return frame.set_index("timestamp")[feature_columns]


class LightGBMPerHorizon:
    """One LightGBM regressor per horizon — multi-output via separate models.

    Features default to the leakage-safe prediction-time set
    (:func:`prediction_time_feature_columns`); pass ``feature_columns`` to override
    (still gated against ERA5 analysis-only features).
    """

    def __init__(
        self,
        horizons: Sequence[int],
        *,
        feature_columns: Sequence[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.horizons = [int(h) for h in horizons]
        self._explicit_features = (
            list(feature_columns) if feature_columns is not None else None
        )
        self._params = {**_LGBM_DEFAULTS, **(params or {})}
        self.feature_columns: list[str] = []
        self._models: dict[int, Any] = {}

    def fit(self, train: pd.DataFrame) -> LightGBMPerHorizon:
        import lightgbm as lgb

        self.feature_columns = _resolve_features(self._explicit_features, train.columns)
        features = _feature_matrix(train, self.feature_columns)
        truth = train.set_index("timestamp")["y"]
        for horizon in self.horizons:
            target = _shifted_target(truth, features.index, horizon)
            mask = target.notna().to_numpy()
            model = lgb.LGBMRegressor(**self._params)
            model.fit(features.loc[mask], target.loc[mask])
            self._models[horizon] = model
        return self

    def predict(
        self,
        history: pd.DataFrame,
        origins: pd.DatetimeIndex,
        horizons: Sequence[int],
    ) -> pd.DataFrame:
        origins = pd.DatetimeIndex(origins)
        features = _feature_matrix(history, self.feature_columns).reindex(origins)
        blocks = [
            _forecast_frame(
                origins, horizon, self._models[int(horizon)].predict(features)
            )
            for horizon in horizons
        ]
        return pd.concat(blocks, ignore_index=True)

    def shap_importance(self, frame: pd.DataFrame, *, horizon: int) -> pd.Series:
        """Mean ``|SHAP|`` per feature for the given horizon, descending."""
        import shap

        features = _feature_matrix(frame, self.feature_columns)
        values = shap.TreeExplainer(self._models[int(horizon)]).shap_values(features)
        importance = np.abs(np.asarray(values)).mean(axis=0)
        return pd.Series(importance, index=self.feature_columns).sort_values(
            ascending=False
        )

    def top_shap_features(
        self, frame: pd.DataFrame, *, horizon: int, n: int = 15
    ) -> list[str]:
        return list(self.shap_importance(frame, horizon=horizon).head(n).index)


class LightGBMHorizonFeature:
    """A single LightGBM regressor with the horizon as an extra input feature."""

    def __init__(
        self,
        horizons: Sequence[int],
        *,
        feature_columns: Sequence[str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.horizons = [int(h) for h in horizons]
        self._explicit_features = (
            list(feature_columns) if feature_columns is not None else None
        )
        self._params = {**_LGBM_DEFAULTS, **(params or {})}
        self.feature_columns: list[str] = []
        self.design_columns: list[str] = []
        self._model: Any = None

    def fit(self, train: pd.DataFrame) -> LightGBMHorizonFeature:
        import lightgbm as lgb

        self.feature_columns = _resolve_features(self._explicit_features, train.columns)
        self.design_columns = [*self.feature_columns, "horizon"]
        base = _feature_matrix(train, self.feature_columns)
        truth = train.set_index("timestamp")["y"]
        blocks = []
        for horizon in self.horizons:
            block = base.copy()
            block["horizon"] = horizon
            block["__target"] = _shifted_target(truth, base.index, horizon).to_numpy()
            blocks.append(block)
        stacked = pd.concat(blocks).dropna(subset=["__target"])
        self._model = lgb.LGBMRegressor(**self._params).fit(
            stacked[self.design_columns], stacked["__target"]
        )
        return self

    def predict(
        self,
        history: pd.DataFrame,
        origins: pd.DatetimeIndex,
        horizons: Sequence[int],
    ) -> pd.DataFrame:
        origins = pd.DatetimeIndex(origins)
        base = _feature_matrix(history, self.feature_columns).reindex(origins)
        blocks = []
        for horizon in horizons:
            design = base.copy()
            design["horizon"] = int(horizon)
            predictions = self._model.predict(design[self.design_columns])
            blocks.append(_forecast_frame(origins, horizon, predictions))
        return pd.concat(blocks, ignore_index=True)

    def shap_importance(self, frame: pd.DataFrame, *, horizon: int) -> pd.Series:
        """Mean ``|SHAP|`` per design column (features + horizon), descending."""
        import shap

        design = _feature_matrix(frame, self.feature_columns).copy()
        design["horizon"] = int(horizon)
        values = shap.TreeExplainer(self._model).shap_values(
            design[self.design_columns]
        )
        importance = np.abs(np.asarray(values)).mean(axis=0)
        return pd.Series(importance, index=self.design_columns).sort_values(
            ascending=False
        )

    def top_shap_features(
        self, frame: pd.DataFrame, *, horizon: int, n: int = 15
    ) -> list[str]:
        return list(self.shap_importance(frame, horizon=horizon).head(n).index)


__all__ = [
    "LeakageError",
    "ANALYSIS_ONLY_FEATURES",
    "cyclic_encode",
    "add_calendar_features",
    "normalize_by_capacity",
    "denormalize_by_capacity",
    "subsystem_capacity",
    "assert_no_analysis_only_features",
    "prediction_time_feature_columns",
    "PersistenceForecaster",
    "ClimatologyForecaster",
    "LightGBMPerHorizon",
    "LightGBMHorizonFeature",
]
