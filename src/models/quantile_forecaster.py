"""Quantile LightGBM forecaster — a genuinely probabilistic short-term model.

Where :class:`models.forecasting.LightGBMPerHorizon` fits one regressor per horizon
against the squared-error objective (a point/mean forecast), this fits one regressor
per **(horizon, quantile)** against LightGBM's pinball objective
(``objective="quantile"``, ``alpha=τ``). Predicting several quantile levels
(default 0.1 / 0.5 / 0.9) yields a predictive interval, scored by CRPS, coverage,
and interval width in :mod:`evaluation.probabilistic`.

Feature contract and the leakage gate are identical to the point model: features
default to the prediction-time-safe set and are asserted free of ERA5
analysis-only columns. ``predict`` returns a **long** frame
``[origin, horizon, target_time, quantile, y_pred]`` so every quantile is directly
addressable when scoring.

Each model trains with ``n_estimators=500`` and early stopping on a time-ordered
validation tail carved from the training window (the most recent ``val_fraction``
of rows), so the tree count adapts to the data instead of over/under-fitting a
fixed budget. Training sets too small to spare a validation tail fall back to the
full ``n_estimators`` with no early stopping (keeps unit tests fast and robust).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from evaluation.conformal import EnbPIConformal
from models.forecasting import (
    assert_no_analysis_only_features,
    prediction_time_feature_columns,
)

# Shared LightGBM hyperparameters for the quantile objective. Lower learning rate
# than the point model (0.05 vs 0.1) because 500 rounds + early stopping favour
# many small steps; ``objective``/``alpha`` are set per model at fit time.
_LGBM_QUANTILE_DEFAULTS: dict[str, Any] = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 20,
    "random_state": 0,
    "n_jobs": 1,
    "verbose": -1,
}


def _resolve_features(explicit: list[str] | None, columns: Sequence[str]) -> list[str]:
    features = (
        list(explicit)
        if explicit is not None
        else prediction_time_feature_columns(columns)
    )
    assert_no_analysis_only_features(features)  # never train on ERA5 analysis-only
    return features


def _shifted_target(
    truth: pd.Series, origins: pd.DatetimeIndex, horizon: int
) -> pd.Series:
    """Target ``y`` at ``origin + horizon`` hours, indexed back by origin."""
    shifted = truth.reindex(origins + pd.Timedelta(hours=horizon))
    shifted.index = origins
    return shifted


class QuantileLGBMForecaster:
    """One LightGBM quantile regressor per (horizon, quantile) level."""

    def __init__(
        self,
        horizons: Sequence[int],
        *,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        feature_columns: Sequence[str] | None = None,
        params: dict[str, Any] | None = None,
        val_fraction: float = 0.15,
        early_stopping_rounds: int = 50,
        min_val_rows: int = 500,
    ) -> None:
        self.horizons = [int(h) for h in horizons]
        self.quantiles = [float(q) for q in quantiles]
        self._explicit_features = (
            list(feature_columns) if feature_columns is not None else None
        )
        self._params = {**_LGBM_QUANTILE_DEFAULTS, **(params or {})}
        self._val_fraction = val_fraction
        self._early_stopping_rounds = early_stopping_rounds
        self._min_val_rows = min_val_rows
        self.feature_columns: list[str] = []
        self._models: dict[tuple[int, float], Any] = {}
        self._conformal: dict[int, EnbPIConformal] = {}

    def _fit_args(self, lgb: Any, features: pd.DataFrame, target: pd.Series) -> dict:
        """Fit kwargs with an early-stopping validation tail when data allows."""
        n_val = int(len(features) * self._val_fraction)
        if n_val < self._min_val_rows:
            return {}
        fit_x, val_x = features.iloc[:-n_val], features.iloc[-n_val:]
        fit_y, val_y = target.iloc[:-n_val], target.iloc[-n_val:]
        return {
            "_fit_slice": (fit_x, fit_y),
            "eval_set": [(val_x, val_y)],
            "callbacks": [
                lgb.early_stopping(self._early_stopping_rounds, verbose=False)
            ],
        }

    def fit(self, train: pd.DataFrame) -> QuantileLGBMForecaster:
        import lightgbm as lgb

        self.feature_columns = _resolve_features(self._explicit_features, train.columns)
        features = train.set_index("timestamp")[self.feature_columns]
        truth = train.set_index("timestamp")["y"]
        for horizon in self.horizons:
            target = _shifted_target(truth, features.index, horizon)
            mask = target.notna().to_numpy()
            feat_h, target_h = features.loc[mask], target.loc[mask]
            args = self._fit_args(lgb, feat_h, target_h)
            fit_x, fit_y = args.pop("_fit_slice", (feat_h, target_h))
            for quantile in self.quantiles:
                model = lgb.LGBMRegressor(
                    objective="quantile", alpha=quantile, **self._params
                )
                model.fit(fit_x, fit_y, **args)
                self._models[(horizon, quantile)] = model
        return self

    def predict(
        self,
        history: pd.DataFrame,
        origins: pd.DatetimeIndex,
        horizons: Sequence[int],
    ) -> pd.DataFrame:
        origins = pd.DatetimeIndex(origins)
        features = history.set_index("timestamp")[self.feature_columns].reindex(origins)
        blocks = []
        order = np.argsort(self.quantiles)  # ascending levels, whatever the input order
        for horizon in horizons:
            target_time = origins + pd.Timedelta(hours=int(horizon))
            raw = np.column_stack(
                [
                    self._models[(int(horizon), quantile)].predict(features)
                    for quantile in self.quantiles
                ]
            ).astype(float)
            # Independent boosters can cross: sort each row by level, and power/GHI
            # are never negative (domain rule).
            fixed = np.empty_like(raw)
            fixed[:, order] = np.clip(np.sort(raw[:, order], axis=1), 0.0, None)
            for j, quantile in enumerate(self.quantiles):
                blocks.append(
                    pd.DataFrame(
                        {
                            "origin": origins,
                            "horizon": int(horizon),
                            "target_time": target_time,
                            "quantile": quantile,
                            "y_pred": fixed[:, j],
                        }
                    )
                )
        return pd.concat(blocks, ignore_index=True)

    def _median_predict(
        self, history: pd.DataFrame, origins: pd.DatetimeIndex, horizon: int
    ) -> pd.Series:
        """Median (q50) point forecast for one horizon, indexed by origin."""
        if 0.5 not in self.quantiles:
            raise ValueError("conformal calibration requires the 0.5 (median) quantile")
        features = history.set_index("timestamp")[self.feature_columns].reindex(origins)
        preds = self._models[(int(horizon), 0.5)].predict(features)
        return pd.Series(preds.astype(float), index=origins)

    def calibrate(self, val: pd.DataFrame) -> QuantileLGBMForecaster:
        """Fit a conformal predictor per horizon on the median residuals of ``val``.

        ``val`` is a temporally held-out block (never a random split — that would
        leak future information and void the coverage guarantee). For each horizon
        the signed residual ``y[t+h] - median_forecast`` is collected over ``val``
        and handed to an :class:`~evaluation.conformal.EnbPIConformal`.
        """
        truth = val.set_index("timestamp")["y"]
        origins = pd.DatetimeIndex(val["timestamp"])
        self._conformal = {}
        for horizon in self.horizons:
            median = self._median_predict(val, origins, horizon)
            actual = truth.reindex(origins + pd.Timedelta(hours=horizon))
            residual = actual.to_numpy() - median.to_numpy()
            self._conformal[horizon] = EnbPIConformal().fit(residual)
        return self

    def predict_interval(
        self,
        history: pd.DataFrame,
        origins: pd.DatetimeIndex,
        horizons: Sequence[int],
        *,
        alpha: float = 0.10,
    ) -> pd.DataFrame:
        """Conformally calibrated ``[lower, upper]`` around the median, per horizon.

        Returns a frame ``[origin, horizon, target_time, lower, median, upper]``.
        Requires :meth:`calibrate` to have run for each requested horizon.
        """
        origins = pd.DatetimeIndex(origins)
        blocks = []
        for horizon in horizons:
            if int(horizon) not in self._conformal:
                raise RuntimeError(
                    f"horizon {horizon} not calibrated; call calibrate() first"
                )
            median = self._median_predict(history, origins, int(horizon))
            lower, upper = self._conformal[int(horizon)].predict(
                median.to_numpy(), alpha=alpha
            )
            # Power/GHI are never negative: clip the band and the median it wraps.
            lower, upper = np.clip(lower, 0.0, None), np.clip(upper, 0.0, None)
            median = median.clip(lower=0.0)
            blocks.append(
                pd.DataFrame(
                    {
                        "origin": origins,
                        "horizon": int(horizon),
                        "target_time": origins + pd.Timedelta(hours=int(horizon)),
                        "lower": lower,
                        "median": median.to_numpy(),
                        "upper": upper,
                    }
                )
            )
        return pd.concat(blocks, ignore_index=True)


__all__ = ["QuantileLGBMForecaster"]
