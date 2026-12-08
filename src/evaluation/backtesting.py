"""Walk-forward (expanding-window) backtesting for the forecasting models.

Each fold trains on everything before a 30-day test block, forecasts every origin
in that block at the requested horizons, then the window expands to fold the test
block into training. Per-horizon metrics (RMSE, MAE, CRPS, skill vs persistence)
are accumulated across all folds.

The generic loop scores point forecasts, so its CRPS column equals MAE (a point
forecast is a delta distribution — see ``evaluation.metrics``). For a genuinely
distributional CRPS, :func:`climatology_crps` scores the climatology baseline
against its empirical per-(hour, month) distribution.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from evaluation.metrics import crps, mae, rmse, skill_score
from models.forecasting import PersistenceForecaster

# A model factory builds a fresh, unfitted forecaster for each fold.
ModelFactory = Callable[[], Any]


def expanding_window_splits(
    timestamps: pd.DatetimeIndex,
    *,
    initial_train_days: int,
    test_days: int = 30,
) -> Iterator[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Yield ``(train_index, test_index)`` pairs for an expanding-window backtest.

    Training starts at ``initial_train_days`` and grows by ``test_days`` each fold;
    the test block is always the next ``test_days`` window. Stops when no test data
    remains.
    """
    index = pd.DatetimeIndex(timestamps).sort_values()
    start = index.min()
    train_end = start + pd.Timedelta(days=initial_train_days)
    while True:
        test_end = train_end + pd.Timedelta(days=test_days)
        train_index = index[index < train_end]
        test_index = index[(index >= train_end) & (index < test_end)]
        if len(test_index) == 0:
            return
        yield train_index, test_index
        train_end = test_end  # expand: the test block becomes training


def _predictions_with_truth(
    model: Any,
    frame: pd.DataFrame,
    origins: pd.DatetimeIndex,
    horizons: Sequence[int],
    truth: pd.Series,
) -> pd.DataFrame:
    preds = model.predict(frame, origins, horizons)
    preds["y_true"] = preds["target_time"].map(truth)
    return preds.dropna(subset=["y_true", "y_pred"])


def walk_forward_predictions(
    frame: pd.DataFrame,
    model_factory: ModelFactory,
    *,
    horizons: Sequence[int],
    initial_train_days: int,
    test_days: int = 30,
    reference_factory: ModelFactory = PersistenceForecaster,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window backtest -> the raw ``(model, reference)`` prediction frames.

    Each frame has columns ``origin, horizon, target_time, y_pred, y_true`` (rows
    with a missing truth or prediction dropped). This is the shared core of
    :func:`walk_forward_evaluate`; return it directly when predictions must be
    sliced before scoring (e.g. by ENSO regime for the regime-split table).
    """
    truth = frame.set_index("timestamp")["y"]
    model_frames: list[pd.DataFrame] = []
    reference_frames: list[pd.DataFrame] = []

    for train_index, test_index in expanding_window_splits(
        pd.DatetimeIndex(frame["timestamp"]),
        initial_train_days=initial_train_days,
        test_days=test_days,
    ):
        train_frame = frame[frame["timestamp"].isin(train_index)]
        model = model_factory().fit(train_frame)
        reference = reference_factory().fit(train_frame)
        model_frames.append(
            _predictions_with_truth(model, frame, test_index, horizons, truth)
        )
        reference_frames.append(
            _predictions_with_truth(reference, frame, test_index, horizons, truth)
        )

    return (
        pd.concat(model_frames, ignore_index=True),
        pd.concat(reference_frames, ignore_index=True),
    )


def walk_forward_evaluate(
    frame: pd.DataFrame,
    model_factory: ModelFactory,
    *,
    horizons: Sequence[int],
    initial_train_days: int,
    test_days: int = 30,
    reference_factory: ModelFactory = PersistenceForecaster,
) -> pd.DataFrame:
    """Run an expanding-window backtest and return per-horizon metrics.

    Returns a frame indexed by ``horizon`` with columns ``n``, ``rmse``, ``mae``,
    ``crps`` (point == MAE), and ``skill_rmse`` (vs the reference, default
    persistence).
    """
    model_all, reference_all = walk_forward_predictions(
        frame,
        model_factory,
        horizons=horizons,
        initial_train_days=initial_train_days,
        test_days=test_days,
        reference_factory=reference_factory,
    )

    records = []
    for horizon in horizons:
        model_h = model_all[model_all["horizon"] == horizon]
        reference_h = reference_all[reference_all["horizon"] == horizon]
        if len(model_h) == 0:
            continue
        model_rmse = rmse(model_h["y_true"], model_h["y_pred"])
        reference_rmse = rmse(reference_h["y_true"], reference_h["y_pred"])
        records.append(
            {
                "horizon": horizon,
                "n": len(model_h),
                "rmse": model_rmse,
                "mae": mae(model_h["y_true"], model_h["y_pred"]),
                "crps": crps(model_h["y_true"], model_h["y_pred"]),
                "skill_rmse": skill_score(model_rmse, reference_rmse),
            }
        )
    return pd.DataFrame(records).set_index("horizon")


def climatology_crps(
    model: Any, y_true: ArrayLike, target_times: pd.DatetimeIndex
) -> float:
    """Distribution-aware CRPS for the climatology baseline.

    Scores each observation against the model's empirical per-(hour, month) sample
    via the ensemble estimator ``mean_i|x_i - y| - 0.5 * mean_{i,j}|x_i - x_j|``,
    averaged over observations. Member counts may vary per target, so this loops
    rather than using the rectangular :func:`evaluation.metrics.crps`.
    """
    truth = np.asarray(y_true, dtype=float)
    members_list = model.predict_members(pd.DatetimeIndex(target_times))
    scores = []
    for observed, members in zip(truth, members_list, strict=True):
        sample = np.asarray(members, dtype=float)
        skill_term = np.mean(np.abs(sample - observed))
        spread_term = 0.5 * np.mean(np.abs(sample[:, None] - sample[None, :]))
        scores.append(skill_term - spread_term)
    return float(np.mean(scores))


__all__ = [
    "expanding_window_splits",
    "walk_forward_predictions",
    "walk_forward_evaluate",
    "climatology_crps",
]
