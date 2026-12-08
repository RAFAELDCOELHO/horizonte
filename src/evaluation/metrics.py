"""Forecasting error metrics: RMSE, MAE, CRPS, and skill score.

All metrics take 1-D arrays of the (normalized) target. ``crps`` additionally
accepts a 2-D ``(n_obs, n_members)`` ensemble for probabilistic forecasts.

CRPS for a point forecast == MAE (Gneiting & Raftery 2007, eq. 21): a
deterministic forecast is a delta distribution, for which the continuous ranked
probability score collapses to the absolute error. So a single-member ensemble
(or a 1-D point forecast) scored by ``crps`` returns exactly ``mae``.
The genuinely probabilistic case (quantile LightGBM q10/q50/q90, Phase 10, done)
is scored by :func:`evaluation.probabilistic.crps_quantile`, a central CRPS over
``[τ_min, τ_max]``; this module's ``crps`` is the ensemble/point version.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _aligned(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.size == 0:
        raise ValueError("metrics require at least one observation")
    if true.shape[0] != pred.shape[0]:
        raise ValueError(
            f"length mismatch: y_true has {true.shape[0]}, forecast has {pred.shape[0]}"
        )
    return true, pred


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error."""
    true, pred = _aligned(y_true, y_pred)
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error."""
    true, pred = _aligned(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def crps(y_true: ArrayLike, forecast: ArrayLike) -> float:
    """Continuous ranked probability score, averaged over observations.

    ``forecast`` may be a 1-D point forecast (one value per observation) or a 2-D
    ``(n_obs, n_members)`` ensemble. For a point forecast (or a single-member
    ensemble) this returns exactly :func:`mae` — CRPS of a delta distribution is
    the absolute error (Gneiting & Raftery 2007, eq. 21).

    Ensemble CRPS uses the standard empirical estimator
    ``mean_i|x_i - y| - 0.5 * mean_{i,j}|x_i - x_j|``.
    """
    true = np.asarray(y_true, dtype=float)
    members = np.asarray(forecast, dtype=float)
    if members.ndim == 1:
        return mae(true, members)

    if true.size == 0:
        raise ValueError("metrics require at least one observation")
    if members.shape[0] != true.shape[0]:
        raise ValueError(
            f"length mismatch: y_true has {true.shape[0]}, ensemble has "
            f"{members.shape[0]}"
        )

    # E|X - y| over members, per observation.
    skill_term = np.mean(np.abs(members - true[:, None]), axis=1)
    # 0.5 * E|X - X'| over member pairs, per observation.
    spread_term = 0.5 * np.mean(
        np.abs(members[:, :, None] - members[:, None, :]), axis=(1, 2)
    )
    return float(np.mean(skill_term - spread_term))


def skill_score(score_model: float, score_reference: float) -> float:
    """Skill score ``1 - score_model / score_reference`` (1 perfect, 0 = no gain).

    NaN when the reference score is 0 (skill is undefined against a perfect
    reference). Negative means the model is worse than the reference.
    """
    if score_reference == 0:
        return float("nan")
    return 1.0 - score_model / score_reference


__all__ = ["rmse", "mae", "crps", "skill_score"]
