"""EnbPI-style conformal prediction intervals for time-series forecasts.

The quantile forecaster's raw 10/90 interval under-covers (empirically ≈ 0.5 vs a
nominal 0.8): LightGBM quantile regression is over-confident. Conformal prediction
fixes this distribution-free by calibrating interval width on held-out residuals —
if the calibration residuals are representative of the test residuals, coverage is
guaranteed in expectation regardless of the base model.

:class:`EnbPIConformal` is the inductive core of EnbPI (Ensemble Batch Prediction
Intervals; Xu & Xie, 2021): it stores the empirical quantiles of the calibration
residuals ``r = y - ŷ`` and forms the interval ``[ŷ + Q_α(r), ŷ + Q_{1-α}(r)]``.
Using **signed** residual quantiles yields an asymmetric band, which matters for a
target bounded in ``[0, 1]``. ``predict(point, alpha=0.10)`` returns the central
``1 - 2α`` interval (α=0.10 → the 80% interval, matching the 10/90 quantiles).

Critical for time series: the calibration residuals **must** come from a temporally
held-out block (here 2023, the year excluded from training), never a random split —
a random split leaks future information into calibration and voids the guarantee.
That temporal discipline is enforced by the caller that builds the residuals; this
class simply consumes them.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike


class EnbPIConformal:
    """Split/EnbPI conformal predictor over signed forecast residuals.

    With ``window=None`` this is static split conformal: the calibration residuals
    are fixed. With a finite ``window`` it becomes the online EnbPI recipe — call
    :meth:`update` as each test residual is realized and the newest residuals
    replace the oldest, so the interval tracks non-stationarity (e.g. year-over-year
    capacity growth or an ENSO regime shift) instead of under-covering when the test
    residuals drift larger than the calibration block.
    """

    def __init__(self, window: int | None = None) -> None:
        self._window = window
        self._buffer: deque[float] | None = None

    def fit(self, calibration_residuals: ArrayLike) -> EnbPIConformal:
        """Seed the residual buffer with ``y - ŷ`` (temporally held out)."""
        residuals = np.asarray(calibration_residuals, dtype=float)
        residuals = residuals[~np.isnan(residuals)]
        if residuals.size == 0:
            raise ValueError("conformal calibration needs at least one residual")
        self._buffer = deque(residuals.tolist(), maxlen=self._window)
        return self

    def update(self, residual: float) -> None:
        """Append a newly realized residual (drops the oldest when windowed)."""
        if self._buffer is None:
            raise RuntimeError("EnbPIConformal.update called before fit")
        if not np.isnan(residual):
            self._buffer.append(float(residual))

    def quantile_offsets(self, alpha: float = 0.10) -> tuple[float, float]:
        """Lower/upper residual quantiles ``(Q_α, Q_{1-α})`` for the interval."""
        if self._buffer is None:
            raise RuntimeError("EnbPIConformal.predict called before fit")
        residuals = np.asarray(self._buffer, dtype=float)
        low = float(np.quantile(residuals, alpha))
        high = float(np.quantile(residuals, 1.0 - alpha))
        return low, high

    def predict(
        self, point_forecast: ArrayLike, alpha: float = 0.10
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calibrated ``(lower, upper)`` bounds for a point forecast.

        The central ``1 - 2α`` interval: ``ŷ + Q_α(r)`` to ``ŷ + Q_{1-α}(r)``.
        """
        low_offset, high_offset = self.quantile_offsets(alpha)
        point = np.asarray(point_forecast, dtype=float)
        return point + low_offset, point + high_offset


__all__ = ["EnbPIConformal"]
