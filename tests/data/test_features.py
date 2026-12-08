"""Tests for feature engineering: ENSO lags (+ leakage), clearsky index, shear.

Inputs are built as real :class:`CanonicalRecord` rows passed through
``records_to_frame`` so the timestamp tz handling and column layout match
production exactly.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ, CanonicalRecord
from data.features import (
    ENSO_LAG_MONTHS,
    TARGET_LAG_HOURS,
    add_clearsky_index,
    add_enso_lags,
    add_target_lags,
    add_wind_shear_exponent,
    build_features,
    enso_lag_column,
    target_lag_column,
)
from data.io import records_to_frame


def _ts(year: int, month: int, day: int = 15, hour: int = 12) -> datetime:
    return datetime(year, month, day, hour, tzinfo=FORTALEZA_TZ)


def _ordinal(period: pd.Period) -> float:
    """A value unique and monotonic per calendar month."""
    return float(period.year * 12 + (period.month - 1))


def _ordinal_oni(start: str = "2021-01", end: str = "2025-12") -> pd.Series:
    """Month-end-indexed ONI whose value at month M equals ``_ordinal(M)``.

    Distinct per month, so a feature value alone reveals exactly which month it
    was drawn from.
    """
    periods = pd.period_range(start, end, freq="M")
    values = [_ordinal(p) for p in periods]
    index = periods.to_timestamp(how="end").normalize()
    index.name = "month"
    return pd.Series(values, index=index, name="oni_anom")


def _frame(records: list[CanonicalRecord]) -> pd.DataFrame:
    return records_to_frame(records)


# --------------------------------------------------------------------------- #
# ENSO lags + the leakage guarantee
# --------------------------------------------------------------------------- #


def test_add_enso_lags_creates_the_four_lag_columns() -> None:
    frame = _frame(
        [
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6),
                source="nasa_power",
                ghi_wm2=500.0,
            )
        ]
    )
    out = add_enso_lags(frame, _ordinal_oni())
    assert ENSO_LAG_MONTHS == (3, 4, 5, 6)
    for lag in ENSO_LAG_MONTHS:
        assert enso_lag_column(lag) in out.columns
    assert enso_lag_column(3) == "enso_oni_lag3m"


def test_add_enso_lags_picks_exact_lagged_months() -> None:
    frame = _frame(
        [
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6),
                source="nasa_power",
                ghi_wm2=500.0,
            )
        ]
    )
    out = add_enso_lags(frame, _ordinal_oni())
    row = out.iloc[0]
    assert row["enso_oni_lag3m"] == _ordinal(pd.Period("2024-03", "M"))
    assert row["enso_oni_lag4m"] == _ordinal(pd.Period("2024-02", "M"))
    assert row["enso_oni_lag5m"] == _ordinal(pd.Period("2024-01", "M"))
    assert row["enso_oni_lag6m"] == _ordinal(pd.Period("2023-12", "M"))


@pytest.mark.parametrize(
    "year,month",
    [(2024, 6), (2024, 1), (2024, 2), (2024, 3), (2023, 12), (2025, 1)],
)
def test_enso_lag3m_uses_month_t_minus_3_or_earlier_never_later(
    year: int, month: int
) -> None:
    """Leakage guard: lag-3m draws from month t-3, never t-2 / t-1 / t."""
    frame = _frame(
        [
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(year, month),
                source="nasa_power",
                ghi_wm2=500.0,
            )
        ]
    )
    out = add_enso_lags(frame, _ordinal_oni())
    value = out["enso_oni_lag3m"].iloc[0]

    target = pd.Period(f"{year}-{month:02d}", "M")
    assert value == _ordinal(target - 3)  # exactly t-3
    # Must never equal the ONI of t-2, t-1, or t (those would be leakage).
    for ahead in (2, 1, 0):
        assert value != _ordinal(target - ahead)
    # And, generally, the chosen month is <= t-3.
    assert value <= _ordinal(target - 3)


def test_add_enso_lags_missing_month_is_nan() -> None:
    # Record month Feb 2021; lag6m -> Aug 2020, before the ONI series start.
    frame = _frame(
        [
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2021, 2),
                source="nasa_power",
                ghi_wm2=500.0,
            )
        ]
    )
    out = add_enso_lags(frame, _ordinal_oni(start="2021-01"))
    assert np.isnan(out["enso_oni_lag6m"].iloc[0])


def test_add_enso_lags_does_not_mutate_input() -> None:
    frame = _frame(
        [
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6),
                source="nasa_power",
                ghi_wm2=500.0,
            )
        ]
    )
    before = list(frame.columns)
    add_enso_lags(frame, _ordinal_oni())
    assert list(frame.columns) == before


# --------------------------------------------------------------------------- #
# Autoregressive target lags + the leakage guarantee
# --------------------------------------------------------------------------- #


def _hourly_targets(n: int = 200, start: str = "2024-01-01") -> pd.DataFrame:
    """Contiguous hourly frame with a strictly increasing target (y[t] = row t)."""
    index = pd.date_range(start, periods=n, freq="h", tz=FORTALEZA_TZ)
    return pd.DataFrame({"timestamp": index, "y": np.arange(n, dtype=float)})


def test_add_target_lags_creates_all_lag_columns() -> None:
    out = add_target_lags(_hourly_targets())
    assert TARGET_LAG_HOURS == (1, 2, 3, 6, 12, 24, 48, 168)
    for lag in TARGET_LAG_HOURS:
        assert target_lag_column(lag) in out.columns
    assert target_lag_column(24) == "y_lag_24h"


def test_target_lag_uses_y_at_t_minus_h_exactly() -> None:
    df = _hourly_targets()
    out = add_target_lags(df)
    y = df["y"].to_numpy()
    for lag in TARGET_LAG_HOURS:
        col = out[target_lag_column(lag)].to_numpy()
        for t in range(lag, len(y)):
            assert col[t] == y[t - lag]


@pytest.mark.parametrize("lag", [1, 24, 168])
def test_target_lag_never_uses_current_or_future(lag: int) -> None:
    """Leakage guard: y_lag_Lh[t] draws from t-L, never y[t] or any future hour."""
    df = _hourly_targets()
    out = add_target_lags(df, lags=(lag,))
    y = df["y"].to_numpy()
    col = out[target_lag_column(lag)].to_numpy()
    for t in range(lag, len(y)):
        assert col[t] == y[t - lag]
        assert col[t] != y[t]  # never the current hour
        assert col[t] < y[t]  # y strictly increasing -> feature is strictly past


def test_target_lag_is_nan_before_history_exists() -> None:
    out = add_target_lags(_hourly_targets(n=200), lags=(24,))
    assert out[target_lag_column(24)].iloc[:24].isna().all()
    assert not out[target_lag_column(24)].iloc[24:].isna().any()


def test_target_lag_gap_yields_nan() -> None:
    """A missing hour -> the lag that would reference it is NaN (time-exact join)."""
    df = _hourly_targets(n=50).drop(index=10).reset_index(drop=True)  # remove hour 10
    out = add_target_lags(df, lags=(1,))
    col = out.set_index("timestamp")[target_lag_column(1)]
    hour11 = df["timestamp"].iloc[10]  # after the drop, row 10 is original hour 11
    assert np.isnan(col.loc[hour11])


def test_add_target_lags_does_not_mutate_input() -> None:
    df = _hourly_targets(n=10)
    before = list(df.columns)
    add_target_lags(df, lags=(1,))
    assert list(df.columns) == before


# --------------------------------------------------------------------------- #
# Clearsky index
# --------------------------------------------------------------------------- #


def _solar_frame() -> pd.DataFrame:
    return _frame(
        [
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6, 1),
                source="nasa_power",
                ghi_wm2=800.0,
                clearsky_ghi_wm2=1000.0,
            ),
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6, 2),
                source="nasa_power",
                ghi_wm2=1300.0,
                clearsky_ghi_wm2=1000.0,
            ),
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6, 3),
                source="nasa_power",
                ghi_wm2=0.0,
                clearsky_ghi_wm2=0.0,
            ),
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6, 4),
                source="nasa_power",
                ghi_wm2=500.0,
                clearsky_ghi_wm2=None,
            ),
        ]
    )


def test_clearsky_index_ratio_daytime() -> None:
    out = add_clearsky_index(_solar_frame())
    assert out["clearsky_index"].iloc[0] == pytest.approx(0.8)


def test_clearsky_index_clipped_above_1_2() -> None:
    out = add_clearsky_index(_solar_frame())
    assert out["clearsky_index"].iloc[1] == pytest.approx(1.2)


def test_clearsky_index_nan_when_clearsky_zero_or_missing() -> None:
    out = add_clearsky_index(_solar_frame())
    assert np.isnan(out["clearsky_index"].iloc[2])  # night: clearsky == 0
    assert np.isnan(out["clearsky_index"].iloc[3])  # clearsky missing


def test_clearsky_index_within_bounds() -> None:
    out = add_clearsky_index(_solar_frame())
    finite = out["clearsky_index"].dropna()
    assert (finite >= 0.0).all()
    assert (finite <= 1.2).all()


# --------------------------------------------------------------------------- #
# Wind shear exponent
# --------------------------------------------------------------------------- #


def _wind_frame() -> pd.DataFrame:
    return _frame(
        [
            # alpha = ln(10/5)/ln(10) ~= 0.301 (typical)
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6, 1),
                source="era5",
                wind_speed_10m=5.0,
                wind_speed_100m=10.0,
            ),
            # high shear -> clipped to 0.40
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6, 2),
                source="era5",
                wind_speed_10m=2.0,
                wind_speed_100m=10.0,
            ),
            # negative shear (LLJ) -> clipped to 0.05
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6, 3),
                source="era5",
                wind_speed_10m=10.0,
                wind_speed_100m=8.0,
            ),
            # NASA POWER style: 10 m + 50 m, no 100 m -> NaN
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6, 4),
                source="nasa_power",
                wind_speed_10m=5.0,
                wind_speed_50m=6.0,
            ),
        ]
    )


def test_wind_shear_typical_value() -> None:
    out = add_wind_shear_exponent(_wind_frame())
    expected = np.log(10.0 / 5.0) / np.log(10.0)
    assert out["wind_shear_exponent"].iloc[0] == pytest.approx(expected)


def test_wind_shear_clipped_to_physical_bounds() -> None:
    out = add_wind_shear_exponent(_wind_frame())
    assert out["wind_shear_exponent"].iloc[1] == pytest.approx(0.40)  # high
    assert out["wind_shear_exponent"].iloc[2] == pytest.approx(0.05)  # negative


def test_wind_shear_nan_without_100m_wind() -> None:
    out = add_wind_shear_exponent(_wind_frame())
    assert np.isnan(out["wind_shear_exponent"].iloc[3])


def test_wind_shear_within_bounds() -> None:
    out = add_wind_shear_exponent(_wind_frame())
    finite = out["wind_shear_exponent"].dropna()
    assert (finite >= 0.05).all()
    assert (finite <= 0.40).all()


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #


def test_build_features_adds_all_feature_columns() -> None:
    frame = _frame(
        [
            CanonicalRecord(
                location_id="fortaleza",
                timestamp=_ts(2024, 6),
                source="era5",
                ghi_wm2=800.0,
                clearsky_ghi_wm2=1000.0,
                wind_speed_10m=5.0,
                wind_speed_100m=10.0,
            )
        ]
    )
    out = build_features(frame, _ordinal_oni())
    for lag in ENSO_LAG_MONTHS:
        assert enso_lag_column(lag) in out.columns
    assert "clearsky_index" in out.columns
    assert "wind_shear_exponent" in out.columns
    # original canonical columns are preserved
    assert "ghi_wm2" in out.columns
