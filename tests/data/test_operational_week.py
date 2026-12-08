"""build_d1_frame(lead_days=k): target day D+k, same point-in-time gate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import data.operational as operational
from data.contracts import FORTALEZA_TZ
from data.operational import (
    NWP_FEATURE_PREFIX,
    LeakageError,
    assert_point_in_time,
    build_d1_frame,
    effective_nwp_version,
    issue_time,
)
from data.sources.open_meteo import NWP_VARIABLES, WEEK_VERSIONS, nwp_column


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=FORTALEZA_TZ)


HOURS = pd.date_range(_ts("2025-01-01 00:00"), _ts("2026-02-28 23:00"), freq="1h")
DAY = pd.Timestamp("2026-01-10")
SITE = "x"


def _build(lead: int, nwp_transform=None, **kwargs):  # noqa: ANN001, ANN003, ANN202
    gen = pd.Series(np.arange(len(HOURS), dtype=float), index=HOURS)
    clearsky = pd.Series(
        np.where(HOURS.hour.isin(range(6, 18)), 500.0, 0.0), index=HOURS
    )
    months = pd.date_range("2024-01-31", "2026-01-31", freq="ME")
    oni = pd.Series(np.linspace(-1, 1, len(months)), index=months)
    nwp = pd.DataFrame({"timestamp": HOURS, "location_id": SITE})
    for var in NWP_VARIABLES:
        for version in WEEK_VERSIONS:
            nwp[nwp_column(var, version)] = float(version)  # value == version used
    if nwp_transform is not None:
        nwp = nwp_transform(nwp)
    return build_d1_frame(
        gen,
        pd.DatetimeIndex([DAY]),
        clearsky=clearsky,
        oni=oni,
        nwp=nwp,
        nwp_sites=[SITE],
        lead_days=lead,
        **kwargs,
    )


@pytest.mark.parametrize("lead", range(1, 7))
def test_target_time_is_midnight_of_d_plus_k_plus_hour(lead: int) -> None:
    frame, _ = _build(lead)
    expected = pd.date_range(
        _ts("2026-01-10 00:00") + pd.Timedelta(days=lead), periods=24, freq="1h"
    )
    assert frame["target_time"].tolist() == list(expected)
    assert frame["hour"].tolist() == list(range(24))


@pytest.mark.parametrize("lead", range(1, 7))
def test_nwp_version_is_k_early_and_k_plus_1_from_09(lead: int) -> None:
    frame, _ = _build(lead)
    col = f"{NWP_FEATURE_PREFIX}wind_speed_100m_{SITE}"
    expected = np.where(frame["hour"] <= 8, lead, lead + 1)
    assert frame[col].tolist() == expected.tolist()


@pytest.mark.parametrize("lead", range(1, 7))
def test_gate_passes_for_every_lead(lead: int) -> None:
    frame, prov = _build(lead)
    assert_point_in_time(frame, prov)
    nwp_prov = [c for c in prov.columns if c.startswith(NWP_FEATURE_PREFIX)]
    assert nwp_prov and (prov[nwp_prov] <= issue_time(DAY)).all().all()


@pytest.mark.parametrize(
    ("lag", "leaks"), [(1, True), (24, True), (47, True), (48, False), (168, False)]
)
def test_gate_covers_the_target_lag_columns(lag: int, leaks: bool) -> None:
    """``y_lag_{L}h`` of a D+1 row is y at target_time - L: a lag under 48 h of the
    late hours of D+1 is an observation after D-1 23:00; 48 h or more is not."""
    frame, prov = _build(1)
    frame[f"y_lag_{lag}h"] = 1.0
    if not leaks:
        assert_point_in_time(frame, prov)
        return
    with pytest.raises(LeakageError, match=f"y_lag_{lag}h"):
        assert_point_in_time(frame, prov)


def test_gate_fails_closed_on_a_target_lag_without_target_time() -> None:
    frame, prov = _build(1)
    frame = frame.drop(columns="target_time").assign(y_lag_168h=1.0)
    with pytest.raises(LeakageError, match="target_time"):
        assert_point_in_time(frame, prov)


def test_observation_features_do_not_depend_on_the_lead() -> None:
    one, _ = _build(1)
    five, _ = _build(5)
    for col in ("last_obs", "mean_24h", "same_hour_d1", "same_hour_d7", "scale"):
        assert one[col].tolist() == five[col].tolist()


@pytest.mark.parametrize("lead", [2, 4, 6])
def test_gate_catches_a_leak_from_a_run_not_yet_available(
    lead: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forcing version k for every hour uses runs published after D 13:00."""

    def always_fresh(valid, issue, lead_days=1, model=None):  # noqa: ANN001, ANN202
        return pd.Series(lead_days, index=valid.index)

    monkeypatch.setattr(operational, "select_version", always_fresh)
    frame, prov = _build(lead)
    with pytest.raises(LeakageError, match=NWP_FEATURE_PREFIX):
        assert_point_in_time(frame, prov)


def test_a_hole_in_the_fresh_run_takes_the_older_run_never_a_fill() -> None:
    """The fresh run (v1 at 00-08) has a hole at 03h: the older run of the same
    hour (v2, published earlier) is used and the provenance says so; a hole in
    every run stays NaN (features are never filled)."""
    target = _ts("2026-01-11 00:00")
    col = f"{NWP_FEATURE_PREFIX}wind_speed_100m_{SITE}"

    def holes(nwp: pd.DataFrame) -> pd.DataFrame:
        nwp = nwp.copy()
        h3, h4 = target + pd.Timedelta(hours=3), target + pd.Timedelta(hours=4)
        nwp.loc[nwp["timestamp"] == h3, nwp_column("wind_speed_100m", 1)] = np.nan
        for version in (1, 2, 3):  # every run this lead can fall back on
            nwp.loc[nwp["timestamp"] == h4, nwp_column("wind_speed_100m", version)] = (
                np.nan
            )
        return nwp

    clean, clean_prov = _build(1)
    frame, prov = _build(1, nwp_transform=holes)
    assert frame.loc[3, col] == 2.0 and np.isnan(frame.loc[4, col])
    assert prov.loc[3, col] < clean_prov.loc[3, col]  # the older run, published earlier
    others = frame.index.difference([3, 4])
    assert frame.loc[others, col].tolist() == clean.loc[others, col].tolist()
    assert_point_in_time(frame.loc[others.union([3])], prov.loc[others.union([3])])


def test_the_row_knows_it_fell_back_and_the_logged_version_is_the_used_one() -> None:
    """``older_run_used`` marks exactly the hours whose fresh run had a hole; the
    version a log records follows it (older run), not the schedule."""
    target = _ts("2026-01-11 00:00")

    def hole(nwp: pd.DataFrame) -> pd.DataFrame:
        nwp = nwp.copy()
        at = nwp["timestamp"] == target + pd.Timedelta(hours=3)
        nwp.loc[at, nwp_column("wind_speed_100m", 1)] = np.nan
        return nwp

    clean, _ = _build(1)
    frame, _ = _build(1, nwp_transform=hole)
    assert not clean["older_run_used"].any()
    assert frame.index[frame["older_run_used"]].tolist() == [3]
    scheduled = np.where(frame["hour"] <= 8, 1, 2)  # what select_version says
    used = effective_nwp_version(scheduled, frame["older_run_used"].to_numpy(), 2)
    expected = scheduled.copy()
    expected[3] = 2  # hour 03: scheduled v1, but the older run was used
    assert used.tolist() == expected.tolist()


def test_a_frame_built_without_nwp_still_has_the_older_run_column() -> None:
    """The forecast logs read ``older_run_used`` unconditionally."""
    gen = pd.Series(np.arange(len(HOURS), dtype=float), index=HOURS)
    clearsky = pd.Series(
        np.where(HOURS.hour.isin(range(6, 18)), 500.0, 0.0), index=HOURS
    )
    months = pd.date_range("2024-01-31", "2026-01-31", freq="ME")
    oni = pd.Series(np.linspace(-1, 1, len(months)), index=months)
    frame, _ = build_d1_frame(
        gen, pd.DatetimeIndex([DAY]), clearsky=clearsky, oni=oni, nwp=None
    )
    assert frame["older_run_used"].tolist() == [False] * len(frame)


def test_a_hole_in_the_older_run_takes_one_more_day_back_and_the_log_knows() -> None:
    """09-23h already use the older run (v2); a hole there (GFS 100 m wind 09-14h on
    2026-10-17) takes v3, published a day earlier, when it was fetched. The row
    records v3, and without a v3 column (the D+1 training cache) it stays NaN."""
    target = _ts("2026-01-11 00:00")
    col = f"{NWP_FEATURE_PREFIX}wind_speed_100m_{SITE}"

    def hole(nwp: pd.DataFrame) -> pd.DataFrame:
        nwp = nwp.copy()
        at = nwp["timestamp"] == target + pd.Timedelta(hours=10)
        nwp.loc[at, nwp_column("wind_speed_100m", 2)] = np.nan
        return nwp

    clean, clean_prov = _build(1)
    frame, prov = _build(1, nwp_transform=hole)
    assert frame.loc[10, col] == 3.0
    assert prov.loc[10, col] < clean_prov.loc[10, col]
    assert frame.index[frame["older_run_used"]].tolist() == [10]
    assert frame["older_run_version"].tolist() == [
        3 if h == 10 else 0 for h in range(24)
    ]
    assert_point_in_time(frame, prov)
    scheduled = np.where(frame["hour"] <= 8, 1, 2)
    used = effective_nwp_version(
        scheduled,
        frame["older_run_used"].to_numpy(),
        frame["older_run_version"].to_numpy(),
    )
    assert used[10] == 3 and used[9] == 2

    def pair_only(nwp: pd.DataFrame) -> pd.DataFrame:
        keep = [
            c
            for c in nwp.columns
            if not c.endswith(tuple(f"_previous_day{v}" for v in range(3, 8)))
        ]
        return hole(nwp[keep])

    frame2, _ = _build(1, nwp_transform=pair_only)
    assert np.isnan(frame2.loc[10, col]) and not frame2["older_run_used"].any()
