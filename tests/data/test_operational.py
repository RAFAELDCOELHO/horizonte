"""D+1 operational dataset: issue-time anchoring and point-in-time guarantees."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import (
    NWP_FEATURE_PREFIX,
    OBS_FEATURES,
    LeakageError,
    NwpSpec,
    _at,
    _last_valid,
    assert_point_in_time,
    build_d1_frame,
    hour_shift_lookup,
    issue_time,
    nwp_feature_names,
    obs_cutoff,
    oni_publication_date,
)
from data.sources.open_meteo import NWP_VARIABLES, nwp_column


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=FORTALEZA_TZ)


HOURS = pd.date_range(_ts("2025-01-01 00:00"), _ts("2026-02-28 23:00"), freq="1h")
ISSUE = pd.DatetimeIndex([pd.Timestamp("2026-01-10"), pd.Timestamp("2026-02-01")])


def _gen() -> pd.Series:
    # Strictly increasing so every lookup is uniquely identifiable.
    return pd.Series(np.arange(len(HOURS), dtype=float), index=HOURS)


def _clearsky() -> pd.Series:
    hour = HOURS.hour
    return pd.Series(np.where((hour >= 6) & (hour <= 17), 500.0, 0.0), index=HOURS)


def _oni() -> pd.Series:
    months = pd.date_range("2024-01-31", "2026-01-31", freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


def _build(gen: pd.Series | None = None, **kwargs) -> tuple:  # noqa: ANN003
    return build_d1_frame(
        _gen() if gen is None else gen,
        ISSUE,
        clearsky=_clearsky(),
        oni=_oni(),
        **kwargs,
    )


def _row(frame: pd.DataFrame, issue: str, hour: int) -> pd.Series:
    mask = (frame["issue_date"] == pd.Timestamp(issue)) & (frame["hour"] == hour)
    return frame.loc[mask].iloc[0]


# --------------------------------------------------------------------------- #
# Clock anchors
# --------------------------------------------------------------------------- #


def test_issue_time_and_cutoff() -> None:
    day = pd.Timestamp("2026-01-10")
    assert issue_time(day) == _ts("2026-01-10 13:00")
    assert obs_cutoff(day) == _ts("2026-01-09 23:00")


def test_issue_time_keeps_the_callers_unit_whatever_was_cached_first() -> None:
    """ns and us Timestamps of one day hash alike; the cache must not leak the unit."""
    day = pd.Timestamp("2031-03-04")  # a day no other test caches
    assert issue_time(day.as_unit("ns")).unit == "ns"
    assert issue_time(day.as_unit("us")).unit == "us"
    assert obs_cutoff(day.as_unit("ns")).unit == "ns"


def test_oni_publication_is_mid_month_two_months_after_center() -> None:
    # JAS 2026 (center Aug) was observed live on 2026-10-03; we assume the 15th.
    assert oni_publication_date(pd.Timestamp("2026-08-31")) == _ts("2026-10-15")


# --------------------------------------------------------------------------- #
# Shape + feature values
# --------------------------------------------------------------------------- #


def test_one_row_per_target_hour_of_d_plus_1() -> None:
    frame, _ = _build()
    assert len(frame) == 24 * len(ISSUE)
    row = _row(frame, "2026-01-10", 7)
    assert row["target_time"] == _ts("2026-01-11 07:00")


def test_observation_features_values() -> None:
    gen = _gen()
    frame, _ = _build(gen)
    row = _row(frame, "2026-01-10", 7)
    assert row["same_hour_d1"] == gen[_ts("2026-01-09 07:00")]
    assert row["same_hour_d7"] == gen[_ts("2026-01-03 07:00")]
    assert row["last_obs"] == gen[_ts("2026-01-09 23:00")]
    day_before = gen[_ts("2026-01-09 00:00") : _ts("2026-01-09 23:00")]
    assert row["mean_24h"] == pytest.approx(day_before.mean())
    assert row["y"] == gen[_ts("2026-01-11 07:00")]


def test_scale_is_trailing_365d_max_at_cutoff() -> None:
    gen = _gen()
    frame, _ = _build(gen)
    assert _row(frame, "2026-01-10", 0)["scale"] == gen[_ts("2026-01-09 23:00")]


def test_kt_d1_is_daily_clearsky_index_of_d_minus_1() -> None:
    gen, cs = _gen(), _clearsky()
    frame, _ = _build(gen)
    day = slice(_ts("2026-01-09 00:00"), _ts("2026-01-09 23:00"))
    expected = gen[day].sum() / cs[day].sum()
    assert _row(frame, "2026-01-10", 12)["kt_d1"] == pytest.approx(expected)


def test_last_obs_skips_gap_and_reports_true_timestamp() -> None:
    gen = _gen()
    gen[_ts("2026-01-09 23:00")] = np.nan
    frame, prov = _build(gen)
    row = _row(frame, "2026-01-10", 0)
    assert row["last_obs"] == gen[_ts("2026-01-09 22:00")]
    assert prov.loc[row.name, "last_obs"] == _ts("2026-01-09 22:00")


# --------------------------------------------------------------------------- #
# Leakage: no feature may carry a timestamp > D-1 23:00
# --------------------------------------------------------------------------- #


def test_no_observation_or_enso_feature_after_cutoff() -> None:
    frame, prov = _build()
    cutoff = frame["issue_date"].map(obs_cutoff)
    checked = [*OBS_FEATURES, *[c for c in prov.columns if c.startswith("enso_")]]
    assert len(checked) > len(OBS_FEATURES)  # ENSO columns are present
    for feature in checked:
        too_new = prov[feature] > cutoff
        assert not too_new.any(), f"{feature} uses data after D-1 23:00"
    assert_point_in_time(frame, prov)


def test_features_invariant_to_future_data() -> None:
    clean, _ = _build()
    poisoned_gen = _gen()
    poisoned_gen[poisoned_gen.index > obs_cutoff(ISSUE[0])] = 1e9
    poisoned, _ = _build(poisoned_gen)
    features = [c for c in clean.columns if c != "y"]
    first = clean["issue_date"] == ISSUE[0]
    pd.testing.assert_frame_equal(
        clean.loc[first, features], poisoned.loc[first, features]
    )


def test_gate_raises_on_tampered_provenance() -> None:
    frame, prov = _build()
    prov = prov.copy()
    prov.loc[prov.index[0], "same_hour_d1"] = frame["target_time"].iloc[0]
    with pytest.raises(LeakageError, match="same_hour_d1"):
        assert_point_in_time(frame, prov)


def test_enso_lag_2_would_be_unpublished_early_in_month() -> None:
    # Target month t, lag 2 -> center t-2, published on the 15th of month t.
    frame, prov = _build(enso_lags=(2,))
    with pytest.raises(LeakageError, match="enso"):
        assert_point_in_time(frame, prov)


# --------------------------------------------------------------------------- #
# NWP: version chosen per target hour, run available before issue
# --------------------------------------------------------------------------- #


def _nwp() -> pd.DataFrame:
    frame = pd.DataFrame({"timestamp": HOURS, "location_id": "petrolina"})
    for var in NWP_VARIABLES:
        frame[nwp_column(var, 1)] = 1.0
        frame[nwp_column(var, 2)] = 2.0
    return frame


def test_nwp_uses_day1_early_and_day2_late() -> None:
    frame, prov = _build(nwp=_nwp(), nwp_sites=("petrolina",))
    col = f"{NWP_FEATURE_PREFIX}wind_speed_100m_petrolina"
    assert _row(frame, "2026-01-10", 8)[col] == 1.0
    assert _row(frame, "2026-01-10", 9)[col] == 2.0
    issue = frame["issue_date"].map(issue_time)
    nwp_cols = [c for c in prov.columns if c.startswith(NWP_FEATURE_PREFIX)]
    assert nwp_cols
    for c in nwp_cols:
        assert (prov[c] <= issue).all(), c
    assert_point_in_time(frame, prov)


def _other_nwp(value: float) -> pd.DataFrame:
    frame = _nwp().copy()
    for var in NWP_VARIABLES:
        frame[nwp_column(var, 1)] = value
        frame[nwp_column(var, 2)] = value + 1
    return frame


def test_extra_nwp_adds_tagged_columns_and_leaves_gfs_untouched() -> None:
    alone, _ = _build(nwp=_nwp(), nwp_sites=("petrolina",))
    both, prov = _build(
        nwp=_nwp(),
        nwp_sites=("petrolina",),
        extra_nwp={"ecmwf_ifs025": _other_nwp(10.0), "icon_global": _other_nwp(20.0)},
    )
    gfs = nwp_feature_names("petrolina")
    assert gfs == [c for c in alone.columns if c.startswith(NWP_FEATURE_PREFIX)]
    pd.testing.assert_frame_equal(alone, both[alone.columns])  # same GFS schema
    ifs = nwp_feature_names("petrolina", "ecmwf_ifs025")
    assert ifs[0] == f"{NWP_FEATURE_PREFIX}ifs_shortwave_radiation_petrolina"
    assert set(both.columns) - set(alone.columns) == {
        *ifs,
        *nwp_feature_names("petrolina", "icon_global"),
    }
    # same version rule per model: day1 early (08 h), day2 late (09 h)
    wind = f"{NWP_FEATURE_PREFIX}icon_wind_speed_100m_petrolina"
    assert _row(both, "2026-01-10", 8)[wind] == 20.0
    assert _row(both, "2026-01-10", 9)[wind] == 21.0
    assert_point_in_time(both, prov)  # extra models pass the same gate


def test_gate_catches_a_leaking_extra_model() -> None:
    frame, prov = _build(
        nwp=_nwp(),
        nwp_sites=("petrolina",),
        extra_nwp={"ecmwf_ifs025": _other_nwp(10.0)},
    )
    col = nwp_feature_names("petrolina", "ecmwf_ifs025")[0]
    prov[col] = prov[col] + pd.Timedelta(days=2)
    with pytest.raises(LeakageError, match="ifs_"):
        assert_point_in_time(frame, prov)


def test_clearsky_is_zero_at_night_and_peaks_near_local_noon() -> None:
    from data.operational import clearsky_ghi

    index = pd.date_range(_ts("2026-03-21 00:00"), periods=24, freq="1h")
    cs = clearsky_ghi(("juazeiro", "petrolina", "caetite"), index)
    assert cs[_ts("2026-03-21 01:00")] == 0.0
    assert 900 < cs.max() < 1200
    assert cs.idxmax().hour in (11, 12)


def test_daily_aggregates_are_nan_when_d_minus_1_has_gaps() -> None:
    # A partial day would silently bias sums/means low; require all 24 hours.
    gen = _gen()
    gen[_ts("2026-01-09 10:00") : _ts("2026-01-09 13:00")] = np.nan
    frame, _ = _build(gen)
    row = _row(frame, "2026-01-10", 12)
    assert np.isnan(row["kt_d1"]) and np.isnan(row["mean_24h"])


def test_merge_hourly_prefers_fresh_values_and_keeps_history() -> None:
    from data.operational import merge_hourly

    t = pd.date_range(_ts("2026-10-01 00:00"), periods=4, freq="1h")
    store = pd.DataFrame({"timestamp": t[:3], "ne_sol": [1.0, 2.0, 3.0]})
    fresh = pd.DataFrame({"timestamp": t[2:], "ne_sol": [30.0, 40.0]})  # revised
    merged = merge_hourly(store, fresh)
    assert merged["timestamp"].tolist() == list(t)
    assert merged["ne_sol"].tolist() == [1.0, 2.0, 30.0, 40.0]
    assert store["ne_sol"].tolist() == [1.0, 2.0, 3.0]  # input untouched


# --------------------------------------------------------------------------- #
# Calendar feature: hol_today describes the target day (D+1), like dow
# --------------------------------------------------------------------------- #


def test_hol_today_flags_the_target_day_and_passes_the_gate() -> None:
    hours = pd.date_range(_ts("2026-09-25 00:00"), _ts("2026-10-15 23:00"), freq="1h")
    gen = pd.Series(np.arange(len(hours), dtype=float), index=hours)
    cs = pd.Series(500.0, index=hours)
    oni = pd.Series(
        [0.0, 0.0], index=pd.to_datetime(["2026-07-31", "2026-08-31"]), name="oni_anom"
    )
    # Issue 10-11 -> target 10-12 (Nossa Senhora, Mon); 10-12 -> target 10-13 (Tue).
    issues = pd.DatetimeIndex(["2026-10-11", "2026-10-12"])
    frame, prov = build_d1_frame(gen, issues, clearsky=cs, oni=oni, enso_lags=(3,))
    by_issue = frame.groupby("issue_date")["hol_today"].agg(["min", "max"])
    assert by_issue.loc[pd.Timestamp("2026-10-11")].tolist() == [1, 1]
    assert by_issue.loc[pd.Timestamp("2026-10-12")].tolist() == [0, 0]
    assert "hol_today" not in prov.columns  # calendar: nothing observed
    assert_point_in_time(frame, prov)


def _ramp_nwp(site: str = "petrolina") -> pd.DataFrame:
    """Wind that identifies its own valid hour (hours since 2025-01-01) in version 1,
    +1000 in version 2: every shifted lookup is traceable."""
    valid = pd.date_range(_ts("2025-01-01 00:00"), _ts("2026-03-05 00:00"), freq="1h")
    frame = pd.DataFrame({"timestamp": valid, "location_id": site})
    hours = np.arange(len(valid), dtype=float)
    for var in NWP_VARIABLES:
        frame[nwp_column(var, 1)] = hours
        frame[nwp_column(var, 2)] = hours + 1000
    return frame


def test_nwp_spec_hour_shifts_read_the_shifted_hour_with_the_same_version_rule() -> (
    None
):
    ramp = _ramp_nwp()
    lookups = tuple(hour_shift_lookup("wind_speed_100m", s) for s in (-24, -1, 0, 1, 3))
    frame, prov = _build(
        nwp=ramp,
        nwp_sites=("petrolina",),
        nwp_specs=[NwpSpec(ramp, ("petrolina",), lookups)],
    )
    t0 = _ts("2026-01-11 00:00")  # target hour 00 of D+1 for issue 2026-01-10
    h0 = (t0 - _ts("2025-01-01 00:00")) / pd.Timedelta(hours=1)
    row = _row(frame, "2026-01-10", 0)
    name = lambda tag: f"{NWP_FEATURE_PREFIX}wind_speed_100m{tag}_petrolina"  # noqa: E731
    # version 1 (runs of D-1 12z .. D 06z) serves D 21 h .. D+1 08 h, so all of these
    assert row[name("")] == h0 and row[name("_p1")] == h0 + 1
    assert row[name("_m1")] == h0 - 1 and row[name("_m24")] == h0 - 24
    # a shift of the 08 h target into 09 h flips to version 2, like the production rule
    late = _row(frame, "2026-01-10", 8)
    assert late[name("_p1")] == h0 + 9 + 1000
    issue = frame["issue_date"].map(issue_time)
    for column in (c for c in prov.columns if c.startswith(NWP_FEATURE_PREFIX)):
        assert (prov[column] <= issue).all(), column
    assert_point_in_time(frame, prov)


def test_nwp_spec_columns_are_named_by_model_site_and_shift() -> None:
    assert nwp_feature_names(
        "petrolina_ne", "icon_global", (hour_shift_lookup("wind_speed_100m", -3),)
    ) == [f"{NWP_FEATURE_PREFIX}icon_wind_speed_100m_m3_petrolina_ne"]
    assert hour_shift_lookup("wind_speed_100m", 0) == ("wind_speed_100m", "", 0)


def _hourly(start: str, n: int, tz: str | None = FORTALEZA_TZ) -> pd.Series:
    idx = pd.date_range(start, periods=n, freq="1h", tz=tz)
    return pd.Series(np.arange(float(n)), index=idx)


def test_at_refuses_a_naive_index_against_an_aware_series() -> None:
    """tz mismatch used to reindex to all-NaN without a word."""
    aware = _hourly("2026-10-01", 5)
    naive = pd.DatetimeIndex(pd.date_range("2026-10-01", periods=3, freq="1h"))
    with pytest.raises(ValueError, match="timezone"):
        _at(aware, naive)
    with pytest.raises(ValueError, match="timezone"):
        _at(aware.tz_localize(None), aware.index[:2])
    np.testing.assert_array_equal(_at(aware, aware.index[:2]), [0.0, 1.0])


def test_last_valid_max_age_turns_a_stale_value_into_nan() -> None:
    series = _hourly("2026-10-01", 3)  # last valid 02:00
    cutoff = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-10-01 05:00", tz=FORTALEZA_TZ),
            pd.Timestamp("2026-10-04 05:00", tz=FORTALEZA_TZ),
        ]
    )
    values, stamps = _last_valid(series, cutoff)  # default: no limit (as before)
    assert list(values) == [2.0, 2.0]
    values, stamps = _last_valid(series, cutoff, max_age=pd.Timedelta(hours=48))
    assert values[0] == 2.0 and np.isnan(values[1])
    assert pd.isna(stamps.iloc[1])  # no provenance for a value that was refused
