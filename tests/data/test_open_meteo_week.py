"""Weekly (D+1..D+6) generalisation of the Open-Meteo client: ``lead_days``."""

from __future__ import annotations

from datetime import date

import httpx
import numpy as np
import pandas as pd
import pytest
import respx
from pydantic import ValidationError

from data.contracts import FORTALEZA_TZ
from data.locations import PETROLINA
from data.sources.open_meteo import (
    NWP_VARIABLES,
    PREVIOUS_RUNS_URL,
    SINGLE_RUNS_URL,
    WEEK_VERSIONS,
    PreviousRunsResponse,
    fetch_previous_runs,
    live_nwp_for_issue,
    load_or_fetch_year,
    nwp_column,
    response_to_frame,
    run_available_at,
    select_version,
)


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=FORTALEZA_TZ)


def _payload(times: list[str], versions: tuple[int, ...]) -> dict:
    hourly: dict = {"time": times}
    for var in NWP_VARIABLES:
        for version in versions:
            hourly[nwp_column(var, version)] = [1.0] * len(times)
    return {"latitude": -9.4, "longitude": -40.5, "hourly": hourly}


# --------------------------------------------------------------------------- #
# select_version(lead_days): k for 00-08 BRT, k+1 for 09-23 BRT
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("lead", range(1, 7))
def test_select_version_switches_at_09_brt_for_every_lead(lead: int) -> None:
    issue = _ts("2026-09-19 13:00")  # D 13:00 BRT
    target = pd.Timestamp("2026-09-19") + pd.Timedelta(days=lead)
    for hour in range(24):
        valid = (target + pd.Timedelta(hours=hour)).tz_localize(FORTALEZA_TZ)
        expected = lead if hour <= 8 else lead + 1
        assert select_version(valid, issue, lead) == expected, (lead, hour)


def test_select_version_default_is_lead_one() -> None:
    issue = _ts("2026-09-19 13:00")
    valid = pd.Series(pd.date_range(_ts("2026-09-20 00:00"), periods=24, freq="1h"))
    got = select_version(valid, pd.Series(issue, index=valid.index))
    assert got.tolist() == [1] * 9 + [2] * 15  # the D+1 rule, unchanged
    pd.testing.assert_series_equal(
        got, select_version(valid, pd.Series(issue, index=valid.index), 1)
    )


def test_select_version_vectorized_for_a_lead() -> None:
    issue = _ts("2026-09-19 13:00")
    valid = pd.Series(pd.date_range(_ts("2026-09-23 00:00"), periods=24, freq="1h"))
    got = select_version(valid, pd.Series(issue, index=valid.index), 4)  # D+4
    assert got.tolist() == [4] * 9 + [5] * 15


def test_select_version_raises_when_no_version_of_the_lead_is_available() -> None:
    # D+3 hour 12 BRT with lead 1: runs D+2 12z / D+1 12z are far from available?
    # No: they are *older*; the failure is a too-NEW pair (lead 0/1 for D+1).
    issue = _ts("2026-09-19 13:00")
    with pytest.raises(ValueError):
        select_version(_ts("2026-09-20 12:00"), issue, 0)  # runs of D+1 12z / D 12z


def test_every_selected_version_was_available_at_issue() -> None:
    issue = _ts("2026-09-19 13:00")
    for lead in range(1, 7):
        valid = pd.Series(
            pd.date_range(
                _ts("2026-09-19 00:00") + pd.Timedelta(days=lead), periods=25, freq="1h"
            )
        )
        version = select_version(valid, pd.Series(issue, index=valid.index), lead)
        for v, when in zip(version, valid, strict=True):
            assert run_available_at(when, int(v)) <= issue


# --------------------------------------------------------------------------- #
# Versions are parametrisable end to end
# --------------------------------------------------------------------------- #


def test_validator_reads_versions_from_context() -> None:
    payload = _payload(["2026-01-01T03:00"], WEEK_VERSIONS)
    parsed = PreviousRunsResponse.model_validate(
        payload, context={"versions": WEEK_VERSIONS}
    )
    frame = response_to_frame(parsed, "x", WEEK_VERSIONS)
    assert nwp_column("wind_speed_100m", 7) in frame.columns
    with pytest.raises(ValidationError, match="previous_day3"):
        PreviousRunsResponse.model_validate(
            _payload(["2026-01-01T03:00"], (1, 2)), context={"versions": WEEK_VERSIONS}
        )


@respx.mock
def test_fetch_previous_runs_requests_the_given_versions() -> None:
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(
            200, json=_payload(["2026-01-01T03:00"], WEEK_VERSIONS)
        )
    )
    frame = fetch_previous_runs(
        PETROLINA,
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-01"),
        versions=WEEK_VERSIONS,
    )
    hourly = route.calls[0].request.url.params["hourly"].split(",")
    assert nwp_column("wind_speed_100m", 7) in hourly and len(hourly) == 4 * 7
    assert nwp_column("wind_speed_100m", 7) in frame.columns


@respx.mock
def test_load_or_fetch_year_reaches_ahead_days(tmp_path) -> None:  # noqa: ANN001
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(
            200, json=_payload(["2026-10-20T03:00"], WEEK_VERSIONS)
        )
    )
    load_or_fetch_year(
        PETROLINA,
        2026,
        root=tmp_path,
        today=date(2026, 10, 13),
        versions=WEEK_VERSIONS,
        ahead_days=7,
    )
    assert route.calls[0].request.url.params["end_date"] == "2026-10-20"


# --------------------------------------------------------------------------- #
# Live path with lead_days: only runs available at the issue are requested
# --------------------------------------------------------------------------- #


def _single_run_payload(init: str, hours: int, base: float = 0.0) -> dict:
    times = pd.date_range(init, periods=hours, freq="1h").strftime("%Y-%m-%dT%H:%M")
    hourly: dict = {"time": list(times)}
    for i, var in enumerate(NWP_VARIABLES):
        hourly[var] = [base + i] * hours
    return {"latitude": -9.4, "longitude": -40.5, "hourly": hourly}


@respx.mock
def test_live_nwp_with_lead_days_requests_only_available_runs() -> None:
    sizes: list[int] = []

    def reply(request: httpx.Request) -> httpx.Response:
        days = int(request.url.params["forecast_days"])
        sizes.append(days)
        return httpx.Response(
            200, json=_single_run_payload(request.url.params["run"], days * 24)
        )

    route = respx.get(SINGLE_RUNS_URL).mock(side_effect=reply)
    issue = _ts("2026-10-13 13:00")
    frame = live_nwp_for_issue((PETROLINA,), issue, lead_days=range(2, 7))
    inits = [pd.Timestamp(c.request.url.params["run"], tz="UTC") for c in route.calls]
    assert inits
    assert all(i + pd.Timedelta(hours=8) <= issue for i in inits)  # never D 12z+
    by_time = frame.set_index("timestamp")
    assert by_time.index.min() == _ts("2026-10-15 00:00")  # D+2 00:00
    assert by_time.index.max() == _ts("2026-10-20 00:00")  # D+6 + 1 h-label (D+7)
    # D+6 hour 05 BRT: version 6 (run D 00z+... available) and 7; both filled.
    row = by_time.loc[_ts("2026-10-19 05:00")]
    for version in (6, 7):
        assert not np.isnan(row[nwp_column("wind_speed_100m", version)])
    # D+6 hour 12 BRT: version 6 would be the run D+6 12z-6d = D 12z: unavailable.
    late = by_time.loc[_ts("2026-10-19 12:00")]
    assert np.isnan(late[nwp_column("wind_speed_100m", 6)])
    assert not np.isnan(late[nwp_column("wind_speed_100m", 7)])
    assert max(sizes) >= 8  # a lead-7 run needs > 4 days of output


@respx.mock
def test_live_nwp_default_keeps_four_forecast_days() -> None:
    route = respx.get(SINGLE_RUNS_URL).mock(
        side_effect=lambda r: httpx.Response(
            200, json=_single_run_payload(r.url.params["run"], 96)
        )
    )
    live_nwp_for_issue((PETROLINA,), _ts("2026-10-13 13:00"))
    assert {c.request.url.params["forecast_days"] for c in route.calls} == {"4"}
