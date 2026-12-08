"""Open-Meteo Previous Runs client: run-version rule, schema, cache."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
import respx
from pydantic import ValidationError

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.locations import PETROLINA
from data.sources import open_meteo
from data.sources.open_meteo import (
    MODEL_AVAILABILITY_DELAY,
    NWP_MODELS,
    NWP_VARIABLES,
    PREVIOUS_RUNS_URL,
    PreviousRunsResponse,
    fetch_previous_runs,
    load_or_fetch_year,
    nwp_column,
    response_to_frame,
    run_available_at,
    run_init_utc,
    select_version,
)


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=FORTALEZA_TZ)


def _payload(times: list[str], value: float = 1.0) -> dict:
    hourly: dict = {"time": times}
    for var in NWP_VARIABLES:
        for version in (1, 2):
            hourly[nwp_column(var, version)] = [value] * len(times)
    return {"latitude": -9.4, "longitude": -40.5, "hourly": hourly}


# --------------------------------------------------------------------------- #
# Run-version rule (verified empirically against the Single Runs API)
# --------------------------------------------------------------------------- #


def test_run_init_is_floor6_minus_n_days_in_utc() -> None:
    valid = pd.Timestamp("2026-09-20 13:00", tz="UTC")
    assert run_init_utc(valid, 1) == pd.Timestamp("2026-09-19 12:00", tz="UTC")
    assert run_init_utc(valid, 2) == pd.Timestamp("2026-09-18 12:00", tz="UTC")


def test_run_init_accepts_utc_minus_3_valid_times() -> None:
    # 2026-09-20 05:00 BRT == 08:00 UTC -> floor6 06:00 UTC -> minus one day.
    assert run_init_utc(_ts("2026-09-20 05:00"), 1) == pd.Timestamp(
        "2026-09-19 06:00", tz="UTC"
    )


def test_select_version_day1_only_for_early_target_hours() -> None:
    issue = _ts("2026-09-19 13:00")  # D 13:00 BRT
    early = _ts("2026-09-20 08:00")  # D+1 08:00 BRT -> run D 06z
    late = _ts("2026-09-20 09:00")  # D+1 09:00 BRT -> run D 12z (not out yet)
    assert select_version(early, issue) == 1
    assert select_version(late, issue) == 2


def test_selected_run_is_always_available_before_issue() -> None:
    issue = _ts("2026-03-10 13:00")
    targets = pd.date_range(_ts("2026-03-11 00:00"), periods=25, freq="1h")
    for valid in targets:
        version = select_version(valid, issue)
        assert run_available_at(valid, version) <= issue


def test_select_version_vectorized_matches_scalar() -> None:
    issue = pd.Series([_ts("2026-03-10 13:00")] * 24)
    valid = pd.Series(pd.date_range(_ts("2026-03-11 00:00"), periods=24, freq="1h"))
    vector = select_version(valid, issue)
    scalar = [select_version(v, i) for v, i in zip(valid, issue, strict=True)]
    assert list(vector) == scalar


def test_select_version_raises_when_even_day2_is_too_new() -> None:
    issue = _ts("2026-03-10 13:00")
    with pytest.raises(ValueError, match="no NWP version"):
        select_version(_ts("2026-03-12 12:00"), issue)  # D+2: day2 run = D 12z


# Per-model run clock (docs/results/multi_nwp.md). Measured 2026-10-14, 06z run:
# init -> usable at Open-Meteo, hours.
MEASURED_DELAY_H = {
    "gfs_global": 6.04,
    "ecmwf_ifs025": 7.37,
    "icon_global": 4.71,
    "ecmwf_aifs025_single": 5.77,
}


def test_every_model_has_a_measured_delay_covered_by_the_assumed_one() -> None:
    assert set(MODEL_AVAILABILITY_DELAY) == set(NWP_MODELS) == set(MEASURED_DELAY_H)
    for model, measured in MEASURED_DELAY_H.items():
        assumed = MODEL_AVAILABILITY_DELAY[model] / pd.Timedelta(hours=1)
        assert assumed >= measured, model  # never optimistic


@pytest.mark.parametrize("model", list(NWP_MODELS))
def test_selected_run_is_available_before_issue_for_every_model(model: str) -> None:
    for issue in (_ts("2026-03-10 13:00"), _ts("2026-10-14 13:00")):
        day = issue.normalize()
        targets = pd.date_range(day + pd.Timedelta(days=1), periods=25, freq="1h")
        for valid in targets:
            version = select_version(valid, issue, 1, model)
            assert run_available_at(valid, version, model) <= issue


@pytest.mark.parametrize("model", list(NWP_MODELS))
def test_per_model_selection_is_day1_early_day2_late(model: str) -> None:
    issue = _ts("2026-09-19 13:00")
    assert select_version(_ts("2026-09-20 08:00"), issue, 1, model) == 1
    assert select_version(_ts("2026-09-20 09:00"), issue, 1, model) == 2


def test_a_slower_model_would_change_the_selection() -> None:
    """The per-model clock is live: with a 10 h+ delay D 06z is not out at 13:00."""
    slow = "ecmwf_ifs025"
    issue = _ts("2026-09-19 13:00")  # 16:00 UTC; 06z + 10.5 h = 16:30 UTC
    early = _ts("2026-09-20 08:00")  # needs the D 06z run
    original = MODEL_AVAILABILITY_DELAY[slow]
    MODEL_AVAILABILITY_DELAY[slow] = pd.Timedelta(hours=10.5)
    try:
        assert select_version(early, issue, 1, slow) == 2
        assert select_version(early, issue, 1) == 1  # GFS clock untouched
    finally:
        MODEL_AVAILABILITY_DELAY[slow] = original


def test_unknown_model_fails_closed() -> None:
    with pytest.raises(KeyError):
        run_available_at(_ts("2026-09-20 08:00"), 1, "made_up_model")


@respx.mock
def test_fetch_previous_runs_sends_the_requested_model() -> None:
    route = respx.get(PREVIOUS_RUNS_URL).respond(
        json=_payload(["2026-01-01T00:00"], 3.0)
    )
    frame = fetch_previous_runs(
        PETROLINA,
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-01"),
        model="ecmwf_ifs025",
    )
    assert route.calls.last.request.url.params["models"] == "ecmwf_ifs025"
    assert (frame[nwp_column("wind_speed_100m", 1)] == 3.0).all()


@respx.mock
def test_fetch_previous_runs_asks_for_and_validates_extra_variables() -> None:
    extra = ("wind_speed_10m", "wind_direction_100m", "surface_pressure")
    hourly: dict = {"time": ["2026-01-01T00:00", "2026-01-01T01:00"]}
    for var in extra:
        for version in (1, 2):
            hourly[nwp_column(var, version)] = [
                900.0 if var == "surface_pressure" else 5.0,
                None,
            ]
    route = respx.get(PREVIOUS_RUNS_URL).respond(
        json={"latitude": 0, "longitude": 0, "hourly": hourly}
    )
    frame = fetch_previous_runs(
        PETROLINA,
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-01"),
        variables=extra,
    )
    asked = route.calls.last.request.url.params["hourly"].split(",")
    assert sorted(asked) == sorted(nwp_column(v, n) for v in extra for n in (1, 2))
    assert frame[nwp_column("wind_speed_10m", 1)].isna().tolist() == [False, True]
    assert nwp_column("wind_speed_100m", 1) not in frame.columns  # only what was asked


@respx.mock
def test_extra_variable_out_of_range_is_rejected() -> None:
    hourly = {"time": ["2026-01-01T00:00"]}
    for version in (1, 2):
        hourly[nwp_column("wind_direction_100m", version)] = [400.0]
    respx.get(PREVIOUS_RUNS_URL).respond(
        json={"latitude": 0, "longitude": 0, "hourly": hourly}
    )
    with pytest.raises(ValidationError, match="wind_direction_100m"):
        fetch_previous_runs(
            PETROLINA,
            pd.Timestamp("2026-01-01"),
            pd.Timestamp("2026-01-01"),
            variables=("wind_direction_100m",),
        )


# --------------------------------------------------------------------------- #
# Schema (pydantic v2)
# --------------------------------------------------------------------------- #


def test_schema_accepts_valid_payload() -> None:
    parsed = PreviousRunsResponse.model_validate(
        _payload(["2026-01-01T00:00", "2026-01-01T01:00"])
    )
    assert len(parsed.hourly.time) == 2


def test_schema_accepts_nulls() -> None:
    payload = _payload(["2026-01-01T00:00"])
    payload["hourly"][nwp_column("cloud_cover", 2)] = [None]
    PreviousRunsResponse.model_validate(payload)


def test_schema_rejects_missing_variable() -> None:
    payload = _payload(["2026-01-01T00:00"])
    del payload["hourly"][nwp_column("wind_speed_100m", 1)]
    with pytest.raises(ValidationError, match="missing"):
        PreviousRunsResponse.model_validate(payload)


def test_schema_rejects_length_mismatch() -> None:
    payload = _payload(["2026-01-01T00:00", "2026-01-01T01:00"])
    payload["hourly"][nwp_column("temperature_2m", 1)] = [25.0]
    with pytest.raises(ValidationError, match="length"):
        PreviousRunsResponse.model_validate(payload)


@pytest.mark.parametrize(
    ("variable", "bad"),
    [
        ("shortwave_radiation", -5.0),
        ("cloud_cover", 120.0),
        ("wind_speed_100m", -1.0),
        ("temperature_2m", 80.0),
    ],
)
def test_schema_rejects_out_of_range(variable: str, bad: float) -> None:
    payload = _payload(["2026-01-01T00:00"])
    payload["hourly"][nwp_column(variable, 1)] = [bad]
    with pytest.raises(ValidationError, match="range"):
        PreviousRunsResponse.model_validate(payload)


def test_cloud_cover_rounding_artifact_is_accepted_and_clipped() -> None:
    # Live GFS archive has ~0.05% of cloud_cover at 101 / -1 (rounding).
    payload = _payload(["2026-01-01T00:00", "2026-01-01T01:00"])
    payload["hourly"][nwp_column("cloud_cover", 1)] = [101.0, -1.0]
    frame = response_to_frame(PreviousRunsResponse.model_validate(payload), "x")
    assert frame[nwp_column("cloud_cover", 1)].tolist() == [100.0, 0.0]


def test_response_to_frame_converts_gmt_to_utc_minus_3() -> None:
    parsed = PreviousRunsResponse.model_validate(_payload(["2026-01-01T03:00"]))
    frame = response_to_frame(parsed, "petrolina")
    assert frame["timestamp"].iloc[0] == _ts("2026-01-01 00:00")
    assert frame["location_id"].iloc[0] == "petrolina"
    assert {nwp_column(v, n) for v in NWP_VARIABLES for n in (1, 2)} <= set(
        frame.columns
    )


# --------------------------------------------------------------------------- #
# Fetch + cache
# --------------------------------------------------------------------------- #


@respx.mock
def test_fetch_requests_gmt_and_fixed_model() -> None:
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_payload(["2026-01-01T03:00"]))
    )
    frame = fetch_previous_runs(
        PETROLINA, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01")
    )
    params = route.calls[0].request.url.params
    assert params["timezone"] == "GMT"
    assert params["models"] == "gfs_global"
    assert len(frame) == 1


@respx.mock
def test_api_key_switches_to_customer_host(monkeypatch) -> None:  # noqa: ANN001
    # Commercial plan: same API on the customer- host plus &apikey=.
    monkeypatch.setenv("OPEN_METEO_API_KEY", "k123")
    customer = PREVIOUS_RUNS_URL.replace("https://", "https://customer-")
    route = respx.get(customer).mock(
        return_value=httpx.Response(200, json=_payload(["2026-01-01T03:00"]))
    )
    fetch_previous_runs(
        PETROLINA, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01")
    )
    assert route.calls[0].request.url.params["apikey"] == "k123"


@respx.mock
def test_fetch_retries_transient_empty_body() -> None:
    # Observed live: a 200 with an empty body while the server took ~30 s.
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        side_effect=[
            httpx.Response(200, content=b""),
            httpx.Response(200, json=_payload(["2026-01-01T03:00"])),
        ]
    )
    frame = fetch_previous_runs(
        PETROLINA, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01")
    )
    assert route.call_count == 2 and len(frame) == 1


@respx.mock
def test_fetch_gives_up_with_source_error() -> None:
    respx.get(PREVIOUS_RUNS_URL).mock(return_value=httpx.Response(200, content=b""))
    with pytest.raises(SourceError):
        fetch_previous_runs(
            PETROLINA, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01")
        )


@respx.mock
def test_load_or_fetch_year_uses_cache(tmp_path) -> None:  # noqa: ANN001
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_payload(["2025-01-01T03:00"]))
    )
    first = load_or_fetch_year(PETROLINA, 2025, root=tmp_path)
    second = load_or_fetch_year(PETROLINA, 2025, root=tmp_path)
    assert route.call_count == 1
    pd.testing.assert_frame_equal(first, second)


@respx.mock
def test_offline_env_reads_current_year_from_cache_and_never_fetches(
    tmp_path,
    monkeypatch,  # noqa: ANN001
) -> None:
    from datetime import date

    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_payload(["2026-10-15T03:00"]))
    )
    cached = load_or_fetch_year(
        PETROLINA, 2026, root=tmp_path, today=date(2026, 10, 13)
    )
    monkeypatch.setenv("NEML_NWP_OFFLINE", "1")
    again = load_or_fetch_year(PETROLINA, 2026, root=tmp_path, today=date(2026, 10, 13))
    assert route.call_count == 1  # only the first, online call
    pd.testing.assert_frame_equal(cached, again)
    with pytest.raises(SourceError, match="NEML_NWP_OFFLINE"):
        load_or_fetch_year(PETROLINA, 2025, root=tmp_path)
    assert route.call_count == 1


@respx.mock
def test_current_year_fetch_reaches_d_plus_2_for_live_issue(tmp_path) -> None:  # noqa: ANN001
    from datetime import date

    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_payload(["2026-10-15T03:00"]))
    )
    load_or_fetch_year(PETROLINA, 2026, root=tmp_path, today=date(2026, 10, 13))
    assert route.calls[0].request.url.params["end_date"] == "2026-10-15"


# --------------------------------------------------------------------------- #
# Live path: explicit runs from the Single Runs API, same rule as training
# --------------------------------------------------------------------------- #


def _single_run_payload(init: str, hours: int = 96, base: float = 0.0) -> dict:
    times = pd.date_range(init, periods=hours, freq="1h").strftime("%Y-%m-%dT%H:%M")
    hourly: dict = {"time": list(times)}
    for i, var in enumerate(NWP_VARIABLES):
        hourly[var] = [base + i] * hours
    return {"latitude": -9.4, "longitude": -40.5, "hourly": hourly}


@respx.mock
def test_fetch_single_run_requests_exact_init() -> None:
    from data.sources.open_meteo import SINGLE_RUNS_URL, fetch_single_run

    route = respx.get(SINGLE_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_single_run_payload("2026-10-13T06:00"))
    )
    frame = fetch_single_run(PETROLINA, pd.Timestamp("2026-10-13 06:00", tz="UTC"))
    params = route.calls[0].request.url.params
    assert params["run"] == "2026-10-13T06:00"
    assert params["models"] == "gfs_global"
    assert frame["timestamp"].iloc[0] == _ts("2026-10-13 03:00")


@respx.mock
def test_live_nwp_fetches_only_runs_available_at_issue() -> None:
    from data.sources.open_meteo import SINGLE_RUNS_URL, live_nwp_for_issue

    def reply(request: httpx.Request) -> httpx.Response:
        init = request.url.params["run"]
        # Encode (day, cycle) in-range so the test sees which run fed which hour.
        base = (int(init[8:10]) - 10) * 4 + int(init[11:13]) // 6
        return httpx.Response(200, json=_single_run_payload(init, base=base))

    route = respx.get(SINGLE_RUNS_URL).mock(side_effect=reply)
    issue = _ts("2026-10-13 13:00")
    frame = live_nwp_for_issue((PETROLINA,), issue)
    runs = {call.request.url.params["run"] for call in route.calls}
    # day1 usable: D 00z, D 06z; day2: D-1 00/06/12/18z, D 00z; day3 (read only
    # when the scheduled run has a hole): D-2 00/06/12/18z. Never D 12z+.
    assert runs == {
        "2026-10-11T00:00",
        "2026-10-11T06:00",
        "2026-10-11T12:00",
        "2026-10-11T18:00",
        "2026-10-12T00:00",
        "2026-10-12T06:00",
        "2026-10-12T12:00",
        "2026-10-12T18:00",
        "2026-10-13T00:00",
        "2026-10-13T06:00",
    }
    by_time = frame.set_index("timestamp")
    col1 = nwp_column("shortwave_radiation", 1)
    col2 = nwp_column("shortwave_radiation", 2)
    # D+1 05:00 BRT = 08 UTC: day1 run D 06z (code 13), day2 run D-1 06z (9).
    assert by_time.loc[_ts("2026-10-14 05:00"), col1] == 13
    assert by_time.loc[_ts("2026-10-14 05:00"), col2] == 9
    # D+1 12:00 BRT = 15 UTC: day1 would be D 12z (unavailable) -> NaN.
    assert np.isnan(by_time.loc[_ts("2026-10-14 12:00"), col1])
    assert by_time.loc[_ts("2026-10-14 12:00"), col2] == 10  # D-1 12z
    assert by_time.index.min() == _ts("2026-10-14 00:00")
    assert by_time.index.max() == _ts("2026-10-15 00:00")  # +1 h for sw_next


@respx.mock
def test_default_today_is_brasilia_not_ci_utc(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    # 2026-12-31 22:30 BRT is already 2027-01-01 01:30 UTC on the CI runner: the
    # cached 2026 file is still the current year and must be refetched.
    import datetime as dt

    from data.sources import open_meteo as om

    class _FakeDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ANN001, ANN206
            return dt.datetime(2027, 1, 1, 1, 30, tzinfo=dt.UTC).astimezone(tz)

    monkeypatch.setattr(om, "datetime", _FakeDatetime, raising=False)

    class _UtcDate(dt.date):  # what date.today() says on a UTC runner
        @classmethod
        def today(cls):  # noqa: ANN206
            return cls(2027, 1, 1)

    monkeypatch.setattr(om, "date", _UtcDate)
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_payload(["2026-12-31T03:00"]))
    )
    path = tmp_path / PETROLINA.location_id / "2026.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"x": [1]}).to_parquet(path)  # stale cache of the current year
    load_or_fetch_year(PETROLINA, 2026, root=tmp_path)
    assert route.call_count == 1


@respx.mock
def test_grouped_live_fetch_is_one_request_per_run_and_matches_the_per_site_one() -> (
    None
):
    """``grouped=True`` asks every site in ONE request per run (comma-separated
    coordinates, the API answers a list in the same order): same frame, fewer calls."""
    from data.locations import FORTALEZA, MOSSORO
    from data.sources.open_meteo import SINGLE_RUNS_URL, live_nwp_for_issue

    def value(lat: float, init: str) -> float:
        return round(-lat, 1) + int(init[8:10]) / 10 + int(init[11:13]) / 100

    def reply(request: httpx.Request) -> httpx.Response:
        init = request.url.params["run"]
        lats = [float(x) for x in request.url.params["latitude"].split(",")]
        out = []
        for lat in lats:
            body = _single_run_payload(init, base=value(lat, init))
            body["latitude"] = lat
            out.append(body)
        return httpx.Response(200, json=out if len(out) > 1 else out[0])

    route = respx.get(SINGLE_RUNS_URL).mock(side_effect=reply)
    issue = _ts("2026-10-13 13:00")
    sites = (FORTALEZA, MOSSORO)
    kw = {"model": "ecmwf_aifs025_single"}
    single = live_nwp_for_issue(sites, issue, **kw)
    n_single = route.call_count
    route.reset()
    grouped = live_nwp_for_issue(sites, issue, grouped=True, **kw)
    assert n_single == 2 * route.call_count  # 10 runs: 2 sites each vs both at once
    for call in route.calls:
        p = call.request.url.params
        assert p["latitude"] == f"{FORTALEZA.latitude},{MOSSORO.latitude}"
        assert p["longitude"] == f"{FORTALEZA.longitude},{MOSSORO.longitude}"
        assert p["models"] == "ecmwf_aifs025_single"
    key = ["location_id", "timestamp"]
    pd.testing.assert_frame_equal(
        grouped.sort_values(key).reset_index(drop=True),
        single.sort_values(key).reset_index(drop=True),
    )


@respx.mock
def test_grouped_live_fetch_refuses_an_answer_for_another_set_of_sites() -> None:
    from data.locations import FORTALEZA, MOSSORO
    from data.sources.open_meteo import SINGLE_RUNS_URL, live_nwp_for_issue

    body = _single_run_payload("2026-10-13T00:00")
    respx.get(SINGLE_RUNS_URL).mock(return_value=httpx.Response(200, json=[body]))
    with pytest.raises(SourceError):
        live_nwp_for_issue((FORTALEZA, MOSSORO), _ts("2026-10-13 13:00"), grouped=True)


# --------------------------------------------------------------------------- #
# Backoff on 429 / 5xx and the API key never in logs or messages
# --------------------------------------------------------------------------- #


def _day() -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01")


@pytest.fixture()
def slept(monkeypatch) -> list[float]:  # noqa: ANN001
    waits: list[float] = []
    monkeypatch.setattr(open_meteo._get_json.retry, "sleep", waits.append)
    return waits


@respx.mock
def test_429_waits_at_least_ten_seconds_and_honours_retry_after(slept) -> None:  # noqa: ANN001
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "25"}),
            httpx.Response(503),  # no Retry-After: the 10 s floor
            httpx.Response(200, json=_payload(["2026-01-01T03:00"])),
        ]
    )
    assert len(fetch_previous_runs(PETROLINA, *_day())) == 1
    assert route.call_count == 3 and slept == [25.0, 10.0]


@respx.mock
def test_an_empty_body_waits_like_a_throttle_and_doubles(slept) -> None:  # noqa: ANN001
    """Regression (refit dry run 2026-10-19): three empty 200s within ~2 s failed the
    NE skew guard and blocked the NE refit; the server needs ~30 s to recover."""
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        side_effect=[
            httpx.Response(200, content=b""),
            httpx.Response(200, content=b""),
            httpx.Response(200, json=_payload(["2026-01-01T03:00"])),
        ]
    )
    assert len(fetch_previous_runs(PETROLINA, *_day())) == 1
    assert route.call_count == 3 and slept == [10.0, 20.0]


@respx.mock
def test_throttle_wait_is_capped_so_a_call_stays_under_two_minutes(slept) -> None:  # noqa: ANN001
    respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(429, headers={"Retry-After": "3600"})
    )
    with pytest.raises(SourceError):
        fetch_previous_runs(PETROLINA, *_day())
    assert slept == [open_meteo.THROTTLE_MAX_WAIT_S] * 2
    assert sum(slept) <= 120


@respx.mock
def test_an_exhausted_daily_or_hourly_quota_fails_at_once(slept) -> None:  # noqa: ANN001
    """Waiting cannot help a daily/hourly cap (the ensemble client's rule): no retry."""
    for limit in ("Daily", "Hourly"):
        slept.clear()
        route = respx.get(PREVIOUS_RUNS_URL).mock(
            return_value=httpx.Response(
                429, json={"reason": f"{limit} API request limit exceeded"}
            )
        )
        before = route.call_count  # the same route both times: count the new calls
        with pytest.raises(SourceError):
            fetch_previous_runs(PETROLINA, *_day())
        assert route.call_count - before == 1 and slept == []


def test_retry_after_http_date_and_garbage() -> None:
    soon = httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"})
    assert open_meteo._retry_after(soon) > 3600
    for bad in ("soon", "", "-5"):
        assert (
            open_meteo._retry_after(httpx.Response(429, headers={"Retry-After": bad}))
            == 0.0
        )


@respx.mock
def test_other_errors_keep_the_fast_backoff(slept) -> None:  # noqa: ANN001
    respx.get(PREVIOUS_RUNS_URL).mock(
        side_effect=[
            httpx.Response(200, content=b""),  # empty body (ValueError)
            httpx.Response(400),  # 4xx other than 429
            httpx.Response(200, json=_payload(["2026-01-01T03:00"])),
        ]
    )
    fetch_previous_runs(PETROLINA, *_day())
    # the empty body waits like a throttle (10 s); the 400 keeps the fast backoff
    assert len(slept) == 2 and slept[0] == 10.0 and slept[1] <= 2.0


# Refit 2026-11 (run 41685165562): three 120 s ReadTimeouts in a row on one
# previous-runs year killed the monthly refit after 44 min. The refit has no
# deadline, so it raises the budget with NEML_PREVIOUS_RUNS_ATTEMPTS; the daily
# emission (variable unset) keeps 3 attempts and the fast transport backoff.
_TIMEOUT = httpx.ReadTimeout("The read operation timed out")


@respx.mock
def test_daily_budget_is_three_attempts_with_the_fast_transport_backoff(
    monkeypatch, slept
) -> None:  # noqa: ANN001
    monkeypatch.delenv(open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV, raising=False)
    route = respx.get(PREVIOUS_RUNS_URL).mock(side_effect=_TIMEOUT)
    with pytest.raises(SourceError, match="read operation timed out"):
        fetch_previous_runs(PETROLINA, *_day())
    assert route.call_count == 3
    assert len(slept) == 2 and max(slept) <= 2.0


@respx.mock
def test_refit_budget_absorbs_transient_read_timeouts(
    monkeypatch, slept, tmp_path
) -> None:  # noqa: ANN001
    """The refit path (load_nwp) survives 5 timeouts and trains on the same frame."""
    monkeypatch.setenv(open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV, "6")
    ok = httpx.Response(200, json=_payload(["2025-01-01T03:00"]))
    route = respx.get(PREVIOUS_RUNS_URL).mock(side_effect=[_TIMEOUT] * 5 + [ok])
    frame = open_meteo.load_nwp([PETROLINA], [2025], root=tmp_path / "patient")
    assert route.call_count == 6
    assert slept == [10.0, 20.0, 40.0, 60.0, 60.0]  # waits like a throttle
    monkeypatch.delenv(open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV)
    respx.get(PREVIOUS_RUNS_URL).mock(side_effect=[ok])
    clean = open_meteo.load_nwp([PETROLINA], [2025], root=tmp_path / "clean")
    pd.testing.assert_frame_equal(frame, clean)  # retries never change the data


@respx.mock
def test_refit_budget_still_fails_loud_on_persistent_timeouts(
    monkeypatch, slept, tmp_path
) -> None:  # noqa: ANN001
    monkeypatch.setenv(open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV, "6")
    route = respx.get(PREVIOUS_RUNS_URL).mock(side_effect=_TIMEOUT)
    with pytest.raises(SourceError, match="read operation timed out"):
        open_meteo.load_nwp([PETROLINA], [2025], root=tmp_path)
    assert route.call_count == 6
    assert not list(tmp_path.rglob("*.parquet"))  # nothing cached from a failure


@respx.mock
def test_refit_budget_leaves_quota_caps_alone(monkeypatch, slept) -> None:  # noqa: ANN001
    monkeypatch.setenv(open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV, "6")
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(
            429, json={"reason": "Daily API request limit exceeded"}
        )
    )
    with pytest.raises(SourceError):
        fetch_previous_runs(PETROLINA, *_day())
    assert route.call_count == 1  # an exhausted quota still fails at once


@pytest.mark.parametrize("bad", ["0", "-1", "lots"])
def test_a_bad_refit_budget_fails_loud(monkeypatch, bad) -> None:  # noqa: ANN001
    monkeypatch.setenv(open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV, bad)
    with pytest.raises(ValueError, match=open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV):
        open_meteo._previous_runs_attempts()


@respx.mock
def test_api_key_never_reaches_logs_or_error_messages(
    monkeypatch, caplog, slept
) -> None:  # noqa: ANN001
    import logging

    monkeypatch.setenv("OPEN_METEO_API_KEY", "SECRETKEY123")
    customer = PREVIOUS_RUNS_URL.replace("https://", "https://customer-")
    respx.get(customer).mock(
        side_effect=[
            httpx.Response(200, json=_payload(["2026-01-01T03:00"])),
            httpx.Response(429),
            httpx.Response(429),
            httpx.Response(429),
        ]
    )
    with caplog.at_level(logging.DEBUG):
        fetch_previous_runs(PETROLINA, *_day())
        with pytest.raises(SourceError) as err:
            fetch_previous_runs(PETROLINA, *_day())
    assert "customer-" in str(err.value) and "429" in str(err.value)  # still useful
    assert "SECRETKEY123" not in str(err.value)
    assert "apikey=***" in str(err.value)
    assert "SECRETKEY123" not in caplog.text
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING


# --------------------------------------------------------------------------- #
# Single-run: transient 429 and "run not yet published" 400 survive (2026-10-20)
# --------------------------------------------------------------------------- #

_RUN_UNAVAILABLE = {
    "reason": "The requested model run is not available. "
    "Model: ecmwf_aifs025_single, run: 2026-10-20T06:00Z",
    "error": True,
}
_INIT = pd.Timestamp("2026-10-20 06:00", tz="UTC")
_OK = httpx.Response(200, json=_single_run_payload("2026-10-20T06:00"))


@respx.mock
def test_single_run_429_then_200_succeeds_and_honours_retry_after(slept) -> None:  # noqa: ANN001
    route = respx.get(open_meteo.SINGLE_RUNS_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "25"}),
            httpx.Response(429),  # no hint: second step of the exponential (20 s)
            httpx.Response(429),  # third: 40 s
            _OK,
        ]
    )
    assert len(open_meteo.fetch_single_run(PETROLINA, _INIT)) > 0
    assert route.call_count == 4 and slept == [25.0, 20.0, 40.0]


@respx.mock
def test_single_run_400_run_not_available_then_200_succeeds(slept) -> None:  # noqa: ANN001
    route = respx.get(open_meteo.SINGLE_RUNS_URL).mock(
        side_effect=[httpx.Response(400, json=_RUN_UNAVAILABLE), _OK]
    )
    assert len(open_meteo.fetch_single_run(PETROLINA, _INIT)) > 0
    assert route.call_count == 2 and slept == [10.0]


@respx.mock
def test_single_run_group_also_survives_run_not_available(slept) -> None:  # noqa: ANN001
    respx.get(open_meteo.SINGLE_RUNS_URL).mock(
        side_effect=[
            httpx.Response(400, json=_RUN_UNAVAILABLE),
            httpx.Response(200, json=[_single_run_payload("2026-10-20T06:00")]),
        ]
    )
    out = open_meteo.fetch_single_run_group([PETROLINA], _INIT)
    assert list(out) == [PETROLINA.location_id]


@respx.mock
def test_single_run_other_400_fails_at_once(slept) -> None:  # noqa: ANN001
    route = respx.get(open_meteo.SINGLE_RUNS_URL).mock(
        return_value=httpx.Response(
            400, json={"error": True, "reason": "Invalid value: bogus_var"}
        )
    )
    with pytest.raises(SourceError):
        open_meteo.fetch_single_run(PETROLINA, _INIT)
    assert route.call_count == 1 and slept == []


@respx.mock
def test_single_run_total_wait_stays_under_the_ceiling(slept) -> None:  # noqa: ANN001
    """Never-published run (and a hostile Retry-After): gives up, never invents data."""
    for response in (
        httpx.Response(400, json=_RUN_UNAVAILABLE),
        httpx.Response(429, headers={"Retry-After": "3600"}),
    ):
        slept.clear()
        route = respx.get(open_meteo.SINGLE_RUNS_URL).mock(return_value=response)
        before = route.call_count  # same route twice: count only the new calls
        with pytest.raises(SourceError):
            open_meteo.fetch_single_run(PETROLINA, _INIT)
        assert route.call_count - before == open_meteo.SINGLE_RUN_ATTEMPTS
        assert sum(slept) <= open_meteo.SINGLE_RUN_MAX_TOTAL_WAIT_S == 240.0


@respx.mock
def test_single_run_daily_quota_429_still_fails_at_once(slept) -> None:  # noqa: ANN001
    route = respx.get(open_meteo.SINGLE_RUNS_URL).mock(
        return_value=httpx.Response(429, json={"reason": "Daily API request limit"})
    )
    with pytest.raises(SourceError):
        open_meteo.fetch_single_run(PETROLINA, _INIT)
    assert route.call_count == 1 and slept == []


@respx.mock
def test_live_nwp_never_published_run_is_a_hole_not_a_crash(slept) -> None:  # noqa: ANN001
    """GFS 18z of 2026-10-21 was never published: the 06:30 morning update died on
    it (400 after every retry). The run is a hole like one in the archive: its
    version stays NaN and the one-day-older run is still fetched for _add_nwp."""
    from data.sources.open_meteo import SINGLE_RUNS_URL, live_nwp_for_issue

    def reply(request: httpx.Request) -> httpx.Response:
        init = request.url.params["run"]
        if init == "2026-10-12T18:00":
            return httpx.Response(400, json=_RUN_UNAVAILABLE)
        base = (int(init[8:10]) - 10) * 4 + int(init[11:13]) // 6
        return httpx.Response(200, json=_single_run_payload(init, base=base))

    route = respx.get(SINGLE_RUNS_URL).mock(side_effect=reply)
    frame = live_nwp_for_issue((PETROLINA,), _ts("2026-10-13 13:00"))
    missing = [
        c for c in route.calls if c.request.url.params["run"] == "2026-10-12T18:00"
    ]
    assert len(missing) == open_meteo.SINGLE_RUN_ATTEMPTS  # asked once, not per hour
    by_time = frame.set_index("timestamp")
    # D+1 15:00 BRT = 18 UTC: version 2 is D-1 18z (missing), version 3 D-2 18z (7).
    assert np.isnan(
        by_time.loc[_ts("2026-10-14 15:00"), nwp_column("shortwave_radiation", 2)]
    )
    assert (
        by_time.loc[_ts("2026-10-14 15:00"), nwp_column("shortwave_radiation", 3)] == 7
    )
    assert (
        by_time.loc[_ts("2026-10-14 05:00"), nwp_column("shortwave_radiation", 2)] == 9
    )


@respx.mock
def test_live_nwp_other_single_run_error_still_fails(slept) -> None:  # noqa: ANN001
    from data.sources.open_meteo import SINGLE_RUNS_URL, live_nwp_for_issue

    respx.get(SINGLE_RUNS_URL).mock(
        return_value=httpx.Response(
            400, json={"error": True, "reason": "Invalid value"}
        )
    )
    with pytest.raises(SourceError):
        live_nwp_for_issue((PETROLINA,), _ts("2026-10-13 13:00"))


def test_a_retry_is_logged_with_its_wait_and_the_key_never_is(
    slept,  # noqa: ANN001
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung issue (2026-11-03, 61 min without a line) must say which call it is in.
    Every attempt and every retry is logged; the commercial key never is."""
    secret = "SECRET-KEY-123"
    monkeypatch.setenv("OPEN_METEO_API_KEY", secret)
    answers = iter([httpx.Response(503), _OK])

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["apikey"] == secret  # the key does travel
        return next(answers)

    caplog.set_level("INFO", logger="data.sources.open_meteo")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert len(open_meteo.fetch_single_run(PETROLINA, _INIT, client=client)) > 0
    assert slept == [10.0]
    retries = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(retries) == 1
    line = retries[0].getMessage()
    assert "attempt 1" in line and "503" in line and "10 s" in line
    assert "run=2026-10-20T06:00" in line and "model=gfs_global" in line
    attempts = [r.getMessage() for r in caplog.records if "GET" in r.getMessage()]
    assert any("attempt 2" in m for m in attempts)
    assert any("single run" in m and " in " in m for m in caplog.messages)  # end
    assert secret not in caplog.text
    for record in caplog.records:
        assert secret not in record.getMessage()


# --------------------------------------------------------------------------- #
# Persistent cache of closed years (refit-monthly.yml, judge r5 residual 1)
# --------------------------------------------------------------------------- #

RECORDED = (
    Path(__file__).parents[1]
    / "fixtures"
    / "open_meteo_previous_runs_petrolina_2025.json"
)
REFIT_DAY = date(2026, 11, 4)


def _recorded() -> dict:
    import json

    return json.loads(RECORDED.read_text())


@pytest.fixture
def store(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    """The persistent cache dir of the refit job, outside every checkout."""
    path = tmp_path / "persistent"
    monkeypatch.setenv(open_meteo.NWP_CACHE_ENV, str(path))
    return path


@respx.mock
def test_a_closed_year_is_fetched_once_across_fresh_checkouts(
    tmp_path,
    store,  # noqa: ANN001
) -> None:
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_recorded())
    )
    first = load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "ws1", today=REFIT_DAY)
    # next month: `clean: true` wiped the workspace, the persistent cache stayed
    second = load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "ws2", today=REFIT_DAY)
    assert route.call_count == 1
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    a = (tmp_path / "ws1/petrolina/2025.parquet").read_bytes()
    assert (tmp_path / "ws2/petrolina/2025.parquet").read_bytes() == a


@respx.mock
def test_the_cached_frame_is_bit_identical_to_the_uncached_one(
    tmp_path,
    monkeypatch,
    store,  # noqa: ANN001
) -> None:
    respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_recorded())
    )
    hit_root = tmp_path / "hit"
    load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "miss", today=REFIT_DAY)
    hit = load_or_fetch_year(PETROLINA, 2025, root=hit_root, today=REFIT_DAY)
    monkeypatch.delenv(open_meteo.NWP_CACHE_ENV)  # the service as it was
    plain = load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "off", today=REFIT_DAY)
    pd.testing.assert_frame_equal(hit, plain, check_exact=True)
    assert hit.equals(plain) and list(hit.dtypes) == list(plain.dtypes)
    assert hit.isna().sum().sum() == 2  # the recorded holes stay NaN
    off = (tmp_path / "off/petrolina/2025.parquet").read_bytes()
    assert (hit_root / "petrolina/2025.parquet").read_bytes() == off


@respx.mock
@pytest.mark.parametrize(
    "change",
    ["model", "variables", "versions", "location", "code", "dates", "clip", "range"],
)
def test_a_different_key_is_a_miss(tmp_path, store, monkeypatch, change) -> None:  # noqa: ANN001
    payload = _recorded()
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=payload)
    )
    load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "a", today=REFIT_DAY)
    kw: dict = {}
    loc = PETROLINA
    if change == "model":
        kw["model"] = "icon_global"
    elif change == "variables":
        kw["variables"] = NWP_VARIABLES[:2]
    elif change == "versions":
        kw["versions"] = (1,)
    elif change == "location":
        loc = replace(PETROLINA, latitude=PETROLINA.latitude + 0.1)
    elif change == "code":
        monkeypatch.setattr(open_meteo, "_fetch_code_sha", lambda: "another")
    elif change == "clip":  # a module constant the frame depends on
        monkeypatch.setitem(open_meteo.PHYSICAL_CLIP, "wind_speed_100m", (0.0, 90.0))
    elif change == "range":
        monkeypatch.setitem(open_meteo.VARIABLE_RANGES, "cloud_cover", (0.0, 100.0))
    elif change == "dates":
        monkeypatch.setattr(open_meteo, "NWP_ARCHIVE_START", date(2025, 3, 1))
    load_or_fetch_year(loc, 2025, root=tmp_path / "b", today=REFIT_DAY, **kw)
    assert route.call_count == 2, change


@respx.mock
@pytest.mark.parametrize("damage", ["bytes", "sidecar", "no_sidecar"])
def test_a_cache_that_fails_its_sha256_is_refetched_never_used(
    tmp_path,
    store,
    damage,  # noqa: ANN001
) -> None:
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_recorded())
    )
    good = load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "a", today=REFIT_DAY)
    (data,) = store.rglob("*.parquet")
    sidecar = data.with_suffix(".sha256")
    if damage == "bytes":
        data.write_bytes(data.read_bytes()[:-100])  # a partial write
    elif damage == "sidecar":
        sidecar.write_text("0" * 64 + "\n")
    else:
        sidecar.unlink()
    again = load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "b", today=REFIT_DAY)
    assert route.call_count == 2
    pd.testing.assert_frame_equal(good, again, check_exact=True)
    load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "c", today=REFIT_DAY)
    assert route.call_count == 2  # the refetch repaired the entry


@respx.mock
def test_the_current_year_and_the_window_end_are_never_cached(
    tmp_path,
    store,  # noqa: ANN001
) -> None:
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_payload(["2026-11-05T03:00"]))
    )
    load_or_fetch_year(PETROLINA, 2026, root=tmp_path / "a", today=REFIT_DAY)
    assert not list(store.rglob("*.parquet"))  # the current year: always refetched
    route.mock(return_value=httpx.Response(200, json=_recorded()))
    margin = open_meteo.CLOSED_MARGIN_DAYS
    early = date(2025, 12, 31) + timedelta(days=margin)  # its tail may still fill in
    load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "b", today=early)
    assert not list(store.rglob("*.parquet"))
    load_or_fetch_year(
        PETROLINA, 2025, root=tmp_path / "c", today=early + timedelta(days=1)
    )
    assert len(list(store.rglob("*.parquet"))) == 1


@respx.mock
def test_without_the_env_nothing_is_written_outside_the_checkout(
    tmp_path,
    monkeypatch,  # noqa: ANN001
) -> None:
    monkeypatch.delenv(open_meteo.NWP_CACHE_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_recorded())
    )
    load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "ws", today=REFIT_DAY)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ws"]


@respx.mock
@pytest.mark.parametrize("why", ["bytecode_only", "patched_by_a_test"])
def test_code_that_cannot_be_hashed_turns_the_cache_off_not_the_refit(
    tmp_path,
    store,
    monkeypatch,
    why,  # noqa: ANN001
) -> None:
    if why == "bytecode_only":  # getsource raises OSError

        def no_source() -> str:
            raise OSError("source code not available")

        monkeypatch.setattr(open_meteo, "_fetch_code_sha", no_source)
    else:  # a callable object in its place (test_train_shadow): getsource TypeError
        real = open_meteo.fetch_previous_runs

        class Fake:
            def __call__(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN204
                return real(*args, **kwargs)

        monkeypatch.setattr(open_meteo, "fetch_previous_runs", Fake())
        uncached = open_meteo._fetch_code_sha.__wrapped__  # noqa: SLF001
        monkeypatch.setattr(open_meteo, "_fetch_code_sha", uncached)
    route = respx.get(PREVIOUS_RUNS_URL).mock(
        return_value=httpx.Response(200, json=_recorded())
    )
    load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "a", today=REFIT_DAY)
    load_or_fetch_year(PETROLINA, 2025, root=tmp_path / "b", today=REFIT_DAY)
    assert route.call_count == 2 and not store.exists()


# Refit 2026-11-04 (run 41838207190): the skew job runs with the refit's budget
# (NEML_PREVIOUS_RUNS_ATTEMPTS=8) but its Single Runs calls retried a handshake
# ConnectTimeout with 0 s waits ("retrying in 0 s") and 5 attempts, i.e. one short
# outage away from a guard that cannot answer. With the budget raised they now wait
# and try like the Previous Runs ones; unset (daily issue, 06:30 update) nothing moves.
_HANDSHAKE = httpx.ConnectTimeout("_ssl.c:994: The handshake operation timed out")


@respx.mock
def test_refit_budget_makes_single_runs_patient_on_a_connect_timeout(
    monkeypatch,
    slept,  # noqa: ANN001
) -> None:
    monkeypatch.setenv(open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV, "8")
    route = respx.get(open_meteo.SINGLE_RUNS_URL).mock(
        side_effect=[_HANDSHAKE] * 7 + [_OK]
    )
    patient = open_meteo.fetch_single_run(PETROLINA, _INIT)
    assert route.call_count == 8
    assert slept == [10.0, 20.0, 40.0, 60.0, 60.0, 60.0, 60.0]
    respx.get(open_meteo.SINGLE_RUNS_URL).mock(side_effect=[_OK])
    clean = open_meteo.fetch_single_run(PETROLINA, _INIT)
    pd.testing.assert_frame_equal(patient, clean)  # retries never change the data
    failing = respx.get(open_meteo.SINGLE_RUNS_URL).mock(side_effect=_HANDSHAKE)
    before = failing.call_count  # the same respx route: its count accumulates
    with pytest.raises(SourceError, match="handshake"):  # still loud in the end
        open_meteo.fetch_single_run(PETROLINA, _INIT)
    assert failing.call_count - before == 8


@respx.mock
def test_without_the_refit_budget_single_runs_keep_five_fast_attempts(
    monkeypatch,
    slept,  # noqa: ANN001
) -> None:
    monkeypatch.delenv(open_meteo.PREVIOUS_RUNS_ATTEMPTS_ENV, raising=False)
    route = respx.get(open_meteo.SINGLE_RUNS_URL).mock(side_effect=_HANDSHAKE)
    with pytest.raises(SourceError, match="handshake"):
        open_meteo.fetch_single_run(PETROLINA, _INIT)
    assert route.call_count == open_meteo.SINGLE_RUN_ATTEMPTS == 5
    assert len(slept) == 4 and max(slept) <= 2.0  # the daily deadline's backoff
