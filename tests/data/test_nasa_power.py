"""Tests for the NASA POWER client and JSON->canonical mapper.

Unit tests never touch the network: the mapper runs on a recorded fixture and the
client is driven through respx. The single live smoke test is marked ``network``.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
import respx
from tenacity import wait_none

from data.config import Settings
from data.exceptions import SourceError
from data.locations import FORTALEZA
from data.sources import nasa_power
from data.sources.nasa_power import (
    NASA_POWER_PARAMETERS,
    fetch_nasa_power,
    parse_nasa_power_response,
)

FIXTURE = Path(__file__).parent / "fixtures" / "nasa_power_hourly.json"
RETRY_WAIT = nasa_power._get_json.retry.wait  # type: ignore[attr-defined]  # real policy


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nasa_power._get_json.retry, "wait", wait_none())  # type: ignore[attr-defined]


def test_retry_backs_off_for_seconds_not_milliseconds() -> None:
    """A 429 must wait long enough for the quota to recover (was ~0.1 s)."""
    assert RETRY_WAIT.multiplier == 2 and RETRY_WAIT.max == 30


def _payload() -> dict:
    return json.loads(FIXTURE.read_text())


def _settings() -> Settings:
    return Settings(_env_file=None)


def _url(settings: Settings) -> str:
    return f"{settings.nasa_power_base_url}/hourly/point"


def test_parse_skips_all_fill_hours_and_maps_fields() -> None:
    records = parse_nasa_power_response(_payload(), "fortaleza")
    assert len(records) == 3  # the 4th hour is all -999 -> dropped
    first = records[0]
    assert first.source == "nasa_power"
    assert first.location_id == "fortaleza"
    assert first.ghi_wm2 == 820.5
    assert first.clearsky_ghi_wm2 == 850.0
    assert first.temp_2m_c == 28.1
    assert first.wind_speed_10m == 4.1
    assert first.wind_speed_50m == 6.2


def test_parse_maps_fill_value_to_none() -> None:
    records = parse_nasa_power_response(_payload(), "fortaleza")
    missing_ghi = [r for r in records if r.ghi_wm2 is None]
    assert len(missing_ghi) == 1
    # other fields in that hour survive
    assert missing_ghi[0].clearsky_ghi_wm2 == 990.0


def test_parse_clips_slightly_negative_irradiance_to_zero() -> None:
    payload = _payload()
    series = payload["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
    first_hour = sorted(series)[0]
    series[first_hour] = -0.3  # night-time sensor offset, not a fill value
    records = parse_nasa_power_response(payload, "fortaleza")  # must not raise
    assert records[0].ghi_wm2 == 0.0


def test_parse_converts_utc_to_utc_minus_3() -> None:
    records = parse_nasa_power_response(_payload(), "fortaleza")
    ts = records[0].timestamp
    assert ts.utcoffset().total_seconds() == -3 * 3600
    assert ts.hour == 7  # 10:00 UTC -> 07:00 UTC-3


def test_parse_bad_shape_raises_source_error() -> None:
    with pytest.raises(SourceError):
        parse_nasa_power_response({"unexpected": 1}, "fortaleza")


def test_parse_handles_param_missing_an_hour() -> None:
    # When a parameter omits an hour present in another, that field is None.
    payload = {
        "properties": {
            "parameter": {
                "ALLSKY_SFC_SW_DWN": {"2024010100": 100.0},
                "T2M": {},
            }
        }
    }
    records = parse_nasa_power_response(payload, "fortaleza")
    assert len(records) == 1
    assert records[0].ghi_wm2 == 100.0
    assert records[0].temp_2m_c is None


def test_fetch_builds_request_and_returns_records() -> None:
    settings = _settings()
    with respx.mock:
        route = respx.get(_url(settings)).mock(
            return_value=httpx.Response(200, json=_payload())
        )
        records = fetch_nasa_power(
            FORTALEZA, date(2024, 1, 15), date(2024, 1, 15), settings=settings
        )
    assert len(records) == 3
    assert route.called
    params = route.calls.last.request.url.params
    assert params["community"] == "RE"
    assert params["parameters"] == ",".join(NASA_POWER_PARAMETERS)
    assert params["latitude"] == str(FORTALEZA.latitude)
    assert params["longitude"] == str(FORTALEZA.longitude)
    assert params["start"] == "20240115"
    assert params["end"] == "20240115"


def test_fetch_retries_then_succeeds() -> None:
    settings = _settings()
    with respx.mock:
        respx.get(_url(settings)).mock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(200, json=_payload()),
            ]
        )
        records = fetch_nasa_power(
            FORTALEZA, date(2024, 1, 15), date(2024, 1, 15), settings=settings
        )
    assert len(records) == 3


def test_fetch_raises_source_error_on_persistent_5xx() -> None:
    settings = _settings()
    with respx.mock:
        respx.get(_url(settings)).mock(return_value=httpx.Response(500))
        with pytest.raises(SourceError):
            fetch_nasa_power(
                FORTALEZA, date(2024, 1, 15), date(2024, 1, 15), settings=settings
            )


def test_fetch_raises_source_error_on_client_error() -> None:
    settings = _settings()
    with respx.mock:
        respx.get(_url(settings)).mock(return_value=httpx.Response(400))
        with pytest.raises(SourceError):
            fetch_nasa_power(
                FORTALEZA, date(2024, 1, 15), date(2024, 1, 15), settings=settings
            )


@pytest.mark.network
def test_fetch_live_nasa_power_smoke() -> None:
    records = fetch_nasa_power(FORTALEZA, date(2024, 1, 1), date(2024, 1, 2))
    assert records
    assert all(r.source == "nasa_power" for r in records)
