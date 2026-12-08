"""NASA POWER hourly-point client and JSON -> canonical mapper.

NASA POWER is a public, no-auth REST API. We request the renewable-energy
community (``community=RE``) in UTC and convert to UTC-3 on the way in. The fill
value ``-999`` is mapped to ``None`` (never a negative measurement). Confirmed
parameters and endpoint are documented in ``docs/data-contracts.md``.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from data.config import Settings
from data.contracts import FORTALEZA_TZ, CanonicalRecord
from data.exceptions import SourceError
from data.locations import Location

# Confirmed stable parameters (W/m^2 for irradiance, degC for T2M, m/s for wind).
NASA_POWER_PARAMETERS: tuple[str, ...] = (
    "ALLSKY_SFC_SW_DWN",
    "CLRSKY_SFC_SW_DWN",
    "T2M",
    "WS10M",
    "WS50M",
)

# Map each NASA POWER parameter to its canonical field.
_PARAM_TO_FIELD: dict[str, str] = {
    "ALLSKY_SFC_SW_DWN": "ghi_wm2",
    "CLRSKY_SFC_SW_DWN": "clearsky_ghi_wm2",
    "T2M": "temp_2m_c",
    "WS10M": "wind_speed_10m",
    "WS50M": "wind_speed_50m",
}

# NASA POWER uses -999 as the fill/missing sentinel.
_FILL_THRESHOLD = -990.0


class _RetryableStatusError(Exception):
    """Internal marker for HTTP statuses worth retrying (429 / 5xx)."""


def _clean(value: Any) -> float | None:
    """Coerce a raw value to float, mapping the -999 fill sentinel to None."""
    if value is None:
        return None
    number = float(value)
    return None if number <= _FILL_THRESHOLD else number


def parse_nasa_power_response(
    payload: dict[str, Any], location_id: str
) -> list[CanonicalRecord]:
    """Map a NASA POWER hourly-point response onto canonical records.

    Hours where every measurement is fill-valued are dropped. Raises
    :class:`SourceError` if the payload does not have the expected shape.
    """
    try:
        parameters = payload["properties"]["parameter"]
    except (KeyError, TypeError) as exc:
        raise SourceError("unexpected NASA POWER response shape") from exc

    series = {name: parameters.get(name, {}) for name in NASA_POWER_PARAMETERS}
    hour_keys = sorted({key for values in series.values() for key in values})

    records: list[CanonicalRecord] = []
    for key in hour_keys:
        fields = {
            field: _clean(series[param].get(key))
            for param, field in _PARAM_TO_FIELD.items()
        }
        if all(value is None for value in fields.values()):
            continue
        for field in ("ghi_wm2", "clearsky_ghi_wm2"):  # GHI is never negative
            value = fields[field]
            if value is not None:
                fields[field] = max(0.0, value)
        ts_utc = datetime.strptime(key, "%Y%m%d%H").replace(tzinfo=UTC)
        records.append(
            CanonicalRecord(
                location_id=location_id,
                timestamp=ts_utc.astimezone(FORTALEZA_TZ),
                source="nasa_power",
                **fields,
            )
        )
    return records


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, max=30),
    retry=retry_if_exception_type((httpx.TransportError, _RetryableStatusError)),
)
def _get_json(client: httpx.Client, url: str, params: dict[str, Any]) -> dict[str, Any]:
    response = client.get(url, params=params)
    if response.status_code == 429 or response.status_code >= 500:
        raise _RetryableStatusError(f"retryable status {response.status_code}")
    response.raise_for_status()  # other 4xx: not retried
    payload: dict[str, Any] = response.json()
    return payload


def fetch_nasa_power(
    location: Location,
    start: date,
    end: date,
    *,
    client: httpx.Client | None = None,
    settings: Settings | None = None,
) -> list[CanonicalRecord]:
    """Fetch hourly NASA POWER data for one site and date range (inclusive)."""
    settings = settings or Settings()
    url = f"{settings.nasa_power_base_url}/hourly/point"
    params: dict[str, Any] = {
        "parameters": ",".join(NASA_POWER_PARAMETERS),
        "community": "RE",
        "longitude": location.longitude,
        "latitude": location.latitude,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON",
        "time-standard": "UTC",
    }

    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        payload = _get_json(client, url, params)
    except (httpx.HTTPError, _RetryableStatusError) as exc:
        raise SourceError(f"NASA POWER request failed: {exc}") from exc
    finally:
        if owns_client:
            client.close()

    return parse_nasa_power_response(payload, location.location_id)


__all__ = [
    "NASA_POWER_PARAMETERS",
    "parse_nasa_power_response",
    "fetch_nasa_power",
]
