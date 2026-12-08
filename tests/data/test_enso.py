"""Tests for the NOAA CPC ONI client and ascii->Series parser.

Unit tests never touch the network: the parser runs on a committed fixture that
mirrors the live ``oni.ascii.txt`` layout (``SEAS YR TOTAL ANOM``) and the fetch
path is driven through respx. The single live smoke test is marked ``network``.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd
import pytest
import respx
from tenacity import wait_none

from data.config import Settings
from data.exceptions import SourceError
from data.io import write_parquet
from data.sources import enso
from data.sources.enso import (
    ONI_SERIES_NAME,
    SEASON_TO_CENTER_MONTH,
    fetch_oni,
    parse_oni_text,
)

FIXTURE = Path(__file__).parent / "fixtures" / "oni.ascii.txt"


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(enso._get_text.retry, "wait", wait_none())  # type: ignore[attr-defined]


def _text() -> str:
    return FIXTURE.read_text()


def _settings() -> Settings:
    return Settings(_env_file=None)


def test_parse_maps_seasons_to_center_month_end() -> None:
    series = parse_oni_text(_text())
    # DJF 2023 is centered on January 2023 -> month-end 2023-01-31.
    assert series.loc[pd.Timestamp("2023-01-31")] == pytest.approx(-0.70)
    # FMA 2023 -> March; AMJ 2023 -> May.
    assert series.loc[pd.Timestamp("2023-03-31")] == pytest.approx(-0.30)
    assert series.loc[pd.Timestamp("2023-05-31")] == pytest.approx(0.20)


def test_parse_handles_year_boundary_djf_and_ndj() -> None:
    series = parse_oni_text(_text())
    # NDJ 2023 is centered on December 2023; DJF 2024 on January 2024.
    assert series.loc[pd.Timestamp("2023-12-31")] == pytest.approx(1.85)
    assert series.loc[pd.Timestamp("2024-01-31")] == pytest.approx(1.70)


def test_parse_respects_leap_year_month_end() -> None:
    series = parse_oni_text(_text())
    # JFM 2024 -> February 2024; 2024 is a leap year so month-end is the 29th.
    assert series.loc[pd.Timestamp("2024-02-29")] == pytest.approx(1.40)


def test_parse_returns_sorted_named_float_series() -> None:
    series = parse_oni_text(_text())
    assert isinstance(series, pd.Series)
    assert series.name == ONI_SERIES_NAME
    assert series.index.is_monotonic_increasing
    assert str(series.dtype).startswith("float")
    assert len(series) == 18  # every data row in the fixture, header skipped


def test_parse_skips_blank_and_header_lines() -> None:
    noisy = "\n\n" + _text() + "\n   \n"
    series = parse_oni_text(noisy)
    assert len(series) == 18


def test_parse_raises_when_no_data_rows() -> None:
    with pytest.raises(SourceError):
        parse_oni_text(" SEAS  YR   TOTAL   ANOM\n")


def test_parse_skips_rows_with_nonnumeric_values() -> None:
    # A row with a valid season code but a garbled value is dropped, not fatal.
    text = (
        " SEAS  YR   TOTAL   ANOM\n  DJF 2023  26.50  -0.70\n  JFM 2023  26.80  NaNX\n"
    )
    series = parse_oni_text(text)
    assert len(series) == 1
    assert series.loc[pd.Timestamp("2023-01-31")] == pytest.approx(-0.70)


def test_season_map_covers_twelve_distinct_center_months() -> None:
    assert len(SEASON_TO_CENTER_MONTH) == 12
    assert set(SEASON_TO_CENTER_MONTH.values()) == set(range(1, 13))


def test_fetch_downloads_parses_and_writes_cache(tmp_path) -> None:
    settings = _settings()
    cache = tmp_path / "enso_oni_cache.parquet"
    with respx.mock:
        route = respx.get(settings.enso_oni_url).mock(
            return_value=httpx.Response(200, text=_text())
        )
        series = fetch_oni(cache_path=cache, settings=settings)
    assert route.called
    assert cache.exists()
    assert series.loc[pd.Timestamp("2023-01-31")] == pytest.approx(-0.70)


def test_fetch_uses_cache_without_network(tmp_path) -> None:
    cache = tmp_path / "enso_oni_cache.parquet"
    expected = parse_oni_text(_text())
    write_parquet(expected.reset_index(), cache)

    # respx.mock with no registered route raises on ANY outgoing request, so a
    # passing call proves the cache hit short-circuits the network entirely.
    with respx.mock:
        series = fetch_oni(cache_path=cache, settings=_settings())
    pd.testing.assert_series_equal(series, expected)


def test_fetch_refresh_bypasses_cache(tmp_path) -> None:
    settings = _settings()
    cache = tmp_path / "enso_oni_cache.parquet"
    write_parquet(
        pd.DataFrame({"month": [pd.Timestamp("1999-01-31")], ONI_SERIES_NAME: [9.9]}),
        cache,
    )
    with respx.mock:
        respx.get(settings.enso_oni_url).mock(
            return_value=httpx.Response(200, text=_text())
        )
        series = fetch_oni(cache_path=cache, settings=settings, refresh=True)
    # Stale sentinel is gone; refreshed content is present.
    assert pd.Timestamp("1999-01-31") not in series.index
    assert series.loc[pd.Timestamp("2023-01-31")] == pytest.approx(-0.70)


def test_fetch_wraps_http_error_in_source_error(tmp_path) -> None:
    settings = _settings()
    with respx.mock:
        respx.get(settings.enso_oni_url).mock(return_value=httpx.Response(500))
        with pytest.raises(SourceError):
            fetch_oni(cache_path=tmp_path / "c.parquet", settings=settings)


def test_download_retries_a_429_then_succeeds(tmp_path) -> None:
    settings = _settings()
    with respx.mock:
        route = respx.get(settings.enso_oni_url).mock(
            side_effect=[httpx.Response(429), httpx.Response(200, text=_text())]
        )
        series = fetch_oni(cache_path=tmp_path / "c.parquet", settings=settings)
    assert route.call_count == 2 and len(series) > 0


def test_download_gives_up_after_three_attempts(tmp_path) -> None:
    settings = _settings()
    with respx.mock:
        route = respx.get(settings.enso_oni_url).mock(return_value=httpx.Response(503))
        with pytest.raises(SourceError):
            fetch_oni(cache_path=tmp_path / "c.parquet", settings=settings)
    assert route.call_count == 3


@pytest.mark.network
def test_fetch_oni_live_smoke(tmp_path) -> None:
    series = fetch_oni(cache_path=tmp_path / "live.parquet")
    assert not series.empty
    assert series.index.is_monotonic_increasing
    assert str(series.dtype).startswith("float")


def _aged_cache(path: Path, days: float | None) -> pd.Series:
    """Cache holding the fixture; ``days`` old (None = legacy file, no stamp)."""
    expected = parse_oni_text(_text())
    frame = expected.reset_index()
    if days is not None:
        frame["fetched_at"] = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    write_parquet(frame, path)
    return expected


def test_refresh_within_a_week_trusts_the_cache(tmp_path) -> None:
    cache = tmp_path / "oni.parquet"
    expected = _aged_cache(cache, days=3)
    with respx.mock:  # any request raises: a fresh cache must not hit NOAA
        series = fetch_oni(cache_path=cache, settings=_settings(), refresh=True)
    pd.testing.assert_series_equal(series, expected)


def test_refresh_after_a_week_downloads_and_stamps_the_cache(tmp_path) -> None:
    settings, cache = _settings(), tmp_path / "oni.parquet"
    _aged_cache(cache, days=8)
    with respx.mock:
        route = respx.get(settings.enso_oni_url).mock(
            return_value=httpx.Response(200, text=_text())
        )
        fetch_oni(cache_path=cache, settings=settings, refresh=True)
        assert route.call_count == 1
        fetch_oni(cache_path=cache, settings=settings, refresh=True)
        assert route.call_count == 1  # just stamped: fresh again


def test_refresh_failure_falls_back_to_the_cache_with_a_warning(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    settings, cache = _settings(), tmp_path / "oni.parquet"
    expected = _aged_cache(cache, days=30)
    with respx.mock:
        respx.get(settings.enso_oni_url).mock(return_value=httpx.Response(503))
        with caplog.at_level("WARNING"):
            series = fetch_oni(cache_path=cache, settings=settings, refresh=True)
    pd.testing.assert_series_equal(series, expected)
    assert "stale" in caplog.text


def test_refresh_with_unparseable_payload_falls_back_to_the_cache(tmp_path) -> None:
    settings, cache = _settings(), tmp_path / "oni.parquet"
    expected = _aged_cache(cache, days=None)  # legacy cache without a stamp
    with respx.mock:
        respx.get(settings.enso_oni_url).mock(
            return_value=httpx.Response(200, text="<html>maintenance</html>")
        )
        series = fetch_oni(cache_path=cache, settings=settings, refresh=True)
    pd.testing.assert_series_equal(series, expected)


def test_refresh_without_a_cache_still_raises_on_failure(tmp_path) -> None:
    settings = _settings()
    with respx.mock:
        respx.get(settings.enso_oni_url).mock(return_value=httpx.Response(500))
        with pytest.raises(SourceError):
            fetch_oni(
                cache_path=tmp_path / "none.parquet", settings=settings, refresh=True
            )
