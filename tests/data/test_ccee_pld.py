"""CCEE hourly PLD (Nordeste) client, parser and cache."""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd
import pytest
import respx
from tenacity import wait_none

from data.contracts import FORTALEZA_TZ
from data.exceptions import DataValidationError, SourceError
from data.sources import ccee_pld as pld

CSV = (
    "MES_REFERENCIA;SUBMERCADO;PERIODO_COMERCIALIZACAO;DIA;HORA;PLD_HORA\n"
    "202610;NORDESTE;1;1;0;100.50\n"
    "202610;SUDESTE;1;1;0;999.00\n"
    "202610;NORDESTE;1;1;1;110,25\n"  # decimal comma tolerated
    "202610;NORDESTE;1;2;23;57.31\n"
)


def _file(tmp_path: Path, text: str = CSV) -> Path:
    path = tmp_path / "pld.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_keeps_northeast_and_builds_utc3_hours(tmp_path: Path) -> None:
    out = pld.read_pld(_file(tmp_path))
    assert out.index[0] == pd.Timestamp("2026-10-01 00:00", tz=FORTALEZA_TZ)
    assert out.tolist() == [100.50, 110.25, 57.31]
    assert out.index[-1] == pd.Timestamp("2026-10-02 23:00", tz=FORTALEZA_TZ)


def test_parse_rejects_missing_columns_and_bad_hour(tmp_path: Path) -> None:
    with pytest.raises(SourceError):
        pld.read_pld(_file(tmp_path, "A;B\n1;2\n"))
    bad = CSV + "202610;NORDESTE;1;3;24;50.0\n"
    with pytest.raises(DataValidationError):
        pld.read_pld(_file(tmp_path, bad))


def test_duplicate_hours_are_rejected(tmp_path: Path) -> None:
    dup = CSV + "202610;NORDESTE;1;1;0;101.0\n"
    with pytest.raises(DataValidationError):
        pld.read_pld(_file(tmp_path, dup))


def test_cache_merge_is_idempotent_and_newer_wins(tmp_path: Path) -> None:
    cache = tmp_path / "pld_ne.parquet"
    first = pld.read_pld(_file(tmp_path))
    pld.merge_cache(first, cache)
    revised = first.copy()
    revised.iloc[0] = 1.0
    pld.merge_cache(revised, cache)
    pld.merge_cache(revised, cache)
    got = pld.load_pld(cache)
    assert len(got) == 3 and got.iloc[0] == 1.0


def test_load_pld_without_cache_is_empty(tmp_path: Path) -> None:
    assert pld.load_pld(tmp_path / "nope.parquet").empty


@respx.mock
def test_fetch_year_retries_then_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pld._download.retry, "wait", wait_none())  # type: ignore[attr-defined]
    url = pld.YEAR_URLS[2026]
    route = respx.get(url).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, text=CSV)]
    )
    with httpx.Client() as client:
        out = pld.fetch_year(2026, client=client)
    assert route.call_count == 2 and len(out) == 3


@respx.mock
def test_fetch_year_blocked_raises_source_error() -> None:
    respx.get(pld.YEAR_URLS[2026]).mock(return_value=httpx.Response(403, text="x"))
    with httpx.Client() as client, pytest.raises(SourceError):
        pld.fetch_year(2026, client=client)


def test_unknown_year_raises() -> None:
    with pytest.raises(SourceError):
        pld.fetch_year(1999)


ALL4 = (
    "MES_REFERENCIA;SUBMERCADO;PERIODO_COMERCIALIZACAO;DIA;HORA;PLD_HORA\n"
    "202610;NORDESTE;1;1;0;100.5\n"
    "202610;NORTE;1;1;0;101.5\n"
    "202610;SUDESTE;1;1;0;102.5\n"
    "202610;SUL;1;1;0;103.5\n"
    "202610;SUDESTE;2;1;1;112.5\n"
)


def test_read_pld_selects_the_submarket(tmp_path: Path) -> None:
    path = _file(tmp_path, ALL4)
    assert pld.read_pld(path).tolist() == [100.5]  # default stays NE
    assert pld.read_pld(path, "SE").tolist() == [102.5, 112.5]
    assert pld.read_pld(path, "S").tolist() == [103.5]
    assert pld.read_pld(path, "N").tolist() == [101.5]


def test_read_pld_all_returns_the_four_submarkets(tmp_path: Path) -> None:
    got = pld.read_pld_all(_file(tmp_path, ALL4))
    assert set(got) == {"NE", "SE", "S", "N"}
    assert got["SE"].index[1] == pd.Timestamp("2026-10-01 01:00", tz=FORTALEZA_TZ)


def test_unknown_submarket_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceError):
        pld.read_pld(_file(tmp_path, ALL4), "CO")


def test_cache_paths_keep_the_ne_name_and_add_one_file_per_submarket(
    tmp_path: Path,
) -> None:
    assert pld.cache_path("NE") == Path("data/operational/pld_ne.parquet")
    assert pld.PLD_CACHE == pld.cache_path("NE")
    assert pld.cache_path("SE", tmp_path) == tmp_path / "pld_se.parquet"


def test_merge_all_and_load_by_submarket(tmp_path: Path) -> None:
    pld.merge_all(pld.read_pld_all(_file(tmp_path, ALL4)), tmp_path)
    pld.merge_all(pld.read_pld_all(_file(tmp_path, ALL4)), tmp_path)  # idempotent
    assert pld.load_pld_for("SE", tmp_path).tolist() == [102.5, 112.5]
    assert pld.load_pld_for("NE", tmp_path).tolist() == [100.5]
    assert pld.load_pld_for("S", tmp_path / "empty").empty


@respx.mock
def test_fetch_year_all_parses_every_submarket() -> None:
    respx.get(pld.YEAR_URLS[2026]).mock(return_value=httpx.Response(200, text=ALL4))
    with httpx.Client() as client:
        got = pld.fetch_year_all(2026, client=client)
    assert got["SE"].tolist() == [102.5, 112.5]
