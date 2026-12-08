"""ANEEL SIGA client: schema validation, cumulative NE capacity, cache refresh."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pandas as pd
import pytest
import respx
from pydantic import ValidationError

from data.exceptions import SourceError
from data.sources import aneel_siga
from data.sources.aneel_siga import (
    SIGA_CSV_URL,
    build_capacity_curve,
    fetch_siga_csv,
    ne_capacity_mw,
    parse_siga_csv,
    refresh_cache,
)

HEADER = (
    '"DatGeracaoConjuntoDados";"NomEmpreendimento";"SigUFPrincipal";'
    '"SigTipoGeracao";"DscFaseUsina";"DatEntradaOperacao";'
    '"MdaPotenciaOutorgadaKw";"MdaPotenciaFiscalizadaKw"'
)


def _row(uf: str, tipo: str, fase: str, entrada: str, fisc: str) -> str:
    return f'"2026-10-01";"X";"{uf}";"{tipo}";"{fase}";"{entrada}";"9999,00";"{fisc}"'


def _csv(*rows: str, header: str = HEADER) -> str:
    return "\r\n".join([header, *rows]) + "\r\n"


CSV = _csv(
    _row("BA", "UFV", "Operação", "2020-03-01", "100000"),
    _row("CE", "UFV", "Operação", "2022-06-10", "50500,0"),
    _row("PI", "EOL", "Operação", "2020-03-01", "200000"),
    _row("RN", "EOL", "Operação", "2024-01-15", "300000"),
    _row("RN", "EOL", "Construção não iniciada", "1900-01-03", "0"),  # fisc 0
    _row("SP", "UFV", "Operação", "2021-01-01", "7000"),  # not NE
    _row("BA", "UTE", "Operação", "2021-01-01", "7000"),  # not wind/solar
    _row("MA", "UFV", "Construção", "2026-03-21", "20000"),  # partial, fiscalized
)
NOW = pd.Timestamp("2026-10-05")  # 4 days after the fixture snapshot -> fresh


@pytest.fixture(autouse=True)
def _no_real_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 429/5xx backoff is seconds long in production: never sleep in tests."""
    monkeypatch.setattr(aneel_siga._get.retry, "sleep", lambda _s: None)  # type: ignore[attr-defined]


def _write_cache(path: Path, text: str = CSV) -> None:
    rows, snapshot = parse_siga_csv(text)
    build_capacity_curve(rows, snapshot).to_parquet(path)


def test_parse_keeps_only_ne_solar_wind_with_fiscalized_power() -> None:
    rows, snapshot = parse_siga_csv(CSV)
    assert snapshot == pd.Timestamp("2026-10-01")
    assert sorted(rows["tech"].unique()) == ["EOL", "SOL"]
    assert rows["mw"].sum() == pytest.approx(100 + 50.5 + 200 + 300 + 20)


def test_parse_missing_column_raises_source_error() -> None:
    bad = _csv("x", header='"DatGeracaoConjuntoDados";"SigUFPrincipal"')
    with pytest.raises(SourceError, match="missing columns"):
        parse_siga_csv(bad)


def test_parse_bad_date_in_relevant_row_raises() -> None:
    with pytest.raises(ValidationError):
        parse_siga_csv(_csv(_row("BA", "UFV", "Operação", "nao-e-data", "10")))


def test_curve_is_cumulative_and_step_wise() -> None:
    rows, snapshot = parse_siga_csv(CSV)
    curve = build_capacity_curve(rows, snapshot)
    at = curve.set_index("date")
    assert at.loc["2020-03-01", "SOL"] == 100
    assert at.loc["2020-03-01", "EOL"] == 200
    assert at.loc["2022-06-10", "SOL"] == 150.5
    assert at.loc["2022-06-10", "EOL"] == 200  # forward-filled
    assert at.loc["2026-03-21", "SOL"] == 170.5
    assert (curve["snapshot"] == snapshot).all()


def test_ne_capacity_mw_lookup_by_date(tmp_path: Path) -> None:
    path = tmp_path / "siga.parquet"
    _write_cache(path)
    assert ne_capacity_mw("2019-12-31", path=path, today=NOW) == {
        "SOL": 0.0,
        "EOL": 0.0,
    }
    assert ne_capacity_mw("2021-01-01", path=path, today=NOW) == {
        "SOL": 100.0,
        "EOL": 200.0,
    }
    # tz-aware Fortaleza timestamp, after the last step -> latest values
    late = pd.Timestamp("2026-10-04 23:00", tz="America/Fortaleza")
    assert ne_capacity_mw(late, path=path, today=NOW) == {
        "SOL": 170.5,
        "EOL": 500.0,
    }


@respx.mock
def test_fetch_retries_then_succeeds() -> None:
    route = respx.get(SIGA_CSV_URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, text=CSV)]
    )
    assert fetch_siga_csv() == CSV
    assert route.call_count == 2


@respx.mock
def test_fetch_persistent_failure_raises_source_error() -> None:
    respx.get(SIGA_CSV_URL).mock(return_value=httpx.Response(500))
    with pytest.raises(SourceError):
        fetch_siga_csv()


@respx.mock
def test_refresh_cache_writes_parquet(tmp_path: Path) -> None:
    respx.get(SIGA_CSV_URL).mock(return_value=httpx.Response(200, text=CSV))
    path = tmp_path / "siga.parquet"
    curve = refresh_cache(path)
    assert list(pd.read_parquet(path).columns) == ["date", "SOL", "EOL", "snapshot"]
    assert curve["SOL"].iloc[-1] == 170.5


@respx.mock
def test_stale_cache_triggers_refresh(tmp_path: Path) -> None:
    path = tmp_path / "siga.parquet"
    _write_cache(path)
    newer = _csv(_row("BA", "UFV", "Operação", "2020-03-01", "999000"))
    respx.get(SIGA_CSV_URL).mock(return_value=httpx.Response(200, text=newer))
    got = ne_capacity_mw("2026-12-01", path=path, today=pd.Timestamp("2026-12-01"))
    assert got["SOL"] == 999.0


@respx.mock
def test_stale_cache_and_network_down_falls_back_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "siga.parquet"
    _write_cache(path)
    respx.get(SIGA_CSV_URL).mock(return_value=httpx.Response(500))
    with caplog.at_level(logging.WARNING):
        got = ne_capacity_mw("2026-12-01", path=path, today=pd.Timestamp("2026-12-01"))
    assert got["SOL"] == 170.5
    assert "stale" in caplog.text


@respx.mock
def test_missing_cache_and_network_down_raises(tmp_path: Path) -> None:
    respx.get(SIGA_CSV_URL).mock(return_value=httpx.Response(500))
    with pytest.raises(SourceError):
        ne_capacity_mw("2026-12-01", path=tmp_path / "none.parquet")


@respx.mock
@pytest.mark.parametrize(
    "payload",
    [
        _csv(_row("BA", "UFV", "Operação", "nao-e-data", "10")),  # ValidationError
        "a;b\r\n1;2\r\n1;2;3;4\r\n",  # pandas ParserError (HTML / ragged 200)
        "",  # EmptyDataError
        _csv(),  # header only: no snapshot date to read
    ],
    ids=["schema-drift", "ragged-200", "empty-200", "header-only"],
)
def test_stale_cache_and_bad_payload_falls_back_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, payload: str
) -> None:
    path = tmp_path / "siga.parquet"
    _write_cache(path)
    respx.get(SIGA_CSV_URL).mock(return_value=httpx.Response(200, text=payload))
    with caplog.at_level(logging.WARNING):
        got = ne_capacity_mw("2026-12-01", path=path, today=pd.Timestamp("2026-12-01"))
    assert got["SOL"] == 170.5
    assert "stale" in caplog.text


@respx.mock
def test_missing_cache_and_bad_payload_still_raises(tmp_path: Path) -> None:
    respx.get(SIGA_CSV_URL).mock(
        return_value=httpx.Response(200, text="a;b\r\n1;2;3\r\n")
    )
    with pytest.raises((SourceError, ValueError)):
        ne_capacity_mw("2026-12-01", path=tmp_path / "none.parquet")


def test_parse_header_only_csv_raises_source_error() -> None:
    with pytest.raises(SourceError, match="no rows"):
        parse_siga_csv(_csv())


def test_backoff_waits_seconds_not_milliseconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(aneel_siga._get.retry, "sleep", sleeps.append)  # type: ignore[attr-defined]
    with respx.mock:
        respx.get(SIGA_CSV_URL).mock(
            side_effect=[httpx.Response(429), httpx.Response(200, text=CSV)]
        )
        fetch_siga_csv()
    assert len(sleeps) == 1
    assert sleeps[0] >= 1.0


@respx.mock
def test_unreadable_cache_is_refreshed_instead_of_crashing(tmp_path: Path) -> None:
    path = tmp_path / "siga.parquet"
    path.write_bytes(b"not a parquet file")
    respx.get(SIGA_CSV_URL).mock(return_value=httpx.Response(200, text=CSV))
    got = ne_capacity_mw("2026-12-01", path=path, today=NOW)
    assert got == {"SOL": 170.5, "EOL": 500.0}


@respx.mock
def test_refresh_cache_write_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "siga.parquet"
    _write_cache(path)
    before = path.read_bytes()

    def boom(self: pd.DataFrame, *args: object, **kwargs: object) -> None:
        Path(str(args[0])).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    respx.get(SIGA_CSV_URL).mock(return_value=httpx.Response(200, text=CSV))
    with pytest.raises(OSError):
        refresh_cache(path)
    assert path.read_bytes() == before  # the old cache survives a failed write
    assert [p.name for p in tmp_path.iterdir()] == ["siga.parquet"]
