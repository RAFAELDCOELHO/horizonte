"""Tests for the ONS client: parse, NE filter, capacity validation, resample.

Covers both the simplified fixture schema (``ons_generation.csv``, canonical
codes) and the real ``geracao-usina-2`` schema (12 columns, Portuguese type
names, MMGD modalidade, hundreds-of-MB yearly files read from disk).
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from data.config import Settings
from data.exceptions import DataValidationError, SourceError
from data.sources import ons as ons_module
from data.sources.ons import (
    build_ons_records,
    ckan_resource_urls,
    download_ons_csv,
    drop_mmgd,
    fetch_ons_csv,
    filter_ne_generation,
    ingest_ons_csv,
    ingest_ons_path,
    load_capacity_reference,
    ne_rows,
    normalize_tipousina,
    ons_year_resource_urls,
    parse_ons_csv,
    read_ons_csv_path,
    to_hourly_generation,
    validate_against_capacity,
)


@pytest.fixture(autouse=True)
def _no_real_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 429/5xx backoff is seconds long in production: never sleep in tests."""
    monkeypatch.setattr(ons_module._get.retry, "sleep", lambda _s: None)  # type: ignore[attr-defined]


FIXTURE = Path(__file__).parent / "fixtures" / "ons_generation.csv"
CAPACITY = {"NE": {"EOL": 27400, "SOL": 4200, "UHE": 11200}}

# Real ``geracao-usina-2`` header (12 columns).
REAL_HEADER = (
    "din_instante;id_subsistema;nom_subsistema;id_estado;nom_estado;"
    "cod_modalidadeoperacao;nom_tipousina;nom_tipocombustivel;nom_usina;"
    "id_ons;ceg;val_geracao"
)


def _csv() -> str:
    return FIXTURE.read_text()


def _make_csv(rows: list[str]) -> str:
    header = "din_instante;id_subsistema;nom_tipousina;val_geracao"
    return "\n".join([header, *rows]) + "\n"


def _real_row(
    instante: str, subsistema: str, modalidade: str, tipo: str, val: str
) -> str:
    return ";".join(
        [
            instante,
            subsistema,
            "NORDESTE",
            "BA",
            "BAHIA",
            modalidade,
            tipo,
            "-",
            "Usina X",
            "UX",
            "-",
            val,
        ]
    )


def _real_csv(rows: list[str]) -> str:
    return "\n".join([REAL_HEADER, *rows]) + "\n"


# --------------------------------------------------------------------------- #
# Simplified fixture schema (unchanged behaviour)
# --------------------------------------------------------------------------- #


def test_parse_reads_all_rows() -> None:
    df = parse_ons_csv(_csv())
    assert len(df) == 7
    assert str(df["din_instante"].dtype).startswith("datetime64")


def test_filter_keeps_only_ne_target_types() -> None:
    df = filter_ne_generation(parse_ons_csv(_csv()), types=("EOL", "SOL"))
    assert set(df["id_subsistema"]) == {"NE"}
    assert set(df["nom_tipousina"]) == {"EOL", "SOL"}
    assert len(df) == 5  # 3 EOL + 2 SOL; UHE and S/EOL dropped


def test_hourly_mw_sums_plants_and_averages_sub_hourly_instants() -> None:
    # MW is a rate: plants add up within an instant, instants average within the hour
    df = filter_ne_generation(parse_ons_csv(_csv()), types=("EOL", "SOL"))
    hourly = to_hourly_generation(df)
    totals = {
        (row.nom_tipousina): row.val_geracao for row in hourly.itertuples(index=False)
    }
    assert totals["EOL"] == 175.0  # ((100 + 50) + 200) / 2
    assert totals["SOL"] == 35.0  # (30 + 40) / 2


def test_build_records_use_type_location_and_utc_minus_3() -> None:
    df = filter_ne_generation(parse_ons_csv(_csv()), types=("EOL", "SOL"))
    records = build_ons_records(to_hourly_generation(df))
    by_id = {r.location_id: r for r in records}
    assert set(by_id) == {"ne_eol", "ne_sol"}
    assert by_id["ne_eol"].source == "ons"
    assert by_id["ne_eol"].generation_mw == 175.0
    assert by_id["ne_eol"].timestamp.utcoffset().total_seconds() == -3 * 3600


def test_ingest_end_to_end() -> None:
    records = ingest_ons_csv(_csv(), CAPACITY, types=("EOL", "SOL"))
    assert {r.location_id for r in records} == {"ne_eol", "ne_sol"}


def test_validate_passes_within_capacity() -> None:
    df = ne_rows(parse_ons_csv(_csv()))
    validate_against_capacity(df, CAPACITY)  # must not raise


def test_validate_raises_when_capacity_exceeded() -> None:
    csv = _make_csv(["2024-01-15 12:00:00;NE;SOL;5000.0"])  # > 4200 * 1.05
    df = ne_rows(parse_ons_csv(csv))
    with pytest.raises(DataValidationError, match="SOL"):
        validate_against_capacity(df, CAPACITY)


def test_validate_warns_and_skips_unknown_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv = _make_csv(["2024-01-15 12:00:00;NE;BIO;10.0"])  # no reference key
    df = ne_rows(parse_ons_csv(csv))
    with caplog.at_level("WARNING"):
        validate_against_capacity(df, CAPACITY)  # must not raise
    assert "BIO" in caplog.text


def test_validate_fails_when_subsystem_missing_from_reference() -> None:
    """No ANEEL reference for the subsystem must not silently switch the check off."""
    df = ne_rows(parse_ons_csv(_csv()))
    with pytest.raises(DataValidationError, match="NE"):
        validate_against_capacity(df, {"SE": {"EOL": 100}})
    with pytest.raises(DataValidationError, match="NE"):
        validate_against_capacity(df, {})


def test_load_capacity_reference_from_repo() -> None:
    ref = load_capacity_reference(settings=Settings(_env_file=None))
    assert ref["NE"]["EOL"] == 30000  # 2024 approx (was 27400; pending SIGEL)
    assert ref["NE"]["SOL"] == 8000


# --------------------------------------------------------------------------- #
# Real geracao-usina-2 schema
# --------------------------------------------------------------------------- #


def test_normalize_tipousina_maps_real_names() -> None:
    assert normalize_tipousina("FOTOVOLTAICA") == "SOL"
    assert normalize_tipousina("EOLIELÉTRICA") == "EOL"
    assert normalize_tipousina("HIDROELÉTRICA") == "UHE"
    assert normalize_tipousina("EOL") == "EOL"  # already canonical -> identity


def test_parse_canonicalizes_real_type_names() -> None:
    csv = _real_csv(
        [
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "100.0",
            ),
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "EOLIELÉTRICA",
                "200.0",
            ),
        ]
    )
    df = parse_ons_csv(csv)
    assert set(df["nom_tipousina"]) == {"SOL", "EOL"}


def test_drop_mmgd_removes_distributed_rows() -> None:
    csv = _real_csv(
        [
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "100.0",
            ),
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Pequenas Usinas (MMGD)",
                "FOTOVOLTAICA",
                "50.0",
            ),
        ]
    )
    kept = drop_mmgd(parse_ons_csv(csv))
    assert len(kept) == 1
    assert kept["val_geracao"].iloc[0] == 100.0


def test_drop_mmgd_is_noop_without_column() -> None:
    df = parse_ons_csv(_make_csv(["2024-01-15 12:00:00;NE;SOL;30.0"]))
    assert len(drop_mmgd(df)) == 1  # no cod_modalidadeoperacao column


def test_ingest_real_schema_excludes_mmgd_and_maps_ids() -> None:
    csv = _real_csv(
        [
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "100.0",
            ),
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Pequenas Usinas (MMGD)",
                "FOTOVOLTAICA",
                "40.0",
            ),  # excluded
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "EOLIELÉTRICA",
                "300.0",
            ),
            _real_row(
                "2024-01-01 12:00:00",
                "SE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "999.0",
            ),  # wrong subsystem
        ]
    )
    ref = load_capacity_reference(settings=Settings(_env_file=None))
    records = ingest_ons_csv(csv, ref)
    by_id = {r.location_id: r for r in records}
    assert set(by_id) == {"ne_sol", "ne_eol"}
    assert by_id["ne_sol"].generation_mw == 100.0  # MMGD 40 excluded
    assert by_id["ne_eol"].generation_mw == 300.0


def test_ingest_scopes_validation_to_target_types() -> None:
    # Hydro far exceeds its (stale) capacity, but is not a modelled target ->
    # ingest must not abort. Solar stays within capacity.
    csv = _real_csv(
        [
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "HIDROELÉTRICA",
                "99999.0",
            ),
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "100.0",
            ),
        ]
    )
    records = ingest_ons_csv(csv, CAPACITY, types=("EOL", "SOL"))
    assert {r.location_id for r in records} == {"ne_sol"}


def test_ingest_path_reads_from_disk(tmp_path: Path) -> None:
    csv = _real_csv(
        [
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "120.0",
            ),
            _real_row(
                "2024-01-01 12:30:00",
                "NE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "80.0",
            ),
        ]
    )
    path = tmp_path / "GERACAO_USINA-2_2024_01.csv"
    path.write_text(csv)
    frame = read_ons_csv_path(path)
    assert set(frame.columns) == {
        "din_instante",
        "id_subsistema",
        "cod_modalidadeoperacao",
        "nom_tipousina",
        "val_geracao",
    }
    records = ingest_ons_path(path, CAPACITY)
    by_id = {r.location_id: r for r in records}
    assert by_id["ne_sol"].generation_mw == 100.0  # (120 + 80) / 2: MW averages


def test_hourly_generation_clipped_non_negative() -> None:
    csv = _real_csv(
        [
            _real_row(
                "2024-01-01 03:00:00",
                "NE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "-2.0",
            ),  # sensor noise at night
        ]
    )
    records = ingest_ons_csv(csv, CAPACITY)
    assert records[0].generation_mw == 0.0


# --------------------------------------------------------------------------- #
# Resource discovery
# --------------------------------------------------------------------------- #


def test_ons_year_resource_urls_yearly_and_dedup() -> None:
    base = "https://x/geracao_usina_2_ho/"
    urls = [
        base + "GERACAO_USINA-2_2019.csv",
        base + "GERACAO_USINA-2_2019.csv",  # duplicate in the CKAN listing
        base + "GERACAO_USINA-2_2020.csv",
        base + "GERACAO_USINA-2_2022_01.csv",
    ]
    assert ons_year_resource_urls(urls, 2019) == [base + "GERACAO_USINA-2_2019.csv"]


def test_ons_year_resource_urls_monthly_sorted() -> None:
    base = "https://x/geracao_usina_2_ho/"
    urls = [
        base + "GERACAO_USINA-2_2022_03.csv",
        base + "GERACAO_USINA-2_2022_01.csv",
        base + "GERACAO_USINA-2_2022_02.csv",
        base + "GERACAO_USINA-2_2021.csv",  # different year, excluded
    ]
    got = ons_year_resource_urls(urls, 2022)
    assert got == [
        base + "GERACAO_USINA-2_2022_01.csv",
        base + "GERACAO_USINA-2_2022_02.csv",
        base + "GERACAO_USINA-2_2022_03.csv",
    ]


def test_ckan_resource_urls_returns_csv_links() -> None:
    settings = Settings(_env_file=None)
    url = f"{settings.ons_base_url}/api/3/action/package_show"
    body = {
        "result": {
            "resources": [
                {"format": "CSV", "url": "https://x/geracao-2024.csv"},
                {"format": "PDF", "url": "https://x/doc.pdf"},
            ]
        }
    }
    with respx.mock:
        respx.get(url).mock(return_value=httpx.Response(200, json=body))
        urls = ckan_resource_urls("geracao-usina-2", settings=settings)
    assert urls == ["https://x/geracao-2024.csv"]


def test_ckan_bad_shape_raises_source_error() -> None:
    settings = Settings(_env_file=None)
    url = f"{settings.ons_base_url}/api/3/action/package_show"
    with respx.mock:
        respx.get(url).mock(return_value=httpx.Response(200, json={"oops": True}))
        with pytest.raises(SourceError):
            ckan_resource_urls("geracao-usina-2", settings=settings)


def test_fetch_ons_csv_returns_text() -> None:
    data_url = "https://x/geracao-2024.csv"
    with respx.mock:
        respx.get(data_url).mock(return_value=httpx.Response(200, text=_csv()))
        text = fetch_ons_csv(data_url)
    assert "din_instante" in text


def test_fetch_ons_csv_raises_source_error_on_5xx() -> None:
    data_url = "https://x/broken.csv"
    with respx.mock:
        respx.get(data_url).mock(return_value=httpx.Response(500))
        with pytest.raises(SourceError):
            fetch_ons_csv(data_url)


def test_download_ons_csv_streams_to_disk(tmp_path: Path) -> None:
    data_url = "https://x/GERACAO_USINA-2_2024_01.csv"
    payload = _real_csv(
        [
            _real_row(
                "2024-01-01 12:00:00",
                "NE",
                "Conjunto de Usinas",
                "FOTOVOLTAICA",
                "10.0",
            )
        ]
    )
    dest = tmp_path / "raw" / "ons.csv"
    with respx.mock:
        respx.get(data_url).mock(return_value=httpx.Response(200, text=payload))
        written = download_ons_csv(data_url, dest)
    assert written == dest
    assert "FOTOVOLTAICA" in dest.read_text()


def test_download_ons_csv_raises_source_error_on_5xx(tmp_path: Path) -> None:
    data_url = "https://x/broken.csv"
    with respx.mock:
        respx.get(data_url).mock(return_value=httpx.Response(500))
        with pytest.raises(SourceError):
            download_ons_csv(data_url, tmp_path / "x.csv")


def test_backoff_waits_seconds_not_milliseconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(ons_module._get.retry, "sleep", sleeps.append)  # type: ignore[attr-defined]
    data_url = "https://x/geracao-2024.csv"
    with respx.mock:
        respx.get(data_url).mock(
            side_effect=[httpx.Response(429), httpx.Response(200, text=_csv())]
        )
        fetch_ons_csv(data_url)
    assert len(sleeps) == 1
    assert sleeps[0] >= 1.0


@pytest.mark.network
def test_ckan_live_smoke() -> None:
    urls = ckan_resource_urls("geracao-usina-2")
    assert any("2019" in url for url in urls)
