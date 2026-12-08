"""scripts/pipeline.py: ``backfill_ons`` (HTTP mocked) and ``materialize``.

Imported by operational_d1.py and forecast_daily.py, so a silent change here
would corrupt the training store of the daily issue.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pipeline
import pytest
import respx

from data.config import Settings
from data.exceptions import SourceError

BASE = "https://dados.ons.org.br"
CKAN = f"{BASE}/api/3/action/package_show"
CAPACITY = {"NE": {"EOL": 27400, "SOL": 4200}}
HEADER = (
    "din_instante;id_subsistema;nom_subsistema;id_estado;nom_estado;"
    "cod_modalidadeoperacao;nom_tipousina;nom_tipocombustivel;nom_usina;"
    "id_ons;ceg;val_geracao"
)


def _row(instant: str, tipo: str, val: float, modal: str = "Conjunto", sub: str = "NE"):
    return ";".join(
        [instant, sub, "NORDESTE", "BA", "BAHIA", modal, tipo, "-", "U", "U", "-"]
        + [str(val)]
    )


def _csv(*rows: str) -> str:
    return "\n".join([HEADER, *rows]) + "\n"


def _url(name: str) -> str:
    return f"{BASE}/dataset/geracao/{name}"


def _ckan(urls: list[str]) -> httpx.Response:
    body = {"result": {"resources": [{"format": "CSV", "url": u} for u in urls]}}
    return httpx.Response(200, json=body)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Settings, Path]:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(scratch))
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    return Settings(data_root=tmp_path / "data"), scratch


def _read(settings: Settings, tech: str, year: int) -> pd.DataFrame:
    return pd.read_parquet(settings.raw_dir / "ons" / f"ne_{tech}" / f"{year}.parquet")


def test_backfill_ons_writes_one_file_per_tech_and_year(env) -> None:  # noqa: ANN001
    settings, scratch = env
    jan = _csv(
        # two plants at 00:00 are summed; MMGD and other subsystems are dropped
        _row("2022-01-01 00:00:00", "EOLIELÉTRICA", 100.0),
        _row("2022-01-01 00:00:00", "EOLIELÉTRICA", 50.5),
        _row("2022-01-01 00:00:00", "FOTOVOLTAICA", 0.0),
        _row("2022-01-01 00:00:00", "FOTOVOLTAICA", 999.0, modal="Tipo I-MMGD"),
        _row("2022-01-01 00:00:00", "EOLIELÉTRICA", 7000.0, sub="S"),
    )
    feb = _csv(
        _row("2022-02-01 12:00:00", "FOTOVOLTAICA", 300.0),
        _row("2022-02-01 12:00:00", "EOLIELÉTRICA", 20.0),
    )
    with respx.mock:
        ckan = respx.get(CKAN).mock(
            return_value=_ckan(
                [
                    _url("GERACAO_USINA-2_2022_02.csv"),
                    _url("GERACAO_USINA-2_2022_01.csv"),
                    _url("GERACAO_USINA-2_2021_01.csv"),  # other year: not fetched
                ]
            )
        )
        respx.get(_url("GERACAO_USINA-2_2022_01.csv")).mock(
            return_value=httpx.Response(200, text=jan)
        )
        respx.get(_url("GERACAO_USINA-2_2022_02.csv")).mock(
            return_value=httpx.Response(200, text=feb)
        )
        pipeline.backfill_ons(settings, (2022,), capacity_ref=CAPACITY)
        assert ckan.call_count == 1
    eol, sol = _read(settings, "eol", 2022), _read(settings, "sol", 2022)
    assert list(eol["generation_mw"]) == [150.5, 20.0]  # sum of plants, by month
    assert list(sol["generation_mw"]) == [0.0, 300.0]  # MMGD (999) excluded
    assert set(eol["location_id"]) == {"ne_eol"} and set(sol["location_id"]) == {
        "ne_sol"
    }
    assert eol["timestamp"].iloc[0].utcoffset() == pd.Timedelta(hours=-3)  # UTC-3
    assert eol["timestamp"].iloc[0].hour == 0 and eol["timestamp"].iloc[1].month == 2
    assert list(scratch.iterdir()) == []  # temp downloads are removed


def test_backfill_ons_skips_years_already_on_disk_without_touching_the_network(
    env,  # noqa: ANN001
) -> None:
    settings, _ = env
    for tech in ("sol", "eol"):
        path = settings.raw_dir / "ons" / f"ne_{tech}" / "2022.parquet"
        path.parent.mkdir(parents=True)
        pd.DataFrame({"x": [1]}).to_parquet(path)
    with respx.mock(assert_all_called=False) as mock:
        ckan = mock.get(CKAN).mock(return_value=_ckan([]))
        pipeline.backfill_ons(settings, (2022,), capacity_ref=CAPACITY)
        assert ckan.call_count == 0
    assert list(_read(settings, "eol", 2022).columns) == ["x"]  # untouched


def test_backfill_ons_refetches_when_only_one_output_exists(env) -> None:  # noqa: ANN001
    settings, _ = env
    old = settings.raw_dir / "ons" / "ne_sol" / "2022.parquet"
    old.parent.mkdir(parents=True)
    pd.DataFrame({"x": [1]}).to_parquet(old)
    data = _csv(
        _row("2022-03-01 01:00:00", "EOLIELÉTRICA", 10.0),
        _row("2022-03-01 01:00:00", "FOTOVOLTAICA", 0.0),
    )
    with respx.mock:
        respx.get(CKAN).mock(return_value=_ckan([_url("GERACAO_USINA-2_2022_03.csv")]))
        respx.get(_url("GERACAO_USINA-2_2022_03.csv")).mock(
            return_value=httpx.Response(200, text=data)
        )
        pipeline.backfill_ons(settings, (2022,), capacity_ref=CAPACITY)
    assert _read(settings, "eol", 2022)["generation_mw"].tolist() == [10.0]
    assert "generation_mw" in _read(settings, "sol", 2022).columns  # replaced


def test_backfill_ons_year_without_resources_is_skipped_and_ckan_asked_once(
    env,
    caplog,  # noqa: ANN001
) -> None:
    settings, _ = env
    data = _csv(_row("2023-01-01 00:00:00", "EOLIELÉTRICA", 5.0))
    with respx.mock:
        ckan = respx.get(CKAN).mock(
            return_value=_ckan([_url("GERACAO_USINA-2_2023.csv")])
        )
        respx.get(_url("GERACAO_USINA-2_2023.csv")).mock(
            return_value=httpx.Response(200, text=data)
        )
        with caplog.at_level("WARNING"):
            pipeline.backfill_ons(settings, (2020, 2023, 2024), capacity_ref=CAPACITY)
        assert ckan.call_count == 1  # one listing for all the years
    assert "no ONS resources for 2020" in caplog.text
    assert not (settings.raw_dir / "ons" / "ne_eol" / "2020.parquet").exists()
    assert not (settings.raw_dir / "ons" / "ne_eol" / "2024.parquet").exists()
    assert _read(settings, "eol", 2023)["generation_mw"].tolist() == [5.0]
    # solar has no rows in the file: an empty (but valid) file is still written
    assert len(_read(settings, "sol", 2023)) == 0


def test_backfill_ons_retries_a_transient_download_failure(env, monkeypatch) -> None:  # noqa: ANN001
    settings, scratch = env
    sleeps: list[float] = []
    monkeypatch.setattr(pipeline.time, "sleep", sleeps.append)
    data = _csv(_row("2022-01-01 00:00:00", "EOLIELÉTRICA", 9.0))
    name = "GERACAO_USINA-2_2022.csv"
    with respx.mock:
        respx.get(CKAN).mock(return_value=_ckan([_url(name)]))
        route = respx.get(_url(name)).mock(
            side_effect=[httpx.Response(503), httpx.Response(200, text=data)]
        )
        pipeline.backfill_ons(settings, (2022,), capacity_ref=CAPACITY)
        assert route.call_count == 2
    assert sleeps == [5]  # back-off before the second attempt
    assert _read(settings, "eol", 2022)["generation_mw"].tolist() == [9.0]
    assert list(scratch.iterdir()) == []


def test_backfill_ons_gives_up_after_three_attempts_and_writes_nothing(
    env,
    monkeypatch,  # noqa: ANN001
) -> None:
    settings, scratch = env
    sleeps: list[float] = []
    monkeypatch.setattr(pipeline.time, "sleep", sleeps.append)
    name = "GERACAO_USINA-2_2022.csv"
    with respx.mock:
        respx.get(CKAN).mock(return_value=_ckan([_url(name)]))
        route = respx.get(_url(name)).mock(return_value=httpx.Response(500))
        with pytest.raises(SourceError):
            pipeline.backfill_ons(settings, (2022,), capacity_ref=CAPACITY)
        assert route.call_count == 3
    assert sleeps == [5, 10]
    assert not (settings.raw_dir / "ons").exists()
    assert list(scratch.iterdir()) == []


def test_backfill_ons_rejects_generation_above_installed_capacity(env) -> None:  # noqa: ANN001
    from data.exceptions import DataValidationError

    settings, _ = env
    data = _csv(_row("2022-01-01 00:00:00", "EOLIELÉTRICA", 99999.0))
    name = "GERACAO_USINA-2_2022.csv"
    with respx.mock:
        respx.get(CKAN).mock(return_value=_ckan([_url(name)]))
        respx.get(_url(name)).mock(return_value=httpx.Response(200, text=data))
        with pytest.raises(DataValidationError):
            pipeline.backfill_ons(settings, (2022,), capacity_ref=CAPACITY)
    assert not (settings.raw_dir / "ons").exists()


def test_materialize_writes_the_six_feature_stores(env, monkeypatch) -> None:  # noqa: ANN001
    settings, _ = env
    calls: list[tuple[Any, ...]] = []

    def fake(tech: str, years: tuple[int, ...], **kw: Any) -> pd.DataFrame:
        calls.append((tech, years, kw.get("regional_mean", False), kw.get("style")))
        return pd.DataFrame(
            {"tech": [tech], "regional": [kw.get("regional_mean", False)]}
        )

    monkeypatch.setattr(pipeline, "load_and_build", fake)
    pipeline.materialize(settings, (2022, 2023))
    names = sorted(p.name for p in settings.processed_dir.iterdir())
    assert names == [
        "features_eol.parquet",
        "features_eol_regional_mean.parquet",
        "features_eol_wide.parquet",
        "features_sol.parquet",
        "features_sol_regional_mean.parquet",
        "features_sol_wide.parquet",
    ]
    assert ("sol", (2022, 2023), True, None) in calls
    assert ("eol", (2022, 2023), False, "per_site_wide") in calls
    regional = pd.read_parquet(
        settings.processed_dir / "features_eol_regional_mean.parquet"
    )
    assert bool(regional["regional"].iloc[0]) and regional["tech"].iloc[0] == "eol"
