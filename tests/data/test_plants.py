"""Per-plant config (pydantic), ONS plant series and the incremental plant cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import data.plants as plants_mod
from data.contracts import FORTALEZA_TZ
from data.exceptions import DataValidationError, SourceError
from data.operational import clearsky_ghi
from data.plants import (
    Plant,
    load_plant_series,
    load_plants,
    ons_pdp_codes,
    plant_clearsky,
    read_plant_month,
    refresh_plant_cache,
)

WIND = """
[[plant]]
id = "wind_a"
name = "Wind A"
group = "Fleet X"
portfolio = "atual"
owner_now = "Fleet X Ltda"
submarket = "NE"
tech = "eol"
uf = "RN"
lat = -5.2
lon = -36.0
capacity_mw = 100.0
ons_names = ["CONJUNTO EOLICO A"]
"""
SOLAR = """
[[plant]]
id = "solar_b"
name = "Solar B"
portfolio = "historico"
owner_now = "Other Co"
submarket = "NE"
tech = "sol"
uf = "PI"
lat = -9.0
lon = -45.0
capacity_mw = 50.0
cegs = ["UFV.RS.PI.000001-0.01"]
ons_ids = ["CJU_PIB"]
"""
COLUMNS = (
    "din_instante;id_subsistema;nom_subsistema;id_estado;nom_estado;"
    "cod_modalidadeoperacao;nom_tipousina;nom_tipocombustivel;nom_usina;"
    "id_ons;ceg;val_geracao"
)


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "plants.toml"
    path.write_text(body)
    return path


def _csv(path: Path, rows: list[tuple[str, str, str, str, float]]) -> Path:
    """rows = (instant, nom_usina, id_ons, ceg, MW)."""
    lines = [COLUMNS]
    for instant, name, ons_id, ceg, mw in rows:
        lines.append(
            f"{instant};NE;NORDESTE;BA;BAHIA;TIPO I;EOLIELÉTRICA;Eólica;"
            f"{name};{ons_id};{ceg};{mw}"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def _day(date: str, name: str, mw: float, ceg: str = "-", ons_id: str = "X") -> list:
    return [(f"{date} {h:02d}:00:00", name, ons_id, ceg, mw + h) for h in range(24)]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def test_example_config_validates() -> None:
    plants = load_plants()
    assert len(plants) >= 2
    assert {p.tech for p in plants} <= {"sol", "eol"}
    assert len({p.id for p in plants}) == len(plants)
    for plant in plants:
        assert plant.ons_names or plant.ons_ids or plant.cegs
        assert plant.location.location_id == plant.id  # inside the Brazil bbox


def test_adding_a_plant_is_one_config_entry(tmp_path: Path) -> None:
    one = load_plants(_write(tmp_path, WIND))
    two = load_plants(_write(tmp_path, WIND + SOLAR))
    assert [p.id for p in one] == ["wind_a"]
    assert one[0].group == "Fleet X"
    assert [p.id for p in two] == ["wind_a", "solar_b"]


SOUTHEAST = """
[[plant]]
id = "se_solar"
name = "SE Solar"
portfolio = "historico"
owner_now = "Someone"
submarket = "SE"
tech = "sol"
uf = "MG"
lat = -17.51
lon = -44.79
capacity_mw = 500.0
ons_ids = ["CJU_MGX"]
"""


def test_plant_outside_the_northeast_is_accepted(tmp_path: Path) -> None:
    se = load_plants(_write(tmp_path, SOUTHEAST))[0]
    assert (se.submarket, se.portfolio, se.owner_now) == ("SE", "historico", "Someone")
    assert se.location.latitude == -17.51
    sp = SOUTHEAST.replace("-17.51", "-20.79").replace("-44.79", "-51.52")
    assert load_plants(_write(tmp_path, sp))[0].lon == -51.52  # west of the NE box


def test_shipped_fleet_is_only_the_current_book_with_the_owner_now() -> None:
    fleet = {p.id: p for p in load_plants()}
    assert set(fleet) == {"malhadinha", "cacimbas"}  # sold assets were removed
    assert {p.portfolio for p in fleet.values()} == {"atual"}
    assert all(p.owner_now.strip() for p in fleet.values())
    assert {p.submarket for p in fleet.values()} == {"NE"}  # SE: SOUTHEAST fixture


def test_ids_filter(tmp_path: Path) -> None:
    got = load_plants(_write(tmp_path, WIND + SOLAR), ids=["solar_b"])
    assert [p.id for p in got] == ["solar_b"]
    with pytest.raises(KeyError, match="nope"):
        load_plants(_write(tmp_path, WIND), ids=["nope"])


@pytest.mark.parametrize(
    "patch",
    [
        ('id = "wind_a"', 'id = "Wind A"'),  # not a slug
        ('id = "wind_a"', 'id = "fortaleza"'),  # collides with an NE study site
        ('tech = "eol"', 'tech = "hydro"'),
        ("capacity_mw = 100.0", "capacity_mw = 0"),
        ("lat = -5.2", "lat = 40.0"),  # outside the Brazil bounding box
        ("lat = -5.2", "lat = -60.0"),
        ("lon = -36.0", "lon = 10.0"),  # Europe
        ('portfolio = "atual"', 'portfolio = "outro"'),
        ('submarket = "NE"', 'submarket = "CO"'),
        ('owner_now = "Fleet X Ltda"', ""),  # owner_now is required
        ('ons_names = ["CONJUNTO EOLICO A"]', "ons_names = []"),  # no matcher
        ('uf = "RN"', 'uf = "Rio"'),
    ],
)
def test_invalid_plant_is_rejected(tmp_path: Path, patch: tuple[str, str]) -> None:
    with pytest.raises(ValidationError):
        load_plants(_write(tmp_path, WIND.replace(*patch)))


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        load_plants(_write(tmp_path, WIND + WIND))


# --------------------------------------------------------------------------- #
# ONS rows -> hourly plant series
# --------------------------------------------------------------------------- #


def test_read_plant_month_matches_name_ceg_and_ons_id(tmp_path: Path) -> None:
    plants = load_plants(_write(tmp_path, WIND + SOLAR))
    rows = (
        _day("2025-01-01", "CONJUNTO EOLICO A", 10.0)
        + _day("2025-01-01", "SOMETHING", 5.0, ceg="UFV.RS.PI.000001-0.01")
        + _day("2025-01-02", "OTHER NAME", 7.0, ons_id="CJU_PIB")
        + _day("2025-01-01", "NOT CONFIGURED", 99.0)
    )
    out = read_plant_month(_csv(tmp_path / "m.csv", rows), plants)
    assert set(out["plant_id"]) == {"wind_a", "solar_b"}
    wind = out[out["plant_id"] == "wind_a"].set_index("timestamp")["generation_mw"]
    assert len(wind) == 24
    assert wind.index.tz == FORTALEZA_TZ
    assert wind.iloc[0] == 10.0 and wind.iloc[5] == 15.0
    solar = out[out["plant_id"] == "solar_b"]
    assert len(solar) == 48  # ceg match on day 1 + ons_id match on day 2
    assert 99.0 not in out["generation_mw"].to_numpy()


def test_read_plant_month_sums_members_and_averages_half_hours(tmp_path: Path) -> None:
    plants = load_plants(_write(tmp_path, WIND))
    rows = [
        ("2025-01-01 00:00:00", "CONJUNTO EOLICO A", "X", "-", 10.0),
        ("2025-01-01 00:30:00", "CONJUNTO EOLICO A", "X", "-", 30.0),
        ("2025-01-01 01:00:00", "CONJUNTO EOLICO A", "X", "-", 4.0),
        ("2025-01-01 01:00:00", "CONJUNTO EOLICO A", "Y", "-", 6.0),  # 2nd member row
    ]
    out = read_plant_month(_csv(tmp_path / "m.csv", rows), plants)
    assert out["generation_mw"].tolist() == [20.0, 10.0]


def test_unpublished_hour_is_missing_not_zero(tmp_path: Path) -> None:
    plants = load_plants(_write(tmp_path, WIND))
    rows = [
        ("2025-01-01 00:00:00", "CONJUNTO EOLICO A", "X", "-", float("nan")),
        ("2025-01-01 01:00:00", "CONJUNTO EOLICO A", "X", "-", 4.0),
    ]
    out = read_plant_month(_csv(tmp_path / "m.csv", rows), plants)
    assert out["generation_mw"].tolist() == [4.0]  # hour 0 absent, not 0 MW


def test_negative_generation_is_clipped_to_zero(tmp_path: Path) -> None:
    plants = load_plants(_write(tmp_path, WIND))
    rows = [("2025-01-01 00:00:00", "CONJUNTO EOLICO A", "X", "-", -3.0)]
    out = read_plant_month(_csv(tmp_path / "m.csv", rows), plants)
    assert out["generation_mw"].tolist() == [0.0]


def test_generation_above_capacity_is_rejected(tmp_path: Path) -> None:
    plants = load_plants(_write(tmp_path, WIND))  # 100 MW, tolerance x1.05
    rows = [("2025-01-01 00:00:00", "CONJUNTO EOLICO A", "X", "-", 120.0)]
    with pytest.raises(DataValidationError, match="wind_a"):
        read_plant_month(_csv(tmp_path / "m.csv", rows), plants)


def test_listed_bad_hour_is_dropped_but_other_excess_still_aborts(
    tmp_path: Path,
) -> None:
    drop = WIND.replace(
        "capacity_mw = 100.0",
        "capacity_mw = 100.0\nons_drop_hours = [2025-01-01T00:00:00]",
    )
    plants = load_plants(_write(tmp_path, drop))
    assert plants[0].ons_drop_hours == [
        pd.Timestamp("2025-01-01 00:00").to_pydatetime()
    ]
    rows = [
        ("2025-01-01 00:00:00", "CONJUNTO EOLICO A", "X", "-", 182.0),  # listed
        ("2025-01-01 01:00:00", "CONJUNTO EOLICO A", "X", "-", 50.0),
    ]
    out = read_plant_month(_csv(tmp_path / "m.csv", rows), plants)
    assert out["generation_mw"].tolist() == [50.0]  # the bad hour is a gap, not data
    rows[1] = ("2025-01-01 01:00:00", "CONJUNTO EOLICO A", "X", "-", 182.0)
    with pytest.raises(DataValidationError, match="wind_a"):
        read_plant_month(_csv(tmp_path / "m.csv", rows), plants)


# --------------------------------------------------------------------------- #
# Incremental cache
# --------------------------------------------------------------------------- #


def test_refresh_is_incremental_and_fresh_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plants = load_plants(_write(tmp_path, WIND))
    raw, cache = tmp_path / "raw", tmp_path / "cache"
    raw.mkdir()
    jan = _csv(
        raw / "GERACAO_USINA-2_2025_01.csv", _day("2025-01-31", "CONJUNTO EOLICO A", 10)
    )
    feb = _csv(
        raw / "GERACAO_USINA-2_2025_02.csv", _day("2025-02-01", "CONJUNTO EOLICO A", 20)
    )
    through = pd.Timestamp("2025-02-01 23:00", tz=FORTALEZA_TZ)
    calls: list[str] = []
    real = plants_mod.read_plant_month
    monkeypatch.setattr(
        plants_mod,
        "read_plant_month",
        lambda path, p: calls.append(Path(path).name) or real(path, p),
    )
    kwargs = {"cache_dir": cache, "local_dir": raw, "start": pd.Timestamp("2025-01-01")}

    refresh_plant_cache(plants, through, **kwargs)
    series = load_plant_series(plants[0], cache)
    assert series.index.min() == pd.Timestamp("2025-01-31 00:00", tz=FORTALEZA_TZ)
    assert series.index.max() == through
    assert len(calls) == 2

    calls.clear()  # nothing new → nothing read
    refresh_plant_cache(plants, through, **kwargs)
    assert calls == []

    # ONS revised the last month: only that file is re-read, and the new value wins.
    feb.unlink()
    _csv(raw / feb.name, _day("2025-02-01", "CONJUNTO EOLICO A", 30))
    later = pd.Timestamp("2025-02-02 00:00", tz=FORTALEZA_TZ)
    _csv(
        raw / feb.name,
        _day("2025-02-01", "CONJUNTO EOLICO A", 30)
        + [("2025-02-02 00:00:00", "CONJUNTO EOLICO A", "X", "-", 1.0)],
    )
    refresh_plant_cache(plants, later, **kwargs)
    assert calls == [feb.name]
    series = load_plant_series(plants[0], cache)
    assert series[pd.Timestamp("2025-02-01 00:00", tz=FORTALEZA_TZ)] == 30.0
    assert series.index.max() == later
    assert jan.exists()


def test_new_plant_triggers_a_history_backfill(tmp_path: Path) -> None:
    raw, cache = tmp_path / "raw", tmp_path / "cache"
    raw.mkdir()
    _csv(
        raw / "GERACAO_USINA-2_2025_01.csv",
        _day("2025-01-01", "CONJUNTO EOLICO A", 10)
        + _day("2025-01-01", "S", 5.0, ceg="UFV.RS.PI.000001-0.01"),
    )
    through = pd.Timestamp("2025-01-01 23:00", tz=FORTALEZA_TZ)
    kwargs = {"cache_dir": cache, "local_dir": raw, "start": pd.Timestamp("2025-01-01")}
    wind_only = load_plants(_write(tmp_path, WIND))
    refresh_plant_cache(wind_only, through, **kwargs)
    both = load_plants(_write(tmp_path, WIND + SOLAR))
    refresh_plant_cache(both, through, **kwargs)
    assert len(load_plant_series(both[1], cache)) == 24


# --------------------------------------------------------------------------- #
# Deterministic features
# --------------------------------------------------------------------------- #


def test_plant_clearsky_matches_the_regional_helper_at_a_known_site() -> None:
    from data.locations import FORTALEZA

    plant = Plant(
        id="at_fortaleza",
        name="x",
        tech="sol",
        uf="CE",
        portfolio="atual",
        owner_now="x",
        submarket="NE",
        lat=FORTALEZA.latitude,
        lon=FORTALEZA.longitude,
        capacity_mw=10,
        ons_names=["X"],
    )
    grid = pd.date_range("2025-03-01", periods=48, freq="1h", tz=FORTALEZA_TZ)
    expected = clearsky_ghi(["fortaleza"], grid)
    got = plant_clearsky(plant, grid)
    assert np.allclose(got, expected)
    assert got.max() > 0


# --------------------------------------------------------------------------- #
# Month file sourcing: parquet first, CSV fallback
# --------------------------------------------------------------------------- #

CSV_URL = "https://ons.example/GERACAO_USINA-2_2025_01.csv"


def test_parquet_month_reads_like_the_csv(tmp_path: Path) -> None:
    plants = load_plants(_write(tmp_path, WIND))
    csv = _csv(tmp_path / "m.csv", _day("2025-01-01", "CONJUNTO EOLICO A", 10))
    parquet = tmp_path / "m.parquet"
    pd.read_csv(csv, sep=";").to_parquet(parquet)
    pd.testing.assert_frame_equal(
        read_plant_month(csv, plants), read_plant_month(parquet, plants)
    )


def test_download_prefers_parquet_then_falls_back_to_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def fake(url: str, dest: Path) -> Path:
        asked.append(url)
        if url.endswith(".parquet") and fail_parquet:
            raise SourceError("404")
        return Path(dest)

    monkeypatch.setattr(plants_mod, "download_ons_csv", fake)
    monkeypatch.setattr(plants_mod, "ckan_resource_urls", lambda _: [CSV_URL])
    period = pd.Period("2025-01", "M")

    fail_parquet = False
    path, _ = plants_mod._fetch_month(period, None, tmp_path, None)
    assert path is not None and path.suffix == ".parquet"
    assert asked == [CSV_URL.replace(".csv", ".parquet")]

    asked.clear()
    fail_parquet = True
    path, _ = plants_mod._fetch_month(period, None, tmp_path, None)
    assert path is not None and path.suffix == ".csv"
    assert asked == [CSV_URL.replace(".csv", ".parquet"), CSV_URL]

    other = pd.Period("2025-02", "M")  # not listed by ONS yet
    assert plants_mod._fetch_month(other, None, tmp_path, [CSV_URL])[0] is None


def test_ons_pdp_code_is_optional_and_read_from_the_repo_config() -> None:
    assert ons_pdp_codes(load_plants()) == {"cacimbas": "IYCBS", "malhadinha": "MLEMAU"}
    base = load_plants()[0].model_dump()
    assert Plant(**{**base, "ons_pdp_code": None}).ons_pdp_code is None
    with pytest.raises(ValidationError):  # the ONS file pads; config is stripped
        Plant(**{**base, "ons_pdp_code": "IYCBS "})
