"""scripts/dataset_export.py: the public dataset of docs/dataset/DESIGN.md, offline and
byte-reproducible. A throwaway git repository holds a hand-made fixture (two NE wind
plants, one N plant, one NE solar plant, a few hours of logs). The expected values are
written by hand, the ONS forecast copy is written by the real archiver
(scripts/archive_ons_forecast.py), and the manifest is checked with the system's
sha256 tool; none of the oracles reuses the exporter's own code.
"""

from __future__ import annotations

import csv
import gzip
import shutil
import subprocess
from datetime import date
from pathlib import Path

import archive_ons_forecast as ao
import dataset_export as dx
import pandas as pd
import pytest

TZ = "UTC-03:00"
MAY = pd.Period("2024-05", "M")
DOCS = Path(dx.__file__).resolve().parents[1] / "docs" / "dataset"
CURT_HEADER = (
    "id_subsistema;nom_subsistema;id_estado;nom_estado;nom_usina;id_ons;ceg;"
    "din_instante;val_geracao;val_geracaolimitada;val_disponibilidade;"
    "val_geracaoreferencia;val_geracaoreferenciafinal;cod_razaorestricao;"
    "cod_origemrestricao;dsc_restricao;id_pontoconexao;nom_pontoconexao;"
    "nom_agenteoperador;val_geracaonaorealizadaapurada;num_minutos_rel;"
    "num_minutos_cnf;num_minutos_ene;num_minutos_restricao"
)
WIND_ROWS = [  # as the ONS publishes them (the N plant and the spaces are on purpose)
    "NE;Nordeste;CE;Ceará;CONJUNTO EOLICO CACIMBAS;CJU_CECBS;-;2024-05-01 00:30:00;"
    "10.0;10.0;80.0;40.0;;CNF;LOC;Controle de inequação;CEIBP-230;IBIAPINA II 230;"
    "AGENTE X  ;30.0;0;30;0;30",
    "N;Norte;MA;Maranhão;Conj. Paulino Neves;CJU_MAPLN;-;2024-05-01 00:00:00;"
    "403.784;;294.066;314.051;;;;;MAMR--500-A;MIRANDA II500kVA;SIMM;;;;;",
    "NE;Nordeste;CE;Ceará;EOL OUTRA;CEOUT;EOL.CV.CE.000001-0.01;2024-05-01 00:00:00;"
    "5.0;;6.0;5.5;;;;;CEXXX-69;OUTRA 69;AGENTE Y;;;;;",
    "NE;Nordeste;CE;Ceará;CONJUNTO EOLICO CACIMBAS;CJU_CECBS;-;2024-05-01 00:00:00;"
    "50.5;;80.0;55.25;;;;;CEIBP-230;IBIAPINA II 230;AGENTE X  ;;;;;",
]
SOLAR_ROWS = [
    "NE;Nordeste;BA;Bahia;Conj. BJL;CJU_BABJL;-;2024-05-01 12:00:00;"
    "30.0;;35.0;31.0;;;;;BABJS-69--A;B.JESUS LAPA - 69 kV (A);VISUS;;;;;",
]
CAP_HEADER = (
    "id_subsistema;nom_subsistema;id_estado;nom_estado;nom_modalidadeoperacao;"
    "nom_agenteproprietario;nom_agenteoperador;nom_tipousina;nom_usina;ceg;"
    "nom_unidadegeradora;cod_equipamento;num_unidadegeradora;nom_combustivel;"
    "dat_entradateste;dat_entradaoperacao;dat_desativacao;val_potenciaefetiva"
)
CAP_ROWS = [
    "NE;NORDESTE       ;CE;CEARA;TIPO II-B;AG1;AG1;EOLIELÉTRICA;CACIMBAS 2;"
    "EOL.CV.CE.1;UG 1;CECBS-UG1  ;1  ;EÓLICA;2018-01-01;2018-02-01;;21.6",
    "NE;NORDESTE       ;AL;ALAGOAS;TIPO I;AXIA;AXIA;HIDROELÉTRICA;XINGÓ;UHE.1;UG 3;"
    "ALUXG-0UG3 ;3 ;HIDRÁULICA;1996-07-31;1996-07-31;;527.0",
    "SE;SUDESTE;SP;SAO PAULO;TIPO I;X;X;EOLIELÉTRICA;EOL SP;EOL.1;UG 1;SPX;1;EÓLICA;"
    "2020-01-01;2020-01-01;;10.0",
    "NE;NORDESTE       ;BA;BAHIA;TIPO II-C;Y;Y;FOTOVOLTAICA;BJL;UFV.1;UG 1;BABJL1;1;"
    "SOLAR;2021-01-01;2021-02-01;;35.0",
]


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t.invalid"]
        + list(args),
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def _commit(repo: Path) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "fixture")
    return _git(repo, "rev-parse", "HEAD")


def _columns(table: str) -> list[str]:
    with (DOCS / "dictionary.csv").open(encoding="utf-8") as f:
        return [r["column"] for r in csv.DictReader(f) if r["table"] == table]


def _value(col: str, day: str, hour: int, series: str) -> object:
    target = pd.Timestamp(day) + pd.Timedelta(days=1, hours=hour)
    fixed = {
        "issue_date": pd.Timestamp(day),
        "issued_at": pd.Timestamp(f"{day} 16:44", tz="UTC"),
        "target_time": target.tz_localize(TZ),
        "tech": "eol",
        "hour": hour,
        "horizon_h": 25 + hour,
        "nwp_version": 1,
        "series": series,
        "plant_id": None if series.startswith("ne_") else series,
        "served_by": "primary",
        "recipe": "production",
        "regime_flag": "ok",
        "calibrator": "mondrian_median_aci",
        "model_trained_through": "2026-09-30 23:00:00-03:00",
        "ons_last_modified": "Tue, 20 Oct 2026 21:02:46 GMT",
    }
    if col in fixed:
        return fixed[col]
    if col.endswith("sha256") or col == "code_sha":
        return "ab" * 20
    return 10.0 + hour  # every other log column is a float (MW, weight, W/m2)


def _log(table: str, day: str, series: str, drop: tuple[str, ...] = ()) -> pd.DataFrame:
    cols = [c for c in _columns(table) if c not in drop]
    return pd.DataFrame([{c: _value(c, day, h, series) for c in cols} for h in (0, 1)])


def _ons_copy(path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Two dispatch points in the ONS long format, archived by the real archiver."""
    lines = [";".join(ao.COLUMNS)]
    for k in range(1, 49):
        lines.append(f"20261018;{k};AAA;Usina A 230kV;{k}.00;{k}.50")
        lines.append(f"20261018;{k};BBB;Usina B 69kV;{100 + k}.00;{100 + k}.00")
    monkeypatch.setattr(ao, "MIN_PLANTS", 1)
    wide = ao.to_wide("\n".join(lines).encode(), date(2026, 10, 18))
    meta = {
        "source": "https://example.invalid/PROGRAMACAO_X_PREVISAO_2026_10_18.csv",
        "last_modified": "Sat, 17 Oct 2026 22:18:07 GMT",
        "etag": '"e1"',
        "sha256": "5" * 64,
        "bytes": "123",
        "fetched_utc": "2026-10-17T22:30:00+00:00",
    }
    assert ao.write_day(path, wide, meta)
    return meta


@pytest.fixture
def fx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    repo, raw = tmp_path / "repo", tmp_path / "raw"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(dx.__file__, repo / "scripts" / "dataset_export.py")
    shutil.copytree(DOCS, repo / "docs" / "dataset")
    (repo / "config").mkdir()
    (repo / "config" / "outages.toml").write_text("# no entries\n")
    (repo / "config" / "plants.toml").write_text(
        '[[plant]]\nid = "cacimbas"\nons_ids = ["CJU_CECBS"]\n'
    )
    fc = repo / "data" / "forecasts"
    (fc / "plants").mkdir(parents=True)
    (fc / "night").mkdir()
    late = ("served_by", "inputs_sha256", "code_sha", "regime_flag", "recipe")
    _log("d1_ne", "2026-10-13", "ne", drop=late).to_parquet(
        fc / "D+1_2026-10-13.parquet"
    )
    ne15 = _log("d1_ne", "2026-10-15", "ne")
    ne15.loc[1, "served_by"] = "climatology"
    ne15.to_parquet(fc / "D+1_2026-10-15.parquet")
    plants = pd.concat(
        [_log("d1_plants", "2026-10-13", s) for s in ("cacimbas", "plant_x")],
        ignore_index=True,
    )
    plants.to_parquet(fc / "plants" / "D+1_2026-10-13.parquet")
    night = pd.concat(
        [
            _log("d1_night", "2026-10-20", s)
            for s in ("cacimbas", "ne_eol", "plant_x")
        ],
        ignore_index=True,
    )
    # one row written after its own target hour (00:00 UTC-3 = 03:00 UTC)
    night.loc[2, "issued_at"] = pd.Timestamp("2026-10-21 04:00", tz="UTC")
    night.to_parquet(fc / "night" / "D+1_2026-10-20.parquet")
    meta = _ons_copy(repo / "data" / "ons_forecast" / "2026-10-18.csv.xz", monkeypatch)
    op = repo / "data" / "operational"
    op.mkdir(parents=True)
    hours = pd.DatetimeIndex(
        [
            "2024-04-30 23:00",
            "2024-05-01 00:00",
            "2024-05-01 01:00",
            "2024-06-01 00:00",
            "2026-10-14 00:00",  # the two target hours of the 2026-10-13 NE issue;
            "2026-10-14 01:00",  # the 2026-10-15 issue's targets have no value
        ]
    ).tz_localize(TZ)
    pd.DataFrame({"timestamp": hours, "ne_sol": 0.0, "ne_eol": 5000.0}).to_parquet(
        op / "ons_hourly.parquet"
    )
    for s in dx.SUBMARKETS:
        pd.DataFrame({"timestamp": hours, "pld_brl_mwh": 61.07}).to_parquet(
            op / f"pld_{s}.parquet"
        )
    curt = raw / "ons_curtailment"
    curt.mkdir(parents=True)
    (curt / "RESTRICAO_COFF_EOLICA_2024_05.csv").write_text(
        "\n".join([CURT_HEADER, *WIND_ROWS]) + "\n", encoding="utf-8"
    )
    (curt / "RESTRICAO_COFF_FOTOVOLTAICA_2024_05.csv").write_text(
        "\n".join([CURT_HEADER, *SOLAR_ROWS]) + "\n", encoding="utf-8"
    )
    (raw / "ons_programacao").mkdir()
    (raw / "ons_programacao" / "CAPACIDADE_GERACAO.csv").write_text(
        "\n".join([CAP_HEADER, *CAP_ROWS]) + "\n", encoding="utf-8"
    )
    _git(repo, "init", "-q")
    return {"repo": repo, "raw": raw, "commit": _commit(repo), "meta": meta}


def _export(fx: dict, out: Path, plants: str = "all") -> dict:
    src = dx.GitSource(fx["commit"], repo=fx["repo"])
    return dx.export(
        src, fx["raw"], out, MAY, MAY, "v-test", plants, log=lambda s: None
    )


def _pq(out: Path, rel: str) -> pd.DataFrame:
    return pd.read_parquet(out / "parquet" / f"{rel}.parquet")


def test_hand_fixture_values(fx: dict, tmp_path: Path) -> None:
    out = tmp_path / "out"
    prov = _export(fx, out)
    wind = _pq(out, "ons_plant_curtailment/eol/ons_plant_curtailment_eol_2024-05")
    assert list(wind["nom_usina"]) == [
        "CONJUNTO EOLICO CACIMBAS",
        "EOL OUTRA",
        "CONJUNTO EOLICO CACIMBAS",
    ]  # NE only, sorted by time then name; the N plant is gone
    assert list(wind["timestamp"]) == [
        pd.Timestamp("2024-05-01 00:00", tz=TZ),
        pd.Timestamp("2024-05-01 00:00", tz=TZ),
        pd.Timestamp("2024-05-01 00:30", tz=TZ),
    ]
    assert wind["val_geracaonaorealizadaapurada"].isna().tolist() == [True, True, False]
    assert wind["val_geracaonaorealizadaapurada"].iloc[2] == 30.0
    assert str(wind["num_minutos_cnf"].dtype) == "Int64"
    assert wind["num_minutos_cnf"].iloc[2] == 30
    assert set(wind["nom_agenteoperador"]) == {"AGENTE X", "AGENTE Y"}
    with gzip.open(
        out / "csv/ons_plant_curtailment/eol/ons_plant_curtailment_eol_2024-05.csv.gz",
        "rt",
        encoding="utf-8",
    ) as f:
        lines = f.read().splitlines()
    assert lines[0] == "tech,timestamp," + CURT_HEADER.replace(
        "din_instante;", ""
    ).replace(";", ",")
    assert lines[1] == (
        "eol,2024-05-01T00:00:00-03:00,NE,Nordeste,CE,Ceará,CONJUNTO EOLICO CACIMBAS,"
        "CJU_CECBS,-,50.5,,80.0,55.25,,,,,CEIBP-230,IBIAPINA II 230,AGENTE X,,,,,"
    )
    solar = _pq(out, "ons_plant_curtailment/sol/ons_plant_curtailment_sol_2024-05")
    assert list(solar["nom_usina"]) == ["Conj. BJL"]

    cap = _pq(out, "ons_capacity/ons_capacity")
    assert list(zip(cap["tech"], cap["nom_usina"], strict=True)) == [
        ("eol", "CACIMBAS 2"),
        ("sol", "BJL"),
    ]
    assert list(cap["nom_subsistema"]) == ["NORDESTE", "NORDESTE"]
    assert list(cap["val_potenciaefetiva"]) == [21.6, 35.0]

    assert (
        len(_pq(out, "ne_hourly/ne_hourly")) == 5
    )  # from --start on, not cut at --end
    pld = _pq(out, "pld/pld")
    assert sorted(pld["submarket"].unique()) == ["N", "NE", "S", "SE"]
    assert len(pld) == 4 * 5
    assert prov["realized_coverage"] == {
        "d1_ne": {"target_hours": 4, "with_ne_hourly_value": 2},
        "d1_plants": {"target_hours": 2, "inside_t1_period": 0},
    }
    assert prov["ons_copies"] == {
        "days": 1,
        "last_modified_before_programming_day": 1,
        "fetched_before_programming_day": 1,
    }
    night = _pq(out, "d1_night/d1_night")
    assert set(night["series"]) == {"cacimbas", "ne_eol"}  # plant_x is not served
    assert prov["locked_logs"]["d1_night"]["rows_issued_at_or_after_target"] == 1
    assert (out / "dataset_export.py").read_bytes() == Path(dx.__file__).read_bytes()
    assert set(prov["software"]) == {"python", "pandas", "pyarrow", "numpy", "zlib"}

    ons = _pq(out, "ons_d1_forecast_live/ons_d1_forecast_live")
    assert len(ons) == 2 * 48
    assert set(zip(ons["cod_usinapdp"], ons["nom_usinapdp"], strict=True)) == {
        ("AAA", "Usina A 230kV"),
        ("BBB", "Usina B 69kV"),
    }
    a7 = ons[(ons["cod_usinapdp"] == "AAA") & (ons["num_patamar"] == 7)].iloc[0]
    assert (a7["val_previsao"], a7["val_programado"]) == (7.0, 7.5)
    assert set(ons["copy_sha256"]) == {fx["meta"]["sha256"]}
    assert set(ons["dat_programacao"]) == {"2026-10-18"}

    plants = _pq(out, "d1_plants/d1_plants")
    assert set(plants["plant_id"]) == {"cacimbas"}
    assert prov["d1_plants_rows_dropped_not_in_plants_toml"] == 2
    ne = prov["locked_logs"]["d1_ne"]
    assert ne["missing_days"] == ["2026-10-14"]
    assert ne["climatology_issue_days"] == ["2026-10-15"]
    assert ne["rows_issued_at_or_after_target"] == 0
    d1ne = _pq(out, "d1_ne/d1_ne")
    assert d1ne["served_by"].isna().tolist() == [True, True, False, False]

    with (out / "dictionary.csv").open(encoding="utf-8") as f:
        rows = {(r["table"], r["column"]): r for r in csv.DictReader(f)}
    assert rows[("ons_plant_curtailment", "val_geracaolimitada")]["nullable"] == "yes"
    assert rows[("ons_plant_curtailment", "val_geracao")]["nullable"] == "no"
    assert rows[("ons_plant_curtailment", "num_minutos_ene")]["dtype"] == "Int64"
    assert prov["repo_commit"] == fx["commit"]


def test_manifest_matches_the_system_sha256_tool(fx: dict, tmp_path: Path) -> None:
    out = tmp_path / "out"
    _export(fx, out)
    tool = ["sha256sum"] if shutil.which("sha256sum") else ["shasum", "-a", "256"]
    r = subprocess.run([*tool, "-c", "MANIFEST.sha256"], cwd=out, capture_output=True)
    assert r.returncode == 0, r.stdout + r.stderr
    listed = {
        ln.split("  ", 1)[1]
        for ln in (out / "MANIFEST.sha256").read_text().splitlines()
    }
    files = {
        p.relative_to(out).as_posix()
        for p in out.rglob("*")
        if p.is_file() and p.name != "MANIFEST.sha256"
    }
    assert listed == files


def test_rerun_is_byte_identical_and_check_sees_a_change(
    fx: dict, tmp_path: Path
) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    _export(fx, first)
    _export(fx, second)
    assert (first / "MANIFEST.sha256").read_text() == (
        second / "MANIFEST.sha256"
    ).read_text()
    src = dx.GitSource(fx["commit"], repo=fx["repo"])
    assert dx.check(src, fx["raw"], first) == []
    raw = fx["raw"] / "ons_curtailment" / "RESTRICAO_COFF_FOTOVOLTAICA_2024_05.csv"
    raw.write_text(raw.read_text().replace(";30.0;", ";30.5;"), encoding="utf-8")
    changed = dx.check(src, fx["raw"], first)
    assert any("ons_plant_curtailment_sol_2024-05" in ln for ln in changed)


def test_outages_gate_refuses_one_parada(fx: dict, tmp_path: Path) -> None:
    (fx["repo"] / "config" / "outages.toml").write_text(
        '[[parada]]\nplant = "cacimbas"\nstart = "2026-11-01"\n'
    )
    fx["commit"] = _commit(fx["repo"])
    with pytest.raises(dx.ExportError, match="parada"):
        _export(fx, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_allowlist_refuses_a_reports_path(fx: dict) -> None:
    src = dx.GitSource(fx["commit"], repo=fx["repo"])
    with pytest.raises(dx.ExportError, match="ALLOWLIST"):
        src.blob("data/reports/2026-10.md")


def test_a_column_without_a_dictionary_row_stops_the_export(
    fx: dict, tmp_path: Path
) -> None:
    path = fx["repo"] / "docs" / "dataset" / "dictionary.csv"
    path.write_text(
        "".join(
            ln
            for ln in path.read_text().splitlines(keepends=True)
            if not ln.startswith("pld,submarket,")
        )
    )
    fx["commit"] = _commit(fx["repo"])
    with pytest.raises(dx.ExportError, match="without a dictionary row"):
        _export(fx, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_running_exporter_must_be_the_committed_one(
    fx: dict, tmp_path: Path
) -> None:
    path = fx["repo"] / "scripts" / "dataset_export.py"
    path.write_text(path.read_text() + "# edited\n")
    fx["commit"] = _commit(fx["repo"])
    with pytest.raises(dx.ExportError, match="differs"):
        _export(fx, tmp_path / "out")


@pytest.mark.parametrize(
    ("key", "value", "kept"),
    [
        ("ons_ids", "CJU_CECBS", ["CJU_CECBS", "CJU_CECBS"]),
        ("cegs", "EOL.CV.CE.000001-0.01", ["CEOUT"]),  # how Malhadinha is matched
        ("ons_names", "EOL OUTRA", ["CEOUT"]),
    ],
)
def test_served_keeps_only_the_configured_plants(
    fx: dict, tmp_path: Path, key: str, value: str, kept: list[str]
) -> None:
    (fx["repo"] / "config" / "plants.toml").write_text(
        f'[[plant]]\nid = "cacimbas"\n{key} = ["{value}"]\n'
    )
    fx["commit"] = _commit(fx["repo"])
    out = tmp_path / "out"
    prov = _export(fx, out, plants="served")
    wind = _pq(out, "ons_plant_curtailment/eol/ons_plant_curtailment_eol_2024-05")
    assert list(wind["id_ons"]) == kept
    assert prov["plants"] == "served"


def test_a_parada_removed_later_still_refuses(fx: dict, tmp_path: Path) -> None:
    path = fx["repo"] / "config" / "outages.toml"
    path.write_text('[[parada]]\nplant = "cacimbas"\nstart = "2026-11-01"\n')
    _commit(fx["repo"])
    path.write_text("# no entries\n")
    fx["commit"] = _commit(fx["repo"])
    with pytest.raises(dx.ExportError, match="parada"):
        _export(fx, tmp_path / "out")


def test_a_month_with_other_columns_stops_and_leaves_nothing(
    fx: dict, tmp_path: Path
) -> None:
    """April as usual, then a May without ``dsc_restricao`` (the ONS added it in its
    dictionary 1.4): the export stops in the middle of T1 and removes what it wrote."""
    curt = fx["raw"] / "ons_curtailment"
    for stem, rows in (("EOLICA", WIND_ROWS), ("FOTOVOLTAICA", SOLAR_ROWS)):
        (curt / f"RESTRICAO_COFF_{stem}_2024_04.csv").write_text(
            "\n".join([CURT_HEADER, *rows]).replace("2024-05", "2024-04") + "\n",
            encoding="utf-8",
        )
    header = CURT_HEADER.replace(";dsc_restricao", "")
    may = [";".join(r.split(";")[:15] + r.split(";")[16:]) for r in WIND_ROWS]
    (curt / "RESTRICAO_COFF_EOLICA_2024_05.csv").write_text(
        "\n".join([header, *may]) + "\n", encoding="utf-8"
    )
    src = dx.GitSource(fx["commit"], repo=fx["repo"])
    out = tmp_path / "out"
    written: list[str] = []
    with pytest.raises(dx.ExportError, match="columns or dtypes changed"):
        dx.export(
            src, fx["raw"], out, pd.Period("2024-04", "M"), MAY, "v", log=written.append
        )
    assert written == ["T1 ons_plant_curtailment_eol_2024-04: 3 NE rows"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["raw", "repo"]
    other = tmp_path / ".out.partial"
    other.mkdir()  # not made by the dry run below, so a failed dry run must keep it
    with pytest.raises(dx.ExportError, match="columns or dtypes changed"):
        dx.export(
            src,
            fx["raw"],
            out,
            pd.Period("2024-04", "M"),
            MAY,
            "v",
            dry_run=True,
            log=lambda s: None,
        )
    assert other.is_dir()


def test_a_missing_raw_month_fails_loud(fx: dict, tmp_path: Path) -> None:
    (fx["raw"] / "ons_curtailment" / "RESTRICAO_COFF_FOTOVOLTAICA_2024_05.csv").unlink()
    with pytest.raises(dx.ExportError, match="missing raw input"):
        _export(fx, tmp_path / "out")


def test_the_title_is_the_readme_heading(fx: dict, tmp_path: Path) -> None:
    """provenance.json and the README the deposit ships carry one title: a title kept
    apart from README.md gave the deposit two (the README heading was never changed)."""
    readme = fx["repo"] / "docs/dataset/README.md"
    body = readme.read_text(encoding="utf-8").partition("\n")[2]
    readme.write_text("# A Test Title, 2024–2026\n" + body, encoding="utf-8")
    fx["commit"] = _commit(fx["repo"])
    assert _export(fx, tmp_path / "out")["title"] == "A Test Title, 2024–2026"
    readme.write_text("A heading-less README\n" + body, encoding="utf-8")
    fx["commit"] = _commit(fx["repo"])
    with pytest.raises(dx.ExportError, match=r"README\.md"):
        _export(fx, tmp_path / "out2")


def test_the_cli_dry_run_needs_no_out_and_writes_nothing(
    fx: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--dry-run`` without ``--out`` is allowed by the CLI (it crashed: the partial
    folder was named from ``out`` = None)."""
    monkeypatch.chdir(fx["repo"])
    before = sorted(p.name for p in fx["repo"].parent.iterdir())
    argv = ["--commit", fx["commit"], "--raw", str(fx["raw"]), "--start", "2024-05"]
    assert dx.main([*argv, "--end", "2024-05", "--dry-run"]) == 0
    assert "nothing written" in capsys.readouterr().out
    assert sorted(p.name for p in fx["repo"].parent.iterdir()) == before


def test_ons_copy_is_one_row_per_point_and_patamar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2 points x 48 patamares = 96 rows, each with its own name (a pivot_table with
    dropna=False gave the code x name cartesian product: 192 rows, half of them NaN)."""
    path = tmp_path / "2026-10-18.csv.xz"
    _ons_copy(path, monkeypatch)
    day = dx.ons_forecast_day(path.read_bytes())
    assert len(day) == 96
    assert not day[["val_previsao", "val_programado"]].isna().any().any()
