"""Per-plant reader of the ONS constrained-off CSVs (match + reason split)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.exceptions import SourceError
from data.plants import Plant
from data.sources import ons_curtailment as oc

HEADER = (
    "id_subsistema;nom_usina;id_ons;ceg;din_instante;val_geracao;"
    "val_disponibilidade;val_geracaoreferencia;val_geracaonaorealizadaapurada;"
    "cod_razaorestricao"
)


def _plant(pid: str, **kw: object) -> Plant:
    base = dict(
        id=pid,
        name=pid,
        tech="eol",
        uf="CE",
        portfolio="atual",
        owner_now="x",
        submarket="NE",
        lat=-3.9,
        lon=-41.0,
        capacity_mw=100.0,
    )
    return Plant(**{**base, **kw})  # type: ignore[arg-type]


CONJ = _plant("conj", ons_names=["CONJ A"], ons_ids=["CJU_A"])
STAND = _plant("stand", cegs=["EOL.CV.CE.030841-2.01"])


def _csv(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "m.csv"
    path.write_text("\n".join([HEADER, *rows]) + "\n")
    return path


def test_matches_by_name_id_and_ceg_and_ignores_others(tmp_path: Path) -> None:
    path = _csv(
        tmp_path,
        [
            "NE;CONJ A;CJU_A;-;2026-09-01 10:00:00;70;90;80;10;ENE",  # name+id
            "NE;RENAMED;CJU_A;-;2026-09-01 10:00:00;5;6;5;0;",  # id only: summed
            "NE;EOL MALHADINHA;CEEMAU;EOL.CV.CE.030841-2.01;2026-09-01 10:00:00;"
            "20;23;21;1;REL",  # ceg
            "NE;OTHER;CJU_Z;-;2026-09-01 10:00:00;999;999;999;0;",
        ],
    )
    out = oc.read_plant_month(path, [CONJ, STAND])
    by = out.set_index("plant_id")
    assert set(by.index) == {"conj", "stand"}
    conj = by.loc["conj"]
    assert conj["gen_mw"] == 75 and conj["ref_mw"] == 85 and conj["cut_ene_mw"] == 10
    assert by.loc["stand", "cut_rel_mw"] == 1
    assert by.loc["stand", "timestamp"] == pd.Timestamp(
        "2026-09-01 10:00", tz=FORTALEZA_TZ
    )


def test_splits_cut_by_reason_per_instant(tmp_path: Path) -> None:
    path = _csv(
        tmp_path,
        [
            "NE;CONJ A;CJU_A;-;2026-09-01 10:00:00;60;90;80;12;ENE",
            "NE;CONJ A;CJU_A;-;2026-09-01 10:30:00;60;90;80;3;CNF",
            "NE;CONJ A;CJU_A;-;2026-09-01 11:00:00;60;90;80;4;REL",
            "NE;CONJ A;CJU_A;-;2026-09-01 11:30:00;60;90;80;;",  # not restricted
            "NE;CONJ A;CJU_A;-;2026-09-01 12:00:00;60;90;80;2;XYZ",  # unknown code
        ],
    )
    out = oc.read_plant_month(path, [CONJ]).set_index("timestamp")
    cols = ["cut_ene_mw", "cut_cnf_mw", "cut_rel_mw", "cut_other_mw"]
    assert out[cols].to_numpy().tolist() == [
        [12, 0, 0, 0],
        [0, 3, 0, 0],
        [0, 0, 4, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 2],
    ]


def test_midnight_without_time_and_negative_gen_clipped(tmp_path: Path) -> None:
    path = _csv(
        tmp_path,
        [
            "NE;CONJ A;CJU_A;-;2026-09-02;-1.5;90;0;;",
            "NE;CONJ A;CJU_A;-;2026-09-02 00:30:00;4;90;5;;",
        ],
    )
    out = oc.read_plant_month(path, [CONJ])
    assert out["timestamp"].iloc[0] == pd.Timestamp("2026-09-02", tz=FORTALEZA_TZ)
    assert out["gen_mw"].iloc[0] == 0.0


def test_blank_avail_and_ref_stay_nan_not_zero(tmp_path: Path) -> None:
    """A blank availability / reference is missing data, never a measured 0 MW."""
    path = _csv(
        tmp_path,
        [
            "NE;CONJ A;CJU_A;-;2026-09-02 00:00:00;4;;;;",  # both blank
            "NE;CONJ A;CJU_A;-;2026-09-02 00:30:00;4;90;5;;",
        ],
    )
    out = oc.read_plant_month(path, [CONJ]).set_index("timestamp")
    first, second = out.iloc[0], out.iloc[1]
    assert pd.isna(first["avail_mw"]) and pd.isna(first["ref_mw"])
    assert second["avail_mw"] == 90.0 and second["ref_mw"] == 5.0
    assert first["gen_mw"] == 4.0


def test_blank_cut_means_no_restriction_zero(tmp_path: Path) -> None:
    """ONS publishes every plant x half hour; a blank GNRa is a period with no
    limitation (blank exactly where cod_razaorestricao / val_geracaolimitada are
    blank), so 0 MW is the documented reading, not an invention."""
    path = _csv(tmp_path, ["NE;CONJ A;CJU_A;-;2026-09-02 00:00:00;4;90;5;;"])
    out = oc.read_plant_month(path, [CONJ])
    assert out["cut_ene_mw"].iloc[0] == 0.0 and out["cut_other_mw"].iloc[0] == 0.0


def test_missing_columns_and_corrupt_values_fail_closed(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("nom_usina;id_ons\nA;B\n")
    with pytest.raises(SourceError):
        oc.read_plant_month(bad, [CONJ])
    corrupt = _csv(tmp_path, ["NE;CONJ A;CJU_A;-;2026-09-01 10:00:00;-50;9;9;0;"])
    with pytest.raises(Exception, match="below"):
        oc.read_plant_month(corrupt, [CONJ])


def test_no_match_returns_empty_frame(tmp_path: Path) -> None:
    path = _csv(tmp_path, ["NE;OTHER;CJU_Z;-;2026-09-01 10:00:00;1;1;1;0;"])
    assert oc.read_plant_month(path, [CONJ]).empty


def test_plant_rows_are_not_filtered_by_subsystem(tmp_path: Path) -> None:
    """The aggregate reader keeps NE only; the per-plant one must keep SE / S / N."""
    se = _plant("se_conj", ons_ids=["CJU_SE"], uf="MG", submarket="SE")
    path = _csv(
        tmp_path,
        [
            "SE;Conj. SE;CJU_SE;-;2026-09-01 10:00:00;70;90;80;10;ENE",
            "S;Conj. SE;CJU_SE;-;2026-09-01 10:30:00;71;90;80;9;CNF",
        ],
    )
    out = oc.read_plant_month(path, [se])
    assert out["plant_id"].tolist() == ["se_conj", "se_conj"]
    assert out["cut_ene_mw"].tolist() == [10, 0]
