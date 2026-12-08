"""ons_compare_ne: mapping rule, hourly alignment, the NE sum and the metrics."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import ons_compare_ne as ex  # noqa: E402

D = date(2026, 1, 1)


def _xp(rows: dict[str, np.ndarray]) -> pd.DataFrame:
    """PDP rows: code -> 48 programmed values (previsao = programado + 1)."""
    return pd.concat(
        pd.DataFrame(
            {"cod": c, "patamar": np.arange(1, 49), "prev": v + 1.0, "prog": v}
        )
        for c, v in rows.items()
    )


def _dia(rows: dict[str, tuple[str, str, np.ndarray]]) -> pd.DataFrame:
    """Entities: code -> (subsystem, tech, 48 values)."""
    return pd.concat(
        pd.DataFrame(
            {
                "cod": c,
                "nom": c,
                "tip": t,
                "sub": s,
                "patamar": np.arange(1, 49),
                "prog": v,
            }
        )
        for c, (s, t, v) in rows.items()
    )


def test_mapping_fingerprint_tail_tiebreak_fallback_and_unmapped() -> None:
    a, b = np.arange(48.0) + 10, np.arange(48.0) + 100
    xp = _xp(
        {
            "I1AAAA": a,  # unique fingerprint -> NE wind
            "I2TWIN": b,  # two entities share the vector; tail TWIN breaks the tie
            "I3ZERO": np.zeros(48),  # inactive on the day: tail fallback
            "I4NONE": np.zeros(48),  # inactive and no entity with that tail
            "I5AMBI": b + 0,  # tie with no tail match, same sub/tech: kept, no entity
        }
    )
    dia = _dia(
        {
            "CEAAAA": ("NE", "eol", a),
            "RNTWIN": ("NE", "eol", b),
            "RNOTHR": ("NE", "eol", b),
            "PEZERO": ("NE", "sol", np.zeros(48)),
        }
    )
    m = ex.build_mapping({D: xp}, {D: dia}).set_index("pdp")
    assert (m.at["I1AAAA", "exib"], m.at["I1AAAA", "method"]) == (
        "CEAAAA",
        "fingerprint",
    )
    assert m.at["I2TWIN", "exib"] == "RNTWIN"
    assert (m.at["I3ZERO", "tip"], m.at["I3ZERO", "method"]) == ("sol", "tail")
    assert m.at["I4NONE", "method"] == "unmapped" and pd.isna(m.at["I4NONE", "sub"])
    assert m.at["I5AMBI", "method"] == "fingerprint_ambiguous"
    assert (m.at["I5AMBI", "sub"], m.at["I5AMBI", "tip"]) == ("NE", "eol")


def test_mapping_tail_is_ignored_when_two_entities_share_it() -> None:
    xp = _xp({"I1SAME": np.zeros(48)})
    dia = _dia(
        {
            "CESAME": ("NE", "eol", np.zeros(48)),
            "RNSAME": ("NE", "sol", np.zeros(48)),
        }
    )
    assert ex.build_mapping({D: xp}, {D: dia}).at[0, "method"] == "unmapped"


def test_read_diaria_keeps_wind_and_solar_and_drops_distributed_solar(tmp_path) -> None:
    f = tmp_path / "d.csv"
    f.write_text(
        "din_programacaodia;num_patamar;cod_exibicaousina;nom_usina;tip_geracao;"
        "nom_modalidadeoperacao;id_subsistema;nom_subsistema;id_estado;nom_estado;"
        "val_geracaoprogramada\n"
        "2026-01-01;1;CEUCZ;EOL X;EÓLICA;TIPO I;NE;N;CE;C;11.00\n"
        "2026-01-01;1;GDF5246;MMGD Fotovoltaiva Totalizada;SOLAR;T;NE;N;CE;C;99.00\n"
        "2026-01-01;1;HYD;UHE;HIDRÁULICA;TIPO I;NE;N;CE;C;5.00\n"
    )
    out = ex.read_diaria(f)
    assert out["cod"].tolist() == ["CEUCZ"] and out["tip"].tolist() == ["eol"]


def test_hourly_alignment_and_incomplete_hours_dropped() -> None:
    half = pd.DataFrame(
        {
            "day": "2026-01-01",
            "patamar": [1, 2, 3, 5, 6],  # hour 1 has only patamar 3
            "v": [10.0, 20.0, 99.0, 1.0, 3.0],
        }
    )
    h = ex.to_hourly(half, ["v"])
    assert h.index.tolist() == [
        pd.Timestamp("2026-01-01 00:00", tz=ex.FORTALEZA_TZ),
        pd.Timestamp("2026-01-01 02:00", tz=ex.FORTALEZA_TZ),
    ]
    assert h["v"].tolist() == [15.0, 2.0]


def test_ne_series_sums_only_mapped_ne_points_of_the_tech() -> None:
    xp = _xp({"P1": np.full(48, 10.0), "P2": np.full(48, 5.0), "P3": np.full(48, 7.0)})
    mp = pd.DataFrame(
        {
            "pdp": ["P1", "P2", "P3"],
            "sub": ["NE", "NE", "SE"],
            "tip": ["eol", "sol", "eol"],
            "method": ["fingerprint"] * 3,
        }
    )
    s = ex.ne_series({D: xp}, mp, "eol")
    assert len(s) == 24 and (s["prog"] == 10.0).all() and (s["prev"] == 11.0).all()


def test_capacity_and_energy_coverage() -> None:
    mp = pd.DataFrame(
        {
            "pdp": ["P1", "P2"],
            "exib": ["CEAAAA", "BAXXXX"],
            "sub": ["NE", "NE"],
            "tip": ["eol", "eol"],
            "method": ["fingerprint", "fingerprint"],
        }
    )
    cap = pd.DataFrame(
        {
            "id_ons": ["CEAAAA", "CJU_BAXXXX", "CJU_OTHER"],
            "tip": ["eol"] * 3,
            "cap": [100.0, 50.0, 50.0],
        }
    )
    c = ex.capacity_coverage(mp, cap)["eol"]
    assert (c["mw_ne"], c["mw_cobertos"], c["cobertura"]) == (200.0, 150.0, 0.75)
    xp = _xp({"P1": np.full(48, 10.0), "P2": np.full(48, 10.0)})
    dia = _dia(
        {
            "CEAAAA": ("NE", "eol", np.full(48, 10.0)),
            "Z": ("NE", "eol", np.full(48, 20.0)),
        }
    )
    assert ex.energy_coverage(mp, xp, dia) == {"eol": 0.6667}


def _hourly(days: int, seed: int = 0, ref_noise: float = 50.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=24 * days, freq="h", tz=ex.FORTALEZA_TZ)
    y = 1000 + 300 * np.sin(np.arange(len(idx)) / 5)
    return pd.DataFrame(
        {
            "y": y,
            "ours": y + rng.normal(0, 10, len(idx)),
            "prev": y + rng.normal(0, ref_noise, len(idx)),
        },
        index=idx,
    )


def test_compare_reads_a_clear_win_a_clear_loss_and_a_tie() -> None:
    win = ex.compare(_hourly(60), "prev")
    assert win["leitura"] == "ganhamos" and win["skill_rmse"]["ic95"][0] > 0
    assert win["skill_mae"]["ic95"][0] > 0 and win["dm_hln_p"] < 0.05
    loss = ex.compare(_hourly(60, ref_noise=2.0), "prev")
    assert loss["leitura"] == "perdemos" and loss["skill_rmse"]["ic95"][1] < 0
    tie = ex.compare(_hourly(60, ref_noise=10.0), "prev")
    assert tie["leitura"] == "empate"
    assert win["n_dias"] == 60 and win["n_horas"] == 1440


def test_compare_gives_no_interval_below_30_days_and_survives_empty() -> None:
    short = ex.compare(_hourly(10), "prev")
    assert short["skill_rmse"]["ic95"] is None and short["dm_hln_p"] is None
    assert ex.compare(_hourly(10).iloc[:0], "prev") == {
        "n_dias": 0,
        "leitura": "sem dados",
    }


def test_complete_days_drops_partial_days() -> None:
    df = _hourly(3)
    df = df.drop(df.index[30])  # day 2 loses an hour
    out = ex.complete_days(df, ["y", "ours", "prev"])
    assert out.index.strftime("%Y-%m-%d").nunique() == 2 and len(out) == 48
