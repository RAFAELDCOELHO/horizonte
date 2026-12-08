"""Wind / ramp alerts: detection, scores, verdict gate, payload schema."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data import wind_events as we
from data.contracts import FORTALEZA_TZ
from data.sources.open_meteo import WEEK_VERSIONS, nwp_column

DAY = pd.Timestamp("2026-10-13")


def _hours(day: str, lead: int = 1) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=FORTALEZA_TZ) + pd.Timedelta(days=lead)
    return pd.date_range(start, periods=24, freq="1h")


# --- ramp_events ---------------------------------------------------------------


def test_ramp_events_down_and_up_with_merge() -> None:
    q = np.zeros(24)
    q[:8] = 50
    q[8:12] = [50, 30, 10, 0]  # -50 in 3 h, one merged event
    q[18:21] = [0, 25, 40]  # +40 in 2 h
    q[21:] = 40
    events = we.ramp_events(q, thr_mw=30)
    down = [e for e in events if e["tipo"] == "rampa_descida"]
    up = [e for e in events if e["tipo"] == "rampa_subida"]
    # hours 7 and 8 both start a drop; touching windows merge into one event
    assert len(down) == 1 and (down[0]["i0"], down[0]["i1"]) == (7, 11)
    assert down[0]["mw"] == 50.0
    assert up[0]["mw"] == 40.0 and (up[0]["i0"], up[0]["i1"]) == (17, 20)


def test_ramp_events_window_is_limited_to_three_hours() -> None:
    slow = np.linspace(80, 0, 24)  # -80 over 23 h: at most ~10 MW per 3 h
    assert we.ramp_events(slow, thr_mw=30) == []
    fast = np.array([60.0] * 5 + [0.0] * 19)
    assert [e["tipo"] for e in we.ramp_events(fast, 30)] == ["rampa_descida"]


def test_ramp_events_nan_day_or_bad_threshold() -> None:
    q = np.full(24, 10.0)
    q[3] = np.nan
    assert we.ramp_events(q, 5) == []
    with pytest.raises(ValueError):
        we.ramp_events(np.zeros(24), 0)


# --- wind_events ---------------------------------------------------------------


def test_wind_events_groups_runs_and_classifies_by_peak() -> None:
    w = pd.Series(8.0, index=_hours("2026-10-13"))
    w.iloc[5:8] = [21, 26, 22]  # one run, peak above cut-out
    w.iloc[14:16] = [20, 20]  # a second one: strong only
    w.iloc[10] = np.nan
    got = we.wind_events(w, strong=20, cutout=25)
    assert [(e["tipo"], e["ms"]) for e in got] == [
        ("risco_desligamento", 26.0),
        ("vento_forte", 20.0),
    ]
    assert got[0]["inicio"] == w.index[5] and got[0]["fim"] == w.index[7]
    assert we.wind_events(w, strong=30, cutout=40) == []


def test_load_limits_defaults_overrides_and_validation(
    tmp_path,
) -> None:  # noqa: ANN001
    cfg = tmp_path / "w.toml"
    cfg.write_text(
        "[default]\nvento_forte_ms=20.0\ndesligamento_ms=25.0\nrampa_pct=0.6\n"
        "[plant.a]\ndesligamento_ms=22.0\n"
    )
    assert we.load_limits("b", cfg)["desligamento_ms"] == 25.0
    assert we.load_limits("a", cfg)["desligamento_ms"] == 22.0
    cfg.write_text(
        "[default]\nvento_forte_ms=30.0\ndesligamento_ms=25.0\nrampa_pct=0.6\n"
    )
    with pytest.raises(ValueError):
        we.load_limits("a", cfg)
    assert we.load_limits("cacimbas") == {  # the committed config
        "vento_forte_ms": 20.0,
        "desligamento_ms": 25.0,
        "rampa_pct": 0.6,
    }


def test_wind_for_lead_uses_the_version_rule_and_converts_units() -> None:
    day = DAY
    hours = pd.date_range(
        pd.Timestamp("2026-10-12", tz=FORTALEZA_TZ), periods=24 * 9, freq="1h"
    )
    frame = pd.DataFrame({"timestamp": hours, "location_id": "p"})
    for v in WEEK_VERSIONS:
        frame[nwp_column("wind_speed_100m", v)] = 36.0 * v  # 10 m/s * version
    issue = pd.Timestamp("2026-10-13 13:00", tz=FORTALEZA_TZ)
    w = we.wind_for_lead(frame, "p", day, 2, issue)
    assert len(w) == 24 and w.index[0] == pd.Timestamp("2026-10-15", tz=FORTALEZA_TZ)
    # lead 2: version 2 for 00-08 BRT, version 3 for 09-23 BRT
    assert w.iloc[:9].tolist() == [20.0] * 9 and w.iloc[9:].tolist() == [30.0] * 15


# --- scores / verdict ----------------------------------------------------------


def test_scores_and_contingency() -> None:
    obs = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    fc = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0], bool)
    t = we.contingency(obs, fc)
    assert t == {"h": 2, "m": 1, "f": 1, "c": 6}
    s = we.scores(t)
    assert s["pod"] == pytest.approx(2 / 3) and s["far"] == pytest.approx(1 / 3)
    assert s["csi"] == pytest.approx(0.5)
    assert s["pss"] == pytest.approx(2 / 3 - 1 / 7)
    assert we.scores({"h": 0, "m": 0, "f": 0, "c": 5})["pod"] is None


def _series(n: int, p: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random(n) < p


def test_score_lead_skilled_forecast_is_actionable_and_noise_is_not() -> None:
    n = 400
    obs = _series(n, 0.3, 1)
    flip = _series(n, 0.1, 2)
    skilled = obs ^ flip  # 90 % right
    noise = _series(n, 0.3, 3)
    refs = {"persistencia": _series(n, 0.3, 4), "sempre": np.ones(n, bool)}
    good = we.score_lead(obs, skilled, refs)
    assert good["veredito"] == "acionavel" and good["pss_ic95"][0] > 0
    bad = we.score_lead(obs, noise, refs)
    assert bad["veredito"] == "informativo"


def test_verdict_needs_enough_event_days_and_both_intervals() -> None:
    assert we.verdict(5, [0.2, 0.4], [0.1, 0.2], "x")[0] == "informativo"
    assert we.verdict(50, [-0.1, 0.4], [0.1, 0.2], "x")[0] == "informativo"
    assert we.verdict(50, [0.1, 0.4], [-0.1, 0.2], "x")[0] == "informativo"
    assert we.verdict(50, [0.1, 0.4], [0.05, 0.2], "x")[0] == "acionavel"
    assert we.verdict(50, None, None, "x")[0] == "informativo"


def test_plain_reading_for_the_reader_keeps_the_jargon_in_the_detail() -> None:
    row = {
        "pod": 0.36, "far": 0.66, "n_dias_evento": 50, "veredito": "informativo",
        "pss": 0.2, "pss_ic95": [0.1, 0.4], "csi_menos_ref_ic95": [-0.1, 0.2],
        "melhor_referencia": "climatologia",
    }  # fmt: skip
    assert we.plain_reading(row, "rampa_descida") == (
        "O aviso acertou 36\u00a0% das quedas reais e 66\u00a0% dos avisos não se "
        "confirmaram; é melhor que o acaso, mas não melhor que seguir o padrão "
        "histórico do mês."
    )
    chance = {**row, "pss_ic95": [-0.1, 0.4]}
    assert we.plain_reading(chance, "rampa_subida").endswith(
        "; não é melhor que o acaso."
    )
    assert "altas reais" in we.plain_reading(chance, "rampa_subida")
    few = {**row, "n_dias_evento": 5}
    assert "só 5 dias com quedas reais no teste" in we.plain_reading(
        few, "rampa_descida"
    )
    ok = {**row, "csi_menos_ref_ic95": [0.05, 0.2], "veredito": "acionavel"}
    assert we.plain_reading(ok, "rampa_descida").endswith(
        "é melhor que o acaso e que seguir o padrão histórico do mês."
    )
    detail = we.technical_detail(row)
    assert "PSS" in detail and "intervalo de 95\u00a0%" in detail
    for text in (we.plain_reading(row), we.plain_reading(ok), we.plain_reading(few)):
        assert "PSS" not in text and "IC" not in text and "CSI" not in text


def test_score_lead_row_carries_plain_text_and_detail() -> None:
    n = 400
    obs = _series(n, 0.3, 1)
    refs = {"persistencia": _series(n, 0.3, 4), "sempre": np.ones(n, bool)}
    row = we.score_lead(obs, obs ^ _series(n, 0.1, 2), refs, "rampa_descida")
    assert (
        row["texto"].startswith("O aviso acertou ") and "quedas reais" in row["texto"]
    )
    assert "PSS" in row["detalhe"] and "PSS" not in row["texto"]
    assert "IC95" not in row["motivo"]


# --- payload -------------------------------------------------------------------

BACKTEST = {
    "criterio": "c",
    "calibracao": {"razao_alerta": 0.5},
    "plants": {
        "p": {
            "rampa_descida": {
                "leads": {
                    "1": {
                        "veredito": "acionavel",
                        "pod": 0.6,
                        "far": 0.3,
                        "motivo": "",
                    },
                    "2": {"veredito": "informativo", "motivo": "não supera o acaso"},
                }
            },
            "vento_forte": {"veredito": "informativo", "max_ms_historico": 14.9},
        }
    },
}


def _plant(q50_by_lead: dict[int, np.ndarray], wind: dict[int, np.ndarray] | None):
    q = pd.concat(
        [
            pd.DataFrame(
                {"lead_days": k, "target_time": _hours("2026-10-13", k), "q50": v}
            )
            for k, v in q50_by_lead.items()
        ]
    )
    w = None
    if wind is not None:
        w = pd.concat(
            [
                pd.DataFrame(
                    {
                        "lead_days": k,
                        "target_time": _hours("2026-10-13", k),
                        "wind_ms": v,
                    }
                )
                for k, v in wind.items()
            ]
        )
    return {
        "name": "P",
        "capacity_mw": 100.0,
        "limits": {"vento_forte_ms": 20.0, "desligamento_ms": 25.0, "rampa_pct": 0.6},
        "q50": q,
        "wind": w,
    }


def test_events_payload_schema_notes_and_incomplete_days() -> None:
    drop = np.full(24, 70.0)
    drop[10:13] = [70, 30, 0]  # -70 MW; alert threshold 0.5 * 0.6 * 100 = 30
    flat = np.full(24, 50.0)
    wind = np.full(24, 8.0)
    wind[4:6] = [21, 21]
    payload = we.events_payload(
        DAY,
        {"p": _plant({1: drop, 2: drop, 3: flat}, {1: wind, 2: np.full(24, 8.0)})},
        BACKTEST,
        issued_at="2026-10-13T16:00:00+00:00",
    )
    assert (
        payload["schema"] == "wind_events/1" and payload["issue_date"] == "2026-10-13"
    )
    p = payload["plants"]["p"]
    assert p["leads_com_previsao"] == [1, 2, 3]
    assert p["limiares"]["rampa_alerta_mw"] == 30.0
    kinds = [(e["tipo"], e["lead_days"], e["confianca"]) for e in p["eventos"]]
    assert ("rampa_descida", 1, "acionavel") in kinds
    assert ("rampa_descida", 2, "informativo") in kinds
    assert ("vento_forte", 1, "informativo") in kinds
    assert all(e["lead_days"] != 3 for e in p["eventos"])  # flat day: nothing
    first = next(e for e in p["eventos"] if e["tipo"] == "rampa_descida")
    assert set(first) == {
        "tipo", "inicio", "fim", "lead_days", "data_alvo", "magnitude", "unidade",
        "confianca", "nota",
    }  # fmt: skip
    assert first["inicio"].endswith("-03:00") and "60\u00a0%" in first["nota"]
    assert first["nota"].startswith("No teste com dados passados, o aviso acertou")
    lead1 = p["backtest"]["rampa_descida"]["leads"]["1"]
    assert "texto" in lead1 and "detalhe" in lead1  # filled in for older backtest files
    wind_note = next(e for e in p["eventos"] if e["tipo"] == "vento_forte")["nota"]
    assert "nunca foi atingido" in wind_note and "14,9" in wind_note
    # a day with a hole is never alerted on
    holey = _plant({1: drop}, None)
    holey["q50"] = holey["q50"].iloc[:-1]
    out = we.events_payload(DAY, {"p": holey}, BACKTEST, issued_at="x")
    assert out["plants"]["p"]["eventos"] == []


def test_events_payload_is_pure_and_deterministic() -> None:
    drop = np.full(24, 70.0)
    drop[10:13] = [70, 30, 0]
    args = (DAY, {"p": _plant({1: drop}, None)}, BACKTEST)
    a = we.events_payload(*args, issued_at="t")
    b = we.events_payload(*args, issued_at="t")
    assert a == b
