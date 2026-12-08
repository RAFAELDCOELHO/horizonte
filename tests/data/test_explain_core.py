"""Forecast explanation: rose, SHAP grouping, sentence rules, payload schema."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data import explain as ex
from data.contracts import FORTALEZA_TZ

TIMES = pd.date_range(
    pd.Timestamp("2026-10-14", tz=FORTALEZA_TZ), periods=24, freq="1h"
)
CAP = 100.0


def test_wind_rose_sectors_frequency_and_wraparound() -> None:
    rose = ex.wind_rose([0, 355, 5, 90, 90, 180, np.nan])
    assert rose["horas_com_dado"] == 6
    freq = {s["setor"]: s["horas"] for s in rose["frequencia"]}
    assert freq["N"] == 3 and freq["L"] == 2 and freq["S"] == 1  # 355 and 5 -> N
    assert rose["predominante"] == {"setor": "N", "nome": "norte", "pct": 50.0}
    assert sum(freq.values()) == 6 and len(rose["frequencia"]) == 16
    assert ex.wind_rose([np.nan]) is None


def test_shap_summary_groups_by_readable_name_and_ranks() -> None:
    feats = ["nwp_wind_speed_100m_x", "doy_sin", "doy_cos", "hour", "enso_oni_lag3m"]
    contrib = np.zeros((24, 5))
    contrib[:, 0] = 10.0  # wind pushes up
    contrib[:, 1] = -2.0
    contrib[:, 2] = -1.0  # season = -3 together
    contrib[:, 3] = np.r_[np.full(12, 4.0), np.full(12, -4.0)]  # sums to ~0 mean
    top = ex.shap_summary(contrib, feats, top=3)
    assert [t["nome"] for t in top] == [
        "Vento previsto a 100 m",
        "Hora do dia",
        "Época do ano",
    ]
    assert top[0] == {
        "nome": "Vento previsto a 100 m",
        "impacto_mw": 10.0,
        "efeito_medio_mw": 10.0,
        "efeito": "aumenta",
    }
    assert top[1]["efeito"] == "neutro" and top[1]["impacto_mw"] == 4.0
    assert top[2]["efeito"] == "reduz" and top[2]["impacto_mw"] == 3.0
    assert ex.feature_label("mystery") == "mystery"


def test_other_nwp_models_read_as_the_same_variable() -> None:
    for tag in ("", "ifs_", "icon_", "aifs_"):
        assert (
            ex.feature_label(f"nwp_{tag}wind_speed_100m_cacimbas")
            == "Vento previsto a 100 m"
        )
        assert (
            ex.feature_label(f"nwp_{tag}shortwave_radiation_next_x")
            == "Radiação solar prevista"
        )


def _falling_wind() -> tuple[np.ndarray, np.ndarray]:
    wind = np.full(24, 9.0)
    wind[13:19] = np.linspace(9, 6, 6)
    wind[19:] = 6.0
    q50 = np.full(24, 40.0)
    q50[13:19] = np.linspace(40, 20, 6)
    q50[19:] = 20.0
    return wind, q50


def test_sentence_names_the_wind_window_only_when_numbers_show_it() -> None:
    wind, q50 = _falling_wind()
    ref = float(q50.sum()) / 0.7  # tomorrow = 30 % below the reference
    text = ex.summary_sentence(q50, wind, "hoje_previsto", ref, 9.0, CAP)
    assert text.startswith(
        "Amanhã deve gerar 30\u00a0% menos que hoje, porque o vento cai à tarde"
    )
    assert "(de 9 para 6 m/s entre 13h e 18h)" in text
    # generation does not follow the wind, and the mean wind is not lower: no cause
    flat_q = np.full(24, float(q50.mean()))
    text = ex.summary_sentence(flat_q, wind, "hoje_previsto", ref, 6.0, CAP)
    assert "porque" not in text and text.startswith(
        "Amanhã deve gerar 30\u00a0% menos que hoje."
    )


def test_sentence_mean_wind_cause_direction_and_small_change() -> None:
    q50 = np.full(24, 50.0)
    wind = np.full(24, 6.0)
    up = ex.summary_sentence(q50, wind, "ontem_realizado", q50.sum() / 1.5, 4.0, CAP)
    assert up == (
        "Amanhã deve gerar 50\u00a0% mais que ontem, porque o vento médio fica "
        "mais forte: 6,0 m/s contra 4,0 m/s."
    )
    # the wind is stronger but the energy fell: the wind is NOT offered as the reason
    down = ex.summary_sentence(q50, wind, "ontem_realizado", q50.sum() / 0.5, 4.0, CAP)
    assert "porque" not in down
    same = ex.summary_sentence(q50, wind, "hoje_previsto", q50.sum() / 1.04, 6.0, CAP)
    assert (
        same == "Amanhã deve gerar cerca de 1.200 MWh, parecido com hoje (+4\u00a0%)."
    )


def test_sentence_without_reference_or_wind() -> None:
    q50 = np.full(24, 10.0)
    assert ex.summary_sentence(q50, None, None, None, None, CAP) == (
        "Amanhã deve gerar cerca de 240 MWh."
    )
    top = [{"nome": "Vento previsto a 100 m"}, {"nome": "Hora do dia"}]
    text = ex.summary_sentence(q50, None, None, None, None, CAP, top)
    assert text.endswith("Pesam mais na previsão: vento previsto a 100 m, hora do dia.")


def _inputs(**over) -> dict:  # noqa: ANN003
    wind, q50 = _falling_wind()
    base = {
        "name": "P",
        "capacity_mw": CAP,
        "target_times": TIMES,
        "q50": q50,
        "wind_ms": wind,
        "wind_dir": np.full(24, 70.0),
        "ref": {
            "kind": "hoje_previsto",
            "date": "2026-10-13",
            "mwh": float(q50.sum()) / 0.7,
            "wind_ms": np.full(24, 9.0),
        },
        "realized_yesterday_mwh": 900.0,
        "contrib_mw": np.ones((24, 2)),
        "features": ["nwp_wind_speed_100m_x", "hour"],
        "recon_max_err_mw": 0.0,
    }
    return {"p": {**base, **over}}


def test_explain_payload_schema_and_numbers() -> None:
    out = ex.explain_payload(
        pd.Timestamp("2026-10-13"), _inputs(), issued_at="t", warnings=["w"]
    )
    assert out["schema"] == "forecast_explain/1" and out["avisos"] == ["w"]
    assert out["issue_date"] == "2026-10-13" and out["retroativo"] is False
    p = out["plants"]["p"]
    assert set(p) == {
        "nome", "capacidade_mw", "data_alvo", "geracao", "vento", "horas", "rosa",
        "comparacao", "variaveis", "reconstrucao_erro_max_mw", "frase",
    }  # fmt: skip
    assert p["data_alvo"] == "2026-10-14" and len(p["horas"]) == 24
    assert p["geracao"]["amanha_mwh"] == round(float(_inputs()["p"]["q50"].sum()), 1)
    assert p["horas"][13] == {
        "hora": 13, "q50_mw": 40.0, "vento_ms": 9.0, "dir_graus": 70, "dir": "ENE",
    }  # fmt: skip
    assert p["vento"]["max_ms"] == 9.0 and p["vento"]["min_ms"] == 6.0
    assert p["rosa"]["predominante"]["setor"] == "ENE"
    cmp = p["comparacao"]
    assert cmp["referencia"] == "hoje_previsto" and cmp["variacao_pct"] == -30.0
    assert cmp["vento_ref_medio_ms"] == 9.0 and cmp["ontem_realizado_mwh"] == 900.0
    assert p["variaveis"][0]["nome"] == "Vento previsto a 100 m"
    assert "30\u00a0%" in p["frase"]


def test_peak_ignores_a_nan_hour_instead_of_reporting_it() -> None:
    """np.argmax returns the NaN's position: the peak was NaN and the JSON invalid."""
    q50 = _inputs()["p"]["q50"].copy()
    q50[3] = np.nan
    inputs = _inputs(q50=q50, ref=None)
    day = pd.Timestamp("2026-10-13")
    out = ex.explain_payload(day, inputs, issued_at="t", warnings=[])
    geracao = out["plants"]["p"]["geracao"]
    assert geracao["pico_mw"] == round(float(np.nanmax(q50)), 1)
    assert geracao["hora_pico"] == int(np.nanargmax(q50))


def test_explain_payload_degrades_without_optional_inputs() -> None:
    out = ex.explain_payload(
        pd.Timestamp("2026-10-13"),
        _inputs(wind_dir=None, ref=None, contrib_mw=None, wind_ms=None),
        issued_at="t",
    )
    p = out["plants"]["p"]
    assert p["rosa"] is None and p["variaveis"] == []
    assert p["vento"]["media_ms"] is None and p["horas"][0]["vento_ms"] is None
    assert (
        p["comparacao"]["referencia"] is None
        and p["comparacao"]["variacao_pct"] is None
    )
    assert p["frase"].startswith("Em ") and " deve gerar cerca de" in p["frase"]


def test_summary_sentence_opens_with_the_given_day_word() -> None:
    q50 = np.full(24, 10.0)
    default = ex.summary_sentence(q50, None, None, None, None, CAP)
    assert default.startswith("Amanhã deve gerar")
    text = ex.summary_sentence(q50, None, None, None, None, CAP, when="Em 16/10")
    assert text.startswith("Em 16/10 deve gerar cerca de")


def test_sentence_and_stored_change_round_from_the_same_value() -> None:
    """-3,48 % reads as 3 % in the sentence and the stored figure keeps 2 decimals."""
    wind, q50 = _falling_wind()
    ref = float(q50.sum()) / (1 - 0.0348)
    out = ex.explain_payload(
        pd.Timestamp("2026-10-13"),
        _inputs(ref={"kind": "hoje_previsto", "date": "2026-10-13", "mwh": ref}),
        issued_at="t",
    )
    p = out["plants"]["p"]
    assert p["comparacao"]["variacao_pct"] == pytest.approx(-3.48, abs=0.005)
    assert p["comparacao"]["variacao_pct"] == round(p["comparacao"]["variacao_pct"], 2)
    assert "(-3\u00a0%)" in p["frase"]
    # a value at x.5 rounds away from zero, as the page does (Python's "%.0f" would not)
    half = ex.summary_sentence(
        np.full(24, 10.0), None, "hoje_previsto", 240.0 / 1.025, None, CAP
    )
    assert "(+3\u00a0%)" in half
