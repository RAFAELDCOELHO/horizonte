"""Agenda de paradas: validacao do TOML, MW por hora, desconto e payload."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.contracts import FORTALEZA_TZ
from data.outages import (
    OutageError,
    apply_outages,
    fill_outage_defaults,
    load_outages,
    outage_mw,
    outages_payload,
    parse_outages,
)
from data.plants import Plant, load_plants


def _plant(pid: str, mw: float) -> Plant:
    return Plant(
        id=pid, name=pid, tech="eol", uf="CE", portfolio="atual", owner_now="x",
        submarket="NE", lat=-3.9, lon=-41.0, capacity_mw=mw, ons_names=[pid.upper()],
    )  # fmt: skip


A, B = _plant("usina_a", 100.0), _plant("usina_b", 20.0)
PLANTS = [A, B]


def _entry(**kw: object) -> dict:
    base = {
        "usina": "usina_a",
        "inicio": "2026-10-20 07:00",
        "fim": "2026-10-20 17:00",
        "mw": 30.0,
        "tipo": "programada",
    }
    return {**base, **kw}


def _msg(*entries: dict) -> str:
    with pytest.raises(OutageError) as err:
        parse_outages({"parada": list(entries)}, PLANTS)
    return str(err.value)


def _hours(start: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start, tz=FORTALEZA_TZ), periods=n, freq="1h")


def test_repo_config_is_valid_and_empty() -> None:
    assert load_outages(load_plants()) == []


def test_missing_file_means_no_outages(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        assert load_outages(PLANTS, tmp_path / "nope.toml") == []
    assert "nope.toml" in caplog.text  # a missing schedule is not silent


def test_default_config_path_does_not_depend_on_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from data.outages import OUTAGES_CONFIG

    plants = load_plants()
    monkeypatch.chdir(tmp_path)
    assert OUTAGES_CONFIG.is_absolute() and OUTAGES_CONFIG.exists()
    assert load_outages(plants) == []


def test_toml_roundtrip_with_machines_and_unquoted_datetimes(tmp_path: Path) -> None:
    path = tmp_path / "o.toml"
    path.write_text(
        '[[parada]]\nusina = "usina_a"\ninicio = 2026-10-20 07:00:00\n'
        "fim = 2026-10-20 17:00:00\nmaquinas = 3\nmw_por_maquina = 4.2\n"
        'tipo = "forcada"\nnota = "OS 1"\n'
    )
    (o,) = load_outages(PLANTS, path)
    assert o.mw_unavailable == pytest.approx(12.6) and o.tipo == "forçada"
    assert o.start == pd.Timestamp("2026-10-20 07:00", tz=FORTALEZA_TZ)


def test_invalid_toml_is_explained(tmp_path: Path) -> None:
    path = tmp_path / "o.toml"
    path.write_text("[[parada]\n")
    with pytest.raises(OutageError, match="nao e um TOML valido"):
        load_outages(PLANTS, path)


@pytest.mark.parametrize(
    ("entry", "fragment"),
    [
        (_entry(usina="zzz"), "usina 'zzz' nao existe"),
        (_entry(mw=130.0), "passam da capacidade"),
        (_entry(fim="2026-10-20 06:00"), "'fim' tem de ser depois"),
        (_entry(maquinas=2, mw_por_maquina=5.0), "nao os dois"),
        (_entry(mw=None), "informe 'mw'"),
        (_entry(mw=-1.0), "greater than 0"),
        (_entry(tipo="talvez"), "tipo"),
        (_entry(foo=1), "campo desconhecido"),
        (_entry(inicio="2026-10-20 07:00:00-03:00"), "sem fuso"),
    ],
)
def test_each_invalid_entry_gets_a_clear_message(entry: dict, fragment: str) -> None:
    entry = {k: v for k, v in entry.items() if v is not None}
    assert fragment in _msg(entry)


def test_machines_total_above_capacity_is_refused() -> None:
    entry = _entry(mw=None, maquinas=30, mw_por_maquina=4.0)
    assert "passam da capacidade" in _msg({k: v for k, v in entry.items() if v})


def test_overlap_is_valid_only_if_the_sum_fits() -> None:
    ok = parse_outages(
        {"parada": [_entry(mw=40), _entry(mw=50, inicio="2026-10-20 10:00")]}, PLANTS
    )
    assert len(ok) == 2
    msg = _msg(_entry(mw=60), _entry(mw=50, inicio="2026-10-20 10:00"))
    assert "se sobrepoem" in msg and "110 MW" in msg
    assert "sao iguais" in _msg(_entry(), _entry())


def test_back_to_back_and_other_plants_do_not_conflict() -> None:
    parse_outages(
        {
            "parada": [
                _entry(mw=100, fim="2026-10-20 12:00"),
                _entry(mw=100, inicio="2026-10-20 12:00", fim="2026-10-20 18:00"),
                _entry(usina="usina_b", mw=20),
            ]
        },
        PLANTS,
    )


def test_all_errors_are_reported_together() -> None:
    msg = _msg(_entry(usina="zzz"), _entry(foo=1))
    assert "#1" in msg and "#2" in msg


def test_outage_mw_is_time_weighted_inside_the_hour() -> None:
    (o,) = parse_outages(
        {"parada": [_entry(mw=40, inicio="2026-10-20 07:30", fim="2026-10-20 09:15")]},
        PLANTS,
    )
    mw = outage_mw([o], "usina_a", _hours("2026-10-20 06:00", 5))
    np.testing.assert_allclose(mw, [0, 20, 40, 10, 0])
    assert not outage_mw([o], "usina_b", _hours("2026-10-20 06:00", 5)).any()


def _forecast(start: str = "2026-10-20 00:00") -> pd.DataFrame:
    t = _hours(start, 24)
    return pd.DataFrame({"target_time": t, "q10": 20.0, "q50": 50.0, "q90": 90.0})


def test_discount_hits_only_the_stopped_hours() -> None:
    (o,) = parse_outages({"parada": [_entry(mw=30)]}, PLANTS)  # 07-17 h, 30 of 100
    frame = _forecast()
    got = apply_outages(frame, [o], A)
    stopped = (got["target_time"].dt.hour >= 7) & (got["target_time"].dt.hour < 17)
    assert (got.loc[stopped, "outage_mw"] == 30).all()
    assert (got.loc[~stopped, "outage_mw"] == 0).all()
    np.testing.assert_allclose(got.loc[stopped, "q50"], 35.0)  # 50 x 0.7
    np.testing.assert_allclose(got.loc[stopped, "q10"], 14.0)
    np.testing.assert_allclose(got.loc[stopped, "q90"], 63.0)
    for col in ("q10", "q50", "q90"):  # untouched outside the stop
        np.testing.assert_array_equal(got.loc[~stopped, col], frame.loc[~stopped, col])
    assert (got.loc[stopped, "available_mw"] == 70).all()
    assert (got["raw_q50"] == 50.0).all()


def test_q90_is_capped_by_the_available_capacity() -> None:
    (o,) = parse_outages({"parada": [_entry(mw=90)]}, PLANTS)  # only 10 MW left
    frame = _forecast().assign(q50=95.0, q90=100.0)
    got = apply_outages(frame, [o], A)
    stopped = got["outage_mw"] > 0
    assert (got.loc[stopped, "q90"] <= 10.0 + 1e-9).all()
    assert (got.loc[stopped, "q50"] <= got.loc[stopped, "available_mw"]).all()


def test_no_outage_means_the_very_same_frame() -> None:
    frame = _forecast()
    assert apply_outages(frame, [], A) is frame
    (o,) = parse_outages({"parada": [_entry(usina="usina_b", mw=5)]}, PLANTS)
    assert apply_outages(frame, [o], A) is frame  # another plant's stop
    far = _forecast("2026-11-20 00:00")
    assert apply_outages(far, [o], B) is far  # outside the dates


def test_applying_twice_is_idempotent() -> None:
    (o,) = parse_outages({"parada": [_entry(mw=30)]}, PLANTS)
    once = apply_outages(_forecast(), [o], A)
    pd.testing.assert_frame_equal(apply_outages(once, [o], A), once)


def test_changed_schedule_applies_only_the_increment() -> None:
    (small,) = parse_outages({"parada": [_entry(mw=20)]}, PLANTS)
    (big,) = parse_outages({"parada": [_entry(mw=40)]}, PLANTS)
    two_step = apply_outages(apply_outages(_forecast(), [small], A), [big], A)
    direct = apply_outages(_forecast(), [big], A)
    pd.testing.assert_frame_equal(two_step, direct)


def test_full_capacity_stop_then_schedule_change_never_yields_nan() -> None:
    (full,) = parse_outages({"parada": [_entry(mw=100)]}, PLANTS)  # 07-17 h, all 100
    first = apply_outages(_forecast(), [full], A)
    both = parse_outages(
        {
            "parada": [
                _entry(mw=100),
                _entry(mw=10, inicio="2026-10-20 20:00", fim="2026-10-20 22:00"),
            ]
        },
        PLANTS,
    )
    got = apply_outages(first, both, A)  # hours 7-16: prior == capacity -> 0/0
    assert not got[["q10", "q50", "q90"]].isna().any().any()
    stopped = (got["target_time"].dt.hour >= 7) & (got["target_time"].dt.hour < 17)
    assert (got.loc[stopped, ["q10", "q50", "q90"]] == 0).all().all()


def test_nan_prior_discount_is_neutral_not_a_zeroed_forecast() -> None:
    """A frame whose ``outage_mw`` is NaN (unknown prior) must not zero the output."""
    (o,) = parse_outages({"parada": [_entry(mw=30)]}, PLANTS)
    frame = _forecast().assign(outage_mw=np.nan, available_mw=np.nan)
    got = apply_outages(frame, [o], A)
    stopped = (got["target_time"].dt.hour >= 7) & (got["target_time"].dt.hour < 17)
    assert not got[["q10", "q50", "q90"]].isna().any().any()
    np.testing.assert_allclose(got["q50"], frame["q50"])  # factor 1.0: no rescale
    assert (got.loc[stopped, "outage_mw"] == 30).all()


def test_payload_mwh_lost_is_null_when_the_forecast_is_nan() -> None:
    outs = parse_outages({"parada": [_entry(mw=30)]}, PLANTS)
    forecast = _forecast().assign(plant_id="usina_a", q50=np.nan)
    now = pd.Timestamp("2026-10-20 09:00", tz=FORTALEZA_TZ)
    payload = outages_payload(outs, PLANTS, forecast, now)
    item = payload["plants"]["usina_a"]["outages"][0]
    assert item["mwh_lost_forecast"] is None
    json.dumps(payload, allow_nan=False)  # strict JSON: no NaN anywhere


def test_fill_defaults_for_plants_without_stops() -> None:
    (o,) = parse_outages({"parada": [_entry(mw=30)]}, PLANTS)
    a = apply_outages(_forecast().assign(capacity_mw=100.0), [o], A)
    b = _forecast().assign(capacity_mw=20.0)
    both = fill_outage_defaults(pd.concat([a, b], ignore_index=True))
    rows_b = both[both["capacity_mw"] == 20.0]
    assert (rows_b["outage_mw"] == 0).all() and (rows_b["available_mw"] == 20.0).all()
    assert (rows_b["raw_q50"] == rows_b["q50"]).all()


def test_payload_lists_active_and_future_with_mwh_lost() -> None:
    entries = [
        _entry(mw=30, inicio="2026-10-20 07:00", fim="2026-10-20 17:00"),
        _entry(
            mw=10, inicio="2026-10-25 07:00", fim="2026-10-25 17:00", tipo="forcada"
        ),
        _entry(inicio="2026-10-01 07:00", fim="2026-10-01 17:00"),  # past
    ]
    outs = parse_outages({"parada": entries}, PLANTS)
    forecast = _forecast().assign(plant_id="usina_a")
    now = pd.Timestamp("2026-10-20 09:00", tz=FORTALEZA_TZ)
    payload = outages_payload(outs, PLANTS, forecast, now)
    items = payload["plants"]["usina_a"]["outages"]
    assert [i["state"] for i in items] == ["ativa", "futura"]  # past one dropped
    assert (payload["n_active"], payload["n_upcoming"]) == (1, 1)
    # 10 stopped hours x 50 MW x 30/100 = 150 MWh = q50(free) - q50(discounted)
    assert items[0]["mwh_lost_forecast"] == pytest.approx(150.0)
    assert items[0]["forecast_hours_covered"] == 10
    assert items[1]["mwh_lost_forecast"] is None  # no forecast that far
    assert "usina_b" not in payload["plants"]
    discounted = apply_outages(forecast.drop(columns="plant_id"), outs, A)
    assert (discounted["raw_q50"] - discounted["q50"]).sum() == pytest.approx(150.0)
