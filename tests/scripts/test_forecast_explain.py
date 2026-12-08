"""scripts/forecast_explain.py end to end on synthetic data (no network)."""

from __future__ import annotations

from pathlib import Path

import forecast_explain as fe
import numpy as np
import pandas as pd
import plants_d1
import pytest

from data.contracts import FORTALEZA_TZ
from data.operational import obs_cutoff
from data.plants import Plant
from data.sources.open_meteo import NWP_VARIABLES, WEEK_VERSIONS, nwp_column
from models.d1 import D1QuantileModel

PLANT = Plant(
    id="eol_y", name="Eol Y", tech="eol", uf="CE", portfolio="atual", owner_now="x",
    submarket="NE", lat=-3.89, lon=-41.03, capacity_mw=86.1, ons_names=["EOL_Y"],
)  # fmt: skip
DAY = pd.Timestamp("2026-01-10")
HOURS = pd.date_range(
    pd.Timestamp("2025-04-01", tz=FORTALEZA_TZ),
    pd.Timestamp("2026-01-09 23:00", tz=FORTALEZA_TZ),
    freq="1h",
)


def _gen() -> pd.Series:
    noise = np.random.default_rng(0).uniform(0.4, 0.6, len(HOURS))
    return pd.Series(PLANT.capacity_mw * noise, index=HOURS)


def _nwp() -> pd.DataFrame:
    valid = pd.date_range(
        HOURS[0], DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=9), freq="1h"
    )
    frame = pd.DataFrame({"timestamp": valid, "location_id": PLANT.id})
    rng = np.random.default_rng(1)
    for variable in NWP_VARIABLES:
        for version in WEEK_VERSIONS:
            frame[nwp_column(variable, version)] = rng.uniform(0, 40, len(valid))
    return frame


def _oni() -> pd.Series:
    months = pd.date_range("2023-01-31", "2026-01-31", freq="ME")
    return pd.Series(np.linspace(-1, 1, len(months)), index=months, name="oni_anom")


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    cache, models, off = tmp_path / "cache", tmp_path / "models", tmp_path / "off"
    for d in (cache, off):
        d.mkdir()
    gen, nwp, oni = _gen(), _nwp(), _oni()
    gen.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        cache / f"{PLANT.id}.parquet", index=False
    )
    frame, feats = plants_d1.plant_frame(PLANT, gen, nwp, oni)
    train = frame[frame["target_time"] <= obs_cutoff(DAY)]
    model = D1QuantileModel(feats, params={"n_estimators": 15}).fit(train)
    model.save(
        plants_d1.model_path(PLANT.id, models),
        meta={"trained_through": str(obs_cutoff(DAY))},
    )
    issue_frame, _ = plants_d1.plant_frame(
        PLANT, gen, nwp, oni, issue_dates=pd.DatetimeIndex([DAY])
    )
    q50 = model.predict(issue_frame)["q0.5"].clip(0, PLANT.capacity_mw)
    official = pd.DataFrame(
        {
            "plant_id": PLANT.id,
            "hour": issue_frame["hour"].to_numpy(),
            "target_time": issue_frame["target_time"].to_numpy(),
            "q50": q50.to_numpy(),
        }
    )
    official.to_parquet(off / "D+1_2026-01-10.parquet")
    monkeypatch.setattr(fe, "live_nwp_for_issue", lambda *a, **k: nwp)
    monkeypatch.setattr(fe, "fetch_oni", lambda **k: oni)
    monkeypatch.setattr(
        fe, "fetch_direction", lambda plant, day, hours: np.full(len(hours), 80.0)
    )
    monkeypatch.setattr(
        fe, "fetch_previous_runs", lambda loc, start, end, versions: nwp
    )
    monkeypatch.setattr(
        fe, "_now", lambda: pd.Timestamp("2026-01-10 14:00", tz=FORTALEZA_TZ)
    )
    return {
        "kw": {"cache_dir": cache, "models_dir": models, "official_dir": off},
        "out": tmp_path / "explain",
        "cache": cache,
        "official": official,
        "off": off,
        "gen": gen,
    }


def test_explain_issue_schema_shap_and_write_once(env: dict) -> None:
    out = env["out"]
    got = fe.run(DAY, [PLANT], out, **env["kw"])
    assert (out / "explain_2026-01-10.json").exists() and (out / "latest.json").exists()
    assert got["retroativo"] is False and got["avisos"] == []
    p = got["plants"][PLANT.id]
    assert p["reconstrucao_erro_max_mw"] == 0.0
    assert len(p["horas"]) == 24 and p["rosa"]["predominante"]["setor"] == "L"
    assert p["geracao"]["amanha_mwh"] == pytest.approx(
        env["official"]["q50"].sum(), abs=0.1
    )
    assert 1 <= len(p["variaveis"]) <= 4
    impacts = [v["impacto_mw"] for v in p["variaveis"]]
    assert impacts == sorted(impacts, reverse=True)
    assert p["comparacao"]["referencia"] == "ontem_realizado"  # no yesterday issue
    assert p["frase"].startswith(
        "Em 11/01 deve gerar"
    )  # the day, not "amanhã": the page words it
    path = out / "explain_2026-01-10.json"
    stamp = path.stat().st_mtime_ns
    assert fe.run(DAY, [PLANT], out, **env["kw"]) == got
    assert path.stat().st_mtime_ns == stamp


def test_explain_ignores_ons_hours_after_the_cutoff(env: dict) -> None:
    first = fe.run(DAY, [PLANT], env["out"], **env["kw"])
    future = pd.date_range(
        pd.Timestamp("2026-01-10", tz=FORTALEZA_TZ), periods=48, freq="1h"
    )
    junk = pd.Series(PLANT.capacity_mw, index=future)
    both = pd.concat([env["gen"], junk])
    both.rename("generation_mw").rename_axis("timestamp").reset_index().to_parquet(
        env["cache"] / f"{PLANT.id}.parquet", index=False
    )
    second = fe.run(DAY, [PLANT], env["out"].parent / "explain2", **env["kw"])
    a, b = first["plants"][PLANT.id], second["plants"][PLANT.id]
    assert {k: v for k, v in a.items()} == {k: v for k, v in b.items()}


def test_explain_compares_with_yesterdays_issue_when_it_exists(env: dict) -> None:
    prev = env["official"].assign(
        q50=env["official"]["q50"] * 1.5,
        target_time=lambda d: d["target_time"] - pd.Timedelta(days=1),
    )
    prev.to_parquet(env["off"] / "D+1_2026-01-09.parquet")
    p = fe.run(DAY, [PLANT], env["out"], **env["kw"])["plants"][PLANT.id]
    cmp = p["comparacao"]
    assert cmp["referencia"] == "hoje_previsto" and cmp["data_ref"] == "2026-01-10"
    assert cmp["variacao_pct"] == pytest.approx(100 * (1 / 1.5 - 1), abs=0.1)
    assert "33\u00a0% menos que hoje" in p["frase"]


def test_explain_degrades_when_network_pieces_fail(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("down")

    monkeypatch.setattr(fe, "fetch_direction", boom)
    monkeypatch.setattr(fe, "fetch_previous_runs", boom)
    got = fe.run(DAY, [PLANT], env["out"], **env["kw"])
    p = got["plants"][PLANT.id]
    assert p["rosa"] is None and p["comparacao"]["vento_ref_medio_ms"] is None
    assert len(got["avisos"]) == 2 and all("indisponível" in w for w in got["avisos"])


def test_explain_skips_shap_when_the_rebuilt_q50_differs(env: dict) -> None:
    off = pd.read_parquet(env["off"] / "D+1_2026-01-10.parquet")
    off.assign(q50=off["q50"] + 3.0).to_parquet(env["off"] / "D+1_2026-01-10.parquet")
    got = fe.run(DAY, [PLANT], env["out"], **env["kw"])
    assert got["plants"][PLANT.id]["variaveis"] == []
    assert "variáveis-chave omitidas" in got["avisos"][0]


def test_explain_refuses_without_the_official_d1(env: dict) -> None:
    (env["off"] / "D+1_2026-01-10.parquet").unlink()
    with pytest.raises(SystemExit, match="D\\+1"):
        fe.run(DAY, [PLANT], env["out"], **env["kw"])
    assert not env["out"].exists()


def _holed_issue(env: dict, monkeypatch: pytest.MonkeyPatch, versions: tuple) -> dict:
    """Open-Meteo hole in the 100 m wind of ``versions`` for 09-14h of D+1; the D+1
    is issued from that same holed NWP (as the live emission is)."""
    nwp = fe.live_nwp_for_issue()
    target = DAY.tz_localize(FORTALEZA_TZ) + pd.Timedelta(days=1)
    gap = pd.date_range(target + pd.Timedelta(hours=9), periods=6, freq="1h")
    rows = nwp["timestamp"].isin(gap)
    for v in versions:
        nwp.loc[rows, nwp_column("wind_speed_100m", v)] = np.nan
    gen, oni = env["gen"], _oni()
    monkeypatch.setattr(fe, "live_nwp_for_issue", lambda *a, **k: nwp)
    frame, _ = plants_d1.plant_frame(
        PLANT, gen, nwp, oni, issue_dates=pd.DatetimeIndex([DAY])
    )
    model = fe._load_model(PLANT, DAY, env["kw"]["models_dir"])
    official = env["official"].assign(
        q50=model.predict(frame)["q0.5"].clip(0, PLANT.capacity_mw).to_numpy()
    )
    official.to_parquet(env["off"] / "D+1_2026-01-10.parquet")
    return {"nwp": nwp, "frame": frame}


def test_explain_wind_follows_the_older_run_the_issue_used(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = _holed_issue(env, monkeypatch, versions=(2,))
    p = fe.run(DAY, [PLANT], env["out"], **env["kw"])["plants"][PLANT.id]
    used = got["frame"][f"nwp_wind_speed_100m_{PLANT.id}"].to_numpy() / 3.6
    got_ms = np.array([h["vento_ms"] or np.nan for h in p["horas"]])
    assert got_ms == pytest.approx(used, abs=0.06)
    assert all(h["vento_ms"] is not None for h in p["horas"])
    old = [h["hora"] for h in p["horas"] if h.get("vento_rodada_antiga")]
    assert old == [9, 10, 11, 12, 13, 14]


def test_explain_wind_stays_null_when_every_run_has_the_hole(
    env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _holed_issue(env, monkeypatch, versions=(1, 2, 3))
    p = fe.run(DAY, [PLANT], env["out"], **env["kw"])["plants"][PLANT.id]
    gap = {h["hora"]: h for h in p["horas"] if 9 <= h["hora"] <= 14}
    assert all(h["vento_ms"] is None for h in gap.values())
    assert not any(h.get("vento_rodada_antiga") for h in p["horas"])
