#!/usr/bin/env python
"""Por que essa previsão: explicação do D+1 emitido, por usina.

    PYTHONPATH=src:scripts python scripts/forecast_explain.py [--date D --out DIR]

Roda no dia D depois do D+1 por usina (``forecast_plants.py``). Lê o D+1 emitido,
refaz a linha de entrada do modelo (ONS até D-1 23:00 + o GFS que ele viu) e confere
que o q50 refeito é o emitido; só então calcula a contribuição de cada variável
(SHAP nativo do LightGBM, em MW, média do dia). Escreve
``data/forecasts/plants/explain/explain_<D>.json`` uma vez (nunca reescreve) e
atualiza ``latest.json``. Falha de rede na direção do vento ou no vento de hoje não
bloqueia: o campo fica vazio e o payload diz em ``avisos``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from forecast_plants import (
    FORECAST_DIR,
    _bias_correct_issue,
    _bias_history,
    _load_members,
    _load_model,
    _member_histories,
    _mix_members,
    forecast_path,
)
from operational_d1 import ONI_CACHE
from plants_d1 import PLANT_MODELS_DIR, live_extra_nwp, plant_frame
from wind_events import update_latest, write_once

from data.contracts import FORTALEZA_TZ
from data.explain import explain_payload
from data.operational import issue_time, obs_cutoff
from data.plants import PLANT_CACHE_DIR, Plant, load_plant_series, load_plants
from data.sources.enso import fetch_oni
from data.sources.open_meteo import (
    NWP_AVAILABILITY_DELAY,
    NWP_MODEL,
    SINGLE_RUNS_URL,
    _get_json,
    fetch_previous_runs,
    live_nwp_for_issue,
)
from data.wind_events import KMH_TO_MS, wind_for_lead
from models import d1_ensemble as de
from models.d1 import D1QuantileModel, _design

logger = logging.getLogger("forecast_explain")

OUT_DIR = FORECAST_DIR / "explain"
RECON_TOL_MW = 0.05  # q50 refeito x emitido; acima disso não explicamos


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=FORTALEZA_TZ)


def fetch_direction(
    plant: Plant, day: pd.Timestamp, hours: pd.DatetimeIndex
) -> np.ndarray:
    """Direção do vento a 100 m (graus) da última rodada disponível na emissão."""
    init = (issue_time(day).tz_convert("UTC") - NWP_AVAILABILITY_DELAY).floor("6h")
    params = {
        "latitude": plant.lat,
        "longitude": plant.lon,
        "hourly": "wind_direction_100m",
        "run": init.strftime("%Y-%m-%dT%H:%M"),
        "forecast_days": 4,
        "timezone": "GMT",
        "models": NWP_MODEL,
    }
    with httpx.Client(timeout=120.0) as client:
        hourly = _get_json(client, params, SINGLE_RUNS_URL)["hourly"]
    stamps = pd.to_datetime(hourly["time"]).tz_localize("UTC").tz_convert(FORTALEZA_TZ)
    series = pd.Series(
        [np.nan if v is None else v for v in hourly["wind_direction_100m"]],
        index=stamps,
        dtype=float,
    )
    return series.reindex(hours).to_numpy()


def _day_sum(values: pd.Series, day: pd.Timestamp) -> float | None:
    """Soma de 24 h do dia ``day`` (None se faltar hora)."""
    hours = pd.date_range(day.tz_localize(FORTALEZA_TZ), periods=24, freq="1h")
    got = values.reindex(hours)
    return None if got.isna().any() else float(got.sum())


def build_plant(
    plant: Plant,
    day: pd.Timestamp,
    gen: pd.Series,
    nwp: pd.DataFrame,
    oni: pd.Series,
    model: D1QuantileModel,
    official: pd.DataFrame,
    previous: pd.DataFrame | None,
    warnings: list[str],
    extra_nwp: dict[str, pd.DataFrame | None] | None = None,
    bias_history: pd.DataFrame | None = None,
    members: dict[str, de.Member] | None = None,
    member_histories: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """``bias_history`` / ``members`` / ``member_histories``: what the emission of
    ``forecast_plants.issue_plant`` read (recent-bias correction, ensemble members);
    without them the artifact's bare LightGBM median is what gets redone."""
    issue = issue_time(day)
    rows = official[official["plant_id"] == plant.id].sort_values("hour")
    if len(rows) != 24:
        raise SystemExit(f"{plant.id}: D+1 emitido tem {len(rows)} linhas")
    gen_known = gen[gen.index <= obs_cutoff(day)].dropna()  # nada após D-1 23:00
    # Modelos NWP extras do artefato (IFS, ICON): sem eles não dá para refazer o q50.
    needed = {m: (extra_nwp or {}).get(m) for m in model.meta.get("nwp_extra", [])}
    if any(live is None for live in needed.values()):
        raise SystemExit(f"{plant.id}: NWP {needed} indisponível; explicação adiada")
    frame, _ = plant_frame(
        plant,
        gen_known,
        nwp,
        oni,
        issue_dates=pd.DatetimeIndex([day]),
        extra_nwp=needed or None,
    )
    frame = frame.sort_values("hour").reset_index(drop=True)
    q50 = rows["q50"].to_numpy(float)
    # Refaz o que a emissão fez: LightGBM -> correção de viés recente -> mistura com
    # os membros do ensemble (forecast_plants.issue_plant). Só o LightGBM tem SHAP.
    raw = model.predict(frame)
    bias = model.meta.get("bias")
    share = np.ones(len(frame))  # parte do q50 emitido que vem do LightGBM
    if bias:
        if bias_history is None:
            raise SystemExit(f"{plant.id}: artefato com correção de viés sem histórico")
        raw = _bias_correct_issue(plant, day, frame, raw, bias, bias_history)
        if members:
            sink: dict[str, pd.DataFrame] = {}
            raw, _ = _mix_members(
                plant, day, frame, gen_known, raw, bias, members,
                member_histories or {}, sink, model.meta["sha256"],
            )  # fmt: skip
            mixed = np.all([np.isfinite(m["q0.5"]) for m in sink.values()], axis=0)
            if sink:
                share = np.where(mixed, 1 - de.BLEND_W, 1.0)
    redone = raw["q0.5"].clip(0, plant.capacity_mw).to_numpy()
    err = float(np.abs(redone - q50).max())
    contrib = None
    if err <= RECON_TOL_MW:
        booster = model._models[0.5]
        shap = booster.predict(_design(frame, model.features), pred_contrib=True)
        contrib = shap[:, :-1] * frame["scale"].to_numpy()[:, None] * share[:, None]
        if (share < 1).any():
            warnings.append(
                f"{plant.id}: o q50 emitido mistura o LightGBM (peso "
                f"{1 - de.BLEND_W:.0%}) com {sorted(members or {})}; as "
                "variáveis-chave medem só a parte do LightGBM"
            )
    else:
        warnings.append(
            f"{plant.id}: q50 refeito difere do emitido em até {err:.2f} MW; "
            "variáveis-chave omitidas"
        )
    times = pd.DatetimeIndex(rows["target_time"])
    # O vento que o modelo viu: a coluna da linha de entrada, que já traz a rodada
    # mais antiga quando a programada tem buraco. Rodada programada sem dado e vento
    # presente na linha = rodada antiga usada. Buraco em todas as rodadas segue NaN.
    wind = frame[f"nwp_wind_speed_100m_{plant.id}"].to_numpy(float) * KMH_TO_MS
    scheduled = wind_for_lead(nwp, plant.id, day, 1, issue).to_numpy()
    wind_older = np.isnan(scheduled) & ~np.isnan(wind)
    try:
        wdir = fetch_direction(plant, day, times)
    except Exception as exc:  # noqa: BLE001 - a explicação sai sem direção
        warnings.append(f"{plant.id}: direção do vento indisponível ({exc!r})")
        wdir = None
    # referência: o dia D previsto ontem; senão o D-1 realizado
    ref = None
    if previous is not None:
        prev = previous[(previous["plant_id"] == plant.id)]
        prev = prev[prev["target_time"].dt.tz_localize(None).dt.normalize() == day]
        if len(prev) == 24:
            ref = {
                "kind": "hoje_previsto",
                "date": day,
                "mwh": float(prev["q50"].sum()),
            }
    realized = _day_sum(gen_known, day - pd.Timedelta(days=1))
    if ref is None and realized is not None:
        ref = {
            "kind": "ontem_realizado",
            "date": day - pd.Timedelta(days=1),
            "mwh": realized,
        }
    if ref is not None:
        ref_day = ref["date"]
        ref["date"] = f"{ref_day:%Y-%m-%d}"
        try:
            prior = pd.Timestamp(ref_day) - pd.Timedelta(days=1)
            old = fetch_previous_runs(
                plant.location, ref_day, ref_day + pd.Timedelta(days=1), versions=(1, 2)
            )
            ref["wind_ms"] = wind_for_lead(
                old, plant.id, prior, 1, issue_time(prior)
            ).to_numpy()
        except Exception as exc:  # noqa: BLE001 - sem vento de referência
            warnings.append(f"{plant.id}: vento de referência indisponível ({exc!r})")
            ref["wind_ms"] = None
    return {
        "name": plant.name,
        "capacity_mw": plant.capacity_mw,
        "target_times": times,
        "q50": q50,
        "wind_ms": wind,
        "wind_older_run": wind_older,
        "wind_dir": wdir,
        "ref": ref,
        "realized_yesterday_mwh": realized,
        "contrib_mw": contrib,
        "features": model.features,
        "recon_max_err_mw": err,
    }


def run(
    day: pd.Timestamp,
    plants: list[Plant],
    directory: Path = OUT_DIR,
    *,
    cache_dir: Path = PLANT_CACHE_DIR,
    models_dir: Path = PLANT_MODELS_DIR,
    official_dir: Path = FORECAST_DIR,
) -> dict:
    path = directory / f"explain_{day:%Y-%m-%d}.json"
    if path.exists():  # travado: nunca reemitido
        logger.info("%s já emitido", path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        update_latest(directory, payload)
        return payload
    official_path = forecast_path(day, official_dir)
    if not official_path.exists():
        raise SystemExit(f"{official_path} ausente: emita o D+1 por usina antes")
    official = pd.read_parquet(official_path)
    plants = [
        p for p in plants if p.tech == "eol" and p.id in set(official["plant_id"])
    ]
    if not plants:
        raise SystemExit("nenhuma usina eólica no D+1 emitido")
    prev_path = forecast_path(day - pd.Timedelta(days=1), official_dir)
    previous = pd.read_parquet(prev_path) if prev_path.exists() else None
    series = {p.id: load_plant_series(p, cache_dir) for p in plants}
    stale = {
        i: s.index.max() for i, s in series.items() if s.index.max() < obs_cutoff(day)
    }
    if stale:
        raise SystemExit(f"ONS com menos que {obs_cutoff(day)} para {stale}")
    models = {p.id: _load_model(p, day, models_dir) for p in plants}
    nwp = live_nwp_for_issue([p.location for p in plants], issue_time(day))
    wanted = sorted(
        {m for mod in models.values() for m in mod.meta.get("nwp_extra", [])}
    )
    extra = (
        live_extra_nwp([p.location for p in plants], issue_time(day), wanted)
        if wanted
        else {}
    )
    oni = fetch_oni(cache_path=ONI_CACHE)
    warnings: list[str] = []
    # O que a emissão leu além do artefato: viés recente e membros do ensemble.
    emitted: dict[str, dict] = {}
    for p in plants:
        meta = models[p.id].meta
        if not meta.get("bias"):
            continue
        members = _load_members(p, day, models_dir) if meta.get("nwp_extra") else {}
        emitted[p.id] = {
            "bias_history": _bias_history(
                p, day, series[p.id], cache_dir, official_dir
            ),
            "members": members,
            "member_histories": _member_histories(
                p, day, series[p.id], members, cache_dir, official_dir
            ),
        }
    data = {
        p.id: build_plant(
            p,
            day,
            series[p.id],
            nwp,
            oni,
            models[p.id],
            official,
            previous,
            warnings,
            extra,
            **emitted.get(p.id, {}),
        )
        for p in plants
    }
    start = (day + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ)
    payload = explain_payload(
        day,
        data,
        issued_at=pd.Timestamp.now(tz="UTC").isoformat(),
        retroactive=bool(_now() >= start),
        warnings=warnings,
    )
    if not write_once(path, payload):  # perdeu a corrida
        payload = json.loads(path.read_text(encoding="utf-8"))
    update_latest(directory, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", help="dia de emissão D (padrão: hoje, UTC-3)")
    ap.add_argument("--plant", action="append")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    day = pd.Timestamp(args.date) if args.date else _now().tz_localize(None).normalize()
    payload = run(day, load_plants(ids=args.plant), args.out)
    for pid, p in payload["plants"].items():
        print(pid, "|", p["frase"])
    for w in payload["avisos"]:
        print("aviso:", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
