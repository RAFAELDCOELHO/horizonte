#!/usr/bin/env python
"""Placar por usina: nossa previsão D+1 contra a previsão e a programação do ONS.

O ONS publica "Previsão versus Programado" (dataset ``programacao_x_previsao``,
semi-horário) na noite de D-1 (~19 h BRT), cerca de 6 h DEPOIS da nossa emissão
(13 h): a comparação nos desfavorece em informação.

Critério (fixado antes de olhar os números): "ganhamos" = skill da nossa q50 contra
``val_previsao`` do ONS (1 - RMSE nossa / RMSE ONS, horário) com IC 95 % (bootstrap
por blocos de dias) inteiro acima de 0. IC só com >= 30 dias.

Estágios (``--stage all`` roda ``fetch`` e ``score``):

1. ``fetch``    -- baixa/atualiza ``data/operational/ons_forecast/<usina>.parquet``
                   (incremental, idempotente) e anexa o corte horário (``cut_mw``)
                   a partir de ``data/raw/ons_curtailment`` quando houver.
2. ``evaluate`` -- backtest (nosso histórico NÃO travado) vs ONS: imprime as tabelas
                   por usina e por mês, com e sem horas de corte.
3. ``score``    -- junta backtest + logs travados + ONS e grava
                   ``data/forecasts/plants/ons_compare.json``.

    PYTHONPATH=src:scripts python scripts/ons_compare.py --stage all
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import logging
import sys
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.io import write_parquet_atomic
from data.plants import PLANT_CACHE_DIR, load_plant_series, load_plants, ons_pdp_codes
from data.sources import ons_curtailment as oc
from data.sources.ons import (
    FORECAST_CACHE_DIR,
    load_forecast_cache,
    refresh_forecast_cache,
)
from models.d1 import block_bootstrap_skill
from models.d1_ensemble import ensemble_sha256

logger = logging.getLogger("ons_compare")

PLANTS_DIR = Path("data/forecasts/plants")
PROCESSED_DIR = Path("data/processed")
SEED_DIR = Path("data/operational/plants")  # calib_seed_<id>.parquet = q50 de produção
RAW_CUT_DIR = Path("data/raw/ons_curtailment")
ARCHIVE_DIR = Path("data/operational/models/archive")
OUT_JSON = PLANTS_DIR / "ons_compare.json"
BACKTEST_START = pd.Timestamp("2025-01-01")  # início do teste (operational_d1)
CUT_FRAC = 0.01  # hora "com corte": corte > 1 % da capacidade
MIN_DAYS = 30  # abaixo disso não há IC nem veredito
MIN_HOURS_DAY = 6  # dia entra no "% de dias vencidos" com >= 6 horas sem corte
WINDOWS = (30, 90)
SERIES_DAYS = 60
SCHEMA_VERSION = 2
METHODS = {
    "nossa": "ours",
    "ons_previsao": "prev",
    "ons_programado": "prog",
    "persistencia": "pers",
}
GFS_METHOD = ("nossa_gfs", "ours_gfs")  # referência: modelo só GFS (opcional)
OLD_METHOD = ("nossa_anterior", "ours_old")  # LightGBM multi-NWP anterior (opcional)
# (nome no JSON, coluna, sufixo de "skill_<sufixo>_vs_ons_previsao")
EXTRA_METHODS = ((*GFS_METHOD, "gfs"), (*OLD_METHOD, "anterior"))
PROD_LABEL = "produção (LightGBM + AnEn/N-HiTS/TFT, com viés de 14 dias)"
OLD_LABEL = "modelo anterior (LightGBM multi-NWP, sem viés nem conjunto)"
NOTES = [
    "O Operador Nacional do Sistema Elétrico (ONS) publica a previsão e a "
    "programação por volta das 19h da véspera, cerca de 6 horas depois da nossa "
    "previsão das 13h (horário de Brasília). Ele tem mais informação do que nós. "
    "Por isso, superar o ONS vale mais.",
    "Os arquivos do ONS podem ser revisados depois. Guardamos a última versão "
    "baixada e baixamos de novo os 3 dias mais recentes a cada rodada.",
    "O ONS não documenta a origem nem o horário exato da previsão que ele publica.",
    "O histórico de 2025 em diante é um teste com dados passados: o modelo foi "
    "reajustado mês a mês, sem previsão gravada antes do dia. Só vale como prova o "
    "placar ao vivo, com previsões gravadas desde 13/10/2026.",
    '"Nossa previsão" é a do modelo em produção nas usinas: uma mistura de '
    "LightGBM com três modelos de séries (AnEn, N-HiTS e TFT), corrigida pelo viés "
    "dos últimos 14 dias. Até a previsão de 14/10 usamos só o GFS (modelo "
    "meteorológico global americano); desde a de 15/10, GFS + ECMWF IFS (modelo "
    "europeu) + ICON (modelo alemão). No teste com dados passados, a referência "
    '"Só GFS" é o modelo antigo, nos mesmos dias, e "Modelo anterior" é o LightGBM '
    "com os três modelos meteorológicos, sem a correção de viés nem a mistura. As "
    "previsões gravadas de 13/10 e 14/10 são do modelo só com GFS. Ao vivo não há "
    "previsão de referência gravada para os dias do modelo novo; por isso essas "
    "linhas só aparecem nas janelas em que todos os dias têm a referência.",
    "O realizado do ONS inclui o corte (energia que o ONS mandou a usina deixar de "
    'gerar), e o programado pode já trazer o corte previsto. A comparação "sem '
    'corte" tira as horas em que o corte passou de '
    f"{CUT_FRAC * 100:g}\u00a0% da capacidade (hora sem dado de corte também sai).",
]


# --------------------------------------------------------------------------- #
# Métricas (puras)
# --------------------------------------------------------------------------- #


def complete_days(df: pd.DataFrame) -> pd.DataFrame:
    """Só dias com 24 horas e todos os métodos presentes (comparação justa)."""
    ok = df.dropna(subset=["y", *METHODS.values()])
    day = ok.index.strftime("%Y-%m-%d")
    full = ok.groupby(day).size() == 24
    return ok[full.reindex(day).to_numpy()]


def _methods(df: pd.DataFrame) -> dict[str, str]:
    """Métodos comparados; cada referência extra entra só se completa em ``df``."""
    extra = {n: c for n, c, _ in EXTRA_METHODS if c in df and df[c].notna().all()}
    return {**METHODS, **extra}


def _r(x: float, digits: int = 3) -> float:
    return round(float(x), digits)


def compare(
    df: pd.DataFrame, capacity: float, *, sem_corte: bool = False
) -> dict | None:
    """Métricas nossa vs ONS vs persistência em ``df`` (dias completos).

    ``sem_corte``: só horas com corte conhecido e <= ``CUT_FRAC`` x capacidade.
    O erro de energia diária usa só dias inteiros no subconjunto (24 h).
    """
    if sem_corte:
        df = df[df["cut"].notna() & (df["cut"] <= CUT_FRAC * capacity)]
    if df.empty:
        return None
    day = pd.Series(df.index.strftime("%Y-%m-%d"), index=df.index)
    y = df["y"]
    methods = _methods(df)
    err = {name: df[col] - y for name, col in methods.items()}
    out: dict = {
        "n_dias": int(day.nunique()),
        "n_horas": len(df),
        "rmse_mw": {k: _r(np.sqrt((e**2).mean())) for k, e in err.items()},
        "mae_mw": {k: _r(e.abs().mean()) for k, e in err.items()},
        "vies_mw": {k: _r(e.mean()) for k, e in err.items()},
    }
    whole = day.map(day.value_counts()) == 24
    energy = {k: e[whole].groupby(day[whole]).sum().abs() for k, e in err.items()}
    out["erro_energia_dia_mwh"] = {
        "n_dias": int(energy["nossa"].size),
        **{k: _r(v.mean(), 1) if len(v) else None for k, v in energy.items()},
    }
    ci_ok = out["n_dias"] >= MIN_DAYS
    refs = [
        ("skill_vs_ons_previsao", "prev"),
        ("skill_vs_ons_programado", "prog"),
        ("skill_vs_persistencia", "pers"),
    ]
    extras = [(n, c, k) for n, c, k in EXTRA_METHODS if n in methods]
    refs += [(f"skill_vs_{n}", c) for n, c, _ in extras]
    for key, ref in refs:
        point, lo, hi = block_bootstrap_skill(y, df["ours"], df[ref], day)
        out[key] = {
            "valor": _r(point),
            "ic95": [_r(lo), _r(hi)] if ci_ok else None,
        }
    for _, col, key in extras:  # cada referência contra o mesmo ONS
        point, lo, hi = block_bootstrap_skill(y, df[col], df["prev"], day)
        out[f"skill_{key}_vs_ons_previsao"] = {
            "valor": _r(point),
            "ic95": [_r(lo), _r(hi)] if ci_ok else None,
        }
    ci = out["skill_vs_ons_previsao"]["ic95"]
    out["ganhamos"] = None if ci is None else bool(ci[0] > 0)
    sq = pd.DataFrame({"o": err["nossa"] ** 2, "p": err["ons_previsao"] ** 2})
    per_day = sq.groupby(day).agg(["mean", "size"])
    per_day = per_day[per_day[("o", "size")] >= MIN_HOURS_DAY]
    out["pct_dias_vencidos"] = _r(
        100.0 * (per_day[("o", "mean")] < per_day[("p", "mean")]).mean(), 1
    )
    return out


def by_month(df: pd.DataFrame) -> list[dict]:
    rows = []
    for month, part in df.groupby(df.index.strftime("%Y-%m")):
        rmse = {
            k: np.sqrt(((part[c] - part["y"]) ** 2).mean())
            for k, c in _methods(part).items()
        }
        rows.append(
            {
                "mes": month,
                "n_dias": int(part.index.strftime("%Y-%m-%d").nunique()),
                "rmse_mw": {k: _r(v) for k, v in rmse.items()},
                "skill_vs_ons_previsao": _r(1 - rmse["nossa"] / rmse["ons_previsao"]),
            }
        )
    return rows


def _days_by_model(df: pd.DataFrame) -> dict[str, int]:
    if df.empty or "modelo" not in df:
        return {}
    per_day = df.groupby(df.index.strftime("%Y-%m-%d"))["modelo"].last()
    return {k: int(v) for k, v in per_day.value_counts().sort_index().items()}


def _both(df: pd.DataFrame, capacity: float) -> dict:
    return {
        "com_corte": compare(df, capacity),
        "sem_corte": compare(df, capacity, sem_corte=True),
    }


def _daily_series(df: pd.DataFrame) -> list[dict]:
    day = df.index.strftime("%Y-%m-%d")
    g = df.groupby(day)
    sums = g[["y", "ours", "prev", "prog"]].sum()
    gfs = g[GFS_METHOD[1]].sum(min_count=24) if GFS_METHOD[1] in df else None
    old = g[OLD_METHOD[1]].sum(min_count=24) if OLD_METHOD[1] in df else None
    origin = g["origem"].last()
    model = g["modelo"].last() if "modelo" in df else origin
    return [
        {
            "dia": d,
            "origem": origin[d],
            "modelo": model[d],
            "real_mwh": _r(r.y, 1),
            "nossa_mwh": _r(r.ours, 1),
            "nossa_gfs_mwh": (
                None if gfs is None or pd.isna(gfs[d]) else _r(gfs[d], 1)
            ),
            "nossa_anterior_mwh": (
                None if old is None or pd.isna(old[d]) else _r(old[d], 1)
            ),
            "ons_previsao_mwh": _r(r.prev, 1),
            "ons_programado_mwh": _r(r.prog, 1),
        }
        for d, r in sums.tail(SERIES_DAYS).iterrows()
    ]


def ons_compare_payload(
    hourly: Mapping[str, pd.DataFrame], capacities: Mapping[str, float]
) -> dict:
    """Payload do placar nossa vs ONS (puro e determinístico; o site importa).

    ``hourly[usina]``: índice = hora alvo (UTC-3); colunas ``y`` (realizado MW),
    ``ours`` (nossa q50), ``pers`` (persistência D-1), ``prev``/``prog`` (ONS),
    ``cut`` (corte MW, NaN se desconhecido) e ``origem`` ("backtest" | "ao_vivo").
    Dias incompletos são descartados. Ao vivo = linhas "ao_vivo".
    """
    plants: dict[str, dict] = {}
    for pid, raw in hourly.items():
        cap = float(capacities[pid])
        df = complete_days(raw).sort_index()
        bt = df[(df["origem"] == "backtest") & (df.index >= _brt(BACKTEST_START))]
        live = df[df["origem"] == "ao_vivo"]
        live_days = sorted(set(live.index.strftime("%Y-%m-%d")))
        windows = []
        for w in WINDOWS:
            keep = set(live_days[-w:])
            part = live[live.index.strftime("%Y-%m-%d").isin(keep)]
            n = len(keep)
            windows.append(
                {
                    "janela": w,
                    "n_dias": n,
                    "estado": "pronto" if n >= w else "acumulando",
                    "rotulo": None if n >= w else f"acumulando {n} de {w}",
                    "dias_por_modelo": _days_by_model(part),
                    **(
                        _both(part, cap)
                        if n
                        else {"com_corte": None, "sem_corte": None}
                    ),
                }
            )
        bt_days = sorted(set(bt.index.strftime("%Y-%m-%d")))
        cut_known = bt["cut"].notna()
        plants[pid] = {
            "capacity_mw": cap,
            "backtest": {
                "tipo": "teste com dados passados (sem previsão gravada ao vivo)",
                "modelo_nossa": _backtest_model(bt),
                "modelo_anterior": OLD_LABEL if OLD_METHOD[1] in bt else None,
                "modelo_referencia": "GFS (só GFS)",
                "de": bt_days[0] if bt_days else None,
                "ate": bt_days[-1] if bt_days else None,
                **_both(bt, cap),
                "ultimos_90_dias": _both(
                    bt[bt.index.strftime("%Y-%m-%d").isin(bt_days[-90:])], cap
                )
                if bt_days
                else None,
                "por_mes": by_month(bt) if len(bt) else [],
                "corte": {
                    "horas_com_corte_pct": _r(
                        100 * (bt["cut"][cut_known] > CUT_FRAC * cap).mean(), 1
                    )
                    if cut_known.any()
                    else None,
                    "programado_menor_que_previsao_pct": _r(
                        100 * (bt["prog"] < bt["prev"] - 1e-9).mean(), 1
                    )
                    if len(bt)
                    else None,
                },
            },
            "ao_vivo": {
                "primeiro_dia": live_days[0] if live_days else None,
                "ultimo_dia": live_days[-1] if live_days else None,
                "janelas": windows,
            },
            "serie_diaria": _daily_series(df) if len(df) else [],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "criterio": (
            "Consideramos que superamos o ONS quando a mediana da nossa previsão "
            "erra menos que a previsão do ONS (erro quadrático médio por hora) e a "
            "vantagem é segura: o intervalo de 95\u00a0% (calculado por blocos de "
            "dias) fica inteiro acima de zero. "
            f"O intervalo só é calculado com {MIN_DAYS} dias ou mais."
        ),
        "janelas": list(WINDOWS),
        "notas": NOTES,
        "plants": plants,
    }


def _backtest_model(bt: pd.DataFrame) -> str:
    if len(bt) and "modelo" in bt and (bt["modelo"] == "producao").all():
        return PROD_LABEL
    if GFS_METHOD[1] in bt and not np.allclose(bt["ours"], bt[GFS_METHOD[1]]):
        return "GFS + ECMWF IFS + ICON"
    return "GFS (só GFS)"


def _brt(day: pd.Timestamp) -> pd.Timestamp:
    return day.tz_localize(FORTALEZA_TZ)


# --------------------------------------------------------------------------- #
# Montagem dos dados (E/S)
# --------------------------------------------------------------------------- #


def _ons(pid: str, cache_dir: Path) -> pd.DataFrame:
    cache = load_forecast_cache(pid, cache_dir)
    cut = cache["cut_mw"] if "cut_mw" in cache else np.nan
    return pd.DataFrame(
        {"prev": cache["prev_mw"], "prog": cache["prog_mw"], "cut": cut}
    )


def multi_q50(
    pid: str, cache_dir: Path, processed: Path = PROCESSED_DIR
) -> pd.Series | None:
    """q50 horária do backtest do LightGBM multi-NWP ANTERIOR à receita, ou ``None``.

    Não é a produção das usinas (ver :func:`prod_q50`); fica como linha extra
    "modelo anterior".

    Lê ``operational_d1_preds_plant_<id>_b_mnwp.parquet`` (escrito por
    ``plants_d1.py --stage evaluate``; ``data/processed/`` não é versionado) e deixa
    um recorte em ``<cache_dir>/backtest_multi_<id>.parquet`` (versionado), que serve
    quando o arquivo de ``processed`` não existe (CI).
    """
    snap = cache_dir / f"backtest_multi_{pid}.parquet"
    src = processed / f"operational_d1_preds_plant_{pid}_b_mnwp.parquet"
    if src.exists():
        preds = pd.read_parquet(src, columns=["target_time", "q0.5"])
        frame = preds.rename(columns={"q0.5": "q50"})
        if not snap.exists() or not pd.read_parquet(snap).equals(frame):
            write_parquet_atomic(frame, snap)
    elif snap.exists():
        frame = pd.read_parquet(snap)
    else:
        logger.warning("sem backtest do modelo multi-NWP de %s: 'nossa' = GFS", pid)
        return None
    return frame.set_index(pd.DatetimeIndex(frame["target_time"]))["q50"]


def prod_q50(pid: str, seed_dir: Path = SEED_DIR) -> pd.Series | None:
    """q50 horária que a produção das usinas emitiu no walk-forward, ou ``None``.

    Lê ``calib_seed_<id>.parquet`` (versionado; mistura 0,2 LightGBM + 0,8 AnEn/
    N-HiTS/TFT, com o viés de 14 dias, depois do calibrador). Indexada por
    ``target_time``.
    """
    src = seed_dir / f"calib_seed_{pid}.parquet"
    if not src.exists():
        logger.warning("sem calib_seed de %s: 'nossa' = modelo anterior", pid)
        return None
    seed = pd.read_parquet(src, columns=["target_time", "q0.5"])
    return seed.set_index(pd.DatetimeIndex(seed["target_time"]))["q0.5"]


def backtest_frame(
    pid: str,
    cache_dir: Path,
    processed: Path = PROCESSED_DIR,
    seed_dir: Path = SEED_DIR,
) -> pd.DataFrame:
    """Backtest: ``ours`` = produção (calib_seed), ``ours_old`` = LightGBM multi-NWP
    anterior, ``ours_gfs`` = só GFS. Sem a semente, ``ours`` cai no modelo anterior
    (e sem ele, no GFS), como antes."""
    preds = pd.read_parquet(processed / f"operational_d1_preds_plant_{pid}_b.parquet")
    idx = pd.DatetimeIndex(preds["target_time"], name="timestamp")
    gfs = preds["q0.5"].to_numpy()
    old = multi_q50(pid, cache_dir, processed)
    prod = prod_q50(pid, seed_dir)
    cols = {"y": preds["y"].to_numpy()}
    if prod is not None:
        cols["ours"] = prod.reindex(idx).to_numpy()
        if old is not None:
            cols["ours_old"] = old.reindex(idx).to_numpy()
        kind = "producao"
    else:
        cols["ours"] = gfs if old is None else old.reindex(idx).to_numpy()
        kind = "gfs" if old is None else "multi"
    cols |= {"ours_gfs": gfs, "pers": preds["same_hour_d1"].to_numpy()}
    return (
        pd.DataFrame(cols, index=idx)
        .join(_ons(pid, cache_dir))
        .assign(origem="backtest", modelo=kind)
    )


def model_kind(pid: str, sha: str, archive: Path = ARCHIVE_DIR) -> str:
    """ "multi" se o modelo de sha ``sha`` foi treinado com NWP extra, "gfs" se não.

    Lê ``meta["nwp_extra"]`` do arquivo ``<usina>_<sha12>.json.gz``. O ``sha`` de um
    dia emitido pelo ensemble é ``ensemble_sha256(prod, membros)``, de nenhum arquivo:
    classifica-se o ``prod`` do manifesto (atual ou arquivado) que o reproduz. Sem
    arquivo nem manifesto, "desconhecido".
    """
    path = next(
        archive.glob(f"{pid}*_{sha[:12]}.json.gz"), None
    )  # <id>_gfs_<sha12> também
    if path is None:
        prod = _ensemble_prod(pid, sha, archive)
        return model_kind(pid, prod, archive) if prod else "desconhecido"
    with gzip.open(path, "rt") as fh:
        meta = json.load(fh).get("meta", {})
    return "multi" if meta.get("nwp_extra") else "gfs"


def _ensemble_prod(pid: str, sha: str, archive: Path) -> str | None:
    """``prod_sha256`` do manifesto de ensemble que emitiu ``sha`` (com todos os
    membros ou só parte deles, num dia degradado), ou ``None``."""
    for mf in [archive.parent / "plants" / f"{pid}_ensemble.json",
               *sorted(archive.glob(f"{pid}_ensemble_*.json"))]:  # fmt: skip
        if not mf.exists():
            continue
        man = json.loads(mf.read_text())
        shas = {n: e["sha256"] for n, e in man.get("members", {}).items()}
        for prod in [man["prod_sha256"], *man.get("prod_sha256_before", [])]:
            for r in range(1, len(shas) + 1):
                for names in itertools.combinations(sorted(shas), r):
                    if ensemble_sha256(prod, {n: shas[n] for n in names}) == sha:
                        return str(prod)
    return None


def live_frame(
    pid: str,
    realized: pd.Series,
    cache_dir: Path,
    plants_dir: Path = PLANTS_DIR,
    archive: Path = ARCHIVE_DIR,
) -> pd.DataFrame:
    """Logs travados: ``ours`` = q50 emitida; ``ours_gfs`` = ela mesma quando o
    modelo emissor era GFS-only e NaN nos dias do modelo multi (não há GFS-only
    travado para eles)."""
    files = sorted(plants_dir.glob("D+1_*.parquet"))
    cols = ["plant_id", "target_time", "q50", "persistence", "model_sha256"]
    logs = (
        pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        if files
        else pd.DataFrame(columns=cols)
    )
    logs = logs[logs["plant_id"] == pid].drop_duplicates("target_time", keep="last")
    idx = pd.DatetimeIndex(logs["target_time"], name="timestamp")
    kinds = {
        sha: model_kind(pid, sha, archive) for sha in logs["model_sha256"].unique()
    }
    modelo = logs["model_sha256"].map(kinds).to_numpy()
    q50 = logs["q50"].to_numpy(dtype=float)
    ours = pd.DataFrame(
        {
            "y": realized.reindex(idx).to_numpy(),
            "ours": q50,
            "ours_gfs": np.where(modelo == "gfs", q50, np.nan),
            "pers": logs["persistence"].to_numpy(dtype=float),
            "modelo": modelo,
        },
        index=idx,
    )
    return ours.join(_ons(pid, cache_dir)).assign(origem="ao_vivo")


def build_hourly(plants, cache_dir: Path, plant_cache: Path = PLANT_CACHE_DIR) -> dict:
    out = {}
    for plant in plants:
        realized = load_plant_series(plant, plant_cache)
        live = live_frame(plant.id, realized, cache_dir)
        bt = backtest_frame(plant.id, cache_dir)
        out[plant.id] = pd.concat([bt[~bt.index.isin(live.index)], live]).sort_index()
    return out


def plants_with_pdp_code(plants):
    """Plants that declare ``ons_pdp_code``; each one without it gets a warning."""
    for p in plants:
        if not p.ons_pdp_code:
            logger.warning(
                "usina %r sem ons_pdp_code em config/plants.toml: fora da comparação "
                "com o ONS",
                p.id,
            )
    return [p for p in plants if p.ons_pdp_code]


def stage_fetch(plants, cache_dir: Path) -> None:
    through = (pd.Timestamp.now(tz=FORTALEZA_TZ) + timedelta(days=1)).date()
    codes = ons_pdp_codes(plants)
    counts = refresh_forecast_cache(through, codes=codes, cache_dir=cache_dir)
    logger.info("cache ONS previsão/programado: horas por usina %s", counts)
    months = pd.period_range(oc.FIRST_MONTH["eol"], pd.Timestamp.now(), freq="M")
    half = oc.load_plant_halfhourly(plants, RAW_CUT_DIR, months)
    if half.empty:
        logger.warning("sem CSV de corte em %s: cut_mw não atualizado", RAW_CUT_DIR)
        return
    cut_cols = [c for c in half.columns if c.startswith("cut_")]
    half["cut_mw"] = half[cut_cols].sum(axis=1)
    for plant in plants:
        slot = half[half["plant_id"] == plant.id].set_index("timestamp")["cut_mw"]
        hour = slot.groupby(slot.index.floor("h")).mean().rename("cut_mw")
        path = cache_dir / f"{plant.id}.parquet"
        before = pd.read_parquet(path)
        cache = before.set_index("timestamp")
        new = hour.reindex(cache.index)
        cache["cut_mw"] = (
            new.combine_first(cache["cut_mw"]) if "cut_mw" in cache else new
        )
        after = cache.reset_index()
        if not after.equals(before):
            write_parquet_atomic(after, path)


def render(plants, hourly: dict) -> str:
    payload = ons_compare_payload(hourly, {p.id: p.capacity_mw for p in plants})
    lines = []
    for plant in plants:
        bt = payload["plants"][plant.id]["backtest"]
        lines += [
            f"## {plant.id} ({plant.capacity_mw:g} MW), "
            f"backtest {bt['de']} a {bt['ate']}, nossa = {bt['modelo_nossa']}",
            "",
            "| recorte | dias | RMSE nossa | RMSE modelo anterior | RMSE nossa GFS | "
            "RMSE ONS prev. | RMSE ONS prog. | RMSE persist. | "
            "skill nossa vs prev. (IC 95 %) | "
            "skill modelo anterior vs prev. (IC 95 %) | "
            "skill GFS vs prev. (IC 95 %) | skill nossa vs prog. (IC 95 %) | "
            "skill nossa vs GFS (IC 95 %) | dias vencidos | "
            "energia/dia MWh (nossa / GFS / prev. / prog.) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for label, block in (
            ("todo o período", bt),
            ("últimos 90 d", bt["ultimos_90_dias"]),
        ):
            for name in ("com_corte", "sem_corte"):
                m = block[name]
                if m is None:
                    continue
                r, e = m["rmse_mw"], m["erro_energia_dia_mwh"]

                def sk(key, m=m):
                    v = m.get(key)
                    return "—" if v is None else f"{v['valor']:+.3f} {v['ic95']}"

                lines.append(
                    f"| {label}, {name} | {m['n_dias']} | {r['nossa']} | "
                    f"{r.get('nossa_anterior', '—')} | {r.get('nossa_gfs', '—')} | "
                    f"{r['ons_previsao']} | {r['ons_programado']} | "
                    f"{r['persistencia']} | {sk('skill_vs_ons_previsao')} | "
                    f"{sk('skill_anterior_vs_ons_previsao')} | "
                    f"{sk('skill_gfs_vs_ons_previsao')} | "
                    f"{sk('skill_vs_ons_programado')} | {sk('skill_vs_nossa_gfs')} | "
                    f"{m['pct_dias_vencidos']} | {e['nossa']} / {e.get('nossa_gfs')} / "
                    f"{e['ons_previsao']} / {e['ons_programado']} (n={e['n_dias']}) |"
                )
        lines += [
            "",
            f"Corte: {bt['corte']}",
            "",
            "| mês | dias | RMSE nossa | GFS | ONS prev. | "
            "ONS prog. | persist. | skill vs prev. |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in bt["por_mes"]:
            r = row["rmse_mw"]
            lines.append(
                f"| {row['mes']} | {row['n_dias']} | {r['nossa']} | "
                f"{r.get('nossa_gfs', '—')} | {r['ons_previsao']} | "
                f"{r['ons_programado']} | "
                f"{r['persistencia']} | {row['skill_vs_ons_previsao']} |"
            )
        lines.append("")
    return "\n".join(lines)


def stage_score(plants, cache_dir: Path, out: Path) -> dict:
    payload = ons_compare_payload(
        build_hourly(plants, cache_dir), {p.id: p.capacity_mw for p in plants}
    )
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    if not out.exists() or out.read_text() != text:
        out.write_text(text)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("fetch", "evaluate", "score", "all"), default="all"
    )
    parser.add_argument("--config", type=Path, default=Path("config/plants.toml"))
    parser.add_argument("--cache-dir", type=Path, default=FORECAST_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    plants = plants_with_pdp_code(load_plants(args.config))
    if args.stage in ("fetch", "all"):
        stage_fetch(plants, args.cache_dir)
    if args.stage == "evaluate":
        print(render(plants, build_hourly(plants, args.cache_dir)))
    if args.stage in ("score", "all"):
        stage_score(plants, args.cache_dir, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
