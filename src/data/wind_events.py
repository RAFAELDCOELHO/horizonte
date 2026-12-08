"""Alerta antecipado de vento extremo e de rampa por usina eólica (funções puras).

Dois tipos de aviso, ambos sobre o que já foi emitido (nada de dado futuro):

- **rampa** (``rampa_descida`` / ``rampa_subida``): a geração prevista (q50 hora a
  hora) varia mais que ``alerta_pct`` da capacidade em até ``SPAN_H`` horas dentro do
  dia-alvo (D+1..D+6);
- **vento** (``vento_forte`` / ``risco_desligamento``): o vento previsto a 100 m
  (média horária do GFS, o mesmo que o modelo viu) passa do limiar de
  ``config/wind_events.toml``. O NWP não tem rajada a 100 m: só a média horária.

O backtest (``scripts/wind_events.py --stage evaluate``) mede cada tipo e lead contra
o ONS e contra referências ingênuas; ``events_payload`` só põe o veredito no aviso.
Horas são o rótulo de início da hora ONS, em UTC-3.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KMH_TO_MS = 1 / 3.6  # Open-Meteo entrega km/h
SPAN_H = 3
CONFIG = Path("config/wind_events.toml")
RAMP_TYPES = ("rampa_descida", "rampa_subida")
WIND_TYPES = ("vento_forte", "risco_desligamento")
LIMIT_KEYS = ("vento_forte_ms", "desligamento_ms", "rampa_pct")
N_BOOT = 1000
BLOCK_DAYS = 7
MIN_EVENT_DAYS = 20  # menos dias de evento real no teste: sem veredito possível
SCHEMA = "wind_events/1"


def load_limits(plant_id: str, path: Path = CONFIG) -> dict[str, float]:
    """Limiares da usina: ``[default]`` + sobrescrita ``[plant.<id>]``."""
    with Path(path).open("rb") as handle:
        doc = tomllib.load(handle)
    limits = {**doc["default"], **doc.get("plant", {}).get(plant_id, {})}
    unknown = set(limits) - set(LIMIT_KEYS)
    if unknown or not all(isinstance(limits.get(k), int | float) for k in LIMIT_KEYS):
        raise ValueError(f"{path}: limiares inválidos para {plant_id}: {limits}")
    if not 0 < limits["vento_forte_ms"] <= limits["desligamento_ms"]:
        raise ValueError(f"{path}: precisa 0 < vento_forte <= desligamento")
    return {k: float(limits[k]) for k in LIMIT_KEYS}


# --------------------------------------------------------------------------- #
# Detecção (um dia de 24 horas)
# --------------------------------------------------------------------------- #


def ramp_events(values: Any, thr_mw: float, span: int = SPAN_H) -> list[dict]:
    """Rampas de um dia: ``[{tipo, i0, i1, mw}]`` (índices de hora, ``mw`` > 0).

    Uma hora ``s`` inicia rampa se a geração em ``s+j`` (``j`` = 1..span) difere de
    ``s`` em pelo menos ``thr_mw`` no mesmo sentido; janelas que se tocam viram um
    evento só, com a maior variação como magnitude. Dia com NaN: sem eventos.
    """
    v = np.asarray(values, float)
    if thr_mw <= 0:
        raise ValueError("thr_mw must be > 0")
    if len(v) < 2 or np.isnan(v).any():
        return []
    out = []
    for tipo, sign in (("rampa_descida", -1.0), ("rampa_subida", 1.0)):
        merged: list[list[float]] = []
        for s in range(len(v) - 1):
            deltas = [
                sign * (v[s + j] - v[s])
                for j in range(1, min(span, len(v) - 1 - s) + 1)
            ]
            best = max(deltas)
            if best < thr_mw:
                continue
            end = s + 1 + deltas.index(best)
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
                merged[-1][2] = max(merged[-1][2], best)
            else:
                merged.append([s, end, best])
        out += [
            {"tipo": tipo, "i0": int(a), "i1": int(b), "mw": float(m)}
            for a, b, m in merged
        ]
    return sorted(out, key=lambda e: (e["i0"], e["tipo"]))


def wind_events(wind_ms: pd.Series, strong: float, cutout: float) -> list[dict]:
    """Trechos seguidos com vento >= ``strong``: ``[{tipo, inicio, fim, ms}]``.

    O tipo é ``risco_desligamento`` se o pico alcança ``cutout``, senão ``vento_forte``.
    ``wind_ms`` é indexada por hora (UTC-3); horas sem dado (NaN) quebram o trecho.
    """
    w = wind_ms.dropna().sort_index()
    out: list[dict] = []
    run: list[tuple[pd.Timestamp, float]] = []

    def close() -> None:
        if run:
            peak = max(x for _, x in run)
            out.append(
                {
                    "tipo": "risco_desligamento" if peak >= cutout else "vento_forte",
                    "inicio": run[0][0],
                    "fim": run[-1][0],
                    "ms": float(peak),
                }
            )
            run.clear()

    for when, value in w.items():
        if value < strong:
            close()
        elif run and when - run[-1][0] != pd.Timedelta(hours=1):
            close()
            run.append((when, float(value)))
        else:
            run.append((when, float(value)))
    close()
    return out


def wind_for_lead(
    nwp: pd.DataFrame, site: str, day: pd.Timestamp, lead: int, issue: pd.Timestamp
) -> pd.Series:
    """Vento a 100 m (m/s) de cada hora de D+``lead``, na versão do GFS do modelo.

    Mesma regra do treino (``select_version``: versão ``lead`` nas horas 00-08 BRT,
    ``lead+1`` nas 09-23). Hora sem dado fica NaN.
    """
    from data.sources.open_meteo import nwp_column, select_version

    by_time = nwp[nwp["location_id"] == site].set_index("timestamp").sort_index()
    hours = pd.date_range(
        pd.Timestamp(day).normalize().tz_localize(by_time.index.tz)
        + pd.Timedelta(days=lead),
        periods=24,
        freq="1h",
    )
    version = select_version(pd.Series(hours), issue, lead).to_numpy()
    out = np.full(24, np.nan)
    for v in (lead, lead + 1):
        col = nwp_column("wind_speed_100m", v)
        if col in by_time:
            values = by_time[col].reindex(hours).to_numpy(float)
            out = np.where(version == v, values, out)
    return pd.Series(out * KMH_TO_MS, index=hours, name="wind_ms")


# --------------------------------------------------------------------------- #
# Métricas (tabela de contingência por dia)
# --------------------------------------------------------------------------- #


def contingency(obs: np.ndarray, fc: np.ndarray) -> dict[str, int]:
    obs, fc = np.asarray(obs, bool), np.asarray(fc, bool)
    return {
        "h": int((obs & fc).sum()),
        "m": int((obs & ~fc).sum()),
        "f": int((~obs & fc).sum()),
        "c": int((~obs & ~fc).sum()),
    }


def _ratio(num: float, den: float) -> float | None:
    return float(num / den) if den > 0 else None


def scores(t: dict[str, int]) -> dict[str, float | None]:
    """POD, FAR, CSI, PSS (= POD - POFD) e taxa-base de uma contingência."""
    h, m, f, c = t["h"], t["m"], t["f"], t["c"]
    pod, pofd = _ratio(h, h + m), _ratio(f, f + c)
    return {
        "pod": pod,
        "far": _ratio(f, h + f),
        "csi": _ratio(h, h + m + f),
        "pss": None if pod is None or pofd is None else pod - pofd,
        "base": _ratio(h + m, h + m + f + c),
    }


def _boot_index(n: int, seed: int = 0) -> np.ndarray:
    """Reamostragem em blocos de ``BLOCK_DAYS`` dias (autocorrelação), (N_BOOT, n)."""
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // BLOCK_DAYS)
    starts = rng.integers(0, max(n - BLOCK_DAYS + 1, 1), (N_BOOT, n_blocks))
    idx = (starts[:, :, None] + np.arange(BLOCK_DAYS)).reshape(N_BOOT, -1)[:, :n]
    return np.minimum(idx, n - 1)


def _boot_stat(
    obs: np.ndarray, fc: np.ndarray, idx: np.ndarray
) -> dict[str, np.ndarray]:
    o, f = obs[idx], fc[idx]
    h, m = (o & f).sum(1), (o & ~f).sum(1)
    fa, c = (~o & f).sum(1), (~o & ~f).sum(1)

    def div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(b > 0, a / np.maximum(b, 1), np.nan)

    return {"csi": div(h, h + m + fa), "pss": div(h, h + m) - div(fa, fa + c)}


def _interval(x: np.ndarray) -> list[float] | None:
    x = x[~np.isnan(x)]
    if len(x) < N_BOOT // 2:
        return None
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def verdict(
    n_event_days: int, pss_ci: Any, csi_diff_ci: Any, ref: str
) -> tuple[str, str]:
    """Critério declarado ANTES de rodar o teste (veja docs/results/wind_events.md).

    ``acionavel`` só se (1) há >= ``MIN_EVENT_DAYS`` dias de evento real no teste,
    (2) o limite inferior do intervalo de 95 % do PSS é > 0 (supera o acaso) e (3)
    o limite inferior do intervalo de 95 % de (CSI do modelo - CSI da melhor
    referência simples) é > 0.
    """
    if n_event_days < MIN_EVENT_DAYS:
        return "informativo", f"só {n_event_days} dias de evento real no teste"
    if pss_ci is None or pss_ci[0] <= 0:
        return (
            "informativo",
            "não supera o acaso (intervalo de 95\u00a0% do PSS inclui 0)",
        )
    if csi_diff_ci is None or csi_diff_ci[0] <= 0:
        return "informativo", f"não supera a referência simples ({ref})"
    return "acionavel", f"supera o acaso e a referência simples ({ref})"


# O que o leitor entende por cada referência simples do teste.
_REF_PLAIN = {
    "persistencia": "repetir o dia anterior",
    "climatologia": "seguir o padrão histórico do mês",
    "sempre": "avisar todos os dias",
}
_NOUN = {"rampa_descida": "quedas", "rampa_subida": "altas"}
NBSP_PCT = "\u00a0%"


def _pct0(x: float) -> str:
    return f"{100 * x:.0f}{NBSP_PCT}"


def plain_reading(row: dict, tipo: str | None = None) -> str:
    """Frase em português simples sobre um (usina, tipo, prazo) do teste.

    Sem sigla: PSS, CSI e intervalo ficam em ``technical_detail``. Lê só campos que
    a linha de ``score_lead`` já tem, então vale também para arquivos mais antigos.
    """
    noun = _NOUN.get(tipo or "", "rampas")
    ref = _REF_PLAIN.get(row.get("melhor_referencia") or "", "a melhor regra simples")
    n_event = row.get("n_dias_evento")
    pss_ci, diff_ci = row.get("pss_ic95"), row.get("csi_menos_ref_ic95")
    if row.get("veredito") == "acionavel":
        why = f"é melhor que o acaso e que {ref}"
    elif n_event is not None and n_event < MIN_EVENT_DAYS:
        why = f"só {n_event} dias com {noun} reais no teste, poucos para concluir"
    elif not pss_ci or pss_ci[0] <= 0:
        why = "não é melhor que o acaso"
    elif not diff_ci or diff_ci[0] <= 0:
        why = f"é melhor que o acaso, mas não melhor que {ref}"
    else:
        why = f"é melhor que o acaso e que {ref}"
    hit = (
        f"acertou {_pct0(row['pod'])} das {noun} reais"
        if row.get("pod") is not None
        else None
    )
    miss = (
        f"{_pct0(row['far'])} dos avisos não se confirmaram"
        if row.get("far") is not None
        else None
    )
    lead = " e ".join(x for x in (hit, miss) if x)
    if not lead:
        return why[0].upper() + why[1:] + "."
    return f"O aviso {lead}; {why}."


def technical_detail(row: dict) -> str:
    """Os mesmos números com o nome técnico (PSS, CSI, intervalo de 95 %)."""

    def interval(ci: Any) -> str:
        return "sem intervalo" if not ci else f"{_pt(ci[0], 2)} a {_pt(ci[1], 2)}"

    pss = row.get("pss")
    return (
        f"PSS (acertos menos falsos alarmes) {'—' if pss is None else _pt(pss, 2)}; "
        f"intervalo de 95{NBSP_PCT}: {interval(row.get('pss_ic95'))}. "
        "CSI do modelo menos o da melhor referência simples "
        f"({row.get('melhor_referencia', '—')}), intervalo de 95{NBSP_PCT}: "
        f"{interval(row.get('csi_menos_ref_ic95'))}."
    )


def score_lead(
    obs: np.ndarray,
    fc: np.ndarray,
    refs: dict[str, np.ndarray],
    tipo: str | None = None,
) -> dict:
    """Linha de backtest de um (usina, tipo, lead): modelo vs referências + veredito.

    ``obs``/``fc``/``refs[nome]`` são booleanos por dia-alvo, na mesma ordem
    cronológica. A melhor referência (maior CSI pontual) entra no teste de diferença.
    """
    obs, fc = np.asarray(obs, bool), np.asarray(fc, bool)
    sc = scores(contingency(obs, fc))
    ref_sc = {k: scores(contingency(obs, np.asarray(v, bool))) for k, v in refs.items()}
    best = max(ref_sc, key=lambda k: ref_sc[k]["csi"] or 0.0)
    idx = _boot_index(len(obs))
    model = _boot_stat(obs, fc, idx)
    ref = _boot_stat(obs, np.asarray(refs[best], bool), idx)
    pss_ci = _interval(model["pss"])
    diff_ci = _interval(model["csi"] - ref["csi"])
    n_event = int(obs.sum())
    status, why = verdict(n_event, pss_ci, diff_ci, best)
    row = {
        "n_dias": int(len(obs)),
        "n_dias_evento": n_event,
        "n_dias_alerta": int(fc.sum()),
        **sc,
        "pss_ic95": pss_ci,
        "csi_menos_ref_ic95": diff_ci,
        "melhor_referencia": best,
        "referencias": ref_sc,
        "veredito": status,
        "motivo": why,
    }
    return {
        **row,
        "texto": plain_reading(row, tipo),
        "detalhe": technical_detail(row),
    }


# --------------------------------------------------------------------------- #
# Payload
# --------------------------------------------------------------------------- #


def _iso(ts: pd.Timestamp) -> str:
    return f"{pd.Timestamp(ts):%Y-%m-%dT%H:%M}-03:00"


def _pt(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _ramp_note(row: dict | None, tipo: str | None = None) -> tuple[str, str]:
    """(confiança, nota) de uma rampa a partir da linha de teste do seu lead."""
    if not row:
        return (
            "informativo",
            "Sem teste com dados passados para este prazo: use só como informação.",
        )
    said = row.get("texto") or plain_reading(row, tipo)
    said = said[0].lower() + said[1:]
    if row["veredito"] == "acionavel":
        return "acionavel", f"No teste com dados passados, {said}"
    return (
        "informativo",
        f"Informativo. No teste com dados passados, {said} Não use para decidir.",
    )


def _with_texts(bt: dict) -> dict:
    """Cópia do teste com ``texto`` e ``detalhe`` em cada prazo (arquivos antigos
    não os têm). Não altera o original."""
    out = dict(bt)
    for tipo in RAMP_TYPES:
        leads = (bt.get(tipo) or {}).get("leads")
        if not leads:
            continue
        out[tipo] = {
            **bt[tipo],
            "leads": {
                k: {
                    **r,
                    "texto": r.get("texto") or plain_reading(r, tipo),
                    "detalhe": r.get("detalhe") or technical_detail(r),
                }
                for k, r in leads.items()
            },
        }
    return out


def _wind_note(row: dict | None, limit: float, ms: float) -> tuple[str, str]:
    if row and row.get("veredito") == "acionavel":
        return "acionavel", row["motivo"]
    seen = row.get("max_ms_historico") if row else None
    base = f"Informativo: o limiar de {_pt(limit, 0)} m/s"
    if seen is not None and seen < limit:
        return (
            "informativo",
            f"{base} nunca foi atingido nos dados de 2024 a 2026 (máximo previsto "
            f"{_pt(seen)} m/s): não dá para validar. O modelo não prevê rajadas.",
        )
    return (
        "informativo",
        f"{base} não foi validado no histórico. O modelo não prevê rajadas.",
    )


def events_payload(
    issue_date: pd.Timestamp,
    plants: dict[str, dict],
    backtest: dict,
    *,
    issued_at: str,
    retroactive: bool = False,
) -> dict:
    """Payload ``events_<D>.json``. Função pura: nada de disco nem de rede.

    ``plants[id]`` = ``{"name", "capacity_mw", "limits", "q50": DataFrame
    [lead_days, target_time, q50], "wind": DataFrame [lead_days, target_time,
    wind_ms] | None}``; ``backtest`` = o ``plants`` de ``wind_events_backtest.json``.
    """
    ratio = backtest["calibracao"]["razao_alerta"]
    out_plants = {}
    for pid, p in plants.items():
        cap, lim = p["capacity_mw"], p["limits"]
        bt = _with_texts(backtest["plants"].get(pid, {}))
        thr = ratio * lim["rampa_pct"] * cap
        events = []
        q50 = p["q50"].sort_values(["lead_days", "target_time"])
        for lead, rows in q50.groupby("lead_days"):
            if len(rows) != 24:
                continue  # dia incompleto: nunca alertar sobre buraco
            times = list(rows["target_time"])
            for e in ramp_events(rows["q50"].to_numpy(), thr):
                row = bt.get(e["tipo"], {}).get("leads", {}).get(str(lead))
                conf, note = _ramp_note(row, e["tipo"])
                events.append(
                    {
                        "tipo": e["tipo"],
                        "inicio": _iso(times[e["i0"]]),
                        "fim": _iso(times[e["i1"]]),
                        "lead_days": int(lead),
                        "data_alvo": f"{times[0]:%Y-%m-%d}",
                        "magnitude": round(e["mw"], 1),
                        "unidade": "MW",
                        "confianca": conf,
                        "nota": note,
                    }
                )
        wind = p.get("wind")
        if wind is not None:
            for lead, rows in wind.groupby("lead_days"):
                series = rows.set_index("target_time")["wind_ms"]
                for e in wind_events(
                    series, lim["vento_forte_ms"], lim["desligamento_ms"]
                ):
                    limit = lim[
                        (
                            "desligamento_ms"
                            if e["tipo"] == "risco_desligamento"
                            else "vento_forte_ms"
                        )
                    ]
                    conf, note = _wind_note(bt.get(e["tipo"]), limit, e["ms"])
                    events.append(
                        {
                            "tipo": e["tipo"],
                            "inicio": _iso(e["inicio"]),
                            "fim": _iso(e["fim"]),
                            "lead_days": int(lead),
                            "data_alvo": f"{e['inicio']:%Y-%m-%d}",
                            "magnitude": round(e["ms"], 1),
                            "unidade": "m/s",
                            "confianca": conf,
                            "nota": note,
                        }
                    )
        events.sort(key=lambda e: (e["inicio"], e["tipo"]))
        out_plants[pid] = {
            "nome": p["name"],
            "capacidade_mw": cap,
            "limiares": {
                "vento_forte_ms": lim["vento_forte_ms"],
                "desligamento_ms": lim["desligamento_ms"],
                "rampa_real_pct_capacidade": round(100 * lim["rampa_pct"], 1),
                "rampa_alerta_mw": round(thr, 1),
                "rampa_janela_h": SPAN_H,
            },
            "leads_com_previsao": sorted(int(k) for k in q50["lead_days"].unique()),
            "eventos": events,
            "backtest": bt,
        }
    return {
        "schema": SCHEMA,
        "issue_date": f"{pd.Timestamp(issue_date):%Y-%m-%d}",
        "emitido_em": issued_at,
        "retroativo": retroactive,
        "fuso": "UTC-3",
        "criterio": backtest["criterio"],
        "criterio_tecnico": backtest.get("criterio_tecnico"),
        "plants": out_plants,
    }
