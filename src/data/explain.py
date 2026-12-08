"""Por que essa previsão: vento, rosa dos ventos, variáveis-chave e frase.

Funções puras.

Tudo parte de números já emitidos ou do NWP que o modelo viu; a frase só afirma o que
esses números mostram. Horas são o rótulo de início da hora ONS, em UTC-3.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

SCHEMA = "forecast_explain/1"
SECTORS = "N NNE NE ENE L ESE SE SSE S SSO SO OSO O ONO NO NNO".split()
SECTOR_NAMES = (
    "norte nor-nordeste nordeste lés-nordeste leste lés-sudeste sudeste "
    "su-sudeste sul su-sudoeste sudoeste oés-sudoeste oeste oés-noroeste noroeste "
    "nor-noroeste"
).split()  # setor = de onde o vento sopra
SMALL_CHANGE_PCT = 10.0  # abaixo disso a geração é "parecida"
WIND_DROP_MIN_MS = 2.0
WIND_DROP_MIN_REL = 0.20
WIND_WINDOW_H = 8
WIND_MEAN_MIN_REL = 0.10
TOP_VARS = 4
PCT_DIGITS = 2  # casas de variacao_pct; a frase arredonda deste mesmo valor

_LABELS = (  # (prefixo do nome da feature, rótulo legível); o primeiro que casar
    ("nwp_wind_speed_100m", "Vento previsto a 100 m"),
    ("nwp_shortwave_radiation", "Radiação solar prevista"),
    ("nwp_cloud_cover", "Nuvens previstas"),
    ("nwp_temperature_2m", "Temperatura prevista"),
    ("clearsky_ghi", "Posição do sol (céu limpo)"),
    ("hour", "Hora do dia"),
    ("doy_", "Época do ano"),
    ("dow", "Dia da semana"),
    ("hol_today", "Feriado"),
    ("last_obs", "Geração na última hora conhecida"),
    ("mean_24h", "Geração média de ontem"),
    ("same_hour_d1", "Geração de ontem nesta hora"),
    ("same_hour_d7", "Geração de 7 dias atrás nesta hora"),
    ("kt_d1", "Claridade de ontem"),
    ("scale", "Porte da usina (máximo de 12 meses)"),
    ("enso_", "El Niño / La Niña (defasado)"),
)


def feature_label(name: str) -> str:
    # IFS / ICON / AIFS copies of an NWP variable read as the same variable
    name = re.sub(r"^nwp_(?:ifs|icon|aifs)_", "nwp_", name)
    for prefix, label in _LABELS:
        if name.startswith(prefix):
            return label
    return name


def _pt(x: float, digits: int = 0) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _pct(x: float) -> str:
    """Percentage as the page shows it: whole number, .5 away from zero, nbsp + %."""
    return f"{math.floor(abs(x) + 0.5)}\u00a0%"


def _mwh(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".") + " MWh"


def sector_of(deg: float) -> int:
    return int(((deg + 11.25) % 360) // 22.5)


def wind_rose(direction_deg: Any) -> dict | None:
    """Frequência das horas por setor (16) e o setor predominante; ``None`` sem dado."""
    d = np.asarray(direction_deg, float)
    d = d[~np.isnan(d)]
    if not len(d):
        return None
    counts = np.bincount([sector_of(x) for x in d], minlength=16)
    sectors = [
        {
            "setor": SECTORS[i],
            "graus": round(i * 22.5, 1),
            "horas": int(c),
            "pct": round(100 * c / len(d), 1),
        }
        for i, c in enumerate(counts)
    ]
    top = int(np.argmax(counts))
    return {
        "setores": 16,
        "horas_com_dado": int(len(d)),
        "frequencia": sectors,
        "predominante": {
            "setor": SECTORS[top],
            "nome": SECTOR_NAMES[top],
            "pct": sectors[top]["pct"],
        },
    }


def shap_summary(
    contrib_mw: np.ndarray, features: list[str], top: int = TOP_VARS
) -> list[dict]:
    """Variáveis que mais pesam no q50 do dia: SHAP em MW, agrupado por nome legível.

    ``contrib_mw`` é (24 horas x variáveis), já em MW. ``impacto_mw`` é a média do
    valor absoluto ao longo do dia; ``efeito_medio_mw`` a média com sinal (positivo
    puxa a geração para cima em relação à média do modelo).
    """
    groups: dict[str, np.ndarray] = {}
    for i, name in enumerate(features):
        label = feature_label(name)
        groups[label] = groups.get(label, 0.0) + contrib_mw[:, i]
    rows: list[dict[str, Any]] = [
        {
            "nome": label,
            "impacto_mw": round(float(np.abs(v).mean()), 2),
            "efeito_medio_mw": round(float(v.mean()), 2),
        }
        for label, v in groups.items()
    ]
    rows.sort(key=lambda r: -r["impacto_mw"])
    for r in rows:
        mean = r["efeito_medio_mw"]
        r["efeito"] = (
            "neutro" if abs(mean) < 0.05 else "aumenta" if mean > 0 else "reduz"
        )
    return rows[:top]


def _period(hour: float) -> str:
    if hour < 6:
        return "de madrugada"
    if hour < 12:
        return "de manhã"
    return "à tarde" if hour < 18 else "à noite"


def _wind_swing(
    wind: np.ndarray, q50: np.ndarray, capacity: float, falling: bool
) -> tuple[int, int] | None:
    """Maior queda (ou subida) do vento em até 8 h que a geração também acompanha."""
    best, pair = 0.0, None
    for i in range(24):
        for j in range(i + 1, min(i + WIND_WINDOW_H, 23) + 1):
            if np.isnan(wind[i]) or np.isnan(wind[j]):
                continue
            change = (wind[i] - wind[j]) if falling else (wind[j] - wind[i])
            tighter = (
                pair is not None
                and abs(change - best) < 1e-9
                and j - i < (pair[1] - pair[0])
            )
            if change > best + 1e-9 or tighter:  # ties: the shortest window
                best, pair = max(change, best), (i, j)
    if pair is None:
        return None
    i, j = pair
    if best < WIND_DROP_MIN_MS or best < WIND_DROP_MIN_REL * max(wind[i], wind[j]):
        return None
    moved = (q50[i] - q50[j]) if falling else (q50[j] - q50[i])
    return pair if moved >= 0.05 * capacity else None  # a geração prevista confirma


def summary_sentence(
    q50: np.ndarray,
    wind: np.ndarray | None,
    ref_kind: str | None,
    ref_mwh: float | None,
    ref_wind_mean: float | None,
    capacity: float,
    top_vars: list | None = None,
    when: str = "Amanhã",
) -> str:
    """Frase-resumo por regras. Só afirma o que os números mostram.

    ``when`` abre a frase. O payload novo passa a data do dia previsto ("Em 16/10"):
    a página troca esse começo por "hoje"/"amanhã"/"ontem" conforme o dia em que
    é vista, então a frase não envelhece.
    """
    q = np.asarray(q50, float)
    energy = float(q.sum())
    word = {"hoje_previsto": "hoje", "ontem_realizado": "ontem"}.get(ref_kind or "")
    if word is None or not ref_mwh or ref_mwh <= 0:
        text = f"{when} deve gerar cerca de {_mwh(energy)}."
    else:
        pct = round(float(100 * (energy / ref_mwh - 1)), PCT_DIGITS)  # = variacao_pct
        if abs(pct) < SMALL_CHANGE_PCT:
            text = (
                f"{when} deve gerar cerca de {_mwh(energy)}, parecido com {word} "
                f"({'+' if pct >= 0 else '-'}{_pct(pct)})."
            )
        else:
            falling = pct < 0
            text = f"{when} deve gerar {_pct(pct)} {'menos' if falling else 'mais'}"
            text += f" que {word}"
            w = None if wind is None else np.asarray(wind, float)
            swing = None if w is None else _wind_swing(w, q, capacity, falling)
            if w is not None and swing is not None:
                i, j = swing
                text += (
                    f", porque o vento {'cai' if falling else 'sobe'} "
                    f"{_period((i + j) / 2)} (de {_pt(w[i])} para {_pt(w[j])} m/s "
                    f"entre {i}h e {j}h)"
                )
            elif w is not None and ref_wind_mean and not np.isnan(w).all():
                mean = float(np.nanmean(w))
                dw = mean / ref_wind_mean - 1
                if abs(dw) >= WIND_MEAN_MIN_REL and (dw < 0) == falling:
                    text += (
                        f", porque o vento médio fica mais "
                        f"{'fraco' if dw < 0 else 'forte'}: "
                        f"{_pt(mean, 1)} m/s contra {_pt(ref_wind_mean, 1)} m/s"
                    )
            text += "."
    if top_vars:
        names = [v["nome"].lower() for v in top_vars[:3]]
        text += " Pesam mais na previsão: " + ", ".join(names) + "."
    return text


def _maybe(x: float | None, digits: int = 1) -> float | None:
    return None if x is None or np.isnan(x) else round(float(x), digits)


def explain_payload(
    issue_date: pd.Timestamp,
    plants: dict[str, dict],
    *,
    issued_at: str,
    retroactive: bool = False,
    warnings: list[str] | None = None,
) -> dict:
    """Payload ``explain_<D>.json``. Função pura: nada de disco nem de rede.

    ``plants[id]`` = ``{"name", "capacity_mw", "target_times", "q50" (24),
    "wind_ms" (24 | None), "wind_older_run" (24 bool, opcional: hora cujo vento veio
    da rodada mais antiga que a emissão usou), "wind_dir" (24 | None), "ref":
    {"kind", "date", "mwh", "wind_ms" (24 | None)} | None, "realized_yesterday_mwh",
    "contrib_mw" (24 x n | None), "features", "recon_max_err_mw"}``.
    """
    out = {}
    for pid, p in plants.items():
        q50 = np.asarray(p["q50"], float)
        times = pd.DatetimeIndex(p["target_times"])
        wind = None if p.get("wind_ms") is None else np.asarray(p["wind_ms"], float)
        wdir = None if p.get("wind_dir") is None else np.asarray(p["wind_dir"], float)
        older = p.get("wind_older_run")
        has_wind = wind is not None and not np.isnan(wind).all()
        ref = p.get("ref") or {}
        ref_wind = ref.get("wind_ms")
        ref_mean = (
            float(np.nanmean(ref_wind))
            if ref_wind is not None and not np.isnan(ref_wind).all()
            else None
        )
        wind_mean = float(np.nanmean(wind)) if has_wind and wind is not None else None
        peak = int(np.nanargmax(q50))  # argmax would pick a NaN hour as the peak
        e = float(q50.sum())
        top = (
            shap_summary(np.asarray(p["contrib_mw"]), p["features"])
            if p.get("contrib_mw") is not None
            else []
        )
        hours = []
        for i, t in enumerate(times):
            d = None if wdir is None else float(wdir[i])
            deg = None if d is None or math.isnan(d) else d
            hour = {
                "hora": int(t.hour),
                "q50_mw": round(float(q50[i]), 1),
                "vento_ms": None if wind is None else _maybe(wind[i]),
                "dir_graus": None if deg is None else round(deg),
                "dir": None if deg is None else SECTORS[sector_of(deg)],
            }
            if older is not None and older[i]:  # aditivo: ausente = programada
                hour["vento_rodada_antiga"] = True
            hours.append(hour)
        out[pid] = {
            "nome": p["name"],
            "capacidade_mw": p["capacity_mw"],
            "data_alvo": f"{times[0]:%Y-%m-%d}",
            "geracao": {
                "amanha_mwh": round(e, 1),
                "pico_mw": round(float(q50[peak]), 1),
                "hora_pico": int(times[peak].hour),
            },
            "vento": {
                "fonte": (
                    "GFS (modelo meteorológico global americano, via Open-Meteo), "
                    "média horária a 100 m"
                ),
                "media_ms": _maybe(wind_mean),
                "max_ms": _maybe(float(np.nanmax(wind))) if has_wind else None,
                "min_ms": _maybe(float(np.nanmin(wind))) if has_wind else None,
            },
            "horas": hours,
            "rosa": wind_rose(wdir) if wdir is not None else None,
            "comparacao": {
                "referencia": ref.get("kind"),
                "data_ref": ref.get("date"),
                "ref_mwh": _maybe(ref.get("mwh")),
                "variacao_pct": (
                    _maybe(100 * (e / ref["mwh"] - 1), PCT_DIGITS)
                    if ref.get("mwh")
                    else None
                ),
                "vento_ref_medio_ms": _maybe(ref_mean),
                "vento_variacao_pct": (
                    _maybe(100 * (wind_mean / ref_mean - 1))
                    if wind_mean is not None and ref_mean
                    else None
                ),
                "ontem_realizado_mwh": _maybe(p.get("realized_yesterday_mwh")),
            },
            "variaveis": top,
            "reconstrucao_erro_max_mw": _maybe(p.get("recon_max_err_mw"), 4),
            "frase": summary_sentence(
                q50,
                wind if has_wind else None,
                ref.get("kind"),
                ref.get("mwh"),
                ref_mean,
                p["capacity_mw"],
                top,
                when=f"Em {pd.Timestamp(issue_date) + pd.Timedelta(days=1):%d/%m}",
            ),
        }
    return {
        "schema": SCHEMA,
        "issue_date": f"{pd.Timestamp(issue_date):%Y-%m-%d}",
        "emitido_em": issued_at,
        "retroativo": retroactive,
        "fuso": "UTC-3",
        "avisos": warnings or [],
        "plants": out,
    }
