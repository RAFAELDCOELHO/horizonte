#!/usr/bin/env python
"""Alerta de vento extremo e de rampa por usina eólica, D+1..D+6.

    PYTHONPATH=src:scripts python scripts/wind_events.py --stage evaluate
    PYTHONPATH=src:scripts python scripts/wind_events.py --stage issue

``evaluate``  backtest sem vazamento sobre as previsões out-of-sample do walk-forward
              por prazo (``data/processed/operational_d1_preds_plant_<id>_week_d<k>``,
              geradas por ``plants_week.py --stage evaluate``): POD / FAR / CSI / PSS
              das rampas contra o ONS, por prazo, com referências ingênuas
              (persistência, climatologia, "sempre alertar"); vento extremo: quantos
              eventos existem e o que aconteceu. Escreve
              ``data/operational/plants/wind_events_backtest.json`` e
              ``docs/results/wind_events.md``.
``issue``     no dia D (>= 13:00 BRT, depois do D+1 e da semana): lê a previsão
              horária emitida (``week_<D>.parquet``, ou só o D+1 se a semana faltou) e
              o vento do GFS que o modelo viu; escreve
              ``data/forecasts/plants/events/events_<D>.json`` uma vez (nunca
              reescreve) e atualiza ``latest.json``.

Critério (declarado antes de olhar o teste; nada é ajustado nele):

- rampa REAL: variação da geração > ``rampa_pct`` da capacidade em até 3 h
  (``config/wind_events.toml``); o dia tem o evento se alguma janela do dia passa.
- ALERTA: a previsão q50 (suavizada) passa ``razao * rampa_pct`` da capacidade; a
  razão sai da grade ``RATIOS`` pelo maior PSS agregado na VALIDAÇÃO 2024-10..12
  (alvos antes de 2025-01-01), nunca no teste (emissões >= 2025-01-01).
- ``acionavel`` por (usina, tipo, prazo) só se: >= ``MIN_EVENT_DAYS`` dias de
  evento real no teste, intervalo de 95 % do PSS > 0 e intervalo de 95 % de
  (CSI - CSI da melhor referência) > 0 (bootstrap em blocos de 7 dias). Senão
  ``informativo``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from forecast_plants import FORECAST_DIR, forecast_path
from operational_d1 import TEST_START
from plants_week import WEEK_DIR, week_path

from data.contracts import FORTALEZA_TZ
from data.io import write_text_atomic
from data.operational import issue_time
from data.plants import PLANT_CACHE_DIR, Plant, load_plant_series, load_plants
from data.sources.open_meteo import live_nwp_for_issue
from data.wind_events import (
    CONFIG,
    KMH_TO_MS,
    MIN_EVENT_DAYS,
    RAMP_TYPES,
    SPAN_H,
    events_payload,
    load_limits,
    ramp_events,
    score_lead,
    scores,
    wind_for_lead,
)

logger = logging.getLogger("wind_events")

PREDS = "data/processed/operational_d1_preds_plant_{}_week_d{}.parquet"
BACKTEST = PLANT_CACHE_DIR / "wind_events_backtest.json"  # committed: CI reads it
REPORT = Path("docs/results/wind_events.md")
OUT_DIR = FORECAST_DIR / "events"
LEADS = range(1, 7)
VALID_START = pd.Timestamp("2024-10-01")
RATIOS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
WIND_LEVELS_MS = (8, 10, 12, 13, 14)  # diagnóstico fixo, nada é escolhido a partir dele
TIMING_TOL_H = 3
CRITERION_TECH = (
    "Rampa real: variação da geração maior que rampa_pct da capacidade em até 3 h. "
    "Alerta: q50 prevista passa razao x rampa_pct (razão escolhida na validação "
    "2024-10..12, nunca no teste >= 2025-01-01). Acionável por prazo só com >= "
    f"{MIN_EVENT_DAYS} dias de evento real, intervalo de 95\u00a0% do PSS > 0 e "
    "intervalo de 95\u00a0% de (CSI - CSI da melhor referência simples) > 0; "
    "senão informativo."
)
CRITERION = (  # o que o site mostra ao leitor; o técnico vai em criterio_tecnico
    "Rampa real: a geração varia mais que o limite da usina (uma parte da "
    "capacidade) em até 3 horas. O aviso é emitido quando a previsão mediana passa "
    "uma fração desse limite; a fração foi escolhida com dados de outubro a "
    "dezembro de 2024, nunca com o teste (a partir de 01/01/2025). Por prazo, o "
    f"aviso só é confiável se houver pelo menos {MIN_EVENT_DAYS} dias com rampa "
    "real no teste, se ele superar o acaso e se superar a melhor regra simples "
    "(repetir o dia anterior, seguir o padrão histórico do mês ou avisar todos os "
    "dias). Senão, é apenas informativo."
)


# --------------------------------------------------------------------------- #
# evaluate
# --------------------------------------------------------------------------- #


def _matrix(preds: pd.DataFrame, col: str) -> pd.DataFrame:
    return preds.pivot(index="issue_date", columns="hour", values=col)


def lead_days_table(preds: pd.DataFrame, lead: int) -> pd.DataFrame:
    """Um dia-alvo por linha com ``y`` e ``q50`` (24 horas completas) e a emissão."""
    y, q = _matrix(preds, "y"), _matrix(preds, "q0.5")
    if y.shape[1] != 24:
        return pd.DataFrame(columns=["issue_date", "target_date", "y", "q"])
    ok = y.notna().all(axis=1) & q.notna().all(axis=1)
    y, q = y[ok], q[ok]
    return pd.DataFrame(
        {
            "issue_date": y.index,
            "target_date": y.index + pd.Timedelta(days=lead),
            "y": list(y.to_numpy()),
            "q": list(q.to_numpy()),
        }
    )


def _day_events(mat: list[np.ndarray], thr: float) -> list[dict[str, dict]]:
    """Por dia, o maior evento de cada tipo: ``{tipo: {i0, mw}}``."""
    out = []
    for day in mat:
        best: dict[str, dict] = {}
        for e in ramp_events(day, thr):
            if e["tipo"] not in best or e["mw"] > best[e["tipo"]]["mw"]:
                best[e["tipo"]] = e
        out.append(best)
    return out


def observed_days(gen: pd.Series, thr: float) -> dict[pd.Timestamp, dict[str, dict]]:
    """Eventos reais por dia completo do ONS (referências e histórico)."""
    g = gen.asfreq("1h")
    frame = pd.DataFrame(
        {"day": g.index.tz_localize(None).normalize(), "hour": g.index.hour, "v": g}
    ).pivot(index="day", columns="hour", values="v")
    frame = frame[frame.notna().all(axis=1)] if frame.shape[1] == 24 else frame.iloc[:0]
    return dict(zip(frame.index, _day_events(list(frame.to_numpy()), thr), strict=True))


def _flags(events: list[dict[str, dict]], tipo: str) -> np.ndarray:
    return np.array([tipo in e for e in events], bool)


def _starts(events: list[dict[str, dict]], tipo: str) -> np.ndarray:
    return np.array([e[tipo]["i0"] if tipo in e else np.nan for e in events], float)


def _split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(validação, teste): validação só com alvos antes do início do teste."""
    valid = table[
        (table["issue_date"] >= VALID_START) & (table["target_date"] < TEST_START)
    ]
    return valid, table[table["issue_date"] >= TEST_START]


def pick_ratio(counts: dict[float, dict[str, int]]) -> float:
    """Razão com maior PSS (POD - POFD) agregado na validação (empate: a maior).

    PSS e não CSI: o CSI sobe sempre que se alerta mais (premia o "sempre alertar").
    """
    return max(counts, key=lambda r: (scores(counts[r])["pss"] or -1.0, r))


def evaluate_ramps(
    plants: list[Plant], limits: dict[str, dict], gens: dict[str, pd.Series]
) -> tuple[float, dict, dict]:
    """(razão, grade de validação, linhas por usina/tipo/prazo)."""
    tables = {}
    for p in plants:
        for k in LEADS:
            raw = pd.read_parquet(PREDS.format(p.id, k))
            tables[p.id, k] = lead_days_table(raw, k)
    # 1) razão do alerta na validação
    grid = {r: dict.fromkeys("hmfc", 0) for r in RATIOS}
    for p in plants:
        thr = limits[p.id]["rampa_pct"] * p.capacity_mw
        for k in LEADS:
            valid, _ = _split(tables[p.id, k])
            obs = _day_events(list(valid["y"]), thr)
            for r in RATIOS:
                fc = _day_events(list(valid["q"]), r * thr)
                for tipo in RAMP_TYPES:
                    t = _conting(_flags(obs, tipo), _flags(fc, tipo))
                    for key in t:
                        grid[r][key] += t[key]
    ratio = pick_ratio(grid)
    # 2) teste
    rows: dict = {}
    for p in plants:
        thr = limits[p.id]["rampa_pct"] * p.capacity_mw
        hist = observed_days(gens[p.id], thr)
        pre = {d: e for d, e in hist.items() if d < TEST_START}
        for tipo in RAMP_TYPES:
            freq = pd.Series([tipo in e for e in pre.values()], index=list(pre))
            overall = freq.mean()
            by_month = freq.groupby(freq.index.month).mean()
            rows.setdefault(p.id, {})[tipo] = {"leads": {}}
            for k in LEADS:
                _, test = _split(tables[p.id, k])
                obs = _day_events(list(test["y"]), thr)
                fc = _day_events(list(test["q"]), ratio * thr)
                persist_days = test["issue_date"] - pd.Timedelta(days=1)
                have = persist_days.isin(list(hist)).to_numpy()
                o, f = _flags(obs, tipo)[have], _flags(fc, tipo)[have]
                pers = np.array([tipo in hist[d] for d in persist_days[have]], bool)
                month = test["target_date"].dt.month[have]
                clim = (month.map(by_month).fillna(0) >= overall).to_numpy()
                row = score_lead(
                    o,
                    f,
                    {
                        "persistencia": pers,
                        "climatologia": clim,
                        "sempre": np.ones_like(o),
                    },
                    tipo,
                )
                ts, fs = _starts(obs, tipo)[have], _starts(fc, tipo)[have]
                hit = o & f
                row["acerto_horario"] = (
                    float((np.abs(ts[hit] - fs[hit]) <= TIMING_TOL_H).mean())
                    if hit.any()
                    else None
                )
                rows[p.id][tipo]["leads"][str(k)] = row
            lead1 = rows[p.id][tipo]["leads"]["1"]
            rows[p.id][tipo]["veredito"] = lead1["veredito"]
            rows[p.id][tipo]["leads_acionaveis"] = [
                int(k)
                for k, r in rows[p.id][tipo]["leads"].items()
                if r["veredito"] == "acionavel"
            ]
    return ratio, {str(r): c for r, c in grid.items()}, rows


def _conting(obs: np.ndarray, fc: np.ndarray) -> dict[str, int]:
    from data.wind_events import contingency

    return contingency(obs, fc)


def evaluate_wind(plant: Plant, limits: dict, gen: pd.Series) -> dict:
    """Eventos de vento no NWP 2024-26 e o que aconteceu com a geração."""
    raw = pd.read_parquet(PREDS.format(plant.id, 1))
    col = f"nwp_wind_speed_100m_{plant.id}"
    wind = (raw.set_index("target_time")[col].astype(float) * KMH_TO_MS).sort_index()
    wind = wind[~wind.index.duplicated()]
    g = gen.reindex(wind.index)
    cf = g / plant.capacity_mw
    nxt = pd.concat([gen.shift(-j) - gen for j in range(1, SPAN_H + 1)], axis=1)
    drop = (nxt.min(axis=1) <= -limits["rampa_pct"] * plant.capacity_mw).reindex(
        wind.index
    )
    out: dict = {
        "max_ms_historico": float(wind.max()),
        "horas_historico": int(wind.notna().sum()),
        "desde": f"{wind.index.min():%Y-%m-%d}",
        "ate": f"{wind.index.max():%Y-%m-%d}",
        "taxa_base_queda_3h": float(drop.mean()),
    }
    ref = cf[(wind >= 10) & (wind < 12)].mean()
    for tipo, key in (
        ("vento_forte", "vento_forte_ms"),
        ("risco_desligamento", "desligamento_ms"),
    ):
        lim = limits[key]
        hot = wind >= lim
        n_days = int(hot.groupby(wind.index.normalize()).any().sum())
        cf_hot = float(cf[hot].mean()) if hot.any() else None
        confirms = (
            n_days >= MIN_EVENT_DAYS and cf_hot is not None and cf_hot <= 0.5 * ref
        )
        out[tipo] = {
            "limiar_ms": lim,
            "horas": int(hot.sum()),
            "dias": n_days,
            "max_ms_historico": out["max_ms_historico"],
            "fc_medio_no_evento": cf_hot,
            "veredito": "acionavel" if confirms else "informativo",
            "motivo": (
                "geração cai no evento"
                if confirms
                else (
                    "limiar nunca atingido no NWP 2024-26"
                    if not hot.any()
                    else f"{n_days} dias de evento: sem confirmação de queda"
                )
            ),
        }
    out["diagnostico"] = [
        {
            "nivel_ms": lv,
            "horas": int((wind >= lv).sum()),
            "fc_medio": (float(cf[wind >= lv].mean()) if (wind >= lv).any() else None),
            "p_queda_3h": (
                float(drop[wind >= lv].mean()) if (wind >= lv).any() else None
            ),
        }
        for lv in WIND_LEVELS_MS
    ]
    out["fc_medio_ref_10_12ms"] = float(ref)
    return out


def stage_evaluate(config: Path = CONFIG, only: list[str] | None = None) -> dict:
    plants = [p for p in load_plants(ids=only) if p.tech == "eol"]
    limits = {p.id: load_limits(p.id, config) for p in plants}
    gens = {p.id: load_plant_series(p) for p in plants}
    ratio, grid, ramps = evaluate_ramps(plants, limits, gens)
    result = {
        "schema": "wind_events_backtest/1",
        "criterio": CRITERION,
        "criterio_tecnico": CRITERION_TECH,
        "periodo_teste": f"emissões de {TEST_START:%Y-%m-%d} em diante",
        "calibracao": {
            "janela": "emissões 2024-10-01 a 2024-12-31, alvos antes de 2025-01-01",
            "razao_alerta": ratio,
            "grade_contingencia": grid,
        },
        "plants": {},
    }
    for p in plants:
        wind = evaluate_wind(p, limits[p.id], gens[p.id])
        result["plants"][p.id] = {
            **ramps[p.id],
            "vento_forte": wind["vento_forte"],
            "risco_desligamento": wind["risco_desligamento"],
            "diagnostico_vento": {
                k: wind[k]
                for k in (
                    "diagnostico",
                    "fc_medio_ref_10_12ms",
                    "max_ms_historico",
                    "desde",
                    "ate",
                    "taxa_base_queda_3h",
                )
            },
            "limiares": limits[p.id],
        }
    BACKTEST.parent.mkdir(parents=True, exist_ok=True)
    BACKTEST.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render(result, {p.id: p for p in plants}), encoding="utf-8")
    return result


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f} %"


def render(result: dict, plants: dict[str, Plant]) -> str:
    cal = result["calibracao"]
    lines = [
        "# Alerta de vento extremo e de rampa (D+1..D+6)",
        "",
        "Gerado por `scripts/wind_events.py --stage evaluate`.",
        "",
        "## Critério (declarado antes do teste)",
        "",
        CRITERION_TECH,
        "",
        f"Teste: {result['periodo_teste']}. Previsões: walk-forward fora da amostra "
        "por prazo (as mesmas do relatório da semana). Dia-alvo completo (24 h) "
        "apenas. Referências: **persistência** (o dia D-1, último conhecido na "
        "emissão, teve o evento), **climatologia** (mês com frequência de evento "
        "em 2024 >= média do ano), **sempre** (alertar todo dia).",
        "",
        "## Calibração do alerta (validação, sem o teste)",
        "",
        f"Razão escolhida: **{cal['razao_alerta']:g}** x rampa real. "
        f"Grade ({cal['janela']}):",
        "",
        "| razão | acertos | perdas | falsos alarmes | sem alerta nem rampa | PSS |",
        "|---|---|---|---|---|---|",
    ]
    for r, c in cal["grade_contingencia"].items():
        lines.append(
            f"| {r} | {c['h']} | {c['m']} | {c['f']} | {c['c']} | "
            f"{_f(scores(c)['pss'])} |"
        )
    for pid, p in result["plants"].items():
        lim = p["limiares"]
        alert_mw = cal["razao_alerta"] * lim["rampa_pct"] * plants[pid].capacity_mw
        lines += [
            "",
            f"## {plants[pid].name} ({plants[pid].capacity_mw:g} MW)",
            "",
            f"Rampa real: > {100 * lim['rampa_pct']:.0f} % da capacidade "
            f"({lim['rampa_pct'] * plants[pid].capacity_mw:.1f} MW) em até 3 h. "
            f"Alerta sobre a q50: > {alert_mw:.1f} MW.",
            "",
            "| tipo | prazo | dias | dias com rampa real | POD | FAR | CSI | "
            "CSI persist. | CSI clim. | CSI sempre | PSS (intervalo de 95\u00a0%) | "
            "horário ±3 h | veredito |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for tipo in RAMP_TYPES:
            for k, r in p[tipo]["leads"].items():
                ref = r["referencias"]
                ic = r["pss_ic95"]
                pss = (
                    "—"
                    if r["pss"] is None
                    else (
                        f"{r['pss']:.2f} ({ic[0]:.2f}; {ic[1]:.2f})"
                        if ic
                        else f"{r['pss']:.2f}"
                    )
                )
                lines.append(
                    f"| {tipo} | D+{k} | {r['n_dias']} | {r['n_dias_evento']} | "
                    f"{_pct(r['pod'])} | {_pct(r['far'])} | {_f(r['csi'])} | "
                    f"{_f(ref['persistencia']['csi'])} | "
                    f"{_f(ref['climatologia']['csi'])} | "
                    f"{_f(ref['sempre']['csi'])} | {pss} | "
                    f"{_pct(r['acerto_horario'])} | **{r['veredito']}** |"
                )
        lines += ["", "### Vento extremo", ""]
        diag = p["diagnostico_vento"]
        for tipo in ("vento_forte", "risco_desligamento"):
            w = p[tipo]
            lines.append(
                f"- `{tipo}` (>= {w['limiar_ms']:g} m/s a 100 m): {w['horas']} h em "
                f"{w['dias']} dias; máximo previsto no NWP "
                f"{diag['max_ms_historico']:.1f} m/s "
                f"({diag['desde']} a {diag['ate']}). Veredito **{w['veredito']}** "
                f"({w['motivo']})."
            )
        lines += [
            "",
            "Diagnóstico exploratório (níveis fixos; nada foi escolhido dele): "
            "fator de capacidade médio com vento previsto 10-12 m/s = "
            f"{diag['fc_medio_ref_10_12ms']:.2f}; taxa-base de queda >= rampa "
            "real em 3 h = "
            f"{_pct(diag['taxa_base_queda_3h'])}.",
            "",
            "| vento previsto >= (m/s) | horas | fator de capacidade médio | "
            "P(queda real em 3 h) |",
            "|---|---|---|---|",
        ]
        for d in diag["diagnostico"]:
            lines.append(
                f"| {d['nivel_ms']} | {d['horas']} | {_f(d['fc_medio'])} | "
                f"{_pct(d['p_queda_3h'])} |"
            )
    lines += _reading(result)
    return "\n".join(lines) + "\n"


def _reading(result: dict) -> list[str]:
    """Veredito agregado e limites do teste (os números vêm do backtest)."""
    out = ["", "## Leitura", ""]
    n_combo = len(result["plants"]) * len(LEADS)
    for tipo in RAMP_TYPES:
        rows = [r for p in result["plants"].values() for r in p[tipo]["leads"].values()]
        chance = sum(1 for r in rows if r["pss_ic95"] and r["pss_ic95"][0] > 0)
        ref = sum(
            1
            for r in rows
            if r["csi_menos_ref_ic95"] and r["csi_menos_ref_ic95"][0] > 0
        )
        ok = sum(r["veredito"] == "acionavel" for r in rows)
        out.append(
            f"- `{tipo}`: supera o acaso (intervalo de 95\u00a0% do PSS > 0) em "
            f"{chance} de {n_combo} combinações usina x prazo; supera a melhor "
            f"referência simples em CSI em {ref}; **acionável em {ok}**."
        )
    out += [
        "- `vento_forte` e `risco_desligamento`: veredito por usina na seção "
        "acima. Sem rajada: o NWP só tem a média horária a 100 m.",
        "",
        "Limites do teste:",
        "",
        "- A rampa real inclui cortes do ONS (restrição de operação): a queda "
        "súbita por corte não vem do vento e o modelo não a antecipa.",
        "- A q50 é suavizada; por isso o alerta dispara com uma fração da rampa "
        "real (razão da calibração) e acumula falsos alarmes.",
        "- Referências usam só o que se sabia na emissão (dia D-1; 2024). A "
        "climatologia é forte porque a rampa é sazonal.",
        "- Calibração: a primeira versão escolhia a razão pelo CSI numa grade "
        "0,5-1,0 e caiu na borda; a versão final usa o PSS numa grade 0,2-1,0, "
        "ainda só na validação. Os números de teste da primeira versão foram "
        "vistos antes dessa troca.",
        "- Duas usinas na mesma célula do GFS (mesmo vento previsto) e ~21 meses "
        "de teste: poucos eventos independentes de vento extremo (nenhum).",
        "- Limiares de vento (20 e 25 m/s) são padrões, não o cut-out do "
        "fabricante. O diagnóstico exploratório acima não os altera.",
    ]
    return out


def _f(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


# --------------------------------------------------------------------------- #
# issue
# --------------------------------------------------------------------------- #


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=FORTALEZA_TZ)


def load_q50(day: pd.Timestamp, week_dir: Path, official_dir: Path) -> pd.DataFrame:
    """q50 horária emitida (``plant_id, lead_days, target_time, q50``)."""
    wk = week_path(day, week_dir)
    if wk.exists():
        df = pd.read_parquet(wk)
    else:
        off = forecast_path(day, official_dir)
        if not off.exists():
            raise SystemExit(f"{off} ausente: emita o D+1 por usina antes dos alertas")
        logger.warning("%s ausente: alertas só do D+1", wk)
        df = pd.read_parquet(off).assign(lead_days=1)
    return df[["plant_id", "lead_days", "target_time", "q50"]]


def write_once(path: Path, payload: dict) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    except FileExistsError:
        return False
    return True


def update_latest(directory: Path, payload: dict) -> None:
    latest = directory / "latest.json"
    if (
        not latest.exists()
        or json.loads(latest.read_text())["issue_date"] <= payload["issue_date"]
    ):
        write_text_atomic(
            latest, json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
        )


def run(
    day: pd.Timestamp,
    plants: list[Plant],
    directory: Path = OUT_DIR,
    *,
    week_dir: Path = WEEK_DIR,
    official_dir: Path = FORECAST_DIR,
    backtest_path: Path = BACKTEST,
    config: Path = CONFIG,
) -> dict:
    path = directory / f"events_{day:%Y-%m-%d}.json"
    if path.exists():  # travado: nunca reemitido
        logger.info("%s já emitido", path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        update_latest(directory, payload)
        return payload
    if not backtest_path.exists():
        raise SystemExit(f"{backtest_path} ausente: rode --stage evaluate")
    backtest = json.loads(backtest_path.read_text(encoding="utf-8"))
    # the criterion is wording, not a result: older backtest files get the new text
    backtest |= {"criterio": CRITERION, "criterio_tecnico": CRITERION_TECH}
    plants = [p for p in plants if p.tech == "eol" and p.id in backtest["plants"]]
    if not plants:
        raise SystemExit("nenhuma usina eólica com backtest")
    q50 = load_q50(day, week_dir, official_dir)
    leads = sorted(int(k) for k in q50["lead_days"].unique())
    issue = issue_time(day)
    nwp = live_nwp_for_issue(
        [p.location for p in plants], issue, lead_days=tuple(leads)
    )
    now = _now()
    data = {}
    for p in plants:
        wind = pd.concat(
            [
                wind_for_lead(nwp, p.id, day, k, issue)
                .rename_axis("target_time")
                .reset_index()
                .assign(lead_days=k)
                for k in leads
            ],
            ignore_index=True,
        )
        data[p.id] = {
            "name": p.name,
            "capacity_mw": p.capacity_mw,
            "limits": load_limits(p.id, config),
            "q50": q50[q50["plant_id"] == p.id],
            "wind": wind,
        }
    start = (day + pd.Timedelta(days=1)).tz_localize(FORTALEZA_TZ)
    payload = events_payload(
        day,
        data,
        backtest,
        issued_at=pd.Timestamp.now(tz="UTC").isoformat(),
        retroactive=bool(now >= start),
    )
    if not write_once(path, payload):  # perdeu a corrida
        payload = json.loads(path.read_text(encoding="utf-8"))
    update_latest(directory, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("evaluate", "issue"), required=True)
    ap.add_argument("--date", help="dia de emissão D (padrão: hoje, UTC-3)")
    ap.add_argument("--plant", action="append")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--week-dir", type=Path, default=WEEK_DIR, help="replay da semana")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.stage == "evaluate":
        result = stage_evaluate(args.config, args.plant)
        print(f"razão do alerta: {result['calibracao']['razao_alerta']}")
        for pid, p in result["plants"].items():
            for tipo in (*RAMP_TYPES, "vento_forte", "risco_desligamento"):
                print(
                    pid, tipo, p[tipo]["veredito"], p[tipo].get("leads_acionaveis", "")
                )
        return 0
    day = pd.Timestamp(args.date) if args.date else _now().tz_localize(None).normalize()
    payload = run(
        day,
        load_plants(ids=args.plant),
        args.out,
        week_dir=args.week_dir,
        config=args.config,
    )
    for pid, p in payload["plants"].items():
        print(pid, len(p["eventos"]), "eventos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
