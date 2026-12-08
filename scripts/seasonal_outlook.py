#!/usr/bin/env python
"""ENSO-conditioned seasonal (1-3 month) CF outlook for NE wind and solar.

Writes ``data/forecasts/seasonal/outlook_<YYYY-MM>.json`` (idempotent: same data
and issue date give byte-identical output) and ``docs/results/seasonal_outlook.md``.

    PYTHONPATH=src:scripts python scripts/seasonal_outlook.py [--issue 2026-10-13]
"""

# ruff: noqa: E501  (report text is Portuguese prose and markdown tables)
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data.contracts import FORTALEZA_TZ
from data.io import write_text_atomic
from data.sources.aneel_siga import ne_capacity_mw
from data.sources.enso import fetch_oni
from models.seasonal import TECHS, monthly_cf, outlook, skill_table

HOURLY = Path("data/operational/ons_hourly.parquet")
ONI_CACHE = Path("data/operational/oni.parquet")
OUT_DIR = Path("data/forecasts/seasonal")
DOC = Path("docs/results/seasonal_outlook.md")
NAME = {"sol": "Solar", "eol": "Eólica"}


def _fmt_skill(skill: pd.DataFrame) -> str:
    lines = [
        "| Tecnologia | Horizonte | n | MAE clim | MAE ENSO | RMSE clim | RMSE ENSO "
        "| CRPS clim | CRPS ENSO | CRPSS | ΔCRPS médio por ano [IC95%] | Anos ENSO melhor "
        "| Cobertura 10-90 (clim / ENSO) | Inclinação (CF/°C) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (tech, h), r in skill.iterrows():
        lines.append(
            f"| {NAME[tech]} | {h} m | {r['n']:.0f} | {r['mae_clim']:.4f} | {r['mae_enso']:.4f} "
            f"| {r['rmse_clim']:.4f} | {r['rmse_enso']:.4f} | {r['crps_clim']:.4f} "
            f"| {r['crps_enso']:.4f} | {r['crpss']:+.1%} "
            f"| {r['crps_diff_mean']:+.4f} [{r['crps_diff_lo']:+.4f}, {r['crps_diff_hi']:+.4f}] "
            f"| {r['years_enso_better']:.0f}/{r['years']:.0f} "
            f"| {r['cover80_clim']:.0%} / {r['cover80_enso']:.0%} | {r['slope']:+.4f} |"
        )
    return "\n".join(lines)


def _verdict(skill: pd.DataFrame) -> str:
    sig = skill[skill["enso_significant"]]
    if sig.empty:
        best = skill["crpss"].max()
        return (
            "**O ENSO não ajuda de forma estatisticamente demonstrável**: em nenhuma combinação "
            "tecnologia x horizonte o ganho de CRPS sobre a climatologia tem IC95% (entre anos) "
            f"inteiramente abaixo de zero (melhor CRPSS = {best:+.1%}). "
            "A perspectiva entregue é a climatologia do mês com faixa 10-90%."
        )
    keys = ", ".join(f"{NAME[t]} {h}m" for t, h in sig.index)
    return f"O ENSO tem habilidade significativa apenas em: {keys}. Nas demais, usa-se a climatologia."


def _fmt_outlook(res: dict) -> str:
    oni = res["oni_used"]
    lines = [
        f"ONI usado: {oni['value']:+.2f} (trimestre centrado em {oni['center_month']}, "
        f"publicado em {oni['published']}).",
        "",
        "| Tecnologia | Período | Método | FC esperado | Faixa 10-90% | Normal | "
        "vs. normal | Faixa vs. normal | MW médios esperados | Anomalia se usasse ENSO |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tech in TECHS:
        for key, e in res["outlook"][tech].items():
            label = "Trimestre" if key == "quarter" else key
            lines.append(
                f"| {NAME[tech]} | {label} | {e['method']} | {e['cf_expected']:.3f} "
                f"| {e['cf_p10']:.3f} - {e['cf_p90']:.3f} | {e['cf_normal']:.3f} "
                f"| {e['anomaly_pct']:+.1f}% | {e['anomaly_pct_p10']:+.1f}% a "
                f"{e['anomaly_pct_p90']:+.1f}% | {e['mw_expected']:,.0f} "
                f"| {e['enso_anomaly_pct']:+.1f}% |"
            )
    return "\n".join(lines)


def _headline(res: dict) -> str:
    out = []
    for tech in TECHS:
        q = res["outlook"][tech]["quarter"]
        out.append(
            f"- **{NAME[tech]}**: próximo trimestre ({q['months'][0]} a {q['months'][-1]}), "
            f"fator de capacidade esperado {q['cf_expected']:.1%}, "
            f"{q['anomaly_pct']:+.1f}% vs. o normal; faixa 10-90%: "
            f"{q['anomaly_pct_p10']:+.1f}% a {q['anomaly_pct_p90']:+.1f}% "
            f"(método: {q['method']})."
        )
    return "\n".join(out)


def build(issue: str) -> tuple[dict, pd.DataFrame, str]:
    hourly = pd.read_parquet(HOURLY)
    oni = fetch_oni(cache_path=ONI_CACHE)
    cf = monthly_cf(hourly, ne_capacity_mw)
    skill = skill_table(cf, oni)
    res = outlook(cf, oni, issue, ne_capacity_mw, skill=skill)
    res["verdict"] = _verdict(skill).replace("**", "")
    res["data_months"] = [str(cf.index.min()), str(cf.index.max()), len(cf)]
    res["skill"] = {
        f"{t}_h{h}": {
            k: (round(float(v), 5) if not isinstance(v, bool) else v)
            for k, v in r.items()
        }
        for (t, h), r in skill.iterrows()
    }
    doc = f"""# Perspectiva sazonal ENSO - fator de capacidade NE (emitida {res["issue"]})

## Resumo

{_headline(res)}

Veredito: {_verdict(skill)}

## Perspectiva

{_fmt_outlook(res)}

## Habilidade fora da amostra (leave-one-year-out)

{_fmt_skill(skill)}

CRPSS = 1 - CRPS(ENSO)/CRPS(clim): positivo = ENSO melhor. ΔCRPS = CRPS(ENSO) - CRPS(clim),
média das médias anuais; o IC95% (t, entre anos) mede a dispersão entre {int(skill["years"].iloc[0])} anos
retidos. Regra pré-definida: o ENSO só entra na perspectiva se o IC95% inteiro for < 0.

## Método e ressalvas

- Alvo: fator de capacidade mensal = geração ONS NE / capacidade ANEEL SIGA datada (remove o crescimento do parque).
  Meses com <90% das horas observadas são descartados ({res["data_months"][0]} a {res["data_months"][1]}, {res["data_months"][2]} meses).
- Normal = média do FC do mês-calendário; ENSO = normal + regressão linear da anomalia no ONI.
  Distribuição gaussiana; sigma dos resíduos com correção de graus de liberdade.
- Ponto no tempo: usa só ONI publicado (dia 15 do mês m+2) até o primeiro dia do mês de emissão;
  defasagem ONI-alvo = horizonte + 3 meses (4 a 6 meses).
- Amostra curta (~7 anos por mês): ICs largos; LOYO treina também com anos posteriores ao testado
  (não é causal, mas é o único corte que mantém todos os meses-calendário).
- O FC observado é geração, afetada por curtailment do ONS e por plantas entrando em operação
  durante o mês; não é disponibilidade do recurso.
- Faixa do trimestre = média das faixas mensais (conservadora).
- Gerado por `scripts/seasonal_outlook.py`; modelo em `src/models/seasonal.py`.
"""
    return res, skill, doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--issue", default=None, help="YYYY-MM-DD (default: today, UTC-3)")
    args = ap.parse_args(argv)
    issue = args.issue or pd.Timestamp.now(tz=FORTALEZA_TZ).strftime("%Y-%m-%d")
    res, _, doc = build(issue)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"outlook_{res['issue']}.json"
    write_text_atomic(
        path, json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    DOC.write_text(doc)
    print(f"wrote {path} and {DOC}")
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
