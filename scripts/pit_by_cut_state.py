"""Calibração probabilística por estado de corte e bloco de 6 h-alvo (descritivo).

Escreve docs/results/cacimbas_cut_calibration.md. Reaproveita o quadro e a pontuação de
pit_by_series.py / eval_report.py (grade densa alinhada ao entregue, intervalo de 80 %
entregue, PIT aleatorizado com semente 0) e as funções de evaluation.probabilistic;
só acrescenta o recorte «corte do ONS > 1 % da capacidade na hora-alvo» (a definição de
ons_compare e do cacimbas_vs_ons.md) por bloco de 6 h.

    .venv/bin/python scripts/pit_by_cut_state.py
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from eval_report import LABELS, ROOT, Spec, _table, build_series_frame, eligible, specs
from pit_by_series import BIN_EDGES, MIN_N_WORST

from data.plants import load_plants
from data.sources.ons import load_forecast_cache
from evaluation.probabilistic import conditional_coverage, pit_summary, pit_values
from evaluation.protocol import PROTOCOL_PATH, load_protocol, sha256_of

logger = logging.getLogger("pit_by_cut_state")
OUT_PATH = ROOT / "docs" / "results" / "cacimbas_cut_calibration.md"
PLANTS = ["cacimbas", "malhadinha"]  # Cacimbas first
CUT_FRAC = 0.01  # an hour "with cut" has cut > 1 % of capacity (ons_compare)
FREE, CUT, ALL = "sem corte", "com corte", "todas"
BLOCKS = ["0–5", "6–11", "12–17", "18–23"]
PROBLEM_Z = 3.0  # a cell is listed when its worst deviation passes this many iid sigmas


def load_cut(plant_id: str) -> pd.Series:
    """Hourly ONS curtailed MW of a plant, indexed by the BRT hour start."""
    cache = load_forecast_cache(plant_id)
    if "cut_mw" not in cache:
        raise SystemExit(f"no cut_mw in the ONS forecast cache of {plant_id}")
    return cache["cut_mw"].astype(float)


def diagnose_cut(
    frame: pd.DataFrame,
    spec: Spec,
    protocol: Mapping,
    cut_mw: pd.Series,
    capacity: float,
) -> dict | None:
    """Calibration per (cut state x 6 h target block), per state, per block and overall.

    Hours without a cut value are dropped (counted in ``n_no_cut``). Columns of
    ``table``: n, b1..b10, max_dev, worst_bin, p_le_q50 (from ``pit_summary``),
    coverage (``conditional_coverage``) and bias = mean(q50 - y) in MW.
    """
    ok = eligible(frame, "dev", spec)
    if not ok.any():
        return None
    sub = frame[ok]
    pit = pit_values(sub["y"].to_numpy(float), frame.attrs["dense"][ok.to_numpy()])
    t = pd.DatetimeIndex(sub["target_time"])
    cut = cut_mw.reindex(t).to_numpy(float)
    known = ~np.isnan(cut)
    state = np.where(cut > CUT_FRAC * capacity, CUT, FREE)
    block = np.array([BLOCKS[h // 6] for h in t.hour])
    y, q50 = sub["y"].to_numpy(float), sub["q0.5"].to_numpy(float)
    lo, hi = sub["conf_lo"].to_numpy(float), sub["conf_hi"].to_numpy(float)
    bins = int(protocol["metric"]["pit_bins"])
    parts = []
    for name, lab in (
        ("cell", np.char.add(np.char.add(state, "|"), block)),
        ("state", np.char.add(state, "|" + ALL)),
        ("block", np.char.add(ALL + "|", block)),
        ("all", np.full(len(state), ALL + "|" + ALL)),
    ):
        lab, p, yy, qq, l_, h_ = (a[known] for a in (lab, pit, y, q50, lo, hi))
        tab = pit_summary(p, lab, bins=bins)
        tab["coverage"] = conditional_coverage(yy, l_, h_, lab)["coverage"]
        tab["bias"] = pd.Series(qq - yy).groupby(lab).mean()
        tab["kind"] = name
        parts.append(tab)
    table = pd.concat(parts)
    return {
        "table": table,
        "n_no_cut": int((~known).sum()),
        "cut_share": float(np.mean(state[known] == CUT)),
        "n_days": int(sub["issue_date"].nunique()),
    }


def problem_cells(r: Mapping, nominal: float = 0.8) -> list[tuple[float, str]]:
    """Cells (state x block) whose worst deviation passes PROBLEM_Z iid sigmas.

    Each cell is named once, by its worst of: PIT bin, P(y <= q50), coverage of 80 %.
    Descriptive ordering only (hourly autocorrelation makes the real noise larger).
    """
    out: list[tuple[float, str]] = []
    cells = r["table"][r["table"]["kind"] == "cell"]
    for lab, row in cells.iterrows():
        n = int(row["n"])
        if n < MIN_N_WORST:
            continue
        b = int(row["worst_bin"])
        share, p, c = (
            float(row[f"b{b}"]),
            float(row["p_le_q50"]),
            float(row["coverage"]),
        )
        cands = [
            (
                abs(share - 0.1) / np.sqrt(0.09 / n),
                f"PIT faixa {BIN_EDGES[b - 1]} com {share:.3f} (uniforme 0,100)"
                + (
                    ", y abaixo do previsto"
                    if b <= 3
                    else ", y acima do previsto"
                    if b >= 8
                    else ""
                ),
            ),
            (
                abs(p - 0.5) / np.sqrt(0.25 / n),
                f"P(y ≤ q50) = {p:.3f} ("
                + ("mediana alta demais" if p > 0.5 else "mediana baixa demais")
                + "; nominal 0,500)",
            ),
            (
                abs(c - nominal) / np.sqrt(nominal * (1 - nominal) / n),
                f"cobertura de 80 % = {c:.3f} (nominal 0,800)",
            ),
        ]
        z, what = max(cands)
        if z >= PROBLEM_Z:
            state, blk = str(lab).split("|")
            out.append((z, f"{state}, {blk} h (n = {n}): {what}"))
    return sorted(out, reverse=True)


def _f(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def _rows(table: pd.DataFrame) -> list[list[str]]:
    order = [f"{s}|{b}" for s in (FREE, CUT, ALL) for b in (*BLOCKS, ALL)]
    rows = []
    for lab in order:
        if lab not in table.index:
            continue
        t = table.loc[lab]
        state, blk = lab.split("|")
        rows.append(
            [
                state,
                blk,
                str(int(t["n"])),
                _f(t["coverage"]),
                _f(t["p_le_q50"]),
                f"{_f(t['max_dev'])} ({int(t['worst_bin'])})",
                _f(t["bias"], 2),
            ]
        )
    return rows


HEAD = [
    "estado de corte",
    "bloco-alvo (h)",
    "n",
    "cobertura 80 %",
    "P(y ≤ q50)",
    "desvio máx. PIT (bin)",
    "viés q50 − y (MW)",
]


def render(results: Mapping[str, dict], protocol: Mapping, sha: str, today: str) -> str:
    dev = protocol["holdout"]["development"]
    ids = [s for s in PLANTS if s in results]
    out = [
        "# Calibração da Cacimbas por estado de corte e bloco de 6 h",
        "",
        f"Gerado por `scripts/pit_by_cut_state.py` em {today}. Protocolo "
        f"`config/eval_protocol.toml` v{protocol['protocol']['version']} "
        f"(sha256 `{sha}`).",
        "",
        "**Descritivo, sem veredito e sem promoção.** Período de desenvolvimento "
        f"{dev['start']} a {dev['end']} (emissões), já visto por dezenas de estudos; "
        "nada aqui entra em Holm. Mesmo quadro e mesma pontuação de `pit_by_series.md` "
        "(grade densa de 99 níveis alinhada ao entregue, PIT aleatorizado com semente "
        "0, intervalo de 80 % entregue). O estado de corte é o da hora-alvo: «com "
        f"corte» = corte do ONS acima de {100 * CUT_FRAC:.0f} % da capacidade (a "
        "definição de `ons_compare` e `cacimbas_vs_ons.md`); o bloco é a hora-alvo em "
        "UTC-3. O corte "
        "só é conhecido depois: o recorte descreve o que o alvo realizado carregou, "
        "não algo que a emissão sabia.",
        "",
        "Como ler: `desvio máx. PIT` é o maior |parcela do bin − 0,100| em 10 bins "
        "(entre parênteses, o bin; 1 = y abaixo de tudo, 10 = y acima de tudo). "
        "`P(y ≤ q50)` calibrado = 0,500. `viés` = média de q50 − y (negativo: a "
        "mediana fica abaixo do realizado). Ruído iid de uma parcela de PIT: "
        "±1,96·√(0,09/n); as horas são autocorrelacionadas, então a faixa real é "
        "maior.",
        "",
    ]
    for s in ids:
        r = results[s]
        out += [
            f"## {LABELS[s]}",
            "",
            f"{r['n_days']} dias de emissão; {100 * r['cut_share']:.1f} % das horas "
            "com corte; "
            f"{r['n_no_cut']} horas sem dado de corte ficaram fora.",
            "",
            _table(HEAD, _rows(r["table"])),
            "",
        ]
    out += [
        f"## Células problemáticas (|desvio| ≥ {PROBLEM_Z:.0f} ruídos iid, "
        f"n ≥ {MIN_N_WORST})",
        "",
    ]
    for s in ids:
        cells = problem_cells(results[s])
        out += [f"### {LABELS[s]}", ""]
        out += [f"* {txt}" for _, txt in cells] or ["* nenhuma célula passa do limite."]
        out += [""]
    out += [
        "Cada célula é nomeada pelo pior dos três indicadores (bin do PIT, P(y ≤ q50), "
        "cobertura); a ordem é por desvio em unidades de ruído iid, descritiva, não um "
        "teste.",
        "",
        "## O que isto NÃO é",
        "",
        "* Não é veredito: não há teste, p-valor nem critério de aceitação; o período "
        "já foi visto e nada aqui entra em Holm.",
        "* Não muda a produção: nenhuma banda, calibrador ou modelo é alterado, e a "
        "Malhadinha entra só como comparação, nunca rebaixada.",
        "* Não é causal: o corte é medido na hora-alvo, depois do fato; uma diferença "
        "entre «com corte» e «sem corte» mostra onde o alvo realizado se afasta da "
        "banda, não por quê.",
        "",
        "## Se virar hipótese",
        "",
        "Uma hipótese futura, pré-registrada antes de olhar o prospectivo, testaria se "
        "a calibração do intervalo de 80 % e do PIT nas horas com corte difere da das "
        "horas sem corte da mesma usina, no mesmo bloco de 6 h, em emissões ainda não "
        "vistas. Pediria a família de testes e o m declarados antes, um desfecho "
        "único (cobertura ou P(y ≤ q50)), intervalos por bootstrap em blocos de dias "
        "(o PIT horário é autocorrelacionado), a Malhadinha como controle e um corte "
        "conhecido na emissão (previsão de corte, não o realizado) se a ação possível "
        "for condicionar a banda a ele. Os números deste documento não escolhem o "
        "bloco, o limiar nem o desfecho.",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    protocol = load_protocol()
    caps = {p.id: float(p.capacity_mw) for p in load_plants()}
    results: dict[str, dict] = {}
    for spec in (s for s in specs() if s.id in PLANTS):
        logger.info("%s ...", spec.id)
        r = diagnose_cut(
            build_series_frame(spec, protocol),
            spec,
            protocol,
            load_cut(spec.id),
            caps[spec.id],
        )
        if r:
            results[spec.id] = r
    text = render(
        results,
        protocol,
        sha256_of(PROTOCOL_PATH),
        pd.Timestamp.now("UTC-03:00").date().isoformat(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
