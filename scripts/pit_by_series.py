"""PIT por série e trimestre e cobertura por rampa prevista (descritivo).

Escreve docs/results/pit_by_series.md. Reaproveita o quadro e a pontuação de
eval_report.py (grade densa alinhada ao entregue, intervalo de 80 % entregue) e as
funções de evaluation.probabilistic; só acrescenta o corte por trimestre e a máscara de
rampa PREVISTA (decil superior de |q50(h) − q50(h−3)| na mesma emissão, a definição da
H59), nunca a realizada.

    .venv/bin/python scripts/pit_by_series.py
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from eval_report import (
    LABELS,
    ROOT,
    Spec,
    _has_change,
    _table,
    build_series_frame,
    eligible,
    specs,
)

from evaluation.probabilistic import (
    conditional_coverage,
    pit_summary,
    pit_values,
    ramp_mask,
)
from evaluation.protocol import PROTOCOL_PATH, load_protocol, sha256_of

logger = logging.getLogger("pit_by_series")
OUT_PATH = ROOT / "docs" / "results" / "pit_by_series.md"
ORDER = ["cacimbas", "malhadinha", "ne_sol", "ne_eol"]  # Cacimbas first
RAMP, FLAT = "rampa prevista (decil superior)", "sem rampa"
MIN_N_WORST = 100  # a cell with fewer hours is shown but never named "worst"
BIN_EDGES = [f"{i / 10:.1f}–{(i + 1) / 10:.1f}" for i in range(10)]


def diagnose(frame: pd.DataFrame, spec: Spec, protocol: Mapping) -> dict | None:
    """PIT by quarter, the overall PIT row and coverage by predicted-ramp class."""
    metric = protocol["metric"]
    ok = eligible(frame, "dev", spec)
    if not ok.any():
        return None
    sub = frame[ok]
    y = sub["y"].to_numpy(float)
    pit = pit_values(y, frame.attrs["dense"][ok.to_numpy()])  # same seed as eval_report
    t = pd.DatetimeIndex(sub["target_time"])
    quarter = np.array(
        [f"{a}-T{(m - 1) // 3 + 1}" for a, m in zip(t.year, t.month, strict=True)]
    )
    by_q = pit_summary(pit, quarter, bins=int(metric["pit_bins"]))
    overall = pit_summary(pit, np.full(len(pit), "todo o período"))
    q50 = sub["q0.5"].to_numpy(float)
    ramp = ramp_mask(
        q50,
        sub["issue_date"].to_numpy(),
        sub["hour"].to_numpy(),
        quantile=float(metric["ramp_quantile"]),
        horizon=int(metric["ramp_horizon_hours"]),
    )
    has = _has_change(sub, int(metric["ramp_horizon_hours"]))
    lo, hi = sub["conf_lo"].to_numpy(float), sub["conf_hi"].to_numpy(float)
    labels = np.where(ramp, RAMP, FLAT)
    return {
        "n_days": int(sub["issue_date"].nunique()),
        "by_quarter": by_q,
        "overall": overall,
        "by_ramp": conditional_coverage(y[has], lo[has], hi[has], labels[has]),
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
    }


def worst_failure(r: Mapping, nominal: float = 0.8) -> str:
    """The cell furthest from calibration, ranked by deviation over iid binomial noise.

    Candidates: the largest PIT bin deviation of each quarter, P(y <= q50) of each
    quarter and the coverage of each ramp class. The ranking is descriptive only (hourly
    autocorrelation makes the noise larger than iid); no test is implied.
    """
    cands: list[tuple[float, str]] = []
    for q, row in r["by_quarter"].iterrows():
        n = int(row["n"])
        if n < MIN_N_WORST:
            continue
        b = int(row["worst_bin"])
        share = float(row[f"b{b}"])
        z = abs(share - 0.1) / np.sqrt(0.09 / n)
        tag = (
            " (y abaixo do previsto)"
            if b <= 3
            else " (y acima do previsto)"
            if b >= 8
            else ""
        )
        cands.append(
            (
                z,
                f"PIT de {q}, faixa {BIN_EDGES[b - 1]} com {share:.3f}{tag} "
                f"(uniforme 0,100; n = {n})",
            )
        )
        p = float(row["p_le_q50"])
        z = abs(p - 0.5) / np.sqrt(0.25 / n)
        side = "mediana alta demais" if p > 0.5 else "mediana baixa demais"
        cands.append(
            (z, f"P(y ≤ q50) de {q} = {p:.3f}, {side} (nominal 0,500; n = {n})")
        )
    for cls, row in r["by_ramp"].iterrows():
        n, c = int(row["n"]), float(row["coverage"])
        if n < MIN_N_WORST:
            continue
        z = abs(c - nominal) / np.sqrt(nominal * (1 - nominal) / n)
        cands.append(
            (z, f"cobertura de 80 % em «{cls}» = {c:.3f} (nominal 0,800; n = {n})")
        )
    return max(cands)[1]


def _cell(cls: pd.DataFrame, k: str) -> str:
    if k not in cls.index:
        return "—"
    return f"{cls.loc[k, 'coverage']:.3f} ({int(cls.loc[k, 'n'])})"


def _f(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def render(results: Mapping[str, dict], protocol: Mapping, sha: str, today: str) -> str:
    dev = protocol["holdout"]["development"]
    ids = [s for s in ORDER if s in results]
    out = [
        "# PIT por série e trimestre, e cobertura por rampa prevista",
        "",
        f"Gerado por `scripts/pit_by_series.py` em {today}. Protocolo "
        f"`config/eval_protocol.toml` v{protocol['protocol']['version']} "
        f"(sha256 `{sha}`).",
        "",
        f"**Descritivo, sem veredito e sem promoção.** Período de desenvolvimento "
        f"{dev['start']} a {dev['end']} (emissões), já visto por dezenas de estudos; "
        "nada aqui entra em Holm. Mesmo quadro e mesma pontuação de "
        "`probabilistic_eval.md` (grade densa de 99 níveis alinhada ao entregue, PIT "
        "aleatorizado com semente 0, solar só com sol; a linha «todo o período» "
        "reproduz o PIT daquele relatório). O repositório não tem teste de "
        "uniformidade do PIT e nenhum foi inventado: a leitura é a do histograma e do "
        "desvio máximo.",
        "",
        "Como ler: o trimestre é o da hora-alvo (UTC-3). `desvio máx.` é o maior "
        "|parcela do bin − 0,100|; entre parênteses, o bin. `P(y ≤ q50)` é a fração de "
        "PIT ≤ 0,5 (calibrado = 0,500). Com n horas independentes, o ruído de uma "
        "parcela é cerca de ±1,96·√(0,09/n) (±0,013 com n = 2.000); as horas são "
        "autocorrelacionadas, então a faixa real é maior. O trimestre 2026-T4 tem só "
        "as emissões até 2026-10-12.",
        "",
        "## Cobertura do intervalo de 80 % por classe de rampa PREVISTA",
        "",
        "Rampa prevista = decil superior de |q50(h) − q50(h−3)| dentro da emissão "
        "(`ramp_mask` aplicada ao q50, a definição da H59 em `cacimbas_ramps.md`), "
        "conhecida na emissão. A máscara pelo realizado seleciona as horas em que o "
        "erro já aconteceu e fabrica uma cobertura baixa (H59), por isso não é usada "
        "aqui. As três primeiras horas de cada dia não têm variação de 3 h e ficam "
        "fora. Nominal = 0,800.",
        "",
    ]
    rows = []
    for s in ids:
        r = results[s]
        cls = r["by_ramp"]
        gap = (
            _f(cls.loc[RAMP, "coverage"] - cls.loc[FLAT, "coverage"])
            if {RAMP, FLAT} <= set(cls.index)
            else "—"
        )
        rows.append(
            [LABELS[s], _cell(cls, RAMP), _cell(cls, FLAT), gap, _f(r["coverage"])]
        )
    out += [
        _table(
            ["série", f"{RAMP} (n)", "sem rampa (n)", "diferença", "todas as horas"],
            rows,
        ),
        "",
        "## PIT por trimestre (10 bins; uniforme = 0,100)",
        "",
    ]
    head = ["trimestre", "n", *BIN_EDGES, "desvio máx. (bin)", "P(y ≤ q50)"]
    for s in ids:
        r = results[s]
        out += [f"### {LABELS[s]}", ""]
        rows = []
        for label, tab in (*r["by_quarter"].iterrows(), *r["overall"].iterrows()):
            rows.append(
                [
                    str(label),
                    str(int(tab["n"])),
                    *[_f(tab[f"b{i}"]) for i in range(1, 11)],
                    f"{_f(tab['max_dev'])} ({int(tab['worst_bin'])})",
                    _f(tab["p_le_q50"]),
                ]
            )
        out += [_table(head, rows), ""]
    out += ["## Onde está a pior falha de calibração, por série", ""]
    out += [f"* **{LABELS[s]}**: {worst_failure(results[s])}." for s in ids]
    out += [
        "",
        "A «pior falha» é a célula (trimestre × bin do PIT, trimestre × P(y ≤ q50) ou "
        f"classe de rampa) mais distante do nominal em unidades de ruído iid, com n ≥ "
        f"{MIN_N_WORST}; é um ordenador descritivo, não um teste.",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    protocol = load_protocol()
    wanted = set(protocol["series"]["ids"])
    results: dict[str, dict] = {}
    for spec in (s for s in specs() if s.id in wanted):
        logger.info("%s ...", spec.id)
        r = diagnose(build_series_frame(spec, protocol), spec, protocol)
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
