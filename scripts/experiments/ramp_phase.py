#!/usr/bin/env python
"""Is the wind-ramp error a phase (timing) error? Shift the median by hours, choose in training.

Pre-registered in ``docs/results/ramp_phase.md`` (section "Pré-registro", written before
this existed; hypothesis H52, part (a); part (b), the ensemble spread, is only
pre-registered there). The median of the production walk-forward is shifted in time by
``s`` in -3..+3 h within its own issue day; per target month, ``s*`` is the shift that
minimises the ramp-hour error of the targets realised BEFORE that month. Development
window (already seen): the verdict is descriptive, never a promotion. Rewrites the
"Resultado" section.

    PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/ramp_phase.py
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from conformal_level import BLOCK, N_BOOT, SEED, load_rows
from eval_report import ROOT, specs

from evaluation.probabilistic import ramp_mask
from evaluation.protocol import load_protocol
from evaluation.significance import dm_test_by_day, holm_adjust

logger = logging.getLogger("ramp_phase")
DOC = ROOT / "docs" / "results" / "ramp_phase.md"
LABELS = {"ne_eol": "NE eólica", "cacimbas": "Cacimbas", "malhadinha": "Malhadinha"}
SHIFTS = tuple(range(-3, 4))  # hours; s > 0 delays the forecast
HOUR_LO, HOUR_HI = (
    3,
    20,
)  # target hours for which all 7 shifts stay in the same issue day
MIN_TRAIN_RAMP = 100  # fewer ramp rows in training -> no shift
MIN_GAIN_PCT = -3.0  # ramp RMSE change that counts (point), pre-registered
REST_UPPER_PCT = 0.5
TOL_SHARE_MIN, TOL_GAP_MIN = 0.40, 0.15
HEADER = "## Resultado"


def shift_q50(issue, hour: np.ndarray, q: np.ndarray, s: int) -> np.ndarray:
    """``q(h - s)`` of the same issue; NaN where that hour is not in the issue."""
    v = pd.Series(np.asarray(q, float), index=pd.MultiIndex.from_arrays([issue, hour]))
    return v.reindex(
        pd.MultiIndex.from_arrays([issue, np.asarray(hour) - s])
    ).to_numpy()


def choose_shift(
    sq: np.ndarray, ramp: np.ndarray, shifts: tuple[int, ...] = SHIFTS
) -> int:
    """Shift with the lowest mean squared error on ``ramp`` rows (ties: smaller |s|, then s)."""
    if int(ramp.sum()) < MIN_TRAIN_RAMP:
        return 0
    mse = sq[ramp].mean(axis=0)
    s = np.asarray(shifts)
    return int(s[np.lexsort((s, np.abs(s), mse))[0]])


def tolerance_share(
    sq: np.ndarray, mask: np.ndarray, k: int, shifts: tuple[int, ...] = SHIFTS
) -> float:
    """Share of the error that disappears when each row may pick the best ``|s| <= k`` (oracle)."""
    cols = [i for i, s in enumerate(shifts) if abs(s) <= k]
    sub = sq[mask]
    return float(1 - sub[:, cols].min(axis=1).sum() / sub[:, shifts.index(0)].sum())


def ratio_ci(
    days: np.ndarray, num: np.ndarray, den: np.ndarray
) -> tuple[float, float, float]:
    """RMSE change in % (sqrt(sum num / sum den) - 1) and 95 % CI, 7-day moving blocks of days."""
    g = pd.DataFrame({"n": num, "d": den}).groupby(np.asarray(days), sort=True).sum()
    n, d = g["n"].to_numpy(), g["d"].to_numpy()
    m = len(g)
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, m - BLOCK + 1, size=(N_BOOT, int(np.ceil(m / BLOCK))))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :m]
    f = lambda a, b: 100 * (np.sqrt(a / b) - 1)  # noqa: E731
    lo, hi = np.percentile(f(n[idx].sum(1), d[idx].sum(1)), [2.5, 97.5])
    return float(f(n.sum(), d.sum())), float(lo), float(hi)


def month_starts(
    first_issue: pd.Timestamp, last_issue: pd.Timestamp
) -> list[pd.Timestamp]:
    """First instant (UTC-3) of every target month from ``first_issue`` to ``last_issue``."""
    months = pd.period_range(first_issue, last_issue + pd.Timedelta(days=1), freq="M")
    return [pd.Timestamp(p.start_time, tz="-03:00") for p in months]


def evaluate(spec, protocol: dict) -> dict:
    rows = load_rows(spec, protocol).reset_index(drop=True)
    issue, hour = rows["issue_date"], rows["hour"].to_numpy(int)
    y, cap = rows["y"].to_numpy(float), rows["cap"].to_numpy(float)
    q = rows["q0.5"].to_numpy(float)
    sq = np.column_stack(
        [((y - shift_q50(issue, hour, q, s)) / cap) ** 2 for s in SHIFTS]
    )
    window = (hour >= HOUR_LO) & (hour <= HOUR_HI) & np.isfinite(sq).all(axis=1)
    target = pd.DatetimeIndex(rows["target_time"])
    dev = (rows["phase"] == "dev").to_numpy()
    metric = protocol["metric"]
    kw = {
        "quantile": float(metric["ramp_quantile"]),
        "horizon": int(metric["ramp_horizon_hours"]),
    }
    # evaluation ramp: protocol mask over the development rows, then the 3..20 window
    ramp = np.zeros(len(rows), bool)
    ramp[dev] = ramp_mask(y[dev], issue[dev], hour[dev], **kw)
    chosen = np.zeros(len(rows), int)
    picks: dict[str, int] = {}
    for start in month_starts(
        pd.Timestamp(protocol["holdout"]["development"]["start"]),
        pd.Timestamp(protocol["holdout"]["development"]["end"]),
    ):
        end = start + pd.offsets.MonthBegin(1)
        train = np.asarray(target < start)
        rt = np.zeros(len(rows), bool)
        rt[train] = ramp_mask(
            y[train], issue[train], hour[train], **kw
        )  # threshold from training only
        use = train & window & rt
        s_star = choose_shift(sq[use], np.ones(int(use.sum()), bool))
        picks[start.strftime("%Y-%m")] = s_star
        chosen[np.asarray((target >= start) & (target < end))] = s_star
    ev = dev & window
    col = np.array([SHIFTS.index(s) for s in chosen])
    sq0, sqs = sq[:, SHIFTS.index(0)], sq[np.arange(len(rows)), col]
    days = issue.to_numpy()
    res: dict = {"n_days": int(pd.Series(days[ev]).nunique()), "picks": picks}
    for name, m in (("ramp", ev & ramp), ("rest", ev & ~ramp)):
        pct, lo, hi = ratio_ci(days[m], sqs[m], sq0[m])
        res[name] = {
            "n": int(m.sum()),
            "pct": pct,
            "lo": lo,
            "hi": hi,
            "rmse0": float(np.sqrt(sq0[m].mean())),
            "rmse": float(np.sqrt(sqs[m].mean())),
        }
    m = ev & ramp
    dm = dm_test_by_day(
        sqs[m],
        sq0[m],
        days[m],
        lag=int(metric["dm_hac_lag_days"]),
        horizon=int(metric["dm_horizon"]),
    )
    res["ramp"]["p"] = float(dm.p_value)
    for name, yr in (("2025", 2025), ("2026", 2026)):
        mm = m & np.asarray(target.year == yr)
        res[f"half_{name}"] = (
            float(100 * (np.sqrt(sqs[mm].sum() / sq0[mm].sum()) - 1))
            if mm.any()
            else float("nan")
        )
    # Post-hoc (added AFTER the verdict, no criterion): the realised-y ramp mask selects the
    # hours where y has already moved, which an advanced forecast approaches by construction.
    # Same shifts, scored on all hours and on a mask known at issue time (top decile of the
    # forecast's own |q(h) - q(h-3)|).
    fm = np.zeros(len(rows), bool)
    fm[dev] = ramp_mask(q[dev], issue[dev], hour[dev], **kw)
    res["posthoc"] = {}
    for name, mm in (
        ("todas as horas", ev),
        ("rampa prevista (emissão)", ev & fm),
        ("fora da rampa prevista", ev & ~fm),
    ):
        res["posthoc"][name] = (int(mm.sum()), *ratio_ci(days[mm], sqs[mm], sq0[mm]))
    res["zero_share"] = float(np.mean([v == 0 for v in picks.values()]))
    res["tol"] = {
        k: {
            "ramp": tolerance_share(sq, ev & ramp, k),
            "rest": tolerance_share(sq, ev & ~ramp, k),
        }
        for k in (1, 2, 3)
    }
    return res


def judge(results: dict) -> tuple[str, list[str]]:
    notes: list[str] = []
    for s, r in results.items():
        a, b = r["ramp"], r["rest"]
        if not (a["pct"] <= MIN_GAIN_PCT and a["hi"] < 0):
            notes.append(
                f"{LABELS[s]}: RMSE de rampa {a['pct']:+.2f} % [{a['lo']:+.2f}; {a['hi']:+.2f}] (pede ≤ {MIN_GAIN_PCT} % e IC < 0)"
            )
        if b["hi"] > REST_UPPER_PCT:
            notes.append(
                f"{LABELS[s]}: RMSE fora da rampa {b['pct']:+.2f} % com limite superior {b['hi']:+.2f} > {REST_UPPER_PCT}"
            )
        if not a["p_holm"] < 0.05:
            notes.append(f"{LABELS[s]}: p de Holm {a['p_holm']:.3f} ≥ 0,05")
    return ("passou" if not notes else "rejeitada"), notes


def render(results: dict) -> str:
    verdict, notes = judge(results)
    out = [
        HEADER,
        "",
        f"Gerado por `scripts/experiments/ramp_phase.py` em {pd.Timestamp.now('UTC-03:00').date().isoformat()}. Período de desenvolvimento (2025-01-01 a 2026-10-12), **já visto**: descritivo, não promove. Deslocamento aplicado à saída (`q0.5`), escolhido por mês com os alvos anteriores ao mês. Mudança = deslocado − sem deslocamento, em % do RMSE (negativo = melhor), RMSE normalizado pela capacidade. IC 95 %: blocos de 7 dias, 2000 reamostragens. p de Holm: m = 3, família descritiva.\n",
    ]
    out += [f"### Veredito da parte (a): **{verdict}**\n"]
    out += [f"* {n}" for n in notes] or ["* todos os critérios cumpridos nas 3 séries"]
    out += [
        "",
        "### RMSE do q0,5 deslocado contra o sem deslocamento\n",
        "| série | dias | horas de rampa | RMSE rampa (sem desloc.) | RMSE rampa (desloc.) | Δ rampa % [IC 95 %] | p DM-HLN | p Holm | horas fora da rampa | Δ fora % [IC 95 %] | 2025 / 2026 (rampa) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s, r in results.items():
        a, b = r["ramp"], r["rest"]
        out.append(
            f"| {LABELS[s]} | {r['n_days']} | {a['n']} | {a['rmse0']:.4f} | {a['rmse']:.4f} | {a['pct']:+.2f} [{a['lo']:+.2f}; {a['hi']:+.2f}] | {a['p']:.4f} | {a['p_holm']:.4f} | {b['n']} | {b['pct']:+.2f} [{b['lo']:+.2f}; {b['hi']:+.2f}] | {r['half_2025']:+.2f} / {r['half_2026']:+.2f} |"
        )
    out += [
        "",
        "### Deslocamento escolhido por mês (só treino)\n",
        "| série | meses com s* = 0 | s* por mês (2025-01 em diante) |",
        "|---|---|---|",
    ]
    for s, r in results.items():
        out.append(
            f"| {LABELS[s]} | {100 * r['zero_share']:.0f} % | {' '.join(f'{v:+d}' for v in r['picks'].values())} |"
        )
    out += [
        "",
        "### Métrica com tolerância de fase (descritiva, oráculo, não entra no veredito)\n",
        "Parcela do erro quadrático que some quando cada hora pode escolher o melhor deslocamento com |s| ≤ k.\n",
        "| série | k | rampa | fora da rampa | diferença | leitura pré-fixada (k = 2: rampa ≥ 0,40 e diferença ≥ 0,15) |",
        "|---|---|---|---|---|---|",
    ]
    for s, r in results.items():
        for k, t in r["tol"].items():
            gap = t["ramp"] - t["rest"]
            read = (
                (
                    "majoritariamente de fase"
                    if t["ramp"] >= TOL_SHARE_MIN and gap >= TOL_GAP_MIN
                    else "não"
                )
                if k == 2
                else ""
            )
            out.append(
                f"| {LABELS[s]} | {k} | {t['ramp']:.3f} | {t['rest']:.3f} | {gap:+.3f} | {read} |"
            )
    out += [
        "",
        "### Pós-hoc (adicionado depois do veredito; sem critério)\n",
        "A máscara de rampa do protocolo usa o `y` realizado: seleciona as horas em que o `y` já mudou, e uma previsão adiantada se aproxima delas por construção. Os mesmos deslocamentos, em todas as horas e numa máscara conhecida na emissão (decil superior de |q(h) − q(h−3)| da própria previsão):\n",
        "| série | recorte | linhas | Δ RMSE % [IC 95 %] |",
        "|---|---|---|---|",
    ]
    for s, r in results.items():
        for name, (n, pct, lo, hi) in r["posthoc"].items():
            out.append(
                f"| {LABELS[s]} | {name} | {n} | {pct:+.2f} [{lo:+.2f}; {hi:+.2f}] |"
            )
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc", type=Path, default=DOC)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    protocol = load_protocol()
    results = {}
    for spec in (s for s in specs() if s.id in LABELS):
        logger.info("%s ...", spec.id)
        results[spec.id] = evaluate(spec, protocol)
    keys = list(results)
    adj = holm_adjust([results[k]["ramp"]["p"] for k in keys], m=len(keys))
    for k, p in zip(keys, adj, strict=True):
        results[k]["ramp"]["p_holm"] = float(p)
    text = render(results)
    print(text)
    if not args.no_write:
        doc = args.doc.read_text()
        head = doc.split(f"\n{HEADER}")[0].rstrip("\n")
        args.doc.write_text(head + "\n\n" + text)
        logger.info("wrote %s", args.doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
