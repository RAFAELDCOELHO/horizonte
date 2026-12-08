#!/usr/bin/env python
"""Does the plants' production conformal widen more than needed? (3 variants vs base).

Pre-registered in ``docs/results/plant_conformal_width.md`` (section "Pré-registro",
committed before this ran). Variants: (a) production rule without ACI; (b) CQR per hour
(``MondrianCQR``); (c) multiplicative CQR (the model's q10-q90 stretched by a per-hour
factor). Cacimbas and Malhadinha, development holdout only (already seen): the verdict
is evidence, never a promotion. Rewrites the "Resultado" section of the .md.

    PYTHONPATH=src:scripts python scripts/experiments/plant_conformal_width.py
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import logging
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from conformal_level import block_ci, load_rows
from eval_report import ROOT, Spec, eligible, specs
from operational_d1 import ACI_GAMMA, CONFORMAL_WINDOW

from evaluation.probabilistic import (
    DENSE_LEVELS,
    aligned_quantiles,
    conditional_coverage,
    crps_dense_per_obs,
    interval_score,
)
from evaluation.protocol import load_protocol
from evaluation.significance import dm_test_by_day, holm_adjust
from models.d1 import MondrianCQR, MondrianMedian, conformalize

logger = logging.getLogger("plant_conformal_width")
DOC = ROOT / "docs" / "results" / "plant_conformal_width.md"
LABELS = {"cacimbas": "Cacimbas", "malhadinha": "Malhadinha"}
PLANTS = tuple(LABELS)
VARIANTS = ("a", "b", "c")
NAMES = {
    "base": "base (produção)",
    "a": "(a) sem ACI",
    "b": "(b) CQR por hora",
    "c": "(c) CQR multiplicativo",
}
ALPHA = 0.2  # 80 % interval
FLOOR_FRAC = 0.02  # (c): edge floor = 2 % of capacity
N_BOOT, BLOCK, SEED = 2000, 7, 0
HEADER = "## Resultado"
NOTES = "## Leitura"
# Control: the report's own numbers for the base (probabilistic_eval.md, development).
# (interval score / capacity, full CRPS / capacity, coverage); 4 and 3 decimals.
EXPECTED = {"cacimbas": (0.6862, 0.1126, 0.803), "malhadinha": (0.7000, 0.1153, 0.807)}
TOL = 5e-4


class ScaleCQR:
    """(c) Per-hour multiplicative CQR: the model's q10-q90 stretched to the 0.80 target.

    Score ``max((q50 - y)/e_lo, (y - q50)/e_hi)`` with the edges ``e_lo = max(q50 - q10,
    floor)`` and ``e_hi = max(q90 - q50, floor)``; the interval is ``[q50 - k e_lo,
    q50 + k e_hi]`` with ``k`` the ``ceil((n+1)(1-a))``-th smallest score of the hour's
    window (floored at 0; ``inf`` while the window has too few scores).
    """

    def __init__(self, window: int, floor: float, miscoverage: float = ALPHA) -> None:
        self._window = window
        self._floor = max(floor, 1e-9)
        self._a = miscoverage
        self._scores: dict[int, deque[float]] = {}

    def _edges(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        q10, q50, q90 = (rows[f"q{t}"].to_numpy(float) for t in ("0.1", "0.5", "0.9"))
        return np.maximum(q50 - q10, self._floor), np.maximum(q90 - q50, self._floor)

    def update(self, rows: pd.DataFrame) -> None:
        e_lo, e_hi = self._edges(rows)
        y, q50 = rows["y"].to_numpy(float), rows["q0.5"].to_numpy(float)
        score = np.maximum((q50 - y) / e_lo, (y - q50) / e_hi)
        for hour, s in zip(rows["hour"].to_numpy(int), score, strict=True):
            if not np.isnan(s):
                self._scores.setdefault(int(hour), deque(maxlen=self._window)).append(
                    float(s)
                )

    def _k(self, hour: int) -> float:
        window = self._scores.get(int(hour))
        if not window:
            return float("nan")
        n = len(window)
        rank = int(np.ceil((n + 1) * (1.0 - self._a)))
        if rank > n:
            return float("inf")
        return max(float(np.sort(np.fromiter(window, float))[max(rank, 1) - 1]), 0.0)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        k = np.array([self._k(h) for h in rows["hour"].to_numpy(int)])
        e_lo, e_hi = self._edges(rows)
        q50 = rows["q0.5"].to_numpy(float)
        return q50 - k * e_lo, q50 + k * e_hi


def guard(
    median: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The base's common rule: ``lo <= q50 <= hi`` and ``lo >= 0`` (NaN propagates)."""
    lo = np.minimum(lo, median)
    hi = np.maximum(hi, median)
    lo = np.where(np.isnan(lo), np.nan, np.clip(lo, 0.0, None))
    return lo, np.fmax(hi, lo)


def calibrator(kind: str, cap: float):
    """Production calibrator (``base``) or a pre-registered variant, for one plant."""
    if kind == "base":
        return MondrianMedian(CONFORMAL_WINDOW, miscoverage=ALPHA, gamma=ACI_GAMMA)
    if kind == "a":
        return MondrianMedian(CONFORMAL_WINDOW, miscoverage=ALPHA, gamma=0.0)
    if kind == "b":
        return MondrianCQR(CONFORMAL_WINDOW, miscoverage=ALPHA)
    return ScaleCQR(CONFORMAL_WINDOW, FLOOR_FRAC * cap)


class Recorder:
    """Calibrator wrapper: applies the common guard and records the aligned dense grid.

    The grid shape is the production one for every variant: the 99 quantiles of the last
    60 observed median residuals of the row's hour, warped by ``aligned_quantiles`` so
    that 0.1 / 0.5 / 0.9 land on the variant's delivered ``lo`` / q50 / ``hi``. The
    windows are kept here (not read from ``inner``) so every calibrator type works.
    """

    def __init__(self, inner) -> None:
        self.inner = inner
        self._res: dict[int, deque[float]] = {}
        self.chunks: list[pd.DataFrame] = []

    def update(self, rows: pd.DataFrame) -> None:
        self.inner.update(rows)
        resid = rows["y"].to_numpy(float) - rows["q0.5"].to_numpy(float)
        for hour, r in zip(rows["hour"].to_numpy(int), resid, strict=True):
            if not np.isnan(r):
                self._res.setdefault(int(hour), deque(maxlen=CONFORMAL_WINDOW)).append(
                    float(r)
                )

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        median = rows["q0.5"].to_numpy(float)
        lo, hi = guard(median, *self.inner.interval(rows))
        offsets = np.vstack(
            [
                np.quantile(np.fromiter(self._res[int(h)], float), DENSE_LEVELS)
                if self._res.get(int(h))
                else np.full(len(DENSE_LEVELS), np.nan)
                for h in rows["hour"].to_numpy(int)
            ]
        )
        aligned = aligned_quantiles(median, offsets, lo, hi, DENSE_LEVELS)
        self.chunks.append(
            pd.DataFrame(aligned, index=rows.index, columns=DENSE_LEVELS)
        )
        return lo, hi


def run_variant(rows: pd.DataFrame, kind: str, cap: float) -> pd.DataFrame:
    """Walk-forward conformal pass; conf_lo, conf_hi and the dense columns."""
    rec = Recorder(calibrator(kind, cap))
    out = conformalize(rows, rec).reindex(rows.index)
    dense = pd.concat(rec.chunks).reindex(rows.index)
    return out[["conf_lo", "conf_hi"]].join(dense)


def worst_dev(cov_by_quintile: np.ndarray) -> float:
    return float(np.abs(cov_by_quintile - 0.8).max())


def evaluate(spec: Spec, protocol: dict) -> dict:
    rows = load_rows(spec, protocol)
    runs = {k: run_variant(rows, k, spec.capacity) for k in ("base", *VARIANTS)}
    frames = {}
    ok = pd.Series(True, index=rows.index)
    for k, r in runs.items():
        f = rows.assign(conf_lo=r["conf_lo"], conf_hi=r["conf_hi"])
        f.attrs["dense"] = r[list(DENSE_LEVELS)].to_numpy()
        frames[k] = f
        ok &= eligible(f, "dev", spec)
    sel = ok.to_numpy()
    sub = rows[ok].reset_index(drop=True)
    y = sub["y"].to_numpy(float)
    days = sub["issue_date"].to_numpy()
    per = {}
    for k, f in frames.items():
        lo = f.loc[ok, "conf_lo"].to_numpy(float)
        hi = f.loc[ok, "conf_hi"].to_numpy(float)
        per[k] = {
            "lo": lo,
            "hi": hi,
            "is": interval_score(y, lo, hi, ALPHA),
            "crps": crps_dense_per_obs(y, f.attrs["dense"][sel]),
        }
    raw_lo, raw_hi = sub["q0.1"].to_numpy(float), sub["q0.9"].to_numpy(float)
    q50 = sub["q0.5"].to_numpy(float)
    quint = pd.qcut(
        pd.Series(q50).rank(method="first"), 5, labels=[1, 2, 3, 4, 5]
    ).to_numpy()
    month = pd.DatetimeIndex(sub["target_time"]).strftime("%Y-%m")
    cap = spec.capacity
    # control on the base alone (the report's eligible rows, before the intersection)
    base_ok = eligible(frames["base"], "dev", spec).to_numpy()
    yb = rows.loc[base_ok, "y"].to_numpy(float)
    lb = frames["base"].loc[base_ok, "conf_lo"].to_numpy(float)
    hb = frames["base"].loc[base_ok, "conf_hi"].to_numpy(float)
    ctrl = (
        float(interval_score(yb, lb, hb, ALPHA).mean() / cap),
        float(
            crps_dense_per_obs(yb, frames["base"].attrs["dense"][base_ok]).mean() / cap
        ),
        float(((yb >= lb) & (yb <= hb)).mean()),
    )
    res: dict = {
        "n_days": int(sub["issue_date"].nunique()),
        "n_hours": len(sub),
        "n_dropped": int(base_ok.sum() - len(sub)),
        "control": ctrl,
        "raw": {
            "is": float(interval_score(y, raw_lo, raw_hi, ALPHA).mean()),
            "coverage": float(((y >= raw_lo) & (y <= raw_hi)).mean()),
            "width": float((raw_hi - raw_lo).mean()),
        },
    }
    for k, p in per.items():
        by_q = conditional_coverage(y, p["lo"], p["hi"], quint)["coverage"].to_numpy()
        w_q = (
            pd.Series(p["hi"] - p["lo"]).groupby(quint, observed=True).mean().to_numpy()
        )
        by_m = conditional_coverage(y, p["lo"], p["hi"], month)["coverage"]
        res[k] = {
            "is": float(p["is"].mean()),
            "crps": float(p["crps"].mean()),
            "coverage": float(((y >= p["lo"]) & (y <= p["hi"])).mean()),
            "width": float((p["hi"] - p["lo"]).mean()),
            "by_quintile": by_q,
            "width_quintile": w_q,
            "worst_month": float(by_m.min()),
        }
    metric = protocol["metric"]
    for v in VARIANTS:
        for name in ("is", "crps"):
            d = (
                pd.Series(per[v][name] - per["base"][name])
                .groupby(days)
                .mean()
                .sort_index()
            )
            ci = block_ci(d.to_numpy(), float(per["base"][name].mean()))
            dm = dm_test_by_day(
                per[v][name],
                per["base"][name],
                days,
                lag=int(metric["dm_hac_lag_days"]),
                horizon=int(metric["dm_horizon"]),
            )
            res[v][f"d_{name}"] = {
                "pct": ci[0],
                "lo": ci[1],
                "hi": ci[2],
                "p": dm.p_value,
            }
    return res


def check_control(results: dict) -> None:
    """Abort unless the base reproduces ``probabilistic_eval.md`` (pre-registered)."""
    for s, r in results.items():
        got, want = r["control"], EXPECTED[s]
        if not all(abs(g - w) <= TOL + 1e-9 for g, w in zip(got, want, strict=True)):
            raise SystemExit(
                f"control failed for {s}: got {got}, report says {want} (IS/cap, CRPS/cap, cover)"
            )


def add_holm(results: dict) -> None:
    keys = [(s, v) for s in results for v in VARIANTS]
    for name in ("is", "crps"):
        adj = holm_adjust([results[s][v][f"d_{name}"]["p"] for s, v in keys])
        for (s, v), p in zip(keys, adj, strict=True):
            results[s][v][f"d_{name}"]["p_holm"] = float(p)


def judge(results: dict, v: str) -> tuple[str, list[str]]:
    """Verdict of variant ``v`` by the pre-registered rule, with the failed checks."""
    notes: list[str] = []
    accepted, rejected = True, False
    for s, r in results.items():
        x, w, c = r[v], r[v]["d_is"], r[v]["d_crps"]
        if not (w["pct"] <= -1.0 and w["hi"] < 0 and w["p_holm"] < 0.05):
            accepted = False
            notes.append(
                f"{LABELS[s]}: interval score {w['pct']:+.2f} % [{w['lo']:+.2f}; {w['hi']:+.2f}], p Holm {w['p_holm']:.3f}"
            )
        if c["pct"] > 0:
            accepted = False
            notes.append(f"{LABELS[s]}: CRPS {c['pct']:+.2f} % (> 0)")
        if abs(x["coverage"] - 0.8) > 0.02:
            accepted = False
            notes.append(
                f"{LABELS[s]}: cobertura {x['coverage']:.3f} fora de 0,80 ± 0,02"
            )
        if worst_dev(x["by_quintile"]) > worst_dev(r["base"]["by_quintile"]):
            accepted = False
            notes.append(
                f"{LABELS[s]}: pior desvio por quintil {worst_dev(x['by_quintile']):.3f} > {worst_dev(r['base']['by_quintile']):.3f} da base"
            )
        if w["lo"] > 0 or c["lo"] > 0:
            rejected = True
            notes.append(f"{LABELS[s]}: piora com IC todo acima de 0")
    if rejected:
        return "rejeitada", notes
    return ("candidata a sombra" if accepted else "inconclusiva"), notes


def hypothesis(results: dict) -> str:
    gains = {v: [results[s][v]["d_is"]["hi"] < 0 for s in results] for v in VARIANTS}
    if any(all(g) for g in gains.values()):
        return "confirmada"
    if not any(any(g) for g in gains.values()):
        return "refutada"
    return "parcial"


def recommendation(results: dict, verdicts: dict) -> str:
    cands = [
        v for v, (verdict, _) in verdicts.items() if verdict == "candidata a sombra"
    ]
    if cands:
        best = min(
            cands,
            key=lambda v: np.mean([results[s][v]["d_is"]["pct"] for s in results]),
        )
        return (
            f"Entrar na sombra prospectiva a variante {NAMES[best]} (menor média de interval score "
            "entre as aceitas); a produção não muda e nenhum resultado aqui promove."
        )
    return (
        "Manter o calibrador de produção das usinas. Nenhuma variante cumpre o pré-registro; "
        "nada entra na sombra por este estudo."
    )


def render(results: dict) -> str:
    out = [HEADER, ""]
    out.append(
        "Gerado por `scripts/experiments/plant_conformal_width.py` em "
        f"{pd.Timestamp.now('UTC-03:00').date().isoformat()}. Período de desenvolvimento "
        "(2025-01-01 a 2026-10-12), **já visto**: evidência, não promoção. Variação = variante − "
        "base, em % da média da base (negativo = melhor). IC 95 %: blocos de 7 dias, 2000 "
        "reamostragens. p de Holm: família de 6 (2 usinas × 3 variantes).\n"
    )
    out.append("### Interval score (α = 0,2) e CRPS completo alinhado\n")
    out.append(
        "| usina | variante | dias | IS base (MW) | IS Δ % [IC 95 %] | p Holm | CRPS base (MW) | CRPS Δ % [IC 95 %] | p Holm (CRPS) |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|")
    for s, r in results.items():
        for v in VARIANTS:
            w, c = r[v]["d_is"], r[v]["d_crps"]
            out.append(
                f"| {LABELS[s]} | {NAMES[v]} | {r['n_days']} | {r['base']['is']:.3f} | "
                f"{w['pct']:+.2f} [{w['lo']:+.2f}; {w['hi']:+.2f}] | {w['p_holm']:.3f} | "
                f"{r['base']['crps']:.3f} | {c['pct']:+.2f} [{c['lo']:+.2f}; {c['hi']:+.2f}] | "
                f"{c['p_holm']:.3f} |"
            )
    out.append("\n### Cobertura do intervalo de 80 % e largura\n")
    out.append(
        "| usina | calibrador | IS (MW) | geral | Q1 | Q2 | Q3 | Q4 | Q5 | pior desvio | pior mês | largura (MW) | largura Q1 / Q5 (MW) |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s, r in results.items():
        for k in ("base", *VARIANTS):
            x = r[k]
            q = " | ".join(f"{u:.3f}" for u in x["by_quintile"])
            out.append(
                f"| {LABELS[s]} | {NAMES[k]} | {x['is']:.3f} | {x['coverage']:.3f} | {q} | "
                f"{worst_dev(x['by_quintile']):.3f} | {x['worst_month']:.3f} | {x['width']:.2f} | "
                f"{x['width_quintile'][0]:.2f} / {x['width_quintile'][-1]:.2f} |"
            )
        w = r["raw"]
        out.append(
            f"| {LABELS[s]} | q10–q90 bruto (referência, não é variante) | {w['is']:.3f} | {w['coverage']:.3f} | | | | | | | | {w['width']:.2f} | |"
        )
    out.append("\n### Veredito contra o pré-registro\n")
    verdicts = {v: judge(results, v) for v in VARIANTS}
    for v, (verdict, notes) in verdicts.items():
        out.append(f"* **{NAMES[v]}: {verdict}.**")
        out.extend(f"  * não atende: {n}" for n in notes)
    out.append(f"\n**Hipótese (o calibrador alarga demais): {hypothesis(results)}.**\n")
    out.append(f"**Recomendação.** {recommendation(results, verdicts)}\n")
    out.append(
        "Controle: a base do script reproduz `probabilistic_eval.md` (IS/capacidade, CRPS/capacidade, cobertura): "
        + "; ".join(
            f"{LABELS[s]} {r['control'][0]:.4f}, {r['control'][1]:.4f}, {r['control'][2]:.3f}"
            for s, r in results.items()
        )
        + ". Linhas pontuadas: "
        + ", ".join(f"{LABELS[s]} {r['n_hours']}" for s, r in results.items())
        + " (descartadas pela interseção das quatro: "
        + ", ".join(str(r["n_dropped"]) for r in results.values())
        + ")."
    )
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc", type=Path, default=DOC)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    protocol = load_protocol()
    results = {}
    for spec in (s for s in specs() if s.id in PLANTS):
        logger.info("%s ...", spec.id)
        results[spec.id] = evaluate(spec, protocol)
    check_control(results)
    add_holm(results)
    text = render(results)
    print(text)
    if not args.no_write:
        doc = args.doc.read_text()
        head, _, rest = doc.partition(f"\n{HEADER}")
        tail = rest.partition(f"\n{NOTES}")[2]  # hand-written reading survives a rerun
        args.doc.write_text(
            head.rstrip("\n") + "\n\n" + text + (f"\n{NOTES}{tail}" if tail else "")
        )
        logger.info("wrote %s", args.doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
