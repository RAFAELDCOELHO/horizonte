#!/usr/bin/env python
"""Level-scaled and ramp-Mondrian conformal vs the production calibrator.

Pre-registered in ``docs/results/conformal_level.md`` (section "Pré-registro", committed
before this ran). Variants: (a) score divided by ``sqrt(l(1-l)) + 0.15``; (b) (a) plus a
Mondrian ramp group. Development holdout only (already seen): the verdict is evidence,
never a promotion. Rewrites the "Resultado" section of the .md.

    PYTHONPATH=src:scripts python scripts/experiments/conformal_level.py
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from eval_report import (
    ROOT,
    Spec,
    _dev_rows,
    _has_change,
    _series_for,
    eligible,
    specs,
)
from operational_d1 import ACI_GAMMA, CONFORMAL_WINDOW, SUNRISE_HOURS

from evaluation.probabilistic import (
    DENSE_LEVELS,
    aligned_quantiles,
    conditional_coverage,
    crps_dense_per_obs,
    ramp_mask,
)
from evaluation.protocol import load_protocol
from evaluation.significance import dm_test_by_day, holm_adjust
from models.d1 import HeteroscedasticMedian, MondrianMedian, conformalize, level_scale

logger = logging.getLogger("conformal_level")
DOC = ROOT / "docs" / "results" / "conformal_level.md"
LABELS = {
    "ne_sol": "NE solar",
    "ne_eol": "NE eólica",
    "cacimbas": "Cacimbas",
    "malhadinha": "Malhadinha",
}
WIND = ("ne_eol", "cacimbas", "malhadinha")
VARIANTS = ("a", "b")
ALPHA_W = 0.2  # Winkler of the 80 % interval
N_BOOT, BLOCK, SEED = 2000, 7, 0
HEADER = "## Resultado"


def calibrator(kind: str, tech: str) -> MondrianMedian:
    """Production calibrator of the source (``kind='base'``) or a pre-registered variant."""
    kw = {"miscoverage": 0.2, "gamma": ACI_GAMMA}
    if tech == "sol":
        kw["normalised_hours"] = SUNRISE_HOURS
    if kind == "base":
        return MondrianMedian(CONFORMAL_WINDOW, **kw)
    return HeteroscedasticMedian(
        CONFORMAL_WINDOW, score_scale=level_scale("cap"), ramp_group=kind == "b", **kw
    )


class Recorder:
    """Calibrator wrapper that also records the aligned dense quantiles of each row.

    Same construction as ``evaluation.probabilistic._DenseRecorder`` (window quantiles
    warped onto the delivered q10/q50/q90) but the window of a row is the one that
    offset it: its ramp group for variant (b).
    """

    def __init__(self, inner: MondrianMedian) -> None:
        self.inner = inner
        self.chunks: list[pd.DataFrame] = []

    def update(self, rows: pd.DataFrame) -> None:
        self.inner.update(rows)

    def interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.inner.interval(rows)
        hours = rows["hour"].to_numpy(int)
        if isinstance(self.inner, HeteroscedasticMedian):
            deltas = (
                self.inner._delta(rows)
                if self.inner._ramp
                else np.full(len(rows), np.nan)
            )
            windows = [
                self.inner._group_window(h, d)
                for h, d in zip(hours, deltas, strict=True)
            ]
        else:
            windows = [
                np.fromiter(self.inner._residuals.get(int(h), []), float) for h in hours
            ]
        offsets = np.vstack(
            [
                np.quantile(w, DENSE_LEVELS)
                if len(w)
                else np.full(len(DENSE_LEVELS), np.nan)
                for w in windows
            ]
        )
        median = rows["q0.5"].to_numpy(float)
        spread = self.inner._spread(rows)
        aligned = aligned_quantiles(
            median, offsets, lo, hi, DENSE_LEVELS, spread=spread
        )
        self.chunks.append(
            pd.DataFrame(aligned, index=rows.index, columns=DENSE_LEVELS)
        )
        return lo, hi


def run_variant(rows: pd.DataFrame, kind: str, tech: str) -> pd.DataFrame:
    """Walk-forward conformal pass; returns conf_lo, conf_hi and the dense columns."""
    rec = Recorder(calibrator(kind, tech))
    out = conformalize(rows, rec)
    dense = pd.concat(rec.chunks).reindex(rows.index)
    out = out.reindex(rows.index)
    return out[["conf_lo", "conf_hi"]].join(dense)


def load_rows(spec: Spec, protocol: dict) -> pd.DataFrame:
    """Warm-up + development rows (no prospective) with the capacity at issue."""
    gen = _series_for(spec)
    rows = _dev_rows(spec, gen)
    if spec.id.startswith("ne_"):
        raw = pd.read_parquet(
            ROOT
            / "data"
            / "processed"
            / f"operational_d1_preds_mnx_{spec.id}_multi.parquet"
        )
        assert len(raw) == len(rows)
        rows["cap"] = raw["scale"].to_numpy(float)  # trailing 365 d peak at issue
    else:
        rows["cap"] = spec.capacity
    dev = protocol["holdout"]["development"]
    rows = rows[rows["issue_date"] <= pd.Timestamp(dev["end"])]
    rows["phase"] = np.where(
        rows["issue_date"] < pd.Timestamp(dev["start"]), "warmup", "dev"
    )
    return rows.sort_values(["issue_date", "target_time"]).reset_index(drop=True)


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return (hi - lo) + (2 / ALPHA_W) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def block_ci(diff: np.ndarray, base_mean: float) -> tuple[float, float, float]:
    """Mean and 95 % CI (moving blocks of 7 days) of the daily difference, as % of base."""
    m = len(diff)
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, m - BLOCK + 1, size=(N_BOOT, int(np.ceil(m / BLOCK))))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :m]
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return tuple(100 * x / base_mean for x in (diff.mean(), lo, hi))  # type: ignore[return-value]


def evaluate(spec: Spec, protocol: dict) -> dict:
    rows = load_rows(spec, protocol)
    runs = {k: run_variant(rows, k, spec.tech) for k in ("base", *VARIANTS)}
    # The default subclass is the base: bit-for-bit check on the real series.
    plain = rows.copy()
    check = conformalize(
        plain,
        HeteroscedasticMedian(
            CONFORMAL_WINDOW,
            **{
                "miscoverage": 0.2,
                "gamma": ACI_GAMMA,
                **({"normalised_hours": SUNRISE_HOURS} if spec.tech == "sol" else {}),
            },
        ),
    )
    bit_equal = bool(
        np.array_equal(
            check["conf_lo"].to_numpy(),
            runs["base"]["conf_lo"].to_numpy(),
            equal_nan=True,
        )
        and np.array_equal(
            check["conf_hi"].to_numpy(),
            runs["base"]["conf_hi"].to_numpy(),
            equal_nan=True,
        )
    )
    ok = pd.Series(True, index=rows.index)
    frames = {}
    for k, r in runs.items():
        f = rows.assign(conf_lo=r["conf_lo"], conf_hi=r["conf_hi"])
        f.attrs["dense"] = r[list(DENSE_LEVELS)].to_numpy()
        frames[k] = f
        ok &= eligible(f, "dev", spec)
    sub = rows[ok].reset_index(drop=True)
    y = sub["y"].to_numpy(float)
    days = sub["issue_date"].to_numpy()
    sel = ok.to_numpy()
    per = {}
    for k, f in frames.items():
        lo = f.loc[ok, "conf_lo"].to_numpy(float)
        hi = f.loc[ok, "conf_hi"].to_numpy(float)
        per[k] = {
            "lo": lo,
            "hi": hi,
            "wink": winkler(y, lo, hi),
            "crps": crps_dense_per_obs(y, f.attrs["dense"][sel]),
        }
    q50 = sub["q0.5"].to_numpy(float)
    quint = pd.qcut(
        pd.Series(q50).rank(method="first"), 5, labels=[1, 2, 3, 4, 5]
    ).to_numpy()
    metric = protocol["metric"]
    ramp = ramp_mask(
        y,
        sub["issue_date"].to_numpy(),
        sub["hour"].to_numpy(),
        quantile=float(metric["ramp_quantile"]),
        horizon=int(metric["ramp_horizon_hours"]),
    )
    has = _has_change(sub, int(metric["ramp_horizon_hours"]))
    month = pd.DatetimeIndex(sub["target_time"]).strftime("%Y-%m")
    res: dict = {
        "n_days": int(sub["issue_date"].nunique()),
        "n_hours": len(sub),
        "bit_equal": bit_equal,
    }
    for k, p in per.items():
        cov = ((y >= p["lo"]) & (y <= p["hi"])).astype(float)
        by_q = conditional_coverage(y, p["lo"], p["hi"], quint)["coverage"].to_numpy()
        by_r = conditional_coverage(
            y[has], p["lo"][has], p["hi"][has], np.where(ramp, "ramp", "other")[has]
        )["coverage"]
        by_m = conditional_coverage(y, p["lo"], p["hi"], month)["coverage"]
        res[k] = {
            "wink": float(p["wink"].mean()),
            "crps": float(p["crps"].mean()),
            "coverage": float(cov.mean()),
            "width": float((p["hi"] - p["lo"]).mean()),
            "by_quintile": by_q,
            "ramp": float(by_r["ramp"]),
            "other": float(by_r["other"]),
            "worst_month": float(by_m.min()),
        }
    for v in VARIANTS:
        for name in ("wink", "crps"):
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


def add_holm(results: dict) -> None:
    for name in ("wink", "crps"):
        keys = [(s, v) for s in results for v in VARIANTS]
        adj = holm_adjust([results[s][v][f"d_{name}"]["p"] for s, v in keys])
        for (s, v), p in zip(keys, adj, strict=True):
            results[s][v][f"d_{name}"]["p_holm"] = float(p)


def judge(results: dict, v: str) -> tuple[str, list[str]]:
    """Verdict of variant ``v`` by the pre-registered rule; with the failed checks."""
    notes: list[str] = []
    accepted = True
    rejected = False
    for s in WIND:
        r = results[s][v]
        w, c = r["d_wink"], r["d_crps"]
        if not (w["pct"] <= -1.0 and w["hi"] < 0 and w["p_holm"] < 0.05):
            accepted = False
            notes.append(
                f"{LABELS[s]}: Winkler {w['pct']:+.2f} % [{w['lo']:+.2f}; {w['hi']:+.2f}], p Holm {w['p_holm']:.3f}"
            )
        if c["pct"] > 0:
            accepted = False
            notes.append(f"{LABELS[s]}: CRPS {c['pct']:+.2f} % (> 0)")
        q = results[s][v]["by_quintile"]
        if not ((q >= 0.76) & (q <= 0.84)).all():
            accepted = False
            notes.append(
                f"{LABELS[s]}: quintil fora de 0,80 ± 0,04 (mín {q.min():.3f}, máx {q.max():.3f})"
            )
        if r["ramp"] < 0.77:
            accepted = False
            notes.append(f"{LABELS[s]}: cobertura em rampa {r['ramp']:.3f} < 0,77")
    for s in results:
        r = results[s][v]
        if r["d_wink"]["lo"] > 0 or r["d_crps"]["lo"] > 0:
            rejected = True
            notes.append(f"{LABELS[s]}: piora com IC todo acima de 0")
    sol = results["ne_sol"][v]
    if (
        sol["d_wink"]["pct"] > 0
        or sol["d_crps"]["pct"] > 0
        or sol["d_wink"]["hi"] > 1.0
    ):
        accepted = False
        rejected = True
        notes.append("NE solar piora")
    if results["ne_eol"][v]["d_wink"]["pct"] >= 0:
        rejected = True
        notes.append("NE eólica sem ganho pontual de Winkler")
    if rejected:
        return "rejeitada", notes
    return ("candidata a sombra" if accepted else "inconclusiva"), notes


def render(results: dict) -> str:
    out = [HEADER, ""]
    out.append(
        "Gerado por `scripts/experiments/conformal_level.py` em "
        f"{pd.Timestamp.now('UTC-03:00').date().isoformat()}. Período de desenvolvimento "
        "(2025-01-01 a 2026-10-12), **já visto**: evidência, não promoção. Variação = "
        "variante − base, em % da média da base (negativo = melhor). IC 95 %: blocos de 7 "
        "dias, 2000 reamostragens. p de Holm: família de 8 (4 séries × 2 variantes).\n"
    )
    out.append("### Winkler (α = 0,2) e CRPS completo alinhado\n")
    out.append(
        "| série | variante | dias | Winkler base | Winkler Δ % [IC 95 %] | p Holm | CRPS base | CRPS Δ % [IC 95 %] | p Holm (CRPS) |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|")
    for s, r in results.items():
        for v in VARIANTS:
            w, c = r[v]["d_wink"], r[v]["d_crps"]
            out.append(
                f"| {LABELS[s]} | ({v}) | {r['n_days']} | {r['base']['wink']:.2f} MW | "
                f"{w['pct']:+.2f} [{w['lo']:+.2f}; {w['hi']:+.2f}] | {w['p_holm']:.3f} | "
                f"{r['base']['crps']:.2f} MW | {c['pct']:+.2f} [{c['lo']:+.2f}; {c['hi']:+.2f}] | "
                f"{c['p_holm']:.3f} |"
            )
    out.append("\n### Cobertura do intervalo de 80 %\n")
    out.append(
        "| série | calibrador | geral | Q1 | Q2 | Q3 | Q4 | Q5 | rampa | demais | pior mês | largura (MW) |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s, r in results.items():
        for k, name in (("base", "base"), ("a", "(a)"), ("b", "(b)")):
            x = r[k]
            q = " | ".join(f"{u:.3f}" for u in x["by_quintile"])
            out.append(
                f"| {LABELS[s]} | {name} | {x['coverage']:.3f} | {q} | {x['ramp']:.3f} | "
                f"{x['other']:.3f} | {x['worst_month']:.3f} | {x['width']:.1f} |"
            )
    out.append("\n### Veredito contra o pré-registro\n")
    verdicts = {v: judge(results, v) for v in VARIANTS}
    for v, (verdict, notes) in verdicts.items():
        out.append(f"* **({v}): {verdict}.**")
        out.extend(f"  * não atende: {n}" for n in notes)
    out.append(
        "\nControle: o calibrador `HeteroscedasticMedian` sem opções reproduz o de produção "
        "bit a bit em todas as séries: "
        + ", ".join(
            f"{LABELS[s]} {'sim' if r['bit_equal'] else 'NÃO'}"
            for s, r in results.items()
        )
        + "."
    )
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--doc", type=Path, default=DOC)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    protocol = load_protocol()
    wanted = set(protocol["series"]["ids"])
    results = {}
    for spec in (s for s in specs() if s.id in wanted):
        logger.info("%s ...", spec.id)
        results[spec.id] = evaluate(spec, protocol)
    add_holm(results)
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
