#!/usr/bin/env python
"""Conformal scaled by the power-curve sensitivity vs the production calibrator.

Pre-registered in ``docs/results/ramp_power_curve.md`` (section "Pré-registro", committed
before this ran; hypothesis H51). Variants: (a) score divided by
``max(slope * sigma_models, 0.02)``; (b) the same with
``sigma = sqrt(sigma_models**2 + sigma_phase**2)``. Development holdout only (already
seen): the verdict is evidence, never a promotion. Rewrites the "Resultado" section.

    PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/ramp_power_curve.py
"""

# ruff: noqa: E501
# (the report's markdown table rows are one line each)
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from conformal_level import BLOCK, N_BOOT, SEED, block_ci, load_rows, winkler
from eval_report import ROOT, _has_change, specs
from operational_d1 import ACI_GAMMA, CONFORMAL_WINDOW
from scipy.stats import spearmanr

from evaluation.baselines import NWP_PREFIXES
from evaluation.probabilistic import ramp_mask
from evaluation.protocol import load_protocol
from evaluation.significance import dm_test_by_day, holm_adjust
from models.d1 import (
    HeteroscedasticMedian,
    MondrianMedian,
    column_scale,
    conformalize,
    power_curve_slope,
)

logger = logging.getLogger("ramp_power_curve")
DOC = ROOT / "docs" / "results" / "ramp_power_curve.md"
LABELS = {"ne_eol": "NE eólica", "cacimbas": "Cacimbas", "malhadinha": "Malhadinha"}
RAW = {  # NWP frame of each series, keyed like the calibration rows
    "ne_eol": "operational_d1_preds_mnx_ne_eol_multi",
    "cacimbas": "operational_d1_preds_plant_cacimbas_week_d1",
    "malhadinha": "operational_d1_preds_plant_malhadinha_week_d1",
}
VARIANTS = ("a", "b")
FLOOR = 0.02  # fraction of capacity, fixed a priori
TAU_H = 1.0  # timing error (h) that turns the forecast wind rate into a phase error
KMH_TO_MS = 1 / 3.6
HEADER = "## Resultado"


def model_winds(frame: pd.DataFrame) -> pd.DataFrame:
    """Wind (m/s) of each NWP model: mean over its sites of ``wind_speed_100m``."""
    cols = {}
    for prefix in NWP_PREFIXES:
        pat = re.compile(rf"^{re.escape(prefix)}wind_speed_100m_(?!next_)[a-z]+$")
        names = [c for c in frame.columns if pat.match(c)]
        if names:
            cols[prefix] = frame[names].mean(axis=1) * KMH_TO_MS
    return pd.DataFrame(cols)


def sigma_phase(
    wind: np.ndarray, issue: np.ndarray, hour: np.ndarray, tau: float = TAU_H
) -> np.ndarray:
    """``tau * |v(h+3) - v(h-3)| / dh`` of the same issue (edges clamped to 0 and 23)."""
    v = pd.Series(wind, index=pd.MultiIndex.from_arrays([issue, hour]))
    lo_h, hi_h = np.maximum(hour - 3, 0), np.minimum(hour + 3, 23)
    v_lo = v.reindex(pd.MultiIndex.from_arrays([issue, lo_h])).to_numpy()
    v_hi = v.reindex(pd.MultiIndex.from_arrays([issue, hi_h])).to_numpy()
    return tau * np.abs(v_hi - v_lo) / (hi_h - lo_h)


def add_scales(rows: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Columns ``wind_ms``, ``sigma_mod``, ``sigma_phase``, ``slope``, ``pc_a``, ``pc_b``."""
    raw = raw.assign(
        issue_date=pd.to_datetime(raw["issue_date"]).astype("datetime64[ns]")
    )
    raw = raw.set_index(["issue_date", "hour"])
    key = pd.MultiIndex.from_arrays([rows["issue_date"], rows["hour"]])
    winds = model_winds(raw).reindex(key)
    out = rows.copy()
    out["wind_ms"] = winds.mean(axis=1).to_numpy()
    # fewer than 2 models: no spread -> the floor applies (sigma = 0)
    sigma_mod = winds.std(axis=1, ddof=0).where(winds.notna().sum(axis=1) >= 2, 0.0)
    out["sigma_mod"] = sigma_mod.to_numpy()
    out["sigma_phase"] = sigma_phase(
        out["wind_ms"].to_numpy(float),
        out["issue_date"].to_numpy(),
        out["hour"].to_numpy(int),
    )
    out["slope"] = power_curve_slope(out)
    sigma_b = np.sqrt(out["sigma_mod"] ** 2 + out["sigma_phase"].fillna(0.0) ** 2)
    out["pc_a"] = np.maximum(out["slope"] * out["sigma_mod"], FLOOR)
    out["pc_b"] = np.maximum(out["slope"] * sigma_b, FLOOR)
    return out.assign(
        **{c: out[c].where(out["slope"].notna()) for c in ("pc_a", "pc_b")}
    )


def calibrator(kind: str) -> MondrianMedian:
    """Production calibrator of a wind series (``base``) or a pre-registered variant."""
    kw = {"miscoverage": 0.2, "gamma": ACI_GAMMA}
    if kind == "base":
        return MondrianMedian(CONFORMAL_WINDOW, **kw)
    return HeteroscedasticMedian(
        CONFORMAL_WINDOW, score_scale=column_scale(f"pc_{kind}"), **kw
    )


def _blocks(m: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, m - BLOCK + 1, size=(N_BOOT, int(np.ceil(m / BLOCK))))
    return (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :m]


def coverage_ci(
    days: np.ndarray, hit_v: np.ndarray, hit_b: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    """Coverage of the variant on ``mask`` rows and its change vs the base, 95 % CI.

    Moving blocks of 7 issue days; the coverage is recomputed in every resample (ratio of
    sums), so days with more masked rows weigh more, as in the point estimate.
    """
    frame = (
        pd.DataFrame(
            {
                "n": mask.astype(float),
                "v": (hit_v & mask).astype(float),
                "b": (hit_b & mask).astype(float),
            }
        )
        .groupby(days, sort=True)
        .sum()
    )
    n, v, b = frame["n"].to_numpy(), frame["v"].to_numpy(), frame["b"].to_numpy()
    idx = _blocks(len(frame))
    cov_v = v[idx].sum(1) / n[idx].sum(1)
    delta = (v[idx].sum(1) - b[idx].sum(1)) / n[idx].sum(1)
    q = lambda x: [float(u) for u in np.percentile(x, [2.5, 97.5])]  # noqa: E731
    return {
        "cov": float(v.sum() / n.sum()),
        "cov_lo": q(cov_v)[0],
        "cov_hi": q(cov_v)[1],
        "delta": float((v.sum() - b.sum()) / n.sum()),
        "delta_lo": q(delta)[0],
        "delta_hi": q(delta)[1],
    }


def evaluate(spec, protocol: dict) -> dict:
    rows = load_rows(spec, protocol)
    raw = pd.read_parquet(ROOT / "data" / "processed" / f"{RAW[spec.id]}.parquet")
    rows = add_scales(rows, raw)
    runs = {
        k: conformalize(rows, calibrator(k)).reindex(rows.index)
        for k in ("base", *VARIANTS)
    }
    # Controls: with no option, or a constant scale, the subclass IS the base.
    ones = rows.assign(one=1.0)
    kw = {"miscoverage": 0.2, "gamma": ACI_GAMMA}
    checks = {
        "default": conformalize(rows, HeteroscedasticMedian(CONFORMAL_WINDOW, **kw)),
        "constante": conformalize(
            ones,
            HeteroscedasticMedian(
                CONFORMAL_WINDOW, score_scale=column_scale("one"), **kw
            ),
        ),
    }
    bit_equal = {
        name: bool(
            np.array_equal(
                c["conf_lo"].to_numpy(),
                runs["base"]["conf_lo"].to_numpy(),
                equal_nan=True,
            )
            and np.array_equal(
                c["conf_hi"].to_numpy(),
                runs["base"]["conf_hi"].to_numpy(),
                equal_nan=True,
            )
        )
        for name, c in checks.items()
    }
    ok = (rows["phase"] == "dev") & rows["y"].notna()
    for r in runs.values():
        ok &= np.isfinite(r["conf_lo"]) & np.isfinite(r["conf_hi"])
    sub = rows[ok].reset_index(drop=True)
    sel = ok.to_numpy()
    y = sub["y"].to_numpy(float)
    days = sub["issue_date"].to_numpy()
    per = {}
    for k, r in runs.items():
        lo, hi = (
            r.loc[sel, "conf_lo"].to_numpy(float),
            r.loc[sel, "conf_hi"].to_numpy(float),
        )
        per[k] = {
            "lo": lo,
            "hi": hi,
            "wink": winkler(y, lo, hi),
            "hit": (y >= lo) & (y <= hi),
        }
    metric = protocol["metric"]
    ramp = ramp_mask(
        y,
        days,
        sub["hour"].to_numpy(),
        quantile=float(metric["ramp_quantile"]),
        horizon=int(metric["ramp_horizon_hours"]),
    )
    has = _has_change(sub, int(metric["ramp_horizon_hours"]))
    ramp_rows = ramp & has
    other_rows = ~ramp & has
    month = pd.DatetimeIndex(sub["target_time"]).strftime("%Y-%m")
    res: dict = {
        "n_days": int(sub["issue_date"].nunique()),
        "n_hours": len(sub),
        "n_ramp": int(ramp_rows.sum()),
        "bit_equal": bit_equal,
        "floor_share": {v: float((sub[f"pc_{v}"] <= FLOOR).mean()) for v in VARIANTS},
    }
    # Post-hoc, descriptive (added after the verdict, no criterion): does the scale
    # carry the signal the hypothesis needs, i.e. does it rank the median error?
    err = np.abs(y - sub["q0.5"].to_numpy(float)) / sub["cap"].to_numpy(float)
    res["spearman"] = {
        name: [
            float(spearmanr(err[m], sub.loc[m, name], nan_policy="omit")[0])
            for m in (np.ones(len(sub), bool), ramp_rows)
        ]
        for name in ("slope", "sigma_mod", "sigma_phase", "pc_a", "pc_b")
    }
    for k, p in per.items():
        res[k] = {
            "wink": float(p["wink"].mean()),
            "coverage": float(p["hit"].mean()),
            "ramp": float(p["hit"][ramp_rows].mean()),
            "other": float(p["hit"][other_rows].mean()),
            "width": float((p["hi"] - p["lo"]).mean()),
            "worst_month": float(pd.Series(p["hit"]).groupby(month).mean().min()),
        }
    for v in VARIANTS:
        d = (
            pd.Series(per[v]["wink"] - per["base"]["wink"])
            .groupby(days)
            .mean()
            .sort_index()
        )
        pct, lo, hi = block_ci(d.to_numpy(), float(per["base"]["wink"].mean()))
        dm = dm_test_by_day(
            per[v]["wink"],
            per["base"]["wink"],
            days,
            lag=int(metric["dm_hac_lag_days"]),
            horizon=int(metric["dm_horizon"]),
        )
        res[v]["d_wink"] = {"pct": pct, "lo": lo, "hi": hi, "p": dm.p_value}
        res[v]["ramp_ci"] = coverage_ci(
            days, per[v]["hit"], per["base"]["hit"], ramp_rows
        )
        res[v]["all_ci"] = coverage_ci(
            days, per[v]["hit"], per["base"]["hit"], np.ones(len(y), bool)
        )
    return res


def add_holm(results: dict) -> None:
    keys = [(s, v) for s in results for v in VARIANTS]
    adj = holm_adjust([results[s][v]["d_wink"]["p"] for s, v in keys], m=len(keys))
    for (s, v), p in zip(keys, adj, strict=True):
        results[s][v]["d_wink"]["p_holm"] = float(p)


def judge(results: dict, v: str) -> tuple[str, list[str]]:
    """Verdict of variant ``v`` by the pre-registered rule; with the failed checks."""
    notes: list[str] = []
    accepted, rejected = True, False
    for s, r in results.items():
        x, w = r[v], r[v]["d_wink"]
        if x["ramp"] < 0.77:
            accepted = False
            notes.append(f"{LABELS[s]}: cobertura em rampa {x['ramp']:.3f} < 0,77")
        if w["hi"] > 0.5:
            accepted = False
            notes.append(
                f"{LABELS[s]}: IC do Winkler passa de +0,5 % ([{w['lo']:+.2f}; {w['hi']:+.2f}])"
            )
        if not 0.78 <= x["coverage"] <= 0.82:
            accepted = False
            notes.append(
                f"{LABELS[s]}: cobertura geral {x['coverage']:.3f} fora de 0,80 ± 0,02"
            )
        if w["pct"] > 0 and w["p_holm"] < 0.05:
            rejected = True
            notes.append(
                f"{LABELS[s]}: Winkler piora {w['pct']:+.2f} % com p Holm {w['p_holm']:.3f}"
            )
    ne = results["ne_eol"]
    if ne[v]["ramp"] <= ne["base"]["ramp"]:
        rejected = True
        notes.append("NE eólica sem ganho de cobertura em rampa sobre a base")
    if rejected:
        return "rejeitada", notes
    return ("candidata a sombra" if accepted else "inconclusiva"), notes


def render(results: dict) -> str:
    out = [HEADER, ""]
    out.append(
        "Gerado por `scripts/experiments/ramp_power_curve.py` em "
        f"{pd.Timestamp.now('UTC-03:00').date().isoformat()}. Período de desenvolvimento "
        "(2025-01-01 a 2026-10-12), **já visto**: evidência, não promoção. Variação = "
        "variante − base, em % da média da base (negativo = melhor). IC 95 %: blocos de 7 "
        "dias, 2000 reamostragens. p de Holm: família de 6 (3 séries × 2 variantes).\n"
    )
    out.append("### Interval score (Winkler α = 0,2)\n")
    out.append(
        "| série | variante | dias | Winkler base | Winkler Δ % [IC 95 %] | p Holm | piso ativo |"
    )
    out.append("|---|---|---|---|---|---|---|")
    for s, r in results.items():
        for v in VARIANTS:
            w = r[v]["d_wink"]
            out.append(
                f"| {LABELS[s]} | ({v}) | {r['n_days']} | {r['base']['wink']:.2f} MW | "
                f"{w['pct']:+.2f} [{w['lo']:+.2f}; {w['hi']:+.2f}] | {w['p_holm']:.3f} | "
                f"{100 * r['floor_share'][v]:.0f} % |"
            )
    out.append("\n### Cobertura do intervalo de 80 %\n")
    out.append(
        "| série | calibrador | geral | rampa [IC 95 %] | Δ rampa vs base (pp) [IC 95 %] | fora de rampa | pior mês | largura (MW) | horas de rampa |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|")
    for s, r in results.items():
        for k, name in (("base", "base"), ("a", "(a)"), ("b", "(b)")):
            x = r[k]
            if k == "base":
                ci = ""
                delta = ""
            else:
                c = x["ramp_ci"]
                ci = f" [{c['cov_lo']:.3f}; {c['cov_hi']:.3f}]"
                delta = f"{100 * c['delta']:+.1f} [{100 * c['delta_lo']:+.1f}; {100 * c['delta_hi']:+.1f}]"
            out.append(
                f"| {LABELS[s]} | {name} | {x['coverage']:.3f} | {x['ramp']:.3f}{ci} | {delta} | "
                f"{x['other']:.3f} | {x['worst_month']:.3f} | {x['width']:.1f} | {r['n_ramp']} |"
            )
    out.append(
        "\n### Diagnóstico descritivo (acrescentado depois do veredito, sem critério)\n"
    )
    out.append(
        "Correlação de Spearman entre o erro absoluto da mediana (|y − q50| / capacidade) e "
        "cada componente da escala, em todas as linhas pontuadas / só nas horas de rampa. "
        "Se a hipótese física valesse, `pc_a` e `pc_b` teriam correlação positiva clara.\n"
    )
    out.append("| série | inclinação | σ modelos | σ fase | pc_a | pc_b |")
    out.append("|---|---|---|---|---|---|")
    for s, r in results.items():
        cells = " | ".join(
            f"{r['spearman'][c][0]:+.2f} / {r['spearman'][c][1]:+.2f}"
            for c in ("slope", "sigma_mod", "sigma_phase", "pc_a", "pc_b")
        )
        out.append(f"| {LABELS[s]} | {cells} |")
    out.append("\n### Veredito contra o pré-registro\n")
    verdicts = {v: judge(results, v) for v in VARIANTS}
    for v, (verdict, notes) in verdicts.items():
        out.append(f"* **({v}): {verdict}.**")
        out.extend(f"  * não atende: {n}" for n in notes)
    out.append(
        "\nControle: o `HeteroscedasticMedian` sem opção e com escala constante 1 reproduz o "
        "calibrador de produção bit a bit: "
        + ", ".join(
            f"{LABELS[s]} (padrão {'sim' if r['bit_equal']['default'] else 'NÃO'}, "
            f"constante {'sim' if r['bit_equal']['constante'] else 'NÃO'})"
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
    results = {}
    for spec in (s for s in specs() if s.id in LABELS):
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
