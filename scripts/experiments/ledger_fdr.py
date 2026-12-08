#!/usr/bin/env python
"""Benjamini-Hochberg and Bonferroni over the p-values the ledger's verdicts registered.

Input: ``P_VALUES`` below, transcribed from ``docs/results/*.md`` (file:line in the
``src`` column), nothing recomputed. Output: the markdown of the ledger section
"Correção sobre o conjunto" (``docs/results/hypothesis_ledger.md``). Reads no data.

``p`` is the registered value. When a doc registers only the Holm-adjusted p of its
own family, that adjusted value is used: Holm >= raw, so it is an upper bound and the
correction here is conservative (a comparison that falls may have survived with the raw
p). Values printed as 0.0000 or 0.000 are taken at the rounding bound (5e-5, 5e-4).

    PYTHONPATH=src:scripts/experiments python scripts/experiments/ledger_fdr.py
"""

# ruff: noqa: E501
# (long markdown rows and transcribed p-value rows)
from __future__ import annotations

import numpy as np

Q = 0.05
M_VERDICTS = 249  # comparisons de veredito of the ledger (docs without p count as p = 1)

# (id, comparison, p, kind, effect, src). kind: raw = unadjusted p; holm = Holm-adjusted
# p of the doc's own family (upper bound of the raw one). effect: + candidate better,
# - candidate worse, 0 no difference (sign of the point estimate of the metric tested).
P_VALUES: list[tuple[str, str, float, str, str, str]] = [
    *[
        ("H06", f"{s} contra {r}", 5e-5, "holm", "+", "probabilistic_eval.md:221-231")
        for s in ("NE solar", "NE eólica", "Cacimbas", "Malhadinha")
        for r in ("persistência", "climatologia")
    ],
    ("H38", "ne_eol A contra P", 0.0001, "raw", "+", "aifs_d1.md:139"),
    ("H38", "malhadinha A contra P", 0.0005, "raw", "+", "aifs_d1.md:140"),
    ("H38", "cacimbas A contra P", 0.0207, "raw", "+", "aifs_d1.md:141"),
    ("H38", "ne_sol A contra P", 0.3555, "raw", "+", "aifs_d1.md:142"),
    ("H39", "(a) NE solar, Winkler", 1.0, "holm", "+", "conformal_level.md:113"),
    ("H39", "(a) NE eólica, Winkler", 5e-4, "holm", "+", "conformal_level.md:115"),
    ("H39", "(a) Cacimbas, Winkler", 0.004, "holm", "+", "conformal_level.md:117"),
    ("H39", "(a) Malhadinha, Winkler", 5e-4, "holm", "+", "conformal_level.md:119"),
    ("H40", "(b) NE solar, Winkler", 5e-4, "holm", "-", "conformal_level.md:114"),
    ("H40", "(b) NE eólica, Winkler", 1.0, "holm", "0", "conformal_level.md:116"),
    ("H40", "(b) Cacimbas, Winkler", 0.045, "holm", "-", "conformal_level.md:118"),
    ("H40", "(b) Malhadinha, Winkler", 1.0, "holm", "0", "conformal_level.md:120"),
    ("H48", "Cacimbas (a) sem ACI, IS", 0.519, "holm", "+", "plant_conformal_width.md:122"),
    ("H48", "Cacimbas (b) CQR por hora, IS", 0.003, "holm", "+", "plant_conformal_width.md:123"),
    ("H48", "Cacimbas (c) CQR multiplicativo, IS", 0.003, "holm", "+", "plant_conformal_width.md:124"),
    ("H48", "Malhadinha (a) sem ACI, IS", 0.939, "holm", "0", "plant_conformal_width.md:125"),
    ("H48", "Malhadinha (b) CQR por hora, IS", 0.010, "holm", "+", "plant_conformal_width.md:126"),
    ("H48", "Malhadinha (c) CQR multiplicativo, IS", 0.015, "holm", "+", "plant_conformal_width.md:127"),
    ("H50", "ne_eol A contra P, RMSE do q50", 0.0012, "raw", "+", "ne_nwp_points.md:123"),
    *[
        ("H51", f"{s} {v}, Winkler", 5e-4, "holm", "-", f"ramp_power_curve.md:{n}")
        for s, v, n in (
            ("NE eólica", "(a)", 135),
            ("NE eólica", "(b)", 136),
            ("Cacimbas", "(a)", 137),
            ("Cacimbas", "(b)", 138),
            ("Malhadinha", "(a)", 139),
            ("Malhadinha", "(b)", 140),
        )
    ],
    ("H52", "NE eólica, RMSE de rampa deslocado", 5e-5, "holm", "+", "ramp_phase.md:158"),
    ("H52", "Cacimbas, RMSE de rampa deslocado", 5e-5, "holm", "+", "ramp_phase.md:159"),
    ("H52", "Malhadinha, RMSE de rampa deslocado", 5e-5, "holm", "+", "ramp_phase.md:160"),
    ("H53", "NE solar, A contra P, RMSE de dia", 0.2841, "raw", "+", "ne_solar_points.md:117"),
    ("H54", "NE solar, A contra P, RMSE de dia", 0.9590, "raw", "-", "solar_precip_dew.md:64"),
    ("H56", "ne_eol E contra P, RMSE do q50", 0.0001, "raw", "+", "ne_wind_ensemble.md:106"),
    ("H56", "ne_eol E contra B, RMSE do q50", 0.0253, "raw", "+", "ne_wind_ensemble.md:107"),
    ("H57", "NE solar, P contra R, CRPS completo", 0.00159, "raw", "+", "strong_baseline.md"),
    ("H57", "NE eólica, P contra R, CRPS completo", 2.4e-6, "raw", "+", "strong_baseline.md"),
    ("H57", "Cacimbas, P contra R, CRPS completo", 8.4e-10, "raw", "+", "strong_baseline.md"),
    ("H57", "Malhadinha, P contra R, CRPS completo", 1.9e-10, "raw", "+", "strong_baseline.md"),
        ("H59", "Cacimbas, Mondrian de rampa prevista contra a base, Winkler", 0.21, "raw", "-", "cacimbas_ramps.md"),
("H61", "eólica NE, produção contra val_previsao do ONS", 1.8e-5, "raw", "+", "ons_compare_ne.md:104"),
    ("H61", "eólica NE, produção contra val_programado do ONS", 1.8e-19, "raw", "-", "ons_compare_ne.md:105"),
    ("H61", "solar NE, produção contra val_previsao do ONS", 6.6e-24, "raw", "+", "ons_compare_ne.md:106"),
    ("H61", "solar NE, produção contra val_programado do ONS", 2.0e-5, "raw", "-", "ons_compare_ne.md:107"),
    ("H65", "eólica NE, ours_pot (corte ex post) contra val_previsao, RMSE", 1.5e-13, "raw", "+", "ons_potential_ne.md:71"),
    ("H65", "eólica NE, ours_pot_lag2 contra val_previsao, RMSE", 0.18, "raw", "0", "ons_potential_ne.md:72"),
    ("H65", "solar NE, ours_pot (corte ex post) contra val_previsao, RMSE", 5.2e-10, "raw", "-", "ons_potential_ne.md:73"),
    ("H65", "solar NE, ours_pot_lag2 contra val_previsao, RMSE", 1.7e-24, "raw", "-", "ons_potential_ne.md:74"),
]


# Post hoc, kept OUT of ``P_VALUES`` and of every count: they come from a run with the
# pre-registered guards waived (H58 hole guard failed), so the verdict has no p-value.
POSTHOC_P_VALUES: list[tuple[str, str, float, str]] = [
    ("H58", "Cacimbas, A (IFS 9 km no lugar do 0,25°) contra P, RMSE do q50", 0.4536, "cacimbas_ifs9km.md"),
    ("H58", "Cacimbas, B (IFS 9 km somado ao 0,25°) contra P, RMSE do q50", 0.1250, "cacimbas_ifs9km.md"),
]


def bh_adjust(p: np.ndarray, m: int | None = None) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values) for ``len(p)`` tests inside a
    family of ``m >= len(p)`` (the missing ``m - len(p)`` tests count as p = 1)."""
    p = np.asarray(p, float)
    m = len(p) if m is None else m
    if m < len(p):
        raise ValueError("m is smaller than the number of p-values")
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]  # step-up: monotone from the top
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def bonferroni(p: np.ndarray, m: int | None = None) -> np.ndarray:
    p = np.asarray(p, float)
    return np.minimum(p * (len(p) if m is None else m), 1.0)


def analyse(rows=P_VALUES, q: float = Q, m_all: int = M_VERDICTS) -> dict:
    p = np.array([r[2] for r in rows])
    raw_only = np.array([r[3] == "raw" for r in rows])
    arms = {
        "bh_n": bh_adjust(p),
        "bh_all": bh_adjust(p, m_all),
        "bonf_n": bonferroni(p),
        "bonf_all": bonferroni(p, m_all),
    }
    # sensitivity: only the unadjusted p-values (no Holm of the doc's own family)
    pr = p[raw_only]
    arms_raw = {"bh_raw": bh_adjust(pr), "bonf_raw": bonferroni(pr)}
    return {"p": p, "raw_only": raw_only, "arms": arms, "arms_raw": arms_raw, "q": q}


def render(rows=P_VALUES, q: float = Q, m_all: int = M_VERDICTS) -> str:
    a = analyse(rows, q, m_all)
    n = len(rows)
    lines = [
        "| id | comparação | p usado | tipo | efeito | q BH (N = "
        f"{n}) | q BH (m = {m_all}) | Bonf. (N) | Bonf. (m = {m_all}) | BH N | BH m |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, (hid, label, p, kind, eff, _src) in enumerate(rows):
        ar = a["arms"]
        ok = {k: bool(ar[k][i] <= q) for k in ar}
        lines.append(
            f"| {hid} | {label} | {p:g} | {kind} | {eff} | {ar['bh_n'][i]:.4f} | "
            f"{ar['bh_all'][i]:.4f} | {ar['bonf_n'][i]:.4f} | {ar['bonf_all'][i]:.4f} | "
            f"{'sobrevive' if ok['bh_n'] else 'cai'} | "
            f"{'sobrevive' if ok['bh_all'] else 'cai'} |"
        )
    surv = {k: int((v <= q).sum()) for k, v in a["arms"].items()}
    surv.update({k: int((v <= q).sum()) for k, v in a["arms_raw"].items()})
    lines += ["", "```json", repr(surv), "```"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render())
