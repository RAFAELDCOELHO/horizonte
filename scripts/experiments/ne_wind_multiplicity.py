#!/usr/bin/env python
"""H118: descriptive multiplicity table over the NE-wind primary comparisons.

Descriptive, no pre-registration, no verdict power. It reads the result documents of
the NE-wind (``eol``) studies of the development period (issue days up to 2026-10-12;
the ledger policy applies from 2026-10-18), takes the primary comparison of each study
(plus the placebo / gate accounts the study declares) from the explicit ``CELLS`` list,
extracts the estimate and its 95 % CI from the document by the exact row label and
column header, turns the CI into an approximate one-sided p-value and applies Holm
(FWER) and Benjamini-Hochberg (FDR).

Nothing is computed by hand and nothing is re-fitted: only the documents under
``docs/results`` are read (no network, no models). A label, header, quotation or
verdict anchor that is not found in the document raises.

    python scripts/experiments/ne_wind_multiplicity.py            # writes the doc
    python scripts/experiments/ne_wind_multiplicity.py --check    # exit 1 if the doc is stale
"""

# ruff: noqa: E501
# (long quotations of the pre-registrations)
from __future__ import annotations

import argparse
import re
import sys
from math import erfc, sqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.significance import holm_adjust  # noqa: E402

RESULTS = ROOT / "docs" / "results"
LEDGER = RESULTS / "hypothesis_ledger.md"
OUT = RESULTS / "ne_wind_multiplicity.md"
ALPHA = 0.05  # Holm FWER level
Q = 0.05  # BH FDR level
Z975 = 1.96  # the CIs of the documents are 95 % (declared approximation)
SINCE = "2026-10-18"  # start of the ledger policy


class Cell(NamedTuple):
    """One comparison. ``quote`` must occur verbatim in the study document.

    ``header`` is the exact column header of the table that holds the estimate;
    ``ctx`` a substring of the heading/bold line that precedes the table (empty = any).
    role: "primary" (main family) | "gate" | "placebo" (widened family only).
    """

    hid: str
    doc: str
    label: str
    role: str
    header: str
    quote: str
    ctx: str = ""


# Original verdict of each study (the gate result), with a literal anchor that must
# occur in the document.
VERDICTS: dict[str, tuple[str, str]] = {
    "H57": (
        "P acima da referência forte (regra de leitura)",
        "P acima da referência forte nas 4 séries",
    ),
    "H76": ("G76 vale", "**Resultado de G76:** **vale**"),
    "H81": (
        "G81 vale",
        "1_crps sim, 2_rmse sim, 3_years sim, 4_placebo sim, 5_cover sim, 6_equality sim",
    ),
    "H82": ("G82 vale", "**Resultado de G82:** **vale**"),
    "H83": ("G83 não vale", "**G83 não vale**"),
    "H84": ("G84 não vale", "**G84 não vale**"),
    "H85": ("G85 não vale", "**G85 não vale**"),
    "H88": ("G88 não vale", "**G88 não vale**"),
    "H90": (
        "G90 vale",
        "**vale**: a variante EG é **candidata a sombra** `ne_ens_mos`",
    ),
    "H91": ("G91 não vale", "**G91 não vale**"),
    "H93": ("G93 vale", "**Resultado de G93: vale.**"),
    "H94": ("G94: S não vale, B vale", "G94 vale em S na solar e em B na eólica"),
    "H96": ("G96 vale", "**Resultado de G96:** **vale**"),
    "H97": ("G97 não vale", "**Resultado de G97:** **não vale**"),
    "H98": ("G98 não vale", "**G98 não vale em nenhuma série"),
    "H100": (
        "G100: célula V não vale, célula B vale",
        "célula V **não vale**, célula B vale",
    ),
    "H101": ("G101 vale", "**Resultado de G101:** **vale**"),
    "H102": ("G102 não vale", "**Resultado de G102:** **não vale**"),
    "H103": ("G103 vale", "**Resultado de G103:** **vale**"),
    "H105": ("G105 não vale", "**NE eólica: G105 não vale**"),
    "H107": ("G107 não vale", "**Resultado de G107:** **não vale**"),
    "H108": ("G108 vale", "**Resultado de G108:** **vale**"),
    "H111": ("G111 vale", "**Resultado de G111:** **vale**"),
    "H115": ("G115 não vale", "**Resultado de G115:** **não vale**"),
}

PRIM_CRPS = "**Primária:** ganho relativo do **CRPS completo**"
CMP95 = "CRPS (IC 95 %)"

# --------------------------------------------------------------------------------------
# CELLS: the explicit list. Each ``quote`` is the sentence of the pre-registration that
# justifies the entry (checked verbatim against the document at run time).
# --------------------------------------------------------------------------------------
CELLS: list[Cell] = [
    # H57 strong_baseline: production (P) over the linear quantile regression (R).
    Cell(
        "H57",
        "strong_baseline",
        "NE eólica",
        "primary",
        "skill de P (IC 95 %)",
        "**Primária:** CRPS completo (grade alinhada de 99 níveis",
        "Skill de CRPS completo",
    ),
    # H76 ne_ifs_ens: E (IFS ENS moments) over production.
    Cell(
        "H76",
        "ne_ifs_ens",
        "E",
        "primary",
        "ganho CRPS vs P",
        "de E contra P, `1 − CRPS_E / CRPS_P`, IC 95 % de bloco móvel de 7 dias",
    ),
    # H81 plan_cut_state: V (ONS cut plan) over production; placebo Vp in the same row.
    Cell(
        "H81",
        "plan_cut_state",
        "NE eólica",
        "primary",
        "ganho CRPS V vs P",
        "de V contra P, `1 − CRPS_V / CRPS_P`",
    ),
    Cell(
        "H81",
        "plan_cut_state",
        "NE eólica",
        "placebo",
        "V vs Vp (CRPS)",
        "**Vp** (placebo) = V com as mesmas 4 colunas **permutadas entre os dias de emissão",
    ),
    # H82 ne_wind_combo: EV over production; E, V (item 2 of the gate) and EVp.
    Cell(
        "H82",
        "ne_wind_combo",
        "EV",
        "primary",
        "ganho CRPS vs P",
        "de EV contra P, `1 − CRPS_EV / CRPS_P`",
    ),
    Cell(
        "H82",
        "ne_wind_combo",
        "E",
        "gate",
        "CRPS total",
        "**EVp** (placebo) = EV com as 16 colunas",
    ),
    Cell(
        "H82",
        "ne_wind_combo",
        "V",
        "gate",
        "CRPS total",
        "**EVp** (placebo) = EV com as 16 colunas",
    ),
    Cell(
        "H82",
        "ne_wind_combo",
        "EVp",
        "placebo",
        "CRPS total",
        "**EVp** (placebo) = EV com as 16 colunas",
    ),
    # H83 pit_recal: ne_eol = RB over the incumbent bias corrector B.
    Cell(
        "H83",
        "pit_recal",
        "RB vs B",
        "primary",
        "CRPS (95 %)",
        "`ne_eol` = **RB contra B**",
        "NE eólica",
    ),
    Cell(
        "H83", "pit_recal", "RB vs P", "gate", "CRPS (95 %)", "RB contra P", "NE eólica"
    ),
    Cell(
        "H83", "pit_recal", "RB vs H", "gate", "CRPS (95 %)", "RB contra H", "NE eólica"
    ),
    # H84 recency_weights.
    Cell(
        "H84",
        "recency_weights",
        "W vs P",
        "primary",
        "CRPS (95 %)",
        "de W contra P, `1 − CRPS_W / CRPS_P`",
        "NE eólica",
    ),
    Cell(
        "H84",
        "recency_weights",
        "W vs Wp",
        "placebo",
        "CRPS (95 %)",
        "**Wp** (placebo) = W com os pesos **embaralhados",
        "NE eólica",
    ),
    # H85 nwp_disagreement.
    Cell(
        "H85",
        "nwp_disagreement",
        "X vs P",
        "primary",
        "CRPS (95 %)",
        "de X contra P",
        "NE eólica",
    ),
    Cell(
        "H85",
        "nwp_disagreement",
        "X vs Xp",
        "placebo",
        "CRPS (95 %)",
        "**Xp** (placebo) = X com todas as colunas M e R permutadas",
        "NE eólica",
    ),
    # H88 leaf_cdf.
    Cell(
        "H88",
        "leaf_cdf",
        "L vs P",
        "primary",
        "CRPS (95 %)",
        "de L contra P, `1 − CRPS_L / CRPS_P`",
        "NE eólica",
    ),
    Cell(
        "H88",
        "leaf_cdf",
        "L vs Lp",
        "placebo",
        "CRPS (95 %)",
        "**Lp** (placebo) = L com a forma de **outra linha**",
        "NE eólica",
    ),
    # H90 ne_ens_members: EG over production (the placebo EGp is only in prose).
    Cell(
        "H90",
        "ne_ens_members",
        "EG",
        "primary",
        "ganho CRPS vs P",
        "de EG contra P, `1 − CRPS_EG / CRPS_P`",
    ),
    # H91 ne_per_nwp.
    Cell(
        "H91",
        "ne_per_nwp",
        "C vs P",
        "primary",
        "CRPS (95 %)",
        "de C contra P, `1 − CRPS_C / CRPS_P`",
        "NE eólica",
    ),
    Cell(
        "H91",
        "ne_per_nwp",
        "C vs Cp",
        "placebo",
        "CRPS (95 %)",
        "**Cp** (placebo) = C com Mg, Mi e Mc trocados",
        "NE eólica",
    ),
    # H93 ne_bottom_up.
    Cell(
        "H93",
        "ne_bottom_up",
        "U vs P",
        "primary",
        "CRPS",
        "de U contra P, `1 − CRPS_U / CRPS_P`",
    ),
    Cell(
        "H93",
        "ne_bottom_up",
        "U vs Up",
        "placebo",
        "CRPS",
        "**Up** (placebo) = U com os pontos trocados entre os quatro estados",
    ),
    # H94 ne_ensemble_control: the two NE-wind hypotheses of the declared family F94.
    Cell(
        "H94",
        "ne_ensemble_control",
        "S vs P",
        "primary",
        "CRPS (95 %)",
        "F5: S contra P, `ne_eol`",
        "NE eólica",
    ),
    Cell(
        "H94",
        "ne_ensemble_control",
        "B vs P",
        "primary",
        "CRPS (95 %)",
        "F6: B contra P, `ne_eol`",
        "NE eólica",
    ),
    # H96 ne_ens_mos_plan: EGV over EG; EV, EGVp, EGVm.
    Cell(
        "H96",
        "ne_ens_mos_plan",
        "EG",
        "primary",
        "CRPS total",
        "de EGV contra EG, `1 − CRPS_EGV / CRPS_EG`",
    ),
    Cell(
        "H96",
        "ne_ens_mos_plan",
        "EV",
        "gate",
        "CRPS total",
        "de EGV contra EG, `1 − CRPS_EGV / CRPS_EG`",
    ),
    Cell(
        "H96",
        "ne_ens_mos_plan",
        "EGVp",
        "placebo",
        "CRPS total",
        "**EGVp** (placebo do plano) = EGV com as 4 colunas do plano",
    ),
    Cell(
        "H96",
        "ne_ens_mos_plan",
        "EGVm",
        "placebo",
        "CRPS total",
        "**EGVm** (placebo da curva) = EGV com as 5 `mos_*` permutadas",
    ),
    # H97 ne_wind_union: the four null hypotheses of F97; A is the fixed incumbent.
    Cell(
        "H97",
        "ne_wind_union",
        "EGA contra A",
        "primary",
        "ganho [IC 95 %]",
        "Quatro hipóteses nulas, todas no CRPS completo de EGA: **(a)** contra A",
    ),
    Cell(
        "H97",
        "ne_wind_union",
        "EGA contra EG",
        "gate",
        "ganho [IC 95 %]",
        "**(b)** contra EG",
    ),
    Cell(
        "H97",
        "ne_wind_union",
        "EGA contra P",
        "gate",
        "ganho [IC 95 %]",
        "**(c)** contra P",
    ),
    Cell(
        "H97",
        "ne_wind_union",
        "EGA contra EGAp",
        "placebo",
        "ganho [IC 95 %]",
        "**(d)** contra EGAp",
    ),
    # H98 ne_regularization: NE wind members F1 and F3 of F98.
    Cell(
        "H98",
        "ne_regularization",
        "R vs P",
        "primary",
        "CRPS (95 %)",
        "F1: R contra P, `ne_eol`",
        "NE eólica",
    ),
    Cell(
        "H98",
        "ne_regularization",
        "R vs Rp",
        "placebo",
        "CRPS (95 %)",
        "F3: R contra Rp, `ne_eol`",
        "NE eólica",
    ),
    # H100 ne_wind_points_plan: H1 = AV over A, H2 = AVB over AV (family F100).
    Cell(
        "H100",
        "ne_wind_points_plan",
        "AV vs A",
        "primary",
        CMP95,
        "H1 = AV contra A, H2 = AVB contra AV",
    ),
    Cell(
        "H100",
        "ne_wind_points_plan",
        "AVB vs AV",
        "primary",
        CMP95,
        "H1 = AV contra A, H2 = AVB contra AV",
    ),
    Cell(
        "H100",
        "ne_wind_points_plan",
        "AV vs AVp",
        "placebo",
        CMP95,
        "**AVp** (placebo) = AV com as 4 colunas do plano permutadas",
    ),
    # H101 ne_points_reg.
    Cell(
        "H101",
        "ne_points_reg",
        "AR vs A",
        "primary",
        CMP95,
        PRIM_CRPS + " de AR contra A",
    ),
    Cell(
        "H101",
        "ne_points_reg",
        "AR vs ARp",
        "placebo",
        CMP95,
        "**ARp** (placebo da escolha) = A com Rp",
    ),
    # H102 ne_net_load.
    Cell(
        "H102",
        "ne_net_load",
        "AL vs A",
        "primary",
        CMP95,
        "**Primária (m = 1):** ganho de CRPS completo de AL contra A",
    ),
    Cell(
        "H102",
        "ne_net_load",
        "AL vs ALp",
        "placebo",
        CMP95,
        "**ALp** (placebo, regra da H90) = AL com a **carga**",
    ),
    # H103 ne_points_reg_bag.
    Cell(
        "H103",
        "ne_points_reg_bag",
        "AB8 vs A",
        "primary",
        CMP95,
        PRIM_CRPS + " de AB8 contra A",
    ),
    Cell(
        "H103",
        "ne_points_reg_bag",
        "AB8 vs ABp8",
        "placebo",
        CMP95,
        "**ABp8** (placebo da escolha)",
    ),
    # H105 ne_gefs_premodel: NE wind subsection only (the document also has solar).
    Cell(
        "H105",
        "ne_gefs_premodel",
        "G vs P",
        "primary",
        CMP95,
        "**Primária:** ganho de CRPS completo de G contra P",
        "NE eólica",
    ),
    Cell(
        "H105",
        "ne_gefs_premodel",
        "G vs Gp",
        "placebo",
        CMP95,
        "**Gp** (placebo, regra da H90) = G com as três colunas",
        "NE eólica",
    ),
    # H107 ne_gefs_potential.
    Cell(
        "H107",
        "ne_gefs_potential",
        "AG vs A",
        "primary",
        CMP95,
        PRIM_CRPS + " de AG contra A",
    ),
    Cell(
        "H107",
        "ne_gefs_potential",
        "AG vs AC",
        "gate",
        CMP95,
        "**AGp** (placebo) = AG com as 3 colunas novas",
    ),
    Cell(
        "H107",
        "ne_gefs_potential",
        "AG vs AGp",
        "placebo",
        CMP95,
        "**AGp** (placebo) = AG com as 3 colunas novas",
    ),
    # H108 ne_points_cut.
    Cell(
        "H108",
        "ne_points_cut",
        "AC vs A",
        "primary",
        CMP95,
        PRIM_CRPS + " de AC contra A",
    ),
    Cell("H108", "ne_points_cut", "AC vs AC1", "placebo", CMP95, "**AC1** (placebo 1)"),
    Cell("H108", "ne_points_cut", "AC vs AC3", "placebo", CMP95, "**AC3** (placebo 2)"),
    # H111 ne_wind_full_v2.
    Cell(
        "H111",
        "ne_wind_full_v2",
        "ACV vs AC",
        "primary",
        CMP95,
        PRIM_CRPS + " de ACV contra AC",
    ),
    Cell(
        "H111",
        "ne_wind_full_v2",
        "ACV vs ACVp",
        "placebo",
        CMP95,
        "**ACVp** (placebo 1)",
    ),
    Cell(
        "H111",
        "ne_wind_full_v2",
        "ACV vs ACVp3",
        "placebo",
        CMP95,
        "**ACVp3** (placebo 2)",
    ),
    # H115 ne_wind_vincent: V4 over ACV; VA is a control, not a placebo.
    Cell(
        "H115",
        "ne_wind_vincent",
        "V4 vs ACV",
        "primary",
        CMP95,
        PRIM_CRPS + " de V4 contra ACV",
    ),
    Cell("H115", "ne_wind_vincent", "V4 vs VA", "gate", CMP95, "**VA** (controle)"),
]

# NE-wind studies of the period that are NOT in the family, with the reason.
EXCLUDED: list[tuple[str, str, str]] = [
    (
        "H52",
        "ramp_phase",
        "primária é a mudança do RMSE de rampa do q50 deslocado, não ganho de CRPS completo de um modelo sobre uma referência",
    ),
    (
        "H56",
        "ne_wind_ensemble",
        "primária é o ganho de RMSE do q50 (o CRPS completo é secundário); sem placebo",
    ),
    ("H60", "ne_bias_hl", "sombra prospectiva, sem número no período (n = 0 dias)"),
    (
        "H61",
        "ons_compare_ne",
        "compara a produção com a previsão oficial do ONS (RMSE, escala de skill própria), não duas receitas nossas",
    ),
    (
        "H65",
        "ons_potential_ne",
        "idem H61, sobre o potencial; a variante implantável (lag2) não ganha",
    ),
    (
        "H66",
        "ne_scale_const",
        "primária (H66-P) só prospectiva, ainda não lida; o portão G não vale",
    ),
    (
        "H67",
        "ne_scale_hl",
        "primária (H67-P) só prospectiva, ainda não lida; o portão G não vale",
    ),
    (
        "H68",
        "ons_night_blend",
        "primária só prospectiva; o ganho do portão G68 (C contra P) está em texto, não em linha de tabela",
    ),
    (
        "H79",
        "day_scenarios",
        "primária é o CRPS da energia diária (19 níveis), outra métrica e outra janela",
    ),
]


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------
class Table(NamedTuple):
    ctx: str
    header: list[str]
    rows: list[list[str]]


_NUM = r"[+\-−]?\d+(?:[.,]\d+)?"
_CI = re.compile(rf"({_NUM}) ?%? ?[\[(] ?({_NUM}) ?; ?({_NUM}) ?[\])]")


def _clean(cell: str) -> str:
    return cell.replace("*", "").replace("`", "").strip()


def _num(s: str) -> float:
    return float(s.replace("−", "-").replace(",", "."))


def result_section(text: str) -> list[str]:
    """Lines of the "## Resultado" section (up to the next level-2 heading)."""
    lines = text.splitlines()
    start = next(
        (i for i, ln in enumerate(lines) if ln.startswith("## Resultado")), None
    )
    if start is None:
        raise ValueError('no "## Resultado" section')
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return lines[start:end]


def parse_tables(section: list[str]) -> list[Table]:
    tables: list[Table] = []
    ctx = ""
    i = 0
    while i < len(section):
        ln = section[i]
        if ln.startswith("|"):
            block = []
            while i < len(section) and section[i].startswith("|"):
                block.append(
                    [_clean(c) for c in section[i].strip().strip("|").split("|")]
                )
                i += 1
            if len(block) >= 2:
                tables.append(Table(ctx, block[0], block[2:]))
            continue
        if ln.startswith("#") or ln.startswith("**"):
            ctx = ln
        i += 1
    return tables


def parse_estimate(cell: str) -> tuple[float, float, float]:
    """``"+3.41 % [+2.16; +4.74]"`` or ``"+9,05 % (+6,46; +11,68)"`` -> (est, lo, hi)."""
    m = _CI.search(cell.replace("*", ""))
    if m is None:
        raise ValueError(f"no estimate with CI in cell {cell!r}")
    est, lo, hi = (_num(g) for g in m.groups())
    return est, lo, hi


def extract(
    text: str, label: str, header: str, ctx: str = ""
) -> tuple[float, float, float]:
    """The (estimate, lo, hi) of the row ``label`` in the column ``header``.

    Exactly one table of the "## Resultado" section must match (header cell equal,
    ``ctx`` inside the heading above it, a row whose first cell equals ``label``).
    """
    hits = []
    for t in parse_tables(result_section(text)):
        if header not in t.header or ctx not in t.ctx:
            continue
        col = t.header.index(header)
        for row in t.rows:
            if row and row[0] == label and col < len(row):
                hits.append(row[col])
    if len(hits) != 1:
        raise LookupError(
            f"label {label!r} / header {header!r} / ctx {ctx!r}: {len(hits)} matches (need exactly 1)"
        )
    return parse_estimate(hits[0])


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------
def p_from_ci(est: float, lo: float, hi: float) -> float:
    """Approximate one-sided p for gain > 0 from a 95 % CI (normal approximation).

    se = (hi - lo) / (2 * 1.96); z = est / se; p = 1 - Phi(z).
    """
    se = (hi - lo) / (2 * Z975)
    z = est / se
    return 0.5 * erfc(z / sqrt(2))


def holm_reject(p: list[float], alpha: float = ALPHA) -> list[bool]:
    """Holm FWER: reject where the Holm-adjusted p is <= alpha."""
    return [bool(a <= alpha) for a in holm_adjust(np.asarray(p, float))]


def bh_reject(p: list[float], q: float = Q) -> list[bool]:
    """Benjamini-Hochberg step-up: reject the k smallest p, k = max{i : p_(i) <= i q / m}."""
    arr = np.asarray(p, float)
    m = arr.size
    order = np.argsort(arr, kind="stable")
    ok = arr[order] <= (np.arange(1, m + 1) * q / m)
    k = int(np.nonzero(ok)[0].max()) + 1 if ok.any() else 0
    out = np.zeros(m, dtype=bool)
    out[order[:k]] = True
    return out.tolist()


# --------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------
def check_ledger(hid: str, doc: str, ledger: str) -> None:
    lines = ledger.splitlines()
    start = lines.index(
        "| id | data | doc | hipótese | séries | nº | sel. | pré | veredito | destino |"
    )
    table = []
    for ln in lines[start:]:
        if not ln.startswith("|"):
            break
        table.append(ln)
    rows = [ln for ln in table if ln.startswith(f"| {hid} |")]
    if len(rows) != 1:
        raise LookupError(f"{hid}: {len(rows)} ledger rows")
    date = rows[0].split("|")[2].strip()
    if date < SINCE:
        raise ValueError(f"{hid} dated {date} < {SINCE}")
    if f"`{doc}.md`" not in rows[0] or "eol" not in rows[0]:
        raise ValueError(f"{hid}: ledger row does not cite {doc}.md with an eol series")


def build(results: Path = RESULTS, ledger_path: Path = LEDGER) -> list[dict]:
    ledger = ledger_path.read_text("utf-8")
    texts: dict[str, str] = {}
    out = []
    for c in CELLS:
        if c.role not in {"primary", "gate", "placebo"}:
            raise ValueError(c)
        check_ledger(c.hid, c.doc, ledger)
        text = texts.setdefault(c.doc, (results / f"{c.doc}.md").read_text("utf-8"))
        if c.quote not in text:
            raise LookupError(f"{c.hid}: quotation not in {c.doc}.md: {c.quote!r}")
        verdict, anchor = VERDICTS[c.hid]
        if anchor not in text:
            raise LookupError(f"{c.hid}: verdict anchor not in {c.doc}.md: {anchor!r}")
        est, lo, hi = extract(text, c.label, c.header, c.ctx)
        out.append(
            {
                "cell": c,
                "est": est,
                "lo": lo,
                "hi": hi,
                "p": p_from_ci(est, lo, hi),
                "verdict": verdict,
            }
        )
    return out


def apply_corrections(rows: list[dict]) -> None:
    """Fills ``holm`` / ``bh`` on every row for the primary family and the widened one."""
    for name, pick in (
        ("primary", lambda r: r["cell"].role == "primary"),
        ("wide", lambda r: True),
    ):
        sel = [r for r in rows if pick(r)]
        ps = [r["p"] for r in sel]
        for r, h, b in zip(sel, holm_reject(ps), bh_reject(ps), strict=True):
            r[f"holm_{name}"] = h
            r[f"bh_{name}"] = b


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def _sgn(x: float) -> str:
    return f"{x:+.2f}".replace(".", ",")


def _table(rows: list[dict], key: str) -> list[str]:
    head = "| H | estudo | comparação | papel | estimativa (IC 95 %) | p aprox. | Holm | BH | veredito original do estudo |"
    lines = [head, "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["p"]):
        c = r["cell"]
        lines.append(
            f"| {c.hid} | `{c.doc}.md` | {c.label} | {c.role} | {_sgn(r['est'])} % [{_sgn(r['lo'])}; {_sgn(r['hi'])}] "
            f"| {_fmt_p(r['p'])} | {'rejeita' if r['holm_' + key] else 'não'} | {'rejeita' if r['bh_' + key] else 'não'} | {r['verdict']} |"
        )
    return lines


def summary(rows: list[dict], key: str) -> tuple[int, int, int]:
    sel = [r for r in rows if key == "wide" or r["cell"].role == "primary"]
    return (
        len(sel),
        sum(r["holm_" + key] for r in sel),
        sum(r["bh_" + key] for r in sel),
    )


def render(rows: list[dict]) -> str:
    apply_corrections(rows)
    prim = [r for r in rows if r["cell"].role == "primary"]
    m1, h1, b1 = summary(rows, "primary")
    m2, h2, b2 = summary(rows, "wide")
    n_studies = len({r["cell"].hid for r in rows})
    out = [
        "# Multiplicidade das comparações da eólica do NE no desenvolvimento (H118)",
        "",
        "**Descritivo, sem pré-registro, sem poder de veredito.** Nada aqui promove, rebaixa ou "
        "muda o veredito de um estudo; a política do ledger continua valendo (item 1: só o "
        "placar prospectivo promove). Gerado por `scripts/experiments/ne_wind_multiplicity.py`; "
        "todo número sai de código que lê os documentos de `docs/results/`, sem rede e sem rodar modelo.",
        "",
        "## Ressalvas",
        "",
        "* **Aproximação normal do IC de bloco.** O p-valor não foi calculado pelos estudos para "
        "todas as contas; aqui ele é aproximado a partir do IC 95 % de bloco móvel de 7 dias de "
        "cada documento: `se = (hi − lo) / (2 · 1,96)`, `z = estimativa / se`, `p = 1 − Φ(z)` "
        "(unilateral, ganho > 0). Supõe a distribuição do ganho simétrica e normal; ignora o "
        "viés do bootstrap. É uma ordem de grandeza, não o p do teste DM-HLN.",
        "* **As comparações não são independentes.** Todas usam a mesma janela e os mesmos dados, e "
        "várias dividem braços (por exemplo, A é o denominador de H101, H103, H107, H108 e H100). "
        "Holm vale sob qualquer dependência. Benjamini–Hochberg só garante o FDR sob "
        "independência ou dependência positiva (PRDS); aqui a dependência é, em geral, positiva, "
        "mas isso não foi demonstrado, então o BH deve ser lido como indicativo.",
        "* **A janela já foi usada por todos.** Cada estudo viu os mesmos dias de emissão "
        "(2025-01-01..2026-10-12); os braços entraram por terem passado ou falhado uns nos outros, "
        "de modo que o conjunto é condicionado a seleção anterior. A tabela não desfaz isso.",
        "* **Só o prospectivo decide** (item 1 da política; emissões a partir de 2026-10-13, n ≥ 90 dias).",
        "* **Rejeitar não é promover.** Estudo cujo portão do próprio documento não valeu (por exemplo, "
        'H84 e H98) pode aparecer como "rejeita" aqui porque o portão exigia mais do que IC > 0 '
        "(ganho mínimo, placebo, 2026, RMSE, calibração). A coluna do veredito original manda; esta "
        "tabela só mede quanto da evidência sobre o CRPS sobrevive à multiplicidade. Em H57 o "
        "documento registra que, estendendo pós-hoc a grade de regularização da referência, o "
        "ganho da eólica do NE vira empate (+2,10 % [−0,54; +4,98]).",
        "* **Família escolhida a posteriori.** A seleção das células e a escolha da primária de cada "
        "estudo foram feitas lendo os pré-registros, depois dos resultados; a lista é a tabela "
        "`CELLS` do script, com a citação do pré-registro conferida literalmente contra o documento.",
        "",
        "## Resumo",
        "",
        f"* **Família das primárias:** m = {m1} comparações (uma ou mais por estudo, de {n_studies} estudos nesta lista), "
        f"**{h1}** sobrevivem a Holm (FWER 0,05) e **{b1}** a BH (FDR 0,05).",
        f"* **Família ampliada (primárias + contas de portão + placebos):** m = {m2}, **{h2}** em Holm e **{b2}** em BH.",
        "",
        "## Seleção",
        "",
        f"Estudos com a série `eol` (eólica agregada do NE) no ledger, data ≥ {SINCE} e seção "
        '"## Resultado" com a tabela da comparação. A comparação primária é o ganho relativo do '
        "CRPS completo (99 níveis) de uma receita contra a referência do estudo, com IC 95 % de "
        "bloco de 7 dias; quando o estudo declara família de Holm própria, entram as hipóteses "
        "da família (H94: F5 e F6; H100: H1 e H2). Papéis: `primary` entra nas duas tabelas; "
        "`gate` (conta de portão que não é placebo: controle ou referência adicional) e "
        "`placebo` entram só na família ampliada. Contas de portão que existem apenas em texto "
        "corrido, sem linha de tabela, ficaram de fora (por exemplo, EG contra EGp na H90 e "
        "E contra Ep na H76). O IC usado é sempre o de 95 % (coluna `CRPS (IC 95 %)`), mesmo "
        "onde o estudo corrigiu por Holm com IC de nível maior.",
        "",
        "### Fora da família",
        "",
        "| H | estudo | motivo |",
        "|---|---|---|",
        *[f"| {h} | `{d}.md` | {why} |" for h, d, why in EXCLUDED],
        "",
        "Diagnósticos e tabelas sem comparação (H62, H63, H72, H89, H92, H112, H117) e as "
        "séries solares e das usinas (`sol`, `caci`, `malh`) também ficam fora.",
        "",
        f"## Tabela 1: família das primárias (m = {m1})",
        "",
        "Ordenada por p. `Holm` = rejeita a nula com FWER 0,05 (p ajustado ≤ 0,05); `BH` = rejeita com FDR 0,05.",
        "",
        *_table(prim, "primary"),
        "",
        f"m = {m1}; Holm rejeita {h1}; BH rejeita {b1}.",
        "",
        f"## Tabela 2: família ampliada (m = {m2})",
        "",
        "Primárias + contas de portão + placebos. A rejeição de um placebo contra o seu braço "
        "(por exemplo, `AC vs AC1`) significa que o braço real supera o placebo; não é um achado "
        "novo, é a conta de portão do estudo.",
        "",
        *_table(rows, "wide"),
        "",
        f"m = {m2}; Holm rejeita {h2}; BH rejeita {b2}.",
        "",
        "## Citações do pré-registro",
        "",
        "Cada trecho abaixo foi conferido literalmente contra o documento ao gerar esta página.",
        "",
        *[
            f"* {r['cell'].hid} · {r['cell'].label} ({r['cell'].role}): «{r['cell'].quote}» (`{r['cell'].doc}.md`)"
            for r in rows
        ],
        "",
        "## Decisões em aberto para o autor",
        "",
        "* Esta família (primárias da eólica do NE no desenvolvimento) deve virar uma regra da "
        "política do ledger (por exemplo, uma tabela de multiplicidade refeita a cada estudo novo, "
        "ou um limiar de p fixado antes de abrir a janela)? Não decidido aqui.",
        "* Se virar regra: a família é só a eólica do NE ou inclui solar e usinas; entram os "
        "placebos; qual correção (Holm para FWER ou BH para FDR) e com que nível.",
        "* O tratamento de comparações que compartilham o mesmo braço (A em H100, H101, H103, H107, H108) "
        "e de estudos de portão que já usaram Holm dentro de si.",
        "",
    ]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check", action="store_true", help="exit 1 if the committed doc differs"
    )
    ns = ap.parse_args()
    text = render(build())
    if ns.check:
        return 0 if OUT.read_text("utf-8") == text else 1
    OUT.write_text(text, "utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
