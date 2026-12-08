"""scripts/experiments/ne_wind_multiplicity.py (H118): the CI -> p conversion, Holm and
Benjamini-Hochberg against hand-computed oracles, the table extraction on synthetic
markdown, and the real run against the documents (a few values copied by hand from
``docs/results``)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_wind_multiplicity as nm  # noqa: E402

P4 = [0.001, 0.02, 0.03, 0.2]


def test_p_from_ci_hand_case() -> None:
    # CI [0; 3.92] -> se = 3.92 / (2 * 1.96) = 1; estimate 1.96 -> z = 1.96;
    # 1 - Phi(1.96) = 0.0249979 (normal table: Phi(1.96) = 0.9750021).
    assert nm.p_from_ci(1.96, 0.0, 3.92) == pytest.approx(0.0249979, abs=1e-6)
    # estimate 0 -> z = 0 -> p = 0.5; symmetric negative estimate -> 1 - 0.0249979.
    assert nm.p_from_ci(0.0, -1.0, 1.0) == pytest.approx(0.5)
    assert nm.p_from_ci(-1.96, -3.92, 0.0) == pytest.approx(0.9750021, abs=1e-6)
    # a wider CI with the same estimate gives a larger p (se doubles: z = 0.98).
    assert nm.p_from_ci(1.96, -1.96, 5.88) == pytest.approx(0.1635, abs=1e-3)


def test_holm_four_p_values_by_hand() -> None:
    # Holm, alpha 0.05, m = 4: thresholds 0.0125, 0.01667, 0.025, 0.05.
    # 0.001 <= 0.0125 reject; 0.02 > 0.01667 stop. Only the first is rejected.
    assert nm.holm_reject(P4) == [True, False, False, False]
    # order of the input does not matter
    assert nm.holm_reject([0.2, 0.03, 0.001, 0.02]) == [False, False, True, False]


def test_bh_four_p_values_by_hand() -> None:
    # BH, q 0.05, m = 4: thresholds i * 0.05 / 4 = 0.0125, 0.025, 0.0375, 0.05.
    # 0.001 <= 0.0125, 0.02 <= 0.025, 0.03 <= 0.0375, 0.2 > 0.05: k = 3.
    assert nm.bh_reject(P4) == [True, True, True, False]
    assert nm.bh_reject([0.2, 0.03, 0.001, 0.02]) == [False, True, True, True]
    # step-up: a later small p rescues an earlier one that failed its own threshold
    # (0.03 > 0.025 but 0.035 <= 0.0375 at i = 3 -> k = 3 rejects i = 2 as well).
    assert nm.bh_reject([0.001, 0.03, 0.035, 0.2]) == [True, True, True, False]
    assert nm.bh_reject([0.2, 0.3]) == [False, False]


MD = """\
# Doc

## Pré-registro

| comparação | CRPS (IC 95 %) |
|---|---|
| X vs Y | +9,99 % [+1,00; +2,00] |

## Resultado

### NE eólica

| comparação | CRPS (IC 97,5 %) | CRPS (IC 95 %) |
|---|---|---|
| **AC vs A** | +3,41 % [-1,00; +5,00] | +3,41 % [+2,16; +4,74] |
| A vs P | +11.35 % [+6.12; +15.47] | −2.50 % (−3.10; +0.40) |

### NE solar

| comparação | CRPS (IC 97,5 %) | CRPS (IC 95 %) |
|---|---|---|
| AC vs A | +0.10 % [-1.00; +1.00] | +0.10 % [-0.50; +0.70] |

## Desvio do pré-registro

| comparação | CRPS (IC 95 %) |
|---|---|
| AC vs A | +7.00 % [+6.00; +8.00] |
"""


def test_extract_picks_the_labelled_row_and_column() -> None:
    # comma decimals, bold label, the 95 % column and not the 97.5 % one
    assert nm.extract(MD, "AC vs A", "CRPS (IC 95 %)", "NE eólica") == (
        3.41,
        2.16,
        4.74,
    )
    assert nm.extract(MD, "AC vs A", "CRPS (IC 97,5 %)", "NE eólica") == (
        3.41,
        -1.0,
        5.0,
    )
    # dots, parentheses and the unicode minus; the other section is not read
    assert nm.extract(MD, "A vs P", "CRPS (IC 95 %)") == (-2.5, -3.1, 0.4)
    assert nm.extract(MD, "AC vs A", "CRPS (IC 95 %)", "NE solar") == (0.1, -0.5, 0.7)


def test_extract_fails_loud() -> None:
    with pytest.raises(LookupError):
        nm.extract(MD, "ZZ vs A", "CRPS (IC 95 %)")  # label absent
    with pytest.raises(LookupError):
        nm.extract(
            MD, "AC vs A", "CRPS (IC 95 %)"
        )  # in two tables: ambiguous without ctx
    with pytest.raises(LookupError):
        nm.extract(MD, "AC vs A", "no such header", "NE eólica")
    with pytest.raises(LookupError):
        nm.extract(MD, "X vs Y", "CRPS (IC 95 %)")  # only in the pre-registration
    with pytest.raises(ValueError):
        nm.parse_estimate("sem número")


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    r = nm.build()
    nm.apply_corrections(r)
    return r


def _find(rows: list[dict], hid: str, label: str) -> dict:
    (hit,) = [r for r in rows if r["cell"].hid == hid and r["cell"].label == label]
    return hit


def test_real_documents_values_copied_by_hand(rows: list[dict]) -> None:
    # docs/results/ne_points_cut.md "| AC vs A | +3.41 % [+2.16; +4.74] | ..."
    r = _find(rows, "H108", "AC vs A")
    assert (r["est"], r["lo"], r["hi"]) == (3.41, 2.16, 4.74)
    # ne_gefs_premodel.md, NE wind subsection, the 95 % column (comma decimals)
    r = _find(rows, "H105", "G vs P")
    assert (r["est"], r["lo"], r["hi"]) == (-0.33, -3.38, 2.22)
    # docs/results/strong_baseline.md "+8.56 % (+5.46; +11.80)"
    r = _find(rows, "H57", "NE eólica")
    assert (r["est"], r["lo"], r["hi"]) == (8.56, 5.46, 11.80)
    # p by hand: se = (4.74 - 2.16) / 3.92 = 0.6582, z = 5.18, p ~ 1.1e-7
    assert _find(rows, "H108", "AC vs A")["p"] == pytest.approx(1.1e-7, rel=0.05)


def test_family_sizes_and_roles(rows: list[dict]) -> None:
    roles = [r["cell"].role for r in rows]
    assert set(roles) == {"primary", "gate", "placebo"}
    assert len(rows) == len(nm.CELLS)
    assert all(r["cell"].hid not in {h for h, _, _ in nm.EXCLUDED} for r in rows)
    assert nm.summary(rows, "primary")[0] == roles.count("primary")
    assert nm.summary(rows, "wide")[0] == len(rows)


def _holm_by_loop(p: list[float], alpha: float) -> list[bool]:
    order = sorted(range(len(p)), key=lambda i: p[i])
    out = [False] * len(p)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (len(p) - rank):
            out[i] = True
        else:
            break
    return out


def _bh_by_loop(p: list[float], q: float) -> list[bool]:
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    k = max((r + 1 for r, i in enumerate(order) if p[i] <= (r + 1) * q / m), default=0)
    out = [False] * m
    for i in order[:k]:
        out[i] = True
    return out


def test_corrections_on_the_real_family_match_an_independent_loop(
    rows: list[dict],
) -> None:
    prim = [r for r in rows if r["cell"].role == "primary"]
    ps = [r["p"] for r in prim]
    assert [r["holm_primary"] for r in prim] == _holm_by_loop(ps, nm.ALPHA)
    assert [r["bh_primary"] for r in prim] == _bh_by_loop(ps, nm.Q)
    ps = [r["p"] for r in rows]
    assert [r["holm_wide"] for r in rows] == _holm_by_loop(ps, nm.ALPHA)
    assert [r["bh_wide"] for r in rows] == _bh_by_loop(ps, nm.Q)
    # Holm is never looser than BH
    assert sum(r["holm_primary"] for r in prim) <= sum(r["bh_primary"] for r in prim)


def test_committed_doc_is_what_the_script_renders(rows: list[dict]) -> None:
    assert nm.OUT.read_text("utf-8") == nm.render(rows)
    assert nm.OUT.read_text("utf-8").startswith("# Multiplicidade")
    assert "Descritivo, sem pré-registro, sem poder de veredito" in nm.OUT.read_text(
        "utf-8"
    )


def test_a_quotation_missing_from_the_document_fails(tmp_path: Path) -> None:
    (tmp_path / "strong_baseline.md").write_text("## Resultado\n", encoding="utf-8")
    with pytest.raises(LookupError):
        nm.build(results=tmp_path)
