"""ledger_fdr.py: BH / Bonferroni closed forms and the ledger section stays in sync."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ledger_fdr as fdr  # noqa: E402


def test_bh_adjust_textbook_example() -> None:
    # Benjamini & Hochberg (1995) example, 15 p-values: 4 rejections at q = 0.05
    p = np.array(
        [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344,
         0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000]
    )  # fmt: skip
    q = fdr.bh_adjust(p)
    assert (q <= 0.05).sum() == 4
    assert np.all(np.diff(q) >= -1e-12)  # monotone in the p order
    assert np.isclose(q[0], 0.0015)  # 0.0001 * 15 / 1


def test_bh_with_missing_tests_counted_as_one_is_never_lighter() -> None:
    p = np.array([0.001, 0.01, 0.02, 0.5])
    assert (fdr.bh_adjust(p, 100) >= fdr.bh_adjust(p)).all()
    assert np.isclose(fdr.bonferroni(p, 100)[0], 0.1)
    assert fdr.bonferroni(np.array([0.6]), 3)[0] == 1.0


def test_order_is_irrelevant() -> None:
    p = np.array([0.04, 0.001, 0.3, 0.02])
    q = fdr.bh_adjust(p)
    assert np.allclose(fdr.bh_adjust(p[::-1])[::-1], q)


def test_every_row_has_a_source_and_a_known_kind() -> None:
    assert len(fdr.P_VALUES) == 53
    for hid, _label, p, kind, eff, src in fdr.P_VALUES:
        assert hid.startswith("H") and 0 < p <= 1
        assert kind in {"raw", "holm"} and eff in {"+", "-", "0"}
        assert (ROOT / "docs" / "results" / src.split(":")[0]).exists()


def test_the_ledger_section_states_the_survivor_counts() -> None:
    a = fdr.analyse()
    counts = {k: int((v <= fdr.Q).sum()) for k, v in a["arms"].items()}
    ledger = (ROOT / "docs" / "results" / "hypothesis_ledger.md").read_text("utf-8")
    assert "## Correção sobre o conjunto" in ledger
    section = ledger.split("## Correção sobre o conjunto")[1].split("\n## ")[0]
    for n in counts.values():
        assert f"{n} de 53" in section
