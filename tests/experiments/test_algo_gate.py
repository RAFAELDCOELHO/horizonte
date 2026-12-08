"""scripts/experiments/algo_gate.py: the CI at any level, the sha of the
registration and the writer of the "## Resultado" section (H83, H84, H85)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import algo_gate as ag  # noqa: E402
from night_blend import crps_block_skill  # noqa: E402


def _arrays(n_days: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(n_days), 24)
    ref = rng.gamma(4.0, 100.0, len(days))
    return ref * rng.uniform(0.85, 1.0, len(days)), ref, days


def test_ci_at_95_is_the_projects_crps_block_skill() -> None:
    a, ref, days = _arrays()
    assert ag.block_skill_ci(a, ref, days) == crps_block_skill(a, ref, days)


def test_a_smaller_alpha_gives_a_wider_interval() -> None:
    a, ref, days = _arrays()
    point, lo95, hi95 = ag.block_skill_ci(a, ref, days)
    p2, lo98, hi98 = ag.block_skill_ci(a, ref, days, alpha=ag.ALPHA_DECISIVE)
    assert p2 == point
    assert lo98 <= lo95 <= point <= hi95 <= hi98
    assert lo98 < lo95 and hi98 > hi95
    assert ag.ALPHA_DECISIVE == pytest.approx(0.05 / 3)


def test_prereg_sha_stops_at_the_resultado_section(tmp_path: Path) -> None:
    pre = "# T\n\n## Pré-registro\n\ntexto\n"
    alone = ag.prereg_sha(pre)
    assert ag.prereg_sha(pre + "\n## Resultado\n\n1 2 3\n") == alone
    assert ag.prereg_sha(pre + "\n## Desvio do pré-registro\n\nx\n") == alone
    assert ag.prereg_sha(pre.replace("texto", "outro")) != alone
    doc = tmp_path / "d.md"
    doc.write_text(pre)
    ag.write_result(doc, alone[:12], "## Resultado\n\nv1")
    ag.write_result(doc, alone[:12], "## Resultado\n\nv2")  # replaced, not appended
    out = doc.read_text()
    assert out.count("## Resultado") == 1 and "v2" in out and "v1" not in out
    assert ag.prereg_sha(out) == alone


def test_write_result_keeps_the_deviation_section_and_refuses_an_edited_text(
    tmp_path: Path,
) -> None:
    pre = "## Pré-registro\n\ntexto\n"
    doc = tmp_path / "d.md"
    doc.write_text(pre + "\n## Resultado\n\nold\n\n## Desvio do pré-registro\n\nkeep\n")
    sha = ag.prereg_sha(doc.read_text())[:12]
    ag.write_result(doc, sha, "## Resultado\n\nnew")
    out = doc.read_text()
    assert (
        "new" in out and "old" not in out and "## Desvio do pré-registro\n\nkeep" in out
    )
    doc.write_text(doc.read_text().replace("texto", "alterado"))
    with pytest.raises(SystemExit):
        ag.write_result(doc, sha, "## Resultado\n\nx")


def test_the_result_goes_before_a_deviation_written_first(tmp_path: Path) -> None:
    pre = "## Pré-registro\n\ntexto\n"
    doc = tmp_path / "d.md"
    doc.write_text(pre + "\n## Desvio do pré-registro\n\nkeep\n")
    sha = ag.prereg_sha(doc.read_text())
    ag.write_result(doc, sha[:12], "## Resultado\n\nnew")
    out = doc.read_text()
    assert out.index("## Resultado") < out.index("## Desvio do pré-registro")
    assert ag.prereg_sha(out) == sha and out.endswith("keep\n")


def test_small_metrics() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert ag.rmse(y, y + 1) == pytest.approx(1.0)
    assert ag.p_le(y, np.array([2.0, 2.0, 2.0])) == pytest.approx(2 / 3)
    assert ag.coverage(y, y - 1, y - 0.5) == 0.0
    assert ag.pit_max_dev(np.linspace(0.005, 0.995, 100)) == pytest.approx(0.0)
    assert ag.pit_max_dev(np.full(10, 0.05)) == pytest.approx(0.9)
    assert ag.gain(np.array([0.9]), np.array([1.0])) == pytest.approx(0.1)
    assert ag.pct((0.01, -0.02, 0.03)) == "+1,00 % [-2,00; +3,00]"
