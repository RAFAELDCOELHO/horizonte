"""scripts/experiments/ne_scale_hl.py: H67, the per-cell correction on the S raw median.

Synthetic rows; the real run reads the local caches (see the doc)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import ne_scale_const as sc  # noqa: E402
import ne_scale_hl as ex  # noqa: E402

DOC = ROOT / "docs" / "results" / "ne_scale_hl.md"


def _rows(days: int = 120, start: str = "2025-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(2)
    issue = pd.date_range(start, periods=days)
    rows = pd.DataFrame(
        {
            "issue_date": np.repeat(issue.to_numpy(), 24),
            "hour": np.tile(np.arange(24), days),
        }
    )
    rows["target_time"] = rows["issue_date"] + pd.to_timedelta(24 + rows["hour"], "h")
    mid = rng.uniform(2000.0, 20000.0, len(rows))
    rows["q0.1"], rows["q0.5"], rows["q0.9"] = mid - 500, mid, mid + 500
    rows["y"] = mid + 120.0 + rng.normal(0, 30, len(rows))
    return rows


def _seed(preds: pd.DataFrame, shift: float) -> pd.DataFrame:
    seed = preds[["issue_date", "hour", "target_time", "y"]].copy()
    for q in sc.QS:
        seed[q] = preds[q] + shift
    return seed


def test_seed_raw_puts_s_on_the_production_keys_and_leaves_holes_nan() -> None:
    preds = _rows(30)
    seed = _seed(preds, 1000.0).iloc[5:]
    raw = sc.seed_raw(preds, seed)
    assert raw["q0.5"].iloc[:5].isna().all()
    np.testing.assert_allclose(raw["q0.5"].iloc[5:], preds["q0.5"].iloc[5:] + 1000.0)
    assert (raw["y"] == preds["y"]).all()  # y stays the observed one


def test_train_selects_the_cuts_on_s_not_on_production() -> None:
    preds = _rows(150)
    seed = _seed(preds, 3000.0)  # S's raw median sits 3 GW above production's
    res = ex.train(preds, seed, cap=40000.0)
    q = ex.s_preds(preds, seed)["q0.5"]
    day = pd.to_datetime(preds["issue_date"])
    in2025 = (day <= "2025-12-31") & preds["y"].notna()
    expected = tuple(float(round(v)) for v in np.quantile(q[in2025], [1 / 3, 2 / 3]))
    assert res["cuts"] == expected
    assert res["cuts"][0] > np.quantile(preds["q0.5"], 1 / 3) + 2000
    assert res["beta"] in ex.hl.BETA_GRID


def test_the_corrected_arm_uses_the_s_errors_and_keeps_the_index() -> None:
    preds = _rows(60)
    seed = _seed(preds, -400.0)  # S is 400 MW low on top of the +120 of production
    raw = ex.s_preds(preds, seed)
    out = ex.correct(raw, 40000.0, cuts=(8000.0, 14000.0), beta=1.0)
    assert out.index.equals(raw.index)
    late = pd.to_datetime(out["issue_date"]) >= "2025-02-15"
    shift = (out["q0.5"] - raw["q0.5"])[late]
    assert shift.mean() == pytest.approx(520.0, rel=0.05)  # y - q0.5 of S


def test_frozen_parameters_are_pinned_or_the_stage_refuses() -> None:
    if ex.FROZEN is None:
        with pytest.raises(RuntimeError, match="freeze"):
            ex.frozen()
    else:
        c1, c2 = ex.FROZEN["cuts"]
        assert c1 < c2 and ex.FROZEN["beta"] in ex.hl.BETA_GRID


def test_the_pre_registration_hash_matches_the_frozen_text() -> None:
    text = DOC.read_text(encoding="utf-8")
    b = text.find("## Resultado")
    assert b >= 0
    assert sc.preregistration_sha256(text) in text[b:]


def test_the_doc_records_the_frozen_parameters() -> None:
    assert ex.FROZEN is not None, "freeze the training choices in the script first"
    text = DOC.read_text(encoding="utf-8")
    c1, c2 = (int(c) for c in ex.FROZEN["cuts"])
    assert f"c1 = {c1}" in text and f"c2 = {c2}" in text
    beta = f"{ex.FROZEN['beta']:g}".replace(".", ",")
    assert re.search(rf"β\\?\* = {beta}", text), beta
