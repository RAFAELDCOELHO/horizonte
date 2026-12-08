"""Every locked shadow log names the same input snapshot as production's issue of
that day (the shadow replays from it): a shadow without it, or with another, could
not be replayed."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[2] / "data" / "forecasts"
LOGS = sorted((ROOT / "shadow").glob("*/D+1_*.parquet"))


@pytest.mark.skipif(not LOGS, reason="no shadow log in this checkout")
@pytest.mark.parametrize("log", LOGS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_a_shadow_log_names_production_s_input_snapshot(log: Path) -> None:
    sub = "plants" if log.parent.name.startswith("plants") else ""
    prod = ROOT / sub / log.name
    if not prod.exists():
        pytest.skip(f"production log {prod.name} not in this checkout")
    shadow = pd.read_parquet(log, columns=["inputs_sha256"])["inputs_sha256"]
    assert shadow.notna().all()
    expected = set(pd.read_parquet(prod, columns=["inputs_sha256"])["inputs_sha256"])
    assert set(shadow) <= expected
