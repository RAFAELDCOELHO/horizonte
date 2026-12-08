"""Operational ONS gate: capacity comes from ANEEL SIGA, not a hard-coded ceiling."""

from __future__ import annotations

import operational_d1
import pandas as pd


def test_gate_reference_overrides_sol_and_eol_with_siga(monkeypatch) -> None:  # noqa: ANN001
    seen = []
    monkeypatch.setattr(
        operational_d1,
        "ne_capacity_mw",
        lambda day: seen.append(day) or {"SOL": 12000.0, "EOL": 32000.0},
    )
    day = pd.Timestamp("2026-10-12")
    ref = operational_d1.ingest_gate_reference(day)
    assert seen == [day]
    assert ref["NE"]["SOL"] == 12000.0
    assert ref["NE"]["EOL"] == 32000.0
    assert ref["NE"]["UHE"] > 0  # other types keep the committed reference
    assert not hasattr(operational_d1, "SOL_SANITY_CEILING_MW")
