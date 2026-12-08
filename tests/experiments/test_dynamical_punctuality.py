"""The report of scripts/experiments/dynamical_punctuality.py (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

from dynamical_punctuality import render  # noqa: E402


def test_render_counts_only_the_last_14_days_and_marks_missing_runs() -> None:
    days = pd.date_range("2026-10-01", periods=16, freq="D")
    at = [pd.Timestamp(f"{d.date()} 05:17", tz="America/Fortaleza") for d in days]
    on_time = [True] * 16
    at[0], on_time[0] = None, False  # outside the last 14: not counted
    at[-1], on_time[-1] = None, False  # inside: counted and shown as missing
    table = pd.DataFrame(
        {"day": [d.date() for d in days], "complete_at_brt": at, "on_time": on_time}
    )
    text = render(table, pd.Timestamp("2026-10-17"))
    assert "**Últimos 14 dias:** 13 de 14 no prazo" in text
    assert "| 2026-10-16 | — | não |" in text
    assert "| 2026-10-02 | 05:17 | sim |" in text
