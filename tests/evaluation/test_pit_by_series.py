"""scripts/pit_by_series.py on a synthetic series: the biased quarter is the worst."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
import pit_by_series as pbs
from eval_report import Spec

from evaluation.probabilistic import DENSE_LEVELS
from evaluation.protocol import load_protocol

TZ = "UTC-03:00"
SCALE = 6.0
Z = np.array([NormalDist().inv_cdf(t) for t in DENSE_LEVELS])


def _frame(shift_q2: float) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for issue in pd.date_range("2025-01-01", periods=150):
        for h in range(24):
            base = 50.0 + 20.0 * np.sin(h / 24 * 2 * np.pi)
            tt = (issue + pd.Timedelta(days=1, hours=h)).tz_localize(TZ)
            bias = shift_q2 if tt.month >= 4 else 0.0
            rows.append(
                {
                    "issue_date": issue,
                    "hour": h,
                    "target_time": tt,
                    "q0.5": base,
                    "y": base + bias + rng.normal(scale=SCALE),
                    "conf_lo": base - 1.2816 * SCALE,
                    "conf_hi": base + 1.2816 * SCALE,
                    "phase": "dev",
                }
            )
    frame = pd.DataFrame(rows)
    frame.attrs["dense"] = frame["q0.5"].to_numpy()[:, None] + SCALE * Z[None, :]
    return frame


def _diagnose(shift: float) -> dict:
    spec = Spec("x", "eol", 100.0, False)
    r = pbs.diagnose(_frame(shift), spec, load_protocol())
    assert r is not None
    return r


def test_calibrated_series_has_flat_pit_and_nominal_coverage() -> None:
    r = _diagnose(0.0)
    assert r["by_quarter"]["max_dev"].max() < 0.05
    assert abs(r["coverage"] - 0.8) < 0.03
    assert set(r["by_ramp"].index) == {pbs.RAMP, pbs.FLAT}


def test_biased_quarter_is_named_the_worst_failure() -> None:
    r = _diagnose(8.0)  # April onwards: y sits 8 MW above the forecast
    q = r["by_quarter"]
    assert q.loc["2025-T2", "max_dev"] > 0.1 > q.loc["2025-T1", "max_dev"]
    assert q.loc["2025-T2", "p_le_q50"] < 0.3
    assert "2025-T2" in pbs.worst_failure(r)


def test_render_puts_cacimbas_first() -> None:
    protocol = load_protocol()
    res = {s: _diagnose(0.0) for s in ("ne_sol", "cacimbas", "malhadinha")}
    text = pbs.render(res, protocol, "abc", "2026-10-19")
    assert (
        text.index("### Cacimbas")
        < text.index("### Malhadinha")
        < text.index("### NE solar")
    )
    assert text.count("* **") == 3
