"""scripts/pit_by_cut_state.py on a synthetic series with a known cut."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pit_by_cut_state as pcs
import pytest
import test_pit_by_series as base
from eval_report import Spec

from evaluation.protocol import load_protocol

CAP = 100.0


def _case(shift: float) -> tuple[pd.DataFrame, pd.Series]:
    """Cut hours (12-17 h, from April) have y `shift` MW below the forecast."""
    frame = base._frame(0.0)
    t = pd.DatetimeIndex(frame["target_time"])
    cut = pd.Series(
        np.where((t.hour >= 12) & (t.hour < 18) & (t.month >= 4), 30.0, 0.0), index=t
    )
    frame["y"] = frame["y"] - shift * (cut.to_numpy() > 0)
    return frame, cut


def _run(shift: float) -> dict:
    frame, cut = _case(shift)
    r = pcs.diagnose_cut(frame, Spec("x", "eol", CAP, False), load_protocol(), cut, CAP)
    assert r is not None
    return r


def test_cut_hours_with_known_bias_are_found() -> None:
    tab = _run(10.0)["table"]
    hit, free = tab.loc["com corte|12–17"], tab.loc["sem corte|12–17"]
    assert hit["p_le_q50"] > 0.8 > 0.55 > free["p_le_q50"]  # y sits below q50
    assert hit["coverage"] < 0.7 < free["coverage"]
    assert hit["bias"] > 8 > 1 > abs(free["bias"])


def test_problem_cells_name_the_cut_cell_only_when_biased() -> None:
    biased = pcs.problem_cells(_run(10.0))
    assert biased and "com corte, 12–17 h" in biased[0][1]
    assert all("sem corte" not in txt for _, txt in biased)
    assert pcs.problem_cells(_run(0.0)) == []


def test_cell_counts_add_up_and_state_follows_the_threshold() -> None:
    r = _run(0.0)
    tab = r["table"]
    cells = tab[tab["kind"] == "cell"]
    assert cells["n"].sum() == tab.loc["todas|todas", "n"]
    # exactly 1 % of capacity is not a cut hour (strictly above, as ons_compare)
    frame, cut = _case(0.0)
    cut[:] = pcs.CUT_FRAC * CAP
    r2 = pcs.diagnose_cut(
        frame, Spec("x", "eol", CAP, False), load_protocol(), cut, CAP
    )
    assert r2 is not None and r2["cut_share"] == 0.0


def test_render_puts_cacimbas_first_and_has_the_sections() -> None:
    res = {s: _run(0.0) for s in ("malhadinha", "cacimbas")}
    text = pcs.render(res, load_protocol(), "abc", "2026-10-19")
    assert text.index("## Cacimbas") < text.index("## Malhadinha")
    assert "## O que isto NÃO é" in text and "## Se virar hipótese" in text


# --- hand-worked case (2026-11-21) ---------------------------------------------
# scripts/pit_by_cut_state.py (docs/results/cacimbas_cut_calibration.md): the cut
# state x 6 h block split, with values worked out by hand.
#
# Capacity 100 MW, so "com corte" means cut > 1 MW. Six dev hours of one issue day:
#
#     hour  cut   state       q50  y    [lo, hi]   q50 - y  inside  y <= q50
#     04    0     sem corte   50   40   [45, 55]   +10      no      yes
#     07    5     com corte   30   35   [20, 40]    -5      yes     no
#     08    1.0   sem corte   60   59   [50, 70]    +1      yes     yes  (1 %: no cut)
#     13    NaN   dropped     10   99   [ 0, 20]
#     19    2     com corte   20   50   [10, 30]   -30      no      no
#     20    0.5   sem corte   40   38   [30, 50]    +2      yes     yes

H_TZ = "America/Fortaleza"
H_HOURS = [4, 7, 8, 13, 19, 20]  # 04 h BRT is 07 h UTC: a UTC block would move it
H_CUT = [0.0, 5.0, 1.0, np.nan, 2.0, 0.5]
H_Q50 = [50.0, 30.0, 60.0, 10.0, 20.0, 40.0]
H_Y = [40.0, 35.0, 59.0, 99.0, 50.0, 38.0]
H_LO = [45.0, 20.0, 50.0, 0.0, 10.0, 30.0]
H_HI = [55.0, 40.0, 70.0, 20.0, 30.0, 50.0]


def _hand_world() -> tuple[pd.DataFrame, pd.Series]:
    times = pd.DatetimeIndex([pd.Timestamp(2026, 1, 2, h, tz=H_TZ) for h in H_HOURS])
    frame = pd.DataFrame(
        {
            "phase": "dev",
            "issue_date": pd.Timestamp(2026, 1, 1),
            "target_time": times,
            "y": H_Y,
            "q0.5": H_Q50,
            "conf_lo": H_LO,
            "conf_hi": H_HI,
        }
    )
    # 99 dense levels, symmetric around q50 (level 0.5 is exactly q50), no ties with y
    frame.attrs["dense"] = np.array([np.linspace(q - 10, q + 10, 99) for q in H_Q50])
    return frame, pd.Series(H_CUT, index=times)


def _hand_run() -> dict:
    frame, cut = _hand_world()
    out = pcs.diagnose_cut(
        frame, Spec("x", "eol", 100.0, False), {"metric": {"pit_bins": 10}}, cut, 100.0
    )
    assert out is not None
    return out


def test_hours_without_a_cut_value_are_dropped_and_counted():
    out = _hand_run()
    assert out["n_no_cut"] == 1
    assert out["n_days"] == 1
    assert out["table"].loc["todas|todas", "n"] == 5


def test_a_cut_of_exactly_one_percent_is_not_a_cut():
    out = _hand_run()
    assert out["cut_share"] == pytest.approx(2 / 5)
    t = out["table"]
    assert t.loc["sem corte|6–11", "bias"] == pytest.approx(1.0)
    assert t.loc["com corte|6–11", "bias"] == pytest.approx(-5.0)


def test_bias_coverage_and_median_per_cell_state_block_and_overall():
    t = _hand_run()["table"]
    expected = {  # label: (n, bias q50 - y, coverage)
        "sem corte|0–5": (1, 10.0, 0.0),
        "com corte|6–11": (1, -5.0, 1.0),
        "sem corte|6–11": (1, 1.0, 1.0),
        "com corte|18–23": (1, -30.0, 0.0),
        "sem corte|18–23": (1, 2.0, 1.0),
        "com corte|todas": (2, -17.5, 0.5),
        "sem corte|todas": (3, 13.0 / 3, 2.0 / 3),
        "todas|18–23": (2, -14.0, 0.5),
        "todas|todas": (5, -4.4, 0.6),
    }
    for lab, (n, bias, cov) in expected.items():
        assert t.loc[lab, "n"] == n, lab
        assert t.loc[lab, "bias"] == pytest.approx(bias), lab
        assert t.loc[lab, "coverage"] == pytest.approx(cov), lab
    assert "sem corte|12–17" not in t.index  # the 13 h row had no cut value
    assert t.loc["todas|todas", "p_le_q50"] == pytest.approx(0.6)
    assert t.loc["com corte|todas", "p_le_q50"] == pytest.approx(0.0)
