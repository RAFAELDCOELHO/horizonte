"""live_coverage_diag (H112): coverage per day, rarity of windows, input swaps."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))

import live_coverage_diag as ex  # noqa: E402

TZ = "UTC-03:00"


def test_covered_includes_both_endpoints() -> None:
    got = ex.covered([0.0, 1.0, 2.0, 3.0], [1.0] * 4, [2.0] * 4)
    assert got.tolist() == [False, True, True, False]


def test_per_day_counts_hits_and_hours() -> None:
    f = pd.DataFrame(
        {
            "issue_date": pd.to_datetime(["2026-10-13"] * 3 + ["2026-10-14"] * 2),
            "y": [1.0, 5.0, 2.0, 0.0, 1.5],
            "lo": [0.0] * 5,
            "hi": [2.0] * 5,
        }
    )
    d = ex.per_day(f, "lo", "hi")
    assert d["covered"].tolist() == [2, 2]
    assert d["n"].tolist() == [3, 2]


def test_bias_stats_by_hand() -> None:
    # y - q50 = +1, +1, -2 -> mean 0; y below q50 once; one hour above q90
    s = ex.bias_stats(
        [3.0, 3.0, 0.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0], [2.5, 4.0, 4.0]
    )
    assert s["vies_mw"] == pytest.approx(0.0)
    assert s["p_y_abaixo_q50"] == pytest.approx(1 / 3)
    assert s["acima_q90"] == pytest.approx(1 / 3)
    assert s["abaixo_q10"] == pytest.approx(1 / 3)
    assert s["cobertura"] == pytest.approx(1 / 3)


def test_rarity_counts_ties_and_merges_episodes() -> None:
    idx = pd.date_range("2025-01-01", periods=8, freq="D")
    w = pd.Series([0.9, 0.6, 0.64, 0.8, 0.8, 0.8, 0.8, 0.64], index=idx)
    r = ex.rarity(w, 0.64)
    assert r["janelas_le_vivo"] == 3  # 0.6, 0.64 (tie), 0.64
    # 01-02 and 01-03 are one episode; 01-08 starts more than 3 days later
    assert r["episodios_le_vivo"] == ["2025-01-02", "2025-01-08"]


def test_joint_rarity_needs_every_series_and_reports_independence() -> None:
    idx = pd.date_range("2025-01-01", periods=4, freq="D")
    a = pd.Series([0.5, 0.5, 0.9, 0.9], index=idx)  # below 0.6 on days 1, 2
    b = pd.Series([0.5, 0.9, 0.5, 0.9], index=idx)  # below 0.6 on days 1, 3
    r = ex.joint_rarity({"a": a, "b": b}, {"a": 0.6, "b": 0.6})
    assert r["janelas_comuns"] == 4
    assert r["janelas_todas_le_vivo"] == 1
    assert r["parcela_se_independentes"] == pytest.approx(0.25)
    assert r["episodios"] == ["2025-01-01"]  # the window where both are low


def test_swap_values_takes_the_other_frame_on_the_same_keys_only() -> None:
    ts = pd.date_range("2026-10-21", periods=2, freq="h", tz=TZ)
    snap = pd.DataFrame(
        {
            "timestamp": list(ts) * 2,
            "location_id": ["a", "a", "b", "b"],
            "v_previous_day1": [1.0, 2.0, 3.0, 4.0],
            "v_previous_day3": [9.0] * 4,
        }
    )
    other = pd.DataFrame(
        {
            "timestamp": [ts[1], ts[0], ts[0]],
            "location_id": ["a", "a", "b"],
            "v_previous_day1": [20.0, 10.0, 30.0],
        }
    )
    got = ex.swap_values(snap, other)
    assert got["v_previous_day1"].tolist()[:3] == [10.0, 20.0, 30.0]
    assert np.isnan(got["v_previous_day1"].iloc[3])  # (b, ts[1]) missing in other
    assert got["v_previous_day3"].isna().all()  # never mixed with the snapshot
    assert snap["v_previous_day1"].tolist() == [1.0, 2.0, 3.0, 4.0]  # untouched


def test_swap_series_keeps_the_index_and_measures_revisions() -> None:
    idx = pd.date_range("2026-10-01", periods=3, freq="h", tz=TZ)
    snap = pd.Series([10.0, 20.0, 30.0], index=idx)
    today = pd.Series([10.0, 25.0], index=idx[:2])
    got, info = ex.swap_series(snap, today)
    assert got.index.equals(idx)
    assert got.tolist() == [10.0, 25.0, 30.0]
    assert info["horas_sem_valor_hoje"] == 1
    assert info["horas_alteradas_gt_0_01"] == 1
    assert info["max_dif_mw"] == pytest.approx(5.0)


def test_daily_cut_is_energy_weighted() -> None:
    idx = pd.date_range("2026-10-01", periods=4, freq="12h", tz=TZ)
    h = pd.DataFrame(
        {"cut_mw": [0.0, 10.0, 5.0, 5.0], "potential_mw": [100.0, 10.0, 50.0, 50.0]},
        index=idx,
    )
    d = ex.daily_cut(h)
    assert d.tolist() == pytest.approx([10 / 110, 10 / 100])


def test_by_cut_bin_groups_hours_by_the_cut_of_their_target_day() -> None:
    tt = pd.date_range("2026-10-01", periods=4, freq="12h", tz=TZ)  # 2 days x 2 h
    rows = pd.DataFrame(
        {
            "target_time": tt,
            "y": [1.0, 3.0, 1.0, 1.0],
            "q0.5": [1.0, 1.0, 2.0, 2.0],
            "conf_lo": [0.0] * 4,
            "conf_hi": [2.0] * 4,
        }
    )
    daily = pd.Series([0.05, 0.5], index=pd.to_datetime(["2026-10-01", "2026-10-02"]))
    got = ex.by_cut_bin(rows, daily)
    assert set(got) == {"[0.0, 0.1)", "[0.4, 1.0)"}
    assert got["[0.0, 0.1)"]["cobertura"] == pytest.approx(0.5)  # y = 3 above 2
    assert got["[0.0, 0.1)"]["vies_pct"] == pytest.approx(100 * 1.0 / 2.0)
    assert got["[0.4, 1.0)"]["dias"] == 1
    assert got["[0.4, 1.0)"]["vies_pct"] == pytest.approx(-100.0)
