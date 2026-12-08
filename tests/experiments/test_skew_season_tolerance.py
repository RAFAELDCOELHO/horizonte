"""H141 (docs/results/skew_season_tolerance.md): the parser, the rule, the controls."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import skew_season_tolerance as h141  # noqa: E402

WARN = (
    "2026-11-05T16:23:02.5Z .::warning::ecmwf_ifs025 live != archive beyond the "
    "measured bounds: nwp_ifs_shortwave_radiation_caetite: native-step 35.0; "
    "nwp_ifs_cloud_cover_mossoro: mean 12.38"
)


def test_guard_lines_keeps_named_and_unnamed_guard_steps_and_never_a_secret():
    named, unnamed = "issue\tTrain/serve skew guard, plants\t", "issue\tUNKNOWN STEP\t"
    t = "2026-11-05T16:23:03Z "
    log = "\n".join(
        [
            named + t + "6 passed in 9s",
            named + t + "E  httpx.HTTPStatusError: 429 for url 'https://x?apikey=K1'",
            "issue\tBuild site\t" + t + "3 failed",
            unnamed + t + "##[group]Run bash scripts/ops/skew_guard.sh ne",
            unnamed + t + "3 passed in 40s",
            unnamed + t + "##[group]Run python scripts/site.py",
            unnamed + t + "1 failed",
        ]
    )
    out = h141.guard_lines(log)
    assert out["Train/serve skew guard, plants"] == ["6 passed in 9s"]  # no key line
    assert "K1" not in repr(out)
    (key,) = [k for k in out if k.startswith("1: ")]
    assert out[key][-1] == "3 passed in 40s"  # the site step's failure is not kept
    assert len(out) == 2


def test_parse_step_reads_the_values_and_splits_the_d8_recheck():
    lines = [
        "E   AssertionError: nwp_ifs_cloud_cover_mossoro: mean skew 12.375",
        "1 failed, 2 passed in 48s",
        "##[warning]ne skew guard diverged on the D-7 issue date; re-checking D-8",
        "E   AssertionError: nwp_ifs_shortwave_radiation_caetite: native-step skew 73",
    ]
    ph = h141.parse_step(lines)
    assert ph["d7"]["items"] == [
        ("blocked", "nwp_ifs_cloud_cover_mossoro", "mean", 12.375)
    ]
    assert ph["d8"]["items"] == [
        ("blocked", "nwp_ifs_shortwave_radiation_caetite", "native-step", 73.0)
    ]  # "73" parses as 73.0
    assert ph["d7"]["status"] == ph["d8"]["status"] == "assert"
    warned = h141.parse_step([WARN, "3 passed, 2 warnings in 100s"])["d7"]
    assert warned["status"] == "passed"
    assert warned["items"] == [
        ("warned", "nwp_ifs_shortwave_radiation_caetite", "native-step", 35.0),
        ("warned", "nwp_ifs_cloud_cover_mossoro", "mean", 12.38),
    ]
    net = h141.parse_step(["E  httpx.ConnectTimeout: handshake operation timed out"])
    assert net["d7"]["status"] == "network"
    cleared = h141.parse_step(["plants: D-8 does not diverge, so D-7 is a glitch"])
    assert "d8_cleared" in cleared["d7"]["flags"]


def _row(phases: dict) -> dict:
    return {"run": 1, "workflow": "w", "created": "", "product": "ne",
            "issue": pd.Timestamp("2026-10-17"), "phases": phases}  # fmt: skip


def test_a_blocked_item_is_a_true_positive_only_when_d8_also_asserts():
    blocked = ("blocked", "nwp_ifs_cloud_cover_mossoro", "mean", 12.375)
    confirmed = {"d7": {"items": [blocked], "status": "assert", "flags": []},
                 "d8": {"items": [], "status": "assert", "flags": []}}  # fmt: skip
    cleared = {"d7": {"items": [blocked], "status": "assert", "flags": []},
               "d8": {"items": [], "status": "passed", "flags": []}}  # fmt: skip
    no_recheck = {"d7": {"items": [blocked], "status": "assert", "flags": []}}
    item = ("warned", *blocked[1:])
    warned = {"d7": {"items": [item], "status": "passed", "flags": []}}
    got = h141.classify([_row(p) for p in (confirmed, cleared, no_recheck, warned)])
    assert got["class"].tolist() == ["tp", "fa", "fa", "fa"]
    assert set(got["season"]) == {"SON"} and set(got["variable"]) == {"cloud_cover"}


def test_the_controls_shift_the_hour_and_serve_the_older_run():
    ts = pd.date_range("2026-10-18", periods=3, freq="h", tz="-03:00")
    live = pd.DataFrame({"timestamp": ts, "location_id": "x"})
    for v in h141.VARIABLES:
        for k in (1, 2, 3):
            live[f"{v}_previous_day{k}"] = float(k)
    late = h141.shift_hour(live)
    assert (late["timestamp"] - live["timestamp"] == pd.Timedelta(hours=1)).all()
    older = h141.other_run(live)
    for v in h141.VARIABLES:
        assert older[f"{v}_previous_day1"].tolist() == [2.0] * 3
        assert older[f"{v}_previous_day2"].tolist() == [3.0] * 3
        assert older[f"{v}_previous_day3"].isna().all()


def test_candidate_bound_and_the_checks_by_hand():
    assert h141.candidate(12.0, 76.0) == 114.0  # 1.5 x 76
    assert h141.candidate(20.0, 5.0) == 20.0  # never below the current bound
    assert h141.candidate(2.0, float("nan")) == 2.0
    sw = {"variable": "shortwave_radiation", "native_excess": 20.0, "interp_mean": 21.0}
    assert h141.flagged(sw, h141.current_bounds()) == {
        "interp_mean": True,  # 21 > 20
        "native_sw": True,  # 20 > 12
    }
    wide = {"sw_atol": 25.0, "interp": {**h141.INTERP, "shortwave_radiation": 30.0}}
    assert h141.flagged(sw, wide) == {"interp_mean": False, "native_sw": False}


def test_column_stats_native_and_interpolated_hours():
    col = "nwp_ifs_shortwave_radiation_x"
    expected = pd.DataFrame({col: np.full(24, 100.0)})
    diff = pd.DataFrame({col: np.where(np.arange(24) % 3 == 0, 10.0, 4.0)})
    (st,) = h141.column_stats(expected, diff)
    assert st["native_max"] == 10.0
    assert st["native_excess"] == 10.0 - 0.03 * 100.0
    assert st["interp_mean"] == 4.0


def test_seasons_are_the_meteorological_quarters():
    got = [h141.season(pd.Timestamp(f"2026-{m:02d}-15")) for m in range(1, 13)]
    assert got == ["DJF"] * 2 + ["MAM"] * 3 + ["JJA"] * 3 + ["SON"] * 3 + ["DJF"]
