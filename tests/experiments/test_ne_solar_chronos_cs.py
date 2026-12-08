"""H138 (docs/results/ne_solar_chronos_cs.md): the new pieces, against hand-made cases.
No Chronos call: the predictor is never loaded here."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))

import ne_solar_chronos_cs as h138  # noqa: E402
import shadow_chronos as sc  # noqa: E402


def test_the_covariates_are_the_27_then_clearsky_then_scale() -> None:
    names = [f"i{k}" for k in range(27)]
    got = h138.arm_covariates(names)
    assert got["C29"] == [*names, "clearsky_ghi", "scale"]
    assert got["C2"] == ["clearsky_ghi", "scale"]


def _res(**over: object) -> dict:
    """A passing G138 result; ``over`` replaces one pair, arm or year entry."""
    res = {
        "pairs": {
            "C29_A": {"crps_ci": [0.01, 0.03], "ci": [-0.02, 0.01]},
            "C29_P": {"crps_ci": [0.02, 0.05], "ci": [0.0, 0.02]},
        },
        "arms": {"C29": {"cover_ci": [0.80, 0.78, 0.82]}},
        "year_crps": {
            "C29_A": {"2025": [0.02, -0.01, 0.05], "2026": [0.01, -0.02, 0.04]}
        },
    }
    for k, v in over.items():
        section, key = k.split("__")
        res[section][key] = v
    return res


def test_the_gate_reads_c29_and_fails_on_each_item_alone() -> None:
    assert h138.gate(_res())["passed"] is True
    failing = {
        "1_crps_vs_A": {
            "pairs__C29_A": {"crps_ci": [-0.001, 0.03], "ci": [-0.02, 0.01]}
        },
        "2_crps_vs_P": {"pairs__C29_P": {"crps_ci": [0.0, 0.05], "ci": [0.0, 0.02]}},
        "3_rmse_vs_A_not_worse": {
            "pairs__C29_A": {"crps_ci": [0.01, 0.03], "ci": [-0.05, -0.001]}
        },
        "4_coverage": {"arms__C29": {"cover_ci": [0.831, 0.81, 0.85]}},
        "5_each_year": {
            "year_crps__C29_A": {
                "2025": [0.02, 0.0, 0.05],
                "2026": [-0.001, -0.02, 0.01],
            }
        },
    }
    for item, over in failing.items():
        g = h138.gate(_res(**over))
        assert g["passed"] is False and g["first_failed"] == item, item
        assert [k for k, ok in g["items"].items() if not ok] == [item], item


def test_the_coverage_edges_pass() -> None:
    for edge in (0.77, 0.83):
        assert h138.gate(_res(arms__C29={"cover_ci": [edge, 0.7, 0.9]}))["passed"]


def test_the_h131_reproduction_compares_keys_and_gains_at_two_decimals() -> None:
    res = {
        "n_hours": 7738,
        "pairs": {"C27_A": {"crps_gain": -0.125261}, "C27_P": {"crps_gain": -0.092145}},
    }
    keys = dict(h138.H131_CACHE)
    got = h138.reproduce_h131(res, keys)
    assert all(got[k]["ok"] for k in h138.H131_GAINS)
    assert all(v["ok"] for v in got["keys"].values())
    off = {"n_hours": 7738, "pairs": {**res["pairs"], "C27_A": {"crps_gain": -0.12536}}}
    assert h138.reproduce_h131(off, keys)["C27_A"]["ok"] is False  # -12.54 != -12.53
    other = {**keys, "C27": "C27_000000000000.parquet"}
    assert h138.reproduce_h131(res, other)["keys"]["C27"]["ok"] is False


def _checks(**over: object) -> dict:
    ok_key = {"got": "x", "want": "x", "ok": True}
    checks = {
        "cache": {k: {"ok": True} for k in ("P", "A")},
        "h53": {k: {"ok": True} for k in ("P", "A")},
        "leak_probe": {d: {"after": 0.0, "control": 50.0} for d in ("2025-03-10",)},
        "determinism": 0.0,
        "vs_cache": 0.0,
        "h131": {
            "keys": {"C27": ok_key, "C0": ok_key},
            "C27_A": {"ok": True},
            "C27_P": {"ok": True},
        },
    }
    checks.update(over)
    return checks


def test_validity_adds_the_h131_reproduction_and_the_cache_rerun() -> None:
    assert h138.validity(_checks()) == []
    bad_key = {"got": "y", "want": "x", "ok": False}
    h = {
        "keys": {"C27": bad_key, "C0": bad_key},
        "C27_A": {"ok": False},
        "C27_P": {"ok": True},
    }
    got = h138.validity(_checks(h131=h))
    assert got == ["H131 cache key C27", "H131 cache key C0", "H131 gain C27_A"]
    assert h138.validity(_checks(vs_cache=0.5)) == [
        "determinism against the run that wrote the cache"
    ]
    probe = {"2025-03-10": {"after": 1e-3, "control": 50.0}}
    assert h138.validity(_checks(leak_probe=probe)) == [
        "leak probe: noise after D 13:00 moved the forecast"
    ]


def test_scale_in_the_horizon_comes_from_issues_before_d13() -> None:
    """The stated timing: D's hours take ``scale`` from issue D-1, D+1's from issue D;
    nothing from an issue after D enters the input of D."""
    days = pd.date_range("2025-01-01", "2025-01-10", freq="D")
    rows = [
        (
            d,
            h,
            (d + pd.Timedelta(days=1, hours=h)).tz_localize("-03:00"),
            float(d.day),
            0.0,
        )
        for d in days
        for h in range(24)
    ]
    frame = pd.DataFrame(
        rows, columns=["issue_date", "hour", "target_time", "scale", "clearsky_ghi"]
    )
    idx = pd.date_range("2024-01-01", "2025-01-12 23:00", freq="h", tz="-03:00")
    y = pd.Series(1.0, index=idx)
    names = ["clearsky_ghi", "scale"]
    day = pd.Timestamp("2025-01-06")
    inp = sc.context_input(y, sc.cov_series(frame, names), day, names)
    fut = inp["future"][names.index("scale")]
    assert set(fut[:24]) == {5.0} and set(fut[24:]) == {6.0}  # issues D-1 and D
    assert np.nanmax(inp["past"][names.index("scale")]) <= 4.0  # issues <= D-2


@pytest.mark.parametrize("arm", ["C29", "C2"])
def test_the_new_arms_have_labels(arm: str) -> None:
    assert arm in h138.LABEL and "C27" not in h138.ITEM_TEXT["1_crps_vs_A"]
