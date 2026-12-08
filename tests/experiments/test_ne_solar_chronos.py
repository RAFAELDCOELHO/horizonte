"""H131 (docs/results/ne_solar_chronos.md): the new pieces, against hand-made cases."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))

import ne_solar_chronos as h131  # noqa: E402
import shadow_chronos as sc  # noqa: E402

NAMES = ["c1", "c2"]


def _world() -> tuple[pd.DataFrame, pd.Series]:
    idx = pd.date_range("2024-01-01", "2026-09-05 23:00", freq="h", tz="-03:00")
    y = pd.Series(np.arange(len(idx), dtype=float) % 97, index=idx)
    days = pd.date_range("2024-01-01", "2026-09-04", freq="D")
    rows = []
    for d in days:
        for h in range(24):
            t = (d + pd.Timedelta(days=1, hours=h)).tz_localize("-03:00")
            rows.append((d, h, t, float(h), float(d.day)))
    frame = pd.DataFrame(rows, columns=["issue_date", "hour", "target_time", *NAMES])
    return frame, y


def honest(inp: dict) -> np.ndarray:
    """Reads only what context_input hands it: the context and the covariates."""
    v = (
        np.nansum(inp["target"][-48:])
        + np.nansum(inp["past"])
        + np.nansum(inp["future"])
    )
    return np.full((3, sc.HORIZON), v)


def test_leak_probe_passes_an_honest_model_and_its_control_moves():
    frame, y = _world()
    probe = h131.leak_probe(frame, y, NAMES, honest)
    assert set(probe) == set(h131.PROBE_DAYS)
    assert max(v["after"] for v in probe.values()) == 0.0
    assert min(v["control"] for v in probe.values()) >= h131.CONTROL_MIN


def test_leak_probe_catches_a_context_that_reaches_into_day_d(monkeypatch):
    frame, y = _world()
    real = sc.context_input

    def leaky(gen, cov, day, names):  # the context ends at D 12:00, not D-1 23:00
        return real(gen, cov, pd.Timestamp(day) + pd.Timedelta(hours=13), names)

    monkeypatch.setattr(sc, "context_input", leaky)
    probe = h131.leak_probe(frame, y, NAMES, honest)
    assert max(v["after"] for v in probe.values()) > h131.LEAK_MAX


def test_a_model_that_ignores_the_covariates_fails_the_positive_control():
    frame, y = _world()
    probe = h131.leak_probe(
        frame, y, NAMES, lambda inp: np.full((3, sc.HORIZON), inp["target"][-1])
    )
    checks = {
        "cache": {"P": {"ok": True}, "A": {"ok": True}},
        "h53": {"n_hours": 1, "P": {"ok": True}, "A": {"ok": True}},
        "leak_probe": probe,
        "determinism": 0.0,
    }
    assert h131.validity(checks) == [
        "leak probe: the positive control did not move the forecast"
    ]


def test_c_raw_swaps_only_the_quantiles_and_refuses_missing_rows():
    base = pd.DataFrame(
        {"issue_date": pd.to_datetime(["2025-01-01"] * 2), "hour": [0, 1],
         "y": [5.0, 6.0], "q0.1": [0.0, 0.0], "q0.5": [1.0, 1.0], "q0.9": [2.0, 2.0],
         "clearsky_ghi": [0.0, 10.0]}
    )  # fmt: skip
    preds = pd.DataFrame(
        {"issue_date": pd.to_datetime(["2025-01-01"] * 2), "hour": [1, 0],
         "q0.1": [11.0, 10.0], "q0.5": [21.0, 20.0], "q0.9": [31.0, 30.0]}
    )  # fmt: skip
    raw = h131.c_raw(base, preds)
    assert list(raw.columns) == list(base.columns)
    assert raw["q0.5"].tolist() == [20.0, 21.0]
    assert raw["y"].tolist() == [5.0, 6.0] and raw["clearsky_ghi"].tolist() == [
        0.0,
        10.0,
    ]
    with pytest.raises(RuntimeError):
        h131.c_raw(base, preds.iloc[:1])


def _res(**over) -> dict:
    res = {
        "pairs": {
            "C27_A": {"crps_ci": [0.01, 0.03], "ci": [-0.01, 0.02]},
            "C27_P": {"crps_ci": [0.02, 0.05], "ci": [0.0, 0.1]},
        },
        "arms": {"C27": {"cover_ci": [0.80, 0.78, 0.82]}},
        "year_crps": {
            "C27_A": {"2025": [0.02, -0.01, 0.05], "2026": [0.01, -0.02, 0.04]}
        },
    }
    for path, value in over.items():
        node = res
        *head, last = path.split("__")
        for k in head:
            node = node[k]
        node[last] = value
    return res


def test_gate_passes_when_all_five_hold_and_each_item_alone_fails_it():
    assert h131.gate(_res())["passed"]
    cases = {
        "1_crps_vs_A": {"pairs__C27_A__crps_ci": [-0.001, 0.03]},
        "2_crps_vs_P": {"pairs__C27_P__crps_ci": [0.0, 0.05]},
        "3_rmse_vs_A_not_worse": {"pairs__C27_A__ci": [-0.03, -0.001]},
        "4_coverage": {"arms__C27__cover_ci": [0.835, 0.82, 0.85]},
        "5_each_year": {"year_crps__C27_A__2026": [-0.001, -0.02, 0.01]},
    }
    for item, over in cases.items():
        g = h131.gate(_res(**over))
        assert not g["passed"] and g["first_failed"] == item, item
    assert h131.gate(_res(arms__C27__cover_ci=[0.77, 0.75, 0.79]))["passed"]  # edge


def test_chronos_walk_keeps_the_last_24_steps_as_d_plus_1():
    frame, y = _world()
    cov = sc.cov_series(frame, NAMES)
    step = np.arange(sc.HORIZON, dtype=float)
    out = h131.chronos_walk(
        [pd.Timestamp("2025-03-10")], y, cov, NAMES,
        lambda inp: np.stack([step, step + 1, step + 2]),
    )  # fmt: skip
    # step 25 (index 24) is D+1 00:00: hour h gets 24 + h
    assert out["hour"].tolist() == list(range(24))
    assert out["q0.5"].tolist() == [25.0 + h for h in range(24)]


def test_coverage_upper_edge_is_inclusive():
    assert h131.gate(_res(arms__C27__cover_ci=[0.83, 0.81, 0.85]))["passed"]
    assert not h131.gate(_res(arms__C27__cover_ci=[0.8301, 0.81, 0.85]))["passed"]
