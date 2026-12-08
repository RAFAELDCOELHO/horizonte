"""scripts/experiments/ne_points_night.py: H128, night weights refit on A.

Synthetic inputs; the real run reads the local caches (see the doc)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "scripts"))

import ne_points_night as pn  # noqa: E402
import ons_night_blend as nb  # noqa: E402

DOC = ROOT / "docs" / "results" / "ne_points_night.md"


def _cis(**override: tuple[float, float, float]) -> dict:
    good = (0.05, 0.01, 0.09)
    cis = {
        ("NA", "N0", "RMSE"): good,
        ("NA", "N0", "CRPS"): good,
        ("NA", "NZ", "RMSE"): good,
        ("NA", "NZ", "CRPS"): good,
        ("NZ", "N0", "RMSE"): (0.0, -0.01, 0.01),
        ("NZ", "N0", "CRPS"): (0.0, -0.01, 0.01),
        ("NA", "G", "RMSE"): good,
    }
    for k, v in override.items():
        a, b, m = k.split("_")
        cis[(a, b, m)] = v
    return cis


def test_gate_passes_when_all_five_items_hold() -> None:
    assert pn.gate_passes(_cis(), cover=0.80)


@pytest.mark.parametrize(
    "key",
    ["NA_N0_RMSE", "NA_N0_CRPS", "NA_NZ_RMSE", "NA_NZ_CRPS", "NA_G_RMSE"],
)
def test_gate_needs_the_lower_bound_above_zero(key: str) -> None:
    assert not pn.gate_passes(_cis(**{key: (0.05, 0.0, 0.09)}), cover=0.80)


@pytest.mark.parametrize("key", ["NZ_N0_RMSE", "NZ_N0_CRPS"])
def test_gate_fails_when_the_placebo_beats_the_current_night(key: str) -> None:
    assert not pn.gate_passes(_cis(**{key: (0.02, 0.001, 0.04)}), cover=0.80)


@pytest.mark.parametrize("cover", [0.769, 0.831])
def test_gate_needs_coverage_within_three_points(cover: float) -> None:
    assert not pn.gate_passes(_cis(), cover=cover)
    assert pn.gate_passes(_cis(), cover=0.771) and pn.gate_passes(_cis(), cover=0.829)


def test_reproduction_check_refuses_other_weights() -> None:
    frozen = {
        0: (0.25, 0.0, 0.75),
        1: (0.25, 0.0, 0.75),
        2: (0.0, 0.0, 1.0),
        3: (1.0, 0.0, 0.0),
    }
    pn.check_reproduction(dict(frozen), frozen)
    with pytest.raises(AssertionError, match="block 3"):
        pn.check_reproduction({**frozen, 3: (0.75, 0.0, 0.25)}, frozen)


def _arm(y: np.ndarray, q50: np.ndarray, days: int = 3) -> pd.DataFrame:
    day = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        np.repeat(np.arange(days), 24), "D"
    )
    return pd.DataFrame(
        {"issue_date": day, "hour": np.tile(np.arange(24), days), "y": y, "q0.5": q50}
    )


def test_check_keys_refuses_another_y_or_another_day() -> None:
    y = np.arange(72.0)
    p, a = _arm(y, y + 1), _arm(y, y - 1)
    pn.check_keys(p, a)  # same keys and y, other forecasts: fine
    with pytest.raises(AssertionError, match="y"):
        pn.check_keys(p, _arm(y + 0.5, y))
    with pytest.raises(AssertionError, match="keys"):
        pn.check_keys(p, _arm(y, y, days=3).iloc[1:])


def test_the_train_rule_is_h68s_on_the_input_column() -> None:
    # the refit reads the input from ``q0.5``: an input equal to y keeps "input only"
    rng = np.random.default_rng(0)
    rows = _arm(rng.uniform(100, 900, 72), np.zeros(72))
    rows["q0.5"] = rows["y"]
    rows["o"] = rows["y"] + rng.normal(0, 50, 72)
    rows["g"] = rows["y"] + rng.normal(0, 50, 72)
    w = nb.train_weights(rows, solar=False)
    assert w == {b: (1.0, 0.0, 0.0) for b in range(4)}


def test_preregistration_hash_matches_the_recorded_one() -> None:
    assert nb.preregistration_sha256(DOC.read_text("utf-8")) == pn.PREREG_SHA256


def test_check_keys_refuses_another_target_time() -> None:
    y = np.arange(72.0)
    p, a = _arm(y, y), _arm(y, y)
    p["target_time"] = p["issue_date"] + pd.to_timedelta(p["hour"] + 24, "h")
    a["target_time"] = p["target_time"] + pd.Timedelta(hours=1)
    with pytest.raises(AssertionError, match="keys"):
        pn.check_keys(p, a)


def test_windows_split_2026_from_2025_on_a_datetime_index() -> None:
    days = pd.DatetimeIndex(["2025-06-01", "2025-12-31", "2026-01-01", "2026-10-11"])
    ok = np.array([True, True, True, False])
    free, train = pn.windows(days, ok)
    assert free.tolist() == [False, False, True, False]
    assert train.tolist() == [True, True, False, False]
