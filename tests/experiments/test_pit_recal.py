"""scripts/experiments/pit_recal.py: the PIT recalibration of H83, its window and
its leak tests (synthetic grids; the real run reads the local caches, see the doc)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import pit_recal as pr  # noqa: E402

from evaluation.probabilistic import crps_dense_per_obs, pit_values  # noqa: E402

Z = norm.ppf(pr.TAU)


def _world(days: int = 260, bias: float = 0.6, seed: int = 4):
    """Rows of ``days`` issue days x 24 hours; the forecast is N(mu, 1) but the truth is
    N(mu + bias, 1): a persistent bias the recalibration should remove."""
    rng = np.random.default_rng(seed)
    n = days * 24
    ordn = np.repeat(np.arange(days), 24) + 8000
    hour = np.tile(np.arange(24), days)
    mu = 10 + 3 * np.sin(np.arange(n) / 37.0)
    dense = mu[:, None] + Z[None, :]
    y = mu + bias + rng.normal(size=n)
    pit = pit_values(y, dense, seed=0)
    return {
        "y": y,
        "dense": dense,
        "pit": pit,
        "ord": ordn,
        "block": hour // 6,
        "usable": np.isfinite(pit),
    }


def _run(w: dict, **kw) -> np.ndarray:
    return pr.recalibrate(w["dense"], w["pit"], w["ord"], w["block"], w["usable"], **kw)


def _poison(w: dict, rows: np.ndarray, *, y: bool = True, dense: bool = False) -> dict:
    out = {k: v.copy() for k, v in w.items()}
    if y:
        out["y"][rows] = 1e6
    if dense:
        out["dense"][rows] = 1e6 + Z
    out["pit"] = pit_values(out["y"], out["dense"], seed=0)
    out["usable"] = np.isfinite(out["pit"])
    return out


def test_identity_when_the_window_is_too_short_or_n_min_impossible() -> None:
    w = _world()
    assert np.array_equal(_run(w, n_min=10**9), w["dense"])
    early = w["ord"] < w["ord"].min() + 10  # <= 10 days of history: n < 200 per block
    assert np.array_equal(_run(w)[early], w["dense"][early])


def test_the_map_is_monotone_clamped_and_shrunk_to_the_identity() -> None:
    rng = np.random.default_rng(0)
    u = pr.level_map(rng.beta(3, 1.5, 600))
    assert u.shape == (99,) and np.all(np.diff(u) >= 0)
    assert u.min() >= 0.01 and u.max() <= 0.99
    assert np.array_equal(pr.level_map(rng.uniform(size=199)), pr.TAU)  # n < n_min
    uniform = pr.level_map(rng.uniform(size=5000))
    assert np.max(np.abs(uniform - pr.TAU)) < 0.05  # a calibrated history: ~ identity
    weak = pr.level_map(np.full(200, 0.9), lam=1e9)  # no weight on the data
    assert np.max(np.abs(weak - pr.TAU)) < 1e-4


def test_the_recalibrated_grid_is_ordered_and_inside_the_delivered_range() -> None:
    w = _world()
    out = _run(w)
    assert np.all(np.diff(out, axis=1) >= -1e-12)
    assert np.all(out >= w["dense"][:, [0]] - 1e-12)
    assert np.all(out <= w["dense"][:, [-1]] + 1e-12)


def test_a_persistent_bias_is_removed_and_the_crps_drops() -> None:
    w = _world()
    out = _run(w)
    late = w["ord"] > w["ord"].min() + 120
    raw_p = np.mean(w["y"][late] <= w["dense"][late, 49])
    new_p = np.mean(w["y"][late] <= out[late, 49])
    assert raw_p < 0.35 and abs(new_p - 0.5) < 0.08
    assert crps_dense_per_obs(w["y"][late], out[late]).mean() < (
        crps_dense_per_obs(w["y"][late], w["dense"][late]).mean()
    )


def test_an_unbiased_history_is_not_made_worse() -> None:
    w = _world(bias=0.0, seed=9)
    out = _run(w)
    late = w["ord"] > w["ord"].min() + 120
    a = crps_dense_per_obs(w["y"][late], out[late]).mean()
    b = crps_dense_per_obs(w["y"][late], w["dense"][late]).mean()
    assert a < 1.02 * b


def test_the_output_ignores_everything_after_the_cutoff() -> None:
    """The map of day D uses issue days <= D-2: poisoning y from D-1 on changes nothing
    at the days <= D; poisoning D-2 (a row the map reads) must change D."""
    w = _world()
    clean = _run(w)
    d = int(w["ord"].min()) + 200
    upto = w["ord"] <= d
    late = w["ord"] >= d - 1
    assert np.array_equal(_run(_poison(w, late))[upto], clean[upto])
    # beyond D the poisoned grids are also inert for the days up to D
    after = w["ord"] >= d + 1
    assert np.array_equal(_run(_poison(w, after, dense=True))[upto], clean[upto])
    seen = w["ord"] == d - 2  # not vacuous: a row of the window moves D's output
    assert not np.array_equal(
        _run(_poison(w, seen))[w["ord"] == d], clean[w["ord"] == d]
    )


def test_a_window_that_reads_the_last_day_is_caught_by_the_cutoff_test() -> None:
    """The red control: ``lag = -1`` extends the window to D-1 (not yet observed)."""
    w = _world()
    d = int(w["ord"].min()) + 200
    upto = w["ord"] <= d
    leaky = _run(w, lag=-1)
    poisoned = _run(_poison(w, w["ord"] >= d - 1), lag=-1)
    assert not np.array_equal(poisoned[upto], leaky[upto])


def test_only_the_same_block_and_the_window_days_enter_the_map() -> None:
    w = _world()
    clean = _run(w)
    d = int(w["ord"].min()) + 200
    today = (w["ord"] == d) & (w["block"] == 2)
    other_block = (w["ord"] == d - 5) & (w["block"] != 2)
    too_old = (w["ord"] == d - 1 - pr.K_DAYS - 1) & (w["block"] == 2)
    oldest_in = (w["ord"] == d - 1 - pr.K_DAYS) & (w["block"] == 2)
    assert np.array_equal(_run(_poison(w, other_block))[today], clean[today])
    assert np.array_equal(_run(_poison(w, too_old))[today], clean[today])
    assert not np.array_equal(_run(_poison(w, oldest_in))[today], clean[today])
    pooled = _run(w, pooled=True)
    assert not np.array_equal(
        _run(_poison(w, other_block), pooled=True)[today], pooled[today]
    )


def test_the_lagged_window_ends_sixty_days_earlier() -> None:
    w = _world(days=320)
    d = int(w["ord"].min()) + 300
    today = w["ord"] == d
    lagged = _run(w, lag=pr.LAG)
    d2 = _poison(w, w["ord"] == d - 2)  # the plain window reads it, the lagged one not
    assert np.array_equal(_run(d2, lag=pr.LAG)[today], lagged[today])
    first = _poison(w, w["ord"] == d - 2 - pr.LAG)
    assert not np.array_equal(_run(first, lag=pr.LAG)[today], lagged[today])


def test_the_decisive_comparison_and_the_control_rule() -> None:
    assert pr.decisive("ne_eol") == ("RB", "B")
    assert pr.decisive("ne_sol") == ("RP", "P") and pr.decisive("cacimbas") == (
        "RP",
        "P",
    )
    ok = {"RP vs P": {"crps95": [-0.004, -0.02, 0.01]}}
    assert pr.gate_control(ok)["holds"] is True  # point >= -0.5 % and upper limit > 0
    assert (
        pr.gate_control({"RP vs P": {"crps95": [-0.006, -0.02, 0.01]}})["holds"]
        is False
    )
    assert (
        pr.gate_control({"RP vs P": {"crps95": [0.0, -0.03, -0.001]}})["holds"] is False
    )


@pytest.mark.parametrize("series", ["ne_eol", "ne_sol", "cacimbas", "malhadinha"])
def test_the_comparisons_name_the_decisive_pair(series: str) -> None:
    arms = {"P": 1, "RP": 1, "RP_lag": 1, "RP_pool": 1}
    if series.startswith("ne_"):
        arms |= {"B": 1, "RB": 1}
    if series == "ne_eol":
        arms |= {"H": 1, "RH": 1}
    names = pr.comparisons(arms, series)
    cand, ref = pr.decisive(series)
    if series != "malhadinha":
        assert f"{cand} vs {ref}" in names and f"{cand} vs P" in names
    assert ("RB vs H" in names) == (series == "ne_eol")
