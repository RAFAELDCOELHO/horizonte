"""H137 (docs/results/ne_c9_a_blend_widen.md): the widening, the choice of s on 2025
only, and gate G137."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
import ne_c9_a_blend_widen as ex  # noqa: E402  (a broken import must fail, not skip)


def test_widen_by_hand() -> None:
    dense = np.tile(np.linspace(10, 108, 99), (2, 1))  # median (level 0.50) = 59
    out = ex.widen(dense, 2.0, np.array([1000.0, 100.0]))
    assert out[0, 49] == 59.0
    assert out[0, 0] == 0.0  # 59 + 2 (10 - 59) = -39, clipped at 0
    assert out[0, 98] == pytest.approx(59 + 2 * (108 - 59))  # 157
    assert out[1, 98] == 100.0  # capacity
    assert np.array_equal(ex.widen(dense, 1.0, np.array([1e9, 1e9])), dense)


def test_pick_s_takes_the_smallest_and_ties_go_to_the_one_closest_to_1() -> None:
    assert ex.pick_s({0.9: 10.0, 1.0: 9.0, 1.2: 9.5}) == 1.0
    assert ex.pick_s({0.9: 9.00001, 1.0: 9.5, 1.1: 9.00002}) in (0.9, 1.1)
    assert ex.pick_s({1.2: 9.0, 0.8: 9.0, 1.5: 9.0}) == 0.8  # equal distance: smaller
    assert ex.pick_s({0.9: 9.0, 1.3: 9.0}) == 0.9  # 0.1 from 1 beats 0.3


def _rows(seed: int = 0, spread_a: float = 1.0) -> tuple[dict, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    days = np.repeat(pd.date_range("2025-06-01", "2026-03-31").to_numpy(), 4)
    n = len(days)
    mu = rng.uniform(200, 800, n)
    y = mu + rng.normal(0, 60, n)
    from scipy.stats import norm

    z = norm.ppf(np.arange(1, 100) / 100)  # standard normal quantiles
    a = mu[:, None] + 48 * spread_a * z[None, :]  # too narrow: sd 48 vs 60
    m = mu[:, None] + 60 * z[None, :]
    rows = {
        "A": {"y": y, "dense": a},
        "M": {"y": y, "dense": m},
    }
    return rows, days, np.full(n, 5000.0)


def test_evaluate_picks_s_on_2025_only_and_scores_2026() -> None:
    rows, days, cap = _rows()
    res = ex.evaluate(rows, days, cap)
    assert 1.0 < res["s_star"] < 2.0  # A is too narrow; the optimum is inside
    assert res["integrity"]["S1_is_A"]
    # a wild 2026 does not move s*
    late = pd.DatetimeIndex(days) >= pd.Timestamp("2026-01-01")
    wild = {k: dict(v) for k, v in rows.items()}
    for k in wild:
        noise = np.random.default_rng(9).normal(0, 400, len(days))
        wild[k]["y"] = np.where(late, rows["A"]["y"] + noise, rows["A"]["y"])
    assert ex.evaluate(wild, days, cap)["s_star"] == res["s_star"]
    g = res["gate"]
    # by hand: the 2026 CRPS of S is the CRPS of A widened by s*
    from evaluation.probabilistic import crps_dense_per_obs

    sel = late
    s_dense = ex.widen(rows["A"]["dense"][sel], res["s_star"], cap[sel])
    assert g["crps"]["S"] == pytest.approx(
        crps_dense_per_obs(rows["A"]["y"][sel], s_dense).mean()
    )
    assert g["S_A"][0] == pytest.approx(1 - g["crps"]["S"] / g["crps"]["A"])
    assert g["M_S"][0] == pytest.approx(1 - g["crps"]["M"] / g["crps"]["S"])


def _res(**over) -> dict:  # noqa: ANN003
    res = {
        "gate": {"M_S": [0.05, 0.01, 0.09], "ks": {"M": 0.04, "S": 0.08}},
        "integrity": {"S1_is_A": True, "A_matches_H129": True, "M_matches_H129": True},
    }
    for path, v in over.items():
        node = res
        *head, last = path.split("__")
        for k in head:
            node = node[k]
        node[last] = v
    return res


@pytest.mark.parametrize(
    ("over", "label", "failed"),
    [
        ({}, "o ganho de M não é só alargamento", None),
        ({"gate__M_S": [0.02, 0.0, 0.05]}, "não separado", "1_crps_M_vs_S"),
        ({"gate__M_S": [-0.03, -0.05, -0.001]}, "alargamento explica o ganho de M",
         "1_crps_M_vs_S"),
        ({"gate__ks": {"M": 0.08, "S": 0.08}}, "não separado", "2_ks_M_lower"),
        ({"integrity__M_matches_H129": False}, "não separado", "3_integrity"),
    ],
)  # fmt: skip
def test_gate_g137_is_applied_mechanically(over: dict, label: str, failed) -> None:  # noqa: ANN001
    dec = ex.gate(_res(**over))
    assert dec["label"] == label
    assert [k for k, v in dec["items"].items() if not v] == ([failed] if failed else [])


def test_main_refuses_without_the_offline_flag(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.delenv("NEML_NWP_OFFLINE", raising=False)
    with pytest.raises(SystemExit, match="OFFLINE"):
        ex.main()
