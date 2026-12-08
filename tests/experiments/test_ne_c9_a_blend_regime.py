"""H140 (docs/results/ne_c9_a_blend_regime.md): regimes from the plan signal, tau from
2025, the placebo labels, the weight rule (2025 only) and gate G140."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
import ne_c9_a_blend_regime as ex  # noqa: E402  (a broken import must fail, not skip)


def _signal() -> pd.Series:
    days = pd.date_range("2025-01-01", "2026-03-31")
    v = np.arange(len(days), dtype=float) % 10  # 0..9 repeating
    s = pd.Series(v, index=days)
    s.iloc[3] = np.nan
    return s


def test_tau_is_the_2025_median_of_the_signal_only() -> None:
    s = _signal()
    expected = float(s[s.index.year == 2025].median())
    assert ex.tau_2025(s) == expected
    s2 = s.copy()
    s2[s2.index.year == 2026] = 1e6  # 2026 never moves tau
    assert ex.tau_2025(s2) == expected


def test_regimes_by_hand() -> None:
    s = pd.Series([0.1, 0.2, np.nan, 0.3], index=pd.date_range("2025-01-01", periods=4))
    assert ex.regimes(s, 0.2).tolist() == ["baixo", "baixo", "sem plano", "alto"]


def test_shuffled_labels_keep_shares_and_the_no_plan_days() -> None:
    lab = ex.regimes(_signal(), 4.5)
    p = ex.shuffled(lab)
    assert (p == ex.NO_PLAN).equals(lab == ex.NO_PLAN)
    assert p.value_counts().to_dict() == lab.value_counts().to_dict()
    assert (p != lab).mean() > 0.3
    assert ex.shuffled(lab).equals(p)  # seed 0, deterministic


def test_pick_w_and_its_tie_rule() -> None:
    assert ex.pick_w({0.0: 5.0, 0.25: 4.0, 0.5: 4.5, 0.75: 6.0, 1.0: 7.0}) == 0.25
    assert (
        ex.pick_w({0.25: 4.0, 0.75: 4.0, 1.0: 4.0}) == 0.25
    )  # equal distance: smaller
    assert ex.pick_w({0.0: 4.0, 0.5: 4.00001, 1.0: 4.0}) == 0.5  # 4th-decimal tie: 0.5


def test_blend_rows_and_row_weights_by_hand() -> None:
    keys = pd.DataFrame(
        {"issue_date": pd.to_datetime(["2025-01-01", "2025-01-02"]), "hour": [0, 0]}
    )
    a = keys.assign(
        **{"q0.1": [10.0, 10.0], "q0.5": [20.0, 20.0], "q0.9": [30.0, 30.0]}
    )
    c = keys.assign(
        **{"q0.1": [0.0, 0.0], "q0.5": [40.0, 40.0], "q0.9": [100.0, 100.0]}
    )
    lab = pd.Series(
        ["alto", "baixo"], index=pd.to_datetime(["2025-01-01", "2025-01-02"])
    )
    w = ex.row_weights(a["issue_date"], lab, {"alto": 1.0, "baixo": 0.25})
    assert w.tolist() == [1.0, 0.25]
    out = ex.blend_rows(a, c, w)
    assert out[["q0.1", "q0.5", "q0.9"]].to_numpy().tolist() == [
        [0.0, 40.0, 100.0],
        [7.5, 25.0, 47.5],
    ]
    assert ex.row_weights(
        a["issue_date"], lab.iloc[:1], {"alto": 1.0, "baixo": 0.0}
    ).tolist() == [1.0, 0.5]


def _rows(n_days: int = 500) -> tuple[dict, np.ndarray, pd.Series]:
    rng = np.random.default_rng(0)
    d = pd.date_range("2025-01-01", periods=n_days)
    days = np.repeat(d.to_numpy(), 2)
    y = rng.uniform(100, 900, len(days))
    lab = pd.Series(np.where(np.arange(n_days) % 2 == 0, "alto", "baixo"), index=d)
    reg = pd.DatetimeIndex(days).map(lab).to_numpy()
    lv = np.linspace(-200, 200, 99)
    rows = {}
    for w in ex.W_GRID:  # in "alto" the best w is 1.0, in "baixo" it is 0.0
        bias = np.where(reg == "alto", 300 * (1 - w), 300 * w)
        rows[f"M{w}"] = {"y": y, "dense": (y + bias)[:, None] + lv[None, :]}
    rows["A"] = rows["M0.0"]
    return rows, days, lab


def test_choose_uses_2025_rows_only() -> None:
    rows, days, lab = _rows()
    w, grid = ex.choose(rows, days, lab)
    assert w == {"alto": 1.0, "baixo": 0.0}
    late = pd.DatetimeIndex(days).year == 2026
    wild = {
        k: {"y": v["y"], "dense": np.where(late[:, None], v["dense"][::-1], v["dense"])}
        for k, v in rows.items()
    }
    assert ex.choose(wild, days, lab)[0] == w


def _res(**over) -> dict:  # noqa: ANN003
    res = {
        "structure": True,
        "gate": {"R_M": [0.02, 0.005, 0.03], "R_Rp": [0.02, 0.001, 0.04],
                 "months": {"2026-01": [0.01, -0.02, 0.03]}, "cover": {"R": 0.80}},
        "integrity": {"A_matches_H129": True, "M_matches_H129": True, "R05_is_M": True},
    }  # fmt: skip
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
        ({}, "candidata a sombra", None),
        ({"gate__R_M": [0.01, 0.0, 0.03]}, "inconclusiva", "1_crps_R_vs_M"),
        ({"gate__R_M": [-0.02, -0.03, -0.001]}, "rejeitada", "1_crps_R_vs_M"),
        ({"gate__R_Rp": [0.01, 0.0, 0.03]}, "inconclusiva", "2_R_vs_placebo"),
        ({"gate__months": {"2026-01": [-0.02, -0.04, -0.001]}}, "inconclusiva",
         "3_no_target_month_worse"),
        ({"gate__cover": {"R": 0.779}}, "inconclusiva", "4_coverage"),
        ({"gate__cover": {"R": 0.821}}, "inconclusiva", "4_coverage"),
        ({"integrity__R05_is_M": False}, "inconclusiva", "5_integrity"),
    ],
)  # fmt: skip
def test_gate_g140_is_applied_mechanically(over: dict, label: str, failed) -> None:  # noqa: ANN001
    dec = ex.gate(_res(**over))
    assert dec["label"] == label
    assert [k for k, v in dec["items"].items() if not v] == ([failed] if failed else [])


def test_no_structure_means_no_gate() -> None:
    assert ex.gate({"structure": False})["label"].startswith("sem estrutura")


def test_main_refuses_without_the_offline_flag(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.delenv("NEML_NWP_OFFLINE", raising=False)
    with pytest.raises(SystemExit, match="OFFLINE"):
        ex.main()
